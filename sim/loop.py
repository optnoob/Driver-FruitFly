"""The closed loop: HighwayEnv <-> connectome kernel <-> UI stream.

    python -I sim/loop.py                  # live, streams to ws://127.0.0.1:8766
    python -I sim/loop.py --headless 200   # no stream, 200 actions, print stats
    python -I sim/loop.py --bench          # kernel throughput only, no env

Brain state deliberately persists across episode resets: an episode boundary
is an environment event, not a brain event.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time

import numpy as np
import pandas as pd

from config import CONFIG, GRAPH_NPZ, MANIFEST_JSON, NODES_PARQUET, Config
from motor import MotorDecoder
from retina import RetinaMap
from reward import AversiveSignal
from stream import Broadcaster, build_frame, encode_jpeg


def load_kernel(cfg: Config):
    import flylight_kernel as fk

    if not GRAPH_NPZ.exists():
        raise SystemExit(f"missing {GRAPH_NPZ}\nrun: python -I sim/build_graph.py")

    g = np.load(GRAPH_NPZ)
    params = fk.Params(**{k: getattr(cfg.lif, k) for k in cfg.lif.__dataclass_fields__})
    kernel = fk.Kernel.from_arrays(g["row_ptr"], g["col_idx"], g["weight"], params)
    # A little voltage jitter, so the net does not open with an artificial
    # fully-synchronised volley.
    kernel.reset(seed=cfg.env.seed, jitter=0.1 * cfg.lif.v_thresh)
    return kernel


def load_nodes() -> pd.DataFrame:
    if not NODES_PARQUET.exists():
        raise SystemExit(f"missing {NODES_PARQUET}\nrun: python -I sim/build_graph.py")
    return pd.read_parquet(NODES_PARQUET)


class Fly:
    """Kernel + the three invented interfaces, wired to one env."""

    def __init__(self, cfg: Config = CONFIG, *, with_env: bool = True) -> None:
        self.cfg = cfg
        self.nodes = load_nodes()
        self.kernel = load_kernel(cfg)
        self.body_ids = self.nodes["bodyId"].to_numpy()

        if len(self.nodes) != self.kernel.n_neurons:
            raise SystemExit(
                f"nodes.parquet has {len(self.nodes):,} rows but graph.npz has "
                f"{self.kernel.n_neurons:,} neurons — rebuild both together."
            )

        self.retina = RetinaMap(self.nodes, cfg.retina)
        self.motor = MotorDecoder(self.nodes, cfg.motor)
        self.aversive = AversiveSignal(self.nodes, cfg.reward, cfg.lif.dt_ms)

        self.env = None
        self.obs = None
        if with_env:
            import gymnasium as gym
            import highway_env  # noqa: F401  registers the environments

            self.env = gym.make(
                cfg.env.scenario, config=cfg.env.gym_config(), render_mode="rgb_array"
            )
            self.obs, _ = self.env.reset(seed=cfg.env.seed)

        self.actions = 0
        self.episodes = 0
        self.collisions = 0

    def provenance(self) -> dict:
        manifest = json.loads(MANIFEST_JSON.read_text()) if MANIFEST_JSON.exists() else {}
        return {
            "dataset": manifest.get("dataset", "MaleCNS v1.0"),
            "license": manifest.get("license", "CC BY 4.0"),
            "attribution": manifest.get("attribution", ""),
            "nNeurons": self.kernel.n_neurons,
            "nEdges": self.kernel.n_edges,
            "environment": self.cfg.env.scenario,
            # The UI must show these three, so nobody reads the demo as biology.
            "invented": {
                "dynamics": "LIF parameters chosen by us, not measured",
                "retina": self.retina.describe(),
                "motor": self.motor.describe(),
                "reward": self.aversive.describe(),
            },
        }

    def tick(self) -> dict:
        """One environment action = `steps_per_action` ms of brain time."""
        cfg = self.cfg
        n_steps = cfg.steps_per_action

        # --- sensory in ---------------------------------------------------
        idx, cur = self.retina.on_frame(self.obs)
        self.kernel.inject(idx, cur)
        aversive_active = self.aversive.apply(self.kernel)

        # --- brain --------------------------------------------------------
        t0 = time.perf_counter()
        self.kernel.run(n_steps)
        sim_wall = time.perf_counter() - t0
        self.aversive.tick(n_steps)

        # --- motor out ----------------------------------------------------
        counts = self.kernel.spike_counts()
        window_ms = n_steps * cfg.lif.dt_ms
        action, telemetry = self.motor.decode(counts, window_ms)

        # --- environment --------------------------------------------------
        self.obs, reward, terminated, truncated, info = self.env.step(action)
        crashed = bool(info.get("crashed", False))
        if crashed:
            self.collisions += 1
            self.aversive.trigger()

        if terminated or truncated:
            self.obs, _ = self.env.reset()
            self.episodes += 1
            # Note: kernel state is NOT reset here. See module docstring.

        self.actions += 1
        telemetry |= {
            "speed": round(float(info.get("speed", 0.0)), 2),
            "envReward": round(float(reward), 3),
            "crashed": crashed,
            "aversiveActive": aversive_active,
            "collisions": self.collisions,
            "episodes": self.episodes,
            "actions": self.actions,
            # Realtime factor: >1 means the brain runs faster than biology.
            "realtimeFactor": round((window_ms / 1000.0) / max(sim_wall, 1e-9), 2),
            "msPerStep": round(sim_wall * 1000.0 / n_steps, 3),
        }
        return {"counts": counts, "window_ms": window_ms, "telemetry": telemetry}


def run_live(cfg: Config) -> None:
    fly = Fly(cfg)
    bc = Broadcaster(cfg.stream.host, cfg.stream.port)
    threading.Thread(
        target=lambda: __import__("asyncio").run(bc.serve_forever()), daemon=True
    ).start()
    time.sleep(0.5)

    prov = fly.provenance()
    print(json.dumps(prov["invented"], indent=2))
    print(f"\n{fly.kernel!r}")
    print(f"{cfg.steps_per_action} ms brain time per action @ {cfg.env.policy_hz} Hz\n")

    period = 1.0 / cfg.env.policy_hz
    try:
        while True:
            t0 = time.perf_counter()
            out = fly.tick()

            jpeg = None
            if cfg.stream.send_env_frame and bc.n_clients:
                jpeg = encode_jpeg(fly.env.render(), cfg.stream.jpeg_quality)

            bc.send(
                build_frame(
                    t_ms=fly.kernel.time_ms,
                    body_ids=fly.body_ids,
                    spike_counts=out["counts"],
                    window_ms=out["window_ms"],
                    top_k=cfg.stream.top_k,
                    telemetry=out["telemetry"],
                    provenance=prov,
                    env_jpeg=jpeg,
                )
            )

            # Pace to wall-clock only if we are running faster than realtime.
            if (slack := period - (time.perf_counter() - t0)) > 0:
                time.sleep(slack)
            elif fly.actions % 20 == 0:
                print(f"  behind realtime: {-slack * 1000:.0f} ms/action")
    except KeyboardInterrupt:
        print(f"\nstopped after {fly.actions} actions, {fly.collisions} collisions")


def run_headless(cfg: Config, n_actions: int) -> None:
    fly = Fly(cfg)
    rates, rtfs = [], []
    for _ in range(n_actions):
        out = fly.tick()
        counts = out["counts"]
        rates.append(counts.sum() / len(counts) / (out["window_ms"] / 1000.0))
        rtfs.append(out["telemetry"]["realtimeFactor"])

    print(f"\nactions          {fly.actions}")
    print(f"episodes         {fly.episodes}")
    print(f"collisions       {fly.collisions}")
    print(f"mean rate        {np.mean(rates):.2f} Hz   (target: a few Hz)")
    print(f"realtime factor  {np.mean(rtfs):.2f}x  (>1 = faster than biology)")

    # The two ways an uncalibrated recurrent net fails. Report, don't paper over.
    mean = float(np.mean(rates))
    if mean < 0.1:
        print("\nVERDICT: silent. Raise lif.syn_gain or lif.i_bias.")
    elif mean > 50:
        print("\nVERDICT: saturated. Lower lif.syn_gain.")
    else:
        print("\nVERDICT: plausible band. Check it is not just the retina drive.")


def run_bench(cfg: Config, n_steps: int = 5000) -> None:
    """Kernel throughput with no env, to size the realtime budget."""
    fly = Fly(cfg, with_env=False)
    k = fly.kernel
    # Seed some activity, or we would be benchmarking a silent net.
    idx, _ = fly.retina.neuron_idx, None
    k.inject(idx.astype(np.uint32), np.full(len(idx), 5.0, dtype=np.float32))
    k.run(50)

    t0 = time.perf_counter()
    k.run(n_steps)
    dt = time.perf_counter() - t0

    counts = k.spike_counts()
    print(f"{k!r}")
    print(f"{n_steps} steps in {dt:.2f}s  =  {dt * 1000 / n_steps:.3f} ms/step")
    print(f"realtime factor  {(n_steps * cfg.lif.dt_ms / 1000) / dt:.1f}x")
    print(f"mean rate        {counts.sum() / len(counts) / (n_steps / 1000):.2f} Hz")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--headless", type=int, metavar="N", help="run N actions, no stream")
    ap.add_argument("--bench", action="store_true", help="kernel throughput only")
    ap.add_argument("--syn-gain", type=float, help="override lif.syn_gain")
    args = ap.parse_args()

    cfg = CONFIG
    if args.syn_gain is not None:
        import dataclasses

        cfg = dataclasses.replace(
            cfg, lif=dataclasses.replace(cfg.lif, syn_gain=args.syn_gain)
        )

    if args.bench:
        run_bench(cfg)
    elif args.headless:
        run_headless(cfg, args.headless)
    else:
        run_live(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
