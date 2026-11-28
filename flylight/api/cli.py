"""CLI — 所有進入點。

Layer: api。import types / service / repo 的 adapter(CLAUDE.md §3)。

    "$PY" -m flylight.api.cli probe-schema
    "$PY" -m flylight.api.cli build-graph
    "$PY" -m flylight.api.cli bench          [--syn-gain X]
    "$PY" -m flylight.api.cli calibrate      [--gains a,b,c]
    "$PY" -m flylight.api.cli run            [--actions N] [--no-stream]
    "$PY" -m flylight.api.cli export-actsec  [--rotate]

重的 import(pyarrow / gymnasium / Rust 擴充模組)都在各 handler 裡面做,
這樣 `probe-schema` 不會因為 Rust 沒 build 而失敗。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time

from loguru import logger

from flylight.log import configure
from flylight.types.config import CONFIG, Config

# ---- helpers -------------------------------------------------------------

def _tuned(
    cfg: Config, syn_gain: float | None = None, i_bias: float | None = None
) -> Config:
    """套用 LIF 的命令列覆寫。兩者都是 None 時原樣回傳。"""
    overrides = {
        k: v
        for k, v in (("syn_gain", syn_gain), ("i_bias", i_bias))
        if v is not None
    }
    if not overrides:
        return cfg
    return dataclasses.replace(cfg, lif=dataclasses.replace(cfg.lif, **overrides))


def _load_substrate(cfg: Config) -> tuple[object, object]:
    """(kernel, nodes)。缺 Rust 擴充模組或衍生檔時給可行動的訊息。"""
    from flylight.repo.graph_repo import GraphRepo
    from flylight.repo.kernel_adapter import RustKernel

    graph, nodes, _manifest = GraphRepo().load()
    kernel = RustKernel(graph, cfg.lif)
    kernel.reset(seed=cfg.env.seed, jitter=0.1 * cfg.lif.v_thresh)
    return kernel, nodes


# ---- handlers ------------------------------------------------------------

def cmd_probe_schema(args: argparse.Namespace, cfg: Config) -> int:
    """印出三份 feather 的真實 schema。每個 TODO(schema) 都是猜的,直到這個跑過。"""
    from flylight.repo.feather_repo import FeatherRepo

    schemas = FeatherRepo().probe_schema()
    # 兩種失敗要分開講:檔不在 vs 檔在但欄位名猜錯。混在一起會叫使用者去
    # 「照上面的真實欄位名修正」,而上面根本沒有欄位名可看。
    absent = [s.name for s in schemas.values() if not s.exists]
    wrong_columns = {s.name: s.missing for s in schemas.values() if s.exists and s.missing}

    for name, schema in schemas.items():
        print(f"\n{'=' * 72}")
        if not schema.exists:
            print(f"{name}: MISSING at {schema.path}")
            print("  download it first - see data/sources.json")
            continue

        print(f"{name}  ({schema.size_mb:.0f} MB, {len(schema.columns)} columns)")
        print("=" * 72)
        for column, dtype in schema.columns.items():
            print(f"  {column:<34} {dtype}")

        if schema.missing:
            print("\n  -- guessed columns that do NOT exist --")
            for column in schema.missing:
                near = schema.suggestions.get(column, ())
                hint = f"  maybe: {', '.join(near)}" if near else ""
                print(f"  [MISS] {column}{hint}")

    print(f"\n{'=' * 72}")
    if absent:
        print(f"{len(absent)} table(s) not downloaded: {', '.join(absent)}")
        print("Nothing can be verified until they are. See data/sources.json")
        print("(~1.05 GB total).")
        return 1
    if wrong_columns:
        total = sum(len(cols) for cols in wrong_columns.values())
        print(f"{total} guessed column name(s) are wrong.")
        print("Fix the TODO(schema) constants in flylight/repo/feather_repo.py")
        print("to the real column names above, then re-run.")
        return 1
    print("All guessed columns exist. `build-graph` can run.")
    return 0


def cmd_build_graph(args: argparse.Namespace, cfg: Config) -> int:
    from flylight.service.graph_builder import GraphBuilder

    manifest = GraphBuilder().build()
    print(json.dumps(manifest.to_dict(), indent=2))
    return 0


def cmd_bench(args: argparse.Namespace, cfg: Config) -> int:
    """純 kernel 吞吐量,沒有 env。用來確認 realtime 預算。"""
    from flylight.service.calibration import measure
    from flylight.service.retina import RetinaMap

    cfg = _tuned(cfg, args.syn_gain, args.i_bias)
    kernel, nodes = _load_substrate(cfg)

    # 先給一點視網膜驅動,否則量到的是一個靜默網路的速度。
    retina = RetinaMap(nodes, cfg.retina)  # type: ignore[arg-type]
    import numpy as np

    kernel.inject(  # type: ignore[attr-defined]
        retina.neuron_idx,
        np.full(retina.neuron_idx.size, cfg.retina.i_photo, dtype=np.float32),
    )

    result = measure(kernel, args.steps, cfg.lif.dt_ms, syn_gain=cfg.lif.syn_gain)  # type: ignore[arg-type]
    print(f"\n{kernel!r}")
    print(f"steps            {args.steps}")
    print(f"ms / step        {result.ms_per_step:.3f}")
    print(f"realtime factor  {1.0 / max(result.ms_per_step, 1e-9):.1f}x")
    print(f"mean rate        {result.mean_rate_hz:.2f} Hz")
    print(f"verdict          {result.verdict}  -  {result.advice}")
    return 0


def cmd_calibrate(args: argparse.Namespace, cfg: Config) -> int:
    """掃 syn_gain,找出「活著」的那條帶。可能找不到 —— 那也是結果。

    驅動用的是全部 R1-R6 細胞(依 index,不要求有 soma 座標),每步重新注入。
    這裡不需要視網膜拓撲 —— 只需要輸入,所以不受「感光細胞缺座標」的阻塞影響。
    """
    import numpy as np

    from flylight.service.calibration import alive_band, measure

    gains = [float(g) for g in args.gains.split(",")]
    results = []
    for gain in gains:
        tuned = _tuned(cfg, gain, args.i_bias)
        kernel, nodes = _load_substrate(tuned)
        photo = nodes.group(*tuned.retina.photoreceptor_types)  # type: ignore[attr-defined]
        if len(photo) == 0:
            raise ValueError(
                f"no cells of type {tuned.retina.photoreceptor_types!r} to drive"
            )
        drive = (
            photo.indices,
            np.full(len(photo), args.drive, dtype=np.float32),
        )
        results.append(
            measure(kernel, args.steps, tuned.lif.dt_ms, syn_gain=gain, drive=drive)  # type: ignore[arg-type]
        )

    print(f"\n{'syn_gain':>12} {'mean Hz':>10} {'active':>8} {'verdict':>10}")
    for r in results:
        print(
            f"{r.syn_gain:>12.5g} {r.mean_rate_hz:>10.2f} "
            f"{r.active_fraction:>8.3f} {str(r.verdict):>10}"
        )

    band = alive_band(results)
    if band is None:
        print(
            "\nNo usable operating point in the swept range. That is a result, "
            "not a reason to keep tuning until it looks good - widen the sweep "
            "or report that the band does not exist."
        )
        return 1
    print(f"\nalive band: syn_gain in [{band[0]:.5g}, {band[1]:.5g}]")
    return 0


def cmd_run(args: argparse.Namespace, cfg: Config) -> int:
    from flylight.api.frames import build_activity_frame, encode_jpeg
    from flylight.api.ws_server import Broadcaster
    from flylight.repo.actsec_store import ActsecStore
    from flylight.repo.env_adapter import HighwayEnvAdapter
    from flylight.service.fly_runner import FlyRunner

    cfg = _tuned(cfg, args.syn_gain, args.i_bias)
    kernel, nodes = _load_substrate(cfg)
    env = HighwayEnvAdapter(cfg.env, cfg.retina, render=cfg.stream.send_env_frame)
    runner = FlyRunner(kernel, env, nodes, cfg)  # type: ignore[arg-type]

    provenance = runner.provenance()
    print(json.dumps(provenance["invented"], indent=2))
    print(f"\n{cfg.steps_per_action} simsec per action @ {cfg.env.policy_hz} Hz\n")

    broadcaster: Broadcaster | None = None
    if not args.no_stream:
        broadcaster = Broadcaster(cfg.stream)
        broadcaster.start()

    body_ids = nodes.body_id  # type: ignore[attr-defined]
    period = 1.0 / cfg.env.policy_hz
    try:
        while args.actions == 0 or runner.actions < args.actions:
            t0 = time.perf_counter()
            tick = runner.tick()

            if broadcaster is not None and broadcaster.n_clients:
                jpeg = encode_jpeg(env.render(), cfg.stream.jpeg_quality)
                broadcaster.send(
                    build_activity_frame(
                        tick, body_ids, top_k=cfg.stream.top_k,
                        provenance=provenance, env_jpeg=jpeg,
                    )
                )

            # 只在跑得比 realtime 快的時候才等。
            slack = period - (time.perf_counter() - t0)
            if slack > 0:
                time.sleep(slack)
            elif runner.actions % 20 == 0:
                logger.warning("run.behind_realtime", ms_late=round(-slack * 1000))
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        if broadcaster is not None:
            broadcaster.stop()
        ActsecStore(cfg.store).flush_timeline(runner.timeline())
        runner.close()

    print(json.dumps(runner.summary(), indent=2))
    return 0


def cmd_export_actsec(args: argparse.Namespace, cfg: Config) -> int:
    from flylight.repo.actsec_store import ActsecStore

    store = ActsecStore(cfg.store)
    if args.rotate:
        removed = store.rotate()
        print(f"rotated: removed {len(removed)} file(s) older than "
              f"{cfg.store.retention_days} days")

    rows = store.read_day()
    print(f"{store.path_for()}: {len(rows)} row(s)")
    for row in rows[: args.head]:
        print(f"  {row['simsec']:>8}  {row['subjectID']:<8} {row['exec_type']}")
    return 0


# ---- parser --------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flylight", description="MaleCNS v1.0 connectome in HighwayEnv"
    )
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument(
        "--log-json", action="store_true", help="one JSON record per line"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_lif_overrides(p: argparse.ArgumentParser) -> None:
        """bench / calibrate / run 共用的 LIF 覆寫(DRY,CLAUDE.md §2)。"""
        p.add_argument("--syn-gain", type=float, default=None)
        p.add_argument(
            "--i-bias", type=float, default=None,
            help="background current on every neuron. Measured 2026-11-28: with "
                 "i_bias=0 nothing downstream of the retina fires at ANY "
                 "syn_gain, because photoreceptors are inhibitory "
                 "(histaminergic) and there is no tonic activity for them to "
                 "suppress. Must exceed v_thresh (1.0) for tonic firing. The "
                 "operating point is 2-dimensional - sweep this too.",
        )

    sub.add_parser("probe-schema", help="print the real feather schemas").set_defaults(
        func=cmd_probe_schema
    )
    sub.add_parser("build-graph", help="feather -> CSR graph.npz").set_defaults(
        func=cmd_build_graph
    )

    bench = sub.add_parser("bench", help="kernel throughput, no env")
    bench.add_argument("--steps", type=int, default=5000)
    add_lif_overrides(bench)
    bench.set_defaults(func=cmd_bench)

    cal = sub.add_parser("calibrate", help="sweep syn_gain for the alive band")
    cal.add_argument("--gains", default="0.001,0.005,0.01,0.05,0.1")
    cal.add_argument("--steps", type=int, default=2000)
    cal.add_argument(
        "--drive", type=float, default=2.0,
        help="current injected into every R1-R6 cell each step "
             "(must exceed v_thresh to make them fire at all)",
    )
    add_lif_overrides(cal)
    cal.set_defaults(func=cmd_calibrate)

    run = sub.add_parser("run", help="closed loop, streaming to the UI")
    run.add_argument("--actions", type=int, default=0, help="0 = until interrupted")
    run.add_argument("--no-stream", action="store_true")
    add_lif_overrides(run)
    run.set_defaults(func=cmd_run)

    export = sub.add_parser("export-actsec", help="read back today's timeline")
    export.add_argument("--rotate", action="store_true")
    export.add_argument("--head", type=int, default=20)
    export.set_defaults(func=cmd_export_actsec)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure(level=args.log_level, json=args.log_json)
    try:
        return int(args.func(args, CONFIG))
    except (FileNotFoundError, ImportError, KeyError, ValueError) as exc:
        # 可行動的失敗:印一行,不要給使用者一串 traceback。
        logger.error("cli.failed", command=args.command, error=str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
