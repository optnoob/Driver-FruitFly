# Architecture

MaleCNS v1.0 connectome → LIF kernel (Rust) → HighwayEnv → browser UI.
Every action the system takes is accounted for in a `Simsec_bank`.

## 1. Provenance — what is and is not biological

| Component | Status |
|---|---|
| Wiring: 166,700 neurons / 25,582,938 directed edges | **measured** (MaleCNS v1.0, CC BY 4.0) |
| Edge sign from presynaptic neurotransmitter | **measured** (predicted NT, literature-backed) |
| Soma positions | **measured** (8 nm native coords) |
| LIF dynamics, thresholds, `syn_gain` | **INVENTED** |
| Pixel → R1–R6 binding | **INVENTED** (PCA-ranked soma proxy, not fly optics) |
| DN rate → `[throttle, steering]` | **INVENTED** (engineered assignment) |
| Collision → PPL101 current | **INVENTED** (artificial aversive signal) |

Only the first three rows come from the animal. This cannot demonstrate that a
fly can drive or learn to; doomfly's v6 learning candidate failed its own
visual, conditioning and survival checks.

## 2. Layers

Strict layering per CLAUDE.md §3. Imports flow downward only.

```
api/        transport + CLI             imports types, service
service/    business logic              imports types, repo, bank
bank/       action accounting           imports types
repo/       IO + SDK adapters           imports types
types/      dataclasses, enums, protocols   imports nothing
```

Each external dependency is wrapped in exactly one adapter, so SDK types never
reach `service/`:

| SDK | Sole adapter |
|---|---|
| `pyarrow` | `repo/feather_repo.py` |
| `flylight_kernel` (Rust ext) | `repo/kernel_adapter.py` |
| `gymnasium` / `highway_env` | `repo/env_adapter.py` |
| `pandas` (parquet) | `repo/graph_repo.py` |
| `websockets` | `api/ws_server.py` |

`flylight/log.py` sits outside the layers: cross-cutting infrastructure that
imports no layer. It must be called at startup, because loguru's default sink
drops `record["extra"]` — without it every structured field in the project
vanishes silently.

## 3. Module map

```
kernel/src/            Rust: event-driven LIF over a CSR connectome
flylight/
  log.py               structured logging setup (cross-cutting)
  types/
    actions.py         ActExecType, FlyAction, MotorRates, ActsecRow
    config.py          paths + LIFConfig, RetinaConfig, MotorConfig,
                       RewardConfig, EnvConfig, StreamConfig, StoreConfig
    connectome.py      GraphArrays, NodeTable, NeuronGroup, GraphManifest
    ports.py           KernelPort, EnvPort protocols; StepResult
    activity.py        ActivityFrame, Telemetry (camelCase: TS contract)
  repo/
    feather_repo.py    read the 3 MaleCNS feather tables; schema probe
    graph_repo.py      load/save graph.npz, nodes.parquet, manifest.json
    kernel_adapter.py  RustKernel: KernelPort over the Rust extension
    env_adapter.py     HighwayEnvAdapter: EnvPort over gymnasium
    actsec_store.py    timeline -> CSV; 14-day rotation
  bank/
    simsec_bank.py     base: deposit/withdraw, balance_now/balance_past
    actsec_bank.py     env-side records: decide / step / collide / reset
  api/
    frames.py          TickResult -> ActivityFrame, top-K
    ws_server.py       WebSocket broadcast on :8766
    cli.py             every entry point
  service/
    graph_builder.py   feather → CSR, node/edge policy, manifest
    retina.py          INVENTED  pixels → photoreceptor currents
    motor.py           INVENTED  DN rates → action
    reward.py          INVENTED  collision → aversive deposits
    calibration.py     syn_gain sweep, silent/saturated/alive verdict
    fly_runner.py      the closed loop
  api/
    ws_server.py       ActivityFrame broadcast on :8766
    cli.py             entry points
ui/overlay/            drop-ins for the forked template
```

## 4. Kernel design

The graph has 25.5M edges, but at biological rates only a few hundred of
166,700 neurons spike per millisecond. A step therefore **scatters the
outgoing weights of just the spikers** (~500 × 153 ≈ 77k float adds) instead of
multiplying a 25M-entry matrix. The CSR is keyed by *presynaptic* row so one
spiking neuron's targets are a single contiguous run.

Consequences: substrate is ~205 MB resident, per-step cost is three linear
passes over 166k floats plus a small sparse scatter, and the full connectome
runs faster than realtime on CPU. No GPU — this machine has Intel Iris Xe, so
there is no CUDA path; 16 cores via rayon is sufficient.

The scatter stays **serial by design**. Parallelising it needs atomics or
16 × 667 KB thread-local buffers whose reduction costs more than the scatter.
Only the per-neuron passes are rayon-parallel.

```
Kernel.step()                 one simstep = 1 simulated ms
  decay i_syn                 parallel
  scatter spikers → i_syn     serial, event-driven
  integrate v, honour refrac  parallel
  threshold → next spike list parallel, chunk-local then concatenated
  clear ext                   external input never persists
```

## 5. Procedures

Contracts only. Bodies are implementation detail.

### repo/

```
FeatherRepo.probe_schema()        -> dict[str, list[str]]
    Real column names of the 3 tables. RUN BEFORE TRUSTING build.
FeatherRepo.read_annotations()    -> NodeTable
FeatherRepo.read_edges()          -> (pre, post, weight) arrays
FeatherRepo.read_neurotransmitters() -> Series[bodyId -> nt]

GraphRepo.save(graph, nodes, manifest) -> None
GraphRepo.load()                  -> (GraphArrays, NodeTable, Manifest)
    Raises if nodes row count disagrees with graph N.

KernelPort.inject(indices, currents) -> None      additive, one simstep only
KernelPort.run(n_steps)              -> None      GIL released
KernelPort.drain_spike_counts()      -> ndarray   reads AND zeroes the window
KernelPort.peek_spike_counts()       -> ndarray   non-consuming, for the UI
KernelPort.reset(seed, jitter)       -> None

EnvPort.reset(seed)   -> Observation
EnvPort.step(action)  -> StepResult(obs, reward, terminated, truncated, info)
EnvPort.render()      -> ndarray | None
```

### bank/ — see [ACTSEC.md](ACTSEC.md)

```
Simsec_bank.deposit_signal(exec_simsec, subject_id, exec_type, detail) -> bool
Simsec_bank.withdraw_signal(simsec, subject_id?, exec_type?) -> list[futures]
    Caller MUST execute what it withdraws (信賴原則).
Simsec_bank.cancel_signal(simsec, subject_id?, exec_type?)   -> list[futures]
    Into balance_cancel, never balance_past — unexecuted is not executed.
Simsec_bank.isClearWithdrawn(simsec) -> bool
Simsec_bank.pending_count()          -> int
Simsec_bank.get_balanceAll()         -> DataFrame

Actsec_bank.record_decide(simsec, action, rates, window_ms)  -> None
Actsec_bank.record_step(simsec, speed, reward, action)       -> None
Actsec_bank.record_collide(simsec, episode, speed)           -> None
Actsec_bank.record_reset(simsec, episode, reason)            -> None
Actsec_bank.record_mismatch(simsec, subject_id, detail)      -> None
    Stores what the caller passes. The bank does not verify anything.
Actsec_bank.read_actsec()        -> list[ActsecRow]   read-only
Actsec_bank.episode_summary()    -> dict[str, dict[str, int]]
```

### service/

```
GraphBuilder.build(save=True) -> GraphManifest
    feather → signed CSR → graph.npz + nodes.parquet + manifest.json.
    Node policy: superclass present and not glia, uncertain 'tbc' kept.
    Edge policy: all released edges among kept nodes, no threshold, autapses
    kept. Sign from the PREsynaptic neuron's NT; unknown/modulatory → 0.
    Synthesises nothing; the manifest counts what it dropped.

RetinaMap(nodes, cfg)                              INVENTED
    Bind R1-R6 somata to grid pixels by PCA rank. Raises if nothing matches.
RetinaMap.on_frame(gray_stack) -> (indices, currents)
    Luminance + inter-frame motion. A black static frame injects zero, and
    the motion term is suppressed on a cold stack (question 6).

MotorDecoder(nodes, cfg)                           INVENTED
    Split the steering type across the midline. Raises if not bilateral.
MotorDecoder.decode(counts, window_ms) -> (FlyAction, MotorRates)
    tanh-saturated into HighwayEnv's [-1,1] box, ordered [throttle, steering].
    A silent brain eases off; it never issues a command.

AversiveSignal(nodes, cfg, dt_ms)                  INVENTED
AversiveSignal.on_collision(simsec) -> None    opens/restarts the window
AversiveSignal.apply(kernel)        -> bool    injects one simstep's current
AversiveSignal.tick(n_steps)        -> None    counts the window down
    Injects only; advancing the kernel is the runner's job, so "every
    simstep" holds structurally rather than by call-order luck.

calibration.verdict_for(mean_rate_hz) -> SILENT | SATURATED | ALIVE
calibration.measure(kernel, n_steps, dt_ms) -> GainResult
    Discards warmup; the opening volley is not steady-state behaviour.
calibration.alive_band(results) -> (lo, hi) | None
    None is a legitimate answer: no usable operating point was found.

FlyRunner(kernel, env, nodes, cfg, bank?)
FlyRunner.tick() -> TickResult      one env action = steps_per_action simsecs
FlyRunner.run(n_actions) -> list[TickResult]
FlyRunner.record_anomaly(simsec, detail) -> None
FlyRunner.provenance() / summary() / timeline()
```

### api/

```
Broadcaster.start() / stop()       background thread; ws://127.0.0.1:8766
Broadcaster.send(frame) -> bool    thread-safe; drops, never blocks.
    Returns False with no clients, and skips serialising the ~2 MB payload.

build_activity_frame(tick, body_ids, top_k, ...) -> ActivityFrame
    Top-K active cells only; all ~166k values would be ~2 MB per frame, i.e.
    10 MB/s at 5 Hz. Values are normalised PER FRAME, so brightness is
    relative activity and `peakRateHz` carries the absolute scale - the UI
    has to say so.
encode_jpeg(rgb, quality) -> str | None    None in, None out; no fake image.

cli: probe-schema | build-graph | bench | calibrate | run | export-actsec
```

## 6. One tick

```
FlyRunner.tick():
    simsec     = round(kernel.time_ms)          the kernel owns the clock
    obs        -> retina.on_frame               -> kernel.inject
    _advance(steps_per_action)                  fast or slow path, see §8.5
    counts     = kernel.drain_spike_counts()
    action     = motor.decode(counts)           -> actsec.record_decide
    result     = env.step(action)               -> actsec.record_step
    if crashed: actsec.record_collide; reward.on_collision(simsec)
    if done:    actsec.record_reset; env.reset  brain state PERSISTS
    -> TickResult                               api/ turns this into a frame
```

`simsec` is read from `kernel.time_ms`, not counted locally: the kernel is the
only thing that actually advanced simulated time, so if the two ever disagree
it is right and we are wrong.

The runner decides what counts as an anomaly and calls `record_mismatch`
itself — the bank performs no checks of its own.

An episode boundary is an environment event, not a brain event — the kernel is
not reset across episodes.

## 7. Open questions

1. ~~**Column names.**~~ Resolved 2026-11-28; 3 of 8 guesses were wrong. See
   [plan 0002](plan/0002-first-real-run.md) finding 1.
2. ~~**Cell-type vocabulary.**~~ Resolved. Photoreceptors are a *single* type
   `R1-R6`, not six. `DNp20` / `DNpe017` / `PPL101` exist with 2 cells each,
   bilateral. Finding 2.
3. **`syn_gain`** — still open, and now known to be only half the problem:
   the operating point is **2-dimensional** in (`i_bias`, `syn_gain`). With
   `i_bias = 0` nothing downstream of the retina fires at any gain, because
   photoreceptors are inhibitory and there is no tonic activity to suppress.
   Finding 6.
4. **Does the net stay stable at all?** Partially answered. There is a region
   with 44–99% of cells active at 18–65 Hz, and recurrent inhibition does bite.
   But 18–65 Hz is far above a fly's few-Hz mean, so no *biologically*
   plausible operating point has been found yet.
7. **The retina has no retinotopy.** Only 13 of 3,377 photoreceptors have a
   soma position, so `RetinaMap`'s PCA binding yields 0.002 pixel coverage — a
   functionally blind fly, with no error raised. Fix available and better than
   the original design: bind via the `assignedOlHex1/2` coordinate of each
   photoreceptor's *postsynaptic* lamina partner. See plan 0002.
## 8. Resolved

5. ~~**Sustaining the aversive window.**~~ **Settled at stage D.**
   `FlyRunner._advance` takes one of two paths. Window closed: a single
   `run(n)`, one FFI crossing per action, loop entirely in Rust. Window open:
   `n_steps` iterations of inject → `run(1)` → `tick(1)`, because `run(n)`
   gives Python no chance to re-inject and the kernel clears `ext` every step.
   Cost is 200 FFI crossings instead of 1, paid only during the 200 ms window,
   and only to make the window actually last 200 ms rather than degenerate
   into a single-step impulse. `AversiveSignal` injects but never advances the
   kernel, so "every simstep" is structural, not a function of call order.
6. ~~**Spurious motion on every reset.**~~ **Fixed at stage D.**
   `RetinaMap._motion` returns zeros when the preceding frame is entirely
   zero, which is exactly the cold-stack case highway-env leaves after a
   reset. A genuinely black scene takes the same path, where zero motion is
   also the correct answer.
