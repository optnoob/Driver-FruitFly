# Plan 0001 — Restructure into layers, add actsec accounting

Status: **DONE** — all of A–F complete, 2026-11-28
Created: 2026-11-27
Supersedes: the flat `sim/` scaffold from the first pass

## Decisions taken

| Question | Answer |
|---|---|
| Scope of this pass | A–B only, so the bank API can be reviewed before `service/` is written against it |
| Package root | `flylight/` package |
| Interpreter | `fly6` — conda clone of `rag`, Python 3.12.9. See `.claude/suggested_py_env.md` |
| Number of accounts | **One.** Brain-side `FlySimsec_bank` (`inject` / `aversive` / `readout`) dropped on 2026-11-28; only env action records are wanted |
| Verification | **None in the bank** (2026-11-28). No `verify_align`; the bank records, the runner judges |

## Goal

Move the existing flat scaffold into the layering required by CLAUDE.md §3,
and account for every action through a ported `Simsec_bank`.

## Why

The first pass put config, IO, business logic and transport in one flat `sim/`
package. That breaks §3 on three counts: `pyarrow` and `gymnasium` types reach
business logic, `loop.py` mixes orchestration with transport, and `print()` is
used throughout against §2 on structured logging.

## Migration map

| Current | Becomes | Note |
|---|---|---|
| `sim/config.py` | `flylight/types/config.py` | split dataclasses out of path constants |
| `sim/inspect_data.py` | `repo/feather_repo.py::probe_schema` + `api/cli.py` | probe becomes a method, not a script |
| `sim/build_graph.py` | `repo/feather_repo.py` + `service/graph_builder.py` | pyarrow confined to repo |
| `sim/retina.py` | `service/retina.py` | drop the pandas-in-signature |
| `sim/motor.py` | `service/motor.py` | returns a typed `FlyAction` |
| `sim/reward.py` | `service/reward.py` | owns its own window countdown; see open question 5 |
| `sim/stream.py` | `api/ws_server.py` | `build_frame` → `build_activity_frame` |
| `sim/loop.py` | `service/fly_runner.py` + `api/cli.py` | orchestration vs. entry point |
| `tests/test_interfaces.py` | `tests/` split per layer | keep all 21 assertions |
| — | `flylight/types/*`, `flylight/repo/*`, `flylight/bank/*` | new |

`kernel/` and `ui/` are unaffected.

## Steps

### A. Types and layout
- [x] A1 `flylight/types/actions.py` — exec_type enums, `FlyAction`,
      `MotorRates`, `ActsecRow`. Imports nothing from other layers.
      `config`/`connectome`/`activity` deferred to C–D, which is where they are
      first needed (§1.3).
- [x] A2 `pyproject.toml` at root: package discovery, ruff, mypy strict.
- [x] A3 loguru only; no `print()` in `flylight/` (§2).

### B. Bank — done before service, so service is written against it
- [x] B1 `bank/simsec_bank.py` — ported; original Chinese annotations kept;
      `balance_cancel`, strict types, loguru. `transfer()` stays
      `NotImplementedError`. Five deliberate divergences listed in the module
      docstring.
- [x] ~~B2 `bank/fly_simsec_bank.py`~~ — **dropped 2026-11-28.** Written, then
      removed at the user's request: only env action records are wanted, not
      brain-side rights. Consequence tracked as open question 5.
- [x] B3 `bank/actsec_bank.py` — `decide` / `step` / `collide` / `reset` /
      `mismatch`, `read_actsec`, `episode_summary`. No `verify_align`.
- [x] B4 `tests/test_bank.py` — 31 tests.

### B results

```
ruff check flylight tests   All checks passed
mypy flylight (strict)      Success: no issues found in 6 source files
pytest tests/test_bank.py   31 passed
```

Largest file 177 lines, well inside the 500-line limit (§2).

Three findings, all now asserted:

1. `isClearWithdrawn` had a path in the original that fell through to `None`
   (simsec registered, emptied, but an earlier simsec still owed). Now returns
   `False` explicitly — `test_skipped_simsec_is_detected`.
2. `cancel_signal` must not write into `balance_past`. A cancelled right is not
   an executed one, and merging them would make `read_actsec`'s timeline lie —
   `test_cancel_does_not_land_in_past`.
3. `record_mismatch` must deep-copy its `detail`, or a caller mutating its own
   dict afterwards rewrites a record already written —
   `test_mismatch_detail_is_copied_not_aliased`.

Removed with `verify_align`: `Simsec_bank.has_executed()`, which existed only
to express that method's predicates. Deciding what counts as an anomaly is now
`service/fly_runner.py`'s job (step D6).

### C. Repo adapters
- [x] C0 Types C depends on, deferred from A1: `types/config.py` (paths + all
      config dataclasses), `types/connectome.py` (`GraphArrays`, `NodeTable`,
      `NeuronGroup`, `GraphManifest`), `types/ports.py` (`KernelPort`,
      `EnvPort`, `StepResult`). Plus `flylight/log.py` — see C results.
- [x] C1 `repo/feather_repo.py` — the only `pyarrow` importer; `probe_schema`
      reports real column names and suggests near-matches for wrong guesses.
- [x] C2 `repo/graph_repo.py` — save/load `graph.npz`, `nodes.parquet`,
      `manifest.json`; raises when node count disagrees with graph N.
- [x] C3 `repo/kernel_adapter.py` — `RustKernel` over the extension module, so
      `service/` never imports it. Untested against real Rust (no toolchain);
      a `FakeKernel` in `tests/test_repo.py` satisfies `KernelPort` so stage D
      is testable regardless.
- [x] C4 `repo/env_adapter.py` — `HighwayEnvAdapter`; `GrayscaleObservation`
      (128×64, stack 4), `ContinuousAction`. Smoke-tested against real
      highway-env 1.12.1.
- [x] C5 `repo/actsec_store.py` — timeline → CSV, 14-day rotation,
      `flush_timeline` / `rotate` seam for a later SQL backend.

### C results

```
ruff check flylight tests   All checks passed
mypy flylight (strict)      Success: no issues found in 17 source files
pytest tests/               86 passed   (excl. legacy tests/test_interfaces.py)
```

Largest file 251 lines (`feather_repo.py`), inside the 500-line limit (§2).

**Environment repair.** The `fly6` conda clone had silently downgraded numpy
2.3.5 → 1.26.4, because `rag`'s numpy was pip-installed and `conda create
--clone` restored the conda-recorded version instead. pandas 2.3.3 and scipy
1.18.1 are built against numpy 2.x, so `import pandas` failed outright. Pinned
back to `numpy==2.3.5`. This was not caused by installing gymnasium.

**Findings while validating C4, both now documented in the adapter docstring:**

1. `GrayscaleObservation` builds its own offscreen `EnvViewer`, so
   `SDL_VIDEODRIVER=dummy` makes every observation all-zero **with no error**.
   Headless runs and CI must not set it. (My own diagnostic set it, which is
   how this surfaced.)
2. The frame stack is zeroed on *every* `reset()`, leaving `[0, 0, 0, 254]`.
   The retina's motion channel will therefore see a full-brightness fake
   transient on the first step of each episode — open question 6, to fix in
   `service/retina.py`.

**`flylight/log.py` added, not in the original plan.** loguru puts
`logger.info("event", k=v)` kwargs into `record["extra"]`, but its *default
sink format does not print them*. Every structured log call written in B and C
was therefore discarding its fields silently. `configure()` installs a sink
that renders `extra` (or `serialize=True` for JSON); `tests/test_log.py`
asserts the fields actually reach the output. A3 claimed compliance with §2 on
the strength of "no `print()`", which was necessary but not sufficient.

### D. Service
- [x] D1 `service/graph_builder.py` — node/edge policy, NT signing, manifest
      with SHA-256s and drop counts. Tested through a stub `FeatherRepo`.
- [x] D2 `service/retina.py` — retyped onto `NodeTable`/`NeuronGroup`; fixes
      open question 6.
- [x] D3 `service/motor.py` — returns a validated `FlyAction` + `MotorRates`.
- [x] D4 `service/reward.py` — owns the window countdown; injects only, never
      advances the kernel. Resolves open question 5 with the runner.
- [x] D5 `service/calibration.py` — `verdict_for`, `measure`, `alive_band`.
- [x] D6 `service/fly_runner.py` — the tick in ARCHITECTURE.md §6.

### D results

```
ruff check flylight tests   All checks passed
mypy flylight (strict)      Success: no issues found in 23 source files
pytest tests/               169 passed
```

Largest file 189 lines (`fly_runner.py`), inside the 500-line limit (§2).

**Open question 5 settled — sustaining the aversive window.**
`FlyRunner._advance` has two paths: one `run(n)` when the window is closed
(one FFI crossing per action, loop stays in Rust), and `n_steps` iterations of
inject → `run(1)` → `tick(1)` while it is open. 200 crossings instead of 1,
paid only during the window, and only to stop the 200 ms signal degenerating
into a one-step impulse. `AversiveSignal` deliberately cannot advance the
kernel, so the per-step guarantee is structural rather than a consequence of
call order. `test_open_window_injects_every_simstep` asserts 11 injections
(1 retina + 10 aversive) on the tick after a collision.

**Open question 6 fixed — spurious motion on reset.** `RetinaMap._motion`
returns zeros when the preceding frame is entirely zero, which is exactly
highway-env's post-reset cold stack. A genuinely black scene takes the same
path, where zero is also correct.
`test_cold_frame_stack_produces_no_fake_motion` asserts a cold stack and a
warm one with the same newest frame produce identical currents.

Two smaller decisions worth recording:

1. `simsec` is read from `kernel.time_ms`, not counted locally. The kernel is
   the only thing that actually advanced simulated time, so it is the clock.
2. A silent brain yields `throttle = tanh(-bias/scale) ≈ -0.24` — easing off.
   `FlyAction.coast()` is `(0, 0)` and is *not* what silence produces; the
   test asserts `-0.5 < throttle < 0`.

All of D is validated through `KernelPort` / `EnvPort` fakes: no Rust
toolchain, no connectome download, no gymnasium.

### E. API
- [x] E0 `types/activity.py` — `ActivityFrame`, `Telemetry` (deferred from A1).
- [x] E1 `api/ws_server.py` — broadcast, drop-don't-block;
      `api/frames.py` — `TickResult` → `ActivityFrame`, top-K.
- [x] E2 `api/cli.py` — `probe-schema | build-graph | bench | calibrate | run |
      export-actsec`.

### E results

```
ruff check flylight tests   All checks passed
mypy flylight (strict)      Success: no issues found in 28 source files
pytest tests/               194 passed
```

CLI error paths exercised for real: `probe-schema`, `bench`, `build-graph` all
exit 1 with a single actionable line rather than a traceback.

**One defect found and fixed.** `Broadcaster.stop()` used
`loop.call_soon_threadsafe(loop.stop)` while `_serve` awaited a bare
`asyncio.Future()`. That made `asyncio.run` raise `RuntimeError: Event loop
stopped before Future completed` inside the background thread on every
shutdown — pytest surfaced it as `PytestUnhandledThreadExceptionWarning`, and
in production it would have been a stack trace on every Ctrl-C. Replaced with
an `asyncio.Event` the loop awaits, plus a `thread.join(timeout)` so `stop()`
does not return while the server is still up.

**Two lint rules scoped, both needing a judgement call (§5).** Recorded in
`pyproject.toml` with the reason:

- `T201` (no `print`) is ignored in `api/cli.py` only. A CLI's stdout *is* its
  product — the schema table and the calibration sweep are meant to be read by
  a person, and routing them through loguru would wreck the formatting. loguru
  is still used for diagnostics in the same file. §2's intent is "no `print()`
  as logging", which this does not violate.
- `N815` (no mixedCase attributes) is ignored in `types/activity.py` only.
  `ActivityFrame` / `Telemetry` field names are a cross-language contract with
  `ui/overlay/src/lib/flyStream.ts`; renaming them to snake_case would just
  move the mismatch into a serialisation shim.
  `test_frame_serialises_to_the_typescript_contract` pins the key set.

**Also fixed:** `probe-schema` told the user to "fix the column names above"
even when the tables were simply not downloaded and there were no column names
above. It now distinguishes absent tables from wrong guesses.

`TickResult` gained `actions` and `collisions` so `api/` can build a frame from
it alone, without reaching back into runner state (§3).

### F. Close out
- [x] F0 `git init` + baseline commit. The repo had **no version control**, so
      deleting `sim/` would have been unrecoverable (§5). `.gitignore` extended
      to exclude `*.egg-info/`, `.idea/`, `.mypy_cache/` and the Claude lock
      file, which the first `git add -A` had picked up.
- [x] F1 Deleted `sim/` (9 files) and `tests/test_interfaces.py` (21 tests).
      Verified first that every `sim/` module has a `flylight/` equivalent and
      that nothing outside that legacy test file imported it. Recoverable from
      commit `b106e1d`.
- [x] F2 `README.md` updated: status, layer table, and a getting-started
      section split by what each step actually needs (nothing / the 1.05 GB
      download / the Rust toolchain).
- [x] F3 Final: ruff clean, mypy strict clean on 28 files, **173 passed**.
- [x] F4 Plan complete.

### F results

```
ruff check flylight tests   All checks passed
mypy flylight (strict)      Success: no issues found in 28 source files
pytest tests/               173 passed
```

173 rather than 194 because the 21 legacy `sim/` tests went with `sim/`. Those
assertions were not lost: each was reimplemented against the layered tree in
`tests/test_service.py` during stage D.

Production code: 3,164 lines across `flylight/`, largest file 251 lines.

## Status: COMPLETE

All of A–F done. Every layer in CLAUDE.md §3 exists, each external SDK has
exactly one adapter, and the whole suite runs with no connectome download, no
Rust toolchain and no GPU.

## What this plan deliberately did not touch

- **The Rust kernel is never exercised.** `kernel_adapter` is validated only
  against a `FakeKernel`. `kernel/src/lib.rs` has not been compiled once.
- **Every `TODO(schema)` is still a guess.** The feather column names and the
  `R1`-`R6` / `DNp20` / `DNpe017` / `PPL101` vocabulary are unverified until
  `probe-schema` runs on the real download.
- **`syn_gain` is uncalibrated**, so the central question — whether this
  network has a usable operating point at all — remains open
  (ARCHITECTURE.md §7 question 4).
- **Plasticity** (`KC → MBON11`) is out of scope; v0 is the fixed-weight
  baseline.

## Next plan

0002: install the Rust toolchain, build the kernel, download the connectome,
run `probe-schema` and `build-graph`, then `calibrate`. That is the first point
at which this project can fail for a real reason rather than a missing file.

## Validation status

- B is fully validated — pure accounting, synthetic fixtures, no download.
- C is testable the same way once the adapters exist.
- D1 and every `TODO(schema)` cannot be validated until the 1.05 GB download.
- `gymnasium` / `highway-env` / `websockets` are not yet installed in `fly6`;
  C4 and E1 need them.
- The Rust toolchain is not installed, so `maturin develop` cannot run and C3
  can only be tested against a fake `KernelPort`.

## Next decision

Resume at C (repo adapters), or review the bank API first? `docs/ACTSEC.md` is
the review surface; `tests/test_bank.py` is the executable spec.

## Out of scope

- Plasticity / learning (`KC → MBON11`). v0 is the fixed-weight baseline; the
  aversive signal is visible but changes nothing.
- R8 colour input — a grayscale observation has no colour to give it.
- Toolchain install and the 1.05 GB download.
