# FruitFlyLight

A *Drosophila* MaleCNS v1.0 connectome, simulated as leaky integrate-and-fire
neurons in a Rust kernel, driving a car in Farama's
[HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv), streamed live to
a browser workbench.

**Status: all five layers built and green (173 tests).** See
[`docs/plan/0001`](docs/plan/0001-restructure-and-scaffold.md) (complete).
The connectome is not downloaded and the Rust toolchain is not installed, so
nothing end-to-end runs yet. Every column name in `repo/feather_repo.py` is a
guess marked `TODO(schema)` until `probe-schema` runs against the real files.

## What this is not

Only the **wiring** comes from the fly. The LIF dynamics, the pixel-to-
photoreceptor mapping, the descending-neuron-to-steering decoder and the
artificial reward are all our engineering choices, labelled `INVENTED` in the
code and shown as such in the UI.

This project cannot demonstrate that a fly can drive, or learn to.
[doomfly](https://github.com/nftechie/doomfly) — the closest prior art — states
that its own v6 learning candidate **failed** its visual, conditioning and
survival checks. Treat any apparent competence here as a bug until proven
otherwise.

## Layout

Layered per CLAUDE.md §3; imports flow downward only.

```
start.py start.cmd   one-click launcher: preflight + run
kernel/src/lib.rs    Rust: event-driven LIF over a CSR connectome
flylight/
  log.py             structured logging setup (cross-cutting)        [done]
  types/             dataclasses, enums, protocols   -> nothing      [done]
  bank/              action accounting (simsec)      -> types        [done]
  repo/              IO + SDK adapters               -> types        [done]
  service/           business logic                  -> types/repo/bank [done]
  api/               WebSocket + CLI                 -> types/service [done]
ui/overlay/src/      drop-ins for the forked template
docs/
  ARCHITECTURE.md    layers, procedure contracts, the tick
  ACTSEC.md          the Simsec_bank port: accounts, timeline, CSV
  plan/0001-*.md     execution plan and results
tests/
data/                gitignored; see data/sources.json
```

## Action accounting

Every action is recorded in an `Actsec_bank`, ported from `AnchorAS_env06` —
same `deposit_signal` / `withdraw_signal` / `balance_now` / `balance_past` API.
Here **1 simsec = 1 kernel step = 1 simulated millisecond**, so one env action
at `policy_hz = 5` spans 200 simsecs.

`Actsec_bank` records what the env layer did: `decide` / `step` / `collide` /
`reset` / `mismatch`. `read_actsec()` returns the whole timeline, read-only.
Upstream's brain-side account is deliberately not kept.

What the payloads buy over a plain log: every `decide` carries the descending-
neuron rates it was decoded from, so a suspicious trajectory traces back to the
spike window that produced it — which matters because the motor mapping is
invented — and every `reset` states that the brain state persisted across the
episode boundary rather than leaving it to be inferred.

The bank records; it does not judge. There is no verification inside it —
`record_mismatch` stores whatever the loop layer decides is an anomaly. Details
in [`docs/ACTSEC.md`](docs/ACTSEC.md).

## Why this design

**Event-driven, not a matvec.** The graph has ~166,700 neurons and ~25,582,938
edges, but at biological firing rates only a few hundred neurons spike per
millisecond. So a step scatters the outgoing weights of *just the spikers* —
roughly 500 × 153 ≈ 77k float adds — instead of multiplying a 25M-entry matrix.
That is why the full connectome runs faster than realtime on a CPU, with no
GPU: the substrate is ~205 MB resident, and the per-step cost is three linear
passes over 166k floats plus a small sparse scatter.

**Rust, not CUDA.** This machine has Intel Iris Xe integrated graphics, so
there is no CUDA path. 16 cores via rayon is plenty — see above.

## Getting it running

### One command

```bash
python start.py            # preflight, then run the loop (+ UI if set up)
python start.py --check    # preflight only, changes nothing
```

On Windows, `start.cmd` is a double-clickable wrapper.

Two ports: **open <http://localhost:5173>** for the UI. Port **8766** is the
raw WebSocket data stream — visiting it in a browser gives
`invalid Connection header: keep-alive`, which is expected; it is not a web
page. UI setup is in [`ui/README.md`](ui/README.md).

`start.py` is **stdlib only** and does not import `flylight`, so it runs under
any interpreter and tells you which one to use rather than dying on an
`ImportError`. It installs and downloads nothing — preflight reports what's
missing plus the exact command to fix it.

Read the warnings. Right now preflight correctly reports that the fly is
**blind** (13 of 3,377 photoreceptors bound) and that the default
`i_bias = 0` means nothing downstream of the retina fires at all. It will start
and show you a car driving; that is not the fly driving it. Try
`--i-bias 1.05`.

### Manual

Interpreter is `fly6`, a conda clone of `rag` (Python 3.12.9). The env's
`Scripts/` is not on PATH, so invoke modules rather than entry points — see
`.claude/suggested_py_env.md`.

```bash
PY=/c/Users/USER/miniconda3/envs/fly6/python.exe

# works today - no connectome, no Rust needed
"$PY" -m pytest tests/ -q               # 194 tests
"$PY" -m ruff check flylight tests
"$PY" -m mypy flylight                  # strict
"$PY" -m flylight.api.cli --help

# needs the 1.05 GB download (see data/sources.json)
"$PY" -m flylight.api.cli probe-schema  # confirm schema, fix TODO(schema)
"$PY" -m flylight.api.cli build-graph

# needs the Rust toolchain as well
winget install Rustlang.Rustup          # windows-gnu; no MSVC needed
cd kernel && maturin develop --release
"$PY" -m flylight.api.cli bench         # ms/step, realtime factor
"$PY" -m flylight.api.cli calibrate     # silent / saturated / alive?
"$PY" -m flylight.api.cli run           # live, streams to the UI
```

UI setup is in [`ui/README.md`](ui/README.md).

## The hard part

Step 4 is the project. A 25M-edge recurrent LIF network with an uncalibrated
`syn_gain` will either fall silent or saturate; finding the narrow band in
between is most of the work, and `--headless` prints a verdict of exactly that.
If no such band exists, that is the result, and it goes in this README.

## Open questions

Tracked in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#open-questions-to-settle-against-real-data).
The load-bearing one: whether MaleCNS's `type` vocabulary actually contains
literal `R1`–`R6`, `DNp20`, `DNpe017` and `PPL101`. If not, the retina, motor
and reward interfaces all need remapping.

## Licence and attribution

`kernel/` and `sim/` are MIT. `ui/` is a fork of
[`cobanov/fly-connectome-template`](https://github.com/cobanov/fly-connectome-template)
and carries the Cobanov Template Attribution License 1.0 — source-available,
not OSI-approved, with mandatory visible credit. Connectome data is CC BY 4.0.

See [`ATTRIBUTION.md`](ATTRIBUTION.md) for the full obligations.
