# ui/ — browser workbench

This is a **fork of [`cobanov/fly-connectome-template`](https://github.com/cobanov/fly-connectome-template)**.
The template is not vendored here; `overlay/` holds only the files we add or
replace, so the fork can be re-pulled without a merge conflict in files we
never touched.

## Setting it up

```bash
# 1. Create your repo from the template on GitHub ("Use this template"),
#    then clone it into ui/app:
git clone https://github.com/<you>/<your-fork>.git ui/app

# 2. Copy our files over it
cp -r ui/overlay/src/* ui/app/src/

# 3. Install and run (needs Node >= 22.18; you have 24.19)
cd ui/app && npm ci && npm run dev
```

Then start the Python side in another shell:

```bash
python -I sim/loop.py
```

The UI connects to `ws://127.0.0.1:8766` on load. With no Python worker running
it shows anatomy only and says so — it must never invent activity, which is the
template's own rule and the right one.

## What we change

| File | Why |
|---|---|
| `src/lib/flyStream.ts` | **new** — reconnecting WebSocket client, `ActivityFrame` adapter |
| `src/components/Environment.tsx` | the template's designated swap point: our HighwayEnv view + telemetry |
| `src/components/BrainScene.tsx` | one-line change: take frames from `useFlyStream()` instead of the replay file |
| `src/components/Provenance.tsx` | **new** — renders the `invented` block, so the caveats are on screen |

`src/components/Attribution.tsx` is **left alone**. See licensing below.

## BrainScene change

The template's `BrainScene` already consumes an `ActivityFrame` keyed by
MaleCNS body ID. `flyStream.ts` emits that exact shape, so the edit is just
swapping the source:

```diff
- const frame = useReplayFrame(replay, clock)
+ const { frame } = useFlyStream()
```

Keep the template's validator in place — it catches unknown and duplicate body
IDs and out-of-order timestamps. It checks **format, not scientific
correctness**.

## Two things the brain view cannot show

1. The bundled anatomy is **soma positions only** — cell bodies, not neurite
   branches, and no synaptic graph. A lit point means "this cell body's neuron
   fired", never "signal travelled along this path". Our `build_graph.py`
   derives positions from the same annotations, so the two agree.
2. Brightness is **normalised per frame** (see `build_frame` in `sim/stream.py`),
   so it shows relative activity within a frame, not an absolute firing rate.
   The absolute peak is in `peakRateHz` and should be displayed next to the
   scene.

## Licensing

Forking the template binds this directory to the **Cobanov Template
Attribution License 1.0** — source-available, *not* OSI-approved. Required:

- Credit in both the web UI and the repo README: *"Built with
  fly-connectome-template by Mert Cobanov"*, with links.
- `Attribution.tsx` may be restyled or moved to an About/Credits view one click
  from the main UI. Its links **cannot** be hidden or stripped.
- Modified versions must state that they are modified.

Our sim code (`kernel/`, `sim/`) is separate and MIT. MaleCNS data stays
CC BY 4.0. See `/ATTRIBUTION.md` at the repo root.
