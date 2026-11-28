# ui/ — browser workbench

A fork of [`cobanov/fly-connectome-template`](https://github.com/cobanov/fly-connectome-template),
cloned into `ui/app/` (gitignored). `ui/overlay/` holds only the files we add or
replace, so the template can be re-pulled without conflicting in files we never
touched.

## Setting it up

```bash
# 1. clone the template - note core.autocrlf=false, see the gotcha below
git -c core.autocrlf=false -c core.eol=lf clone --depth 1 \
    https://github.com/cobanov/fly-connectome-template.git ui/app

# 2. apply our overlay
cp -r ui/overlay/src/. ui/app/src/
#    and import the extra stylesheet
sed -i "s|import './style.css';|import './style.css';\nimport './flylight.css';|" \
    ui/app/src/main.tsx

# 3. install and verify
cd ui/app && npm ci && npm run build && npm test && npm run check:assets
```

Then from the repo root, `python start.py` brings up both the worker and the UI.

### Gotcha: `core.autocrlf` silently breaks the asset checksums

A plain `git clone` on Windows with `core.autocrlf=true` (your global setting)
rewrites `public/data/flybody/model.json`'s line endings, changing its bytes and
failing `npm run check:assets`:

```
Asset checksum mismatch: flybody/model.json
```

`model.bin` is binary so git leaves it alone — only the JSON is affected. That
check exists to prove the anatomical assets are unmodified, so a false mismatch
is worth avoiding: clone with `-c core.autocrlf=false`.

## Ports

| | |
|---|---|
| **5173** | the UI. **Open this in a browser.** |
| **8766** | the raw WebSocket data stream from the Python worker |

Visiting 8766 in a browser gives
`invalid Connection header: keep-alive` — it is a WebSocket endpoint, not a web
page. That is expected.

## What we change

| File | Why |
|---|---|
| `src/lib/flyStream.ts` | **new** — reconnecting WebSocket client; emits the template's own `ActivityFrame` |
| `src/components/Environment.tsx` | **replaced** — the template's designated swap point. HighwayEnv frame + motor telemetry |
| `src/App.tsx` | **replaced** — prefers a live frame over the replay frame; disables the local clock while streaming |
| `src/flylight.css` | **new** — styling for the above |

`BrainScene.tsx`, `FlyScene.tsx`, `lib/atlas.ts`, `lib/replay.ts` and
`Attribution.tsx` are **untouched**.

## The frame contract

This is the thing to get right, and the thing I originally got wrong. The
template's `src/lib/replay.ts` defines:

```ts
export type ActivityFrame = { time: number; values: [number, number][] };
```

Two traps:

1. `values` is an array of **`[bodyId, value]` pairs**, not two parallel arrays.
2. `time` is in **seconds**, not milliseconds or simsec. `App.tsx`'s clock and
   slider both work in seconds.

`flylight/types/activity.py` emits exactly this, plus extra keys
(`telemetry`, `provenance`, `envFrame`, `peakRateHz`, `activeCells`,
`windowMs`). The live path does not go through `parseReplay`, and `BrainScene`
reads only `time` and `values`, so the extras are safe.
`test_frame_serialises_to_the_typescript_contract` pins the key set.

## How the live frame reaches BrainScene

The template is replay-driven: `App.tsx` runs its own rAF clock and calls
`frameAt(replay, time)`. `BrainScene` already looks activity up **by body ID**,
which is exactly what we need — so it needs no change at all. `App.tsx` just
picks the source:

```ts
const frame = streaming ? restricted.frame : (replay ? frameAt(replay, time) : null)
```

While streaming, the local clock and playback controls are disabled: the worker
owns the clock, and running ours too would make the displayed time disagree
with the frames being drawn.

### Body IDs outside the atlas

The graph has 166,700 neurons; the bundled atlas draws 124,289 somata (optic,
central and descending only). `restrictToAtlas()` filters the rest out and
returns a count, which `App.tsx` displays — otherwise those IDs would silently
do nothing and the loss would be invisible.

## Two things the brain view cannot show

1. The atlas is **soma positions only** — cell bodies, not neurites, and no
   synaptic graph. A lit point means "this cell body's neuron fired", never
   "signal travelled along this path".
2. Brightness is **normalised per frame**, so it shows relative activity within
   a frame, not an absolute rate. The absolute scale is `peakRateHz`, which the
   model-status block displays.

## Licensing

Forking the template binds `ui/app/` to the **Cobanov Template Attribution
License 1.0** — source-available, *not* OSI-approved. Required:

- Credit in both the web UI and the repo README.
- `Attribution.tsx` stays mounted in `App.tsx`. It may be restyled or moved to
  an About view one click away, but its links cannot be hidden or stripped.
- Modified versions must say so. **Ours is modified** — `App.tsx` and
  `Environment.tsx` are replaced, `flyStream.ts` and `flylight.css` added; the
  header of each says so.

Our sim code (`kernel/`, `flylight/`) is MIT. MaleCNS data is CC BY 4.0. See
[`/ATTRIBUTION.md`](../ATTRIBUTION.md).
