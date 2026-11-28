# Plan 0002 — Toolchain, connectome, first real measurements

Status: **in progress** — kernel built, graph built, calibration started
Created: 2026-11-28
Follows: [0001](0001-restructure-and-scaffold.md) (complete)

## Done

- [x] Rust 1.100.1 via `winget install Rustlang.Rustup`.
- [x] `rust-toolchain.toml` pins `stable-x86_64-pc-windows-gnu`. The default
      **msvc** toolchain cannot link here: there are no Visual Studio C++ build
      tools, and `rustc` picks up Git's `link` utility instead of MSVC's
      `link.exe`. The gnu target ships its own linker.
- [x] `kernel/pyproject.toml` needed `dynamic = ["version"]` — maturin refuses
      to build without version info, and Cargo.toml stays the single source.
- [x] Four `numpy` 0.22 API fixes: `PyArray1::from_slice` → `from_slice_bound`.
- [x] `maturin develop --release` → `flylight_kernel` installed in `fly6`.
      Needs `PYO3_PYTHON` and `CONDA_PREFIX` set; recorded in
      `.claude/suggested_py_env.md`.
- [x] Downloaded the three MaleCNS v1.0 files (1.05 GB). SHA-256s are in
      `data/derived/manifest.json`.
- [x] `probe-schema` run; `build-graph` run; `bench` and `calibrate` run.

## Measurements

### The graph reproduces doomfly exactly

| | ours | doomfly |
|---|---|---|
| neurons | **166,700** | 166,700 |
| directed edges | **25,582,938** | 25,582,938 |

Independent agreement to the digit, from the node/edge policy alone. Substrate
195.8 MB resident; build 113 s.

### Kernel throughput, full graph

| configuration | ms/step | realtime |
|---|---|---|
| rayon, 3 parallel ops/step | 7.283 | 0.1× |
| serial | 0.169 | 5.9× |
| serial + jittered reset (subnormals) | 27.126 | 0.04× |
| **serial + denormal guard** | **0.251** | **4.0×** |

## Findings

### 1. Schema: 3 of 8 guessed column names were wrong

`bodyId_pre` → `body_pre`, `bodyId_post` → `body_post`, and the
neurotransmitter table's join key is `body`, **not** `bodyId` like the
annotation table's. Two tables, two names for the same thing; they no longer
share a constant. `weight` is `int64`, and `somaLocation` is
`list<item: int64>` as assumed.

### 2. Cell-type vocabulary: photoreceptors are ONE type, not six

`R1`…`R6` match **nothing**. MaleCNS records the outer photoreceptors as a
single type `R1-R6` with 3,377 cells. `DNp20`, `DNpe017` and `PPL101` all
exist, with exactly 2 cells each, splitting 1 left / 1 right — so the motor
decoder's bilateral requirement is satisfied by the real data.

Cross-check against doomfly: it reports 3,335 R1-R6 inputs and **811** R8
inputs. We count `R8p` + `R8y` = 330 + 481 = **811** exactly, so doomfly used
only the spectrally-identified subtypes and excluded `R8d` / `R8_unclear`.
`RetinaConfig.color_types` now matches.

### 3. Rayon made the kernel 43× slower

The giveaway was a 760× cost jump between N=1,000 (serial path) and N=10,000
(parallel path) for 10× the data. At a 1 ms timestep, fork/join plus per-chunk
`Vec` allocation dwarfs three linear passes over ~167k f32. Rayon removed
entirely; the reasoning and numbers are in a comment at the top of `lib.rs` so
nobody reintroduces it.

### 4. Subnormal floats: a quiet network ran 108× slower than a busy one

`v` and `i_syn` decay geometrically toward zero and enter the subnormal range
(< ~1.18e-38) after a couple of thousand steps, where x86 arithmetic takes a
~100× penalty. A jittered reset alone took 0.186 → 27.126 ms/step **with zero
spikes**. `DENORMAL_GUARD = 1e-30` snaps near-rest values to rest.

This is the exact opposite of what an event-driven design should do — idle
regions should be free. `decay_does_not_leave_subnormal_values` is a
performance regression test wearing a correctness disguise: subnormals give the
*right* answer, slowly, so only an explicit check catches it.

### 5. Histamine: the retina was electrically disconnected from the brain

All 3,377 `R1-R6` cells are **histaminergic**, and `histamine` had been
classified as modulatory → sign 0 → **all 14,785 of their outgoing edges had
weight zero**.

*Drosophila* photoreceptors are histaminergic, and histamine here is **fast
ionotropic inhibition**: R1-R6 act on L1/L2/L3 through `ort` (HisCl2) and
`HisCl1`, both histamine-gated chloride channels. Light depolarises the
photoreceptor, which hyperpolarises the LMC — that sign inversion is how the
ON/OFF channels are built. It belongs in `INHIBITORY`.

Symptom before the fix: `syn_gain` swept across four orders of magnitude with
the mean rate pinned at 1.26 Hz and active fraction at exactly 0.020 =
3,377/166,700 — only the directly driven cells. After: inhibitory cells
51,371 → 59,262, and 89,723 previously dead edges carry signal.

Also added `UNKNOWN_NT = {"unclear", ...}`. 1.67 M rows are labelled `unclear`;
without listing it, every build warned about an "unrecognised" label and would
have drowned out a genuinely new one.

### 6. `calibrate` could not have worked, and the operating point is 2-D

`measure()` never injected anything, so a net with `i_bias = 0` is silent at
every gain — the sweep would have reported "silent" for all of them regardless.
It now takes a `drive` re-injected every step, and `calibrate` drives all 3,377
`R1-R6` cells by index (no soma position needed).

That exposed the real structure. With `i_bias = 0`, nothing downstream fires at
**any** `syn_gain`, because the photoreceptors are inhibitory and there is no
tonic activity for them to suppress — `v_rest = v_reset = 0` gives no
spontaneous firing. `syn_gain` only bites once a baseline exists:

| i_bias | syn_gain | mean Hz | active | verdict |
|---|---|---|---|---|
| 0.00 | 0.001 | 1.28 | 0.020 | driven cells only |
| 0.00 | 0.05 | 1.28 | 0.020 | driven cells only |
| 1.05 | 0.001 | 18.56 | 0.993 | alive |
| 1.05 | 0.05 | 25.67 | 0.789 | alive |
| 1.20 | 0.05 | 26.03 | 0.444 | alive |
| 2.00 | 0.001 | 65.25 | 1.000 | saturated |

`i_bias` must exceed `v_thresh` (1.0) for tonic firing. Recurrent inhibition
does bite: at `i_bias = 1.2`, raising the gain drops the active fraction from
99.9% to 44.4%.

**Not yet a usable operating point.** 18–65 Hz is far above a fly's few-Hz
mean, so the "alive" band here is my threshold being generous, not biology
being matched. A finer search just above `i_bias = 1.0` is the next step.

## Blocker: the retina has no retinotopy

`RetinaMap` derives pixel binding from soma positions, and **only 13 of 3,377**
`R1-R6` cells have one — photoreceptor somata sit in the retina, outside the
imaged volume. Pixel coverage is 0.002, i.e. a functionally blind fly, and the
loop would run without ever erroring.

`assignedOlHex1/2` — the ommatidial hex coordinates, which would be the *real*
retinotopy rather than my PCA proxy — are also null for `R1-R6`. But 23,720
cells do carry them, including the columnar lamina/medulla types at ~1,767 each
(L1, L2, L5, Mi1, Tm1, …), which is about one per ommatidium.

So the fix is available and is better than the original design: take each
photoreceptor's retinotopic position from the hex coordinate of its
**postsynaptic** partner. The lamina cartridge a photoreceptor projects into
*is* its retinotopic location. This needs the edge table, which we now have.

This is a real design change to `service/retina.py`, so it is proposed rather
than applied.

## Next

- [ ] Rewrite `RetinaMap` to bind via postsynaptic hex coordinates.
- [ ] Fine 2-D sweep of (`i_bias`, `syn_gain`) for a few-Hz mean rate.
- [ ] First closed-loop `run` once the retina actually sees.
