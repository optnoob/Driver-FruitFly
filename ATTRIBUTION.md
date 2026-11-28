# Attribution

Three separate sets of terms apply to three parts of this repository. They do
not override each other.

## 1. Connectome data — CC BY 4.0

**MaleCNS v1.0**, adult male central nervous system (brain + ventral nerve
cord). Credit required:

> FlyEM / HHMI Janelia, University of Cambridge, MRC Laboratory of Molecular
> Biology, and Google Research.

- Project: https://male-cns.janelia.org/
- Paper: https://doi.org/10.1016/j.cell.2026.08.015

Rendered in the UI's provenance panel from `data/derived/manifest.json`, which
also records the SHA-256 of each source file and the exact node/edge policy
used to build the graph.

Nothing in `sim/build_graph.py` synthesises data. Neurons without a
neurotransmitter prediction get zero-weight edges rather than an assumed sign,
and somata without a measured position stay `NaN` and are skipped by the UI.

## 2. UI — Cobanov Template Attribution License 1.0

`ui/` is a **modified** fork of
[`cobanov/fly-connectome-template`](https://github.com/cobanov/fly-connectome-template)
by Mert Cobanov. This licence is **source-available and not OSI-approved**.

Obligations:

- Credit in **both** the web UI and this README:
  > Built with [fly-connectome-template](https://github.com/cobanov/fly-connectome-template)
  > by [Mert Cobanov](https://github.com/cobanov).
- The template's `Attribution.tsx` may be restyled or moved to an
  About/Credits view **one click** from the main UI. Its links may **not** be
  hidden or stripped.
- Modified versions must state that they are modified. **This is a modified
  version:** `Environment.tsx` and `BrainScene.tsx` are replaced, and
  `flyStream.ts` and `Provenance.tsx` are added, to drive the brain view from a
  live HighwayEnv loop instead of a JSON replay file.

Our own models, weights and sim code may stay private under this licence.

## 3. Our code — MIT

`kernel/` and `sim/` are original work, MIT licensed.

## Prior art this is built on

- [doomfly](https://github.com/nftechie/doomfly) (MIT) — the pattern for the
  closed loop: photoreceptor input, DNp20/DNpe017 motor readout, and a brief
  aversive current into PPL101 on damage. We reuse those cell-type choices so
  ours are traceable rather than arbitrary. No doomfly code is vendored.
- [awesome-fly](https://github.com/cobanov/awesome-fly) (CC0) — the survey that
  located every dataset and tool above.
- [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv) (MIT) — the
  environment.
