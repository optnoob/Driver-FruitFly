"""Turn the three MaleCNS feather tables into a CSR graph the kernel can load.

Offline, run once:

    python -I sim/inspect_data.py     # confirm the schema first
    python -I sim/build_graph.py

Outputs data/derived/{graph.npz, nodes.parquet, manifest.json}.

Policy follows doomfly's, so the two are comparable:
  nodes  — every annotated entry with a superclass, including uncertain 'tbc';
           glia dropped. No requirement to be traced or typed.
  edges  — all released edges among kept nodes. No weight threshold, no
           removal of self-connections (autapses were not excluded upstream).

Nothing is synthesised. A neuron with no neurotransmitter prediction gets
zero-weight outgoing edges rather than an assumed sign, and the manifest
records how many.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.feather as feather
from scipy.sparse import coo_matrix

from config import (
    ANNOTATIONS_FEATHER,
    DERIVED,
    EDGES_FEATHER,
    EXCITATORY,
    GRAPH_NPZ,
    INHIBITORY,
    MANIFEST_JSON,
    MODULATORY,
    NEUROTRANSMITTERS_FEATHER,
    NODES_PARQUET,
)

# TODO(schema): every name below is a guess until inspect_data.py confirms it.
COL_PRE = "bodyId_pre"
COL_POST = "bodyId_post"
COL_WEIGHT = "weight"
COL_BODY = "bodyId"
COL_SUPERCLASS = "superclass"
COL_TYPE = "type"
COL_SOMA = "somaLocation"  # may instead be separate x/y/z columns
COL_NT = "consensus_nt"

GLIA_LABELS = {"glia", "glial"}
# MaleCNS native resolution. Positions are stored in microns downstream so the
# UI and the retinotopy code never carry a unit ambiguity.
NM_PER_VOXEL = 8.0


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def load_nodes() -> pd.DataFrame:
    """Annotated non-glia entries, indexed 0..N-1 in bodyId order.

    Ordering by bodyId (not by file order) makes the index assignment
    reproducible across re-downloads.
    """
    ann = feather.read_table(ANNOTATIONS_FEATHER, memory_map=True).to_pandas()

    sc = ann[COL_SUPERCLASS].astype("string").str.lower().str.strip()
    keep = sc.notna() & ~sc.isin(GLIA_LABELS)
    nodes = ann.loc[keep].copy()

    nodes = nodes.sort_values(COL_BODY, kind="stable").reset_index(drop=True)
    nodes["idx"] = np.arange(len(nodes), dtype=np.uint32)

    # --- soma positions -> microns, centred ---------------------------------
    # TODO(schema): if COL_SOMA is a list/struct column, unpack it; if the file
    # ships x/y/z separately, read those three instead.
    xyz = np.full((len(nodes), 3), np.nan, dtype=np.float32)
    if COL_SOMA in nodes.columns:
        raw = nodes[COL_SOMA]
        has = raw.notna()
        stacked = np.stack(raw[has].to_numpy()).astype(np.float32)
        xyz[has.to_numpy()] = stacked * (NM_PER_VOXEL / 1000.0)  # voxels -> um

    # Centre on the measured centroid. No rotation or per-axis scaling: the
    # template's README is explicit that axes must not be stretched.
    finite = np.isfinite(xyz).all(axis=1)
    if finite.any():
        xyz[finite] -= xyz[finite].mean(axis=0)
    nodes[["x", "y", "z"]] = xyz

    # Absent positions stay NaN and are never synthesised. The UI must skip
    # them, exactly as the template skips its unclassified somata.
    return nodes


def load_nt_sign(body_ids: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """Per-node edge sign in {+1, -1, 0}, from the presynaptic NT prediction."""
    nt = feather.read_table(NEUROTRANSMITTERS_FEATHER, memory_map=True).to_pandas()
    nt = nt.set_index(COL_BODY)[COL_NT].astype("string").str.lower().str.strip()

    labels = nt.reindex(body_ids)
    sign = np.zeros(len(body_ids), dtype=np.int8)
    sign[labels.isin(EXCITATORY).to_numpy()] = 1
    sign[labels.isin(INHIBITORY).to_numpy()] = -1
    # MODULATORY and unknown both stay 0 — see config.py for why.

    tally = {
        "excitatory": int((sign == 1).sum()),
        "inhibitory": int((sign == -1).sum()),
        "modulatory": int(labels.isin(MODULATORY).sum()),
        "unknown_or_absent": int(labels.isna().sum()),
    }
    unrecognised = set(labels.dropna().unique()) - EXCITATORY - INHIBITORY - MODULATORY
    if unrecognised:
        # Loud, because silently signing these 0 would quietly delete real edges.
        print(f"  !! unrecognised neurotransmitter labels: {sorted(unrecognised)}")
        print("     add them to EXCITATORY/INHIBITORY/MODULATORY in config.py")
    return sign, tally


def build() -> dict:
    t0 = time.time()
    DERIVED.mkdir(parents=True, exist_ok=True)

    print("nodes ...")
    nodes = load_nodes()
    n = len(nodes)
    body_ids = nodes[COL_BODY].to_numpy()
    print(f"  N = {n:,}")

    print("neurotransmitters ...")
    sign, nt_tally = load_nt_sign(body_ids)
    print(f"  {nt_tally}")

    print("edges ...")
    # 1 GB on disk; read only the three columns we need.
    edges = feather.read_table(
        EDGES_FEATHER, columns=[COL_PRE, COL_POST, COL_WEIGHT], memory_map=True
    ).to_pandas()
    e_released = len(edges)

    # bodyId -> dense index, via searchsorted on the sorted body_ids.
    def to_idx(col: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(body_ids, col)
        pos_clipped = np.clip(pos, 0, n - 1)
        ok = body_ids[pos_clipped] == col
        return np.where(ok, pos_clipped, -1).astype(np.int64)

    pre = to_idx(edges[COL_PRE].to_numpy())
    post = to_idx(edges[COL_POST].to_numpy())
    keep = (pre >= 0) & (post >= 0)
    pre, post = pre[keep], post[keep]
    w = edges[COL_WEIGHT].to_numpy().astype(np.float32)[keep]
    del edges

    # Sign by the PRESYNAPTIC neuron.
    w *= sign[pre].astype(np.float32)
    n_zeroed = int((w == 0).sum())
    print(f"  kept {len(w):,} of {e_released:,} released edges")
    print(f"  {n_zeroed:,} zero-weight (no NT prediction or modulatory)")

    print("CSR ...")
    # Rows are presynaptic, so a spiking neuron's targets are one contiguous run.
    csr = coo_matrix((w, (pre, post)), shape=(n, n)).tocsr()
    csr.sort_indices()

    row_ptr = csr.indptr.astype(np.uint32)
    col_idx = csr.indices.astype(np.uint32)
    weight = csr.data.astype(np.float32)

    # tocsr() sums duplicate (pre, post) pairs, so E can shrink here. That is
    # the right behaviour — the released table may list a pair more than once —
    # but it must be reported, not hidden.
    if len(weight) != len(w):
        print(f"  {len(w) - len(weight):,} duplicate pairs summed")

    np.savez(GRAPH_NPZ, row_ptr=row_ptr, col_idx=col_idx, weight=weight)
    nodes[["idx", COL_BODY, COL_TYPE, COL_SUPERCLASS, "x", "y", "z"]].to_parquet(
        NODES_PARQUET, index=False
    )

    manifest = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "build_seconds": round(time.time() - t0, 1),
        "dataset": "MaleCNS v1.0",
        "license": "CC BY 4.0",
        "attribution": (
            "FlyEM / HHMI Janelia, University of Cambridge, "
            "MRC Laboratory of Molecular Biology, Google Research"
        ),
        "n_neurons": n,
        "n_edges": int(len(weight)),
        "edges_released": e_released,
        "edges_zero_weight": n_zeroed,
        "neurotransmitters": nt_tally,
        "somata_with_position": int(np.isfinite(nodes[["x", "y", "z"]]).all(axis=1).sum()),
        "node_policy": "superclass present and not glia; uncertain 'tbc' kept",
        "edge_policy": "all released edges among kept nodes; no threshold, autapses kept",
        "upstream_filter": "published pre/post synapse confidence >= 0.5",
        "sources": {
            p.name: {"sha256": sha256(p), "bytes": p.stat().st_size}
            for p in (EDGES_FEATHER, ANNOTATIONS_FEATHER, NEUROTRANSMITTERS_FEATHER)
        },
        "reproduce": "python -I sim/build_graph.py",
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2))

    mb = (row_ptr.nbytes + col_idx.nbytes + weight.nbytes) / 1_048_576
    print(f"\ndone in {manifest['build_seconds']}s — substrate {mb:.0f} MB")
    return manifest


def main() -> int:
    for p in (EDGES_FEATHER, ANNOTATIONS_FEATHER, NEUROTRANSMITTERS_FEATHER):
        if not p.exists():
            print(f"missing: {p}\nsee data/sources.json", file=sys.stderr)
            return 1
    build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
