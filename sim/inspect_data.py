"""Print the real schema of the three MaleCNS feather files.

RUN THIS FIRST. Every `TODO(schema)` elsewhere in sim/ is a guess at a column
name until this has been run against the actual downloads. Writing the rest of
the pipeline against guessed columns is fine; trusting it is not.

    python -I sim/inspect_data.py
"""

from __future__ import annotations

import sys

import pyarrow.feather as feather

from config import ANNOTATIONS_FEATHER, EDGES_FEATHER, NEUROTRANSMITTERS_FEATHER

# Columns we are guessing at, and what build_graph.py wants them for.
GUESSES = {
    "edges": {
        "bodyId_pre": "presynaptic body id",
        "bodyId_post": "postsynaptic body id",
        "weight": "synapse count for the pair",
    },
    "annotations": {
        "bodyId": "node key",
        "superclass": "node policy: keep non-glia with a superclass",
        "type": "cell type, for R1-R6 / DNp20 / DNpe017 / PPL101 lookup",
        "somaLocation": "soma xyz, for retinotopy and the UI point cloud",
    },
    "neurotransmitters": {
        "bodyId": "join key",
        "consensus_nt": "predicted neurotransmitter -> edge sign",
    },
}


def describe(name: str, path) -> list[str]:
    if not path.exists():
        print(f"\n{'=' * 72}\n{name}: MISSING at {path}")
        print("  Download it first — see data/sources.json.")
        return []

    # Reading only the schema avoids pulling the 1 GB edge table into memory.
    schema = feather.read_table(path, memory_map=True).schema
    mb = path.stat().st_size / 1_048_576

    print(f"\n{'=' * 72}\n{name}  ({mb:.0f} MB, {len(schema)} columns)\n{'=' * 72}")
    for f in schema:
        print(f"  {f.name:<34} {f.type}")

    present = {f.name for f in schema}
    print("\n  -- our guesses --")
    for col, why in GUESSES[name].items():
        mark = "OK  " if col in present else "MISS"
        print(f"  [{mark}] {col:<30} {why}")

    missing = [c for c in GUESSES[name] if c not in present]
    if missing:
        # Offer near-matches so the fix is obvious.
        for col in missing:
            stem = col.split("_")[0].lower().rstrip("id")
            near = [p for p in sorted(present) if stem and stem in p.lower()]
            if near:
                print(f"       {col} -> maybe one of: {', '.join(near[:6])}")
    return missing


def main() -> int:
    missing: list[str] = []
    missing += describe("edges", EDGES_FEATHER)
    missing += describe("annotations", ANNOTATIONS_FEATHER)
    missing += describe("neurotransmitters", NEUROTRANSMITTERS_FEATHER)

    print(f"\n{'=' * 72}")
    if missing:
        print(f"{len(missing)} guessed column(s) wrong. Fix the TODO(schema)")
        print("constants in sim/build_graph.py to the real names above.")
        return 1
    print("All guessed columns exist. build_graph.py can run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
