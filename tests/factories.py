"""Synthetic substrate builders — no connectome download required.

Separate module rather than conftest, so test modules can import the builders
directly. `tests/` is not a package, so pytest's default prepend import mode
puts this directory on sys.path.
"""

from __future__ import annotations

import numpy as np

from flylight.types.connectome import GraphArrays, GraphManifest, NodeTable

PHOTO_PER_TYPE = 100


def make_graph(n: int = 8, seed: int = 0) -> GraphArrays:
    """每個神經元固定 2 條出邊的小 CSR。"""
    rng = np.random.default_rng(seed)
    out_deg = 2
    return GraphArrays(
        row_ptr=np.arange(0, n * out_deg + 1, out_deg, dtype=np.uint32),
        col_idx=rng.integers(0, n, size=n * out_deg, dtype=np.uint32),
        weight=rng.normal(0.0, 1.0, size=n * out_deg).astype(np.float32),
    )


def make_nodes() -> NodeTable:
    """R1-R6 鋪在一個微彎的面上(讓 PCA 有兩個明確主軸),
    加上雙側 DNp20、DNpe017、PPL101,以及一顆沒有量到座標的 soma。

    type 名稱比照 MaleCNS v1.0 的真實詞彙(2026-11-28 驗證):外層感光細胞是
    **單一個** type "R1-R6",不是 R1…R6 六個。fixture 若用假的詞彙,測試會
    通過而真實資料一顆都配不到。
    """
    rng = np.random.default_rng(0)
    types: list[str] = []
    xyz: list[tuple[float, float, float]] = []

    for _ in range(PHOTO_PER_TYPE * 6):
        u, v = rng.uniform(-1, 1), rng.uniform(-1, 1)
        types.append("R1-R6")
        xyz.append((u * 100.0, v * 60.0, (u**2 + v**2) * 5.0))

    for side in (-1.0, 1.0):
        for j in range(4):
            types.append("DNp20")
            xyz.append((side * (20.0 + j), 0.0, 0.0))
    for j in range(3):
        types.append("DNpe017")
        xyz.append((0.5 * j, 5.0, 0.0))
    for j in range(2):
        types.append("PPL101")
        xyz.append((3.0 * j, -5.0, 0.0))

    # 缺測量值的 soma:絕不合成,下游必須跳過它。
    types.append("R1-R6")
    xyz.append((np.nan, np.nan, np.nan))

    n = len(types)
    return NodeTable(
        body_id=np.arange(700_000, 700_000 + n, dtype=np.int64),
        cell_type=np.array(types, dtype=object),
        superclass=np.array(["optic"] * n, dtype=object),
        xyz=np.array(xyz, dtype=np.float32),
    )


def make_manifest(n_neurons: int = 8, n_edges: int = 16) -> GraphManifest:
    return GraphManifest(
        built_at="2026-11-28T00:00:00Z", n_neurons=n_neurons, n_edges=n_edges
    )
