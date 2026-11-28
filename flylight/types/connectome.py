"""Connectome data structures — the substrate, as plain arrays.

Layer: types. Imports nothing from other layers (CLAUDE.md §3).

刻意不用 DataFrame:pandas 留在 repo 層,service 只拿 numpy。這樣
CLAUDE.md §3 的「不讓 SDK 型別滲進業務邏輯」在型別層就成立,不靠紀律維持。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

U32 = np.dtype(np.uint32)
I64 = np.dtype(np.int64)
F32 = np.dtype(np.float32)


@dataclass(frozen=True, slots=True)
class GraphArrays:
    """CSR,以「突觸前」為 row —— 一個發放神經元的所有出邊是連續的一段。

    這就是 kernel 快的理由(docs/ARCHITECTURE.md §4)。

    邊界驗證在此做一次(CLAUDE.md §3):存檔與讀檔兩條路徑都會經過,
    kernel 的 Rust 端雖然也驗,但那時已經太晚 —— 錯的檔不該寫出去。
    """

    row_ptr: np.ndarray  # uint32, len N + 1
    col_idx: np.ndarray  # uint32, len E
    weight: np.ndarray   # float32, len E,正負號來自突觸前 NT

    def __post_init__(self) -> None:
        for name, arr, dt in (
            ("row_ptr", self.row_ptr, U32),
            ("col_idx", self.col_idx, U32),
            ("weight", self.weight, F32),
        ):
            if arr.ndim != 1:
                raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
            if arr.dtype != dt:
                raise ValueError(f"{name} must be {dt}, got {arr.dtype}")

        if self.row_ptr.size < 2:
            raise ValueError("row_ptr must have length N + 1 >= 2")
        if self.col_idx.size != self.weight.size:
            raise ValueError(
                f"col_idx ({self.col_idx.size}) and weight ({self.weight.size}) "
                "must be the same length"
            )
        if self.row_ptr[0] != 0 or int(self.row_ptr[-1]) != self.col_idx.size:
            raise ValueError("row_ptr must start at 0 and end at len(col_idx)")
        if np.any(np.diff(self.row_ptr.astype(np.int64)) < 0):
            raise ValueError("row_ptr must be non-decreasing")
        if self.col_idx.size and int(self.col_idx.max()) >= self.n_neurons:
            raise ValueError(
                f"column index {int(self.col_idx.max())} out of range "
                f"for N = {self.n_neurons}"
            )
        if not np.all(np.isfinite(self.weight)):
            raise ValueError("weight contains NaN or inf")

    @property
    def n_neurons(self) -> int:
        return int(self.row_ptr.size - 1)

    @property
    def n_edges(self) -> int:
        return int(self.col_idx.size)

    @property
    def nbytes(self) -> int:
        """常駐位元組數,給 UI 的狀態列。"""
        return int(self.row_ptr.nbytes + self.col_idx.nbytes + self.weight.nbytes)

    def out_degree(self) -> np.ndarray:
        return np.diff(self.row_ptr.astype(np.int64))


@dataclass(frozen=True, slots=True)
class NeuronGroup:
    """依 cell type 取出的一群神經元。retina / motor / reward 都用這個。"""

    name: str
    indices: np.ndarray   # uint32, 進 kernel 用的 dense index
    body_ids: np.ndarray  # int64, MaleCNS body id
    xyz: np.ndarray       # float32, (n, 3) micron;缺測量值為 NaN

    def __post_init__(self) -> None:
        n = self.indices.size
        if self.body_ids.size != n or self.xyz.shape != (n, 3):
            raise ValueError(
                f"group {self.name!r} ragged: indices={n}, "
                f"body_ids={self.body_ids.size}, xyz={self.xyz.shape}"
            )

    def __len__(self) -> int:
        return int(self.indices.size)

    @property
    def has_position(self) -> np.ndarray:
        """哪些 soma 真的有測到座標。缺的永遠不補 —— 不合成資料。"""
        # 明寫型別:numpy 的 .all(axis=...) 在 stub 裡回 Any,strict mypy 會擋。
        mask: np.ndarray = np.isfinite(self.xyz).all(axis=1)
        return mask

    def split_by_midline(self) -> tuple[NeuronGroup, NeuronGroup]:
        """以 x = 0 分左右。NodeTable 以實測質心置中,故 x = 0 即中線。

        無座標的 soma 兩邊都不算 —— 猜它在哪一側就是捏造。
        """
        ok = self.has_position
        left = ok & (self.xyz[:, 0] < 0)
        right = ok & (self.xyz[:, 0] >= 0)
        return self._subset(f"{self.name}_L", left), self._subset(f"{self.name}_R", right)

    def _subset(self, name: str, mask: np.ndarray) -> NeuronGroup:
        return NeuronGroup(
            name=name,
            indices=self.indices[mask],
            body_ids=self.body_ids[mask],
            xyz=self.xyz[mask],
        )


@dataclass(frozen=True, slots=True)
class NodeTable:
    """節點表。index 即 kernel 的 dense index,順序與 GraphArrays 的 row 一致。"""

    body_id: np.ndarray    # int64, (n,)
    cell_type: np.ndarray  # object (str | None), (n,)
    superclass: np.ndarray  # object (str | None), (n,)
    xyz: np.ndarray        # float32, (n, 3) micron

    def __post_init__(self) -> None:
        n = self.body_id.size
        if self.cell_type.size != n or self.superclass.size != n:
            raise ValueError("cell_type / superclass length must match body_id")
        if self.xyz.shape != (n, 3):
            raise ValueError(f"xyz must be ({n}, 3), got {self.xyz.shape}")
        if self.body_id.dtype != I64:
            raise ValueError(f"body_id must be {I64}, got {self.body_id.dtype}")
        if np.unique(self.body_id).size != n:
            raise ValueError("body_id contains duplicates")

    def __len__(self) -> int:
        return int(self.body_id.size)

    @property
    def indices(self) -> np.ndarray:
        return np.arange(len(self), dtype=np.uint32)

    @property
    def n_with_position(self) -> int:
        return int(np.isfinite(self.xyz).all(axis=1).sum())

    def group(self, *type_names: str) -> NeuronGroup:
        """精確比對 cell type。不用 startswith —— 那會把 R7/R8 掃進 R1-R6。"""
        if not type_names:
            raise ValueError("group() needs at least one type name")
        mask = np.isin(self.cell_type, np.asarray(type_names, dtype=object))
        idx = np.flatnonzero(mask).astype(np.uint32)
        return NeuronGroup(
            name="+".join(type_names),
            indices=idx,
            body_ids=self.body_id[idx],
            xyz=self.xyz[idx],
        )

    def type_counts(self) -> dict[str, int]:
        """給 probe / CLI 用:實際出現過的 cell type 及其數量。"""
        values, counts = np.unique(
            self.cell_type[self.cell_type != None], return_counts=True  # noqa: E711
        )
        return {str(v): int(c) for v, c in zip(values, counts, strict=True)}


@dataclass(frozen=True)
class GraphManifest:
    """provenance。寫進 data/derived/manifest.json,UI 直接顯示。

    記下丟掉了什麼,和記下留了什麼一樣重要 —— 這份檔案是「沒有合成任何資料」
    這句話唯一的證據。
    """

    built_at: str
    dataset: str = "MaleCNS v1.0"
    license: str = "CC BY 4.0"
    attribution: str = (
        "FlyEM / HHMI Janelia, University of Cambridge, "
        "MRC Laboratory of Molecular Biology, Google Research"
    )
    n_neurons: int = 0
    n_edges: int = 0
    edges_released: int = 0
    edges_dropped_unknown_node: int = 0
    edges_zero_weight: int = 0
    duplicate_pairs_summed: int = 0
    somata_with_position: int = 0
    neurotransmitters: dict[str, int] = field(default_factory=dict)
    node_policy: str = "superclass present and not glia; uncertain 'tbc' kept"
    edge_policy: str = (
        "all released edges among kept nodes; no threshold, autapses kept"
    )
    upstream_filter: str = "published pre/post synapse confidence >= 0.5"
    sources: dict[str, dict[str, Any]] = field(default_factory=dict)
    reproduce: str = "flylight build-graph"
    build_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> GraphManifest:
        """未知欄位丟掉而不是爆掉:舊 manifest 仍要能讀。"""
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in raw.items() if k in known})
