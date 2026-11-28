"""FeatherRepo — 讀三份 MaleCNS feather 表。

Layer: repo。這是整個專案唯一 import pyarrow 的地方(CLAUDE.md §3)。

TODO(schema):下面每個欄位名都是猜的,直到 probe_schema() 跑過真實下載檔。
猜錯不會靜默 —— probe_schema 會指出近似名稱,load 時找不到會明確報錯。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.feather as feather
from loguru import logger

from flylight.types.config import (
    ANNOTATIONS_FEATHER,
    EDGES_FEATHER,
    NEUROTRANSMITTERS_FEATHER,
    NM_PER_VOXEL,
)
from flylight.types.connectome import NodeTable

# 已對 2026-11-28 的真實下載檔驗證過(`flylight probe-schema`)。
# 注意兩張表的 join key 名稱**不同**:annotations 用 bodyId,
# neurotransmitters 用 body。別把它們合成一個常數。
COL_PRE = "body_pre"
COL_POST = "body_post"
COL_WEIGHT = "weight"          # int64(突觸數),讀進來才轉 float32
COL_BODY = "bodyId"            # annotations
COL_NT_BODY = "body"           # neurotransmitters
COL_SUPERCLASS = "superclass"
COL_TYPE = "type"
COL_SOMA = "somaLocation"      # list<item: int64>,長度 3
COL_NT = "consensus_nt"

GLIA_LABELS = frozenset({"glia", "glial"})

# probe_schema 回報用:欄位 -> 用途。
_GUESSES: dict[str, dict[str, str]] = {
    "edges": {
        COL_PRE: "presynaptic body id",
        COL_POST: "postsynaptic body id",
        COL_WEIGHT: "synapse count for the pair",
    },
    "annotations": {
        COL_BODY: "node key",
        COL_SUPERCLASS: "node policy: keep non-glia with a superclass",
        COL_TYPE: "cell type, for R1-R6 / DNp20 / DNpe017 / PPL101 lookup",
        COL_SOMA: "soma xyz, for retinotopy and the UI point cloud",
    },
    "neurotransmitters": {
        COL_NT_BODY: "join key (named `body` here, not `bodyId`)",
        COL_NT: "predicted neurotransmitter -> edge sign",
    },
}


@dataclass(frozen=True, slots=True)
class TableSchema:
    """一張表的真實樣貌,加上我們猜錯了哪些欄位。"""

    name: str
    path: Path
    exists: bool
    size_mb: float
    columns: dict[str, str]          # 欄位名 -> arrow type
    missing: tuple[str, ...]         # 猜了但不存在的欄位
    suggestions: dict[str, tuple[str, ...]]  # 猜錯的欄位 -> 近似名稱

    @property
    def ok(self) -> bool:
        return self.exists and not self.missing


class FeatherRepo:
    def __init__(
        self,
        edges: Path = EDGES_FEATHER,
        annotations: Path = ANNOTATIONS_FEATHER,
        neurotransmitters: Path = NEUROTRANSMITTERS_FEATHER,
    ) -> None:
        self._paths: dict[str, Path] = {
            "edges": edges,
            "annotations": annotations,
            "neurotransmitters": neurotransmitters,
        }

    # ---- schema probe ----------------------------------------------------

    def probe_schema(self) -> dict[str, TableSchema]:
        """先跑這個。只讀 schema,不把 1 GB 的邊表拉進記憶體。"""
        return {name: self._probe_one(name) for name in self._paths}

    def _probe_one(self, name: str) -> TableSchema:
        path = self._paths[name]
        if not path.exists():
            logger.warning("feather.missing", table=name, path=str(path))
            return TableSchema(name, path, False, 0.0, {}, (), {})

        schema = feather.read_table(path, memory_map=True).schema
        columns = {f.name: str(f.type) for f in schema}
        missing = tuple(c for c in _GUESSES[name] if c not in columns)

        suggestions: dict[str, tuple[str, ...]] = {}
        for col in missing:
            # 去掉 bodyId / _pre 之類的裝飾,拿詞幹去找近似名稱。
            stem = col.split("_")[0].lower().removesuffix("id")
            if stem:
                near = tuple(c for c in sorted(columns) if stem in c.lower())
                if near:
                    suggestions[col] = near[:6]

        if missing:
            logger.warning(
                "feather.schema_mismatch", table=name,
                missing=list(missing), suggestions=suggestions,
            )
        return TableSchema(
            name, path, True, path.stat().st_size / 1_048_576,
            columns, missing, suggestions,
        )

    def _read(self, name: str, columns: list[str] | None = None) -> pa.Table:
        path = self._paths[name]
        if not path.exists():
            raise FileNotFoundError(f"{name} feather missing at {path}; see data/sources.json")
        try:
            return feather.read_table(path, columns=columns, memory_map=True)
        except (pa.ArrowInvalid, KeyError) as exc:
            # 猜錯的欄位名在此變成可行動的錯誤,而不是 pyarrow 的內部訊息。
            raise KeyError(
                f"{name}: cannot read columns {columns}. Run `flylight probe-schema` "
                f"and fix the TODO(schema) constants in repo/feather_repo.py. ({exc})"
            ) from exc

    # ---- loads -----------------------------------------------------------

    def read_annotations(self) -> NodeTable:
        """節點政策:有 superclass 且非 glia(不確定的 'tbc' 保留)。

        以 bodyId 排序而非檔案順序 —— 重新下載後 index 指派才可重現。
        """
        table = self._read("annotations")
        body = np.asarray(table[COL_BODY], dtype=np.int64)
        superclass = self._as_object(table, COL_SUPERCLASS)
        cell_type = self._as_object(table, COL_TYPE)

        lowered = np.array(
            [s.lower().strip() if isinstance(s, str) else None for s in superclass],
            dtype=object,
        )
        keep = np.array(
            [s is not None and s not in GLIA_LABELS for s in lowered], dtype=bool
        )

        order = np.argsort(body[keep], kind="stable")
        sel = np.flatnonzero(keep)[order]

        nodes = NodeTable(
            body_id=body[sel],
            cell_type=cell_type[sel],
            superclass=superclass[sel],
            xyz=self._soma_xyz(table)[sel],
        )
        logger.info(
            "feather.annotations_loaded", n_total=len(body), n_kept=len(nodes),
            n_with_position=nodes.n_with_position,
        )
        return nodes

    def read_edges(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(pre_body, post_body, weight)。weight 是突觸數,未帶正負號。

        1 GB 的檔,只讀需要的三欄。
        """
        table = self._read("edges", [COL_PRE, COL_POST, COL_WEIGHT])
        pre = np.asarray(table[COL_PRE], dtype=np.int64)
        post = np.asarray(table[COL_POST], dtype=np.int64)
        weight = np.asarray(table[COL_WEIGHT], dtype=np.float32)
        logger.info("feather.edges_loaded", n_released=len(pre))
        return pre, post, weight

    def read_neurotransmitters(self) -> dict[int, str]:
        """bodyId -> 預測的神經傳導物質(小寫)。未預測到的不入表。"""
        table = self._read("neurotransmitters", [COL_NT_BODY, COL_NT])
        body = np.asarray(table[COL_NT_BODY], dtype=np.int64)
        labels = self._as_object(table, COL_NT)
        out = {
            int(b): s.lower().strip()
            for b, s in zip(body, labels, strict=True)
            if isinstance(s, str) and s.strip()
        }
        logger.info("feather.nt_loaded", n_rows=len(body), n_predicted=len(out))
        return out

    # ---- helpers ---------------------------------------------------------

    @staticmethod
    def _as_object(table: pa.Table, column: str) -> np.ndarray:
        if column not in table.column_names:
            raise KeyError(
                f"column {column!r} not in {table.column_names}. Run "
                "`flylight probe-schema` and fix the TODO(schema) constants."
            )
        return np.asarray(table[column].to_pylist(), dtype=object)

    @staticmethod
    def _soma_xyz(table: pa.Table) -> np.ndarray:
        """voxel -> micron,以實測質心置中。

        不旋轉、不做各軸縮放:template 的 README 明言軸不可被拉伸。
        缺座標的 soma 保持 NaN,永不合成。
        """
        n = table.num_rows
        xyz = np.full((n, 3), np.nan, dtype=np.float32)

        if COL_SOMA in table.column_names:
            raw = table[COL_SOMA].to_pylist()
            for i, value in enumerate(raw):
                if value is not None and len(value) == 3:
                    xyz[i] = value
        elif all(c in table.column_names for c in ("x", "y", "z")):
            # TODO(schema): 另一種可能的版面 —— 分開的三欄。
            for axis, col in enumerate(("x", "y", "z")):
                xyz[:, axis] = np.asarray(table[col], dtype=np.float32)
        else:
            logger.warning("feather.no_soma_column", looked_for=[COL_SOMA, "x/y/z"])
            return xyz

        xyz *= np.float32(NM_PER_VOXEL / 1000.0)
        finite = np.isfinite(xyz).all(axis=1)
        if finite.any():
            xyz[finite] -= xyz[finite].mean(axis=0)
        return xyz

    def source_info(self) -> dict[str, dict[str, Any]]:
        """給 manifest:每個來源檔的 sha256 與大小。"""
        import hashlib

        out: dict[str, dict[str, Any]] = {}
        for path in self._paths.values():
            if not path.exists():
                continue
            digest = hashlib.sha256()
            with path.open("rb") as fh:
                while block := fh.read(1 << 20):
                    digest.update(block)
            out[path.name] = {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}
        return out
