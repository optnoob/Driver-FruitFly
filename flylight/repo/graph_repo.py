"""GraphRepo — 衍生產物的落地與讀取。

Layer: repo。graph.npz / nodes.parquet / manifest.json 的唯一出入口。
pandas 只在這裡出現(parquet 讀寫),service 拿到的是 NodeTable。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from flylight.types.config import GRAPH_NPZ, MANIFEST_JSON, NODES_PARQUET
from flylight.types.connectome import GraphArrays, GraphManifest, NodeTable

# parquet 欄位名。改這裡等於改磁碟格式,故集中一處(DRY)。
_COLS = ("body_id", "cell_type", "superclass", "x", "y", "z")


class GraphRepo:
    def __init__(
        self,
        graph_path: Path = GRAPH_NPZ,
        nodes_path: Path = NODES_PARQUET,
        manifest_path: Path = MANIFEST_JSON,
    ) -> None:
        self.graph_path = graph_path
        self.nodes_path = nodes_path
        self.manifest_path = manifest_path

    @property
    def exists(self) -> bool:
        return all(
            p.exists() for p in (self.graph_path, self.nodes_path, self.manifest_path)
        )

    # ---- save ------------------------------------------------------------

    def save(
        self, graph: GraphArrays, nodes: NodeTable, manifest: GraphManifest
    ) -> None:
        """三份一起寫。節點數不符就先爆掉 —— 寫出對不上的檔比不寫更糟。"""
        self._assert_aligned(graph, nodes)
        self.graph_path.parent.mkdir(parents=True, exist_ok=True)

        np.savez(
            self.graph_path,
            row_ptr=graph.row_ptr,
            col_idx=graph.col_idx,
            weight=graph.weight,
        )
        pd.DataFrame(
            {
                "body_id": nodes.body_id,
                "cell_type": nodes.cell_type,
                "superclass": nodes.superclass,
                "x": nodes.xyz[:, 0],
                "y": nodes.xyz[:, 1],
                "z": nodes.xyz[:, 2],
            }
        ).to_parquet(self.nodes_path, index=False)
        self.manifest_path.write_text(
            json.dumps(manifest.to_dict(), indent=2), encoding="utf-8"
        )

        logger.info(
            "graph_repo.saved", n_neurons=graph.n_neurons, n_edges=graph.n_edges,
            substrate_mb=round(graph.nbytes / 1_048_576, 1),
        )

    # ---- load ------------------------------------------------------------

    def load(self) -> tuple[GraphArrays, NodeTable, GraphManifest]:
        """三份一起讀,並再次檢查對齊 —— 磁碟上的檔可能是不同次 build 的殘留。"""
        graph = self.load_graph()
        nodes = self.load_nodes()
        self._assert_aligned(graph, nodes)
        return graph, nodes, self.load_manifest()

    def load_graph(self) -> GraphArrays:
        self._require(self.graph_path)
        with np.load(self.graph_path) as npz:
            # GraphArrays.__post_init__ 做完整的邊界驗證(CLAUDE.md §3)。
            return GraphArrays(
                row_ptr=npz["row_ptr"].astype(np.uint32, copy=False),
                col_idx=npz["col_idx"].astype(np.uint32, copy=False),
                weight=npz["weight"].astype(np.float32, copy=False),
            )

    def load_nodes(self) -> NodeTable:
        self._require(self.nodes_path)
        df = pd.read_parquet(self.nodes_path)
        missing = [c for c in _COLS if c not in df.columns]
        if missing:
            raise KeyError(
                f"{self.nodes_path.name} missing columns {missing}; rebuild with "
                "`flylight build-graph`"
            )
        return NodeTable(
            body_id=df["body_id"].to_numpy(dtype=np.int64),
            cell_type=df["cell_type"].to_numpy(dtype=object),
            superclass=df["superclass"].to_numpy(dtype=object),
            xyz=df[["x", "y", "z"]].to_numpy(dtype=np.float32),
        )

    def load_manifest(self) -> GraphManifest:
        self._require(self.manifest_path)
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return GraphManifest.from_dict(raw)

    # ---- helpers ---------------------------------------------------------

    @staticmethod
    def _require(path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(
                f"missing {path}; run `flylight build-graph` first"
            )

    @staticmethod
    def _assert_aligned(graph: GraphArrays, nodes: NodeTable) -> None:
        if len(nodes) != graph.n_neurons:
            raise ValueError(
                f"nodes has {len(nodes):,} rows but graph has "
                # ASCII only: Windows consoles default to cp950 here, and a
                # mojibaked exception is harder to act on than a plain one.
                f"{graph.n_neurons:,} neurons - the two were not built together"
            )
