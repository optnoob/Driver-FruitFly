"""GraphBuilder — 三份 feather 表 → 帶正負號的 CSR。

Layer: service。import types / repo(CLAUDE.md §3)。

政策沿用 doomfly 的,讓兩邊可比較:
  nodes — 有 superclass 的都留(含不確定的 'tbc'),glia 丟掉。不要求 traced 或 typed。
  edges — 留下的節點之間所有已發布的邊。無權重門檻、不移除自連結
          (autapse 在上游就沒有被排除)。

不合成任何資料。沒有 NT 預測的神經元,其出邊權重為 0 而不是假設一個正負號;
manifest 記下有多少筆如此。
"""

from __future__ import annotations

import time
from typing import NamedTuple

import numpy as np
from loguru import logger
from scipy.sparse import coo_matrix

from flylight.repo.feather_repo import FeatherRepo
from flylight.repo.graph_repo import GraphRepo
from flylight.types.config import EXCITATORY, INHIBITORY, MODULATORY, UNKNOWN_NT
from flylight.types.connectome import GraphArrays, GraphManifest, NodeTable


class EdgeTally(NamedTuple):
    """build 過程丟掉了什麼。manifest 的誠實度就靠這四個數字。"""

    released: int
    dropped_unknown_node: int
    zero_weight: int
    duplicate_pairs_summed: int


class GraphBuilder:
    def __init__(
        self,
        feather: FeatherRepo | None = None,
        graph_repo: GraphRepo | None = None,
    ) -> None:
        self._feather = feather or FeatherRepo()
        self._repo = graph_repo or GraphRepo()

    def build(self, *, save: bool = True) -> GraphManifest:
        t0 = time.perf_counter()

        nodes = self._feather.read_annotations()
        nt = self._feather.read_neurotransmitters()
        sign, nt_tally = self._edge_sign(nodes, nt)
        graph, tally = self._assemble(nodes, sign)

        manifest = GraphManifest(
            built_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            build_seconds=round(time.perf_counter() - t0, 1),
            n_neurons=graph.n_neurons,
            n_edges=graph.n_edges,
            somata_with_position=nodes.n_with_position,
            neurotransmitters=nt_tally,
            sources=self._feather.source_info(),
            edges_released=tally.released,
            edges_dropped_unknown_node=tally.dropped_unknown_node,
            edges_zero_weight=tally.zero_weight,
            duplicate_pairs_summed=tally.duplicate_pairs_summed,
        )
        if save:
            self._repo.save(graph, nodes, manifest)
        logger.info(
            "graph_builder.done", n_neurons=graph.n_neurons, n_edges=graph.n_edges,
            substrate_mb=round(graph.nbytes / 1_048_576, 1),
            seconds=manifest.build_seconds,
        )
        return manifest

    # ---- edge sign -------------------------------------------------------

    @staticmethod
    def _edge_sign(
        nodes: NodeTable, nt: dict[int, str]
    ) -> tuple[np.ndarray, dict[str, int]]:
        """每個節點的出邊正負號 ∈ {+1, -1, 0},取自突觸前神經元的 NT 預測。

        正負號是突觸前神經元的屬性,不是突觸的屬性 —— 所以是 per-node,
        而不是 per-edge。
        """
        labels = [nt.get(int(b)) for b in nodes.body_id]
        sign = np.zeros(len(nodes), dtype=np.int8)

        unrecognised: set[str] = set()
        tally = {"excitatory": 0, "inhibitory": 0, "modulatory": 0, "unknown_or_absent": 0}
        for i, label in enumerate(labels):
            if label is None:
                tally["unknown_or_absent"] += 1
            elif label in EXCITATORY:
                sign[i] = 1
                tally["excitatory"] += 1
            elif label in INHIBITORY:
                sign[i] = -1
                tally["inhibitory"] += 1
            elif label in MODULATORY:
                tally["modulatory"] += 1
            elif label in UNKNOWN_NT:
                # 上游明確說「預測不出來」。與缺列同樣處理,但不算未知標籤。
                tally["unknown_or_absent"] += 1
            else:
                unrecognised.add(label)
                tally["unknown_or_absent"] += 1

        if unrecognised:
            # 大聲講:默默把這些簽成 0 等於安靜地刪掉真實存在的邊。
            logger.warning(
                "graph_builder.unrecognised_neurotransmitters",
                labels=sorted(unrecognised),
                hint="add them to EXCITATORY / INHIBITORY / MODULATORY in types/config.py",
            )
        logger.info("graph_builder.edge_sign", **tally)
        return sign, tally

    # ---- CSR -------------------------------------------------------------

    def _assemble(
        self, nodes: NodeTable, sign: np.ndarray
    ) -> tuple[GraphArrays, EdgeTally]:
        pre_body, post_body, weight = self._feather.read_edges()
        n_released = len(weight)

        # nodes.body_id 已排序(read_annotations 保證),故可用 searchsorted。
        pre = self._to_index(pre_body, nodes.body_id)
        post = self._to_index(post_body, nodes.body_id)
        keep = (pre >= 0) & (post >= 0)
        n_dropped = int((~keep).sum())

        pre, post = pre[keep], post[keep]
        signed = weight[keep] * sign[pre].astype(np.float32)
        n_zero = int((signed == 0).sum())

        # row = 突觸前,故一個發放神經元的出邊是連續的一段 —— kernel 快的理由。
        n = len(nodes)
        csr = coo_matrix((signed, (pre, post)), shape=(n, n)).tocsr()
        csr.sort_indices()

        # tocsr() 會把重複的 (pre, post) 相加,所以 E 可能縮小。那是對的行為
        # (已發布的表可能列出同一對超過一次),但必須回報,不能藏起來。
        n_duplicate = len(signed) - csr.nnz

        logger.info(
            "graph_builder.assembled", n_released=n_released,
            n_dropped_unknown_node=n_dropped, n_zero_weight=n_zero,
            n_duplicate_summed=n_duplicate, n_edges=int(csr.nnz),
        )
        graph = GraphArrays(
            row_ptr=csr.indptr.astype(np.uint32),
            col_idx=csr.indices.astype(np.uint32),
            weight=csr.data.astype(np.float32),
        )
        return graph, EdgeTally(
            released=n_released,
            dropped_unknown_node=n_dropped,
            zero_weight=n_zero,
            duplicate_pairs_summed=n_duplicate,
        )

    @staticmethod
    def _to_index(body: np.ndarray, sorted_body_ids: np.ndarray) -> np.ndarray:
        """bodyId -> dense index,找不到的回 -1。"""
        n = sorted_body_ids.size
        pos = np.searchsorted(sorted_body_ids, body)
        clipped = np.clip(pos, 0, max(n - 1, 0))
        found = (n > 0) & (sorted_body_ids[clipped] == body)
        return np.where(found, clipped, -1).astype(np.int64)
