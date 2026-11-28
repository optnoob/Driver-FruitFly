"""service/graph_builder.py — node/edge policy, NT signing, manifest honesty.

Driven through a stub FeatherRepo, so no 1 GB download is needed.

    $PY -m pytest tests/test_graph_builder.py -q
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from flylight.repo.graph_repo import GraphRepo
from flylight.service.graph_builder import GraphBuilder
from flylight.types.connectome import NodeTable


class StubFeather:
    """FeatherRepo 的替身。body_id 必須已排序(真實 repo 保證這點)。"""

    def __init__(
        self,
        body_ids: list[int],
        nt: dict[int, str],
        edges: list[tuple[int, int, float]],
        types: list[str] | None = None,
    ) -> None:
        n = len(body_ids)
        self._nodes = NodeTable(
            body_id=np.array(sorted(body_ids), dtype=np.int64),
            cell_type=np.array(types or ["t"] * n, dtype=object),
            superclass=np.array(["central"] * n, dtype=object),
            xyz=np.zeros((n, 3), dtype=np.float32),
        )
        self._nt = nt
        self._edges = edges

    def read_annotations(self) -> NodeTable:
        return self._nodes

    def read_neurotransmitters(self) -> dict[int, str]:
        return self._nt

    def read_edges(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self._edges:
            empty_i = np.array([], dtype=np.int64)
            return empty_i, empty_i, np.array([], dtype=np.float32)
        pre, post, w = zip(*self._edges, strict=True)
        return (
            np.array(pre, dtype=np.int64),
            np.array(post, dtype=np.int64),
            np.array(w, dtype=np.float32),
        )

    def source_info(self) -> dict[str, dict[str, Any]]:
        return {"stub.feather": {"sha256": "0" * 64, "bytes": 0}}


def build(stub: StubFeather, tmp_path: Path) -> tuple[Any, GraphRepo]:
    repo = GraphRepo(
        graph_path=tmp_path / "graph.npz",
        nodes_path=tmp_path / "nodes.parquet",
        manifest_path=tmp_path / "manifest.json",
    )
    manifest = GraphBuilder(stub, repo).build()  # type: ignore[arg-type]
    return manifest, repo


# --- neurotransmitter -> sign -------------------------------------------

def test_acetylcholine_is_excitatory(tmp_path: Path) -> None:
    stub = StubFeather([1, 2], {1: "acetylcholine"}, [(1, 2, 5.0)])
    _, repo = build(stub, tmp_path)
    assert repo.load_graph().weight.tolist() == [5.0]


@pytest.mark.parametrize("nt", ["gaba", "glutamate"])
def test_gaba_and_glutamate_are_inhibitory(nt: str, tmp_path: Path) -> None:
    stub = StubFeather([1, 2], {1: nt}, [(1, 2, 5.0)])
    _, repo = build(stub, tmp_path)
    assert repo.load_graph().weight.tolist() == [-5.0]


@pytest.mark.parametrize("nt", ["dopamine", "serotonin", "octopamine"])
def test_monoamines_get_no_fast_sign(nt: str, tmp_path: Path) -> None:
    """調節性的不給快速離子型正負號 —— 只透過明確的 reward 路徑作用。"""
    stub = StubFeather([1, 2], {1: nt}, [(1, 2, 5.0)])
    manifest, repo = build(stub, tmp_path)
    assert repo.load_graph().weight.tolist() == [0.0]
    assert manifest.neurotransmitters["modulatory"] == 1


def test_unpredicted_nt_is_zeroed_not_assumed(tmp_path: Path) -> None:
    """沒有 NT 預測的神經元,出邊權重為 0 而不是假設一個正負號。"""
    stub = StubFeather([1, 2], {}, [(1, 2, 5.0)])
    manifest, repo = build(stub, tmp_path)
    assert repo.load_graph().weight.tolist() == [0.0]
    assert manifest.edges_zero_weight == 1
    assert manifest.neurotransmitters["unknown_or_absent"] == 2


def test_sign_comes_from_the_presynaptic_neuron(tmp_path: Path) -> None:
    """正負號是突觸前神經元的屬性,不是突觸的屬性。"""
    stub = StubFeather(
        [1, 2], {1: "gaba", 2: "acetylcholine"}, [(1, 2, 4.0), (2, 1, 4.0)]
    )
    _, repo = build(stub, tmp_path)
    graph = repo.load_graph()
    # row 0 是 body 1(抑制性),row 1 是 body 2(興奮性)。
    assert graph.weight[graph.row_ptr[0] : graph.row_ptr[1]].tolist() == [-4.0]
    assert graph.weight[graph.row_ptr[1] : graph.row_ptr[2]].tolist() == [4.0]


def test_unrecognised_nt_label_is_counted_as_unknown(tmp_path: Path) -> None:
    stub = StubFeather([1, 2], {1: "unobtainium"}, [(1, 2, 5.0)])
    manifest, repo = build(stub, tmp_path)
    assert repo.load_graph().weight.tolist() == [0.0]
    assert manifest.neurotransmitters["unknown_or_absent"] == 2


# --- edge policy --------------------------------------------------------

def test_edges_to_unknown_bodies_are_dropped_and_counted(tmp_path: Path) -> None:
    stub = StubFeather(
        [1, 2], {1: "acetylcholine"}, [(1, 2, 3.0), (1, 999, 3.0), (999, 2, 3.0)]
    )
    manifest, repo = build(stub, tmp_path)
    assert repo.load_graph().n_edges == 1
    assert manifest.edges_released == 3
    assert manifest.edges_dropped_unknown_node == 2


def test_duplicate_pairs_are_summed_and_reported(tmp_path: Path) -> None:
    """已發布的表可能列出同一對超過一次。相加是對的,但必須回報。"""
    stub = StubFeather([1, 2], {1: "acetylcholine"}, [(1, 2, 3.0), (1, 2, 4.0)])
    manifest, repo = build(stub, tmp_path)
    assert repo.load_graph().weight.tolist() == [7.0]
    assert manifest.duplicate_pairs_summed == 1


def test_autapses_are_kept(tmp_path: Path) -> None:
    """上游沒有排除自連結,我們也不排除。"""
    stub = StubFeather([1, 2], {1: "acetylcholine"}, [(1, 1, 2.0)])
    _, repo = build(stub, tmp_path)
    assert repo.load_graph().n_edges == 1


def test_no_weight_threshold_is_applied(tmp_path: Path) -> None:
    stub = StubFeather([1, 2], {1: "acetylcholine"}, [(1, 2, 1.0)])
    _, repo = build(stub, tmp_path)
    assert repo.load_graph().weight.tolist() == [1.0]


def test_a_graph_with_no_edges_still_builds(tmp_path: Path) -> None:
    """全靜默的圖是合法的,不該被當成失敗。"""
    manifest, repo = build(StubFeather([1, 2], {}, []), tmp_path)
    assert manifest.n_edges == 0
    assert repo.load_graph().n_neurons == 2


# --- CSR layout ---------------------------------------------------------

def test_rows_are_presynaptic_and_contiguous(tmp_path: Path) -> None:
    """kernel 快的理由:一個發放神經元的出邊是連續的一段。"""
    stub = StubFeather(
        [1, 2, 3],
        {1: "acetylcholine"},
        [(1, 3, 1.0), (1, 2, 2.0)],  # 刻意亂序
    )
    _, repo = build(stub, tmp_path)
    graph = repo.load_graph()

    assert graph.out_degree().tolist() == [2, 0, 0]
    # sort_indices() 之後,row 0 的 column 必須遞增。
    assert graph.col_idx[0:2].tolist() == [1, 2]
    assert graph.weight[0:2].tolist() == [2.0, 1.0]


# --- manifest -----------------------------------------------------------

def test_manifest_records_provenance_and_policy(tmp_path: Path) -> None:
    stub = StubFeather([1, 2], {1: "acetylcholine"}, [(1, 2, 3.0)])
    manifest, _ = build(stub, tmp_path)

    assert manifest.license == "CC BY 4.0"
    assert "Janelia" in manifest.attribution
    assert "glia" in manifest.node_policy
    assert "autapses kept" in manifest.edge_policy
    assert manifest.sources["stub.feather"]["sha256"] == "0" * 64
    assert manifest.built_at.endswith("Z")


def test_build_can_skip_saving(tmp_path: Path) -> None:
    stub = StubFeather([1, 2], {1: "acetylcholine"}, [(1, 2, 3.0)])
    repo = GraphRepo(
        graph_path=tmp_path / "graph.npz",
        nodes_path=tmp_path / "nodes.parquet",
        manifest_path=tmp_path / "manifest.json",
    )
    GraphBuilder(stub, repo).build(save=False)  # type: ignore[arg-type]
    assert repo.exists is False
