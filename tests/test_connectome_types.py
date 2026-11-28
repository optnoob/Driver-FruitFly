"""types/connectome.py — 邊界驗證與 group 取用。

    $PY -m pytest tests/test_connectome_types.py -q
"""

from __future__ import annotations

import numpy as np
import pytest
from factories import make_graph

from flylight.types.connectome import GraphArrays, GraphManifest, NeuronGroup, NodeTable


def arrays(
    row_ptr: list[int], col_idx: list[int], weight: list[float]
) -> dict[str, np.ndarray]:
    return {
        "row_ptr": np.array(row_ptr, dtype=np.uint32),
        "col_idx": np.array(col_idx, dtype=np.uint32),
        "weight": np.array(weight, dtype=np.float32),
    }


# --- GraphArrays: 邊界驗證 ----------------------------------------------

def test_valid_csr_reports_its_shape() -> None:
    # N = 2, so column indices may only be 0 or 1.
    g = GraphArrays(**arrays([0, 2, 3], [1, 0, 0], [1.0, -1.0, 0.5]))
    assert (g.n_neurons, g.n_edges) == (2, 3)
    assert g.out_degree().tolist() == [2, 1]
    assert g.nbytes == 3 * 4 + 3 * 4 + 3 * 4


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (arrays([0], [], []), "length N \\+ 1"),
        (arrays([0, 1], [0, 0], [1.0]), "same length"),
        (arrays([1, 2], [0, 0], [1.0, 1.0]), "start at 0"),
        (arrays([0, 1], [0], [1.0, 1.0]), "same length"),
        # Endpoints are valid (0 .. E), so only the monotonicity check can fire.
        (arrays([0, 2, 1, 2], [0, 0], [1.0, 1.0]), "non-decreasing"),
        (arrays([0, 1], [5], [1.0]), "out of range"),
    ],
)
def test_malformed_csr_is_rejected(kwargs: dict[str, np.ndarray], match: str) -> None:
    """錯的檔不該被寫出去,所以驗證在型別層,不在 kernel。"""
    with pytest.raises(ValueError, match=match):
        GraphArrays(**kwargs)


def test_non_finite_weight_is_rejected() -> None:
    bad = arrays([0, 1], [0], [1.0])
    bad["weight"] = np.array([np.nan], dtype=np.float32)
    with pytest.raises(ValueError, match="NaN or inf"):
        GraphArrays(**bad)


def test_wrong_dtype_is_rejected() -> None:
    bad = arrays([0, 1], [0], [1.0])
    bad["col_idx"] = bad["col_idx"].astype(np.int64)
    with pytest.raises(ValueError, match="col_idx must be uint32"):
        GraphArrays(**bad)


def test_graph_with_no_edges_is_valid() -> None:
    """全靜默的圖是合法的 —— 不該被當成格式錯誤。"""
    g = GraphArrays(**arrays([0, 0, 0], [], []))
    assert (g.n_neurons, g.n_edges) == (2, 0)


def test_row_ptr_length_defines_n() -> None:
    assert make_graph(n=8).n_neurons == 8


# --- NodeTable ----------------------------------------------------------

def test_node_table_indices_are_dense(nodes: NodeTable) -> None:
    assert nodes.indices.tolist() == list(range(len(nodes)))
    assert nodes.indices.dtype == np.uint32


def test_duplicate_body_ids_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicates"):
        NodeTable(
            body_id=np.array([1, 1], dtype=np.int64),
            cell_type=np.array(["a", "b"], dtype=object),
            superclass=np.array(["x", "x"], dtype=object),
            xyz=np.zeros((2, 3), dtype=np.float32),
        )


def test_ragged_node_table_is_rejected() -> None:
    with pytest.raises(ValueError, match="xyz must be"):
        NodeTable(
            body_id=np.array([1, 2], dtype=np.int64),
            cell_type=np.array(["a", "b"], dtype=object),
            superclass=np.array(["x", "x"], dtype=object),
            xyz=np.zeros((3, 3), dtype=np.float32),
        )


def test_missing_positions_are_counted_not_filled(nodes: NodeTable) -> None:
    """缺測量值永遠不補。"""
    assert nodes.n_with_position == len(nodes) - 1


def test_group_matches_types_exactly(nodes: NodeTable) -> None:
    """精確比對:R8 不該被掃進 R1-R6。"""
    # MaleCNS v1.0 把外層感光細胞記成單一個 type "R1-R6"(見 factories.py)。
    photo = nodes.group("R1-R6")
    assert len(photo) == 601  # 600 + 那顆無座標的
    # 逐個 R1…R6 去配會一顆都配不到 —— 這正是真實詞彙踩過的坑。
    assert len(nodes.group("R1", "R2", "R3", "R4", "R5", "R6")) == 0
    assert nodes.group("R8") is not None
    assert len(nodes.group("R8")) == 0


def test_group_of_unknown_type_is_empty_not_an_error(nodes: NodeTable) -> None:
    assert len(nodes.group("NoSuchType")) == 0


def test_group_requires_a_type_name(nodes: NodeTable) -> None:
    with pytest.raises(ValueError, match="at least one type name"):
        nodes.group()


def test_group_carries_matching_body_ids(nodes: NodeTable) -> None:
    g = nodes.group("DNpe017")
    assert len(g) == 3
    assert np.array_equal(g.body_ids, nodes.body_id[g.indices])


def test_type_counts_ignores_untyped(nodes: NodeTable) -> None:
    counts = nodes.type_counts()
    assert counts["DNp20"] == 8
    assert counts["PPL101"] == 2


# --- NeuronGroup --------------------------------------------------------

def test_midline_split_is_bilateral(nodes: NodeTable) -> None:
    left, right = nodes.group("DNp20").split_by_midline()
    assert len(left) == 4
    assert len(right) == 4
    assert (left.xyz[:, 0] < 0).all()
    assert (right.xyz[:, 0] >= 0).all()


def test_midline_split_drops_cells_without_position() -> None:
    """猜一顆 soma 在哪一側就是捏造,所以兩邊都不收。"""
    g = NeuronGroup(
        name="t",
        indices=np.array([0, 1], dtype=np.uint32),
        body_ids=np.array([10, 11], dtype=np.int64),
        xyz=np.array([[-1.0, 0, 0], [np.nan, np.nan, np.nan]], dtype=np.float32),
    )
    left, right = g.split_by_midline()
    assert len(left) == 1
    assert len(right) == 0


def test_ragged_group_is_rejected() -> None:
    with pytest.raises(ValueError, match="ragged"):
        NeuronGroup(
            name="t",
            indices=np.array([0, 1], dtype=np.uint32),
            body_ids=np.array([10], dtype=np.int64),
            xyz=np.zeros((2, 3), dtype=np.float32),
        )


# --- GraphManifest ------------------------------------------------------

def test_manifest_roundtrips(manifest: GraphManifest) -> None:
    assert GraphManifest.from_dict(manifest.to_dict()) == manifest


def test_manifest_ignores_unknown_fields(manifest: GraphManifest) -> None:
    """舊 manifest 仍要能讀。"""
    raw = manifest.to_dict() | {"some_future_field": 42}
    assert GraphManifest.from_dict(raw).n_neurons == manifest.n_neurons


def test_manifest_states_its_licence_by_default() -> None:
    m = GraphManifest(built_at="now")
    assert m.license == "CC BY 4.0"
    assert "Janelia" in m.attribution
