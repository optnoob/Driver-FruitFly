"""repo layer — graph roundtrip, actsec CSV + rotation, adapter contracts.

    $PY -m pytest tests/test_repo.py -q
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from factories import make_graph, make_nodes

from flylight.repo.actsec_store import HEADER, ActsecStore
from flylight.repo.graph_repo import GraphRepo
from flylight.types.actions import SUBJECT_ENV, SUBJECT_MOTOR, ActExecType, ActsecRow
from flylight.types.config import LIFConfig, RetinaConfig, StoreConfig
from flylight.types.connectome import GraphManifest
from flylight.types.ports import EnvPort, KernelPort, StepResult


@pytest.fixture
def repo(tmp_path: Path) -> GraphRepo:
    return GraphRepo(
        graph_path=tmp_path / "graph.npz",
        nodes_path=tmp_path / "nodes.parquet",
        manifest_path=tmp_path / "manifest.json",
    )


@pytest.fixture
def store(tmp_path: Path) -> ActsecStore:
    return ActsecStore(StoreConfig(directory=tmp_path / "actsec", retention_days=14))


def row(simsec: int, exec_type: str, subject: str = SUBJECT_ENV) -> ActsecRow:
    return ActsecRow(
        simsec=simsec, subjectID=subject, groupID=None,
        exec_type=exec_type, exec_detail={"speed": 20.5, "nested": {"a": 1}},
    )


# --- GraphRepo ----------------------------------------------------------

def test_graph_roundtrips(repo: GraphRepo, manifest: GraphManifest) -> None:
    nodes = make_nodes()
    graph = make_graph(n=len(nodes))
    aligned = GraphManifest(built_at=manifest.built_at, n_neurons=len(nodes))

    repo.save(graph, nodes, aligned)
    assert repo.exists

    loaded_graph, loaded_nodes, loaded_manifest = repo.load()
    assert np.array_equal(loaded_graph.row_ptr, graph.row_ptr)
    assert np.array_equal(loaded_graph.col_idx, graph.col_idx)
    assert np.array_equal(loaded_graph.weight, graph.weight)
    assert np.array_equal(loaded_nodes.body_id, nodes.body_id)
    assert loaded_manifest.n_neurons == len(nodes)


def test_roundtrip_preserves_missing_positions(
    repo: GraphRepo, manifest: GraphManifest
) -> None:
    """NaN 必須是 NaN,不能在 parquet 來回時變成 0。"""
    nodes = make_nodes()
    repo.save(make_graph(n=len(nodes)), nodes, manifest)
    assert repo.load_nodes().n_with_position == nodes.n_with_position


def test_roundtrip_preserves_cell_types(repo: GraphRepo, manifest: GraphManifest) -> None:
    nodes = make_nodes()
    repo.save(make_graph(n=len(nodes)), nodes, manifest)
    assert repo.load_nodes().type_counts() == nodes.type_counts()


def test_save_rejects_misaligned_node_count(
    repo: GraphRepo, manifest: GraphManifest
) -> None:
    """寫出對不上的檔比不寫更糟。"""
    with pytest.raises(ValueError, match="not built together"):
        repo.save(make_graph(n=8), make_nodes(), manifest)


def test_load_of_a_mismatched_pair_is_caught(
    repo: GraphRepo, manifest: GraphManifest
) -> None:
    """磁碟上可能是兩次不同 build 的殘留,讀的時候要再檢查一次。"""
    nodes = make_nodes()
    repo.save(make_graph(n=len(nodes)), nodes, manifest)
    # 偷換成一張比較小的圖,模擬殘留檔。
    np.savez(
        repo.graph_path,
        **{k: v for k, v in zip(
            ("row_ptr", "col_idx", "weight"),
            (make_graph(n=8).row_ptr, make_graph(n=8).col_idx, make_graph(n=8).weight),
            strict=True,
        )},
    )
    with pytest.raises(ValueError, match="not built together"):
        repo.load()


def test_missing_artefacts_say_how_to_build(repo: GraphRepo) -> None:
    assert repo.exists is False
    with pytest.raises(FileNotFoundError, match="build-graph"):
        repo.load_graph()


def test_corrupt_graph_is_rejected_on_load(repo: GraphRepo) -> None:
    """GraphArrays 的驗證在 load 路徑上也要生效。"""
    repo.graph_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        repo.graph_path,
        row_ptr=np.array([0, 1], dtype=np.uint32),
        col_idx=np.array([99], dtype=np.uint32),  # 超出 N
        weight=np.array([1.0], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="out of range"):
        repo.load_graph()


def test_nodes_parquet_missing_a_column_is_actionable(
    repo: GraphRepo, manifest: GraphManifest
) -> None:
    import pandas as pd

    nodes = make_nodes()
    repo.save(make_graph(n=len(nodes)), nodes, manifest)
    pd.read_parquet(repo.nodes_path).drop(columns=["cell_type"]).to_parquet(
        repo.nodes_path, index=False
    )
    with pytest.raises(KeyError, match="build-graph"):
        repo.load_nodes()


# --- ActsecStore --------------------------------------------------------

def test_timeline_roundtrips_through_csv(store: ActsecStore) -> None:
    rows = [row(10, ActExecType.DECIDE, SUBJECT_MOTOR), row(20, ActExecType.STEP)]
    store.flush_timeline(rows)

    back = store.read_day()
    assert [r["simsec"] for r in back] == [10, 20]
    assert back[0]["subjectID"] == SUBJECT_MOTOR
    # 嵌套的 detail 經 JSON 來回後仍完整。
    assert back[1]["exec_detail"]["nested"] == {"a": 1}


def test_header_is_written_once(store: ActsecStore) -> None:
    store.flush_timeline([row(1, ActExecType.STEP)])
    store.flush_timeline([row(2, ActExecType.STEP)])

    text = store.path_for().read_text(encoding="utf-8")
    assert text.count(",".join(HEADER)) == 1
    assert len(store.read_day()) == 2


def test_absent_group_id_roundtrips_as_none(store: ActsecStore) -> None:
    store.flush_timeline([row(1, ActExecType.STEP)])
    assert store.read_day()[0]["groupID"] is None


def test_reading_a_day_with_no_file_is_empty(store: ActsecStore) -> None:
    assert store.read_day() == []


def test_rotation_drops_only_expired_days(store: ActsecStore) -> None:
    now = datetime(2026, 11, 28, tzinfo=UTC)
    store.flush_timeline([row(1, ActExecType.STEP)], day=now - timedelta(days=20))
    store.flush_timeline([row(2, ActExecType.STEP)], day=now - timedelta(days=3))

    removed = store.rotate(now=now)
    assert len(removed) == 1
    assert store.read_day(now - timedelta(days=3)) != []
    assert store.read_day(now - timedelta(days=20)) == []


def test_rotation_keeps_unparseable_filenames(store: ActsecStore) -> None:
    """寧可留下不明的檔,也不要誤刪別人的資料。"""
    store.directory.mkdir(parents=True, exist_ok=True)
    stray = store.directory / "actsec-not-a-date.csv"
    stray.write_text("x", encoding="utf-8")

    assert store.rotate(now=datetime(2030, 1, 1, tzinfo=UTC)) == []
    assert stray.exists()


def test_rotation_on_a_missing_directory_is_a_noop(store: ActsecStore) -> None:
    assert store.rotate() == []


# --- port contracts -----------------------------------------------------

class FakeKernel:
    """KernelPort 的最小實作。service 可以靠這個測,不需要 Rust toolchain。"""

    def __init__(self, n: int = 8) -> None:
        self._n = n
        self._counts = np.zeros(n, dtype=np.uint32)
        self._t = 0.0

    @property
    def n_neurons(self) -> int:
        return self._n

    @property
    def n_edges(self) -> int:
        return 0

    @property
    def time_ms(self) -> float:
        return self._t

    def inject(self, indices: np.ndarray, currents: np.ndarray) -> None:
        self._counts[indices.astype(np.int64)] += 1

    def run(self, n_steps: int) -> None:
        self._t += n_steps

    def drain_spike_counts(self) -> np.ndarray:
        out, self._counts = self._counts.copy(), np.zeros(self._n, dtype=np.uint32)
        return out

    def peek_spike_counts(self) -> np.ndarray:
        return self._counts.copy()

    def voltages(self) -> np.ndarray:
        return np.zeros(self._n, dtype=np.float32)

    def reset(self, seed: int = 0, jitter: float = 0.0) -> None:
        self._counts[:] = 0
        self._t = 0.0


def test_fake_kernel_satisfies_the_port() -> None:
    assert isinstance(FakeKernel(), KernelPort)


def test_drain_consumes_the_window_but_peek_does_not() -> None:
    """UI 不該吃掉 motor 依賴的那個窗口。"""
    k = FakeKernel()
    k.inject(np.array([0, 1], dtype=np.uint32), np.ones(2, dtype=np.float32))

    assert k.peek_spike_counts().sum() == 2
    assert k.peek_spike_counts().sum() == 2, "peek must not consume"
    assert k.drain_spike_counts().sum() == 2
    assert k.drain_spike_counts().sum() == 0, "drain must consume"


def test_step_result_reports_why_the_episode_ended() -> None:
    obs = np.zeros((4, 16, 8), dtype=np.float32)
    assert StepResult(obs, 0.0, True, False, True, 20.0).reason == "terminated"
    assert StepResult(obs, 0.0, False, True, False, 20.0).reason == "truncated"
    running = StepResult(obs, 0.0, False, False, False, 20.0)
    assert running.reason == "running"
    assert running.done is False


def test_lif_config_rejects_impossible_parameters() -> None:
    with pytest.raises(ValueError, match="must be > 0"):
        LIFConfig(tau_m_ms=0.0)
    with pytest.raises(ValueError, match="v_thresh must exceed"):
        LIFConfig(v_thresh=0.0, v_reset=0.0)


def test_gym_config_takes_its_shape_from_the_retina() -> None:
    """兩邊不可能對不上(DRY)。"""
    from flylight.types.config import EnvConfig

    retina = RetinaConfig(shape=(64, 32))
    cfg = EnvConfig(policy_hz=5).gym_config(retina)
    assert cfg["observation"]["observation_shape"] == (64, 32)
    assert cfg["action"]["type"] == "ContinuousAction"
    assert cfg["policy_frequency"] == 5


def test_steps_per_action_is_brain_time_per_decision() -> None:
    from flylight.types.config import Config, EnvConfig

    assert Config(env=EnvConfig(policy_hz=5)).steps_per_action == 200
    assert Config(env=EnvConfig(policy_hz=10)).steps_per_action == 100


# --- adapters that need the real SDKs ----------------------------------

def test_kernel_adapter_reports_a_missing_toolchain() -> None:
    """沒 build Rust 擴充模組時要給可行動的訊息,不是 traceback。"""
    from flylight.repo.kernel_adapter import kernel_available

    if kernel_available():
        pytest.skip("flylight_kernel is built; nothing to assert about its absence")

    from flylight.repo.kernel_adapter import RustKernel

    with pytest.raises(ImportError, match="maturin develop"):
        RustKernel(make_graph(), LIFConfig())


def test_highway_adapter_satisfies_the_port() -> None:
    pytest.importorskip("highway_env")
    from flylight.repo.env_adapter import HighwayEnvAdapter

    env = HighwayEnvAdapter(render=False)
    try:
        assert isinstance(env, EnvPort)
    finally:
        env.close()
