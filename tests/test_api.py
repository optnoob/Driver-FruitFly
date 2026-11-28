"""api layer — frame building, the CLI parser, and a live WebSocket round-trip.

    $PY -m pytest tests/test_api.py -q
"""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

import numpy as np
import pytest

from flylight.api.cli import build_parser, main
from flylight.api.frames import build_activity_frame, encode_jpeg
from flylight.api.ws_server import Broadcaster
from flylight.service.fly_runner import TickResult
from flylight.types.actions import FlyAction, MotorRates
from flylight.types.activity import ActivityFrame, Telemetry
from flylight.types.config import StreamConfig

N = 12
RATES = MotorRates(steer_left_hz=4.0, steer_right_hz=9.0, throttle_hz=7.0)


def tick_with(counts: np.ndarray, *, window_ms: float = 200.0) -> TickResult:
    return TickResult(
        simsec=400,
        action=FlyAction(throttle=0.1, steering=-0.25),
        rates=RATES,
        spike_counts=counts,
        window_ms=window_ms,
        speed=22.0,
        reward=0.8,
        crashed=False,
        episode=2,
        aversive_open=False,
        realtime_factor=3.5,
        ms_per_step=0.28,
        actions=7,
        collisions=1,
    )


def body_ids(n: int = N) -> np.ndarray:
    return np.arange(700_000, 700_000 + n, dtype=np.int64)


# --- frame building -----------------------------------------------------
#
# The frame shape is a CROSS-LANGUAGE CONTRACT with the template's
# src/lib/replay.ts:
#
#     type ActivityFrame = { time: number; values: [number, number][] }
#
# An earlier version of these tests asserted a shape I had guessed at
# ({t, bodyIds[], values[]}) without reading the template, so they passed while
# being wrong in every field name. They now assert the real thing.

def test_frame_reports_only_active_cells() -> None:
    counts = np.zeros(N, dtype=np.uint32)
    counts[[1, 5, 9]] = [1, 5, 2]

    frame = build_activity_frame(tick_with(counts), body_ids(), top_k=10)
    assert frame.activeCells == 3
    assert set(frame.body_ids) == {700_001, 700_005, 700_009}
    # 5 spikes in a 200 ms window = 25 Hz, and it is the frame peak.
    assert frame.peakRateHz == pytest.approx(25.0)
    assert max(v for _, v in frame.values) == pytest.approx(1.0)


def test_frame_time_is_in_seconds_not_simsec() -> None:
    """template 的時鐘是秒;送 simsec 會讓時間軸快 1000 倍。"""
    counts = np.zeros(N, dtype=np.uint32)
    counts[0] = 1
    # tick_with uses simsec=400, i.e. 0.4 s of simulated time.
    assert build_activity_frame(tick_with(counts), body_ids(), top_k=10).time == (
        pytest.approx(0.4)
    )


def test_frame_values_are_id_value_pairs() -> None:
    """不是兩個平行陣列 —— BrainScene 直接解構 [id, value]。"""
    counts = np.zeros(N, dtype=np.uint32)
    counts[3] = 2

    values = build_activity_frame(tick_with(counts), body_ids(), top_k=10).values
    assert len(values) == 1
    body_id, value = values[0]
    assert body_id == 700_003
    assert value == pytest.approx(1.0)


def test_frame_values_are_relative_to_the_frame_peak() -> None:
    """亮度是相對活動量,不是 Hz —— 絕對尺度在 peakRateHz。"""
    counts = np.zeros(N, dtype=np.uint32)
    counts[[0, 1]] = [2, 4]

    pairs = dict(build_activity_frame(tick_with(counts), body_ids(), top_k=10).values)
    assert pairs[700_001] == pytest.approx(1.0)
    assert pairs[700_000] == pytest.approx(0.5)


def test_frame_respects_top_k() -> None:
    counts = np.arange(1, N + 1, dtype=np.uint32)
    frame = build_activity_frame(tick_with(counts), body_ids(), top_k=3)

    assert len(frame.values) == 3
    assert set(frame.body_ids) == {700_009, 700_010, 700_011}
    # activeCells 仍報真實總數,不是被截斷後的數量。
    assert frame.activeCells == N


def test_silent_brain_yields_an_empty_frame() -> None:
    """沒有活動就是空的,不捏造。"""
    frame = build_activity_frame(
        tick_with(np.zeros(N, dtype=np.uint32)), body_ids(), top_k=10
    )
    assert frame.values == []
    assert frame.peakRateHz == 0.0
    assert frame.activeCells == 0


def test_frame_rejects_a_mismatched_node_table() -> None:
    counts = np.ones(N, dtype=np.uint32)
    with pytest.raises(ValueError, match="not built together"):
        build_activity_frame(tick_with(counts), body_ids(n=N + 1), top_k=10)


def test_frame_carries_telemetry_and_provenance() -> None:
    counts = np.zeros(N, dtype=np.uint32)
    counts[0] = 3

    frame = build_activity_frame(
        tick_with(counts), body_ids(), top_k=10,
        provenance={"nNeurons": 166_700},
    )
    assert frame.telemetry.rate_steer_right_hz == 9.0
    assert frame.telemetry.collisions == 1
    assert frame.telemetry.actions == 7
    assert frame.provenance["nNeurons"] == 166_700


def test_frame_serialises_to_the_typescript_contract() -> None:
    """這個測試就是我原本該先寫的那個。欄位名與 values 的形狀都要釘住。"""
    counts = np.zeros(N, dtype=np.uint32)
    counts[0] = 1

    payload = json.loads(json.dumps(
        build_activity_frame(tick_with(counts), body_ids(), top_k=10).to_dict()
    ))
    assert set(payload) == {
        "time", "values", "peakRateHz", "activeCells", "windowMs",
        "telemetry", "provenance", "envFrame",
    }
    # replay.ts: every entry is a 2-element [safe integer, number in [0,1]].
    for pair in payload["values"]:
        assert isinstance(pair, list) and len(pair) == 2
        assert isinstance(pair[0], int)
        assert 0.0 <= pair[1] <= 1.0
    assert set(payload["telemetry"]) >= {
        "rate_steer_left_hz", "rate_steer_right_hz", "rate_throttle_hz",
        "throttle", "steering", "speed", "envReward", "crashed",
        "aversiveActive", "collisions", "episodes", "actions",
        "realtimeFactor", "msPerStep",
    }


def test_duplicate_body_ids_are_rejected() -> None:
    """UI 端的 validator 會拒絕,但不該讓它先收到壞資料。"""
    with pytest.raises(ValueError, match="duplicate body ID"):
        ActivityFrame(
            time=0.0, values=[(1, 0.5), (1, 0.5)], peakRateHz=1.0,
            activeCells=2, windowMs=200.0, telemetry=_blank_telemetry(),
        )


def test_unnormalised_values_are_rejected() -> None:
    """replay.ts 要求 [0, 1];超出範圍在這裡就要擋掉。"""
    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
        ActivityFrame(
            time=0.0, values=[(1, 1.5)], peakRateHz=1.0,
            activeCells=1, windowMs=200.0, telemetry=_blank_telemetry(),
        )


def test_negative_time_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        ActivityFrame(
            time=-1.0, values=[], peakRateHz=0.0,
            activeCells=0, windowMs=200.0, telemetry=_blank_telemetry(),
        )


def _blank_telemetry() -> Telemetry:
    return Telemetry(
        rate_steer_left_hz=0.0, rate_steer_right_hz=0.0, rate_throttle_hz=0.0,
        throttle=0.0, steering=0.0, speed=0.0, envReward=0.0, crashed=False,
        aversiveActive=False, collisions=0, episodes=0, actions=0,
        realtimeFactor=0.0, msPerStep=0.0,
    )


# --- jpeg ---------------------------------------------------------------

def test_jpeg_encodes_a_render() -> None:
    rgb = np.random.default_rng(0).integers(0, 255, (16, 32, 3), dtype=np.uint8)
    encoded = encode_jpeg(rgb, quality=70)
    assert encoded is not None
    import base64

    assert base64.b64decode(encoded)[:2] == b"\xff\xd8"  # JPEG SOI


def test_jpeg_of_nothing_is_none() -> None:
    """render 停用時不該造一張假圖。"""
    assert encode_jpeg(None, quality=70) is None


# --- websocket round-trip ----------------------------------------------

@pytest.fixture
def broadcaster() -> Broadcaster:
    bc = Broadcaster(StreamConfig(host="127.0.0.1", port=8799))
    bc.start()
    yield bc
    bc.stop()


def test_send_with_no_clients_is_a_noop(broadcaster: Broadcaster) -> None:
    """沒有 client 時不做序列化 —— 那是每格 2 MB 的工作。"""
    counts = np.zeros(N, dtype=np.uint32)
    counts[0] = 1
    assert broadcaster.send(
        build_activity_frame(tick_with(counts), body_ids(), top_k=10)
    ) is False
    assert broadcaster.sent == 0


def test_a_client_receives_the_frame(broadcaster: Broadcaster) -> None:
    import websockets

    counts = np.zeros(N, dtype=np.uint32)
    counts[3] = 4
    frame = build_activity_frame(tick_with(counts), body_ids(), top_k=10)
    received: list[dict[str, object]] = []

    async def client() -> None:
        url = f"ws://{broadcaster.cfg.host}:{broadcaster.cfg.port}"
        async with websockets.connect(url) as ws:
            # 連上之後才送,否則 broadcast 會看到零個 client。
            await asyncio.sleep(0.1)
            threading.Thread(target=broadcaster.send, args=(frame,)).start()
            raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
            received.append(json.loads(raw))

    asyncio.run(client())

    assert len(received) == 1
    # Over the wire, values are [id, value] pairs - the template's shape.
    assert received[0]["values"] == [[700_003, 1.0]]
    assert received[0]["time"] == pytest.approx(0.4)
    assert received[0]["peakRateHz"] == pytest.approx(20.0)
    assert received[0]["telemetry"]["speed"] == 22.0


def test_double_start_is_rejected(broadcaster: Broadcaster) -> None:
    with pytest.raises(RuntimeError, match="already started"):
        broadcaster.start()


# --- CLI ----------------------------------------------------------------

@pytest.mark.parametrize(
    "command",
    ["probe-schema", "build-graph", "bench", "calibrate", "run", "export-actsec"],
)
def test_every_subcommand_parses(command: str) -> None:
    args = build_parser().parse_args([command])
    assert args.command == command
    assert callable(args.func)


def test_a_missing_subcommand_is_an_error() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_run_defaults_to_unbounded() -> None:
    assert build_parser().parse_args(["run"]).actions == 0


def test_calibrate_takes_a_gain_list() -> None:
    args = build_parser().parse_args(["calibrate", "--gains", "0.1,0.2"])
    assert args.gains == "0.1,0.2"


@pytest.fixture
def no_data(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """把 repo 指向空目錄。

    原本這兩個測試直接呼叫 main(),靠「資料還沒下載」來斷言失敗路徑。下載完成
    後它們就壞了 —— 更糟的是 build-graph 真的跑起來,對真實的 data/derived/
    寫了 205 MB 並讓整個 suite 慢了兩分鐘。測試不該依賴磁碟上有沒有 1 GB 的檔,
    也不該有真實副作用。
    """
    from flylight.repo import feather_repo, graph_repo
    from flylight.service import graph_builder

    # 先抓住原始 class:下面會把同名 attribute 換掉,factory 若在那之後才查名,
    # 就會呼叫到自己。
    real_feather = feather_repo.FeatherRepo
    real_graph_repo = graph_repo.GraphRepo

    def empty_feather() -> feather_repo.FeatherRepo:
        return real_feather(
            tmp_path / "edges.feather",
            tmp_path / "annotations.feather",
            tmp_path / "nt.feather",
        )

    def empty_graph_repo() -> graph_repo.GraphRepo:
        return real_graph_repo(
            tmp_path / "graph.npz", tmp_path / "nodes.parquet", tmp_path / "m.json"
        )

    monkeypatch.setattr(feather_repo, "FeatherRepo", empty_feather)
    monkeypatch.setattr(graph_builder, "FeatherRepo", empty_feather)
    monkeypatch.setattr(graph_builder, "GraphRepo", empty_graph_repo)


def test_missing_data_fails_with_one_line_not_a_traceback(
    no_data: None, capsys: pytest.CaptureFixture[str]
) -> None:
    """可行動的失敗:使用者該看到一行,不是一串 traceback。"""
    assert main(["probe-schema"]) == 1
    out = capsys.readouterr()
    assert "Traceback" not in out.out
    assert "not downloaded" in out.out


def test_build_graph_without_data_returns_nonzero(no_data: None) -> None:
    assert main(["build-graph"]) == 1


def test_port_in_use_names_the_real_cause(broadcaster: Broadcaster) -> None:
    """啟動失敗在背景 thread,呼叫端只會看到 timeout —— 真正的原因要被講出來。

    佔用 port 最常見的來源就是上一個 worker 沒被收掉。
    """
    second = Broadcaster(broadcaster.cfg)
    try:
        with pytest.raises(OSError, match="already in use"):
            second.start(timeout=5.0)
    finally:
        second.stop()
