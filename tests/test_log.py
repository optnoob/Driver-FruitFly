"""flylight/log.py — 結構化欄位必須真的印出來。

這組測試存在的理由:loguru 預設的 sink 格式不印 extra,所以
`logger.info("event", k=v)` 的 k=v 會靜默消失。那不是日誌變醜,是資料沒了。
"""

from __future__ import annotations

import json as jsonlib

import pytest
from loguru import logger

from flylight.log import configure, silence


@pytest.fixture(autouse=True)
def _restore() -> None:
    yield
    silence()


def test_extra_fields_reach_the_output(capsys: pytest.CaptureFixture[str]) -> None:
    configure()
    logger.info("some.event", key="value", n=42)

    err = capsys.readouterr().err
    assert "some.event" in err
    assert "key" in err and "value" in err
    assert "42" in err


def test_a_message_without_extra_has_no_empty_dict(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure()
    logger.info("bare.event")

    err = capsys.readouterr().err
    assert "bare.event" in err
    assert "{}" not in err


def test_json_mode_emits_one_parseable_record(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure(json=True)
    logger.info("some.event", key="value", n=42)

    record = jsonlib.loads(capsys.readouterr().err.strip())
    assert record["record"]["message"] == "some.event"
    assert record["record"]["extra"] == {"key": "value", "n": 42}


def test_level_filter_applies(capsys: pytest.CaptureFixture[str]) -> None:
    configure(level="WARNING")
    logger.info("dropped.event")
    logger.warning("kept.event")

    err = capsys.readouterr().err
    assert "dropped.event" not in err
    assert "kept.event" in err


def test_configure_is_idempotent(capsys: pytest.CaptureFixture[str]) -> None:
    """重複呼叫不該讓每筆日誌出現兩次。"""
    configure()
    configure()
    logger.info("once.only")

    assert capsys.readouterr().err.count("once.only") == 1


def test_silence_stops_output(capsys: pytest.CaptureFixture[str]) -> None:
    configure()
    silence()
    logger.info("should.not.appear")

    assert capsys.readouterr().err == ""
