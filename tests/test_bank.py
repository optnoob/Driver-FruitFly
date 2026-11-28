"""Bank layer tests — step B4 of docs/plan/0001.

No connectome download, no Rust kernel, no env. Pure accounting.

    $PY -m pytest tests/test_bank.py -q
"""

from __future__ import annotations

import pytest

from flylight.bank import Actsec_bank, Simsec_bank
from flylight.types.actions import (
    CANCELLED,
    SUBJECT_ENV,
    SUBJECT_MOTOR,
    ActExecType,
    FlyAction,
    MotorRates,
)

RATES = MotorRates(steer_left_hz=4.0, steer_right_hz=9.0, throttle_hz=7.0)
ACTION = FlyAction(throttle=0.1, steering=-0.25)


@pytest.fixture
def act() -> Actsec_bank:
    return Actsec_bank()


# --- base: deposit / withdraw -------------------------------------------

def test_withdraw_moves_right_into_past() -> None:
    bank = Simsec_bank("t")
    bank.deposit_signal(10, "a", "x", {})
    assert bank.pending_count() == 1

    got = bank.withdraw_signal(10)
    assert len(got) == 1
    assert bank.pending_count() == 0
    assert len(bank.balance_past[10]) == 1


def test_withdraw_of_unknown_simsec_is_empty() -> None:
    bank = Simsec_bank("t")
    assert bank.withdraw_signal(99) == []


def test_withdraw_does_not_skip_adjacent_entries() -> None:
    """原版註解的重點:迴圈內 mutate 原 list 會令 iterator 跳過下一個 element。

    三筆同 subject/type 必須一次全部取出,不能漏掉相鄰的。
    """
    bank = Simsec_bank("t")
    for _ in range(3):
        bank.deposit_signal(5, "a", "x", {})
    assert len(bank.withdraw_signal(5, "a", "x")) == 3
    assert bank.pending_count() == 0


@pytest.mark.parametrize(
    ("subject", "exec_type", "expected"),
    [
        (None, None, 3),      # match all
        ("a", None, 2),       # by subject
        (None, "x", 2),       # by type
        ("a", "x", 1),        # by both
        ("zzz", None, 0),     # no match
    ],
)
def test_withdraw_filters(subject: str | None, exec_type: str | None, expected: int) -> None:
    bank = Simsec_bank("t")
    bank.deposit_signal(1, "a", "x", {})
    bank.deposit_signal(1, "a", "y", {})
    bank.deposit_signal(1, "b", "x", {})
    assert len(bank.withdraw_signal(1, subject, exec_type)) == expected


def test_cancel_does_not_land_in_past() -> None:
    """沒做過的事不能混進做過的事裡,否則時間軸會說謊。"""
    bank = Simsec_bank("t")
    bank.deposit_signal(3, "a", "x", {})
    cancelled = bank.cancel_signal(3, "a", "x")

    assert len(cancelled) == 1
    assert bank.balance_past[3] == [], "cancelled must not look executed"
    assert len(bank.balance_cancel[3]) == 1
    assert bank.pending_count() == 0


def test_transfer_is_not_implemented() -> None:
    bank = Simsec_bank("t")
    with pytest.raises(NotImplementedError):
        bank.transfer(Simsec_bank("u"), 1)


# --- isClearWithdrawn ---------------------------------------------------

def test_unwithdrawn_right_is_detected() -> None:
    bank = Simsec_bank("t")
    bank.deposit_signal(7, "a", "x", {})
    assert bank.isClearWithdrawn(7) is False


def test_skipped_simsec_is_detected() -> None:
    """跨過了一個沒被行使的 simsec —— 這正是 bank 要讓它變大聲的事。"""
    bank = Simsec_bank("t")
    bank.deposit_signal(4, "a", "x", {})   # 從未 withdraw
    bank.deposit_signal(9, "a", "x", {})
    bank.withdraw_signal(9)
    assert bank.isClearWithdrawn(9) is False, "simsec 4 still owed but 9 reported clear"


def test_clean_history_is_clear() -> None:
    bank = Simsec_bank("t")
    bank.deposit_signal(4, "a", "x", {})
    bank.withdraw_signal(4)
    assert bank.isClearWithdrawn(9) is True


def test_unregistered_simsec_with_clean_history_is_clear() -> None:
    assert Simsec_bank("t").isClearWithdrawn(0) is True


# --- Actsec_bank: record-only -------------------------------------------

def test_records_never_sit_pending(act: Actsec_bank) -> None:
    """紀錄型:存了就取,不會留在待執行。"""
    act.record_decide(100, ACTION, RATES, window_ms=200.0)
    act.record_step(100, speed=22.5, reward=0.8, action=ACTION)
    act.record_collide(100, episode=3, speed_at_impact=22.5)
    act.record_reset(100, episode=3, reason="terminated")

    assert act.pending_count() == 0
    assert act.isClearWithdrawn(100) is True
    assert len(act.balance_past[100]) == 4


def test_decide_keeps_the_rates_it_was_decoded_from(act: Actsec_bank) -> None:
    act.record_decide(50, ACTION, RATES, window_ms=200.0)
    detail = act.balance_past[50][0].exec_detail
    assert detail["rate_l"] == 4.0
    assert detail["rate_r"] == 9.0
    assert detail["asymmetry"] == 5.0
    assert detail["steering"] == -0.25


def test_step_keeps_the_action_it_executed(act: Actsec_bank) -> None:
    act.record_step(50, speed=18.0, reward=0.5, action=ACTION)
    detail = act.balance_past[50][0].exec_detail
    assert detail["action"] == [0.1, -0.25]
    assert detail["speed"] == 18.0


def test_reset_always_states_the_brain_persisted(act: Actsec_bank) -> None:
    """episode 邊界是 env 事件,不是腦事件。"""
    act.record_reset(10, episode=1, reason="truncated")
    assert act.balance_past[10][0].exec_detail["brain_state_kept"] is True


def test_episode_summary_counts_only_outcomes(act: Actsec_bank) -> None:
    act.record_collide(10, episode=1, speed_at_impact=20.0)
    act.record_collide(20, episode=1, speed_at_impact=18.0)
    act.record_reset(21, episode=1, reason="terminated")
    act.record_step(22, speed=0.0, reward=0.0, action=ACTION)  # 不應被計入

    summary = act.episode_summary()
    assert summary[SUBJECT_ENV][ActExecType.COLLIDE] == 2
    assert summary[SUBJECT_ENV][ActExecType.RESET] == 1
    assert ActExecType.STEP not in summary[SUBJECT_ENV]


def test_episode_summary_is_empty_before_anything_happens(act: Actsec_bank) -> None:
    assert act.episode_summary() == {}


# --- mismatch: recorded by the caller, never self-verified --------------

def test_mismatch_stores_whatever_the_caller_passed(act: Actsec_bank) -> None:
    """本帳不自行驗證;要記什麼由 service 決定。"""
    act.record_mismatch(300, SUBJECT_MOTOR, {"decided": True, "stepped": False})

    detail = act.balance_past[300][0].exec_detail
    assert detail == {"decided": True, "stepped": False}
    assert act.episode_summary()[SUBJECT_MOTOR][ActExecType.MISMATCH] == 1


def test_mismatch_detail_is_copied_not_aliased(act: Actsec_bank) -> None:
    """caller 之後改自己的 dict,不該改到已記下的那一筆。"""
    detail = {"decided": True}
    act.record_mismatch(10, SUBJECT_MOTOR, detail)
    detail["decided"] = False

    assert act.balance_past[10][0].exec_detail["decided"] is True


# --- read_actsec --------------------------------------------------------

def test_read_actsec_reports_every_record(act: Actsec_bank) -> None:
    act.record_decide(10, ACTION, RATES, window_ms=200.0)
    act.record_step(10, speed=20.0, reward=0.5, action=ACTION)

    rows = act.read_actsec()
    assert [r["exec_type"] for r in rows] == [
        str(ActExecType.DECIDE), str(ActExecType.STEP),
    ]
    assert [r["subjectID"] for r in rows] == [SUBJECT_MOTOR, SUBJECT_ENV]


def test_read_actsec_is_sorted_by_simsec(act: Actsec_bank) -> None:
    act.record_step(300, speed=1.0, reward=0.0, action=ACTION)
    act.record_step(100, speed=1.0, reward=0.0, action=ACTION)
    act.record_step(200, speed=1.0, reward=0.0, action=ACTION)

    simsecs = [r["simsec"] for r in act.read_actsec()]
    assert simsecs == sorted(simsecs) == [100, 200, 300]


def test_read_actsec_keeps_within_simsec_call_order(act: Actsec_bank) -> None:
    """同秒維持 record 的呼叫順序:decide 必須排在它造成的 step 之前。"""
    act.record_decide(10, ACTION, RATES, window_ms=200.0)
    act.record_step(10, speed=20.0, reward=0.5, action=ACTION)
    act.record_collide(10, episode=1, speed_at_impact=20.0)

    types = [r["exec_type"] for r in act.read_actsec()]
    assert types == [
        str(ActExecType.DECIDE), str(ActExecType.STEP), str(ActExecType.COLLIDE),
    ]


def test_read_actsec_marks_cancelled_records(act: Actsec_bank) -> None:
    """紀錄型帳戶實務上不會 cancel,但若有人真的 cancel 了,時間軸必須說出來。"""
    act.deposit_signal(10, SUBJECT_ENV, ActExecType.STEP, {})
    act.cancel_signal(10, SUBJECT_ENV, ActExecType.STEP)

    rows = act.read_actsec()
    assert len(rows) == 1
    assert rows[0]["exec_type"] == str(ActExecType.STEP) + CANCELLED


def test_read_actsec_is_read_only(act: Actsec_bank) -> None:
    act.record_step(10, speed=1.0, reward=0.0, action=ACTION)
    assert len(act.read_actsec()) == 1
    assert len(act.read_actsec()) == 1, "read_actsec must not withdraw or pop"


def test_read_actsec_of_an_empty_book_is_empty(act: Actsec_bank) -> None:
    assert act.read_actsec() == []


# --- FlyAction ----------------------------------------------------------

def test_action_rejects_values_outside_the_box() -> None:
    """HighwayEnv ContinuousAction 的 box 永遠是 [-1, 1]。"""
    with pytest.raises(ValueError, match="outside HighwayEnv"):
        FlyAction(throttle=1.5, steering=0.0)
    with pytest.raises(ValueError, match="outside HighwayEnv"):
        FlyAction(throttle=0.0, steering=-2.0)


def test_action_array_order_is_throttle_then_steering() -> None:
    arr = FlyAction(throttle=0.3, steering=-0.4).to_array()
    assert arr.tolist() == pytest.approx([0.3, -0.4])


def test_coast_is_not_a_command() -> None:
    coast = FlyAction.coast()
    assert coast.throttle == 0.0
    assert coast.steering == 0.0
