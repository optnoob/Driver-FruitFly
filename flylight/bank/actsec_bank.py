"""Actsec_bank — env 層的「行動紀錄」帳戶(只 record,不 deposit 要執行的事)。

本專案只有這一本帳(使用者 2026-11-28 決定:不需要腦側的 inject / aversive /
readout 行使權,故無 AnchorAS 的 TsSimsec_bank 對應物)。記的是 env 的行動:
    decide / step / collide / reset / mismatch

read_actsec():本帳戶的時間軸,唯讀(不 withdraw、不 pop)。
CSV 欄位(repo/actsec_store.py):simsec / subjectID / groupID / exec_type / exec_detail。

Layer: bank。只 import types(CLAUDE.md §3)。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from loguru import logger

from flylight.bank.simsec_bank import Simsec_bank
from flylight.types.actions import (
    CANCELLED,
    SUBJECT_ENV,
    SUBJECT_MOTOR,
    ActExecType,
    ActsecRow,
    FlyAction,
    MotorRates,
)

_COUNTED = (ActExecType.COLLIDE, ActExecType.RESET, ActExecType.MISMATCH)


class Actsec_bank(Simsec_bank):
    def __init__(self, account_name: str = "act", current_simsec: int = 0) -> None:
        super().__init__(account_name, current_simsec)

    def _record(self, simsec: int, subject_id: str, exec_type: str,
                detail: dict[str, Any]) -> None:
        """存了就取(只進 balance_past)。"""
        point = int(simsec)
        self.deposit_signal(point, subject_id, exec_type, detail)  # 紀錄型:存了就取
        self.withdraw_signal(point, subject_id, exec_type)  # 立即進 balance_past(不會留在待執行)

    # ---- record ----------------------------------------------------------

    def record_decide(self, simsec: int, action: FlyAction, rates: MotorRates,
                      window_ms: float) -> None:
        """motor 解碼出一個 action。帶上當下的 DN 發放率,讓可疑軌跡能回溯到來源 spike window。"""
        self._record(simsec, SUBJECT_MOTOR, ActExecType.DECIDE,
                     {"throttle": action.throttle, "steering": action.steering,
                      "rate_l": rates.steer_left_hz, "rate_r": rates.steer_right_hz,
                      "rate_t": rates.throttle_hz, "asymmetry": rates.asymmetry_hz,
                      "window_ms": float(window_ms)})

    def record_step(self, simsec: int, speed: float, reward: float,
                    action: FlyAction) -> None:
        self._record(simsec, SUBJECT_ENV, ActExecType.STEP,
                     {"speed": float(speed), "reward": float(reward),
                      "action": [action.throttle, action.steering]})

    def record_collide(self, simsec: int, episode: int, speed_at_impact: float) -> None:
        self._record(simsec, SUBJECT_ENV, ActExecType.COLLIDE,
                     {"episode": int(episode), "speed_at_impact": float(speed_at_impact)})

    def record_reset(self, simsec: int, episode: int, reason: str) -> None:
        """episode 邊界是 env 事件,不是腦事件 —— brain_state_kept 永遠為 True。"""
        self._record(simsec, SUBJECT_ENV, ActExecType.RESET,
                     {"episode": int(episode), "reason": reason, "brain_state_kept": True})

    def record_mismatch(self, simsec: int, subject_id: str,
                        detail: dict[str, Any]) -> None:
        """loop 層察覺的異常。本帳不自行驗證(使用者 2026-11-28:bank 不要 verify
        function),要記什麼由 service/fly_runner.py 決定。
        """
        logger.warning("actsec.mismatch", simsec=simsec, subject=subject_id, **detail)
        self._record(simsec, subject_id, ActExecType.MISMATCH, dict(detail))

    # ---- read ------------------------------------------------------------

    def read_actsec(self) -> list[ActsecRow]:
        """本帳戶 balance_past(+ balance_cancel 標 _cancelled)依秒排序;唯讀。

        紀錄型帳戶不會留下待執行的 deposit,所以沒做過的事不會出現在時間軸上。
        balance_cancel 實務上恆空(存了就取,來不及被取消),但照樣 collect ——
        若未來有人真的 cancel 了一筆,時間軸必須說出來,而不是默默漏掉。
        """
        rows: list[ActsecRow] = []

        def collect(book: dict[int, list[Any]], suffix: str) -> None:
            for simsec, futs in book.items():
                for f in futs:
                    rows.append(ActsecRow(
                        simsec=simsec, subjectID=f.exec_subject_id,
                        groupID=f.exec_detail.get("groupID"),
                        exec_type=f.exec_type + suffix,
                        exec_detail=dict(f.exec_detail),
                    ))

        collect(self.balance_past, "")              # 做過的事
        collect(self.balance_cancel, CANCELLED)     # 被取消的 deposit(標 _cancelled)
        # sorted 穩定:同秒保持 past → cancelled 順序,也保持 record 的呼叫順序
        return sorted(rows, key=lambda row: row["simsec"])

    def episode_summary(self) -> dict[str, dict[str, int]]:
        """每集 {subjectID: {'collide': n, 'reset': n, 'mismatch': n}}(trainer log / gate 用)。"""
        out: dict[str, dict[str, int]] = defaultdict(
            lambda: {str(t): 0 for t in _COUNTED}
        )
        for futs in self.balance_past.values():
            for f in futs:
                if f.exec_type in _COUNTED:
                    out[f.exec_subject_id][f.exec_type] += 1
        return {subject: dict(counts) for subject, counts in out.items()}
