"""Action vocabulary — the exec_type enums and the typed action payloads.

Layer: types. Imports nothing from other layers (CLAUDE.md §3).

本專案只保留一本帳(使用者 2026-11-28 決定:不需要腦側的 inject / aversive /
readout 行使權):
    ActExecType = env 的行動:decide / step / collide / reset / mismatch
                  → Actsec_bank

故 AnchorAS 的 TsSimsec_bank 對應物不存在 —— 腦側的持續注入改由 service/reward.py
自行處理,見 docs/ACTSEC.md「不保留腦側帳戶的後果」。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, TypedDict

import numpy as np

# read_actsec 裡被取消的 deposit:exec_type 加此後綴(沿用 AnchorAS 的 CANCELLED)
CANCELLED: str = "_cancelled"


class ActExecType(StrEnum):
    """紀錄型(存了就取,只進 balance_past)。"""

    DECIDE = "decide"       # motor 解碼出一個 action
    STEP = "step"           # env 走了一步
    COLLIDE = "collide"     # 撞車
    RESET = "reset"         # episode 邊界(注意:腦狀態不重設)
    MISMATCH = "mismatch"   # loop 層察覺的異常(由 caller 判斷,bank 不自行驗證)


# 固定的 subject id。bank 的 exec_subject_id 欄位用這些,不要用 free string。
SUBJECT_MOTOR = "motor"
SUBJECT_ENV = "env"


@dataclass(frozen=True, slots=True)
class FlyAction:
    """HighwayEnv ContinuousAction。box 永遠是 [-1, 1],順序是 [throttle, steering]。

    env 內部才把它映射到 acceleration_range (±5 m/s²) 與 steering_range (±π/4 rad)。
    """

    throttle: float
    steering: float

    def __post_init__(self) -> None:
        for name, value in (("throttle", self.throttle), ("steering", self.steering)):
            if not -1.0 <= value <= 1.0:
                raise ValueError(f"{name}={value} outside HighwayEnv's [-1, 1] box")

    def to_array(self) -> np.ndarray[tuple[int], np.dtype[np.float32]]:
        return np.array([self.throttle, self.steering], dtype=np.float32)

    @staticmethod
    def coast() -> FlyAction:
        """靜默的腦必須讀作滑行,不是一個決定。"""
        return FlyAction(throttle=0.0, steering=0.0)


@dataclass(frozen=True, slots=True)
class MotorRates:
    """decode 當下的 DN 發放率(Hz)。記進 decide 的 detail,讓可疑軌跡能回溯。"""

    steer_left_hz: float
    steer_right_hz: float
    throttle_hz: float

    @property
    def asymmetry_hz(self) -> float:
        return self.steer_right_hz - self.steer_left_hz


class ActsecRow(TypedDict):
    """read_actsec 的一列,也是 actsec_store CSV 的一列。

    欄位對應 AnchorAS 的 save_actsec_csv(second → simsec, ppsid → groupID)。
    """

    simsec: int
    subjectID: str
    groupID: str | None
    exec_type: str
    exec_detail: dict[str, Any]
