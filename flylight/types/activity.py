"""ActivityFrame — 送到 UI 的那一包。

Layer: types. Imports nothing from other layers (CLAUDE.md §3)。

欄位名刻意是 camelCase:它們直接對應 ui/overlay/src/lib/flyStream.ts 的
interface。這裡是跨語言的契約,改名就要同時改 TS 那邊。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class Telemetry:
    """一拍的可讀數字。對應 flyStream.ts 的 Telemetry。"""

    rate_steer_left_hz: float
    rate_steer_right_hz: float
    rate_throttle_hz: float
    throttle: float
    steering: float
    speed: float
    envReward: float
    crashed: bool
    aversiveActive: bool
    collisions: int
    episodes: int
    actions: int
    realtimeFactor: float
    msPerStep: float

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)


@dataclass(frozen=True, slots=True)
class ActivityFrame:
    """UI 的一格。

    `values` 是**每格自行正規化**到 [0, 1] 的相對活動量,不是絕對發放率 ——
    絕對尺度在 peakRateHz。UI 必須講清楚這件事,否則亮度會被誤讀成 Hz。
    """

    t: float
    bodyIds: list[int]
    values: list[float]
    peakRateHz: float
    activeCells: int
    windowMs: float
    telemetry: Telemetry
    provenance: dict[str, Any] = field(default_factory=dict)
    envFrame: str | None = None

    def __post_init__(self) -> None:
        # 邊界驗證(§3):UI 端的 validator 會拒絕長度不符與重複 id,
        # 但不該讓它先收到壞資料再退回。
        if len(self.bodyIds) != len(self.values):
            raise ValueError(
                f"bodyIds ({len(self.bodyIds)}) and values ({len(self.values)}) "
                "must be the same length"
            )
        if len(set(self.bodyIds)) != len(self.bodyIds):
            raise ValueError("bodyIds contains duplicates")

    def to_dict(self) -> dict[str, Any]:
        return {
            "t": self.t,
            "bodyIds": self.bodyIds,
            "values": self.values,
            "peakRateHz": self.peakRateHz,
            "activeCells": self.activeCells,
            "windowMs": self.windowMs,
            "telemetry": self.telemetry.to_dict(),
            "provenance": self.provenance,
            "envFrame": self.envFrame,
        }
