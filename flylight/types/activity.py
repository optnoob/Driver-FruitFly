"""ActivityFrame — 送到 UI 的那一包。

Layer: types. Imports nothing from other layers (CLAUDE.md §3)。

**這是跨語言契約**,形狀必須與 template 的 src/lib/replay.ts 一致:

    export type ActivityFrame = { time: number; values: [number, number][] };

兩個容易寫錯的地方(2026-11-28 對照 cobanov/fly-connectome-template 實際原始碼
修正過 —— 先前憑猜測寫成 `{t, bodyIds[], values[]}`,整個對不上):

  1. `values` 是 **[bodyId, value] 成對的陣列**,不是兩個平行陣列。
  2. `time` 的單位是**秒**,不是 simsec/毫秒。App.tsx 的時鐘與滑桿都用秒。

其餘欄位(telemetry / provenance / envFrame / peakRateHz …)是我們加的,
template 的 parseReplay 不認識它們,但 live stream 不走 parseReplay,
而 BrainScene 只讀 time 與 values,所以多帶欄位是安全的。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class Telemetry:
    """一拍的可讀數字。對應 overlay 的 flyStream.ts Telemetry。"""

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
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ActivityFrame:
    """UI 的一格。

    `values` 的第二項是**每格自行正規化**到 [0, 1] 的相對活動量,不是絕對發放
    率 —— 絕對尺度在 peakRateHz。UI 必須講清楚,否則亮度會被誤讀成 Hz。
    (template 的 parseReplay 也要求 [0, 1],所以這同時是格式要求。)
    """

    # 秒。template 的時鐘單位。
    time: float
    # [bodyId, value] 成對。
    values: list[tuple[int, float]]
    peakRateHz: float
    activeCells: int
    windowMs: float
    telemetry: Telemetry
    provenance: dict[str, Any] = field(default_factory=dict)
    envFrame: str | None = None

    def __post_init__(self) -> None:
        # 邊界驗證(§3):UI 端的 validator 會拒絕重複 id 與超出 [0,1] 的值,
        # 但不該讓它先收到壞資料再退回。
        seen: set[int] = set()
        for pair in self.values:
            body_id, value = pair
            if body_id in seen:
                raise ValueError(f"duplicate body ID {body_id} in one frame")
            seen.add(body_id)
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"activity value {value} for body {body_id} outside [0, 1]"
                )
        if self.time < 0:
            raise ValueError(f"time must be non-negative, got {self.time}")

    @property
    def body_ids(self) -> list[int]:
        return [pair[0] for pair in self.values]

    def to_dict(self) -> dict[str, Any]:
        return {
            "time": self.time,
            # list of 2-element lists, so json.dumps gives the TS tuple shape.
            "values": [[body_id, value] for body_id, value in self.values],
            "peakRateHz": self.peakRateHz,
            "activeCells": self.activeCells,
            "windowMs": self.windowMs,
            "telemetry": self.telemetry.to_dict(),
            "provenance": self.provenance,
            "envFrame": self.envFrame,
        }
