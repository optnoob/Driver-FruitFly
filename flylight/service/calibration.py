"""Calibration — syn_gain 掃描與「靜默 / 飽和 / 活著」的判定。

這是整個專案最難的部分。25M 條邊的遞迴 LIF 網路,gain 沒校準就只有兩種結局:
全網靜默,或整網飽和。找出中間那條窄帶是大部分的工作量,而且**那條帶可能不存在**
—— 若不存在,那就是結果,要照實報告,不是調到看起來好看為止。

Layer: service。import types(CLAUDE.md §3)。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from loguru import logger

from flylight.types.ports import KernelPort

# 生物上成年果蠅的平均發放率是個位數 Hz。這兩個門檻是判定用的約定,
# 不是量測值 —— 它們決定我們把什麼叫做「活著」。
SILENT_HZ = 0.1
SATURATED_HZ = 50.0


class Verdict(StrEnum):
    SILENT = "silent"
    SATURATED = "saturated"
    ALIVE = "alive"


@dataclass(frozen=True, slots=True)
class GainResult:
    syn_gain: float
    mean_rate_hz: float
    active_fraction: float
    verdict: Verdict
    ms_per_step: float

    @property
    def advice(self) -> str:
        if self.verdict is Verdict.SILENT:
            return "raise lif.syn_gain or lif.i_bias"
        if self.verdict is Verdict.SATURATED:
            return "lower lif.syn_gain"
        return "plausible band - check it is not merely the retina drive echoing back"


def verdict_for(mean_rate_hz: float) -> Verdict:
    if mean_rate_hz < SILENT_HZ:
        return Verdict.SILENT
    if mean_rate_hz > SATURATED_HZ:
        return Verdict.SATURATED
    return Verdict.ALIVE


def measure(
    kernel: KernelPort,
    n_steps: int,
    dt_ms: float,
    *,
    syn_gain: float = float("nan"),
    warmup_steps: int = 50,
    drive: tuple[np.ndarray, np.ndarray] | None = None,
) -> GainResult:
    """跑 n_steps 並回報發放統計。

    warmup 的輸出丟掉:初始電壓抖動造成的開場齊發不是穩態行為。

    `drive` 是 (indices, currents),**每個 step 都重新注入**。沒有它的話這個
    函式量不到任何東西:kernel 每步清掉 ext,i_bias 預設為 0,所以一個沒有輸入
    的 LIF 網路在任何 syn_gain 下都靜默 —— 掃描會得到一排 "silent" 而那與
    gain 無關。有 drive 才是在量「遞迴放大」。

    代價:有 drive 時每步跨一次 FFI(與 FlyRunner 的慢路徑同理)。
    """
    from time import perf_counter

    if n_steps <= 0:
        raise ValueError(f"n_steps must be positive, got {n_steps}")

    def advance(steps: int) -> None:
        if drive is None:
            kernel.run(steps)
            return
        indices, currents = drive
        for _ in range(steps):
            kernel.inject(indices, currents)
            kernel.run(1)

    advance(warmup_steps)
    kernel.drain_spike_counts()  # 丟掉 warmup

    t0 = perf_counter()
    advance(n_steps)
    wall = perf_counter() - t0

    counts = np.asarray(kernel.drain_spike_counts(), dtype=np.float64)
    window_s = n_steps * dt_ms / 1000.0
    mean_rate = float(counts.sum() / counts.size / window_s)
    active = float((counts > 0).mean())

    result = GainResult(
        syn_gain=syn_gain,
        mean_rate_hz=mean_rate,
        active_fraction=active,
        verdict=verdict_for(mean_rate),
        ms_per_step=wall * 1000.0 / n_steps,
    )
    logger.info(
        "calibration.measured", syn_gain=syn_gain,
        mean_rate_hz=round(mean_rate, 3), active_fraction=round(active, 4),
        verdict=str(result.verdict), ms_per_step=round(result.ms_per_step, 3),
    )
    return result


def alive_band(results: list[GainResult]) -> tuple[float, float] | None:
    """掃描結果中判定為 alive 的 gain 範圍,沒有就回 None。

    回 None 是一個合法且重要的答案:它表示在掃過的範圍內沒有可用的
    操作點。那要被報告出來,而不是被當成「再掃一次就好」。
    """
    alive = [r.syn_gain for r in results if r.verdict is Verdict.ALIVE]
    if not alive:
        return None
    return min(alive), max(alive)
