"""Ports — 外部依賴的介面。repo 層提供實作,service 層只認這些 Protocol。

Layer: types. Imports nothing from other layers (CLAUDE.md §3)。

這是 §3「隔離依賴」落地的地方:service 看不到 flylight_kernel 也看不到
gymnasium,所以測試可以塞假的進去,而不需要 Rust toolchain 或 env。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from flylight.types.actions import FlyAction

# HighwayEnv GrayscaleObservation:(stack_size, W, H),最新的一張在最後。
Observation = np.ndarray


@dataclass(frozen=True, slots=True)
class StepResult:
    """env.step() 的回傳,已在邊界驗證過(CLAUDE.md §3)。

    `crashed` / `speed` 來自 env 的 info dict —— 那是外部資料,所以在
    env_adapter 取出並轉型,不讓原始 dict 流進 service。
    """

    obs: Observation
    reward: float
    terminated: bool
    truncated: bool
    crashed: bool
    speed: float

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated

    @property
    def reason(self) -> str:
        """給 Actsec_bank.record_reset 的 reason 欄位。"""
        if self.terminated:
            return "terminated"
        return "truncated" if self.truncated else "running"


@runtime_checkable
class KernelPort(Protocol):
    """LIF kernel。實作見 repo/kernel_adapter.py。"""

    @property
    def n_neurons(self) -> int: ...

    @property
    def n_edges(self) -> int: ...

    @property
    def time_ms(self) -> float:
        """自上次 reset 以來的模擬毫秒數 = simsec 計數。"""
        ...

    def inject(self, indices: np.ndarray, currents: np.ndarray) -> None:
        """加外部電流。只作用於下一個 step —— kernel 每步都清掉 ext。"""
        ...

    def run(self, n_steps: int) -> None:
        """前進 n_steps 個模擬毫秒。"""
        ...

    def drain_spike_counts(self) -> np.ndarray:
        """取出並歸零本窗口的 spike 計數。motor decode 專用。"""
        ...

    def peek_spike_counts(self) -> np.ndarray:
        """不歸零。給 UI —— 它不該吃掉 motor 依賴的那個窗口。"""
        ...

    def voltages(self) -> np.ndarray: ...

    def reset(self, seed: int = 0, jitter: float = 0.0) -> None: ...


@runtime_checkable
class EnvPort(Protocol):
    """環境。實作見 repo/env_adapter.py。"""

    def reset(self, seed: int | None = None) -> Observation: ...

    def step(self, action: FlyAction) -> StepResult: ...

    def render(self) -> np.ndarray | None:
        """RGB array,或 None(未啟用 render)。"""
        ...

    def close(self) -> None: ...

    @property
    def config(self) -> dict[str, Any]:
        """實際生效的 env config,寫進 provenance。"""
        ...
