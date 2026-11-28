"""撞車 -> 注入多巴胺細胞的人造嫌惡電流。

*** INVENTED INTERFACE ***

形狀借自 doomfly:非致命傷害時給 PPL101 一段短電流。PPL101 是真實的多巴胺性
cell type;那股電流不是真實訊號。

v0 關閉可塑性。baseline 必須是固定權重的蒼蠅,嫌惡訊號在 UI 看得見但不改變
任何東西 —— doomfly 自己的 v6 學習候選在視覺、條件化與存活三項檢查都失敗了,
所以「已啟用學習」不是一句可以隨便說的話。

開放問題 5 的解法(2026-11-28 定案):窗口的倒數由本類別持有,但**推進 kernel
的是 FlyRunner**。kernel 每個 step 都清掉 ext,而 run(n) 整個迴圈在 Rust 裡,
Python 無法在中途注入。所以 runner 在窗口開啟時改走逐步模式(見 fly_runner),
窗口關閉時維持一次 run(n) 的快路徑。代價寫在 FlyRunner._advance 的註解裡。

Layer: service。import types(CLAUDE.md §3)。
"""

from __future__ import annotations

import numpy as np
from loguru import logger

from flylight.types.config import RewardConfig
from flylight.types.connectome import NodeTable
from flylight.types.ports import KernelPort


class AversiveSignal:
    def __init__(self, nodes: NodeTable, cfg: RewardConfig, dt_ms: float) -> None:
        if dt_ms <= 0:
            raise ValueError(f"dt_ms must be positive, got {dt_ms}")
        self.cfg = cfg
        self.dt_ms = dt_ms

        group = nodes.group(cfg.dopamine_type)
        if len(group) == 0:
            raise ValueError(
                f"no neurons of type {cfg.dopamine_type!r}. Confirm the real "
                "cell-type vocabulary with `flylight probe-schema`."
            )
        self.group = group
        self._indices = group.indices
        self._currents = np.full(len(group), cfg.i_aversive, dtype=np.float32)

        self._window_steps = max(1, round(cfg.duration_ms / dt_ms))
        self._remaining = 0
        self.events = 0
        logger.info(
            "reward.built", dopamine_type=cfg.dopamine_type, n_cells=len(group),
            window_steps=self._window_steps, plasticity=cfg.plasticity_enabled,
        )

    # ---- window ----------------------------------------------------------

    def on_collision(self, simsec: int) -> None:
        """撞車時呼叫。重啟窗口而非疊加 —— 連續擦撞不該累積成一段超長電流。"""
        self._remaining = self._window_steps
        self.events += 1
        logger.info(
            "reward.aversive_triggered", simsec=simsec,
            window_steps=self._window_steps, event=self.events,
        )

    @property
    def is_open(self) -> bool:
        return self._remaining > 0

    @property
    def remaining_steps(self) -> int:
        return self._remaining

    # ---- per-step --------------------------------------------------------

    def apply(self, kernel: KernelPort) -> bool:
        """窗口開啟時注入一個 step 的電流。回傳是否真的注入了。

        只注入、不推進 kernel,也不自己倒數 —— 推進與倒數都由 runner 控制,
        這樣「每步注入」才是結構上成立的,而不是靠呼叫順序的巧合。
        """
        if self._remaining <= 0:
            return False
        kernel.inject(self._indices, self._currents)
        return True

    def tick(self, n_steps: int = 1) -> None:
        if n_steps < 0:
            raise ValueError(f"n_steps must be >= 0, got {n_steps}")
        self._remaining = max(0, self._remaining - n_steps)

    def describe(self) -> dict[str, object]:
        return {
            "kind": "INVENTED: artificial aversive current, not a real signal",
            "dopamine_type": self.cfg.dopamine_type,
            "cells": len(self.group),
            "duration_ms": self.cfg.duration_ms,
            "window_steps": self._window_steps,
            "plasticity_enabled": self.cfg.plasticity_enabled,
            "sustained": "injected every simstep while the window is open",
        }
