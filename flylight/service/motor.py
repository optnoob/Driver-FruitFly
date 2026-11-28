"""下行神經元發放率 -> HighwayEnv action。

*** INVENTED INTERFACE ***

DNp20 與 DNpe017 是真實的下行神經元,doomfly 分別把它們映射到轉向與前進+開火。
沿用是為了讓選擇可追溯到既有工作,但這仍是工程指派:兩者的自然角色都不是
「開車」。

HighwayEnv 的 ContinuousAction box 永遠是 [-1, 1],順序 [throttle, steering];
env 內部才映射到 acceleration_range (±5 m/s²) 與 steering_range (±π/4 rad)。

Layer: service。import types(CLAUDE.md §3)。
"""

from __future__ import annotations

import numpy as np
from loguru import logger

from flylight.types.actions import FlyAction, MotorRates
from flylight.types.config import MotorConfig
from flylight.types.connectome import NeuronGroup, NodeTable


class MotorDecoder:
    def __init__(self, nodes: NodeTable, cfg: MotorConfig) -> None:
        self.cfg = cfg

        steer = self._require(nodes, cfg.steering_type)
        left, right = steer.split_by_midline()
        if len(left) == 0 or len(right) == 0:
            raise ValueError(
                f"{cfg.steering_type} did not split across the midline "
                f"(L={len(left)}, R={len(right)}). Steering needs a bilateral "
                "pair; pick a different cell type or axis."
            )

        self.steer_left = left
        self.steer_right = right
        self.throttle = self._require(nodes, cfg.throttle_type)
        logger.info(
            "motor.built", steering_type=cfg.steering_type,
            n_left=len(left), n_right=len(right),
            throttle_type=cfg.throttle_type, n_throttle=len(self.throttle),
        )

    @staticmethod
    def _require(nodes: NodeTable, type_name: str) -> NeuronGroup:
        group = nodes.group(type_name)
        if len(group) == 0:
            raise ValueError(
                f"no neurons of type {type_name!r}. Confirm the real cell-type "
                "vocabulary with `flylight probe-schema`."
            )
        return group

    # ---- decode ----------------------------------------------------------

    def decode(
        self, spike_counts: np.ndarray, window_ms: float
    ) -> tuple[FlyAction, MotorRates]:
        if window_ms <= 0:
            raise ValueError(f"window_ms must be positive, got {window_ms}")
        counts = np.asarray(spike_counts, dtype=np.float64)

        rates = MotorRates(
            steer_left_hz=self._rate_hz(counts, self.steer_left, window_ms),
            steer_right_hz=self._rate_hz(counts, self.steer_right, window_ms),
            throttle_hz=self._rate_hz(counts, self.throttle, window_ms),
        )

        # tanh:飽和的驅動給出滿舵,而不是一個離譜的值。
        steering = float(np.tanh(rates.asymmetry_hz / self.cfg.steer_scale))
        throttle = float(
            np.tanh((rates.throttle_hz - self.cfg.throttle_bias) / self.cfg.throttle_scale)
        )
        # clip 是防護,不是常態:tanh 已經在 (-1, 1) 內。
        action = FlyAction(
            throttle=float(np.clip(throttle, -1.0, 1.0)),
            steering=float(np.clip(steering, -1.0, 1.0)),
        )
        return action, rates

    @staticmethod
    def _rate_hz(counts: np.ndarray, group: NeuronGroup, window_ms: float) -> float:
        if len(group) == 0:
            return 0.0
        idx = group.indices.astype(np.int64)
        return float(counts[idx].mean()) / (window_ms / 1000.0)

    def describe(self) -> dict[str, object]:
        return {
            "kind": "INVENTED: engineered assignment, not a natural motor role",
            "steering_type": self.cfg.steering_type,
            "steering_cells": {
                "left": len(self.steer_left), "right": len(self.steer_right),
            },
            "throttle_type": self.cfg.throttle_type,
            "throttle_cells": len(self.throttle),
            "action_order": ["throttle", "steering"],
            # 靜默的腦給出 tanh(-bias/scale) —— 輕微減速,而非一個指令。
            "silent_brain_throttle": round(
                float(np.tanh(-self.cfg.throttle_bias / self.cfg.throttle_scale)), 3
            ),
        }
