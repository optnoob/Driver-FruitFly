"""Descending-neuron spike rates -> HighwayEnv action.

*** INVENTED INTERFACE ***

DNp20 and DNpe017 are real descending neurons, and doomfly maps them to turn
and move+fire respectively. We reuse that choice so it is at least traceable
to prior art, but it remains an engineered assignment: neither cell's natural
role is "steer a car".

HighwayEnv's ContinuousAction box is always [-1, 1] and ordered
[throttle, steering]; the env maps those onto acceleration_range (+/-5 m/s^2)
and steering_range (+/-pi/4 rad) internally.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import Motor


class MotorDecoder:
    def __init__(self, nodes: pd.DataFrame, cfg: Motor) -> None:
        self.cfg = cfg
        types = nodes["type"].astype("string")

        def group(type_name: str) -> pd.DataFrame:
            sel = nodes.loc[types == type_name]
            if sel.empty:
                raise ValueError(
                    f"no neurons of type {type_name!r}. Confirm the real "
                    "cell-type vocabulary with inspect_data.py."
                )
            return sel

        steer = group(cfg.steering_type)
        throttle = group(cfg.throttle_type)

        # Hemisphere split on the x axis. build_graph centres positions on the
        # measured centroid, so x = 0 is the midline by construction.
        sx = steer["x"].to_numpy()
        left = sx < 0
        self.steer_l = steer.loc[left, "idx"].to_numpy(dtype=np.int64)
        self.steer_r = steer.loc[~left, "idx"].to_numpy(dtype=np.int64)
        self.throttle = throttle["idx"].to_numpy(dtype=np.int64)

        if len(self.steer_l) == 0 or len(self.steer_r) == 0:
            raise ValueError(
                f"{cfg.steering_type} did not split across the midline "
                f"(L={len(self.steer_l)}, R={len(self.steer_r)}). Steering "
                "needs a bilateral pair; pick a different type or axis."
            )

    @staticmethod
    def _rate_hz(counts: np.ndarray, idx: np.ndarray, window_ms: float) -> float:
        if len(idx) == 0:
            return 0.0
        return float(counts[idx].mean()) / (window_ms / 1000.0)

    def decode(self, spike_counts: np.ndarray, window_ms: float) -> tuple[np.ndarray, dict]:
        cfg = self.cfg
        counts = np.asarray(spike_counts, dtype=np.float64)

        rate_l = self._rate_hz(counts, self.steer_l, window_ms)
        rate_r = self._rate_hz(counts, self.steer_r, window_ms)
        rate_t = self._rate_hz(counts, self.throttle, window_ms)

        # tanh, so saturating drive gives full lock rather than a wild value.
        steering = float(np.tanh((rate_r - rate_l) / cfg.steer_scale))
        throttle = float(np.tanh((rate_t - cfg.throttle_bias) / cfg.throttle_scale))

        action = np.clip(np.array([throttle, steering], dtype=np.float32), -1.0, 1.0)

        # A silent brain must read as coasting, not as a decision. With the
        # default bias that is throttle = tanh(-0.25) ~ -0.24, steering = 0.
        telemetry = {
            "rate_steer_left_hz": round(rate_l, 2),
            "rate_steer_right_hz": round(rate_r, 2),
            "rate_throttle_hz": round(rate_t, 2),
            "throttle": round(float(action[0]), 3),
            "steering": round(float(action[1]), 3),
        }
        return action, telemetry

    def describe(self) -> dict:
        return {
            "kind": "INVENTED: engineered assignment, not a natural motor role",
            "steering_type": self.cfg.steering_type,
            "steering_cells": {"left": len(self.steer_l), "right": len(self.steer_r)},
            "throttle_type": self.cfg.throttle_type,
            "throttle_cells": len(self.throttle),
            "action_order": ["throttle", "steering"],
        }
