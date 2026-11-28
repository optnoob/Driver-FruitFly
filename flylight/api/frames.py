"""TickResult -> ActivityFrame。

Layer: api。import types / service(CLAUDE.md §3)。

為什麼要 top-K:全部 ~166k 個值每格約 2 MB JSON,5 Hz 就是 10 MB/s。UI 本來就
有全部 soma 座標,只需要活躍的那個子集。
"""

from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np

from flylight.service.fly_runner import TickResult
from flylight.types.activity import ActivityFrame, Telemetry


def encode_jpeg(rgb: np.ndarray | None, quality: int) -> str | None:
    """env.render() 的 RGB array -> base64 JPEG,給 UI 的 Environment 面板。"""
    if rgb is None:
        return None
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(
        buffer, format="JPEG", quality=quality
    )
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _telemetry(tick: TickResult) -> Telemetry:
    return Telemetry(
        rate_steer_left_hz=round(tick.rates.steer_left_hz, 2),
        rate_steer_right_hz=round(tick.rates.steer_right_hz, 2),
        rate_throttle_hz=round(tick.rates.throttle_hz, 2),
        throttle=round(tick.action.throttle, 3),
        steering=round(tick.action.steering, 3),
        speed=round(tick.speed, 2),
        envReward=round(tick.reward, 3),
        crashed=tick.crashed,
        aversiveActive=tick.aversive_open,
        collisions=tick.collisions,
        episodes=tick.episode,
        actions=tick.actions,
        realtimeFactor=round(tick.realtime_factor, 2),
        msPerStep=round(tick.ms_per_step, 3),
    )


def build_activity_frame(
    tick: TickResult,
    body_ids: np.ndarray,
    *,
    top_k: int,
    provenance: dict[str, Any] | None = None,
    env_jpeg: str | None = None,
) -> ActivityFrame:
    """取最活躍的 top-K,正規化到 [0, 1]。

    正規化是**每格**做的,所以 UI 的色階永遠鋪滿資料範圍 —— 代價是亮度表示
    相對活動量而非絕對發放率,絕對尺度放在 peakRateHz。
    """
    counts = np.asarray(tick.spike_counts)
    if counts.size != body_ids.size:
        raise ValueError(
            f"spike_counts ({counts.size}) and body_ids ({body_ids.size}) "
            "disagree - the kernel and node table were not built together"
        )

    active = np.flatnonzero(counts > 0)
    n_active = int(active.size)
    if n_active > top_k:
        # argpartition 而非 argsort:要的是前 K 名,不是完整排序。
        active = active[np.argpartition(counts[active], -top_k)[-top_k:]]

    rates = counts[active] / (tick.window_ms / 1000.0)
    peak = float(rates.max()) if rates.size else 0.0
    normalised = rates / peak if peak > 0 else np.zeros_like(rates, dtype=np.float64)

    return ActivityFrame(
        # 秒,不是 simsec —— template 的時鐘單位。見 types/activity.py。
        time=round(float(tick.simsec) / 1000.0, 4),
        # [bodyId, value] 成對,不是兩個平行陣列。
        values=[
            (int(body_id), round(float(value), 4))
            for body_id, value in zip(body_ids[active], normalised, strict=True)
        ],
        peakRateHz=round(peak, 2),
        activeCells=n_active,
        windowMs=tick.window_ms,
        telemetry=_telemetry(tick),
        provenance=provenance or {},
        envFrame=env_jpeg,
    )
