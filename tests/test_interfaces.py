"""Tests for the three invented interfaces and the stream frame builder.

These need no connectome download — they run against a synthetic node table,
so they are the first thing that can actually be executed once Python exists.

    python -I -m pytest tests/ -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sim"))

from config import Motor, Retina, Reward  # noqa: E402
from motor import MotorDecoder  # noqa: E402
from retina import RetinaMap  # noqa: E402
from reward import AversiveSignal  # noqa: E402
from stream import build_frame  # noqa: E402

PHOTO_N = 600
GRID = (16, 8)  # small grid, so PHOTO_N covers it densely


@pytest.fixture
def nodes() -> pd.DataFrame:
    """Synthetic table with the columns build_graph.py emits."""
    rows = []

    # Photoreceptors on a curved sheet, so PCA has two clear dominant axes.
    rng = np.random.default_rng(0)
    for i in range(PHOTO_N):
        u, v = rng.uniform(-1, 1), rng.uniform(-1, 1)
        rows.append(
            {
                "type": f"R{(i % 6) + 1}",
                "superclass": "optic",
                "x": u * 100,
                "y": v * 60,
                "z": (u**2 + v**2) * 5,  # shallow curve -> weakest axis
            }
        )

    # Bilateral DNp20 pair, straddling x = 0.
    for side in (-1, 1):
        for j in range(4):
            rows.append(
                {"type": "DNp20", "superclass": "descending",
                 "x": side * (20 + j), "y": 0.0, "z": 0.0}
            )
    for j in range(3):
        rows.append(
            {"type": "DNpe017", "superclass": "descending",
             "x": 0.5 * j, "y": 5.0, "z": 0.0}
        )
    for j in range(2):
        rows.append(
            {"type": "PPL101", "superclass": "central",
             "x": 3.0 * j, "y": -5.0, "z": 0.0}
        )

    df = pd.DataFrame(rows)
    df["idx"] = np.arange(len(df), dtype=np.uint32)
    df["bodyId"] = 700_000 + df["idx"].astype(np.int64)
    return df


# --- retina ---------------------------------------------------------------

def test_retina_binds_every_photoreceptor(nodes):
    r = RetinaMap(nodes, Retina(shape=GRID))
    assert r.n_cells == PHOTO_N
    assert len(r.neuron_idx) == PHOTO_N
    w, h = GRID
    assert r.pixel_of.min() >= 0
    assert r.pixel_of.max() < w * h


def test_retina_rank_binning_is_even(nodes):
    """Rank-based binning should spread cells, not pile them in one pixel."""
    r = RetinaMap(nodes, Retina(shape=GRID))
    assert r.coverage > 0.9, f"only {r.coverage:.0%} of pixels got a cell"


def test_retina_dark_static_scene_injects_nothing(nodes):
    cfg = Retina(shape=GRID, w_luminance=0.3, w_motion=0.7)
    r = RetinaMap(nodes, cfg)
    w, h = GRID
    stack = np.zeros((4, w, h), dtype=np.float32)
    _, currents = r.on_frame(stack)
    assert np.allclose(currents, 0.0), "activity invented from a black frame"


def test_retina_motion_dominates_luminance(nodes):
    """A changing frame must drive harder than a bright constant one."""
    cfg = Retina(shape=GRID, w_luminance=0.3, w_motion=0.7)
    r = RetinaMap(nodes, cfg)
    w, h = GRID

    static_bright = np.full((4, w, h), 255.0, dtype=np.float32)
    _, i_static = r.on_frame(static_bright)

    flicker = np.zeros((4, w, h), dtype=np.float32)
    flicker[-1] = 255.0  # newest frame changed completely
    _, i_motion = r.on_frame(flicker)

    assert i_motion.mean() > i_static.mean()


def test_retina_rejects_mismatched_observation(nodes):
    r = RetinaMap(nodes, Retina(shape=GRID))
    with pytest.raises(ValueError, match="does not match configured"):
        r.on_frame(np.zeros((4, 128, 64), dtype=np.float32))


def test_retina_requires_photoreceptors(nodes):
    with pytest.raises(ValueError, match="no photoreceptors matched"):
        RetinaMap(nodes, Retina(shape=GRID, photoreceptor_types=("NoSuchType",)))


def test_retina_does_not_match_r8_as_r1(nodes):
    """Exact type matching: R8 must not be swept in with R1-R6."""
    extra = nodes.copy()
    r8 = pd.DataFrame(
        [{"type": "R8", "superclass": "optic", "x": 0.0, "y": 0.0, "z": 0.0,
          "idx": np.uint32(len(nodes)), "bodyId": 999_999}]
    )
    extra = pd.concat([extra, r8], ignore_index=True)
    r = RetinaMap(extra, Retina(shape=GRID))
    assert r.n_cells == PHOTO_N, "R8 leaked into the R1-R6 population"


# --- motor ----------------------------------------------------------------

def test_motor_silent_brain_is_not_a_decision(nodes):
    """Zero activity must read as coasting, never as full lock."""
    m = MotorDecoder(nodes, Motor())
    counts = np.zeros(len(nodes), dtype=np.uint32)
    action, tel = m.decode(counts, window_ms=200.0)
    assert action[1] == pytest.approx(0.0), "silence produced a steering command"
    assert action[0] < 0, "silence should coast, not accelerate"
    assert tel["rate_throttle_hz"] == 0.0


def test_motor_asymmetry_steers(nodes):
    cfg = Motor()
    m = MotorDecoder(nodes, cfg)

    right = np.zeros(len(nodes), dtype=np.uint32)
    right[m.steer_r] = 10
    action_r, _ = m.decode(right, window_ms=200.0)

    left = np.zeros(len(nodes), dtype=np.uint32)
    left[m.steer_l] = 10
    action_l, _ = m.decode(left, window_ms=200.0)

    assert action_r[1] > 0.1, "right-dominant activity did not steer right"
    assert action_l[1] < -0.1, "left-dominant activity did not steer left"
    assert action_r[1] == pytest.approx(-action_l[1], abs=1e-6)


def test_motor_balanced_activity_goes_straight(nodes):
    m = MotorDecoder(nodes, Motor())
    counts = np.zeros(len(nodes), dtype=np.uint32)
    counts[m.steer_l] = 8
    counts[m.steer_r] = 8
    action, _ = m.decode(counts, window_ms=200.0)
    assert action[1] == pytest.approx(0.0, abs=1e-6)


def test_motor_saturates_inside_the_box(nodes):
    """HighwayEnv's ContinuousAction box is always [-1, 1]."""
    m = MotorDecoder(nodes, Motor())
    counts = np.zeros(len(nodes), dtype=np.uint32)
    counts[m.steer_r] = 10_000
    counts[m.throttle] = 10_000
    action, _ = m.decode(counts, window_ms=200.0)
    assert action.min() >= -1.0 and action.max() <= 1.0


def test_motor_needs_a_bilateral_pair(nodes):
    """A one-sided steering group cannot produce a turn signal."""
    one_sided = nodes.copy()
    mask = one_sided["type"] == "DNp20"
    one_sided.loc[mask, "x"] = one_sided.loc[mask, "x"].abs()  # all right side
    with pytest.raises(ValueError, match="did not split across the midline"):
        MotorDecoder(one_sided, Motor())


def test_motor_rate_scales_with_window(nodes):
    """Rates are in Hz, so a half-length window doubles them."""
    m = MotorDecoder(nodes, Motor())
    counts = np.zeros(len(nodes), dtype=np.uint32)
    counts[m.throttle] = 4
    _, slow = m.decode(counts, window_ms=200.0)
    _, fast = m.decode(counts, window_ms=100.0)
    assert fast["rate_throttle_hz"] == pytest.approx(2 * slow["rate_throttle_hz"])


# --- reward ---------------------------------------------------------------

def test_aversive_is_inert_until_triggered(nodes):
    a = AversiveSignal(nodes, Reward(), dt_ms=1.0)
    assert not a.pending()

    class Spy:
        calls = 0

        def inject(self, *_):
            self.calls += 1

    spy = Spy()
    assert a.apply(spy) is False
    assert spy.calls == 0


def test_aversive_window_expires(nodes):
    cfg = Reward(duration_ms=200.0)
    a = AversiveSignal(nodes, cfg, dt_ms=1.0)
    a.trigger()
    assert a.pending()
    a.tick(100)
    assert a.pending(), "window ended early"
    a.tick(100)
    assert not a.pending(), "window outlived its duration"


def test_aversive_retrigger_restarts_rather_than_stacks(nodes):
    a = AversiveSignal(nodes, Reward(duration_ms=200.0), dt_ms=1.0)
    a.trigger()
    a.tick(150)
    a.trigger()
    a.tick(150)
    assert a.pending(), "re-trigger did not restart the window"
    assert a.events == 2


def test_plasticity_is_off_by_default():
    assert Reward().plasticity_enabled is False, (
        "v0 must ship with the fixed-weight baseline"
    )


# --- stream ---------------------------------------------------------------

def test_frame_sends_only_active_cells():
    body_ids = np.arange(1000, 1100)
    counts = np.zeros(100, dtype=np.uint32)
    counts[[3, 50, 99]] = [1, 5, 2]

    f = build_frame(
        t_ms=100.0, body_ids=body_ids, spike_counts=counts, window_ms=200.0,
        top_k=10, telemetry={}, provenance={},
    )
    assert f["activeCells"] == 3
    assert len(f["bodyIds"]) == 3
    assert set(f["bodyIds"]) == {1003, 1050, 1099}
    # Normalised to the frame peak, which is cell 50 at 25 Hz.
    assert max(f["values"]) == pytest.approx(1.0)
    assert f["peakRateHz"] == pytest.approx(25.0)


def test_frame_respects_top_k():
    counts = np.arange(1, 501, dtype=np.uint32)
    f = build_frame(
        t_ms=0.0, body_ids=np.arange(500), spike_counts=counts, window_ms=100.0,
        top_k=10, telemetry={}, provenance={},
    )
    assert len(f["bodyIds"]) == 10
    # The ten most active are the last ten indices.
    assert set(f["bodyIds"]) == set(range(490, 500))


def test_frame_of_a_silent_brain_is_empty_not_fabricated():
    f = build_frame(
        t_ms=0.0, body_ids=np.arange(100), spike_counts=np.zeros(100, dtype=np.uint32),
        window_ms=100.0, top_k=10, telemetry={}, provenance={},
    )
    assert f["bodyIds"] == []
    assert f["values"] == []
    assert f["peakRateHz"] == 0.0


def test_frame_ids_are_unique():
    """The template's validator rejects duplicate body IDs."""
    counts = np.zeros(100, dtype=np.uint32)
    counts[:20] = 3
    f = build_frame(
        t_ms=0.0, body_ids=np.arange(1000, 1100), spike_counts=counts,
        window_ms=100.0, top_k=50, telemetry={}, provenance={},
    )
    assert len(set(f["bodyIds"])) == len(f["bodyIds"])
