"""service layer — the three invented interfaces, calibration, the loop.

No connectome download, no Rust kernel, no env: the runner is driven through
fakes that satisfy KernelPort / EnvPort.

    $PY -m pytest tests/test_service.py -q
"""

from __future__ import annotations

import numpy as np
import pytest

from flylight.service.calibration import (
    SATURATED_HZ,
    GainResult,
    Verdict,
    alive_band,
    measure,
    verdict_for,
)
from flylight.service.fly_runner import FlyRunner
from flylight.service.motor import MotorDecoder
from flylight.service.retina import RetinaMap
from flylight.service.reward import AversiveSignal
from flylight.types.actions import ActExecType, FlyAction
from flylight.types.config import (
    Config,
    EnvConfig,
    LIFConfig,
    MotorConfig,
    RetinaConfig,
    RewardConfig,
)
from flylight.types.connectome import NodeTable
from flylight.types.ports import Observation, StepResult

GRID = (16, 8)
RETINA = RetinaConfig(shape=GRID)


@pytest.fixture
def retina(nodes: NodeTable) -> RetinaMap:
    return RetinaMap(nodes, RETINA)


def stack(*frames: np.ndarray) -> Observation:
    return np.stack(frames).astype(np.float32)


def blank() -> np.ndarray:
    return np.zeros(GRID, dtype=np.float32)


def lit(value: float = 255.0) -> np.ndarray:
    return np.full(GRID, value, dtype=np.float32)


# --- retina -------------------------------------------------------------

def test_retina_binds_photoreceptors_with_a_position(retina: RetinaMap) -> None:
    """那顆沒有量到座標的 R1 不該被綁上任何 pixel。"""
    assert retina.neuron_idx.size == 600
    assert retina.pixel_of.min() >= 0
    assert retina.pixel_of.max() < GRID[0] * GRID[1]


def test_retina_rank_binning_spreads_cells(retina: RetinaMap) -> None:
    assert retina.coverage > 0.9, f"only {retina.coverage:.0%} of pixels got a cell"


def test_black_static_scene_injects_nothing(retina: RetinaMap) -> None:
    _, currents = retina.on_frame(stack(blank(), blank(), blank(), blank()))
    assert np.allclose(currents, 0.0), "activity invented from a black frame"


def test_motion_drives_harder_than_constant_luminance(retina: RetinaMap) -> None:
    _, static = retina.on_frame(stack(lit(), lit(), lit(), lit()))
    _, moving = retina.on_frame(stack(lit(), lit(), lit(80.0), lit()))
    assert moving.mean() > static.mean()


def test_cold_frame_stack_produces_no_fake_motion(retina: RetinaMap) -> None:
    """開放問題 6:highway-env 每次 reset 都把 stack 歸零,只留最新一張。

    未修正時,每集開頭會有一記最大假視覺刺激。
    """
    cold = stack(blank(), blank(), blank(), lit())
    _, cold_currents = retina.on_frame(cold)

    warm = stack(lit(), lit(), lit(), lit())
    _, warm_currents = retina.on_frame(warm)

    # 兩者最新一張相同,所以只剩亮度項 —— 運動項必須被抑制。
    assert np.allclose(cold_currents, warm_currents)
    expected = RETINA.w_luminance * 1.0 * RETINA.i_photo
    assert cold_currents.max() == pytest.approx(expected, rel=1e-5)


def test_single_frame_stack_has_no_motion_term(retina: RetinaMap) -> None:
    _, currents = retina.on_frame(stack(lit()))
    assert currents.max() == pytest.approx(
        RETINA.w_luminance * RETINA.i_photo, rel=1e-5
    )


def test_retina_rejects_a_mismatched_observation(retina: RetinaMap) -> None:
    with pytest.raises(ValueError, match="does not match configured"):
        retina.on_frame(np.zeros((4, 128, 64), dtype=np.float32))


def test_retina_requires_photoreceptors(nodes: NodeTable) -> None:
    with pytest.raises(ValueError, match="no photoreceptors"):
        RetinaMap(nodes, RetinaConfig(shape=GRID, photoreceptor_types=("NoSuch",)))


def test_retina_does_not_sweep_r8_into_r1_r6(nodes: NodeTable) -> None:
    extended = NodeTable(
        body_id=np.append(nodes.body_id, np.int64(999_999)),
        cell_type=np.append(nodes.cell_type, np.array(["R8"], dtype=object)),
        superclass=np.append(nodes.superclass, np.array(["optic"], dtype=object)),
        xyz=np.vstack([nodes.xyz, np.zeros((1, 3), dtype=np.float32)]),
    )
    assert RetinaMap(extended, RETINA).neuron_idx.size == 600


# --- motor --------------------------------------------------------------

@pytest.fixture
def motor(nodes: NodeTable) -> MotorDecoder:
    return MotorDecoder(nodes, MotorConfig())


def counts_for(nodes: NodeTable, group_name: str, value: int) -> np.ndarray:
    counts = np.zeros(len(nodes), dtype=np.uint32)
    counts[nodes.group(group_name).indices.astype(np.int64)] = value
    return counts


def test_silent_brain_brakes_gently_rather_than_commanding(
    motor: MotorDecoder, nodes: NodeTable
) -> None:
    action, rates = motor.decode(np.zeros(len(nodes), dtype=np.uint32), 200.0)
    assert action.steering == pytest.approx(0.0), "silence produced a steering command"
    assert -0.5 < action.throttle < 0.0, "silence should ease off, not accelerate"
    assert rates.throttle_hz == 0.0


def test_asymmetry_steers_both_ways(motor: MotorDecoder, nodes: NodeTable) -> None:
    counts = np.zeros(len(nodes), dtype=np.uint32)
    counts[motor.steer_right.indices.astype(np.int64)] = 10
    right, _ = motor.decode(counts, 200.0)

    counts = np.zeros(len(nodes), dtype=np.uint32)
    counts[motor.steer_left.indices.astype(np.int64)] = 10
    left, _ = motor.decode(counts, 200.0)

    assert right.steering > 0.1
    assert left.steering < -0.1
    assert right.steering == pytest.approx(-left.steering, abs=1e-6)


def test_balanced_activity_goes_straight(motor: MotorDecoder, nodes: NodeTable) -> None:
    counts = np.zeros(len(nodes), dtype=np.uint32)
    counts[motor.steer_left.indices.astype(np.int64)] = 8
    counts[motor.steer_right.indices.astype(np.int64)] = 8
    action, rates = motor.decode(counts, 200.0)
    assert action.steering == pytest.approx(0.0, abs=1e-6)
    assert rates.asymmetry_hz == pytest.approx(0.0)


def test_saturating_drive_stays_inside_the_box(
    motor: MotorDecoder, nodes: NodeTable
) -> None:
    """HighwayEnv ContinuousAction 的 box 永遠是 [-1, 1]。FlyAction 會驗證。"""
    counts = counts_for(nodes, "DNp20", 10_000) + counts_for(nodes, "DNpe017", 10_000)
    action, _ = motor.decode(counts, 200.0)
    assert -1.0 <= action.throttle <= 1.0
    assert -1.0 <= action.steering <= 1.0


def test_rates_scale_with_the_window(motor: MotorDecoder, nodes: NodeTable) -> None:
    counts = counts_for(nodes, "DNpe017", 4)
    _, slow = motor.decode(counts, 200.0)
    _, fast = motor.decode(counts, 100.0)
    assert fast.throttle_hz == pytest.approx(2 * slow.throttle_hz)


def test_motor_needs_a_bilateral_pair(nodes: NodeTable) -> None:
    one_sided = NodeTable(
        body_id=nodes.body_id,
        cell_type=nodes.cell_type,
        superclass=nodes.superclass,
        # 把 DNp20 全推到同一側。
        xyz=np.abs(nodes.xyz),
    )
    with pytest.raises(ValueError, match="did not split across the midline"):
        MotorDecoder(one_sided, MotorConfig())


def test_motor_requires_its_cell_types(nodes: NodeTable) -> None:
    with pytest.raises(ValueError, match="no neurons of type"):
        MotorDecoder(nodes, MotorConfig(throttle_type="NoSuchType"))


def test_zero_window_is_rejected(motor: MotorDecoder, nodes: NodeTable) -> None:
    with pytest.raises(ValueError, match="window_ms must be positive"):
        motor.decode(np.zeros(len(nodes), dtype=np.uint32), 0.0)


# --- reward -------------------------------------------------------------

class SpyKernel:
    """只記注入次數的 KernelPort。"""

    def __init__(self, n: int = 614) -> None:
        self._n = n
        self.injections = 0
        self.steps = 0

    @property
    def n_neurons(self) -> int:
        return self._n

    @property
    def n_edges(self) -> int:
        return 0

    @property
    def time_ms(self) -> float:
        return float(self.steps)

    def inject(self, indices: np.ndarray, currents: np.ndarray) -> None:
        self.injections += 1

    def run(self, n_steps: int) -> None:
        self.steps += n_steps

    def drain_spike_counts(self) -> np.ndarray:
        return np.zeros(self._n, dtype=np.uint32)

    def peek_spike_counts(self) -> np.ndarray:
        return np.zeros(self._n, dtype=np.uint32)

    def voltages(self) -> np.ndarray:
        return np.zeros(self._n, dtype=np.float32)

    def reset(self, seed: int = 0, jitter: float = 0.0) -> None:
        self.steps = 0


@pytest.fixture
def aversive(nodes: NodeTable) -> AversiveSignal:
    return AversiveSignal(nodes, RewardConfig(duration_ms=200.0), dt_ms=1.0)


def test_aversive_is_closed_until_a_collision(aversive: AversiveSignal) -> None:
    kernel = SpyKernel()
    assert aversive.is_open is False
    assert aversive.apply(kernel) is False
    assert kernel.injections == 0


def test_aversive_window_lasts_its_configured_duration(
    aversive: AversiveSignal,
) -> None:
    aversive.on_collision(0)
    assert aversive.remaining_steps == 200

    aversive.tick(100)
    assert aversive.is_open, "window ended early"
    aversive.tick(100)
    assert not aversive.is_open, "window outlived its duration"


def test_aversive_retrigger_restarts_rather_than_stacks(
    aversive: AversiveSignal,
) -> None:
    """連續擦撞不該累積成一段超長電流。"""
    aversive.on_collision(0)
    aversive.tick(150)
    aversive.on_collision(150)
    assert aversive.remaining_steps == 200
    assert aversive.events == 2


def test_plasticity_is_off_by_default() -> None:
    assert RewardConfig().plasticity_enabled is False, (
        "v0 must ship the fixed-weight baseline"
    )


def test_aversive_requires_its_cell_type(nodes: NodeTable) -> None:
    with pytest.raises(ValueError, match="no neurons of type"):
        AversiveSignal(nodes, RewardConfig(dopamine_type="NoSuchType"), 1.0)


# --- calibration --------------------------------------------------------

@pytest.mark.parametrize(
    ("rate", "expected"),
    [
        (0.0, Verdict.SILENT),
        (0.05, Verdict.SILENT),
        (3.0, Verdict.ALIVE),
        (49.0, Verdict.ALIVE),
        (SATURATED_HZ + 1, Verdict.SATURATED),
        (1e4, Verdict.SATURATED),
    ],
)
def test_verdict_thresholds(rate: float, expected: Verdict) -> None:
    assert verdict_for(rate) is expected


def test_measure_discards_warmup_and_reports_rate() -> None:
    class Firing(SpyKernel):
        def drain_spike_counts(self) -> np.ndarray:
            # 每個神經元在窗口內放 2 次 -> 1000 ms 窗口 = 2 Hz
            return np.full(self._n, 2, dtype=np.uint32)

    result = measure(Firing(), n_steps=1000, dt_ms=1.0, syn_gain=0.01)
    assert result.mean_rate_hz == pytest.approx(2.0)
    assert result.verdict is Verdict.ALIVE
    assert result.active_fraction == pytest.approx(1.0)


def test_measure_rejects_a_zero_window() -> None:
    with pytest.raises(ValueError, match="n_steps must be positive"):
        measure(SpyKernel(), n_steps=0, dt_ms=1.0)


def test_alive_band_reports_none_when_nothing_works() -> None:
    """沒有可用操作點是一個合法且重要的答案。"""
    results = [
        GainResult(1e-6, 0.0, 0.0, Verdict.SILENT, 0.1),
        GainResult(1e3, 9e3, 1.0, Verdict.SATURATED, 0.1),
    ]
    assert alive_band(results) is None


def test_alive_band_spans_the_working_gains() -> None:
    results = [
        GainResult(1e-6, 0.0, 0.0, Verdict.SILENT, 0.1),
        GainResult(0.01, 3.0, 0.2, Verdict.ALIVE, 0.1),
        GainResult(0.05, 20.0, 0.6, Verdict.ALIVE, 0.1),
        GainResult(1e3, 9e3, 1.0, Verdict.SATURATED, 0.1),
    ]
    assert alive_band(results) == (0.01, 0.05)


def test_advice_matches_the_verdict() -> None:
    assert "raise" in GainResult(1.0, 0.0, 0.0, Verdict.SILENT, 0.1).advice
    assert "lower" in GainResult(1.0, 9e3, 1.0, Verdict.SATURATED, 0.1).advice


# --- fly_runner ---------------------------------------------------------

class FakeEnv:
    """EnvPort 的最小實作。可設定第幾步撞車 / 結束。"""

    def __init__(self, crash_at: int | None = None, done_at: int | None = None) -> None:
        self.crash_at = crash_at
        self.done_at = done_at
        self.steps = 0
        self.resets = 0
        self.actions: list[FlyAction] = []

    def _obs(self) -> Observation:
        return np.full((4, *GRID), 120.0, dtype=np.float32)

    def reset(self, seed: int | None = None) -> Observation:
        self.resets += 1
        return self._obs()

    def step(self, action: FlyAction) -> StepResult:
        self.steps += 1
        self.actions.append(action)
        return StepResult(
            obs=self._obs(),
            reward=1.0,
            terminated=self.steps == self.done_at,
            truncated=False,
            crashed=self.steps == self.crash_at,
            speed=22.0,
        )

    def render(self) -> np.ndarray | None:
        return None

    def close(self) -> None:
        pass

    @property
    def config(self) -> dict[str, object]:
        return {}


def runner_for(
    nodes: NodeTable, env: FakeEnv, kernel: SpyKernel | None = None
) -> FlyRunner:
    cfg = Config(
        lif=LIFConfig(dt_ms=1.0),
        retina=RETINA,
        env=EnvConfig(policy_hz=5),
        reward=RewardConfig(duration_ms=10.0),
    )
    return FlyRunner(kernel or SpyKernel(len(nodes)), env, nodes, cfg)


def test_runner_rejects_a_mismatched_kernel(nodes: NodeTable) -> None:
    with pytest.raises(ValueError, match="not built together"):
        runner_for(nodes, FakeEnv(), kernel=SpyKernel(n=3))


def test_one_tick_advances_a_full_window(nodes: NodeTable) -> None:
    env = FakeEnv()
    runner = runner_for(nodes, env)
    result = runner.tick()

    assert result.window_ms == 200.0  # 5 Hz -> 200 simsec
    assert runner.kernel.steps == 200
    assert env.steps == 1
    assert result.realtime_factor > 0


def test_tick_records_decide_then_step(nodes: NodeTable) -> None:
    runner = runner_for(nodes, FakeEnv())
    runner.tick()

    rows = runner.timeline()
    assert [r["exec_type"] for r in rows] == [
        str(ActExecType.DECIDE), str(ActExecType.STEP),
    ]


def test_closed_window_uses_the_fast_path(nodes: NodeTable) -> None:
    """嫌惡窗口關閉時,每個 action 只跨一次 FFI(retina 的 inject 那一次)。"""
    runner = runner_for(nodes, FakeEnv())
    runner.tick()
    assert runner.kernel.injections == 1


def test_open_window_injects_every_simstep(nodes: NodeTable) -> None:
    """開放問題 5 的解法:窗口要真的持續,不能退化成單一 step 的脈衝。"""
    runner = runner_for(nodes, FakeEnv(crash_at=1))
    runner.tick()  # 撞車,開啟 10 ms 的窗口
    before = runner.kernel.injections

    runner.tick()  # 慢路徑:逐步推進
    injected = runner.kernel.injections - before

    # 1 次 retina + 10 次 aversive(窗口 10 ms,dt 1 ms)
    assert injected == 11
    assert runner.aversive.is_open is False, "window should have drained"


def test_collision_is_recorded_and_opens_the_window(nodes: NodeTable) -> None:
    runner = runner_for(nodes, FakeEnv(crash_at=1))
    result = runner.tick()

    assert result.crashed is True
    assert runner.collisions == 1
    assert runner.aversive.is_open is True
    assert runner.bank.episode_summary()["env"][ActExecType.COLLIDE] == 1


def test_episode_end_resets_the_env_but_not_the_brain(nodes: NodeTable) -> None:
    """episode 邊界是 env 事件,不是腦事件。"""
    env = FakeEnv(done_at=1)
    runner = runner_for(nodes, env)
    runner.tick()

    assert env.resets == 2  # 建構時 1 次 + episode 結束 1 次
    assert runner.episode == 1
    assert runner.kernel.steps == 200, "kernel time must survive the reset"

    reset_row = next(
        r for r in runner.timeline() if r["exec_type"] == str(ActExecType.RESET)
    )
    assert reset_row["exec_detail"]["brain_state_kept"] is True


def test_simsec_follows_the_kernel_clock(nodes: NodeTable) -> None:
    runner = runner_for(nodes, FakeEnv())
    first = runner.tick()
    second = runner.tick()
    assert (first.simsec, second.simsec) == (0, 200)


def test_run_produces_one_result_per_action(nodes: NodeTable) -> None:
    runner = runner_for(nodes, FakeEnv())
    assert len(runner.run(3)) == 3
    assert runner.actions == 3


def test_negative_action_count_is_rejected(nodes: NodeTable) -> None:
    with pytest.raises(ValueError, match="n_actions must be >= 0"):
        runner_for(nodes, FakeEnv()).run(-1)


def test_anomalies_are_recorded_by_the_runner_not_the_bank(nodes: NodeTable) -> None:
    """bank 不自行驗證(docs/ACTSEC.md §3)。"""
    runner = runner_for(nodes, FakeEnv())
    runner.record_anomaly(100, {"reason": "test"})
    assert runner.bank.episode_summary()["motor"][ActExecType.MISMATCH] == 1


def test_provenance_labels_every_invented_interface(nodes: NodeTable) -> None:
    runner = runner_for(nodes, FakeEnv())
    invented = runner.provenance()["invented"]

    assert set(invented) == {"dynamics", "retina", "motor", "reward"}
    for key in ("retina", "motor", "reward"):
        assert "INVENTED" in str(invented[key]["kind"])
