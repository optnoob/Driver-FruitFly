"""FlyRunner — 閉環:HighwayEnv <-> connectome kernel <-> Actsec_bank。

Layer: service。import types / repo / bank(CLAUDE.md §3)。
傳輸(WebSocket)不在這裡 —— 那是 api 層的事(§3 關注點分離)。

腦狀態刻意跨 episode 保留:episode 邊界是 env 事件,不是腦事件。
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from loguru import logger

from flylight.bank.actsec_bank import Actsec_bank
from flylight.service.motor import MotorDecoder
from flylight.service.retina import RetinaMap
from flylight.service.reward import AversiveSignal
from flylight.types.actions import SUBJECT_MOTOR, ActsecRow, FlyAction, MotorRates
from flylight.types.config import Config
from flylight.types.connectome import NodeTable
from flylight.types.ports import EnvPort, KernelPort


@dataclass(frozen=True, slots=True)
class TickResult:
    """一次 env action 的結果。api 層據此組 ActivityFrame。"""

    simsec: int
    action: FlyAction
    rates: MotorRates
    spike_counts: np.ndarray
    window_ms: float
    speed: float
    reward: float
    crashed: bool
    episode: int
    aversive_open: bool
    realtime_factor: float
    ms_per_step: float
    # 累計值也帶著走,讓 api 層只靠 TickResult 就能組出一格,
    # 不必回頭問 runner 的狀態(§3 關注點分離)。
    actions: int
    collisions: int


class FlyRunner:
    def __init__(
        self,
        kernel: KernelPort,
        env: EnvPort,
        nodes: NodeTable,
        cfg: Config,
        bank: Actsec_bank | None = None,
    ) -> None:
        if len(nodes) != kernel.n_neurons:
            raise ValueError(
                f"nodes has {len(nodes):,} rows but kernel has "
                f"{kernel.n_neurons:,} neurons - they were not built together"
            )
        self.cfg = cfg
        self.kernel = kernel
        self.env = env
        self.nodes = nodes
        self.bank = bank or Actsec_bank()

        self.retina = RetinaMap(nodes, cfg.retina)
        self.motor = MotorDecoder(nodes, cfg.motor)
        self.aversive = AversiveSignal(nodes, cfg.reward, cfg.lif.dt_ms)

        self.obs = env.reset(cfg.env.seed)
        self.episode = 0
        self.actions = 0
        self.collisions = 0

    # ---- one action ------------------------------------------------------

    def tick(self) -> TickResult:
        cfg = self.cfg
        n_steps = cfg.steps_per_action
        # simsec 以 kernel 的時間為準,不是我們自己數的 —— 兩者若分歧,
        # 以 kernel 為真(它才是真的推進了多少模擬毫秒)。
        simsec = int(round(self.kernel.time_ms))

        idx, currents = self.retina.on_frame(self.obs)
        self.kernel.inject(idx, currents)

        wall = self._advance(n_steps)

        counts = self.kernel.drain_spike_counts()
        window_ms = n_steps * cfg.lif.dt_ms
        action, rates = self.motor.decode(counts, window_ms)
        self.bank.record_decide(simsec, action, rates, window_ms)

        result = self.env.step(action)
        self.obs = result.obs
        self.bank.record_step(simsec, result.speed, result.reward, action)

        if result.crashed:
            self.collisions += 1
            self.bank.record_collide(simsec, self.episode, result.speed)
            self.aversive.on_collision(simsec)

        if result.done:
            self.episode += 1
            self.bank.record_reset(simsec, self.episode, result.reason)
            self.obs = self.env.reset()
            # kernel 不重設。見模組 docstring。

        self.actions += 1
        return TickResult(
            simsec=simsec,
            action=action,
            rates=rates,
            spike_counts=counts,
            window_ms=window_ms,
            speed=result.speed,
            reward=result.reward,
            crashed=result.crashed,
            episode=self.episode,
            aversive_open=self.aversive.is_open,
            realtime_factor=(window_ms / 1000.0) / max(wall, 1e-9),
            ms_per_step=wall * 1000.0 / n_steps,
            actions=self.actions,
            collisions=self.collisions,
        )

    def _advance(self, n_steps: int) -> float:
        """推進 n_steps 個 simsec,回傳實際耗費的 wall-clock 秒數。

        兩條路徑(開放問題 5 的解法):

        快路徑 —— 嫌惡窗口關閉時,一次 run(n)。整個迴圈在 Rust 裡、GIL 已釋放,
        每個 action 只跨一次 FFI。

        慢路徑 —— 窗口開啟時逐步推進,因為 kernel 每步都清掉 ext,而 run(n) 不給
        Python 任何中途注入的機會。代價是 n_steps 次 FFI 跨越而非一次
        (預設 200 次/action)。只在窗口開啟的那 200 ms 內付這個代價,
        且那是為了讓窗口真的持續 200 ms —— 否則它會退化成單一 step 的脈衝。
        """
        t0 = perf_counter()
        if not self.aversive.is_open:
            self.kernel.run(n_steps)
        else:
            for _ in range(n_steps):
                self.aversive.apply(self.kernel)
                self.kernel.run(1)
                self.aversive.tick(1)
        return perf_counter() - t0

    # ---- run -------------------------------------------------------------

    def run(self, n_actions: int) -> list[TickResult]:
        if n_actions < 0:
            raise ValueError(f"n_actions must be >= 0, got {n_actions}")
        return [self.tick() for _ in range(n_actions)]

    # ---- reporting -------------------------------------------------------

    def timeline(self) -> list[ActsecRow]:
        return self.bank.read_actsec()

    def record_anomaly(self, simsec: int, detail: dict[str, object]) -> None:
        """bank 不自行驗證,所以異常由這一層判斷並記錄(docs/ACTSEC.md §3)。"""
        self.bank.record_mismatch(simsec, SUBJECT_MOTOR, detail)

    def provenance(self) -> dict[str, object]:
        """UI 必須顯示的來源與「哪些是我們發明的」。"""
        return {
            "nNeurons": self.kernel.n_neurons,
            "nEdges": self.kernel.n_edges,
            "environment": self.cfg.env.scenario,
            "stepsPerAction": self.cfg.steps_per_action,
            "invented": {
                "dynamics": "LIF parameters chosen by us, not measured",
                "retina": self.retina.describe(),
                "motor": self.motor.describe(),
                "reward": self.aversive.describe(),
            },
        }

    def summary(self) -> dict[str, object]:
        return {
            "actions": self.actions,
            "episodes": self.episode,
            "collisions": self.collisions,
            "simsec": int(round(self.kernel.time_ms)),
            "outcomes": self.bank.episode_summary(),
        }

    def close(self) -> None:
        self.env.close()
        logger.info("fly_runner.closed", **self.summary())
