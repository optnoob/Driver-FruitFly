"""HighwayEnvAdapter — EnvPort 的實作,包住 gymnasium / highway_env。

Layer: repo。這是唯一 import gymnasium 的地方(CLAUDE.md §3)。

邊界驗證(§3):env 回傳的 info 是外部資料。crashed / speed 在這裡取出並轉型,
原始 dict 不流進 service —— 不同 scenario 的 info 欄位不一樣,service 不該知道。

兩個實測發現(2026-11-28,對 highway-env 1.12.1 驗證過):

1. GrayscaleObservation 自建一個 offscreen EnvViewer,所以 **SDL_VIDEODRIVER=dummy
   會讓觀測全為 0**。無頭環境 / CI 不可設那個變數,否則蒼蠅永遠看不到東西,
   而且不會有任何錯誤 —— 只是一隻瞎蠅。

2. frame stack 在**每次 reset** 都被歸零,只留最新一張(實測:reset 後各張的
   max 是 [0, 0, 0, 254])。所以 retina 的運動通道
   |frame[-1] - frame[-2]| 在每集的第一步會看到一個假的全亮暫態。
   見 docs/ARCHITECTURE.md 開放問題 6 —— 這要在 service/retina.py 處理。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from loguru import logger

from flylight.types.actions import FlyAction
from flylight.types.config import CONFIG, EnvConfig, RetinaConfig
from flylight.types.ports import Observation, StepResult

if TYPE_CHECKING:
    from flylight.types.ports import EnvPort


class HighwayEnvAdapter:
    def __init__(
        self,
        # 預設值取自 CONFIG 而非在此 new 一個:單一真相來源(DRY),
        # 且 frozen dataclass 共用實例是安全的。
        env_cfg: EnvConfig = CONFIG.env,
        retina_cfg: RetinaConfig = CONFIG.retina,
        *,
        render: bool = True,
    ) -> None:
        import gymnasium as gym
        import highway_env  # noqa: F401  註冊 highway-v0 等環境

        self._cfg = env_cfg.gym_config(retina_cfg)
        self._env = gym.make(
            env_cfg.scenario,
            config=self._cfg,
            render_mode="rgb_array" if render else None,
        )
        self._render_enabled = render
        self._seed = env_cfg.seed
        self._expected_shape = (env_cfg.stack_size, *retina_cfg.shape)
        logger.info(
            "env.created", scenario=env_cfg.scenario, policy_hz=env_cfg.policy_hz,
            observation_shape=retina_cfg.shape, stack_size=env_cfg.stack_size,
        )

    # ---- lifecycle -------------------------------------------------------

    def reset(self, seed: int | None = None) -> Observation:
        obs, _info = self._env.reset(seed=self._seed if seed is None else seed)
        return self._validate_obs(obs)

    def step(self, action: FlyAction) -> StepResult:
        obs, reward, terminated, truncated, info = self._env.step(action.to_array())
        return StepResult(
            obs=self._validate_obs(obs),
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            crashed=self._flag(info, "crashed"),
            speed=self._number(info, "speed"),
        )

    def render(self) -> np.ndarray | None:
        if not self._render_enabled:
            return None
        frame = self._env.render()
        return None if frame is None else np.asarray(frame, dtype=np.uint8)

    def close(self) -> None:
        self._env.close()

    @property
    def config(self) -> dict[str, Any]:
        """實際生效的 env config,寫進 provenance。回 copy,避免被下游改到。"""
        return dict(self._cfg)

    # ---- boundary validation --------------------------------------------

    def _validate_obs(self, obs: Any) -> Observation:
        """GrayscaleObservation 是 (stack_size, W, H),最新一張在最後。

        形狀不符要在這裡爆,而不是等 retina 的 gather 給出一個意義不明的
        IndexError —— 那時已經看不出是 config 對不上。
        """
        arr = np.asarray(obs, dtype=np.float32)
        if arr.shape != self._expected_shape:
            raise ValueError(
                f"observation shape {arr.shape} != expected {self._expected_shape}; "
                "EnvConfig.stack_size / RetinaConfig.shape disagree with the env"
            )
        return arr

    @staticmethod
    def _flag(info: Any, key: str) -> bool:
        """info 可能沒有這個鍵(視 scenario 而定),缺就當 False。"""
        if not isinstance(info, dict):
            return False
        return bool(info.get(key, False))

    @staticmethod
    def _number(info: Any, key: str) -> float:
        if not isinstance(info, dict):
            return 0.0
        value = info.get(key, 0.0)
        try:
            number = float(value)
        except (TypeError, ValueError):
            logger.warning("env.info_not_numeric", key=key, value=repr(value))
            return 0.0
        # NaN 會靜默污染下游的平均值,當成缺值處理。
        return number if np.isfinite(number) else 0.0


if TYPE_CHECKING:
    _: type[EnvPort] = HighwayEnvAdapter
