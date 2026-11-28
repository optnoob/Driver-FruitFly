"""Every free parameter and path, in one place.

Layer: types. Imports nothing from other layers (CLAUDE.md §3).

INVENTED 標記的值沒有生物學依據 —— 是我們的建模選擇。任何依賴這些值的結果,
依賴的是我們,不是那隻蒼蠅。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# ---- paths ---------------------------------------------------------------
# types/config.py 在 flylight/types/ 底下,故 repo root 要上溯三層。
ROOT: Path = Path(__file__).resolve().parents[2]
DATA: Path = ROOT / "data"
RAW: Path = DATA / "malecns_v1"
DERIVED: Path = DATA / "derived"
OUTPUTS: Path = ROOT / "outputs"

# MaleCNS v1.0, CC BY 4.0。URL 與 sha256 在 data/sources.json。
EDGES_FEATHER: Path = RAW / "connectome-weights-male-cns-v1.0-minconf-0.5.feather"
ANNOTATIONS_FEATHER: Path = RAW / "body-annotations-male-cns-v1.0-minconf-0.5.feather"
NEUROTRANSMITTERS_FEATHER: Path = RAW / "body-neurotransmitters-male-cns-v1.0.feather"

GRAPH_NPZ: Path = DERIVED / "graph.npz"
NODES_PARQUET: Path = DERIVED / "nodes.parquet"
MANIFEST_JSON: Path = DERIVED / "manifest.json"
ACTSEC_DIR: Path = OUTPUTS / "actsec"

# ---- neurotransmitter -> edge sign --------------------------------------
# 正負號是「突觸前神經元」的屬性,不是突觸的屬性。
EXCITATORY: frozenset[str] = frozenset({"acetylcholine", "ach"})
INHIBITORY: frozenset[str] = frozenset({"gaba", "glutamate", "glu"})
# 單胺類是調節性的:這裡不給它快速離子型的正負號,故權重為 0,只透過
# 明確的 reward 路徑作用。未預測到的 NT 同樣為 0。
MODULATORY: frozenset[str] = frozenset(
    {"dopamine", "serotonin", "octopamine", "tyramine", "histamine"}
)

# MaleCNS 原生解析度。下游一律用 micron,避免單位歧義。
NM_PER_VOXEL: float = 8.0


@dataclass(frozen=True, slots=True)
class LIFConfig:
    """傳給 flylight_kernel.Params。全部 INVENTED。"""

    dt_ms: float = 1.0
    tau_m_ms: float = 20.0
    tau_syn_ms: float = 5.0
    v_rest: float = 0.0
    v_reset: float = 0.0
    v_thresh: float = 1.0
    refrac_ms: float = 2.0
    # 最關鍵的自由參數:太低則全網靜默,太高則飽和。見 docs/ARCHITECTURE.md 開放問題 3。
    syn_gain: float = 0.01
    i_bias: float = 0.0

    def __post_init__(self) -> None:
        if self.dt_ms <= 0 or self.tau_m_ms <= 0 or self.tau_syn_ms <= 0:
            raise ValueError("dt and time constants must be > 0")
        if self.v_thresh <= self.v_reset:
            raise ValueError("v_thresh must exceed v_reset")


@dataclass(frozen=True, slots=True)
class RetinaConfig:
    """INVENTED。pixel -> 感光細胞的綁定方式與驅動強度。"""

    # 必須與 env 的 observation_shape 一致(EnvConfig 由此取值)。
    shape: tuple[int, int] = (128, 64)
    # 視為外層感光細胞的 cell type。先用 inspect/probe 確認真實詞彙再信任這組值。
    photoreceptor_types: tuple[str, ...] = ("R1", "R2", "R3", "R4", "R5", "R6")
    # R8(色彩)保持未接線:灰階觀測沒有顏色可給它,硬塞亮度等於捏造訊號。
    color_types: tuple[str, ...] = ("R8",)
    w_luminance: float = 0.3
    w_motion: float = 0.7  # 蒼蠅視覺以運動為主
    i_photo: float = 2.0   # full drive 時注入的電流峰值


@dataclass(frozen=True, slots=True)
class MotorConfig:
    """INVENTED。工程指派,不是已確認的自然運動角色。

    這兩群是 doomfly 用的(DNp20 轉向、DNpe017 前進+開火),沿用是為了讓選擇
    可追溯到既有工作,而不是隨手挑的。
    """

    steering_type: str = "DNp20"
    throttle_type: str = "DNpe017"
    steer_scale: float = 20.0      # 達到滿舵所需的左右不對稱(Hz)
    throttle_scale: float = 20.0   # 達到滿油門所需的 bias 以上發放率(Hz)
    throttle_bias: float = 5.0     # 讀作「無指令」的發放率(Hz)


@dataclass(frozen=True, slots=True)
class RewardConfig:
    """INVENTED。人造嫌惡訊號;形狀沿用 doomfly。"""

    dopamine_type: str = "PPL101"
    i_aversive: float = 5.0
    duration_ms: float = 200.0
    # v0 關閉可塑性:baseline 必須是固定權重的蒼蠅。
    plasticity_enabled: bool = False


@dataclass(frozen=True, slots=True)
class EnvConfig:
    scenario: str = "highway-v0"
    policy_hz: int = 5          # 每模擬秒的 env 決策次數
    stack_size: int = 4
    duration: int = 40
    vehicles_count: int = 50
    render_scaling: float = 1.75
    seed: int = 0

    def gym_config(self, retina: RetinaConfig) -> dict[str, Any]:
        """HighwayEnv 的 config dict。observation_shape 由 RetinaConfig 決定,
        兩邊不可能對不上(DRY,CLAUDE.md §2)。
        """
        return {
            "observation": {
                "type": "GrayscaleObservation",
                "observation_shape": retina.shape,
                "stack_size": self.stack_size,
                "weights": [0.2989, 0.5870, 0.1140],
                "scaling": self.render_scaling,
            },
            "action": {
                "type": "ContinuousAction",
                # class 預設值,明寫出來讓映射可稽核。
                "acceleration_range": (-5.0, 5.0),
                "steering_range": (-0.7853981633974483, 0.7853981633974483),
                "longitudinal": True,
                "lateral": True,
            },
            "policy_frequency": self.policy_hz,
            "duration": self.duration,
            "vehicles_count": self.vehicles_count,
        }


@dataclass(frozen=True, slots=True)
class StreamConfig:
    host: str = "127.0.0.1"
    port: int = 8766
    # 每 frame 送 166k 個值約 2 MB JSON;UI 已有全部 soma 座標,只需要活躍子集。
    top_k: int = 4000
    send_env_frame: bool = True
    jpeg_quality: int = 70


@dataclass(frozen=True, slots=True)
class StoreConfig:
    """actsec CSV 落地。rotation 14 天,對應上游 moderator_sql_store 的政策。"""

    directory: Path = ACTSEC_DIR
    retention_days: int = 14


@dataclass(frozen=True)
class Config:
    lif: LIFConfig = field(default_factory=LIFConfig)
    retina: RetinaConfig = field(default_factory=RetinaConfig)
    motor: MotorConfig = field(default_factory=MotorConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    stream: StreamConfig = field(default_factory=StreamConfig)
    store: StoreConfig = field(default_factory=StoreConfig)

    @property
    def steps_per_action(self) -> int:
        """一個 env action 等於多少 simsec(= kernel step = 模擬毫秒)。"""
        ms = 1000.0 / self.env.policy_hz
        return max(1, round(ms / self.lif.dt_ms))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


CONFIG = Config()
