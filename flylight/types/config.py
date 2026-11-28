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
# 標籤取自 MaleCNS v1.0 的 consensus_nt(2026-11-28 清點過實際出現的值)。
EXCITATORY: frozenset[str] = frozenset({"acetylcholine", "ach"})

# histamine 必須在這裡,不能放進 MODULATORY。
#
# 果蠅的感光細胞是組織胺性的,而組織胺在這裡是**快速離子型抑制**:R1-R6 經由
# ort (HisCl2) 與 HisCl1 這兩個組織胺閘控氯離子通道作用在 L1/L2/L3 上。感光
# 細胞遇光去極化、釋放組織胺、使 LMC 超極化 —— ON/OFF 通道的符號反轉就是這樣
# 建起來的。
#
# 原先把它歸進 MODULATORY(sign 0)的後果是實測到的:全部 3,377 顆 R1-R6 的
# 14,785 條出邊權重都是 0,視網膜在電學上與腦完全斷開,syn_gain 掃過四個數量級
# 發放率都是 1.26 Hz 不動(只有被直接驅動的那 2.0% 在放電)。
INHIBITORY: frozenset[str] = frozenset(
    {"gaba", "glutamate", "glu", "histamine"}
)

# 單胺類是調節性的:不給快速離子型正負號,故權重為 0,只透過明確的 reward
# 路徑作用。
MODULATORY: frozenset[str] = frozenset(
    {"dopamine", "serotonin", "octopamine", "tyramine"}
)

# 上游明確標為「預測不出來」的值。與「這一列不存在」同樣處理(sign 0),但要
# 列在這裡 —— 否則它會被當成我們沒見過的標籤而一直發警告,真正的新標籤就被
# 淹沒了。MaleCNS v1.0 裡有 167 萬列是 unclear(多數不在我們的節點集內)。
UNKNOWN_NT: frozenset[str] = frozenset({"unclear", "unknown", ""})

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
    # 已對 MaleCNS v1.0 真實詞彙驗證(2026-11-28):外層感光細胞是**單一個**
    # type "R1-R6"(3,377 顆),不是 R1…R6 六個 type。寫成 R1/R2/... 會一顆都
    # 配不到。
    #
    # 交叉驗證:doomfly 說它用 3,335 個 R1-R6 輸入與 811 個 R8 —— 我們數到
    # R1-R6 = 3,377,而 R8p + R8y = 330 + 481 = 811,完全吻合。可見 doomfly 的
    # R8 只取有明確光譜身分的 p/y 兩型,排除 R8d 與 R8_unclear。我們沿用。
    photoreceptor_types: tuple[str, ...] = ("R1-R6",)
    # R8(色彩)保持未接線:灰階觀測沒有顏色可給它,硬塞亮度等於捏造訊號。
    color_types: tuple[str, ...] = ("R8p", "R8y")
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
