"""Every free parameter in one place.

Values marked INVENTED have no biological justification. They are modelling
choices, and any result that depends on them depends on us, not on the fly.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "malecns_v1"
DERIVED = DATA / "derived"

# --- raw inputs (MaleCNS v1.0, CC BY 4.0, FlyEM/HHMI Janelia + Cambridge
#     + MRC LMB + Google Research). URLs live in data/sources.json. ----------
EDGES_FEATHER = RAW / "connectome-weights-male-cns-v1.0-minconf-0.5.feather"
ANNOTATIONS_FEATHER = RAW / "body-annotations-male-cns-v1.0-minconf-0.5.feather"
NEUROTRANSMITTERS_FEATHER = RAW / "body-neurotransmitters-male-cns-v1.0.feather"

# --- derived artefacts ----------------------------------------------------
GRAPH_NPZ = DERIVED / "graph.npz"
NODES_PARQUET = DERIVED / "nodes.parquet"
MANIFEST_JSON = DERIVED / "manifest.json"

# --- neurotransmitter -> edge sign ----------------------------------------
# Sign is a property of the PREsynaptic neuron, not of the synapse.
EXCITATORY = {"acetylcholine", "ach"}
INHIBITORY = {"gaba", "glutamate", "glu"}
# Monoamines (dopamine, serotonin, octopamine) are modulatory: they do not get
# a fast ionotropic sign here, so their edges carry weight 0 and act only via
# the explicit reward pathway. Unknown/unpredicted NT is likewise 0.
MODULATORY = {"dopamine", "serotonin", "octopamine", "tyramine", "histamine"}


@dataclass(frozen=True)
class LIF:
    """Passed through to flylight_kernel.Params. All INVENTED."""

    dt_ms: float = 1.0
    tau_m_ms: float = 20.0
    tau_syn_ms: float = 5.0
    v_rest: float = 0.0
    v_reset: float = 0.0
    v_thresh: float = 1.0
    refrac_ms: float = 2.0
    # THE parameter to calibrate. See docs/ARCHITECTURE.md open question 3.
    syn_gain: float = 0.01
    i_bias: float = 0.0


@dataclass(frozen=True)
class Retina:
    """INVENTED. Pixel -> photoreceptor binding and its drive strength."""

    # Must match the env's observation_shape.
    shape: tuple[int, int] = (128, 64)
    # Cell types treated as outer photoreceptors. Verify against the real
    # annotation vocabulary with inspect_data.py before trusting this.
    photoreceptor_types: tuple[str, ...] = ("R1", "R2", "R3", "R4", "R5", "R6")
    # R8 (colour) stays unconnected: a grayscale observation has no colour to
    # give it, and injecting luminance there would be fabricating a signal.
    color_types: tuple[str, ...] = ("R8",)
    w_luminance: float = 0.3
    w_motion: float = 0.7  # fly vision is overwhelmingly motion-driven
    i_photo: float = 2.0  # peak injected current at full drive


@dataclass(frozen=True)
class Motor:
    """INVENTED. Engineered assignment, not a confirmed natural motor role.

    These two groups are the ones doomfly uses (DNp20 for turning, DNpe017 for
    move+fire), reused here so the choice is traceable to prior art.
    """

    steering_type: str = "DNp20"
    throttle_type: str = "DNpe017"
    steer_scale: float = 20.0  # Hz of L/R asymmetry for a full-lock turn
    throttle_scale: float = 20.0  # Hz above bias for full throttle
    throttle_bias: float = 5.0  # Hz read as "no command"


@dataclass(frozen=True)
class Reward:
    """INVENTED. Artificial aversive signal; shape borrowed from doomfly."""

    dopamine_type: str = "PPL101"
    i_aversive: float = 5.0
    duration_ms: float = 200.0
    # v0 ships with plasticity OFF: the baseline must be the fixed-weight fly.
    plasticity_enabled: bool = False


@dataclass(frozen=True)
class Env:
    scenario: str = "highway-v0"
    policy_hz: int = 5  # env decisions per simulated second
    stack_size: int = 4
    duration: int = 40
    vehicles_count: int = 50
    render_scaling: float = 1.75
    seed: int = 0

    def gym_config(self) -> dict:
        return {
            "observation": {
                "type": "GrayscaleObservation",
                "observation_shape": Retina.shape,
                "stack_size": self.stack_size,
                "weights": [0.2989, 0.5870, 0.1140],
                "scaling": self.render_scaling,
            },
            "action": {
                "type": "ContinuousAction",
                # Class defaults, stated explicitly so the mapping is auditable.
                "acceleration_range": (-5.0, 5.0),
                "steering_range": (-0.7853981633974483, 0.7853981633974483),
                "longitudinal": True,
                "lateral": True,
            },
            "policy_frequency": self.policy_hz,
            "duration": self.duration,
            "vehicles_count": self.vehicles_count,
        }


@dataclass(frozen=True)
class Stream:
    host: str = "127.0.0.1"
    port: int = 8766
    # Sending 166k values per frame would be ~2 MB of JSON at 5 Hz. Send only
    # the most active cells; the UI already has every soma position.
    top_k: int = 4000
    send_env_frame: bool = True
    jpeg_quality: int = 70


@dataclass(frozen=True)
class Config:
    lif: LIF = field(default_factory=LIF)
    retina: Retina = field(default_factory=Retina)
    motor: Motor = field(default_factory=Motor)
    reward: Reward = field(default_factory=Reward)
    env: Env = field(default_factory=Env)
    stream: Stream = field(default_factory=Stream)

    @property
    def steps_per_action(self) -> int:
        """Milliseconds of brain time per environment action."""
        ms = 1000.0 / self.env.policy_hz
        return max(1, round(ms / self.lif.dt_ms))

    def to_dict(self) -> dict:
        return asdict(self)


CONFIG = Config()
