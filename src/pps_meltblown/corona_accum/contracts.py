"""Public contracts for corona-voltage gradient accumulation buffers and step outputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Protocol

from pps_meltblown.roll_checkpoint.contracts import CheckpointRecord


class FeatureVectorLike(Protocol):
    rule_version: str
    active_mask: bool
    effective_weight: float
    scaled_surface: float
    scaled_gsm: float
    scaled_air: float
    normalized_decay: float


@dataclass(frozen=True)
class CoronaSample:
    rule_version: str
    active_mask: bool
    effective_weight: float
    scaled_surface: float
    scaled_gsm: float
    scaled_air: float
    normalized_decay: float


@dataclass(frozen=True)
class ThermalScheduleConfig:
    base_lr: float = 0.05
    thermal_decay_rate: float = 0.08
    min_lr: float = 0.002
    weight_decay: float = 1e-4
    clip_norm: float = 2.5

    def __post_init__(self) -> None:
        if self.base_lr <= 0.0 or self.min_lr <= 0.0 or self.clip_norm <= 0.0:
            raise ValueError("Learning rates and clip_norm must be strictly positive")


@dataclass(frozen=True)
class MicrobatchGradBuffer:
    rule_version: str
    base_weights: tuple[float, float, float]
    base_bias: float
    microbatch_count: int = 0
    active_count: int = 0
    masked_count: int = 0
    weight_sum_q: int = 0
    grad_w0_q: int = 0
    grad_w1_q: int = 0
    grad_w2_q: int = 0
    grad_bias_q: int = 0
    loss_sum_q: int = 0


@dataclass(frozen=True)
class CoronaStepResult:
    rule_version: str
    step_num: int
    active_count: int
    microbatch_count: int
    mean_loss: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    effective_lr: float
    checkpoint: CheckpointRecord

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["checkpoint"] = self.checkpoint.to_dict()
        return data
