"""Public contracts for exact quantized charge-decay moment states and aggregate reports."""

from __future__ import annotations

from dataclasses import dataclass, field

VAL_SCALE = 10**9
WT_SCALE = 10**9


@dataclass(frozen=True)
class DecayMomentState:
    """Associative, order-invariant exact integer accumulator over aligned meltblown readings."""

    rule_version: str
    active_count: int = 0
    masked_count: int = 0
    sentinel_count: int = 0
    weight_sum_q: int = 0
    decay_sum_q: int = 0
    decay_sq_sum_q: int = 0
    surface_sum_q: int = 0
    gsm_sum_q: int = 0
    min_decay_q: int | None = None
    max_decay_q: int | None = None
    order_invariant_acc: int = 0
    zone_moments: tuple[tuple[str, int, int, int], ...] = field(default_factory=tuple)

    def zone_map(self) -> dict[str, tuple[int, int, int]]:
        return {z: (cnt, w, d) for z, cnt, w, d in self.zone_moments}


@dataclass(frozen=True)
class DieAggregateReport:
    """Finalized cross-shard charge-decay metrics derived from an exact DecayMomentState."""

    rule_version: str
    active_count: int
    masked_count: int
    sentinel_count: int
    weight_sum_q: int
    decay_sum_q: int
    decay_sq_sum_q: int
    weighted_mean_decay: float
    decay_variance: float
    decay_std: float
    mean_surface_kv: float
    mean_basis_gsm: float
    min_decay_pct: float
    max_decay_pct: float
    digest_hex: str
    per_zone_means: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "rule_version": self.rule_version,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "sentinel_count": self.sentinel_count,
            "weighted_mean_decay": self.weighted_mean_decay,
            "decay_variance": self.decay_variance,
            "decay_std": self.decay_std,
            "mean_surface_kv": self.mean_surface_kv,
            "mean_basis_gsm": self.mean_basis_gsm,
            "min_decay_pct": self.min_decay_pct,
            "max_decay_pct": self.max_decay_pct,
            "digest_hex": self.digest_hex,
            "per_zone_means": dict(self.per_zone_means),
        }


@dataclass(frozen=True)
class ExactScalarMoments:
    """Exact high-precision mean and variance for arbitrary shifted scalar series."""

    count: int
    mean: float
    variance: float
    std: float
