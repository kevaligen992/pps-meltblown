"""Public contracts for electret calibration profiles and aligned web readings."""

from __future__ import annotations

from dataclasses import dataclass

from pps_meltblown.roll_checkpoint.contracts import RuleVersionRecord


@dataclass(frozen=True)
class CalibrationProfile:
    """Version-locked cross-batch normalization constants for PPS electret readings."""

    rule_version: str
    corona_ref_kv: float
    gsm_ref: float
    air_ref_bar: float
    decay_clip_pct: float = 100.0
    surface_floor_kv: float = -35.0
    surface_ceil_kv: float = 35.0
    sentinel_codes: tuple[float, ...] = (-9999.0, -999.0, 999.9, 9999.0)
    epsilon: float = 1e-12

    @classmethod
    def from_rule_version(cls, rule: RuleVersionRecord) -> "CalibrationProfile":
        if rule.corona_ref_kv <= 0.0 or rule.gsm_ref <= 0.0 or rule.air_ref_bar <= 0.0:
            raise ValueError("Calibration reference constants must be strictly positive")
        return cls(
            rule_version=rule.version_id,
            corona_ref_kv=rule.corona_ref_kv,
            gsm_ref=rule.gsm_ref,
            air_ref_bar=rule.air_ref_bar,
            decay_clip_pct=100.0,
        )


@dataclass(frozen=True)
class AlignedReading:
    """Normalized electret reading with explicit active mask and zero-contribution invariants."""

    canonical_key: tuple[str, int, int, str]
    roll_id: str
    web_lot: str
    die_zone: str
    width_mm: int
    sample_seq: int
    rule_version: str
    active_mask: bool
    effective_weight: float
    scaled_surface: float
    scaled_gsm: float
    scaled_air: float
    normalized_decay: float
    raw_decay_pct: float
    raw_surface_kv: float
    raw_basis_gsm: float
    masked_by_pad_or_trim: bool
    sentinel_quarantined: bool
    quarantine_reason: str = ""


@dataclass(frozen=True)
class AlignedShard:
    """Version-aligned shard ready for deterministic multi-die reduction."""

    shard_id: str
    die_zone: str
    web_lot: str
    rule_version: str
    readings: tuple[AlignedReading, ...]
    active_count: int
    masked_count: int
    sentinel_count: int
