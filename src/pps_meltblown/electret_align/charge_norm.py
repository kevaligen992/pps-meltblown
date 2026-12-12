"""Numerical normalization, electrometer sentinel detection, and zero-variance guards."""

from __future__ import annotations

import math
from typing import Sequence

from pps_meltblown.web_slicer.contracts import WebSample, canonical_sample_key

from .contracts import AlignedReading, CalibrationProfile

_LN2 = math.log(2.0)


def _is_sentinel_value(value: float, sentinel_codes: Sequence[float]) -> bool:
    if not math.isfinite(value):
        return True
    for code in sentinel_codes:
        if math.isclose(value, code, rel_tol=0.0, abs_tol=1e-6):
            return True
    return False


def detect_sentinel_reason(sample: WebSample, profile: CalibrationProfile) -> str | None:
    """Return a diagnostic reason when an electrometer or process gauge reading is corrupted."""
    if sample.sensor_flag.upper() != "OK":
        return f"sensor_flag={sample.sensor_flag}"
    numeric_fields = (
        ("corona_kv", sample.corona_kv),
        ("basis_gsm", sample.basis_gsm),
        ("surface_kv", sample.surface_kv),
        ("decay_pct", sample.decay_pct),
        ("air_bar", sample.air_bar),
    )
    for name, val in numeric_fields:
        if _is_sentinel_value(val, profile.sentinel_codes):
            return f"sentinel_{name}"
    if sample.corona_kv <= 0.0 or sample.corona_kv > 80.0:
        return "corona_kv_out_of_range"
    if sample.basis_gsm <= 0.0 or sample.basis_gsm > 250.0:
        return "basis_gsm_out_of_range"
    if sample.air_bar <= 0.0 or sample.air_bar > 12.0:
        return "air_bar_out_of_range"
    if sample.surface_kv < profile.surface_floor_kv or sample.surface_kv > profile.surface_ceil_kv:
        return "surface_kv_saturated"
    if sample.decay_pct < 0.0 or sample.decay_pct > profile.decay_clip_pct:
        return "decay_pct_out_of_range"
    return None


def clamp_value(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def safe_standardize(values: Sequence[float], epsilon: float = 1e-12) -> tuple[float, ...]:
    """Zero-variance-safe shifted standardization returning 0.0 when spread collapses."""
    if not values:
        return ()
    anchor = values[0]
    n = len(values)
    shifted_sum = sum(v - anchor for v in values)
    mean = anchor + shifted_sum / n
    sq_sum = sum((v - mean) ** 2 for v in values)
    variance = max(0.0, sq_sum / n)
    std = math.sqrt(variance)
    if std < epsilon:
        return tuple(0.0 for _ in values)
    return tuple((v - mean) / std for v in values)


def align_single_sample(sample: WebSample, profile: CalibrationProfile) -> AlignedReading:
    """Convert one WebSample into a batch-invariant AlignedReading with strict zero-masking."""
    key = canonical_sample_key(sample)
    if sample.is_padded or sample.is_edge_trim:
        return AlignedReading(
            canonical_key=key,
            roll_id=sample.roll_id,
            web_lot=sample.web_lot,
            die_zone=sample.die_zone,
            width_mm=sample.width_mm,
            sample_seq=sample.sample_seq,
            rule_version=profile.rule_version,
            active_mask=False,
            effective_weight=0.0,
            scaled_surface=0.0,
            scaled_gsm=0.0,
            scaled_air=0.0,
            normalized_decay=0.0,
            raw_decay_pct=0.0,
            raw_surface_kv=0.0,
            raw_basis_gsm=0.0,
            masked_by_pad_or_trim=True,
            sentinel_quarantined=False,
            quarantine_reason="pad_or_edge_trim",
        )

    sentinel_reason = detect_sentinel_reason(sample, profile)
    if sentinel_reason is not None:
        return AlignedReading(
            canonical_key=key,
            roll_id=sample.roll_id,
            web_lot=sample.web_lot,
            die_zone=sample.die_zone,
            width_mm=sample.width_mm,
            sample_seq=sample.sample_seq,
            rule_version=profile.rule_version,
            active_mask=False,
            effective_weight=0.0,
            scaled_surface=0.0,
            scaled_gsm=0.0,
            scaled_air=0.0,
            normalized_decay=0.0,
            raw_decay_pct=0.0,
            raw_surface_kv=0.0,
            raw_basis_gsm=0.0,
            masked_by_pad_or_trim=False,
            sentinel_quarantined=True,
            quarantine_reason=sentinel_reason,
        )

    corona_ratio = clamp_value(sample.corona_kv / profile.corona_ref_kv, 0.25, 3.0)
    scaled_surface = clamp_value(
        (sample.surface_kv / (profile.corona_ref_kv * 0.5)) / corona_ratio, -4.0, 4.0
    )
    gsm_ratio = clamp_value(sample.basis_gsm / profile.gsm_ref, 0.25, 4.0)
    scaled_gsm = math.log(gsm_ratio)
    air_ratio = clamp_value(sample.air_bar / profile.air_ref_bar, 0.1, 6.0)
    scaled_air = math.log1p(air_ratio) - _LN2
    normalized_decay = clamp_value(sample.decay_pct / 100.0, 0.0, 1.0)
    effective_weight = clamp_value(gsm_ratio, 0.25, 4.0)

    return AlignedReading(
        canonical_key=key,
        roll_id=sample.roll_id,
        web_lot=sample.web_lot,
        die_zone=sample.die_zone,
        width_mm=sample.width_mm,
        sample_seq=sample.sample_seq,
        rule_version=profile.rule_version,
        active_mask=True,
        effective_weight=effective_weight,
        scaled_surface=scaled_surface,
        scaled_gsm=scaled_gsm,
        scaled_air=scaled_air,
        normalized_decay=normalized_decay,
        raw_decay_pct=sample.decay_pct,
        raw_surface_kv=sample.surface_kv,
        raw_basis_gsm=sample.basis_gsm,
        masked_by_pad_or_trim=False,
        sentinel_quarantined=False,
        quarantine_reason="",
    )
