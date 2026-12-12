"""Exact fixed-point integer reduction and cancellation-free variance kernels."""

from __future__ import annotations

import hashlib
import math
from decimal import Decimal, ROUND_HALF_EVEN, getcontext
from typing import Iterable, Sequence

from pps_meltblown.electret_align.contracts import AlignedReading

from .contracts import (
    DecayMomentState,
    DieAggregateReport,
    ExactScalarMoments,
    VAL_SCALE,
    WT_SCALE,
)

_MASK_256 = (1 << 256) - 1
_DEC_VAL_SCALE = Decimal(VAL_SCALE)
_DEC_VAL_SCALE_SQ = Decimal(VAL_SCALE * VAL_SCALE)


def quantize_value(value: float, scale: int = VAL_SCALE) -> int:
    """Convert a finite float into a canonical scaled integer using banker's rounding."""
    if not math.isfinite(value):
        raise ValueError(f"Cannot quantize non-finite value: {value}")
    dec = Decimal(str(value)) * Decimal(scale)
    return int(dec.to_integral_value(rounding=ROUND_HALF_EVEN))


def _reading_hash_token(reading: AlignedReading, w_q: int, decay_q: int) -> int:
    payload = (
        f"{reading.rule_version}|{reading.die_zone}|{reading.width_mm}|"
        f"{reading.sample_seq}|{reading.roll_id}|{w_q}|{decay_q}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest(), "big")


def fold_aligned_readings(
    readings: Iterable[AlignedReading],
    rule_version: str,
) -> DecayMomentState:
    """Fold aligned readings into an exact associative integer moment accumulator."""
    active_count = 0
    masked_count = 0
    sentinel_count = 0
    weight_sum_q = 0
    decay_sum_q = 0
    decay_sq_sum_q = 0
    surface_sum_q = 0
    gsm_sum_q = 0
    min_decay_q: int | None = None
    max_decay_q: int | None = None
    hash_acc = 0
    zones: dict[str, list[int]] = {}

    for item in readings:
        if item.rule_version != rule_version:
            raise ValueError(
                f"Reading rule_version ({item.rule_version}) != state rule_version ({rule_version})"
            )
        if not item.active_mask:
            if item.masked_by_pad_or_trim:
                masked_count += 1
            elif item.sentinel_quarantined:
                sentinel_count += 1
            continue

        w_q = quantize_value(item.effective_weight, WT_SCALE)
        d_q = quantize_value(item.raw_decay_pct, VAL_SCALE)
        s_q = quantize_value(item.raw_surface_kv, VAL_SCALE)
        g_q = quantize_value(item.raw_basis_gsm, VAL_SCALE)

        active_count += 1
        weight_sum_q += w_q
        decay_sum_q += w_q * d_q
        decay_sq_sum_q += w_q * d_q * d_q
        surface_sum_q += w_q * s_q
        gsm_sum_q += w_q * g_q

        if min_decay_q is None or d_q < min_decay_q:
            min_decay_q = d_q
        if max_decay_q is None or d_q > max_decay_q:
            max_decay_q = d_q

        hash_acc = (hash_acc + _reading_hash_token(item, w_q, d_q)) & _MASK_256
        bucket = zones.get(item.die_zone)
        if bucket is None:
            zones[item.die_zone] = [1, w_q, w_q * d_q]
        else:
            bucket[0] += 1
            bucket[1] += w_q
            bucket[2] += w_q * d_q

    zone_tuple = tuple(
        (z, vals[0], vals[1], vals[2]) for z, vals in sorted(zones.items())
    )
    return DecayMomentState(
        rule_version=rule_version,
        active_count=active_count,
        masked_count=masked_count,
        sentinel_count=sentinel_count,
        weight_sum_q=weight_sum_q,
        decay_sum_q=decay_sum_q,
        decay_sq_sum_q=decay_sq_sum_q,
        surface_sum_q=surface_sum_q,
        gsm_sum_q=gsm_sum_q,
        min_decay_q=min_decay_q,
        max_decay_q=max_decay_q,
        order_invariant_acc=hash_acc,
        zone_moments=zone_tuple,
    )


def merge_moment_states(left: DecayMomentState, right: DecayMomentState) -> DecayMomentState:
    """Associatively and commutatively combine two DecayMomentState accumulators."""
    if left.rule_version != right.rule_version:
        raise ValueError(
            f"Cannot merge states across rule versions: {left.rule_version} vs {right.rule_version}"
        )
    if left.min_decay_q is None:
        merged_min = right.min_decay_q
    elif right.min_decay_q is None:
        merged_min = left.min_decay_q
    else:
        merged_min = min(left.min_decay_q, right.min_decay_q)

    if left.max_decay_q is None:
        merged_max = right.max_decay_q
    elif right.max_decay_q is None:
        merged_max = left.max_decay_q
    else:
        merged_max = max(left.max_decay_q, right.max_decay_q)

    merged_zones = {z: [c, w, d] for z, c, w, d in left.zone_moments}
    for z, c, w, d in right.zone_moments:
        if z in merged_zones:
            merged_zones[z][0] += c
            merged_zones[z][1] += w
            merged_zones[z][2] += d
        else:
            merged_zones[z] = [c, w, d]

    return DecayMomentState(
        rule_version=left.rule_version,
        active_count=left.active_count + right.active_count,
        masked_count=left.masked_count + right.masked_count,
        sentinel_count=left.sentinel_count + right.sentinel_count,
        weight_sum_q=left.weight_sum_q + right.weight_sum_q,
        decay_sum_q=left.decay_sum_q + right.decay_sum_q,
        decay_sq_sum_q=left.decay_sq_sum_q + right.decay_sq_sum_q,
        surface_sum_q=left.surface_sum_q + right.surface_sum_q,
        gsm_sum_q=left.gsm_sum_q + right.gsm_sum_q,
        min_decay_q=merged_min,
        max_decay_q=merged_max,
        order_invariant_acc=(left.order_invariant_acc + right.order_invariant_acc) & _MASK_256,
        zone_moments=tuple((z, v[0], v[1], v[2]) for z, v in sorted(merged_zones.items())),
    )


def finalize_moment_state(state: DecayMomentState) -> DieAggregateReport:
    """Convert exact arbitrary-precision integer moments into final float metrics and digest."""
    digest_payload = (
        f"{state.rule_version}|{state.active_count}|{state.weight_sum_q}|"
        f"{state.decay_sum_q}|{state.decay_sq_sum_q}|{state.order_invariant_acc:064x}"
    ).encode("utf-8")
    digest_hex = hashlib.sha256(digest_payload).hexdigest()

    if state.active_count == 0 or state.weight_sum_q <= 0:
        return DieAggregateReport(
            rule_version=state.rule_version,
            active_count=0,
            masked_count=state.masked_count,
            sentinel_count=state.sentinel_count,
            weight_sum_q=0,
            decay_sum_q=0,
            decay_sq_sum_q=0,
            weighted_mean_decay=0.0,
            decay_variance=0.0,
            decay_std=0.0,
            mean_surface_kv=0.0,
            mean_basis_gsm=0.0,
            min_decay_pct=0.0,
            max_decay_pct=0.0,
            digest_hex=digest_hex,
            per_zone_means={},
        )

    prev_prec = getcontext().prec
    try:
        getcontext().prec = 56
        w_dec = Decimal(state.weight_sum_q)
        mean_decay = float(Decimal(state.decay_sum_q) / (w_dec * _DEC_VAL_SCALE))
        var_num = state.weight_sum_q * state.decay_sq_sum_q - state.decay_sum_q * state.decay_sum_q
        if var_num < 0:
            var_num = 0
        variance = float(Decimal(var_num) / (w_dec * w_dec * _DEC_VAL_SCALE_SQ))
        mean_surface = float(Decimal(state.surface_sum_q) / (w_dec * _DEC_VAL_SCALE))
        mean_gsm = float(Decimal(state.gsm_sum_q) / (w_dec * _DEC_VAL_SCALE))
        per_zone: dict[str, float] = {}
        for z, _, z_w, z_d in state.zone_moments:
            if z_w > 0:
                per_zone[z] = float(Decimal(z_d) / (Decimal(z_w) * _DEC_VAL_SCALE))
    finally:
        getcontext().prec = prev_prec

    return DieAggregateReport(
        rule_version=state.rule_version,
        active_count=state.active_count,
        masked_count=state.masked_count,
        sentinel_count=state.sentinel_count,
        weight_sum_q=state.weight_sum_q,
        decay_sum_q=state.decay_sum_q,
        decay_sq_sum_q=state.decay_sq_sum_q,
        weighted_mean_decay=mean_decay,
        decay_variance=variance,
        decay_std=math.sqrt(variance),
        mean_surface_kv=mean_surface,
        mean_basis_gsm=mean_gsm,
        min_decay_pct=(state.min_decay_q or 0) / VAL_SCALE,
        max_decay_pct=(state.max_decay_q or 0) / VAL_SCALE,
        digest_hex=digest_hex,
        per_zone_means=per_zone,
    )


def compute_exact_scalar_moments(values: Sequence[float]) -> ExactScalarMoments:
    """Compute exact cancellation-free mean and variance for large-offset scalar series."""
    if not values:
        return ExactScalarMoments(count=0, mean=0.0, variance=0.0, std=0.0)
    prev_prec = getcontext().prec
    try:
        getcontext().prec = 64
        decs = [Decimal(str(v)) for v in values]
        n = Decimal(len(decs))
        anchor = decs[0]
        shifted = [d - anchor for d in decs]
        s1 = sum(shifted, Decimal(0))
        s2 = sum((d * d for d in shifted), Decimal(0))
        mean_dec = anchor + s1 / n
        var_dec = (s2 - (s1 * s1) / n) / n
        if var_dec < 0:
            var_dec = Decimal(0)
        mean_f = float(mean_dec)
        var_f = float(var_dec)
    finally:
        getcontext().prec = prev_prec
    return ExactScalarMoments(count=len(values), mean=mean_f, variance=var_f, std=math.sqrt(var_f))
