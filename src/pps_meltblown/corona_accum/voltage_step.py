"""Exact microbatch gradient accumulation, global L2 clipping, and thermal-aging step."""

from __future__ import annotations

import hashlib
import math
from decimal import Decimal, ROUND_HALF_EVEN, getcontext
from typing import Iterable

from pps_meltblown.die_aggregator.contracts import VAL_SCALE, WT_SCALE

from .contracts import FeatureVectorLike, MicrobatchGradBuffer, ThermalScheduleConfig

GRAD_SCALE = VAL_SCALE * 1000  # 10^12 fixed-point precision for weighted gradients


def _quantize_dec(value: Decimal, scale: int) -> int:
    return int((value * Decimal(scale)).to_integral_value(rounding=ROUND_HALF_EVEN))


def thermal_aging_lr(step_num: int, config: ThermalScheduleConfig) -> float:
    """Compute monotonic thermal-aging learning rate clamped at min_lr."""
    if step_num < 0:
        raise ValueError("step_num must be non-negative")
    decayed = config.base_lr / (1.0 + config.thermal_decay_rate * float(step_num))
    return max(config.min_lr, decayed)


def accumulate_microbatch_buffer(
    buffer: MicrobatchGradBuffer,
    items: Iterable[FeatureVectorLike],
) -> MicrobatchGradBuffer:
    """Accumulate exact per-sample weighted gradients without per-microbatch normalization."""
    prev_prec = getcontext().prec
    try:
        getcontext().prec = 50
        w0 = Decimal(str(buffer.base_weights[0]))
        w1 = Decimal(str(buffer.base_weights[1]))
        w2 = Decimal(str(buffer.base_weights[2]))
        bias = Decimal(str(buffer.base_bias))
        two = Decimal(2)

        active_add = 0
        masked_add = 0
        weight_add_q = 0
        gw0_add_q = 0
        gw1_add_q = 0
        gw2_add_q = 0
        gb_add_q = 0
        loss_add_q = 0

        for item in items:
            if item.rule_version != buffer.rule_version:
                raise ValueError(
                    f"Feature rule_version ({item.rule_version}) != buffer rule_version ({buffer.rule_version})"
                )
            if not item.active_mask or item.effective_weight <= 0.0:
                masked_add += 1
                continue

            wt = Decimal(str(item.effective_weight))
            x0 = Decimal(str(item.scaled_surface))
            x1 = Decimal(str(item.scaled_gsm))
            x2 = Decimal(str(item.scaled_air))
            target = Decimal(str(item.normalized_decay))

            pred = w0 * x0 + w1 * x1 + w2 * x2 + bias
            err = pred - target
            wt_err2 = two * wt * err

            active_add += 1
            weight_add_q += _quantize_dec(wt, WT_SCALE)
            gw0_add_q += _quantize_dec(wt_err2 * x0, GRAD_SCALE)
            gw1_add_q += _quantize_dec(wt_err2 * x1, GRAD_SCALE)
            gw2_add_q += _quantize_dec(wt_err2 * x2, GRAD_SCALE)
            gb_add_q += _quantize_dec(wt_err2, GRAD_SCALE)
            loss_add_q += _quantize_dec(wt * err * err, GRAD_SCALE)
    finally:
        getcontext().prec = prev_prec

    return MicrobatchGradBuffer(
        rule_version=buffer.rule_version,
        base_weights=buffer.base_weights,
        base_bias=buffer.base_bias,
        microbatch_count=buffer.microbatch_count + 1,
        active_count=buffer.active_count + active_add,
        masked_count=buffer.masked_count + masked_add,
        weight_sum_q=buffer.weight_sum_q + weight_add_q,
        grad_w0_q=buffer.grad_w0_q + gw0_add_q,
        grad_w1_q=buffer.grad_w1_q + gw1_add_q,
        grad_w2_q=buffer.grad_w2_q + gw2_add_q,
        grad_bias_q=buffer.grad_bias_q + gb_add_q,
        loss_sum_q=buffer.loss_sum_q + loss_add_q,
    )


def merge_grad_buffers(
    left: MicrobatchGradBuffer, right: MicrobatchGradBuffer
) -> MicrobatchGradBuffer:
    """Associatively combine two MicrobatchGradBuffers rooted at the same base parameters."""
    if left.rule_version != right.rule_version:
        raise ValueError("Cannot merge gradient buffers with different rule versions")
    if left.base_weights != right.base_weights or left.base_bias != right.base_bias:
        raise ValueError("Cannot merge gradient buffers with mismatched base parameters")
    return MicrobatchGradBuffer(
        rule_version=left.rule_version,
        base_weights=left.base_weights,
        base_bias=left.base_bias,
        microbatch_count=left.microbatch_count + right.microbatch_count,
        active_count=left.active_count + right.active_count,
        masked_count=left.masked_count + right.masked_count,
        weight_sum_q=left.weight_sum_q + right.weight_sum_q,
        grad_w0_q=left.grad_w0_q + right.grad_w0_q,
        grad_w1_q=left.grad_w1_q + right.grad_w1_q,
        grad_w2_q=left.grad_w2_q + right.grad_w2_q,
        grad_bias_q=left.grad_bias_q + right.grad_bias_q,
        loss_sum_q=left.loss_sum_q + right.loss_sum_q,
    )


def compute_macro_step(
    buffer: MicrobatchGradBuffer,
    step_num: int,
    config: ThermalScheduleConfig,
) -> tuple[tuple[float, float, float], float, float, float, float, bool, float, str]:
    """Normalize accumulated integer gradients by total active weight, clip once, and step."""
    lr = thermal_aging_lr(step_num=step_num, config=config)
    if buffer.active_count == 0 or buffer.weight_sum_q <= 0:
        digest = _parameter_digest(buffer.rule_version, step_num, buffer.base_weights, buffer.base_bias)
        return buffer.base_weights, buffer.base_bias, 0.0, 0.0, 0.0, False, lr, digest

    prev_prec = getcontext().prec
    try:
        getcontext().prec = 56
        denom = Decimal(buffer.weight_sum_q) * Decimal(GRAD_SCALE // WT_SCALE)
        g0 = float(Decimal(buffer.grad_w0_q) / denom) + config.weight_decay * buffer.base_weights[0]
        g1 = float(Decimal(buffer.grad_w1_q) / denom) + config.weight_decay * buffer.base_weights[1]
        g2 = float(Decimal(buffer.grad_w2_q) / denom) + config.weight_decay * buffer.base_weights[2]
        gb = float(Decimal(buffer.grad_bias_q) / denom)
        mean_loss = float(Decimal(buffer.loss_sum_q) / denom)
    finally:
        getcontext().prec = prev_prec

    raw_norm = math.sqrt(g0 * g0 + g1 * g1 + g2 * g2 + gb * gb)
    was_clipped = raw_norm > config.clip_norm and raw_norm > 0.0
    if was_clipped:
        scale = config.clip_norm / raw_norm
        g0 *= scale
        g1 *= scale
        g2 *= scale
        gb *= scale
    clipped_norm = math.sqrt(g0 * g0 + g1 * g1 + g2 * g2 + gb * gb)

    new_weights = (
        buffer.base_weights[0] - lr * g0,
        buffer.base_weights[1] - lr * g1,
        buffer.base_weights[2] - lr * g2,
    )
    new_bias = buffer.base_bias - lr * gb
    digest = _parameter_digest(buffer.rule_version, step_num + 1, new_weights, new_bias)
    return new_weights, new_bias, mean_loss, raw_norm, clipped_norm, was_clipped, lr, digest


def _parameter_digest(
    rule_version: str,
    step_num: int,
    weights: tuple[float, float, float],
    bias: float,
) -> str:
    payload = (
        f"{rule_version}|{step_num}|{weights[0]:.12f}|{weights[1]:.12f}|"
        f"{weights[2]:.12f}|{bias:.12f}"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
