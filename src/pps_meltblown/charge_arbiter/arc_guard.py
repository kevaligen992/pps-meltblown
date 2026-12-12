"""Robust cross-zone arc-breakdown detection, drift gating, and exact net-moment arithmetic."""

from __future__ import annotations

import statistics
from decimal import Decimal, getcontext
from typing import Sequence

from pps_meltblown.die_aggregator.contracts import DieAggregateReport, VAL_SCALE
from pps_meltblown.roll_checkpoint.contracts import (
    BatchCommitRecord,
    RetractionRecord,
    RuleVersionRecord,
)

from .contracts import ArbiterPolicy, NetLedgerMoments, ZoneDriftAlert

_DEC_VAL_SCALE = Decimal(VAL_SCALE)
_DEC_VAL_SCALE_SQ = Decimal(VAL_SCALE * VAL_SCALE)


def screen_die_zones(
    report: DieAggregateReport,
    rule: RuleVersionRecord,
    policy: ArbiterPolicy,
) -> tuple[ZoneDriftAlert, ...]:
    """Screen each die zone for high-decay arc breakdown or cross-zone robust MAD spikes."""
    if not report.per_zone_means:
        return ()
    values = list(report.per_zone_means.values())
    median_val = statistics.median(values)
    abs_devs = [abs(v - median_val) for v in values]
    mad = statistics.median(abs_devs)
    scaled_mad = max(mad * 1.4826, 0.5)

    alerts: list[ZoneDriftAlert] = []
    for zone, mean_decay in sorted(report.per_zone_means.items()):
        excess = mean_decay - rule.decay_limit_pct
        robust_z = (mean_decay - median_val) / scaled_mad if len(values) >= 3 else 0.0
        if excess > 0.0 or robust_z > policy.zone_mad_multiplier:
            severe = excess >= policy.severe_excess_pct or robust_z >= (policy.zone_mad_multiplier * 2.0)
            weight_factor = 0.0 if severe else policy.moderate_weight_factor
            reason = (
                "arc_breakdown_severe"
                if excess >= policy.severe_excess_pct
                else ("decay_limit_exceeded" if excess > 0.0 else "zone_mad_outlier")
            )
            severity = max(excess, robust_z)
            alerts.append(
                ZoneDriftAlert(
                    die_zone=zone,
                    zone_mean_decay=mean_decay,
                    severity_score=round(severity, 6),
                    weight_factor=weight_factor,
                    reason=reason,
                )
            )
    return tuple(alerts)


def evaluate_batch_drift(
    report: DieAggregateReport,
    baseline_mean_decay: float | None,
    policy: ArbiterPolicy,
) -> tuple[float, bool]:
    """Compute batch-to-batch mean decay shift and whether drift gating triggers."""
    if report.active_count == 0:
        return 0.0, False
    if baseline_mean_decay is None:
        drift = 0.0
    else:
        drift = abs(report.weighted_mean_decay - baseline_mean_decay)
    flagged = drift > policy.max_batch_drift_pct or report.decay_std > policy.max_std_pct
    return drift, flagged


def compute_net_ledger_moments(
    rule_version: str,
    commits: Sequence[BatchCommitRecord],
    retractions: Sequence[RetractionRecord],
) -> NetLedgerMoments:
    """Compute exact net integer moments by subtracting late retractions from committed batches."""
    net_active = sum(c.active_count for c in commits) + sum(r.delta_active for r in retractions)
    net_weight_q = sum(c.weight_sum_q for c in commits) + sum(r.delta_weight_q for r in retractions)
    net_decay_q = sum(c.decay_sum_q for c in commits) + sum(r.delta_decay_q for r in retractions)
    net_decay_sq_q = sum(c.decay_sq_sum_q for c in commits) + sum(r.delta_decay_sq_q for r in retractions)

    if net_active <= 0 or net_weight_q <= 0:
        return NetLedgerMoments(
            rule_version=rule_version,
            committed_count=len(commits),
            retracted_count=len(retractions),
            net_active_count=max(0, net_active),
            net_weight_sum_q=max(0, net_weight_q),
            net_decay_sum_q=0,
            net_decay_sq_sum_q=0,
            net_mean_decay=0.0,
            net_variance_decay=0.0,
        )

    prev_prec = getcontext().prec
    try:
        getcontext().prec = 56
        w_dec = Decimal(net_weight_q)
        mean_f = float(Decimal(net_decay_q) / (w_dec * _DEC_VAL_SCALE))
        var_num = net_weight_q * net_decay_sq_q - net_decay_q * net_decay_q
        if var_num < 0:
            var_num = 0
        var_f = float(Decimal(var_num) / (w_dec * w_dec * _DEC_VAL_SCALE_SQ))
    finally:
        getcontext().prec = prev_prec

    return NetLedgerMoments(
        rule_version=rule_version,
        committed_count=len(commits),
        retracted_count=len(retractions),
        net_active_count=net_active,
        net_weight_sum_q=net_weight_q,
        net_decay_sum_q=net_decay_q,
        net_decay_sq_sum_q=net_decay_sq_q,
        net_mean_decay=mean_f,
        net_variance_decay=var_f,
    )
