"""Public service facade for batch drift gating, defect quarantine, and late retraction."""

from __future__ import annotations

from typing import Sequence

from pps_meltblown.corona_accum.contracts import CoronaSample, FeatureVectorLike
from pps_meltblown.corona_accum.service import CoronaAccumService
from pps_meltblown.die_aggregator.contracts import DieAggregateReport
from pps_meltblown.roll_checkpoint.contracts import (
    BatchCommitRecord,
    DefectQuarantineRecord,
    RetractionRecord,
    RollbackResult,
    VersionMismatchError,
)
from pps_meltblown.roll_checkpoint.service import RollCheckpointService

from .arc_guard import compute_net_ledger_moments, evaluate_batch_drift, screen_die_zones
from .contracts import ArbiterPolicy, ArbiterVerdict, NetLedgerMoments, RetractionOutcome


class ChargeArbiterService:
    """Enforces drift gating, arc-breakdown quarantine, retraction, and version isolation."""

    def __init__(
        self,
        checkpoint_service: RollCheckpointService,
        corona_service: CoronaAccumService | None = None,
        policy: ArbiterPolicy | None = None,
    ) -> None:
        self._checkpoint_service = checkpoint_service
        self._corona_service = corona_service or CoronaAccumService(checkpoint_service)
        self._policy = policy or ArbiterPolicy()

    def current_net_moments(self, rule_version: str | None = None) -> NetLedgerMoments:
        ver = rule_version or self._checkpoint_service.get_active_rule_version().version_id
        commits = self._checkpoint_service.list_batch_commits(rule_version=ver)
        retractions = self._checkpoint_service.list_retractions(rule_version=ver)
        return compute_net_ledger_moments(ver, commits, retractions)

    def arbitrate_and_commit(
        self,
        commit_key: str,
        roll_id: str,
        web_lot: str,
        report: DieAggregateReport,
        feature_batches: Sequence[Sequence[FeatureVectorLike]] | None = None,
        expected_revision: int | None = None,
    ) -> ArbiterVerdict:
        active = self._checkpoint_service.assert_active_version(report.rule_version)
        base = self.current_net_moments(active.version_id)
        drift_pct, drift_flagged = evaluate_batch_drift(
            report, base.net_mean_decay if base.net_active_count > 0 else None, self._policy
        )
        zone_alerts = screen_die_zones(report, active, self._policy)

        quarantines: list[DefectQuarantineRecord] = []
        zone_weights: dict[str, float] = {}
        for alert in zone_alerts:
            zone_weights[alert.die_zone] = alert.weight_factor
            q_rec = DefectQuarantineRecord(
                f"Q:{commit_key}:{alert.die_zone}", roll_id, alert.die_zone, active.version_id,
                alert.reason, alert.severity_score, report.active_count, alert.weight_factor,
            )
            quarantines.append(self._checkpoint_service.record_quarantine(q_rec))

        commit_rec = BatchCommitRecord(
            commit_key, roll_id, web_lot, active.version_id, report.active_count,
            report.weight_sum_q, report.decay_sum_q, report.decay_sq_sum_q, report.digest_hex, "COMMITTED",
        )
        stored, created = self._checkpoint_service.commit_batch(commit_rec)

        step_res = None
        if created and feature_batches is not None:
            buf = self._corona_service.start_buffer(active.version_id)
            for mb in feature_batches:
                buf = self._corona_service.accumulate_microbatch(buf, self._apply_zone_weights(mb, zone_weights))
            step_res = self._corona_service.commit_macro_step(buf, expected_revision=expected_revision)

        if quarantines:
            status = "QUARANTINED_PARTIAL" if any(q.weight_factor > 0.0 for q in quarantines) else "QUARANTINED_ISOLATED"
        elif drift_flagged:
            status = "DRIFT_ALERT"
        else:
            status = "ACCEPTED"

        return ArbiterVerdict(
            commit_key, roll_id, active.version_id, status, round(drift_pct, 6),
            created, stored, tuple(quarantines), step_res,
        )

    @staticmethod
    def _apply_zone_weights(
        microbatch: Sequence[FeatureVectorLike], zone_weights: dict[str, float]
    ) -> list[FeatureVectorLike]:
        if not zone_weights:
            return list(microbatch)
        out: list[FeatureVectorLike] = []
        for item in microbatch:
            zone = getattr(item, "die_zone", None)
            if zone is None or zone not in zone_weights or not item.active_mask:
                out.append(item)
            else:
                factor = zone_weights[zone]
                out.append(CoronaSample(
                    item.rule_version, factor > 0.0, item.effective_weight * factor,
                    item.scaled_surface, item.scaled_gsm, item.scaled_air, item.normalized_decay,
                ))
        return out

    def retract_late_batch(self, commit_key: str, reason: str) -> RetractionOutcome:
        """Retract a previously committed roll batch with idempotent delta subtraction."""
        commit = self._checkpoint_service.get_batch_commit(commit_key)
        if commit is None:
            raise KeyError(f"Unknown commit_key for retraction: {commit_key}")
        active = self._checkpoint_service.assert_active_version(commit.rule_version)
        ret = RetractionRecord(
            f"RET:{commit_key}", commit_key, active.version_id, reason,
            -commit.active_count, -commit.weight_sum_q, -commit.decay_sum_q, -commit.decay_sq_sum_q,
        )
        saved, applied = self._checkpoint_service.record_retraction(ret)
        net = self.current_net_moments(active.version_id)
        return RetractionOutcome(saved.retraction_id, commit_key, active.version_id, applied, saved.reason, net.net_active_count, net.net_mean_decay)

    def rollback_version_and_isolate(self, target_version: str, reason: str) -> RollbackResult:
        """Roll back to an earlier electret rule version, isolating newer versions."""
        res = self._checkpoint_service.rollback_rule_version(target_version, reason)
        if self._checkpoint_service.get_active_rule_version().version_id != target_version:
            raise VersionMismatchError(f"Rollback verification failed for {target_version}")
        return res
