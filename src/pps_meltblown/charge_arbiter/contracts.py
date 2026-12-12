"""Public contracts for electret drift gating, arc-defect quarantine, and late retraction."""

from __future__ import annotations

from dataclasses import dataclass, field

from pps_meltblown.corona_accum.contracts import CoronaStepResult
from pps_meltblown.roll_checkpoint.contracts import (
    BatchCommitRecord,
    DefectQuarantineRecord,
)


@dataclass(frozen=True)
class ArbiterPolicy:
    """Thresholds governing batch drift alerts and die-zone arc-breakdown quarantine."""

    max_batch_drift_pct: float = 3.5
    max_std_pct: float = 6.5
    zone_mad_multiplier: float = 3.0
    severe_excess_pct: float = 6.0
    moderate_weight_factor: float = 0.25


@dataclass(frozen=True)
class ZoneDriftAlert:
    """Per-die-zone anomaly score produced during arc-breakdown screening."""

    die_zone: str
    zone_mean_decay: float
    severity_score: float
    weight_factor: float
    reason: str


@dataclass(frozen=True)
class ArbiterVerdict:
    """Combined outcome of drift gating, defect quarantine, batch commit, and model step."""

    commit_key: str
    roll_id: str
    rule_version: str
    status: str
    batch_drift_pct: float
    created_commit: bool
    commit_record: BatchCommitRecord
    quarantined_zones: tuple[DefectQuarantineRecord, ...] = field(default_factory=tuple)
    step_result: CoronaStepResult | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "commit_key": self.commit_key,
            "roll_id": self.roll_id,
            "rule_version": self.rule_version,
            "status": self.status,
            "batch_drift_pct": self.batch_drift_pct,
            "created_commit": self.created_commit,
            "commit_record": self.commit_record.to_dict(),
            "quarantined_zones": [q.to_dict() for q in self.quarantined_zones],
            "step_result": self.step_result.to_dict() if self.step_result is not None else None,
        }


@dataclass(frozen=True)
class RetractionOutcome:
    """Outcome of retracting a previously committed batch after late lab re-inspection."""

    retraction_id: str
    commit_key: str
    rule_version: str
    applied: bool
    reason: str
    net_active_count: int
    net_mean_decay: float


@dataclass(frozen=True)
class NetLedgerMoments:
    """Exact net moments computed from committed batches minus late retractions."""

    rule_version: str
    committed_count: int
    retracted_count: int
    net_active_count: int
    net_weight_sum_q: int
    net_decay_sum_q: int
    net_decay_sq_sum_q: int
    net_mean_decay: float
    net_variance_decay: float
