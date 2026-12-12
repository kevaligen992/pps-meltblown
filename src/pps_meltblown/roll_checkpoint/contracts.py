"""Public contracts and domain exceptions for the roll checkpoint ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


class RollLedgerError(Exception):
    """Base exception for roll checkpoint storage invariants."""


class OptimisticLockError(RollLedgerError):
    """Raised when a checkpoint write observes a stale revision number."""


class IdempotencyConflictError(RollLedgerError):
    """Raised when a repeated commit_key carries a conflicting payload digest."""


class VersionMismatchError(RollLedgerError):
    """Raised when an operation references an inactive or rolled-back rule version."""


@dataclass(frozen=True)
class RuleVersionRecord:
    version_id: str
    corona_ref_kv: float
    gsm_ref: float
    air_ref_bar: float
    decay_limit_pct: float
    clip_norm: float
    status: str = "ACTIVE"
    created_seq: int = 1

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class BatchCommitRecord:
    commit_key: str
    roll_id: str
    web_lot: str
    rule_version: str
    active_count: int
    weight_sum_q: int
    decay_sum_q: int
    decay_sq_sum_q: int
    digest_hex: str
    status: str = "COMMITTED"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CheckpointRecord:
    checkpoint_id: str
    rule_version: str
    revision: int
    step_num: int
    weights: tuple[float, float, float]
    bias: float
    thermal_lr: float
    digest_hex: str

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class DefectQuarantineRecord:
    quarantine_id: str
    roll_id: str
    die_zone: str
    rule_version: str
    reason: str
    severity_score: float
    sample_count: int
    weight_factor: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RetractionRecord:
    retraction_id: str
    commit_key: str
    rule_version: str
    reason: str
    delta_active: int
    delta_weight_q: int
    delta_decay_q: int
    delta_decay_sq_q: int


@dataclass(frozen=True)
class RollbackResult:
    target_version: str
    isolated_versions: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class LedgerSnapshot:
    active_version: RuleVersionRecord
    checkpoint: CheckpointRecord
    committed_batches: int
    retracted_batches: int
    quarantined_shards: int
    versions: tuple[RuleVersionRecord, ...] = field(default_factory=tuple)
