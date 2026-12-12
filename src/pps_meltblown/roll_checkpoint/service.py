"""Public service facade for electret rule versioning and roll checkpoint persistence."""

from __future__ import annotations

from .contracts import (
    BatchCommitRecord,
    CheckpointRecord,
    DefectQuarantineRecord,
    LedgerSnapshot,
    RetractionRecord,
    RollbackResult,
    RuleVersionRecord,
    VersionMismatchError,
)
from .roll_wal import RollWalStore

DEFAULT_CHECKPOINT_ID = "primary-corona-line"


class RollCheckpointService:
    """High-level coordinator over the SQLite WAL roll ledger."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._store = RollWalStore(db_path=db_path)
        self._ensure_defaults()

    def _ensure_defaults(self) -> None:
        if self._store.fetch_active_rule_version() is None:
            self._store.insert_rule_version(
                RuleVersionRecord("electret-v1", 38.0, 45.0, 3.2, 18.0, 2.5, "ACTIVE", 1)
            )
        active = self.get_active_rule_version()
        self._init_checkpoint_if_missing(active.version_id)

    def _init_checkpoint_if_missing(self, version_id: str) -> None:
        key = self._checkpoint_key(version_id)
        if self._store.fetch_checkpoint(key) is None:
            self._store.save_checkpoint(
                CheckpointRecord(key, version_id, 1, 0, (0.15, -0.08, 0.05), 0.10, 0.05, f"genesis-{version_id}"),
                expected_revision=0,
            )

    @staticmethod
    def _checkpoint_key(rule_version: str) -> str:
        return f"{DEFAULT_CHECKPOINT_ID}:{rule_version}"

    def close(self) -> None:
        self._store.close()

    def get_active_rule_version(self) -> RuleVersionRecord:
        active = self._store.fetch_active_rule_version()
        if active is None:
            raise VersionMismatchError("No active electret rule version registered")
        return active

    def get_rule_version(self, version_id: str) -> RuleVersionRecord:
        record = self._store.fetch_rule_version(version_id)
        if record is None:
            raise VersionMismatchError(f"Unknown rule version: {version_id}")
        return record

    def assert_active_version(self, rule_version: str) -> RuleVersionRecord:
        active = self.get_active_rule_version()
        if rule_version != active.version_id:
            raise VersionMismatchError(f"Stale or inactive rule_version={rule_version}; active is {active.version_id}")
        return active

    def register_rule_version(
        self, version_id: str, corona_ref_kv: float, gsm_ref: float, air_ref_bar: float,
        decay_limit_pct: float = 18.0, clip_norm: float = 2.5, activate: bool = True,
    ) -> RuleVersionRecord:
        seq = self._store.next_version_seq()
        rec = RuleVersionRecord(
            version_id, corona_ref_kv, gsm_ref, air_ref_bar, decay_limit_pct, clip_norm,
            "ACTIVE" if activate else "SUPERSEDED", seq,
        )
        saved = self._store.insert_rule_version(rec)
        self._init_checkpoint_if_missing(version_id)
        return saved

    def rollback_rule_version(self, target_version: str, reason: str) -> RollbackResult:
        return self._store.rollback_to_version(target_version=target_version, reason=reason)

    def commit_batch(self, record: BatchCommitRecord) -> tuple[BatchCommitRecord, bool]:
        self.assert_active_version(record.rule_version)
        return self._store.upsert_batch_commit(record)

    def get_batch_commit(self, commit_key: str) -> BatchCommitRecord | None:
        return self._store.fetch_batch_commit(commit_key)

    def list_batch_commits(self, rule_version: str | None = None) -> tuple[BatchCommitRecord, ...]:
        return self._store.list_batch_commits(rule_version=rule_version)

    def get_checkpoint(self, rule_version: str | None = None) -> CheckpointRecord:
        ver = rule_version or self.get_active_rule_version().version_id
        ckpt = self._store.fetch_checkpoint(self._checkpoint_key(ver))
        if ckpt is None:
            raise VersionMismatchError(f"No checkpoint initialized for version {ver}")
        return ckpt

    def advance_checkpoint(self, record: CheckpointRecord, expected_revision: int) -> CheckpointRecord:
        self.assert_active_version(record.rule_version)
        return self._store.save_checkpoint(record=record, expected_revision=expected_revision)

    def record_quarantine(self, record: DefectQuarantineRecord) -> DefectQuarantineRecord:
        self.assert_active_version(record.rule_version)
        return self._store.insert_quarantine(record)

    def list_quarantines(self, rule_version: str | None = None) -> tuple[DefectQuarantineRecord, ...]:
        return self._store.list_quarantines(rule_version=rule_version)

    def record_retraction(self, record: RetractionRecord) -> tuple[RetractionRecord, bool]:
        self.assert_active_version(record.rule_version)
        return self._store.insert_retraction(record)

    def list_retractions(self, rule_version: str | None = None) -> tuple[RetractionRecord, ...]:
        return self._store.list_retractions(rule_version=rule_version)

    def snapshot(self) -> LedgerSnapshot:
        active = self.get_active_rule_version()
        ver = active.version_id
        return LedgerSnapshot(
            active_version=active,
            checkpoint=self.get_checkpoint(ver),
            committed_batches=len(self.list_batch_commits(ver)),
            retracted_batches=len(self.list_retractions(ver)),
            quarantined_shards=len(self.list_quarantines(ver)),
            versions=self._store.list_rule_versions(),
        )
