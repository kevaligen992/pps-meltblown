"""Independent unit tests for roll_checkpoint (SQLite WAL, idempotency, locking, rollback)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pps_meltblown.roll_checkpoint import (
    BatchCommitRecord,
    CheckpointRecord,
    DefectQuarantineRecord,
    IdempotencyConflictError,
    OptimisticLockError,
    RetractionRecord,
    RollCheckpointService,
    VersionMismatchError,
)


def _commit(key: str, version: str = "electret-v1", digest: str = "sha-a") -> BatchCommitRecord:
    return BatchCommitRecord(
        commit_key=key,
        roll_id="PPS-R20",
        web_lot="LOT-20",
        rule_version=version,
        active_count=12,
        weight_sum_q=12_000_000_000,
        decay_sum_q=114_000_000_000_000_000_000,
        decay_sq_sum_q=1_083_000_000_000_000_000_000_000_000_000,
        digest_hex=digest,
    )


class TestRollCheckpoint(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = RollCheckpointService(":memory:")

    def tearDown(self) -> None:
        self.svc.close()

    def test_idempotent_commit_and_optimistic_lock_conflict(self) -> None:
        rec = _commit("CK-001", digest="dig-1")
        saved1, created1 = self.svc.commit_batch(rec)
        saved2, created2 = self.svc.commit_batch(rec)
        self.assertTrue(created1)
        self.assertFalse(created2)
        self.assertEqual(saved1.digest_hex, saved2.digest_hex)

        with self.assertRaises(IdempotencyConflictError):
            self.svc.commit_batch(_commit("CK-001", digest="dig-DIFFERENT"))

        ckpt = self.svc.get_checkpoint("electret-v1")
        updated = CheckpointRecord(
            checkpoint_id=ckpt.checkpoint_id,
            rule_version=ckpt.rule_version,
            revision=ckpt.revision,
            step_num=1,
            weights=(0.14, -0.07, 0.04),
            bias=0.09,
            thermal_lr=0.045,
            digest_hex="ckpt-step-1",
        )
        saved_ckpt = self.svc.advance_checkpoint(updated, expected_revision=1)
        self.assertEqual(saved_ckpt.revision, 2)
        with self.assertRaises(OptimisticLockError):
            self.svc.advance_checkpoint(updated, expected_revision=1)

    def test_large_arbitrary_precision_integer_moments_survive_sqlite_roundtrip(self) -> None:
        huge = BatchCommitRecord(
            commit_key="CK-HUGE",
            roll_id="PPS-R21",
            web_lot="LOT-21",
            rule_version="electret-v1",
            active_count=5,
            weight_sum_q=10**22,
            decay_sum_q=10**32 + 123456789,
            decay_sq_sum_q=10**42 + 987654321,
            digest_hex="dig-huge",
        )
        self.svc.commit_batch(huge)
        loaded = self.svc.get_batch_commit("CK-HUGE")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.weight_sum_q, huge.weight_sum_q)
        self.assertEqual(loaded.decay_sum_q, huge.decay_sum_q)
        self.assertEqual(loaded.decay_sq_sum_q, huge.decay_sq_sum_q)

    def test_rule_version_upgrade_and_rollback_marks_statuses(self) -> None:
        self.svc.register_rule_version("electret-v2", 40.0, 48.0, 3.4, activate=True)
        self.svc.register_rule_version("electret-v3", 42.0, 50.0, 3.6, activate=True)
        self.assertEqual(self.svc.get_active_rule_version().version_id, "electret-v3")

        rb = self.svc.rollback_rule_version("electret-v1", "rollback_to_baseline")
        self.assertEqual(rb.isolated_versions, ("electret-v2", "electret-v3"))
        self.assertEqual(self.svc.get_active_rule_version().version_id, "electret-v1")
        self.assertEqual(self.svc.get_rule_version("electret-v2").status, "ROLLED_BACK")
        self.assertEqual(self.svc.get_rule_version("electret-v3").status, "ROLLED_BACK")

        with self.assertRaises(VersionMismatchError):
            self.svc.commit_batch(_commit("CK-STALE", version="electret-v3"))

    def test_quarantine_and_idempotent_retraction_persistence(self) -> None:
        self.svc.commit_batch(_commit("CK-Q1"))
        q = DefectQuarantineRecord(
            quarantine_id="Q-1",
            roll_id="PPS-R20",
            die_zone="Z03-RIGHT",
            rule_version="electret-v1",
            reason="arc_breakdown_severe",
            severity_score=8.5,
            sample_count=12,
            weight_factor=0.0,
        )
        self.svc.record_quarantine(q)
        self.assertEqual(len(self.svc.list_quarantines("electret-v1")), 1)

        ret = RetractionRecord(
            retraction_id="RET-1",
            commit_key="CK-Q1",
            rule_version="electret-v1",
            reason="lab_recheck_failed",
            delta_active=-12,
            delta_weight_q=-12_000_000_000,
            delta_decay_q=-114_000_000_000_000_000_000,
            delta_decay_sq_q=-1_083_000_000_000_000_000_000_000_000_000,
        )
        _, applied1 = self.svc.record_retraction(ret)
        _, applied2 = self.svc.record_retraction(ret)
        self.assertTrue(applied1)
        self.assertFalse(applied2)
        self.assertEqual(self.svc.get_batch_commit("CK-Q1").status, "RETRACTED")

    def test_file_backed_sqlite_wal_persists_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "roll_wal.sqlite3")
            s1 = RollCheckpointService(db_path=db_file)
            s1.commit_batch(_commit("CK-PERSIST"))
            s1.close()

            s2 = RollCheckpointService(db_path=db_file)
            try:
                loaded = s2.get_batch_commit("CK-PERSIST")
                self.assertIsNotNone(loaded)
                self.assertEqual(loaded.roll_id, "PPS-R20")
                self.assertEqual(s2.snapshot().committed_batches, 1)
            finally:
                s2.close()

    def test_rollback_unknown_version_raises_version_mismatch(self) -> None:
        with self.assertRaises(VersionMismatchError):
            self.svc.rollback_rule_version("electret-v999", "invalid")


if __name__ == "__main__":
    unittest.main()
