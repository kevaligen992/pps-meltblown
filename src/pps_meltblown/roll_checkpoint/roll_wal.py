"""SQLite WAL storage kernel for meltblown rule versions, batches, and checkpoints."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from .contracts import (
    BatchCommitRecord,
    CheckpointRecord,
    DefectQuarantineRecord,
    IdempotencyConflictError,
    OptimisticLockError,
    RetractionRecord,
    RollbackResult,
    RuleVersionRecord,
    VersionMismatchError,
)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS electret_rule_versions (version_id TEXT PRIMARY KEY, corona_ref_kv REAL NOT NULL,"
    " gsm_ref REAL NOT NULL, air_ref_bar REAL NOT NULL, decay_limit_pct REAL NOT NULL, clip_norm REAL NOT NULL,"
    " status TEXT NOT NULL, created_seq INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS roll_batch_commits (commit_key TEXT PRIMARY KEY, roll_id TEXT NOT NULL,"
    " web_lot TEXT NOT NULL, rule_version TEXT NOT NULL, active_count INTEGER NOT NULL, weight_sum_q TEXT NOT NULL,"
    " decay_sum_q TEXT NOT NULL, decay_sq_sum_q TEXT NOT NULL, digest_hex TEXT NOT NULL, status TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS corona_checkpoints (checkpoint_id TEXT PRIMARY KEY, rule_version TEXT NOT NULL,"
    " revision INTEGER NOT NULL, step_num INTEGER NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL,"
    " thermal_lr REAL NOT NULL, digest_hex TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS defect_quarantine (quarantine_id TEXT PRIMARY KEY, roll_id TEXT NOT NULL,"
    " die_zone TEXT NOT NULL, rule_version TEXT NOT NULL, reason TEXT NOT NULL, severity_score REAL NOT NULL,"
    " sample_count INTEGER NOT NULL, weight_factor REAL NOT NULL);"
    "CREATE TABLE IF NOT EXISTS retraction_ledger (retraction_id TEXT PRIMARY KEY, commit_key TEXT NOT NULL UNIQUE,"
    " rule_version TEXT NOT NULL, reason TEXT NOT NULL, delta_active INTEGER NOT NULL, delta_weight_q TEXT NOT NULL,"
    " delta_decay_q TEXT NOT NULL, delta_decay_sq_q TEXT NOT NULL);"
)


class RollWalStore:
    """Thread-safe SQLite WAL persistence backend supporting file and :memory: modes."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.executescript(SCHEMA_SQL)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _query_rows(self, table: str, order_col: str, rule_version: str | None = None) -> list[sqlite3.Row]:
        where = " WHERE rule_version = ?" if rule_version else ""
        sql = f"SELECT * FROM {table}{where} ORDER BY {order_col} ASC"
        with self._lock:
            return self._conn.execute(sql, (rule_version,) if rule_version else ()).fetchall()

    def insert_rule_version(self, rec: RuleVersionRecord) -> RuleVersionRecord:
        with self._lock, self._conn:
            if rec.status == "ACTIVE":
                self._conn.execute("UPDATE electret_rule_versions SET status = 'SUPERSEDED' WHERE status = 'ACTIVE'")
            self._conn.execute(
                "INSERT INTO electret_rule_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (rec.version_id, rec.corona_ref_kv, rec.gsm_ref, rec.air_ref_bar,
                 rec.decay_limit_pct, rec.clip_norm, rec.status, rec.created_seq),
            )
            return rec

    def fetch_rule_version(self, version_id: str) -> RuleVersionRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM electret_rule_versions WHERE version_id = ?", (version_id,)).fetchone()
        return self._to_rule(row) if row is not None else None

    def fetch_active_rule_version(self) -> RuleVersionRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM electret_rule_versions WHERE status = 'ACTIVE' ORDER BY created_seq DESC LIMIT 1"
            ).fetchone()
        return self._to_rule(row) if row is not None else None

    def list_rule_versions(self) -> tuple[RuleVersionRecord, ...]:
        return tuple(self._to_rule(r) for r in self._query_rows("electret_rule_versions", "created_seq"))

    def next_version_seq(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(MAX(created_seq), 0) AS m FROM electret_rule_versions").fetchone()
        return int(row["m"]) + 1

    def rollback_to_version(self, target_version: str, reason: str) -> RollbackResult:
        with self._lock, self._conn:
            target = self._conn.execute("SELECT created_seq FROM electret_rule_versions WHERE version_id = ?", (target_version,)).fetchone()
            if target is None:
                raise VersionMismatchError(f"Unknown rule version: {target_version}")
            seq = int(target["created_seq"])
            newer = self._conn.execute(
                "SELECT version_id FROM electret_rule_versions WHERE created_seq > ? ORDER BY created_seq ASC", (seq,)
            ).fetchall()
            self._conn.execute("UPDATE electret_rule_versions SET status = 'ROLLED_BACK' WHERE created_seq > ?", (seq,))
            self._conn.execute("UPDATE electret_rule_versions SET status = 'SUPERSEDED' WHERE created_seq < ?", (seq,))
            self._conn.execute("UPDATE electret_rule_versions SET status = 'ACTIVE' WHERE version_id = ?", (target_version,))
            return RollbackResult(target_version, tuple(str(r["version_id"]) for r in newer), reason)

    def upsert_batch_commit(self, rec: BatchCommitRecord) -> tuple[BatchCommitRecord, bool]:
        with self._lock, self._conn:
            existing = self._conn.execute("SELECT * FROM roll_batch_commits WHERE commit_key = ?", (rec.commit_key,)).fetchone()
            if existing is not None:
                stored = self._to_commit(existing)
                same = (
                    stored.roll_id == rec.roll_id and stored.rule_version == rec.rule_version
                    and stored.digest_hex == rec.digest_hex and stored.active_count == rec.active_count
                    and stored.weight_sum_q == rec.weight_sum_q and stored.decay_sum_q == rec.decay_sum_q
                )
                if not same:
                    raise IdempotencyConflictError(f"commit_key={rec.commit_key} already committed with different digest")
                return stored, False
            self._conn.execute(
                "INSERT INTO roll_batch_commits VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (rec.commit_key, rec.roll_id, rec.web_lot, rec.rule_version, rec.active_count,
                 str(rec.weight_sum_q), str(rec.decay_sum_q), str(rec.decay_sq_sum_q), rec.digest_hex, rec.status),
            )
            return rec, True

    def fetch_batch_commit(self, commit_key: str) -> BatchCommitRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM roll_batch_commits WHERE commit_key = ?", (commit_key,)).fetchone()
        return self._to_commit(row) if row is not None else None

    def list_batch_commits(self, rule_version: str | None = None) -> tuple[BatchCommitRecord, ...]:
        return tuple(self._to_commit(r) for r in self._query_rows("roll_batch_commits", "commit_key", rule_version))

    def fetch_checkpoint(self, checkpoint_id: str) -> CheckpointRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM corona_checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)).fetchone()
        return self._to_checkpoint(row) if row is not None else None

    def save_checkpoint(self, record: CheckpointRecord, expected_revision: int | None) -> CheckpointRecord:
        with self._lock, self._conn:
            existing = self._conn.execute("SELECT revision FROM corona_checkpoints WHERE checkpoint_id = ?", (record.checkpoint_id,)).fetchone()
            weights_raw = json.dumps(list(record.weights))
            if existing is None:
                if expected_revision not in (None, 0):
                    raise OptimisticLockError(f"Checkpoint {record.checkpoint_id} missing; expected rev {expected_revision}")
                self._conn.execute(
                    "INSERT INTO corona_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (record.checkpoint_id, record.rule_version, record.revision, record.step_num, weights_raw, record.bias, record.thermal_lr, record.digest_hex),
                )
                return record
            cur_rev = int(existing["revision"])
            if expected_revision is not None and cur_rev != expected_revision:
                raise OptimisticLockError(f"Checkpoint {record.checkpoint_id} revision conflict: expected {expected_revision}, actual {cur_rev}")
            next_rev = cur_rev + 1
            self._conn.execute(
                "UPDATE corona_checkpoints SET rule_version=?, revision=?, step_num=?, weights_json=?, bias=?, thermal_lr=?, digest_hex=? WHERE checkpoint_id=? AND revision=?",
                (record.rule_version, next_rev, record.step_num, weights_raw, record.bias, record.thermal_lr, record.digest_hex, record.checkpoint_id, cur_rev),
            )
            return CheckpointRecord(record.checkpoint_id, record.rule_version, next_rev, record.step_num, record.weights, record.bias, record.thermal_lr, record.digest_hex)

    def insert_quarantine(self, rec: DefectQuarantineRecord) -> DefectQuarantineRecord:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO defect_quarantine VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (rec.quarantine_id, rec.roll_id, rec.die_zone, rec.rule_version, rec.reason, rec.severity_score, rec.sample_count, rec.weight_factor),
            )
            return rec

    def list_quarantines(self, rule_version: str | None = None) -> tuple[DefectQuarantineRecord, ...]:
        return tuple(
            DefectQuarantineRecord(str(r["quarantine_id"]), str(r["roll_id"]), str(r["die_zone"]), str(r["rule_version"]),
                                   str(r["reason"]), float(r["severity_score"]), int(r["sample_count"]), float(r["weight_factor"]))
            for r in self._query_rows("defect_quarantine", "quarantine_id", rule_version)
        )

    def insert_retraction(self, rec: RetractionRecord) -> tuple[RetractionRecord, bool]:
        with self._lock, self._conn:
            existing = self._conn.execute("SELECT * FROM retraction_ledger WHERE commit_key = ?", (rec.commit_key,)).fetchone()
            if existing is not None:
                return self._to_retraction(existing), False
            self._conn.execute(
                "INSERT INTO retraction_ledger VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (rec.retraction_id, rec.commit_key, rec.rule_version, rec.reason, rec.delta_active,
                 str(rec.delta_weight_q), str(rec.delta_decay_q), str(rec.delta_decay_sq_q)),
            )
            self._conn.execute("UPDATE roll_batch_commits SET status = 'RETRACTED' WHERE commit_key = ?", (rec.commit_key,))
            return rec, True

    def list_retractions(self, rule_version: str | None = None) -> tuple[RetractionRecord, ...]:
        return tuple(self._to_retraction(r) for r in self._query_rows("retraction_ledger", "retraction_id", rule_version))

    @staticmethod
    def _to_rule(r: sqlite3.Row) -> RuleVersionRecord:
        return RuleVersionRecord(str(r["version_id"]), float(r["corona_ref_kv"]), float(r["gsm_ref"]), float(r["air_ref_bar"]),
                                 float(r["decay_limit_pct"]), float(r["clip_norm"]), str(r["status"]), int(r["created_seq"]))

    @staticmethod
    def _to_commit(r: sqlite3.Row) -> BatchCommitRecord:
        return BatchCommitRecord(str(r["commit_key"]), str(r["roll_id"]), str(r["web_lot"]), str(r["rule_version"]), int(r["active_count"]),
                                 int(r["weight_sum_q"]), int(r["decay_sum_q"]), int(r["decay_sq_sum_q"]), str(r["digest_hex"]), str(r["status"]))

    @staticmethod
    def _to_checkpoint(r: sqlite3.Row) -> CheckpointRecord:
        w = json.loads(str(r["weights_json"]))
        return CheckpointRecord(str(r["checkpoint_id"]), str(r["rule_version"]), int(r["revision"]), int(r["step_num"]),
                                (float(w[0]), float(w[1]), float(w[2])), float(r["bias"]), float(r["thermal_lr"]), str(r["digest_hex"]))

    @staticmethod
    def _to_retraction(r: sqlite3.Row) -> RetractionRecord:
        return RetractionRecord(str(r["retraction_id"]), str(r["commit_key"]), str(r["rule_version"]), str(r["reason"]),
                                int(r["delta_active"]), int(r["delta_weight_q"]), int(r["delta_decay_q"]), int(r["delta_decay_sq_q"]))
