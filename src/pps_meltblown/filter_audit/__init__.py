"""Public facade for PPS electret reconciliation audit, 5-mode parity, and O(N) benchmarking."""

from .contracts import (
    BenchmarkResult,
    FiveModeParityReport,
    ModeSnapshot,
    ReconciliationReport,
    VersionIsolationReplayReport,
)
from .service import FilterAuditService

__all__ = [
    "BenchmarkResult",
    "FilterAuditService",
    "FiveModeParityReport",
    "ModeSnapshot",
    "ReconciliationReport",
    "VersionIsolationReplayReport",
]
