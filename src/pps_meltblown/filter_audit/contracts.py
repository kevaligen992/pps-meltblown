"""Public contracts for electret reconciliation, 5-mode parity replay, and scaling benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class ModeSnapshot:
    mode_name: str
    active_count: int
    weighted_mean_decay: float
    decay_variance: float
    digest_hex: str
    step_weights: tuple[float, float, float]
    step_bias: float

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["step_weights"] = list(self.step_weights)
        return data


@dataclass(frozen=True)
class FiveModeParityReport:
    rule_version: str
    sample_count: int
    max_mean_drift: float
    max_variance_drift: float
    max_weight_drift: float
    all_digests_equal: bool
    passed: bool
    modes: tuple[ModeSnapshot, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["modes"] = [m.to_dict() for m in self.modes]
        return data


@dataclass(frozen=True)
class VersionIsolationReplayReport:
    baseline_version: str
    faulty_version: str
    isolated_versions: tuple[str, ...]
    stale_batch_rejected: bool
    stale_buffer_rejected: bool
    baseline_checkpoint_unchanged: bool
    baseline_ledger_unchanged: bool
    passed: bool

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["isolated_versions"] = list(self.isolated_versions)
        return data


@dataclass(frozen=True)
class ReconciliationReport:
    rule_version: str
    committed_batches: int
    retracted_batches: int
    quarantined_shards: int
    net_active_count: int
    net_mean_decay: float
    net_variance_decay: float
    recomputed_mean_decay: float
    reconcile_delta_weight_q: int
    reconcile_delta_decay_q: int
    checkpoint_revision: int
    checkpoint_step: int
    reconcile_digest: str
    reconciled: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkResult:
    items: int
    batch_size: int
    elapsed_ms: float
    items_per_sec: float
    p95_latency_ms: float
    peak_memory_kb: float
    double_items_elapsed_ms: float
    scaling_ratio: float
    linear_ok: bool
    digest_hex: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
