"""Reconciliation audit, 5-mode numerical parity verifier, and O(N) benchmark service."""

from __future__ import annotations

import hashlib
import random
import time
import tracemalloc
from decimal import Decimal, getcontext
from typing import Sequence

from pps_meltblown.charge_arbiter.service import ChargeArbiterService
from pps_meltblown.corona_accum.service import CoronaAccumService
from pps_meltblown.die_aggregator.contracts import VAL_SCALE
from pps_meltblown.die_aggregator.service import DieAggregatorService
from pps_meltblown.electret_align.contracts import AlignedShard
from pps_meltblown.electret_align.service import ElectretAlignService
from pps_meltblown.roll_checkpoint.contracts import VersionMismatchError
from pps_meltblown.roll_checkpoint.service import RollCheckpointService
from pps_meltblown.web_slicer.contracts import WebSample, WindingWindow
from pps_meltblown.web_slicer.service import WebSlicerService

from .contracts import (
    BenchmarkResult,
    FiveModeParityReport,
    ModeSnapshot,
    ReconciliationReport,
    VersionIsolationReplayReport,
)


class FilterAuditService:
    """Orchestrates end-to-end reconciliation, 5-mode equivalence replay, and O(N) benchmarks."""

    def __init__(
        self,
        checkpoint_service: RollCheckpointService | None = None,
        slicer_service: WebSlicerService | None = None,
        align_service: ElectretAlignService | None = None,
        aggregator_service: DieAggregatorService | None = None,
        corona_service: CoronaAccumService | None = None,
        arbiter_service: ChargeArbiterService | None = None,
    ) -> None:
        self._checkpoint = checkpoint_service or RollCheckpointService(":memory:")
        self._slicer = slicer_service or WebSlicerService()
        self._align = align_service or ElectretAlignService()
        self._aggregator = aggregator_service or DieAggregatorService(self._align)
        self._corona = corona_service or CoronaAccumService(self._checkpoint)
        self._arbiter = arbiter_service or ChargeArbiterService(self._checkpoint, self._corona)

    @staticmethod
    def generate_roll_samples(
        count: int,
        roll_id: str = "PPS-R2604-001",
        web_lot: str = "LOT-PPS-88A",
        base_epoch_s: int = 1_760_000_000,
        seed: int = 1713,
        include_sentinels: bool = False,
        include_edge_trim: bool = False,
        arc_zone: str | None = None,
    ) -> tuple[WebSample, ...]:
        """Generate deterministic, physically realistic PPS meltblown electret samples."""
        rng = random.Random(seed)
        zones, widths = ("Z01-LEFT", "Z02-MID", "Z03-RIGHT"), (280, 780, 1280)
        items: list[WebSample] = []
        for idx in range(count):
            z_idx = idx % 3
            zone = zones[z_idx]
            width = widths[z_idx] + (idx % 5) * 12
            is_trim = include_edge_trim and (idx % 11 == 0)
            if is_trim:
                width = 18 if z_idx == 0 else 1582
            corona_kv = 36.5 + rng.uniform(-2.0, 2.5)
            basis_gsm = 42.0 + rng.uniform(-4.5, 5.5)
            surface_kv = 14.2 + rng.uniform(-1.8, 2.1)
            air_bar = 3.1 + rng.uniform(-0.35, 0.45)
            decay_pct = 9.4 + 0.12 * (basis_gsm - 45.0) - 0.18 * (surface_kv - 14.0) + rng.uniform(-0.6, 0.6)
            if arc_zone is not None and zone == arc_zone:
                decay_pct = 26.8 + rng.uniform(-0.5, 0.8)
            sensor_flag = "OK"
            if include_sentinels and not is_trim and idx % 17 == 5:
                decay_pct, sensor_flag = -999.0, "SATURATED"
            items.append(WebSample(
                roll_id, web_lot, zone, width, idx, base_epoch_s + idx * 2,
                round(corona_kv, 4), round(basis_gsm, 4), round(surface_kv, 4),
                round(decay_pct, 4), round(air_bar, 4), is_trim, False, sensor_flag,
            ))
        return tuple(items)

    def _evaluate_mode(self, mode_name: str, aligned_shards: Sequence[AlignedShard], rule_version: str) -> ModeSnapshot:
        _, report = self._aggregator.aggregate_aligned_shards(aligned_shards, rule_version)
        buf = self._corona.start_buffer(rule_version)
        for shard in aligned_shards:
            buf = self._corona.accumulate_microbatch(buf, shard.readings)
        ckpt = self._checkpoint.get_checkpoint(rule_version)
        rule = self._checkpoint.get_rule_version(rule_version)
        weights, bias, _, _, _ = self._corona.preview_macro_step(buf, step_num=ckpt.step_num, clip_norm=rule.clip_norm)
        return ModeSnapshot(mode_name, report.active_count, report.weighted_mean_decay,
                            report.decay_variance, report.digest_hex, weights, bias)

    def run_five_mode_parity(self, samples: Sequence[WebSample] | None = None, tolerance: float = 1e-12) -> FiveModeParityReport:
        """Verify equivalence across single, microbatch, full-batch, shuffled, and padded/sharded runs."""
        rule = self._checkpoint.get_active_rule_version()
        profile = self._align.build_profile(rule)
        base = list(samples if samples is not None else self.generate_roll_samples(48, include_sentinels=True, include_edge_trim=True))
        window = WindingWindow(min(s.event_epoch_s for s in base), max(s.event_epoch_s for s in base) + 1, rule.version_id)
        shuffled = list(base)
        random.Random(9001).shuffle(shuffled)

        single_shards, _ = self._slicer.slice_microbatches(base, rule.version_id, batch_size=1, window=window)
        mb_shards, _ = self._slicer.slice_microbatches(base, rule.version_id, batch_size=(1, 3, 5, 11), window=window)
        full_shard, _ = self._slicer.slice_full_batch(base, rule.version_id, window=window)
        shuf_shards, _ = self._slicer.slice_microbatches(shuffled, rule.version_id, batch_size=(4, 7, 2), window=window)
        zoned_shards, _ = self._slicer.shard_by_die_zone(shuffled, rule.version_id, window=window, pad_multiple=8)

        modes = (
            self._evaluate_mode("single_item", self._align.align_shards(single_shards, profile), rule.version_id),
            self._evaluate_mode("unequal_microbatch", self._align.align_shards(mb_shards, profile), rule.version_id),
            self._evaluate_mode("full_batch", (self._align.align_shard(full_shard, profile),), rule.version_id),
            self._evaluate_mode("shuffled_order", self._align.align_shards(shuf_shards, profile), rule.version_id),
            self._evaluate_mode("padded_multi_shard", self._align.align_shards(zoned_shards, profile), rule.version_id),
        )
        ref = modes[2]
        max_mean = max(abs(m.weighted_mean_decay - ref.weighted_mean_decay) for m in modes)
        max_var = max(abs(m.decay_variance - ref.decay_variance) for m in modes)
        max_wt = max(max(abs(m.step_bias - ref.step_bias), *(abs(a - b) for a, b in zip(m.step_weights, ref.step_weights))) for m in modes)
        digests_eq = len({m.digest_hex for m in modes}) == 1
        passed = max_mean <= tolerance and max_var <= tolerance and max_wt <= tolerance and digests_eq
        return FiveModeParityReport(rule.version_id, len(base), max_mean, max_var, max_wt, digests_eq, passed, modes)

    def run_version_swap_isolation_replay(self) -> VersionIsolationReplayReport:
        """Replay version upgrade, dirty arc-defect batch, rollback, and stale-version rejection."""
        local_ckpt = RollCheckpointService(":memory:")
        local_corona = CoronaAccumService(local_ckpt)
        local_arbiter = ChargeArbiterService(local_ckpt, local_corona)
        try:
            v1 = local_ckpt.get_active_rule_version()
            v1_shards, _ = self._slicer.shard_by_die_zone(self.generate_roll_samples(24, "PPS-ISO-V1", seed=41), v1.version_id)
            v1_aligned, _, v1_rep = self._aggregator.aggregate_die_shards(v1_shards, self._align.build_profile(v1))
            local_arbiter.arbitrate_and_commit("ISO-V1-001", "PPS-ISO-V1", "LOT-ISO-1", v1_rep, [s.readings for s in v1_aligned])
            ckpt_before, net_before = local_ckpt.get_checkpoint(v1.version_id), local_arbiter.current_net_moments(v1.version_id)

            v2 = local_ckpt.register_rule_version("electret-v2-trial", 42.0, 48.0, 3.6, 16.0, 2.0, activate=True)
            v2_shards, _ = self._slicer.shard_by_die_zone(
                self.generate_roll_samples(24, "PPS-ISO-V2-DIRTY", seed=99, arc_zone="Z03-RIGHT"), v2.version_id
            )
            v2_aligned, _, v2_rep = self._aggregator.aggregate_die_shards(v2_shards, self._align.build_profile(v2))
            stale_buf = local_corona.accumulate_microbatch(local_corona.start_buffer(v2.version_id), v2_aligned[0].readings)
            local_arbiter.arbitrate_and_commit("ISO-V2-DIRTY-001", "PPS-ISO-V2-DIRTY", "LOT-ISO-2", v2_rep, [s.readings for s in v2_aligned])

            rb = local_arbiter.rollback_version_and_isolate(v1.version_id, "v2_arc_defect_drift")
            stale_batch_rejected = False
            try:
                local_arbiter.arbitrate_and_commit("ISO-V2-STALE-002", "PPS-ISO-V2-STALE", "LOT-ISO-2", v2_rep)
            except VersionMismatchError:
                stale_batch_rejected = True
            stale_buffer_rejected = False
            try:
                local_corona.commit_macro_step(stale_buf)
            except VersionMismatchError:
                stale_buffer_rejected = True

            ckpt_after, net_after = local_ckpt.get_checkpoint(v1.version_id), local_arbiter.current_net_moments(v1.version_id)
            ckpt_same = ckpt_before == ckpt_after
            ledger_same = (
                net_before.net_weight_sum_q == net_after.net_weight_sum_q
                and net_before.net_decay_sum_q == net_after.net_decay_sum_q
                and net_before.net_active_count == net_after.net_active_count
            )
            passed = stale_batch_rejected and stale_buffer_rejected and ckpt_same and ledger_same and (v2.version_id in rb.isolated_versions)
            return VersionIsolationReplayReport(
                v1.version_id, v2.version_id, rb.isolated_versions,
                stale_batch_rejected, stale_buffer_rejected, ckpt_same, ledger_same, passed,
            )
        finally:
            local_ckpt.close()

    def reconcile_ledger(self, rule_version: str | None = None) -> ReconciliationReport:
        """Reconcile persisted commits minus retractions against direct active-row recomputation."""
        ver = rule_version or self._checkpoint.get_active_rule_version().version_id
        net = self._arbiter.current_net_moments(ver)
        live = [c for c in self._checkpoint.list_batch_commits(ver) if c.status == "COMMITTED"]
        quarantines = self._checkpoint.list_quarantines(ver)
        ckpt = self._checkpoint.get_checkpoint(ver)
        recomp_w, recomp_d = sum(c.weight_sum_q for c in live), sum(c.decay_sum_q for c in live)
        recomp_mean = 0.0
        if recomp_w > 0:
            prev = getcontext().prec
            try:
                getcontext().prec = 56
                recomp_mean = float(Decimal(recomp_d) / (Decimal(recomp_w) * Decimal(VAL_SCALE)))
            finally:
                getcontext().prec = prev
        delta_w, delta_d = net.net_weight_sum_q - recomp_w, net.net_decay_sum_q - recomp_d
        digest = hashlib.sha256(
            f"{ver}|{net.net_active_count}|{net.net_weight_sum_q}|{net.net_decay_sum_q}|{ckpt.revision}|{len(quarantines)}".encode()
        ).hexdigest()
        return ReconciliationReport(
            ver, net.committed_count, net.retracted_count, len(quarantines), net.net_active_count,
            net.net_mean_decay, net.net_variance_decay, recomp_mean, delta_w, delta_d,
            ckpt.revision, ckpt.step_num, digest, (delta_w == 0 and delta_d == 0),
        )

    def _run_timed_pass(self, count: int, batch_size: int) -> tuple[float, float, float, str]:
        rule = self._checkpoint.get_active_rule_version()
        profile = self._align.build_profile(rule)
        shards, _ = self._slicer.slice_microbatches(self.generate_roll_samples(count, seed=1713 + count), rule.version_id, batch_size)
        latencies_ms: list[float] = []
        tracemalloc.start()
        t0 = time.perf_counter()
        acc = self._aggregator.empty_state(rule.version_id)
        for shard in shards:
            b0 = time.perf_counter()
            acc = self._aggregator.merge_states((acc, self._aggregator.fold_aligned_shard(self._align.align_shard(shard, profile))), rule.version_id)
            latencies_ms.append((time.perf_counter() - b0) * 1000.0)
        report = self._aggregator.finalize(acc)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        latencies_ms.sort()
        p95 = latencies_ms[min(len(latencies_ms) - 1, int(0.95 * len(latencies_ms)))] if latencies_ms else 0.0
        return elapsed_ms, p95, peak_bytes / 1024.0, report.digest_hex

    def run_linear_benchmark(self, items: int = 1000, batch_size: int = 32) -> BenchmarkResult:
        """Benchmark throughput, P95 latency, peak KB, and 2x linear scaling."""
        if items <= 0 or batch_size <= 0:
            raise ValueError("items and batch_size must be positive integers")
        t1_ms, p95_ms, peak_kb, digest = self._run_timed_pass(items, batch_size)
        t2_ms, _, _, _ = self._run_timed_pass(items * 2, batch_size)
        ratio = t2_ms / max(t1_ms, 1e-6)
        throughput = items / max(t1_ms / 1000.0, 1e-6)
        return BenchmarkResult(
            items, batch_size, round(t1_ms, 3), round(throughput, 2), round(p95_ms, 4),
            round(peak_kb, 2), round(t2_ms, 3), round(ratio, 3), (ratio <= 3.2), digest,
        )
