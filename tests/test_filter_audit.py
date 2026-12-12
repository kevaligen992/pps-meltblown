"""Independent unit tests for filter_audit (5-mode parity, rollback replay, reconciliation, O(N))."""

from __future__ import annotations

import unittest

from pps_meltblown.charge_arbiter import ChargeArbiterService
from pps_meltblown.corona_accum import CoronaAccumService
from pps_meltblown.die_aggregator import DieAggregatorService
from pps_meltblown.electret_align import ElectretAlignService
from pps_meltblown.filter_audit import FilterAuditService
from pps_meltblown.roll_checkpoint import RollCheckpointService
from pps_meltblown.web_slicer import WebSlicerService


class TestFilterAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.ckpt = RollCheckpointService(":memory:")
        self.slicer = WebSlicerService()
        self.align = ElectretAlignService()
        self.agg = DieAggregatorService(self.align)
        self.corona = CoronaAccumService(self.ckpt)
        self.arbiter = ChargeArbiterService(self.ckpt, self.corona)
        self.audit = FilterAuditService(
            self.ckpt, self.slicer, self.align, self.agg, self.corona, self.arbiter
        )

    def tearDown(self) -> None:
        self.ckpt.close()

    def test_five_mode_parity_passes_within_1e12_tolerance(self) -> None:
        report = self.audit.run_five_mode_parity()
        self.assertTrue(report.passed)
        self.assertTrue(report.all_digests_equal)
        self.assertLessEqual(report.max_mean_drift, 1e-12)
        self.assertLessEqual(report.max_variance_drift, 1e-12)
        self.assertLessEqual(report.max_weight_drift, 1e-12)
        self.assertEqual(len(report.modes), 5)

    def test_version_swap_isolation_replay_protects_baseline(self) -> None:
        replay = self.audit.run_version_swap_isolation_replay()
        self.assertTrue(replay.passed)
        self.assertTrue(replay.stale_batch_rejected)
        self.assertTrue(replay.stale_buffer_rejected)
        self.assertTrue(replay.baseline_checkpoint_unchanged)
        self.assertTrue(replay.baseline_ledger_unchanged)
        self.assertIn(replay.faulty_version, replay.isolated_versions)

    def test_reconcile_ledger_matches_after_commits_and_retraction(self) -> None:
        rule = self.ckpt.get_active_rule_version()
        profile = self.align.build_profile(rule)

        s1 = self.audit.generate_roll_samples(count=24, roll_id="PPS-A1", seed=101)
        s2 = self.audit.generate_roll_samples(count=24, roll_id="PPS-A2", seed=202)
        sh1, _ = self.slicer.shard_by_die_zone(s1, rule.version_id)
        sh2, _ = self.slicer.shard_by_die_zone(s2, rule.version_id)
        al1, _, rep1 = self.agg.aggregate_die_shards(sh1, profile)
        al2, _, rep2 = self.agg.aggregate_die_shards(sh2, profile)

        self.arbiter.arbitrate_and_commit("AUD-1", "PPS-A1", "LOT-A", rep1, [s.readings for s in al1])
        self.arbiter.arbitrate_and_commit("AUD-2", "PPS-A2", "LOT-A", rep2, [s.readings for s in al2])
        self.arbiter.retract_late_batch("AUD-2", "offline_filter_drop")

        rec = self.audit.reconcile_ledger(rule.version_id)
        self.assertTrue(rec.reconciled)
        self.assertEqual(rec.committed_batches, 2)
        self.assertEqual(rec.retracted_batches, 1)
        self.assertEqual(rec.reconcile_delta_weight_q, 0)
        self.assertEqual(rec.reconcile_delta_decay_q, 0)
        self.assertAlmostEqual(rec.net_mean_decay, rep1.weighted_mean_decay, places=9)

    def test_linear_scaling_benchmark_bounds(self) -> None:
        bench = self.audit.run_linear_benchmark(items=400, batch_size=32)
        self.assertEqual(bench.items, 400)
        self.assertGreater(bench.items_per_sec, 1000.0)
        self.assertGreater(bench.peak_memory_kb, 0.0)
        self.assertTrue(bench.linear_ok)
        self.assertLessEqual(bench.scaling_ratio, 3.2)
        self.assertEqual(len(bench.digest_hex), 64)

    def test_synthetic_sample_generator_deterministic_and_arc_injectable(self) -> None:
        a = self.audit.generate_roll_samples(count=18, seed=55, arc_zone="Z02-MID")
        b = self.audit.generate_roll_samples(count=18, seed=55, arc_zone="Z02-MID")
        self.assertEqual(a, b)
        mid_decays = [s.decay_pct for s in a if s.die_zone == "Z02-MID"]
        self.assertTrue(all(d > 24.0 for d in mid_decays))

    def test_benchmark_invalid_parameters_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.audit.run_linear_benchmark(items=0, batch_size=16)
        with self.assertRaises(ValueError):
            self.audit.run_linear_benchmark(items=100, batch_size=0)


if __name__ == "__main__":
    unittest.main()
