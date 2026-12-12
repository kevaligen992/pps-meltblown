"""Independent unit tests for charge_arbiter (drift gating, quarantine, retraction, rollback)."""

from __future__ import annotations

import unittest

from pps_meltblown.charge_arbiter import ArbiterPolicy, ChargeArbiterService
from pps_meltblown.corona_accum import CoronaAccumService, CoronaSample
from pps_meltblown.die_aggregator import DieAggregateReport, VAL_SCALE, WT_SCALE
from pps_meltblown.roll_checkpoint import RollCheckpointService, VersionMismatchError


def _make_report(
    rule_version: str,
    mean_decay: float,
    active_count: int = 10,
    std_decay: float = 0.8,
    per_zone: dict[str, float] | None = None,
    digest: str = "dig-01",
) -> DieAggregateReport:
    w_q = active_count * WT_SCALE
    d_q = int(round(mean_decay * VAL_SCALE)) * w_q
    var = std_decay * std_decay
    d_sq_q = int(round((mean_decay * mean_decay + var) * VAL_SCALE * VAL_SCALE)) * w_q
    zones = per_zone or {"Z01-LEFT": mean_decay, "Z02-MID": mean_decay, "Z03-RIGHT": mean_decay}
    return DieAggregateReport(
        rule_version=rule_version,
        active_count=active_count,
        masked_count=0,
        sentinel_count=0,
        weight_sum_q=w_q,
        decay_sum_q=d_q,
        decay_sq_sum_q=d_sq_q,
        weighted_mean_decay=mean_decay,
        decay_variance=var,
        decay_std=std_decay,
        mean_surface_kv=14.5,
        mean_basis_gsm=45.0,
        min_decay_pct=mean_decay - 1.0,
        max_decay_pct=mean_decay + 1.0,
        digest_hex=digest,
        per_zone_means=zones,
    )


class TestChargeArbiter(unittest.TestCase):
    def setUp(self) -> None:
        self.ckpt = RollCheckpointService(":memory:")
        self.corona = CoronaAccumService(self.ckpt)
        self.svc = ChargeArbiterService(
            self.ckpt,
            self.corona,
            ArbiterPolicy(max_batch_drift_pct=3.0, max_std_pct=5.0, severe_excess_pct=6.0),
        )

    def tearDown(self) -> None:
        self.ckpt.close()

    def test_clean_batch_accepted_and_advances_checkpoint(self) -> None:
        report = _make_report("electret-v1", mean_decay=9.5, digest="clean-1")
        feats = [CoronaSample("electret-v1", True, 1.0, 0.7, 0.0, 0.0, 0.095) for _ in range(4)]
        verdict = self.svc.arbitrate_and_commit(
            commit_key="B-001",
            roll_id="PPS-R10",
            web_lot="LOT-10",
            report=report,
            feature_batches=[feats],
        )
        self.assertEqual(verdict.status, "ACCEPTED")
        self.assertTrue(verdict.created_commit)
        self.assertEqual(len(verdict.quarantined_zones), 0)
        self.assertIsNotNone(verdict.step_result)
        self.assertEqual(verdict.step_result.checkpoint.revision, 2)

    def test_arc_breakdown_zone_quarantined_with_zero_weight(self) -> None:
        report = _make_report(
            "electret-v1",
            mean_decay=15.0,
            per_zone={"Z01-LEFT": 9.4, "Z02-MID": 9.6, "Z03-RIGHT": 27.5},
            digest="arc-1",
        )
        verdict = self.svc.arbitrate_and_commit(
            commit_key="B-ARC-01",
            roll_id="PPS-R11",
            web_lot="LOT-11",
            report=report,
        )
        self.assertEqual(verdict.status, "QUARANTINED_ISOLATED")
        self.assertEqual(len(verdict.quarantined_zones), 1)
        q = verdict.quarantined_zones[0]
        self.assertEqual(q.die_zone, "Z03-RIGHT")
        self.assertEqual(q.weight_factor, 0.0)
        self.assertEqual(q.reason, "arc_breakdown_severe")

    def test_batch_to_batch_drift_triggers_alert_without_quarantine(self) -> None:
        r1 = _make_report("electret-v1", mean_decay=9.0, digest="d-1")
        r2 = _make_report("electret-v1", mean_decay=13.5, digest="d-2")
        self.svc.arbitrate_and_commit("B-D1", "PPS-R12", "LOT-12", r1)
        verdict2 = self.svc.arbitrate_and_commit("B-D2", "PPS-R12", "LOT-12", r2)
        self.assertEqual(verdict2.status, "DRIFT_ALERT")
        self.assertGreater(verdict2.batch_drift_pct, 3.0)

    def test_late_lab_retraction_exact_delta_and_idempotency(self) -> None:
        r1 = _make_report("electret-v1", mean_decay=10.0, active_count=10, digest="ret-1")
        r2 = _make_report("electret-v1", mean_decay=14.0, active_count=10, digest="ret-2")
        self.svc.arbitrate_and_commit("B-RET-1", "PPS-R13", "LOT-13", r1)
        self.svc.arbitrate_and_commit("B-RET-2", "PPS-R13", "LOT-13", r2)

        before = self.svc.current_net_moments()
        self.assertAlmostEqual(before.net_mean_decay, 12.0, places=6)

        first = self.svc.retract_late_batch("B-RET-2", "offline_lab_efficiency_fail")
        self.assertTrue(first.applied)
        self.assertEqual(first.net_active_count, 10)
        self.assertAlmostEqual(first.net_mean_decay, 10.0, places=6)

        # Second retraction of same commit_key must be an idempotent no-op
        second = self.svc.retract_late_batch("B-RET-2", "offline_lab_efficiency_fail")
        self.assertFalse(second.applied)
        self.assertEqual(second.net_active_count, 10)
        self.assertAlmostEqual(second.net_mean_decay, 10.0, places=6)

    def test_version_rollback_isolates_stale_batches(self) -> None:
        r_v1 = _make_report("electret-v1", mean_decay=9.2, digest="v1-clean")
        self.svc.arbitrate_and_commit("B-V1", "PPS-R14", "LOT-14", r_v1)

        self.ckpt.register_rule_version("electret-v2", 42.0, 50.0, 3.5, activate=True)
        r_v2 = _make_report("electret-v2", mean_decay=15.0, digest="v2-dirty")
        self.svc.arbitrate_and_commit("B-V2", "PPS-R14", "LOT-14", r_v2)

        rb = self.svc.rollback_version_and_isolate("electret-v1", "v2_calibration_regression")
        self.assertEqual(rb.target_version, "electret-v1")
        self.assertEqual(rb.isolated_versions, ("electret-v2",))

        with self.assertRaises(VersionMismatchError):
            self.svc.arbitrate_and_commit("B-V2-LATE", "PPS-R14", "LOT-14", r_v2)

        net_v1 = self.svc.current_net_moments("electret-v1")
        self.assertEqual(net_v1.net_active_count, 10)
        self.assertAlmostEqual(net_v1.net_mean_decay, 9.2, places=6)

    def test_retracting_unknown_commit_key_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            self.svc.retract_late_batch("NON-EXISTENT-COMMIT", "lab_check")


if __name__ == "__main__":
    unittest.main()
