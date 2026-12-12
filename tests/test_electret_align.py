"""Independent unit tests for electret_align (scaling, sentinel gating, zero-masking)."""

from __future__ import annotations

import math
import unittest

from pps_meltblown.electret_align import CalibrationProfile, ElectretAlignService
from pps_meltblown.roll_checkpoint.contracts import RuleVersionRecord
from pps_meltblown.web_slicer import DieShard, WebSample


def _make_rule(version: str = "electret-v1") -> RuleVersionRecord:
    return RuleVersionRecord(
        version_id=version,
        corona_ref_kv=38.0,
        gsm_ref=45.0,
        air_ref_bar=3.2,
        decay_limit_pct=18.0,
        clip_norm=2.5,
    )


def _sample(seq: int, **overrides: object) -> WebSample:
    base = {
        "roll_id": "PPS-R02",
        "web_lot": "LOT-B",
        "die_zone": "Z02-MID",
        "width_mm": 760,
        "sample_seq": seq,
        "event_epoch_s": 1_760_000_000 + seq,
        "corona_kv": 38.0,
        "basis_gsm": 45.0,
        "surface_kv": 15.2,
        "decay_pct": 10.4,
        "air_bar": 3.2,
        "is_edge_trim": False,
        "is_padded": False,
        "sensor_flag": "OK",
    }
    base.update(overrides)
    return WebSample(**base)


def _shard(records: list[WebSample], version: str = "electret-v1") -> DieShard:
    masked = sum(1 for r in records if r.is_edge_trim or r.is_padded)
    return DieShard(
        shard_id="s-01",
        die_zone="Z02-MID",
        web_lot="LOT-B",
        rule_version=version,
        records=tuple(records),
        valid_count=len(records) - masked,
        masked_count=masked,
        window_dropped_count=0,
    )


class TestElectretAlign(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ElectretAlignService()
        self.profile = self.svc.build_profile(_make_rule())

    def test_padded_and_edge_trim_contribute_strictly_zero(self) -> None:
        records = [
            _sample(0, decay_pct=11.0),
            _sample(1, decay_pct=99.9, surface_kv=999.0, basis_gsm=999.0, is_padded=True),
            _sample(2, decay_pct=88.5, surface_kv=-20.0, basis_gsm=200.0, is_edge_trim=True),
        ]
        aligned = self.svc.align_shard(_shard(records), self.profile)
        self.assertEqual(aligned.active_count, 1)
        self.assertEqual(aligned.masked_count, 2)
        self.assertEqual(aligned.sentinel_count, 0)
        for item in aligned.readings[1:]:
            self.assertFalse(item.active_mask)
            self.assertEqual(item.effective_weight, 0.0)
            self.assertEqual(item.scaled_surface, 0.0)
            self.assertEqual(item.scaled_gsm, 0.0)
            self.assertEqual(item.scaled_air, 0.0)
            self.assertEqual(item.normalized_decay, 0.0)

    def test_electrometer_sentinels_isolated_from_stats(self) -> None:
        records = [
            _sample(0, decay_pct=9.5),
            _sample(1, decay_pct=-999.0),
            _sample(2, surface_kv=float("nan")),
            _sample(3, basis_gsm=-5.0),
            _sample(4, air_bar=float("inf")),
            _sample(5, sensor_flag="ARC_FAULT"),
            _sample(6, surface_kv=42.5),
        ]
        aligned = self.svc.align_shard(_shard(records), self.profile)
        self.assertEqual(aligned.active_count, 1)
        self.assertEqual(aligned.sentinel_count, 6)
        reasons = self.svc.collect_quarantined_reasons((aligned,))
        self.assertEqual(sum(reasons.values()), 6)
        self.assertIn("sentinel_decay_pct", reasons)
        self.assertIn("sensor_flag=ARC_FAULT", reasons)

    def test_zero_variance_channel_standardization_never_produces_nan(self) -> None:
        records = [_sample(i, decay_pct=12.5, surface_kv=15.0, basis_gsm=45.0) for i in range(6)]
        aligned = self.svc.align_shard(_shard(records), self.profile)
        z_decay = self.svc.standardize_active_channel(aligned.readings, "decay")
        self.assertEqual(z_decay, (0.0,) * 6)
        self.assertTrue(all(math.isfinite(z) for z in z_decay))

    def test_version_locked_scaling_is_batch_composition_invariant(self) -> None:
        target = _sample(0, corona_kv=41.0, basis_gsm=52.0, surface_kv=16.4, air_bar=3.8, decay_pct=11.8)
        solo = self.svc.align_shard(_shard([target]), self.profile).readings[0]
        mixed = self.svc.align_shard(
            _shard([_sample(99, decay_pct=25.0, basis_gsm=80.0), target]),
            self.profile,
        ).readings[1]
        self.assertEqual(solo.effective_weight, mixed.effective_weight)
        self.assertEqual(solo.scaled_surface, mixed.scaled_surface)
        self.assertEqual(solo.scaled_gsm, mixed.scaled_gsm)
        self.assertEqual(solo.scaled_air, mixed.scaled_air)
        self.assertEqual(solo.normalized_decay, mixed.normalized_decay)

    def test_rule_version_change_alters_calibration_scaling(self) -> None:
        p1 = self.svc.build_profile(_make_rule("electret-v1"))
        p2 = CalibrationProfile(
            rule_version="electret-v2",
            corona_ref_kv=45.0,
            gsm_ref=60.0,
            air_ref_bar=4.0,
        )
        r1 = self.svc.align_shard(_shard([_sample(0)], "electret-v1"), p1).readings[0]
        r2 = self.svc.align_shard(_shard([_sample(0)], "electret-v2"), p2).readings[0]
        self.assertNotAlmostEqual(r1.effective_weight, r2.effective_weight, places=4)
        self.assertNotAlmostEqual(r1.scaled_gsm, r2.scaled_gsm, places=4)

    def test_mismatched_shard_and_profile_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.align_shard(_shard([_sample(0)], "electret-v2"), self.profile)


if __name__ == "__main__":
    unittest.main()
