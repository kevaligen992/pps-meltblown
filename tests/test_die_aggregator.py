"""Independent unit tests for die_aggregator (5-mode invariance and exact variance)."""

from __future__ import annotations

import random
import unittest

from pps_meltblown.die_aggregator import DieAggregatorService
from pps_meltblown.electret_align import ElectretAlignService
from pps_meltblown.roll_checkpoint.contracts import RuleVersionRecord
from pps_meltblown.web_slicer import WebSample, WebSlicerService


def _rule() -> RuleVersionRecord:
    return RuleVersionRecord(
        version_id="electret-v1",
        corona_ref_kv=38.0,
        gsm_ref=45.0,
        air_ref_bar=3.2,
        decay_limit_pct=18.0,
        clip_norm=2.5,
    )


def _samples(n: int = 36) -> list[WebSample]:
    rng = random.Random(2026)
    zones = ("Z01-LEFT", "Z02-MID", "Z03-RIGHT")
    out: list[WebSample] = []
    for i in range(n):
        zone = zones[i % 3]
        out.append(
            WebSample(
                roll_id="PPS-AGG-01",
                web_lot="LOT-AGG",
                die_zone=zone,
                width_mm=200 + (i % 3) * 450 + (i % 4) * 10,
                sample_seq=i,
                event_epoch_s=1_760_000_000 + i,
                corona_kv=round(37.0 + rng.uniform(-1.5, 1.5), 4),
                basis_gsm=round(44.0 + rng.uniform(-3.0, 4.0), 4),
                surface_kv=round(14.5 + rng.uniform(-1.2, 1.2), 4),
                decay_pct=round(9.5 + rng.uniform(-1.4, 1.8), 4),
                air_bar=round(3.1 + rng.uniform(-0.2, 0.3), 4),
                is_edge_trim=(i % 13 == 0),
                is_padded=False,
                sensor_flag="SATURATED" if i == 19 else "OK",
            )
        )
    return out


class TestDieAggregator(unittest.TestCase):
    def setUp(self) -> None:
        self.slicer = WebSlicerService()
        self.align = ElectretAlignService()
        self.agg = DieAggregatorService(self.align)
        self.profile = self.align.build_profile(_rule())

    def test_five_mode_order_and_partition_invariance(self) -> None:
        raw = _samples(36)
        single_shards, _ = self.slicer.slice_microbatches(raw, "electret-v1", batch_size=1)
        mb_shards, _ = self.slicer.slice_microbatches(raw, "electret-v1", batch_size=(1, 4, 7, 5))
        full_shard, _ = self.slicer.slice_full_batch(raw, "electret-v1")
        shuffled = list(raw)
        random.Random(777).shuffle(shuffled)
        shuf_shards, _ = self.slicer.slice_microbatches(shuffled, "electret-v1", batch_size=6)
        zoned_shards, _ = self.slicer.shard_by_die_zone(shuffled, "electret-v1", pad_multiple=8)

        _, _, r_single = self.agg.aggregate_die_shards(single_shards, self.profile)
        _, _, r_mb = self.agg.aggregate_die_shards(mb_shards, self.profile)
        _, _, r_full = self.agg.aggregate_die_shards((full_shard,), self.profile)
        _, _, r_shuf = self.agg.aggregate_die_shards(shuf_shards, self.profile)
        _, _, r_zoned = self.agg.aggregate_die_shards(zoned_shards, self.profile)

        for other in (r_single, r_mb, r_shuf, r_zoned):
            self.assertEqual(other.active_count, r_full.active_count)
            self.assertEqual(other.digest_hex, r_full.digest_hex)
            self.assertLessEqual(abs(other.weighted_mean_decay - r_full.weighted_mean_decay), 1e-12)
            self.assertLessEqual(abs(other.decay_variance - r_full.decay_variance), 1e-12)
            self.assertEqual(other.per_zone_means, r_full.per_zone_means)

    def test_large_offset_small_variance_no_cancellation(self) -> None:
        # Mean = 1e8 + 2e-4, exact population variance of {0, 1e-4, 2e-4, 3e-4, 4e-4} = 2e-8
        series = [1e8 + k * 1e-4 for k in range(5)]
        moments = self.agg.exact_scalar_moments(series)
        self.assertEqual(moments.count, 5)
        self.assertAlmostEqual(moments.mean, 1e8 + 2e-4, places=9)
        self.assertAlmostEqual(moments.variance, 2e-8, places=15)

    def test_associative_merge_commutativity_across_shards(self) -> None:
        raw = _samples(24)
        shards, _ = self.slicer.shard_by_die_zone(raw, "electret-v1")
        aligned = self.align.align_shards(shards, self.profile)
        states = [self.agg.fold_aligned_shard(s) for s in aligned]
        fwd = self.agg.finalize(self.agg.merge_states(states, "electret-v1"))
        rev = self.agg.finalize(self.agg.merge_states(list(reversed(states)), "electret-v1"))
        self.assertEqual(fwd.digest_hex, rev.digest_hex)
        self.assertEqual(fwd.weighted_mean_decay, rev.weighted_mean_decay)
        self.assertEqual(fwd.decay_variance, rev.decay_variance)

    def test_all_masked_or_sentinel_shard_returns_clean_zero_report(self) -> None:
        bad = [
            WebSample("R1", "L1", "Z01", 10, 0, 1000, 38.0, 45.0, 14.0, 10.0, 3.0, is_edge_trim=True),
            WebSample("R1", "L1", "Z01", 500, 1, 1001, 38.0, 45.0, 14.0, -999.0, 3.0),
        ]
        shard, _ = self.slicer.slice_full_batch(bad, "electret-v1")
        _, _, report = self.agg.aggregate_die_shards((shard,), self.profile)
        self.assertEqual(report.active_count, 0)
        self.assertEqual(report.masked_count, 1)
        self.assertEqual(report.sentinel_count, 1)
        self.assertEqual(report.weighted_mean_decay, 0.0)
        self.assertEqual(report.decay_variance, 0.0)

    def test_per_zone_means_match_independent_zone_folds(self) -> None:
        raw = _samples(30)
        shards, _ = self.slicer.shard_by_die_zone(raw, "electret-v1")
        _, _, combined = self.agg.aggregate_die_shards(shards, self.profile)
        for shard in shards:
            _, _, single_zone = self.agg.aggregate_die_shards((shard,), self.profile)
            self.assertAlmostEqual(
                combined.per_zone_means[shard.die_zone],
                single_zone.weighted_mean_decay,
                places=12,
            )

    def test_cross_version_merge_raises_value_error(self) -> None:
        s1 = self.agg.empty_state("electret-v1")
        s2 = self.agg.empty_state("electret-v2")
        with self.assertRaises(ValueError):
            self.agg.merge_states((s1, s2), "electret-v1")


if __name__ == "__main__":
    unittest.main()
