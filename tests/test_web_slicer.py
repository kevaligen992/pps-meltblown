"""Independent unit tests for web_slicer (die sharding, edge masking, winding windows)."""

from __future__ import annotations

import unittest

from pps_meltblown.web_slicer import (
    WebSample,
    WebSlicerService,
    WindingWindow,
    canonical_sample_key,
)


def _sample(
    seq: int,
    zone: str = "Z01-LEFT",
    width_mm: int = 420,
    epoch_s: int = 1_760_000_000,
    is_edge_trim: bool = False,
    is_padded: bool = False,
) -> WebSample:
    return WebSample(
        roll_id="PPS-R01",
        web_lot="LOT-A",
        die_zone=zone,
        width_mm=width_mm,
        sample_seq=seq,
        event_epoch_s=epoch_s,
        corona_kv=38.0,
        basis_gsm=45.0,
        surface_kv=14.5,
        decay_pct=9.2,
        air_bar=3.2,
        is_edge_trim=is_edge_trim,
        is_padded=is_padded,
    )


class TestWebSlicer(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = WebSlicerService(web_width_mm=1600, trim_margin_mm=40)

    def test_half_open_winding_window_boundary_precision(self) -> None:
        samples = [
            _sample(0, epoch_s=999),
            _sample(1, epoch_s=1000),
            _sample(2, epoch_s=1050),
            _sample(3, epoch_s=1100),
            _sample(4, epoch_s=1150),
            _sample(5, epoch_s=1200),
        ]
        win1 = WindingWindow(start_epoch_s=1000, end_epoch_s=1100, rule_version="electret-v1")
        shard1, summary1 = self.svc.slice_full_batch(samples, "electret-v1", window=win1)
        self.assertEqual([r.sample_seq for r in shard1.records], [1, 2])
        self.assertEqual(summary1.window_dropped_count, 4)

        partitioned = self.svc.split_adjacent_windows(samples, [1000, 1100, 1200], "electret-v1")
        all_assigned = [s.sample_seq for group in partitioned.values() for s in group]
        self.assertEqual(sorted(all_assigned), [1, 2, 3, 4])
        self.assertEqual(len(all_assigned), len(set(all_assigned)))

    def test_edge_trim_margin_automatically_masked(self) -> None:
        samples = [
            _sample(0, width_mm=15),
            _sample(1, width_mm=40),
            _sample(2, width_mm=800),
            _sample(3, width_mm=1560),
            _sample(4, width_mm=1585),
        ]
        shard, summary = self.svc.slice_full_batch(samples, "electret-v1")
        self.assertEqual(shard.valid_count, 3)
        self.assertEqual(shard.masked_count, 2)
        self.assertEqual(summary.masked_count, 2)
        masked_seqs = {r.sample_seq for r in shard.records if r.is_edge_trim}
        self.assertEqual(masked_seqs, {0, 4})

    def test_unequal_microbatches_preserve_all_records_and_tail(self) -> None:
        samples = [_sample(i, epoch_s=1000 + i) for i in range(13)]
        shards, summary = self.svc.slice_microbatches(
            samples, "electret-v1", batch_size=(2, 5, 3)
        )
        self.assertEqual([len(s.records) for s in shards], [2, 5, 3, 2, 1])
        self.assertEqual(summary.retained_count, 13)
        flat = [r.sample_seq for s in shards for r in s.records]
        self.assertEqual(flat, list(range(13)))

    def test_die_zone_sharding_with_fixed_width_padding(self) -> None:
        samples = [
            _sample(0, zone="Z01-LEFT"),
            _sample(1, zone="Z01-LEFT"),
            _sample(2, zone="Z01-LEFT"),
            _sample(3, zone="Z02-MID"),
            _sample(4, zone="Z02-MID"),
        ]
        shards, summary = self.svc.shard_by_die_zone(samples, "electret-v1", pad_multiple=4)
        self.assertEqual(len(shards), 2)
        self.assertEqual(summary.zones, ("Z01-LEFT", "Z02-MID"))
        for shard in shards:
            self.assertEqual(len(shard.records) % 4, 0)
        self.assertEqual(shards[0].valid_count, 3)
        self.assertEqual(shards[0].masked_count, 1)
        self.assertEqual(shards[1].valid_count, 2)
        self.assertEqual(shards[1].masked_count, 2)

    def test_canonical_sort_order_is_deterministic_regardless_of_arrival(self) -> None:
        raw = [
            _sample(9, zone="Z03-RIGHT", width_mm=1200),
            _sample(1, zone="Z01-LEFT", width_mm=300),
            _sample(4, zone="Z01-LEFT", width_mm=200),
            _sample(2, zone="Z02-MID", width_mm=750),
        ]
        shard_a, _ = self.svc.slice_full_batch(raw, "electret-v1")
        shard_b, _ = self.svc.slice_full_batch(list(reversed(raw)), "electret-v1")
        keys_a = [canonical_sample_key(r) for r in shard_a.records]
        keys_b = [canonical_sample_key(r) for r in shard_b.records]
        self.assertEqual(keys_a, keys_b)
        self.assertEqual(keys_a, sorted(keys_a))

    def test_invalid_window_and_invalid_chunk_sizes_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            WindingWindow(start_epoch_s=2000, end_epoch_s=2000, rule_version="electret-v1")
        with self.assertRaises(ValueError):
            self.svc.slice_microbatches([_sample(0)], "electret-v1", batch_size=(4, 0))
        with self.assertRaises(ValueError):
            WebSlicerService(web_width_mm=60, trim_margin_mm=40)


if __name__ == "__main__":
    unittest.main()
