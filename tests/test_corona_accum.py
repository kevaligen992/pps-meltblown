"""Independent unit tests for corona_accum (microbatch gradient equivalence and clipping)."""

from __future__ import annotations

import unittest

from pps_meltblown.corona_accum import (
    CoronaAccumService,
    CoronaSample,
    ThermalScheduleConfig,
)
from pps_meltblown.roll_checkpoint import (
    OptimisticLockError,
    RollCheckpointService,
    VersionMismatchError,
)


def _features(version: str = "electret-v1") -> list[CoronaSample]:
    return [
        CoronaSample(version, True, 1.0 + 0.1 * (i % 4), 0.7 + 0.05 * i, -0.2 + 0.04 * i, 0.1 * (i % 3), 0.09 + 0.01 * (i % 5))
        for i in range(15)
    ]


class TestCoronaAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.ckpt = RollCheckpointService(":memory:")
        self.svc = CoronaAccumService(
            self.ckpt,
            ThermalScheduleConfig(base_lr=0.05, thermal_decay_rate=0.1, min_lr=0.005, clip_norm=2.5),
        )

    def tearDown(self) -> None:
        self.ckpt.close()

    def test_unequal_microbatch_matches_full_batch_gradient_and_step(self) -> None:
        items = _features()
        # Full batch preview
        full_buf = self.svc.accumulate_microbatch(self.svc.start_buffer(), items)
        w_full, b_full, loss_full, norm_full, clip_full = self.svc.preview_macro_step(full_buf, step_num=0)

        # Unequal microbatch splits [1, 2, 5, 7]
        mb_buf = self.svc.start_buffer()
        cursor = 0
        for size in (1, 2, 5, 7):
            mb_buf = self.svc.accumulate_microbatch(mb_buf, items[cursor : cursor + size])
            cursor += size
        w_mb, b_mb, loss_mb, norm_mb, clip_mb = self.svc.preview_macro_step(mb_buf, step_num=0)

        self.assertEqual(mb_buf.microbatch_count, 4)
        self.assertEqual(w_full, w_mb)
        self.assertEqual(b_full, b_mb)
        self.assertAlmostEqual(loss_full, loss_mb, places=12)
        self.assertAlmostEqual(norm_full, norm_mb, places=12)
        self.assertEqual(clip_full, clip_mb)

    def test_masked_padding_samples_do_not_dilute_gradient_denominator(self) -> None:
        clean = _features()[:6]
        padded = list(clean) + [
            CoronaSample("electret-v1", False, 0.0, 99.0, 99.0, 99.0, 99.0),
            CoronaSample("electret-v1", False, 5.0, -50.0, -50.0, -50.0, 50.0),
        ]
        buf_clean = self.svc.accumulate_microbatch(self.svc.start_buffer(), clean)
        buf_pad = self.svc.accumulate_microbatch(self.svc.start_buffer(), padded)
        self.assertEqual(buf_clean.active_count, buf_pad.active_count)
        self.assertEqual(buf_pad.masked_count, 2)
        self.assertEqual(
            self.svc.preview_macro_step(buf_clean, step_num=0),
            self.svc.preview_macro_step(buf_pad, step_num=0),
        )

    def test_global_l2_gradient_clipping_caps_step_norm(self) -> None:
        extreme = [
            CoronaSample("electret-v1", True, 2.0, 3.8, 3.5, 3.2, 0.0),
            CoronaSample("electret-v1", True, 2.0, 3.9, 3.6, 3.4, 0.0),
        ]
        buf = self.svc.accumulate_microbatch(self.svc.start_buffer(), extreme)
        result = self.svc.commit_macro_step(buf)
        self.assertTrue(result.was_clipped)
        self.assertGreater(result.raw_grad_norm, 2.5)
        self.assertAlmostEqual(result.clipped_grad_norm, 2.5, places=9)

    def test_thermal_aging_lr_decays_monotonically_across_steps(self) -> None:
        items = _features()[:8]
        lrs: list[float] = []
        for _ in range(4):
            buf = self.svc.accumulate_microbatch(self.svc.start_buffer(), items)
            res = self.svc.commit_macro_step(buf)
            lrs.append(res.effective_lr)
        self.assertTrue(all(lrs[i] > lrs[i + 1] for i in range(len(lrs) - 1)))

    def test_stale_revision_raises_optimistic_lock_error(self) -> None:
        buf = self.svc.accumulate_microbatch(self.svc.start_buffer(), _features()[:4])
        first = self.svc.commit_macro_step(buf, expected_revision=1)
        self.assertEqual(first.checkpoint.revision, 2)
        with self.assertRaises(OptimisticLockError):
            self.svc.commit_macro_step(buf, expected_revision=1)

    def test_inactive_version_buffer_blocked_after_upgrade(self) -> None:
        buf_v1 = self.svc.accumulate_microbatch(self.svc.start_buffer("electret-v1"), _features()[:4])
        self.ckpt.register_rule_version("electret-v2", 40.0, 48.0, 3.4, activate=True)
        with self.assertRaises(VersionMismatchError):
            self.svc.commit_macro_step(buf_v1)


if __name__ == "__main__":
    unittest.main()
