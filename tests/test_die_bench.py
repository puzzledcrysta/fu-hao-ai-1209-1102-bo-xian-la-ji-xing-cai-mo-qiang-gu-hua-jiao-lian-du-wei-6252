"""Unit tests for die_bench five-mode parity, concurrent fault replay, and linear benchmark."""

from __future__ import annotations

import unittest

from pultrusion_cure_grad.die_bench import (
    generate_pultrusion_samples,
    run_concurrent_flip_replay,
    run_five_mode_parity_check,
    run_linear_scale_benchmark,
)


class TestDieBench(unittest.TestCase):
    def test_five_mode_parity_zero_drift(self) -> None:
        report = run_five_mode_parity_check(
            micro_batch_size=7,
            tolerance=1e-12,
            seed=1102,
            poison_pad_value=123456.789,
        )
        self.assertTrue(report.all_passed)
        self.assertEqual(len(report.comparisons), 4)
        self.assertEqual(report.max_discrepancy, 0.0)
        for comp in report.comparisons:
            self.assertTrue(comp.within_tolerance)
            self.assertEqual(comp.max_weight_diff, 0.0)
            self.assertEqual(comp.bias_diff, 0.0)

    def test_concurrent_policy_flip_no_dirty_state(self) -> None:
        report = run_concurrent_flip_replay(seed=1102)
        self.assertTrue(report.policy_flip_rejected)
        self.assertTrue(report.policy_flip_clean_state)
        self.assertTrue(report.snapshot_conflict_rejected)
        self.assertTrue(report.snapshot_conflict_clean_state)
        self.assertTrue(report.retraction_restored_head)
        self.assertTrue(report.rollback_policy_isolated)
        self.assertTrue(report.all_passed)

    def test_five_mode_parity_with_large_die_temp_offset(self) -> None:
        shifted = generate_pultrusion_samples(
            count=36,
            seed=2026,
            base_temp_offset=1e7,
            inject_exotherm_every=15,
            inject_sentinel_every=17,
        )
        report = run_five_mode_parity_check(samples=shifted, micro_batch_size=5, tolerance=1e-12)
        self.assertTrue(report.all_passed)
        self.assertEqual(report.max_discrepancy, 0.0)

    def test_linear_scale_benchmark_completes_within_memory_and_time_bounds(self) -> None:
        report = run_linear_scale_benchmark(items=240, batches=12, seed=1102)
        self.assertTrue(report.linear_bounded_pass)
        self.assertGreater(report.items_per_sec, 100.0)
        self.assertLess(report.peak_memory_kib, 32768.0)
        self.assertGreater(report.active_count, 200)

    def test_generate_pultrusion_samples_is_seeded_and_deterministic(self) -> None:
        from pultrusion_cure_grad.cavity_feed import compute_batch_digest

        a = generate_pultrusion_samples(count=20, seed=77, inject_exotherm_every=7, inject_sentinel_every=9)
        b = generate_pultrusion_samples(count=20, seed=77, inject_exotherm_every=7, inject_sentinel_every=9)
        self.assertEqual(len(a), 20)
        self.assertEqual(compute_batch_digest(a), compute_batch_digest(b))

    def test_benchmark_rejects_non_positive_arguments(self) -> None:
        with self.assertRaises(ValueError):
            run_linear_scale_benchmark(items=0, batches=5)
        with self.assertRaises(ValueError):
            run_linear_scale_benchmark(items=50, batches=0)


if __name__ == "__main__":
    unittest.main()
