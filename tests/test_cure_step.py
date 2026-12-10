"""Unit tests for cure_step micro-batch scheduling, clipping, decay, and version pinning."""

from __future__ import annotations

import math
import unittest

from pultrusion_cure_grad.cavity_feed import FeedPolicy
from pultrusion_cure_grad.cure_step import (
    CureStepScheduler,
    StepConfig,
    apply_clipped_step,
    compute_decayed_lr,
)
from pultrusion_cure_grad.die_bench import generate_pultrusion_samples
from pultrusion_cure_grad.die_fold import FoldReductionResult, KineticWeights
from pultrusion_cure_grad.mold_journal import (
    MoldJournalStore,
    OptimisticLockError,
    PolicyVersionMismatchError,
)
from pultrusion_cure_grad.resin_norm import ResinNormalizer


class TestCureStep(unittest.TestCase):
    def test_gradient_norm_clipping_and_exponential_decay(self) -> None:
        lr0 = compute_decayed_lr(0.1, 0.9, 0)
        lr3 = compute_decayed_lr(0.1, 0.9, 3)
        self.assertAlmostEqual(lr0, 0.1, places=12)
        self.assertAlmostEqual(lr3, 0.0729, places=12)

        weights = KineticWeights((0.0,) * 6, 80.0)
        reduction = FoldReductionResult(
            grad_weights=(6.0, 8.0, 0.0, 0.0, 0.0, 0.0),
            grad_bias=0.0,
            loss=25.0,
            raw_grad_norm=10.0,
            effective_mass=100.0,
            active_count=5,
            masked_pad_count=0,
            zero_weight_count=0,
            per_cavity_mass={"CAV-A1": 100.0},
            canonical_sample_count=5,
        )
        cfg = StepConfig(max_grad_norm=5.0, base_lr=0.1, decay_rate=0.9, l2_lambda=0.01)
        update = apply_clipped_step(weights, reduction, cfg, step_index=1)
        self.assertTrue(update.was_clipped)
        self.assertAlmostEqual(update.clip_scale, 0.5, places=12)
        clipped_norm = math.sqrt(sum(g * g for g in update.clipped_grad_weights) + update.clipped_grad_bias ** 2)
        self.assertAlmostEqual(clipped_norm, 5.0, places=12)
        self.assertAlmostEqual(update.updated_weights[0], -0.09 * 3.0, places=12)

    def test_multi_step_micro_batch_run_reduces_loss_on_synthetic_kinetics(self) -> None:
        samples = generate_pultrusion_samples(count=48, seed=1102)
        journal = MoldJournalStore(":memory:")
        try:
            ResinNormalizer.calibrate_and_publish(journal, samples, expected_active_version=1)
            scheduler = CureStepScheduler(journal)
            policy = FeedPolicy(micro_batch_size=8, pad_to_fixed_width=True)

            losses = []
            for step in range(4):
                outcome = scheduler.run_samples(
                    run_token=f"train-step-{step}",
                    samples=samples,
                    mode="micro_batch",
                    feed_policy=policy,
                    commit=True,
                )
                losses.append(outcome.reduction.loss)
            self.assertLess(losses[-1], losses[0])
            self.assertEqual(journal.get_latest_snapshot().step_index, 4)
        finally:
            journal.close()

    def test_idempotent_rerun_does_not_double_apply_step(self) -> None:
        samples = generate_pultrusion_samples(count=16, seed=101)
        journal = MoldJournalStore(":memory:")
        try:
            scheduler = CureStepScheduler(journal)
            first = scheduler.run_samples("idem-token-1", samples, mode="micro_batch", commit=True)
            second = scheduler.run_samples("idem-token-1", samples, mode="shuffled_arrival", seed=9, commit=True)

            self.assertFalse(first.idempotent_replay)
            self.assertTrue(second.idempotent_replay)
            self.assertEqual(first.post_snapshot.snapshot_version, second.post_snapshot.snapshot_version)
            self.assertEqual(first.post_snapshot.weights, second.post_snapshot.weights)
        finally:
            journal.close()

    def test_live_policy_flip_check_aborts_mid_accumulation(self) -> None:
        samples = generate_pultrusion_samples(count=20, seed=55)
        journal = MoldJournalStore(":memory:")
        try:
            scheduler = CureStepScheduler(journal)

            def hook(idx: int) -> None:
                if idx == 1:
                    ResinNormalizer.calibrate_and_publish(journal, samples, expected_active_version=1)

            with self.assertRaises(PolicyVersionMismatchError):
                scheduler.run_samples(
                    run_token="abort-mid-flip",
                    samples=samples,
                    mode="micro_batch",
                    feed_policy=FeedPolicy(micro_batch_size=5),
                    mid_run_hook=hook,
                    check_policy_live=True,
                    commit=True,
                )
            self.assertEqual(journal.get_latest_snapshot().snapshot_version, 1)
        finally:
            journal.close()

    def test_concurrent_snapshot_advance_raises_optimistic_lock_error(self) -> None:
        samples = generate_pultrusion_samples(count=18, seed=66)
        journal = MoldJournalStore(":memory:")
        try:
            scheduler = CureStepScheduler(journal)

            def steal_head(idx: int) -> None:
                if idx == 1:
                    scheduler.run_samples("winner-run", samples[:6], mode="full_batch", commit=True)

            with self.assertRaises(OptimisticLockError):
                scheduler.run_samples(
                    run_token="loser-run",
                    samples=samples,
                    mode="micro_batch",
                    feed_policy=FeedPolicy(micro_batch_size=6),
                    mid_run_hook=steal_head,
                    commit=True,
                )
            self.assertEqual(journal.get_latest_snapshot().snapshot_version, 2)
        finally:
            journal.close()

    def test_all_quarantined_run_keeps_weights_unchanged_without_nan(self) -> None:
        bad = generate_pultrusion_samples(count=6, seed=7, inject_exotherm_every=1)
        journal = MoldJournalStore(":memory:")
        try:
            scheduler = CureStepScheduler(journal)
            pre = journal.get_latest_snapshot()
            out = scheduler.run_samples("all-runaway", bad, mode="full_batch", commit=True)
            self.assertEqual(out.reduction.active_count, 0)
            self.assertEqual(out.post_snapshot.weights, pre.weights)
            self.assertEqual(out.post_snapshot.bias, pre.bias)
        finally:
            journal.close()


if __name__ == "__main__":
    unittest.main()
