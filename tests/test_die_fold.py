"""Unit tests for die_fold exact-precision associative multi-cavity gradient reduction."""

from __future__ import annotations

import random
import unittest

from pultrusion_cure_grad.cavity_feed import CavityFeedPlanner, FeedPolicy
from pultrusion_cure_grad.die_bench import generate_pultrusion_samples
from pultrusion_cure_grad.die_fold import (
    DieFoldReducer,
    FoldAccumulator,
    KineticWeights,
    merge_accumulators,
    predict_crosslink_pct,
)
from pultrusion_cure_grad.mold_journal import default_policy_revision
from pultrusion_cure_grad.resin_norm import NormalizedCavityVector, ResinNormalizer


class TestDieFold(unittest.TestCase):
    def test_exact_associativity_across_shuffles_and_shards(self) -> None:
        samples = generate_pultrusion_samples(count=36, seed=42)
        policy = default_policy_revision(policy_version=1)
        normalizer = ResinNormalizer(policy)
        reducer = DieFoldReducer()
        weights = KineticWeights((0.35, -0.42, 0.18, 0.64, -0.15, 0.22), 82.4)

        planner = CavityFeedPlanner(FeedPolicy(micro_batch_size=5, pad_to_fixed_width=True))
        single = planner.prepare(samples, mode="single_record")
        sharded = planner.prepare(samples, mode="cavity_sharded")
        shuffled = planner.prepare(samples, mode="shuffled_arrival", seed=99)

        r_single = reducer.reduce_slices(
            [(normalizer.normalize_slice(sl), None) for sl in single.slices],
            weights=weights,
            l2_lambda=0.02,
        )
        r_sharded = reducer.reduce_slices(
            [(normalizer.normalize_slice(sl), None) for sl in sharded.slices],
            weights=weights,
            l2_lambda=0.02,
        )
        r_shuffled = reducer.reduce_slices(
            [(normalizer.normalize_slice(sl), None) for sl in shuffled.slices],
            weights=weights,
            l2_lambda=0.02,
        )

        self.assertEqual(r_single.grad_weights, r_sharded.grad_weights)
        self.assertEqual(r_single.grad_weights, r_shuffled.grad_weights)
        self.assertEqual(r_single.grad_bias, r_sharded.grad_bias)
        self.assertEqual(r_single.loss, r_shuffled.loss)
        self.assertEqual(r_single.per_cavity_mass, r_sharded.per_cavity_mass)

    def test_closed_form_single_sample_gradient_matches_hand_math(self) -> None:
        vec = NormalizedCavityVector(
            pull_id="HAND-1",
            cavity_code="CAV-A1",
            features=(1.0, -0.5, 0.25, 0.0, 2.0, -1.0),
            target_crosslink_pct=85.0,
            sample_mass_g=20.0,
            die_temp_c=170.0,
            die_pressure_bar=18.0,
            resin_viscosity_cp=950.0,
            policy_version=1,
            active=True,
            recorded_epoch=100,
        )
        weights = KineticWeights((0.5, 0.0, 0.0, 0.0, 0.0, 0.0), 82.0)
        # pred = 82.0 + 0.5*1.0 = 82.5; residual = -2.5; l2 = 0.1
        acc = FoldAccumulator()
        acc.add_vector(vec, weights=weights, weight_factor=1.0)
        res = acc.finalize(weights=weights, l2_lambda=0.1)

        self.assertAlmostEqual(predict_crosslink_pct(weights, vec.features), 82.5, places=12)
        self.assertAlmostEqual(res.grad_bias, -5.0, places=12)
        self.assertAlmostEqual(res.grad_weights[0], -5.0 + 0.05, places=12)
        self.assertAlmostEqual(res.grad_weights[1], 2.5, places=12)
        self.assertAlmostEqual(res.loss, 6.25 + 0.0125, places=12)

    def test_empty_or_all_zero_weight_accumulator_returns_zero_safely(self) -> None:
        weights = KineticWeights((0.1,) * 6, 80.0)
        acc = FoldAccumulator()
        res = acc.finalize(weights=weights, l2_lambda=0.05)
        self.assertEqual(res.grad_weights, (0.0,) * 6)
        self.assertEqual(res.grad_bias, 0.0)
        self.assertEqual(res.loss, 0.0)
        self.assertEqual(res.effective_mass, 0.0)

    def test_export_and_restore_state_preserves_exact_rationals(self) -> None:
        samples = generate_pultrusion_samples(count=12, seed=7)
        normalizer = ResinNormalizer(default_policy_revision())
        reducer = DieFoldReducer()
        weights = KineticWeights((0.2, 0.1, -0.1, 0.3, 0.0, 0.05), 81.0)
        planner = CavityFeedPlanner(FeedPolicy(micro_batch_size=4))
        slices = planner.prepare(samples, mode="micro_batch").slices

        acc_parts = [reducer.fold_slice(normalizer.normalize_slice(sl), weights=weights) for sl in slices]
        restored = [FoldAccumulator.from_state(p.export_state()) for p in acc_parts]
        # Reverse order merge of restored rational states
        rng = random.Random(3)
        rng.shuffle(restored)
        res_orig = merge_accumulators(acc_parts).finalize(weights=weights, l2_lambda=0.01)
        res_rest = merge_accumulators(restored).finalize(weights=weights, l2_lambda=0.01)
        self.assertEqual(res_orig.grad_weights, res_rest.grad_weights)
        self.assertEqual(res_orig.grad_bias, res_rest.grad_bias)
        self.assertEqual(res_orig.loss, res_rest.loss)

    def test_duplicate_pull_id_across_merged_shards_raises(self) -> None:
        vec = NormalizedCavityVector(
            pull_id="DUP-X",
            cavity_code="CAV-A1",
            features=(0.1,) * 6,
            target_crosslink_pct=84.0,
            sample_mass_g=15.0,
            die_temp_c=168.0,
            die_pressure_bar=18.0,
            resin_viscosity_cp=920.0,
            policy_version=1,
            active=True,
            recorded_epoch=10,
        )
        w = KineticWeights((0.0,) * 6, 82.0)
        a1 = FoldAccumulator()
        a2 = FoldAccumulator()
        a1.add_vector(vec, w)
        a2.add_vector(vec, w)
        with self.assertRaises(ValueError):
            a1.merge(a2)

    def test_invalid_feature_count_raises(self) -> None:
        with self.assertRaises(ValueError):
            KineticWeights((0.1, 0.2), 80.0)
        w = KineticWeights((0.1,) * 6, 80.0)
        with self.assertRaises(ValueError):
            predict_crosslink_pct(w, (0.1, 0.2))


if __name__ == "__main__":
    unittest.main()
