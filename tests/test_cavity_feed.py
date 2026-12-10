"""Unit tests for cavity_feed micro-batching, cavity sharding, cutoff, and padding masking."""

from __future__ import annotations

import unittest

from pultrusion_cure_grad.cavity_feed import (
    CavityFeedPlanner,
    CavitySample,
    FeedPolicy,
    build_padding_sample,
    compute_batch_digest,
    filter_by_cutoff,
    mask_padding_slots,
    partition_by_cavity,
    slice_micro_batches,
)
from pultrusion_cure_grad.die_fold import DieFoldReducer, KineticWeights
from pultrusion_cure_grad.mold_journal import default_policy_revision
from pultrusion_cure_grad.resin_norm import ResinNormalizer


def _sample(pull_id: str, cavity: str = "CAV-A1", epoch: int = 1000, temp: float = 168.0) -> CavitySample:
    return CavitySample(
        pull_id=pull_id,
        cavity_code=cavity,
        pull_speed_mpm=1.05,
        die_temp_c=temp,
        resin_viscosity_cp=920.0,
        catalyst_pct=1.45,
        fiber_volume_frac=0.61,
        die_pressure_bar=19.0,
        measured_crosslink_pct=84.2,
        sample_mass_g=21.5,
        pad_slot=False,
        recorded_epoch=epoch,
    )


class TestCavityFeed(unittest.TestCase):
    def test_padding_slots_masked_exact_zero(self) -> None:
        base = [_sample(f"P-{i}", epoch=100 + i, temp=165.0 + i) for i in range(5)]
        planner = CavityFeedPlanner(FeedPolicy(micro_batch_size=4, pad_to_fixed_width=True))

        clean = planner.prepare(base, mode="micro_batch", poison_pad_value=0.0)
        poisoned = planner.prepare(base, mode="micro_batch", poison_pad_value=1e7)

        self.assertEqual(clean.active_samples, 5)
        self.assertEqual(clean.padding_slots, 3)
        self.assertEqual(clean.feed_digest, poisoned.feed_digest)

        normalizer = ResinNormalizer(default_policy_revision())
        reducer = DieFoldReducer()
        weights = KineticWeights((0.1, 0.2, -0.1, 0.3, 0.05, -0.05), 80.0)

        clean_res = reducer.reduce_slices(
            [(normalizer.normalize_slice(sl), None) for sl in clean.slices],
            weights=weights,
            l2_lambda=0.01,
        )
        poison_res = reducer.reduce_slices(
            [(normalizer.normalize_slice(sl), None) for sl in poisoned.slices],
            weights=weights,
            l2_lambda=0.01,
        )
        self.assertEqual(clean_res.grad_weights, poison_res.grad_weights)
        self.assertEqual(clean_res.grad_bias, poison_res.grad_bias)
        self.assertEqual(clean_res.loss, poison_res.loss)
        self.assertEqual(clean_res.effective_mass, poison_res.effective_mass)
        self.assertEqual(poison_res.masked_pad_count, 3)

    def test_cutoff_epoch_filters_late_records_and_keeps_pads(self) -> None:
        samples = [
            _sample("P-1", epoch=100),
            _sample("P-2", epoch=200),
            _sample("P-3", epoch=350),
            build_padding_sample(1, poison_value=999.0),
        ]
        kept, dropped = filter_by_cutoff(samples, cutoff_epoch=200)
        self.assertEqual(dropped, 1)
        active, padded = mask_padding_slots(kept)
        self.assertEqual([s.pull_id for s in active], ["P-1", "P-2"])
        self.assertEqual(padded, 1)

    def test_partition_by_cavity_groups_deterministically(self) -> None:
        samples = [
            _sample("P-1", cavity="CAV-B2"),
            _sample("P-2", cavity="CAV-A1"),
            _sample("P-3", cavity="CAV-B2"),
            _sample("P-4", cavity="CAV-A1"),
            build_padding_sample(9),
        ]
        slices = partition_by_cavity(samples, micro_batch_size=3, pad_to_fixed_width=True)
        self.assertEqual([sl.shard_key for sl in slices], ["CAV-A1", "CAV-B2"])
        self.assertEqual([sl.active_count for sl in slices], [2, 2])
        self.assertEqual([sl.padded_count for sl in slices], [1, 1])

    def test_deduplication_is_order_invariant(self) -> None:
        early = _sample("DUP-1", cavity="CAV-A1", epoch=100, temp=165.0)
        late = _sample("DUP-1", cavity="CAV-A1", epoch=250, temp=185.0)
        other = _sample("UNIQ-2", cavity="CAV-B1", epoch=150, temp=170.0)

        planner = CavityFeedPlanner(FeedPolicy(micro_batch_size=4, deduplicate_pull_ids=True))
        fwd = planner.prepare([early, late, other], mode="full_batch")
        rev = planner.prepare([other, late, early], mode="full_batch")

        self.assertEqual(fwd.duplicate_dropped, 1)
        self.assertEqual(rev.duplicate_dropped, 1)
        self.assertEqual(fwd.feed_digest, rev.feed_digest)

    def test_compute_batch_digest_invariant_to_shuffle_and_padding(self) -> None:
        samples = [_sample(f"S-{i}", epoch=500 + i) for i in range(6)]
        padded_rev = list(reversed(samples)) + [build_padding_sample(1, poison_value=42.0)]
        self.assertEqual(compute_batch_digest(samples), compute_batch_digest(padded_rev))

    def test_invalid_batch_size_and_mode_raise(self) -> None:
        samples = [_sample("P-1")]
        with self.assertRaises(ValueError):
            slice_micro_batches(samples, batch_size=0)
        planner = CavityFeedPlanner()
        with self.assertRaises(ValueError):
            planner.prepare(samples, mode="unknown_partition_mode")


if __name__ == "__main__":
    unittest.main()
