"""Unit tests for resin_norm shift-invariant scaling, sentinel quarantine, and zero-var safety."""

from __future__ import annotations

import math
import unittest

from pultrusion_cure_grad.cavity_feed import CavityFeedPlanner, CavitySample, FeedPolicy
from pultrusion_cure_grad.mold_journal import DiePolicyRevision, MoldJournalStore
from pultrusion_cure_grad.resin_norm import (
    FEATURE_NAMES,
    ResinNormalizer,
    fit_shift_invariant_stats,
    validate_cavity_sample,
)


def _make_sample(
    pull_id: str,
    die_temp_c: float = 168.0,
    pull_speed_mpm: float = 1.1,
    resin_viscosity_cp: float = 950.0,
    catalyst_pct: float = 1.5,
    fiber_volume_frac: float = 0.6,
    die_pressure_bar: float = 18.0,
    crosslink_pct: float = 85.0,
    mass_g: float = 20.0,
    pad_slot: bool = False,
) -> CavitySample:
    return CavitySample(
        pull_id=pull_id,
        cavity_code="CAV-A1",
        pull_speed_mpm=pull_speed_mpm,
        die_temp_c=die_temp_c,
        resin_viscosity_cp=resin_viscosity_cp,
        catalyst_pct=catalyst_pct,
        fiber_volume_frac=fiber_volume_frac,
        die_pressure_bar=die_pressure_bar,
        measured_crosslink_pct=crosslink_pct,
        sample_mass_g=mass_g,
        pad_slot=pad_slot,
        recorded_epoch=1765200000,
    )


class TestResinNorm(unittest.TestCase):
    def test_large_temp_offset_and_zero_variance_safe(self) -> None:
        base_temps = [161.25, 164.5, 168.75, 173.0, 177.5]
        # Constant catalyst_pct (1.50) intentionally triggers zero-variance channel protection
        base_samples = [
            _make_sample(f"B-{i}", die_temp_c=t, catalyst_pct=1.50, pull_speed_mpm=0.9 + 0.1 * i)
            for i, t in enumerate(base_temps)
        ]
        offset = 1e8
        shifted_samples = [
            _make_sample(f"S-{i}", die_temp_c=t + offset, catalyst_pct=1.50, pull_speed_mpm=0.9 + 0.1 * i)
            for i, t in enumerate(base_temps)
        ]

        stats_base = fit_shift_invariant_stats(base_samples)
        stats_shifted = fit_shift_invariant_stats(shifted_samples)

        self.assertIn("catalyst_pct", stats_base.zero_variance_channels)
        self.assertEqual(stats_base.stds[3], 0.0)
        self.assertAlmostEqual(stats_base.stds[1], stats_shifted.stds[1], places=12)

        pol_base = DiePolicyRevision(
            policy_version=1,
            feature_means=stats_base.means,
            feature_stds=stats_base.stds,
            exotherm_ceiling_c=205.0,
            pressure_ceiling_bar=45.0,
            viscosity_ceiling_cp=2800.0,
            max_grad_norm=8.0,
            base_lr=0.05,
            decay_rate=0.95,
            l2_lambda=0.01,
        )
        pol_shifted = DiePolicyRevision(
            policy_version=2,
            feature_means=stats_shifted.means,
            feature_stds=stats_shifted.stds,
            exotherm_ceiling_c=205.0,
            pressure_ceiling_bar=45.0,
            viscosity_ceiling_cp=2800.0,
            max_grad_norm=8.0,
            base_lr=0.05,
            decay_rate=0.95,
            l2_lambda=0.01,
        )

        norm_base = ResinNormalizer(pol_base)
        norm_shifted = ResinNormalizer(pol_shifted)

        for sb, ss in zip(base_samples, shifted_samples):
            vb, qb = norm_base.normalize_sample(sb)
            vs, qs = norm_shifted.normalize_sample(ss)
            self.assertIsNone(qb)
            self.assertIsNone(qs)
            assert vb is not None and vs is not None
            self.assertEqual(vb.features[3], 0.0)
            self.assertTrue(all(math.isfinite(x) for x in vs.features))
            self.assertAlmostEqual(vb.features[1], vs.features[1], places=12)

    def test_sentinel_and_nonfinite_quarantined(self) -> None:
        bad_samples = [
            _make_sample("Q-NAN", resin_viscosity_cp=float("nan")),
            _make_sample("Q-INF", die_pressure_bar=float("inf")),
            _make_sample("Q-SENT", resin_viscosity_cp=-999.0),
            _make_sample("Q-MASS", mass_g=0.0),
            _make_sample("Q-OK"),
        ]
        planner = CavityFeedPlanner(FeedPolicy(micro_batch_size=10))
        summary = planner.prepare(bad_samples, mode="full_batch")
        journal = MoldJournalStore(":memory:")
        try:
            normalizer = ResinNormalizer.from_journal(journal)
            res = normalizer.normalize_slice(summary.slices[0])
            self.assertEqual(res.active_count, 1)
            self.assertEqual(res.quarantined_count, 4)
            reasons = {q.pull_id: q.reason for q in res.quarantined}
            self.assertEqual(reasons["Q-NAN"], "non_finite_resin_viscosity_cp")
            self.assertEqual(reasons["Q-INF"], "non_finite_die_pressure_bar")
            self.assertEqual(reasons["Q-SENT"], "sentinel_resin_viscosity_cp")
            self.assertEqual(reasons["Q-MASS"], "non_positive_sample_mass_g")
        finally:
            journal.close()

    def test_pad_slot_yields_inactive_zero_vector_not_quarantined(self) -> None:
        pad = _make_sample("PAD-1", resin_viscosity_cp=-999.0, mass_g=999.0, pad_slot=True)
        journal = MoldJournalStore(":memory:")
        try:
            normalizer = ResinNormalizer.from_journal(journal)
            vec, q_item = normalizer.normalize_sample(pad)
            self.assertIsNone(q_item)
            assert vec is not None
            self.assertFalse(vec.active)
            self.assertEqual(vec.features, (0.0,) * len(FEATURE_NAMES))
            self.assertEqual(vec.sample_mass_g, 0.0)
        finally:
            journal.close()

    def test_fit_stats_ignores_sentinels_and_is_order_invariant(self) -> None:
        valid = [
            _make_sample(f"V-{i}", die_temp_c=160.0 + i * 3.0, resin_viscosity_cp=800.0 + i * 50.0)
            for i in range(6)
        ]
        mixed = valid + [_make_sample("BAD", resin_viscosity_cp=-9999.0)]
        s1 = fit_shift_invariant_stats(mixed)
        s2 = fit_shift_invariant_stats(list(reversed(mixed)))
        self.assertEqual(s1.sample_count, 6)
        self.assertEqual(s1.means, s2.means)
        self.assertEqual(s1.stds, s2.stds)

    def test_calibrate_and_publish_updates_mold_journal(self) -> None:
        samples = [
            _make_sample(f"C-{i}", die_temp_c=155.0 + i * 4.0, pull_speed_mpm=0.7 + i * 0.15)
            for i in range(8)
        ]
        journal = MoldJournalStore(":memory:")
        try:
            rev, stats = ResinNormalizer.calibrate_and_publish(
                journal=journal,
                samples=samples,
                expected_active_version=1,
            )
            self.assertEqual(rev.policy_version, 2)
            self.assertEqual(stats.sample_count, 8)
            self.assertEqual(journal.get_active_policy().policy_version, 2)
        finally:
            journal.close()

    def test_validate_rejects_empty_pull_id_and_invalid_ranges(self) -> None:
        self.assertEqual(validate_cavity_sample(_make_sample("   ")), "empty_pull_id")
        self.assertEqual(
            validate_cavity_sample(_make_sample("X-1", crosslink_pct=105.0)),
            "out_of_range_measured_crosslink_pct",
        )
        self.assertEqual(
            validate_cavity_sample(_make_sample("X-2", fiber_volume_frac=1.0)),
            "out_of_range_fiber_volume_frac",
        )


if __name__ == "__main__":
    unittest.main()
