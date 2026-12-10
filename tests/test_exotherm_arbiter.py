"""Unit tests for exotherm_arbiter anomaly gating, down-weighting, and merge invariance."""

from __future__ import annotations

import unittest

from pultrusion_cure_grad.cavity_feed import CavityFeedPlanner, CavitySample, FeedPolicy
from pultrusion_cure_grad.exotherm_arbiter import (
    ExothermArbiter,
    merge_arbiter_verdicts,
)
from pultrusion_cure_grad.mold_journal import default_policy_revision
from pultrusion_cure_grad.resin_norm import ResinNormalizer


def _sample(
    pull_id: str,
    cavity: str,
    die_temp_c: float = 170.0,
    pressure_bar: float = 20.0,
    viscosity_cp: float = 950.0,
) -> CavitySample:
    return CavitySample(
        pull_id=pull_id,
        cavity_code=cavity,
        pull_speed_mpm=1.1,
        die_temp_c=die_temp_c,
        resin_viscosity_cp=viscosity_cp,
        catalyst_pct=1.5,
        fiber_volume_frac=0.6,
        die_pressure_bar=pressure_bar,
        measured_crosslink_pct=86.0,
        sample_mass_g=22.0,
        pad_slot=False,
        recorded_epoch=1765200010,
    )


class TestExothermArbiter(unittest.TestCase):
    def test_runaway_cavity_quarantined_order_invariant(self) -> None:
        policy = default_policy_revision(policy_version=1)
        normalizer = ResinNormalizer(policy)
        arbiter = ExothermArbiter.from_policy(policy)

        samples = [
            _sample("P-1", "CAV-A1", die_temp_c=172.0, pressure_bar=19.0),
            _sample("P-2", "CAV-A2", die_temp_c=198.0, pressure_bar=21.0),
            _sample("P-3", "CAV-B2", die_temp_c=218.0, pressure_bar=49.0),
            _sample("P-4", "CAV-A1", die_temp_c=169.0, pressure_bar=18.5),
        ]

        planner = CavityFeedPlanner(FeedPolicy(micro_batch_size=2, pad_to_fixed_width=True))
        full = planner.prepare(samples, mode="full_batch")
        shuf = planner.prepare(samples, mode="shuffled_arrival", seed=77)

        v_full = arbiter.evaluate_batch(normalizer.normalize_slice(full.slices[0]))
        v_shuf = merge_arbiter_verdicts(
            [arbiter.evaluate_batch(normalizer.normalize_slice(sl)) for sl in shuf.slices]
        )

        self.assertEqual(v_full.sample_weights, v_shuf.sample_weights)
        self.assertEqual(v_full.sample_weights["P-1"], 1.0)
        self.assertGreater(v_full.sample_weights["P-2"], 0.0)
        self.assertLess(v_full.sample_weights["P-2"], 1.0)
        self.assertEqual(v_full.sample_weights["P-3"], 0.0)
        self.assertEqual(v_full.cavity_decisions["CAV-B2"].status, "quarantined")
        self.assertEqual(v_full.cavity_decisions["CAV-B2"], v_shuf.cavity_decisions["CAV-B2"])

    def test_viscosity_gel_spike_triggers_quarantine(self) -> None:
        policy = default_policy_revision(policy_version=1)
        normalizer = ResinNormalizer(policy)
        arbiter = ExothermArbiter.from_policy(policy)

        vec, _ = normalizer.normalize_sample(_sample("GEL-1", "CAV-C1", viscosity_cp=3200.0))
        assert vec is not None
        dec = arbiter.score_vector(vec)
        self.assertEqual(dec.status, "quarantined")
        self.assertEqual(dec.weight_factor, 0.0)
        self.assertIn("resin_gel_viscosity_spike", dec.reason)

    def test_pressure_warning_band_downweights_smoothly(self) -> None:
        policy = default_policy_revision(policy_version=1)
        normalizer = ResinNormalizer(policy)
        arbiter = ExothermArbiter.from_policy(policy)

        vec, _ = normalizer.normalize_sample(_sample("PR-1", "CAV-A1", pressure_bar=42.0))
        assert vec is not None
        dec = arbiter.score_vector(vec)
        self.assertEqual(dec.status, "downweighted")
        self.assertAlmostEqual(dec.weight_factor, 0.625, places=6)

    def test_masked_pad_vector_scores_zero_without_quarantine_count(self) -> None:
        policy = default_policy_revision(policy_version=1)
        normalizer = ResinNormalizer(policy)
        arbiter = ExothermArbiter.from_policy(policy)

        pad = CavitySample(
            pull_id="__PAD__0",
            cavity_code="PAD",
            pull_speed_mpm=1.0,
            die_temp_c=999.0,
            resin_viscosity_cp=9999.0,
            catalyst_pct=1.0,
            fiber_volume_frac=0.6,
            die_pressure_bar=999.0,
            measured_crosslink_pct=80.0,
            sample_mass_g=20.0,
            pad_slot=True,
            recorded_epoch=0,
        )
        vec, _ = normalizer.normalize_sample(pad)
        assert vec is not None
        dec = arbiter.score_vector(vec)
        self.assertEqual(dec.status, "masked_pad")
        self.assertEqual(dec.weight_factor, 0.0)

    def test_policy_version_mismatch_raises(self) -> None:
        p1 = default_policy_revision(policy_version=1)
        p2 = default_policy_revision(policy_version=2)
        normalizer = ResinNormalizer(p1)
        arbiter = ExothermArbiter.from_policy(p2)
        planner = CavityFeedPlanner()
        sl = planner.prepare([_sample("M-1", "CAV-A1")], mode="full_batch").slices[0]
        with self.assertRaises(ValueError):
            arbiter.evaluate_batch(normalizer.normalize_slice(sl))

    def test_to_journal_records_exports_only_anomalous_cavities(self) -> None:
        policy = default_policy_revision(policy_version=1)
        normalizer = ResinNormalizer(policy)
        arbiter = ExothermArbiter.from_policy(policy)
        planner = CavityFeedPlanner()
        sl = planner.prepare(
            [
                _sample("H-1", "CAV-A1", die_temp_c=168.0),
                _sample("R-1", "CAV-B2", die_temp_c=220.0),
            ],
            mode="full_batch",
        ).slices[0]
        verdict = arbiter.evaluate_batch(normalizer.normalize_slice(sl))
        records = ExothermArbiter.to_journal_records("run-rec", verdict)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].cavity_code, "CAV-B2")
        self.assertEqual(records[0].weight_factor, 0.0)


if __name__ == "__main__":
    unittest.main()
