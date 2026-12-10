"""Shift-invariant feature standardization, sentinel quarantine, and zero-variance protection."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Sequence

from pultrusion_cure_grad.cavity_feed.contracts import CavitySample, MicroBatchSlice
from pultrusion_cure_grad.mold_journal.contracts import DiePolicyRevision
from pultrusion_cure_grad.mold_journal.service import MoldJournalStore

from .contracts import (
    FEATURE_NAMES,
    SENTINEL_VALUES,
    NormBatchResult,
    NormalizationStats,
    NormalizedCavityVector,
    QuarantinedSample,
)

ZERO_VARIANCE_EPS = 1e-12


def extract_raw_features(sample: CavitySample) -> tuple[float, ...]:
    """Return the 6 physical process features in canonical FEATURE_NAMES order."""
    return (
        sample.pull_speed_mpm, sample.die_temp_c, sample.resin_viscosity_cp,
        sample.catalyst_pct, sample.fiber_volume_frac, sample.die_pressure_bar,
    )


def validate_cavity_sample(sample: CavitySample) -> str | None:
    """Validate an active sample for non-finite, sentinel, or physically impossible readings."""
    if not sample.pull_id or not sample.pull_id.strip():
        return "empty_pull_id"

    field_names = FEATURE_NAMES + ("measured_crosslink_pct", "sample_mass_g")
    values = extract_raw_features(sample) + (sample.measured_crosslink_pct, sample.sample_mass_g)
    for name, val in zip(field_names, values):
        if not math.isfinite(val):
            return f"non_finite_{name}"
        if val in SENTINEL_VALUES:
            return f"sentinel_{name}"

    if sample.pull_speed_mpm <= 0.0 or sample.pull_speed_mpm > 20.0:
        return "out_of_range_pull_speed_mpm"
    if sample.die_temp_c < -50.0:
        return "out_of_range_die_temp_c"
    if sample.resin_viscosity_cp <= 0.0 or sample.resin_viscosity_cp > 100000.0:
        return "out_of_range_resin_viscosity_cp"
    if sample.catalyst_pct <= 0.0 or sample.catalyst_pct > 25.0:
        return "out_of_range_catalyst_pct"
    if sample.fiber_volume_frac <= 0.0 or sample.fiber_volume_frac >= 1.0:
        return "out_of_range_fiber_volume_frac"
    if sample.die_pressure_bar < 0.0 or sample.die_pressure_bar > 500.0:
        return "out_of_range_die_pressure_bar"
    if sample.measured_crosslink_pct < 0.0 or sample.measured_crosslink_pct > 100.0:
        return "out_of_range_measured_crosslink_pct"
    if sample.sample_mass_g <= 0.0:
        return "non_positive_sample_mass_g"
    return None


def fit_shift_invariant_stats(
    samples: Sequence[CavitySample],
    zero_var_eps: float = ZERO_VARIANCE_EPS,
) -> NormalizationStats:
    """Compute exact, shift-invariant channel means and stds over valid active samples."""
    valid_rows = [
        extract_raw_features(s) for s in samples if not s.pad_slot and validate_cavity_sample(s) is None
    ]
    dim = len(FEATURE_NAMES)
    if not valid_rows:
        return NormalizationStats((0.0,) * dim, (0.0,) * dim, (0.0,) * dim, 0, FEATURE_NAMES)

    n = len(valid_rows)
    means: list[float] = []
    stds: list[float] = []
    anchors: list[float] = []
    zero_channels: list[str] = []

    for col in range(dim):
        col_vals = [row[col] for row in valid_rows]
        anchor_val = min(col_vals)
        anchor_frac = Fraction(anchor_val)
        shifted = [Fraction(v) - anchor_frac for v in col_vals]
        mean_shift = sum(shifted, Fraction(0)) / n
        var_frac = sum((d - mean_shift) * (d - mean_shift) for d in shifted) / n
        std_val = math.sqrt(float(var_frac)) if var_frac > 0 else 0.0
        if std_val <= zero_var_eps:
            std_val = 0.0
            zero_channels.append(FEATURE_NAMES[col])
        means.append(float(anchor_frac + mean_shift))
        stds.append(std_val)
        anchors.append(anchor_val)

    return NormalizationStats(tuple(means), tuple(stds), tuple(anchors), n, tuple(zero_channels))


class ResinNormalizer:
    """Version-pinned normalizer bound to a DiePolicyRevision from mold_journal."""

    def __init__(self, policy: DiePolicyRevision, zero_var_eps: float = ZERO_VARIANCE_EPS) -> None:
        if len(policy.feature_means) != len(FEATURE_NAMES) or len(policy.feature_stds) != len(FEATURE_NAMES):
            raise ValueError(f"Policy {policy.policy_version} feature stats length mismatch")
        self.policy = policy
        self.zero_var_eps = zero_var_eps

    @classmethod
    def from_journal(
        cls, journal: MoldJournalStore, policy_version: int | None = None, zero_var_eps: float = ZERO_VARIANCE_EPS
    ) -> ResinNormalizer:
        """Instantiate a normalizer pinned to a specific or currently active revision."""
        policy = journal.get_active_policy() if policy_version is None else journal.get_policy_by_version(policy_version)
        return cls(policy=policy, zero_var_eps=zero_var_eps)

    def normalize_sample(self, sample: CavitySample) -> tuple[NormalizedCavityVector | None, QuarantinedSample | None]:
        """Standardize a single sample, preserving zero vectors for masked padding slots."""
        if sample.pad_slot:
            return NormalizedCavityVector(
                sample.pull_id, sample.cavity_code, (0.0,) * len(FEATURE_NAMES), 0.0, 0.0,
                0.0, 0.0, 0.0, self.policy.policy_version, False, sample.recorded_epoch,
            ), None

        reason = validate_cavity_sample(sample)
        if reason is not None:
            return None, QuarantinedSample(sample.pull_id, sample.cavity_code, reason, sample.recorded_epoch)

        standardized = tuple(
            0.0 if (not math.isfinite(std) or std <= self.zero_var_eps) else float(Fraction(val) - Fraction(mean)) / std
            for val, mean, std in zip(extract_raw_features(sample), self.policy.feature_means, self.policy.feature_stds)
        )
        return NormalizedCavityVector(
            sample.pull_id, sample.cavity_code, standardized, sample.measured_crosslink_pct,
            sample.sample_mass_g, sample.die_temp_c, sample.die_pressure_bar, sample.resin_viscosity_cp,
            self.policy.policy_version, True, sample.recorded_epoch,
        ), None

    def normalize_slice(self, batch_slice: MicroBatchSlice) -> NormBatchResult:
        """Normalize every sample in a MicroBatchSlice without mutating slice structure."""
        vectors: list[NormalizedCavityVector] = []
        quarantined: list[QuarantinedSample] = []
        active_count = 0
        padded_count = 0
        for sample in batch_slice.samples:
            if sample.pad_slot:
                padded_count += 1
            vec, q_item = self.normalize_sample(sample)
            if q_item is not None:
                quarantined.append(q_item)
            elif vec is not None:
                vectors.append(vec)
                if vec.active:
                    active_count += 1
        return NormBatchResult(
            self.policy.policy_version, tuple(vectors), tuple(quarantined),
            active_count, padded_count, len(quarantined),
        )

    @staticmethod
    def calibrate_and_publish(
        journal: MoldJournalStore,
        samples: Sequence[CavitySample],
        expected_active_version: int,
        note: str = "calibrated from pull-run telemetry",
    ) -> tuple[DiePolicyRevision, NormalizationStats]:
        """Fit shift-invariant statistics and publish a new DiePolicyRevision to mold_journal."""
        stats = fit_shift_invariant_stats(samples)
        if stats.sample_count == 0:
            raise ValueError("Cannot calibrate policy from zero valid active samples")
        cur = journal.get_policy_by_version(expected_active_version)
        revised = journal.publish_policy_revision(
            expected_active_version, stats.means, stats.stds,
            cur.exotherm_ceiling_c, cur.pressure_ceiling_bar, cur.viscosity_ceiling_cp,
            cur.max_grad_norm, cur.base_lr, cur.decay_rate, cur.l2_lambda, note,
        )
        return revised, stats
