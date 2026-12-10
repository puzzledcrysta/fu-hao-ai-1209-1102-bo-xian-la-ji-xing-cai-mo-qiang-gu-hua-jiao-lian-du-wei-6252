"""Exothermic peak anomaly detection, runaway cavity quarantine, and safety gating."""

from __future__ import annotations

import math
from typing import Sequence

from pultrusion_cure_grad.mold_journal.contracts import DiePolicyRevision, QuarantinedCavityRecord
from pultrusion_cure_grad.resin_norm.contracts import NormBatchResult, NormalizedCavityVector

from .contracts import (
    ArbiterVerdict,
    CavityExothermDecision,
    ExothermThresholds,
    SampleWeightDecision,
)


def thresholds_from_policy(policy: DiePolicyRevision) -> ExothermThresholds:
    """Derive deterministic exothermic safety bounds from a pinned DiePolicyRevision."""
    baseline_temp = policy.feature_means[1] if len(policy.feature_means) > 1 else 168.0
    return ExothermThresholds(
        policy_version=policy.policy_version,
        baseline_temp_c=baseline_temp,
        exotherm_ceiling_c=policy.exotherm_ceiling_c,
        pressure_ceiling_bar=policy.pressure_ceiling_bar,
        viscosity_ceiling_cp=policy.viscosity_ceiling_cp,
    )


def _rank_status(status: str) -> int:
    return 2 if status == "quarantined" else (1 if status == "downweighted" else 0)


class ExothermArbiter:
    """Order-invariant and batch-invariant exothermic runaway gate for pultrusion cavities."""

    def __init__(self, thresholds: ExothermThresholds) -> None:
        self.thresholds = thresholds

    @classmethod
    def from_policy(cls, policy: DiePolicyRevision) -> ExothermArbiter:
        return cls(thresholds=thresholds_from_policy(policy))

    def score_vector(self, vector: NormalizedCavityVector) -> SampleWeightDecision:
        """Compute deterministic reliability weight in [0.0, 1.0] for one sample vector."""
        if not vector.active:
            return SampleWeightDecision(
                vector.pull_id, vector.cavity_code, 0.0, "masked_pad",
                "pad_slot_masked", 0.0, 0.0, vector.recorded_epoch,
            )

        t = self.thresholds
        temp_z = vector.features[1] if len(vector.features) > 1 else 0.0
        temp_delta = vector.die_temp_c - t.baseline_temp_c
        rel_ceiling = max(35.0, t.exotherm_ceiling_c - 168.0)
        large_offset = abs(t.baseline_temp_c) >= 1000.0

        hard_reasons: list[str] = []
        if not large_offset and vector.die_temp_c >= t.exotherm_ceiling_c:
            hard_reasons.append("exotherm_temp_runaway")
        elif large_offset and temp_delta >= rel_ceiling:
            hard_reasons.append("exotherm_temp_delta_runaway")
        if vector.die_pressure_bar >= t.pressure_ceiling_bar:
            hard_reasons.append("die_pressure_surge")
        if vector.resin_viscosity_cp >= t.viscosity_ceiling_cp:
            hard_reasons.append("resin_gel_viscosity_spike")
        if math.isfinite(temp_z) and temp_z >= t.max_zscore_excursion:
            hard_reasons.append("temp_zscore_excursion")

        if hard_reasons:
            return SampleWeightDecision(
                vector.pull_id, vector.cavity_code, 0.0, "quarantined",
                "+".join(hard_reasons), vector.die_temp_c, vector.die_pressure_bar, vector.recorded_epoch,
            )

        factor = 1.0
        soft_reasons: list[str] = []
        if t.soft_temp_margin_c > 0:
            excess = (temp_delta - (rel_ceiling - t.soft_temp_margin_c)) if large_offset else (
                vector.die_temp_c - (t.exotherm_ceiling_c - t.soft_temp_margin_c)
            )
            if excess > 0:
                frac = excess / t.soft_temp_margin_c
                factor = min(factor, max(t.min_soft_weight, 1.0 - (1.0 - t.min_soft_weight) * frac))
                soft_reasons.append("exotherm_temp_delta_warning" if large_offset else "exotherm_temp_warning")

        press_warn = t.pressure_ceiling_bar - t.soft_pressure_margin_bar
        if vector.die_pressure_bar > press_warn and t.soft_pressure_margin_bar > 0:
            frac = (vector.die_pressure_bar - press_warn) / t.soft_pressure_margin_bar
            factor = min(factor, max(t.min_soft_weight, 1.0 - (1.0 - t.min_soft_weight) * frac))
            soft_reasons.append("die_pressure_warning")

        if soft_reasons:
            return SampleWeightDecision(
                vector.pull_id, vector.cavity_code, round(factor, 12), "downweighted",
                "+".join(soft_reasons), vector.die_temp_c, vector.die_pressure_bar, vector.recorded_epoch,
            )
        return SampleWeightDecision(
            vector.pull_id, vector.cavity_code, 1.0, "healthy",
            "within_cure_envelope", vector.die_temp_c, vector.die_pressure_bar, vector.recorded_epoch,
        )

    def evaluate_batch(self, norm_result: NormBatchResult) -> ArbiterVerdict:
        """Evaluate all active vectors in a normalized micro-batch slice."""
        if norm_result.policy_version != self.thresholds.policy_version:
            raise ValueError(
                f"Policy mismatch: resin_norm={norm_result.policy_version}, arbiter={self.thresholds.policy_version}"
            )
        sample_weights: dict[str, float] = {}
        decisions: list[SampleWeightDecision] = []
        cavity_map: dict[str, CavityExothermDecision] = {}
        quar_n = 0
        down_n = 0

        for vec in norm_result.vectors:
            if not vec.active:
                continue
            dec = self.score_vector(vec)
            decisions.append(dec)
            sample_weights[dec.pull_id] = dec.weight_factor
            quar_n += 1 if dec.status == "quarantined" else 0
            down_n += 1 if dec.status == "downweighted" else 0

            prev = cavity_map.get(dec.cavity_code)
            if prev is None:
                cavity_map[dec.cavity_code] = CavityExothermDecision(
                    dec.cavity_code, 1, 1 if dec.status == "downweighted" else 0,
                    1 if dec.status == "quarantined" else 0, dec.die_temp_c, dec.die_pressure_bar,
                    dec.weight_factor, dec.status, dec.reason, dec.recorded_epoch,
                )
            else:
                higher = _rank_status(dec.status) > _rank_status(prev.status)
                same = _rank_status(dec.status) == _rank_status(prev.status)
                status = dec.status if higher else prev.status
                reason = dec.reason if higher else (min(prev.reason, dec.reason) if same else prev.reason)
                cavity_map[dec.cavity_code] = CavityExothermDecision(
                    dec.cavity_code, prev.sample_count + 1,
                    prev.downweighted_count + (1 if dec.status == "downweighted" else 0),
                    prev.quarantined_count + (1 if dec.status == "quarantined" else 0),
                    max(prev.peak_temp_c, dec.die_temp_c), max(prev.peak_pressure_bar, dec.die_pressure_bar),
                    min(prev.min_weight_factor, dec.weight_factor), status, reason,
                    max(prev.latest_epoch, dec.recorded_epoch),
                )

        decisions.sort(key=lambda d: d.pull_id)
        ordered = {k: cavity_map[k] for k in sorted(cavity_map)}
        return ArbiterVerdict(self.thresholds.policy_version, sample_weights, tuple(decisions), ordered, quar_n, down_n)

    @staticmethod
    def to_journal_records(run_token: str, verdict: ArbiterVerdict) -> list[QuarantinedCavityRecord]:
        """Build persistence records for cavities that were down-weighted or quarantined."""
        return [
            QuarantinedCavityRecord(
                run_token, c.cavity_code, c.peak_temp_c, c.peak_pressure_bar,
                c.min_weight_factor, c.reason, c.latest_epoch,
            )
            for code in sorted(verdict.cavity_decisions)
            if (c := verdict.cavity_decisions[code]).status in {"downweighted", "quarantined"}
        ]


def merge_arbiter_verdicts(verdicts: Sequence[ArbiterVerdict]) -> ArbiterVerdict:
    """Associatively and commutatively merge ArbiterVerdicts across micro-batches or shards."""
    if not verdicts:
        return ArbiterVerdict(0, {}, (), {}, 0, 0)

    policy_ver = verdicts[0].policy_version
    merged_w: dict[str, float] = {}
    all_decs: list[SampleWeightDecision] = []
    merged_cav: dict[str, CavityExothermDecision] = {}
    quar_total = 0
    down_total = 0

    for verdict in verdicts:
        if verdict.policy_version != policy_ver:
            raise ValueError(f"Cannot merge verdicts across policy versions: {policy_ver} vs {verdict.policy_version}")
        merged_w.update(verdict.sample_weights)
        all_decs.extend(verdict.sample_decisions)
        quar_total += verdict.quarantined_sample_count
        down_total += verdict.downweighted_sample_count
        for code, c in verdict.cavity_decisions.items():
            prev = merged_cav.get(code)
            if prev is None:
                merged_cav[code] = c
            else:
                higher = _rank_status(c.status) > _rank_status(prev.status)
                same = _rank_status(c.status) == _rank_status(prev.status)
                status = c.status if higher else prev.status
                reason = c.reason if higher else (min(prev.reason, c.reason) if same else prev.reason)
                merged_cav[code] = CavityExothermDecision(
                    code, prev.sample_count + c.sample_count,
                    prev.downweighted_count + c.downweighted_count,
                    prev.quarantined_count + c.quarantined_count,
                    max(prev.peak_temp_c, c.peak_temp_c), max(prev.peak_pressure_bar, c.peak_pressure_bar),
                    min(prev.min_weight_factor, c.min_weight_factor), status, reason,
                    max(prev.latest_epoch, c.latest_epoch),
                )

    all_decs.sort(key=lambda d: d.pull_id)
    return ArbiterVerdict(
        policy_ver, merged_w, tuple(all_decs),
        {k: merged_cav[k] for k in sorted(merged_cav)}, quar_total, down_total,
    )
