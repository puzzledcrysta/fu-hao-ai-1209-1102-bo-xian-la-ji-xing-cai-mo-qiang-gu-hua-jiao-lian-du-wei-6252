"""Exact-precision associative gradient reducer guaranteeing five-mode numerical parity."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Iterable, Mapping, Sequence

from pultrusion_cure_grad.exotherm_arbiter.contracts import ArbiterVerdict
from pultrusion_cure_grad.resin_norm.contracts import NormBatchResult, NormalizedCavityVector

from .contracts import (
    FEATURE_COUNT,
    FoldAccumulatorState,
    FoldReductionResult,
    KineticWeights,
)


def predict_crosslink_pct(weights: KineticWeights, features: Sequence[float]) -> float:
    """Compute exact dyadic dot-product prediction for one standardized cavity vector."""
    if len(features) != FEATURE_COUNT:
        raise ValueError(f"Expected {FEATURE_COUNT} features, got {len(features)}")
    acc = Fraction(weights.bias)
    for w_val, x_val in zip(weights.weights, features):
        acc += Fraction(w_val) * Fraction(x_val)
    return float(acc)


class FoldAccumulator:
    """Associative, commutative exact dyadic-rational accumulator for cavity cure gradients.

    Because every IEEE-754 float maps to a dyadic rational (power-of-two denominator),
    sums and products inside FoldAccumulator are strictly associative and commutative.
    Reducing single records, fixed micro-batches with padding, full batches, shuffled
    streams, or cavity shards yields bit-identical finalized gradients and losses.
    """

    def __init__(self) -> None:
        self._grad_w_num: list[Fraction] = [Fraction(0) for _ in range(FEATURE_COUNT)]
        self._grad_b_num: Fraction = Fraction(0)
        self._loss_num: Fraction = Fraction(0)
        self._effective_mass: Fraction = Fraction(0)
        self._active_count: int = 0
        self._masked_pad_count: int = 0
        self._zero_weight_count: int = 0
        self._per_cavity_mass: dict[str, Fraction] = {}
        self._seen_pull_ids: set[str] = set()

    def add_vector(
        self,
        vector: NormalizedCavityVector,
        weights: KineticWeights,
        weight_factor: float = 1.0,
    ) -> None:
        """Accumulate one normalized sample vector with exact rational arithmetic."""
        if not vector.active:
            self._masked_pad_count += 1
            return

        if vector.pull_id in self._seen_pull_ids:
            return
        self._seen_pull_ids.add(vector.pull_id)

        if not math.isfinite(weight_factor) or weight_factor <= 0.0:
            self._zero_weight_count += 1
            return
        if not math.isfinite(vector.sample_mass_g) or vector.sample_mass_g <= 0.0:
            self._zero_weight_count += 1
            return

        eff_w = Fraction(vector.sample_mass_g) * Fraction(weight_factor)
        pred = Fraction(weights.bias)
        x_fracs = [Fraction(x) for x in vector.features]
        for w_val, x_f in zip(weights.weights, x_fracs):
            pred += Fraction(w_val) * x_f

        residual = pred - Fraction(vector.target_crosslink_pct)
        two_u_res = Fraction(2) * eff_w * residual

        for idx in range(FEATURE_COUNT):
            self._grad_w_num[idx] += two_u_res * x_fracs[idx]
        self._grad_b_num += two_u_res
        self._loss_num += eff_w * residual * residual
        self._effective_mass += eff_w
        self._active_count += 1
        prev_cav = self._per_cavity_mass.get(vector.cavity_code, Fraction(0))
        self._per_cavity_mass[vector.cavity_code] = prev_cav + eff_w

    def merge(self, other: FoldAccumulator) -> FoldAccumulator:
        """Merge another shard or micro-batch accumulator in-place."""
        overlap = self._seen_pull_ids.intersection(other._seen_pull_ids)
        if overlap:
            raise ValueError(f"Duplicate pull_id detected across merged shards: {sorted(overlap)[:3]}")

        for idx in range(FEATURE_COUNT):
            self._grad_w_num[idx] += other._grad_w_num[idx]
        self._grad_b_num += other._grad_b_num
        self._loss_num += other._loss_num
        self._effective_mass += other._effective_mass
        self._active_count += other._active_count
        self._masked_pad_count += other._masked_pad_count
        self._zero_weight_count += other._zero_weight_count
        for cav, mass in other._per_cavity_mass.items():
            self._per_cavity_mass[cav] = self._per_cavity_mass.get(cav, Fraction(0)) + mass
        self._seen_pull_ids.update(other._seen_pull_ids)
        return self

    def export_state(self) -> FoldAccumulatorState:
        """Export exact rational state for persistence or cross-node reduction."""
        return FoldAccumulatorState(
            grad_w_numerators=tuple((f.numerator, f.denominator) for f in self._grad_w_num),
            grad_b_numerator=(self._grad_b_num.numerator, self._grad_b_num.denominator),
            loss_numerator=(self._loss_num.numerator, self._loss_num.denominator),
            effective_mass=(self._effective_mass.numerator, self._effective_mass.denominator),
            active_count=self._active_count,
            masked_pad_count=self._masked_pad_count,
            zero_weight_count=self._zero_weight_count,
            per_cavity_mass={
                k: (v.numerator, v.denominator) for k, v in sorted(self._per_cavity_mass.items())
            },
        )

    @classmethod
    def from_state(cls, state: FoldAccumulatorState) -> FoldAccumulator:
        """Restore an exact rational accumulator from exported state."""
        acc = cls()
        acc._grad_w_num = [Fraction(num, den) for num, den in state.grad_w_numerators]
        acc._grad_b_num = Fraction(*state.grad_b_numerator)
        acc._loss_num = Fraction(*state.loss_numerator)
        acc._effective_mass = Fraction(*state.effective_mass)
        acc._active_count = state.active_count
        acc._masked_pad_count = state.masked_pad_count
        acc._zero_weight_count = state.zero_weight_count
        acc._per_cavity_mass = {
            k: Fraction(num, den) for k, (num, den) in state.per_cavity_mass.items()
        }
        return acc

    def finalize(self, weights: KineticWeights, l2_lambda: float = 0.0) -> FoldReductionResult:
        """Finalize exact accumulated sums into normalized gradients and regularized loss."""
        if self._effective_mass == 0:
            return FoldReductionResult(
                grad_weights=(0.0,) * FEATURE_COUNT,
                grad_bias=0.0,
                loss=0.0,
                raw_grad_norm=0.0,
                effective_mass=0.0,
                active_count=self._active_count,
                masked_pad_count=self._masked_pad_count,
                zero_weight_count=self._zero_weight_count,
                per_cavity_mass={},
                canonical_sample_count=len(self._seen_pull_ids),
            )

        lam = Fraction(l2_lambda)
        grad_w_list: list[float] = []
        reg_sq_sum = Fraction(0)
        for idx in range(FEATURE_COUNT):
            w_f = Fraction(weights.weights[idx])
            reg_sq_sum += w_f * w_f
            g_exact = (self._grad_w_num[idx] / self._effective_mass) + lam * w_f
            grad_w_list.append(float(g_exact))

        grad_b = float(self._grad_b_num / self._effective_mass)
        loss_exact = (self._loss_num / self._effective_mass) + (lam * reg_sq_sum / Fraction(2))
        loss_val = float(loss_exact)
        norm_sq = math.fsum(g * g for g in grad_w_list) + grad_b * grad_b
        raw_norm = math.sqrt(norm_sq)

        cavity_mass_float = {
            cav: float(mass) for cav, mass in sorted(self._per_cavity_mass.items())
        }

        return FoldReductionResult(
            grad_weights=tuple(grad_w_list),
            grad_bias=grad_b,
            loss=loss_val,
            raw_grad_norm=raw_norm,
            effective_mass=float(self._effective_mass),
            active_count=self._active_count,
            masked_pad_count=self._masked_pad_count,
            zero_weight_count=self._zero_weight_count,
            per_cavity_mass=cavity_mass_float,
            canonical_sample_count=len(self._seen_pull_ids),
        )


def merge_accumulators(accumulators: Iterable[FoldAccumulator]) -> FoldAccumulator:
    """Combine multiple partial FoldAccumulators into one exact reduced accumulator."""
    merged = FoldAccumulator()
    for acc in accumulators:
        merged.merge(acc)
    return merged


class DieFoldReducer:
    """High-level reducer processing normalized slices and arbiter verdicts."""

    def fold_slice(
        self,
        norm_result: NormBatchResult,
        weights: KineticWeights,
        verdict: ArbiterVerdict | None = None,
    ) -> FoldAccumulator:
        """Fold one normalized slice in canonical pull_id order into a new FoldAccumulator."""
        acc = FoldAccumulator()
        weight_map: Mapping[str, float] = verdict.sample_weights if verdict is not None else {}

        active_vecs = [v for v in norm_result.vectors if v.active]
        pad_vecs = [v for v in norm_result.vectors if not v.active]

        for pvec in pad_vecs:
            acc.add_vector(pvec, weights=weights, weight_factor=0.0)

        for vec in sorted(active_vecs, key=lambda item: item.pull_id):
            factor = weight_map.get(vec.pull_id, 1.0)
            acc.add_vector(vec, weights=weights, weight_factor=factor)

        return acc

    def reduce_slices(
        self,
        slice_pairs: Sequence[tuple[NormBatchResult, ArbiterVerdict | None]],
        weights: KineticWeights,
        l2_lambda: float = 0.0,
    ) -> FoldReductionResult:
        """Fold and associatively merge all micro-batch or cavity-shard slices."""
        partials = [
            self.fold_slice(norm_res, weights=weights, verdict=verdict)
            for norm_res, verdict in slice_pairs
        ]
        merged = merge_accumulators(partials)
        return merged.finalize(weights=weights, l2_lambda=l2_lambda)
