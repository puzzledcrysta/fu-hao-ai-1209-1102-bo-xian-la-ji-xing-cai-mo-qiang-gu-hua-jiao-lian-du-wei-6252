"""Data contracts for deterministic multi-cavity gradient reduction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FEATURE_COUNT = 6


@dataclass(frozen=True, slots=True)
class KineticWeights:
    """Linear crosslinking kinetic regression weights and intercept."""

    weights: tuple[float, ...]
    bias: float

    def __post_init__(self) -> None:
        if len(self.weights) != FEATURE_COUNT:
            raise ValueError(f"Expected {FEATURE_COUNT} weights, got {len(self.weights)}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": list(self.weights),
            "bias": self.bias,
        }


@dataclass(frozen=True, slots=True)
class FoldAccumulatorState:
    """Serializable snapshot of exact rational partial sums for distributed/sharded reduction."""

    grad_w_numerators: tuple[tuple[int, int], ...]
    grad_b_numerator: tuple[int, int]
    loss_numerator: tuple[int, int]
    effective_mass: tuple[int, int]
    active_count: int
    masked_pad_count: int
    zero_weight_count: int
    per_cavity_mass: dict[str, tuple[int, int]]


@dataclass(frozen=True, slots=True)
class FoldReductionResult:
    """Finalized batch-invariant gradients, loss, and mass metrics after reduction."""

    grad_weights: tuple[float, ...]
    grad_bias: float
    loss: float
    raw_grad_norm: float
    effective_mass: float
    active_count: int
    masked_pad_count: int
    zero_weight_count: int
    per_cavity_mass: dict[str, float]
    canonical_sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "grad_weights": list(self.grad_weights),
            "grad_bias": self.grad_bias,
            "loss": self.loss,
            "raw_grad_norm": self.raw_grad_norm,
            "effective_mass": self.effective_mass,
            "active_count": self.active_count,
            "masked_pad_count": self.masked_pad_count,
            "zero_weight_count": self.zero_weight_count,
            "per_cavity_mass": dict(self.per_cavity_mass),
            "canonical_sample_count": self.canonical_sample_count,
        }
