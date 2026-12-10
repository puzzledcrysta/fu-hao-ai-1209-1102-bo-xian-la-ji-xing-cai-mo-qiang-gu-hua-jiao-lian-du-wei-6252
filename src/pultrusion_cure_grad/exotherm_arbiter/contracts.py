"""Data contracts for exothermic peak anomaly detection and cavity weight gating."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ExothermThresholds:
    """Safety gating bounds derived from a pinned DiePolicyRevision."""

    policy_version: int
    baseline_temp_c: float
    exotherm_ceiling_c: float
    soft_temp_margin_c: float = 12.0
    pressure_ceiling_bar: float = 45.0
    soft_pressure_margin_bar: float = 6.0
    viscosity_ceiling_cp: float = 2800.0
    max_zscore_excursion: float = 5.5
    min_soft_weight: float = 0.25


@dataclass(frozen=True, slots=True)
class SampleWeightDecision:
    """Order-invariant and batch-size-invariant reliability multiplier for one sample."""

    pull_id: str
    cavity_code: str
    weight_factor: float
    status: str
    reason: str
    die_temp_c: float
    die_pressure_bar: float
    recorded_epoch: int


@dataclass(frozen=True, slots=True)
class CavityExothermDecision:
    """Aggregated cavity-level exothermic peak verdict across one or more slices."""

    cavity_code: str
    sample_count: int
    downweighted_count: int
    quarantined_count: int
    peak_temp_c: float
    peak_pressure_bar: float
    min_weight_factor: float
    status: str
    reason: str
    latest_epoch: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ArbiterVerdict:
    """Complete arbitration output for a slice or merged multi-slice pull-run."""

    policy_version: int
    sample_weights: dict[str, float]
    sample_decisions: tuple[SampleWeightDecision, ...]
    cavity_decisions: dict[str, CavityExothermDecision]
    quarantined_sample_count: int
    downweighted_sample_count: int
