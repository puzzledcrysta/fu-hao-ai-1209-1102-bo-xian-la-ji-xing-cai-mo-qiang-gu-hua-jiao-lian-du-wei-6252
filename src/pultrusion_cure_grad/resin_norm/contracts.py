"""Data contracts for shift-invariant resin cure feature standardization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "pull_speed_mpm",
    "die_temp_c",
    "resin_viscosity_cp",
    "catalyst_pct",
    "fiber_volume_frac",
    "die_pressure_bar",
)

SENTINEL_VALUES: frozenset[float] = frozenset({-999.0, -9999.0, -999.9, -99.99})


@dataclass(frozen=True, slots=True)
class NormalizationStats:
    """Shift-invariant channel mean and standard deviation fitted over active samples."""

    means: tuple[float, ...]
    stds: tuple[float, ...]
    anchors: tuple[float, ...]
    sample_count: int
    zero_variance_channels: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "means": list(self.means),
            "stds": list(self.stds),
            "anchors": list(self.anchors),
            "sample_count": self.sample_count,
            "zero_variance_channels": list(self.zero_variance_channels),
        }


@dataclass(frozen=True, slots=True)
class NormalizedCavityVector:
    """Standardized 6-feature cure telemetry vector ready for gradient reduction."""

    pull_id: str
    cavity_code: str
    features: tuple[float, ...]
    target_crosslink_pct: float
    sample_mass_g: float
    die_temp_c: float
    die_pressure_bar: float
    resin_viscosity_cp: float
    policy_version: int
    active: bool
    recorded_epoch: int


@dataclass(frozen=True, slots=True)
class QuarantinedSample:
    """Telemetry sample rejected during normalization due to sentinel or non-finite values."""

    pull_id: str
    cavity_code: str
    reason: str
    recorded_epoch: int


@dataclass(frozen=True, slots=True)
class NormBatchResult:
    """Result of normalizing a micro-batch slice under a pinned DiePolicyRevision."""

    policy_version: int
    vectors: tuple[NormalizedCavityVector, ...]
    quarantined: tuple[QuarantinedSample, ...]
    active_count: int
    padded_count: int
    quarantined_count: int
