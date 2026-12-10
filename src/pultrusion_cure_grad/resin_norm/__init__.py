"""Public facade for the resin_norm version-pinned feature standardization subpackage."""

from .contracts import (
    FEATURE_NAMES,
    NormBatchResult,
    NormalizationStats,
    NormalizedCavityVector,
    QuarantinedSample,
)
from .service import (
    ResinNormalizer,
    fit_shift_invariant_stats,
    validate_cavity_sample,
)

__all__ = [
    "FEATURE_NAMES",
    "NormBatchResult",
    "NormalizationStats",
    "NormalizedCavityVector",
    "QuarantinedSample",
    "ResinNormalizer",
    "fit_shift_invariant_stats",
    "validate_cavity_sample",
]
