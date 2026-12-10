"""Public facade for the die_fold deterministic multi-cavity gradient reducer."""

from .contracts import (
    FEATURE_COUNT,
    FoldAccumulatorState,
    FoldReductionResult,
    KineticWeights,
)
from .service import (
    DieFoldReducer,
    FoldAccumulator,
    merge_accumulators,
    predict_crosslink_pct,
)

__all__ = [
    "DieFoldReducer",
    "FEATURE_COUNT",
    "FoldAccumulator",
    "FoldAccumulatorState",
    "FoldReductionResult",
    "KineticWeights",
    "merge_accumulators",
    "predict_crosslink_pct",
]
