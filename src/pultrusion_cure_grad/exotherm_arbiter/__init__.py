"""Public facade for the exotherm_arbiter cavity thermal anomaly gating subpackage."""

from .contracts import (
    ArbiterVerdict,
    CavityExothermDecision,
    ExothermThresholds,
    SampleWeightDecision,
)
from .service import (
    ExothermArbiter,
    merge_arbiter_verdicts,
    thresholds_from_policy,
)

__all__ = [
    "ArbiterVerdict",
    "CavityExothermDecision",
    "ExothermArbiter",
    "ExothermThresholds",
    "SampleWeightDecision",
    "merge_arbiter_verdicts",
    "thresholds_from_policy",
]
