"""Public facade for the cure_step micro-batch accumulation scheduler and updater."""

from .contracts import (
    CureRunOutcome,
    StepConfig,
    StepUpdateResult,
)
from .service import (
    CureStepScheduler,
    apply_clipped_step,
    compute_decayed_lr,
)

__all__ = [
    "CureRunOutcome",
    "CureStepScheduler",
    "StepConfig",
    "StepUpdateResult",
    "apply_clipped_step",
    "compute_decayed_lr",
]
