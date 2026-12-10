"""Public facade for the die_bench parity verifier, fault replay, and linear benchmark."""

from .contracts import (
    ConcurrentFlipReport,
    FiveModeParityReport,
    LinearScaleBenchReport,
)
from .service import (
    generate_pultrusion_samples,
    run_concurrent_flip_replay,
    run_five_mode_parity_check,
    run_linear_scale_benchmark,
)

__all__ = [
    "ConcurrentFlipReport",
    "FiveModeParityReport",
    "LinearScaleBenchReport",
    "generate_pultrusion_samples",
    "run_concurrent_flip_replay",
    "run_five_mode_parity_check",
    "run_linear_scale_benchmark",
]
