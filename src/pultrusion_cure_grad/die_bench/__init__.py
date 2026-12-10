"""Public facade for the die_bench parity verifier, fault replay, and benchmarks."""

from .contracts import (
    ConcurrentFlipReport,
    ContinuousRetractionBenchReport,
    FiveModeParityReport,
    LinearScaleBenchReport,
)
from .service import (
    generate_pultrusion_samples,
    run_concurrent_flip_replay,
    run_continuous_retraction_benchmark,
    run_consecutive_retraction_benchmark,
    run_five_mode_parity_check,
    run_linear_scale_benchmark,
    run_retraction_replay_benchmark,
)

__all__ = [
    "ConcurrentFlipReport",
    "ContinuousRetractionBenchReport",
    "FiveModeParityReport",
    "LinearScaleBenchReport",
    "generate_pultrusion_samples",
    "run_concurrent_flip_replay",
    "run_continuous_retraction_benchmark",
    "run_consecutive_retraction_benchmark",
    "run_five_mode_parity_check",
    "run_linear_scale_benchmark",
    "run_retraction_replay_benchmark",
]
