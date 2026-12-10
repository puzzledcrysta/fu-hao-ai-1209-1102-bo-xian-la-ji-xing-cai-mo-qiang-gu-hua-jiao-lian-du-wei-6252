"""Data contracts for five-mode parity verification, fault replay, and benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from pultrusion_cure_grad.cure_audit.contracts import AuditDiscrepancy


@dataclass(frozen=True, slots=True)
class FiveModeParityReport:
    """Result of comparing five batching/sharding/shuffle modes against single-record truth."""

    sample_count: int
    micro_batch_size: int
    policy_version: int
    tolerance: float
    all_passed: bool
    max_discrepancy: float
    baseline_loss: float
    baseline_effective_mass: float
    baseline_weights: tuple[float, ...]
    baseline_bias: float
    comparisons: tuple[AuditDiscrepancy, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["baseline_weights"] = list(self.baseline_weights)
        data["comparisons"] = [c.to_dict() for c in self.comparisons]
        return data


@dataclass(frozen=True, slots=True)
class ConcurrentFlipReport:
    """Result of concurrent policy flip, snapshot conflict, retraction, and rollback replay."""

    policy_flip_rejected: bool
    policy_flip_clean_state: bool
    snapshot_conflict_rejected: bool
    snapshot_conflict_clean_state: bool
    retraction_restored_head: bool
    rollback_policy_isolated: bool
    all_passed: bool
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LinearScaleBenchReport:
    """Linear-time throughput and bounded-memory tracemalloc benchmark report."""

    items: int
    batches: int
    batch_size: int
    elapsed_ms: float
    half_items_elapsed_ms: float
    scaling_ratio: float
    items_per_sec: float
    peak_memory_kib: float
    final_loss: float
    active_count: int
    linear_bounded_pass: bool

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["elapsed_ms"] = round(self.elapsed_ms, 3)
        data["half_items_elapsed_ms"] = round(self.half_items_elapsed_ms, 3)
        data["scaling_ratio"] = round(self.scaling_ratio, 3)
        data["items_per_sec"] = round(self.items_per_sec, 2)
        data["peak_memory_kib"] = round(self.peak_memory_kib, 2)
        data["final_loss"] = round(self.final_loss, 6)
        return data


@dataclass(frozen=True, slots=True)
class ContinuousRetractionBenchReport:
    """Latency, peak-memory and parity baseline for consecutive early-batch retractions."""

    batch_count: int
    samples_per_batch: int
    retract_count: int
    total_elapsed_ms: float
    max_retract_ms: float
    avg_retract_ms: float
    per_retract_ms: tuple[float, ...]
    peak_memory_kib: float
    latency_baseline_ms: float
    memory_baseline_kib: float
    final_max_parity_diff: float
    latency_pass: bool
    memory_pass: bool
    parity_pass: bool
    all_passed: bool
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["total_elapsed_ms"] = round(self.total_elapsed_ms, 3)
        data["max_retract_ms"] = round(self.max_retract_ms, 3)
        data["avg_retract_ms"] = round(self.avg_retract_ms, 3)
        data["per_retract_ms"] = [round(v, 3) for v in self.per_retract_ms]
        data["peak_memory_kib"] = round(self.peak_memory_kib, 2)
        data["final_max_parity_diff"] = f"{self.final_max_parity_diff:.3e}"
        return data
