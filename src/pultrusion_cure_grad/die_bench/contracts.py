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
