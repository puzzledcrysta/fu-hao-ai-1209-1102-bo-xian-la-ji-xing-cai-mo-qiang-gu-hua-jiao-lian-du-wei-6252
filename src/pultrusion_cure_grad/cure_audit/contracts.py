"""Data contracts for pre/post-update cure reconciliation and drift hold queue."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class AuditDiscrepancy:
    """Numerical parity discrepancy metrics between two cure optimization outcomes."""

    baseline_label: str
    candidate_label: str
    max_weight_diff: float
    bias_diff: float
    max_grad_weight_diff: float
    grad_bias_diff: float
    loss_diff: float
    effective_mass_diff: float
    max_overall_diff: float
    tolerance: float
    within_tolerance: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class HoldQueueItem:
    """Drifted or anomaly-heavy pull-run placed on audit hold pending review or retraction."""

    run_token: str
    policy_version: int
    snapshot_version: int
    reason: str
    max_discrepancy: float
    quarantine_ratio: float
    created_epoch: int
    resolved: bool = False
    resolution_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ReconciliationReport:
    """Pre/post-update numerical alignment audit report for one committed pull-run."""

    run_token: str
    policy_version: int
    pre_snapshot_version: int
    post_snapshot_version: int
    expected_vs_committed_diff: float
    weight_delta_l2: float
    active_count: int
    quarantined_count: int
    quarantine_ratio: float
    passed: bool
    held: bool
    notes: tuple[str, ...]
    created_epoch: int
    lineage_version: int = 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["notes"] = list(self.notes)
        return data
