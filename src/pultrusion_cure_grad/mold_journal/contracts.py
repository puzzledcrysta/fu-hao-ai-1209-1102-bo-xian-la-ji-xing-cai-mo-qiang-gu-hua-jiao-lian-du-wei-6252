"""Data contracts and exceptions for the SQLite WAL mold_journal ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class OptimisticLockError(RuntimeError):
    """Raised when a commit or policy mutation fails version compare-and-swap."""


class PolicyVersionMismatchError(RuntimeError):
    """Raised when a run attempts to commit under a stale or inactive policy version."""


@dataclass(frozen=True, slots=True)
class DiePolicyRevision:
    """Versioned resin normalization and cure-step safety policy stored in SQLite."""

    policy_version: int
    feature_means: tuple[float, ...]
    feature_stds: tuple[float, ...]
    exotherm_ceiling_c: float
    pressure_ceiling_bar: float
    viscosity_ceiling_cp: float
    max_grad_norm: float
    base_lr: float
    decay_rate: float
    l2_lambda: float
    is_active: bool = True
    lock_version: int = 1
    note: str = ""
    created_epoch: int = 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["feature_means"] = list(self.feature_means)
        data["feature_stds"] = list(self.feature_stds)
        return data


@dataclass(frozen=True, slots=True)
class CureModelSnapshot:
    """Immutable snapshot of crosslinking regression parameters at a committed version."""

    snapshot_version: int
    policy_version: int
    step_index: int
    weights: tuple[float, ...]
    bias: float
    last_loss: float
    effective_mass: float
    parent_version: int
    created_epoch: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True, slots=True)
class PullCommitRecord:
    """Idempotent commit log entry linking a pull-run token to pre/post model snapshots."""

    run_token: str
    payload_digest: str
    policy_version: int
    pre_snapshot_version: int
    post_snapshot_version: int
    active_count: int
    quarantined_count: int
    retracted: bool
    retract_reason: str
    created_epoch: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class QuarantinedCavityRecord:
    """Persisted record of an anomalous cavity down-weighted or quarantined during a run."""

    run_token: str
    cavity_code: str
    peak_temp_c: float
    peak_pressure_bar: float
    weight_factor: float
    reason: str
    recorded_epoch: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RetractionResult:
    """Outcome of a late-batch retraction or policy rollback operation."""

    run_token: str
    restored_snapshot: CureModelSnapshot
    retracted_commit: PullCommitRecord
    already_retracted: bool = False
