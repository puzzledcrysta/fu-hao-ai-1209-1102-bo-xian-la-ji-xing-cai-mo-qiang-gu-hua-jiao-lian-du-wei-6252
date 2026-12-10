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


@dataclass(frozen=True, slots=True)
class LineageHeadState:
    """Single-row authoritative version watermark for the online lineage.

    ``lineage_version`` is bumped on every effective-lineage mutation; the
    snapshot head, current alarm set and reconciliation watermark all share it
    so readers can observe one same-version online state.
    """

    lineage_version: int
    effective_head_snapshot_version: int
    alarm_version: int
    reconcile_version: int
    sequence: tuple[tuple[str, int], ...]
    updated_epoch: int


@dataclass(frozen=True, slots=True)
class LineageBatchState:
    """Per-generation state of one logical batch (stable ``run_token``)."""

    run_token: str
    generation: int
    seq_position: int
    status: str
    payload_digest: str
    policy_version: int
    original_pre_version: int
    original_post_version: int
    lineage_version: int
    updated_epoch: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LineageStepDraft:
    """One recomputed canonical chain step persisted inside a lineage rebuild."""

    run_token: str
    generation: int
    seq_position: int
    payload_digest: str
    policy_version: int
    step_index: int
    weights: tuple[float, ...]
    bias: float
    last_loss: float
    effective_mass: float
    active_count: int
    quarantined_count: int
    cavity_records: tuple[QuarantinedCavityRecord, ...] = ()


@dataclass(frozen=True, slots=True)
class LineageRebuildDraft:
    """Atomic lineage rebuild plan: new effective sequence plus recomputed steps."""

    reason: str
    steps: tuple[LineageStepDraft, ...]
    sequence: tuple[tuple[str, int], ...]
    expected_lineage_version: int | None = None
    anchor_snapshot_version: int = 1
    retired_states: tuple[tuple[str, int], ...] = ()
    superseded_states: tuple[tuple[str, int], ...] = ()
    retract_commit_tokens: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LineageRebuildOutcome:
    """Versions produced by one atomic lineage rebuild transaction."""

    lineage_version: int
    tip_snapshot_version: int
    step_versions: tuple[tuple[int, int], ...]
    alarm_count: int
