"""Contracts for lineage-preserving retraction replay and same-number batch replacement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pultrusion_cure_grad.cure_audit.contracts import ReconciliationReport
from pultrusion_cure_grad.cure_step.contracts import CureRunOutcome
from pultrusion_cure_grad.mold_journal.contracts import RetractionResult


class LineageReplayError(RuntimeError):
    """Base class for lineage replay / replacement failures."""


class LineagePayloadMissingError(LineageReplayError):
    """Raised when an effective batch has no persisted replay slices."""


@dataclass(frozen=True, slots=True)
class LineageStepPlan:
    """Computed (not yet persisted) canonical step for one effective batch generation."""

    run_token: str
    generation: int
    seq_position: int
    outcome: CureRunOutcome


@dataclass(frozen=True, slots=True)
class LineageRebuildReport:
    """Outcome of one full effective-lineage rebuild with same-version watermarks."""

    lineage_version: int
    reason: str
    sequence: tuple[tuple[str, int], ...]
    replayed_tokens: tuple[str, ...]
    tip_snapshot_version: int
    anchor_snapshot_version: int
    alarm_records: int
    duration_ms: float
    recomputed_steps: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "lineage_version": self.lineage_version,
            "reason": self.reason,
            "sequence": [{"run_token": token, "generation": gen} for token, gen in self.sequence],
            "replayed_tokens": list(self.replayed_tokens),
            "tip_snapshot_version": self.tip_snapshot_version,
            "anchor_snapshot_version": self.anchor_snapshot_version,
            "alarm_records": self.alarm_records,
            "recomputed_steps": self.recomputed_steps,
            "duration_ms": round(self.duration_ms, 3),
        }


@dataclass(frozen=True, slots=True)
class LineageRetractionResult:
    """Rich retraction result that remains compatible with ``RetractionResult`` readers."""

    retraction: RetractionResult
    already_retracted: bool
    lineage_version: int
    rebuilt: bool
    report: LineageRebuildReport | None
    lineage_view: dict[str, Any]

    @property
    def run_token(self) -> str:
        return self.retraction.run_token

    @property
    def restored_snapshot(self) -> Any:
        return self.retraction.restored_snapshot

    @property
    def retracted_commit(self) -> Any:
        return self.retraction.retracted_commit

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_token": self.run_token,
            "already_retracted": self.already_retracted,
            "lineage_version": self.lineage_version,
            "rebuilt": self.rebuilt,
            "restored_snapshot": self.restored_snapshot.to_dict(),
            "retracted_commit": self.retracted_commit.to_dict(),
            "rebuild": self.report.to_dict() if self.report is not None else None,
            "lineage": self.lineage_view,
        }


@dataclass(frozen=True, slots=True)
class LineageSubmitResult:
    """Result of a normal submit, same-number retest replacement, or idempotent retry."""

    outcome: CureRunOutcome
    reconciliation: ReconciliationReport | None
    lineage_version: int
    idempotent_replay: bool
    rebuilt: bool
    report: LineageRebuildReport | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome.to_dict(),
            "reconciliation": self.reconciliation.to_dict() if self.reconciliation is not None else None,
            "lineage_version": self.lineage_version,
            "idempotent_replay": self.idempotent_replay,
            "rebuilt": self.rebuilt,
            "rebuild": self.report.to_dict() if self.report is not None else None,
        }
