"""Pre/post-update numerical reconciliation, parity diffing, and drift hold-queue management."""

from __future__ import annotations

import math
import time
from typing import Any

from pultrusion_cure_grad.cure_step.contracts import CureRunOutcome
from pultrusion_cure_grad.die_fold.contracts import FoldReductionResult
from pultrusion_cure_grad.mold_journal.contracts import RetractionResult
from pultrusion_cure_grad.mold_journal.service import MoldJournalStore

from .contracts import AuditDiscrepancy, HoldQueueItem, ReconciliationReport


def compare_reductions(
    baseline: FoldReductionResult,
    candidate: FoldReductionResult,
    baseline_label: str = "baseline",
    candidate_label: str = "candidate",
    tolerance: float = 1e-12,
) -> AuditDiscrepancy:
    """Compare two finalized FoldReductionResult instances across all gradient and mass fields."""
    max_gw = max((abs(a - b) for a, b in zip(baseline.grad_weights, candidate.grad_weights)), default=0.0)
    gb_diff = abs(baseline.grad_bias - candidate.grad_bias)
    loss_diff = abs(baseline.loss - candidate.loss)
    mass_diff = abs(baseline.effective_mass - candidate.effective_mass)
    overall = max(max_gw, gb_diff, loss_diff, mass_diff)
    return AuditDiscrepancy(
        baseline_label, candidate_label, 0.0, 0.0, max_gw, gb_diff,
        loss_diff, mass_diff, overall, tolerance, overall <= tolerance,
    )


def compare_outcomes(
    baseline: CureRunOutcome,
    candidate: CureRunOutcome,
    baseline_label: str = "single_record",
    candidate_label: str = "candidate",
    tolerance: float = 1e-12,
) -> AuditDiscrepancy:
    """Compare full pre/post parameter updates and gradients between two CureRunOutcomes."""
    max_w = max((abs(a - b) for a, b in zip(baseline.post_snapshot.weights, candidate.post_snapshot.weights)), default=0.0)
    b_diff = abs(baseline.post_snapshot.bias - candidate.post_snapshot.bias)
    max_gw = max((abs(a - b) for a, b in zip(baseline.reduction.grad_weights, candidate.reduction.grad_weights)), default=0.0)
    gb_diff = abs(baseline.reduction.grad_bias - candidate.reduction.grad_bias)
    loss_diff = abs(baseline.reduction.loss - candidate.reduction.loss)
    mass_diff = abs(baseline.reduction.effective_mass - candidate.reduction.effective_mass)
    overall = max(max_w, b_diff, max_gw, gb_diff, loss_diff, mass_diff)
    return AuditDiscrepancy(
        baseline_label, candidate_label, max_w, b_diff, max_gw, gb_diff,
        loss_diff, mass_diff, overall, tolerance, overall <= tolerance,
    )


class CureAuditService:
    """Audits committed cure updates against arithmetic expectations and manages held runs."""

    def __init__(
        self,
        journal: MoldJournalStore,
        param_tolerance: float = 1e-12,
        max_quarantine_ratio: float = 0.35,
    ) -> None:
        self.journal = journal
        self.param_tolerance = param_tolerance
        self.max_quarantine_ratio = max_quarantine_ratio
        self._reports: list[ReconciliationReport] = []
        self._hold_queue: dict[str, HoldQueueItem] = {}
        self._lineage: Any | None = None

    def attach_lineage(self, coordinator: Any) -> None:
        """Attach the lineage replay coordinator so retractions preserve qualified batches."""
        self._lineage = coordinator

    def _get_lineage_coordinator(self) -> Any:
        if self._lineage is None:
            from pultrusion_cure_grad.lineage_replay.service import LineageReplayCoordinator

            self._lineage = LineageReplayCoordinator(journal=self.journal, audit=self)
        return self._lineage

    def reconcile_outcome(
        self,
        outcome: CureRunOutcome,
        reference_outcome: CureRunOutcome | None = None,
        lineage_version: int = 0,
    ) -> ReconciliationReport:
        """Verify committed journal snapshot matches expected gradient step and quarantine limits."""
        now = int(time.time())
        notes: list[str] = []
        pre, post, step = outcome.pre_snapshot, outcome.post_snapshot, outcome.step_update

        expected_w = tuple(ow - step.learning_rate * g for ow, g in zip(pre.weights, step.clipped_grad_weights))
        expected_b = pre.bias - step.learning_rate * step.clipped_grad_bias
        persisted_post = post
        try:
            persisted_post = self.journal.get_snapshot(post.snapshot_version)
        except KeyError:
            notes.append("dry_run_unpersisted_snapshot")

        w_diff = max((abs(ew - pw) for ew, pw in zip(expected_w, persisted_post.weights)), default=0.0)
        expected_vs_committed = max(w_diff, abs(expected_b - persisted_post.bias))

        all_finite = (
            all(math.isfinite(w) for w in persisted_post.weights)
            and math.isfinite(persisted_post.bias)
            and math.isfinite(outcome.reduction.loss)
        )
        if not all_finite:
            notes.append("non_finite_parameter_detected")
        if expected_vs_committed > self.param_tolerance:
            notes.append(f"parameter_alignment_drift:{expected_vs_committed:.3e}")

        if reference_outcome is not None:
            ref_diff = compare_outcomes(reference_outcome, outcome, "reference", outcome.run_token, self.param_tolerance)
            expected_vs_committed = max(expected_vs_committed, ref_diff.max_overall_diff)
            if not ref_diff.within_tolerance:
                notes.append(f"reference_parity_drift:{ref_diff.max_overall_diff:.3e}")

        active_n = outcome.reduction.active_count
        quar_n = outcome.norm_quarantined_count + outcome.verdict.quarantined_sample_count
        denom = active_n + quar_n
        quar_ratio = (quar_n / denom) if denom > 0 else 0.0
        if quar_ratio > self.max_quarantine_ratio:
            notes.append(f"high_quarantine_ratio:{quar_ratio:.3f}")
        if active_n == 0 and quar_n > 0:
            notes.append("all_samples_quarantined")

        passed = all_finite and expected_vs_committed <= self.param_tolerance and quar_ratio <= self.max_quarantine_ratio
        held = not passed
        if held:
            self._hold_queue[outcome.run_token] = HoldQueueItem(
                outcome.run_token, outcome.policy_version, post.snapshot_version,
                ";".join(notes) if notes else "audit_threshold_exceeded",
                expected_vs_committed, quar_ratio, now, False,
            )

        report = ReconciliationReport(
            outcome.run_token, outcome.policy_version, pre.snapshot_version, post.snapshot_version,
            expected_vs_committed, step.weight_delta_l2, active_n, quar_n, quar_ratio,
            passed, held, tuple(notes), now, lineage_version,
        )
        self._reports.append(report)
        return report

    def retract_and_resolve(self, run_token: str, reason: str = "audit_retraction") -> Any:
        """Retract a committed pull-run with lineage-preserving replay and resolve its hold.

        The attached :class:`LineageReplayCoordinator` rebuilds the effective chain so
        later qualified batches survive an early retraction; when no coordinator is
        attached the legacy journal head-rewind path is used.
        """
        coordinator = self._get_lineage_coordinator()
        result = coordinator.retract(run_token=run_token, reason=reason)
        retraction = getattr(result, "retraction", result)
        existing = self._hold_queue.get(run_token)
        if existing is not None:
            self._hold_queue[run_token] = HoldQueueItem(
                existing.run_token, existing.policy_version, existing.snapshot_version,
                existing.reason, existing.max_discrepancy, existing.quarantine_ratio,
                existing.created_epoch, True, f"retracted:{reason}",
            )
        return result

    def resolve_hold(self, run_token: str, note: str = "operator_approved") -> HoldQueueItem:
        """Manually resolve an item on the audit hold queue without retraction."""
        item = self._hold_queue.get(run_token)
        if item is None:
            raise KeyError(f"Hold queue item for run_token={run_token} not found")
        updated = HoldQueueItem(
            item.run_token, item.policy_version, item.snapshot_version, item.reason,
            item.max_discrepancy, item.quarantine_ratio, item.created_epoch, True, note,
        )
        self._hold_queue[run_token] = updated
        return updated

    def list_reports(self, limit: int = 50) -> list[ReconciliationReport]:
        return list(reversed(self._reports[-limit:]))

    def list_hold_queue(self, unresolved_only: bool = False) -> list[HoldQueueItem]:
        items = [i for i in self._hold_queue.values() if not unresolved_only or not i.resolved]
        return sorted(items, key=lambda i: (i.created_epoch, i.run_token), reverse=True)

    def summary(self) -> dict[str, object]:
        unresolved = [i for i in self._hold_queue.values() if not i.resolved]
        passed_count = sum(1 for r in self._reports if r.passed)
        lineage_head = self.journal.get_lineage_head()
        return {
            "total_reports": len(self._reports),
            "passed_reports": passed_count,
            "held_reports": len(self._reports) - passed_count,
            "unresolved_hold_count": len(unresolved),
            "lineage_version": lineage_head.lineage_version,
            "lineage_alarm_version": lineage_head.alarm_version,
            "lineage_reconcile_version": lineage_head.reconcile_version,
            "lineage_sequence": [
                {"run_token": token, "generation": generation}
                for token, generation in lineage_head.sequence
            ],
            "reports": [r.to_dict() for r in self.list_reports(limit=25)],
            "hold_queue": [h.to_dict() for h in self.list_hold_queue(unresolved_only=False)],
        }
