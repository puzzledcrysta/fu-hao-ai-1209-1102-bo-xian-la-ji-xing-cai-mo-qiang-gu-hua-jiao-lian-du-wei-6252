"""Unit tests for cure_audit pre/post reconciliation, hold queue, and retraction isolation."""

from __future__ import annotations

import unittest

from pultrusion_cure_grad.cavity_feed import FeedPolicy
from pultrusion_cure_grad.cure_audit import (
    CureAuditService,
    compare_outcomes,
    compare_reductions,
)
from pultrusion_cure_grad.cure_step import CureStepScheduler
from pultrusion_cure_grad.die_bench import generate_pultrusion_samples
from pultrusion_cure_grad.mold_journal import MoldJournalStore
from pultrusion_cure_grad.resin_norm import ResinNormalizer


class TestCureAudit(unittest.TestCase):
    def test_late_retraction_and_rollback_isolation(self) -> None:
        samples_v1 = generate_pultrusion_samples(count=20, seed=11)
        samples_v2 = generate_pultrusion_samples(count=20, seed=22)
        journal = MoldJournalStore(":memory:")
        try:
            scheduler = CureStepScheduler(journal)
            audit = CureAuditService(journal)

            # Commit run 1 under policy v1
            out1 = scheduler.run_samples("run-v1-good", samples_v1, mode="micro_batch", commit=True)
            rep1 = audit.reconcile_outcome(out1)
            self.assertTrue(rep1.passed)
            snap_after_v1 = journal.get_latest_snapshot()

            # Publish policy v2 and commit a late batch with high anomaly ratio -> placed on hold
            ResinNormalizer.calibrate_and_publish(journal, samples_v2, expected_active_version=1)
            bad_late = generate_pultrusion_samples(count=12, seed=33, inject_exotherm_every=2)
            out_late = scheduler.run_samples("run-v2-late", bad_late, mode="micro_batch", commit=True)
            rep_late = audit.reconcile_outcome(out_late)
            self.assertTrue(rep_late.held)
            self.assertEqual(len(audit.list_hold_queue(unresolved_only=True)), 1)

            # Retract late batch and roll back policy to v1
            retract = audit.retract_and_resolve("run-v2-late", reason="late_exotherm_retract")
            self.assertEqual(retract.restored_snapshot.snapshot_version, snap_after_v1.snapshot_version)
            self.assertEqual(journal.get_latest_snapshot().weights, snap_after_v1.weights)
            self.assertEqual(len(audit.list_hold_queue(unresolved_only=True)), 0)

            rolled = journal.rollback_policy_version(1)
            self.assertEqual(rolled.policy_version, 1)
            # Subsequent commit starts cleanly from restored v1 snapshot under v1 policy
            out_after = scheduler.run_samples("run-v1-next", samples_v1[:10], mode="full_batch", commit=True)
            self.assertEqual(out_after.pre_snapshot.snapshot_version, snap_after_v1.snapshot_version)
            self.assertEqual(out_after.policy_version, 1)
        finally:
            journal.close()

    def test_reconcile_passes_for_clean_committed_run(self) -> None:
        samples = generate_pultrusion_samples(count=24, seed=102)
        journal = MoldJournalStore(":memory:")
        try:
            scheduler = CureStepScheduler(journal)
            audit = CureAuditService(journal)
            out = scheduler.run_samples("audit-clean", samples, mode="micro_batch", commit=True)
            report = audit.reconcile_outcome(out)
            self.assertTrue(report.passed)
            self.assertFalse(report.held)
            self.assertLessEqual(report.expected_vs_committed_diff, 1e-12)
        finally:
            journal.close()

    def test_high_quarantine_ratio_enqueues_hold_item(self) -> None:
        samples = generate_pultrusion_samples(count=10, seed=103, inject_sentinel_every=2)
        journal = MoldJournalStore(":memory:")
        try:
            scheduler = CureStepScheduler(journal)
            audit = CureAuditService(journal, max_quarantine_ratio=0.30)
            out = scheduler.run_samples("audit-noisy", samples, mode="full_batch", commit=True)
            report = audit.reconcile_outcome(out)
            self.assertFalse(report.passed)
            self.assertTrue(report.held)
            holds = audit.list_hold_queue(unresolved_only=True)
            self.assertEqual(len(holds), 1)
            self.assertEqual(holds[0].run_token, "audit-noisy")
        finally:
            journal.close()

    def test_manual_resolve_hold_marks_item_resolved(self) -> None:
        samples = generate_pultrusion_samples(count=10, seed=104, inject_sentinel_every=2)
        journal = MoldJournalStore(":memory:")
        try:
            scheduler = CureStepScheduler(journal)
            audit = CureAuditService(journal, max_quarantine_ratio=0.25)
            out = scheduler.run_samples("audit-hold-res", samples, mode="full_batch", commit=True)
            audit.reconcile_outcome(out)
            resolved = audit.resolve_hold("audit-hold-res", note="verified_by_process_engineer")
            self.assertTrue(resolved.resolved)
            self.assertEqual(len(audit.list_hold_queue(unresolved_only=True)), 0)
            with self.assertRaises(KeyError):
                audit.resolve_hold("missing-token")
        finally:
            journal.close()

    def test_compare_outcomes_and_reductions_zero_diff_on_modes(self) -> None:
        samples = generate_pultrusion_samples(count=20, seed=105)
        journal = MoldJournalStore(":memory:")
        try:
            scheduler = CureStepScheduler(journal)
            o1 = scheduler.run_samples("c-1", samples, mode="single_record", commit=False)
            o2 = scheduler.run_samples(
                "c-2",
                samples,
                mode="cavity_sharded",
                feed_policy=FeedPolicy(micro_batch_size=3, pad_to_fixed_width=True),
                commit=False,
            )
            diff_out = compare_outcomes(o1, o2, baseline_label="single", candidate_label="sharded")
            diff_red = compare_reductions(o1.reduction, o2.reduction)
            self.assertTrue(diff_out.within_tolerance)
            self.assertEqual(diff_out.max_overall_diff, 0.0)
            self.assertTrue(diff_red.within_tolerance)
            self.assertEqual(diff_red.max_overall_diff, 0.0)
        finally:
            journal.close()

    def test_summary_aggregates_passed_and_held_counts(self) -> None:
        clean = generate_pultrusion_samples(count=12, seed=106)
        noisy = generate_pultrusion_samples(count=12, seed=107, inject_exotherm_every=2)
        journal = MoldJournalStore(":memory:")
        try:
            scheduler = CureStepScheduler(journal)
            audit = CureAuditService(journal, max_quarantine_ratio=0.30)
            audit.reconcile_outcome(scheduler.run_samples("sum-1", clean, mode="full_batch", commit=True))
            audit.reconcile_outcome(scheduler.run_samples("sum-2", noisy, mode="full_batch", commit=True))
            snap = audit.summary()
            self.assertEqual(snap["total_reports"], 2)
            self.assertEqual(snap["passed_reports"], 1)
            self.assertEqual(snap["held_reports"], 1)
            self.assertEqual(snap["unresolved_hold_count"], 1)
        finally:
            journal.close()


if __name__ == "__main__":
    unittest.main()
