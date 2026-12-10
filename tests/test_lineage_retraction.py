"""Acceptance tests for lineage-preserving retraction, same-number retest submission,
same-version snapshot/alarm/reconciliation alignment, concurrency, and retraction baselines.

These tests encode the production incident described in the task:
an inaccurate early batch was withdrawn and the naive head rewind also discarded the
later qualified batches; the same batch number was used to submit retest values while
the API still pointed at the voided snapshot and cavity alarms were stale.
"""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from concurrent.futures import ThreadPoolExecutor

from pultrusion_cure_grad.cli import main as cli_main
from pultrusion_cure_grad.cavity_feed import FeedPolicy
from pultrusion_cure_grad.cure_audit import CureAuditService
from pultrusion_cure_grad.cure_step import CureStepScheduler
from pultrusion_cure_grad.die_bench import (
    generate_pultrusion_samples,
    run_continuous_retraction_benchmark,
)
from pultrusion_cure_grad.http_api import CureApiApp
from pultrusion_cure_grad.lineage_replay import LineageReplayCoordinator
from pultrusion_cure_grad.mold_journal import MoldJournalStore


FEED = FeedPolicy(micro_batch_size=6, pad_to_fixed_width=True, deduplicate_pull_ids=True)


def _batch(seed: int, count: int = 24, exo_every: int = 0, sentinel_every: int = 0):
    return generate_pultrusion_samples(
        count=count, seed=seed, inject_exotherm_every=exo_every,
        inject_sentinel_every=sentinel_every,
    )


def _reference_chain(specs, *, seeds=None):
    """Run batches as a clean fresh chain; return (journal, scheduler, final_snapshot, last_outcome)."""
    journal = MoldJournalStore(":memory:")
    scheduler = CureStepScheduler(journal)
    last = None
    for index, (token, samples) in enumerate(specs):
        seed = (seeds or {}).get(token, 5000 + index)
        last = scheduler.run_samples(token, samples, "micro_batch", FEED, seed=seed, commit=True)
    return journal, scheduler, journal.get_latest_snapshot(), last


class TestLineageRetractionScenario(unittest.TestCase):
    def setUp(self) -> None:
        # B1 is the inaccurate/exotherm-runaway batch; B2/B3 are qualified successors.
        self.bad_b1 = _batch(101, count=12, exo_every=2)
        self.good_b2 = _batch(202, count=24, exo_every=6)
        self.good_b3 = _batch(303, count=24)
        self.retest_b1 = _batch(999, count=12)
        self.seeds = {"B1": 11, "B2": 22, "B3": 33, "B1R": 777}

    def _build_app(self):
        journal = MoldJournalStore(":memory:")
        app = CureApiApp(journal)
        return journal, app

    def _post_run(self, app, token, samples, seed):
        status, payload = app.dispatch(
            "POST", "/api/cure/runs",
            body={
                "run_token": token, "mode": "micro_batch", "micro_batch_size": 6,
                "pad_to_fixed_width": True, "seed": seed,
                "samples": [s.to_dict() for s in samples],
            },
        )
        self.assertEqual(status, 200, payload)
        return payload

    def test_early_retraction_preserves_qualified_batches_exact_rerun_parity(self) -> None:
        journal = MoldJournalStore(":memory:")
        try:
            scheduler = CureStepScheduler(journal)
            coordinator = LineageReplayCoordinator(journal, scheduler=scheduler)
            coordinator.submit(run_token="B1", samples=self.bad_b1, feed_policy=FEED, seed=11)
            coordinator.submit(run_token="B2", samples=self.good_b2, feed_policy=FEED, seed=22)
            coordinator.submit(run_token="B3", samples=self.good_b3, feed_policy=FEED, seed=33)

            result = coordinator.retract("B1", reason="lab_crosslink_invalid")
            self.assertTrue(result.rebuilt)
            self.assertEqual(result.report.replayed_tokens, ("B2", "B3"))

            online = journal.get_latest_snapshot()
            ref_journal, _sched, ref_head, ref_last = _reference_chain(
                [("R-B2", self.good_b2), ("R-B3", self.good_b3)],
                seeds={"R-B2": 22, "R-B3": 33},
            )
            try:
                max_w = max(abs(a - b) for a, b in zip(online.weights, ref_head.weights))
                self.assertLessEqual(max_w, 1e-12)
                self.assertEqual(max_w, 0.0)  # exact deterministic replay
                self.assertLessEqual(abs(online.bias - ref_head.bias), 1e-12)
                self.assertLessEqual(abs(online.last_loss - ref_last.reduction.loss), 1e-12)
                # The retraction result's restored snapshot is the rebuilt online tip;
                # the common replay anchor (pre-B1 bootstrap) is recorded in the report.
                self.assertEqual(result.restored_snapshot.snapshot_version, online.snapshot_version)
                self.assertEqual(result.restored_snapshot.weights, online.weights)
                self.assertEqual(result.report.anchor_snapshot_version, 1)
                self.assertGreater(online.snapshot_version, 4)
                # Qualified batches are still represented in the canonical chain.
                tokens = [c.run_token for c in journal.list_canonical_commits()]
                self.assertEqual(tokens, ["B2", "B3"])
            finally:
                ref_journal.close()
        finally:
            journal.close()

    def test_http_retract_repoints_snapshot_and_refreshes_alarms_same_version(self) -> None:
        journal, app = self._build_app()
        try:
            self._post_run(app, "B1", self.bad_b1, 11)
            self._post_run(app, "B2", self.good_b2, 22)
            self._post_run(app, "B3", self.good_b3, 33)

            # B1's runaway cavities produced current alarms before retraction.
            before = app.dispatch("GET", "/api/cure/revisions")[1]
            self.assertIn("B1", {q["run_token"] for q in before["quarantined_cavities"]})

            status, ret = app.dispatch(
                "POST", "/api/cure/retract",
                body={"run_token": "B1", "reason": "lab_crosslink_invalid"},
            )
            self.assertEqual(status, 200, ret)
            self.assertTrue(ret["rebuilt"])
            self.assertEqual(
                ret["retraction"]["restored_snapshot"]["snapshot_version"],
                ret["lineage"]["latest_snapshot"]["snapshot_version"],
            )
            lv = ret["lineage_version"]

            # The API now points at the rebuilt tip, never at the voided B1 snapshot.
            status, health = app.dispatch("GET", "/healthz")
            self.assertEqual(status, 200)
            self.assertEqual(health["lineage_version"], lv)
            self.assertEqual(health["latest_snapshot_version"], health["lineage_snapshot_version"])

            status, revisions = app.dispatch("GET", "/api/cure/revisions")
            self.assertEqual(status, 200)
            self.assertEqual(revisions["latest_snapshot"]["snapshot_version"],
                             health["latest_snapshot_version"])
            current_tokens = {q["run_token"] for q in revisions["quarantined_cavities"]}
            self.assertNotIn("B1", current_tokens)
            self.assertIn("B2", current_tokens)  # qualified batch alarms survive

            status, lineage = app.dispatch("GET", "/api/cure/lineage")
            self.assertEqual(status, 200)
            view = lineage["lineage"]
            self.assertEqual(view["lineage_version"], lv)
            self.assertEqual(view["alarm_version"], lv)
            self.assertEqual(view["reconcile_version"], lv)
            self.assertEqual([item["run_token"] for item in view["sequence"]], ["B2", "B3"])
            # Superseded B1 alarm rows remain as audit history.
            history_b1 = journal.list_all_quarantined_cavity_rows("B1")
            self.assertTrue(history_b1)
            superseded_rows = journal._conn.execute(
                "SELECT COUNT(*) FROM quarantined_cavities WHERE run_token = 'B1' AND superseded = 1"
            ).fetchone()[0]
            self.assertGreaterEqual(superseded_rows, len(history_b1))
        finally:
            journal.close()

    def test_same_number_retest_takes_effect_and_matches_full_valid_rerun(self) -> None:
        journal, app = self._build_app()
        try:
            self._post_run(app, "B1", self.bad_b1, 11)
            self._post_run(app, "B2", self.good_b2, 22)
            self._post_run(app, "B3", self.good_b3, 33)
            s_ret, ret = app.dispatch("POST", "/api/cure/retract", body={"run_token": "B1"})
            self.assertEqual(s_ret, 200)

            # Operator补交复测值 using the ORIGINAL batch number B1.
            resub = self._post_run(app, "B1", self.retest_b1, 777)
            self.assertTrue(resub["rebuilt"])
            self.assertEqual(resub["outcome"]["commit_record"]["run_token"], "B1")
            self.assertGreaterEqual(resub["lineage_version"], 5)

            online = journal.get_latest_snapshot()
            ref_journal, _sched, ref_head, ref_last = _reference_chain(
                [("B1", self.retest_b1), ("B2", self.good_b2), ("B3", self.good_b3)],
                seeds={"B1": 777, "B2": 22, "B3": 33},
            )
            try:
                max_w = max(abs(a - b) for a, b in zip(online.weights, ref_head.weights))
                self.assertEqual(max_w, 0.0)
                self.assertLessEqual(abs(online.bias - ref_head.bias), 1e-12)
                self.assertLessEqual(abs(online.last_loss - ref_last.reduction.loss), 1e-12)
            finally:
                ref_journal.close()

            sequence = journal.get_lineage_head().sequence
            self.assertEqual(sequence[0], ("B1", 1))  # same number, new generation, same position
            self.assertEqual([t for t, _g in sequence], ["B1", "B2", "B3"])

            # Clean retest carries no runaway alarms; B2 alarms remain version-aligned.
            view = app.dispatch("GET", "/api/cure/lineage")[1]["lineage"]
            alarm_tokens = {q["run_token"] for q in view["current_alarms"]}
            self.assertNotIn("B1", alarm_tokens)
            self.assertEqual(view["lineage_version"], view["alarm_version"])
            self.assertEqual(view["alarm_version"], view["reconcile_version"])
        finally:
            journal.close()

    def test_retry_of_same_retest_is_idempotent_and_never_double_accounts(self) -> None:
        journal, app = self._build_app()
        try:
            self._post_run(app, "B1", self.bad_b1, 11)
            self._post_run(app, "B2", self.good_b2, 22)
            self._post_run(app, "B3", self.good_b3, 33)
            app.dispatch("POST", "/api/cure/retract", body={"run_token": "B1"})
            first = self._post_run(app, "B1", self.retest_b1, 777)
            head_version = first["outcome"]["post_snapshot"]["snapshot_version"]

            def counts():
                conn = journal._conn
                return (
                    conn.execute("SELECT COUNT(*) FROM cure_model_snapshots").fetchone()[0],
                    conn.execute("SELECT COUNT(*) FROM lineage_canonical_commits").fetchone()[0],
                    conn.execute(
                        "SELECT COUNT(*) FROM quarantined_cavities WHERE COALESCE(superseded,0)=0"
                    ).fetchone()[0],
                    conn.execute("SELECT COUNT(*) FROM pull_commit_log").fetchone()[0],
                )

            before = counts()
            retry = self._post_run(app, "B1", self.retest_b1, 777)
            after = counts()
            self.assertTrue(retry["idempotent_replay"])
            self.assertFalse(retry["rebuilt"])
            self.assertEqual(retry["outcome"]["post_snapshot"]["snapshot_version"], head_version)
            self.assertEqual(before, after)  # no extra snapshot/chain/alarm/commit accounting

            # A different payload under the same number is treated as another generation.
            second_retest = _batch(888, count=12)
            replaced = self._post_run(app, "B1", second_retest, 888)
            self.assertTrue(replaced["rebuilt"])
            self.assertEqual(journal.get_lineage_batch_state("B1").generation, 2)
        finally:
            journal.close()

    def test_audit_hold_resolved_and_reports_carry_lineage_version(self) -> None:
        journal, app = self._build_app()
        try:
            # High quarantine ratio puts B1 on the audit hold queue.
            run_b1 = self._post_run(app, "B1", self.bad_b1, 11)
            self.assertTrue(run_b1["reconciliation"]["held"])
            summary = app.dispatch("GET", "/api/cure/audit")[1]
            self.assertEqual(summary["unresolved_hold_count"], 1)

            self._post_run(app, "B2", self.good_b2, 22)
            self._post_run(app, "B3", self.good_b3, 33)
            s_ret, _ret = app.dispatch("POST", "/api/cure/retract", body={"run_token": "B1"})
            self.assertEqual(s_ret, 200)

            summary = app.dispatch("GET", "/api/cure/audit")[1]
            self.assertEqual(summary["unresolved_hold_count"], 0)
            self.assertGreaterEqual(summary["total_reports"], 4)  # 3 submits + rebuilt B2/B3
            rebuilt_reports = [r for r in summary["reports"] if r["lineage_version"] >= 4]
            self.assertTrue(rebuilt_reports)
            for report in rebuilt_reports:
                self.assertGreaterEqual(report["lineage_version"], 4)
        finally:
            journal.close()

    def test_direct_audit_retract_uses_lineage_replay_with_lazy_coordinator(self) -> None:
        journal = MoldJournalStore(":memory:")
        try:
            scheduler = CureStepScheduler(journal)
            audit = CureAuditService(journal)  # no coordinator attached: lazy wiring
            scheduler.run_samples("B1", self.bad_b1, "micro_batch", FEED, seed=11)
            scheduler.run_samples("B2", self.good_b2, "micro_batch", FEED, seed=22)
            scheduler.run_samples("B3", self.good_b3, "micro_batch", FEED, seed=33)

            result = audit.retract_and_resolve("B1", reason="direct_audit_retract")
            self.assertTrue(result.rebuilt)
            self.assertEqual(
                result.restored_snapshot.snapshot_version,
                journal.get_latest_snapshot().snapshot_version,
            )
            self.assertTrue(result.retracted_commit.retracted)

            ref_journal, _s, ref_head, ref_last = _reference_chain(
                [("B2", self.good_b2), ("B3", self.good_b3)], seeds={"B2": 22, "B3": 33}
            )
            try:
                online = journal.get_latest_snapshot()
                self.assertEqual(
                    max(abs(a - b) for a, b in zip(online.weights, ref_head.weights)), 0.0
                )
            finally:
                ref_journal.close()
        finally:
            journal.close()

    def test_duplicate_retract_is_idempotent_via_api(self) -> None:
        journal, app = self._build_app()
        try:
            self._post_run(app, "B1", self.good_b3, 33)  # single tail batch
            s1, r1 = app.dispatch("POST", "/api/cure/retract", body={"run_token": "B1"})
            self.assertEqual(s1, 200)
            self.assertFalse(r1["retraction"]["already_retracted"])
            s2, r2 = app.dispatch("POST", "/api/cure/retract", body={"run_token": "B1"})
            self.assertEqual(s2, 200)
            self.assertTrue(r2["retraction"]["already_retracted"])
            s404, _ = app.dispatch("POST", "/api/cure/retract", body={"run_token": "ghost"})
            self.assertEqual(s404, 404)
        finally:
            journal.close()

    def test_concurrent_retract_and_same_number_resubmit_are_same_version(self) -> None:
        for round_index in range(8):
            journal, app = self._build_app()
            try:
                self._post_run(app, "B1", self.bad_b1, 11)
                self._post_run(app, "B2", self.good_b2, 22)
                self._post_run(app, "B3", self.good_b3, 33)
                barrier = threading.Barrier(2)
                errors: list[BaseException] = []
                statuses: list[int] = []

                def do_retract() -> None:
                    barrier.wait()
                    try:
                        status, payload = app.dispatch(
                            "POST", "/api/cure/retract", body={"run_token": "B1", "reason": "concurrent"}
                        )
                        statuses.append(status)
                        if status != 200:
                            errors.append(RuntimeError(f"retract status {status}: {payload}"))
                    except BaseException as exc:  # noqa: BLE001 - stress assertion
                        errors.append(exc)

                def do_resubmit() -> None:
                    barrier.wait()
                    try:
                        status, payload = app.dispatch(
                            "POST", "/api/cure/runs",
                            body={
                                "run_token": "B1", "mode": "micro_batch", "micro_batch_size": 6,
                                "pad_to_fixed_width": True, "seed": 777,
                                "samples": [s.to_dict() for s in self.retest_b1],
                            },
                        )
                        statuses.append(status)
                        if status != 200:
                            errors.append(RuntimeError(f"resubmit status {status}: {payload}"))
                    except BaseException as exc:  # noqa: BLE001
                        errors.append(exc)

                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [pool.submit(do_retract), pool.submit(do_resubmit)]
                    for future in futures:
                        future.result(timeout=10)
                self.assertFalse(errors, errors)
                self.assertEqual(set(statuses), {200})

                lineage = app.dispatch("GET", "/api/cure/lineage")[1]["lineage"]
                lv = lineage["lineage_version"]
                self.assertEqual(lineage["alarm_version"], lv)
                self.assertEqual(lineage["reconcile_version"], lv)
                self.assertEqual(lineage["latest_snapshot"]["snapshot_version"],
                                 lineage["effective_head_snapshot_version"])
                seq_tokens = [item["run_token"] for item in lineage["sequence"]]
                self.assertEqual(len(seq_tokens), len(set(seq_tokens)))
                self.assertEqual(len(lineage["canonical_commits"]), len(lineage["sequence"]))

                # Final state is one of the two linearizations; verify against the
                # deterministic clean rerun of whatever effective sequence survived.
                samples_by_token = {"B1": self.retest_b1, "B2": self.good_b2, "B3": self.good_b3}
                seeds_by_token = {"B1": 777, "B2": 22, "B3": 33}
                specs = [(item["run_token"], samples_by_token[item["run_token"]])
                         for item in lineage["sequence"]]
                if specs:
                    ref_journal, _s, ref_head, _last = _reference_chain(specs, seeds=seeds_by_token)
                    try:
                        online = journal.get_latest_snapshot()
                        self.assertEqual(
                            max(abs(a - b) for a, b in zip(online.weights, ref_head.weights)), 0.0,
                            f"round {round_index} convergence mismatch",
                        )
                    finally:
                        ref_journal.close()
                else:
                    self.assertEqual(journal.get_latest_snapshot().weights, (0.0,) * 6)
            finally:
                journal.close()

    def test_concurrent_distinct_retractions_converge_to_empty_lineage(self) -> None:
        journal, app = self._build_app()
        try:
            tokens = ["T0", "T1", "T2", "T3"]
            batches = [_batch(400 + i, count=16) for i in range(4)]
            for token, samples in zip(tokens, batches):
                self._post_run(app, token, samples, 400 + int(token[-1]))

            errors: list[BaseException] = []

            def retract_one(token: str) -> None:
                try:
                    status, payload = app.dispatch(
                        "POST", "/api/cure/retract", body={"run_token": token}
                    )
                    if status != 200:
                        errors.append(RuntimeError(f"{token} -> {status} {payload}"))
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(retract_one, tokens))
            self.assertFalse(errors, errors)

            view = app.dispatch("GET", "/api/cure/lineage")[1]["lineage"]
            self.assertEqual(view["sequence"], [])
            self.assertEqual(view["canonical_commits"], [])
            self.assertEqual(view["current_alarms"], [])
            self.assertEqual(view["lineage_version"], view["alarm_version"])
            self.assertEqual(view["alarm_version"], view["reconcile_version"])
            self.assertEqual(journal.get_latest_snapshot().weights, (0.0,) * 6)
        finally:
            journal.close()

    def test_continuous_retraction_benchmark_holds_latency_memory_and_parity(self) -> None:
        report = run_continuous_retraction_benchmark(
            batch_count=12, samples_per_batch=16, retract_count=4, seed=2611
        )
        self.assertTrue(report.all_passed, report.to_dict())
        self.assertTrue(report.latency_pass)
        self.assertTrue(report.memory_pass)
        self.assertTrue(report.parity_pass)
        self.assertEqual(report.final_max_parity_diff, 0.0)
        self.assertLess(report.total_elapsed_ms, 10000.0)
        self.assertLess(report.max_retract_ms, 3000.0)
        self.assertLess(report.peak_memory_kib, 32768.0)
        self.assertEqual(len(report.per_retract_ms), 4)

        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["retract-bench", "--batches", "8", "--samples", "12",
                             "--retractions", "3", "--seed", "7"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["all_passed"])
        self.assertEqual(payload["retract_count"], 3)

    def test_interleaved_rebuilds_and_new_commits_keep_exact_parity(self) -> None:
        """New batches committed after a rebuild continue the re-indexed canonical chain."""
        b1 = _batch(101, count=12, exo_every=2)
        b2 = _batch(202, count=24, exo_every=6)
        b3 = _batch(303, count=24)
        b4 = _batch(404, count=20)
        b5 = _batch(505, count=20)
        journal = MoldJournalStore(":memory:")
        try:
            coordinator = LineageReplayCoordinator(journal, scheduler=CureStepScheduler(journal))
            coordinator.submit(run_token="B1", samples=b1, feed_policy=FEED, seed=11)
            coordinator.submit(run_token="B2", samples=b2, feed_policy=FEED, seed=22)
            coordinator.submit(run_token="B3", samples=b3, feed_policy=FEED, seed=33)
            coordinator.retract("B1")
            coordinator.submit(run_token="B4", samples=b4, feed_policy=FEED, seed=44)
            coordinator.retract("B2")
            coordinator.submit(run_token="B5", samples=b5, feed_policy=FEED, seed=55)
            coordinator.retract("B4")
            coordinator.retract("B5")

            self.assertEqual([t for t, _g in journal.get_lineage_head().sequence], ["B3"])
            ref_journal = MoldJournalStore(":memory:")
            try:
                ref = CureStepScheduler(ref_journal).run_samples(
                    "R3", b3, "micro_batch", FEED, seed=33
                )
                online = journal.get_latest_snapshot()
                self.assertEqual(
                    max(abs(a - b) for a, b in zip(online.weights, ref.post_snapshot.weights)), 0.0
                )
                self.assertEqual(abs(online.bias - ref.post_snapshot.bias), 0.0)
                self.assertEqual(abs(online.last_loss - ref.reduction.loss), 0.0)
            finally:
                ref_journal.close()
            head = journal.get_lineage_head()
            self.assertEqual(head.lineage_version, head.alarm_version)
            self.assertEqual(head.alarm_version, head.reconcile_version)
        finally:
            journal.close()

    def test_file_backed_journal_persists_rebuilt_lineage_across_reopen(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "lineage.sqlite3"
            journal = MoldJournalStore(db_path)
            try:
                scheduler = CureStepScheduler(journal)
                coordinator = LineageReplayCoordinator(journal, scheduler=scheduler)
                coordinator.submit(run_token="F1", samples=self.bad_b1, feed_policy=FEED, seed=11)
                coordinator.submit(run_token="F2", samples=self.good_b2, feed_policy=FEED, seed=22)
                coordinator.submit(run_token="F3", samples=self.good_b3, feed_policy=FEED, seed=33)
                coordinator.retract("F1", reason="persist_check")
                expected_weights = journal.get_latest_snapshot().weights
                expected_version = journal.get_lineage_head().lineage_version
            finally:
                journal.close()

            reopened = MoldJournalStore(db_path)
            try:
                head = reopened.get_latest_snapshot()
                self.assertEqual(head.weights, expected_weights)
                self.assertEqual(reopened.get_lineage_head().lineage_version, expected_version)
                self.assertEqual(
                    [c.run_token for c in reopened.list_canonical_commits()], ["F2", "F3"]
                )
                self.assertNotIn("F1", {q.run_token for q in reopened.list_quarantined_cavities()})
            finally:
                reopened.close()


if __name__ == "__main__":
    unittest.main()
