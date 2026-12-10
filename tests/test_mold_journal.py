"""Unit tests for mold_journal SQLite WAL persistence, optimistic locking, and rollbacks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pultrusion_cure_grad.mold_journal import (
    MoldJournalStore,
    OptimisticLockError,
    PolicyVersionMismatchError,
    QuarantinedCavityRecord,
)


class TestMoldJournal(unittest.TestCase):
    def test_wal_mode_enabled_on_disk_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "journal.sqlite3"
            store = MoldJournalStore(db_file)
            try:
                self.assertEqual(store.journal_mode(), "wal")
                self.assertEqual(store.get_active_policy().policy_version, 1)
                self.assertEqual(store.get_latest_snapshot().snapshot_version, 1)
            finally:
                store.close()

    def test_optimistic_lock_and_idempotent_commit(self) -> None:
        store = MoldJournalStore(":memory:")
        try:
            snap1, rec1, replay1 = store.commit_cure_update(
                run_token="run-001",
                payload_digest="digest-aaa",
                expected_snapshot_version=1,
                pinned_policy_version=1,
                new_weights=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
                new_bias=83.1,
                last_loss=1.25,
                effective_mass=120.0,
                active_count=6,
                quarantined_count=0,
            )
            self.assertFalse(replay1)
            self.assertEqual(snap1.snapshot_version, 2)
            self.assertEqual(rec1.post_snapshot_version, 2)

            # Exact same run_token + payload_digest is idempotent
            snap_dup, rec_dup, replay2 = store.commit_cure_update(
                run_token="run-001",
                payload_digest="digest-aaa",
                expected_snapshot_version=1,
                pinned_policy_version=1,
                new_weights=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
                new_bias=83.1,
                last_loss=1.25,
                effective_mass=120.0,
                active_count=6,
                quarantined_count=0,
            )
            self.assertTrue(replay2)
            self.assertEqual(snap_dup.snapshot_version, 2)
            self.assertEqual(rec_dup.run_token, "run-001")

            # Same run_token with a different digest must fail
            with self.assertRaises(OptimisticLockError):
                store.commit_cure_update(
                    run_token="run-001",
                    payload_digest="digest-mutated",
                    expected_snapshot_version=2,
                    pinned_policy_version=1,
                    new_weights=(0.0,) * 6,
                    new_bias=80.0,
                    last_loss=1.0,
                    effective_mass=10.0,
                    active_count=1,
                    quarantined_count=0,
                )

            # Stale expected_snapshot_version must fail with OptimisticLockError
            with self.assertRaises(OptimisticLockError):
                store.commit_cure_update(
                    run_token="run-002",
                    payload_digest="digest-bbb",
                    expected_snapshot_version=1,
                    pinned_policy_version=1,
                    new_weights=(0.2,) * 6,
                    new_bias=84.0,
                    last_loss=1.1,
                    effective_mass=90.0,
                    active_count=4,
                    quarantined_count=0,
                )
        finally:
            store.close()

    def test_policy_version_mismatch_rejects_commit(self) -> None:
        store = MoldJournalStore(":memory:")
        try:
            revised = store.publish_policy_revision(
                expected_active_version=1,
                feature_means=(1.0, 170.0, 950.0, 1.5, 0.6, 18.0),
                feature_stds=(0.3, 12.0, 180.0, 0.3, 0.04, 5.0),
                note="v2 policy",
            )
            self.assertEqual(revised.policy_version, 2)

            with self.assertRaises(PolicyVersionMismatchError):
                store.commit_cure_update(
                    run_token="run-stale-policy",
                    payload_digest="digest-stale",
                    expected_snapshot_version=1,
                    pinned_policy_version=1,
                    new_weights=(0.1,) * 6,
                    new_bias=82.5,
                    last_loss=0.9,
                    effective_mass=50.0,
                    active_count=3,
                    quarantined_count=0,
                )
            self.assertEqual(store.get_latest_snapshot().snapshot_version, 1)
        finally:
            store.close()

    def test_late_batch_retraction_restores_pre_snapshot(self) -> None:
        store = MoldJournalStore(":memory:")
        try:
            snap_initial = store.get_latest_snapshot()
            snap_new, _, _ = store.commit_cure_update(
                run_token="run-late",
                payload_digest="digest-late",
                expected_snapshot_version=1,
                pinned_policy_version=1,
                new_weights=(0.4, -0.2, 0.1, 0.3, 0.05, -0.1),
                new_bias=85.5,
                last_loss=2.1,
                effective_mass=80.0,
                active_count=4,
                quarantined_count=1,
            )
            self.assertEqual(store.get_latest_snapshot().snapshot_version, snap_new.snapshot_version)

            retract = store.retract_pull_commit("run-late", reason="lab_crosslink_invalid")
            self.assertFalse(retract.already_retracted)
            self.assertEqual(retract.restored_snapshot.snapshot_version, snap_initial.snapshot_version)
            self.assertEqual(store.get_latest_snapshot().weights, snap_initial.weights)

            # Second retraction call is idempotent
            retract2 = store.retract_pull_commit("run-late", reason="repeat")
            self.assertTrue(retract2.already_retracted)
        finally:
            store.close()

    def test_policy_revision_publish_lock_and_rollback(self) -> None:
        store = MoldJournalStore(":memory:")
        try:
            v2 = store.publish_policy_revision(
                expected_active_version=1,
                feature_means=(1.2, 172.0, 990.0, 1.6, 0.62, 20.0),
                feature_stds=(0.4, 15.0, 200.0, 0.4, 0.05, 6.0),
                note="summer resin batch",
            )
            self.assertEqual(v2.policy_version, 2)
            with self.assertRaises(OptimisticLockError):
                store.publish_policy_revision(
                    expected_active_version=1,
                    feature_means=(1.0,) * 6,
                    feature_stds=(1.0,) * 6,
                )
            rolled = store.rollback_policy_version(1)
            self.assertEqual(rolled.policy_version, 1)
            self.assertTrue(rolled.is_active)
            self.assertEqual(store.get_active_policy().policy_version, 1)
        finally:
            store.close()

    def test_quarantined_cavities_persisted_and_queried(self) -> None:
        store = MoldJournalStore(":memory:")
        try:
            qrec = QuarantinedCavityRecord(
                run_token="run-exo",
                cavity_code="CAV-B2",
                peak_temp_c=221.4,
                peak_pressure_bar=51.2,
                weight_factor=0.0,
                reason="exotherm_temp_runaway+die_pressure_surge",
                recorded_epoch=1765200100,
            )
            store.commit_cure_update(
                run_token="run-exo",
                payload_digest="digest-exo",
                expected_snapshot_version=1,
                pinned_policy_version=1,
                new_weights=(0.05,) * 6,
                new_bias=82.2,
                last_loss=0.8,
                effective_mass=60.0,
                active_count=3,
                quarantined_count=1,
                quarantined_cavities=[qrec],
            )
            rows = store.list_quarantined_cavities("run-exo")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].cavity_code, "CAV-B2")
            self.assertEqual(rows[0].weight_factor, 0.0)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
