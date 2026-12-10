"""SQLite WAL journal managing policy revisions, model snapshots, commits, and rollbacks."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from .contracts import (
    CureModelSnapshot,
    DiePolicyRevision,
    OptimisticLockError,
    PolicyVersionMismatchError,
    PullCommitRecord,
    QuarantinedCavityRecord,
    RetractionResult,
)

DEFAULT_FEATURE_COUNT = 6

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS die_policy_revisions ("
    "policy_version INTEGER PRIMARY KEY, feature_means_json TEXT NOT NULL, feature_stds_json TEXT NOT NULL, "
    "exotherm_ceiling_c REAL NOT NULL, pressure_ceiling_bar REAL NOT NULL, viscosity_ceiling_cp REAL NOT NULL, "
    "max_grad_norm REAL NOT NULL, base_lr REAL NOT NULL, decay_rate REAL NOT NULL, l2_lambda REAL NOT NULL, "
    "is_active INTEGER NOT NULL DEFAULT 0, lock_version INTEGER NOT NULL DEFAULT 1, "
    "note TEXT NOT NULL DEFAULT '', created_epoch INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS cure_model_snapshots ("
    "snapshot_version INTEGER PRIMARY KEY, policy_version INTEGER NOT NULL, step_index INTEGER NOT NULL, "
    "weights_json TEXT NOT NULL, bias REAL NOT NULL, last_loss REAL NOT NULL, effective_mass REAL NOT NULL, "
    "parent_version INTEGER NOT NULL, created_epoch INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS pull_commit_log ("
    "run_token TEXT PRIMARY KEY, payload_digest TEXT NOT NULL, policy_version INTEGER NOT NULL, "
    "pre_snapshot_version INTEGER NOT NULL, post_snapshot_version INTEGER NOT NULL, "
    "active_count INTEGER NOT NULL, quarantined_count INTEGER NOT NULL, "
    "retracted INTEGER NOT NULL DEFAULT 0, retract_reason TEXT NOT NULL DEFAULT '', created_epoch INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS quarantined_cavities ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, run_token TEXT NOT NULL, cavity_code TEXT NOT NULL, "
    "peak_temp_c REAL NOT NULL, peak_pressure_bar REAL NOT NULL, weight_factor REAL NOT NULL, "
    "reason TEXT NOT NULL, recorded_epoch INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS journal_head ("
    "head_id INTEGER PRIMARY KEY CHECK (head_id = 1), active_snapshot_version INTEGER NOT NULL, "
    "active_policy_version INTEGER NOT NULL, head_lock_version INTEGER NOT NULL);"
)


def default_policy_revision(policy_version: int = 1) -> DiePolicyRevision:
    """Return baseline pultrusion cure normalization and safety policy parameters."""
    return DiePolicyRevision(
        policy_version, (1.10, 168.0, 980.0, 1.50, 0.60, 18.5), (0.35, 14.0, 210.0, 0.40, 0.05, 6.5),
        205.0, 45.0, 2800.0, 8.0, 0.06, 0.96, 0.015, True, 1,
        "baseline fiberglass pultrusion cure policy", int(time.time()),
    )


class MoldJournalStore:
    """Thread-safe SQLite WAL persistence ledger for pultrusion cure optimization state."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        for pragma in ("journal_mode=WAL", "synchronous=NORMAL", "foreign_keys=ON", "busy_timeout=5000"):
            self._conn.execute(f"PRAGMA {pragma}")
        self._conn.executescript(_SCHEMA_SQL)
        self._bootstrap_defaults()

    def _run_tx(self, fn: Callable[[], Any]) -> Any:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                res = fn()
                self._conn.execute("COMMIT")
                return res
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _bootstrap_defaults(self) -> None:
        def _seed() -> None:
            if int(self._conn.execute("SELECT COUNT(*) FROM die_policy_revisions").fetchone()[0]) > 0:
                return
            now = int(time.time())
            b = default_policy_revision(1)
            self._conn.execute(
                "INSERT INTO die_policy_revisions VALUES (?,?,?,?,?,?,?,?,?,?,1,1,?,?)",
                (b.policy_version, json.dumps(list(b.feature_means)), json.dumps(list(b.feature_stds)),
                 b.exotherm_ceiling_c, b.pressure_ceiling_bar, b.viscosity_ceiling_cp,
                 b.max_grad_norm, b.base_lr, b.decay_rate, b.l2_lambda, b.note, now),
            )
            self._conn.execute(
                "INSERT INTO cure_model_snapshots VALUES (1,1,0,?,82.0,0.0,0.0,0,?)",
                (json.dumps([0.0] * DEFAULT_FEATURE_COUNT), now),
            )
            self._conn.execute("INSERT INTO journal_head VALUES (1, 1, 1, 1)")

        self._run_tx(_seed)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row else "unknown"

    def get_active_policy(self) -> DiePolicyRevision:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM die_policy_revisions WHERE is_active = 1 ORDER BY policy_version DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise RuntimeError("No active die policy revision found")
            return self._row_to_policy(row)

    def get_policy_by_version(self, policy_version: int) -> DiePolicyRevision:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM die_policy_revisions WHERE policy_version = ?", (policy_version,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Policy version {policy_version} not found")
            return self._row_to_policy(row)

    def list_policies(self) -> list[DiePolicyRevision]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM die_policy_revisions ORDER BY policy_version ASC").fetchall()
            return [self._row_to_policy(r) for r in rows]

    def publish_policy_revision(
        self, expected_active_version: int, feature_means: Sequence[float], feature_stds: Sequence[float],
        exotherm_ceiling_c: float = 205.0, pressure_ceiling_bar: float = 45.0, viscosity_ceiling_cp: float = 2800.0,
        max_grad_norm: float = 8.0, base_lr: float = 0.06, decay_rate: float = 0.96, l2_lambda: float = 0.015,
        note: str = "",
    ) -> DiePolicyRevision:
        """Atomically publish and activate a new policy revision with optimistic locking."""
        def _op() -> int:
            head = self._conn.execute("SELECT active_policy_version FROM journal_head WHERE head_id = 1").fetchone()
            if int(head[0]) != expected_active_version:
                raise OptimisticLockError(f"Active policy mismatch: expected {expected_active_version}, got {head[0]}")
            next_ver = int(self._conn.execute("SELECT COALESCE(MAX(policy_version), 0) FROM die_policy_revisions").fetchone()[0]) + 1
            self._conn.execute("UPDATE die_policy_revisions SET is_active = 0")
            self._conn.execute(
                "INSERT INTO die_policy_revisions VALUES (?,?,?,?,?,?,?,?,?,?,1,1,?,?)",
                (next_ver, json.dumps([float(v) for v in feature_means]), json.dumps([float(v) for v in feature_stds]),
                 float(exotherm_ceiling_c), float(pressure_ceiling_bar), float(viscosity_ceiling_cp),
                 float(max_grad_norm), float(base_lr), float(decay_rate), float(l2_lambda), note, int(time.time())),
            )
            self._conn.execute(
                "UPDATE journal_head SET active_policy_version = ?, head_lock_version = head_lock_version + 1 WHERE head_id = 1",
                (next_ver,),
            )
            return next_ver

        return self.get_policy_by_version(self._run_tx(_op))

    def rollback_policy_version(self, target_policy_version: int) -> DiePolicyRevision:
        """Roll back the active policy pointer to a previously published revision."""
        def _op() -> None:
            if self._conn.execute(
                "SELECT 1 FROM die_policy_revisions WHERE policy_version = ?", (target_policy_version,)
            ).fetchone() is None:
                raise KeyError(f"Cannot rollback to unknown policy version {target_policy_version}")
            self._conn.execute("UPDATE die_policy_revisions SET is_active = 0")
            self._conn.execute(
                "UPDATE die_policy_revisions SET is_active = 1, lock_version = lock_version + 1 WHERE policy_version = ?",
                (target_policy_version,),
            )
            self._conn.execute(
                "UPDATE journal_head SET active_policy_version = ?, head_lock_version = head_lock_version + 1 WHERE head_id = 1",
                (target_policy_version,),
            )

        self._run_tx(_op)
        return self.get_policy_by_version(target_policy_version)

    def get_latest_snapshot(self) -> CureModelSnapshot:
        with self._lock:
            snap_ver = int(self._conn.execute("SELECT active_snapshot_version FROM journal_head WHERE head_id = 1").fetchone()[0])
            return self.get_snapshot(snap_ver)

    def get_snapshot(self, snapshot_version: int) -> CureModelSnapshot:
        with self._lock:
            row = self._conn.execute("SELECT * FROM cure_model_snapshots WHERE snapshot_version = ?", (snapshot_version,)).fetchone()
            if row is None:
                raise KeyError(f"Snapshot version {snapshot_version} not found")
            return self._row_to_snapshot(row)

    def commit_cure_update(
        self, run_token: str, payload_digest: str, expected_snapshot_version: int, pinned_policy_version: int,
        new_weights: Sequence[float], new_bias: float, last_loss: float, effective_mass: float,
        active_count: int, quarantined_count: int, quarantined_cavities: Sequence[QuarantinedCavityRecord] = (),
    ) -> tuple[CureModelSnapshot, PullCommitRecord, bool]:
        """Atomically commit a cure model update with idempotency and optimistic version guard."""
        def _op() -> tuple[int, bool]:
            existing = self._conn.execute("SELECT * FROM pull_commit_log WHERE run_token = ?", (run_token,)).fetchone()
            if existing is not None:
                if str(existing["payload_digest"]) != payload_digest:
                    raise OptimisticLockError(f"Idempotency digest conflict for run_token={run_token}")
                return int(existing["post_snapshot_version"]), True

            head = self._conn.execute("SELECT * FROM journal_head WHERE head_id = 1").fetchone()
            cur_snap, cur_pol = int(head["active_snapshot_version"]), int(head["active_policy_version"])
            if cur_pol != pinned_policy_version:
                raise PolicyVersionMismatchError(f"Active policy changed mid-run: pinned={pinned_policy_version}, active={cur_pol}")
            if cur_snap != expected_snapshot_version:
                raise OptimisticLockError(f"Snapshot version conflict: expected={expected_snapshot_version}, current={cur_snap}")

            now = int(time.time())
            next_step = int(self._conn.execute("SELECT step_index FROM cure_model_snapshots WHERE snapshot_version = ?", (cur_snap,)).fetchone()[0]) + 1
            next_snap = int(self._conn.execute("SELECT COALESCE(MAX(snapshot_version), 0) FROM cure_model_snapshots").fetchone()[0]) + 1
            self._conn.execute(
                "INSERT INTO cure_model_snapshots VALUES (?,?,?,?,?,?,?,?,?)",
                (next_snap, pinned_policy_version, next_step, json.dumps([float(w) for w in new_weights]),
                 float(new_bias), float(last_loss), float(effective_mass), cur_snap, now),
            )
            self._conn.execute(
                "INSERT INTO pull_commit_log VALUES (?,?,?,?,?,?,?,0,'',?)",
                (run_token, payload_digest, pinned_policy_version, cur_snap, next_snap, int(active_count), int(quarantined_count), now),
            )
            for q in quarantined_cavities:
                self._conn.execute(
                    "INSERT INTO quarantined_cavities (run_token, cavity_code, peak_temp_c, peak_pressure_bar, weight_factor, reason, recorded_epoch) VALUES (?,?,?,?,?,?,?)",
                    (q.run_token, q.cavity_code, float(q.peak_temp_c), float(q.peak_pressure_bar), float(q.weight_factor), q.reason, int(q.recorded_epoch)),
                )
            self._conn.execute(
                "UPDATE journal_head SET active_snapshot_version = ?, head_lock_version = head_lock_version + 1 WHERE head_id = 1",
                (next_snap,),
            )
            return next_snap, False

        snap_ver, is_replay = self._run_tx(_op)
        return self.get_snapshot(snap_ver), self.get_commit(run_token), is_replay

    def retract_pull_commit(self, run_token: str, reason: str = "late_batch_retraction") -> RetractionResult:
        """Retract a committed pull-run and restore the pre-commit model snapshot head."""
        def _op() -> tuple[int, bool]:
            row = self._conn.execute("SELECT * FROM pull_commit_log WHERE run_token = ?", (run_token,)).fetchone()
            if row is None:
                raise KeyError(f"Commit run_token={run_token} not found")
            pre_ver = int(row["pre_snapshot_version"])
            if int(row["retracted"]) == 1:
                return pre_ver, True
            self._conn.execute("UPDATE pull_commit_log SET retracted = 1, retract_reason = ? WHERE run_token = ?", (reason, run_token))
            self._conn.execute(
                "UPDATE journal_head SET active_snapshot_version = ?, head_lock_version = head_lock_version + 1 WHERE head_id = 1",
                (pre_ver,),
            )
            return pre_ver, False

        pre_ver, already = self._run_tx(_op)
        return RetractionResult(run_token, self.get_snapshot(pre_ver), self.get_commit(run_token), already)

    def get_commit(self, run_token: str) -> PullCommitRecord:
        with self._lock:
            row = self._conn.execute("SELECT * FROM pull_commit_log WHERE run_token = ?", (run_token,)).fetchone()
            if row is None:
                raise KeyError(f"Commit run_token={run_token} not found")
            return self._row_to_commit(row)

    def list_commits(self, limit: int = 50) -> list[PullCommitRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM pull_commit_log ORDER BY created_epoch DESC, rowid DESC LIMIT ?", (int(limit),)).fetchall()
            return [self._row_to_commit(r) for r in rows]

    def list_quarantined_cavities(self, run_token: str | None = None) -> list[QuarantinedCavityRecord]:
        with self._lock:
            if run_token is None:
                rows = self._conn.execute("SELECT * FROM quarantined_cavities ORDER BY id DESC LIMIT 100").fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM quarantined_cavities WHERE run_token = ? ORDER BY id ASC", (run_token,)).fetchall()
            return [
                QuarantinedCavityRecord(
                    str(r["run_token"]), str(r["cavity_code"]), float(r["peak_temp_c"]),
                    float(r["peak_pressure_bar"]), float(r["weight_factor"]), str(r["reason"]), int(r["recorded_epoch"]),
                )
                for r in rows
            ]

    @staticmethod
    def _row_to_policy(r: sqlite3.Row) -> DiePolicyRevision:
        return DiePolicyRevision(
            int(r["policy_version"]), tuple(float(x) for x in json.loads(r["feature_means_json"])),
            tuple(float(x) for x in json.loads(r["feature_stds_json"])), float(r["exotherm_ceiling_c"]),
            float(r["pressure_ceiling_bar"]), float(r["viscosity_ceiling_cp"]), float(r["max_grad_norm"]),
            float(r["base_lr"]), float(r["decay_rate"]), float(r["l2_lambda"]), bool(r["is_active"]),
            int(r["lock_version"]), str(r["note"]), int(r["created_epoch"]),
        )

    @staticmethod
    def _row_to_snapshot(r: sqlite3.Row) -> CureModelSnapshot:
        return CureModelSnapshot(
            int(r["snapshot_version"]), int(r["policy_version"]), int(r["step_index"]),
            tuple(float(x) for x in json.loads(r["weights_json"])), float(r["bias"]),
            float(r["last_loss"]), float(r["effective_mass"]), int(r["parent_version"]), int(r["created_epoch"]),
        )

    @staticmethod
    def _row_to_commit(r: sqlite3.Row) -> PullCommitRecord:
        return PullCommitRecord(
            str(r["run_token"]), str(r["payload_digest"]), int(r["policy_version"]),
            int(r["pre_snapshot_version"]), int(r["post_snapshot_version"]), int(r["active_count"]),
            int(r["quarantined_count"]), bool(r["retracted"]), str(r["retract_reason"]), int(r["created_epoch"]),
        )
