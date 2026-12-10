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
    LineageBatchState,
    LineageHeadState,
    LineageRebuildDraft,
    LineageRebuildOutcome,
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
    "CREATE TABLE IF NOT EXISTS pull_batch_payloads ("
    "run_token TEXT NOT NULL, generation INTEGER NOT NULL DEFAULT 0, slice_json TEXT NOT NULL, "
    "payload_digest TEXT NOT NULL DEFAULT '', policy_version INTEGER NOT NULL DEFAULT 1, "
    "created_epoch INTEGER NOT NULL, PRIMARY KEY (run_token, generation));"
    "CREATE TABLE IF NOT EXISTS lineage_head ("
    "head_id INTEGER PRIMARY KEY CHECK (head_id = 1), lineage_version INTEGER NOT NULL DEFAULT 0, "
    "effective_head_snapshot_version INTEGER NOT NULL DEFAULT 1, alarm_version INTEGER NOT NULL DEFAULT 0, "
    "reconcile_version INTEGER NOT NULL DEFAULT 0, active_sequence_json TEXT NOT NULL DEFAULT '[]', "
    "updated_epoch INTEGER NOT NULL DEFAULT 0);"
    "CREATE TABLE IF NOT EXISTS lineage_batch_state ("
    "run_token TEXT NOT NULL, generation INTEGER NOT NULL DEFAULT 0, seq_position INTEGER NOT NULL DEFAULT 0, "
    "status TEXT NOT NULL DEFAULT 'effective', payload_digest TEXT NOT NULL DEFAULT '', "
    "policy_version INTEGER NOT NULL DEFAULT 1, original_pre_version INTEGER NOT NULL DEFAULT 1, "
    "original_post_version INTEGER NOT NULL DEFAULT 1, lineage_version INTEGER NOT NULL DEFAULT 0, "
    "updated_epoch INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (run_token, generation));"
    "CREATE TABLE IF NOT EXISTS lineage_canonical_commits ("
    "run_token TEXT NOT NULL, generation INTEGER NOT NULL DEFAULT 0, seq_position INTEGER NOT NULL DEFAULT 0, "
    "lineage_version INTEGER NOT NULL DEFAULT 0, pre_snapshot_version INTEGER NOT NULL, "
    "post_snapshot_version INTEGER NOT NULL, payload_digest TEXT NOT NULL DEFAULT '', "
    "policy_version INTEGER NOT NULL DEFAULT 1, active_count INTEGER NOT NULL DEFAULT 0, "
    "quarantined_count INTEGER NOT NULL DEFAULT 0, created_epoch INTEGER NOT NULL, "
    "PRIMARY KEY (run_token, generation));"
)

# Additive migrations for databases created by earlier snapshots.
_QUARANTINE_COLUMN_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("run_generation", "INTEGER NOT NULL DEFAULT 0"),
    ("lineage_version", "INTEGER NOT NULL DEFAULT 0"),
    ("superseded", "INTEGER NOT NULL DEFAULT 0"),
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
        self._migrate_quarantine_columns()
        self._bootstrap_defaults()
        self._ensure_lineage_head_seed()

    def _ensure_lineage_head_seed(self) -> None:
        """Guarantee the single lineage watermark row exists, even for pre-lineage DBs."""
        def _seed_lineage() -> None:
            now = int(time.time())
            self._conn.execute(
                "INSERT OR IGNORE INTO lineage_head "
                "(head_id, lineage_version, effective_head_snapshot_version, alarm_version, "
                "reconcile_version, active_sequence_json, updated_epoch) "
                "SELECT 1, 0, COALESCE((SELECT active_snapshot_version FROM journal_head WHERE head_id = 1), 1), "
                "0, 0, '[]', ?",
                (now,),
            )

        self._run_tx(_seed_lineage)

    def _migrate_quarantine_columns(self) -> None:
        """Add lineage/generation/supersede columns to legacy quarantine tables."""
        existing = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(quarantined_cavities)").fetchall()
        }
        for column, decl in _QUARANTINE_COLUMN_MIGRATIONS:
            if column not in existing:
                self._conn.execute(
                    f"ALTER TABLE quarantined_cavities ADD COLUMN {column} {decl}"
                )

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
            self._conn.execute(
                "INSERT OR IGNORE INTO lineage_head "
                "(head_id, lineage_version, effective_head_snapshot_version, alarm_version, "
                "reconcile_version, active_sequence_json, updated_epoch) VALUES (1, 0, 1, 0, 0, '[]', ?)",
                (now,),
            )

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
        replay_slices: Sequence[Any] | None = None,
    ) -> tuple[CureModelSnapshot, PullCommitRecord, bool]:
        """Atomically commit a cure model update with idempotency and optimistic version guard.

        When ``replay_slices`` (the exact planner slices that produced the update) is
        supplied, their sample payload is persisted together with the commit so that a
        later early-batch retraction can rebuild the qualified suffix deterministically.
        """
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

            lineage = self._conn.execute("SELECT * FROM lineage_head WHERE head_id = 1").fetchone()
            next_lineage_version = int(lineage["lineage_version"]) + 1 if lineage is not None else 1
            sequence = self._load_sequence_json(lineage)
            seq_position = len(sequence)
            sequence.append([run_token, 0])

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
                    "INSERT INTO quarantined_cavities "
                    "(run_token, cavity_code, peak_temp_c, peak_pressure_bar, weight_factor, reason, "
                    "recorded_epoch, run_generation, lineage_version, superseded) "
                    "VALUES (?,?,?,?,?,?,?,?,?,0)",
                    (q.run_token, q.cavity_code, float(q.peak_temp_c), float(q.peak_pressure_bar), float(q.weight_factor), q.reason,
                     int(q.recorded_epoch), 0, next_lineage_version),
                )

            if replay_slices is not None:
                slice_json = json.dumps(
                    [[sample.to_dict() for sample in sl.samples] for sl in replay_slices],
                    ensure_ascii=False,
                )
                self._conn.execute(
                    "INSERT INTO pull_batch_payloads "
                    "(run_token, generation, slice_json, payload_digest, policy_version, created_epoch) "
                    "VALUES (?,0,?,?,?,?) ON CONFLICT(run_token, generation) DO UPDATE SET "
                    "slice_json=excluded.slice_json, payload_digest=excluded.payload_digest, "
                    "policy_version=excluded.policy_version, created_epoch=excluded.created_epoch",
                    (run_token, slice_json, payload_digest, int(pinned_policy_version), now),
                )

            self._upsert_batch_state(
                self._conn, run_token, 0, seq_position, "effective", payload_digest, pinned_policy_version,
                cur_snap, next_snap, next_lineage_version, now,
            )
            self._conn.execute(
                "INSERT INTO lineage_canonical_commits "
                "(run_token, generation, seq_position, lineage_version, pre_snapshot_version, post_snapshot_version, "
                "payload_digest, policy_version, active_count, quarantined_count, created_epoch) "
                "VALUES (?,0,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(run_token, generation) DO UPDATE SET seq_position=excluded.seq_position, "
                "lineage_version=excluded.lineage_version, pre_snapshot_version=excluded.pre_snapshot_version, "
                "post_snapshot_version=excluded.post_snapshot_version, payload_digest=excluded.payload_digest, "
                "policy_version=excluded.policy_version, active_count=excluded.active_count, "
                "quarantined_count=excluded.quarantined_count, created_epoch=excluded.created_epoch",
                (run_token, seq_position, next_lineage_version, cur_snap, next_snap, payload_digest,
                 int(pinned_policy_version), int(active_count), int(quarantined_count), now),
            )
            self._conn.execute(
                "UPDATE lineage_head SET lineage_version=?, effective_head_snapshot_version=?, "
                "alarm_version=?, reconcile_version=?, active_sequence_json=?, updated_epoch=? WHERE head_id = 1",
                (next_lineage_version, next_snap, next_lineage_version, next_lineage_version,
                 json.dumps(sequence, separators=(",", ":")), now),
            )
            self._conn.execute(
                "UPDATE journal_head SET active_snapshot_version = ?, head_lock_version = head_lock_version + 1 WHERE head_id = 1",
                (next_snap,),
            )
            return next_snap, False

        snap_ver, is_replay = self._run_tx(_op)
        return self.get_snapshot(snap_ver), self.get_commit(run_token), is_replay

    def retract_pull_commit(self, run_token: str, reason: str = "late_batch_retraction") -> RetractionResult:
        """Retract a committed pull-run and restore the pre-commit model snapshot head.

        The retracted token's current alarm rows are superseded and the lineage
        watermark/sequence are advanced atomically.  Multi-batch lineage preservation
        (replaying the qualified suffix) is orchestrated by
        ``pultrusion_cure_grad.lineage_replay.LineageReplayCoordinator``; this low-level
        method keeps the original head-rewind semantics used by the audit/fault paths.
        """
        def _op() -> tuple[int, bool]:
            row = self._conn.execute("SELECT * FROM pull_commit_log WHERE run_token = ?", (run_token,)).fetchone()
            if row is None:
                raise KeyError(f"Commit run_token={run_token} not found")
            pre_ver = int(row["pre_snapshot_version"])
            if int(row["retracted"]) == 1:
                return pre_ver, True
            now = int(time.time())
            self._conn.execute("UPDATE pull_commit_log SET retracted = 1, retract_reason = ? WHERE run_token = ?", (reason, run_token))
            self._conn.execute(
                "UPDATE journal_head SET active_snapshot_version = ?, head_lock_version = head_lock_version + 1 WHERE head_id = 1",
                (pre_ver,),
            )
            self._conn.execute(
                "UPDATE quarantined_cavities SET superseded = 1 "
                "WHERE run_token = ? AND COALESCE(superseded, 0) = 0",
                (run_token,),
            )

            lineage = self._conn.execute("SELECT * FROM lineage_head WHERE head_id = 1").fetchone()
            cur_lv = int(lineage["lineage_version"]) if lineage is not None else 0
            sequence = self._load_sequence_json(lineage)
            sequence = [[token, gen] for token, gen in sequence if token != run_token]
            new_lv = cur_lv + 1
            self._conn.execute(
                "UPDATE lineage_batch_state SET status = 'retracted', lineage_version = ?, updated_epoch = ? "
                "WHERE run_token = ? AND generation = 0",
                (new_lv, now, run_token),
            )
            if lineage is None:
                self._conn.execute(
                    "INSERT INTO lineage_head "
                    "(head_id, lineage_version, effective_head_snapshot_version, alarm_version, reconcile_version, "
                    "active_sequence_json, updated_epoch) VALUES (1,?,?,?,?,'[]',?)",
                    (new_lv, pre_ver, new_lv, new_lv, now),
                )
                self._conn.execute(
                    "UPDATE lineage_head SET active_sequence_json = ? WHERE head_id = 1",
                    (json.dumps(sequence, separators=(",", ":")),),
                )
            else:
                self._conn.execute(
                    "UPDATE lineage_head SET lineage_version = ?, effective_head_snapshot_version = ?, "
                    "alarm_version = ?, reconcile_version = ?, active_sequence_json = ?, updated_epoch = ? "
                    "WHERE head_id = 1",
                    (new_lv, pre_ver, new_lv, new_lv, json.dumps(sequence, separators=(",", ":")), now),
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

    def list_quarantined_cavities(
        self, run_token: str | None = None, current_only: bool = True
    ) -> list[QuarantinedCavityRecord]:
        with self._lock:
            sup_clause = "AND COALESCE(superseded, 0) = 0" if current_only else ""
            if run_token is None:
                rows = self._conn.execute(
                    f"SELECT * FROM quarantined_cavities WHERE 1=1 {sup_clause} ORDER BY id DESC LIMIT 200"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    f"SELECT * FROM quarantined_cavities WHERE run_token = ? {sup_clause} ORDER BY id ASC",
                    (run_token,),
                ).fetchall()
            return [
                QuarantinedCavityRecord(
                    str(r["run_token"]), str(r["cavity_code"]), float(r["peak_temp_c"]),
                    float(r["peak_pressure_bar"]), float(r["weight_factor"]), str(r["reason"]), int(r["recorded_epoch"]),
                )
                for r in rows
            ]

    def list_all_quarantined_cavity_rows(self, run_token: str | None = None) -> list[QuarantinedCavityRecord]:
        """Return alarm history including superseded generations (audit trail)."""
        return self.list_quarantined_cavities(run_token=run_token, current_only=False)

    # ------------------------------------------------------------------
    # Lineage versioning, same-number replacement, and atomic rebuild
    # ------------------------------------------------------------------

    @staticmethod
    def _load_sequence_json(lineage: sqlite3.Row | None) -> list[list[Any]]:
        if lineage is None:
            return []
        try:
            data = json.loads(str(lineage["active_sequence_json"] or "[]"))
        except (json.JSONDecodeError, TypeError):
            return []
        return [[str(item[0]), int(item[1])] for item in data if isinstance(item, (list, tuple)) and item]

    @staticmethod
    def _upsert_batch_state(
        conn: sqlite3.Connection, run_token: str, generation: int, seq_position: int, status: str,
        payload_digest: str, policy_version: int, original_pre: int, original_post: int,
        lineage_version: int, now: int,
    ) -> None:
        conn.execute(
            "INSERT INTO lineage_batch_state "
            "(run_token, generation, seq_position, status, payload_digest, policy_version, "
            "original_pre_version, original_post_version, lineage_version, updated_epoch) "
            "VALUES (?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(run_token, generation) DO UPDATE SET seq_position=excluded.seq_position, "
            "status=excluded.status, payload_digest=excluded.payload_digest, "
            "policy_version=excluded.policy_version, original_pre_version=excluded.original_pre_version, "
            "original_post_version=excluded.original_post_version, lineage_version=excluded.lineage_version, "
            "updated_epoch=excluded.updated_epoch",
            (run_token, int(generation), int(seq_position), status, payload_digest, int(policy_version),
             int(original_pre), int(original_post), int(lineage_version), int(now)),
        )

    def get_lineage_head(self) -> LineageHeadState:
        """Read the authoritative same-version lineage watermark and effective sequence."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM lineage_head WHERE head_id = 1").fetchone()
            if row is None:
                return LineageHeadState(0, 1, 0, 0, (), int(time.time()))
            sequence = tuple((token, gen) for token, gen in self._load_sequence_json(row))
            return LineageHeadState(
                int(row["lineage_version"]), int(row["effective_head_snapshot_version"]),
                int(row["alarm_version"]), int(row["reconcile_version"]), sequence, int(row["updated_epoch"]),
            )

    def list_lineage_batch_states(self) -> list[LineageBatchState]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM lineage_batch_state ORDER BY seq_position ASC, generation ASC, run_token ASC"
            ).fetchall()
            return [self._row_to_batch_state(r) for r in rows]

    def get_lineage_batch_state(self, run_token: str, generation: int | None = None) -> LineageBatchState | None:
        with self._lock:
            if generation is None:
                row = self._conn.execute(
                    "SELECT * FROM lineage_batch_state WHERE run_token = ? ORDER BY generation DESC LIMIT 1",
                    (run_token,),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM lineage_batch_state WHERE run_token = ? AND generation = ?",
                    (run_token, int(generation)),
                ).fetchone()
            return self._row_to_batch_state(row) if row is not None else None

    def save_lineage_payload(
        self, run_token: str, generation: int, slice_dicts: Sequence[Sequence[dict[str, Any]]],
        payload_digest: str, policy_version: int,
    ) -> None:
        """Persist the exact replay slices for a same-number replacement generation."""
        def _op() -> None:
            now = int(time.time())
            slice_json = json.dumps([list(samples) for samples in slice_dicts], ensure_ascii=False)
            self._conn.execute(
                "INSERT INTO pull_batch_payloads "
                "(run_token, generation, slice_json, payload_digest, policy_version, created_epoch) "
                "VALUES (?,?,?,?,?,?) ON CONFLICT(run_token, generation) DO UPDATE SET "
                "slice_json=excluded.slice_json, payload_digest=excluded.payload_digest, "
                "policy_version=excluded.policy_version, created_epoch=excluded.created_epoch",
                (run_token, int(generation), slice_json, payload_digest, int(policy_version), now),
            )

        self._run_tx(_op)

    def get_batch_slice_dicts(self, run_token: str, generation: int = 0) -> list[list[dict[str, Any]]] | None:
        """Return persisted replay slices as JSON-ready sample dictionaries."""
        with self._lock:
            row = self._conn.execute(
                "SELECT slice_json FROM pull_batch_payloads WHERE run_token = ? AND generation = ?",
                (run_token, int(generation)),
            ).fetchone()
            if row is None:
                return None
            data = json.loads(str(row["slice_json"]))
            return [[dict(item) for item in slice_samples] for slice_samples in data]

    def get_payload_meta(self, run_token: str, generation: int = 0) -> tuple[str, int] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_digest, policy_version FROM pull_batch_payloads "
                "WHERE run_token = ? AND generation = ?",
                (run_token, int(generation)),
            ).fetchone()
            return (str(row["payload_digest"]), int(row["policy_version"])) if row is not None else None

    def list_canonical_commits(self) -> list[PullCommitRecord]:
        """Return the current canonical lineage chain (one row per logical batch generation)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM lineage_canonical_commits ORDER BY seq_position ASC, run_token ASC"
            ).fetchall()
            return [self._row_to_canonical_commit(r) for r in rows]

    def get_canonical_commit(self, run_token: str, generation: int = 0) -> PullCommitRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM lineage_canonical_commits WHERE run_token = ? AND generation = ?",
                (run_token, int(generation)),
            ).fetchone()
            if row is None:
                raise KeyError(f"Canonical lineage commit for {run_token}#{generation} not found")
            return self._row_to_canonical_commit(row)

    def mark_reconcile_watermark(self, lineage_version: int) -> None:
        def _op() -> None:
            self._conn.execute(
                "UPDATE lineage_head SET reconcile_version = ?, updated_epoch = ? WHERE head_id = 1",
                (int(lineage_version), int(time.time())),
            )

        self._run_tx(_op)

    def persist_lineage_rebuild(self, draft: LineageRebuildDraft) -> LineageRebuildOutcome:
        """Atomically install a rebuilt effective lineage.

        One transaction writes the new immutable snapshot rows, canonical commit chain,
        regenerated current alarm set, the online snapshot head and the single lineage
        watermark, so concurrent readers never observe a mixed version.
        """
        def _op() -> LineageRebuildOutcome:
            head = self._conn.execute("SELECT * FROM lineage_head WHERE head_id = 1").fetchone()
            cur_lv = int(head["lineage_version"]) if head is not None else 0
            if draft.expected_lineage_version is not None and int(draft.expected_lineage_version) != cur_lv:
                raise OptimisticLockError(
                    f"Lineage version conflict: expected={draft.expected_lineage_version}, current={cur_lv}"
                )
            new_lv = cur_lv + 1
            now = int(time.time())
            next_snap = int(self._conn.execute(
                "SELECT COALESCE(MAX(snapshot_version), 0) FROM cure_model_snapshots"
            ).fetchone()[0])
            anchor_ver = int(draft.anchor_snapshot_version)
            chain_versions: list[tuple[int, int]] = []
            prev_post = anchor_ver

            for step in draft.steps:
                next_snap += 1
                pre_ver = prev_post
                post_ver = next_snap
                self._conn.execute(
                    "INSERT INTO cure_model_snapshots "
                    "(snapshot_version, policy_version, step_index, weights_json, bias, last_loss, "
                    "effective_mass, parent_version, created_epoch) VALUES (?,?,?,?,?,?,?,?,?)",
                    (post_ver, int(step.policy_version), int(step.seq_position) + 1,
                     json.dumps([float(w) for w in step.weights]), float(step.bias), float(step.last_loss),
                     float(step.effective_mass), pre_ver, now),
                )
                self._upsert_batch_state(
                    self._conn, step.run_token, int(step.generation), int(step.seq_position), "effective",
                    step.payload_digest, int(step.policy_version), pre_ver, post_ver, new_lv, now,
                )
                chain_versions.append((pre_ver, post_ver))
                prev_post = post_ver

            # The canonical chain is replaced wholesale for this lineage version.
            self._conn.execute("DELETE FROM lineage_canonical_commits")
            for step, (pre_ver, post_ver) in zip(draft.steps, chain_versions):
                self._conn.execute(
                    "INSERT INTO lineage_canonical_commits "
                    "(run_token, generation, seq_position, lineage_version, pre_snapshot_version, "
                    "post_snapshot_version, payload_digest, policy_version, active_count, "
                    "quarantined_count, created_epoch) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (step.run_token, int(step.generation), int(step.seq_position), new_lv, pre_ver, post_ver,
                     step.payload_digest, int(step.policy_version), int(step.active_count),
                     int(step.quarantined_count), now),
                )

            for token, generation in draft.retired_states:
                self._conn.execute(
                    "UPDATE lineage_batch_state SET status = 'retracted', lineage_version = ?, updated_epoch = ? "
                    "WHERE run_token = ? AND generation = ?",
                    (new_lv, now, token, int(generation)),
                )
            for token, generation in draft.superseded_states:
                self._conn.execute(
                    "UPDATE lineage_batch_state SET status = 'superseded', lineage_version = ?, updated_epoch = ? "
                    "WHERE run_token = ? AND generation = ?",
                    (new_lv, now, token, int(generation)),
                )
            for token in draft.retract_commit_tokens:
                self._conn.execute(
                    "UPDATE pull_commit_log SET retracted = 1, retract_reason = COALESCE(NULLIF(retract_reason, ''), ?) "
                    "WHERE run_token = ? AND retracted = 0",
                    (draft.reason, token),
                )

            # Regenerate the current alarm set from the rebuilt effective chain.
            self._conn.execute("UPDATE quarantined_cavities SET superseded = 1 WHERE COALESCE(superseded, 0) = 0")
            alarm_count = 0
            for step in draft.steps:
                for q in step.cavity_records:
                    self._conn.execute(
                        "INSERT INTO quarantined_cavities "
                        "(run_token, cavity_code, peak_temp_c, peak_pressure_bar, weight_factor, reason, "
                        "recorded_epoch, run_generation, lineage_version, superseded) "
                        "VALUES (?,?,?,?,?,?,?,?,?,0)",
                        (q.run_token, q.cavity_code, float(q.peak_temp_c), float(q.peak_pressure_bar),
                         float(q.weight_factor), q.reason, int(q.recorded_epoch), int(step.generation), new_lv),
                    )
                    alarm_count += 1

            tip_ver = chain_versions[-1][1] if chain_versions else anchor_ver
            sequence_json = json.dumps([[token, int(gen)] for token, gen in draft.sequence], separators=(",", ":"))
            self._conn.execute(
                "UPDATE journal_head SET active_snapshot_version = ?, head_lock_version = head_lock_version + 1 "
                "WHERE head_id = 1",
                (tip_ver,),
            )
            if head is None:
                self._conn.execute(
                    "INSERT INTO lineage_head "
                    "(head_id, lineage_version, effective_head_snapshot_version, alarm_version, reconcile_version, "
                    "active_sequence_json, updated_epoch) VALUES (1,?,?,?,?,?,?,?)",
                    (new_lv, tip_ver, new_lv, new_lv, sequence_json, now),
                )
            else:
                self._conn.execute(
                    "UPDATE lineage_head SET lineage_version = ?, effective_head_snapshot_version = ?, "
                    "alarm_version = ?, reconcile_version = ?, active_sequence_json = ?, updated_epoch = ? "
                    "WHERE head_id = 1",
                    (new_lv, tip_ver, new_lv, new_lv, sequence_json, now),
                )
            return LineageRebuildOutcome(new_lv, tip_ver, tuple(chain_versions), alarm_count)

        return self._run_tx(_op)

    @staticmethod
    def _row_to_batch_state(r: sqlite3.Row) -> LineageBatchState:
        return LineageBatchState(
            str(r["run_token"]), int(r["generation"]), int(r["seq_position"]), str(r["status"]),
            str(r["payload_digest"]), int(r["policy_version"]), int(r["original_pre_version"]),
            int(r["original_post_version"]), int(r["lineage_version"]), int(r["updated_epoch"]),
        )

    @staticmethod
    def _row_to_canonical_commit(r: sqlite3.Row) -> PullCommitRecord:
        return PullCommitRecord(
            str(r["run_token"]), str(r["payload_digest"]), int(r["policy_version"]),
            int(r["pre_snapshot_version"]), int(r["post_snapshot_version"]), int(r["active_count"]),
            int(r["quarantined_count"]), False, "", int(r["created_epoch"]),
        )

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
