"""Standard-library ThreadingHTTPServer JSON API for pultrusion cure gradient runs."""

from __future__ import annotations

import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from pultrusion_cure_grad.cavity_feed.contracts import CavitySample, FeedPolicy
from pultrusion_cure_grad.cure_audit.service import CureAuditService
from pultrusion_cure_grad.cure_step.service import CureStepScheduler
from pultrusion_cure_grad.lineage_replay import LineageReplayCoordinator
from pultrusion_cure_grad.lineage_replay.contracts import LineageReplayError
from pultrusion_cure_grad.mold_journal.contracts import (
    OptimisticLockError,
    PolicyVersionMismatchError,
)
from pultrusion_cure_grad.mold_journal.service import MoldJournalStore

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and SQLite WAL status"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP API routes"},
    {"method": "POST", "path": "/api/cure/runs", "summary": "Execute a version-pinned micro-batch cure run; same-token retest replaces a retracted generation"},
    {"method": "POST", "path": "/api/cure/resubmit", "summary": "Alias of /api/cure/runs for same-number retest submission after retraction"},
    {"method": "GET", "path": "/api/cure/revisions", "summary": "Inspect policy revisions, latest model snapshot, current alarms and lineage watermark"},
    {"method": "GET", "path": "/api/cure/alarms", "summary": "Current version-aligned cavity quarantine alarms with lineage watermark"},
    {"method": "POST", "path": "/api/cure/retract", "summary": "Retract a batch with lineage-preserving replay or roll back policy revision"},
    {"method": "GET", "path": "/api/cure/audit", "summary": "Retrieve reconciliation reports and drift hold queue"},
    {"method": "GET", "path": "/api/cure/lineage", "summary": "Same-version lineage view: snapshot head, alarms, canonical chain and reconciliation watermark"},
)


class CureApiApp:
    """In-process HTTP request dispatcher backed by MoldJournalStore and CureAuditService."""

    def __init__(self, journal: MoldJournalStore) -> None:
        self.journal = journal
        self.scheduler = CureStepScheduler(journal=journal)
        self.audit = CureAuditService(journal=journal)
        self.lineage = LineageReplayCoordinator(
            journal=journal, scheduler=self.scheduler, audit=self.audit
        )
        self.audit.attach_lineage(self.lineage)

    def dispatch(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Route one HTTP request and return (status_code, json_payload)."""
        clean_path = urlparse(path).path.rstrip("/") or "/"
        verb = method.upper()

        if verb == "GET" and clean_path == "/healthz":
            lineage_head = self.journal.get_lineage_head()
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "pultrusion_cure_grad",
                "journal_mode": self.journal.journal_mode(),
                "active_policy_version": self.journal.get_active_policy().policy_version,
                "latest_snapshot_version": self.journal.get_latest_snapshot().snapshot_version,
                "lineage_version": lineage_head.lineage_version,
                "lineage_snapshot_version": lineage_head.effective_head_snapshot_version,
                "lineage_alarm_version": lineage_head.alarm_version,
                "lineage_reconcile_version": lineage_head.reconcile_version,
            }

        if verb == "GET" and clean_path == "/routes":
            return HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)}

        if verb == "GET" and clean_path == "/api/cure/revisions":
            return self._handle_get_revisions()

        if verb == "GET" and clean_path == "/api/cure/audit":
            return HTTPStatus.OK, self.audit.summary()

        if verb == "GET" and clean_path == "/api/cure/lineage":
            return HTTPStatus.OK, {"lineage": self.lineage.view_dict()}

        if verb == "GET" and clean_path == "/api/cure/alarms":
            return HTTPStatus.OK, {
                "alarms": [q.to_dict() for q in self.journal.list_quarantined_cavities()],
                "lineage": self.lineage.status_dict(),
            }

        if verb == "POST" and clean_path in ("/api/cure/runs", "/api/cure/resubmit"):
            return self._handle_post_runs(body or {})

        if verb == "POST" and clean_path == "/api/cure/retract":
            return self._handle_post_retract(body or {})

        return HTTPStatus.NOT_FOUND, {
            "error": "not_found",
            "message": f"No route registered for {verb} {clean_path}",
        }

    def _handle_get_revisions(self) -> tuple[int, dict[str, Any]]:
        active_policy = self.journal.get_active_policy()
        latest_snap = self.journal.get_latest_snapshot()
        policies = [p.to_dict() for p in self.journal.list_policies()]
        commits = [c.to_dict() for c in self.journal.list_commits(limit=25)]
        quarantined = [q.to_dict() for q in self.journal.list_quarantined_cavities()]
        return HTTPStatus.OK, {
            "active_policy": active_policy.to_dict(),
            "latest_snapshot": latest_snap.to_dict(),
            "revisions": policies,
            "recent_commits": commits,
            "quarantined_cavities": quarantined,
            "lineage": self.lineage.status_dict(),
        }

    def _handle_post_runs(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        run_token = str(payload.get("run_token", "")).strip()
        if not run_token:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "message": "run_token is required"}

        raw_samples = payload.get("samples")
        if not isinstance(raw_samples, list) or not raw_samples:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "message": "samples must be a non-empty list"}

        try:
            samples = [CavitySample.from_dict(item) for item in raw_samples]
        except (KeyError, TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_sample", "message": str(exc)}

        mode = str(payload.get("mode", "micro_batch"))
        micro_batch_size = int(payload.get("micro_batch_size", 8))
        pad_to_fixed_width = bool(payload.get("pad_to_fixed_width", True))
        cutoff_raw = payload.get("cutoff_epoch")
        cutoff_epoch = int(cutoff_raw) if cutoff_raw is not None else None
        seed = int(payload.get("seed", 1102))

        feed_policy = FeedPolicy(
            micro_batch_size=micro_batch_size,
            pad_to_fixed_width=pad_to_fixed_width,
            cutoff_epoch=cutoff_epoch,
            deduplicate_pull_ids=True,
        )

        try:
            submitted = self.lineage.submit(
                run_token=run_token,
                samples=samples,
                mode=mode,
                feed_policy=feed_policy,
                seed=seed,
            )
        except (OptimisticLockError, PolicyVersionMismatchError) as exc:
            return HTTPStatus.CONFLICT, {"error": "version_conflict", "message": str(exc)}
        except LineageReplayError as exc:
            return HTTPStatus.CONFLICT, {"error": "lineage_replay_unavailable", "message": str(exc)}
        except KeyError as exc:
            return HTTPStatus.NOT_FOUND, {"error": "not_found", "message": str(exc)}
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_parameters", "message": str(exc)}

        return HTTPStatus.OK, {
            "outcome": submitted.outcome.to_dict(),
            "reconciliation": submitted.reconciliation.to_dict() if submitted.reconciliation else None,
            "lineage": self.lineage.status_dict(),
            "lineage_version": submitted.lineage_version,
            "idempotent_replay": submitted.idempotent_replay,
            "rebuilt": submitted.rebuilt,
            "rebuild": submitted.report.to_dict() if submitted.report is not None else None,
        }

    def _handle_post_retract(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        run_token = payload.get("run_token")
        rollback_ver = payload.get("rollback_policy_version")

        if run_token is None and rollback_ver is None:
            return HTTPStatus.BAD_REQUEST, {
                "error": "invalid_request",
                "message": "Provide run_token or rollback_policy_version",
            }

        response: dict[str, Any] = {}
        try:
            if run_token is not None:
                reason = str(payload.get("reason", "api_late_batch_retraction"))
                retraction = self.audit.retract_and_resolve(run_token=str(run_token), reason=reason)
                rich_report = getattr(retraction, "report", None)
                if hasattr(retraction, "to_dict") and rich_report is not None:
                    rich = retraction.to_dict()
                    response["retraction"] = {
                        "run_token": rich["run_token"],
                        "already_retracted": rich["already_retracted"],
                        "restored_snapshot": rich["restored_snapshot"],
                        "retracted_commit": rich["retracted_commit"],
                    }
                    response["lineage_version"] = rich["lineage_version"]
                    response["rebuilt"] = rich["rebuilt"]
                    response["rebuild"] = rich["rebuild"]
                    response["lineage"] = rich["lineage"]
                else:
                    response["retraction"] = {
                        "run_token": retraction.run_token,
                        "already_retracted": retraction.already_retracted,
                        "restored_snapshot": retraction.restored_snapshot.to_dict(),
                        "retracted_commit": retraction.retracted_commit.to_dict(),
                    }
                    response["lineage"] = self.lineage.status_dict()
            if rollback_ver is not None:
                rolled = self.journal.rollback_policy_version(int(rollback_ver))
                response["rolled_back_policy"] = rolled.to_dict()
        except KeyError as exc:
            return HTTPStatus.NOT_FOUND, {"error": "not_found", "message": str(exc)}
        except (OptimisticLockError, PolicyVersionMismatchError) as exc:
            return HTTPStatus.CONFLICT, {"error": "version_conflict", "message": str(exc)}
        except LineageReplayError as exc:
            return HTTPStatus.CONFLICT, {"error": "lineage_replay_unavailable", "message": str(exc)}
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_parameters", "message": str(exc)}

        return HTTPStatus.OK, response


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 18481,
    db_path: str | Path = ":memory:",
) -> tuple[ThreadingHTTPServer, CureApiApp]:
    """Instantiate a ThreadingHTTPServer bound to the given host/port and SQLite journal."""
    journal = MoldJournalStore(db_path=db_path)
    app = CureApiApp(journal=journal)

    class _CureRequestHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            status, payload = app.dispatch("GET", self.path)
            self._write_json(status, payload)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._write_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "message": str(exc)})
                return
            status, payload = app.dispatch("POST", self.path, body=body)
            self._write_json(status, payload)

        def _write_json(self, status: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, port), _CureRequestHandler)
    return server, app


def run_server(
    host: str | None = None,
    port: int | None = None,
    db_path: str | Path | None = None,
) -> None:
    """Start the blocking HTTP server using CLI arguments or environment defaults."""
    resolved_host = host or os.environ.get("PULTRUSION_HOST", "127.0.0.1")
    resolved_port = int(port if port is not None else os.environ.get("PULTRUSION_PORT", "18481"))
    resolved_db = db_path if db_path is not None else os.environ.get("PULTRUSION_DB_PATH", ":memory:")
    server, app = create_http_server(host=resolved_host, port=resolved_port, db_path=resolved_db)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        app.journal.close()
