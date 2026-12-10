"""Unit tests for CLI subcommands and ThreadingHTTPServer JSON API endpoints."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from pultrusion_cure_grad.cli import main as cli_main
from pultrusion_cure_grad.die_bench import generate_pultrusion_samples
from pultrusion_cure_grad.http_api import CureApiApp, create_http_server
from pultrusion_cure_grad.mold_journal import MoldJournalStore


class TestCliAndHttpApi(unittest.TestCase):
    def test_cli_demo_returns_zero_with_passing_parity(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["demo", "--seed", "1102"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "demo")
        self.assertTrue(payload["five_mode_parity_passed"])
        self.assertEqual(payload["five_mode_max_discrepancy"], 0.0)
        self.assertTrue(payload["reconciliation_passed"])

    def test_cli_bench_and_fault_replay_return_zero(self) -> None:
        buf_bench = io.StringIO()
        with redirect_stdout(buf_bench):
            code_bench = cli_main(["bench", "--items", "120", "--batches", "6"])
        self.assertEqual(code_bench, 0)
        bench_data = json.loads(buf_bench.getvalue())
        self.assertTrue(bench_data["linear_bounded_pass"])

        buf_fault = io.StringIO()
        with redirect_stdout(buf_fault):
            code_fault = cli_main(["fault-replay", "--seed", "1102"])
        self.assertEqual(code_fault, 0)
        fault_data = json.loads(buf_fault.getvalue())
        self.assertTrue(fault_data["all_passed"])

    def test_api_direct_dispatch_healthz_routes_and_revisions(self) -> None:
        journal = MoldJournalStore(":memory:")
        try:
            app = CureApiApp(journal)
            s_health, p_health = app.dispatch("GET", "/healthz")
            self.assertEqual(s_health, 200)
            self.assertEqual(p_health["status"], "ok")

            s_routes, p_routes = app.dispatch("GET", "/routes")
            self.assertEqual(s_routes, 200)
            paths = {r["path"] for r in p_routes["routes"]}
            self.assertIn("/api/cure/runs", paths)
            self.assertIn("/api/cure/revisions", paths)
            self.assertIn("/api/cure/retract", paths)
            self.assertIn("/api/cure/audit", paths)

            s_rev, p_rev = app.dispatch("GET", "/api/cure/revisions")
            self.assertEqual(s_rev, 200)
            self.assertEqual(p_rev["active_policy"]["policy_version"], 1)
        finally:
            journal.close()

    def test_api_direct_dispatch_run_audit_and_retract_lifecycle(self) -> None:
        journal = MoldJournalStore(":memory:")
        try:
            app = CureApiApp(journal)
            samples = [s.to_dict() for s in generate_pultrusion_samples(count=16, seed=303)]

            s_run, p_run = app.dispatch(
                "POST",
                "/api/cure/runs",
                body={
                    "run_token": "api-run-1",
                    "mode": "micro_batch",
                    "micro_batch_size": 4,
                    "pad_to_fixed_width": True,
                    "samples": samples,
                },
            )
            self.assertEqual(s_run, 200)
            self.assertEqual(p_run["outcome"]["post_snapshot"]["snapshot_version"], 2)
            self.assertTrue(p_run["reconciliation"]["passed"])

            s_audit, p_audit = app.dispatch("GET", "/api/cure/audit")
            self.assertEqual(s_audit, 200)
            self.assertEqual(p_audit["total_reports"], 1)

            s_ret, p_ret = app.dispatch(
                "POST",
                "/api/cure/retract",
                body={"run_token": "api-run-1", "reason": "late_lab_override"},
            )
            self.assertEqual(s_ret, 200)
            self.assertEqual(p_ret["retraction"]["restored_snapshot"]["snapshot_version"], 1)
        finally:
            journal.close()

    def test_api_validation_and_not_found_errors(self) -> None:
        journal = MoldJournalStore(":memory:")
        try:
            app = CureApiApp(journal)
            s_bad, _ = app.dispatch("POST", "/api/cure/runs", body={"run_token": "", "samples": []})
            self.assertEqual(s_bad, 400)

            s_miss, _ = app.dispatch("POST", "/api/cure/retract", body={"run_token": "does-not-exist"})
            self.assertEqual(s_miss, 404)

            s_404, _ = app.dispatch("GET", "/api/cure/unknown")
            self.assertEqual(s_404, 404)
        finally:
            journal.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server, app = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")

            samples = [s.to_dict() for s in generate_pultrusion_samples(count=8, seed=404)]
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/cure/runs",
                data=json.dumps({"run_token": "smoke-http-1", "samples": samples}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["outcome"]["post_snapshot"]["snapshot_version"], 2)
        finally:
            server.shutdown()
            server.server_close()
            app.journal.close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
