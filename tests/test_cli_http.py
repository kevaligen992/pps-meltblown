"""Integration tests for CLI commands, direct HTTP dispatch, and live ThreadingHTTPServer."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from pps_meltblown.cli import main as cli_main
from pps_meltblown.filter_audit import FilterAuditService
from pps_meltblown.http_api import MeltblownApiApp, create_http_server


class TestCliAndHttp(unittest.TestCase):
    def test_cli_demo_outputs_valid_reconciled_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "demo")
        self.assertTrue(payload["reconciled"])
        self.assertGreaterEqual(payload["quarantine_count"], 1)
        self.assertEqual(len(payload["reconcile_digest"]), 64)

    def test_cli_bench_outputs_throughput_and_peak_memory(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "300", "--batch-size", "32"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "bench")
        self.assertEqual(payload["items"], 300)
        self.assertGreater(payload["items_per_sec"], 0.0)
        self.assertGreater(payload["peak_memory_kb"], 0.0)
        self.assertTrue(payload["linear_ok"])

    def test_cli_fault_replay_passes_five_mode_and_version_isolation(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["fault-replay"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["overall_passed"])
        self.assertTrue(payload["five_mode_parity"]["passed"])
        self.assertTrue(payload["version_swap_isolation"]["passed"])

    def test_http_direct_dispatch_batch_ingest_reconcile_and_rollback(self) -> None:
        app = MeltblownApiApp(":memory:")
        try:
            code, health = app.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["active_version"], "electret-v1")

            samples = [
                s.to_dict()
                for s in FilterAuditService.generate_roll_samples(count=18, roll_id="PPS-HTTP-1")
            ]
            code, ingested = app.dispatch(
                "POST",
                "/api/rolls/batches",
                {
                    "commit_key": "HTTP-BATCH-1",
                    "roll_id": "PPS-HTTP-1",
                    "web_lot": "LOT-HTTP",
                    "rule_version": "electret-v1",
                    "microbatch_size": 5,
                    "samples": samples,
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(ingested["verdict"]["status"], "ACCEPTED")

            code, ckpt = app.dispatch("GET", "/api/rolls/checkpoints")
            self.assertEqual(code, 200)
            self.assertEqual(ckpt["committed_batches"], 1)
            self.assertEqual(ckpt["checkpoint"]["revision"], 2)

            app.checkpoint.register_rule_version("electret-v2", 42.0, 50.0, 3.5, activate=True)
            code, rb = app.dispatch(
                "POST",
                "/api/rolls/versions/rollback",
                {"target_version": "electret-v1", "reason": "api_rollback_test"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(rb["isolated_versions"], ["electret-v2"])

            code, rec = app.dispatch("GET", "/api/rolls/reconcile")
            self.assertEqual(code, 200)
            self.assertTrue(rec["reconciled"])
        finally:
            app.close()

    def test_http_direct_dispatch_conflict_and_validation_errors(self) -> None:
        app = MeltblownApiApp(":memory:")
        try:
            code, _ = app.dispatch("POST", "/api/rolls/batches", {"commit_key": "BAD", "roll_id": "R1", "samples": []})
            self.assertEqual(code, 400)

            samples = [s.to_dict() for s in FilterAuditService.generate_roll_samples(count=6)]
            code, err = app.dispatch(
                "POST",
                "/api/rolls/batches",
                {
                    "commit_key": "STALE-V",
                    "roll_id": "R1",
                    "rule_version": "electret-v99",
                    "samples": samples,
                },
            )
            self.assertEqual(code, 409)
            self.assertEqual(err["code"], "VersionMismatchError")

            code, _ = app.dispatch("GET", "/api/rolls/does-not-exist")
            self.assertEqual(code, 404)
        finally:
            app.close()

    def test_live_threading_http_server_ephemeral_port_smoke(self) -> None:
        server, app = create_http_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "ok")

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/routes", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                routes_body = json.loads(resp.read().decode("utf-8"))
                paths = {r["path"] for r in routes_body["routes"]}
                self.assertIn("/api/rolls/batches", paths)
                self.assertIn("/api/rolls/reconcile", paths)
        finally:
            server.shutdown()
            server.server_close()
            app.close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
