"""Standard-library ThreadingHTTPServer diagnostic API for PPS meltblown roll alignment."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from pps_meltblown.charge_arbiter.service import ChargeArbiterService
from pps_meltblown.corona_accum.service import CoronaAccumService
from pps_meltblown.die_aggregator.service import DieAggregatorService
from pps_meltblown.electret_align.service import ElectretAlignService
from pps_meltblown.filter_audit.service import FilterAuditService
from pps_meltblown.roll_checkpoint.contracts import (
    IdempotencyConflictError,
    OptimisticLockError,
    VersionMismatchError,
)
from pps_meltblown.roll_checkpoint.service import RollCheckpointService
from pps_meltblown.web_slicer.contracts import WebSample, WindingWindow
from pps_meltblown.web_slicer.service import WebSlicerService

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Ledger health and active rule version"},
    {"method": "GET", "path": "/routes", "summary": "List registered diagnostic HTTP routes"},
    {"method": "POST", "path": "/api/rolls/batches", "summary": "Ingest, align, reduce, and commit meltblown roll batch"},
    {"method": "GET", "path": "/api/rolls/checkpoints", "summary": "Inspect active corona checkpoint and ledger summary"},
    {"method": "POST", "path": "/api/rolls/versions/rollback", "summary": "Roll back electret rule version and isolate newer versions"},
    {"method": "GET", "path": "/api/rolls/reconcile", "summary": "Reconcile persisted commits minus late retractions"},
)


class MeltblownApiApp:
    """In-process request dispatcher shared by HTTP handler and direct unit tests."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.checkpoint = RollCheckpointService(db_path=db_path)
        self.slicer = WebSlicerService()
        self.align = ElectretAlignService()
        self.aggregator = DieAggregatorService(self.align)
        self.corona = CoronaAccumService(self.checkpoint)
        self.arbiter = ChargeArbiterService(self.checkpoint, self.corona)
        self.audit = FilterAuditService(
            checkpoint_service=self.checkpoint,
            slicer_service=self.slicer,
            align_service=self.align,
            aggregator_service=self.aggregator,
            corona_service=self.corona,
            arbiter_service=self.arbiter,
        )

    def close(self) -> None:
        self.checkpoint.close()

    def dispatch(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> tuple[int, dict[str, Any]]:
        clean_path = urlparse(path).path.rstrip("/") or "/"
        verb = method.upper()
        try:
            if verb == "GET" and clean_path == "/healthz":
                snap = self.checkpoint.snapshot()
                return int(HTTPStatus.OK), {
                    "status": "ok",
                    "active_version": snap.active_version.version_id,
                    "checkpoint_revision": snap.checkpoint.revision,
                    "committed_batches": snap.committed_batches,
                }
            if verb == "GET" and clean_path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(REGISTERED_ROUTES)}
            if verb == "GET" and clean_path == "/api/rolls/checkpoints":
                snap = self.checkpoint.snapshot()
                return int(HTTPStatus.OK), {
                    "active_version": snap.active_version.to_dict(),
                    "checkpoint": snap.checkpoint.to_dict(),
                    "committed_batches": snap.committed_batches,
                    "retracted_batches": snap.retracted_batches,
                    "quarantined_shards": snap.quarantined_shards,
                    "versions": [v.to_dict() for v in snap.versions],
                }
            if verb == "GET" and clean_path == "/api/rolls/reconcile":
                report = self.audit.reconcile_ledger()
                return int(HTTPStatus.OK), report.to_dict()
            if verb == "POST" and clean_path == "/api/rolls/batches":
                return self._handle_post_batch(body or {})
            if verb == "POST" and clean_path == "/api/rolls/versions/rollback":
                return self._handle_post_rollback(body or {})
            return int(HTTPStatus.NOT_FOUND), {"error": f"Unknown route: {verb} {clean_path}"}
        except (VersionMismatchError, IdempotencyConflictError, OptimisticLockError) as exc:
            return int(HTTPStatus.CONFLICT), {"error": str(exc), "code": type(exc).__name__}
        except (KeyError, ValueError, TypeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": str(exc), "code": type(exc).__name__}

    def _handle_post_batch(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        commit_key = str(payload["commit_key"])
        roll_id = str(payload["roll_id"])
        web_lot = str(payload.get("web_lot", "LOT-PPS-DEFAULT"))
        active = self.checkpoint.get_active_rule_version()
        rule_version = str(payload.get("rule_version", active.version_id))
        rule = self.checkpoint.assert_active_version(rule_version)

        raw_samples = payload.get("samples")
        if not isinstance(raw_samples, list) or not raw_samples:
            raise ValueError("samples must be a non-empty list")
        samples = [WebSample.from_dict(item) for item in raw_samples]

        window = None
        if "window" in payload and payload["window"] is not None:
            win_cfg = payload["window"]
            window = WindingWindow(
                start_epoch_s=int(win_cfg["start_epoch_s"]),
                end_epoch_s=int(win_cfg["end_epoch_s"]),
                rule_version=rule.version_id,
            )

        batch_size = int(payload.get("microbatch_size", 16))
        shards, slice_summary = self.slicer.slice_microbatches(
            samples=samples,
            rule_version=rule.version_id,
            batch_size=batch_size,
            window=window,
        )
        profile = self.align.build_profile(rule)
        aligned_shards, _, agg_report = self.aggregator.aggregate_die_shards(shards, profile)
        expected_rev = payload.get("expected_revision")
        verdict = self.arbiter.arbitrate_and_commit(
            commit_key=commit_key,
            roll_id=roll_id,
            web_lot=web_lot,
            report=agg_report,
            feature_batches=[s.readings for s in aligned_shards],
            expected_revision=int(expected_rev) if expected_rev is not None else None,
        )
        return int(HTTPStatus.OK), {
            "verdict": verdict.to_dict(),
            "aggregate": agg_report.to_dict(),
            "slicing": {
                "total_received": slice_summary.total_received,
                "retained_count": slice_summary.retained_count,
                "masked_count": slice_summary.masked_count,
                "window_dropped_count": slice_summary.window_dropped_count,
                "shard_count": slice_summary.shard_count,
            },
        }

    def _handle_post_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        target_version = str(payload["target_version"])
        reason = str(payload.get("reason", "operator_rollback"))
        result = self.arbiter.rollback_version_and_isolate(
            target_version=target_version, reason=reason
        )
        return int(HTTPStatus.OK), {
            "target_version": result.target_version,
            "isolated_versions": list(result.isolated_versions),
            "reason": result.reason,
        }


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    app: MeltblownApiApp | None = None,
) -> tuple[ThreadingHTTPServer, MeltblownApiApp]:
    """Bind a ThreadingHTTPServer (supports port=0 ephemeral port binding for smoke tests)."""
    api_app = app or MeltblownApiApp()

    class RequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            code, payload = api_app.dispatch("GET", self.path)
            self._send_json(code, payload)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except json.JSONDecodeError:
                self._send_json(int(HTTPStatus.BAD_REQUEST), {"error": "Invalid JSON body"})
                return
            if not isinstance(body, dict):
                self._send_json(int(HTTPStatus.BAD_REQUEST), {"error": "JSON body must be an object"})
                return
            code, payload = api_app.dispatch("POST", self.path, body)
            self._send_json(code, payload)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), RequestHandler)
    return server, api_app
