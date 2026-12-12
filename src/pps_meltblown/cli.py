"""Command-line entrypoints for PPS meltblown electret numerical alignment."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from pps_meltblown.charge_arbiter.service import ChargeArbiterService
from pps_meltblown.corona_accum.service import CoronaAccumService
from pps_meltblown.die_aggregator.service import DieAggregatorService
from pps_meltblown.electret_align.service import ElectretAlignService
from pps_meltblown.filter_audit.service import FilterAuditService
from pps_meltblown.http_api import MeltblownApiApp, create_http_server
from pps_meltblown.roll_checkpoint.service import RollCheckpointService
from pps_meltblown.web_slicer.contracts import WindingWindow
from pps_meltblown.web_slicer.service import WebSlicerService


def run_demo(db_path: str = ":memory:") -> dict[str, object]:
    """Execute end-to-end PPS meltblown microbatch pipeline and return diagnostic JSON."""
    ckpt = RollCheckpointService(db_path=db_path)
    slicer = WebSlicerService()
    align = ElectretAlignService()
    aggregator = DieAggregatorService(align)
    corona = CoronaAccumService(ckpt)
    arbiter = ChargeArbiterService(ckpt, corona)
    audit = FilterAuditService(ckpt, slicer, align, aggregator, corona, arbiter)

    try:
        rule = ckpt.get_active_rule_version()
        profile = align.build_profile(rule)

        # Roll 1: nominal meltblown web with edge trim + electrometer sentinels
        roll1 = audit.generate_roll_samples(
            count=60,
            roll_id="PPS-R2604-001",
            web_lot="LOT-PPS-88A",
            seed=1713,
            include_sentinels=True,
            include_edge_trim=True,
        )
        win1 = WindingWindow(
            start_epoch_s=roll1[0].event_epoch_s,
            end_epoch_s=roll1[-1].event_epoch_s + 1,
            rule_version=rule.version_id,
        )
        shards1, _ = slicer.slice_microbatches(roll1, rule.version_id, batch_size=(5, 11, 16), window=win1)
        aligned1, _, report1 = aggregator.aggregate_die_shards(shards1, profile)
        verdict1 = arbiter.arbitrate_and_commit(
            commit_key="DEMO-PPS-R2604-001",
            roll_id="PPS-R2604-001",
            web_lot="LOT-PPS-88A",
            report=report1,
            feature_batches=[s.readings for s in aligned1],
        )

        # Roll 2: arc-breakdown defect on Z03-RIGHT triggering quarantine
        roll2 = audit.generate_roll_samples(
            count=36,
            roll_id="PPS-R2604-002",
            web_lot="LOT-PPS-88A",
            base_epoch_s=roll1[-1].event_epoch_s + 20,
            seed=1714,
            include_edge_trim=True,
            arc_zone="Z03-RIGHT",
        )
        shards2, _ = slicer.shard_by_die_zone(roll2, rule.version_id, pad_multiple=4)
        aligned2, _, report2 = aggregator.aggregate_die_shards(shards2, profile)
        verdict2 = arbiter.arbitrate_and_commit(
            commit_key="DEMO-PPS-R2604-002",
            roll_id="PPS-R2604-002",
            web_lot="LOT-PPS-88A",
            report=report2,
            feature_batches=[s.readings for s in aligned2],
        )

        reconcile = audit.reconcile_ledger(rule.version_id)
        return {
            "command": "demo",
            "active_version": rule.version_id,
            "roll_1_status": verdict1.status,
            "roll_2_status": verdict2.status,
            "batch_drift_pct": verdict2.batch_drift_pct,
            "quarantine_count": reconcile.quarantined_shards,
            "net_active_count": reconcile.net_active_count,
            "net_mean_decay": round(reconcile.net_mean_decay, 6),
            "checkpoint_revision": reconcile.checkpoint_revision,
            "reconciled": reconcile.reconciled,
            "reconcile_digest": reconcile.reconcile_digest,
            "roll_1_digest": report1.digest_hex,
        }
    finally:
        ckpt.close()


def run_bench(items: int, batch_size: int) -> dict[str, object]:
    """Run O(N) linear scaling benchmark and return structured metrics."""
    audit = FilterAuditService()
    result = audit.run_linear_benchmark(items=items, batch_size=batch_size)
    return {"command": "bench", **result.to_dict()}


def run_fault_replay() -> dict[str, object]:
    """Replay 5-mode numerical equivalence and version-swap isolation scenarios."""
    audit = FilterAuditService()
    parity = audit.run_five_mode_parity()
    isolation = audit.run_version_swap_isolation_replay()
    return {
        "command": "fault-replay",
        "overall_passed": parity.passed and isolation.passed,
        "five_mode_parity": parity.to_dict(),
        "version_swap_isolation": isolation.to_dict(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pps_meltblown",
        description="PPS meltblown electret charge-decay microbatch alignment CLI",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    demo_p = sub.add_parser("demo", help="Run end-to-end PPS meltblown alignment demo")
    demo_p.add_argument("--db", default=":memory:", help="SQLite ledger path (default :memory:)")

    bench_p = sub.add_parser("bench", help="Run linear throughput and peak-memory benchmark")
    bench_p.add_argument("--items", type=int, default=1000, help="Number of meltblown samples")
    bench_p.add_argument("--batch-size", type=int, default=32, help="Microbatch size")

    sub.add_parser("fault-replay", help="Replay 5-mode parity and version rollback isolation")

    serve_p = sub.add_parser("serve", help="Start diagnostic ThreadingHTTPServer")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8080, help="Bind port")
    serve_p.add_argument(
        "--db",
        default=os.environ.get("PPS_MELTBLOWN_DB", ":memory:"),
        help="SQLite ledger path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "demo":
        print(json.dumps(run_demo(db_path=args.db), ensure_ascii=False, indent=2))
        return 0
    if args.subcommand == "bench":
        print(json.dumps(run_bench(items=args.items, batch_size=args.batch_size), ensure_ascii=False, indent=2))
        return 0
    if args.subcommand == "fault-replay":
        payload = run_fault_replay()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["overall_passed"] else 1
    if args.subcommand == "serve":
        app = MeltblownApiApp(db_path=args.db)
        server, _ = create_http_server(host=args.host, port=args.port, app=app)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            app.close()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
