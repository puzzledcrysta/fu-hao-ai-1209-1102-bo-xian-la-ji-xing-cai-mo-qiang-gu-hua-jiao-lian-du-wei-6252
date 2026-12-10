"""Command-line entrypoint for pultrusion_cure_grad demo, bench, fault-replay, and serve."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from pultrusion_cure_grad.cavity_feed.contracts import FeedPolicy
from pultrusion_cure_grad.cure_audit.service import CureAuditService
from pultrusion_cure_grad.cure_step.service import CureStepScheduler
from pultrusion_cure_grad.die_bench.service import (
    generate_pultrusion_samples,
    run_concurrent_flip_replay,
    run_continuous_retraction_benchmark,
    run_five_mode_parity_check,
    run_linear_scale_benchmark,
)
from pultrusion_cure_grad.http_api import run_server
from pultrusion_cure_grad.mold_journal.service import MoldJournalStore
from pultrusion_cure_grad.resin_norm.service import ResinNormalizer


def run_demo_payload(seed: int = 1102) -> dict[str, object]:
    """Run an end-to-end fiberglass pultrusion cure micro-batch demo and parity check."""
    samples = generate_pultrusion_samples(
        count=48,
        seed=seed,
        inject_exotherm_every=16,
        inject_sentinel_every=21,
    )
    journal = MoldJournalStore(":memory:")
    try:
        revised, stats = ResinNormalizer.calibrate_and_publish(
            journal=journal,
            samples=samples,
            expected_active_version=1,
            note="demo calibration revision",
        )
        scheduler = CureStepScheduler(journal=journal)
        audit = CureAuditService(journal=journal)
        outcome = scheduler.run_samples(
            run_token=f"demo-run-{seed}",
            samples=samples,
            mode="micro_batch",
            feed_policy=FeedPolicy(micro_batch_size=8, pad_to_fixed_width=True),
            seed=seed,
            commit=True,
        )
        recon = audit.reconcile_outcome(outcome)
        parity = run_five_mode_parity_check(samples=samples, micro_batch_size=7, seed=seed)
        return {
            "command": "demo",
            "policy_version": revised.policy_version,
            "calibration_sample_count": stats.sample_count,
            "snapshot_version": outcome.post_snapshot.snapshot_version,
            "active_samples": outcome.reduction.active_count,
            "effective_mass_g": round(outcome.reduction.effective_mass, 4),
            "loss": round(outcome.reduction.loss, 6),
            "weights": [round(w, 6) for w in outcome.post_snapshot.weights],
            "bias": round(outcome.post_snapshot.bias, 6),
            "reconciliation_passed": recon.passed,
            "five_mode_parity_passed": parity.all_passed,
            "five_mode_max_discrepancy": parity.max_discrepancy,
            "quarantined_cavities": [
                q.to_dict() for q in journal.list_quarantined_cavities(outcome.run_token)
            ],
        }
    finally:
        journal.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pultrusion_cure_grad",
        description="Fiberglass pultrusion die-cavity resin cure micro-batch gradient engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end cure calibration, step commit, and 5-mode parity check")
    p_demo.add_argument("--seed", type=int, default=1102)

    p_bench = sub.add_parser("bench", help="Run O(N) throughput and tracemalloc memory benchmark")
    p_bench.add_argument("--items", type=int, default=600)
    p_bench.add_argument("--batches", type=int, default=30)
    p_bench.add_argument("--seed", type=int, default=1102)

    p_fault = sub.add_parser("fault-replay", help="Replay concurrent policy flip, lock conflict, and retraction")
    p_fault.add_argument("--seed", type=int, default=1102)

    p_retract_bench = sub.add_parser(
        "retract-bench",
        help="Benchmark consecutive early-batch retraction latency, peak memory, and rerun parity",
    )
    p_retract_bench.add_argument("--batches", type=int, default=20)
    p_retract_bench.add_argument("--samples", type=int, default=24)
    p_retract_bench.add_argument("--retractions", type=int, default=5)
    p_retract_bench.add_argument("--seed", type=int, default=2611)

    p_retraction_bench = sub.add_parser(
        "retraction-bench",
        help="Alias of retract-bench: consecutive retraction latency/memory/parity baseline",
    )
    p_retraction_bench.add_argument("--batches", type=int, default=20)
    p_retraction_bench.add_argument("--samples", type=int, default=24)
    p_retraction_bench.add_argument("--retractions", type=int, default=5)
    p_retraction_bench.add_argument("--seed", type=int, default=2611)

    p_serve = sub.add_parser("serve", help="Start standard-library HTTP API server")
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=18481)
    p_serve.add_argument("--db-path", type=str, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        payload = run_demo_payload(seed=args.seed)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["five_mode_parity_passed"] else 1

    if args.command == "bench":
        report = run_linear_scale_benchmark(items=args.items, batches=args.batches, seed=args.seed)
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0 if report.linear_bounded_pass else 1

    if args.command == "fault-replay":
        report = run_concurrent_flip_replay(seed=args.seed)
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0 if report.all_passed else 1

    if args.command in ("retract-bench", "retraction-bench"):
        report = run_continuous_retraction_benchmark(
            batch_count=args.batches,
            samples_per_batch=args.samples,
            retract_count=args.retractions,
            seed=args.seed,
        )
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0 if report.all_passed else 1

    if args.command == "serve":
        run_server(host=args.host, port=args.port, db_path=args.db_path)
        return 0

    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
