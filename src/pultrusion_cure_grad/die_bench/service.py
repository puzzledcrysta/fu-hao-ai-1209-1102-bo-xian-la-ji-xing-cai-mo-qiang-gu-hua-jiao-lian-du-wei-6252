"""Five-mode equivalence verifier, concurrent flip fault replay, and linear benchmark."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from pultrusion_cure_grad.cavity_feed.contracts import CavitySample, FeedPolicy
from pultrusion_cure_grad.cure_audit.service import CureAuditService, compare_outcomes
from pultrusion_cure_grad.cure_step.service import CureStepScheduler
from pultrusion_cure_grad.lineage_replay.service import LineageReplayCoordinator
from pultrusion_cure_grad.mold_journal.contracts import (
    OptimisticLockError,
    PolicyVersionMismatchError,
)
from pultrusion_cure_grad.mold_journal.service import MoldJournalStore
from pultrusion_cure_grad.resin_norm.service import ResinNormalizer

from .contracts import (
    ConcurrentFlipReport,
    ContinuousRetractionBenchReport,
    FiveModeParityReport,
    LinearScaleBenchReport,
)

DEFAULT_CAVITIES: tuple[str, ...] = ("CAV-A1", "CAV-A2", "CAV-B1", "CAV-B2")

# Acceptance baselines for consecutive early-batch retractions on the reference
# scale (20 batches x 24 samples, 5 consecutive retractions). The replay is exact
# and streaming; these bounds keep recomputation from dragging the production line.
CONTINUOUS_RETRACT_TOTAL_LATENCY_BASELINE_MS = 10000.0
CONTINUOUS_RETRACT_MAX_CALL_LATENCY_MS = 3000.0
CONTINUOUS_RETRACT_MEMORY_BASELINE_KIB = 32768.0


def generate_pultrusion_samples(
    count: int = 80,
    seed: int = 1102,
    cavities: Sequence[str] = DEFAULT_CAVITIES,
    base_temp_offset: float = 0.0,
    inject_exotherm_every: int = 0,
    inject_sentinel_every: int = 0,
    start_epoch: int = 1765200000,
) -> list[CavitySample]:
    """Generate deterministic fiberglass pultrusion die-cavity cure telemetry samples."""
    rng = random.Random(seed)
    samples: list[CavitySample] = []
    for idx in range(count):
        cavity = cavities[idx % len(cavities)]
        speed = round(rng.uniform(0.55, 1.65), 4)
        temp = round(rng.uniform(152.0, 186.0), 4)
        visc = round(rng.uniform(700.0, 1320.0), 3)
        cat = round(rng.uniform(1.0, 2.1), 4)
        fvf = round(rng.uniform(0.54, 0.66), 4)
        press = round(rng.uniform(10.0, 29.0), 3)
        mass = round(rng.uniform(14.0, 32.0), 3)
        raw_cure = (
            83.5 - 4.2 * (speed - 1.10) + 0.38 * (temp - 168.0) + 3.1 * (cat - 1.50)
            - 0.004 * (visc - 980.0) + 6.0 * (fvf - 0.60) + 0.12 * (press - 18.5) + rng.gauss(0.0, 0.45)
        )
        cure = round(max(55.0, min(99.5, raw_cure)), 4)
        if inject_exotherm_every > 0 and (idx + 1) % inject_exotherm_every == 0:
            temp, press = 216.5 + (idx % 5), 48.0 + (idx % 3)
        if inject_sentinel_every > 0 and (idx + 1) % inject_sentinel_every == 0:
            visc = -999.0 if idx % 2 == 0 else float("nan")
        samples.append(CavitySample(
            f"PULL-{seed}-{idx:06d}", cavity, speed, temp + base_temp_offset, visc,
            cat, fvf, press, cure, mass, False, start_epoch + idx * 5,
        ))
    return samples


def run_five_mode_parity_check(
    samples: Sequence[CavitySample] | None = None,
    micro_batch_size: int = 7,
    tolerance: float = 1e-12,
    seed: int = 1102,
    poison_pad_value: float = 99999.0,
) -> FiveModeParityReport:
    """Replay the identical dataset across five execution modes and verify strict parity."""
    dataset = list(samples) if samples is not None else generate_pultrusion_samples(
        count=64, seed=seed, inject_exotherm_every=19, inject_sentinel_every=23
    )
    journal = MoldJournalStore(":memory:")
    try:
        ResinNormalizer.calibrate_and_publish(journal, dataset, 1, note="five-mode parity calibration")
        scheduler = CureStepScheduler(journal)
        feed_policy = FeedPolicy(micro_batch_size=micro_batch_size, pad_to_fixed_width=True, deduplicate_pull_ids=True)
        baseline = scheduler.run_samples("parity-single", dataset, "single_record", feed_policy, seed, commit=False)

        comparisons = []
        for mode in ("micro_batch", "full_batch", "shuffled_arrival", "cavity_sharded"):
            out = scheduler.run_samples(
                f"parity-{mode}", dataset, mode, feed_policy, seed + 17, poison_pad_value, commit=False
            )
            comparisons.append(compare_outcomes(baseline, out, "single_record", mode, tolerance))

        max_disc = max((c.max_overall_diff for c in comparisons), default=0.0)
        return FiveModeParityReport(
            len(dataset), micro_batch_size, baseline.policy_version, tolerance,
            all(c.within_tolerance for c in comparisons), max_disc, baseline.reduction.loss,
            baseline.reduction.effective_mass, baseline.post_snapshot.weights,
            baseline.post_snapshot.bias, tuple(comparisons),
        )
    finally:
        journal.close()


def run_concurrent_flip_replay(seed: int = 1102) -> ConcurrentFlipReport:
    """Replay concurrent policy flip, snapshot race, late retraction, and policy rollback."""
    dataset_a = generate_pultrusion_samples(count=24, seed=seed)
    dataset_b = generate_pultrusion_samples(count=18, seed=seed + 99)
    journal = MoldJournalStore(":memory:")
    try:
        scheduler = CureStepScheduler(journal)
        audit = CureAuditService(journal)
        feed_policy = FeedPolicy(micro_batch_size=6, pad_to_fixed_width=True)

        snap_before_flip = journal.get_latest_snapshot()
        flipped = False

        def flip_policy_hook(slice_idx: int) -> None:
            nonlocal flipped
            if slice_idx == 1 and not flipped:
                flipped = True
                ResinNormalizer.calibrate_and_publish(journal, dataset_b, 1, note="mid-run policy flip")

        policy_flip_rejected = False
        try:
            scheduler.run_samples("fault-policy-flip", dataset_a, "micro_batch", feed_policy, mid_run_hook=flip_policy_hook)
        except PolicyVersionMismatchError:
            policy_flip_rejected = True

        snap_after_flip = journal.get_latest_snapshot()
        policy_flip_clean = (
            snap_after_flip.snapshot_version == snap_before_flip.snapshot_version
            and snap_after_flip.weights == snap_before_flip.weights
            and snap_after_flip.bias == snap_before_flip.bias
        )

        raced = False
        active_ver = journal.get_active_policy().policy_version
        snap_before_race = journal.get_latest_snapshot()

        def race_commit_hook(slice_idx: int) -> None:
            nonlocal raced
            if slice_idx == 1 and not raced:
                raced = True
                scheduler.run_samples("fault-winner-commit", dataset_b[:6], "full_batch", commit=True)

        snapshot_conflict_rejected = False
        try:
            scheduler.run_samples("fault-loser-commit", dataset_a, "micro_batch", feed_policy, mid_run_hook=race_commit_hook)
        except OptimisticLockError:
            snapshot_conflict_rejected = True

        winner_snap = journal.get_latest_snapshot()
        snapshot_conflict_clean = (
            winner_snap.snapshot_version == snap_before_race.snapshot_version + 1
            and journal.get_commit("fault-winner-commit").post_snapshot_version == winner_snap.snapshot_version
        )

        late_outcome = scheduler.run_samples("fault-late-batch", dataset_b, "micro_batch", feed_policy, commit=True)
        audit.reconcile_outcome(late_outcome)
        retraction = audit.retract_and_resolve("fault-late-batch", reason="delayed_dsc_lab_mismatch")
        head_after = journal.get_latest_snapshot()
        retraction_restored = (
            head_after.snapshot_version == winner_snap.snapshot_version
            and head_after.weights == winner_snap.weights
            and retraction.retracted_commit.retracted
        )

        rolled = journal.rollback_policy_version(1)
        post_rb = scheduler.run_samples("fault-post-rollback", dataset_a[:12], "micro_batch", feed_policy, commit=True)
        rollback_isolated = (
            rolled.policy_version == 1 and active_ver == 2
            and post_rb.policy_version == 1 and post_rb.post_snapshot.policy_version == 1
        )

        all_ok = all((
            policy_flip_rejected, policy_flip_clean, snapshot_conflict_rejected,
            snapshot_conflict_clean, retraction_restored, rollback_isolated,
        ))
        return ConcurrentFlipReport(
            policy_flip_rejected, policy_flip_clean, snapshot_conflict_rejected,
            snapshot_conflict_clean, retraction_restored, rollback_isolated, all_ok,
            {
                "active_policy_after_rollback": journal.get_active_policy().policy_version,
                "final_snapshot_version": journal.get_latest_snapshot().snapshot_version,
                "commit_count": len(journal.list_commits()),
            },
        )
    finally:
        journal.close()


def run_linear_scale_benchmark(items: int = 600, batches: int = 30, seed: int = 1102) -> LinearScaleBenchReport:
    """Measure O(N) runtime scaling and bounded tracemalloc footprint across micro-batches."""
    if items <= 0 or batches <= 0:
        raise ValueError(f"items and batches must be positive, got items={items}, batches={batches}")

    batch_size = max(1, math.ceil(items / batches))
    full_samples = generate_pultrusion_samples(items, seed, inject_exotherm_every=41, inject_sentinel_every=53)
    half_samples = full_samples[: max(10, items // 2)]

    journal = MoldJournalStore(":memory:")
    try:
        scheduler = CureStepScheduler(journal)
        feed_policy = FeedPolicy(micro_batch_size=batch_size, pad_to_fixed_width=True)

        t0_half = time.perf_counter()
        scheduler.run_samples("bench-half", half_samples, "micro_batch", feed_policy, commit=False)
        half_ms = max(0.01, (time.perf_counter() - t0_half) * 1000.0)

        t0 = time.perf_counter()
        outcome = scheduler.run_samples("bench-full", full_samples, "micro_batch", feed_policy, commit=True)
        elapsed_ms = max(0.01, (time.perf_counter() - t0) * 1000.0)

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()
        scheduler.run_samples("bench-mem-probe", full_samples, "micro_batch", feed_policy, commit=False)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        peak_kib = peak_bytes / 1024.0
        return LinearScaleBenchReport(
            items, batches, batch_size, elapsed_ms, half_ms, elapsed_ms / half_ms,
            items / (elapsed_ms / 1000.0), peak_kib, outcome.reduction.loss,
            outcome.reduction.active_count, peak_kib < 32768.0 and elapsed_ms < 5000.0,
        )
    finally:
        journal.close()


def _retract_bench_samples(index: int, count: int, seed: int) -> list[CavitySample]:
    """Deterministic per-batch telemetry for the continuous-retraction benchmark."""
    return generate_pultrusion_samples(
        count=count,
        seed=seed + index * 101,
        inject_exotherm_every=8,
        inject_sentinel_every=11,
    )


def run_continuous_retraction_benchmark(
    batch_count: int = 20,
    samples_per_batch: int = 24,
    retract_count: int = 5,
    seed: int = 2611,
    latency_baseline_ms: float = CONTINUOUS_RETRACT_TOTAL_LATENCY_BASELINE_MS,
    max_call_latency_ms: float = CONTINUOUS_RETRACT_MAX_CALL_LATENCY_MS,
    memory_baseline_kib: float = CONTINUOUS_RETRACT_MEMORY_BASELINE_KIB,
) -> ContinuousRetractionBenchReport:
    """Measure consecutive early retractions against latency/memory baselines and parity.

    The scenario commits ``batch_count`` qualified-ish micro-batches, then withdraws the
    earliest ``retract_count`` batches one by one through the lineage coordinator (each
    retraction replays the surviving suffix). Final online weights must equal a fresh
    rerun of the surviving batches; wall time and tracemalloc peak must stay under the
    published baselines.
    """
    if batch_count <= 0 or samples_per_batch <= 0:
        raise ValueError("batch_count and samples_per_batch must be positive")
    if retract_count < 0 or retract_count > batch_count:
        raise ValueError("retract_count must be within [0, batch_count]")

    feed_policy = FeedPolicy(micro_batch_size=6, pad_to_fixed_width=True)
    journal = MoldJournalStore(":memory:")
    try:
        scheduler = CureStepScheduler(journal)
        coordinator = LineageReplayCoordinator(journal, scheduler=scheduler, audit=None)

        # Commit the original chain. Samples are persisted as replay slices in the
        # ledger; the benchmark does not retain the full dataset in process memory.
        for index in range(batch_count):
            samples = _retract_bench_samples(index, samples_per_batch, seed)
            scheduler.run_samples(
                f"LR-{index:02d}", samples, "micro_batch", feed_policy, seed=5000 + index, commit=True
            )

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()

        per_retract_ms: list[float] = []
        started_all = time.perf_counter()
        for index in range(retract_count):
            started = time.perf_counter()
            coordinator.retract(f"LR-{index:02d}", reason="continuous_retraction_benchmark")
            per_retract_ms.append(max(0.01, (time.perf_counter() - started) * 1000.0))
        total_elapsed_ms = max(0.01, (time.perf_counter() - started_all) * 1000.0)
        _current, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        peak_memory_kib = peak_bytes / 1024.0

        # Independent reference: fresh ledger containing exactly the surviving batches.
        reference_journal = MoldJournalStore(":memory:")
        try:
            reference_scheduler = CureStepScheduler(reference_journal)
            last_reference = None
            for index in range(retract_count, batch_count):
                surviving = _retract_bench_samples(index, samples_per_batch, seed)
                last_reference = reference_scheduler.run_samples(
                    f"REF-{index:02d}", surviving, "micro_batch", feed_policy,
                    seed=5000 + index, commit=True,
                )
            online_head = journal.get_latest_snapshot()
            if last_reference is None:
                reference_head = reference_journal.get_snapshot(1)
                parity_diff = max(
                    max((abs(a - b) for a, b in zip(online_head.weights, reference_head.weights)), default=0.0),
                    abs(online_head.bias - reference_head.bias),
                )
            else:
                reference_head = reference_journal.get_latest_snapshot()
                parity_diff = max(
                    max((abs(a - b) for a, b in zip(online_head.weights, reference_head.weights)), default=0.0),
                    abs(online_head.bias - reference_head.bias),
                    abs(online_head.last_loss - last_reference.reduction.loss),
                )
        finally:
            reference_journal.close()

        max_retract_ms = max(per_retract_ms, default=0.0)
        avg_retract_ms = sum(per_retract_ms) / len(per_retract_ms) if per_retract_ms else 0.0
        latency_pass = total_elapsed_ms < latency_baseline_ms and max_retract_ms < max_call_latency_ms
        memory_pass = peak_memory_kib < memory_baseline_kib
        parity_pass = parity_diff <= 1e-12
        all_passed = latency_pass and memory_pass and parity_pass
        return ContinuousRetractionBenchReport(
            batch_count=batch_count,
            samples_per_batch=samples_per_batch,
            retract_count=retract_count,
            total_elapsed_ms=total_elapsed_ms,
            max_retract_ms=max_retract_ms,
            avg_retract_ms=avg_retract_ms,
            per_retract_ms=tuple(per_retract_ms),
            peak_memory_kib=peak_memory_kib,
            latency_baseline_ms=latency_baseline_ms,
            memory_baseline_kib=memory_baseline_kib,
            final_max_parity_diff=parity_diff,
            latency_pass=latency_pass,
            memory_pass=memory_pass,
            parity_pass=parity_pass,
            all_passed=all_passed,
            details={
                "max_call_latency_baseline_ms": max_call_latency_ms,
                "surviving_batches": batch_count - retract_count,
                "lineage_version": journal.get_lineage_head().lineage_version,
                "snapshot_count": int(journal._conn.execute(
                    "SELECT COUNT(*) FROM cure_model_snapshots"
                ).fetchone()[0]),
            },
        )
    finally:
        journal.close()


# Descriptive aliases for the continuous-retraction baseline entry point.
run_retraction_replay_benchmark = run_continuous_retraction_benchmark
run_consecutive_retraction_benchmark = run_continuous_retraction_benchmark
