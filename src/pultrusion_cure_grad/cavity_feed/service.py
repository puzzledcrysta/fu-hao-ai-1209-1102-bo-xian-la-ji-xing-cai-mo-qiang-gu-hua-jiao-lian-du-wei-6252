"""Pull-run micro-batching, cavity sharding, cutoff filtering, and padding masking."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from typing import Iterable, Sequence

from .contracts import CavitySample, FeedPolicy, FeedSplitSummary, MicroBatchSlice


def build_padding_sample(slot_index: int, cavity_code: str = "PAD-SLOT", poison_value: float = 0.0) -> CavitySample:
    """Construct a fixed-shape padding slot sample marked with pad_slot=True."""
    mass = abs(poison_value) if math.isfinite(poison_value) else 0.0
    return CavitySample(
        f"__PAD__{slot_index:06d}", cavity_code, poison_value, poison_value, poison_value,
        poison_value, poison_value, poison_value, poison_value, mass, True, 0,
    )


def mask_padding_slots(samples: Sequence[CavitySample]) -> tuple[list[CavitySample], int]:
    """Separate active telemetry records from padding slots without mutating inputs."""
    active = [s for s in samples if not s.pad_slot]
    return active, len(samples) - len(active)


def filter_by_cutoff(samples: Iterable[CavitySample], cutoff_epoch: int | None) -> tuple[list[CavitySample], int]:
    """Retain samples recorded at or before cutoff_epoch; preserve pad slots separately."""
    if cutoff_epoch is None:
        return list(samples), 0
    kept: list[CavitySample] = []
    dropped = 0
    for sample in samples:
        if sample.pad_slot or sample.recorded_epoch <= cutoff_epoch:
            kept.append(sample)
        else:
            dropped += 1
    return kept, dropped


def deduplicate_samples(samples: Iterable[CavitySample]) -> tuple[list[CavitySample], int]:
    """Deterministically deduplicate active samples by pull_id, keeping earliest epoch."""
    items = list(samples)
    chosen: dict[str, CavitySample] = {}
    pad_slots: list[CavitySample] = []
    duplicates = 0
    for sample in items:
        if sample.pad_slot:
            pad_slots.append(sample)
            continue
        existing = chosen.get(sample.pull_id)
        if existing is None:
            chosen[sample.pull_id] = sample
        else:
            duplicates += 1
            if (sample.recorded_epoch, sample.cavity_code, sample.pull_id) < (
                existing.recorded_epoch, existing.cavity_code, existing.pull_id
            ):
                chosen[sample.pull_id] = sample

    emitted: set[str] = set()
    result: list[CavitySample] = []
    for sample in items:
        if not sample.pad_slot and sample.pull_id not in emitted:
            result.append(chosen[sample.pull_id])
            emitted.add(sample.pull_id)
    result.extend(pad_slots)
    return result, duplicates


def _safe_digest_float(value: float) -> str:
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Inf" if value > 0 else "-Inf"
    return repr(float(value))


def compute_batch_digest(samples: Sequence[CavitySample]) -> str:
    """Compute an order-invariant and padding-invariant SHA-256 digest of active samples."""
    active, _ = mask_padding_slots(samples)
    canonical = sorted(active, key=lambda item: (item.pull_id, item.cavity_code, item.recorded_epoch))
    payload = [
        [
            it.pull_id, it.cavity_code,
            _safe_digest_float(it.pull_speed_mpm), _safe_digest_float(it.die_temp_c),
            _safe_digest_float(it.resin_viscosity_cp), _safe_digest_float(it.catalyst_pct),
            _safe_digest_float(it.fiber_volume_frac), _safe_digest_float(it.die_pressure_bar),
            _safe_digest_float(it.measured_crosslink_pct), _safe_digest_float(it.sample_mass_g),
            it.recorded_epoch,
        ]
        for it in canonical
    ]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def slice_micro_batches(
    samples: Sequence[CavitySample],
    batch_size: int,
    pad_to_fixed_width: bool = False,
    shard_key: str = "all",
    poison_pad_value: float = 0.0,
) -> list[MicroBatchSlice]:
    """Slice telemetry records into fixed-size micro-batches with optional pad slots."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if not samples:
        return []
    slices: list[MicroBatchSlice] = []
    pad_counter = 0
    for idx, start in enumerate(range(0, len(samples), batch_size)):
        chunk = list(samples[start : start + batch_size])
        if pad_to_fixed_width and len(chunk) < batch_size:
            for _ in range(batch_size - len(chunk)):
                pad_counter += 1
                chunk.append(build_padding_sample(pad_counter, f"{shard_key}-PAD", poison_pad_value))
        active, padded = mask_padding_slots(chunk)
        slices.append(MicroBatchSlice(idx, shard_key, tuple(chunk), len(active), padded, compute_batch_digest(chunk)))
    return slices


def partition_by_cavity(
    samples: Sequence[CavitySample],
    micro_batch_size: int | None = None,
    pad_to_fixed_width: bool = False,
) -> list[MicroBatchSlice]:
    """Partition active samples by cavity_code into deterministic cavity shards."""
    active, _ = mask_padding_slots(samples)
    grouped: dict[str, list[CavitySample]] = defaultdict(list)
    for sample in active:
        grouped[sample.cavity_code].append(sample)
    all_slices: list[MicroBatchSlice] = []
    global_idx = 0
    for cavity_code in sorted(grouped):
        bucket = grouped[cavity_code]
        width = micro_batch_size if (micro_batch_size and micro_batch_size > 0) else max(1, len(bucket))
        for sl in slice_micro_batches(bucket, width, pad_to_fixed_width, shard_key=cavity_code):
            all_slices.append(MicroBatchSlice(
                global_idx, sl.shard_key, sl.samples, sl.active_count, sl.padded_count, sl.slice_digest
            ))
            global_idx += 1
    return all_slices


class CavityFeedPlanner:
    """High-level planner producing five execution partitions for pultrusion telemetry feeds."""

    def __init__(self, policy: FeedPolicy | None = None) -> None:
        self.policy = policy or FeedPolicy()

    def prepare(
        self,
        samples: Sequence[CavitySample],
        mode: str = "micro_batch",
        seed: int = 1102,
        poison_pad_value: float = 0.0,
    ) -> FeedSplitSummary:
        """Filter, deduplicate, and partition samples according to the requested feed mode."""
        total_input = len(samples)
        filtered, cutoff_dropped = filter_by_cutoff(samples, self.policy.cutoff_epoch)
        deduped, dup_dropped = deduplicate_samples(filtered) if self.policy.deduplicate_pull_ids else (list(filtered), 0)
        if self.policy.canonical_sort:
            active_only, _ = mask_padding_slots(deduped)
            deduped = sorted(active_only, key=lambda s: (s.pull_id, s.recorded_epoch)) + [s for s in deduped if s.pad_slot]

        working = list(deduped)
        if mode == "single_record":
            active_only, _ = mask_padding_slots(working)
            slices = slice_micro_batches(active_only, 1, False, "single")
        elif mode == "micro_batch":
            slices = slice_micro_batches(working, self.policy.micro_batch_size, self.policy.pad_to_fixed_width, "micro", poison_pad_value)
        elif mode == "full_batch":
            slices = slice_micro_batches(working, max(1, len(working)), False, "full")
        elif mode == "shuffled_arrival":
            shuffled = list(working)
            random.Random(seed).shuffle(shuffled)
            slices = slice_micro_batches(shuffled, self.policy.micro_batch_size, self.policy.pad_to_fixed_width, "shuffled", poison_pad_value)
        elif mode == "cavity_sharded":
            slices = partition_by_cavity(working, self.policy.micro_batch_size, self.policy.pad_to_fixed_width)
        else:
            raise ValueError(f"Unsupported feed partition mode: {mode}")

        cavities = tuple(sorted({s.cavity_code for sl in slices for s in sl.samples if not s.pad_slot}))
        digest = compute_batch_digest([s for sl in slices for s in sl.samples])
        return FeedSplitSummary(
            mode, total_input, cutoff_dropped, dup_dropped,
            sum(sl.active_count for sl in slices), sum(sl.padded_count for sl in slices),
            len(slices), cavities, digest, tuple(slices),
        )
