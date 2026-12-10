"""Data contracts for pultrusion die-cavity telemetry samples and micro-batch slices."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class CavitySample:
    """Single fiberglass pultrusion die-cavity resin cure telemetry record."""

    pull_id: str
    cavity_code: str
    pull_speed_mpm: float
    die_temp_c: float
    resin_viscosity_cp: float
    catalyst_pct: float
    fiber_volume_frac: float
    die_pressure_bar: float
    measured_crosslink_pct: float
    sample_mass_g: float
    pad_slot: bool = False
    recorded_epoch: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CavitySample:
        return cls(
            pull_id=str(payload["pull_id"]),
            cavity_code=str(payload["cavity_code"]),
            pull_speed_mpm=float(payload["pull_speed_mpm"]),
            die_temp_c=float(payload["die_temp_c"]),
            resin_viscosity_cp=float(payload["resin_viscosity_cp"]),
            catalyst_pct=float(payload["catalyst_pct"]),
            fiber_volume_frac=float(payload["fiber_volume_frac"]),
            die_pressure_bar=float(payload["die_pressure_bar"]),
            measured_crosslink_pct=float(payload["measured_crosslink_pct"]),
            sample_mass_g=float(payload["sample_mass_g"]),
            pad_slot=bool(payload.get("pad_slot", False)),
            recorded_epoch=int(payload.get("recorded_epoch", 0)),
        )


@dataclass(frozen=True, slots=True)
class FeedPolicy:
    """Batching, masking, and cutoff configuration for cavity telemetry ingestion."""

    micro_batch_size: int = 8
    pad_to_fixed_width: bool = False
    cutoff_epoch: int | None = None
    deduplicate_pull_ids: bool = True
    canonical_sort: bool = False


@dataclass(frozen=True, slots=True)
class MicroBatchSlice:
    """Single micro-batch or cavity-shard slice entering downstream normalization."""

    batch_index: int
    shard_key: str
    samples: tuple[CavitySample, ...]
    active_count: int
    padded_count: int
    slice_digest: str


@dataclass(frozen=True, slots=True)
class FeedSplitSummary:
    """Aggregate summary emitted when a pull-run feed is partitioned into slices."""

    mode: str
    total_input: int
    cutoff_dropped: int
    duplicate_dropped: int
    active_samples: int
    padding_slots: int
    slice_count: int
    cavity_codes: tuple[str, ...]
    feed_digest: str
    slices: tuple[MicroBatchSlice, ...] = field(default_factory=tuple)
