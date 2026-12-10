"""Public facade for the cavity_feed pull-run batching and masking subpackage."""

from .contracts import (
    CavitySample,
    FeedPolicy,
    FeedSplitSummary,
    MicroBatchSlice,
)
from .service import (
    CavityFeedPlanner,
    build_padding_sample,
    compute_batch_digest,
    filter_by_cutoff,
    mask_padding_slots,
    partition_by_cavity,
    slice_micro_batches,
)

__all__ = [
    "CavityFeedPlanner",
    "CavitySample",
    "FeedPolicy",
    "FeedSplitSummary",
    "MicroBatchSlice",
    "build_padding_sample",
    "compute_batch_digest",
    "filter_by_cutoff",
    "mask_padding_slots",
    "partition_by_cavity",
    "slice_micro_batches",
]
