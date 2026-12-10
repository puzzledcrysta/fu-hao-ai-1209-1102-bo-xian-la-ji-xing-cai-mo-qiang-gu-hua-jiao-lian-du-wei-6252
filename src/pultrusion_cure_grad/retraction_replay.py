"""Compatibility facade for lineage-preserving retraction replay.

The canonical implementation lives in :mod:`pultrusion_cure_grad.lineage_replay`;
this module exposes the same coordinator under the alternative service names used
by operational tooling and acceptance suites.
"""

from __future__ import annotations

from pultrusion_cure_grad.lineage_replay.contracts import (
    LineageRebuildReport,
    LineagePayloadMissingError,
    LineageReplayError,
    LineageRetractionResult,
    LineageSubmitResult,
)
from pultrusion_cure_grad.lineage_replay.service import LineageReplayCoordinator

RetractionReplayService = LineageReplayCoordinator
LineageReplayService = LineageReplayCoordinator
RetractionCoordinator = LineageReplayCoordinator

__all__ = [
    "LineageRebuildReport",
    "LineagePayloadMissingError",
    "LineageReplayCoordinator",
    "LineageReplayError",
    "LineageReplayService",
    "LineageRetractionResult",
    "LineageSubmitResult",
    "RetractionCoordinator",
    "RetractionReplayService",
]
