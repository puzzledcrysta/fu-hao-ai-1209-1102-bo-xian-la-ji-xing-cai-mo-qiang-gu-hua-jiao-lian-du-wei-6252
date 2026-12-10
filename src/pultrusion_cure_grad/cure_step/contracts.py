"""Data contracts for micro-batch gradient accumulation and kinetic parameter updates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pultrusion_cure_grad.die_fold.contracts import FoldReductionResult
from pultrusion_cure_grad.exotherm_arbiter.contracts import ArbiterVerdict
from pultrusion_cure_grad.mold_journal.contracts import (
    CureModelSnapshot,
    DiePolicyRevision,
    PullCommitRecord,
)


@dataclass(frozen=True, slots=True)
class StepConfig:
    """Hyperparameters controlling gradient norm clipping and exponential LR decay."""

    max_grad_norm: float
    base_lr: float
    decay_rate: float
    l2_lambda: float

    @classmethod
    def from_policy(cls, policy: DiePolicyRevision) -> StepConfig:
        return cls(
            max_grad_norm=policy.max_grad_norm,
            base_lr=policy.base_lr,
            decay_rate=policy.decay_rate,
            l2_lambda=policy.l2_lambda,
        )


@dataclass(frozen=True, slots=True)
class StepUpdateResult:
    """Numerical result of applying clipped gradient descent to kinetic weights."""

    learning_rate: float
    clip_scale: float
    was_clipped: bool
    clipped_grad_weights: tuple[float, ...]
    clipped_grad_bias: float
    updated_weights: tuple[float, ...]
    updated_bias: float
    weight_delta_l2: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "learning_rate": self.learning_rate,
            "clip_scale": self.clip_scale,
            "was_clipped": self.was_clipped,
            "clipped_grad_weights": list(self.clipped_grad_weights),
            "clipped_grad_bias": self.clipped_grad_bias,
            "updated_weights": list(self.updated_weights),
            "updated_bias": self.updated_bias,
            "weight_delta_l2": self.weight_delta_l2,
        }


@dataclass(frozen=True, slots=True)
class CureRunOutcome:
    """End-to-end outcome of executing and committing a micro-batch pull-run."""

    run_token: str
    payload_digest: str
    policy_version: int
    pre_snapshot: CureModelSnapshot
    post_snapshot: CureModelSnapshot
    commit_record: PullCommitRecord
    reduction: FoldReductionResult
    step_update: StepUpdateResult
    verdict: ArbiterVerdict
    norm_quarantined_count: int
    slices_processed: int
    idempotent_replay: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_token": self.run_token,
            "payload_digest": self.payload_digest,
            "policy_version": self.policy_version,
            "pre_snapshot": self.pre_snapshot.to_dict(),
            "post_snapshot": self.post_snapshot.to_dict(),
            "commit_record": self.commit_record.to_dict(),
            "reduction": self.reduction.to_dict(),
            "step_update": self.step_update.to_dict(),
            "norm_quarantined_count": self.norm_quarantined_count,
            "exotherm_quarantined_count": self.verdict.quarantined_sample_count,
            "exotherm_downweighted_count": self.verdict.downweighted_sample_count,
            "slices_processed": self.slices_processed,
            "idempotent_replay": self.idempotent_replay,
        }
