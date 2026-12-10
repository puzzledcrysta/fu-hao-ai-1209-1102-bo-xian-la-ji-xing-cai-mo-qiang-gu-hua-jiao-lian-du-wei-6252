"""Micro-batch gradient accumulation scheduler, norm clipping, decay step, and journal commit."""

from __future__ import annotations

import math
from typing import Callable, Sequence

from pultrusion_cure_grad.cavity_feed.contracts import CavitySample, FeedPolicy, MicroBatchSlice
from pultrusion_cure_grad.cavity_feed.service import CavityFeedPlanner, compute_batch_digest
from pultrusion_cure_grad.die_fold.contracts import FoldReductionResult, KineticWeights
from pultrusion_cure_grad.die_fold.service import DieFoldReducer, FoldAccumulator
from pultrusion_cure_grad.exotherm_arbiter.contracts import ArbiterVerdict
from pultrusion_cure_grad.exotherm_arbiter.service import ExothermArbiter, merge_arbiter_verdicts
from pultrusion_cure_grad.mold_journal.contracts import (
    CureModelSnapshot,
    DiePolicyRevision,
    PolicyVersionMismatchError,
    PullCommitRecord,
)
from pultrusion_cure_grad.mold_journal.service import MoldJournalStore
from pultrusion_cure_grad.resin_norm.service import ResinNormalizer

from .contracts import CureRunOutcome, StepConfig, StepUpdateResult


def compute_decayed_lr(base_lr: float, decay_rate: float, step_index: int) -> float:
    """Compute exponentially decayed step size for a given optimization step index."""
    if base_lr < 0.0:
        raise ValueError(f"base_lr must be non-negative, got {base_lr}")
    if decay_rate <= 0.0 or decay_rate > 1.0:
        raise ValueError(f"decay_rate must be in (0, 1], got {decay_rate}")
    if step_index < 0:
        raise ValueError(f"step_index must be non-negative, got {step_index}")
    return base_lr * (decay_rate ** step_index)


def apply_clipped_step(
    weights: KineticWeights,
    reduction: FoldReductionResult,
    config: StepConfig,
    step_index: int,
) -> StepUpdateResult:
    """Clip accumulated gradient by global L2 norm and apply exponentially decayed update."""
    lr = compute_decayed_lr(config.base_lr, config.decay_rate, step_index)
    if reduction.effective_mass <= 0.0 or reduction.active_count == 0:
        return StepUpdateResult(lr, 1.0, False, (0.0,) * len(weights.weights), 0.0, weights.weights, weights.bias, 0.0)

    raw_norm = reduction.raw_grad_norm
    was_clipped = config.max_grad_norm > 0.0 and raw_norm > config.max_grad_norm
    clip_scale = (config.max_grad_norm / raw_norm) if was_clipped else 1.0

    clipped_gw = tuple(g * clip_scale for g in reduction.grad_weights)
    clipped_gb = reduction.grad_bias * clip_scale
    new_weights = tuple(w - lr * g for w, g in zip(weights.weights, clipped_gw))
    new_bias = weights.bias - lr * clipped_gb
    delta_sq = math.fsum((nw - ow) ** 2 for nw, ow in zip(new_weights, weights.weights)) + (new_bias - weights.bias) ** 2
    return StepUpdateResult(lr, clip_scale, was_clipped, clipped_gw, clipped_gb, new_weights, new_bias, math.sqrt(delta_sq))


class CureStepScheduler:
    """Orchestrates version-pinned micro-batch gradient accumulation and atomic journal commits."""

    def __init__(self, journal: MoldJournalStore) -> None:
        self.journal = journal
        self.reducer = DieFoldReducer()

    def execute_slices(
        self,
        run_token: str,
        slices: Sequence[MicroBatchSlice],
        pinned_policy: DiePolicyRevision | None = None,
        base_snapshot: CureModelSnapshot | None = None,
        mid_run_hook: Callable[[int], None] | None = None,
        check_policy_live: bool = False,
        commit: bool = True,
    ) -> CureRunOutcome:
        """Accumulate gradients across micro-batch slices under a single pinned policy version."""
        policy = pinned_policy or self.journal.get_active_policy()
        pre_snap = base_snapshot or self.journal.get_latest_snapshot()
        weights = KineticWeights(pre_snap.weights, pre_snap.bias)

        normalizer = ResinNormalizer(policy)
        arbiter = ExothermArbiter.from_policy(policy)
        config = StepConfig.from_policy(policy)
        payload_digest = compute_batch_digest([s for sl in slices for s in sl.samples])

        total_acc = FoldAccumulator()
        slice_verdicts: list[ArbiterVerdict] = []
        norm_quarantined = 0

        for idx, batch_slice in enumerate(slices):
            if mid_run_hook is not None:
                mid_run_hook(idx)
            if check_policy_live:
                live = self.journal.get_active_policy()
                if live.policy_version != policy.policy_version:
                    raise PolicyVersionMismatchError(
                        f"Policy flipped mid-accumulation at slice {idx}: pinned={policy.policy_version}, live={live.policy_version}"
                    )
            norm_res = normalizer.normalize_slice(batch_slice)
            norm_quarantined += norm_res.quarantined_count
            verdict = arbiter.evaluate_batch(norm_res)
            slice_verdicts.append(verdict)
            total_acc.merge(self.reducer.fold_slice(norm_res, weights, verdict))

        merged_verdict = merge_arbiter_verdicts(slice_verdicts) if slice_verdicts else ArbiterVerdict(
            policy.policy_version, {}, (), {}, 0, 0
        )
        reduction = total_acc.finalize(weights, config.l2_lambda)
        step_update = apply_clipped_step(weights, reduction, config, pre_snap.step_index)
        total_quar = norm_quarantined + merged_verdict.quarantined_sample_count
        cavity_recs = ExothermArbiter.to_journal_records(run_token, merged_verdict)

        if commit:
            post_snap, commit_rec, is_replay = self.journal.commit_cure_update(
                run_token, payload_digest, pre_snap.snapshot_version, policy.policy_version,
                step_update.updated_weights, step_update.updated_bias, reduction.loss,
                reduction.effective_mass, reduction.active_count, total_quar, cavity_recs,
                replay_slices=slices,
            )
        else:
            post_snap = CureModelSnapshot(
                pre_snap.snapshot_version + 1, policy.policy_version, pre_snap.step_index + 1,
                step_update.updated_weights, step_update.updated_bias, reduction.loss,
                reduction.effective_mass, pre_snap.snapshot_version, pre_snap.created_epoch,
            )
            commit_rec = PullCommitRecord(
                run_token, payload_digest, policy.policy_version, pre_snap.snapshot_version,
                post_snap.snapshot_version, reduction.active_count, total_quar, False, "", pre_snap.created_epoch,
            )
            is_replay = False

        return CureRunOutcome(
            run_token, payload_digest, policy.policy_version, pre_snap, post_snap, commit_rec,
            reduction, step_update, merged_verdict, norm_quarantined, len(slices), is_replay,
        )

    def run_samples(
        self,
        run_token: str,
        samples: Sequence[CavitySample],
        mode: str = "micro_batch",
        feed_policy: FeedPolicy | None = None,
        seed: int = 1102,
        poison_pad_value: float = 0.0,
        mid_run_hook: Callable[[int], None] | None = None,
        check_policy_live: bool = False,
        commit: bool = True,
    ) -> CureRunOutcome:
        """Plan feed slices from raw samples and execute one version-pinned cure step."""
        summary = CavityFeedPlanner(feed_policy).prepare(samples, mode, seed, poison_pad_value)
        return self.execute_slices(
            run_token, summary.slices, mid_run_hook=mid_run_hook,
            check_policy_live=check_policy_live, commit=commit,
        )
