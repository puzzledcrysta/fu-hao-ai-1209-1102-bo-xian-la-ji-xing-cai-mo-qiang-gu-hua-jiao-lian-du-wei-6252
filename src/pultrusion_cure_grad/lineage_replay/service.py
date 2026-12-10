"""Lineage-preserving retraction replay and same-number batch replacement coordinator.

The coordinator sits above ``cure_step`` and ``mold_journal`` and turns a naive
head-rewind retraction into a *lineage rebuild*:

* retracting an early inaccurate batch removes only that logical batch from the
  effective sequence; every later qualified batch is replayed from the common
  anchor with re-indexed decay steps, so the online weights/loss are bit-identical
  to a clean rerun over the currently valid batches;
* a retest submission carrying the original ``run_token`` creates a new generation
  at the same sequence position and rebuilds the chain; retries with the same
  payload digest are served idempotently and never post twice;
* snapshot head, regenerated cavity alarms, canonical chain and reconciliation
  watermark are installed by one SQLite transaction under a single process lock,
  giving concurrent retract/submit callers one same-version view;
* replay is streaming (one persisted batch payload at a time) and the CPU plan is
  computed before the atomic swap, keeping peak memory proportional to one batch.
"""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from typing import Any, Sequence

from pultrusion_cure_grad.cavity_feed.contracts import CavitySample, FeedPolicy, MicroBatchSlice
from pultrusion_cure_grad.cavity_feed.service import CavityFeedPlanner, compute_batch_digest
from pultrusion_cure_grad.cure_step.contracts import CureRunOutcome
from pultrusion_cure_grad.cure_step.service import CureStepScheduler
from pultrusion_cure_grad.exotherm_arbiter.service import ExothermArbiter
from pultrusion_cure_grad.mold_journal.contracts import (
    LineageRebuildDraft,
    LineageStepDraft,
    RetractionResult,
)
from pultrusion_cure_grad.mold_journal.service import MoldJournalStore

from .contracts import (
    LineageRebuildReport,
    LineageRetractionResult,
    LineageSubmitResult,
    LineagePayloadMissingError,
)


class LineageReplayCoordinator:
    """Serializes lineage mutations and rebuilds the effective canonical chain."""

    def __init__(
        self,
        journal: MoldJournalStore,
        scheduler: CureStepScheduler | None = None,
        audit: Any | None = None,
    ) -> None:
        self.journal = journal
        self.scheduler = scheduler or CureStepScheduler(journal=journal)
        self.audit = audit
        # One process-wide mutation lock. The journal RLock additionally serializes
        # SQLite transactions; the CAS on lineage_version guards cross-entry races.
        self._mutation_lock = threading.RLock()
        self.last_retraction: LineageRetractionResult | None = None

    # ------------------------------------------------------------------
    # Replay primitives
    # ------------------------------------------------------------------

    def _load_replay_slices(self, run_token: str, generation: int) -> tuple[MicroBatchSlice, ...]:
        slice_dicts = self.journal.get_batch_slice_dicts(run_token, generation)
        if slice_dicts is None:
            raise LineagePayloadMissingError(
                f"No persisted replay payload for run_token={run_token} generation={generation}; "
                "commit batches through CureStepScheduler/LineageReplayCoordinator to enable lineage replay"
            )
        slices: list[MicroBatchSlice] = []
        for index, sample_dicts in enumerate(slice_dicts):
            samples = tuple(CavitySample.from_dict(item) for item in sample_dicts)
            active = sum(1 for sample in samples if not sample.pad_slot)
            padded = len(samples) - active
            slices.append(MicroBatchSlice(
                batch_index=index,
                shard_key="lineage-replay",
                samples=samples,
                active_count=active,
                padded_count=padded,
                slice_digest=compute_batch_digest(samples),
            ))
        return tuple(slices)

    def _compute_chain_plans(
        self,
        sequence: Sequence[tuple[str, int]],
    ) -> list[tuple[str, int, int, CureRunOutcome, tuple[Any, ...]]]:
        """Stream-replay every effective batch from the bootstrap anchor.

        Returns ``(token, generation, position, dry_run_outcome, cavity_records)``.
        The chained transient snapshots carry sequential step indices, exactly like
        a fresh ingestion run over the effective sequence.
        """
        anchor = self.journal.get_snapshot(1)
        current_base = anchor
        plans: list[tuple[str, int, int, CureRunOutcome, tuple[Any, ...]]] = []
        for position, (run_token, generation) in enumerate(sequence):
            meta = self.journal.get_payload_meta(run_token, generation)
            policy_version = int(meta[1]) if meta is not None else 1
            policy = self.journal.get_policy_by_version(policy_version)
            slices = self._load_replay_slices(run_token, generation)
            outcome = self.scheduler.execute_slices(
                run_token,
                slices,
                pinned_policy=policy,
                base_snapshot=current_base,
                commit=False,
            )
            current_base = outcome.post_snapshot
            cavity_records = tuple(ExothermArbiter.to_journal_records(run_token, outcome.verdict))
            plans.append((run_token, generation, position, outcome, cavity_records))
        return plans

    def _reconcile(self, outcome: CureRunOutcome, lineage_version: int) -> Any:
        if self.audit is None:
            return None
        return self.audit.reconcile_outcome(outcome, lineage_version=lineage_version)

    def _apply_rebuild(
        self,
        new_sequence: Sequence[tuple[str, int]],
        *,
        reason: str,
        expected_lineage_version: int,
        retired_states: Sequence[tuple[str, int]] = (),
        superseded_states: Sequence[tuple[str, int]] = (),
        retract_commit_tokens: Sequence[str] = (),
    ) -> tuple[LineageRebuildReport, dict[tuple[str, int], CureRunOutcome], dict[tuple[str, int], Any]]:
        """Compute the replacement chain and atomically install it."""
        started = time.perf_counter()
        plans = self._compute_chain_plans(new_sequence)

        drafts: list[LineageStepDraft] = []
        for run_token, generation, position, outcome, cavity_records in plans:
            drafts.append(LineageStepDraft(
                run_token=run_token,
                generation=generation,
                seq_position=position,
                payload_digest=outcome.payload_digest,
                policy_version=outcome.policy_version,
                step_index=position,
                weights=outcome.step_update.updated_weights,
                bias=outcome.step_update.updated_bias,
                last_loss=outcome.reduction.loss,
                effective_mass=outcome.reduction.effective_mass,
                active_count=outcome.reduction.active_count,
                quarantined_count=outcome.norm_quarantined_count + outcome.verdict.quarantined_sample_count,
                cavity_records=cavity_records,
            ))

        draft = LineageRebuildDraft(
            reason=reason,
            steps=tuple(drafts),
            sequence=tuple(new_sequence),
            expected_lineage_version=expected_lineage_version,
            anchor_snapshot_version=1,
            retired_states=tuple(retired_states),
            superseded_states=tuple(superseded_states),
            retract_commit_tokens=tuple(retract_commit_tokens),
        )
        persisted = self.journal.persist_lineage_rebuild(draft)

        outcomes_by_key: dict[tuple[str, int], CureRunOutcome] = {}
        reports_by_key: dict[tuple[str, int], Any] = {}
        for (run_token, generation, _position, dry_outcome, _records), (pre_ver, post_ver) in zip(
            plans, persisted.step_versions
        ):
            pre_snapshot = self.journal.get_snapshot(pre_ver)
            post_snapshot = self.journal.get_snapshot(post_ver)
            canonical_commit = self.journal.get_canonical_commit(run_token, generation)
            final_outcome = replace(
                dry_outcome,
                pre_snapshot=pre_snapshot,
                post_snapshot=post_snapshot,
                commit_record=canonical_commit,
                idempotent_replay=False,
            )
            outcomes_by_key[(run_token, generation)] = final_outcome
            reports_by_key[(run_token, generation)] = self._reconcile(
                final_outcome, persisted.lineage_version
            )

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        report = LineageRebuildReport(
            lineage_version=persisted.lineage_version,
            reason=reason,
            sequence=tuple(new_sequence),
            replayed_tokens=tuple(run_token for run_token, _gen, _pos, _o, _r in plans),
            tip_snapshot_version=persisted.tip_snapshot_version,
            anchor_snapshot_version=1,
            alarm_records=persisted.alarm_count,
            duration_ms=elapsed_ms,
            recomputed_steps=len(plans),
        )
        return report, outcomes_by_key, reports_by_key

    def _reconstruct_committed_outcome(self, run_token: str, generation: int) -> CureRunOutcome:
        """Recompute one current canonical step for an idempotent retry (no writes)."""
        canonical = self.journal.get_canonical_commit(run_token, generation)
        pre_snapshot = self.journal.get_snapshot(canonical.pre_snapshot_version)
        post_snapshot = self.journal.get_snapshot(canonical.post_snapshot_version)
        policy = self.journal.get_policy_by_version(canonical.policy_version)
        slices = self._load_replay_slices(run_token, generation)
        outcome = self.scheduler.execute_slices(
            run_token, slices, pinned_policy=policy, base_snapshot=pre_snapshot, commit=False
        )
        return replace(
            outcome,
            pre_snapshot=pre_snapshot,
            post_snapshot=post_snapshot,
            commit_record=canonical,
            idempotent_replay=True,
        )

    # ------------------------------------------------------------------
    # Same-version read view
    # ------------------------------------------------------------------

    def status_dict(self) -> dict[str, Any]:
        """Lightweight same-version watermark + effective sequence view."""
        head = self.journal.get_lineage_head()
        return {
            "lineage_version": head.lineage_version,
            "effective_head_snapshot_version": head.effective_head_snapshot_version,
            "alarm_version": head.alarm_version,
            "reconcile_version": head.reconcile_version,
            "sequence": [
                {"run_token": token, "generation": generation}
                for token, generation in head.sequence
            ],
        }

    def view_dict(self) -> dict[str, Any]:
        """Full same-version online view: watermark, head snapshot, current alarms, chain."""
        head = self.journal.get_lineage_head()
        snapshot = self.journal.get_snapshot(head.effective_head_snapshot_version)
        alarms = [q.to_dict() for q in self.journal.list_quarantined_cavities()]
        canonical = [c.to_dict() for c in self.journal.list_canonical_commits()]
        view = self.status_dict()
        view.update({
            "latest_snapshot": snapshot.to_dict(),
            "current_alarms": alarms,
            "canonical_commits": canonical,
        })
        return view

    # ------------------------------------------------------------------
    # Public mutations
    # ------------------------------------------------------------------

    def submit(
        self,
        *,
        run_token: str,
        samples: Sequence[CavitySample],
        mode: str = "micro_batch",
        feed_policy: FeedPolicy | None = None,
        seed: int = 1102,
        poison_pad_value: float = 0.0,
    ) -> LineageSubmitResult:
        """Submit a batch; transparently handles same-number retest and retry idempotency."""
        policy_feed = feed_policy or FeedPolicy()
        with self._mutation_lock:
            head = self.journal.get_lineage_head()
            sequence = list(head.sequence)
            entry = next(
                ((index, token, gen) for index, (token, gen) in enumerate(sequence) if token == run_token),
                None,
            )
            latest_state = self.journal.get_lineage_batch_state(run_token)

            # Brand-new logical batch: the regular version-pinned commit path.
            if entry is None and latest_state is None:
                outcome = self.scheduler.run_samples(
                    run_token=run_token,
                    samples=samples,
                    mode=mode,
                    feed_policy=policy_feed,
                    seed=seed,
                    poison_pad_value=poison_pad_value,
                    commit=True,
                )
                lineage_version = self.journal.get_lineage_head().lineage_version
                report = self._reconcile(outcome, lineage_version)
                return LineageSubmitResult(
                    outcome=outcome,
                    reconciliation=report,
                    lineage_version=lineage_version,
                    idempotent_replay=bool(outcome.idempotent_replay),
                    rebuilt=False,
                    report=None,
                )

            # Token already known: plan the incoming payload to compare digests.
            summary = CavityFeedPlanner(policy_feed).prepare(samples, mode, seed, poison_pad_value)
            incoming_digest = summary.feed_digest
            slice_dicts = [
                [sample.to_dict() for sample in sl.samples] for sl in summary.slices
            ]

            if entry is not None:
                _index, _token, current_gen = entry
                meta = self.journal.get_payload_meta(run_token, current_gen)
                current_digest = meta[0] if meta is not None else None
                if current_digest == incoming_digest:
                    # Exact retry of the live generation: recompute read-only, no double entry.
                    outcome = self._reconstruct_committed_outcome(run_token, current_gen)
                    report = self._reconcile(outcome, head.lineage_version)
                    return LineageSubmitResult(
                        outcome=outcome,
                        reconciliation=report,
                        lineage_version=head.lineage_version,
                        idempotent_replay=True,
                        rebuilt=False,
                        report=None,
                    )

                # Same-number correction while the generation is still effective.
                new_gen = current_gen + 1
                active_policy_version = self.journal.get_active_policy().policy_version
                self.journal.save_lineage_payload(
                    run_token, new_gen, slice_dicts, incoming_digest, active_policy_version
                )
                new_sequence = list(sequence)
                new_sequence[entry[0]] = (run_token, new_gen)
                rebuild_report, outcomes, recon_reports = self._apply_rebuild(
                    new_sequence,
                    reason="same_number_replacement",
                    expected_lineage_version=head.lineage_version,
                    superseded_states=[(run_token, current_gen)],
                )
                final_outcome = outcomes[(run_token, new_gen)]
                return LineageSubmitResult(
                    outcome=final_outcome,
                    reconciliation=recon_reports[(run_token, new_gen)],
                    lineage_version=rebuild_report.lineage_version,
                    idempotent_replay=False,
                    rebuilt=True,
                    report=rebuild_report,
                )

            # The token exists only as a retracted/superseded generation: same-number
            # retest submission is re-inserted at the original sequence position.
            assert latest_state is not None
            old_gen = int(latest_state.generation)
            insert_position = max(0, min(int(latest_state.seq_position), len(sequence)))
            new_gen = old_gen + 1
            active_policy_version = self.journal.get_active_policy().policy_version
            self.journal.save_lineage_payload(
                run_token, new_gen, slice_dicts, incoming_digest, active_policy_version
            )
            new_sequence = sequence[:insert_position] + [(run_token, new_gen)] + sequence[insert_position:]
            rebuild_report, outcomes, recon_reports = self._apply_rebuild(
                new_sequence,
                reason="same_number_retest_resubmission",
                expected_lineage_version=head.lineage_version,
            )
            final_outcome = outcomes[(run_token, new_gen)]
            result = LineageSubmitResult(
                outcome=final_outcome,
                reconciliation=recon_reports[(run_token, new_gen)],
                lineage_version=rebuild_report.lineage_version,
                idempotent_replay=False,
                rebuilt=True,
                report=rebuild_report,
            )
            return result

    def retract(
        self,
        run_token: str,
        reason: str = "lineage_batch_retraction",
    ) -> LineageRetractionResult:
        """Retract one logical batch and preserve/replay every still-qualified batch."""
        with self._mutation_lock:
            head = self.journal.get_lineage_head()
            sequence = list(head.sequence)
            entry = next(
                ((index, token, gen) for index, (token, gen) in enumerate(sequence) if token == run_token),
                None,
            )

            # Not in the effective sequence: either a repeated retract or an unknown token.
            if entry is None:
                retraction = self.journal.retract_pull_commit(run_token=run_token, reason=reason)
                result = LineageRetractionResult(
                    retraction=retraction,
                    already_retracted=bool(retraction.already_retracted),
                    lineage_version=self.journal.get_lineage_head().lineage_version,
                    rebuilt=False,
                    report=None,
                    lineage_view=self.view_dict(),
                )
                self.last_retraction = result
                return result

            index, _token, generation = entry

            # Tail generation-0 retraction keeps the original version-stable rewind
            # path (the retracted commit is exactly the online head predecessor chain),
            # but only while the canonical chain is still the untouched original commit
            # chain. After any lineage rebuild the canonical versions differ and the
            # generic rebuild path must recompute the surviving prefix.
            original_commit = self.journal.get_commit(run_token)
            canonical_commit = self.journal.get_canonical_commit(run_token, generation)
            chain_is_original = (
                canonical_commit.post_snapshot_version == original_commit.post_snapshot_version
                and canonical_commit.pre_snapshot_version == original_commit.pre_snapshot_version
            )
            is_original_live_tail = (
                index == len(sequence) - 1
                and generation == 0
                and not bool(original_commit.retracted)
                and chain_is_original
            )
            if is_original_live_tail:
                retraction = self.journal.retract_pull_commit(run_token=run_token, reason=reason)
                result = LineageRetractionResult(
                    retraction=retraction,
                    already_retracted=bool(retraction.already_retracted),
                    lineage_version=self.journal.get_lineage_head().lineage_version,
                    rebuilt=False,
                    report=None,
                    lineage_view=self.view_dict(),
                )
                self.last_retraction = result
                return result

            # Early/middle (or replacement-generation) retraction: rebuild the suffix
            # and the whole canonical chain so qualified batches survive.
            new_sequence = sequence[:index] + sequence[index + 1:]
            report, _outcomes, _recons = self._apply_rebuild(
                new_sequence,
                reason=reason,
                expected_lineage_version=head.lineage_version,
                retired_states=[(run_token, generation)],
                retract_commit_tokens=[run_token],
            )
            # The restored online state is the rebuilt canonical tip (an empty surviving
            # sequence falls back to the bootstrap anchor snapshot version 1).
            restored_snapshot = self.journal.get_snapshot(report.tip_snapshot_version)
            refreshed_commit = self.journal.get_commit(run_token)
            retraction = RetractionResult(
                run_token=run_token,
                restored_snapshot=restored_snapshot,
                retracted_commit=refreshed_commit,
                already_retracted=False,
            )
            result = LineageRetractionResult(
                retraction=retraction,
                already_retracted=False,
                lineage_version=report.lineage_version,
                rebuilt=True,
                report=report,
                lineage_view=self.view_dict(),
            )
            self.last_retraction = result
            return result

    def retract_many(
        self,
        run_tokens: Sequence[str],
        reason: str = "continuous_lineage_retraction",
    ) -> list[LineageRetractionResult]:
        """Consecutive retractions serialized one after another (bench/operator batch)."""
        return [self.retract(token, reason=reason) for token in run_tokens]
