"""Public service facade for deterministic multi-die charge-decay aggregation."""

from __future__ import annotations

from typing import Iterable, Sequence

from pps_meltblown.electret_align.contracts import AlignedShard, CalibrationProfile
from pps_meltblown.electret_align.service import ElectretAlignService
from pps_meltblown.web_slicer.contracts import DieShard

from .contracts import DecayMomentState, DieAggregateReport, ExactScalarMoments
from .exact_fold import (
    compute_exact_scalar_moments,
    finalize_moment_state,
    fold_aligned_readings,
    merge_moment_states,
)


class DieAggregatorService:
    """Reduces aligned meltblown shards with strict partition and ordering invariance."""

    def __init__(self, align_service: ElectretAlignService | None = None) -> None:
        self._align_service = align_service or ElectretAlignService()

    def empty_state(self, rule_version: str) -> DecayMomentState:
        return DecayMomentState(rule_version=rule_version)

    def fold_aligned_shard(self, shard: AlignedShard) -> DecayMomentState:
        return fold_aligned_readings(shard.readings, rule_version=shard.rule_version)

    def merge_states(self, states: Iterable[DecayMomentState], rule_version: str) -> DecayMomentState:
        acc = self.empty_state(rule_version=rule_version)
        for st in states:
            acc = merge_moment_states(acc, st)
        return acc

    def aggregate_aligned_shards(
        self, shards: Sequence[AlignedShard], rule_version: str
    ) -> tuple[DecayMomentState, DieAggregateReport]:
        states = [self.fold_aligned_shard(shard) for shard in shards]
        merged = self.merge_states(states, rule_version=rule_version)
        return merged, finalize_moment_state(merged)

    def aggregate_die_shards(
        self, shards: Sequence[DieShard], profile: CalibrationProfile
    ) -> tuple[tuple[AlignedShard, ...], DecayMomentState, DieAggregateReport]:
        aligned = self._align_service.align_shards(shards, profile)
        state, report = self.aggregate_aligned_shards(aligned, rule_version=profile.rule_version)
        return aligned, state, report

    def finalize(self, state: DecayMomentState) -> DieAggregateReport:
        return finalize_moment_state(state)

    @staticmethod
    def exact_scalar_moments(values: Sequence[float]) -> ExactScalarMoments:
        return compute_exact_scalar_moments(values)
