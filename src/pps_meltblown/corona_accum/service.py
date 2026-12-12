"""Public service facade for corona-voltage microbatch gradient accumulation and checkpointing."""

from __future__ import annotations

from dataclasses import replace
from typing import Iterable, Sequence

from pps_meltblown.roll_checkpoint.contracts import CheckpointRecord, VersionMismatchError
from pps_meltblown.roll_checkpoint.service import RollCheckpointService

from .contracts import (
    CoronaStepResult,
    FeatureVectorLike,
    MicrobatchGradBuffer,
    ThermalScheduleConfig,
)
from .voltage_step import (
    accumulate_microbatch_buffer,
    compute_macro_step,
    merge_grad_buffers,
)


class CoronaAccumService:
    """Coordinates mask-aware microbatch gradient accumulation with optimistic checkpointing."""

    def __init__(
        self,
        checkpoint_service: RollCheckpointService,
        schedule_config: ThermalScheduleConfig | None = None,
    ) -> None:
        self._checkpoint_service = checkpoint_service
        self._base_schedule = schedule_config or ThermalScheduleConfig()

    def start_buffer(self, rule_version: str | None = None) -> MicrobatchGradBuffer:
        active = self._checkpoint_service.get_active_rule_version()
        target_ver = rule_version or active.version_id
        if target_ver != active.version_id:
            raise VersionMismatchError(f"Inactive version {target_ver}; active is {active.version_id}")
        ckpt = self._checkpoint_service.get_checkpoint(target_ver)
        return MicrobatchGradBuffer(target_ver, ckpt.weights, ckpt.bias)

    def accumulate_microbatch(
        self, buffer: MicrobatchGradBuffer, items: Iterable[FeatureVectorLike]
    ) -> MicrobatchGradBuffer:
        self._checkpoint_service.assert_active_version(buffer.rule_version)
        return accumulate_microbatch_buffer(buffer=buffer, items=items)

    def merge_buffers(self, buffers: Sequence[MicrobatchGradBuffer]) -> MicrobatchGradBuffer:
        if not buffers:
            raise ValueError("buffers must be non-empty")
        acc = buffers[0]
        for nxt in buffers[1:]:
            acc = merge_grad_buffers(acc, nxt)
        return acc

    def commit_macro_step(
        self, buffer: MicrobatchGradBuffer, expected_revision: int | None = None
    ) -> CoronaStepResult:
        rule = self._checkpoint_service.assert_active_version(buffer.rule_version)
        ckpt = self._checkpoint_service.get_checkpoint(rule.version_id)
        schedule = replace(self._base_schedule, clip_norm=rule.clip_norm)
        new_w, new_b, loss, raw_n, clip_n, clipped, eff_lr, digest = compute_macro_step(
            buffer, ckpt.step_num, schedule
        )
        next_step = ckpt.step_num + 1 if buffer.active_count > 0 else ckpt.step_num
        updated = CheckpointRecord(
            ckpt.checkpoint_id, rule.version_id, ckpt.revision, next_step, new_w, new_b, eff_lr, digest
        )
        rev = ckpt.revision if expected_revision is None else expected_revision
        saved = self._checkpoint_service.advance_checkpoint(updated, expected_revision=rev)
        return CoronaStepResult(
            rule.version_id, saved.step_num, buffer.active_count, buffer.microbatch_count,
            loss, raw_n, clip_n, clipped, eff_lr, saved,
        )

    def preview_macro_step(
        self, buffer: MicrobatchGradBuffer, step_num: int, clip_norm: float | None = None
    ) -> tuple[tuple[float, float, float], float, float, float, bool]:
        cfg = replace(self._base_schedule, clip_norm=clip_norm or self._base_schedule.clip_norm)
        new_w, new_b, mean_loss, raw_norm, _, was_clipped, _, _ = compute_macro_step(buffer, step_num, cfg)
        return new_w, new_b, mean_loss, raw_norm, was_clipped
