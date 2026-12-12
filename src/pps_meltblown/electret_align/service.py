"""Public service facade for cross-batch electret feature scaling and sentinel gating."""

from __future__ import annotations

from typing import Iterable, Sequence

from pps_meltblown.roll_checkpoint.contracts import RuleVersionRecord
from pps_meltblown.web_slicer.contracts import DieShard

from .charge_norm import align_single_sample, safe_standardize
from .contracts import AlignedReading, AlignedShard, CalibrationProfile


class ElectretAlignService:
    """Aligns sliced meltblown shards against a version-locked CalibrationProfile."""

    def build_profile(self, rule: RuleVersionRecord) -> CalibrationProfile:
        return CalibrationProfile.from_rule_version(rule)

    def align_shard(self, shard: DieShard, profile: CalibrationProfile) -> AlignedShard:
        if shard.rule_version != profile.rule_version:
            raise ValueError(
                f"Shard rule_version ({shard.rule_version}) != profile rule_version ({profile.rule_version})"
            )
        readings: list[AlignedReading] = []
        active_count = 0
        masked_count = 0
        sentinel_count = 0
        for sample in shard.records:
            aligned = align_single_sample(sample, profile)
            readings.append(aligned)
            if aligned.active_mask:
                active_count += 1
            elif aligned.masked_by_pad_or_trim:
                masked_count += 1
            elif aligned.sentinel_quarantined:
                sentinel_count += 1
        return AlignedShard(
            shard_id=shard.shard_id,
            die_zone=shard.die_zone,
            web_lot=shard.web_lot,
            rule_version=profile.rule_version,
            readings=tuple(readings),
            active_count=active_count,
            masked_count=masked_count,
            sentinel_count=sentinel_count,
        )

    def align_shards(
        self, shards: Iterable[DieShard], profile: CalibrationProfile
    ) -> tuple[AlignedShard, ...]:
        return tuple(self.align_shard(shard, profile) for shard in shards)

    def standardize_active_channel(
        self, readings: Sequence[AlignedReading], channel: str = "decay"
    ) -> tuple[float, ...]:
        """Compute zero-variance-safe z-scores strictly over active unmasked readings."""
        active_values: list[float] = []
        for item in readings:
            if not item.active_mask:
                continue
            if channel == "decay":
                active_values.append(item.raw_decay_pct)
            elif channel == "surface":
                active_values.append(item.raw_surface_kv)
            elif channel == "gsm":
                active_values.append(item.raw_basis_gsm)
            else:
                raise ValueError(f"Unsupported electret channel: {channel}")
        return safe_standardize(active_values)

    def collect_quarantined_reasons(self, shards: Sequence[AlignedShard]) -> dict[str, int]:
        """Summarize electrometer sentinel isolation counts by diagnostic cause."""
        counts: dict[str, int] = {}
        for shard in shards:
            for item in shard.readings:
                if item.sentinel_quarantined:
                    counts[item.quarantine_reason] = counts.get(item.quarantine_reason, 0) + 1
        return counts
