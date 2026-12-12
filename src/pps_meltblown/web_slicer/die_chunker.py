"""Deterministic meltblown die-zone chunking, edge-trim masking, and window filtering."""

from __future__ import annotations

from dataclasses import replace
from typing import Iterable, Sequence

from .contracts import DieShard, WebSample, WindingWindow, canonical_sample_key


def apply_edge_trim_mask(sample: WebSample, web_width_mm: int = 1600, trim_margin_mm: int = 40) -> WebSample:
    """Mark samples inside left/right meltblown trim margins as edge waste."""
    if sample.is_padded or sample.is_edge_trim:
        return sample
    if trim_margin_mm <= sample.width_mm <= (web_width_mm - trim_margin_mm):
        return sample
    return replace(sample, is_edge_trim=True)


def filter_winding_window(
    samples: Iterable[WebSample],
    window: WindingWindow | None,
    web_width_mm: int = 1600,
    trim_margin_mm: int = 40,
) -> tuple[list[WebSample], int]:
    """Filter samples into [start_epoch_s, end_epoch_s) while preserving explicit padded slots."""
    retained: list[WebSample] = []
    dropped = 0
    for item in samples:
        if item.is_padded:
            retained.append(item)
            continue
        if window is not None and not window.contains(item.event_epoch_s):
            dropped += 1
            continue
        retained.append(apply_edge_trim_mask(item, web_width_mm=web_width_mm, trim_margin_mm=trim_margin_mm))
    return retained, dropped


def build_die_shard(
    shard_id: str,
    die_zone: str,
    rule_version: str,
    records: Sequence[WebSample],
    window_dropped_count: int = 0,
    canonical_sort: bool = True,
) -> DieShard:
    """Construct an immutable DieShard with deterministic ordering and mask counts."""
    ordered = tuple(sorted(records, key=canonical_sample_key)) if canonical_sort else tuple(records)
    masked = sum(1 for r in ordered if r.is_edge_trim or r.is_padded)
    lot = next((r.web_lot for r in ordered if not r.is_padded), "LOT-EMPTY")
    return DieShard(shard_id, die_zone, lot, rule_version, ordered, len(ordered) - masked, masked, window_dropped_count)


def chunk_records_by_sizes(
    records: Sequence[WebSample],
    rule_version: str,
    chunk_sizes: Sequence[int],
    prefix: str = "mb",
    canonical_sort: bool = False,
) -> tuple[DieShard, ...]:
    """Split a sample sequence into arbitrary unequal microbatches without dropping tail items."""
    if not chunk_sizes or any(size <= 0 for size in chunk_sizes):
        raise ValueError("chunk_sizes must contain positive integers")
    shards: list[DieShard] = []
    idx, part, total = 0, 0, len(records)
    while idx < total:
        size = chunk_sizes[part % len(chunk_sizes)]
        slice_items = records[idx : idx + size]
        zone = slice_items[0].die_zone if len({r.die_zone for r in slice_items}) == 1 else "MIXED"
        shards.append(build_die_shard(f"{prefix}-{part:04d}", zone, rule_version, slice_items, canonical_sort=canonical_sort))
        idx += size
        part += 1
    return tuple(shards)


def group_records_by_die_zone(
    records: Sequence[WebSample],
    rule_version: str,
    window_dropped_count: int = 0,
    pad_multiple: int = 0,
) -> tuple[DieShard, ...]:
    """Partition records by meltblown die_zone with optional fixed-width batch padding."""
    buckets: dict[str, list[WebSample]] = {}
    for item in records:
        buckets.setdefault(item.die_zone, []).append(item)
    shards: list[DieShard] = []
    for idx, zone in enumerate(sorted(buckets)):
        items = list(buckets[zone])
        if pad_multiple > 1 and (len(items) % pad_multiple) != 0:
            ref = items[0]
            for pad_i in range(pad_multiple - (len(items) % pad_multiple)):
                items.append(WebSample(
                    ref.roll_id, ref.web_lot, zone, 0, 900_000 + pad_i, ref.event_epoch_s,
                    999.0, 999.0, 999.0, 99.9, 9.9, False, True, "OK",
                ))
        shards.append(build_die_shard(
            f"zone-{zone}-{idx:02d}", zone, rule_version, items,
            window_dropped_count=window_dropped_count if idx == 0 else 0, canonical_sort=True,
        ))
    return tuple(shards)
