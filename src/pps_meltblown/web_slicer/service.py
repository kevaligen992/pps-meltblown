"""Public service facade for meltblown web intake, windowing, and sharding."""

from __future__ import annotations

from typing import Iterable, Sequence

from .contracts import DieShard, SlicingSummary, WebSample, WindingWindow
from .die_chunker import (
    build_die_shard,
    chunk_records_by_sizes,
    filter_winding_window,
    group_records_by_die_zone,
)


class WebSlicerService:
    """Slices raw PPS meltblown sensor streams into windowed, masked die shards."""

    def __init__(self, web_width_mm: int = 1600, trim_margin_mm: int = 40) -> None:
        if web_width_mm <= 2 * trim_margin_mm:
            raise ValueError("web_width_mm must exceed twice trim_margin_mm")
        self._web_width_mm = web_width_mm
        self._trim_margin_mm = trim_margin_mm

    def _filter(self, samples: Iterable[WebSample], window: WindingWindow | None) -> tuple[int, list[WebSample], int]:
        raw = list(samples)
        retained, dropped = filter_winding_window(raw, window, self._web_width_mm, self._trim_margin_mm)
        return len(raw), retained, dropped

    def slice_full_batch(
        self, samples: Iterable[WebSample], rule_version: str,
        window: WindingWindow | None = None, shard_id: str = "full-batch",
    ) -> tuple[DieShard, SlicingSummary]:
        total, retained, dropped = self._filter(samples, window)
        zone = retained[0].die_zone if retained and len({r.die_zone for r in retained}) == 1 else "ALL"
        shard = build_die_shard(shard_id, zone, rule_version, retained, dropped, canonical_sort=True)
        zones = tuple(sorted({r.die_zone for r in retained}))
        return shard, SlicingSummary(total, len(retained), shard.masked_count, dropped, 1, zones)

    def slice_microbatches(
        self, samples: Iterable[WebSample], rule_version: str,
        batch_size: int | Sequence[int] = 16, window: WindingWindow | None = None, canonical_sort: bool = False,
    ) -> tuple[tuple[DieShard, ...], SlicingSummary]:
        total, retained, dropped = self._filter(samples, window)
        sizes = [batch_size] if isinstance(batch_size, int) else list(batch_size)
        shards = chunk_records_by_sizes(retained, rule_version, sizes, "microbatch", canonical_sort)
        zones = tuple(sorted({r.die_zone for r in retained}))
        return shards, SlicingSummary(total, len(retained), sum(s.masked_count for s in shards), dropped, len(shards), zones)

    def shard_by_die_zone(
        self, samples: Iterable[WebSample], rule_version: str,
        window: WindingWindow | None = None, pad_multiple: int = 0,
    ) -> tuple[tuple[DieShard, ...], SlicingSummary]:
        total, retained, dropped = self._filter(samples, window)
        shards = group_records_by_die_zone(retained, rule_version, dropped, pad_multiple)
        zones = tuple(s.die_zone for s in shards)
        return shards, SlicingSummary(total, len(retained), sum(s.masked_count for s in shards), dropped, len(shards), zones)

    @staticmethod
    def split_adjacent_windows(
        samples: Sequence[WebSample], boundaries: Sequence[int], rule_version: str,
    ) -> dict[WindingWindow, tuple[WebSample, ...]]:
        """Partition samples across contiguous half-open winding windows with zero overlap."""
        if len(boundaries) < 2:
            raise ValueError("boundaries must contain at least 2 epoch timestamps")
        result: dict[WindingWindow, tuple[WebSample, ...]] = {}
        for i in range(len(boundaries) - 1):
            win = WindingWindow(boundaries[i], boundaries[i + 1], rule_version)
            result[win] = tuple(s for s in samples if win.contains(s.event_epoch_s))
        return result
