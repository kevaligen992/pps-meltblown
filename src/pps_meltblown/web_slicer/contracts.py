"""Public contracts for meltblown die web samples, winding windows, and shards."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


def canonical_sample_key(sample: "WebSample") -> tuple[str, int, int, str]:
    """Deterministic spatial-temporal coordinate key for order-invariant reduction."""
    return (sample.die_zone, sample.width_mm, sample.sample_seq, sample.roll_id)


@dataclass(frozen=True)
class WebSample:
    roll_id: str
    web_lot: str
    die_zone: str
    width_mm: int
    sample_seq: int
    event_epoch_s: int
    corona_kv: float
    basis_gsm: float
    surface_kv: float
    decay_pct: float
    air_bar: float
    is_edge_trim: bool = False
    is_padded: bool = False
    sensor_flag: str = "OK"

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "WebSample":
        return cls(
            str(payload["roll_id"]), str(payload.get("web_lot", "LOT-DEFAULT")),
            str(payload["die_zone"]), int(payload["width_mm"]), int(payload["sample_seq"]),
            int(payload["event_epoch_s"]), float(payload["corona_kv"]), float(payload["basis_gsm"]),
            float(payload["surface_kv"]), float(payload["decay_pct"]), float(payload["air_bar"]),
            bool(payload.get("is_edge_trim", False)), bool(payload.get("is_padded", False)),
            str(payload.get("sensor_flag", "OK")),
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class WindingWindow:
    start_epoch_s: int
    end_epoch_s: int
    rule_version: str

    def __post_init__(self) -> None:
        if self.end_epoch_s <= self.start_epoch_s:
            raise ValueError(f"Invalid winding window: end ({self.end_epoch_s}) <= start ({self.start_epoch_s})")

    def contains(self, epoch_s: int) -> bool:
        return self.start_epoch_s <= epoch_s < self.end_epoch_s


@dataclass(frozen=True)
class DieShard:
    shard_id: str
    die_zone: str
    web_lot: str
    rule_version: str
    records: tuple[WebSample, ...]
    valid_count: int
    masked_count: int
    window_dropped_count: int


@dataclass(frozen=True)
class SlicingSummary:
    total_received: int
    retained_count: int
    masked_count: int
    window_dropped_count: int
    shard_count: int
    zones: tuple[str, ...]
