"""Public facade for deterministic multi-die electret charge-decay reduction."""

from .contracts import (
    DecayMomentState,
    DieAggregateReport,
    ExactScalarMoments,
    VAL_SCALE,
    WT_SCALE,
)
from .service import DieAggregatorService

__all__ = [
    "DecayMomentState",
    "DieAggregateReport",
    "DieAggregatorService",
    "ExactScalarMoments",
    "VAL_SCALE",
    "WT_SCALE",
]
