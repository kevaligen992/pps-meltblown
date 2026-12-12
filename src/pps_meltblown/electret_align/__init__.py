"""Public facade for electret cross-batch scaling, sentinel isolation, and zero-mask alignment."""

from .contracts import (
    AlignedReading,
    AlignedShard,
    CalibrationProfile,
)
from .service import ElectretAlignService

__all__ = [
    "AlignedReading",
    "AlignedShard",
    "CalibrationProfile",
    "ElectretAlignService",
]
