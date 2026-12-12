"""Public facade for corona-voltage microbatch gradient accumulation and thermal scheduling."""

from .contracts import (
    CoronaSample,
    CoronaStepResult,
    FeatureVectorLike,
    MicrobatchGradBuffer,
    ThermalScheduleConfig,
)
from .service import CoronaAccumService

__all__ = [
    "CoronaAccumService",
    "CoronaSample",
    "CoronaStepResult",
    "FeatureVectorLike",
    "MicrobatchGradBuffer",
    "ThermalScheduleConfig",
]
