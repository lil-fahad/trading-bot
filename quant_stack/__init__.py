"""Optional Quant application layer. Importing this package loads no model/API SDKs."""
from .config import FeatureFlags
from .contracts import DataProvenance, ForecastOutput, MarketBar, MarketHistory, QuantRunRequest, QuantRunResult
from .errors import (
    DataQualityError,
    FeatureDisabledError,
    OptionalDependencyError,
    QuantStackError,
    UnsupportedExecutionError,
)
from .service import QuantRunService

__all__ = [
    "DataProvenance", "DataQualityError", "FeatureDisabledError", "FeatureFlags",
    "ForecastOutput", "MarketBar", "MarketHistory", "OptionalDependencyError",
    "QuantRunRequest", "QuantRunResult", "QuantRunService", "QuantStackError",
    "UnsupportedExecutionError",
]
