"""Optional HGraph-powered forecast signal research pipeline.

This package is isolated from the production Telegram worker and all broker APIs.
"""

from .forecaster import HGraphGatedForecaster
from .graphs import forecast_candidate

__all__ = ["HGraphGatedForecaster", "forecast_candidate"]
