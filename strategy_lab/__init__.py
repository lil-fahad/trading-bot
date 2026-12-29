"""Rule-based strategies and overfitting checks for the paper simulator.

Research only. Prices come from caller-supplied local files. This package does
not fetch data, contact a broker, or submit orders.
"""

from .strategies import (
    MovingAverageStrategy,
    PullbackStrategy,
    RuleForecaster,
    TrendEnsembleStrategy,
)
from .validation import (
    block_bootstrap_mean,
    deflated_sharpe_ratio,
    probability_of_backtest_overfitting,
    probabilistic_sharpe_ratio,
    walk_forward_select,
)

__all__ = [
    "MovingAverageStrategy",
    "PullbackStrategy",
    "RuleForecaster",
    "TrendEnsembleStrategy",
    "block_bootstrap_mean",
    "deflated_sharpe_ratio",
    "probability_of_backtest_overfitting",
    "probabilistic_sharpe_ratio",
    "walk_forward_select",
]
