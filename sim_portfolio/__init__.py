"""Simulated forecast portfolio.

Local ledger only. This package never places orders, never contacts a broker
(including paper-trading endpoints), and never moves money. Prices are supplied
by the caller from CSV files or in-memory bars.
"""

from .constants import DISCLAIMER, DISCLAIMER_AR, MODULE_TITLE
from .engine import FILL_NEXT_CLOSE, FILL_SIGNAL_CLOSE, SimConfig
from .errors import SimPortfolioError
from .ledger import SimulatedPortfolio
from .prices import PriceBar, load_prices_csv, load_signals_csv
from .signals import ForecastSignal, Forecaster, signal_from_mapping, signals_from_forecaster
from .telegram_cmd import read_only_summary_command

__all__ = [
    "DISCLAIMER",
    "DISCLAIMER_AR",
    "FILL_NEXT_CLOSE",
    "FILL_SIGNAL_CLOSE",
    "MODULE_TITLE",
    "ForecastSignal",
    "Forecaster",
    "PriceBar",
    "SimConfig",
    "SimPortfolioError",
    "SimulatedPortfolio",
    "load_prices_csv",
    "load_signals_csv",
    "read_only_summary_command",
    "signal_from_mapping",
    "signals_from_forecaster",
]

__title__ = MODULE_TITLE
