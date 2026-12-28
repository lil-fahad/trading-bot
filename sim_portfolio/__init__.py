"""Simulated forecast portfolio for US equities.

Local ledger only. Cash is USD and sessions follow the NYSE calendar in
America/New_York. This package never places orders, never contacts a broker
(including paper-trading endpoints), and never moves money. Prices are supplied
by the caller from CSV files or in-memory bars.
"""

from .constants import DISCLAIMER, DISCLAIMER_AR, MODULE_TITLE
from .market import CURRENCY, DEFAULT_SYMBOLS, EXCHANGE, TIMEZONE
from .engine import FILL_NEXT_CLOSE, FILL_SIGNAL_CLOSE, SimConfig
from .errors import SimPortfolioError
from .ledger import SimulatedPortfolio
from .prices import PriceBar, load_prices_csv, load_signals_csv
from .risk import RiskPolicy
from .signals import ForecastSignal, Forecaster, signal_from_mapping, signals_from_forecaster
from .pretrained import PretrainedForecastForecaster
from .telegram_cmd import read_only_summary_command

__all__ = [
    "CURRENCY",
    "DEFAULT_SYMBOLS",
    "DISCLAIMER",
    "DISCLAIMER_AR",
    "EXCHANGE",
    "FILL_NEXT_CLOSE",
    "FILL_SIGNAL_CLOSE",
    "MODULE_TITLE",
    "TIMEZONE",
    "ForecastSignal",
    "Forecaster",
    "PriceBar",
    "PretrainedForecastForecaster",
    "RiskPolicy",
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
