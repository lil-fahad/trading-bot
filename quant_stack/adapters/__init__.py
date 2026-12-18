"""Optional concrete adapters for the isolated Quant application layer."""
from .market_data import YahooFinanceDailyAdapter
from .pretrained import PretrainedForecastAdapter
from .paper import SimPortfolioPaperAdapter

__all__ = ["YahooFinanceDailyAdapter", "PretrainedForecastAdapter", "SimPortfolioPaperAdapter"]
