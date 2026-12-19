"""Adapter from Quant contracts to the existing local SQLite paper simulator."""
from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from ..contracts import MarketHistory, QuantRunRequest
from ..errors import OptionalDependencyError


class _RequestHorizonForecaster:
    """Bind request-specific forecast horizons without mutating shared adapters."""

    def __init__(self, forecaster, horizon: int) -> None:
        self.forecaster = forecaster
        self.horizon = horizon

    def forecast(self, symbol, price_bars):
        explicit = getattr(self.forecaster, "forecast_with_horizon", None)
        if callable(explicit):
            return explicit(symbol, price_bars, self.horizon)
        return self.forecaster.forecast(symbol, price_bars)


class SimPortfolioPaperAdapter:
    def __init__(self, ledger_dir: str | Path = "data/quant-ledgers", config=None) -> None:
        self.ledger_dir = Path(ledger_dir)
        self.config = config

    def replay(self, history: MarketHistory, request: QuantRunRequest, forecaster):
        try:
            from decimal import Decimal
            from sim_portfolio import PriceBar, SimConfig, SimulatedPortfolio
        except ImportError as exc:
            raise OptionalDependencyError(
                "Install requirements-sim.txt for the paper simulator."
            ) from exc

        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        run_token = uuid4().hex
        ledger_path = self.ledger_dir / f"quant-{run_token}.sqlite3"
        portfolio_id = f"quant_{run_token[:16]}"
        bars = [
            PriceBar(bar.session, bar.close, history.symbol)
            for bar in history.bars
        ]
        config = self.config or SimConfig(
            starting_cash=Decimal("10000"),
            fill_rule="next_close",
            fee_bps=Decimal("1"),
            slippage_bps=Decimal("5"),
            fraction=Decimal("0.10"),
            max_gross_fraction=Decimal("1"),
        )
        replay_forecaster = _RequestHorizonForecaster(forecaster, request.horizon)
        summary = SimulatedPortfolio.replay(
            ledger_path,
            portfolio_id,
            bars,
            replay_forecaster,
            config=config,
            name=f"Quant paper {request.symbol}",
            replace=True,
        )
        return dict(summary)
