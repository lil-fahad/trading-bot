from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from quant_stack import (
    DataProvenance,
    FeatureFlags,
    ForecastOutput,
    MarketBar,
    MarketHistory,
    QuantRunRequest,
    QuantRunService,
)
from quant_stack.errors import (
    ConfigurationError,
    DataQualityError,
    FeatureDisabledError,
    UnsupportedExecutionError,
)


def history():
    bars = (
        MarketBar(date(2026, 12, 15), Decimal("100")),
        MarketBar(date(2026, 12, 16), Decimal("101")),
    )
    provenance = DataProvenance(
        provider="fixture",
        retrieved_at=datetime.now(timezone.utc),
        requested_start=date(2026, 12, 1),
        requested_end=date(2026, 12, 18),
        symbol="AAPL",
        currency="USD",
        adjusted=True,
        row_count=2,
        sha256="a" * 64,
    )
    return MarketHistory("AAPL", bars, provenance)


class FakeMarket:
    def __init__(self, value=None):
        self.value = value or history()
        self.calls = 0

    def load(self, request):
        self.calls += 1
        return self.value


class FakeForecast:
    def __init__(self):
        self.calls = 0

    def predict(self, market_history, horizon):
        self.calls += 1
        return ForecastOutput("fixture-model", horizon, "long", Decimal("0.02"), Decimal("0.8"))


class FakeSimulator:
    def __init__(self):
        self.calls = 0

    def replay(self, market_history, request, forecaster):
        self.calls += 1
        return {"total_return": "0.03", "orders_sent": 0}


def test_flags_default_off_and_parse_strictly():
    flags = FeatureFlags.from_env({})
    assert flags == FeatureFlags(False, False, False)
    assert FeatureFlags.from_env({
        "QUANT_STACK_ENABLED": "true",
        "QUANT_PAPER_ENABLED": "1",
    }).quant_paper_enabled is True
    with pytest.raises(ConfigurationError):
        FeatureFlags.from_env({"QUANT_STACK_ENABLED": "sometimes"})
    with pytest.raises(UnsupportedExecutionError):
        FeatureFlags.from_env({"QUANT_LIVE_EXECUTION_ENABLED": "true"})


def test_disabled_stack_fails_before_touching_adapters():
    market = FakeMarket()
    forecast = FakeForecast()
    service = QuantRunService(market, forecast, flags=FeatureFlags())
    request = QuantRunRequest("AAPL", date(2026, 12, 1), date(2026, 12, 18))
    with pytest.raises(FeatureDisabledError):
        service.run(request)
    assert market.calls == 0
    assert forecast.calls == 0


def test_research_run_uses_provenance_and_never_calls_simulator():
    market = FakeMarket()
    forecast = FakeForecast()
    simulator = FakeSimulator()
    service = QuantRunService(
        market,
        forecast,
        simulator,
        flags=FeatureFlags(quant_stack_enabled=True),
    )
    request = QuantRunRequest("AAPL", date(2026, 12, 1), date(2026, 12, 18))
    result = service.run(request)
    assert result.request == request
    assert result.provenance.sha256 == "a" * 64
    assert result.forecast.direction == "long"
    assert result.summary == {}
    assert simulator.calls == 0
    assert result.as_dict()["provenance"]["currency"] == "USD"


def test_paper_run_requires_its_own_flag():
    market = FakeMarket()
    forecast = FakeForecast()
    simulator = FakeSimulator()
    service = QuantRunService(
        market,
        forecast,
        simulator,
        flags=FeatureFlags(quant_stack_enabled=True, quant_paper_enabled=False),
    )
    request = QuantRunRequest("AAPL", date(2026, 12, 1), date(2026, 12, 18), mode="paper")
    with pytest.raises(FeatureDisabledError):
        service.run(request)
    assert market.calls == 0
    assert simulator.calls == 0


def test_paper_run_calls_simulator_only_when_both_flags_are_enabled():
    simulator = FakeSimulator()
    service = QuantRunService(
        FakeMarket(),
        FakeForecast(),
        simulator,
        flags=FeatureFlags(quant_stack_enabled=True, quant_paper_enabled=True),
    )
    request = QuantRunRequest("AAPL", date(2026, 12, 1), date(2026, 12, 18), mode="paper")
    result = service.run(request)
    assert simulator.calls == 1
    assert result.summary["orders_sent"] == 0


def test_market_history_rejects_duplicate_or_out_of_order_sessions():
    bars = (
        MarketBar(date(2026, 12, 16), Decimal("101")),
        MarketBar(date(2026, 12, 15), Decimal("100")),
    )
    provenance = DataProvenance(
        "fixture", datetime.now(timezone.utc), date(2026, 12, 1),
        date(2026, 12, 18), "AAPL", "USD", True, 2, "b" * 64,
    )
    with pytest.raises(DataQualityError, match="increasing"):
        MarketHistory("AAPL", bars, provenance)


def test_market_history_rejects_non_usd_and_bad_provenance():
    with pytest.raises(DataQualityError, match="USD"):
        DataProvenance(
            "fixture", datetime.now(timezone.utc), date(2026, 12, 1),
            date(2026, 12, 18), "AAPL", "SAR", True, 1, "c" * 64,
        )



@pytest.mark.parametrize(
    ("direction", "expected_return"),
    [
        ("long", Decimal("-0.01")),
        ("long", Decimal("0")),
        ("short", Decimal("0.01")),
        ("short", Decimal("0")),
    ],
)
def test_forecast_output_rejects_direction_return_sign_mismatch(direction, expected_return):
    with pytest.raises(DataQualityError, match="direction"):
        ForecastOutput("fixture-model", 5, direction, expected_return, Decimal("0.8"))


@pytest.mark.parametrize("horizon", [True, 1.5, "5"])
def test_forecast_output_rejects_non_integer_horizon(horizon):
    with pytest.raises(DataQualityError, match="horizon"):
        ForecastOutput("fixture-model", horizon, "long", Decimal("0.02"), Decimal("0.8"))


@pytest.mark.parametrize("row_count", [True, 1.5, "2"])
def test_data_provenance_rejects_non_integer_row_count(row_count):
    with pytest.raises(DataQualityError, match="row_count"):
        DataProvenance(
            provider="fixture",
            retrieved_at=datetime.now(timezone.utc),
            requested_start=date(2026, 12, 1),
            requested_end=date(2026, 12, 18),
            symbol="AAPL",
            currency="USD",
            adjusted=True,
            row_count=row_count,
            sha256="d" * 64,
        )
