from datetime import date, datetime, timezone
from decimal import Decimal
from threading import current_thread

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from quant_stack import (
    DataProvenance,
    FeatureFlags,
    ForecastOutput,
    MarketBar,
    MarketHistory,
    QuantRunRequest,
    QuantRunService,
)


class FakeMarket:
    def load(self, request):
        bars = (
            MarketBar(date(2026, 12, 15), Decimal("100")),
            MarketBar(date(2026, 12, 16), Decimal("101")),
        )
        provenance = DataProvenance(
            "fixture",
            datetime.now(timezone.utc),
            request.start,
            request.end,
            request.symbol,
            "USD",
            True,
            len(bars),
            "a" * 64,
        )
        return MarketHistory(request.symbol, bars, provenance)


class FakeForecast:
    def predict(self, history, horizon):
        return ForecastOutput("fixture-model", horizon, "long", Decimal("0.02"), Decimal("0.8"))


class ThreadCheckingService(QuantRunService):
    def run(self, request: QuantRunRequest):
        self.thread_name = current_thread().name
        return super().run(request)


def test_fastapi_lifespan_and_off_loop_quant_run():
    from quant_stack.api import create_app

    flags = FeatureFlags(quant_stack_enabled=True, quant_api_enabled=True)
    service = ThreadCheckingService(FakeMarket(), FakeForecast(), flags=flags)
    app = create_app(service, flags=flags, api_key="quant-test-key-xxxxxxxxxxxxxxxxxxxxxxxx")

    with TestClient(app) as client:
        assert app.state.quant_service is service
        assert client.get("/health").json()["status"] == "ok"
        response = client.post("/runs", headers={"Authorization": "Bearer quant-test-key-xxxxxxxxxxxxxxxxxxxxxxxx"}, json={
            "symbol": "AAPL",
            "start": "2026-12-01",
            "end": "2026-12-18",
            "horizon": 5,
            "mode": "research",
        })
        assert response.status_code == 200
        assert response.json()["symbol"] == "AAPL"
        assert service.thread_name != current_thread().name

    assert app.state.quant_service is None


def test_api_is_disabled_by_default():
    from quant_stack.api import create_app
    from quant_stack.errors import FeatureDisabledError

    service = ThreadCheckingService(FakeMarket(), FakeForecast(), flags=FeatureFlags())
    with pytest.raises(FeatureDisabledError):
        create_app(service, flags=FeatureFlags())
