from datetime import date
from threading import current_thread

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from quant_stack import FeatureFlags, QuantRunRequest, QuantRunService
from tests.test_quant_stack import FakeForecast, FakeMarket


class ThreadCheckingService(QuantRunService):
    def run(self, request: QuantRunRequest):
        self.thread_name = current_thread().name
        return super().run(request)


def test_fastapi_lifespan_and_off_loop_quant_run():
    from quant_stack.api import create_app

    service = ThreadCheckingService(
        FakeMarket(),
        FakeForecast(),
        flags=FeatureFlags(quant_stack_enabled=True, quant_api_enabled=True),
    )
    app = create_app(service, flags=FeatureFlags(quant_stack_enabled=True, quant_api_enabled=True))

    with TestClient(app) as client:
        assert app.state.quant_service is service
        assert client.get("/health").json()["status"] == "ok"
        response = client.post("/runs", json={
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
