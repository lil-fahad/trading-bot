from datetime import date, datetime, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from quant_stack.config import FeatureFlags
from quant_stack.api import create_app
from quant_stack.errors import ConfigurationError


FLAGS = FeatureFlags(quant_stack_enabled=True, quant_api_enabled=True)
API_KEY = "quant-test-key-" + ("x" * 40)


class FakeService:
    def run(self, request):
        return SimpleNamespace(as_dict=lambda: {"symbol": request.symbol, "mode": request.mode})


def _payload():
    return {
        "symbol": "AAPL",
        "start": "2026-12-01",
        "end": "2026-12-18",
        "horizon": 5,
        "mode": "research",
    }


def test_quant_run_requires_valid_bearer_token():
    app = create_app(FakeService(), flags=FLAGS, api_key=API_KEY)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/runs", json=_payload()).status_code == 401
        assert client.post(
            "/runs", json=_payload(),
            headers={"Authorization": "Bearer invalid"},
        ).status_code == 401
        response = client.post(
            "/runs", json=_payload(),
            headers={"Authorization": f"Bearer {API_KEY}"},
        )
        assert response.status_code == 200
        assert response.json() == {"symbol": "AAPL", "mode": "research"}


def test_quant_api_refuses_missing_or_weak_api_key(monkeypatch):
    monkeypatch.delenv("QUANT_API_KEY", raising=False)
    with pytest.raises(ConfigurationError, match="QUANT_API_KEY"):
        create_app(FakeService(), flags=FLAGS)
    with pytest.raises(ConfigurationError, match="at least 32"):
        create_app(FakeService(), flags=FLAGS, api_key="short")
