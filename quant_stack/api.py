"""Optional FastAPI adapter. No FastAPI import occurs until create_app is called."""
from __future__ import annotations

import asyncio
import hmac
import os
from contextlib import asynccontextmanager
from datetime import date

from .config import FeatureFlags
from .contracts import QuantRunRequest
from .errors import (
    ConfigurationError,
    FeatureDisabledError,
    OptionalDependencyError,
    QuantStackError,
)


def create_app(service, *, flags: FeatureFlags | None = None, api_key: str | None = None):
    resolved_flags = flags or FeatureFlags.from_env()
    if not resolved_flags.quant_api_enabled:
        raise FeatureDisabledError("QUANT_API_ENABLED is false.")

    secret = os.environ.get("QUANT_API_KEY", "") if api_key is None else str(api_key)
    secret = secret.strip()
    if len(secret) < 32:
        raise ConfigurationError("QUANT_API_KEY must be configured with at least 32 characters.")

    try:
        from fastapi import FastAPI, Header, HTTPException
    except ImportError as exc:
        raise OptionalDependencyError(
            "FastAPI is optional. Install requirements-quant-api.txt to run the Quant API."
        ) from exc

    @asynccontextmanager
    async def lifespan(app):
        # Model weights and network clients remain lazy; only the injected service is registered.
        app.state.quant_service = service
        yield
        app.state.quant_service = None

    app = FastAPI(title="Quant Research API", version="0.2.0", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "quant_stack_enabled": resolved_flags.quant_stack_enabled,
            "paper_enabled": resolved_flags.quant_paper_enabled,
        }

    @app.post("/runs")
    async def create_run(payload: dict, authorization: str | None = Header(default=None)):
        scheme, separator, supplied = (authorization or "").partition(" ")
        if scheme.casefold() != "bearer" or not separator or not hmac.compare_digest(supplied, secret):
            raise HTTPException(
                status_code=401,
                detail="Authentication required.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        try:
            run_request = QuantRunRequest(
                symbol=payload["symbol"],
                start=date.fromisoformat(payload["start"]),
                end=date.fromisoformat(payload["end"]),
                horizon=payload.get("horizon", 5),
                mode=payload.get("mode", "research"),
            )
        except (KeyError, TypeError, ValueError, QuantStackError) as exc:
            raise HTTPException(status_code=422, detail="Invalid Quant run request.") from exc
        try:
            result = await asyncio.to_thread(service.run, run_request)
        except FeatureDisabledError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except QuantStackError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return result.as_dict()

    return app
