"""Optional FastAPI adapter. No FastAPI import occurs until create_app is called."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import date

from .config import FeatureFlags
from .contracts import QuantRunRequest
from .errors import FeatureDisabledError, OptionalDependencyError, QuantStackError


def create_app(service, *, flags: FeatureFlags | None = None):
    resolved_flags = flags or FeatureFlags.from_env()
    if not resolved_flags.quant_api_enabled:
        raise FeatureDisabledError("QUANT_API_ENABLED is false.")

    try:
        from fastapi import FastAPI, HTTPException, Request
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

    app = FastAPI(title="Quant Research API", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "quant_stack_enabled": resolved_flags.quant_stack_enabled,
            "paper_enabled": resolved_flags.quant_paper_enabled,
        }

    @app.post("/runs")
    async def create_run(payload: dict, request: Request):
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
            result = await asyncio.to_thread(request.app.state.quant_service.run, run_request)
        except FeatureDisabledError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except QuantStackError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return result.as_dict()

    return app
