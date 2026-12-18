"""Uvicorn factory for a separate optional Quant API process.

Run with: uvicorn quant_stack.asgi:app_factory --factory
"""
from __future__ import annotations

from .api import create_app
from .config import FeatureFlags
from .factory import build_service


def app_factory():
    flags = FeatureFlags.from_env()
    return create_app(build_service(flags=flags), flags=flags)
