"""Strict, default-off feature flags for the isolated Quant layer."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
import os

from .errors import ConfigurationError, UnsupportedExecutionError


def _flag(source: Mapping[str, str], key: str) -> bool:
    raw = source.get(key)
    if raw is None or str(raw).strip() == "":
        return False
    value = str(raw).strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(f"{key} must be true or false.")


@dataclass(frozen=True)
class FeatureFlags:
    quant_stack_enabled: bool = False
    quant_api_enabled: bool = False
    quant_paper_enabled: bool = False

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "FeatureFlags":
        source = os.environ if env is None else env
        if _flag(source, "QUANT_LIVE_EXECUTION_ENABLED"):
            raise UnsupportedExecutionError(
                "Live execution is not implemented; QUANT_LIVE_EXECUTION_ENABLED must remain false."
            )
        return cls(
            quant_stack_enabled=_flag(source, "QUANT_STACK_ENABLED"),
            quant_api_enabled=_flag(source, "QUANT_API_ENABLED"),
            quant_paper_enabled=_flag(source, "QUANT_PAPER_ENABLED"),
        )
