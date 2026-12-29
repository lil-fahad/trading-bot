from __future__ import annotations

import json
import os
import secrets
import sys
from pathlib import Path
from typing import Mapping

from .ai_settings import DEFAULT_AI_BASE_URL, DEFAULT_AI_MODEL, ai_api_key_from_env
from .config import Config, hash_password


def _required(env: Mapping[str, str], name: str) -> str:
    value = str(env.get(name, "")).strip()
    if not value:
        raise ValueError(f"{name} is required on Railway.")
    return value


def _boolean(value: str | None, default: bool = False) -> bool:
    if value is None or str(value).strip() == "":
        return default
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError("Boolean Railway variables must be true or false.")


def _public_base_url(env: Mapping[str, str]) -> str:
    explicit = str(env.get("PUBLIC_BASE_URL", "")).strip().rstrip("/")
    if explicit:
        return explicit
    domain = str(env.get("RAILWAY_PUBLIC_DOMAIN", "")).strip().strip("/")
    return f"https://{domain}" if domain else "http://127.0.0.1:8787"


def ensure_config_from_env(path: Path, env: Mapping[str, str] | None = None) -> Config:
    env = os.environ if env is None else env
    token = _required(env, "TELEGRAM_BOT_TOKEN")
    owner_raw = _required(env, "TELEGRAM_OWNER_CHAT_ID")
    try:
        owner = int(owner_raw)
    except ValueError as exc:
        raise ValueError("TELEGRAM_OWNER_CHAT_ID must be a positive Telegram integer chat ID.") from exc
    if owner <= 0:
        raise ValueError("TELEGRAM_OWNER_CHAT_ID must be a positive Telegram integer chat ID.")

    existing: dict = {}
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = {}

    mcp_password = str(env.get("MCP_PASSWORD", "")).strip()
    password_hash = hash_password(mcp_password) if mcp_password else existing.get("password_hash")
    if not password_hash:
        password_hash = hash_password(secrets.token_urlsafe(24))

    port_raw = str(env.get("PORT", "8787")).strip()
    try:
        port = int(port_raw)
    except ValueError as exc:
        raise ValueError("PORT must be an integer.") from exc

    alpaca_key = str(env.get("ALPACA_API_KEY_ID", "")).strip()
    alpaca_secret = str(env.get("ALPACA_API_SECRET_KEY", "")).strip()
    if bool(alpaca_key) != bool(alpaca_secret):
        raise ValueError("Set both ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY, or neither.")
    if str(env.get("ALPACA_OPTIONS_FEED", "")).strip().lower() not in {"", "indicative", "opra"}:
        raise ValueError("ALPACA_OPTIONS_FEED must be indicative or opra.")

    raw = {
        "bot_token": token,
        "allowed_chat_ids": [owner],
        "password_hash": password_hash,
        "public_base_url": _public_base_url(env),
        "expected_bot_username": str(env.get("TELEGRAM_BOT_USERNAME", "Lil_fahad_bot")).strip() or "Lil_fahad_bot",
        # Beside the config file: /data/state in the container, a project folder on Windows.
        "data_dir": str(path.parent / "state"),
        "bind_host": "0.0.0.0",
        "port": port,
        "allow_send": False,
        "retention_days": 30,
        "max_messages": 10000,
        "prediction_enabled": False,
        "market_provider": "alpha_vantage",
        "market_api_key": "",
        "trading_enabled": False,
        "trading_mode": "paper",  # US paper and signals only. Live orders are disabled.
        "trading_chat_id": 0,
        "trading_account_id": "",
        # Market data for the paper options desk only; trading_enabled stays false.
        "alpaca_key_id": alpaca_key,
        "alpaca_secret_key": alpaca_secret,
        "max_order_usd": "500",
        "daily_buy_limit_usd": "1000",
        "max_open_orders": 5,
        "auto_enabled": False,
        "auto_symbols": [],
        "auto_horizon": 5,
        "auto_interval_seconds": 300,
        "auto_order_usd": "100",
        "auto_max_position_usd": "500",
        "auto_buy_probability": "0.60",
        "auto_sell_probability": "0.40",
        "auto_notify": True,
        "options_models_enabled": _boolean(env.get("OPTIONS_MODELS_ENABLED"), False),
        "options_model_device": str(env.get("OPTIONS_MODEL_DEVICE", "auto")).strip() or "auto",
        "options_model_cache_dir": str(path.parent / "models"),
        "owner_chat_id": owner,
        "ai_api_key": ai_api_key_from_env(env),
        "ai_base_url": str(env.get("AI_BASE_URL", "")).strip() or DEFAULT_AI_BASE_URL,
        "ai_model": str(env.get("AI_MODEL", "")).strip() or DEFAULT_AI_MODEL,
        "sahm_api_url": str(env.get("SAHM_API_URL", "")).strip(),
        "sahm_api_key": str(env.get("SAHM_API_KEY", "")).strip(),
        "pretrained_forecast_enabled": _boolean(env.get("PRETRAINED_FORECAST_ENABLED"), False),
        "pretrained_forecast_device": str(env.get("PRETRAINED_FORECAST_DEVICE", "cpu")).strip() or "cpu",
        "pretrained_forecast_model": str(env.get("PRETRAINED_FORECAST_MODEL", "chronos-bolt-tiny")).strip() or "chronos-bolt-tiny",
        "pretrained_forecast_cache_dir": str(env.get("PRETRAINED_FORECAST_CACHE_DIR", "")).strip() or str(path.parent / "models" / "pretrained"),
    }
    cfg = Config(**{**raw, "allowed_chat_ids": tuple(raw["allowed_chat_ids"]),
                    "auto_symbols": tuple(raw["auto_symbols"]),
                    "data_dir": Path(raw["data_dir"]),
                    "options_model_cache_dir": Path(raw["options_model_cache_dir"]),
                    "pretrained_forecast_cache_dir": Path(raw["pretrained_forecast_cache_dir"])})

    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(raw, file, indent=2, ensure_ascii=False)
            file.write("\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
        os.chmod(path, 0o600)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    return cfg


def main() -> None:
    config_path = Path(os.environ.get("BRIDGE_CONFIG", "/data/config.json"))
    try:
        ensure_config_from_env(config_path)
    except ValueError as exc:
        print(f"Railway configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    os.execv(sys.executable, [sys.executable, "-m", "telegram_bridge", "serve", "--config", str(config_path)])


if __name__ == "__main__":
    main()
