# Fahad Telegram Options AI v6

US-equity paper bot for one Telegram owner. Prices are USD. Sessions follow the NYSE calendar in America/New_York (09:30–16:00, or 13:00 on an early-close day). Example tickers are AAPL, MSFT, NVDA, SPY, and SPX. A trade horizon counts NYSE holding sessions after entry; with `next_close`, the model forecasts one extra session to account for the delayed entry.

It can still answer slash commands, and the owner can also write ordinary Arabic or English. Free text goes to Google Gemini. The model can read quotes, forecasts, scans, the paper book, and P&L. It cannot place a real order or move money. Live brokerage orders are disabled. A paper contract is recorded only after the owner confirms it.

This repository does not contain a Telegram token, a Gemini key, a chat id, or a database. The application source is the checksummed `source.part.00`–`source.part.14` archive. The Dockerfile verifies those checksums and unpacks them.

## Chat

Messages that are not slash commands are answered only in `TELEGRAM_OWNER_CHAT_ID`. Other chats are ignored. `/optionsstatus`, `/optionson`, `/optionpnl`, and the rest of the existing commands stay on the command path.

Gemini is called with OpenAI-compatible Chat Completions (`POST /v1/chat/completions`) and tool calling. The default model is `gemini-flash-lite-latest`. Set `AI_MODEL=gemini-3.5-flash-lite` when you want that pinned release instead of the floating alias. If no key is set, or the model does not answer within 30 seconds, the bot says so in Arabic and points at the slash commands, which still work.

The key is `AI_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey). `GEMINI_API_KEY` is read only when `AI_API_KEY` is empty. The provider may offer free-tier quota, but availability and limits depend on its current model and account terms; a key does not guarantee unlimited free use. Check the current quota and billing settings before enabling it. For the temporary GitHub Actions session, add the key as the `AI_API_KEY` repository secret (or `GEMINI_API_KEY` as its alias). Without a key, slash commands still work and AI chat stays disabled. The process never has a key built in. Replies use the figures tools return. A paper trade the model proposes stays pending until the owner sends `نعم` or `yes`, or taps the confirmation button.

## Environment

| Variable | Required | Default |
| --- | --- | --- |
| `TELEGRAM_BOT_TOKEN` | yes | |
| `TELEGRAM_OWNER_CHAT_ID` | yes | |
| `AI_API_KEY` | no | empty (chat disabled) |
| `GEMINI_API_KEY` | no | alias used only when `AI_API_KEY` is empty |
| `AI_BASE_URL` | no | `https://generativelanguage.googleapis.com/v1beta/openai/` |
| `AI_MODEL` | no | `gemini-flash-lite-latest` (pin with `gemini-3.5-flash-lite`) |
| `SAHM_API_URL` | no | empty; set together with `SAHM_API_KEY` |
| `SAHM_API_KEY` | no | empty; sent only as `X-API-Key` to read-only `/v1` routes |
| `TELEGRAM_BOT_USERNAME` | no | `Lil_fahad_bot` |
| `OPTIONS_MODELS_ENABLED` | no | `false` |
| `OPTIONS_MODEL_DEVICE` | no | `auto` |

See `.env.example`. Do not commit filled-in values.

## Hosting

The image is a long-polling worker. It does not listen on a port. Build it with the Dockerfile. `docker-compose.yml` keeps SQLite and the generated config on a volume at `/data` and restarts unless stopped.

The container starts through `runtime_guard.supervisor`, which validates the Telegram token, owner chat ID, and writable `/data` storage before launching the worker. If the worker exits unexpectedly, the supervisor retries up to three times with bounded exponential backoff (2, 4, then 8 seconds) and sends owner-only operational notifications. A clean exit is not restarted, and SIGTERM/SIGINT are forwarded to the worker. Notification failures never mask the worker's exit status. This is process-level resilience, not a guarantee against market-data, provider, or exchange outages; broker execution remains disabled.

The supervisor also runs read-only health probes every `AUTOPILOT_HEALTH_INTERVAL_SECONDS` (default 60): Telegram `getMe`/`getWebhookInfo` (including webhook-vs-long-polling conflicts), the configured OpenAI-compatible AI `/models` endpoint when an AI key is present, free disk space, and SQLite `PRAGMA quick_check` for database files under `/data`. It alerts only when the fault set changes and sends a recovery message when a fault clears. If `ALERTS_ENABLED=true`, it checks the configured watchlist CSV files for missing or stale modification times; the default maximum age is five days and can be adjusted with `AUTOPILOT_PRICE_MAX_AGE_SECONDS`. This CSV check does not certify a live market-data feed or validate intraday quote freshness. The supervisor also holds an advisory lock in `/data` to prevent duplicate long-polling workers that share the same volume. These checks are diagnostic; they do not repair a bad database, refresh price files, or place/cancel orders.

Forecast alerts can run as an optional Compose service profile:

```bash
ALERTS_ENABLED=true docker compose --profile alerts up -d
```

The alert service shares `/data` with the Telegram worker but remains separate and off by default. Put local close CSV files under `ALERTS_PRICE_CSV_DIR` (for example `/data/alert-prices`) and keep `ALERTS_ENABLED=false` until they are ready.

`.github/workflows/container.yml` builds on pull requests. On a push to `main`, and on a manual run, it pushes `ghcr.io/lil-fahad/trading-bot:<sha>` and `:latest` with `GITHUB_TOKEN` (`packages: write`).

The deploy job is off unless you run the workflow yourself with **deploy** set to true, and these Actions secrets exist:

- `DEPLOY_HOST` — Oracle Cloud Always Free VM address
- `DEPLOY_USER` — SSH user that can run Docker
- `DEPLOY_SSH_KEY` — private key for that user

It also needs:

- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_OWNER_CHAT_ID`

Optional Actions secrets, written only when set:

- `AI_API_KEY` or `GEMINI_API_KEY` — the file on the VM receives `AI_API_KEY`. If both secrets are set, `AI_API_KEY` wins. Add the key in GitHub as a secret; it is not stored in this repo.
- `AI_BASE_URL`
- `AI_MODEL`
- `SAHM_API_URL` and `SAHM_API_KEY`
- `TELEGRAM_BOT_USERNAME`
- `OPTIONS_MODELS_ENABLED`
- `OPTIONS_MODEL_DEVICE`
- `ALERTS_ENABLED`
- `ALERTS_WATCHLIST`
- `ALERTS_NYSE_HOURS_ONLY`
- `ALERTS_HORIZON`
- `ALERTS_INTERVAL_SECONDS`
- `ALERTS_BUY_RETURN_THRESHOLD`
- `ALERTS_SELL_RETURN_THRESHOLD`
- `ALERTS_MIN_CONFIDENCE`
- `ALERTS_COOLDOWN_SECONDS`
- `ALERTS_LOW_QUANTILE`
- `ALERTS_HIGH_QUANTILE`
- `ALERTS_PRICE_CSV_DIR`
- `ALERTS_CHRONOS_MODEL`
- `PRETRAINED_FORECAST_ENABLED`
- `PRETRAINED_FORECAST_DEVICE`
- `PRETRAINED_FORECAST_MODEL`
- `PRETRAINED_FORECAST_CACHE_DIR`

The job writes `/opt/trading-bot/.env` with mode `600`, pulls the image, and runs Compose. It does not print secret values. Nothing in this repo deploys on its own.

On the VM, install Docker Engine and the Compose plugin, put the deploy user in the `docker` group, and leave inbound ports closed. The bot only needs outbound HTTPS to Telegram, `generativelanguage.googleapis.com`, and the Sahm host if you use it. Remove any Telegram webhook so long polling can run.

### Temporary Telegram session through GitHub Actions

For occasional use without a VM, `.github/workflows/telegram-session.yml` can be started manually from the Actions tab. Add `TELEGRAM_BOT_TOKEN` and `TELEGRAM_OWNER_CHAT_ID` as repository Actions secrets, then run **Telegram temporary session**. It polls for at most five minutes and then stops; start another run when needed. This is not a continuously available bot: the runner and its SQLite state are temporary, so paper positions and chat history do not persist between sessions. For continuous use, deploy to an always-on host instead.

The Sahm client stays an optional read-only data plug-in. Import `telegram_bridge.sahm_client.SahmClient` as before. `QuoteClient` is an alias of that class. Sahm calls do not place orders and do not change the market.

The service `fahad-options-ai` on Railway currently builds `lil-fahad/Fahad`, branch `railway-options-ai-v6`, folder `telegram-options-ai-v6`. That tree is not this repo. Merging here does not change that Railway service. To run this version, use the image above on the Oracle VM (or point a different host at this Dockerfile). This change does not modify `lil-fahad/Fahad`.

## Forecast Signal Alerts

Module title: **Forecast Signal Alerts** (`forecast_alerts`, `MODULE_TITLE`).

The package watches US tickers such as AAPL, MSFT, and NVDA. Prices are in USD. It asks a `Forecaster` for a horizon price median and quantile band, and can send a buy or sell **candidate** to Telegram. `ALERTS_ENABLED` defaults to `false`. With the flag off, the process exits and sends nothing.

The loop sends only while the NYSE regular session is open, using the exchange schedule in `America/New_York`. `ALERTS_NYSE_HOURS_ONLY` defaults to `true`. Full-day exchange holidays, daylight-saving changes, and early closes are respected. The runtime image installs `requirements-sim.txt` so the official NYSE calendar is available; if the calendar cannot be loaded, the alert window check fails closed.

Messages are Arabic. Each one includes the symbol, horizon, expected move, price band, and these lines:

- ليست نصيحة مالية، ولم يُنفَّذ أي أمر.
- Not financial advice, no order placed.

Delivery uses `telegram_bridge.telegram.TelegramAPI.sendMessage` and the destination is only `TELEGRAM_OWNER_CHAT_ID`. The bot token is read from the environment to build that client. It is not written into source or logs.

### Signal rules

`forecast(prices, horizon)` returns a median price plus quantile prices. A **BUY** candidate requires the median forecast return to exceed `ALERTS_BUY_RETURN_THRESHOLD`, and either the lower quantile to be above the last price or forecast confidence to be at least `ALERTS_MIN_CONFIDENCE`. A **SELL** candidate is the mirror image: the median return is below the negative sell threshold, and either the upper quantile is below the last price or confidence is high. Missing confidence is not treated as high. The same symbol is not sent again until `ALERTS_COOLDOWN_SECONDS` has elapsed.

### Chronos adapter

`ChronosAdapter` is independent of any other branch. It calls a Chronos-Bolt module when one of these imports succeeds:

- `chronos_bolt`
- `telegram_bridge.chronos_bolt`
- `chronos_forecast`
- `chronos.ChronosBoltPipeline` (optional `ALERTS_CHRONOS_MODEL`, default `amazon/chronos-bolt-small`)

The imported forecast must expose `forecast(prices, horizon)` and return a median plus quantiles (a `Forecast`, a mapping, or `(median, quantiles)`). When none of those imports work, the adapter is disabled and the loop sends nothing.

Prices for the default loop come from local CSV files in `ALERTS_PRICE_CSV_DIR` (`SYMBOL.csv` with a `close` column). The alert package does not open a broker connection to fetch them.

### Environment

| Variable | Default | Role |
| --- | --- | --- |
| `ALERTS_ENABLED` | `false` | Turn the loop on |
| `ALERTS_WATCHLIST` | empty | Comma-separated US tickers, at most 20, for example `AAPL,MSFT,NVDA` |
| `ALERTS_NYSE_HOURS_ONLY` | `true` | Send only during the NYSE regular session |
| `ALERTS_HORIZON` | `5` | Forecast bars ahead |
| `ALERTS_INTERVAL_SECONDS` | `300` | Pause between passes |
| `ALERTS_BUY_RETURN_THRESHOLD` | `0.01` | Median return that a buy must exceed |
| `ALERTS_SELL_RETURN_THRESHOLD` | `0.01` | Median decline that a sell must exceed |
| `ALERTS_MIN_CONFIDENCE` | `0.70` | Confidence treated as high |
| `ALERTS_COOLDOWN_SECONDS` | `3600` | Per-symbol dedup window |
| `ALERTS_LOW_QUANTILE` | `0.10` | Lower band level |
| `ALERTS_HIGH_QUANTILE` | `0.90` | Upper band level |
| `ALERTS_PRICE_CSV_DIR` | unset | Local close CSV directory |
| `ALERTS_CHRONOS_MODEL` | `amazon/chronos-bolt-small` | Used only by the optional pipeline adapter |
| `TELEGRAM_OWNER_CHAT_ID` | unset | Required when alerts are enabled |
| `TELEGRAM_BOT_TOKEN` | unset | Required only when a message will be sent |

```bash
python -m forecast_alerts
```

The Railway service command is unchanged. This loop is a separate process and stays off until `ALERTS_ENABLED=true`.

## Simulated forecast portfolio (paper only, US equities)

`sim_portfolio` is a separate local ledger for the question: if these forecast signals had been followed, what would the virtual US equity account have done?

Cash is USD. Symbols are US tickers such as AAPL, MSFT, NVDA, AMZN, GOOGL, META, and SPY. A session is an NYSE trading day from `pandas_market_calendars`, in America/New_York. Weekends and NYSE holidays are rejected. Horizon counts those sessions. Sharpe uses a 252-session NYSE year and a risk-free rate of zero.

**No real money and no orders.** The module does not place orders, does not call any broker API (including Alpaca paper trading), and does not move money. It never fetches market data. The calendar package supplies the NYSE schedule only. Prices come only from a local CSV file or from bars the caller already has in memory. State is a SQLite file on disk. Nothing in this package is wired to the running Telegram bot, and the optional summary command is off unless a caller explicitly enables it for the owner chat.

It accepts signals from any source through `ForecastSignal` or a small `Forecaster` interface (`forecast(symbol, history) -> signal | None`). It does not import a forecast model. A later model can emit the same signal objects without this package depending on that model's branch.

What it simulates:

- One or more virtual portfolios, each with its own starting cash in USD.
- Fills at the next NYSE session close (default) or at the signal close, with configurable fees and slippage.
- Position sizing by a fraction of equity or a fixed virtual notional, capped by a gross-exposure limit.
- A daily mark-to-market on the supplied NYSE sessions.
- Total return, buy-and-hold benchmark, win rate, max drawdown, Sharpe, and signal hit rate per horizon.
- Replay over a historical price CSV, and live tracking that stores a forecast now and scores it after the caller supplies the later closes.

```bash
pip install -r requirements-sim.txt
python -m sim_portfolio replay \
  --ledger /tmp/sim-portfolio.sqlite \
  --portfolio demo \
  --prices examples/us_nyse/prices.csv \
  --signals examples/us_nyse/signals.csv
python -m unittest discover -s tests -v
```

The files in `examples/us_nyse/` are synthetic fixtures, not a market-data download. Price CSV columns: `date`, `close`, and optional `symbol`, `dividend`, and `split_ratio`. `close` must be split-adjusted but not dividend-adjusted; `dividend` is the cash distribution per split-adjusted share on the ex-date; `split_ratio` is recorded as corporate-action provenance and is not applied to quantities again. `date` is an NYSE session date. Signal CSV columns: `symbol`, `as_of`, `horizon`, `direction` (`long`, `short`, or `flat`), and optional `source`. The Arabic Telegram text is available from `read_only_summary_command` only when `enabled=True` and the sender is the owner; the default is off, and the handler ignores every other command.

### Risk limits

Risk limits are optional and off by default. Add them to `replay` or `init`:

```bash
python -m sim_portfolio replay \
  --ledger /tmp/sim-portfolio.sqlite --portfolio guarded \
  --prices examples/us_nyse/prices.csv --signals examples/us_nyse/signals.csv \
  --stop-loss 0.08 --trailing-stop 0.12 --max-positions 10 \
  --daily-loss-limit 0.03 --max-drawdown 0.20 --drawdown-cooldown 21
```

`--target-volatility 0.25` also shrinks positions in volatile names; it needs 21 earlier closes and rejects a trade without them. Stops are seen at a close and filled at the symbol's next close, so a gap can lose more than the limit. A drawdown breach closes everything and blocks entries for the cooldown, or permanently when no cooldown is given. The summary reports `exits_by_reason`.

## Strategy validation

`strategy_lab` runs trend, moving-average, and pullback rules through the same costed engine, then tests whether the result beats luck. It reads local CSV files with `date,close,symbol`, and every symbol must cover the same sessions.

```bash
python -m strategy_lab validate --prices data/AAPL.csv data/MSFT.csv --output artifacts/validation
python -m strategy_lab signals --prices data/AAPL.csv data/MSFT.csv \
  --strategy rule:trend:h21 --output signals.csv   # input for: python -m sim_portfolio record
```

The bundled rules were **rejected** on 20 US large caps from 1990 to 2022. See [ADR-0002](docs/adr/0002-risk-policy-and-strategy-validation.md). Use `--extra-trials` to count other configurations already tried on the same data. This is research tooling, not a recommendation to trade.

## Options desk (paper)

The bot trades SPY and SPX paper contracts by itself after `/optionson`. `options_desk` sizes each trade so the whole premium is at most 1% of equity, blocks entries after a 3% daily loss, three straight losses, or four trades, and closes everything at a 15% drawdown until the owner restarts it. With `ALPACA_API_KEY_ID` and `ALPACA_API_SECRET_KEY` it buys at the quoted ask and sells at the quoted bid from Alpaca, plus fees. The free `indicative` feed is approximate; set `ALPACA_OPTIONS_FEED=opra` with a paid plan for market quotes. Without keys premiums are modelled. A quoted position waits for a quote rather than falling back to a model. No order is ever sent. With a USD 100,000 paper account the 1% rule often leaves SPX too large to trade.

`bridge_overlay/` holds the maintained versions of modules that also exist in the source archive. Edit them there.

## Historical options replay

`market_replay` rebuilds past sessions from observed bid and ask quotes for about 1,500 symbols and tests rules and trained models on them. Latest result: **no ranking was profitable in 2026** ([evidence](docs/evidence/options-replay-v3.md)). It runs in the `historical-options-replay` workflow, or locally with `REPLAY.cmd` (about 15 GB of disk).

## Windows

Install Python 3.12, then run `SETUP-WINDOWS.cmd`, fill in `.env`, and run `TEST.cmd` and `START.cmd`. `STOP.cmd` stops the bot. `REPLAY.cmd`, `BACKTEST.cmd`, `TRAIN.cmd`, and `REPORT.cmd` run the research tools.

## Checks

```bash
AI_TEST_SOURCE=/tmp/bot-src python3 -m pytest tests
```

After the source parts are rebuilt, `python3 -m pytest tests` unpacks them and runs the same tests. The container workflow runs that pytest step on pull requests. It does not deploy unless you start the workflow by hand with deploy enabled.

## Read-only US stock forecast

`pretrained_forecast` scores US cash equities in USD on the NYSE calendar (weekends and full-day holidays such as New Year's Day, MLK Day, Good Friday, Memorial Day, Juneteenth, Independence Day, Labor Day, Thanksgiving, and Christmas). It does not vote in the options ensemble, does not stage a paper trade, and does not call a broker. `PRETRAINED_FORECAST_ENABLED` defaults to `false`. The owner command is `/pforecast` and the owner-chat tool is `pretrained_forecast`. Both return a signal only.

The default checkpoint is [`amazon/chronos-bolt-tiny`](https://huggingface.co/amazon/chronos-bolt-tiny), revision `a0e552de83495b5c28c14c71c374f3e33280b340`, Apache-2.0, 8,652,672 parameters, about 33 MB of fp32 weights. It is the CPU model that fits a host with about 1 GB of RAM when the larger options ensemble stays off. Chronos-2 (120M) and the options TimesFM voter are the existing ensemble and need more memory. Chronos-Bolt small is 48M and leaves less room once PyTorch is loaded. Salesforce Moirai 2.0 is CC-BY-NC-4.0. TimesFM 3.0 weights are non-commercial. IBM Granite TinyTimeMixer is smaller but does not emit the native quantile head this API returns.

Google TimesFM 2.5 ([`google/timesfm-2.5-200m-pytorch`](https://huggingface.co/google/timesfm-2.5-200m-pytorch), revision `1d952420fba87f3c6dee4f240de0f1a0fbc790e3`, Apache-2.0, about 231M parameters and 880 MB of fp32 weights) is an optional comparison adapter behind the same `forecast(prices, horizon)` interface. Do not load it on a 1 GB host. A Temporal Fusion Transformer is a future option only: it is trained per dataset and is not bundled.

```bash
pip install -r requirements-pretrained.txt
# optional comparison model, not for a 1 GB host:
# pip install -r requirements-timesfm.txt
# optional Yahoo downloader; Stooq needs no extra package:
# pip install yfinance

python -m pretrained_forecast fetch --symbol AAPL --source stooq --output data/AAPL.csv
python -m pretrained_forecast fetch --symbol MSFT --source yfinance --output data/MSFT.csv
python -m pretrained_forecast finetune --csv data/AAPL.csv --symbol AAPL --output models/aapl-residual --steps 20
python -m pretrained_forecast evaluate --csv data/AAPL.csv --symbol AAPL --horizons 1,5 --output report.md
```

`fetch` writes public daily bars (Stooq or yfinance). `finetune` fits a small residual head on indicator features using only sessions before a strict holdout. `--update-weights` runs a few CPU Adam steps on Chronos-Bolt tiny and is not part of CI. `evaluate` walks forward over naive, Chronos-Bolt, a fine-tuned Chronos artifact when one is present, and TimesFM, and skips anything that is not installed. It does not download weights unless you pass `--allow-download`.

Enable the live path only when you want owner-chat signals:

```bash
PRETRAINED_FORECAST_ENABLED=false
PRETRAINED_FORECAST_DEVICE=cpu
PRETRAINED_FORECAST_MODEL=chronos-bolt-tiny
PRETRAINED_FORECAST_CACHE_DIR=/data/models/pretrained
```

## Costed walk-forward paper backtest

The pretrained adapter implements the portfolio Forecaster interface. The portfolio calls it once per historical price prefix, so each prediction sees only data available through that session. The simulator then applies next-session fills, configured fees and slippage, and compares the resulting equity curve with buy-and-hold.

The benchmark uses the same initial per-symbol allocation and gross-exposure cap as the simulated strategy; unallocated cash remains in cash rather than silently comparing a 10%-sized strategy with a fully invested benchmark. This is a matched-initial-exposure buy-and-hold reference, not a risk-adjusted alpha claim. The model is opt-in and uses cached weights only by default. Install the model dependencies and cache the selected checkpoint before running:

```python
from decimal import Decimal
from pathlib import Path

from sim_portfolio import (
    PretrainedForecastForecaster,
    SimConfig,
    SimulatedPortfolio,
    load_prices_csv,
)

prices = load_prices_csv(Path("data/AAPL.csv"), symbol="AAPL")
forecaster = PretrainedForecastForecaster(
    model="chronos-bolt-tiny",
    horizon=5,
    threshold=Decimal("0.002"),
    min_confidence=Decimal("0.35"),
    enabled=True,          # explicit paper-forecast opt-in
    allow_download=False,  # use cached weights only
)

summary = SimulatedPortfolio.replay(
    Path("data/paper.sqlite3"),
    "chronos-aapl-5d",
    prices,
    forecaster,
    config=SimConfig(
        starting_cash=Decimal("10000"),
        fill_rule="next_close",
        fee_bps=Decimal("1"),
        slippage_bps=Decimal("5"),
        fraction=Decimal("0.10"),
    ),
    replace=True,
)

for key in ("total_return", "benchmark_return", "excess_return",
            "max_drawdown", "sharpe", "win_rate", "closed_trades"):
    print(f"{key}: {summary[key]}")
```

The first seven sessions are context-building only; the forecast model requires at least eight observed closes. This is an offline paper simulation: no broker connection, live order, or deployment is involved.

Not financial advice. Forecasts and signals do not place trades, move money, or submit orders. Paper contracts in this bot still require the existing owner confirmation.


## Isolated Quant stack

The optional `quant_stack` package is a separate application layer. It defines market-history/provenance contracts, forecasting and paper-simulation ports, strict feature flags, and secret-safe telemetry. It is not imported by the Telegram worker and does not create a broker connection.

All capabilities are disabled by default:

- `QUANT_STACK_ENABLED=false`
- `QUANT_API_ENABLED=false`
- `QUANT_PAPER_ENABLED=false`
- `QUANT_LIVE_EXECUTION_ENABLED=false` — live execution is unsupported and a true value is rejected.

The optional FastAPI adapter is created only by calling `quant_stack.api.create_app` after installing `requirements-quant-api.txt`. It uses FastAPI lifespan for resource registration/cleanup and runs synchronous Quant work through `asyncio.to_thread`; it is not part of the Telegram long-polling process.

The real-market paper-backtest workflow uses the separately pinned `requirements-market-data.txt` extra and Yahoo Finance `Close` values (`auto_adjust=False`). Yahoo's `Close` history is already split-adjusted but not dividend-adjusted: dividends are retrieved separately and credited to held positions, while split ratios are retained as provenance only and are not applied to share quantities a second time. The backtest does not use dividend-adjusted `Adj Close` for fills. Short entries are disabled until reliable borrow-fee data can be included. Stooq remains available for explicit downloads but is not accepted by this corporate-action-aware backtest because it does not provide a complete corporate-action feed. Yahoo Finance data is intended for personal/research use and remains subject to the provider's terms. Missing NYSE sessions, malformed prices, and incomplete samples fail closed. No real orders or deployment are performed by these workflows.



### Running the optional Quant API

The API is a separate process; it is not part of the Telegram worker. Install the optional extras and cache the model weights before enabling it:

```bash
python -m pip install -r requirements-sim.txt -r requirements-market-data.txt -r requirements-pretrained.txt -r requirements-quant-api.txt
python -m pretrained_forecast download --model chronos-bolt-tiny --cache-dir models/pretrained --device cpu
export QUANT_STACK_ENABLED=true
export QUANT_API_ENABLED=true
export PRETRAINED_FORECAST_ENABLED=true
# Only set this for paper replay; research mode does not need it.
export QUANT_PAPER_ENABLED=false
uvicorn quant_stack.asgi:app_factory --factory
```

Paper replay is enabled separately with `QUANT_PAPER_ENABLED=true`. The API never starts a nested event loop, never downloads model weights at startup, and never supports live execution. Keep all flags false in the deployed Telegram worker.


## Free pretrained model research

The optional offline walk-forward evaluator can compare three open pretrained time-series models against the naive last-close baseline:

- Amazon Chronos-Bolt Tiny — Apache-2.0, small model suitable for CPU experiments.
- Google TimesFM 2.5 (200M) — Apache-2.0, larger model; use a machine with sufficient memory.
- IBM Granite TTM R2 — Apache-2.0, sub-million-parameter TinyTimeMixer; an additional point-forecast challenger for daily equity closes.

Chronos and TimesFM use the existing quantile forecast adapters. Granite TTM is deliberately wired as an **evaluation-only point-forecast challenger**; it is not silently converted into a probabilistic confidence score or a BUY/SELL signal. All candidates are scored on the same walk-forward price prefixes and compared with the naive baseline. A model is skipped when its optional package or locally cached weights are unavailable.

Install the optional Granite research dependency separately (not in the production bot image):

```bash
python -m pip install -r requirements-granite-ttm.txt
```

Cache its weights explicitly in the configured model cache before running offline evaluation, or use the evaluator's explicit download option. The normal bot image does not install or load Granite, and this addition does not enable trading, send orders, or alter the existing paper-only confirmation flow. Review the model card and its Apache-2.0 license at https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2.


## Optional NVIDIA GPU portfolio optimization

The separate `nvidia_portfolio` research module adds long-only Mean-CVaR portfolio allocation using NVIDIA's maintained **Portfolio Optimization with cuOpt** blueprint. It is intentionally separate from the Telegram worker, forecast signal generation, and the local paper ledger.

**What it does**
- Converts caller-supplied `date,close,symbol` price rows into a wide price panel.
- Requires at least 60 NYSE sessions and complete date coverage for every selected ticker; it rejects missing rows rather than silently dropping data.
- Computes log returns, generates KDE scenarios on GPU with RAPIDS cuML, and solves the allocation with NVIDIA cuOpt.
- Enforces fully invested, long-only weights and validates the returned weights/cash before reporting.
- Compares the optimized portfolio with an equal-weight benchmark using the blueprint's historical backtester.
- Includes the input SHA-256, date range, universe, allocation, optimizer result, and backtest output for reproducibility.

**No network data fetch, no broker connection, and no orders.** The command reads only a local CSV in the existing `date,close,symbol` format. It does not modify or execute any Telegram alerts. It fails closed if the NVIDIA solver, cuML, or the NVIDIA blueprint is unavailable; it never substitutes a CPU solver.

### NVIDIA research environment

cuOpt requires a supported NVIDIA GPU, Linux or WSL2, a compatible driver, and a CUDA-matched environment. Follow the official NVIDIA blueprint setup and select the matching documented extra (`cuda12` or `cuda13`); do not install an unrelated PyPI package named `portfolio_optimization`.

- NVIDIA skill: https://github.com/NVIDIA/skills/tree/main/skills/portfolio-optimization
- Blueprint: https://github.com/NVIDIA-AI-Blueprints/portfolio-optimization
- cuOpt requirements: https://github.com/NVIDIA/cuopt

The production Docker image and normal bot dependencies do **not** install CUDA, cuML, cuOpt, or the portfolio blueprint. Keep this as a dedicated GPU research environment.

### Run an allocation from local data

```bash
python -m nvidia_portfolio \
  --prices /path/to/local-prices.csv \
  --tickers AAPL MSFT NVDA \
  --risk-aversion 1.0 \
  --confidence 0.95 \
  --max-weight 1.0
```

The CSV must contain `date`, `close`, and `symbol` columns and must use the project's validated NYSE session dates and split-adjusted, dividend-unadjusted closes. Supply enough complete rows for every ticker. No sample or synthetic prices are substituted when data is missing.

This feature is a portfolio-allocation research tool, not a price predictor. It does not claim alpha; assess the returned allocation with the supplied benchmark/backtest output and independent out-of-sample testing before relying on it.


## Yahoo Finance browser collector (free, local Chromium)

The optional `yahoo_browser` source opens the public Yahoo Finance history page in a local Chromium browser, then reads Yahoo's chart response in that same browser session. Numeric prices are parsed deterministically from the response; an AI model is not asked to infer numbers from screenshots.

Install the optional market-data dependencies and browser binary:

```bash
python -m pip install -r requirements-market-data.txt
python -m playwright install chromium
```

Run the existing costed walk-forward paper backtest with browser collection:

```bash
python scripts/run_real_market_backtest.py --symbols SPY AAPL MSFT NVDA --source yahoo_browser --years 5
```

The browser collector is an explicit provider selection: it never silently switches to another source. It validates ticker, USD currency, dates, positive finite closes, volume, dividends and split events. The existing backtest still rejects missing NYSE sessions before replay. Yahoo may throttle or block automated access; the collector reports a failure instead of fabricating or filling missing prices. Use only in compliance with Yahoo Finance's terms and applicable data rights. This is historical research/paper testing only; it does not connect to a broker or place orders.

## HGraph forecast candidate pipeline (optional)

The `hgraph_signals` package provides an optional HGraph 0.8 graph for turning forecast return and confidence streams into **BUY/SELL candidates**. It is a research/validation component, not a broker or order-execution path.

Install its isolated extra with:

```bash
pip install -r requirements-hgraph.txt
python -m pytest tests/test_hgraph_signals.py
```

The graph emits a candidate only when the absolute expected return meets `min_abs_return` and confidence meets `min_confidence`. Invalid/non-finite values, out-of-range confidence, and sub-threshold forecasts fail closed. Both forecast and confidence must tick in the same HGraph evaluation cycle; a missing tick never reuses the previous cycle's value. Short candidates can be disabled with `allow_short=False`. Thresholds are fixed at graph-wiring time. The optional dependency is installed in CI for behavioral tests but is deliberately excluded from the production Telegram Docker image; no existing bot process, Telegram command, paper ledger, or live execution setting is changed.

To apply the gate to the existing walk-forward paper forecaster, wrap it before passing it to the paper simulator:

```python
from hgraph_signals import HGraphGatedForecaster
from sim_portfolio import PretrainedForecastForecaster, SimulatedPortfolio

base = PretrainedForecastForecaster(
    model="chronos-bolt-tiny", horizon=5, enabled=True, allow_download=False
)
gated = HGraphGatedForecaster(
    base, min_abs_return=0.01, min_confidence=0.70, allow_short=False
)
# Pass the gated wrapper in place of base to SimulatedPortfolio.replay(...).
```

The wrapper is opt-in and paper-replay only. It returns no signal when confidence/return is missing, a gate fails, or the model direction disagrees with the gated direction. Short candidates are disabled by default. The wrapper currently evaluates one forecast tick per call; use it for controlled research runs and measure replay overhead before large universes.
