# Fahad Telegram Options AI v6 — Railway deployment

Deployment repository for the SPY/SPX options PAPER Telegram bot.

This repository contains no Telegram token, chat ID, broker credential, private config, SQLite database, or model weights. Railway secrets must be configured as service variables.

Required Railway variables:
- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_OWNER_CHAT_ID`

Attach a persistent volume at `/data`.

The first smoke test keeps `OPTIONS_MODELS_ENABLED=false`. After deployment, use Telegram commands `/optionsstatus`, `/optionson`, and `/optionpnl`.

This version is PAPER simulation only; it does not place real option orders.

## Forecast Signal Alerts

Module title: **Forecast Signal Alerts** (`forecast_alerts`, `MODULE_TITLE`).

The package watches US tickers such as AAPL, MSFT, and NVDA. Prices are in USD. It asks a `Forecaster` for a horizon price median and quantile band, and can send a buy or sell **candidate** to Telegram. `ALERTS_ENABLED` defaults to `false`. With the flag off, the process exits and sends nothing.

The loop sends only while the NYSE regular session is open: weekdays 09:30–16:00 in `America/New_York`. `ALERTS_NYSE_HOURS_ONLY` defaults to `true`. Weekends and the clock outside that window produce no message. The package does not load an exchange holiday calendar.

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
