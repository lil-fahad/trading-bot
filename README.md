# Fahad Telegram Options AI v6 — Railway deployment

Deployment repository for the SPY/SPX options PAPER Telegram bot.

This repository contains no Telegram token, chat ID, broker credential, private config, SQLite database, or model weights. Railway secrets must be configured as service variables.

Required Railway variables:
- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_OWNER_CHAT_ID`

Attach a persistent volume at `/data`.

The first smoke test keeps `OPTIONS_MODELS_ENABLED=false`. After deployment, use Telegram commands `/optionsstatus`, `/optionson`, and `/optionpnl`.

This version is PAPER simulation only; it does not place real option orders.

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

The files in `examples/us_nyse/` are synthetic fixtures, not a market-data download. Price CSV columns: `date`, `close`, and optional `symbol`. `date` is an NYSE session date. Signal CSV columns: `symbol`, `as_of`, `horizon`, `direction` (`long`, `short`, or `flat`), and optional `source`. The Arabic Telegram text is available from `read_only_summary_command` only when `enabled=True` and the sender is the owner; the default is off, and the handler ignores every other command.
