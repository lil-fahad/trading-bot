# Fahad Telegram Options AI v6

US-equity paper bot for one Telegram owner. Prices are USD. Sessions follow the NYSE calendar in America/New_York (09:30–16:00, or 13:00 on an early-close day). Example tickers are AAPL, MSFT, NVDA, SPY, and SPX. A forecast horizon counts NYSE sessions.

It can still answer slash commands, and the owner can also write ordinary Arabic or English. Free text goes to Google Gemini. The model can read quotes, forecasts, scans, the paper book, and P&L. It cannot place a real order or move money. Live brokerage orders are disabled. A paper contract is recorded only after the owner confirms it.

This repository does not contain a Telegram token, a Gemini key, a chat id, or a database. The application source is the checksummed `source.part.00`–`source.part.10` archive. The Dockerfile verifies those checksums and unpacks them.

## Chat

Messages that are not slash commands are answered only in `TELEGRAM_OWNER_CHAT_ID`. Other chats are ignored. `/optionsstatus`, `/optionson`, `/optionpnl`, and the rest of the existing commands stay on the command path.

Gemini is called with OpenAI-compatible Chat Completions (`POST /v1/chat/completions`) and tool calling. The default model is `gemini-flash-lite-latest`. Set `AI_MODEL=gemini-3.5-flash-lite` when you want that pinned release instead of the floating alias. If no key is set, or the model does not answer within 30 seconds, the bot says so in Arabic and points at the slash commands, which still work.

The key is `AI_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey). `GEMINI_API_KEY` is read only when `AI_API_KEY` is empty. The process never has a key built in. Replies use the figures tools return. A paper trade the model proposes stays pending until the owner sends `نعم` or `yes`, or taps the confirmation button.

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

The job writes `/opt/trading-bot/.env` with mode `600`, pulls the image, and runs Compose. It does not print secret values. Nothing in this repo deploys on its own.

On the VM, install Docker Engine and the Compose plugin, put the deploy user in the `docker` group, and leave inbound ports closed. The bot only needs outbound HTTPS to Telegram, `generativelanguage.googleapis.com`, and the Sahm host if you use it. Remove any Telegram webhook so long polling can run.

The Sahm client stays an optional read-only data plug-in. Import `telegram_bridge.sahm_client.SahmClient` as before. `QuoteClient` is an alias of that class. Sahm calls do not place orders and do not change the market.

The service `fahad-options-ai` on Railway currently builds `lil-fahad/Fahad`, branch `railway-options-ai-v6`, folder `telegram-options-ai-v6`. That tree is not this repo. Merging here does not change that Railway service. To run this version, use the image above on the Oracle VM (or point a different host at this Dockerfile). This change does not modify `lil-fahad/Fahad`.

## Checks

```bash
AI_TEST_SOURCE=/tmp/bot-src python3 -m pytest tests
```

After the source parts are rebuilt, `python3 -m pytest tests` unpacks them and runs the same tests.
