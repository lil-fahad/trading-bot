# Project state

Updated 2026-12-29. Integration branch: `integration/autonomous-paper-platform`. `main` is untouched.

## Audit

- `feat/freefall-windows-integration` was 126 commits ahead of `main` and none behind, confirmed. It is the baseline here. `fix/yahoo-corporate-action-date-mapping` holds the same commit.
- Despite its name, that branch contains **no Freefall code** and had no Windows scripts. Any Freefall work exists only in the local Windows workspaces, which were not available.
- Of the other branches, only `feat/hgraph-forecast-pipeline` and the `transformers` update added something; both are merged. The rest are already in `main` or superseded by it.
- `sahm-personal-api` was reached as `fahad-sahm-personal-api`. It reads quotes, history, and single contracts from a logged-in browser session. It has no route for expired option contracts.

## Defects fixed in the paper options bot

| Defect | Effect |
| --- | --- |
| `/start` and `/help` used an undefined name | The command queue stopped on that message |
| Same-day contracts were not settled at expiry, then priced at the next session | A worthless contract could book a large false profit |
| Time to expiry counted calendar hours | Same-day options were priced at under half their value |
| Fills at the midpoint, no fees | Results overstated on every trade |
| Daily loss counted closed trades only | Open losses did not stop new entries |
| `/optionsoff` stopped managing open positions | Positions were left without exits |
| One symbol's feed error skipped the other | Open positions could go unmanaged |
| SPY and SPX opened together | One bet at double size |
| Supervisor and worker needed Unix-only calls | The bot could not start on Windows |

## Evidence

- Options replay on observed quotes: [`evidence/options-replay-v3.md`](evidence/options-replay-v1.md)
- Yearly model training on bought options and credit spreads, not passed: [`evidence/options-training-v1.md`](evidence/options-training-v1.md)
- Bid-ask gap and liquidity, not passed: [`evidence/options-costs-v1.md`](evidence/options-costs-v1.md), [`evidence/options-liquid-v2.md`](evidence/options-liquid-v2.md)
- Rule validation on 20 stocks: [ADR-0002](adr/0002-risk-policy-and-strategy-validation.md)

## Not done

- Sahm data: stopped. Its service agreement bars robots and use in automated trading without written approval (read 2026-12-29). A request letter is with the owner.
- Alpaca quotes are coded and tested against sample responses only; no live keys have been used yet, and SPX coverage is unconfirmed.
- Freefall integration, GPU work, and foundation-model comparison on the options data: need the Windows computer.
- Intraday option history: no free source was found. The replay is end of day.
- `/scan`, `/market`, `/train`, `/logs` Telegram commands.
- News, earnings, macro, and dealer-gamma features. The archive has no volume or open interest.
- `main` has not been merged; that is the owner's decision.

## Rollback

Every step is a separate commit or merge on the integration branch. Deleting the branch restores the previous state.
