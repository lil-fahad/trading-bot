# ADR-0001: Isolated Quant Stack Integration

- **Status:** Implemented on `integration/cohesive-trading-stack`; pending PR review before any merge to `main`
- **Date:** 2026-12-18
- **Decision owners:** Repository maintainers
- **Scope:** Research, historical evaluation, paper simulation, and optional read-only API exposure

## Context

The repository currently contains a Telegram long-polling worker, a standalone `sim_portfolio` paper ledger, a pretrained-forecast adapter, and a real-market walk-forward backtest workflow. The Telegram worker is not an ASGI service and must remain operationally independent from research workloads.

An earlier Stooq-backed run failed because the AAPL request returned HTTP 404; that failure was a provider-availability issue, not a model-quality result. The current explicit real-market workflow uses the Yahoo Finance adapter with a declared corporate-action policy, validates complete NYSE sessions, and produces costed walk-forward reports. Results must always be tied to the exact commit and artifact from the run that generated them; older branch results must not be presented as results for a newer integration head.

The integration must preserve the existing runtime and paper-only boundary. Optional quant dependencies must not become import-time requirements for the Telegram worker.

## Decision

Introduce an additive, isolated Quant application layer using Ports and Adapters. Keep the existing portfolio ledger and forecast package as the first adapters; do not replace the existing engine or rewrite the Telegram worker.

The Quant layer will be disabled by default and will not connect to a broker or submit orders. Research/backtest, paper simulation, and any future API surface are separate capabilities with independent configuration gates.

### Architecture

- **Domain:** immutable market-data, forecast, risk, and run-result contracts; validation and orchestration rules only.
- **Ports:** protocols for market-data history, forecasting, paper simulation, and telemetry. The existing simulator adapter owns its local SQLite ledger; a generic persistence port is deferred.
- **Adapters:** existing `pretrained_forecast` and `sim_portfolio` implementations first; additional providers or engines must implement a port without leaking vendor types into the domain.
- **Application service:** coordinates one run, validates inputs and outputs, records provenance, and returns a structured result.
- **API adapter:** optional FastAPI application in a separate process. It must not be mounted into or started by the Telegram long-polling worker.
- **Execution boundary:** no execution port or execution adapter is implemented in this phase. Live mode is not a valid request mode and must fail closed.

### Runtime and event-loop isolation

- The current Telegram worker remains the existing long-polling process.
- The optional API uses FastAPI lifespan for startup/shutdown and owns its resources.
- Async API handlers must not call `asyncio.run()` or create nested event loops.
- Blocking model inference, file I/O, and synchronous market-data clients must run outside the event loop (thread/process executor or an explicitly async adapter).
- Background tasks must be registered, supervised, cancelled, and awaited during lifespan shutdown. No untracked fire-and-forget tasks.
- API startup must not load model weights. Model loading is lazy and only occurs after explicit opt-in.

### Optional imports and dependency governance

- Core/domain imports use the Python standard library only.
- FastAPI/Uvicorn, Chronos/Transformers/Torch, TimesFM, yfinance, and any other provider/model package are optional extras and imported inside the adapter that needs them.
- Missing optional dependencies produce a typed, actionable disabled/dependency error; they must not break importing the Telegram worker or the base simulator.
- Do not add a large quant framework merely for convenience. Any proposed library must pass license, Python-version, dependency-size, maintenance, and compatibility review before adoption.
- Keep model versions and data-source configuration explicit and reproducible.

### Data quality and provenance

Every history supplied to a model or simulator must be checked for:
- supported US ticker and USD denomination;
- strictly increasing NYSE session dates, with duplicates rejected;
- finite, positive prices and valid numeric types;
- missing/empty responses, malformed payloads, stale latest session, and implausible gaps;
- explicit adjustment policy (adjusted versus unadjusted prices) and consistent policy across the full sample;
- minimum sample length and requested date-range coverage.

Persist or report provider, retrieval timestamp, requested/effective date range, symbol, currency, adjustment policy, row count, missing-session diagnostics, and a stable hash of the normalized input. A provider HTTP success is not sufficient evidence of data quality.

If a provider is unavailable, data is invalid, the model is unavailable, or provenance is incomplete, stop the run. Never silently substitute synthetic prices or another provider. A fallback is allowed only when explicitly configured and the final report identifies the source actually used.

### Safety gates

All flags default to false:
- `QUANT_STACK_ENABLED=false`
- `QUANT_API_ENABLED=false`
- `QUANT_PAPER_ENABLED=false`
- `QUANT_LIVE_EXECUTION_ENABLED=false` (reserved; unsupported and must be rejected)

Enabling research does not enable paper simulation; enabling paper simulation does not enable execution. Unknown or contradictory modes are rejected. Any live-execution request fails closed, regardless of environment configuration, until a separately reviewed ADR and explicit authorization exist.

### Observability

Emit structured, secret-safe events for run start/finish, provider latency and failures, data-validation outcomes, model load/inference duration, rejected forecasts, portfolio replay duration, and artifact paths. Include a run ID and correlation ID. Never log tokens, API keys, account identifiers, or raw provider credentials.

### Testing and zero-regression policy

- Preserve all existing tests and run the complete repository pytest suite.
- Add unit tests for domain contracts, data validation, missing optional dependencies, disabled-by-default flags, fail-closed behavior, and provenance.
- Add adapter contract tests with deterministic fixtures and mocked network/model boundaries.
- Add async lifecycle tests proving startup/shutdown cleanup and event-loop responsiveness.
- Add regression tests proving the Telegram worker imports and starts without FastAPI, Torch, Transformers, Chronos, TimesFM, or yfinance installed.
- CI must not download market data or model weights in ordinary unit-test jobs. Network/model integration runs are separate, explicit workflows.
- No zero-regression claim is made until the complete test suite and relevant CI jobs pass on the working branch.

## Rollout and rollback

1. Land this ADR first.
2. Add domain contracts and ports without changing existing runtime paths.
3. Add adapters behind disabled flags and test them with fixtures.
4. Add the optional API adapter as a separate entry point and verify lifecycle isolation.
5. Run explicit historical-data integration and inspect artifacts before discussing model performance.
6. Keep all flags off by default; do not deploy or merge automatically.

Rollback is a configuration-level disable first. If a regression remains, revert only the additive Quant commits on the feature branch. The Telegram worker, existing commands, current paper ledger, and deployment configuration remain unchanged.

## Consequences

This design adds some interfaces and explicit wiring, but keeps the worker lightweight and prevents optional research dependencies from contaminating the production import path. Data-source outages become visible run failures rather than misleading empty or synthetic backtests. A separate API process adds an independently testable lifecycle and deployment surface.

## Deferred decisions

- Selecting any additional quant/backtesting/risk library.
- Selecting a production-grade licensed market-data vendor.
- Implementing broker connectivity or live order execution.
- Enabling any Quant feature in the deployed Telegram worker.


### Historical execution-price and corporate-action policy

The explicit Yahoo Finance walk-forward backtest requests `Close` values with `auto_adjust=false` and retrieves corporate actions separately. Yahoo's `Close` history is already split-adjusted, while `Adj Close` additionally reflects dividends. Therefore, dividends are credited to long positions on ex-dates, but split ratios are stored only as provenance and must not adjust held quantities or entry basis again. The same split-adjusted price basis and dividend cash/reinvestment policy apply to the strategy and buy-and-hold benchmark. `Adj Close` is never used as an executable fill. Data providers that cannot supply a complete corporate-action feed are not eligible for this backtest. Short entries remain disabled until a reliable, date-aligned stock-borrow fee source and its accrual convention are implemented. These constraints are specific to the real-market backtest and do not silently change the defaults of the general-purpose simulator.
