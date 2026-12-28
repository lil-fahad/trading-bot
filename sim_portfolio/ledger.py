"""Local SQLite ledger for one or more virtual portfolios.

Prices and signals are inputs. Fills and marks are rebuilt from those inputs by
``advance``. The database file is the only store. This module does not open a
network connection.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

from .engine import (
    LotResult,
    MarkRow,
    SimConfig,
    SimResult,
    simulate,
)
from .errors import SimPortfolioError
from .market import CURRENCY, EXCHANGE, TIMEZONE
from .prices import PriceBar, load_prices_csv
from .risk import RiskPolicy
from .reports import arabic_summary, build_summary, export_csv
from .signals import ForecastSignal, signals_from_forecaster

_PORTFOLIO_ID = re.compile(r"[A-Za-z0-9_-]{1,32}")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS portfolios (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    currency TEXT NOT NULL,
    starting_cash TEXT NOT NULL,
    cash TEXT NOT NULL,
    config_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS prices (
    symbol TEXT NOT NULL,
    session_date TEXT NOT NULL,
    close TEXT NOT NULL,
    dividend TEXT NOT NULL DEFAULT '0',
    split_ratio TEXT NOT NULL DEFAULT '1',
    PRIMARY KEY (symbol, session_date)
);
CREATE TABLE IF NOT EXISTS signals (
    id TEXT PRIMARY KEY,
    portfolio_id TEXT NOT NULL REFERENCES portfolios(id),
    external_id TEXT,
    symbol TEXT NOT NULL,
    as_of TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    direction TEXT NOT NULL,
    confidence TEXT,
    target_return TEXT,
    source TEXT NOT NULL,
    status TEXT NOT NULL,
    hit INTEGER,
    actual_return TEXT,
    reject_reason TEXT,
    created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS signals_external
    ON signals(portfolio_id, external_id) WHERE external_id IS NOT NULL;
CREATE TABLE IF NOT EXISTS trades (
    signal_id TEXT PRIMARY KEY REFERENCES signals(id),
    portfolio_id TEXT NOT NULL REFERENCES portfolios(id),
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    qty TEXT NOT NULL,
    entry_date TEXT NOT NULL,
    entry_close TEXT NOT NULL,
    entry_fill TEXT NOT NULL,
    entry_fee TEXT NOT NULL,
    exit_date TEXT,
    exit_close TEXT,
    exit_fill TEXT,
    exit_fee TEXT,
    pnl TEXT,
    status TEXT NOT NULL,
    exit_reason TEXT
);
CREATE TABLE IF NOT EXISTS marks (
    portfolio_id TEXT NOT NULL REFERENCES portfolios(id),
    session_date TEXT NOT NULL,
    equity TEXT NOT NULL,
    cash TEXT NOT NULL,
    gross TEXT NOT NULL,
    benchmark_equity TEXT,
    PRIMARY KEY (portfolio_id, session_date)
);
"""


def config_to_dict(config: SimConfig) -> dict:
    return {
        "starting_cash": format(config.starting_cash, "f"),
        "fill_rule": config.fill_rule,
        "fee_bps": format(config.fee_bps, "f"),
        "slippage_bps": format(config.slippage_bps, "f"),
        "sizing": config.sizing,
        "fraction": format(config.fraction, "f"),
        "fixed_notional": None if config.fixed_notional is None else format(config.fixed_notional, "f"),
        "max_gross_fraction": format(config.max_gross_fraction, "f"),
        "trading_days": config.trading_days,
        "exchange": config.exchange,
        "timezone": config.timezone,
        "currency": config.currency,
        "allow_short": config.allow_short,
        "risk": None if config.risk is None else config.risk.to_dict(),
    }


def config_from_dict(payload: dict) -> SimConfig:
    fixed = payload.get("fixed_notional")
    return SimConfig(
        starting_cash=Decimal(payload["starting_cash"]),
        fill_rule=payload["fill_rule"],
        fee_bps=Decimal(payload["fee_bps"]),
        slippage_bps=Decimal(payload["slippage_bps"]),
        sizing=payload["sizing"],
        fraction=Decimal(payload["fraction"]),
        fixed_notional=None if fixed in (None, "") else Decimal(fixed),
        max_gross_fraction=Decimal(payload["max_gross_fraction"]),
        trading_days=int(payload["trading_days"]),
        exchange=str(payload.get("exchange", EXCHANGE)),
        timezone=str(payload.get("timezone", TIMEZONE)),
        currency=str(payload.get("currency", CURRENCY)),
        allow_short=payload.get("allow_short", False),
        risk=None if payload.get("risk") is None else RiskPolicy.from_dict(payload["risk"]),
    )


def _dec(value: str | None) -> Decimal | None:
    if value is None or value == "":
        return None
    return Decimal(value)


def _fmt(value: Decimal | None) -> str | None:
    if value is None:
        return None
    return format(value, "f")


class SimulatedPortfolio:
    """Virtual portfolios stored in one local SQLite file."""

    def __init__(self, ledger_path: Path):
        path = Path(ledger_path)
        if "://" in path.as_posix():
            raise SimPortfolioError("Ledger path must be a local filesystem path.")
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        connection = self._connect()
        try:
            connection.executescript(_SCHEMA)
            price_columns = {row["name"] for row in connection.execute("PRAGMA table_info(prices)")}
            if "dividend" not in price_columns:
                connection.execute("ALTER TABLE prices ADD COLUMN dividend TEXT NOT NULL DEFAULT '0'")
            if "split_ratio" not in price_columns:
                connection.execute("ALTER TABLE prices ADD COLUMN split_ratio TEXT NOT NULL DEFAULT '1'")
            trade_columns = {row["name"] for row in connection.execute("PRAGMA table_info(trades)")}
            if "exit_reason" not in trade_columns:
                connection.execute("ALTER TABLE trades ADD COLUMN exit_reason TEXT")
            connection.commit()
        finally:
            connection.close()
        os.chmod(self.path, 0o600)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def _read(self) -> sqlite3.Connection:
        uri = "file:" + self.path.resolve().as_posix() + "?mode=ro"
        connection = sqlite3.connect(uri, uri=True, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        return connection

    @contextmanager
    def _write(self):
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @contextmanager
    def _reading(self):
        connection = self._read()
        try:
            yield connection
        finally:
            connection.close()

    def create_portfolio(self, portfolio_id: str, config: SimConfig | None = None, name: str | None = None) -> None:
        portfolio_id = _portfolio_id(portfolio_id)
        config = config or SimConfig()
        if not isinstance(config, SimConfig):
            raise SimPortfolioError("config must be a SimConfig.")
        label = name or portfolio_id
        if not isinstance(label, str) or not label.strip() or len(label) > 80:
            raise SimPortfolioError("Portfolio name must be 1–80 characters.")
        now = datetime.now(timezone.utc).isoformat()
        with self._write() as connection:
            exists = connection.execute("SELECT 1 FROM portfolios WHERE id = ?", (portfolio_id,)).fetchone()
            if exists:
                raise SimPortfolioError(f"Portfolio {portfolio_id} already exists.")
            connection.execute(
                """INSERT INTO portfolios (id, name, currency, starting_cash, cash, config_json, created_at)
                   VALUES (?, ?, 'USD', ?, ?, ?, ?)""",
                (
                    portfolio_id,
                    label.strip(),
                    format(config.starting_cash, "f"),
                    format(config.starting_cash, "f"),
                    json.dumps(config_to_dict(config), sort_keys=True),
                    now,
                ),
            )

    def portfolio_ids(self) -> list[str]:
        with self._reading() as connection:
            rows = connection.execute("SELECT id FROM portfolios ORDER BY id").fetchall()
        return [row["id"] for row in rows]

    def ingest_prices(self, bars: list[PriceBar]) -> int:
        """Store caller-supplied closes. A different close for the same day is rejected."""

        inserted = 0
        with self._write() as connection:
            for bar in bars:
                if not isinstance(bar, PriceBar):
                    raise SimPortfolioError("Prices must be PriceBar values.")
                current = connection.execute(
                    "SELECT close, dividend, split_ratio FROM prices WHERE symbol = ? AND session_date = ?",
                    (bar.symbol, bar.date.isoformat()),
                ).fetchone()
                if current is None:
                    connection.execute(
                        """INSERT INTO prices (symbol, session_date, close, dividend, split_ratio)
                           VALUES (?, ?, ?, ?, ?)""",
                        (
                            bar.symbol, bar.date.isoformat(), format(bar.close, "f"),
                            format(bar.dividend, "f"), format(bar.split_ratio, "f"),
                        ),
                    )
                    inserted += 1
                elif (
                    Decimal(current["close"]) != bar.close
                    or Decimal(current["dividend"]) != bar.dividend
                    or Decimal(current["split_ratio"]) != bar.split_ratio
                ):
                    raise SimPortfolioError(
                        f"Price or corporate action for {bar.symbol} on {bar.date.isoformat()} "
                        "is already stored with different values."
                    )
        return inserted

    def record_signals(self, portfolio_id: str, signals: list[ForecastSignal]) -> int:
        """Append forecasts. Recording the same signal again does not create a second trade."""

        portfolio_id = _portfolio_id(portfolio_id)
        inserted = 0
        now = datetime.now(timezone.utc).isoformat()
        with self._write() as connection:
            self._require(connection, portfolio_id)
            seen: set[str] = set()
            for signal in signals:
                if not isinstance(signal, ForecastSignal):
                    raise SimPortfolioError("Signals must be ForecastSignal values.")
                stored_id = _stored_id(portfolio_id, signal)
                if stored_id in seen:
                    continue
                seen.add(stored_id)
                existing = connection.execute("SELECT id FROM signals WHERE id = ?", (stored_id,)).fetchone()
                if existing:
                    continue
                if signal.signal_id:
                    clash = connection.execute(
                        "SELECT id FROM signals WHERE portfolio_id = ? AND external_id = ?",
                        (portfolio_id, signal.signal_id),
                    ).fetchone()
                    if clash:
                        raise SimPortfolioError("signal_id already belongs to a different forecast.")
                connection.execute(
                    """INSERT INTO signals (
                        id, portfolio_id, external_id, symbol, as_of, horizon, direction,
                        confidence, target_return, source, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'recorded', ?)""",
                    (
                        stored_id,
                        portfolio_id,
                        signal.signal_id,
                        signal.symbol,
                        signal.as_of.isoformat(),
                        signal.horizon,
                        signal.direction,
                        _fmt(signal.confidence),
                        _fmt(signal.target_return),
                        signal.source,
                        now,
                    ),
                )
                inserted += 1
        return inserted

    def advance(self, portfolio_id: str) -> dict:
        """Fill and score every stored signal against stored prices, then save the result."""

        portfolio_id = _portfolio_id(portfolio_id)
        with self._write() as connection:
            portfolio = self._require(connection, portfolio_id)
            config = config_from_dict(json.loads(portfolio["config_json"]))
            signal_rows = connection.execute(
                "SELECT * FROM signals WHERE portfolio_id = ? ORDER BY as_of, id",
                (portfolio_id,),
            ).fetchall()
            symbols = sorted({row["symbol"] for row in signal_rows})
            bars: list[PriceBar] = []
            if symbols:
                placeholders = ",".join("?" for _ in symbols)
                price_rows = connection.execute(
                    f"SELECT symbol, session_date, close, dividend, split_ratio "
                    f"FROM prices WHERE symbol IN ({placeholders}) ORDER BY symbol, session_date",
                    symbols,
                ).fetchall()
                bars = [
                    PriceBar(
                        date=row["session_date"], close=row["close"], symbol=row["symbol"],
                        dividend=row["dividend"], split_ratio=row["split_ratio"],
                    )
                    for row in price_rows
                ]
            forecasts = [_signal_from_row(row) for row in signal_rows]
            result = simulate(config, bars, forecasts)
            self._replace_outputs(connection, portfolio_id, result)
        return self.summary(portfolio_id)

    def summary(self, portfolio_id: str) -> dict:
        portfolio_id = _portfolio_id(portfolio_id)
        with self._reading() as connection:
            portfolio = self._require(connection, portfolio_id)
            config = config_from_dict(json.loads(portfolio["config_json"]))
            mark_rows = connection.execute(
                """SELECT session_date, equity, cash, gross, benchmark_equity
                   FROM marks WHERE portfolio_id = ? ORDER BY session_date""",
                (portfolio_id,),
            ).fetchall()
            trades = connection.execute(
                "SELECT pnl, status, exit_reason FROM trades WHERE portfolio_id = ?",
                (portfolio_id,),
            ).fetchall()
            signals = connection.execute(
                "SELECT horizon, direction, hit, status FROM signals WHERE portfolio_id = ?",
                (portfolio_id,),
            ).fetchall()
        marks = [
            (
                date.fromisoformat(row["session_date"]),
                Decimal(row["equity"]),
                Decimal(row["cash"]),
                Decimal(row["gross"]),
                _dec(row["benchmark_equity"]),
            )
            for row in mark_rows
        ]
        closed = [Decimal(row["pnl"]) for row in trades if row["status"] == "closed" and row["pnl"] is not None]
        directional = [
            (int(row["horizon"]), None if row["hit"] is None else bool(row["hit"]))
            for row in signals
            if row["direction"] in {"long", "short"}
        ]
        return build_summary(
            portfolio_id=portfolio_id,
            name=portfolio["name"],
            config=config,
            cash=Decimal(portfolio["cash"]),
            marks=marks,
            closed_pnls=closed,
            open_trades=sum(1 for row in trades if row["status"] == "open"),
            rejected_trades=sum(1 for row in signals if row["status"] == "rejected"),
            pending_signals=sum(1 for row in signals if row["status"] == "recorded"),
            signal_hits=directional,
            exit_reasons=[row["exit_reason"] for row in trades if row["status"] == "closed" and row["exit_reason"]],
        )

    def arabic_text(self, portfolio_id: str) -> str:
        return arabic_summary(self.summary(portfolio_id))

    def export_csv(self, portfolio_id: str, directory: Path) -> tuple[Path, Path]:
        portfolio_id = _portfolio_id(portfolio_id)
        with self._reading() as connection:
            self._require(connection, portfolio_id)
            mark_rows = connection.execute(
                """SELECT session_date, equity, cash, gross, benchmark_equity
                   FROM marks WHERE portfolio_id = ? ORDER BY session_date""",
                (portfolio_id,),
            ).fetchall()
            trade_rows = connection.execute(
                "SELECT * FROM trades WHERE portfolio_id = ? ORDER BY entry_date, signal_id",
                (portfolio_id,),
            ).fetchall()
        marks = [
            (
                date.fromisoformat(row["session_date"]),
                Decimal(row["equity"]),
                Decimal(row["cash"]),
                Decimal(row["gross"]),
                _dec(row["benchmark_equity"]),
            )
            for row in mark_rows
        ]
        trades = [{key: "" if row[key] is None else str(row[key]) for key in row.keys()} for row in trade_rows]
        return export_csv(directory, marks, trades)

    @classmethod
    def replay(
        cls,
        ledger_path: Path,
        portfolio_id: str,
        prices: list[PriceBar] | Path,
        signals,
        config: SimConfig | None = None,
        name: str | None = None,
        replace: bool = False,
    ) -> dict:
        """Run a full backtest from in-memory bars or a local CSV path and stored signals."""

        book = cls(ledger_path)
        portfolio_id = _portfolio_id(portfolio_id)
        if replace and portfolio_id in book.portfolio_ids():
            book.delete_portfolio(portfolio_id)
        config = config or SimConfig()
        book.create_portfolio(portfolio_id, config, name)
        bars = load_prices_csv(prices) if isinstance(prices, Path) else list(prices)
        if hasattr(signals, "forecast"):
            parsed = signals_from_forecaster(signals, bars)
        elif isinstance(signals, Path):
            from .prices import load_signals_csv

            parsed = load_signals_csv(signals)
        else:
            parsed = list(signals)
        book.ingest_prices(bars)
        book.record_signals(portfolio_id, parsed)
        return book.advance(portfolio_id)

    def delete_portfolio(self, portfolio_id: str) -> None:
        portfolio_id = _portfolio_id(portfolio_id)
        with self._write() as connection:
            self._require(connection, portfolio_id)
            connection.execute("DELETE FROM marks WHERE portfolio_id = ?", (portfolio_id,))
            connection.execute("DELETE FROM trades WHERE portfolio_id = ?", (portfolio_id,))
            connection.execute("DELETE FROM signals WHERE portfolio_id = ?", (portfolio_id,))
            connection.execute("DELETE FROM portfolios WHERE id = ?", (portfolio_id,))

    def _require(self, connection: sqlite3.Connection, portfolio_id: str) -> sqlite3.Row:
        row = connection.execute("SELECT * FROM portfolios WHERE id = ?", (portfolio_id,)).fetchone()
        if row is None:
            raise SimPortfolioError(f"Portfolio {portfolio_id} was not found.")
        return row

    def _replace_outputs(self, connection: sqlite3.Connection, portfolio_id: str, result: SimResult) -> None:
        connection.execute("DELETE FROM trades WHERE portfolio_id = ?", (portfolio_id,))
        connection.execute("DELETE FROM marks WHERE portfolio_id = ?", (portfolio_id,))
        for lot in result.lots:
            _insert_lot(connection, portfolio_id, lot)
        for mark in result.marks:
            _insert_mark(connection, portfolio_id, mark)
        for score in result.scores:
            connection.execute(
                """UPDATE signals
                   SET status = ?, hit = ?, actual_return = ?, reject_reason = ?
                   WHERE id = ? AND portfolio_id = ?""",
                (
                    score.status,
                    None if score.hit is None else int(score.hit),
                    _fmt(score.actual_return),
                    score.reject_reason,
                    score.signal_id,
                    portfolio_id,
                ),
            )
        connection.execute(
            "UPDATE portfolios SET cash = ? WHERE id = ?",
            (format(result.cash, "f"), portfolio_id),
        )


def _portfolio_id(portfolio_id: str) -> str:
    if not isinstance(portfolio_id, str) or not _PORTFOLIO_ID.fullmatch(portfolio_id):
        raise SimPortfolioError("portfolio id must be 1–32 letters, digits, '_' or '-'.")
    return portfolio_id


def _stored_id(portfolio_id: str, signal: ForecastSignal) -> str:
    natural = "|".join(
        [
            portfolio_id,
            signal.symbol,
            signal.as_of.isoformat(),
            str(signal.horizon),
            signal.direction,
            signal.source,
            signal.signal_id or "",
        ]
    )
    return hashlib.sha256(natural.encode()).hexdigest()[:32]


def _signal_from_row(row: sqlite3.Row) -> ForecastSignal:
    return ForecastSignal(
        symbol=row["symbol"],
        as_of=row["as_of"],
        horizon=int(row["horizon"]),
        direction=row["direction"],
        source=row["source"],
        confidence=_dec(row["confidence"]),
        target_return=_dec(row["target_return"]),
        signal_id=row["id"],
    )


def _insert_lot(connection: sqlite3.Connection, portfolio_id: str, lot: LotResult) -> None:
    connection.execute(
        """INSERT INTO trades (
            signal_id, portfolio_id, symbol, side, qty, entry_date, entry_close, entry_fill, entry_fee,
            exit_date, exit_close, exit_fill, exit_fee, pnl, status, exit_reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            lot.signal_id,
            portfolio_id,
            lot.symbol,
            lot.side,
            format(lot.qty, "f"),
            lot.entry_date.isoformat(),
            format(lot.entry_close, "f"),
            format(lot.entry_fill, "f"),
            format(lot.entry_fee, "f"),
            None if lot.exit_date is None else lot.exit_date.isoformat(),
            _fmt(lot.exit_close),
            _fmt(lot.exit_fill),
            _fmt(lot.exit_fee),
            _fmt(lot.pnl),
            lot.status,
            lot.exit_reason,
        ),
    )


def _insert_mark(connection: sqlite3.Connection, portfolio_id: str, mark: MarkRow) -> None:
    connection.execute(
        """INSERT INTO marks (portfolio_id, session_date, equity, cash, gross, benchmark_equity)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (
            portfolio_id,
            mark.session_date.isoformat(),
            format(mark.equity, "f"),
            format(mark.cash, "f"),
            format(mark.gross, "f"),
            _fmt(mark.benchmark_equity),
        ),
    )
