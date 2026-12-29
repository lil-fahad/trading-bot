"""Offline tests for the simulated forecast portfolio. Prices are synthetic."""

from __future__ import annotations

import ast
import csv
import math
import random
import sys
import unittest
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim_portfolio import (  # noqa: E402
    DISCLAIMER,
    DISCLAIMER_AR,
    MODULE_TITLE,
    ForecastSignal,
    PriceBar,
    SimConfig,
    SimPortfolioError,
    SimulatedPortfolio,
    read_only_summary_command,
    signal_from_mapping,
    signals_from_forecaster,
)
from sim_portfolio.engine import simulate  # noqa: E402
from sim_portfolio.market import (  # noqa: E402
    CURRENCY,
    DEFAULT_SYMBOLS,
    EXCHANGE,
    TIMEZONE,
    is_nyse_session,
    nyse_calendar,
    nyse_sessions,
)
from sim_portfolio.metrics import max_drawdown, sharpe_ratio, win_rate  # noqa: E402
from sim_portfolio.ledger import config_from_dict, config_to_dict  # noqa: E402
from sim_portfolio.__main__ import main  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def bars(symbol: str, closes: list[str], start: date = date(2024, 1, 2)) -> list[PriceBar]:
    end = start + timedelta(days=len(closes) * 3 + 14)
    sessions = nyse_sessions(start, end)
    if len(sessions) < len(closes):
        raise AssertionError(f"Needed {len(closes)} NYSE sessions from {start}, found {len(sessions)}.")
    return [PriceBar(day, Decimal(close), symbol) for day, close in zip(sessions, closes)]


def signal(symbol: str, as_of: date, horizon: int, direction: str, **kwargs) -> ForecastSignal:
    return ForecastSignal(symbol=symbol, as_of=as_of, horizon=horizon, direction=direction, source="test", **kwargs)


def zero_cost(**kwargs) -> SimConfig:
    values = dict(
        starting_cash=Decimal("10000.00"),
        fill_rule="signal_close",
        fee_bps=Decimal("0"),
        slippage_bps=Decimal("0"),
        sizing="fraction_of_equity",
        fraction=Decimal("1"),
        max_gross_fraction=Decimal("1"),
    )
    values.update(kwargs)
    return SimConfig(**values)


class MetricsTests(unittest.TestCase):
    def test_drawdown_win_rate_and_sharpe(self):
        self.assertEqual(max_drawdown([Decimal(x) for x in ("100", "120", "90", "150")]), Decimal("0.25"))
        self.assertEqual(win_rate([Decimal("10"), Decimal("-5"), Decimal("0")]), Decimal("1") / Decimal("3"))
        self.assertIsNone(win_rate([]))
        self.assertIsNone(sharpe_ratio([Decimal("100"), Decimal("110")]))
        ratio = sharpe_ratio([Decimal("100"), Decimal("110"), Decimal("110")])
        self.assertAlmostEqual(ratio, math.sqrt(126), places=9)


class SimulateTests(unittest.TestCase):
    def test_benchmark_matches_fractional_initial_exposure(self):
        series = bars("AAPL", ["100", "130"])
        config = zero_cost(fraction=Decimal("0.10"))
        result = simulate(
            config,
            series,
            [signal("AAPL", series[0].date, 1, "long", signal_id="matched-benchmark")],
        )
        self.assertEqual(result.marks[-1].benchmark_equity, Decimal("10300.00"))
        self.assertEqual(result.marks[-1].equity, Decimal("10300.00"))

    def test_short_positions_fail_closed_by_default(self):
        series = bars("AAPL", ["100", "90"])
        result = simulate(
            zero_cost(),
            series,
            [signal("AAPL", series[0].date, 1, "short", signal_id="short-default")],
        )
        self.assertEqual(result.lots, ())
        self.assertEqual(result.scores[0].status, "rejected")
        self.assertEqual(
            result.scores[0].reject_reason,
            "short positions are disabled by portfolio configuration",
        )
        self.assertEqual(result.cash, Decimal("10000.00"))

    def test_signal_close_matches_buy_and_hold_and_drawdown(self):
        series = bars("AAPL", ["100", "150", "120", "130"])
        result = simulate(
            zero_cost(),
            series,
            [signal("AAPL", series[0].date, 3, "long", signal_id="s1")],
        )
        self.assertEqual(result.cash, Decimal("13000.00"))
        self.assertEqual(result.lots[0].pnl, Decimal("3000.00"))
        self.assertEqual(result.lots[0].status, "closed")
        self.assertEqual([mark.equity for mark in result.marks], [
            Decimal("10000.00"), Decimal("15000.00"), Decimal("12000.00"), Decimal("13000.00"),
        ])
        self.assertEqual([mark.benchmark_equity for mark in result.marks], [mark.equity for mark in result.marks])
        self.assertEqual(max_drawdown([mark.equity for mark in result.marks]), Decimal("0.2"))
        self.assertTrue(result.scores[0].hit)
        self.assertEqual(result.cash, Decimal("10000.00") + result.lots[0].pnl)

    def test_next_close_hit_rate_matches_executable_trade_window(self):
        series = bars("AAPL", ["100", "100", "110"])
        result = simulate(
            zero_cost(fill_rule="next_close"),
            series,
            [signal("AAPL", series[0].date, 1, "long", signal_id="s1")],
        )
        lot = result.lots[0]
        self.assertEqual(lot.entry_date, series[1].date)
        self.assertEqual(lot.exit_date, series[2].date)
        self.assertGreater(lot.entry_date, series[0].date)
        self.assertEqual(lot.pnl, Decimal("1000.00"))
        self.assertTrue(result.scores[0].hit)
        self.assertEqual(result.scores[0].actual_return, Decimal("0.1"))
        self.assertEqual(result.scores[0].status, "closed")

    def test_fees_and_slippage_are_adverse(self):
        fee_series = bars("AAPL", ["100", "100"])
        fee = simulate(
            zero_cost(
                starting_cash=Decimal("10100.00"),
                sizing="fixed_notional",
                fixed_notional=Decimal("10000.00"),
                fraction=Decimal("1"),
                fee_bps=Decimal("100"),
            ),
            fee_series,
            [signal("AAPL", fee_series[0].date, 1, "long", signal_id="fee")],
        )
        self.assertEqual(fee.lots[0].qty, Decimal("100.0000"))
        self.assertEqual(fee.lots[0].entry_fee, Decimal("100.00"))
        self.assertEqual(fee.lots[0].exit_fee, Decimal("100.00"))
        self.assertEqual(fee.lots[0].pnl, Decimal("-200.00"))
        self.assertEqual(fee.cash, Decimal("9900.00"))

        slip_series = bars("AAPL", ["100", "110"])
        slip = simulate(
            zero_cost(
                sizing="fixed_notional",
                fixed_notional=Decimal("5000.00"),
                fraction=Decimal("1"),
                slippage_bps=Decimal("100"),
            ),
            slip_series,
            [signal("AAPL", slip_series[0].date, 1, "long", signal_id="slip")],
        )
        self.assertEqual(slip.lots[0].entry_fill, Decimal("101"))
        self.assertEqual(slip.lots[0].exit_fill, Decimal("108.9"))
        self.assertEqual(slip.lots[0].pnl, Decimal("395.00"))
        self.assertEqual(slip.cash, Decimal("10395.00"))
        self.assertGreater(slip.cash, Decimal("0"))

    def test_short_profit_and_capacity_rejection(self):
        series = bars("AAPL", ["100", "90"])
        short = simulate(
            zero_cost(fraction=Decimal("0.5"), allow_short=True),
            series,
            [signal("AAPL", series[0].date, 1, "short", signal_id="short")],
        )
        self.assertEqual(short.lots[0].qty, Decimal("50.0000"))
        self.assertEqual(short.lots[0].pnl, Decimal("500.00"))
        self.assertEqual(short.cash, Decimal("10500.00"))
        self.assertTrue(short.scores[0].hit)

        flat = bars("AAPL", ["100", "100", "100", "100"])
        crowded = simulate(
            zero_cost(),
            flat,
            [
                signal("AAPL", flat[0].date, 3, "long", signal_id="a"),
                signal("AAPL", flat[1].date, 1, "long", signal_id="b"),
            ],
        )
        statuses = {score.signal_id: score.status for score in crowded.scores}
        self.assertEqual(statuses["a"], "closed")
        self.assertEqual(statuses["b"], "rejected")
        self.assertEqual(len(crowded.lots), 1)

    def test_flat_signal_does_not_trade_and_benchmark_still_moves(self):
        series = bars("AAPL", ["100", "150", "120", "130"])
        result = simulate(zero_cost(), series, [signal("AAPL", series[0].date, 1, "flat", signal_id="flat")])
        self.assertEqual(result.lots, ())
        self.assertEqual(result.scores[0].status, "flat")
        self.assertIsNone(result.scores[0].hit)
        self.assertEqual(result.marks[-1].equity, Decimal("10000.00"))
        self.assertEqual(result.marks[-1].benchmark_equity, Decimal("13000.00"))

    def test_equal_weight_benchmark(self):
        aapl = bars("AAPL", ["100", "110"])
        msft = bars("MSFT", ["100", "90"])
        result = simulate(
            zero_cost(),
            aapl + msft,
            [
                signal("AAPL", aapl[0].date, 1, "flat", signal_id="a"),
                signal("MSFT", msft[0].date, 1, "flat", signal_id="b"),
            ],
        )
        self.assertEqual(result.marks[-1].benchmark_equity, Decimal("10000.00"))
        self.assertEqual(result.marks[-1].equity, Decimal("10000.00"))

    def test_forecaster_sees_only_the_past(self):
        series = bars("AAPL", ["100", "101", "102", "103"])
        seen: list[int] = []

        class Momentum:
            def forecast(self, symbol, history):
                seen.append(len(history))
                self.assert_history_ends_at_last_bar(history)
                if len(history) < 2:
                    return None
                direction = "long" if history[-1].close > history[-2].close else "short"
                return ForecastSignal(symbol=symbol, as_of=history[-1].date, horizon=1, direction=direction, source="momentum")

            @staticmethod
            def assert_history_ends_at_last_bar(history):
                self.assertEqual(history[-1].date, series[len(history) - 1].date)

        signals_from_forecaster(Momentum(), series)
        self.assertEqual(seen, [1, 2, 3, 4])

        class Cheat:
            def forecast(self, symbol, history):
                return ForecastSignal(symbol=symbol, as_of=series[-1].date, horizon=1, direction="long", source="cheat")

        with self.assertRaises(SimPortfolioError):
            signals_from_forecaster(Cheat(), series)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        import tempfile

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ledger = Path(self.tmp.name) / "book.sqlite"

    def test_replay_summary_arabic_and_csv(self):
        series = bars("AAPL", ["100", "150", "120", "130"])
        summary = SimulatedPortfolio.replay(
            self.ledger,
            "demo",
            series,
            [signal("AAPL", series[0].date, 3, "long", signal_id="s1")],
            zero_cost(),
        )
        self.assertEqual(summary["title"], MODULE_TITLE)
        self.assertEqual(summary["disclaimer"], DISCLAIMER)
        self.assertEqual(summary["exchange"], "NYSE")
        self.assertEqual(summary["timezone"], "America/New_York")
        self.assertEqual(summary["currency"], "USD")
        self.assertEqual(summary["starting_cash"], "10000.00")
        self.assertEqual(summary["equity"], "13000.00")
        self.assertEqual(Decimal(summary["total_return"]), Decimal("0.3"))
        self.assertEqual(Decimal(summary["benchmark_return"]), Decimal("0.3"))
        self.assertEqual(Decimal(summary["excess_return"]), Decimal("0"))
        self.assertEqual(Decimal(summary["win_rate"]), Decimal("1"))
        self.assertEqual(Decimal(summary["max_drawdown"]), Decimal("0.2"))
        self.assertIsNotNone(summary["sharpe"])
        self.assertEqual(summary["signal_hit_rate_by_horizon"]["3"]["hits"], 1)
        self.assertEqual(summary["closed_trades"], 1)

        book = SimulatedPortfolio(self.ledger)
        before = self.ledger.read_bytes()
        text = book.arabic_text("demo")
        again = book.summary("demo")
        self.assertEqual(before, self.ledger.read_bytes())
        self.assertEqual(again["equity"], "13000.00")
        self.assertIn(DISCLAIMER_AR, text)
        self.assertIn("NYSE", text)
        self.assertIn("America/New_York", text)
        self.assertIn("USD", text)
        self.assertIn("لا أموال حقيقية", text)
        self.assertIn("لم يُرسل أي أمر", text)
        self.assertIn("+30.00%", text)
        self.assertIn("20.00%", text)

        equity_path, trades_path = book.export_csv("demo", Path(self.tmp.name) / "out")
        self.assertEqual(before, self.ledger.read_bytes())
        with equity_path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(rows[-1]["equity"], "13000.00")
        self.assertEqual(rows[-1]["benchmark_equity"], "13000.00")
        with trades_path.open(encoding="utf-8") as handle:
            trades = list(csv.DictReader(handle))
        self.assertEqual(trades[0]["pnl"], "3000.00")
        self.assertEqual(trades[0]["status"], "closed")

    def test_legacy_config_defaults_short_selling_to_disabled(self):
        payload = config_to_dict(zero_cost())
        payload.pop("allow_short")
        restored = config_from_dict(payload)
        self.assertFalse(restored.allow_short)

    def test_live_tracking_scores_only_after_prices_arrive(self):
        series = bars("AAPL", ["100", "100", "120"])
        config = zero_cost(fill_rule="next_close")
        book = SimulatedPortfolio(self.ledger)
        book.create_portfolio("live", config)
        forecast = signal("AAPL", series[0].date, 1, "long", signal_id="live-1")
        self.assertEqual(book.record_signals("live", [forecast]), 1)
        early = book.advance("live")
        self.assertEqual(early["pending_signals"], 1)
        self.assertEqual(early["open_trades"], 0)
        self.assertEqual(early["equity"], "10000.00")
        self.assertIsNone(early["signal_hit_rate_by_horizon"]["1"]["hit_rate"])

        book.ingest_prices(series[:2])
        opened = book.advance("live")
        self.assertEqual(opened["open_trades"], 1)
        self.assertEqual(opened["pending_signals"], 0)
        self.assertIsNone(opened["signal_hit_rate_by_horizon"]["1"]["hit_rate"])
        self.assertEqual(opened["closed_trades"], 0)

        book.ingest_prices(series[2:])
        closed = book.advance("live")
        self.assertEqual(closed["closed_trades"], 1)
        self.assertEqual(closed["open_trades"], 0)
        self.assertEqual(closed["pending_signals"], 0)
        self.assertEqual(closed["signal_hit_rate_by_horizon"]["1"]["hit_rate"], "1.00000000")
        self.assertEqual(Decimal(closed["equity"]), Decimal("12000.00"))
        self.assertEqual(book.record_signals("live", [forecast]), 0)
        repeated = book.advance("live")
        self.assertEqual(repeated, closed)

    def test_portfolios_are_isolated_and_prices_are_immutable(self):
        series = bars("AAPL", ["100", "150", "120", "130"])
        book = SimulatedPortfolio(self.ledger)
        book.ingest_prices(series)
        with self.assertRaises(SimPortfolioError):
            book.ingest_prices([PriceBar(series[0].date, Decimal("101"), "AAPL")])
        self.assertEqual(book.ingest_prices(series), 0)
        book.create_portfolio("long", zero_cost())
        book.create_portfolio("flat", zero_cost())
        book.record_signals("long", [signal("AAPL", series[0].date, 3, "long", signal_id="L")])
        book.record_signals("flat", [signal("AAPL", series[0].date, 3, "flat", signal_id="F")])
        long_summary = book.advance("long")
        flat_summary = book.advance("flat")
        self.assertEqual(long_summary["equity"], "13000.00")
        self.assertEqual(flat_summary["equity"], "10000.00")
        self.assertEqual(flat_summary["closed_trades"], 0)
        self.assertNotEqual(long_summary["total_return"], flat_summary["total_return"])

    def test_csv_replay_and_loose_signal_mapping(self):
        mapped = signal_from_mapping({
            "symbol": "msft",
            "as_of": "2024-01-02",
            "horizon_sessions": "5",
            "signal": "up",
            "confidence": "0.7",
            "source": "any-model",
        })
        self.assertEqual(mapped.symbol, "MSFT")
        self.assertEqual(mapped.direction, "long")
        self.assertEqual(mapped.horizon, 5)
        price_path = Path(self.tmp.name) / "prices.csv"
        signal_path = Path(self.tmp.name) / "signals.csv"
        with price_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["date", "close", "symbol", "raw_close"])
            writer.writerow(["2024-01-02", "50", "MSFT", "50"])
            writer.writerow(["2024-01-03", "55", "MSFT", "55"])
        with signal_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["symbol", "as_of", "horizon", "direction", "source"])
            writer.writeheader()
            writer.writerow({
                "symbol": "MSFT", "as_of": "2024-01-02", "horizon": "1",
                "direction": "long", "source": "csv",
            })
        summary = SimulatedPortfolio.replay(
            self.ledger,
            "csvbook",
            price_path,
            signal_path,
            zero_cost(fill_rule="signal_close"),
        )
        self.assertEqual(summary["equity"], "11000.00")
        self.assertEqual(summary["signal_hit_rate_by_horizon"]["1"]["hits"], 1)
        from io import StringIO
        from contextlib import redirect_stdout

        buffer = StringIO()
        with redirect_stdout(buffer):
            code = main(["report", "--ledger", str(self.ledger), "--portfolio", "csvbook"])
        self.assertEqual(code, 0)
        self.assertIn("11000.00", buffer.getvalue())
        self.assertIn(DISCLAIMER, buffer.getvalue())

    def test_us_equity_fixture_replay(self):
        import json
        from io import StringIO
        from contextlib import redirect_stdout

        prices = ROOT / "examples" / "us_nyse" / "prices.csv"
        signals = ROOT / "examples" / "us_nyse" / "signals.csv"
        from sim_portfolio.prices import load_prices_csv

        loaded = load_prices_csv(prices)
        symbols = {bar.symbol for bar in loaded}
        self.assertEqual(symbols, {"AAPL", "MSFT", "NVDA"})
        self.assertTrue(symbols <= set(DEFAULT_SYMBOLS))
        dates = {bar.date for bar in loaded}
        self.assertIn(date(2024, 1, 5), dates)
        self.assertNotIn(date(2024, 1, 6), dates)
        self.assertNotIn(date(2024, 1, 7), dates)
        self.assertNotIn(date(2024, 1, 15), dates)
        for day in dates:
            self.assertTrue(is_nyse_session(day))

        summary = SimulatedPortfolio.replay(self.ledger, "us-demo", prices, signals, SimConfig())
        self.assertEqual(summary["exchange"], EXCHANGE)
        self.assertEqual(summary["timezone"], TIMEZONE)
        self.assertEqual(summary["currency"], CURRENCY)
        self.assertEqual(summary["closed_trades"], 2)
        self.assertGreater(Decimal(summary["equity"]), Decimal("0"))
        _, trades_path = SimulatedPortfolio(self.ledger).export_csv("us-demo", Path(self.tmp.name) / "us-out")
        with trades_path.open(encoding="utf-8") as handle:
            trades = list(csv.DictReader(handle))
        self.assertEqual({row["symbol"] for row in trades}, {"AAPL", "NVDA"})
        self.assertTrue(all(row["status"] == "closed" for row in trades))

        cli_ledger = Path(self.tmp.name) / "cli.sqlite"
        buffer = StringIO()
        with redirect_stdout(buffer):
            code = main([
                "replay",
                "--ledger", str(cli_ledger),
                "--portfolio", "demo",
                "--prices", str(prices),
                "--signals", str(signals),
            ])
        self.assertEqual(code, 0)
        payload = json.loads(buffer.getvalue())
        self.assertEqual(payload["exchange"], "NYSE")
        self.assertEqual(payload["timezone"], "America/New_York")
        self.assertEqual(payload["currency"], "USD")
        self.assertEqual(payload["equity"], summary["equity"])
        self.assertEqual(payload["closed_trades"], 2)

    def test_synthetic_replay_stays_offline_and_non_negative_for_longs(self):
        rng = random.Random(7)
        price = Decimal("100")
        sessions = nyse_sessions(date(2024, 1, 2), date(2024, 3, 29))
        self.assertGreaterEqual(len(sessions), 40)
        series = []
        for day in sessions[:40]:
            self.assertTrue(is_nyse_session(day))
            shock = Decimal(str(round(rng.uniform(-0.02, 0.03), 4)))
            price = (price * (Decimal("1") + shock)).quantize(Decimal("0.01"))
            series.append(PriceBar(day, price, "NVDA"))

        class Momentum:
            def forecast(self, symbol, history):
                if len(history) < 2:
                    return None
                direction = "long" if history[-1].close >= history[-2].close else "short"
                return ForecastSignal(
                    symbol=symbol, as_of=history[-1].date, horizon=1, direction=direction, source="synthetic",
                )

        summary = SimulatedPortfolio.replay(
            self.ledger,
            "synthetic",
            series,
            Momentum(),
            zero_cost(fill_rule="next_close", fraction=Decimal("0.25")),
        )
        self.assertEqual(summary["disclaimer"], DISCLAIMER)
        self.assertGreater(Decimal(summary["equity"]), Decimal("0"))
        self.assertGreater(summary["closed_trades"], 0)
        for row in summary["signal_hit_rate_by_horizon"].values():
            if row["hit_rate"] is not None:
                rate = Decimal(row["hit_rate"])
                self.assertGreaterEqual(rate, Decimal("0"))
                self.assertLessEqual(rate, Decimal("1"))
        out = Path(self.tmp.name) / "synthetic-out"
        _, trades_path = SimulatedPortfolio(self.ledger).export_csv("synthetic", out)
        with trades_path.open(encoding="utf-8") as handle:
            trades = list(csv.DictReader(handle))
        self.assertTrue(trades)
        for trade in trades:
            if trade["side"] == "long":
                self.assertGreater(Decimal(trade["entry_fill"]), Decimal("0"))
        with (out / "equity.csv").open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                self.assertGreaterEqual(Decimal(row["cash"]), Decimal("0"))


class TelegramAndSafetyTests(unittest.TestCase):
    def setUp(self):
        import tempfile

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ledger = Path(self.tmp.name) / "book.sqlite"
        series = bars("AAPL", ["100", "110"])
        SimulatedPortfolio.replay(
            self.ledger,
            "demo",
            series,
            [signal("AAPL", series[0].date, 1, "long", signal_id="s1")],
            zero_cost(),
        )
        self.book = SimulatedPortfolio(self.ledger)

    def test_command_is_off_by_default_and_owner_only(self):
        self.assertIsNone(read_only_summary_command("/simsummary", 7, self.book, owner_chat_id=7))
        text = read_only_summary_command("/simsummary", 7, self.book, enabled=True, owner_chat_id=7)
        self.assertIn(DISCLAIMER_AR, text)
        self.assertIn("11000.00", text)
        self.assertIsNone(read_only_summary_command("/simsummary", 8, self.book, enabled=True, owner_chat_id=7))
        self.assertIsNone(read_only_summary_command("/buy AAPL 1 100", 7, self.book, enabled=True, owner_chat_id=7))
        self.assertIsNone(read_only_summary_command(
            "/simsummary@OtherBot", 7, self.book, enabled=True, owner_chat_id=7, bot_username="OwnerBot",
        ))
        addressed = read_only_summary_command(
            "/simsummary@OwnerBot", 7, self.book, enabled=True, owner_chat_id=7, bot_username="OwnerBot",
        )
        self.assertIn(DISCLAIMER_AR, addressed)
        missing = read_only_summary_command("/simsummary missing", 7, self.book, enabled=True, owner_chat_id=7)
        self.assertIn(DISCLAIMER_AR, missing)
        self.assertNotIn("11000.00", missing)
        self.book.create_portfolio("other", zero_cost())
        prompt = read_only_summary_command("/simsummary", 7, self.book, enabled=True, owner_chat_id=7)
        self.assertIn("simsummary demo", prompt)
        self.assertNotIn("11000.00", prompt)
        named = read_only_summary_command("/simsummary demo", 7, self.book, enabled=True, owner_chat_id=7)
        self.assertIn("11000.00", named)

    def test_package_has_no_broker_or_network_client(self):
        forbidden_modules = {"httpx", "requests", "urllib", "aiohttp", "socket", "alpaca", "telegram_bridge"}
        forbidden_text = ("api.alpaca.markets", "paper-api.alpaca", "/v2/orders", "broker.order")
        for path in (ROOT / "sim_portfolio").glob("*.py"):
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
            imported = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module.split(".")[0])
            self.assertFalse(imported & forbidden_modules, path.name)
            for snippet in forbidden_text:
                self.assertNotIn(snippet, source, path.name)

    def test_cli_telegram_summary_stays_off_without_enable(self):
        from io import StringIO
        from contextlib import redirect_stdout

        buffer = StringIO()
        with redirect_stdout(buffer):
            code = main([
                "telegram-summary",
                "--ledger", str(self.ledger),
                "--text", "/simsummary",
                "--sender-chat-id", "7",
                "--owner-chat-id", "7",
            ])
        self.assertEqual(code, 0)
        self.assertIn("off", buffer.getvalue())
        self.assertNotIn("11000.00", buffer.getvalue())


class ValidationTests(unittest.TestCase):
    def test_rejects_bad_inputs(self):
        with self.assertRaises(SimPortfolioError):
            PriceBar(date(2024, 1, 2), Decimal("-1"), "AAPL")
        with self.assertRaises(SimPortfolioError):
            PriceBar(date(2024, 1, 2), 1.5, "AAPL")
        with self.assertRaises(SimPortfolioError):
            ForecastSignal("AAPL", date(2024, 1, 2), 0, "long")
        with self.assertRaises(SimPortfolioError):
            SimConfig(fill_rule="market")
        with self.assertRaises(SimPortfolioError):
            signal_from_mapping({"symbol": "AAPL", "as_of": "2024-01-02", "signal": "sideways"})
        with self.assertRaises(SimPortfolioError):
            PriceBar(date(2024, 1, 1), Decimal("10"), "AAPL")
        with self.assertRaises(SimPortfolioError):
            PriceBar(date(2024, 1, 6), Decimal("10"), "MSFT")
        with self.assertRaises(SimPortfolioError):
            PriceBar(date(2024, 1, 7), Decimal("10"), "NVDA")
        with self.assertRaises(SimPortfolioError):
            PriceBar(date(2024, 1, 15), Decimal("10"), "AAPL")
        with self.assertRaises(SimPortfolioError):
            PriceBar(date(2024, 1, 2), Decimal("10"), "2222")
        with self.assertRaises(SimPortfolioError):
            ForecastSignal("NVDA", date(2024, 1, 7), 1, "long")
        self.assertEqual(PriceBar(date(2024, 1, 5), Decimal("10"), "brk.b").symbol, "BRK.B")
        self.assertEqual(SimConfig().exchange, EXCHANGE)
        self.assertEqual(SimConfig().timezone, TIMEZONE)
        self.assertEqual(SimConfig().currency, CURRENCY)
        with self.assertRaises(SimPortfolioError):
            SimConfig(exchange="LSE")
        with self.assertRaises(SimPortfolioError):
            SimConfig(currency="EUR")
        with self.assertRaises(SimPortfolioError):
            SimConfig(timezone="UTC")


class NyseCalendarTests(unittest.TestCase):
    def test_identity_is_us_equities(self):
        self.assertEqual(EXCHANGE, "NYSE")
        self.assertEqual(TIMEZONE, "America/New_York")
        self.assertEqual(CURRENCY, "USD")
        calendar = nyse_calendar()
        self.assertEqual(calendar.name, "NYSE")
        self.assertEqual(getattr(calendar.tz, "key", str(calendar.tz)), "America/New_York")

    def test_sessions_follow_the_nyse_calendar(self):
        self.assertTrue(is_nyse_session(date(2024, 1, 2)))
        self.assertTrue(is_nyse_session(date(2024, 1, 5)))
        self.assertFalse(is_nyse_session(date(2024, 1, 1)))
        self.assertFalse(is_nyse_session(date(2024, 1, 6)))
        self.assertFalse(is_nyse_session(date(2024, 1, 7)))
        self.assertFalse(is_nyse_session(date(2024, 1, 15)))
        self.assertFalse(is_nyse_session(date(2024, 11, 28)))
        self.assertTrue(is_nyse_session(date(2024, 11, 29)))
        self.assertEqual(
            nyse_sessions(date(2024, 1, 5), date(2024, 1, 8)),
            [date(2024, 1, 5), date(2024, 1, 8)],
        )

    def test_open_and_early_close_use_new_york_time(self):
        calendar = nyse_calendar()
        regular = calendar.schedule(start_date="2024-01-02", end_date="2024-01-02")
        opened = regular["market_open"].iloc[0].tz_convert(TIMEZONE)
        closed = regular["market_close"].iloc[0].tz_convert(TIMEZONE)
        self.assertEqual(opened.date(), date(2024, 1, 2))
        self.assertEqual((opened.hour, opened.minute), (9, 30))
        self.assertEqual((closed.hour, closed.minute), (16, 0))
        self.assertEqual(getattr(opened.tzinfo, "key", str(opened.tzinfo)), TIMEZONE)

        early = calendar.schedule(start_date="2024-11-29", end_date="2024-11-29")
        early_close = early["market_close"].iloc[0].tz_convert(TIMEZONE)
        self.assertEqual(early_close.date(), date(2024, 11, 29))
        self.assertEqual((early_close.hour, early_close.minute), (13, 0))

    def test_docs_and_package_use_the_us_market(self):
        banned = ("Tadawul", "تداول", "Asia/Riyadh", "XSAU", "TASI", "Saudi", "السعود", "ريال")
        paths = [ROOT / "README.md", ROOT / "requirements-sim.txt"]
        paths.extend(sorted((ROOT / "sim_portfolio").glob("*.py")))
        paths.extend(sorted((ROOT / "examples").rglob("*.csv")))
        self.assertGreaterEqual(sum(1 for path in paths if path.suffix == ".csv"), 2)
        for path in paths:
            text = path.read_text(encoding="utf-8")
            for token in banned:
                self.assertNotIn(token, text, path.name)
            words = text.replace("/", " ").replace(",", " ").replace(".", " ").split()
            self.assertNotIn("SAR", words, path.name)
        self.assertEqual(DEFAULT_SYMBOLS[:3], ("AAPL", "MSFT", "NVDA"))


class CorporateActionAccountingTests(unittest.TestCase):
    def test_split_metadata_does_not_double_adjust_split_adjusted_closes(self):
        sessions = nyse_sessions(date(2024, 1, 2), date(2024, 1, 10))
        series = [
            PriceBar(sessions[0], Decimal("50"), "AAPL"),
            PriceBar(sessions[1], Decimal("50"), "AAPL", dividend=Decimal("1"), split_ratio=Decimal("2")),
            PriceBar(sessions[2], Decimal("55"), "AAPL"),
        ]
        result = simulate(
            zero_cost(fill_rule="signal_close"),
            series,
            [signal("AAPL", sessions[0], 2, "long", signal_id="corp-action")],
        )
        lot = result.lots[0]
        self.assertEqual(lot.qty, Decimal("200.0000"))
        self.assertEqual(lot.entry_close, Decimal("50"))
        self.assertEqual(lot.pnl, Decimal("1200.00"))
        self.assertEqual(result.marks[1].equity, Decimal("10200.00"))
        self.assertEqual(result.marks[2].equity, Decimal("11200.00"))
        self.assertEqual(result.marks[1].benchmark_equity, Decimal("10200.00"))
        self.assertEqual(result.marks[2].benchmark_equity, Decimal("11220.00"))

    def test_backtest_can_fail_closed_for_short_positions(self):
        sessions = nyse_sessions(date(2024, 1, 2), date(2024, 1, 10))
        series = [PriceBar(day, Decimal("100"), "AAPL") for day in sessions[:2]]
        config = zero_cost(fill_rule="signal_close", allow_short=False)
        result = simulate(config, series, [signal("AAPL", sessions[0], 1, "short", signal_id="short-disabled")])
        self.assertEqual(result.lots, ())
        self.assertEqual(result.scores[0].status, "rejected")


    def test_forecast_context_keeps_provider_split_adjusted_history_unchanged(self):
        from types import SimpleNamespace
        from sim_portfolio.pretrained import PretrainedForecastForecaster

        sessions = nyse_sessions(date(2024, 1, 2), date(2024, 2, 1))
        values = ["50", "50.5", "51", "51.5", "50", "51", "52", "53"]
        series = [
            PriceBar(day, Decimal(value), "NVDA",
                     split_ratio=Decimal("2") if index == 4 else Decimal("1"))
            for index, (day, value) in enumerate(zip(sessions, values))
        ]
        captured = []

        requested_horizons = []

        def fake_forecast(prices, horizon, **_kwargs):
            captured.extend(prices)
            requested_horizons.append(horizon)
            return SimpleNamespace(
                horizon=horizon, confidence=Decimal("0.8"),
                expected_return=Decimal("0.01"), model_id="test-model", signal="up",
            )

        forecaster = PretrainedForecastForecaster(enabled=True, forecast_fn=fake_forecast)
        emitted = forecaster.forecast("NVDA", series)
        self.assertEqual(captured, [50.0, 50.5, 51.0, 51.5, 50.0, 51.0, 52.0, 53.0])
        self.assertEqual(requested_horizons, [6])
        self.assertEqual(emitted.horizon, 5)


    def test_replay_persists_corporate_actions_through_sqlite(self):
        import tempfile
        from pathlib import Path

        sessions = nyse_sessions(date(2024, 1, 2), date(2024, 1, 10))
        series = [
            PriceBar(sessions[0], Decimal("50"), "AAPL"),
            PriceBar(sessions[1], Decimal("50"), "AAPL", dividend=Decimal("1"), split_ratio=Decimal("2")),
            PriceBar(sessions[2], Decimal("55"), "AAPL"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            summary = SimulatedPortfolio.replay(
                Path(directory) / "actions.sqlite", "actions", series,
                [signal("AAPL", sessions[0], 2, "long", signal_id="persist-actions")],
                config=zero_cost(fill_rule="signal_close"),
            )
        self.assertEqual(summary["equity"], "11200.00")
        self.assertEqual(summary["closed_trades"], 1)

    def test_replay_persists_fail_closed_short_setting(self):
        import tempfile
        from pathlib import Path

        sessions = nyse_sessions(date(2024, 1, 2), date(2024, 1, 10))
        series = [PriceBar(day, Decimal("100"), "AAPL") for day in sessions[:2]]
        with tempfile.TemporaryDirectory() as directory:
            summary = SimulatedPortfolio.replay(
                Path(directory) / "shorts.sqlite", "shorts", series,
                [signal("AAPL", sessions[0], 1, "short", signal_id="persist-short-gate")],
                config=zero_cost(fill_rule="signal_close", allow_short=False),
            )
        self.assertEqual(summary["closed_trades"], 0)
        self.assertEqual(summary["rejected_trades"], 1)


if __name__ == "__main__":
    unittest.main()
