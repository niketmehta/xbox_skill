from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from data_provider import MarketDataProvider
from intraday_evaluation import capture_opportunities, evaluate_recorded_sessions, simulate_signal
from intraday_paper import IntradayPaperScanner, open_paper_db, paper_status, utc_time
from intraday_strategy import BASELINE, OPENING_RANGE, VWAP_RECLAIM, Rules, evaluate_symbol
from weekly_evaluation import evaluate_weekly


OPENS = int(datetime(2026, 1, 9, 14, 30, tzinfo=timezone.utc).timestamp())
CLOSES = OPENS + 390 * 60


def minute(offset, close=100, op=None, high=None, low=None, volume=1000):
    op = close if op is None else op
    return {"t": OPENS + offset * 60, "o": op, "h": max(op, close) + .05 if high is None else high,
            "l": min(op, close) - .20 if low is None else low, "c": close, "v": volume, "vw": close}


def api_bar(bar):
    return {**bar, "t": utc_time(bar["t"]).isoformat()}


class FakeProvider:
    config = SimpleNamespace(ALPACA_DATA_FEED="iex")

    def __init__(self, now):
        self.now = now

    def list_research_equities(self):
        return ["AAA", "BBB", "NEW"]

    def get_research_quotes(self, symbols):
        return {symbol: {"t": self.now().isoformat(), "bp": 100.3, "ap": 100.31}
                for symbol in symbols if symbol != "BBB"}

    def get_research_bars(self, symbols, timeframe, start, end, adjustment="raw"):
        paths = {}
        for symbol in set(symbols) & {"AAA", "BBB", "NEW", "SPY"}:
            if timeframe == "1Day":
                offsets = [0, 1, 2, 3, 6, 7, 8]
                bars = [
                    {"t": (datetime(2026, 1, 9, 5, tzinfo=timezone.utc) - timedelta(days=offset)).isoformat(),
                     "c": 105 if offset == 0 and symbol == "AAA" else 100,
                     "v": 100000 + 1000 * (symbol == "AAA")}
                    for offset in offsets
                ] if symbol != "NEW" else []
            elif timeframe == "5Min":
                bars = [{**api_bar(minute(offset, volume=500)),
                         "t": utc_time(OPENS - day * 86400 + offset * 60).isoformat()}
                        for day in [1, 2, 3, 6, 7] for offset in range(0, 390, 5)]
            else:
                bars = [api_bar(minute(offset, close=(
                    100 if offset < 15 or symbol == "SPY" else 100.30 if offset < 19 else 100.80
                ))) for offset in range(390)]
            paths[symbol] = [bar for bar in bars
                             if start <= datetime.fromisoformat(bar["t"]) <= end]
        return paths


class ResearchTests(unittest.TestCase):
    def test_exchange_directory_excludes_funds_and_test_listings(self):
        provider = MarketDataProvider()
        assets = [
            SimpleNamespace(symbol=symbol, exchange="NASDAQ", tradable=True)
            for symbol in ("AAA", "FUND", "TEST", "NOTE", "BBB.A")
        ]
        provider._get_alpaca_api = Mock(return_value=SimpleNamespace(list_assets=Mock(return_value=assets)))
        provider._http.get = Mock(side_effect=[
            SimpleNamespace(ok=True, text="Symbol|Security Name|ETF|Test Issue\n"
                                          "AAA|Company common stock|N|N\nFUND|Fund|Y|N\n"
                                          "TEST|Example|N|Y\nNOTE|Example ETN|N|N\n"),
            SimpleNamespace(ok=True, text="ACT Symbol|CQS Symbol|NASDAQ Symbol|Security Name|ETF|Test Issue\n"
                                          "BBB-A|BBB.A|BBBA|Company Class A|N|N\n"),
        ])
        self.assertEqual(provider.list_research_equities(), ["AAA", "BBB.A"])

    def test_scanner_persists_point_in_time_decisions_and_replay(self):
        now = utc_time(OPENS + 17 * 60 + 5)
        clock = lambda: now
        provider = FakeProvider(clock)
        calendar = SimpleNamespace(get_session=lambda day: {
            "is_trading_day": True, "open": "09:30", "close": "16:00",
        })
        config = SimpleNamespace(
            ALPACA_DATA_FEED="iex", MARKET_CLOSE="16:00", INTRADAY_PAPER_SCAN_MINUTES=3,
            INTRADAY_PAPER_UNIVERSE_SIZE=3, INTRADAY_PAPER_MIN_DOLLAR_VOLUME=1,
            INTRADAY_PAPER_CAPITAL=10000, INTRADAY_PAPER_MAX_NOTIONAL=2000,
            INTRADAY_PAPER_RISK_PER_TRADE=25, INTRADAY_PAPER_ALERT_DELAY_SECONDS=30,
        )
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "paper.db"
            scanner = IntradayPaperScanner(provider, calendar, config, db, clock)
            self.assertEqual(scanner.scan()["states"][OPENING_RANGE]["selected"], 1)
            self.assertEqual(scanner.scan()["status"], "already_observed")
            snapshot = paper_status(db)
            self.assertEqual(snapshot["universe_size"], 2)
            self.assertTrue(any(row["strategy"] == OPENING_RANGE for row in snapshot["signals"]))
            with closing(open_paper_db(db, readonly=True)) as conn:
                scan = conn.execute("SELECT diagnostics FROM paper_scans").fetchone()
                decisions = {row["symbol"]: row for row in json.loads(scan["diagnostics"])}
                self.assertIn("missing_or_stale_quote", decisions["BBB"]["data_failures"])
                self.assertEqual(conn.execute("SELECT max(minute) FROM paper_minutes").fetchone()[0], OPENS + 16 * 60)
            now = utc_time(OPENS + 22 * 60)
            self.assertEqual(scanner.scan()["status"], "recorded")
            report = evaluate_recorded_sessions(db, holdout_start="2026-01-09")
            holdout = report["segments"]["holdout"]["portfolios"]
            self.assertEqual(holdout[f"{OPENING_RANGE}@5bps"]["trades"], 1)
            self.assertGreater(holdout[f"{OPENING_RANGE}@5bps"]["net_pnl"],
                               holdout[f"{OPENING_RANGE}@10bps"]["net_pnl"])
            trade = report["sessions"][0]["portfolios"][f"{OPENING_RANGE}@5bps"]["trades"][0]
            self.assertEqual(trade["entry_time"], utc_time(OPENS + 18 * 60).isoformat())
            now = utc_time(CLOSES + 6 * 60)
            self.assertEqual(scanner.scan()["status"], "recorded")
            with closing(open_paper_db(db, readonly=True)) as conn:
                saved = conn.execute("SELECT close_movers FROM paper_liquid_universe").fetchone()
                close_audit = json.loads(saved["close_movers"])
                self.assertEqual(close_audit["daily_bar_count"], 2)
                self.assertAlmostEqual(close_audit["gainers_pct"]["AAA"], 5)

    def test_vwap_pullback_requires_prior_strength_and_reclaim(self):
        bars = [minute(i, 100.00, volume=10000) for i in range(15)]
        bars += [minute(i, 100.40, volume=10000) for i in range(15, 20)]
        bars += [minute(20, 100.02, volume=10000), minute(21, 100.19, volume=10000)]
        observed = OPENS + 22 * 60
        benchmark = {"SPY": 0, "XLK": .1}
        ref = {"previous_close": 99.1, "sector": "Technology"}
        quote = {"bp": 100.18, "ap": 100.20, "t": observed}
        history = [{0: 10000, 5: 10000, 10: 10000, 15: 10000}] * 4
        result = evaluate_symbol("AAA", bars, quote, ref, history, benchmark, OPENS, CLOSES, observed, Rules())
        self.assertEqual(result["arms"][VWAP_RECLAIM]["state"], "eligible")
        weak = evaluate_symbol("AAA", bars, quote, ref, history, {"SPY": 2}, OPENS, CLOSES, observed, Rules())
        self.assertIn("weak_market_relative_strength", weak["arms"][VWAP_RECLAIM]["reasons"])

    def test_simulation_honors_delay_then_uses_conservative_intrabar_order(self):
        signal = {"id": "test", "symbol": "AAA", "day": "2026-01-09",
                  "available_at": OPENS + 60, "slot": 1, "spread_bps": 5,
                  "stop": 99, "target": 103}
        settings = {"rules": {"max_stop_pct": 1.5, "max_hold_minutes": 75},
                    "alert_delay_seconds": 30, "risk_per_trade": 25, "max_notional": 2000}
        bars = [minute(1, high=104), minute(2, low=98, high=104)]
        result, state = simulate_signal(signal, bars, settings, CLOSES, CLOSES, 5)
        self.assertEqual(state, "closed")
        self.assertEqual(result["reason"], "STOP")
        self.assertTrue(result["ambiguous_bar"])
        self.assertEqual(result["entry_time"], utc_time(OPENS + 120).isoformat())

    def test_opportunity_audit_distinguishes_rank_gate_and_outside_universe(self):
        def decisions(state):
            return {arm: {"state": state, "rank": 4, "reasons": []}
                    for arm in (OPENING_RANGE, VWAP_RECLAIM, BASELINE)}
        row = {"data_failures": [], "arms": decisions("rank_limited")}
        report = capture_opportunities(
            "2026-01-09", {"AAA": [minute(15, 102), minute(25, 103.5)]},
            {"AAA": {"previous_close": 100}}, {"AAA": [({"available_at": OPENS + 19 * 60}, row)]},
            {"gainers_pct": {"AAA": 3, "NEW": 5}}, 30,
        )
        self.assertEqual(report["in_universe_intraday_opportunities"][0]["arms"][OPENING_RANGE]["stage"],
                         "rank_limited")
        self.assertEqual(report["outside_universe_close_gainers"], [{"symbol": "NEW", "close_gain_pct": 5}])

    def test_weekly_replay_uses_next_eligible_open_and_matches_rag_arms(self):
        start = date(2026, 1, 9)
        schedule = [
            {"date": date(2026, 1, d).isoformat(), "open": "09:30", "close": "16:00"}
            for d in (9, 12, 13, 14, 15, 16)
        ]
        pick = {"symbol": "AAA", "stop_loss": 95, "exit_price": 120}
        off = {**pick, "symbol": "BBB"}
        payload = {"run_id": "pair", "recommendations": [pick],
                   "rag_shadow": {"rag_enabled": True, "recommendations": [off]}}
        provider = SimpleNamespace(config=FakeProvider.config, get_research_bars=lambda *args: {
            symbol: [{"t": f"{day['date']}T05:00:00+00:00", "o": 100, "h": 108, "l": 98, "c": 105}
                     for day in schedule] for symbol in ("AAA", "BBB")
        })
        calendar = SimpleNamespace(exchange_sessions=lambda *args: schedule)
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "council.db"
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.execute("CREATE TABLE recommendation_runs (generated_at TEXT, payload_json TEXT, horizon TEXT)")
                conn.execute("INSERT INTO recommendation_runs VALUES (?, ?, 'WEEK')",
                             ("2026-01-09T09:30:25-05:00", json.dumps(payload)))
            report = evaluate_weekly(db, start, start, provider=provider, calendar=calendar,
                                     now=datetime(2026, 2, 1, tzinfo=timezone.utc))
        self.assertEqual(report["matched_rag_runs"], 1)
        on = report["portfolios"]["matched_rag_on"]["trades"][0]
        off = report["portfolios"]["matched_rag_off"]["trades"][0]
        self.assertEqual(on["trade_date"], "2026-01-12")
        self.assertEqual(on["pnl_date"], "2026-01-16")
        self.assertEqual(on["net_pnl"], off["net_pnl"])


if __name__ == "__main__":
    unittest.main()
