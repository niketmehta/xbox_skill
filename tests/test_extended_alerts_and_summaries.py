import json
import logging
import sqlite3
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from market_calendar import MarketCalendar
from trade_simulator import (
    TradeSimulationEngine,
    format_entry_alert_message,
    format_period_summary_message,
)


def pick(symbol, rank=1):
    return {
        "symbol": symbol,
        "rank": rank,
        "horizon": "WEEK",
        "action": "BUY",
        "actionable": True,
        "current_price": 100,
        "buy_zone": 100,
        "exit_price": 110,
        "stop_loss": 95,
        "confidence": 70,
        "council_score": 75,
    }


class ExtendedAlertTests(unittest.TestCase):
    def setUp(self):
        # SQLite file handles can linger briefly on Windows after a connection
        # context commits, so test cleanup should not turn that into a failure.
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self.temp_dir.name) / "test.db"
        self.engine = TradeSimulationEngine.__new__(TradeSimulationEngine)
        self.engine.db_path = self.db_path
        self.engine.logger = logging.getLogger("test")
        self.engine.config = SimpleNamespace(
            ENTRY_ALERT_RECOMMENDATION_LOOKBACK_DAYS=45,
            ENTRY_ALERT_INCLUDE_OVERFLOW_CANDIDATES=True,
            ENTRY_ALERT_OVERFLOW_LIMIT=20,
            ENTRY_ALERT_MIN_DIP_PCT=1.0,
            ENTRY_ALERT_MIN_BOUNCE_PCT=0.15,
            ENTRY_ALERT_MAX_CHASE_PCT=0.50,
            ENTRY_ALERT_STOP_BUFFER_PCT=0.35,
            ENTRY_ALERT_MIN_RISK_REWARD=2.0,
            ENTRY_ALERT_MIN_TARGET_UPSIDE_PCT=1.0,
            TOP_RECOMMENDATIONS_MIN_CONFIDENCE=60,
            PROFIT_TARGET_WEEKLY=500,
            PROFIT_TARGET_MONTHLY=2000,
        )
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """CREATE TABLE recommendation_runs (
                    run_id TEXT PRIMARY KEY, generated_at TEXT, horizon TEXT,
                    payload_json TEXT
                )"""
            )
            conn.execute(
                """CREATE TABLE simulated_recommendation_trades (
                    trade_date TEXT, symbol TEXT, entry_price REAL, quantity REAL,
                    notional REAL, mark_price REAL, pnl REAL, pnl_pct REAL,
                    outcome TEXT
                )"""
            )

    def tearDown(self):
        self.temp_dir.cleanup()

    def _save_run(self, run_id, generated_at, recommendations, candidates=None):
        payload = {
            "horizon": "WEEK",
            "recommendations": recommendations,
            "candidate_snapshot": candidates or [],
        }
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO recommendation_runs VALUES (?, ?, ?, ?)",
                (run_id, generated_at, "WEEK", json.dumps(payload)),
            )

    def test_alert_pool_includes_prior_recommendations_and_today_overflow(self):
        self._save_run("old", "2026-09-10T08:00:00", [pick("OLD")])
        self._save_run(
            "today",
            "2026-09-17T08:00:00",
            [pick("TOP")],
            [pick("TOP"), pick("EXTRA", rank=6)],
        )

        candidates = self.engine._entry_alert_candidates(date(2026, 9, 17), top_n=5)
        by_symbol = {item[2]["symbol"]: item[3] for item in candidates}

        self.assertEqual(by_symbol["TOP"], "today_top")
        self.assertEqual(by_symbol["OLD"], "historical_recommendation")
        self.assertEqual(by_symbol["EXTRA"], "today_overflow")
        self.assertEqual(len(by_symbol), 3)

    def test_prior_recommendation_opportunity_reports_cumulative_windows(self):
        trade_date = date(2026, 10, 1)
        self._save_run("recent", "2026-09-11T08:00:00-04:00", [{**pick("AAA"), "buy_zone": 100}])
        self._save_run("middle", "2026-08-12T08:00:00-04:00", [{**pick("AAA"), "buy_zone": 90}])
        self._save_run("old", "2026-07-13T08:00:00-04:00", [{**pick("AAA"), "buy_zone": 80}])
        self._save_run("today", "2026-10-01T08:00:00-04:00", [{**pick("AAA"), "buy_zone": 72}])
        self.engine.data_provider = SimpleNamespace(
            get_daily_data=lambda symbol, period: pd.DataFrame(
                {"Low": [70, 85, 95, 50]},
                index=pd.to_datetime(["2026-07-20", "2026-08-20", "2026-09-15", "2026-10-01"]),
            )
        )

        result = self.engine._prior_recommendation_opportunity("AAA", 105, trade_date)

        self.assertEqual([row["lookback_days"] for row in result], [30, 60, 90])
        self.assertEqual([row["lowest_price"] for row in result], [95, 85, 70])
        self.assertEqual(result[0]["recommendation_count"], 1)
        self.assertEqual(result[1]["recommendation_count"], 2)
        self.assertEqual(result[2]["recommendation_count"], 3)
        self.assertEqual(result[2]["missed_opportunity_dollars"], 500)
        self.assertEqual(result[2]["lowest_date"], "2026-07-20")

    def test_prior_recommendation_opportunity_excludes_unpublished_candidates(self):
        old_candidate = pick("AAA")
        self._save_run("old", "2026-09-11T08:00:00-04:00", [], [old_candidate])
        self.engine.data_provider = SimpleNamespace(get_daily_data=lambda *args, **kwargs: pd.DataFrame())

        result = self.engine._prior_recommendation_opportunity("AAA", 100, date(2026, 10, 1))

        self.assertTrue(all(not row["recommended_before"] for row in result))

    def test_dip_alert_message_shows_prior_pick_hindsight(self):
        alert = {
            "symbol": "AAA", "entry_price": 105, "quantity": 10, "rank": 1,
            "exit_target": 110, "stop_loss": 95,
            "entry_metrics": {
                "risk_reward": 2, "candidate_source": "today_top",
                "prior_recommendation_opportunity": [
                    {"lookback_days": 30, "recommended_before": False},
                    {"lookback_days": 60, "recommended_before": True,
                     "first_recommended_date": "2026-08-12", "first_recommended_price": 90,
                     "lowest_price": 85, "lowest_date": "2026-08-20", "price_gap_pct": 23.53,
                     "price_gap_per_share": 20, "recommendation_count": 2,
                     "missed_opportunity_dollars": 235.29, "comparison_notional": 1000},
                ],
            },
        }
        message = format_entry_alert_message({
            "trade_date": "2026-10-01", "alerts": [alert], "captured": 1, "requested": 1,
        })

        self.assertIn("30d: no earlier published recommendation", message)
        self.assertIn("60d: first pick 2026-08-12 @ $90.00", message)
        self.assertIn("2 published pick(s)", message)
        self.assertIn("today is $20.00/share (23.53%) higher", message)
        self.assertIn("$1000 hindsight gain = $235.29", message)
        self.assertIn("Historical lows are hindsight", message)

    def test_period_summary_aggregates_each_simulated_entry_once(self):
        rows = [
            ("2026-09-14", "AAA", 100, 10, 1000, 102, 20, 2, "GAIN"),
            ("2026-09-15", "BBB", 50, 20, 1000, 49, -20, -2, "LOSS"),
            ("2026-09-17", "CCC", 25, 40, 1000, 26, 40, 4, "GAIN"),
            ("2026-09-10", "OLD", 10, 100, 1000, 11, 100, 10, "GAIN"),
        ]
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                "INSERT INTO simulated_recommendation_trades VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

        summary = self.engine.build_period_summary("WEEK", as_of=date(2026, 9, 17))

        self.assertEqual(summary["start_date"], "2026-09-14")
        self.assertEqual(summary["trade_count"], 3)
        self.assertEqual(summary["trading_days"], 3)
        self.assertEqual(summary["total_pnl"], 40)
        self.assertAlmostEqual(summary["total_pnl_pct"], 40 / 3000 * 100)
        self.assertIn("End-of-week", format_period_summary_message(summary))

    def _intraday_frame(self, final_price, session_high=102):
        return pd.DataFrame(
            {
                "Open": [98.0, 98.2, 98.5, final_price],
                "High": [session_high, 98.7, 99.0, final_price + 0.1],
                "Low": [97.8, 98.0, 98.3, final_price - 0.1],
                "Close": [98.0, 98.2, 98.5, final_price],
                "Volume": [100, 100, 100, 100],
            }
        )

    def test_dip_alert_requires_discount_to_pick_not_only_drop_from_high(self):
        candidate = self.engine._score_entry_alert_candidate(
            pick("AAA"), self._intraday_frame(100.5, session_high=104), 3
        )

        self.assertGreater(candidate["drop_from_high_pct"], 1.0)
        self.assertEqual(candidate["drop_from_reference_pct"], 0.0)
        self.assertFalse(candidate["qualified"])
        self.assertTrue(any("discount vs pick" in reason for reason in candidate["fail_reasons"]))

    def test_dip_alert_requires_two_to_one_reward_risk(self):
        candidate_pick = pick("AAA")
        candidate_pick["exit_price"] = 102
        candidate = self.engine._score_entry_alert_candidate(
            candidate_pick, self._intraday_frame(99.0), 3
        )

        self.assertEqual(candidate["drop_from_reference_pct"], 1.0)
        self.assertLess(candidate["risk_reward"], 2.0)
        self.assertFalse(candidate["qualified"])
        self.assertTrue(any("risk/reward" in reason for reason in candidate["fail_reasons"]))

    def test_dip_alert_qualifies_at_new_bargain_thresholds(self):
        candidate = self.engine._score_entry_alert_candidate(
            pick("AAA"), self._intraday_frame(99.0), 3
        )

        self.assertEqual(candidate["drop_from_reference_pct"], 1.0)
        self.assertGreaterEqual(candidate["risk_reward"], 2.0)
        self.assertTrue(candidate["qualified"], candidate["fail_reasons"])


class MarketCalendarBoundaryTests(unittest.TestCase):
    def test_thursday_before_closed_friday_is_week_end(self):
        calendar = MarketCalendar()
        open_days = {date(2026, 7, 2), date(2026, 7, 6)}
        calendar.is_trading_day = lambda day=None: day in open_days
        self.assertTrue(calendar.is_last_trading_day_of_week(date(2026, 7, 2)))

    def test_last_session_before_next_month_is_month_end(self):
        calendar = MarketCalendar()
        open_days = {date(2026, 9, 30), date(2026, 10, 1)}
        calendar.is_trading_day = lambda day=None: day in open_days
        self.assertTrue(calendar.is_last_trading_day_of_month(date(2026, 9, 30)))


if __name__ == "__main__":
    unittest.main()
