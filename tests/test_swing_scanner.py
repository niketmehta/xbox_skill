import json
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from swing_scanner import SwingCampaignScanner


class SwingScannerTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.db = Path(self.folder.name) / "research.db"
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("CREATE TABLE recommendation_runs (generated_at TEXT, payload_json TEXT)")
        self.now = pd.Timestamp("2027-01-04T16:00:00Z")
        self.stock = self._daily(70, 100)
        self.market = self._daily(90, 100)
        self.campaign = SimpleNamespace(status=Mock(return_value={"positions": []}),
                                        process_scan=Mock(return_value={"ok": True}))
        self.provider = SimpleNamespace(get_daily_data=Mock(side_effect=self._daily_data),
                                        get_intraday_data=Mock(return_value=self._minutes(100, 101.2)))
        self.agent = SimpleNamespace(config=SimpleNamespace(SWING_CAMPAIGN_CANDIDATE_LIMIT=30),
                                     data_provider=self.provider,
                                     market_calendar=SimpleNamespace(get_session=self._session),
                                     recommendation_engine=SimpleNamespace(db_path=self.db),
                                     swing_campaign=self.campaign)
        self.scanner = SwingCampaignScanner(self.agent)

    @staticmethod
    def _session(day):
        return {"is_trading_day": day.weekday() < 5 and str(day) != "2027-01-01",
                "open": "09:30", "close": "16:00"}

    @staticmethod
    def _daily(start, end):
        close = np.linspace(start, end, 220)
        return pd.DataFrame({"High": close + 1, "Low": close - 1,
                             "Close": close, "Volume": 1_000_000},
                            index=pd.bdate_range(end="2026-12-31", periods=220))

    @staticmethod
    def _minutes(previous, current, end="2027-01-04T15:59:00Z"):
        return pd.DataFrame({"Close": [previous, current]},
                            index=pd.date_range(end=end, periods=2, freq="min"))

    def _daily_data(self, symbol, period):
        self.assertEqual(period, "1y")
        return self.market if symbol == "SPY" else self.stock

    def _run(self, generated_at="2027-01-04T15:30:00Z", picks=None, snapshot=None):
        payload = {"recommendations": picks if picks is not None else [self._pick()],
                   "candidate_snapshot": snapshot or []}
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("INSERT INTO recommendation_runs VALUES (?, ?)",
                         (generated_at, json.dumps(payload)))

    @staticmethod
    def _pick(symbol="ABC", **changes):
        return {"symbol": symbol, "action": "BUY", "actionable": True,
                "confidence": 65, "council_score": 90,
                "sector": "Technology", **changes}

    def _scan_arguments(self):
        args, kwargs = self.campaign.process_scan.call_args
        return args[0], args[1], kwargs

    def test_breakout_uses_live_completed_bar_and_original_run_timestamp(self):
        self._run()
        result = self.scanner.scan(self.now)
        entries, observations, kwargs = self._scan_arguments()
        self.assertEqual(result, {"ok": True})
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry["strategy"], "momentum_breakout")
        self.assertEqual(entry["entry_price"], 101.2)
        self.assertEqual(entry["generated_at"], "2027-01-04T15:30:00+00:00")
        self.assertAlmostEqual(entry["target_price"] - 101.2,
                               2.5 * (101.2 - entry["stop_loss"]))
        self.assertEqual(observations["ABC"]["observed_at"], self.now.isoformat())
        self.assertEqual(kwargs["now"], self.now.to_pydatetime())

    def test_current_daily_row_and_future_minute_never_affect_decision(self):
        self._run()
        self.stock = pd.concat([self.stock, pd.DataFrame(
            {"High": [1000, 1000], "Low": [1, 1], "Close": [1, 1], "Volume": [9e9, 9e9]},
            index=pd.to_datetime(["2027-01-04", "2027-01-05"]))])
        # A minute starting exactly now is still forming. Later bars are future.
        raw = pd.concat([self._minutes(100, 101.2), pd.DataFrame(
            {"Close": [1, 1]}, index=pd.to_datetime(["2027-01-04T16:00:00Z", "2027-01-04T16:01:00Z"]))])
        self.provider.get_intraday_data.return_value = raw
        self.scanner.scan(self.now)
        entries, observations, _ = self._scan_arguments()
        self.assertEqual(len(entries), 1)
        self.assertEqual(observations["ABC"]["price"], 101.2)
        self.assertEqual(entries[0]["stop_loss"], 97.2)

    def test_stale_and_uncompleted_only_minutes_do_not_open(self):
        self._run()
        for minute_end in ("2027-01-04T15:50:00Z", "2027-01-04T16:02:00Z"):
            with self.subTest(end=minute_end):
                self.provider.get_intraday_data.return_value = self._minutes(100, 101.2, minute_end)
                self.scanner.scan(self.now)
                entries, observations, _ = self._scan_arguments()
                self.assertEqual(entries, [])
                self.assertEqual(observations, {})

    def test_held_stop_observation_survives_unavailable_daily_and_benchmark(self):
        self.campaign.status.return_value = {"positions": [{"symbol": "HELD"}, {"symbol": "OTHER"}]}
        self.provider.get_daily_data.side_effect = RuntimeError("daily feed down")
        self.provider.get_intraday_data.side_effect = [RuntimeError("one symbol down"),
                                                       self._minutes(100, 95)]
        self.scanner.scan(self.now)
        entries, observations, _ = self._scan_arguments()
        self.assertEqual(entries, [])
        self.assertEqual(observations["OTHER"]["price"], 95)
        self.assertFalse(observations["OTHER"]["thesis_exit"])
        self.assertEqual([call.args[0] for call in self.provider.get_intraday_data.call_args_list],
                         ["HELD", "OTHER"])

    def test_held_thesis_failure_uses_completed_daily_trend_not_council_buy_rules(self):
        self.campaign.status.return_value = {"positions": [{"symbol": "HELD"}]}
        self.stock = self._daily(150, 70)
        self.scanner.scan(self.now, allow_entries=False)
        entries, observations, _ = self._scan_arguments()
        self.assertEqual(entries, [])
        self.assertTrue(observations["HELD"]["thesis_exit"])
        self.provider.get_daily_data.assert_called_once_with("HELD", period="1y")

    def test_latest_same_day_run_excludes_future_and_prior_day_research(self):
        self._run("2027-01-01T16:00:00Z", [self._pick("OLD")])
        self._run("2027-01-04T15:30:00Z", [self._pick("EARLIER")])
        self._run("2027-01-04T15:45:00Z", [self._pick("LATEST")])
        self._run("2027-01-04T16:01:00Z", [self._pick("FUTURE")])
        self.scanner.scan(self.now)
        entries, _, _ = self._scan_arguments()
        self.assertEqual([entry["symbol"] for entry in entries], ["LATEST"])

    def test_fresh_price_cannot_predate_recommendation(self):
        self._run("2027-01-04T15:59:30Z")
        self.provider.get_intraday_data.return_value = self._minutes(100, 101.2, "2027-01-04T15:58:00Z")
        self.scanner.scan(self.now)
        entries, _, _ = self._scan_arguments()
        self.assertEqual(entries, [])
        self.assertIn("predates", self.scanner.last_scan["entry_rejections"]["ABC"])

    def test_snapshots_are_deduplicated_and_ranked_with_entry_limit_only(self):
        self._run(picks=[self._pick("ABC", council_score=50)], snapshot=[
            self._pick("ABC", council_score=95), self._pick("XYZ", council_score=90),
            self._pick("LOW", confidence=59), self._pick("NO", actionable=False)])
        self.agent.config.SWING_CAMPAIGN_CANDIDATE_LIMIT = 1
        picks = self.scanner._latest_candidates(self.now)
        self.assertEqual(len(picks), 1)
        self.assertEqual(picks[0]["symbol"], "ABC")
        self.assertEqual(picks[0]["council_score"], 95)

    def test_under_200_daily_bars_and_underperforming_or_illiquid_stocks_rejected(self):
        self._run()
        variations = [self.stock.tail(199), self._daily(95, 100), self.stock.assign(Volume=100)]
        for frame in variations:
            with self.subTest(rows=len(frame), volume=frame["Volume"].iloc[-1]):
                self.stock = frame
                self.scanner.scan(self.now)
                self.assertEqual(self._scan_arguments()[0], [])

    def test_no_entries_before_december_activation(self):
        self.scanner.scan("2026-12-18T16:00:00Z")
        self.provider.get_daily_data.assert_not_called()
        self.provider.get_intraday_data.assert_not_called()
        self.assertEqual(self._scan_arguments()[0], [])

    def test_december_21_entries_use_the_configured_start_date(self):
        self.now = pd.Timestamp('2026-12-21T16:00:00Z')
        self.agent.config.SWING_CAMPAIGN_START_DATE = '2026-12-21'
        self.campaign.status.return_value = {'positions': [], 'start_date': '2026-12-21', 'status': 'active'}
        for frame in (self.stock, self.market):
            frame.index = pd.bdate_range(end='2026-12-18', periods=len(frame))
        self.provider.get_intraday_data.return_value = self._minutes(100, 101.2, end='2026-12-21T15:59:00Z')
        self._run(generated_at='2026-12-21T15:30:00Z')
        self.scanner.scan(self.now)
        self.assertEqual(len(self._scan_arguments()[0]), 1)

    def test_scheduled_or_disabled_campaign_does_not_read_market_data(self):
        for state in ({"status": "scheduled"}, {"status": "paused", "enabled": False}):
            with self.subTest(state=state):
                self.campaign.status.return_value = state
                self.assertEqual(self.scanner.scan(self.now), state)
        self.provider.get_daily_data.assert_not_called()
        self.provider.get_intraday_data.assert_not_called()
        self.campaign.process_scan.assert_not_called()

    def test_afterhours_bar_cannot_replace_last_regular_session_close(self):
        self.provider.get_intraday_data.return_value = pd.DataFrame(
            {"Close": [100, 102, 1]}, index=pd.to_datetime(
                ["2027-01-04T20:58:00Z", "2027-01-04T20:59:00Z", "2027-01-04T21:00:00Z"]))
        observation, previous = self.scanner._fresh_observation("ABC", pd.Timestamp("2027-01-04T21:01:00Z"))
        self.assertEqual(observation["price"], 102)
        self.assertEqual(previous, 100)

    def test_stale_daily_history_prevents_entry_but_preserves_held_prices(self):
        self._run()
        self.campaign.status.return_value = {"positions": [{"symbol": "HELD"}]}
        self.stock = self.stock.iloc[:-1]
        self.scanner.scan(self.now)
        entries, observations, _ = self._scan_arguments()
        self.assertEqual(entries, [])
        self.assertEqual(observations["HELD"]["price"], 101.2)
        self.assertFalse(observations["HELD"]["thesis_exit"])
        self.assertIn("last completed", self.scanner.last_scan["observation_errors"]["HELD"])

    def test_naive_minute_timestamps_are_treated_as_utc(self):
        self._run()
        self.provider.get_intraday_data.return_value.index = pd.to_datetime(
            ["2027-01-04T15:58:00", "2027-01-04T15:59:00"])
        self.scanner.scan(self.now.tz_localize(None))
        self.assertEqual(len(self._scan_arguments()[0]), 1)

    def test_live_scan_refreshes_clock_before_commit_even_when_daily_reads_fail(self):
        self.campaign.status.return_value = {"positions": [{"symbol": "HELD"}]}
        self.provider.get_daily_data.side_effect = RuntimeError("daily data unavailable")
        completed = self.now + pd.Timedelta(minutes=2)
        clock = Mock(side_effect=[self.now, completed])
        scanner = SwingCampaignScanner(self.agent, clock=clock)
        scanner.scan(allow_entries=False)
        entries, observations, kwargs = self._scan_arguments()
        self.assertEqual(entries, [])
        self.assertEqual(observations["HELD"]["price"], 101.2)
        self.assertEqual(kwargs["now"], completed.to_pydatetime())
        self.assertEqual(clock.call_count, 2)

    def test_explicit_scan_time_does_not_use_live_clock(self):
        self._run()
        scanner = SwingCampaignScanner(self.agent, clock=Mock(side_effect=AssertionError("unexpected clock")))
        scanner.scan(now=self.now)
        self.assertEqual(len(self._scan_arguments()[0]), 1)
        self.assertEqual(self._scan_arguments()[2]["now"], self.now.to_pydatetime())

    def test_slow_live_scan_cannot_enter_using_observations_stale_at_commit(self):
        from swing_campaign import SwingCampaign
        self._run()
        self.agent.swing_campaign = SwingCampaign(Path(self.folder.name) / "campaign.db", config=SimpleNamespace())
        completed = self.now + pd.Timedelta(minutes=6)
        scanner = SwingCampaignScanner(self.agent, clock=Mock(side_effect=[self.now, completed]))
        result = scanner.scan()
        self.assertEqual(result["positions"], [])
        self.assertEqual(result["new_entries"], [])
        self.assertEqual(result["as_of"], completed.isoformat())
        self.assertTrue(any("stale" in row["reason"] for row in result["rejections"]))

    def test_scan_finishing_at_session_close_defers_all_fills(self):
        self.campaign.status.return_value = {"positions": [{"symbol": "HELD"}]}
        began = pd.Timestamp("2027-01-04T20:59:30Z")
        completed = pd.Timestamp("2027-01-04T21:00:00Z")
        self.provider.get_intraday_data.return_value = self._minutes(100, 90, "2027-01-04T20:58:00Z")
        scanner = SwingCampaignScanner(self.agent, clock=Mock(side_effect=[began, completed]))
        scanner.scan(allow_entries=False)
        entries, observations, kwargs = self._scan_arguments()
        self.assertEqual(entries, [])
        self.assertEqual(observations, {})
        self.assertEqual(kwargs["now"], completed.to_pydatetime())
        self.assertTrue(scanner.last_scan["deferred_outside_session"])


if __name__ == "__main__":
    unittest.main()
