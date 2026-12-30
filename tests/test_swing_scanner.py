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

    def _run(self, generated_at="2027-01-04T15:30:00Z", picks=None, snapshot=None, **metadata):
        payload = {"recommendations": picks if picks is not None else [self._pick()],
                   "candidate_snapshot": snapshot or [], **metadata}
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

    def test_a_large_day_gain_can_still_offer_a_fresh_funded_breakout(self):
        self._run()
        self.stock.loc[self.stock.index[-1], 'High'] = 105.4
        self.provider.get_intraday_data.return_value = self._minutes(105.35, 105.70)

        self.scanner.scan(self.now)

        entries, _, _ = self._scan_arguments()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]['strategy'], 'momentum_breakout')
        self.assertEqual(entries[0]['entry_price'], 105.70)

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

    def test_experimental_score_cannot_fund_or_supersede_regular_research(self):
        self._run(picks=[self._pick('ABC'), self._pick('OTHER')], run_id='broad')
        self._run('2027-01-04T15:48:00Z', picks=[self._pick('ABC')], run_id='momentum',
                  source='momentum_watch')
        self._run('2027-01-04T15:56:00Z', picks=[self._pick('NEW'), self._pick('OTHER'), self._pick('ABC')],
                  run_id='study', source='early_entry_watch')

        self.assertEqual([row['symbol'] for row in self.scanner._latest_candidates(self.now)], ['ABC'])
        self.assertEqual([row['symbol'] for row in self.scanner._latest_candidates(self.now, 'momentum')], ['ABC'])
        self.assertEqual(self.scanner._latest_candidates(self.now, 'study'), [])
        self.assertEqual(self.scanner._held_rotation_research(['OTHER'], self.now)['OTHER']['research_run_id'], 'broad')

    def test_fresh_price_cannot_predate_recommendation(self):
        self._run("2027-01-04T15:59:30Z")
        self.provider.get_intraday_data.return_value = self._minutes(100, 101.2, "2027-01-04T15:58:00Z")
        self.scanner.scan(self.now)
        entries, _, _ = self._scan_arguments()
        self.assertEqual(entries, [])
        self.assertIn("predates", self.scanner.last_scan["entry_rejections"]["ABC"])

    def test_rescore_after_cross_can_use_a_later_close_that_holds_the_breakout(self):
        self._run('2027-01-04T15:59:20Z')
        self.provider.get_intraday_data.return_value = pd.DataFrame(
            {'Close': [100, 101.20, 101.35]}, index=pd.date_range(end=self.now - pd.Timedelta(minutes=1), periods=3, freq='min'))
        self.scanner.scan(self.now)
        entries, _, _ = self._scan_arguments()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]['breakout_confirmed_at'], '2027-01-04T15:59:00+00:00')
        self.assertEqual(entries[0]['entry_price'], 101.35)
        self.assertEqual(entries[0]['observed_at'], self.now.isoformat())

    def test_follow_through_requires_a_recent_uninterrupted_move_inside_the_entry_band(self):
        self._run()
        cases = {
            'overshoot returned to band': ([100, 102.20, 101.35], [3, 2, 1]),
            'missing minute': ([100, 101.20, 101.35], [4, 3, 1]),
            'old crossing': ([100, 101.2, 101.25, 101.28, 101.35], [5, 4, 3, 2, 1]),
            'lost breakout': ([100, 101.2, 100.95], [3, 2, 1]),
        }
        for case, (closes, offsets) in cases.items():
            with self.subTest(case=case):
                self.provider.get_intraday_data.return_value = pd.DataFrame(
                    {'Close': closes}, index=[self.now - pd.Timedelta(minutes=offset) for offset in offsets])
                self.scanner.scan(self.now)
                entries, _, _ = self._scan_arguments()
                self.assertEqual(entries, [])
                self.assertIn('no fresh breakout', self.scanner.last_scan['entry_rejections']['ABC'])

    def test_snapshots_are_deduplicated_and_ranked_with_entry_limit_only(self):
        self._run(picks=[self._pick("ABC", council_score=50)], snapshot=[
            self._pick("ABC", council_score=95), self._pick("XYZ", council_score=90),
            self._pick("LOW", confidence=29.99), self._pick("NO", actionable=False)])
        self.agent.config.SWING_CAMPAIGN_CANDIDATE_LIMIT = 1
        picks = self.scanner._latest_candidates(self.now)
        self.assertEqual(len(picks), 1)
        self.assertEqual(picks[0]["symbol"], "ABC")
        self.assertEqual(picks[0]["council_score"], 95)
        self.assertEqual(self.scanner.last_scan['research_filter']['research_buy_count'], 4)
        self.assertEqual(self.scanner.last_scan['research_filter']['eligible_buy_count'], 2)
        self.assertEqual(self.scanner.last_scan['research_filter']['below_floor_count'], 1)

    def test_shared_confidence_floor_boundaries_preserve_nonactionable_vetoes(self):
        for floor in (30, 40, 65):
            with self.subTest(floor=floor):
                if floor != 30:
                    self.agent.config.TOP_RECOMMENDATIONS_MIN_CONFIDENCE = floor
                with closing(sqlite3.connect(self.db)) as conn, conn:
                    conn.execute('DELETE FROM recommendation_runs')
                self.scanner.last_scan = {}
                boundary = self._pick('BOUNDARY', confidence=floor)
                self._run(picks=[boundary, self._pick('LOW', confidence=floor - .01),
                                 self._pick('VETO', confidence=100, actionable=False)], snapshot=[boundary])
                picks = self.scanner._latest_candidates(self.now)
                self.assertEqual([pick['symbol'] for pick in picks], ['BOUNDARY'])
                evidence = self.scanner.last_scan['research_filter']
                self.assertEqual(evidence['confidence_floor'], floor)
                self.assertEqual(evidence['research_buy_count'], 3)
                self.assertEqual(evidence['actionable_buy_count'], 2)
                self.assertEqual(evidence['below_floor_count'], 1)
                self.assertEqual(evidence['highest_buy_confidence'], 100)
                self.assertIn('not actionable', evidence['rejections']['VETO'])

    def test_custom_floor_below_sixty_reaches_existing_entry_checks(self):
        self.agent.config.TOP_RECOMMENDATIONS_MIN_CONFIDENCE = 40
        self._run(picks=[self._pick(confidence=40)])
        self.scanner.scan(self.now)
        self.assertEqual([entry['symbol'] for entry in self._scan_arguments()[0]], ['ABC'])

    def test_nonfinite_or_invalid_research_confidence_never_qualifies(self):
        self.agent.config.TOP_RECOMMENDATIONS_MIN_CONFIDENCE = 0
        invalid = [float('nan'), float('inf'), float('-inf'), None, True, False, 'bad', -1, 101]
        self._run(picks=[self._pick('BAD' + str(index), confidence=value)
                         for index, value in enumerate(invalid)])
        self.scanner.scan(self.now)
        self.assertEqual(self._scan_arguments()[0], [])
        evidence = self.scanner.last_scan['research_filter']
        self.assertEqual(evidence['invalid_confidence_count'], len(invalid))
        self.assertIsNone(evidence['highest_buy_confidence'])
        self.assertEqual(self.scanner.last_scan['status'], 'research_filtered')
        json.dumps(self.scanner.last_scan, allow_nan=False)

    def test_engine_invalid_confidence_flag_is_not_classified_as_a_low_valid_score(self):
        self._run(picks=[self._pick('INVALID', confidence=0, confidence_valid=False, actionable=False)])
        self.scanner.scan(self.now)
        self.assertEqual(self._scan_arguments()[0], [])
        evidence = self.scanner.last_scan['research_filter']
        self.assertEqual(evidence['research_buy_count'], 1)
        self.assertEqual(evidence['actionable_buy_count'], 0)
        self.assertEqual(evidence['invalid_confidence_count'], 1)
        self.assertEqual(evidence['below_floor_count'], 0)
        self.assertIsNone(evidence['highest_buy_confidence'])
        self.assertIn('invalid', evidence['rejections']['INVALID'])
        self.assertEqual(self.scanner.last_scan['status'], 'research_filtered')

    def test_all_below_floor_is_distinct_from_missing_research_and_protects_held_positions(self):
        self.agent.config.TOP_RECOMMENDATIONS_MIN_CONFIDENCE = 40
        self.campaign.status.return_value = {'positions': [{'symbol': 'HELD'}]}
        self._run(picks=[self._pick('LOW', confidence=29.99),
                         self._pick('VETO', confidence=20, actionable=False)])
        self.scanner.scan(self.now)
        entries, observations, _ = self._scan_arguments()
        self.assertEqual(entries, [])
        self.assertIn('HELD', observations)
        self.assertEqual(self.scanner.last_scan['status'], 'confidence_filtered')
        self.assertIn('2 BUY idea(s)', self.scanner.last_scan['reason'])
        self.assertIn('40/100', self.scanner.last_scan['reason'])
        self.assertIn('29.99/100', self.scanner.last_scan['reason'])

    def test_present_empty_or_vetoed_latest_run_does_not_fall_back_to_earlier_research(self):
        for snapshot in ([], [self._pick('VETO', confidence=75, actionable=False)]):
            with self.subTest(snapshot=snapshot):
                with closing(sqlite3.connect(self.db)) as conn, conn:
                    conn.execute('DELETE FROM recommendation_runs')
                self._run('2027-01-04T15:30:00Z', [self._pick('EARLIER')])
                self._run('2027-01-04T15:45:00Z', [], snapshot=snapshot)
                self.scanner.scan(self.now)
                self.assertEqual(self._scan_arguments()[0], [])
                self.assertEqual(self.scanner.last_scan['status'], 'research_filtered')
                evidence = self.scanner.last_scan['research_filter']
                self.assertTrue(evidence['run_present'])
                self.assertEqual(evidence['generated_at'], '2027-01-04T15:45:00+00:00')
                self.assertEqual(evidence['actionable_buy_count'], 0)
                if snapshot:
                    self.assertIn('not actionable', evidence['rejections']['VETO'])

    def test_absent_prior_and_future_runs_are_missing_current_research(self):
        self._run('2027-01-01T15:30:00Z', [self._pick('PRIOR')])
        self._run('2027-01-04T16:01:00Z', [self._pick('FUTURE')])
        self.scanner.scan(self.now)
        self.assertEqual(self.scanner.last_scan['status'], 'no_research')
        evidence = self.scanner.last_scan['research_filter']
        self.assertFalse(evidence['run_present'])
        self.assertIsNone(evidence['generated_at'])
        self.assertEqual(evidence['research_buy_count'], 0)

    def test_invalid_configured_floor_blocks_entries_but_keeps_held_price_checks(self):
        self._run()
        self.campaign.status.return_value = {'positions': [{'symbol': 'HELD'}]}
        for value in (float('nan'), float('inf'), True, -1, 101, 'invalid'):
            with self.subTest(value=value):
                self.agent.config.TOP_RECOMMENDATIONS_MIN_CONFIDENCE = value
                self.scanner.scan(self.now)
                entries, observations, _ = self._scan_arguments()
                self.assertEqual(entries, [])
                self.assertIn('HELD', observations)
                self.assertEqual(self.scanner.last_scan['status'], 'data_unavailable')
                json.dumps(self.scanner.last_scan, allow_nan=False)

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
