import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from config import Config
from intraday_alerts import IntradayCouncilAlerts
from trade_simulator import TradeSimulationEngine
import daily_digest_runner


class IntradayAlertsTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db = Path(self.folder.name) / 'test.db'
        self.now = datetime(2026, 10, 7, 17, 5, tzinfo=timezone.utc)  # 10:05 Pacific
        with sqlite3.connect(self.db) as conn:
            conn.execute('CREATE TABLE recommendation_runs (generated_at TEXT, payload_json TEXT)')
            conn.execute('INSERT INTO recommendation_runs VALUES (?, ?)',
                         (self.now.isoformat(), json.dumps({'recommendations': [{'symbol': 'ABC'}]})))
        self.config = SimpleNamespace(**{k: getattr(Config, k) for k in dir(Config) if k.isupper()})
        self.config.INTRADAY_COUNCIL_ALERTS_ENABLED = True
        self.result = dict(symbol='ABC', horizon='WEEK', council_action='BUY', action='BUY',
                           actionable=True, current_price=100, confidence=75, risk_reward=2,
                           exit_price=110, stop_loss=95)
        self.agent = SimpleNamespace(
            config=self.config, market_calendar=Mock(),
            portfolio_manager=SimpleNamespace(positions={}), manual_watchlist=[],
            data_provider=Mock(), notifications=Mock(),
            build_recommendation_universe=Mock(return_value=['ABC']),
            get_symbol_council_recommendation=Mock(side_effect=lambda *a: dict(self.result)))
        self.agent.market_calendar.get_session.return_value = {
            'is_trading_day': True, 'open': '09:30', 'close': '16:00'}
        self.agent.data_provider.get_intraday_data.side_effect = lambda *a, **kw: pd.DataFrame(
            {'Close': [self.result['current_price']]}, index=pd.DatetimeIndex([self.now - timedelta(minutes=1)]))
        self.agent.notifications.send_openclaw_whatsapp.return_value = True
        self.monitor = IntradayCouncilAlerts(self.agent, self.db, clock=lambda: self.now)

    def tearDown(self):
        self.folder.cleanup()

    def test_buy_after_nine_and_persistent_duplicate_suppression(self):
        self.assertEqual(self.monitor.scan()['sent'], 1)
        restarted = IntradayCouncilAlerts(self.agent, self.db, clock=lambda: self.now)
        self.assertEqual(restarted.scan()['sent'], 0)
        self.agent.notifications.send_openclaw_whatsapp.assert_called_once()

    def test_internal_screening_does_not_dispatch_a_published_paper_request(self):
        self.agent.recommendation_engine = SimpleNamespace(
            get_symbol_recommendation=Mock(side_effect=lambda *args: dict(self.result)))
        self.assertEqual(self.monitor.scan()['sent'], 1)
        self.agent.recommendation_engine.get_symbol_recommendation.assert_called()
        self.agent.get_symbol_council_recommendation.assert_not_called()

    def test_sell_reversal_bypasses_same_direction_cooldown(self):
        self.monitor.scan()
        self.result.update(council_action='SELL', action='SELL', actionable=False, exit_price=90, stop_loss=105)
        self.assertEqual(self.monitor.scan()['sent'], 1)
        body = self.agent.notifications.send_openclaw_whatsapp.call_args.args[0]
        self.assertIn('COUNCIL SELL', body)
        self.assertIn('bearish watch if unheld', body)

    def test_repeat_requires_cooldown_and_material_price_change(self):
        self.monitor.scan()
        self.result['current_price'] = 103
        self.assertEqual(self.monitor.scan()['sent'], 0)
        self.now += timedelta(minutes=61)
        self.result['current_price'] = 101
        self.assertEqual(self.monitor.scan()['sent'], 0)
        self.result['current_price'] = 103
        self.assertEqual(self.monitor.scan()['sent'], 1)

    def test_failed_delivery_can_retry(self):
        self.agent.notifications.send_openclaw_whatsapp.return_value = False
        self.assertEqual(self.monitor.scan()['sent'], 0)
        self.agent.notifications.send_openclaw_whatsapp.return_value = True
        self.assertEqual(self.monitor.scan()['sent'], 1)

    def test_stale_data_and_weak_signals_do_not_alert(self):
        self.agent.data_provider.get_intraday_data.side_effect = None
        self.agent.data_provider.get_intraday_data.return_value = pd.DataFrame(
            {'Close': [100]}, index=pd.DatetimeIndex([self.now - timedelta(minutes=20)]))
        self.assertEqual(self.monitor.scan()['skipped']['stale intraday data'], 1)
        self.agent.get_symbol_council_recommendation.assert_not_called()
        self.agent.data_provider.get_intraday_data.return_value.index = pd.DatetimeIndex([self.now])
        self.result['confidence'] = 25
        self.assertEqual(self.monitor.scan()['skipped']['confidence below floor'], 1)
        self.agent.notifications.send_openclaw_whatsapp.assert_not_called()

    def test_session_early_close_and_holidays(self):
        self.agent.market_calendar.get_session.return_value['close'] = '13:00'
        self.assertEqual(self.monitor.scan()['sent'], 0)
        self.now -= timedelta(minutes=35)  # 12:30 Eastern, before 12:45 cutoff
        self.assertEqual(self.monitor.scan()['sent'], 1)
        self.agent.market_calendar.get_session.return_value['is_trading_day'] = False
        self.assertEqual(self.monitor.scan()['sent'], 0)

    def test_afternoon_window_is_independent_of_host_timezone(self):
        self.now = datetime(2026, 10, 7, 19, 35, tzinfo=timezone.utc)  # 12:35 Pacific
        self.assertEqual(self.monitor.scan()['sent'], 1)
        self.now += timedelta(minutes=10)
        self.assertEqual(self.monitor.scan()['sent'], 0)

    def test_positions_and_prior_alerts_remain_in_refresh_pool(self):
        self.monitor.scan()
        self.agent.portfolio_manager.positions = {'HELD': object()}
        self.config.INTRADAY_COUNCIL_UNIVERSE_SIZE = 1
        self.assertEqual(self.monitor._symbols('2026-10-07'), ['HELD', 'ABC'])

    def test_missing_data_and_price_disagreement(self):
        self.agent.data_provider.get_intraday_data.side_effect = None
        self.agent.data_provider.get_intraday_data.return_value = pd.DataFrame()
        self.assertEqual(self.monitor.scan()['skipped']['no intraday data'], 1)
        self.agent.data_provider.get_intraday_data.return_value = pd.DataFrame(
            {'Close': [90]}, index=pd.DatetimeIndex([self.now]))
        self.assertEqual(self.monitor.scan()['skipped']['council price differs from fresh intraday price'], 1)

    def test_scan_crossing_close_does_not_send(self):
        self.now = datetime(2026, 10, 7, 19, 44, tzinfo=timezone.utc)
        def analyze(*a):
            self.now += timedelta(minutes=2)
            return dict(self.result)
        self.agent.get_symbol_council_recommendation.side_effect = analyze
        self.assertEqual(self.monitor.scan()['sent'], 0)
        self.agent.notifications.send_openclaw_whatsapp.assert_not_called()

    def test_midday_summary_does_not_backfill_but_eod_does(self):
        engine = TradeSimulationEngine.__new__(TradeSimulationEngine)
        engine.config = SimpleNamespace(SIMULATION_BACKFILL_ON_SUMMARY=True, SIMULATION_TOP_N=5,
                                        COUNCIL_RAG_ENABLED=False)
        engine.notifications = Mock()
        engine.build_eod_summary = Mock(return_value={'trade_count': 0, 'trades': []})
        with patch('trade_simulator.format_simulation_summary_message', return_value='summary'):
            engine.send_eod_summary_whatsapp(label='MIDDAY')
            self.assertFalse(engine.build_eod_summary.call_args.kwargs['backfill_missing'])
            engine.send_eod_summary_whatsapp(label='EOD')
            self.assertTrue(engine.build_eod_summary.call_args.kwargs['backfill_missing'])

    def test_overlapping_scan_is_skipped_and_lock_is_released(self):
        with sqlite3.connect(self.db) as conn:
            conn.execute('INSERT INTO intraday_council_scan_lock VALUES (1, ?, ?)',
                         ('other', (self.now + timedelta(minutes=5)).isoformat()))
        self.assertEqual(self.monitor.scan()['skipped']['scan already running'], 1)
        self.agent.notifications.send_openclaw_whatsapp.assert_not_called()
        self.now += timedelta(minutes=6)
        self.assertEqual(self.monitor.scan()['sent'], 1)
        with sqlite3.connect(self.db) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM intraday_council_scan_lock').fetchone()[0], 0)

    def test_council_runs_with_simulation_disabled_in_existing_command(self):
        self.config.SIMULATION_ENABLED = False
        self.config.SWING_CAMPAIGN_ENABLED = False
        with patch.object(daily_digest_runner, 'Config', return_value=self.config), \
             patch.object(daily_digest_runner, 'monitor_council_alerts_once', return_value=True) as council, \
             patch.object(daily_digest_runner, 'TradeSimulationEngine') as simulator:
            self.assertTrue(daily_digest_runner.monitor_entry_alerts_once())
            council.assert_called_once()
            simulator.assert_not_called()

    def test_daemon_registers_council_when_simulation_disabled(self):
        self.config.SIMULATION_ENABLED = False
        self.config.SWING_CAMPAIGN_ENABLED = False
        self.config.INTRADAY_PAPER_ENABLED = False
        self.config.DIVIDEND_PORTFOLIO_ENABLED = False
        with patch.object(daily_digest_runner, 'Config', return_value=self.config), \
             patch.object(daily_digest_runner, 'schedule_weekdays'), \
             patch.object(daily_digest_runner.schedule, 'every') as every, \
             patch.object(daily_digest_runner.schedule, 'run_pending', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                daily_digest_runner.run_daemon()
            every.return_value.minutes.do.assert_called_once_with(daily_digest_runner.monitor_entry_alerts_once)

    def test_standard_time_afternoon_and_invalid_buy_eligibility(self):
        self.now = datetime(2026, 11, 4, 18, 5, tzinfo=timezone.utc)  # 10:05 Pacific standard time
        self.result['actionable'] = False
        self.assertEqual(self.monitor.scan()['skipped']['BUY rejected by eligibility checks'], 1)
        self.result['actionable'] = True
        self.assertEqual(self.monitor.scan()['sent'], 1)


if __name__ == '__main__':
    unittest.main()
