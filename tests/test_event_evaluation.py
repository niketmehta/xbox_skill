from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from event_evaluation import EventComparisonService
from swing_campaign import SwingCampaign


NOW = datetime(2027, 1, 4, 16, tzinfo=timezone.utc)


class EventComparisonTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        root = Path(self.folder.name)
        self.now = NOW
        self.config = SimpleNamespace(EVENT_EVALUATION_ENABLED=True, EVENT_RISK_ENABLED=True,
            EVENT_EVALUATION_DB_PATH=str(root/'baseline.db'), EVENT_EVALUATION_RESEARCH_DB_PATH=str(root/'research.db'),
            SWING_CAMPAIGN_DB_PATH=str(root/'active.db'), DIVIDEND_PORTFOLIO_DB_PATH=str(root/'income.db'),
            SWING_CAMPAIGN_ENABLED=True, SWING_CAMPAIGN_START_DATE='2027-01-04',
            OPENCLAW_ENABLED=True, SWING_CAMPAIGN_MAX_POSITION=2500)
        self.active = SwingCampaign(self.config.SWING_CAMPAIGN_DB_PATH, self.config, clock=lambda: self.now)
        self.provider = Mock()
        self.provider.get_daily_data.side_effect = lambda symbol, **kwargs: self.daily(90 if symbol == 'SPY' else 70, 100)
        self.provider.get_intraday_data.return_value = self.minutes()
        self.calendar = Mock()
        self.calendar.get_session.side_effect = lambda day: {
            'is_trading_day': day.weekday() < 5 and day.isoformat() != '2027-01-01',
            'open': '09:30', 'close': '16:00'}
        with closing(sqlite3.connect(self.config.EVENT_EVALUATION_RESEARCH_DB_PATH)) as conn, conn:
            conn.execute('CREATE TABLE recommendation_runs(generated_at TEXT,payload_json TEXT)')
            conn.execute('INSERT INTO recommendation_runs VALUES(?,?)', ((NOW-timedelta(minutes=30)).isoformat(),
                json.dumps({'recommendations': [{'symbol': 'ABC', 'action': 'BUY', 'actionable': True,
                    'confidence': 75, 'council_score': 90, 'sector': 'Technology'}]})))
        self.service = EventComparisonService(self.config, self.provider, self.calendar, lambda: self.now)

    @staticmethod
    def daily(start, end):
        close = np.linspace(start, end, 220)
        return pd.DataFrame({'High': close+1, 'Low': close-1, 'Close': close, 'Volume': 1_000_000},
                            index=pd.bdate_range(end='2026-12-31', periods=220))

    def minutes(self):
        return pd.DataFrame({'Close': [100, 101.2]},
                            index=pd.date_range(end=self.now-timedelta(minutes=1), periods=2, freq='min'))

    def test_status_is_read_only_without_initializing_sources_or_research_ledger(self):
        result = self.service.status()
        self.assertEqual(result['status'], 'not_started')
        self.assertFalse(Path(self.config.EVENT_EVALUATION_DB_PATH).exists())
        self.assertFalse(result['adds_user_capital'])
        self.provider.get_daily_data.assert_not_called()
        self.calendar.get_session.assert_not_called()

    def test_scan_runs_actual_baseline_scanner_without_event_gate_sends_or_active_writes(self):
        before = Path(self.config.SWING_CAMPAIGN_DB_PATH).read_bytes()
        with patch('notifications.NotificationService') as notifications, \
                patch('broker_integration.AlpacaBroker') as broker, \
                patch('event_risk.EventRiskService', side_effect=AssertionError('Baseline event gate must be disabled')):
            result = self.service.scan()
        self.assertEqual(result['status'], 'collecting')
        self.assertEqual(result['baseline']['trades'], 1)
        self.assertEqual(result['active']['trades'], 0)
        self.assertTrue(result['matched_start'])
        self.assertTrue(result['policy_match'])
        self.assertEqual(result['observations'], 1)
        self.assertFalse(result['event_filter_profitability_proven'])
        self.assertIn('not perfectly synchronized', result['basis'])
        self.assertFalse(self.service.scanner.agent.config.EVENT_RISK_ENABLED)
        self.assertFalse(self.service.scanner.agent.config.OPENCLAW_ENABLED)
        self.assertEqual(Path(self.config.SWING_CAMPAIGN_DB_PATH).read_bytes(), before)
        notifications.assert_not_called()
        broker.assert_not_called()
        self.assertFalse(Path(self.config.DIVIDEND_PORTFOLIO_DB_PATH).exists())

    def test_next_scan_does_not_duplicate_positions_and_restart_retains_comparison_evidence(self):
        self.service.scan()
        self.now += timedelta(minutes=1)
        self.provider.get_intraday_data.return_value = self.minutes()
        reopened = EventComparisonService(self.config, self.provider, self.calendar, lambda: self.now)
        result = reopened.scan()
        self.assertEqual(result['baseline']['trades'], 1)
        self.assertEqual(result['observations'], 2)

    def test_existing_active_position_is_reported_as_unmatched_start(self):
        self.active.process_scan([{'symbol': 'ABC', 'entry_price': 100, 'stop_loss': 96, 'target_price': 110,
                                  'sector': 'Technology', 'generated_at': (NOW-timedelta(minutes=30)).isoformat()}],
                                 {'ABC': {'price': 100, 'observed_at': NOW.isoformat()}}, now=NOW)
        result = self.service.scan()
        self.assertFalse(result['matched_start'])
        self.assertIsNone(result['equity_difference'])
        self.assertIn('not a matched comparison', result['comparison_warning'])

    def test_baseline_started_in_a_later_session_does_not_claim_matched_full_period(self):
        self.now += timedelta(days=1)
        result = self.service.scan()
        self.assertFalse(result['matched_start'])
        self.assertIsNone(result['equity_difference'])

    def test_baseline_uses_active_frozen_policy_even_if_environment_policy_has_changed(self):
        self.config.SWING_CAMPAIGN_MAX_POSITION = 999
        result = self.service.scan()
        self.assertEqual(result['baseline']['policy']['max_position'], 2500)
        self.assertTrue(result['policy_match'])

    def test_before_start_market_closed_unknown_session_and_disabled_do_not_create_research_book(self):
        cases = [('scheduled', NOW-timedelta(days=1), {'is_trading_day': True}),
                 ('market_closed', NOW, {'is_trading_day': False}),
                 ('calendar_unavailable', NOW, {'is_trading_day': True}),
                 ('outside_session', NOW+timedelta(hours=8), {'is_trading_day': True, 'open': '09:30', 'close': '16:00'})]
        for expected, now, session in cases:
            with self.subTest(expected=expected):
                self.now = now
                self.calendar.get_session.side_effect = None
                self.calendar.get_session.return_value = session
                self.assertEqual(self.service.scan()['scan_status'], expected)
                self.assertFalse(Path(self.config.EVENT_EVALUATION_DB_PATH).exists())
        self.config.EVENT_EVALUATION_ENABLED = False
        disabled = EventComparisonService(self.config, self.provider, self.calendar, lambda: NOW)
        self.assertEqual(disabled.scan()['scan_status'], 'disabled')

    def test_missing_prices_are_recorded_as_coverage_gaps_without_fabricated_trades(self):
        self.provider.get_intraday_data.return_value = pd.DataFrame()
        result = self.service.scan()
        self.assertEqual(result['baseline']['trades'], 0)
        self.assertIn('ABC', result['latest_scan']['observation_errors'])

    def test_active_missing_and_shared_ledger_paths_are_rejected_without_initializing_capital(self):
        self.config.SWING_CAMPAIGN_DB_PATH = str(Path(self.folder.name)/'missing.db')
        service = EventComparisonService(self.config, self.provider, self.calendar, lambda: NOW)
        self.assertEqual(service.scan()['scan_status'], 'active_unavailable')
        self.assertFalse(Path(self.config.EVENT_EVALUATION_DB_PATH).exists())
        self.config.EVENT_EVALUATION_DB_PATH = self.config.SWING_CAMPAIGN_DB_PATH
        with self.assertRaises(ValueError):
            EventComparisonService(self.config)


if __name__ == '__main__':
    unittest.main()
