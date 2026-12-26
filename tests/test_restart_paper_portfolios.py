from contextlib import closing
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from dividend_portfolio import DividendPortfolio
from scripts.restart_paper_portfolios import activation_environment, prepare_restart
from swing_campaign import SwingCampaign


NOW = datetime(2026, 12, 26, 5, 35, tzinfo=timezone.utc)
START = '2026-12-28'


class Calendar:
    def get_session(self, day):
        return {'date': day.isoformat(), 'is_trading_day': day.weekday() < 5,
                'open': '09:30:00', 'close': '16:00:00', 'source': 'test_exchange_calendar'}


class RestartPaperPortfolioTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.config = SimpleNamespace(SWING_CAMPAIGN_DB_PATH=str(self.directory/'old_swing.db'),
                                      DIVIDEND_PORTFOLIO_DB_PATH=str(self.directory/'old_dividend.db'),
                                      SWING_CAMPAIGN_START_DATE='2026-12-21',
                                      SWING_CAMPAIGN_ENABLED=True,
                                      SWING_CAMPAIGN_RISK_PER_TRADE_PCT=.003,
                                      DIVIDEND_PORTFOLIO_GOAL_MONTHLY=1000)
        self.swing = SwingCampaign(self.config.SWING_CAMPAIGN_DB_PATH, config=self.config, clock=lambda: NOW)
        self.dividend = DividendPortfolio(self.config.DIVIDEND_PORTFOLIO_DB_PATH, config=self.config, clock=lambda: NOW)
        self.dividend.record_paper_buy('JNJ', 9, 253.4, NOW, 'Supplied paper test quote', now=NOW)
        self.original_files = {path: path.read_bytes() for path in
                               (Path(self.config.SWING_CAMPAIGN_DB_PATH), Path(self.config.DIVIDEND_PORTFOLIO_DB_PATH))}

    def prepare(self, **options):
        return prepare_restart(self.config, START, now=NOW, calendar=Calendar(), **options)

    def assert_old_preserved(self):
        for path, content in self.original_files.items():
            self.assertEqual(path.read_bytes(), content)

    def test_new_books_begin_empty_and_old_holdings_history_remains_unchanged(self):
        result = self.prepare()
        for book in ('trading', 'dividend'):
            status = result['portfolios'][book]
            self.assertEqual((status['cash'], status['equity'], status['total_pnl'], status['positions']),
                             (25000, 25000, 0, []))
            self.assertEqual(status['start_date'], START)
            self.assertEqual(status['status'], 'scheduled')
        self.assertEqual(result['status'], 'prepared_not_activated')
        self.assertEqual(Path(result['new_ledgers']['trading']).name, 'swing_campaign_20261228.db')
        self.assertEqual(Path(result['new_ledgers']['dividend']).name, 'dividend_paper_20261228.db')
        self.assertEqual(result['env_changes']['SWING_CAMPAIGN_START_DATE'], START)
        self.assertEqual(result['env_changes']['DIVIDEND_PORTFOLIO_START_DATE'], START)
        self.assertEqual(result['env_changes']['SWING_CAMPAIGN_CAPITAL'], '25000.0')
        self.assertEqual(json.loads(Path(result['manifest_path']).read_text()), result)
        self.assert_old_preserved()

    def test_restart_preserves_the_frozen_trading_risk_policy_despite_env_drift(self):
        self.config.SWING_CAMPAIGN_RISK_PER_TRADE_PCT = .10
        result = self.prepare()
        with closing(sqlite3.connect(result['new_ledgers']['trading'])) as conn:
            policy = json.loads(conn.execute('SELECT policy_json FROM campaign_meta').fetchone()[0])
        self.assertEqual(policy['risk_per_trade_pct'], .003)
        self.assertEqual(policy['max_drawdown_pct'], .05)
        self.assertEqual(result['env_changes']['SWING_CAMPAIGN_RISK_PER_TRADE_PCT'], '0.003')
        self.assertEqual(result['env_changes']['SWING_CAMPAIGN_MAX_DRAWDOWN_PCT'], '0.05')
        self.assert_old_preserved()

    def test_activation_environment_roundtrips_through_fresh_config_and_both_ledgers(self):
        result = self.prepare()
        self.assertEqual(result['env_changes']['SWING_CAMPAIGN_MAX_DATA_AGE_MINUTES'], '5')
        self.assertEqual(result['env_changes']['SWING_CAMPAIGN_MAX_POSITIONS'], '20')
        environment = dict(os.environ)
        environment.update(result['env_changes'])
        environment.update(AUTO_TRADE_ENABLED='false', BROKER_EXECUTION_ENABLED='false',
                           OPENCLAW_ENABLED='false', MACRO_CONTEXT_ENABLED='false')
        root = str(Path(__file__).resolve().parents[1])
        environment['PYTHONPATH'] = root + os.pathsep + environment.get('PYTHONPATH', '')
        code = '''
import json
from config import Config
from swing_campaign import SwingCampaign
from dividend_portfolio import DividendPortfolio
config = Config()
trading = SwingCampaign(config.SWING_CAMPAIGN_DB_PATH, config=config)
dividend = DividendPortfolio(config.DIVIDEND_PORTFOLIO_DB_PATH, config=config)
print(json.dumps({
    'integer_types': [type(config.SWING_CAMPAIGN_MAX_POSITIONS).__name__,
                      type(config.SWING_CAMPAIGN_MAX_DATA_AGE_MINUTES).__name__],
    'trading_policy': trading.policy,
    'trading': trading.status(), 'dividend': dividend.status(),
}))
'''
        process = subprocess.run([sys.executable, '-c', code], env=environment,
                                 cwd=self.directory, capture_output=True, text=True, timeout=30)
        self.assertEqual(process.returncode, 0, process.stderr)
        reopened = json.loads(process.stdout)
        self.assertEqual(reopened['integer_types'], ['int', 'int'])
        self.assertEqual(reopened['trading_policy']['risk_per_trade_pct'], .003)
        for book in ('trading', 'dividend'):
            status = reopened[book]
            self.assertEqual((status['cash'], status['equity'], status['total_pnl'], status['positions']),
                             (25000, 25000, 0, []))
        self.assert_old_preserved()

    def test_existing_manifest_integer_strings_can_be_normalized_without_touching_files(self):
        result = self.prepare()
        result['env_changes']['SWING_CAMPAIGN_MAX_DATA_AGE_MINUTES'] = '5.0'
        result['env_changes']['SWING_CAMPAIGN_MAX_POSITIONS'] = '20.0'
        before = {path: Path(path).read_bytes() for path in result['new_ledgers'].values()}
        normalized = activation_environment(result['env_changes'])
        self.assertEqual(normalized['SWING_CAMPAIGN_MAX_DATA_AGE_MINUTES'], '5')
        self.assertEqual(normalized['SWING_CAMPAIGN_MAX_POSITIONS'], '20')
        self.assertEqual(result['env_changes']['SWING_CAMPAIGN_MAX_DATA_AGE_MINUTES'], '5.0')
        for path, content in before.items():
            self.assertEqual(Path(path).read_bytes(), content)
        self.assert_old_preserved()

    def test_nonintegral_frozen_data_age_cannot_produce_an_unloadable_manifest(self):
        path = Path(self.config.SWING_CAMPAIGN_DB_PATH)
        with closing(sqlite3.connect(path)) as conn, conn:
            policy = json.loads(conn.execute('SELECT policy_json FROM campaign_meta').fetchone()[0])
            policy['max_data_age_minutes'] = 5.5
            conn.execute('UPDATE campaign_meta SET policy_json=?', (json.dumps(policy, sort_keys=True),))
        self.original_files[path] = path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'SWING_CAMPAIGN_MAX_DATA_AGE_MINUTES must be an integer'):
            self.prepare()
        self.assertEqual(set(self.directory.iterdir()), set(self.original_files))
        self.assert_old_preserved()

    def test_no_existing_generation_can_be_overwritten(self):
        existing = self.directory/'dividend_paper_20261228.db'
        existing.write_bytes(b'preserve an existing generation')
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(existing.read_bytes(), b'preserve an existing generation')
        self.assertFalse((self.directory/'swing_campaign_20261228.db').exists())
        self.assertFalse((self.directory/'paper_restart_20261228.json').exists())
        self.assert_old_preserved()

    def test_second_run_rejects_prepared_files_and_does_not_reset_them(self):
        result = self.prepare()
        before = {path: Path(path).read_bytes() for path in result['new_ledgers'].values()}
        with self.assertRaises(FileExistsError):
            self.prepare()
        for path, content in before.items():
            self.assertEqual(Path(path).read_bytes(), content)
        self.assert_old_preserved()

    def test_failed_preparation_removes_only_new_reserved_files(self):
        with patch('scripts.restart_paper_portfolios.DividendPortfolio', side_effect=RuntimeError('construction failed')):
            with self.assertRaisesRegex(RuntimeError, 'construction failed'):
                self.prepare()
        self.assertEqual(set(self.directory.iterdir()), set(self.original_files))
        self.assert_old_preserved()

    def test_naive_clock_or_nonfuture_date_is_rejected_before_any_files(self):
        for now, start in ((NOW.replace(tzinfo=None), START), (NOW, '2026-12-25')):
            with self.subTest(now=now, start=start):
                with self.assertRaises(ValueError):
                    prepare_restart(self.config, start, now=now, calendar=Calendar())
        self.assertEqual(set(self.directory.iterdir()), set(self.original_files))

    def test_skipping_the_next_session_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'next confirmed exchange session'):
            prepare_restart(self.config, '2026-12-29', now=NOW, calendar=Calendar())
        self.assertEqual(set(self.directory.iterdir()), set(self.original_files))

    def test_guessed_or_incomplete_session_is_rejected(self):
        calendars = []
        fallback = Mock()
        fallback.get_session.return_value = {'date': START, 'is_trading_day': True,
                                            'source': 'fallback_us_equities_calendar'}
        calendars.append(fallback)
        incomplete = Mock()
        incomplete.get_session.side_effect = lambda day: {'date': day.isoformat(),
                                                          'is_trading_day': day.weekday() < 5,
                                                          'source': 'test_exchange_calendar'}
        calendars.append(incomplete)
        for calendar in calendars:
            with self.subTest(calendar=calendar):
                with self.assertRaises(ValueError):
                    prepare_restart(self.config, START, now=NOW, calendar=calendar)
        self.assertEqual(set(self.directory.iterdir()), set(self.original_files))

    def test_preparation_has_no_delivery_broker_or_environment_side_effects(self):
        before = dict(vars(self.config))
        with patch('notifications.NotificationService') as notifications, \
                patch('broker_integration.AlpacaBroker') as broker, \
                patch('dotenv.set_key') as environment:
            self.prepare()
        self.assertEqual(vars(self.config), before)
        notifications.assert_not_called()
        broker.assert_not_called()
        environment.assert_not_called()


if __name__ == '__main__':
    unittest.main()
