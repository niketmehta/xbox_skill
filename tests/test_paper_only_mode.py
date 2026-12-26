"""Automatic paper decisions stay independent of replies and brokerage fills."""

from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from dividend_portfolio import DividendPortfolio
from dividend_runner import DividendPortfolioMonitor
from dividend_safety import DividendSafetyStore
from swing_campaign import SwingCampaign
from swing_runner import SwingCampaignMonitor


NOW = datetime(2026, 12, 28, 16, tzinfo=timezone.utc)
SOURCE = 'https://www.sec.gov/Archives/edgar/data/test/reviewed-report.htm'


class PaperOnlyModeTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        root = Path(self.folder.name)
        # Critical mode switches and risk limits are explicit. Environment and
        # Config defaults cannot silently turn this into a proposal-only test.
        self.config = SimpleNamespace(
            PAPER_PROPOSALS_ENABLED=False,
            OPENCLAW_ENABLED=True,
            BROKER_EXECUTION_ENABLED=False,
            AUTO_TRADE_ENABLED=False,
            CONFIRMED_HOLDINGS_ENABLED=False,
            CONFIRMED_HOLDINGS_DB_PATH=str(root / 'actual.db'),
            SWING_CAMPAIGN_DB_PATH=str(root / 'trading.db'),
            SWING_CAMPAIGN_ENABLED=True,
            SWING_CAMPAIGN_START_DATE='2026-12-21',
            SWING_CAMPAIGN_CAPITAL=25000,
            SWING_CAMPAIGN_RESERVE_PCT=.20,
            SWING_CAMPAIGN_MAX_POSITION=2500,
            SWING_CAMPAIGN_MAX_POSITIONS=20,
            SWING_CAMPAIGN_RISK_PER_TRADE_PCT=.0025,
            SWING_CAMPAIGN_MAX_OPEN_RISK_PCT=.02,
            SWING_CAMPAIGN_SECTOR_CAP_PCT=.25,
            SWING_CAMPAIGN_MAX_DRAWDOWN_PCT=.05,
            SWING_CAMPAIGN_COST_BPS=5,
            SWING_CAMPAIGN_MAX_DATA_AGE_MINUTES=5,
            SWING_CAMPAIGN_CANDIDATE_LIMIT=30,
            DIVIDEND_PORTFOLIO_DB_PATH=str(root / 'income.db'),
            DIVIDEND_PORTFOLIO_ENABLED=True,
            DIVIDEND_PORTFOLIO_AUTO_ALLOCATE=True,
            DIVIDEND_PORTFOLIO_START_DATE='2026-12-21',
            DIVIDEND_PORTFOLIO_CAPITAL=25000,
            DIVIDEND_PORTFOLIO_GOAL_MONTHLY=1000,
            DIVIDEND_SAFETY_REQUIRED=True,
            DIVIDEND_REQUIRE_VERIFIED_EVENT=True,
            DIVIDEND_REFERENCE_MAX_AGE_DAYS=30,
            DIVIDEND_MIN_COVERAGE=1.2,
            DIVIDEND_MAX_CORPORATE_LEVERAGE=4,
            DIVIDEND_MAX_REIT_LEVERAGE=6,
            DIVIDEND_MAX_BDC_LEVERAGE=1.25,
            DIVIDEND_FINANCIAL_MAX_AGE_DAYS=180,
            DIVIDEND_SAFETY_REVIEW_MAX_AGE_DAYS=30,
            DIVIDEND_COMBINED_REIT_BDC_CAP_PCT=.40,
            DIVIDEND_STOP_LOSS_PCT=.08,
            DIVIDEND_TRAILING_STOP_PCT=.08,
            DIVIDEND_PORTFOLIO_DRAWDOWN_PCT=.05,
        )
        self.now = NOW - timedelta(hours=1)
        self.clock = lambda: self.now
        self.trading = SwingCampaign(self.config.SWING_CAMPAIGN_DB_PATH,
                                     self.config, clock=self.clock)
        self.income = DividendPortfolio(self.config.DIVIDEND_PORTFOLIO_DB_PATH,
                                        self.config, clock=self.clock)
        self.now = NOW
        self.notifications = Mock()
        self.notifications.send_openclaw_whatsapp.return_value = True
        self.calendar = Mock()
        self.calendar.get_session.side_effect = self.session
        self.calendar.is_last_trading_day_of_month.return_value = False

        self.broker = self.start_patch('broker_integration.AlpacaBroker')
        self.approval = self.start_patch(
            'proposal_execution.PaperApprovalService.approve',
            side_effect=AssertionError('Automatic paper mode must not request approval'))
        self.actual_monitor = self.start_patch(
            'confirmed_holdings.ConfirmedHoldingsMonitor',
            side_effect=AssertionError('Paper decisions must not read actual holdings'))

    def start_patch(self, name, **options):
        operation = patch(name, **options)
        result = operation.start()
        self.addCleanup(operation.stop)
        return result

    @staticmethod
    def session(day):
        return {'is_trading_day': day.weekday() < 5 and day not in {
            date(2026, 12, 25), date(2027, 1, 1)},
            'open': '09:30', 'close': '16:00', 'source': 'test_exchange_calendar'}

    @staticmethod
    def daily(start, end):
        close = np.linspace(start, end, 220)
        return pd.DataFrame({'High': close + 1, 'Low': close - 1,
                             'Close': close, 'Volume': 1_000_000},
                            index=pd.bdate_range(end='2026-12-24', periods=220))

    def minutes(self, current=101.2, previous=100, at=None):
        return pd.DataFrame({'Close': [previous, current]}, index=pd.date_range(
            end=(at or self.now) - timedelta(minutes=1), periods=2, freq='min'))

    def assert_simulation_only(self):
        self.broker.assert_not_called()
        self.approval.assert_not_called()
        self.actual_monitor.assert_not_called()
        self.assertFalse(Path(self.config.CONFIRMED_HOLDINGS_DB_PATH).exists())

    def trading_monitor(self):
        research = Path(self.folder.name) / 'research.db'
        with closing(sqlite3.connect(research)) as conn, conn:
            conn.execute('CREATE TABLE recommendation_runs (generated_at TEXT,payload_json TEXT)')
            conn.execute('INSERT INTO recommendation_runs VALUES (?,?)', (
                (self.now - timedelta(minutes=30)).isoformat(),
                json.dumps({'recommendations': [{
                    'symbol': 'ABC', 'action': 'BUY', 'actionable': True,
                    'confidence': 75, 'council_score': 90, 'sector': 'Technology'}]})))
        self.stock = self.daily(70, 100)
        self.market = self.daily(90, 100)
        self.stock_price = 101.2
        self.trading_provider = Mock()
        self.trading_provider.get_daily_data.side_effect = lambda symbol, **kwargs: (
            self.market if symbol == 'SPY' else self.stock)
        self.trading_provider.get_intraday_data.side_effect = lambda *args, **kwargs: (
            self.minutes(self.stock_price))
        agent = SimpleNamespace(config=self.config, data_provider=self.trading_provider,
                                market_calendar=self.calendar,
                                recommendation_engine=SimpleNamespace(db_path=research),
                                swing_campaign=self.trading)
        return SwingCampaignMonitor(self.config, self.trading, agent,
                                    self.notifications, clock=self.clock)

    def dividend_monitor(self, passing_review=True, verified_event=True):
        provider = Mock()
        provider.get_intraday_data.side_effect = lambda *args, **kwargs: self.minutes(100)
        monitor = DividendPortfolioMonitor(self.config, self.income, provider,
                                           self.calendar, self.notifications, self.clock)
        monitor._reference = Mock(return_value={'as_of': '2026-12-27', 'stocks': {
            'O': {'regular_amount': .25, 'payments_per_year': 12,
                  'declared_at': '2026-12-01T15:00:00Z', 'source_url': SOURCE,
                  'ex_date_verified': verified_event,
                  'events': [{
                      'amount_per_share': .25, 'ex_date': '2026-12-30',
                      'pay_date': '2027-01-15', 'declared_at': '2026-12-01T15:00:00Z',
                      'source_url': SOURCE, 'kind': 'regular', 'currency': 'USD',
                      'payments_per_year': 12}]}}})
        if passing_review:
            check = monitor.safety.record_review('O', {
                'period_start': '2026-01-01', 'period_end': '2026-09-30',
                'published_at': '2026-10-28T12:00:00Z',
                'reviewed_at': '2026-12-25T12:00:00Z', 'source_url': SOURCE,
                'coverage': {'method': 'affo', 'numerator': 130,
                             'regular_dividends': 100, 'unit': 'USD',
                             'period_start': '2026-01-01', 'period_end': '2026-09-30'},
                'debt': {'metric': DividendSafetyStore.expected_debt_metric('O'),
                         'value': 3, 'as_of': '2026-09-30'},
                'valuation': {'acceptable': True,
                              'basis': 'Explicit valuation review of the supplied report',
                              'observed_at': '2026-12-25T12:00:00Z', 'source_url': SOURCE},
                'dividend_history': {'cut_or_suspension': False,
                                     'lookback_start': '2025-12-25',
                                     'lookback_end': '2026-12-25',
                                     'reviewed_at': '2026-12-25T12:00:00Z',
                                     'source_url': SOURCE},
            }, now=self.now)
            self.assertTrue(check['eligible'], check)
        return monitor, provider

    def test_trading_qualifying_buy_is_recorded_before_delivery_and_not_duplicated(self):
        monitor = self.trading_monitor()
        first = monitor.scan(deliver=False)
        self.assertEqual(len(first['positions']), 1)
        self.assertEqual(first['positions'][0]['symbol'], 'ABC')
        self.assertLess(first['cash'], 25000)
        self.assertGreater(first['scan_diagnostics']['paper_entries_recorded'], 0)
        self.assertFalse(first['scan_diagnostics']['proposals_only'])
        self.notifications.send_openclaw_whatsapp.assert_not_called()

        self.now += timedelta(minutes=1)
        again = monitor.scan(deliver=False)
        self.assertEqual(len(again['positions']), 1)
        self.assertEqual(again['cash'], first['cash'])
        with closing(sqlite3.connect(self.trading.db_path)) as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM campaign_trades').fetchone()[0], 1)
        self.assertEqual(self.income.status(self.now)['cash'], 25000)
        self.assert_simulation_only()

    def test_trading_stop_automatically_closes_paper_position_and_sends_sell_once(self):
        monitor = self.trading_monitor()
        monitor.scan(deliver=False)
        self.stock_price = 95
        self.now += timedelta(minutes=2)
        result = monitor.scan()
        self.assertEqual(result['positions'], [])
        self.assertEqual(len(result['closed_trades']), 1)
        self.assertLess(result['realized_pnl'], 0)
        sell_messages = [call.args[0] for call in self.notifications.send_openclaw_whatsapp.call_args_list
                         if 'SWING PAPER SELL: ABC' in call.args[0]]
        self.assertEqual(len(sell_messages), 1)
        self.assertIn('no brokerage order', sell_messages[0].lower())
        self.now += timedelta(minutes=1)
        monitor.scan()
        self.assertEqual(sum('SWING PAPER SELL: ABC' in call.args[0]
                             for call in self.notifications.send_openclaw_whatsapp.call_args_list), 1)
        self.assert_simulation_only()

    def test_trading_macro_downtrend_blocks_automatic_buy(self):
        monitor = self.trading_monitor()
        self.market = self.daily(110, 90)
        result = monitor.scan(deliver=False)
        self.assertEqual(result['positions'], [])
        self.assertEqual(result['cash'], 25000)
        self.assertIn('below', result['scan_diagnostics']['reason'])
        self.assert_simulation_only()

    def test_dividend_qualified_buy_needs_no_reply_or_delivery_and_is_not_duplicated(self):
        monitor, _ = self.dividend_monitor()
        first = monitor.scan(deliver=False)
        self.assertEqual(first['scan_errors'], [])
        self.assertTrue(first['automatic_purchases'])
        self.assertEqual(len(first['positions']), 1)
        self.assertEqual(first['positions'][0]['symbol'], 'O')
        self.assertEqual(first['positions'][0]['quantity'], 24)
        self.assertAlmostEqual(first['cash'], 22598.8)
        self.notifications.send_openclaw_whatsapp.assert_not_called()
        self.now += timedelta(minutes=1)
        again = monitor.scan(deliver=False)
        self.assertEqual(again['cash'], first['cash'])
        with closing(sqlite3.connect(self.income.db_path)) as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM dividend_trades WHERE side='BUY'").fetchone()[0], 1)
        self.assertEqual(self.trading.status(self.now)['cash'], 25000)
        self.assert_simulation_only()

    def test_dividend_unknown_financial_review_blocks_even_with_verified_payment(self):
        monitor, provider = self.dividend_monitor(passing_review=False)
        result = monitor.scan(deliver=False)
        self.assertEqual(result['positions'], [])
        self.assertEqual(result['cash'], 25000)
        self.assertEqual(result['safety_checks']['O']['status'], 'UNKNOWN')
        provider.get_intraday_data.assert_not_called()
        self.assert_simulation_only()

    def test_dividend_unverified_event_blocks_even_with_passing_financial_review(self):
        monitor, provider = self.dividend_monitor(verified_event=False)
        result = monitor.scan(deliver=False)
        self.assertTrue(result['safety_checks']['O']['eligible'])
        self.assertEqual(result['positions'], [])
        self.assertEqual(result['cash'], 25000)
        provider.get_intraday_data.assert_not_called()
        self.assert_simulation_only()

    def test_dividend_stale_quote_cannot_record_an_automatic_buy(self):
        monitor, provider = self.dividend_monitor()
        provider.get_intraday_data.side_effect = lambda *args, **kwargs: self.minutes(
            100, at=self.now - timedelta(minutes=6))
        result = monitor.scan(deliver=False)
        self.assertEqual(result['positions'], [])
        self.assertEqual(result['cash'], 25000)
        self.assertTrue(any(row.get('symbol') == 'O' for row in result['scan_errors']))
        self.assert_simulation_only()


if __name__ == '__main__':
    unittest.main()
