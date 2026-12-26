"""Dividend monitor integration: missing evidence waits, risk precedes buys."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from config import Config
from confirmed_holdings import ConfirmedHoldingsMonitor
from dividend_portfolio import CANDIDATES, DividendPortfolio
from dividend_runner import DividendPortfolioMonitor
from dividend_safety import DividendSafetyStore
from trade_proposals import PaperProposalStore


NOW = datetime(2026, 12, 28, 16, tzinfo=timezone.utc)
SOURCE = 'https://www.sec.gov/Archives/edgar/data/test/reviewed-financial-report.htm'


def reviewed_affo():
    return {
        'period_start': '2026-01-01', 'period_end': '2026-09-30',
        'published_at': '2026-10-28T12:00:00Z', 'reviewed_at': '2026-12-26T12:00:00Z',
        'source_url': SOURCE,
        'coverage': {'method': 'affo', 'numerator': 130, 'regular_dividends': 100,
                     'unit': 'USD', 'period_start': '2026-01-01', 'period_end': '2026-09-30'},
        'debt': {'metric': DividendSafetyStore.expected_debt_metric('O'), 'value': 3, 'as_of': '2026-09-30'},
        'valuation': {'acceptable': True, 'basis': 'Explicit source-reviewed valuation',
                      'observed_at': '2026-12-26T12:00:00Z', 'source_url': SOURCE},
        'dividend_history': {'cut_or_suspension': False, 'lookback_start': '2025-12-26',
                             'lookback_end': '2026-12-26', 'reviewed_at': '2026-12-26T12:00:00Z',
                             'source_url': SOURCE},
    }


class DividendSafetyMonitorTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)
        self.config = SimpleNamespace(**{key: getattr(Config, key) for key in dir(Config) if key.isupper()})
        self.config.DIVIDEND_PORTFOLIO_DB_PATH = str(Path(self.temp.name) / 'income.db')
        self.config.SWING_CAMPAIGN_DB_PATH = str(Path(self.temp.name) / 'trading.db')
        self.config.CONFIRMED_HOLDINGS_DB_PATH = str(Path(self.temp.name) / 'actual.db')
        self.config.DIVIDEND_PORTFOLIO_START_DATE = '2026-12-21'
        self.config.DIVIDEND_PORTFOLIO_ENABLED = self.config.DIVIDEND_PORTFOLIO_AUTO_ALLOCATE = True
        self.config.PAPER_PROPOSALS_ENABLED = self.config.DIVIDEND_SAFETY_REQUIRED = True
        self.config.DIVIDEND_REQUIRE_VERIFIED_EVENT = self.config.OPENCLAW_ENABLED = True
        self.now = NOW - timedelta(minutes=5)
        self.portfolio = DividendPortfolio(self.config.DIVIDEND_PORTFOLIO_DB_PATH, self.config, clock=lambda: self.now)
        self.now = NOW
        self.provider = Mock()
        self.provider.get_intraday_data.return_value = self.minutes(100)
        self.calendar = Mock()
        self.calendar.get_session.side_effect = lambda day: {'date': day.isoformat(), 'is_trading_day': day.weekday() < 5,
            'open': '09:30', 'close': '16:00', 'source': 'test_exchange_calendar'}
        self.calendar.is_last_trading_day_of_month.return_value = False
        self.notifications = Mock()
        self.notifications.send_openclaw_whatsapp.return_value = True
        self.monitor = DividendPortfolioMonitor(self.config, self.portfolio, self.provider,
            self.calendar, self.notifications, clock=lambda: self.now)
        event = {'amount_per_share': .27, 'payments_per_year': 12, 'ex_date': '2027-01-08',
                 'pay_date': '2027-01-15', 'declared_at': '2026-12-26T12:00:00Z', 'source_url': SOURCE,
                 'kind': 'regular', 'currency': 'USD', 'tax_character': 'unclassified'}
        self.reference = {'as_of': '2026-12-26', 'stocks': {'O': {
            'regular_amount': .27, 'payments_per_year': 12, 'declared_at': event['declared_at'],
            'source_url': SOURCE, 'ex_date_verified': True, 'events': [event]}}}
        self.monitor._reference = Mock(side_effect=lambda: deepcopy(self.reference))

    def minutes(self, price):
        return pd.DataFrame({'Close': [price]}, index=pd.DatetimeIndex([self.now-timedelta(minutes=1)]))

    def proposals(self):
        return PaperProposalStore(self.portfolio.db_path, self.config, clock=lambda: self.now).list(book='dividend')

    def reviewed(self):
        self.assertTrue(self.monitor.safety.record_review('O', reviewed_affo(), now=self.now)['eligible'])

    def outbox(self):
        with self.monitor._connection() as conn:
            return conn.execute('SELECT event_key,body,delivered_at FROM dividend_monitor_outbox ORDER BY event_key').fetchall()

    def buy_held_position(self):
        stamp = NOW - timedelta(minutes=2)
        self.portfolio.record_paper_buy('O', 10, 100, stamp, 'Supplied paper price', now=stamp)

    def test_unknown_financial_reviews_keep_cash_without_quotes_or_proposals(self):
        state = self.monitor.scan(deliver=False)
        self.assertEqual(state['cash'], 25000)
        self.assertEqual(state['positions'], [])
        self.assertEqual(state['safety_checks']['O']['status'], 'UNKNOWN')
        self.assertIn('O', state['cash_waiting_reasons'])
        self.assertEqual(self.proposals(), [])
        self.provider.get_intraday_data.assert_not_called()

    def test_passing_review_and_future_verified_event_deliver_proposal_without_fill(self):
        self.reviewed()
        state = self.monitor.scan()
        proposals = self.proposals()
        self.assertEqual(len(proposals), 1)
        self.assertEqual(proposals[0]['status'], 'OPEN')
        self.assertEqual(proposals[0]['symbol'], 'O')
        self.assertEqual(state['cash'], 25000)
        self.assertEqual(state['positions'], [])
        self.assertTrue(any('PAPER BUY PROPOSAL' in call.args[0] for call in self.notifications.send_openclaw_whatsapp.call_args_list))
        with self.monitor._connection() as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM dividend_trades').fetchone()[0], 0)

    def test_ex_date_today_cannot_establish_new_buyer_eligibility(self):
        self.reviewed()
        self.reference['stocks']['O']['events'][0]['ex_date'] = NOW.date().isoformat()
        state = self.monitor.scan(deliver=False)
        self.assertEqual(state['cash'], 25000)
        self.assertEqual(self.proposals(), [])
        self.provider.get_intraday_data.assert_not_called()

    def test_verified_cut_blocks_safety_and_queues_sell_review_without_buying(self):
        self.reviewed()
        self.monitor._import_reference(NOW, [])
        self.reference['stocks']['O'].update(regular_amount=.20, declared_at='2026-12-28T15:30:00Z')
        state = self.monitor.scan(deliver=False)
        self.assertEqual(self.monitor.safety.evaluate('O', now=NOW)['status'], 'BLOCKED')
        self.assertFalse(state['safety_checks']['O']['eligible'])
        self.assertEqual(state['cash'], 25000)
        self.assertEqual(self.proposals(), [])
        self.assertTrue(any(key.startswith('cut:O:') and 'SELL REVIEW' in body for key,body,_ in self.outbox()))

    def test_price_loss_alert_does_not_sell_a_paper_holding_automatically(self):
        self.buy_held_position()
        self.provider.get_intraday_data.return_value = self.minutes(91.9)
        state = self.monitor.scan(deliver=False)
        self.assertEqual(state['positions'][0]['quantity'], 10)
        self.assertEqual(state['realized_pnl'], 0)
        alerts = [(key,body) for key,body,_ in self.outbox() if key.startswith('price-sell:')]
        self.assertEqual(len(alerts), 1)
        self.assertIn('SELL SIGNAL', alerts[0][1])
        self.assertIn('No paper sale or brokerage order was placed', alerts[0][1])
        with self.monitor._connection() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM dividend_trades WHERE side='SELL'").fetchone()[0], 0)

    def test_completed_paper_sale_receipt_does_not_tell_user_to_hold_sold_shares(self):
        self.buy_held_position()
        stamp = NOW-timedelta(minutes=1)
        self.portfolio.record_paper_sell('O', 10, 101, stamp, 'Supplied paper exit price', now=stamp)
        self.monitor._synchronize_events(NOW)
        receipts = [body for _,body,_ in self.outbox() if 'DIVIDEND PAPER SELL:' in body]
        self.assertEqual(len(receipts), 1)
        self.assertIn('PAPER SELL RECORDED', receipts[0])
        self.assertNotIn('Hold for income', receipts[0])
        self.assertNotIn('BUY RECORDED', receipts[0])

    def test_risk_backlog_is_delivered_before_pending_buy_proposals(self):
        store = PaperProposalStore(self.portfolio.db_path, self.config, clock=lambda: self.now)
        proposal = store.create('dividend', 'O', 10, 100, NOW+timedelta(minutes=15), reason='Reviewed test candidate')
        self.monitor._queue('week:test', 'WEEKLY UPDATE', NOW-timedelta(minutes=1))
        for number in range(6):
            self.monitor._queue(f'price-sell:TEST{number}:1', f'SELL SIGNAL: TEST{number}', NOW)
        self.monitor._deliver(NOW)
        self.assertEqual(store.get(proposal['id'])['status'], 'PENDING_DELIVERY')
        first = self.notifications.send_openclaw_whatsapp.call_args_list
        self.assertEqual(len(first), 1)
        self.assertIn('SELL SIGNAL', first[0].args[0])
        self.assertNotIn('PAPER BUY PROPOSAL', first[0].args[0])
        self.monitor._deliver(NOW)
        calls = [call.args[0] for call in self.notifications.send_openclaw_whatsapp.call_args_list]
        self.assertEqual(len(calls), 3)
        self.assertIn('SELL SIGNAL', calls[1])
        self.assertIn('PAPER BUY PROPOSAL', calls[2])
        self.assertEqual(store.get(proposal['id'])['status'], 'OPEN')

    def test_outstanding_proposal_budgets_never_exceed_cash_across_all_candidates(self):
        item = deepcopy(self.reference['stocks']['O'])
        self.reference['stocks'] = {symbol: deepcopy(item) for symbol in CANDIDATES}
        passing = {'status': 'PASS', 'eligible': True, 'review_id': 1, 'reasons': []}
        with patch.object(self.monitor.safety, 'evaluate', return_value=passing):
            state = self.monitor.scan(deliver=False)
            first = self.proposals()
            self.assertGreater(len(first), 1)
            self.assertLessEqual(sum(row['budget'] for row in first), 25000)
            self.monitor.scan(deliver=False)
        repeated = self.proposals()
        self.assertEqual({row['id'] for row in first}, {row['id'] for row in repeated})
        self.assertLessEqual(sum(row['budget'] for row in repeated), state['cash'])
        self.assertEqual(state['cash'], 25000)
        self.assertEqual(state['positions'], [])
        with self.monitor._connection() as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM dividend_trades').fetchone()[0], 0)

    def test_confirmed_actual_spending_caps_new_proposals_and_skips_actual_holdings(self):
        item = deepcopy(self.reference['stocks']['O'])
        self.reference['stocks'] = {symbol: deepcopy(item) for symbol in CANDIDATES}
        actual = ConfirmedHoldingsMonitor(config=self.config, clock=lambda: self.now)
        actual.record_buy(book='dividend', proposal_id='already-executed-vz', symbol='VZ',
                          quantity=200, entry_price=100, entry_at=(NOW-timedelta(minutes=1)).isoformat())
        actual_cash = actual.status()['books']['dividend']['cash']
        self.assertEqual(actual_cash, 5000)
        passing = {'status': 'PASS', 'eligible': True, 'review_id': 1, 'reasons': []}
        with patch.object(self.monitor.safety, 'evaluate', return_value=passing), \
                patch('confirmed_holdings.ConfirmedHoldingsMonitor', return_value=actual):
            state = self.monitor.scan(deliver=False)
        proposals = self.proposals()
        self.assertGreater(len(proposals), 0)
        self.assertNotIn('VZ', [row['symbol'] for row in proposals])
        self.assertLessEqual(sum(row['budget'] for row in proposals), actual_cash)
        self.assertEqual(state['positions'], [])
        self.assertEqual(state['cash'], 25000)
        self.assertEqual(actual.status()['positions'][0]['quantity'], 200)


if __name__ == '__main__':
    unittest.main()
