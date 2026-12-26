"""End-to-end paper approval boundaries with real isolated SQLite ledgers."""

from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd

import app
from config import Config
from confirmed_holdings import ConfirmedHoldingsMonitor
from dividend_portfolio import DividendPortfolio
from dividend_safety import DividendSafetyStore
from proposal_execution import PaperApprovalService
from swing_campaign import SwingCampaign
from trade_proposals import PaperProposalStore


NOW = datetime(2026, 12, 28, 16, tzinfo=timezone.utc)


def sourced_income_review():
    source = 'https://www.sec.gov/Archives/edgar/data/test/reviewed-financial-report.htm'
    return {
        'period_start': '2026-01-01', 'period_end': '2026-09-30',
        'published_at': '2026-10-28T12:00:00Z', 'reviewed_at': '2026-12-25T12:00:00Z',
        'source_url': source,
        'coverage': {'method': 'affo', 'numerator': 130, 'regular_dividends': 100,
                     'unit': 'USD', 'period_start': '2026-01-01', 'period_end': '2026-09-30'},
        'debt': {'metric': DividendSafetyStore.expected_debt_metric('O'), 'value': 3,
                 'as_of': '2026-09-30'},
        'valuation': {'acceptable': True, 'basis': 'Explicit valuation review using the supplied financial report',
                      'observed_at': '2026-12-25T12:00:00Z', 'source_url': source},
        'dividend_history': {'cut_or_suspension': False, 'lookback_start': '2025-12-25',
                             'lookback_end': '2026-12-25', 'reviewed_at': '2026-12-25T12:00:00Z',
                             'source_url': source},
    }


class ApprovalExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.config = SimpleNamespace(**{key: getattr(Config, key) for key in dir(Config) if key.isupper()})
        self.config.SWING_CAMPAIGN_DB_PATH = str(root / 'trading.db')
        self.config.DIVIDEND_PORTFOLIO_DB_PATH = str(root / 'income.db')
        self.config.CONFIRMED_HOLDINGS_DB_PATH = str(root / 'actual.db')
        self.config.SWING_CAMPAIGN_START_DATE = self.config.DIVIDEND_PORTFOLIO_START_DATE = '2026-12-21'
        self.config.SWING_CAMPAIGN_ENABLED = self.config.DIVIDEND_PORTFOLIO_ENABLED = True
        self.config.PAPER_PROPOSALS_ENABLED = True
        self.config.CONFIRMED_HOLDINGS_ENABLED = True
        self.config.OPENCLAW_ENABLED = False
        self.now = NOW
        self.trading = SwingCampaign(self.config.SWING_CAMPAIGN_DB_PATH, self.config, clock=lambda: self.now)
        self.income = DividendPortfolio(self.config.DIVIDEND_PORTFOLIO_DB_PATH, self.config, clock=lambda: self.now)
        self.stores = {book: PaperProposalStore(path, self.config, clock=lambda: self.now)
                       for book, path in (('trading', self.config.SWING_CAMPAIGN_DB_PATH),
                                          ('dividend', self.config.DIVIDEND_PORTFOLIO_DB_PATH))}
        self.provider = Mock()
        self.provider.get_intraday_data.return_value = self.minutes()
        self.calendar = Mock()
        self.calendar.get_session.return_value = {'is_trading_day': True, 'open': '09:30',
                                                   'close': '16:00', 'source': 'test_exchange_calendar'}
        self.service = PaperApprovalService(self.config, self.provider, self.calendar, clock=lambda: self.now)
        self.reference_patch = patch('dividend_runner.DividendPortfolioMonitor._import_reference',
                                     return_value=({'O'}, '2026-12-25', 3))
        self.reference = self.reference_patch.start()
        self.addCleanup(self.reference_patch.stop)
        self.broker_patch = patch('broker_integration.AlpacaBroker')
        self.broker = self.broker_patch.start()
        self.addCleanup(self.broker_patch.stop)

    def minutes(self, price=100, completed_at=NOW):
        return pd.DataFrame({'Close': [price]},
                            index=pd.DatetimeIndex([completed_at - timedelta(minutes=1)]))

    def proposal(self, book='dividend', delivered=True):
        candidate = {'symbol': 'AAPL', 'entry_price': 100, 'stop_loss': 95,
                     'target_price': 112.5, 'sector': 'Technology', 'strategy': 'trend_pullback',
                     'generated_at': (NOW-timedelta(minutes=2)).isoformat(), 'confidence': 75}
        proposal = self.stores[book].create(book, 'O' if book == 'dividend' else 'AAPL', 10, 100,
                                            NOW + timedelta(minutes=15),
                                            stop_loss=None if book == 'dividend' else 95,
                                            target_price=None if book == 'dividend' else 112.5,
                                            evidence={'candidate': candidate}, reason='Sourced test proposal')
        if delivered:
            proposal = self.stores[book].mark_delivered(proposal['id'])
        return proposal

    def pass_income_review(self):
        result = DividendSafetyStore(self.config.DIVIDEND_PORTFOLIO_DB_PATH, self.config).record_review(
            'O', sourced_income_review(), now=NOW)
        self.assertTrue(result['eligible'], result)

    def assert_income_untouched(self):
        state = self.income.status(now=self.now)
        self.assertEqual(state['cash'], 25000)
        self.assertEqual(state['positions'], [])
        with closing(sqlite3.connect(self.config.DIVIDEND_PORTFOLIO_DB_PATH)) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM dividend_trades').fetchone()[0], 0)

    def test_delivery_alone_never_opens_a_position_and_undelivered_needs_acknowledgement(self):
        proposal = self.proposal(delivered=False)
        self.pass_income_review()
        self.assert_income_untouched()
        with self.assertRaisesRegex(ValueError, 'acknowledgement'):
            self.service.approve('dividend', proposal['id'])
        self.assert_income_untouched()
        self.provider.get_intraday_data.assert_not_called()
        # Explicit dashboard acknowledgement counts as the owner receiving it.
        result = self.service.approve('dividend', proposal['id'], acknowledge_proposal=True)
        self.assertEqual(result['proposal']['status'], 'FILLED')
        self.assertEqual(result['portfolio']['positions'][0]['quantity'], 10)
        self.assertAlmostEqual(result['portfolio']['cash'], 23999.5)
        self.assertFalse(Path(self.config.CONFIRMED_HOLDINGS_DB_PATH).exists())
        self.broker.assert_not_called()

    def test_unknown_dividend_review_blocks_even_after_message_delivery(self):
        proposal = self.proposal()
        with self.assertRaisesRegex(ValueError, 'safety review does not pass'):
            self.service.approve('dividend', proposal['id'], acknowledge_proposal=True)
        self.assert_income_untouched()
        self.assertEqual(self.stores['dividend'].get(proposal['id'])['status'], 'OPEN')
        self.reference.assert_not_called()

    def test_disabled_book_or_proposals_feature_cannot_open_an_existing_proposal(self):
        proposal = self.proposal()
        for setting in ('DIVIDEND_PORTFOLIO_ENABLED', 'PAPER_PROPOSALS_ENABLED'):
            with self.subTest(setting=setting):
                setattr(self.config, setting, False)
                with self.assertRaisesRegex(ValueError, 'not accepting'):
                    self.service.approve('dividend', proposal['id'], acknowledge_proposal=True)
                self.assert_income_untouched()
                setattr(self.config, setting, True)
        self.provider.get_intraday_data.assert_not_called()

    def test_expired_proposal_cannot_fetch_a_price_or_record_a_fill(self):
        proposal = self.proposal()
        self.now += timedelta(minutes=15)
        with self.assertRaisesRegex(ValueError, 'EXPIRED'):
            self.service.approve('dividend', proposal['id'], acknowledge_proposal=True)
        self.assert_income_untouched()
        self.provider.get_intraday_data.assert_not_called()

    def test_missing_stale_future_or_expensive_prices_never_spend_cash(self):
        proposal = self.proposal()
        self.pass_income_review()
        for frame in (pd.DataFrame(), self.minutes(completed_at=NOW-timedelta(minutes=6)),
                      self.minutes(completed_at=NOW+timedelta(minutes=2)), self.minutes(price=101)):
            with self.subTest(frame=frame):
                self.provider.get_intraday_data.return_value = frame
                with self.assertRaises(ValueError):
                    self.service.approve('dividend', proposal['id'], acknowledge_proposal=True)
                self.assert_income_untouched()
                self.assertEqual(self.stores['dividend'].get(proposal['id'])['status'], 'OPEN')

    def test_closed_or_unconfirmed_session_blocks_approval(self):
        proposal = self.proposal()
        for session in ({'is_trading_day': False}, {'is_trading_day': True, 'open': '09:30',
                        'close': '16:00', 'source': 'fallback_us_equities_calendar'}):
            with self.subTest(session=session):
                self.calendar.get_session.return_value = session
                with self.assertRaisesRegex(ValueError, 'confirmed regular'):
                    self.service.approve('dividend', proposal['id'], acknowledge_proposal=True)
                self.assert_income_untouched()
        self.provider.get_intraday_data.assert_not_called()

    def test_reference_and_allocation_still_apply_after_safety_passes(self):
        proposal = self.proposal()
        self.pass_income_review()
        self.reference.return_value = (set(), '2026-12-25', 3)
        with self.assertRaisesRegex(ValueError, 'rate or upcoming payment'):
            self.service.approve('dividend', proposal['id'], acknowledge_proposal=True)
        self.assert_income_untouched()

    def test_idempotent_retry_and_crash_reconciliation_never_buy_twice(self):
        proposal = self.proposal()
        self.pass_income_review()
        with patch.object(PaperProposalStore, 'complete', side_effect=RuntimeError('simulated interruption after ledger commit')):
            with self.assertRaisesRegex(RuntimeError, 'interruption'):
                self.service.approve('dividend', proposal['id'], acknowledge_proposal=True)
        self.assertEqual(self.stores['dividend'].get(proposal['id'])['status'], 'EXECUTING')
        first_cash = self.income.status(now=NOW)['cash']
        result = self.service.approve('dividend', proposal['id'], acknowledge_proposal=True)
        self.assertTrue(result['already_recorded'])
        self.assertEqual(result['proposal']['status'], 'FILLED')
        self.assertEqual(result['portfolio']['cash'], first_cash)
        self.assertEqual(result['portfolio']['positions'][0]['quantity'], 10)
        self.assertTrue(self.service.approve('dividend', proposal['id'], acknowledge_proposal=True)['already_recorded'])
        self.broker.assert_not_called()

    def test_trading_approval_rechecks_entry_and_reuses_real_cash_and_risk_limits(self):
        proposal = self.proposal('trading')
        daily = pd.DataFrame({'Close': [100], 'sma200': [90]})
        observation = {'price': 100, 'observed_at': NOW.isoformat()}
        with patch('swing_scanner.SwingCampaignScanner._daily', return_value=daily), \
                patch('swing_scanner.SwingCampaignScanner._fresh_observation', return_value=(observation, 99)), \
                patch('swing_scanner.SwingCampaignScanner._entry', return_value=({}, None)) as entry:
            result = self.service.approve('trading', proposal['id'], acknowledge_proposal=True)
        self.assertTrue(result['paper_only'])
        self.assertEqual(result['portfolio']['positions'][0]['quantity'], 10)
        self.assertAlmostEqual(result['portfolio']['cash'], 23999.5)
        self.assertEqual(entry.call_count, 1)
        self.assert_income_untouched()
        self.broker.assert_not_called()

    def test_api_requires_explicit_paper_acknowledgement_and_blocks_cross_origin_actions(self):
        proposal = self.proposal()
        client = app.app.test_client()
        with patch.object(app, 'Config', return_value=self.config), \
                patch('proposal_execution.PaperApprovalService') as service:
            for payload in ({}, {'acknowledge_proposal': False}, {'acknowledge_proposal': 'true'}):
                self.assertEqual(client.post('/api/paper-proposals/dividend/'+proposal['id']+'/approve', json=payload).status_code, 400)
            self.assertEqual(client.post('/api/paper-proposals/dividend/'+proposal['id']+'/approve',
                                         json={'acknowledge_proposal': True},
                                         headers={'Origin': 'https://unrelated.example'}).status_code, 400)
            service.assert_not_called()

    def test_paper_api_does_not_create_actual_holdings_and_actual_api_requires_confirmed_fill(self):
        proposal = self.proposal()
        self.pass_income_review()
        client = app.app.test_client()
        with patch.object(app, 'Config', return_value=self.config), \
                patch('proposal_execution.PaperApprovalService', return_value=self.service):
            response = client.post('/api/paper-proposals/dividend/'+proposal['id']+'/approve',
                                   json={'acknowledge_proposal': True})
            self.assertEqual(response.status_code, 200, response.data)
            self.assertFalse(Path(self.config.CONFIRMED_HOLDINGS_DB_PATH).exists())
            payload = {'book': 'dividend', 'proposal_id': proposal['id'], 'quantity': 9,
                       'entry_price': 100.5, 'entry_at': NOW.isoformat()}
            self.assertEqual(client.post('/api/confirmed-holdings/buy', json=payload).status_code, 400)
            self.assertEqual(client.post('/api/confirmed-holdings/sell', json={'book': 'dividend'}).status_code, 400)
            self.assertFalse(Path(self.config.CONFIRMED_HOLDINGS_DB_PATH).exists())
        self.assertEqual(self.income.status(now=NOW)['positions'][0]['quantity'], 10)

    def test_actual_confirmation_records_users_different_fill_without_changing_paper_holdings(self):
        proposal = self.proposal()
        self.pass_income_review()
        self.service.approve('dividend', proposal['id'], acknowledge_proposal=True)
        actual = ConfirmedHoldingsMonitor(config=self.config, clock=lambda: NOW)
        client = app.app.test_client()
        with patch.object(app, 'Config', return_value=self.config), \
                patch('confirmed_holdings.ConfirmedHoldingsMonitor', return_value=actual):
            response = client.post('/api/confirmed-holdings/buy', json={
                'book': 'dividend', 'proposal_id': proposal['id'], 'quantity': 9,
                'entry_price': 100.5, 'entry_at': NOW.isoformat(), 'confirmed_actual_fill': True,
            })
            self.assertEqual(response.status_code, 200, response.data)
        position = actual.status()['positions'][0]
        self.assertEqual(position['quantity'], 9)
        self.assertEqual(position['entry_price'], 100.5)
        self.assertEqual(self.income.status(now=NOW)['positions'][0]['quantity'], 10)
        self.assertAlmostEqual(self.income.status(now=NOW)['cash'], 23999.5)
        self.broker.assert_not_called()


if __name__ == '__main__':
    unittest.main()
