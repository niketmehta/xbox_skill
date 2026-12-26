"""Paper-only API never asks for, reads or records brokerage confirmations."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import app
from config import Config
from dividend_portfolio import DividendPortfolio
from portfolio_actions import enrich_trading_status
from swing_campaign import SwingCampaign
from trade_proposals import PaperProposalStore


NOW = datetime(2026, 12, 28, 16, tzinfo=timezone.utc)


class PaperOnlyApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.config = SimpleNamespace(**{key: getattr(Config, key) for key in dir(Config) if key.isupper()})
        self.config.SWING_CAMPAIGN_DB_PATH = str(root / 'trading.db')
        self.config.DIVIDEND_PORTFOLIO_DB_PATH = str(root / 'dividend.db')
        self.config.CONFIRMED_HOLDINGS_DB_PATH = str(root / 'actual.db')
        self.config.PAPER_PROPOSALS_ENABLED = self.config.CONFIRMED_HOLDINGS_ENABLED = False
        self.config.SWING_CAMPAIGN_ENABLED = self.config.DIVIDEND_PORTFOLIO_ENABLED = True
        self.config.DIVIDEND_PORTFOLIO_AUTO_ALLOCATE = True
        self.config.SWING_CAMPAIGN_START_DATE = self.config.DIVIDEND_PORTFOLIO_START_DATE = '2026-12-28'
        self.config.BROKER_EXECUTION_ENABLED = self.config.AUTO_TRADE_ENABLED = False
        self.client = app.app.test_client()
        self.config_patch = patch.object(app, 'Config', return_value=self.config)
        self.config_patch.start()
        self.addCleanup(self.config_patch.stop)

    def books(self):
        return (SwingCampaign(self.config.SWING_CAMPAIGN_DB_PATH, self.config, clock=lambda: NOW),
                DividendPortfolio(self.config.DIVIDEND_PORTFOLIO_DB_PATH, self.config, clock=lambda: NOW))

    def test_disabled_workflows_do_not_construct_actual_monitor_or_proposal_store(self):
        with patch('confirmed_holdings.ConfirmedHoldingsMonitor') as actual, \
                patch('trade_proposals.PaperProposalStore') as proposals:
            status = self.client.get('/api/confirmed-holdings').get_json()
            ideas = self.client.get('/api/paper-proposals').get_json()
            self.assertFalse(status['enabled'])
            self.assertEqual(status['positions'], [])
            self.assertFalse(ideas['enabled'])
            self.assertFalse(ideas['actual_holdings_enabled'])
            self.assertEqual(ideas['proposals'], [])
            actual.assert_not_called()
            proposals.assert_not_called()
        self.assertEqual(list(Path(self.temp.name).iterdir()), [])

    def test_even_explicit_actual_fill_payloads_cannot_record_brokerage_holdings(self):
        with patch('confirmed_holdings.ConfirmedHoldingsMonitor') as actual:
            for side in ('buy', 'sell'):
                response = self.client.post('/api/confirmed-holdings/' + side,
                                            json={'confirmed_actual_fill': True, 'book': 'dividend'})
                self.assertEqual(response.status_code, 400)
                self.assertIn('paper simulation only', response.get_json()['error'])
            actual.assert_not_called()
        self.assertFalse(Path(self.config.CONFIRMED_HOLDINGS_DB_PATH).exists())

    def test_optional_actual_workflow_reports_its_explicit_mode_when_enabled(self):
        self.config.CONFIRMED_HOLDINGS_ENABLED = True
        with patch('confirmed_holdings.ConfirmedHoldingsMonitor') as actual:
            actual.return_value.status.return_value = {'positions': [], 'alerts': []}
            response = self.client.get('/api/confirmed-holdings')
            self.assertTrue(response.get_json()['enabled'])

    def test_missing_books_are_reported_without_replacing_them_with_empty_ledgers(self):
        for route in ('/api/campaign', '/api/dividends'):
            response = self.client.get(route)
            self.assertEqual(response.status_code, 400)
            self.assertIn('missing', response.get_json()['error'])
        self.assertEqual(list(Path(self.temp.name).iterdir()), [])

    def test_both_books_report_automatic_paper_mode_with_separate_cash(self):
        self.books()
        trading = self.client.get('/api/campaign').get_json()
        dividend = self.client.get('/api/dividends').get_json()
        for book in (trading, dividend):
            self.assertTrue(book['automatic_purchases'])
            self.assertFalse(book['proposals_enabled'])
            self.assertEqual(book['cash'], 25000)
            self.assertEqual(book['positions'], [])
        self.assertFalse(Path(self.config.CONFIRMED_HOLDINGS_DB_PATH).exists())

    def test_old_open_proposals_cannot_make_the_automatic_summary_require_approval(self):
        trading, _ = self.books()
        store = PaperProposalStore(trading.db_path, self.config, clock=lambda: NOW)
        proposal = store.create('trading', 'AAPL', 1, 100, NOW + timedelta(minutes=10),
                                stop_loss=95, target_price=112.5, now=NOW)
        store.mark_delivered(proposal['id'], now=NOW)
        result = enrich_trading_status(trading.status(now=NOW), self.config, now=NOW)
        self.assertEqual(result['action_summary']['action'], 'WAIT')
        self.assertFalse(result['proposal_summary']['enabled'])
        self.assertNotIn('approval', result['action_summary']['reason'])
        self.assertEqual(result['cash'], 25000)
        self.assertEqual(result['positions'], [])


if __name__ == '__main__':
    unittest.main()
