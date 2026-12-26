from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import app
from config import Config
from dividend_portfolio import DividendPortfolio
from swing_campaign import SwingCampaign
from swing_runner import format_campaign_signal


class PresentationAndDividendApiTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.config = SimpleNamespace(**{key: getattr(Config, key) for key in dir(Config) if key.isupper()})
        self.config.DIVIDEND_PORTFOLIO_DB_PATH = str(Path(self.folder.name) / 'dividend.db')
        self.config.SWING_CAMPAIGN_DB_PATH = str(Path(self.folder.name) / 'swing.db')
        self.config.DIVIDEND_PORTFOLIO_CAPITAL = 25000
        self.config.DIVIDEND_PORTFOLIO_GOAL_MONTHLY = 1000
        self.config.SWING_CAMPAIGN_ENABLED = True
        # These legacy manual-fill cases exercise cash isolation. Production
        # proposal-only admission is covered by test_approval_execution.
        self.config.PAPER_PROPOSALS_ENABLED = False
        DividendPortfolio(self.config.DIVIDEND_PORTFOLIO_DB_PATH, config=self.config)
        self.config_patch = patch.object(app, 'Config', return_value=self.config)
        self.config_patch.start()
        self.addCleanup(self.config_patch.stop)
        self.client = app.app.test_client()

    def test_separate_income_portfolio_does_not_construct_market_or_broker_clients(self):
        with patch('broker_integration.AlpacaBroker') as broker, patch('data_provider.MarketDataProvider') as provider:
            response = self.client.get('/api/dividends')
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertTrue(result['paper_only'])
        self.assertFalse(result['automatic_purchases'])
        self.assertEqual(result['cash'], 25000)
        self.assertEqual(result['equity'], 25000)
        self.assertEqual(result['required_annual_yield_pct'], 48)
        self.assertEqual(result['cash_distributions_received'], 0)
        self.assertEqual(result['positions'], [])
        self.assertEqual(sum(row['budget'] for row in result['allocation_plan']), 25000)
        self.assertEqual(sum(row['weight_pct'] for row in result['allocation_plan']), 100)
        self.assertAlmostEqual(result['yield_scenarios'][1]['monthly_average'], 125)
        self.assertAlmostEqual(result['yield_scenarios'][1]['capital_needed_for_goal'], 200000)
        broker.assert_not_called()
        provider.assert_not_called()

    def test_manual_dividend_paper_fill_cannot_spend_swing_capital(self):
        swing = SwingCampaign(self.config.SWING_CAMPAIGN_DB_PATH, config=self.config)
        now = datetime.now(timezone.utc)
        with patch('broker_integration.AlpacaBroker') as broker:
            response = self.client.post('/api/dividends/paper-trade', json={
                'side': 'BUY', 'symbol': 'O', 'quantity': 10, 'price': 50,
                'observed_at': now.isoformat(), 'source': 'User-supplied paper quote',
            })
        self.assertEqual(response.status_code, 200, response.data)
        result = response.get_json()
        self.assertAlmostEqual(result['cash'], 24499.75)
        self.assertEqual(result['positions'][0]['quantity'], 10)
        self.assertIsNone(result['projected_monthly_regular_cash'])
        self.assertEqual(result['missing_rate_symbols'], ['O'])
        self.assertEqual(swing.status()['cash'], 25000)
        self.assertEqual(swing.status()['positions'], [])
        broker.assert_not_called()

    def test_invalid_or_stale_paper_orders_leave_capital_untouched(self):
        current = datetime.now(timezone.utc)
        base = dict(side='BUY', symbol='O', quantity=10, price=50,
                    observed_at=current.isoformat(), source='Paper quote')
        for changes in ({'symbol': 'SCHD'}, {'quantity': -1}, {'quantity': 1000},
                        {'side': 'SHORT'}, {'observed_at': (current - timedelta(minutes=6)).isoformat()},
                        {'source': ''}):
            with self.subTest(changes=changes):
                result = self.client.post('/api/dividends/paper-trade', json={**base, **changes})
                self.assertEqual(result.status_code, 400, result.data)
        self.assertEqual(self.client.post('/api/dividends/paper-trade', json=[]).status_code, 400)
        self.assertEqual(self.client.get('/api/dividends').get_json()['cash'], 25000)

    def test_a_declared_future_dividend_is_not_cash_income(self):
        declaration = {
            'symbol': 'MAIN', 'amount_per_share': .27, 'ex_date': '2027-01-08',
            'pay_date': '2027-01-15', 'declared_at': '2026-11-02T18:00:00Z',
            'source_url': 'https://www.mainstcapital.com/investors/declared-dividend',
            'payments_per_year': 12,
        }
        response = self.client.post('/api/dividends/declarations', json=declaration)
        self.assertEqual(response.status_code, 200, response.data)
        status = response.get_json()
        self.assertEqual(len(status['payment_calendar']), 1)
        self.assertEqual(status['cash_distributions_received'], 0)
        self.assertEqual(status['dividend_receivable'], 0)
        self.assertEqual(status['cash'], 25000)
        self.assertEqual(self.client.post('/api/dividends/payments/process').status_code, 200)
        self.assertEqual(self.client.get('/api/dividends').get_json()['cash'], 25000)
        self.assertEqual(self.client.post('/api/dividends/declarations', json={}).status_code, 400)

    def test_watchlist_assessment_preserves_ratio_and_exposes_planning_window(self):
        agent = Mock()
        agent.analyze_symbol.return_value = {
            'symbol': 'AAA', 'current_price': 100,
            'recommendation': {'action': 'BUY', 'stop_loss': 95, 'take_profit': 112.5},
        }
        with patch.object(app, 'trading_agent', agent):
            result = app._watchlist_assessment('AAA', 'MONTH')
        self.assertEqual(result['risk_reward'], 2.5)
        self.assertEqual(result['risk_reward_score'], 5)
        self.assertIn('5/10', result['risk_reward_label'])
        self.assertEqual(result['target_timeframe']['min_trading_days'], 15)
        self.assertEqual(result['target_timeframe']['max_trading_days'], 45)
        self.assertFalse(result['target_timeframe']['exit_on_expiry'])

    def test_campaign_original_plan_survives_a_raised_trailing_stop_and_restart(self):
        now = datetime(2026, 12, 21, 16, tzinfo=timezone.utc)
        campaign = SwingCampaign(self.config.SWING_CAMPAIGN_DB_PATH, self.config, clock=lambda: now)
        result = campaign.process_scan([
            dict(symbol='AAA', entry_price=100, stop_loss=95, target_price=112.5,
                 sector='Test', generated_at=now.isoformat())
        ], {'AAA': {'price': 100, 'observed_at': now.isoformat()}}, now=now)
        self.assertEqual(result['new_entries'][0]['risk_reward_score'], 5)
        later = now + timedelta(minutes=1)
        result = campaign.process_scan([], {'AAA': {'price': 110, 'atr': 2,
                                                   'observed_at': later.isoformat()}}, now=later)
        self.assertEqual(result['positions'][0]['stop_loss'], 106)
        restarted = SwingCampaign(self.config.SWING_CAMPAIGN_DB_PATH, self.config, clock=lambda: later)
        position = restarted.status()['positions'][0]
        self.assertEqual(position['risk_reward'], 2.5)
        self.assertEqual(position['risk_reward_score'], 5)
        self.assertEqual(position['target_timeframe']['max_trading_days'], 10)
        # Old outbox payloads are enriched at read time without changing cash or stops.
        with restarted._connection() as connection:
            stored = connection.execute('SELECT id,payload_json FROM campaign_signals').fetchone()
            payload = json.loads(stored['payload_json'])
            for key in ('risk_reward', 'risk_reward_score', 'risk_reward_label', 'risk_reward_scale', 'target_timeframe'):
                payload.pop(key, None)
            connection.execute('UPDATE campaign_signals SET payload_json=? WHERE id=?',
                               (json.dumps(payload), stored['id']))
        signal = restarted.list_pending_signals()[0]
        message = format_campaign_signal(signal)
        self.assertIn('R/R 5/10', message)
        self.assertIn('3-10 trading sessions (planning estimate)', message)
        self.assertEqual(restarted.status()['cash'], result['cash'])


if __name__ == '__main__':
    unittest.main()
