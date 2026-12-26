from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import app
from config import Config
from dividend_portfolio import DividendPortfolio
import daily_digest_runner


class DividendDeploymentIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.config = SimpleNamespace(**{key: getattr(Config, key) for key in dir(Config) if key.isupper()})
        self.config.DIVIDEND_PORTFOLIO_DB_PATH = str(Path(self.folder.name) / 'income.db')
        self.config.DIVIDEND_PORTFOLIO_ENABLED = True
        self.config.CONFIRMED_HOLDINGS_DB_PATH = str(Path(self.folder.name) / 'confirmed.db')
        self.config.DIVIDEND_PORTFOLIO_AUTO_ALLOCATE = True
        self.config.DIVIDEND_PORTFOLIO_START_DATE = '2099-01-05'
        DividendPortfolio(self.config.DIVIDEND_PORTFOLIO_DB_PATH, config=self.config)

    def test_public_status_reports_schedule_and_all_ten_weights_without_orders(self):
        with patch.object(app, 'Config', return_value=self.config), \
             patch('broker_integration.AlpacaBroker') as broker, \
             patch('data_provider.MarketDataProvider') as market:
            response = app.app.test_client().get('/api/dividends')
        self.assertEqual(response.status_code, 200, response.data)
        status = response.get_json()
        self.assertEqual(status['status'], 'scheduled')
        self.assertEqual(status['start_date'], '2099-01-05')
        self.assertEqual(status['cash'], 25000)
        self.assertFalse(status['automatic_purchases'])
        self.assertTrue(status['proposals_enabled'])
        self.assertTrue(status['automation']['paper_only'])
        self.assertEqual(sum(row['weight_pct'] for row in status['allocation_plan']), 100)
        self.assertTrue(all(row['weight_pct'] == 10 and row['budget'] == 2500 for row in status['allocation_plan']))
        self.assertIn('First trading session', status['automation']['weekly_update'])
        broker.assert_not_called()
        market.assert_not_called()

    def test_full_digest_daemon_owns_dividend_worker_when_legacy_simulations_are_off(self):
        self.config.SIMULATION_ENABLED = False
        self.config.SWING_CAMPAIGN_ENABLED = False
        self.config.INTRADAY_PAPER_ENABLED = False
        self.config.INTRADAY_COUNCIL_ALERTS_ENABLED = False
        with patch.object(daily_digest_runner, 'Config', return_value=self.config), \
             patch.object(daily_digest_runner, 'schedule_weekdays'), \
             patch.object(daily_digest_runner.schedule, 'run_pending', side_effect=KeyboardInterrupt), \
             patch('dividend_runner.DividendPortfolioMonitor') as monitor, \
             patch('confirmed_holdings.ConfirmedHoldingsMonitor') as actual_monitor, \
             patch.object(daily_digest_runner.threading, 'Thread') as thread:
            with self.assertRaises(KeyboardInterrupt):
                daily_digest_runner.run_daemon()
        monitor.assert_called_once_with(config=self.config)
        self.assertEqual(thread.call_count, 3)
        actual_monitor.assert_called_once_with(config=self.config)
        self.assertIs(thread.call_args_list[0].kwargs['target'], daily_digest_runner.run_confirmed_holdings_worker)
        self.assertIs(thread.call_args_list[1].kwargs['target'], daily_digest_runner.run_confirmed_delivery_worker)
        self.assertIs(thread.call_args.kwargs['target'], daily_digest_runner.run_dividend_portfolio_worker)
        self.assertIs(thread.call_args.kwargs['args'][0], monitor.return_value)
        self.assertEqual(thread.return_value.start.call_count, 3)

    def test_worker_checks_quietly_at_the_configured_interval(self):
        monitor = Mock()
        monitor.config.DIVIDEND_PORTFOLIO_SCAN_SECONDS = 300
        stop = Mock()
        stop.is_set.side_effect = [False, True]
        with patch.object(daily_digest_runner.time, 'monotonic', side_effect=[10, 11]):
            daily_digest_runner.run_dividend_portfolio_worker(monitor, stop)
        monitor.scan.assert_called_once_with()
        stop.wait.assert_called_once_with(299)


if __name__ == '__main__':
    unittest.main()
