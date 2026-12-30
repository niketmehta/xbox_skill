from datetime import datetime, timedelta, timezone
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
        self.config.CONFIRMED_HOLDINGS_ENABLED = False
        self.config.MARKET_EVENTS_ENABLED = False
        self.config.LIVE_DASHBOARD_ENABLED = False
        self.config.EVENT_EVALUATION_ENABLED = False
        self.config.PAPER_PROPOSALS_ENABLED = False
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
        self.assertTrue(status['automatic_purchases'])
        self.assertFalse(status['proposals_enabled'])
        self.assertTrue(status['automation']['paper_only'])
        self.assertTrue(status['rotation_policy']['enabled'])
        self.assertEqual(set(status['rotation_policy']['alternatives']), {'PEP', 'ABBV'})
        self.assertEqual(status['rotation_policy']['minimum_hold_days'], 30)
        self.assertEqual(status['rotation_history'], [])
        candidates = {row['symbol']: row for row in status['candidate_universe']}
        self.assertEqual(len(candidates), 12)
        self.assertEqual(candidates['ABBV']['sector'], 'Health Care')
        self.assertEqual(candidates['ABBV']['allocation_role'], 'replacement')
        self.assertEqual(candidates['PEP']['allocation_role'], 'replacement')
        self.assertEqual(sum(row['allocation_role'] == 'initial' for row in candidates.values()), 10)
        self.assertEqual(sum(row['weight_pct'] for row in status['allocation_plan']), 100)
        self.assertTrue(all(row['weight_pct'] == 10 and row['budget'] == 2500 for row in status['allocation_plan']))
        self.assertIn('First trading session', status['automation']['weekly_update'])
        broker.assert_not_called()
        market.assert_not_called()

    def test_public_status_reports_disabled_rotation_without_changing_funding(self):
        self.config.DIVIDEND_ROTATION_ENABLED = False
        with patch.object(app, 'Config', return_value=self.config):
            response = app.app.test_client().get('/api/dividends')
        self.assertEqual(response.status_code, 200)
        status = response.get_json()
        self.assertFalse(status['rotation_policy']['enabled'])
        self.assertEqual(status['cash'], 25000)
        self.assertEqual(status['positions'], [])

    def test_full_digest_daemon_owns_both_paper_workers_without_actual_monitors(self):
        self.config.SIMULATION_ENABLED = False
        self.config.SWING_CAMPAIGN_ENABLED = True
        self.config.SWING_LEARNING_ENABLED = False
        self.config.INTRADAY_PAPER_ENABLED = False
        self.config.INTRADAY_COUNCIL_ALERTS_ENABLED = False
        self.config.SWING_MOMENTUM_WATCH_ENABLED = True
        self.config.GAP_RETEST_SHADOW_ENABLED = True
        with patch.object(daily_digest_runner, 'Config', return_value=self.config), \
             patch.object(daily_digest_runner, 'schedule_weekdays'), \
             patch.object(daily_digest_runner.schedule, 'run_pending', side_effect=KeyboardInterrupt), \
             patch('dividend_runner.DividendPortfolioMonitor') as monitor, \
             patch.object(daily_digest_runner, 'SwingCampaignMonitor') as swing_monitor, \
             patch('confirmed_holdings.ConfirmedHoldingsMonitor') as actual_monitor, \
             patch.object(daily_digest_runner.threading, 'Thread') as thread:
            with self.assertRaises(KeyboardInterrupt):
                daily_digest_runner.run_daemon()
        monitor.assert_called_once_with(config=self.config)
        swing_monitor.assert_called_once_with(config=self.config)
        self.assertEqual(thread.call_count, 6)
        actual_monitor.assert_not_called()
        self.assertIs(thread.call_args_list[0].kwargs['target'], daily_digest_runner.run_dividend_portfolio_worker)
        self.assertIs(thread.call_args_list[0].kwargs['args'][0], monitor.return_value)
        self.assertIs(thread.call_args_list[1].kwargs['target'], daily_digest_runner.run_swing_campaign_worker)
        self.assertIs(thread.call_args_list[1].kwargs['args'][0], swing_monitor.return_value)
        self.assertIs(thread.call_args_list[2].kwargs['target'], daily_digest_runner.run_swing_delivery_worker)
        self.assertIs(thread.call_args_list[3].kwargs['target'], daily_digest_runner.run_paper_research_catchup_worker)
        self.assertIs(thread.call_args_list[4].kwargs['target'], daily_digest_runner.run_swing_momentum_worker)
        self.assertIs(thread.call_args_list[5].kwargs['target'], daily_digest_runner.run_gap_retest_shadow_worker)
        self.assertEqual(thread.return_value.start.call_count, 6)

    def test_worker_checks_quietly_at_the_configured_interval(self):
        monitor = Mock()
        monitor.config.DIVIDEND_PORTFOLIO_SCAN_SECONDS = 300
        stop = Mock()
        stop.is_set.side_effect = [False, True]
        with patch.object(daily_digest_runner.time, 'monotonic', side_effect=[10, 11]):
            daily_digest_runner.run_dividend_portfolio_worker(monitor, stop)
        monitor.scan.assert_called_once_with()
        stop.wait.assert_called_once_with(299)

    def test_shadow_worker_forwards_committed_setup_to_research(self):
        from gap_retest_shadow import PREBREAKOUT

        opened = datetime(2026, 12, 30, 14, 30, tzinfo=timezone.utc)
        bounds = (opened, opened+timedelta(hours=6, minutes=30))
        evidence = [{'version': PREBREAKOUT, 'symbol': 'IBM', 'stage': 'triggered'}]
        monitor = Mock(config=SimpleNamespace(SWING_MOMENTUM_WATCH_ENABLED=True))
        monitor.clock.return_value = opened+timedelta(minutes=22)
        monitor.momentum_session_bounds.return_value = bounds
        monitor.momentum_watch_references.return_value = {'IBM': {'reference_date': '2026-12-29'}}
        stop = Mock()
        stop.is_set.side_effect = [False, True]
        with patch.object(daily_digest_runner, 'MarketCalendar') as calendar, \
             patch('data_provider.MarketDataProvider'), \
             patch('gap_retest_shadow.GapRetestShadow') as study:
            calendar.return_value.exchange_sessions.return_value = [
                {'date': '2026-12-29', 'open': '09:30', 'close': '16:00'}]
            study.return_value.scan.return_value = {'early_entry_setups': evidence}
            daily_digest_runner.run_gap_retest_shadow_worker(monitor, stop)

        study.return_value.scan.assert_called_once_with({'IBM': {'reference_date': '2026-12-29'}}, *bounds)
        monitor.record_early_entry_setups.assert_called_once_with(evidence)
        monitor.scan.assert_not_called()


if __name__ == '__main__':
    unittest.main()
