"""Persisted scheduling and delivery workers must survive missed morning jobs."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from config import Config
import daily_digest_runner as runner
from paper_updates import (PaperUpdateOutbox, claim_daily_research, finish_daily_research,
                           queue_health, queue_research)
from swing_campaign import SwingCampaign


NOW = datetime(2026, 12, 29, 16, tzinfo=timezone.utc)


class DailyResearchJobsTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.directory.cleanup)
        self.config = SimpleNamespace(**{key: getattr(Config, key) for key in dir(Config) if key.isupper()})
        self.config.SWING_CAMPAIGN_DB_PATH = str(Path(self.directory.name)/'funded.db')
        self.config.SWING_CAMPAIGN_ENABLED = True
        self.config.SWING_CAMPAIGN_START_DATE = '2026-12-28'
        self.config.TOP_RECOMMENDATIONS_ENABLED = True
        self.config.PAPER_RESEARCH_UPDATES_ENABLED = True
        self.config.TOP_RECOMMENDATIONS_TIME = '05:35'
        self.config.PAPER_RESEARCH_CATCHUP_RETRY_SECONDS = 300
        self.book = SwingCampaign(self.config.SWING_CAMPAIGN_DB_PATH, config=self.config, clock=lambda: NOW)
        self.calendar = Mock()
        self.calendar.get_session.return_value = {'is_trading_day': True, 'open': '09:30', 'close': '16:00'}
        self.environment = patch.dict('os.environ', {'TRADING_SCHEDULE_TIMEZONE': 'America/Los_Angeles'})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def claim(self, now=NOW):
        return claim_daily_research(self.config, now, calendar=self.calendar)

    def test_restart_after_morning_due_claims_once_without_running_research(self):
        with patch('data_provider.MarketDataProvider') as provider, patch('trading_agent.TradingAgent') as agent:
            owner = self.claim()
            self.assertIsInstance(owner, str)
            self.assertIsNone(self.claim(NOW+timedelta(seconds=30)))
        self.calendar.get_session.assert_called_with(NOW.date())
        provider.assert_not_called()
        agent.assert_not_called()

    def test_queued_run_prevents_research_regeneration_after_restart_or_delivery_failure(self):
        owner = self.claim()
        research = {'run_id': 'daily-proof', 'generated_at': NOW.isoformat(), 'recommendations': [],
                    'candidate_snapshot': [], 'candidate_count': 99, 'confidence_policy': {'minimum': 30}}
        candidate = {'symbol': 'IBM', 'generated_at': NOW.isoformat(), 'entry_price': 100,
                     'stop_loss': 95, 'target_price': 112.5, 'sector': 'Technology', 'confidence': 35,
                     'research_run_id': 'daily-proof', 'research_generated_at': NOW.isoformat(),
                     'confidence_floor': 30}
        state = self.book.process_scan([candidate], {'IBM': {'price': 100, 'observed_at': NOW.isoformat()}}, now=NOW)
        fill, = state['new_entries']
        execution = {**state, 'research_run_id': 'daily-proof', 'paper_decisions': [{**fill, 'action': 'BUY_RECORDED'}]}
        self.assertTrue(queue_research(research, execution, self.config, NOW)['queued'])
        finish_daily_research(owner, self.config, NOW)
        self.assertIsNone(self.claim(NOW+timedelta(minutes=10)))
        self.assertEqual(PaperUpdateOutbox(self.config).status()[0]['status'], 'PENDING')

    def test_suppressed_no_action_run_completes_the_job(self):
        owner = self.claim()
        research = {'run_id': 'daily-wait', 'generated_at': NOW.isoformat(), 'recommendations': [],
                    'candidate_snapshot': [], 'candidate_count': 99, 'confidence_policy': {'minimum': 30}}
        execution = {**self.book.status(NOW), 'research_run_id': 'daily-wait', 'paper_decisions': [
            {'symbol': 'IBM', 'action': 'WAIT', 'reason': 'No fresh entry'}]}

        result = queue_research(research, execution, self.config, NOW)
        finish_daily_research(owner, self.config, NOW)

        self.assertFalse(result['queued'])
        self.assertEqual(result['status'], 'SUPPRESSED')
        self.assertIsNone(self.claim(NOW+timedelta(minutes=20)))
        self.assertEqual(PaperUpdateOutbox(self.config).status()[0]['status'], 'SUPPRESSED')

    def test_research_outage_can_retry_after_backoff_even_if_health_notice_was_queued(self):
        owner = self.claim()
        self.assertTrue(queue_health('Research source unavailable; review pending', self.config, NOW)['queued'])
        finish_daily_research(owner, self.config, NOW)
        self.assertIsNone(self.claim(NOW+timedelta(seconds=299)))
        self.assertIsInstance(self.claim(NOW+timedelta(seconds=301)), str)

    def test_abandoned_claim_can_be_recovered_after_lease(self):
        self.assertIsInstance(self.claim(), str)
        self.assertIsNone(self.claim(NOW+timedelta(minutes=9)))
        self.assertIsInstance(self.claim(NOW+timedelta(minutes=11)), str)

    def test_no_pre_due_after_close_holiday_or_unconfirmed_session_job(self):
        self.assertIsNone(self.claim(datetime(2026, 12, 29, 13, 34, tzinfo=timezone.utc)))
        self.assertIsNone(self.claim(datetime(2026, 12, 29, 21, tzinfo=timezone.utc)))
        self.calendar.get_session.return_value = {'is_trading_day': False}
        self.assertIsNone(self.claim())
        self.calendar.get_session.return_value = {'is_trading_day': True, 'source': 'fallback'}
        self.assertIsNone(self.claim())

    def test_missing_funded_file_is_not_created_for_catchup_or_health(self):
        self.config.SWING_CAMPAIGN_DB_PATH = str(Path(self.directory.name)/'missing.db')
        self.assertIsNone(self.claim())
        self.assertFalse(queue_health('Unavailable ledger', self.config, NOW)['queued'])
        self.assertFalse(Path(self.config.SWING_CAMPAIGN_DB_PATH).exists())


class PaperWorkerIsolationTests(unittest.TestCase):
    @staticmethod
    def stop_after(count):
        class Stop:
            def __init__(self):
                self.waits = []
            def is_set(self):
                return len(self.waits) >= count
            def wait(self, seconds):
                self.waits.append(seconds)
        return Stop()

    def test_price_worker_never_delivers_even_after_an_exception(self):
        monitor, stop = Mock(), self.stop_after(2)
        monitor.config.SWING_CAMPAIGN_SCAN_SECONDS = 60
        monitor.scan.side_effect = [RuntimeError('temporary source failure'), {}]
        with patch.object(runner.time, 'monotonic', side_effect=[10,12,70,72]), self.assertLogs('daily_digest_runner', level='ERROR'):
            runner.run_swing_campaign_worker(monitor, stop)
        self.assertEqual(monitor.scan.call_count, 2)
        monitor.scan.assert_called_with(refresh_research=True, deliver=False)
        monitor._deliver_pending.assert_not_called()
        self.assertEqual(stop.waits, [58,58])

    def test_recorded_trade_alerts_take_priority_over_research_updates(self):
        monitor, stop = Mock(), self.stop_after(1)
        monitor.campaign.list_pending_signals.return_value = [{'action': 'SELL'}]
        with patch.object(runner.time, 'monotonic', side_effect=[10,12]), patch('paper_updates.deliver_pending_updates') as delivery:
            runner.run_swing_delivery_worker(monitor, stop)
        monitor._deliver_pending.assert_called_once_with()
        delivery.assert_not_called()
        monitor.scan.assert_not_called()

    def test_delivery_worker_retries_without_calling_a_scanner_or_research_engine(self):
        monitor, stop = Mock(), self.stop_after(2)
        monitor.campaign.list_pending_signals.return_value = []
        with patch.object(runner.time, 'monotonic', side_effect=[10,12,30,32]), patch('paper_updates.deliver_pending_updates') as delivery:
            runner.run_swing_delivery_worker(monitor, stop)
        self.assertEqual(delivery.call_count, 2)
        monitor.scan.assert_not_called()

    def test_catchup_worker_finishes_claim_even_when_research_raises(self):
        stop = self.stop_after(1)
        with patch.object(runner, 'campaign_has_started', return_value=True), \
                patch('paper_updates.claim_daily_research', return_value='owner') as claim, \
                patch('paper_updates.finish_daily_research') as finish, \
                patch.object(runner, 'send_trading_research_once', side_effect=RuntimeError('offline')) as research, \
                self.assertLogs('daily_digest_runner', level='ERROR'):
            runner.run_paper_research_catchup_worker(SimpleNamespace(), stop)
        claim.assert_called_once()
        research.assert_called_once_with()
        finish.assert_called_once_with('owner', config=unittest.mock.ANY)

    def test_dividend_worker_reports_source_failure_once_without_raw_provider_details(self):
        monitor, stop = Mock(), self.stop_after(2)
        monitor.config.DIVIDEND_PORTFOLIO_SCAN_SECONDS = 300
        monitor.scan.return_value = {'decision_counts': {'WAIT': 12},
            'paper_decisions': [{'gate': 'financial_safety'}]*12,
            'scan_errors': [{'symbol': 'calendar', 'error': 'session unavailable fixture-secret-key'}]}
        with patch.object(runner.time, 'monotonic', side_effect=[10,12,310,312]), \
                self.assertLogs('daily_digest_runner', level='WARNING') as logs:
            runner.run_dividend_portfolio_worker(monitor, stop)
        self.assertEqual(len(logs.output), 1)
        self.assertIn('calendar_unavailable', logs.output[0])
        self.assertIn('financial_safety', logs.output[0])
        self.assertNotIn('fixture-secret-key', logs.output[0])


if __name__ == '__main__':
    unittest.main()
