"""Event workers remain independent, and public event views use local evidence only."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import app
from config import Config
import daily_digest_runner as runner
from dividend_portfolio import CANDIDATES
from market_events import MarketEventStore


class EventWorkerIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.now = datetime.now(timezone.utc)
        self.config = SimpleNamespace(**{key: getattr(Config, key) for key in dir(Config) if key.isupper()})
        for key, filename in (
            ('MARKET_EVENTS_DB_PATH', 'events.db'), ('LIVE_DASHBOARD_DB_PATH', 'live.db'),
            ('EVENT_EVALUATION_DB_PATH', 'comparison.db'), ('SWING_CAMPAIGN_DB_PATH', 'trading.db'),
            ('DIVIDEND_PORTFOLIO_DB_PATH', 'dividend.db'), ('CONFIRMED_HOLDINGS_DB_PATH', 'actual.db'),
        ):
            setattr(self.config, key, str(self.root / filename))
        self.config.MARKET_EVENTS_ENABLED = True
        self.config.EVENT_RISK_ENABLED = True
        self.config.LIVE_DASHBOARD_ENABLED = True
        self.config.EVENT_EVALUATION_ENABLED = True
        self.config.CONFIRMED_HOLDINGS_ENABLED = False
        self.config.BROKER_EXECUTION_ENABLED = self.config.AUTO_TRADE_ENABLED = False
        self.config.LIVE_DASHBOARD_SYMBOLS = ['SPY', 'QQQ', 'NVDA', 'AAPL']
        self.held = {'trading': ['NVDA'], 'dividend': ['O']}
        self.watches = {'trading': ['NVDA', 'AAPL'], 'dividend': list(CANDIDATES)}

    def stop_after(self, count):
        stop = Mock()
        stop.is_set.side_effect = [False] * count + [True]
        return stop

    def test_watch_budget_prioritizes_both_funded_books_and_dividend_candidates(self):
        research = self.root / 'ideas.db'
        with sqlite3.connect(research) as connection:
            connection.execute('CREATE TABLE recommendation_picks(id INTEGER PRIMARY KEY,symbol TEXT)')
            connection.executemany('INSERT INTO recommendation_picks(symbol) VALUES(?)',
                                   [('W' + str(index),) for index in range(100)])
        books = {'trading': {'positions': [{'symbol': 'TSLA'}, {'symbol': 'AMD'}]},
                 'dividend': {'positions': [{'symbol': 'O'}, {'symbol': 'MAIN'}]}}
        self.config.LIVE_DASHBOARD_SYMBOLS = ['SPY', 'QQQ'] + ['Z' + str(index) for index in range(60)]
        self.config.SWING_MOMENTUM_WATCH_ENABLED = True
        self.config.SWING_MOMENTUM_FOCUS_SYMBOLS = ('IBM', 'LNG', 'CRWD', 'PANW')
        with patch('live_dashboard.read_paper_books', return_value=books), \
                patch.object(runner, 'Path', return_value=research), \
                patch('data_provider.MarketDataProvider') as prices, \
                patch('broker_integration.AlpacaBroker') as broker:
            held, watches, symbols = runner.event_watch_context(self.config)
        self.assertEqual(held, {'trading': ['TSLA', 'AMD'], 'dividend': ['O', 'MAIN']})
        self.assertEqual(symbols[:4], ['TSLA', 'AMD', 'O', 'MAIN'])
        self.assertEqual(symbols[4:8], ['IBM', 'LNG', 'CRWD', 'PANW'])
        self.assertTrue(set(CANDIDATES).issubset(symbols))
        self.assertEqual(watches['trading'][:2], held['trading'])
        self.assertEqual(watches['dividend'][:2], held['dividend'])
        self.assertLessEqual(len(symbols), 40)
        self.assertEqual(len(symbols), len(set(symbols)))
        self.assertTrue(all(len(values) <= 40 for values in watches.values()))
        prices.assert_not_called()
        broker.assert_not_called()

    def test_source_failure_retries_without_constructing_notifications_or_orders(self):
        provider, store, stop = Mock(), object(), self.stop_after(2)
        provider.refresh.side_effect = [RuntimeError('Offline source failure'), {'status': 'available'}]
        self.config.MARKET_EVENTS_SCAN_SECONDS = 1
        with patch.object(runner, 'event_watch_context', return_value=(self.held, self.watches, ['NVDA', 'O'])), \
                patch.object(runner.time, 'monotonic', side_effect=[10, 10.5, 40, 40.5]), \
                patch('notifications.NotificationService') as notifications, \
                patch('broker_integration.AlpacaBroker') as broker, \
                patch.object(runner, 'SwingCampaignMonitor') as trading, \
                self.assertLogs('daily_digest_runner', level='ERROR'):
            runner.run_market_event_worker(provider, store, self.config, stop)
        self.assertEqual(provider.refresh.call_count, 2)
        self.assertTrue(all(call.args == (['NVDA', 'O'], store) for call in provider.refresh.call_args_list))
        self.assertEqual([call.args[0] for call in stop.wait.call_args_list], [29.5, 29.5])
        notifications.assert_not_called()
        broker.assert_not_called()
        trading.assert_not_called()

    def test_alert_delivery_failure_has_a_bounded_retry_without_polling_sources(self):
        service, stop = Mock(), self.stop_after(2)
        service.scan.side_effect = [OSError('Delivery temporarily unavailable'), {'delivered': 1}]
        with patch.object(runner, 'event_watch_context', return_value=(self.held, self.watches, ['NVDA', 'O'])), \
                patch('requests.sessions.Session.request') as request, \
                patch('broker_integration.AlpacaBroker') as broker, \
                self.assertLogs('daily_digest_runner', level='ERROR'):
            runner.run_market_event_alert_worker(service, self.config, stop)
        self.assertEqual(service.scan.call_count, 2)
        service.scan.assert_called_with(self.held, watch_symbols=self.watches, deliver=True)
        self.assertEqual([call.args[0] for call in stop.wait.call_args_list], [15, 15])
        request.assert_not_called()
        broker.assert_not_called()

    def test_live_worker_slows_when_closed_then_resumes_market_cadence(self):
        service, stop = Mock(), self.stop_after(2)
        service.config.LIVE_DASHBOARD_SCAN_SECONDS = 15
        service.collect.side_effect = [{'market': {'is_open': False}}, {'market': {'is_open': True}}]
        with patch.object(runner.time, 'monotonic', side_effect=[10, 12, 70, 72]), \
                patch('broker_integration.AlpacaBroker') as broker:
            runner.run_live_dashboard_worker(service, stop)
        self.assertEqual(service.collect.call_count, 2)
        self.assertEqual([call.args[0] for call in stop.wait.call_args_list], [58, 13])
        broker.assert_not_called()

    def test_daemon_starts_four_independent_workers_without_other_portfolio_modes(self):
        for key in ('SIMULATION_ENABLED', 'SWING_CAMPAIGN_ENABLED', 'SWING_LEARNING_ENABLED',
                    'DIVIDEND_PORTFOLIO_ENABLED', 'INTRADAY_PAPER_ENABLED',
                    'INTRADAY_COUNCIL_ALERTS_ENABLED', 'ENTRY_ALERTS_ENABLED'):
            setattr(self.config, key, False)
        with patch.object(runner, 'Config', return_value=self.config), \
                patch.object(runner, 'schedule_weekdays'), \
                patch.object(runner.schedule, 'run_pending', side_effect=KeyboardInterrupt), \
                patch('market_events.MarketEventStore') as store, \
                patch('market_events.MarketEventProvider') as provider, \
                patch('event_risk.EventRiskService') as alerts, \
                patch('live_dashboard.LiveDashboardService') as live, \
                patch('event_evaluation.EventComparisonService') as baseline, \
                patch('confirmed_holdings.ConfirmedHoldingsMonitor') as actual, \
                patch('notifications.NotificationService') as notifications, \
                patch('broker_integration.AlpacaBroker') as broker, \
                patch.object(runner.threading, 'Thread') as thread:
            with self.assertRaises(KeyboardInterrupt):
                runner.run_daemon()
        calls = {call.kwargs['target']: call.kwargs for call in thread.call_args_list}
        expected = {runner.run_market_event_worker, runner.run_market_event_alert_worker,
                    runner.run_live_dashboard_worker, runner.run_event_comparison_worker}
        self.assertEqual(set(calls), expected)
        self.assertEqual(thread.call_count, 4)
        self.assertEqual(thread.return_value.start.call_count, 4)
        source_args = calls[runner.run_market_event_worker]['args']
        self.assertIs(source_args[0], provider.return_value)
        self.assertIs(source_args[1], store.return_value)
        alerts.assert_called_once_with(config=self.config, store=store.return_value)
        self.assertIs(calls[runner.run_live_dashboard_worker]['args'][0], live.return_value)
        self.assertIs(calls[runner.run_event_comparison_worker]['args'][0], baseline.return_value)
        stop = source_args[-1]
        self.assertTrue(stop.is_set())
        self.assertTrue(all(call['daemon'] and call['args'][-1] is stop for call in calls.values()))
        actual.assert_not_called()
        notifications.assert_not_called()
        broker.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_events_api_uses_saved_evidence_normalizes_dates_and_keeps_secrets_out(self):
        store = MarketEventStore(self.config.MARKET_EVENTS_DB_PATH, clock=lambda: self.now)
        store.upsert_events([{
            'id': 'article', 'source': 'alpaca_news', 'source_url': 'https://www.benzinga.com/news/story?apikey=private-test-token',
            'symbols': ['AAPL'], 'headline': 'Company publishes an update', 'summary': 'Saved reported evidence.',
            'published_at': self.now-timedelta(minutes=5), 'fetched_at': self.now,
        }])
        future = self.now + timedelta(days=3)
        event_date = future.date().isoformat()
        store.upsert_calendar([
            {'id': 'upcoming', 'source': 'fed', 'source_url': 'https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm',
             'symbols': [], 'headline': 'FOMC decision date', 'event_type': 'fed', 'event_at': future,
             'event_date': event_date, 'date_precision': 'date', 'verification': 'official', 'fetched_at': self.now},
            {'id': 'past', 'source': 'bls', 'source_url': 'https://www.bls.gov/schedule/news_release/bls.ics',
             'headline': 'Previous jobs release', 'event_type': 'jobs', 'event_at': self.now-timedelta(days=1),
             'verification': 'official', 'fetched_at': self.now},
            {'id': 'unconfirmed', 'source': 'earnings', 'source_url': 'https://finance.yahoo.com/quote/AAPL/calendar/',
             'symbols': ['AAPL'], 'headline': 'AAPL earnings timing unavailable', 'event_type': 'earnings',
             'status': 'unknown', 'event_at': None, 'fetched_at': self.now},
        ])
        for source in ('sec', 'fed', 'earnings', 'issuer_ir'):
            store.set_health(source, {'status': 'disabled', 'reason': 'Disabled by configuration'})
        store.set_health('alpaca_news', {'status': 'available', 'last_success_at': self.now,
                                        'api_key': 'private-test-token', 'headers': {'Authorization': 'do-not-publish'}})
        store.set_health('bls', {'status': 'unavailable', 'reason': 'HTTP 403'})
        with patch.object(app, 'Config', return_value=self.config), \
                patch('requests.sessions.Session.request') as request, \
                patch('market_events.MarketEventProvider') as provider, \
                patch('broker_integration.AlpacaBroker') as broker, \
                patch('notifications.NotificationService') as notifications:
            response = app.app.test_client().get('/api/events')
        self.assertEqual(response.status_code, 200, response.data)
        result = response.get_json()
        self.assertTrue(result['paper_only'])
        self.assertFalse(result['automatic_news_sales'])
        self.assertEqual(result['health']['status'], 'partial')
        self.assertEqual(result['health']['sources']['bls']['status'], 'unavailable')
        self.assertEqual(len(result['events']), 1)
        article = result['events'][0]
        self.assertEqual(article['title'], 'Company publishes an update')
        self.assertTrue(article['url_verified'])
        self.assertEqual(article['url'], 'https://www.benzinga.com/news/story')
        self.assertEqual(len(result['calendar']), 1)
        self.assertEqual(result['calendar'][0]['scheduled_at'], event_date)
        self.assertEqual(result['calendar'][0]['time_precision'], 'date')
        self.assertNotIn('private-test-token', response.get_data(as_text=True))
        self.assertNotIn('do-not-publish', response.get_data(as_text=True))
        request.assert_not_called()
        provider.assert_not_called()
        broker.assert_not_called()
        notifications.assert_not_called()

    def test_missing_or_disabled_events_return_an_empty_view_without_creating_storage(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                self.config.MARKET_EVENTS_ENABLED = enabled
                with patch.object(app, 'Config', return_value=self.config), \
                        patch('market_events.MarketEventStore') as store, \
                        patch('requests.sessions.Session.request') as request:
                    response = app.app.test_client().get('/api/events')
                result = response.get_json()
                self.assertEqual(response.status_code, 200)
                self.assertEqual(result['enabled'], enabled)
                self.assertEqual(result['events'], [])
                self.assertEqual(result['calendar'], [])
                store.assert_not_called()
                request.assert_not_called()
                self.assertEqual(list(self.root.iterdir()), [])

    def test_corrupt_event_store_reports_unavailable_without_replacing_evidence(self):
        path = Path(self.config.MARKET_EVENTS_DB_PATH)
        original = b'Existing damaged store; do not replace it with a new empty database.'
        path.write_bytes(original)
        with patch.object(app, 'Config', return_value=self.config), \
                patch('requests.sessions.Session.request') as request:
            response = app.app.test_client().get('/api/events')
        self.assertEqual(response.status_code, 200, response.data)
        self.assertEqual(response.get_json()['health']['status'], 'unavailable')
        self.assertEqual(response.get_json()['events'], [])
        self.assertEqual(path.read_bytes(), original)
        request.assert_not_called()


if __name__ == '__main__':
    unittest.main()
