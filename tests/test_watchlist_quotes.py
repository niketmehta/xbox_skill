"""Fresh watchlist observations must not rerun research or hide source age."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import warnings

import app
from live_dashboard import WatchlistQuoteService, _stamp


NOW = datetime(2026, 12, 29, 16, 0, tzinfo=timezone.utc)


def quote(symbol='AAPL', price=100, observed=NOW, **changes):
    return {'symbol': symbol, 'current_price': price,
            'observed_at': observed.isoformat() if isinstance(observed, datetime) else observed,
            'source': 'alpaca_snapshot', 'feed': 'iex', 'quote_kind': 'latest_trade',
            'change_percent': 1.5, **changes}


class WatchlistQuoteServiceTests(unittest.TestCase):
    def setUp(self):
        self.now = NOW
        self.provider = Mock()
        self.provider.get_live_quotes.return_value = {'AAPL': quote()}
        self.config = SimpleNamespace(ALPACA_DATA_FEED='iex')
        self.service = WatchlistQuoteService(self.config, self.provider, clock=lambda: self.now)

    def test_batch_cache_expires_in_five_seconds_and_retains_source_time(self):
        first = self.service.get_quotes(['AAPL', 'MSFT'])
        self.now += timedelta(seconds=4)
        second = self.service.get_quotes(['AAPL', 'MSFT'])
        self.provider.get_live_quotes.assert_called_once_with(['AAPL', 'MSFT'])
        row = second['quotes'][0]
        self.assertEqual(row['price'], 100)
        self.assertEqual(row['observed_at'], NOW.isoformat())
        self.assertEqual(row['fetched_at'], first['quotes'][0]['fetched_at'])
        self.assertEqual(row['source_age_seconds'], 4)
        self.assertEqual(row['cache_age_seconds'], 4)
        self.assertEqual(second['quotes'][1]['data_status'], 'unavailable')
        self.now += timedelta(seconds=1)
        self.provider.get_live_quotes.return_value = {'AAPL': quote(price=101, observed=self.now)}
        third = self.service.get_quotes(['AAPL', 'MSFT'])
        self.assertEqual(third['quotes'][0]['price'], 101)
        self.assertEqual(self.provider.get_live_quotes.call_count, 2)
        self.assertTrue(third['read_only'])
        self.assertEqual(third['refresh_seconds'], 5)

    def test_cached_upstream_old_trade_does_not_become_new_by_retrieval(self):
        old = NOW-timedelta(minutes=20)
        self.provider.get_live_quotes.return_value = {'AAPL': quote(observed=old)}
        first = self.service.get_quotes(['AAPL'])['quotes'][0]
        self.assertEqual(first['observed_at'], old.isoformat())
        self.assertTrue(first['stale'])
        self.assertEqual(first['source_age_seconds'], 1200)
        self.now += timedelta(seconds=6)
        second = self.service.get_quotes(['AAPL'])['quotes'][0]
        self.assertEqual(second['observed_at'], old.isoformat())
        self.assertEqual(second['source_age_seconds'], 1206)
        self.assertEqual(second['fetched_at'], self.now.isoformat())
        self.assertTrue(second['is_stale'])

    def test_nanosecond_observation_preserves_source_precision_without_warning(self):
        observed = '2026-12-29T15:59:59.123456789Z'
        self.provider.get_live_quotes.return_value = {'AAPL': quote(observed=observed)}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            row = self.service.get_quotes(['AAPL'])['quotes'][0]
            self.now += timedelta(seconds=1)
            cached = self.service.get_quotes(['AAPL'])['quotes'][0]
        self.assertEqual(caught, [])
        self.assertEqual(row['price'], 100)
        self.assertEqual(row['observed_at'], '2026-12-29T15:59:59.123456789+00:00')
        self.assertEqual(cached['observed_at'], row['observed_at'])
        self.assertEqual(cached['fetched_at'], row['fetched_at'])
        self.assertFalse(row['stale'])

    def test_submicrosecond_source_regression_cannot_replace_newer_price(self):
        first_time = '2026-12-29T15:59:59.123456789Z'
        regressed = '2026-12-29T15:59:59.123456001Z'
        newer = '2026-12-29T15:59:59.123456999Z'
        self.provider.get_live_quotes.return_value = {'AAPL': quote(observed=first_time)}
        self.service.get_quotes(['AAPL'])
        self.now += timedelta(seconds=6)
        self.provider.get_live_quotes.return_value = {'AAPL': quote(price=999, observed=regressed)}
        row = self.service.get_quotes(['AAPL'])['quotes'][0]
        self.assertEqual(row['price'], 100)
        self.assertEqual(row['observed_at'], first_time.replace('Z', '+00:00'))
        self.assertTrue(row['stale'])
        self.now += timedelta(seconds=6)
        self.provider.get_live_quotes.return_value = {'AAPL': quote(price=101, observed=newer)}
        row = self.service.get_quotes(['AAPL'])['quotes'][0]
        self.assertEqual(row['price'], 101)
        self.assertEqual(row['observed_at'], newer.replace('Z', '+00:00'))

    def test_timestamp_parser_rejects_ambiguous_numeric_naive_and_missing_values(self):
        for value in (None, True, 1, 1.5, float('nan'), 'NaT', '2026-12-29T15:59:59.123456789'):
            with self.subTest(value=value), self.assertRaises((ValueError, TypeError)):
                _stamp(value)

    def test_failure_keeps_last_price_with_warning_without_resetting_fetched_time(self):
        first = self.service.get_quotes(['AAPL'])['quotes'][0]
        self.now += timedelta(seconds=6)
        self.provider.get_live_quotes.side_effect = RuntimeError('test credential must never be returned')
        failed = self.service.get_quotes(['AAPL'])['quotes'][0]
        self.assertEqual(failed['price'], 100)
        self.assertTrue(failed['stale'])
        self.assertEqual(failed['observed_at'], first['observed_at'])
        self.assertEqual(failed['fetched_at'], first['fetched_at'])
        self.assertNotIn('credential', str(failed))
        self.service.get_quotes(['AAPL'])
        self.assertEqual(self.provider.get_live_quotes.call_count, 2)

    def test_invalid_or_regressed_evidence_cannot_replace_last_valid_price(self):
        for changes in ({'observed_at': None}, {'observed_at': NOW.replace(tzinfo=None).isoformat()},
                        {'observed_at': (NOW+timedelta(hours=1)).isoformat()},
                        {'observed_at': (NOW-timedelta(seconds=1)).isoformat()},
                        {'current_price': True}, {'current_price': float('nan')},
                        {'current_price': float('inf')}, {'quote_kind': 'ask_only'}):
            with self.subTest(changes=changes):
                service = WatchlistQuoteService(self.config, self.provider, clock=lambda: self.now)
                self.provider.get_live_quotes.return_value = {'AAPL': quote(observed=self.now)}
                service.get_quotes(['AAPL'])
                self.now += timedelta(seconds=6)
                # Deliberately use the original time so an old observation also
                # remains older than the last valid source quote in later cases.
                self.provider.get_live_quotes.return_value = {'AAPL': quote(price=999, **changes)}
                result = service.get_quotes(['AAPL'])['quotes'][0]
                self.assertEqual(result['price'], 100)
                self.assertTrue(result['stale'])

    def test_unverified_first_observation_has_no_current_price(self):
        self.provider.get_live_quotes.return_value = {'AAPL': quote(observed=None)}
        row = self.service.get_quotes(['AAPL'])['quotes'][0]
        self.assertIsNone(row['price'])
        self.assertIsNone(row['observed_at'])
        self.assertTrue(row['stale'])

    def test_feed_is_preserved_and_delayed_entitlement_does_not_upgrade(self):
        self.config.ALPACA_DATA_FEED = 'delayed_sip'
        self.provider.get_live_quotes.return_value = {'AAPL': quote(feed='delayed_sip')}
        result = self.service.get_quotes(['AAPL'])
        self.assertTrue(result['quotes'][0]['delayed'])
        self.assertEqual(result['quotes'][0]['feed'], 'delayed_sip')
        self.assertIn('does not guarantee consolidated real-time', result['feed_basis'])
        self.provider.get_live_quotes.assert_called_once_with(['AAPL'])

    def test_iex_single_exchange_coverage_is_explicit_without_claiming_latency(self):
        row = self.service.get_quotes(['AAPL'])['quotes'][0]
        self.assertEqual(row['coverage'], 'single_exchange')
        self.assertIsNone(row['delayed'])

    def test_unexpected_provider_fields_and_invalid_change_values_are_not_exposed(self):
        self.provider.get_live_quotes.return_value = {'AAPL': quote(
            change_percent=float('nan'), provider_secret='must-not-leak')}
        row = self.service.get_quotes(['AAPL'])['quotes'][0]
        self.assertNotIn('provider_secret', row)
        self.assertNotIn('must-not-leak', str(row))
        self.assertIsNone(row['change_pct'])
        self.assertEqual(row['price'], 100)

    def test_overlapping_simultaneous_requests_share_one_batch(self):
        entered, release = Event(), Event()
        def fetch(symbols):
            entered.set()
            self.assertTrue(release.wait(5))
            return {'AAPL': quote()}
        self.provider.get_live_quotes.side_effect = fetch
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.service.get_quotes, ['AAPL'])
            self.assertTrue(entered.wait(5))
            second = pool.submit(self.service.get_quotes, ['AAPL'])
            release.set()
            self.assertEqual(first.result(5)['quotes'][0]['price'], 100)
            self.assertEqual(second.result(5)['quotes'][0]['price'], 100)
        self.provider.get_live_quotes.assert_called_once_with(['AAPL'])

    def test_separate_fifty_symbol_chunks_do_not_starve_following_chunks(self):
        self.provider.get_live_quotes.return_value = {}
        first = ['A'+str(n) for n in range(50)]
        second = ['B'+str(n) for n in range(50)]
        self.service.get_quotes(first)
        self.service.get_quotes(second)
        self.assertEqual(self.provider.get_live_quotes.call_count, 2)
        self.service.get_quotes(first+[])
        self.assertEqual(self.provider.get_live_quotes.call_count, 2)


class WatchlistQuoteRouteTests(unittest.TestCase):
    def setUp(self):
        self.client = app.app.test_client()

    def test_invalid_input_is_rejected_without_initializing_provider(self):
        invalid = ['', 'AAPL,,MSFT', '../ENV', 'https://example.test', 'AAPL<script>',
                   ','.join('A'+str(n) for n in range(51))]
        with patch('data_provider.MarketDataProvider') as provider:
            for symbols in invalid:
                with self.subTest(symbols=symbols):
                    response = self.client.get('/api/watchlist/quotes', query_string={'symbols': symbols})
                    self.assertEqual(response.status_code, 400)
            self.assertEqual(self.client.get('/api/watchlist/quotes').status_code, 400)
        provider.assert_not_called()

    def test_route_only_calls_market_service_and_prevents_browser_cache(self):
        config = SimpleNamespace(USE_ALPACA_MARKET_DATA=True, ALPACA_API_KEY='test-only',
                                 ALPACA_SECRET_KEY='test-only', ALPACA_DATA_FEED='iex')
        with patch.object(app, 'Config', return_value=config), \
                patch.object(app, '_watchlist_quote_service', None), \
                patch.object(app, '_watchlist_quote_signature', None), \
                patch('live_dashboard.WatchlistQuoteService') as service, \
                patch.object(app, 'TradingAgent') as agent, \
                patch('broker_integration.AlpacaBroker') as broker:
            service.parse_symbols.side_effect = lambda value: value.upper().split(',')
            service.return_value.get_quotes.return_value = {'quotes': [], 'read_only': True}
            first = self.client.get('/api/watchlist/quotes?symbols=aapl,msft')
            second = self.client.get('/api/watchlist/quotes?symbols=AAPL')
            self.assertEqual(first.status_code, 200)
            self.assertEqual(second.status_code, 200)
            self.assertIn('no-store', first.headers['Cache-Control'])
            self.assertTrue(first.get_json()['read_only'])
            service.assert_called_once_with(config=config)
            self.assertEqual(service.return_value.get_quotes.call_count, 2)
        agent.assert_not_called()
        broker.assert_not_called()

    def test_cached_research_keeps_original_analysis_time_separate_from_quote_polling(self):
        recommendation = {'symbol': 'AAPL', 'current_price': 100, 'confidence': 40,
                          'stop_loss': 95, 'take_profit': 112.5}
        with patch.object(app, 'trading_agent', object()), \
                patch.object(app, '_rec_cache', {}), \
                patch.object(app, '_watchlist_symbols_for_analysis', return_value=['AAPL']), \
                patch.object(app, '_build_watchlist_recommendations', return_value=[recommendation]) as build:
            first = self.client.get('/api/watchlist/recommendations').get_json()
            second = self.client.get('/api/watchlist/recommendations').get_json()
        self.assertEqual(first['generated_at'], second['generated_at'])
        self.assertIsNotNone(datetime.fromisoformat(first['generated_at']).tzinfo)
        self.assertTrue(second['cached'])
        self.assertEqual(first['recommendations'], second['recommendations'])
        build.assert_called_once_with(['AAPL'], 'WEEK')

    def test_public_endpoint_returns_nanosecond_market_observation(self):
        observed = '2026-12-29T15:59:59.987654321Z'
        config = SimpleNamespace(USE_ALPACA_MARKET_DATA=True, ALPACA_API_KEY='test-only',
                                 ALPACA_SECRET_KEY='test-only', ALPACA_DATA_FEED='iex')
        provider = Mock()
        provider.get_live_quotes.return_value = {'AAPL': quote(observed=observed)}
        service = WatchlistQuoteService(config, provider, clock=lambda: NOW)
        with patch.object(app, 'Config', return_value=config), \
                patch.object(app, '_watchlist_quote_service', service), \
                patch.object(app, '_watchlist_quote_signature', (True, 'test-only', 'test-only', 'iex')), \
                warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            response = self.client.get('/api/watchlist/quotes?symbols=AAPL')
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertEqual(response.get_json()['quotes'][0]['observed_at'], observed.replace('Z', '+00:00'))
        self.assertEqual(response.get_json()['quotes'][0]['price'], 100)
        self.assertEqual(caught, [])


if __name__ == '__main__':
    unittest.main()
