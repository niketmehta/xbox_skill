"""Independent price-refresh checks: source facts and paper books stay intact."""

from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import app
from config import Config
from data_provider import MarketDataProvider
from dividend_portfolio import DividendPortfolio
from live_dashboard import LiveDashboardService, WatchlistQuoteService, read_paper_books
from swing_campaign import SwingCampaign


NOW = datetime(2026, 12, 29, 16, tzinfo=timezone.utc)


class WatchlistPriceSourceIntegrationTests(unittest.TestCase):
    def provider(self, rows):
        provider = MarketDataProvider.__new__(MarketDataProvider)
        provider.config = SimpleNamespace(USE_ALPACA_MARKET_DATA=True,
            ALPACA_API_KEY='fixture-key', ALPACA_SECRET_KEY='fixture-secret', ALPACA_DATA_FEED='iex')
        provider.logger = Mock()
        provider._http = Mock()
        provider._http.get.return_value.json.return_value = rows
        provider._quote_metadata = lambda stamp: MarketDataProvider._quote_metadata(stamp, now=NOW)
        return provider

    def test_malformed_symbol_does_not_hide_other_latest_source_observations(self):
        provider = self.provider({
            'BAD': {'latestTrade': {'p': {'bad': 'number'}, 't': NOW.isoformat()},
                    'latestQuote': {'bp': float('nan'), 'ap': 100, 't': NOW.isoformat()}},
            'GOOD': {'latestTrade': {'p': 101, 't': (NOW-timedelta(seconds=2)).isoformat()},
                     'prevDailyBar': {'c': 'bad close'}},
            'FLAG': {'latestTrade': {'p': True, 't': NOW.isoformat()}},
            'CROSS': {'latestQuote': {'bp': 104, 'ap': 102, 't': NOW.isoformat()}},
            'ONESIDE': {'latestQuote': {'bp': 104, 't': NOW.isoformat()}},
        })
        quotes = provider.get_live_quotes(['BAD', 'GOOD', 'FLAG', 'CROSS', 'ONESIDE'])
        self.assertEqual(set(quotes), {'GOOD'})
        self.assertEqual(quotes['GOOD']['current_price'], 101)
        self.assertEqual(quotes['GOOD']['observed_at'], (NOW-timedelta(seconds=2)).isoformat())
        self.assertIsNone(quotes['GOOD']['change_percent'])
        self.assertEqual(provider._http.get.call_count, 1)
        self.assertEqual(provider._http.get.call_args.kwargs['params']['feed'], 'iex')

    def test_newer_midpoint_is_labeled_and_old_trade_time_is_never_rejuvenated(self):
        old = NOW-timedelta(hours=1)
        provider = self.provider({
            'MID': {'latestTrade': {'p': 99, 't': old.isoformat()},
                    'latestQuote': {'bp': 100, 'ap': 102, 't': (NOW-timedelta(seconds=1)).isoformat()}},
            'OLD': {'latestTrade': {'p': 98, 't': old.isoformat()}},
            'FUTURE': {'latestTrade': {'p': 100, 't': (NOW+timedelta(seconds=1)).isoformat()}},
            'NAIVE': {'latestTrade': {'p': 100, 't': '2026-12-29T16:00:00'}},
        })
        quotes = provider.get_live_quotes(['MID', 'OLD', 'FUTURE', 'NAIVE'])
        self.assertEqual(set(quotes), {'MID', 'OLD'})
        self.assertEqual(quotes['MID']['current_price'], 101)
        self.assertEqual(quotes['MID']['quote_kind'], 'bid_ask_midpoint')
        reported_trade = quotes['MID']['latest_trade_quote']
        self.assertEqual(reported_trade['observed_at'], old.isoformat())
        self.assertEqual(reported_trade['current_price'], 99)
        self.assertEqual(reported_trade['quote_kind'], 'latest_trade')
        self.assertEqual(reported_trade['feed'], 'iex')
        self.assertTrue(reported_trade['is_stale'])
        self.assertEqual(quotes['OLD']['quote_kind'], 'latest_trade')
        self.assertEqual(quotes['OLD']['observed_at'], old.isoformat())
        self.assertEqual(quotes['OLD']['data_status'], 'stale')
        self.assertTrue(quotes['OLD']['is_stale'])

    def test_class_share_alias_preserves_watch_symbol_in_both_market_data_calls(self):
        provider = self.provider({'BRK.B': {'latestTrade': {'p': 500, 't': NOW.isoformat()}},
                                  'AAPL': {'latestTrade': {'p': 101, 't': NOW.isoformat()}}})

        quotes = provider.get_live_quotes(['BRK-B', 'AAPL'])

        self.assertEqual(provider._http.get.call_args.kwargs['params']['symbols'], 'BRK.B,AAPL')
        self.assertEqual(quotes['BRK-B']['symbol'], 'BRK-B')
        self.assertEqual(quotes['BRK-B']['current_price'], 500)
        self.assertEqual(quotes['AAPL']['current_price'], 101)

        berkshire = {'t': NOW.isoformat(), 'c': 500}
        apple = {'t': NOW.isoformat(), 'c': 101}
        provider._research_data = Mock(return_value={'bars': {'BRK.B': [berkshire], 'AAPL': [apple]}})

        bars = provider.get_research_bars(['BRK-B', 'BRK.B', 'AAPL'], '1Min', NOW, NOW+timedelta(minutes=1))

        self.assertEqual(provider._research_data.call_args.args[1]['symbols'], 'AAPL,BRK.B')
        self.assertEqual(bars, {'BRK-B': [berkshire], 'BRK.B': [berkshire], 'AAPL': [apple]})


class WatchlistRefreshBookIsolationTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        root = Path(self.folder.name)
        self.config = SimpleNamespace(**{key: getattr(Config, key) for key in dir(Config) if key.isupper()})
        self.config.SWING_CAMPAIGN_DB_PATH = str(root/'trading.db')
        self.config.DIVIDEND_PORTFOLIO_DB_PATH = str(root/'dividend.db')
        self.config.LIVE_DASHBOARD_DB_PATH = str(root/'unused-live.db')
        self.config.SWING_CAMPAIGN_START_DATE = self.config.DIVIDEND_PORTFOLIO_START_DATE = '2026-12-28'
        self.config.SWING_CAMPAIGN_ENABLED = True
        self.config.ALPACA_API_KEY, self.config.ALPACA_SECRET_KEY = 'fixture-key', 'fixture-secret'
        self.config.ALPACA_DATA_FEED, self.config.USE_ALPACA_MARKET_DATA = 'iex', True
        self.now = NOW
        self.trading = SwingCampaign(self.config.SWING_CAMPAIGN_DB_PATH,
                                     config=self.config, clock=lambda: self.now)
        self.trading.process_scan([{'symbol': 'ABC', 'sector': 'Technology', 'entry_price': 100,
            'stop_loss': 95, 'target_price': 112.5, 'generated_at': NOW.isoformat()}],
            {'ABC': {'price': 100, 'observed_at': NOW.isoformat()}}, now=NOW)
        self.dividend = DividendPortfolio(self.config.DIVIDEND_PORTFOLIO_DB_PATH,
                                         config=self.config, clock=lambda: self.now)
        self.dividend.record_paper_buy('JNJ', 10, 100, NOW, 'fixture observation', now=NOW)
        self.research_path = root/'research.db'
        with sqlite3.connect(self.research_path) as conn:
            conn.execute('CREATE TABLE research(run_id TEXT PRIMARY KEY, score REAL, stop REAL, target REAL)')
            conn.execute('INSERT INTO research VALUES(?,?,?,?)', ('fixture-original', 42, 95, 112.5))
        self.provider = SimpleNamespace(get_live_quotes=Mock(side_effect=lambda symbols: {
            symbol: {'current_price': 103, 'quote_kind': 'latest_trade', 'source': 'alpaca_snapshot',
                     'feed': 'iex', 'observed_at': self.now.isoformat()} for symbol in symbols}))
        self.service = WatchlistQuoteService(config=self.config, provider=self.provider, clock=lambda: self.now)
        signature = tuple(getattr(self.config, key) for key in
            ('USE_ALPACA_MARKET_DATA', 'ALPACA_API_KEY', 'ALPACA_SECRET_KEY', 'ALPACA_DATA_FEED'))
        for name, value in (('Config', Mock(return_value=self.config)),
                            ('_watchlist_quote_service', self.service),
                            ('_watchlist_quote_signature', signature)):
            fixture = patch.object(app, name, value)
            fixture.start()
            self.addCleanup(fixture.stop)
        self.client = app.app.test_client()

    def hashes(self):
        paths = (self.config.SWING_CAMPAIGN_DB_PATH, self.config.DIVIDEND_PORTFOLIO_DB_PATH,
                 self.research_path)
        return {str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in paths}

    def test_repeated_quote_requests_never_fill_stop_or_target_or_rerun_research(self):
        self.assertEqual(len(self.trading.status(NOW)['positions']), 1)
        before = self.hashes()
        with patch.object(app, 'TradingAgent') as agent, \
             patch('swing_runner.SwingCampaignMonitor.scan') as trading_scan, \
             patch('dividend_runner.DividendPortfolioMonitor.scan') as dividend_scan, \
             patch('recommendation_engine.TopRecommendationEngine.get_top_recommendations') as research:
            for price in (103, 150, 1):
                self.now += timedelta(seconds=5)
                self.provider.get_live_quotes.side_effect = lambda symbols, value=price: {
                    symbol: {'current_price': value, 'quote_kind': 'latest_trade', 'source': 'alpaca_snapshot',
                             'feed': 'iex', 'observed_at': self.now.isoformat()} for symbol in symbols}
                response = self.client.get('/api/watchlist/quotes?symbols=ABC,JNJ')
                self.assertEqual(response.status_code, 200)
                payload = response.get_json()
                self.assertTrue(payload['read_only'])
                self.assertEqual(payload['quotes'][0]['price'], price)
                self.assertIn('no-store', response.headers['Cache-Control'])
            agent.assert_not_called()
            trading_scan.assert_not_called()
            dividend_scan.assert_not_called()
            research.assert_not_called()
        self.assertEqual(self.hashes(), before)
        self.assertFalse(Path(self.config.LIVE_DASHBOARD_DB_PATH).exists())

    def test_invalid_requests_fetch_nothing_and_do_not_create_missing_ledgers(self):
        before = self.hashes()
        self.config.SWING_CAMPAIGN_DB_PATH = str(Path(self.folder.name)/'missing-trading.db')
        self.config.DIVIDEND_PORTFOLIO_DB_PATH = str(Path(self.folder.name)/'missing-income.db')
        for query in ('', '?symbols=', '?symbols=AAPL,,JNJ', '?symbols=../private',
                      '?symbols='+','.join('S'+str(i) for i in range(51))):
            with self.subTest(query=query):
                response = self.client.get('/api/watchlist/quotes'+query)
                self.assertEqual(response.status_code, 400)
        self.provider.get_live_quotes.assert_not_called()
        response = self.client.get('/api/watchlist/quotes?symbols=AAPL')
        self.assertEqual(response.status_code, 200)
        self.assertFalse(Path(self.config.SWING_CAMPAIGN_DB_PATH).exists())
        self.assertFalse(Path(self.config.DIVIDEND_PORTFOLIO_DB_PATH).exists())
        self.assertFalse(Path(self.config.LIVE_DASHBOARD_DB_PATH).exists())
        self.assertEqual({str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in before}, before)

    def test_failed_refresh_retains_source_time_and_labels_the_old_price_stale(self):
        first = self.client.get('/api/watchlist/quotes?symbols=ABC').get_json()['quotes'][0]
        self.now += timedelta(seconds=5)
        self.provider.get_live_quotes.side_effect = RuntimeError('fixture-sensitive-provider-error')
        response = self.client.get('/api/watchlist/quotes?symbols=ABC')
        self.assertEqual(response.status_code, 200)
        row = response.get_json()['quotes'][0]
        self.assertEqual(row['price'], first['price'])
        self.assertEqual(row['observed_at'], first['observed_at'])
        self.assertEqual(row['fetched_at'], first['fetched_at'])
        self.assertTrue(row['is_stale'])
        self.assertNotIn('fixture-sensitive-provider-error', response.get_data(as_text=True))

    def test_nanosecond_prices_value_real_holdings_without_changing_any_saved_book(self):
        self.now += timedelta(seconds=1)
        observed = '2026-12-29T16:00:00.999999999Z'
        self.provider.get_live_quotes.side_effect = lambda symbols: {
            symbol: {'current_price': 150 if symbol == 'ABC' else 103,
                     'quote_kind': 'latest_trade', 'source': 'alpaca_snapshot',
                     'feed': 'iex', 'observed_at': observed} for symbol in symbols}
        before = self.hashes()
        response = self.client.get('/api/watchlist/quotes?symbols=ABC,JNJ')
        self.assertEqual(response.status_code, 200, response.get_json())
        quotes = response.get_json()['quotes']
        self.assertEqual(quotes[0]['observed_at'], observed.replace('Z', '+00:00'))
        books = read_paper_books(self.config, self.now)
        valued = LiveDashboardService._value(books, quotes, self.now)
        for book, price in (('trading', 150), ('dividend', 103)):
            quantity = books[book]['positions'][0]['quantity']
            self.assertAlmostEqual(valued[book]['equity'], books[book]['equity']+quantity*(price-100))
            self.assertFalse(valued[book]['marks_stale'])
        self.now += timedelta(seconds=5)
        self.provider.get_live_quotes.side_effect = lambda symbols: {
            symbol: {'current_price': 1, 'quote_kind': 'latest_trade', 'source': 'alpaca_snapshot',
                     'feed': 'iex', 'observed_at': observed.replace('999999999', '999999001')}
            for symbol in symbols}
        cached = self.client.get('/api/watchlist/quotes?symbols=ABC,JNJ').get_json()['quotes']
        self.assertEqual(cached[0]['price'], 150)
        self.assertEqual(cached[0]['observed_at'], quotes[0]['observed_at'])
        self.assertTrue(cached[0]['stale'])
        self.assertEqual(self.hashes(), before)


if __name__ == '__main__':
    unittest.main()
