"""Live estimates must never trade, mutate ledgers or invent chart history."""

from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import warnings

import pandas as pd

import app
from config import Config
from data_provider import MarketDataProvider
from dividend_portfolio import DividendPortfolio
from live_dashboard import LiveDashboardService, read_paper_books
from swing_campaign import SwingCampaign


NOW = datetime(2026, 12, 28, 16, tzinfo=timezone.utc)


class TimestampAndBatchTests(unittest.TestCase):
    def test_nanoseconds_remain_in_observed_time_without_any_conversion_warning(self):
        observed = '2026-12-28T15:59:59.123456789Z'
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = MarketDataProvider._quote_metadata(observed, now=NOW)
            cached = MarketDataProvider._cached_quote_quality(result, now=NOW)
        self.assertEqual(caught, [])
        self.assertEqual(result['observed_at'], '2026-12-28T15:59:59.123456789+00:00')
        self.assertEqual(cached['observed_at'], result['observed_at'])
        self.assertEqual(result['timestamp'].microsecond, 123456)
        self.assertEqual(result['data_status'], 'available')
        future = MarketDataProvider._quote_metadata('2026-12-28T16:00:00.000000001Z', now=NOW)
        self.assertEqual(future['data_status'], 'unavailable')

    def test_ticker_batches_symbols_and_never_upgrades_feed_or_calls_orders(self):
        provider = MarketDataProvider.__new__(MarketDataProvider)
        provider.config = SimpleNamespace(USE_ALPACA_MARKET_DATA=True, ALPACA_API_KEY='test-key',
                                          ALPACA_SECRET_KEY='test-secret', ALPACA_DATA_FEED='iex')
        provider.logger = Mock()
        provider._http = Mock()
        provider._http.get.return_value.json.return_value = {
            'AAPL': {'latestTrade': {'p': 100, 't': NOW.isoformat()}, 'prevDailyBar': {'c': 99}},
            'MSFT': {'latestTrade': {'p': 0}, 'latestQuote': {'bp': 199, 'ap': 201, 't': NOW.isoformat()}}}
        result = provider.get_live_quotes(['AAPL', 'MSFT', 'AAPL', 'https://bad.test', '../ENV'])
        self.assertEqual(set(result), {'AAPL', 'MSFT'})
        self.assertEqual(result['MSFT']['current_price'], 200)
        self.assertEqual(provider._http.get.call_count, 1)
        request = provider._http.get.call_args
        self.assertEqual(request.args[0], 'https://data.alpaca.markets/v2/stocks/snapshots')
        self.assertEqual(request.kwargs['params'], {'symbols': 'AAPL,MSFT', 'feed': 'iex'})
        self.assertFalse(request.kwargs['allow_redirects'])


class LiveDashboardTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.config = SimpleNamespace(**{key: getattr(Config, key) for key in dir(Config) if key.isupper()})
        self.config.SWING_CAMPAIGN_DB_PATH = str(root/'swing.db')
        self.config.DIVIDEND_PORTFOLIO_DB_PATH = str(root/'income.db')
        self.config.LIVE_DASHBOARD_DB_PATH = str(root/'live.db')
        self.config.SWING_CAMPAIGN_START_DATE = self.config.DIVIDEND_PORTFOLIO_START_DATE = '2026-12-28'
        self.now = NOW
        self.trading = SwingCampaign(self.config.SWING_CAMPAIGN_DB_PATH, self.config, clock=lambda: self.now)
        self.income = DividendPortfolio(self.config.DIVIDEND_PORTFOLIO_DB_PATH, self.config, clock=lambda: self.now)
        self.provider = SimpleNamespace(get_live_quotes=Mock(return_value={}))
        self.service = LiveDashboardService(self.config, provider=self.provider, clock=lambda: self.now)
        self.service._market = Mock(return_value={'status': 'open', 'is_open': True})

    def hashes(self):
        return [hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in
                [self.config.SWING_CAMPAIGN_DB_PATH, self.config.DIVIDEND_PORTFOLIO_DB_PATH]]

    def buy_trading(self):
        self.trading.process_scan([{'symbol': 'ABC', 'entry_price': 100, 'stop_loss': 95,
            'target_price': 112.5, 'sector': 'Technology', 'generated_at': NOW.isoformat()}],
            {'ABC': {'price': 100, 'observed_at': NOW.isoformat()}}, now=NOW)

    def test_status_is_local_and_never_creates_cache_or_missing_financial_books(self):
        self.config.SWING_CAMPAIGN_DB_PATH = str(Path(self.temp.name)/'missing-trading.db')
        self.config.DIVIDEND_PORTFOLIO_DB_PATH = str(Path(self.temp.name)/'missing-income.db')
        with patch('broker_integration.AlpacaBroker') as broker:
            state = self.service.status()
        self.assertFalse(state['portfolios']['trading']['available'])
        self.assertIsNone(state['portfolios']['trading']['equity'])
        self.assertEqual(state['history']['points'], [])
        self.provider.get_live_quotes.assert_not_called()
        self.assertFalse(Path(self.config.LIVE_DASHBOARD_DB_PATH).exists())
        self.assertFalse(Path(self.config.SWING_CAMPAIGN_DB_PATH).exists())
        broker.assert_not_called()

    def test_indicative_quote_updates_value_without_changing_ledger_or_filling_trades(self):
        self.buy_trading()
        before = self.hashes()
        base = read_paper_books(self.config, self.now)['trading']
        quantity = base['positions'][0]['quantity']
        self.now += timedelta(seconds=15)
        self.provider.get_live_quotes.return_value = {'ABC': {'current_price': 102, 'change_percent': 2,
            'observed_at': self.now.isoformat(), 'source': 'alpaca_snapshot', 'feed': 'iex'}}
        state = self.service.collect()
        self.assertAlmostEqual(state['portfolios']['trading']['equity'], base['equity']+quantity*2)
        self.assertEqual(state['portfolios']['trading']['ledger_equity'], base['equity'])
        self.assertEqual(state['portfolios']['dividend']['equity'], 25000)
        self.assertEqual(self.hashes(), before)
        self.assertEqual(len(state['history']['points']), 1)
        self.now += timedelta(seconds=15)
        self.assertEqual(len(self.service.collect()['history']['points']), 1)

    def test_stale_and_future_quotes_cannot_pretend_to_be_fresh_held_values(self):
        self.buy_trading()
        base = read_paper_books(self.config, self.now)['trading']['equity']
        self.now += timedelta(minutes=6)
        self.provider.get_live_quotes.return_value = {'ABC': {'current_price': 999,
            'observed_at': (self.now+timedelta(minutes=1)).isoformat(), 'source': 'alpaca_snapshot'}}
        state = self.service.collect()
        self.assertEqual(state['portfolios']['trading']['equity'], base)
        self.assertTrue(state['portfolios']['trading']['marks_stale'])
        self.assertEqual(state['quotes'][0]['data_status'], 'unavailable')

    def test_dividend_receivable_counts_once_without_creating_cash_or_a_payment(self):
        self.income.record_paper_buy('O', 10, 100, NOW, 'Offline quote', now=NOW)
        self.income.record_dividend('O', 1, '2026-12-29', '2027-01-15', NOW,
            'https://www.realtyincome.com/investors/press-releases', now=NOW)
        self.now = NOW+timedelta(days=1)
        expected = self.income.status(now=self.now)
        before = self.hashes()
        state = self.service.collect()['portfolios']['dividend']
        self.assertEqual(state['receivable'], 10)
        self.assertEqual(state['equity'], expected['equity'])
        self.assertEqual(state['cash'], expected['cash'])
        self.assertEqual(self.hashes(), before)

    def test_closed_market_does_not_grow_a_fake_intraday_curve(self):
        self.service._market.return_value = {'status': 'closed', 'is_open': False}
        self.assertEqual(len(self.service.collect()['history']['points']), 1)
        self.now += timedelta(hours=1)
        self.assertEqual(len(self.service.collect()['history']['points']), 1)

    def test_new_ledger_generation_does_not_inherit_previous_curve(self):
        self.service.collect()
        self.config.SWING_CAMPAIGN_DB_PATH = str(Path(self.temp.name)/'new-swing.db')
        SwingCampaign(self.config.SWING_CAMPAIGN_DB_PATH, self.config, clock=lambda: self.now)
        self.assertEqual(self.service.status()['history']['points'], [])

    def test_live_api_reads_local_state_without_constructing_market_or_broker_clients(self):
        with patch.object(app, 'Config', return_value=self.config), \
                patch('data_provider.MarketDataProvider') as provider, patch('broker_integration.AlpacaBroker') as broker:
            response = app.app.test_client().get('/api/market/live?window=1D')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()['portfolios']['trading']['equity'], 25000)
        provider.assert_not_called()
        broker.assert_not_called()

    def test_calendar_requires_tls_and_bad_calendar_cannot_claim_verified_closed_market(self):
        session = Mock()
        service = LiveDashboardService(self.config, provider=self.provider, session=session, clock=lambda: self.now)
        self.config.ALPACA_BASE_URL = 'http://api.alpaca.markets'
        state = service._market(self.now)
        self.assertFalse(state['verified'])
        self.assertEqual(state['status'], 'unknown')
        session.get.assert_not_called()
        self.config.ALPACA_BASE_URL = 'https://paper-api.alpaca.markets'
        self.config.ALPACA_API_KEY = self.config.ALPACA_SECRET_KEY = 'test-only'
        service._market_cache_at = None
        session.get.return_value.json.return_value = [{'date': '2026-12-28', 'open': 'bad-time', 'close': '16:00'}]
        state = service._market(self.now)
        self.assertFalse(state['verified'])
        self.assertEqual(state['status'], 'unknown')

    def test_clock_rollback_does_not_display_a_future_cache_or_chart_point(self):
        self.service.collect()
        self.now -= timedelta(minutes=1)
        state = self.service.status()
        self.assertEqual(state['history']['points'], [])
        self.assertEqual(state['as_of'], self.now.isoformat())


if __name__ == '__main__':
    unittest.main()
