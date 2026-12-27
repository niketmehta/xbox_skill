"""Earnings dates remain sourced and usable with Alpaca-primary price data."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from data_provider import MarketDataProvider
from market_events import MarketEventStore
from trading_strategy import TradingStrategy


NOW = datetime(2026, 12, 28, 16, tzinfo=timezone.utc)


class EarningsContextTests(unittest.TestCase):
    def test_alpaca_primary_uses_local_sourced_calendar_without_yahoo_or_network(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = Path(folder)/'events.db'
            store = MarketEventStore(path, clock=lambda: NOW)
            store.upsert_calendar([{'id': 'earnings:ABC', 'source': 'earnings', 'symbols': ['ABC'],
                'source_url': 'https://www.alphavantage.co/documentation/', 'headline': 'ABC earnings date',
                'event_type': 'earnings', 'event_at': NOW+timedelta(days=3), 'fetched_at': NOW,
                'time_precision': 'date', 'date_precision': 'date', 'event_date': '2026-12-31'}])
            provider = MarketDataProvider.__new__(MarketDataProvider)
            provider.config = SimpleNamespace(MARKET_EVENTS_ENABLED=True, MARKET_EVENTS_DB_PATH=str(path),
                                               MARKET_DATA_PRIMARY='alpaca')
            with patch('data_provider.datetime') as clock, patch('data_provider._get_yfinance') as yahoo:
                clock.now.return_value = NOW
                clock.fromisoformat.side_effect = datetime.fromisoformat
                result = provider.get_earnings_context('ABC')
                self.assertEqual(result['data_status'], 'available')
                self.assertEqual(result['source'], 'earnings')
                self.assertIsNotNone(provider.get_next_earnings_date('ABC').tzinfo)
                yahoo.assert_not_called()
                clock.now.return_value = NOW+timedelta(days=4)
                self.assertEqual(provider.get_earnings_context('ABC')['data_status'], 'unavailable')

    def test_missing_local_calendar_remains_unknown_without_creating_a_database(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = Path(folder)/'missing.db'
            provider = MarketDataProvider.__new__(MarketDataProvider)
            provider.config = SimpleNamespace(MARKET_EVENTS_ENABLED=True, MARKET_EVENTS_DB_PATH=str(path))
            self.assertIsNone(provider.get_next_earnings_date('ABC'))
            self.assertFalse(path.exists())

    def test_aware_earnings_date_adds_risk_instead_of_silently_failing(self):
        strategy = TradingStrategy.__new__(TradingStrategy)
        tomorrow = pd.Timestamp.now(tz='America/New_York').normalize()+pd.Timedelta(days=1, hours=12)
        strategy.data_provider = SimpleNamespace(get_next_earnings_date=Mock(return_value=tomorrow.to_pydatetime()))
        strategy._get_market_regime = Mock(return_value={'regime': 'NORMAL'})
        result = strategy._assess_risk(pd.DataFrame({'Close': [100]*30}),
            {'current_price': 100, 'volume': 1000000, 'avg_volume': 1000000, 'market_cap': 100e9}, 'ABC')
        self.assertEqual(result['score'], 3)
        self.assertTrue(any('Earnings in 1 days' in factor for factor in result['factors']))

    def test_dictionary_shaped_legacy_yahoo_calendar_is_supported(self):
        provider = MarketDataProvider.__new__(MarketDataProvider)
        provider.config = SimpleNamespace(MARKET_EVENTS_ENABLED=False)
        provider.logger = Mock()
        provider._prefer_yahoo = Mock(return_value=True)
        with patch('data_provider._get_yfinance') as yahoo:
            yahoo.return_value.Ticker.return_value.calendar = {'Earnings Date': [NOW+timedelta(days=2)]}
            result = provider.get_earnings_context('ABC')
        self.assertEqual(result['data_status'], 'available')
        self.assertEqual(result['source'], 'Yahoo calendar')


if __name__ == '__main__':
    unittest.main()
