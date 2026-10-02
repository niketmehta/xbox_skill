import logging
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd

from data_provider import MarketDataProvider


class AlpacaQuoteTests(unittest.TestCase):
    def _provider(self, api):
        provider = MarketDataProvider.__new__(MarketDataProvider)
        provider.config = SimpleNamespace(ALPACA_DATA_FEED="iex")
        provider.logger = logging.getLogger("test")
        provider._get_alpaca_api = Mock(return_value=api)
        provider._fetch_alpaca_history = Mock(return_value=pd.DataFrame())
        return provider

    def test_uses_latest_snapshot_trade_quote_and_previous_close(self):
        quote_time = datetime(2026, 10, 2, 16, 30, tzinfo=timezone.utc)
        snapshot = SimpleNamespace(
            latest_trade=SimpleNamespace(price=101.25, timestamp=quote_time),
            latest_quote=SimpleNamespace(bid_price=101.20, ask_price=101.30),
            daily_bar=SimpleNamespace(volume=123456),
            prev_daily_bar=SimpleNamespace(close=100.00),
        )
        api = SimpleNamespace(get_snapshot=Mock(return_value=snapshot))
        provider = self._provider(api)

        result = provider._get_alpaca_quote("brk-b")

        api.get_snapshot.assert_called_once_with("BRK.B", feed="iex")
        provider._fetch_alpaca_history.assert_not_called()
        self.assertEqual(result["source"], "alpaca_snapshot")
        self.assertEqual(result["current_price"], 101.25)
        self.assertEqual(result["previous_close"], 100.00)
        self.assertAlmostEqual(result["change_percent"], 1.25)
        self.assertEqual(result["bid"], 101.20)
        self.assertEqual(result["ask"], 101.30)
        self.assertEqual(result["volume"], 123456)
        self.assertEqual(result["timestamp"], quote_time)

    def test_uses_quote_midpoint_when_latest_trade_is_missing(self):
        snapshot = SimpleNamespace(
            latest_trade=None,
            latest_quote=SimpleNamespace(
                bid_price=49.90,
                ask_price=50.10,
                timestamp=datetime(2026, 10, 2, tzinfo=timezone.utc),
            ),
            daily_bar=None,
            prev_daily_bar=SimpleNamespace(close=49.00),
        )
        provider = self._provider(SimpleNamespace(get_snapshot=Mock(return_value=snapshot)))

        result = provider._get_alpaca_quote("ABC")

        self.assertEqual(result["current_price"], 50.00)
        self.assertEqual(result["source"], "alpaca_snapshot")

    def test_falls_back_to_daily_history_when_snapshot_fails(self):
        api = SimpleNamespace(get_snapshot=Mock(side_effect=RuntimeError("unavailable")))
        provider = self._provider(api)
        provider._fetch_alpaca_history.return_value = pd.DataFrame(
            {
                "Close": [98.0, 100.0],
                "Volume": [1000, 1200],
            }
        )

        result = provider._get_alpaca_quote("ABC")

        self.assertEqual(result["current_price"], 100.0)
        self.assertEqual(result["previous_close"], 98.0)
        self.assertEqual(result["source"], "alpaca_daily_fallback")


if __name__ == "__main__":
    unittest.main()
