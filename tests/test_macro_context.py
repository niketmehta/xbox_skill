import logging
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import requests

from data_provider import MarketDataProvider
from macro_context import MacroContextProvider
from trading_strategy import TradingStrategy


NOW = datetime(2026, 12, 20, 19, tzinfo=timezone.utc)


def response(csv):
    return SimpleNamespace(text=csv, raise_for_status=Mock())


class MarketRegimeDataTests(unittest.TestCase):
    def provider(self, value=20, day='2026-12-18'):
        provider = MarketDataProvider.__new__(MarketDataProvider)
        provider.config = SimpleNamespace(
            VIX_LOW=15, VIX_MODERATE=25, VIX_HIGH=35,
            VIX_CBOE_FALLBACK_ENABLED=False)
        provider.logger = logging.getLogger('test')
        provider._clock = Mock(return_value=NOW)
        provider._http = Mock()
        provider._regime_cache = None
        provider._regime_cache_time = None
        provider._get_history = Mock(return_value=pd.DataFrame(
            {'Close': [value]}, index=pd.to_datetime([day])))
        return provider

    def test_no_history_cannot_fabricate_normal_regime(self):
        provider = self.provider()
        provider._get_history.return_value = pd.DataFrame()
        result = provider.get_market_regime()
        self.assertIsNone(result['vix'])
        self.assertEqual(result['regime'], 'UNKNOWN')
        self.assertEqual(result['data_status'], 'unavailable')
        self.assertEqual(result['position_multiplier'], .8)
        self.assertIn('not_observed', result['position_multiplier_basis'])
        self.assertIsNone(result['observed_at'])
        self.assertEqual(result['fetched_at'], NOW.isoformat())
        provider._http.get.assert_not_called()

    def test_valid_daily_closes_use_existing_bands(self):
        for value, regime, multiplier in (
                (14.9, 'LOW_VOL', 1), (15, 'NORMAL', .8),
                (25, 'HIGH_VOL', .5), (35, 'EXTREME_FEAR', .25)):
            with self.subTest(value=value):
                result = self.provider(value).get_market_regime()
                self.assertEqual(result['regime'], regime)
                self.assertEqual(result['vix'], value)
                self.assertEqual(result['position_multiplier'], multiplier)
                self.assertEqual(result['data_status'], 'available')
                self.assertFalse(result['is_stale'])
                self.assertEqual(result['observed_at'], '2026-12-18')
                self.assertEqual(result['observation_type'], 'completed_daily_close')

    def test_nonfinite_nonpositive_and_future_vix_are_unknown(self):
        for value in (float('nan'), float('inf'), 0, -1):
            with self.subTest(value=value):
                self.assertEqual(self.provider(value).get_market_regime()['regime'],
                                 'UNKNOWN')
        result = self.provider(day='2026-12-21').get_market_regime()
        self.assertIsNone(result['vix'])
        self.assertIn('Future-dated', result['reason'])

    def test_stale_history_is_flagged_and_weekend_grace_is_bounded(self):
        self.assertEqual(self.provider(day='2026-12-16').get_market_regime()[
            'data_status'], 'available')
        result = self.provider(day='2026-12-15').get_market_regime()
        self.assertEqual(result['regime'], 'UNKNOWN')
        self.assertEqual(result['data_status'], 'stale')
        self.assertTrue(result['is_stale'])
        self.assertIsNone(result['vix'])

    def test_unknown_stale_results_are_cached_without_retrying_each_stock(self):
        provider = self.provider(day='2026-12-15')
        provider.get_market_regime()
        provider.get_market_regime()
        self.assertEqual(provider._get_history.call_count, 1)

    def test_failed_refresh_marks_last_good_as_stale_not_fresh(self):
        provider = self.provider(31)
        provider.get_market_regime()
        provider._clock.return_value = NOW + timedelta(minutes=6)
        provider._get_history.return_value = pd.DataFrame()
        result = provider.get_market_regime()
        self.assertEqual(result['regime'], 'UNKNOWN')
        self.assertEqual(result['data_status'], 'stale')
        self.assertEqual(result['last_known_vix'], 31)
        self.assertIsNone(result['vix'])

    def test_cached_daily_observation_is_rechecked_on_new_day(self):
        provider = self.provider(day='2026-12-16')
        provider._clock.return_value = datetime(2026, 12, 21, 4, 59, tzinfo=timezone.utc)
        self.assertEqual(provider.get_market_regime()['data_status'], 'available')
        provider._clock.return_value += timedelta(minutes=2)
        result = provider.get_market_regime()
        self.assertEqual(result['data_status'], 'stale')
        self.assertIsNone(result['vix'])

    def test_official_cboe_fallback_and_incomplete_today_bar(self):
        provider = self.provider()
        provider.config.VIX_CBOE_FALLBACK_ENABLED = True
        provider._clock.return_value = datetime(2026, 12, 21, 17, tzinfo=timezone.utc)
        provider._get_history.return_value = pd.DataFrame()
        provider._http.get.return_value = response(
            'DATE,OPEN,HIGH,LOW,CLOSE\n'
            '12/18/2026,20,22,19,21\n12/21/2026,22,30,21,29\n')
        result = provider.get_market_regime()
        self.assertEqual(result['vix'], 21)
        self.assertEqual(result['observed_at'], '2026-12-18')
        self.assertEqual(result['source'], 'cboe_daily_csv')
        provider._http.get.assert_called_once_with(provider.CBOE_VIX_URL, timeout=5)

    def test_cboe_timeout_or_malformed_csv_cannot_invent_data(self):
        for payload in (requests.Timeout('timeout'), response('x,y\n1,2\n')):
            with self.subTest(payload=type(payload).__name__):
                provider = self.provider()
                provider.config.VIX_CBOE_FALLBACK_ENABLED = True
                provider._get_history.return_value = pd.DataFrame()
                if isinstance(payload, Exception):
                    provider._http.get.side_effect = payload
                else:
                    provider._http.get.return_value = payload
                result = provider.get_market_regime()
                self.assertIsNone(result['vix'])
                self.assertEqual(result['regime'], 'UNKNOWN')


class MacroContextTests(unittest.TestCase):
    def provider(self, payloads=None):
        session = Mock()
        payloads = payloads or {}

        def get(url, params, timeout):
            self.assertEqual(url, MacroContextProvider.CSV_URL)
            self.assertEqual(timeout, 5)
            series = params['id']
            default_day = '2026-11-01' if series in ('CPIAUCSL', 'UNRATE') else '2026-12-18'
            csv = payloads.get(series, f'observation_date,{series}\n{default_day},4.0\n')
            if isinstance(csv, Exception):
                raise csv
            return response(csv)

        session.get.side_effect = get
        config = SimpleNamespace(MACRO_CONTEXT_ENABLED=True)
        return MacroContextProvider(config, session, clock=lambda: NOW), session

    def test_disabled_by_default_never_fetches(self):
        session = Mock()
        result = MacroContextProvider(session=session).get_context()
        self.assertFalse(result['enabled'])
        self.assertEqual(result['data_status'], 'disabled')
        self.assertEqual(result['series'], {})
        session.get.assert_not_called()

    def test_real_observation_metadata_and_hour_cache(self):
        provider, session = self.provider({'DFF':
            'observation_date,DFF\n2026-12-17,4.1\n2026-12-18,4.2\n'})
        result = provider.get_context()
        self.assertEqual(result['data_status'], 'available')
        self.assertEqual(result['fetched_at'], NOW.isoformat())
        rate = result['series']['DFF']
        self.assertEqual(rate['value'], 4.2)
        self.assertEqual(rate['observed_at'], '2026-12-18')
        self.assertAlmostEqual(rate['change'], .1)
        self.assertIn('not the announced FOMC', rate['interpretation'])
        self.assertIsNone(rate['publication_time'])
        self.assertFalse(result['point_in_time'])
        self.assertFalse(result['affects_strategy'])
        self.assertIn('Latest revised', result['basis'])
        provider.get_context()['series']['DFF']['value'] = 999
        self.assertEqual(provider.get_context()['series']['DFF']['value'], 4.2)
        self.assertEqual(session.get.call_count, 5)
        provider._clock = lambda: NOW + timedelta(hours=1)
        provider.get_context()
        self.assertEqual(session.get.call_count, 10)

    def test_cpi_yoy_uses_matching_year_month_observations(self):
        dates = pd.date_range('2025-10-01', periods=14, freq='MS')
        rows = '\n'.join(f'{day.date().isoformat()},{300+i}'
                         for i, day in enumerate(dates))
        provider, _ = self.provider({'CPIAUCSL': 'observation_date,CPIAUCSL\n' + rows})
        cpi = provider.get_context()['series']['CPIAUCSL']
        self.assertAlmostEqual(cpi['year_over_year_pct'], (313 / 301 - 1) * 100)
        self.assertAlmostEqual(cpi['previous_year_over_year_pct'], 4)
        provider, _ = self.provider()
        self.assertIsNone(provider.get_context()['series']['CPIAUCSL'][
            'year_over_year_pct'])

    def test_missing_base_month_does_not_use_arbitrary_twelve_rows(self):
        dates = pd.date_range('2025-09-01', periods=15, freq='MS')
        rows = '\n'.join(f'{day.date().isoformat()},{300+i}'
                         for i, day in enumerate(dates) if day.month != 11 or day.year != 2025)
        provider, _ = self.provider({'CPIAUCSL': 'DATE,CPIAUCSL\n' + rows})
        self.assertIsNone(provider.get_context()['series']['CPIAUCSL'][
            'year_over_year_pct'])

    def test_stale_series_withholds_value_and_reports_last_known(self):
        provider, _ = self.provider({
            'DFF': 'observation_date,DFF\n2026-12-01,4.5\n',
            'UNRATE': 'observation_date,UNRATE\n2026-09-01,4.5\n'})
        result = provider.get_context()
        self.assertEqual(result['data_status'], 'partial')
        for series in ('DFF', 'UNRATE'):
            entry = result['series'][series]
            self.assertEqual(entry['data_status'], 'stale')
            self.assertTrue(entry['is_stale'])
            self.assertIsNone(entry['value'])
            self.assertEqual(entry['last_known_value'], 4.5)

    def test_future_nonfinite_malformed_and_missing_series_are_unavailable(self):
        payloads = {
            'DFF': 'observation_date,DFF\n2026-12-21,4.1\n',
            'DGS2': 'observation_date,DGS2\n2026-12-18,NaN\n',
            'DGS10': 'unexpected,headers\n1,2\n',
            'CPIAUCSL': 'DATE,CPIAUCSL\nnot-a-date,310\n',
            'UNRATE': 'DATE,UNRATE\n2026-11-01,.\n',
        }
        provider, _ = self.provider(payloads)
        result = provider.get_context()
        self.assertEqual(result['data_status'], 'unavailable')
        for entry in result['series'].values():
            self.assertIsNone(entry['value'])
            self.assertEqual(entry['data_status'], 'unavailable')

    def test_timeouts_never_fabricate_a_calm_macro_state(self):
        provider, _ = self.provider({series: requests.Timeout('timeout')
                                     for series in MacroContextProvider.SERIES})
        result = provider.get_context()
        self.assertEqual(result['data_status'], 'unavailable')
        self.assertNotIn('regime', result)
        self.assertTrue(all(item['value'] is None for item in result['series'].values()))

    def test_unknown_series_cannot_change_destination(self):
        provider, session = self.provider()
        with self.assertRaises(ValueError):
            provider._fetch_series('https://untrusted.example', NOW)
        session.get.assert_not_called()

    def test_holiday_missing_marker_uses_latest_actual_observation(self):
        provider, _ = self.provider({'DGS2':
            'observation_date,DGS2\n2026-12-17,4.0\n2026-12-18,.\n'})
        entry = provider.get_context()['series']['DGS2']
        self.assertEqual(entry['value'], 4)
        self.assertEqual(entry['observed_at'], '2026-12-17')


class TradingContextIntegrationTests(unittest.TestCase):
    def test_missing_optional_macro_provider_cannot_break_analysis(self):
        strategy = TradingStrategy(SimpleNamespace())
        result = strategy._get_macro_context()
        self.assertEqual(result['data_status'], 'unavailable')
        self.assertFalse(result['affects_strategy'])

    def test_strategy_does_not_extend_provider_regime_cache(self):
        provider = SimpleNamespace(get_market_regime=Mock(side_effect=[
            {'regime': 'UNKNOWN'}, {'regime': 'NORMAL', 'vix': 20}]))
        strategy = TradingStrategy(provider)
        self.assertEqual(strategy._get_market_regime()['regime'], 'UNKNOWN')
        self.assertEqual(strategy._get_market_regime()['regime'], 'NORMAL')


if __name__ == '__main__':
    unittest.main()
