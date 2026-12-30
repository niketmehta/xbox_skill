"""Research breakout levels use prior sessions, never the candle being tested."""

from datetime import datetime, timezone
import unittest
from unittest.mock import patch

import pandas as pd

from trading_strategy import TradingStrategy


NOW = datetime(2026, 12, 30, 16, tzinfo=timezone.utc)


class BreakoutCompletedSessionTests(unittest.TestCase):
    def setUp(self):
        self.strategy = TradingStrategy.__new__(TradingStrategy)
        self.completed = pd.DataFrame({
            'Open': 97.0, 'High': 100.0, 'Low': 90.0, 'Close': 98.0,
            'Volume': 1000.0, 'Pct_from_52w_high': -10.0,
        }, index=pd.bdate_range(end='2026-12-29', periods=45))
        self.completed.loc[self.completed.index[-3:], 'Volume'] = 2000.0

    def with_rows(self, *days):
        additions = pd.DataFrame({
            'Open': 110.0, 'High': 500.0, 'Low': 1.0, 'Close': 120.0,
            'Volume': 1.0, 'Pct_from_52w_high': 0.0,
        }, index=pd.to_datetime(list(days)))
        return pd.concat([self.completed, additions])

    def analyze(self, data, price=102.0, **options):
        return self.strategy._breakout_strategy(data, {'current_price': price},
                                                as_of=options.pop('as_of', NOW), **options)

    def test_partial_and_future_candles_do_not_move_the_reference_or_volume_vote(self):
        before = self.completed.copy(deep=True)
        original = self.analyze(self.completed)
        with_active = self.analyze(self.with_rows('2026-12-30'))
        with_future = self.analyze(self.with_rows('2026-12-30', '2026-12-31', '2027-01-04'))
        self.assertEqual(original, with_active)
        self.assertEqual(original, with_future)
        self.assertEqual(original['resistance'], 100)
        self.assertEqual(original['support'], 90)
        self.assertTrue(original['volume_confirmation'])
        pd.testing.assert_frame_equal(before, self.completed)

    def test_genuine_breakout_uses_the_unchanged_threshold_and_strength_formula(self):
        result = self.analyze(self.with_rows('2026-12-30'))
        self.assertEqual(result['signal'], 'BUY')
        self.assertEqual(result['score'], 4)
        self.assertEqual(result['strength'], 80)
        self.assertEqual(result['reference_lookback_sessions'], 30)
        self.assertEqual(result['reference_session_date'], '2026-12-29')
        self.assertEqual(result['analysis_session_date'], '2026-12-30')
        self.assertEqual(self.analyze(self.completed, price=100.1)['signal'], 'HOLD')

    def test_missing_quote_price_cannot_fall_back_to_a_partial_or_future_close(self):
        original = self.strategy._breakout_strategy(self.completed, {}, as_of=NOW)
        extended = self.strategy._breakout_strategy(self.with_rows('2026-12-30', '2026-12-31'), {}, as_of=NOW)
        self.assertEqual(original, extended)
        self.assertEqual(extended['signal'], 'HOLD')

    def test_invalid_session_labels_are_dropped_without_losing_valid_completed_rows(self):
        bad = pd.DataFrame({'High': [1000, 2000], 'Low': [1, 1], 'Close': [500, 1500],
                            'Volume': [1, 1], 'Pct_from_52w_high': [0, 0]},
                           index=pd.Index([pd.NaT, 'not-a-session']))
        self.assertEqual(self.analyze(pd.concat([self.completed, bad])), self.analyze(self.completed))

    def test_default_analysis_clock_is_independent_of_the_quote_retrieval_timestamp(self):
        quote = {'current_price': 102, 'timestamp': '2027-01-05T16:00:00Z',
                 'fetched_at': '2027-01-05T16:00:00Z'}
        with patch('trading_strategy.datetime') as clock:
            clock.now.return_value = NOW
            result = self.strategy._breakout_strategy(self.with_rows('2026-12-30', '2026-12-31'), quote)
        clock.now.assert_called_once_with(timezone.utc)
        self.assertEqual(result['analysis_session_date'], '2026-12-30')
        self.assertEqual(result['resistance'], 100)

    def test_new_york_session_date_controls_the_utc_midnight_boundary(self):
        # It is still December 30 in New York; using the UTC date would leak
        # the December 30 candle into the prior-session reference.
        clock = datetime(2026, 12, 31, 0, 30, tzinfo=timezone.utc)
        result = self.analyze(self.with_rows('2026-12-30'), as_of=clock)
        self.assertEqual(result['analysis_session_date'], '2026-12-30')
        self.assertEqual(result['reference_session_date'], '2026-12-29')

    def test_aware_daily_indexes_remain_exchange_session_labels(self):
        data = self.with_rows('2026-12-30')
        for zone in ('UTC', 'America/New_York'):
            with self.subTest(zone=zone):
                frame = data.copy()
                frame.index = frame.index.tz_localize(zone)
                self.assertEqual(self.analyze(frame), self.analyze(data))

    def test_current_candle_cannot_supply_the_missing_twentieth_completed_session(self):
        data = self.with_rows('2026-12-30').tail(20)
        result = self.analyze(data)
        self.assertEqual(result['signal'], 'HOLD')
        self.assertEqual(result['score'], 0)

    def test_month_workflow_keeps_its_existing_reference_and_volume_semantics(self):
        data = self.with_rows('2026-12-30', '2026-12-31')
        result = self.analyze(data, horizon='MONTH')
        self.assertEqual(result['resistance'], 500)
        self.assertEqual(result['support'], 1)
        self.assertNotIn('reference_basis', result)

    def test_explicit_naive_or_missing_clock_cannot_establish_session_provenance(self):
        for clock in (datetime(2026, 12, 30, 16), pd.NaT):
            with self.subTest(clock=clock), self.assertRaises(ValueError):
                self.analyze(self.completed, as_of=clock)


if __name__ == '__main__':
    unittest.main()
