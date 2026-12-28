"""Arithmetic meaning of the heuristic score, independent of market clients."""

import unittest
from unittest.mock import Mock

from trading_strategy import TradingStrategy


def leg(signal='HOLD', strength=0):
    return {'signal': signal, 'strength': strength}


class SignalStrengthScaleTests(unittest.TestCase):
    def setUp(self):
        # The combiner needs neither a provider nor the strategy constructor.
        self.strategy = TradingStrategy.__new__(TradingStrategy)
        self.strategy.logger = Mock()

    def combine(self, *legs):
        return self.strategy._combine_signals(*legs, horizon='WEEK')

    def test_combiner_mathematical_upper_bound_is_one_hundred(self):
        result = self.combine(*(leg('BUY', 100) for _ in range(6)))
        self.assertEqual(result['signal'], 'BUY')
        self.assertAlmostEqual(result['score'], 1)
        self.assertAlmostEqual(result['strength'], 100)
        self.assertEqual(result['buy_agreement'], 6)
        self.assertEqual(result['sell_agreement'], 0)

    def test_two_active_legs_can_produce_exactly_thirty_three_point_three(self):
        # Momentum score 6/9 has weight .20; full RS has weight .20.
        result = self.combine(leg('BUY', 600 / 9), leg(), leg(),
                              leg(), leg(), leg('BUY', 100))
        self.assertEqual(result['signal'], 'BUY')
        self.assertEqual(result['buy_agreement'], 2)
        self.assertAlmostEqual(result['score'], 1 / 3)
        self.assertAlmostEqual(result['strength'], 100 / 3)

    def test_opposing_weak_leg_has_half_weight_floor_and_can_drop_below_sixty(self):
        trend_legs = [leg('BUY', 700 / 9), leg(), leg('BUY', 100),
                      leg('BUY', 500 / 6), leg(), leg('BUY', 100)]
        base = self.combine(*trend_legs)
        self.assertAlmostEqual(base['strength'], 63.88888888888889)
        for strength in (1, 25, 49):
            with self.subTest(strength=strength):
                legs = list(trend_legs)
                legs[1] = leg('SELL', strength)
                result = self.combine(*legs)
                self.assertEqual(result['signal'], 'BUY')
                self.assertEqual(result['sell_agreement'], 1)
                self.assertAlmostEqual(base['strength'] - result['strength'], 7.5)
                self.assertAlmostEqual(result['strength'], 56.388888888888886)


if __name__ == '__main__':
    unittest.main()
