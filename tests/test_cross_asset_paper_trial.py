import copy
from datetime import date, datetime, timedelta
import unittest
from zoneinfo import ZoneInfo

from scripts.cross_asset_paper_trial import advance_state, new_state, rank_targets


EASTERN = ZoneInfo('America/New_York')
SIGNAL_DATE = date(2026, 12, 31)
START_DATE = date(2027, 1, 4)
NEXT_DATE = date(2027, 1, 5)
GAINS = {'VTI': .25, 'VEA': .01, 'VWO': -.04, 'IEF': .02, 'GLD': .20, 'SGOV': .03}


def local_time(day, hour, minute):
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=EASTERN)


class CrossAssetRankingTests(unittest.TestCase):
    def test_only_top_two_returns_must_beat_treasury_bills(self):
        gains = {**GAINS, 'VEA': .11}
        closes = {symbol: [100.0] * 126 + [100 * (1 + gain)] for symbol, gain in gains.items()}

        weights, returns = rank_targets(closes, 126)

        self.assertEqual(weights, {'VTI': .50, 'GLD': .50})
        self.assertGreater(returns['VTI'], returns['GLD'])
        self.assertGreater(returns['GLD'], returns['VEA'])

    def test_equal_treasury_bill_return_does_not_qualify(self):
        gains = {**GAINS, 'VTI': .03, 'GLD': .04}
        closes = {symbol: [100.0] * 126 + [100 * (1 + gain)] for symbol, gain in gains.items()}

        weights, returns = rank_targets(closes, 126)

        self.assertAlmostEqual(returns['VTI'], returns['SGOV'])
        self.assertEqual(weights, {'GLD': .50, 'SGOV': .50})

        closes['GLD'][-1] = closes['SGOV'][-1]
        weights, _ = rank_targets(closes, 126)
        self.assertEqual(weights, {'SGOV': 1.0})

    def test_signal_uses_exactly_126_sessions_and_ignores_later_prices(self):
        closes = {symbol: [100.0] * 127 + [100 * (1 + gain), 1000.0 if symbol == 'VEA' else 60.0]
                  for symbol, gain in GAINS.items()}
        closes['VTI'][0] = 500.0
        closes['VEA'][0] = 20.0

        weights, returns = rank_targets(closes, 127)

        self.assertEqual(weights, {'VTI': .50, 'GLD': .50})
        self.assertAlmostEqual(returns['VTI'], .25)
        self.assertAlmostEqual(returns['VEA'], .01)


class CrossAssetTrialStateTests(unittest.TestCase):
    def setUp(self):
        history = [SIGNAL_DATE - timedelta(days=offset) for offset in range(200, -1, -1)]
        history = [day for day in history if day.weekday() < 5 and day != date(2026, 12, 25)]
        self.sessions = [{'date': day.isoformat(), 'open': '09:30', 'close': '16:00'}
                         for day in [*history, START_DATE, NEXT_DATE]]
        self.prices = {}
        for symbol, gain in GAINS.items():
            close = [100 * (1 + gain * index / (len(history) - 1)) for index in range(len(history))]
            symbol_prices = {day: {'o': price, 'c': price} for day, price in zip(history, close)}
            symbol_prices[START_DATE] = {'o': close[-1], 'c': close[-1]}
            symbol_prices[NEXT_DATE] = {'o': close[-1], 'c': close[-1]}
            self.prices[symbol] = symbol_prices
        self.start = local_time(date(2027, 1, 2), 12, 0)
        self.state = new_state(START_DATE, self.start)

    def advance(self, state, now, prices=None):
        updated = advance_state(state, self.sessions, self.prices if prices is None else prices, now)
        return updated if updated is not None else state

    def test_initial_plan_uses_prior_exchange_session_but_places_no_early_fill(self):
        state = self.advance(self.state, self.start)

        self.assertTrue(state['paper_only'])
        self.assertEqual(state['start_date'], START_DATE.isoformat())
        self.assertEqual(state['marks'], [])
        self.assertEqual(len(state['plans']), 1)
        plan = state['plans'][0]
        self.assertEqual(plan['signal_date'], SIGNAL_DATE.isoformat())
        self.assertEqual(plan['execution_date'], START_DATE.isoformat())
        self.assertEqual(plan['target_weights'], {'VTI': .50, 'GLD': .50})

        premature = self.advance(state, local_time(START_DATE, 16, 15))
        self.assertEqual(premature['marks'], [])

    def test_first_settlement_is_idempotent_and_reuses_monthly_plan(self):
        recorded_at = local_time(START_DATE, 16, 17)
        state = self.advance(self.state, recorded_at)

        self.assertEqual(len(state['marks']), 1)
        self.assertEqual(len(state['plans']), 1)
        history = copy.deepcopy((state['marks'], state['plans']))
        again = self.advance(state, recorded_at)
        self.assertEqual((again['marks'], again['plans']), history)

        next_session = self.advance(again, local_time(NEXT_DATE, 16, 17))
        self.assertEqual(len(next_session['marks']), 2)
        self.assertEqual(next_session['plans'], history[1])

    def test_first_settlement_charges_only_the_modeled_buy_fees(self):
        state = self.advance(self.state, local_time(START_DATE, 16, 17))
        book = state['marks'][0]['books']['rotation']
        invested = 10_000 / 1.0005

        self.assertAlmostEqual(book['equity'], invested)
        self.assertAlmostEqual(book['cost_to_date'], 10_000 - invested)
        self.assertEqual({row['symbol']: row['action'] for row in book['open_trades']},
                         {'VTI': 'BUY', 'GLD': 'BUY'})
        for row in book['open_trades']:
            self.assertAlmostEqual(row['open_notional'], invested / 2)
            self.assertAlmostEqual(row['cost'], row['open_notional'] * .0005)

    def test_price_retry_and_revised_adjustment_preserve_the_prior_mark(self):
        state = self.advance(self.state, local_time(START_DATE, 16, 17))
        original = copy.deepcopy(state)
        revised = copy.deepcopy(self.prices)
        del revised['VTI'][NEXT_DATE]

        with self.assertRaisesRegex(ValueError, 'Missing or invalid consolidated price'):
            self.advance(state, local_time(NEXT_DATE, 16, 17), revised)
        self.assertEqual(state, original)

        revised['VTI'][NEXT_DATE] = self.prices['VTI'][NEXT_DATE].copy()
        for symbol, scale in (('VTI', .25), ('GLD', 2.0)):
            for row in revised[symbol].values():
                row['o'] *= scale
                row['c'] *= scale
        revised['VTI'][NEXT_DATE]['o'] *= 1.04
        revised['VTI'][NEXT_DATE]['c'] *= 1.06

        settled = self.advance(state, local_time(NEXT_DATE, 16, 17), revised)
        self.assertEqual(settled['marks'][0], original['marks'][0])
        before, after = [mark['books']['rotation'] for mark in settled['marks']]
        self.assertAlmostEqual(after['positions']['VTI'], before['positions']['VTI'] * 1.06)
        self.assertAlmostEqual(after['positions']['GLD'], before['positions']['GLD'])
        self.assertAlmostEqual(after['cost_to_date'], before['cost_to_date'])
        self.assertEqual(after['open_trades'], [])


if __name__ == '__main__':
    unittest.main()
