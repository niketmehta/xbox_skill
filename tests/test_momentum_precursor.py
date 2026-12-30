"""Causal setup evidence and bounded research rescoring, never paper fills."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import warnings

import numpy as np
import pandas as pd

from gap_retest_shadow import GapRetestShadow, PREBREAKOUT, validate_reclaim_quote
from recommendation_engine import TopRecommendationEngine
from trading_strategy import TradingStrategy


NOW = datetime(2026, 12, 30, 16, tzinfo=timezone.utc)
RECLAIM_NOW = NOW - timedelta(hours=1) + timedelta(seconds=13)


def stock_frame(count=60):
    close = np.r_[np.linspace(80, 98, count-5), np.linspace(99, 99.4, 5)]
    frame = pd.DataFrame({'High': close+2, 'Low': close-2, 'Close': close,
                          'Volume': 1_000_000.},
                         index=pd.bdate_range(end='2026-12-29', periods=count))
    frame.loc[frame.index[-5:], 'High'] = close[-5:]+.3
    frame.loc[frame.index[-5:], 'Low'] = close[-5:]-.3
    return frame


def market_frame():
    close = np.linspace(300, 330, 220)
    return pd.DataFrame({'High': close+1, 'Low': close-1, 'Close': close,
                         'Volume': 1_000_000.},
                        index=pd.bdate_range(end='2026-12-29', periods=220))


def quote(**changes):
    return {'symbol': 'AAA', 'current_price': 99.7, 'previous_close': 99.4,
            'source': 'alpaca_snapshot', 'feed': 'iex', 'quote_kind': 'latest_trade',
            'observed_at': (NOW-timedelta(seconds=1)).isoformat(),
            'data_status': 'available', 'is_stale': False,
            'timestamp_precision': 'instant', **changes}


def leg(signal='HOLD', strength=0, **changes):
    return {'signal': signal, 'strength': strength, **changes}


def reclaim_setup():
    completed = RECLAIM_NOW.replace(second=0).timestamp()
    minute = int(completed - 60)
    row = {'symbol': 'AAA', 'feed': 'iex', 'version': PREBREAKOUT, 'stage': 'watching',
           'candidate_at': minute - 181, 'reference_date': '2026-12-29',
           'prior_close': 99.4, 'resistance20': 104, 'cost_bps_per_side': 5}
    bars = {
        minute - 120: {'t': minute - 120, 'o': 100.08, 'l': 100.05, 'c': 100.36, 'h': 100.40},
        minute - 60: {'t': minute - 60, 'o': 100.30, 'l': 100.20, 'c': 100.23, 'h': 100.30},
        minute: {'t': minute, 'o': 100.26, 'l': 100.22, 'c': 100.40, 'h': 100.50},
    }
    return GapRetestShadow._prebreakout_watch(row, bars, completed-30*60, completed+6*60*60, completed+8)


def reclaim_quote(**changes):
    return quote(current_price=100.44, observed_at=(RECLAIM_NOW-timedelta(seconds=1)).isoformat(),
                 early_entry_setup=reclaim_setup(), **changes)


class MomentumSetupEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.strategy = TradingStrategy.__new__(TradingStrategy)
        self.strategy.config = SimpleNamespace(ALPACA_DATA_FEED='iex', SWING_MOMENTUM_PRECURSOR_ENABLED=True)
        self.strategy.logger = Mock()
        self.strategy.data_provider = SimpleNamespace(get_daily_data=Mock(return_value=market_frame()))

    def analyze(self, frame=None, snapshot=None, **changes):
        return self.strategy._momentum_watch_setup(frame if frame is not None else stock_frame(),
                                                   snapshot if snapshot is not None else quote(),
                                                   as_of=NOW, **changes)

    def test_realistic_short_history_provides_completed_twenty_session_outperformance(self):
        for count in (58, 60, 62):
            with self.subTest(count=count):
                result = self.analyze(stock_frame(count))
                self.assertTrue(result['eligible'])
                self.assertTrue(result['setup_qualified'])
                self.assertTrue(result['completed_outperformance'])
                self.assertTrue(result['market_uptrend'])
                self.assertEqual(result['relative_strength_sessions'], 20)
                self.assertEqual(result['reference_session_date'], '2026-12-29')
                self.assertAlmostEqual(result['prior_close'], 99.4)
                self.assertEqual(result['resistance_20'], 100)
                self.assertEqual(result['resistance_30'], 100)
                self.assertGreater(result['atr'], 0)
                self.assertLessEqual(result['range_contraction_ratio'], .75)
                self.assertFalse(result['calibrated_probability'])
                self.assertEqual(result['reinforcement_points'], 0)

    def test_forming_future_bars_and_partial_volume_cannot_manufacture_setup_evidence(self):
        original = stock_frame()
        before = original.copy(deep=True)
        current = pd.DataFrame({'High': [5000, 9000], 'Low': [1, 1], 'Close': [4000, 8000],
                                'Volume': [9e12, 9e15]},
                               index=pd.to_datetime(['2026-12-30', '2026-12-31']))
        baseline = self.analyze(original)
        changed = self.analyze(pd.concat([original, current]), quote(volume=9e20, change_percent=99))
        self.assertEqual(baseline, changed)
        pd.testing.assert_frame_equal(original, before)

    def test_large_completed_price_move_gets_no_precursor_but_keeps_reference_levels(self):
        result = self.analyze(snapshot=quote(current_price=105))
        self.assertTrue(result['eligible'])
        self.assertFalse(result['setup_qualified'])
        self.assertEqual(result['resistance_20'], 100)
        self.assertEqual(result['reinforcement_points'], 0)

    def test_missing_contraction_liquidity_or_completed_market_support_never_qualifies(self):
        wide = stock_frame()
        wide['High'], wide['Low'] = wide['Close']+2, wide['Close']-2
        thin = stock_frame()
        thin['Volume'] = 100
        for frame in (wide, thin):
            self.assertFalse(self.analyze(frame)['setup_qualified'])
        bearish = market_frame()
        bearish['Close'] = np.linspace(330, 300, 220)
        self.strategy.data_provider.get_daily_data.return_value = bearish
        self.assertFalse(self.analyze()['setup_qualified'])
        self.strategy.data_provider.get_daily_data.side_effect = RuntimeError('offline')
        self.assertFalse(self.analyze()['setup_qualified'])

    def test_stale_missing_or_wrong_feed_quote_cannot_qualify(self):
        for change in ({'observed_at': (NOW-timedelta(minutes=3)).isoformat()},
                       {'observed_at': None}, {'feed': 'sip'}, {'source': 'alpaca_daily_fallback'},
                       {'data_status': 'stale', 'is_stale': True}):
            with self.subTest(change=change):
                result = self.analyze(snapshot=quote(**change))
                self.assertFalse(result['eligible'])
                self.assertFalse(result['setup_qualified'])
                self.assertEqual(result['resistance_20'], 100)


class BoundedSetupReinforcementTests(unittest.TestCase):
    def setUp(self):
        self.strategy = TradingStrategy.__new__(TradingStrategy)
        self.strategy.logger = Mock()
        self.strategy.config = SimpleNamespace(SWING_MOMENTUM_PRECURSOR_ENABLED=True)
        self.watch = {'eligible': True, 'setup_qualified': True, 'reinforcement_points': 999}

    def combine(self, breakout=None, momentum=None, rs=None, horizon='WEEK'):
        return self.strategy._combine_signals(momentum or leg('BUY', 70), leg(),
            breakout or leg(momentum_watch=self.watch), leg(), leg(), rs or leg('BUY', 200/3), horizon)

    def test_reinforcement_is_exactly_four_points_without_an_extra_vote_or_mutation(self):
        before = deepcopy(self.watch)
        result = self.combine()
        self.assertEqual(result['signal'], 'BUY')
        self.assertAlmostEqual(result['base_strength'], 82/3)
        self.assertAlmostEqual(result['strength'], 94/3)
        self.assertEqual(result['setup_reinforcement_points'], 4)
        self.assertEqual(result['buy_agreement'], 2)
        self.assertEqual(result['individual_signals']['breakout'], 0)
        self.assertEqual(self.watch, before)

    def test_existing_breakout_gets_no_second_reward_for_the_same_setup(self):
        result = self.combine(breakout=leg('BUY', 100, momentum_watch=self.watch))
        self.assertEqual(result['setup_reinforcement_points'], 0)
        self.assertEqual(result['base_strength'], result['strength'])

    def test_intraday_and_daily_setups_share_one_reinforcement(self):
        self.watch['early_entry_setup'] = reclaim_setup()
        scored = self.combine()
        self.assertAlmostEqual(scored['strength'] - scored['base_strength'], 4)
        self.assertEqual(scored['setup_reinforcement_source'], 'prebreakout_reclaim')
        self.assertEqual(scored['buy_agreement'], 2)
        self.assertEqual(self.combine(breakout=leg('BUY', 100, momentum_watch=self.watch))
                         ['setup_reinforcement_points'], 0)
        self.assertEqual(self.combine(momentum=leg('HOLD'), rs=leg('BUY', 100))
                         ['setup_reinforcement_points'], 0)

    def test_setup_cannot_flip_single_leg_hold_or_bearish_direction(self):
        for momentum, rs in ((leg('BUY', 100), leg()), (leg('SELL', 100), leg('SELL', 100))):
            with self.subTest(momentum=momentum, rs=rs):
                result = self.combine(momentum=momentum, rs=rs)
                self.assertIn(result['signal'], ('HOLD', 'SELL'))
                self.assertEqual(result['setup_reinforcement_points'], 0)
        self.assertEqual(self.combine(horizon='MONTH')['setup_reinforcement_points'], 0)
        self.strategy.config.SWING_MOMENTUM_PRECURSOR_ENABLED = False
        self.assertEqual(self.combine()['setup_reinforcement_points'], 0)


class FreshResearchQuoteTests(unittest.TestCase):
    def setUp(self):
        self.strategy = TradingStrategy.__new__(TradingStrategy)
        self.strategy.config = SimpleNamespace(ALPACA_DATA_FEED='iex', SWING_MOMENTUM_PRECURSOR_ENABLED=True,
            MAX_POSITION_SIZE=5000, get_horizon_params=lambda horizon: {
                'atr_sl_mult': 2, 'atr_tp_mult': 5, 'stop_loss_pct': .02, 'take_profit_pct': .05})
        self.strategy.logger = Mock()
        self.cached = quote(current_price=80, volume=9e9, market_cap=10e9, avg_volume=1000,
                            observed_at='2026-12-29T16:00:00Z', change_percent=99)
        self.strategy.data_provider = SimpleNamespace(_quote_cache={'AAA': self.cached},
            get_real_time_quote=Mock(side_effect=AssertionError('Do not fetch an older price')),
            get_daily_data=Mock(return_value=market_frame()))

    def test_fresh_price_replaces_cached_price_but_not_its_old_volume_or_change(self):
        snapshot = quote()
        snapshot.pop('previous_close')
        result = self.strategy._research_quote_context('AAA', self.cached, snapshot, NOW)
        self.assertEqual(result['current_price'], 99.7)
        self.assertEqual(result['market_cap'], 10e9)
        self.assertIsNone(result['volume'])
        self.assertIsNone(result['previous_close'])
        self.assertIsNone(result['change_percent'])
        volume = self.strategy._volume_obv_strategy(stock_frame(), result)
        self.assertEqual(volume['signal'], 'HOLD')
        self.assertEqual(volume['data_status'], 'unavailable')

    def test_nanosecond_observation_is_preserved_without_datetime_warning(self):
        stamp = '2026-12-30T15:59:59.123456789+00:00'
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            result = self.strategy._research_quote_context('AAA', {}, quote(observed_at=stamp), NOW)
        self.assertEqual(result['observed_at'], stamp)
        self.assertEqual(result['timestamp'].microsecond, 123456)

    def test_only_same_session_same_feed_nonfuture_volume_context_is_retained(self):
        cached = quote(volume=2_000_000, observed_at=(NOW-timedelta(seconds=20)).isoformat(),
                       change_percent=99, previous_close=50)
        result = self.strategy._research_quote_context('AAA', cached, quote(), NOW)
        self.assertEqual(result['volume'], 2_000_000)
        self.assertEqual(result['volume_data_status'], 'available')
        self.assertAlmostEqual(result['change_percent'], (99.7/99.4-1)*100)
        for changes in ({'feed': 'sip'}, {'observed_at': (NOW+timedelta(seconds=1)).isoformat()},
                        {'observed_at': (NOW-timedelta(seconds=121)).isoformat()}):
            with self.subTest(changes=changes):
                unavailable = self.strategy._research_quote_context('AAA', {**cached, **changes}, quote(), NOW)
                self.assertIsNone(unavailable['volume'])

    def test_invalid_context_never_falls_back_to_cached_price(self):
        for change in ({'current_price': float('nan')}, {'current_price': True},
                       {'observed_at': (NOW+timedelta(seconds=1)).isoformat()}, {'symbol': 'BBB'},
                       {'timestamp_precision': 'session_date'}, {'feed': 'sip'}):
            with self.subTest(change=change):
                self.assertEqual(self.strategy.analyze_stock('AAA', quote_context=quote(**change), as_of=NOW), {})
        self.strategy.data_provider.get_real_time_quote.assert_not_called()

    def test_injected_snapshot_drives_real_analysis_without_creating_orders(self):
        strategy = self.strategy
        strategy._get_data_for_horizon = Mock(return_value=stock_frame())
        strategy._get_market_regime = Mock(return_value={'position_multiplier': .8})
        strategy._momentum_strategy = Mock(return_value=leg('BUY', 70))
        strategy._mean_reversion_strategy = Mock(return_value=leg())
        strategy._fundamentals_strategy = Mock(return_value=leg())
        strategy._relative_strength_strategy = Mock(return_value=leg('BUY', 200/3))
        strategy._assess_risk = Mock(return_value={'score': 0, 'level': 'LOW'})
        strategy._get_macro_context = Mock(return_value={})
        with patch('swing_campaign.SwingCampaign.process_scan') as fills:
            result = strategy.analyze_stock('AAA', quote_context=quote(quote_kind='bid_ask_midpoint'), as_of=NOW)
        self.assertEqual(result['current_price'], 99.7)
        self.assertEqual(result['quote_context']['quote_kind'], 'bid_ask_midpoint')
        self.assertTrue(result['momentum_watch']['setup_qualified'])
        components = result['recommendation']['score_components']
        self.assertAlmostEqual(components['adjusted_strength']-components['base_strength'], 4)
        self.assertFalse(components['calibrated_probability'])
        self.assertEqual(strategy._momentum_strategy.call_args.args[1]['current_price'], 99.7)
        strategy.data_provider.get_real_time_quote.assert_not_called()
        fills.assert_not_called()


class LiveReclaimEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.ref = {'reference_date': '2026-12-29', 'prior_close': 99.4, 'resistance20': 104}

    def validate(self, value=None, ref=None, now=RECLAIM_NOW, cost_bps=5):
        return validate_reclaim_quote(reclaim_quote() if value is None else value,
                                      self.ref if ref is None else ref, now, feed='iex', cost_bps=cost_bps)

    def test_uses_completed_study_trigger_and_recalculates_live_reward(self):
        setup = self.validate()
        self.assertEqual(setup['stage'], 'triggered')
        self.assertEqual(setup['trigger_price'], 100.40)
        self.assertEqual(setup['live_price'], 100.44)
        self.assertGreater(setup['live_reward_risk'], 2)
        self.assertLess(setup['live_reward_risk'], setup['trigger_reward_risk'])

    def test_rejects_aged_forged_or_conflicting_trade_evidence(self):
        value = reclaim_quote()
        setup = value['early_entry_setup']
        for change in ({'current_price': 100.25}, {'current_price': 101},
                       {'observed_at': (RECLAIM_NOW + timedelta(seconds=1)).isoformat()},
                       {'observed_at': (RECLAIM_NOW - timedelta(seconds=31)).isoformat()},
                       {'feed': 'sip'}, {'quote_kind': 'bid_ask_midpoint'}, {'symbol': 'BBB'},
                       {'early_entry_setup': {**setup, 'expected_entry_at': setup['expected_entry_at'] - 60}},
                       {'early_entry_setup': {**setup, 'trigger_at': setup['trigger_bar_at']+15}},
                       {'early_entry_setup': {**setup, 'initial_stop': 100.19}},
                       {'early_entry_setup': {**setup, 'trigger_reward_risk': 100}}):
            with self.subTest(change=change):
                self.assertIsNone(self.validate({**value, **change}))
        self.assertIsNone(self.validate(ref={**self.ref, 'resistance20': 104.10}))
        self.assertIsNone(self.validate(cost_bps=10))
        stale_now = RECLAIM_NOW + timedelta(seconds=63)
        self.assertIsNone(self.validate({**value, 'observed_at': stale_now.isoformat()}, now=stale_now))

    def test_new_reclaim_refreshes_research_and_keeps_validated_evidence(self):
        frame = stock_frame()
        frame.loc[frame.index[-12], 'High'] = 104
        strategy = TradingStrategy.__new__(TradingStrategy)
        strategy.config = SimpleNamespace(ALPACA_DATA_FEED='iex', SWING_MOMENTUM_PRECURSOR_ENABLED=True,
            MAX_POSITION_SIZE=5000, get_horizon_params=lambda horizon: {
                'atr_sl_mult': 2, 'atr_tp_mult': 5, 'stop_loss_pct': .02, 'take_profit_pct': .05})
        strategy.logger = Mock()
        strategy.data_provider = SimpleNamespace(_quote_cache={}, get_daily_data=Mock(return_value=market_frame()))
        strategy._get_data_for_horizon = Mock(return_value=frame)
        strategy._get_market_regime = Mock(return_value={'position_multiplier': 1})
        strategy._momentum_strategy = Mock(return_value=leg('BUY', 70))
        strategy._mean_reversion_strategy = Mock(return_value=leg())
        strategy._breakout_strategy = Mock(return_value=leg())
        strategy._fundamentals_strategy = Mock(return_value=leg())
        strategy._relative_strength_strategy = Mock(return_value=leg('BUY', 200/3))
        strategy._assess_risk = Mock(return_value={'score': 0, 'level': 'LOW'})
        strategy._get_macro_context = Mock(return_value={})
        snapshot = reclaim_quote()
        baseline = strategy.analyze_stock('AAA', quote_context={**snapshot, 'early_entry_setup': None}, as_of=RECLAIM_NOW)
        rescored = strategy.analyze_stock('AAA', quote_context=snapshot, as_of=RECLAIM_NOW)
        self.assertFalse(rescored['momentum_watch']['setup_qualified'])
        self.assertEqual(rescored['momentum_watch']['early_entry_setup'], self.validate())
        self.assertAlmostEqual(rescored['recommendation']['confidence']-baseline['recommendation']['confidence'], 4)
        components = rescored['recommendation']['score_components']
        self.assertEqual(components['setup_reinforcement_source'], 'prebreakout_reclaim')
        self.assertFalse(components['calibrated_probability'])
        chased = strategy.analyze_stock('AAA', quote_context={**snapshot, 'current_price': 101}, as_of=RECLAIM_NOW)
        self.assertEqual(chased['recommendation']['confidence'], baseline['recommendation']['confidence'])


class ResearchBatchContextTests(unittest.TestCase):
    def test_targeted_source_and_levels_are_saved_even_for_empty_coverage(self):
        engine = TopRecommendationEngine.__new__(TopRecommendationEngine)
        engine.config = SimpleNamespace(COUNCIL_RAG_ENABLED=False, TOP_RECOMMENDATIONS_MIN_CONFIDENCE=30)
        engine.trading_strategy = SimpleNamespace(analyze_stock=Mock(return_value={}))
        engine._build_held_momentum_alerts = Mock(return_value=[])
        engine._build_intraday_breakout_watch = Mock(return_value=[])
        engine._select_sector_balanced = Mock(return_value=[])
        engine._save_run = Mock()
        engine.logger = Mock()
        result = engine.get_top_recommendations(['AAA', 'BBB'], quote_contexts={'AAA': quote()},
                                                as_of=NOW, source='momentum_watch')
        engine.trading_strategy.analyze_stock.assert_called_once_with('AAA', horizon='WEEK',
                                                                      quote_context=quote(), as_of=NOW)
        saved = engine._save_run.call_args.args[0]
        self.assertEqual(saved['source'], 'momentum_watch')
        self.assertEqual(saved['momentum_watch_version'], 1)
        self.assertEqual(saved['analysis_as_of'], NOW.isoformat())
        self.assertEqual(len(result['errors']), 2)
        self.assertEqual(result['recommendations'], [])

    def test_snapshot_keeps_setup_and_score_provenance_for_non_top_candidates(self):
        engine = TopRecommendationEngine.__new__(TopRecommendationEngine)
        watch = {'version': 1, 'resistance_20': 100, 'resistance_30': 102,
                 'reference_session_date': '2026-12-29', 'setup_qualified': False}
        components = {'base_strength': 24, 'setup_reinforcement_points': 0, 'adjusted_strength': 24}
        candidate = {'symbol': 'AAA', 'council_score': 50, 'confidence': 24, 'action': 'HOLD',
                     'momentum_watch': watch, 'score_components': components,
                     'quote_context': {'observed_at': NOW.isoformat()}}
        result = engine._candidate_snapshot([candidate])[0]
        self.assertEqual(result['momentum_watch'], watch)
        self.assertEqual(result['score_components'], components)
        self.assertEqual(result['quote_context']['observed_at'], NOW.isoformat())


if __name__ == '__main__':
    unittest.main()
