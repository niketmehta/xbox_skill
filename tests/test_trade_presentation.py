import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd

from config import Config
from recommendation_engine import (
    TopRecommendationEngine,
    format_symbol_recommendation_message,
    format_top_recommendations_message,
)
from trade_presentation import (
    format_reward_risk,
    format_target_timeframe,
    reward_risk_ratio,
    reward_risk_score,
    target_timeframe,
    trade_presentation,
)
from trade_simulator import format_entry_alert_message, format_open_capture_message
from trading_strategy import TradingStrategy


class TradePresentationTests(unittest.TestCase):
    def test_score_has_fixed_boundaries_and_saturates_at_five_R(self):
        for ratio, expected in ((.1, 1), (.99, 1), (1, 2), (1.49, 2), (1.5, 3),
                                (2, 4), (2.49, 4), (2.5, 5), (3, 6), (4, 8),
                                (4.99, 9), (5, 10), (20, 10), (1e308, 10)):
            with self.subTest(ratio=ratio):
                self.assertEqual(reward_risk_score(ratio), expected)

    def test_missing_and_nonfinite_ratios_have_no_score(self):
        for ratio in (None, 0, -1, 'invalid', float('nan'), float('inf'), True):
            with self.subTest(ratio=ratio):
                self.assertIsNone(reward_risk_score(ratio))
                self.assertEqual(format_reward_risk(ratio), 'R/R N/A')

    def test_directional_ratio_preserves_long_and_short_math(self):
        self.assertEqual(reward_risk_ratio(100, 95, 112.5), 2.5)
        self.assertEqual(reward_risk_ratio(100, 105, 87.5), 2.5)
        for levels in ((100, 95, 90), (100, 100, 110), (0, 95, 110),
                       (100, None, 110), (float('nan'), 95, 110)):
            self.assertEqual(reward_risk_ratio(*levels), 0)
            self.assertIsNone(trade_presentation(*levels)['risk_reward_score'])

    def test_timeframe_is_a_planning_window_without_expiry_or_price_forecast(self):
        week = target_timeframe('WEEK')
        month = target_timeframe('MONTH')
        self.assertEqual((week['min_trading_days'], week['max_trading_days']), (3, 10))
        self.assertEqual((month['min_trading_days'], month['max_trading_days']), (15, 45))
        self.assertFalse(week['exit_on_expiry'])
        self.assertIn('not a calibrated', week['basis'])
        self.assertEqual(week, target_timeframe('unknown'))
        self.assertEqual(trade_presentation(100, 95, 112.5, atr=1)['target_timeframe'],
                         trade_presentation(100, 95, 112.5, atr=10)['target_timeframe'])
        week['max_trading_days'] = 999
        self.assertEqual(target_timeframe('WEEK')['max_trading_days'], 10)

    def test_presentation_retains_ratio_and_explains_the_score(self):
        details = trade_presentation(100, 95, 112.5)
        self.assertEqual(details['risk_reward'], 2.5)
        self.assertEqual(details['risk_reward_score'], 5)
        self.assertIn('5/10', details['risk_reward_label'])
        self.assertIn('2.50x', details['risk_reward_label'])
        self.assertIn('not probability or safety', details['risk_reward_scale']['meaning'])
        self.assertEqual(format_target_timeframe({'horizon': 'MONTH'}), target_timeframe('MONTH')['label'])

    def test_strategy_levels_and_position_sizing_are_unchanged(self):
        strategy = TradingStrategy.__new__(TradingStrategy)
        strategy.config = Config()
        result = strategy._generate_recommendation(
            {'signal': 'BUY', 'strength': 75}, {'score': 2},
            {'current_price': 100}, pd.DataFrame(), horizon='WEEK')
        self.assertEqual(result['stop_loss'], 100 * (1 - Config.WEEK_STOP_LOSS_PCT))
        self.assertEqual(result['take_profit'], 100 * (1 + Config.WEEK_TAKE_PROFIT_PCT))
        self.assertEqual(result['position_size'], Config.MAX_POSITION_SIZE * .8 * .75)
        self.assertEqual(result['risk_reward_score'], reward_risk_score(result['risk_reward']))
        self.assertEqual(result['target_timeframe']['review_after_sessions'], 10)

    def test_council_eligibility_still_uses_raw_ratio_not_the_display_score(self):
        engine = TopRecommendationEngine.__new__(TopRecommendationEngine)
        engine.config = SimpleNamespace(TOP_RECOMMENDATIONS_MIN_CONFIDENCE=20, MAX_POSITION_SIZE=5000)
        engine.portfolio_manager = None
        engine._sector_from_analysis = lambda a: 'Technology'
        engine._performance_feedback = lambda s: {'score_adjustment': 0, 'cooldown': False}
        engine._run_council = lambda a, rr: {'approval_count': 4, 'votes': {'ArbiterAgent': {'vote': 'APPROVE'}}}
        engine.learning_memory = SimpleNamespace(retrieve_feedback=Mock(return_value={}))
        analysis = {'symbol': 'AAA', 'current_price': 100, 'horizon': 'MONTH', 'recommendation': {
            'action': 'BUY', 'confidence': 65, 'stop_loss': 95, 'take_profit': 105.5, 'position_size': 1000}}
        rejected = engine._build_candidate(analysis)
        self.assertEqual(rejected['risk_reward_score'], 2)
        self.assertFalse(rejected['actionable'])  # 1.10x still fails the existing 1.15x rule.
        analysis['recommendation']['take_profit'] = 106
        accepted = engine._build_candidate(analysis)
        self.assertEqual(accepted['risk_reward_score'], 2)
        self.assertTrue(accepted['actionable'])
        snapshot = engine._candidate_snapshot([accepted])[0]
        self.assertEqual(snapshot['target_timeframe']['min_trading_days'], 15)
        self.assertEqual(snapshot['risk_reward'], 1.2)

    def test_symbol_and_top_messages_include_score_ratio_and_target_window(self):
        item = {'symbol': 'AAA', 'horizon': 'MONTH', 'council_action': 'BUY', 'action': 'BUY',
                'current_price': 100, 'buy_zone': 100, 'exit_price': 112.5,
                'stop_loss': 95, 'risk_reward': 2.5}
        messages = (format_symbol_recommendation_message(item),
                    format_top_recommendations_message({'horizon': 'MONTH', 'recommendations': [item]}))
        for message in messages:
            self.assertIn('5/10', message)
            self.assertIn('reward/risk 2.50x', message)
            self.assertIn('15-45 trading sessions (planning estimate)', message)

    def test_legacy_simulation_messages_enrich_older_payloads(self):
        trade = {'symbol': 'AAA', 'rank': 1, 'horizon': 'MONTH', 'entry_price': 100,
                 'quantity': 10, 'exit_target': 112.5, 'stop_loss': 95,
                 'entry_metrics': {'risk_reward': 2.5}}
        for message in (format_entry_alert_message({'alerts': [trade]}),
                        format_open_capture_message({'trades': [trade]})):
            self.assertIn('5/10', message)
            self.assertIn('2.50x', message)
            self.assertIn('15-45 trading sessions (planning estimate)', message)


if __name__ == '__main__':
    unittest.main()
