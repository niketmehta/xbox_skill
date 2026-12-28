"""One validated signal-strength policy for the funded research/entry path."""
from types import SimpleNamespace
import unittest

from config import recommendation_confidence_floor
from recommendation_engine import TopRecommendationEngine, format_symbol_recommendation_message
from unittest.mock import Mock


class ConfidencePolicyTests(unittest.TestCase):
    def test_documented_default_and_explicit_boundaries(self):
        self.assertEqual(recommendation_confidence_floor(SimpleNamespace()), 30)
        for raw, expected in ((0, 0), ('30', 30), (40.5, 40.5), (100, 100)):
            with self.subTest(raw=raw):
                self.assertEqual(recommendation_confidence_floor(
                    SimpleNamespace(TOP_RECOMMENDATIONS_MIN_CONFIDENCE=raw)), expected)

    def test_invalid_explicit_policy_is_not_silently_relaxed(self):
        for raw in (True, False, None, '', 'bad', float('nan'), float('inf'), -1, 101):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                recommendation_confidence_floor(SimpleNamespace(TOP_RECOMMENDATIONS_MIN_CONFIDENCE=raw))

    def test_engine_uses_shared_floor_and_preserves_other_rejections(self):
        engine = TopRecommendationEngine.__new__(TopRecommendationEngine)
        engine.config = SimpleNamespace(TOP_RECOMMENDATIONS_MIN_CONFIDENCE=30, MAX_POSITION_SIZE=5000)
        engine.portfolio_manager = None
        engine._sector_from_analysis = lambda a: 'Technology'
        engine._performance_feedback = lambda s: {}
        engine._run_council = lambda a, rr: {'votes': {'ArbiterAgent': {'vote': 'APPROVE'}}}
        engine.learning_memory = SimpleNamespace(retrieve_feedback=Mock(return_value={}))
        analysis = {'symbol': 'ABC', 'current_price': 100, 'recommendation': {
            'action': 'BUY', 'confidence': 30, 'stop_loss': 95, 'take_profit': 110, 'position_size': 1000}}
        result = engine._build_candidate(analysis)
        self.assertTrue(result['actionable'])
        self.assertEqual(result['confidence_policy']['minimum'], 30)
        self.assertFalse(result['confidence_policy']['calibrated_probability'])
        analysis['recommendation']['confidence'] = 29.99
        self.assertFalse(engine._build_candidate(analysis)['actionable'])
        analysis['recommendation']['confidence'] = 65
        engine.learning_memory.retrieve_feedback.return_value = {'cooldown': True}
        self.assertFalse(engine._build_candidate(analysis)['actionable'])
        engine.learning_memory.retrieve_feedback.return_value = {}
        engine.config.TOP_RECOMMENDATIONS_MIN_CONFIDENCE = 0
        for raw in (None, True, False, 'bad', float('nan'), float('inf'), -1, 101):
            with self.subTest(raw=raw):
                analysis['recommendation']['confidence'] = raw
                rejected = engine._build_candidate(analysis)
                self.assertFalse(rejected['actionable'])
                self.assertFalse(rejected['confidence_valid'])

    def test_symbol_message_uses_score_units_without_probability_claim(self):
        message = format_symbol_recommendation_message({'symbol': 'ABC', 'confidence': 33.33})
        self.assertIn('Signal strength 33.3/100', message)
        self.assertNotIn('33.3%', message)


if __name__ == '__main__':
    unittest.main()
