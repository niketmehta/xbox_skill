import logging
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock
from datetime import date

import pandas as pd
import pytz

from council_memory import CouncilLearningMemory
from recommendation_engine import TopRecommendationEngine
from trade_simulator import TradeSimulationEngine


class IntegrityTests(unittest.TestCase):
    def test_backfill_uses_first_qualifying_candle_after_recommendation(self):
        engine = TradeSimulationEngine.__new__(TradeSimulationEngine)
        engine.eastern_tz = pytz.timezone("America/New_York")
        frame = pd.DataFrame({"_eastern_dt": pd.date_range("2026-05-08 10:00", periods=3, freq="min", tz=engine.eastern_tz)})
        engine.data_provider = SimpleNamespace(get_intraday_data=Mock(return_value=frame))
        engine._intraday_for_date = lambda data, day: data
        engine._regular_session_frame = lambda data: data
        engine._entry_window_positions = lambda data, day: [0, 1, 2]
        engine._score_entry_alert_candidate = lambda pick, data, p: {"qualified": True, "entry_score": p + 1}
        result = engine._best_entry_alert_candidate({"symbol": "ABC"}, date(2026, 5, 8), True,
                                                    "2026-05-08T10:01:00-04:00")
        self.assertEqual(result["entry_score"], 2)

    def test_backfills_and_missing_marks_do_not_teach_rag(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            memory = CouncilLearningMemory(Path(folder) / "memory.db", SimpleNamespace(COUNCIL_RAG_ENABLED=True))
            rows = [{"pnl_pct": 10, "open_source": "historical_backfill:today_top"},
                    {"pnl_pct": 0, "mark_source": "entry_fallback"}]
            self.assertEqual(memory.learn_from_trades("2026-05-08", rows)["lessons_written"], 0)

    def test_rag_off_recomputes_eligibility_and_preserves_recent_history(self):
        engine = TopRecommendationEngine.__new__(TopRecommendationEngine)
        engine.config = SimpleNamespace(TOP_RECOMMENDATIONS_MIN_CONFIDENCE=20,
                                        COUNCIL_RAG_MAX_SCORE_ADJUSTMENT=14, MAX_POSITION_SIZE=5000)
        engine.portfolio_manager = None
        engine._sector_from_analysis = lambda a: "Technology"
        engine._performance_feedback = lambda s: {"score_adjustment": 2, "cooldown": False}
        engine._run_council = lambda a, rr: {"approval_count": 4, "votes": {"ArbiterAgent": {"vote": "APPROVE"}}}
        engine.learning_memory = SimpleNamespace(retrieve_feedback=Mock(return_value={
            "symbol_lesson_count": 1, "score_adjustment": -10, "cooldown": True}))
        analysis = {"symbol": "ABC", "current_price": 100, "recommendation": {
            "action": "BUY", "confidence": 60, "stop_loss": 95, "take_profit": 110, "position_size": 1000}}
        rag = engine._build_candidate(analysis)
        baseline = engine._build_candidate(analysis, use_rag=False)
        self.assertFalse(rag["actionable"])
        self.assertTrue(baseline["actionable"])
        self.assertEqual(baseline["performance_feedback"]["score_adjustment"], 2)
        engine.learning_memory.retrieve_feedback.assert_called_once()

    def test_open_capture_rejects_recommendation_created_after_entry(self):
        engine = TradeSimulationEngine.__new__(TradeSimulationEngine)
        engine.logger = logging.getLogger("test")
        engine.config = SimpleNamespace(SIMULATION_TOP_N=5)
        engine._latest_recommendation_run = lambda day: {
            "run_id": "test", "generated_at": "2026-05-08T10:00:00-04:00",
            "payload_json": '{"recommendations": [{"symbol": "ABC"}]}'}
        engine._market_open_entry = lambda symbol, day: (100, "2026-05-08T09:30:00-04:00", "intraday_open")
        engine._insert_simulated_trade = Mock()
        result = engine.capture_open_trades(date(2026, 5, 8))
        self.assertEqual(result["captured"], 0)
        self.assertIn("after open entry", result["errors"][0]["error"])
        engine._insert_simulated_trade.assert_not_called()


if __name__ == "__main__":
    unittest.main()
