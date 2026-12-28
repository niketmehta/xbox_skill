"""Offline boundaries between live evidence, council voting and read-only APIs."""

import logging
import builtins
import sqlite3
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace, FunctionType
from unittest.mock import Mock, patch

import app
import daily_digest_runner
from config import Config
from council_memory import CouncilLearningMemory
from macro_context import MacroContextProvider
from recommendation_engine import TopRecommendationEngine


class MacroVoteEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.engine = TopRecommendationEngine.__new__(TopRecommendationEngine)

    def vote(self, regime, risk='LOW'):
        return self.engine._macro_risk_vote({
            'risk_score': {'level': risk}, 'market_regime': regime})[0]

    def test_unknown_or_unverified_volatility_cannot_add_approval(self):
        cases = [
            {},
            {'regime': 'UNKNOWN', 'vix': None, 'position_multiplier': .8},
            {'regime': 'NORMAL', 'position_multiplier': .8},
            {'regime': 'NORMAL', 'vix': None, 'data_status': 'available'},
            {'regime': 'NORMAL', 'vix': float('nan'), 'data_status': 'available'},
            {'regime': 'NORMAL', 'vix': float('inf'), 'data_status': 'available'},
            {'regime': 'NORMAL', 'vix': 20, 'data_status': 'unavailable'},
            {'regime': 'NORMAL', 'vix': 20, 'data_status': 'stale'},
            {'regime': 'NORMAL', 'vix': 20, 'data_status': 'available', 'is_stale': True},
        ]
        for regime in cases:
            with self.subTest(regime=regime):
                self.assertEqual(self.vote(regime), 'NEUTRAL')

    def test_verified_daily_vix_retains_approval_and_high_risk_retains_challenge(self):
        observed = {'regime': 'NORMAL', 'vix': 20, 'data_status': 'available',
                    'is_stale': False, 'position_multiplier': .8}
        self.assertEqual(self.vote(observed), 'APPROVE')
        self.assertEqual(self.vote(observed, risk='HIGH'), 'CHALLENGE')
        self.assertEqual(self.vote({'regime': 'UNKNOWN'}, risk='HIGH'), 'CHALLENGE')


class FeedbackProvenanceBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.db = Path(self.folder.name) / 'memory.db'
        self.day = datetime.now().date().isoformat()
        self.rows = [
            dict(symbol='AAPL', pnl_pct=2, pnl=20, outcome='WIN',
                 open_source='observed_open', mark_source='observed_close'),
            dict(symbol='AAPL', pnl_pct=100, pnl=1000, outcome='WIN',
                 open_source='historical_backfill:daily', mark_source='observed_close'),
            dict(symbol='NVDA', pnl_pct=-100, pnl=-1000, outcome='LOSS',
                 open_source='observed_open', mark_source='entry_fallback'),
            dict(symbol='MRNA', pnl_pct=None, pnl=None, outcome='PENDING',
                 open_source='observed_open', mark_source=None),
        ]

    def test_recent_score_feedback_excludes_backfills_fallbacks_and_unmarked_rows(self):
        with sqlite3.connect(self.db) as conn:
            conn.execute('CREATE TABLE simulated_recommendation_trades ('
                         'symbol TEXT,trade_date TEXT,pnl REAL,pnl_pct REAL,outcome TEXT,'
                         'open_source TEXT,mark_source TEXT,updated_at TEXT)')
            for row in self.rows:
                conn.execute('INSERT INTO simulated_recommendation_trades VALUES '
                             '(:symbol,:trade_date,:pnl,:pnl_pct,:outcome,'
                             ':open_source,:mark_source,:updated_at)',
                             {**row, 'trade_date': self.day, 'updated_at': self.day})
        engine = TopRecommendationEngine.__new__(TopRecommendationEngine)
        engine.config = SimpleNamespace(TOP_RECOMMENDATIONS_HISTORY_LOOKBACK_DAYS=30,
                                        TOP_RECOMMENDATIONS_HISTORY_MIN_TRADES=1)
        engine.db_path = self.db
        engine.logger = logging.getLogger('test')
        engine._performance_cache = None
        engine._performance_cache_time = datetime.min
        feedback = engine._load_recent_performance()
        self.assertEqual(set(feedback), {'AAPL'})
        self.assertEqual(feedback['AAPL']['trades'], 1)
        self.assertEqual(feedback['AAPL']['avg_pnl_pct'], 2)

    def test_rag_lessons_exclude_the_same_unobserved_outcomes(self):
        memory = CouncilLearningMemory(self.db, Config())
        result = memory.learn_from_trades(self.day, self.rows)
        self.assertGreater(result['lessons_written'], 0)
        with sqlite3.connect(self.db) as conn:
            market = conn.execute('SELECT trade_count,avg_pnl_pct FROM '
                                  'council_learning_lessons WHERE scope_type=?', ('MARKET',)).fetchone()
            symbols = {row[0] for row in conn.execute(
                'SELECT symbol FROM council_learning_lessons WHERE scope_type=?', ('SYMBOL',))}
        self.assertEqual(market, (1, 2))
        self.assertEqual(symbols, {'AAPL'})

    def test_all_unobserved_outcomes_do_not_write_any_lessons(self):
        memory = CouncilLearningMemory(self.db, Config())
        result = memory.learn_from_trades(self.day, self.rows[1:])
        self.assertEqual(result['lessons_written'], 0)
        with sqlite3.connect(self.db) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM council_learning_lessons').fetchone()[0], 0)


class EvidenceApiTests(unittest.TestCase):
    def setUp(self):
        self.client = app.app.test_client()

    def test_learning_get_reads_health_without_running_jobs_or_constructing_clients(self):
        evidence = {'enabled': True, 'start_date': '2026-12-21',
                    'closed_outcomes_learned': 0, 'last_run': None}
        with patch.object(app, 'SwingLearningJob') as job, \
                patch.object(app, 'TradingAgent') as agent, \
                patch('data_provider.MarketDataProvider') as provider, \
                patch('requests.sessions.Session.request') as request:
            job.return_value.health.return_value = evidence
            result = self.client.get('/api/learning')
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.get_json(), evidence)
        job.return_value.health.assert_called_once_with()
        job.return_value.run.assert_not_called()
        agent.assert_not_called()
        provider.assert_not_called()
        request.assert_not_called()

    def test_macro_get_reuses_cached_official_observations_and_never_starts_agent(self):
        session = Mock()
        now = datetime(2026, 12, 20, 19, tzinfo=timezone.utc)

        def get(url, params, timeout):
            series = params['id']
            day = '2026-11-01' if series in ('CPIAUCSL', 'UNRATE') else '2026-12-18'
            return SimpleNamespace(text=f'observation_date,{series}\n{day},4.0\n',
                                   raise_for_status=Mock())

        session.get.side_effect = get
        config = SimpleNamespace(MACRO_CONTEXT_ENABLED=True)
        provider = MacroContextProvider(config, session, clock=lambda: now)
        with patch.object(app, '_macro_provider', None), \
                patch.object(app, 'MacroContextProvider', return_value=provider) as factory, \
                patch.object(app, 'TradingAgent') as agent:
            first = self.client.get('/api/macro')
            second = self.client.get('/api/macro')
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.get_json(), second.get_json())
        self.assertEqual(first.get_json()['data_status'], 'available')
        self.assertFalse(first.get_json()['affects_strategy'])
        self.assertEqual(session.get.call_count, 5)
        factory.assert_called_once()
        agent.assert_not_called()


class IndependentLearningWorkerTests(unittest.TestCase):
    def test_worker_retries_failed_learning_without_notifications_or_clients(self):
        class StopAfterTwoScans:
            def __init__(self):
                self.waits = []

            def is_set(self):
                return len(self.waits) >= 2

            def wait(self, seconds):
                self.waits.append(seconds)

        stop = StopAfterTwoScans()
        job = SimpleNamespace(
            config=SimpleNamespace(SWING_LEARNING_SCAN_SECONDS=300),
            run=Mock(side_effect=[RuntimeError('temporary database lock'),
                                  {'status': 'complete', 'closed_trade_count': 1}]))
        # Scope the clock and forbidden clients to this worker. Research threads
        # from other integration tests must not alter these negative assertions.
        notifications, agent, provider = Mock(), Mock(), Mock()
        def worker_import(name, *args, **kwargs):
            if name == 'notifications':
                return SimpleNamespace(NotificationService=notifications)
            if name == 'data_provider':
                return SimpleNamespace(MarketDataProvider=provider)
            return builtins.__import__(name, *args, **kwargs)
        original = daily_digest_runner.run_swing_learning_worker
        namespace = {**original.__globals__, 'TradingAgent': agent,
                     'NotificationService': notifications, 'MarketDataProvider': provider,
                     'time': SimpleNamespace(monotonic=Mock(side_effect=[100, 102, 400, 401])),
                     '__builtins__': {**vars(builtins), '__import__': worker_import}}
        worker = FunctionType(original.__code__, namespace, original.__name__,
                              original.__defaults__, original.__closure__)
        with self.assertLogs('daily_digest_runner', level='ERROR') as logs:
            worker(job, stop)
        self.assertEqual(job.run.call_count, 2)
        self.assertEqual(stop.waits, [298, 299])
        self.assertIn('retry independently of message delivery', '\n'.join(logs.output))
        notifications.assert_not_called()
        agent.assert_not_called()
        provider.assert_not_called()


if __name__ == '__main__':
    unittest.main()
