import json
import sqlite3
from contextlib import closing
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd

from council_memory import CouncilLearningMemory
from swing_learning import SwingLearningJob


def stamp(day, hour=21, minute=5):
    return datetime(2026, 12, day, hour, minute, tzinfo=timezone.utc)


class Calendar:
    def get_session(self, day):
        return {'date': day.isoformat(), 'is_trading_day': day.weekday() < 5 and day != date(2026, 12, 25),
                'open': '09:30:00', 'close': '16:00:00', 'source': 'test_exchange_calendar'}


class SwingLearningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.campaign = Path(self.temp.name) / 'campaign.db'
        self.memory = Path(self.temp.name) / 'memory.db'
        self.config = SimpleNamespace(COUNCIL_RAG_ENABLED=True, SWING_CAMPAIGN_ENABLED=True,
                                      SWING_CAMPAIGN_START_DATE='2026-12-21')
        self.provider = Mock()
        self.provider.get_market_movers.return_value = [{'symbol': 'WATCH', 'change_percent': 1.0}]
        self.job = SwingLearningJob(self.config, self.campaign, self.memory, self.provider, Calendar())
        with closing(sqlite3.connect(self.campaign)) as conn, conn:
            conn.execute('CREATE TABLE campaign_trades ('
                         'id INTEGER PRIMARY KEY,symbol TEXT,sector TEXT,strategy TEXT,quantity REAL,'
                         'entry_price REAL,entry_fee REAL,entry_time TEXT,entry_day TEXT,'
                         'exit_price REAL,exit_fee REAL,exit_time TEXT,realized_pnl REAL)')
        with closing(sqlite3.connect(self.memory)) as conn, conn:
            conn.execute('CREATE TABLE recommendation_runs '
                         '(run_id TEXT PRIMARY KEY,generated_at TEXT,payload_json TEXT)')
        self.run_history('morning', stamp(21, 14, 15), recommendations=[])

    def run_history(self, run_id, generated, recommendations=None, candidates=None, universe=None, **metadata):
        payload = {'recommendations': recommendations or [], 'candidate_snapshot': candidates or [],
                   'universe': universe or [], **metadata}
        with closing(sqlite3.connect(self.memory)) as conn, conn:
            conn.execute('INSERT OR REPLACE INTO recommendation_runs VALUES (?,?,?)',
                         (run_id, generated.isoformat(), json.dumps(payload)))

    def trade(self, trade_id=1, **overrides):
        row = dict(id=trade_id, symbol='AAA', sector='Technology', strategy='momentum', quantity=10,
                   entry_price=100.0, entry_fee=0.5, entry_time=stamp(21, 15).isoformat(), entry_day='2026-12-21',
                   exit_price=104.0, exit_fee=0.52, exit_time=stamp(21, 20).isoformat(), realized_pnl=38.98)
        row.update(overrides)
        with closing(sqlite3.connect(self.campaign)) as conn, conn:
            conn.execute('INSERT OR REPLACE INTO campaign_trades (' + ','.join(row) + ') VALUES ('
                         + ','.join('?' for _ in row) + ')', tuple(row.values()))

    def lessons(self, scope=None):
        with closing(sqlite3.connect(self.memory)) as conn, conn:
            conn.row_factory = sqlite3.Row
            sql = 'SELECT * FROM council_learning_lessons'
            if scope:
                return [dict(row) for row in conn.execute(sql + ' WHERE scope_type=?', (scope,))]
            return [dict(row) for row in conn.execute(sql)]

    def test_session_guards_do_not_read_provider_or_write_lessons(self):
        for now, expected in [(stamp(20), 'scheduled'), (stamp(21, 17), 'awaiting_close'),
                              (stamp(25), 'market_closed'), (stamp(27), 'market_closed')]:
            self.assertEqual(self.job.run(now)['status'], expected)
        self.provider.get_market_movers.assert_not_called()
        with closing(sqlite3.connect(self.memory)) as conn, conn:
            tables = [row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        self.assertNotIn('council_learning_lessons', tables)
        self.assertNotIn('swing_learning_runs', tables)

    def test_no_calendar_hours_fails_closed(self):
        self.job.calendar = SimpleNamespace(get_session=lambda day: {'is_trading_day': True})
        self.assertEqual(self.job.run(stamp(21))['status'], 'calendar_unavailable')
        self.provider.get_market_movers.assert_not_called()

    def test_learning_and_campaign_enable_flags_gate_run_and_health(self):
        for key in ('COUNCIL_RAG_ENABLED', 'SWING_CAMPAIGN_ENABLED', 'SWING_LEARNING_ENABLED'):
            setattr(self.config, key, False)
            self.assertEqual(self.job.run(stamp(21))['status'], 'disabled')
            self.assertFalse(self.job.health()['enabled'])
            setattr(self.config, key, True)
        self.provider.get_market_movers.assert_not_called()

    def test_closed_net_costs_and_idempotence_preserve_legacy(self):
        memory = CouncilLearningMemory(self.memory, self.config)
        memory.learn_from_trades('2026-12-21', [{'symbol': 'AAA', 'sector': 'Technology',
                                               'pnl': 3, 'pnl_pct': 0.3}])
        self.trade()
        result = self.job.run(stamp(21))
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(result['closed_trade_count'], 1)
        lesson = self.lessons('SWING_SYMBOL')[0]
        self.assertAlmostEqual(lesson['total_pnl'], 38.98)
        self.assertAlmostEqual(lesson['avg_pnl_pct'], 3.90)
        self.assertEqual(json.loads(lesson['metadata_json'])['trade_ids'], [1])
        legacy = self.lessons('SYMBOL')[0]
        self.assertEqual(legacy['total_pnl'], 3)
        before = self.lessons()
        repeat = self.job.run(stamp(21))
        self.assertEqual(repeat['closed_lessons_written'], 0)
        self.assertEqual(repeat['missed_lessons_written'], 0)
        self.assertEqual(before, self.lessons())
        self.assertEqual(self.provider.get_market_movers.call_count, 1)

    def test_open_positions_never_teach_and_exit_session_catches_up(self):
        self.trade(exit_price=None, exit_fee=None, exit_time=None, realized_pnl=None)
        first = self.job.run(stamp(21))
        self.assertEqual(first['closed_trade_count'], 0)
        self.assertFalse(self.lessons('SWING_SYMBOL'))
        self.trade(exit_time=stamp(22, 20).isoformat())
        result = self.job.run(stamp(23))
        self.assertEqual(result['closed_trade_count'], 0)
        self.assertEqual(result['catchup_sessions'][0]['lesson_date'], '2026-12-22')
        lesson = self.lessons('SWING_SYMBOL')[0]
        self.assertEqual(lesson['lesson_date'], '2026-12-22')
        self.assertEqual(self.provider.get_market_movers.call_count, 1)  # no historical mover replay

    def test_bad_outcomes_are_rejected_without_unrealized_or_hindsight_learning(self):
        invalid = [dict(entry_price=float('nan')), dict(quantity=0), dict(entry_fee=-1),
                   dict(realized_pnl=40), dict(entry_time=stamp(21, 20, 30).isoformat()),
                   dict(exit_time=stamp(21, 22).isoformat()),
                   dict(entry_time='2026-12-21T15:00:00'),
                   dict(strategy='historical_backfill:replay'),
                   dict(entry_time=stamp(18, 15).isoformat()),
                   dict(entry_time=stamp(21, 13).isoformat())]
        for number, overrides in enumerate(invalid, 1):
            self.trade(number, **overrides)
        self.trade(11, exit_price=None, exit_fee=None, exit_time=None, realized_pnl=None)
        result = self.job.run(stamp(21))
        self.assertEqual(result['closed_trade_count'], 0)
        self.assertEqual(result['rejected_closed_count'], len(invalid))
        self.assertFalse(self.lessons('SWING_SYMBOL'))

    def test_union_all_published_runs_holdings_and_dated_close_observations(self):
        self.run_history('morning', stamp(21, 14, 15), recommendations=[{'symbol': 'AAA'}])
        self.run_history('midday', stamp(21, 17), recommendations=[{'symbol': 'BBB'}],
                         candidates=[{'symbol': 'DDD', 'action': 'WAIT', 'objections': ['trend weak'],
                                      'sector': 'Technology'}], universe=['AAA', 'BBB', 'DDD'])
        self.run_history('study', stamp(21, 18), recommendations=[{'symbol': 'DDD'}],
                         source='early_entry_watch')
        self.run_history('late', stamp(21, 22), recommendations=[{'symbol': 'DDD'}])
        self.trade(symbol='HELD', exit_price=None, exit_fee=None, exit_time=None, realized_pnl=None)
        self.provider.get_market_movers.return_value = [
            {'symbol': symbol, 'change_percent': 8, 'source': 'alpaca_daily_fallback',
             'timestamp': stamp(21).isoformat()} for symbol in ['AAA', 'BBB', 'HELD', 'DDD']]
        self.provider.get_daily_data.return_value = pd.DataFrame({'Close': [100., 108.]},
                                                                index=pd.to_datetime(['2026-12-18', '2026-12-21']))
        result = self.job.run(stamp(21))
        self.assertEqual(result['recommendation_run_count'], 2)
        self.assertEqual(result['missed_observations'], 1)
        self.assertEqual(result['missed_coverage'], 'complete')
        self.provider.get_daily_data.assert_called_once_with('DDD', period='1mo')
        lesson = self.lessons('SWING_MISSED_SYMBOL')[0]
        self.assertEqual(lesson['scope_key'], 'DDD')
        self.assertEqual(lesson['trade_count'], 0)
        self.assertEqual(lesson['winners'], 0)
        self.assertEqual(lesson['total_pnl'], 0)
        metadata = json.loads(lesson['metadata_json'])
        observation = metadata['observations'][0]
        self.assertEqual(observation['run_ids'], ['midday', 'morning'])
        self.assertTrue(observation['screened'])
        self.assertEqual(observation['candidate_snapshots'][0]['objections'], ['trend weak'])

    def test_fake_fresh_fallback_cannot_teach_stale_prices_then_retries(self):
        self.provider.get_market_movers.return_value = [{'symbol': 'OLD', 'change_percent': 7,
                                                       'source': 'alpaca_daily_fallback', 'timestamp': stamp(21).isoformat()}]
        self.provider.get_daily_data.return_value = pd.DataFrame({'Close': [100., 107.]},
                                                                index=pd.to_datetime(['2026-12-17', '2026-12-18']))
        result = self.job.run(stamp(21))
        self.assertEqual(result['missed_coverage'], 'partial')
        self.assertEqual(result['missed_observations'], 0)
        self.assertFalse(self.lessons('SWING_MISSED_SYMBOL'))
        self.provider.get_daily_data.return_value = pd.DataFrame({'Close': [100., 107.]},
                                                                index=pd.to_datetime(['2026-12-18', '2026-12-21']))
        result = self.job.run(stamp(21))
        self.assertEqual(result['missed_coverage'], 'complete')
        self.assertEqual(result['missed_observations'], 1)
        self.assertEqual(self.provider.get_market_movers.call_count, 2)

    def test_no_run_history_does_not_claim_misses_or_block_outcomes(self):
        with closing(sqlite3.connect(self.memory)) as conn, conn:
            conn.execute('DELETE FROM recommendation_runs')
        self.trade()
        result = self.job.run(stamp(21))
        self.assertEqual(result['closed_trade_count'], 1)
        self.assertEqual(result['missed_coverage'], 'unavailable')
        self.provider.get_market_movers.assert_not_called()

    def test_ambiguous_same_day_run_is_reported_as_coverage_gap(self):
        with closing(sqlite3.connect(self.memory)) as conn, conn:
            conn.execute('INSERT INTO recommendation_runs VALUES (?,?,?)',
                         ('ambiguous', '2026-12-21T10:00:00', json.dumps({'recommendations': [{'symbol': 'AAA'}]})))
        self.trade()
        result = self.job.run(stamp(21))
        self.assertEqual(result['closed_trade_count'], 1)
        self.assertEqual(result['missed_coverage'], 'unavailable')
        self.assertTrue(any('ambiguous' in error for error in result['errors']))
        self.provider.get_market_movers.assert_not_called()

    def test_new_late_closed_record_refreshes_aggregate_once(self):
        self.trade()
        self.job.run(stamp(21))
        self.trade(2, symbol='AAA', exit_price=99, exit_fee=0.495, realized_pnl=-10.995)
        result = self.job.run(stamp(21))
        self.assertEqual(result['closed_trade_count'], 2)
        lesson = self.lessons('SWING_SYMBOL')[0]
        self.assertEqual(lesson['trade_count'], 2)
        self.assertAlmostEqual(lesson['total_pnl'], 27.98)
        self.assertEqual(self.job.run(stamp(21))['closed_lessons_written'], 0)

    def test_next_session_catchup_preserves_prior_contemporaneous_miss_audit(self):
        self.trade()
        self.job.run(stamp(21))
        result = self.job.run(stamp(22))
        previous = result['catchup_sessions'][0]
        self.assertEqual(previous['lesson_date'], '2026-12-21')
        self.assertEqual(previous['missed_coverage'], 'complete')
        self.assertEqual(previous['status'], 'complete')
        self.assertEqual(previous['recommendation_run_ids'], ['morning'])

    def test_health_is_read_only_network_free_and_exposes_audit(self):
        self.trade()
        self.job.run(stamp(21))
        self.provider.reset_mock()
        health = self.job.health()
        self.assertEqual(health['last_successful_date'], '2026-12-21')
        self.assertEqual(health['closed_outcomes_learned'], 1)
        self.assertEqual(health['latest_lesson_date'], '2026-12-21')
        self.provider.get_market_movers.assert_not_called()
        self.provider.get_daily_data.assert_not_called()
        missing = SwingLearningJob(self.config, self.campaign, Path(self.temp.name) / 'missing.db')
        self.assertEqual(missing.health()['lesson_count'], 0)
        self.assertFalse(missing.memory_db.exists())

    def test_source_scopes_are_retrievable_alongside_legacy(self):
        memory = CouncilLearningMemory(self.memory, self.config)
        today = datetime.now().date().isoformat()
        memory.learn_from_trades(today, [{'symbol': 'AAA', 'pnl': -2, 'pnl_pct': -0.2}])
        memory.learn_from_swing_trades(today, [{'symbol': 'AAA', 'pnl': 3, 'pnl_pct': 0.3,
                                               'trade_id': 1, 'source': 'swing_campaign_closed'}])
        feedback = memory.retrieve_feedback('AAA')
        self.assertIn('SYMBOL', [row['scope_type'] for row in feedback['lessons']])
        self.assertIn('SWING_SYMBOL', [row['scope_type'] for row in feedback['lessons']])

    def test_new_campaign_health_keeps_old_lessons_as_history_without_counting_old_outcomes(self):
        self.trade()
        self.job.run(stamp(21))
        old_health = self.job.health()
        self.assertGreater(old_health['all_sources_lesson_count'], 0)
        self.config.SWING_CAMPAIGN_START_DATE = '2026-12-28'
        health = self.job.health()
        self.assertIsNone(health['last_run'])
        self.assertEqual(health['closed_outcomes_learned'], 0)
        self.assertEqual(health['lesson_count'], 0)
        self.assertEqual(health['all_sources_lesson_count'], old_health['all_sources_lesson_count'])


if __name__ == '__main__':
    unittest.main()
