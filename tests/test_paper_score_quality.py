"""Forward paper outcome evidence must not invent historical score quality."""

from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from portfolio_actions import enrich_trading_status
from swing_learning import paper_score_quality


NOW = datetime(2026, 12, 28, 18, tzinfo=timezone.utc)
ENTERED = NOW - timedelta(hours=2)


class PaperScoreQualityTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'paper.db'
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.executescript('''
                CREATE TABLE campaign_meta(id INTEGER PRIMARY KEY);
                INSERT INTO campaign_meta VALUES(1);
                CREATE TABLE campaign_trades(
                    id INTEGER PRIMARY KEY,symbol TEXT,strategy TEXT,quantity INTEGER,
                    entry_price REAL,entry_fee REAL,entry_time TEXT,target_price REAL,
                    exit_price REAL,exit_fee REAL,exit_time TEXT,exit_reason TEXT,realized_pnl REAL);
                CREATE TABLE campaign_signals(
                    id INTEGER PRIMARY KEY,event_key TEXT UNIQUE,payload_json TEXT,created_at TEXT);
            ''')

    def add_trade(self, trade_id=1, score=32, minimum=30, closed=None, entered=ENTERED,
                  payload_changes=None, row_changes=None, metadata=True):
        row = dict(id=trade_id, symbol='STK' + str(trade_id), strategy='momentum_breakout',
                   quantity=10, entry_price=100., entry_fee=.5, entry_time=entered.isoformat(),
                   target_price=112.5, exit_price=None, exit_fee=None, exit_time=None,
                   exit_reason=None, realized_pnl=None)
        if closed:
            price, reason, exited = closed
            fee = 10 * price * .0005
            row.update(exit_price=price, exit_fee=fee, exit_time=exited.isoformat(),
                       exit_reason=reason, realized_pnl=10 * (price - 100) - .5 - fee)
        row.update(row_changes or {})
        payload = dict(id=trade_id, trade_id=trade_id, symbol=row['symbol'], action='BUY',
                       quantity=row['quantity'], entry_price=row['entry_price'], entry_fee=row['entry_fee'],
                       target_price=row['target_price'],
                       entry_time=row['entry_time'], created_at=row['entry_time'],
                       research_run_id='observed-run-' + str(trade_id),
                       research_generated_at=(entered - timedelta(minutes=5)).isoformat(),
                       confidence=score, confidence_floor=minimum, calibrated_probability=False)
        payload.update(payload_changes or {})
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute('INSERT INTO campaign_trades (' + ','.join(row) + ') VALUES ('
                         + ','.join('?' for _ in row) + ')', tuple(row.values()))
            if metadata:
                conn.execute('INSERT INTO campaign_signals(event_key,payload_json,created_at) VALUES(?,?,?)',
                             ('BUY:' + str(trade_id), json.dumps(payload), row['entry_time']))

    def test_missing_database_is_unavailable_and_never_created(self):
        missing = self.path.with_name('missing.db')
        with patch('data_provider.MarketDataProvider') as provider:
            quality = paper_score_quality(missing, now=NOW)
        self.assertEqual(quality['status'], 'unavailable')
        self.assertIsNone(quality['closed_trades'])
        self.assertIsNone(quality['target_exits'])
        self.assertFalse(missing.exists())
        provider.assert_not_called()

    def test_empty_book_and_open_book_remain_unproven_with_no_hit_rate(self):
        quality = paper_score_quality(self.path, now=NOW)
        self.assertEqual(quality['status'], 'unproven')
        self.assertEqual(quality['forward_trades'], 0)
        self.assertIsNone(quality['observed_target_exit_rate'])
        self.assertIsNone(quality['net_realized_pnl'])
        self.add_trade()
        before = self.path.read_bytes()
        with patch('data_provider.MarketDataProvider') as provider:
            quality = paper_score_quality(self.path, now=NOW)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(quality['status'], 'unproven')
        self.assertFalse(quality['calibrated_probability'])
        self.assertEqual(quality['forward_trades'], 1)
        self.assertEqual(quality['open_trades'], 1)
        self.assertEqual(quality['confidence_bands']['30-35']['open_trades'], 1)
        self.assertIsNone(quality['observed_target_exit_rate'])
        provider.assert_not_called()

    def test_closed_metrics_use_recorded_costs_and_closed_only_target_denominator(self):
        exited = NOW - timedelta(minutes=1)
        self.add_trade(1, score=32, closed=(112.5, 'Target reached', exited))
        self.add_trade(2, score=37, closed=(95, 'Stop loss', exited))
        self.add_trade(3, score=45, closed=(102, 'Completed daily close below a declining 50-session average', exited))
        self.add_trade(4, score=33)
        quality = paper_score_quality(self.path, now=NOW)
        self.assertEqual(quality['status'], 'descriptive_only')
        self.assertEqual(quality['forward_trades'], 4)
        self.assertEqual(quality['open_trades'], 1)
        self.assertEqual(quality['closed_trades'], 3)
        self.assertEqual((quality['target_exits'], quality['stop_exits'], quality['trend_exits']), (1, 1, 1))
        self.assertAlmostEqual(quality['observed_target_exit_rate'], 1 / 3)
        self.assertAlmostEqual(quality['net_realized_pnl'], 91.95)
        self.assertAlmostEqual(quality['confidence_bands']['30-35']['net_realized_pnl'], 123.94)
        self.assertEqual(quality['confidence_bands']['35-40']['stop_exits'], 1)
        self.assertEqual(quality['confidence_bands']['40+']['trend_exits'], 1)
        self.assertIn('not a calibrated probability', ' '.join(quality['limitations']))

    def test_future_entries_and_future_exits_do_not_look_ahead(self):
        self.add_trade(1, closed=(112.5, 'Target reached', NOW + timedelta(hours=1)))
        self.add_trade(2, entered=NOW + timedelta(hours=1))
        quality = paper_score_quality(self.path, now=NOW)
        self.assertEqual(quality['forward_trades'], 1)
        self.assertEqual(quality['excluded_future_trades'], 1)
        self.assertEqual(quality['open_trades'], 1)
        self.assertEqual(quality['target_exits'], 0)
        self.assertEqual(quality['closed_trades'], 0)
        self.assertIsNone(quality['net_realized_pnl'])
        self.assertIsNone(quality['observed_target_exit_rate'])

    def test_unknown_mismatched_future_or_backfill_metadata_is_excluded_from_bands(self):
        changes = [
            {'trade_id': 999}, {'symbol': 'OTHER'}, {'research_run_id': None},
            {'research_generated_at': (ENTERED + timedelta(seconds=1)).isoformat()},
            {'research_generated_at': ENTERED.replace(tzinfo=None).isoformat()},
            {'confidence': float('nan')}, {'confidence_floor': None},
            {'target_price': float('nan')}, {'target_price': 100},
            {'calibrated_probability': True}, {'entry_price': 101},
            {'created_at': (NOW + timedelta(hours=1)).isoformat()},
        ]
        for trade_id, change in enumerate(changes, 1):
            self.add_trade(trade_id, payload_changes=change)
        self.add_trade(20, metadata=False)
        self.add_trade(21, row_changes={'strategy': 'historical_backfill:replay'})
        quality = paper_score_quality(self.path, now=NOW)
        self.assertEqual(quality['forward_trades'], 0)
        self.assertEqual(quality['unknown_score_trades'], len(changes) + 2)
        self.assertEqual(quality['excluded_backfill_trades'], 1)
        self.assertTrue(all(band['forward_trades'] == 0 for band in quality['confidence_bands'].values()))
        self.assertEqual(quality['status'], 'unproven')

    def test_newer_research_cannot_supply_or_change_entry_scores(self):
        self.add_trade(1, score=34)
        self.add_trade(2, metadata=False)
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute('CREATE TABLE recommendation_runs(run_id TEXT,payload_json TEXT)')
            conn.execute('INSERT INTO recommendation_runs VALUES(?,?)',
                         ('later-run', json.dumps({'confidence': 99, 'symbol': 'STK2'})))
        quality = paper_score_quality(self.path, now=NOW)
        self.assertEqual(quality['forward_trades'], 1)
        self.assertEqual(quality['unknown_score_trades'], 1)
        self.assertEqual(quality['confidence_bands']['30-35']['open_trades'], 1)
        self.assertEqual(quality['confidence_bands']['40+']['forward_trades'], 0)

    def test_corrupt_closed_pnl_and_inexact_target_reasons_do_not_inflate_target_success(self):
        exited = NOW - timedelta(minutes=1)
        self.add_trade(1, closed=(112.5, 'Target reached', exited), row_changes={'realized_pnl': 5000})
        self.add_trade(2, closed=(105, 'target reached', exited))
        quality = paper_score_quality(self.path, now=NOW)
        self.assertEqual(quality['forward_trades'], 2)
        self.assertEqual(quality['unknown_outcome_trades'], 1)
        self.assertEqual(quality['closed_trades'], 1)
        self.assertEqual(quality['target_exits'], 0)
        self.assertEqual(quality['other_exits'], 1)
        self.assertAlmostEqual(quality['net_realized_pnl'], 48.98)

    def test_editing_ledger_target_cannot_relabel_the_original_buy_target(self):
        self.add_trade()
        with closing(sqlite3.connect(self.path)) as conn, conn:
            # A later row edit makes the exit agree with the new target, while
            # the immutable original BUY still records its $112.50 target.
            conn.execute('UPDATE campaign_trades SET target_price=115,exit_price=115,'
                         'exit_fee=.575,exit_time=?,exit_reason=?,realized_pnl=148.925 WHERE id=1',
                         ((NOW - timedelta(minutes=1)).isoformat(), 'Target reached'))
        quality = paper_score_quality(self.path, now=NOW)
        self.assertEqual(quality['status'], 'unproven')
        self.assertEqual(quality['unknown_score_trades'], 1)
        self.assertEqual(quality['exclusion_reasons']['mismatched_entry_ledger'], 1)
        self.assertEqual(quality['forward_trades'], 0)
        self.assertEqual(quality['target_exits'], 0)
        self.assertIsNone(quality['observed_target_exit_rate'])
        self.assertIsNone(quality['net_realized_pnl'])

    def test_action_enrichment_attaches_quality_before_scheduled_return(self):
        config = SimpleNamespace(SWING_CAMPAIGN_DB_PATH=self.path,
                                 SWING_CAMPAIGN_START_DATE='2027-01-04', PAPER_PROPOSALS_ENABLED=False)
        status = {'status': 'scheduled', 'positions': [], 'start_date': '2027-01-04'}
        result = enrich_trading_status(status, config=config, now=NOW)
        self.assertEqual(result['action_summary']['action'], 'WAIT')
        self.assertEqual(result['score_quality']['status'], 'unproven')
        self.assertEqual(result['score_quality']['closed_trades'], 0)
        self.assertNotIn('score_quality', status)


if __name__ == '__main__':
    unittest.main()
