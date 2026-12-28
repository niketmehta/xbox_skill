"""Adversarial cross-layer checks for automatic, isolated paper rotations."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from swing_campaign import SwingCampaign
from swing_scanner import SwingCampaignScanner
import pandas as pd

from dividend_portfolio import (
    CANDIDATES, DividendPortfolio, REVIEWED_CANDIDATES, ROTATION_CANDIDATES,
    TARGET_WEIGHTS,
)
from dividend_safety import DividendSafetyStore


NOW = datetime(2026, 12, 28, 16, tzinfo=timezone.utc)


def evidence(symbol, *, cut=False):
    source = 'https://www.sec.gov/Archives/edgar/data/test/quarterly-report.htm'
    return {
        'period_start': '2026-01-01', 'period_end': '2026-09-30',
        'published_at': '2026-10-28T12:00:00Z',
        'reviewed_at': '2026-12-27T12:00:00Z', 'source_url': source,
        'coverage': {
            'method': DividendSafetyStore.expected_method(symbol),
            'numerator': 150, 'regular_dividends': 100, 'unit': 'USD',
            'period_start': '2026-01-01', 'period_end': '2026-09-30',
        },
        'debt': {
            'metric': DividendSafetyStore.expected_debt_metric(symbol),
            'value': 2, 'as_of': '2026-09-30',
        },
        'valuation': {
            'acceptable': True, 'basis': 'Current sourced valuation reviewed',
            'observed_at': '2026-12-27T12:00:00Z', 'source_url': source,
        },
        'dividend_history': {
            'cut_or_suspension': cut,
            'lookback_start': '2025-12-27', 'lookback_end': '2026-12-27',
            'reviewed_at': '2026-12-27T12:00:00Z', 'source_url': source,
        },
    }


class RotationEvidenceIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / 'dividend.db'
        self.store = DividendSafetyStore(self.path, config=SimpleNamespace())

    def test_alternatives_do_not_expand_initial_weights_or_create_extra_capital(self):
        self.assertTrue(ROTATION_CANDIDATES)
        self.assertEqual(set(TARGET_WEIGHTS), set(CANDIDATES))
        self.assertFalse(set(ROTATION_CANDIDATES) & set(TARGET_WEIGHTS))
        self.assertEqual(set(REVIEWED_CANDIDATES), set(CANDIDATES) | set(ROTATION_CANDIDATES))
        book = DividendPortfolio(self.path, config=SimpleNamespace(), clock=lambda: NOW)
        status = book.status(NOW)
        self.assertAlmostEqual(sum(TARGET_WEIGHTS.values()), 1)
        self.assertAlmostEqual(sum(item['budget'] for item in status['allocation_plan']), 25000)
        self.assertEqual(status['cash'], 25000)
        self.assertEqual(status['positions'], [])

    def test_verified_cut_does_not_hide_mismatched_debt_period(self):
        old = evidence('JNJ', cut=True)
        old['debt']['as_of'] = '2026-06-30'
        self.assertEqual(self.store.record_review('JNJ', old, NOW)['status'], 'BLOCKED')
        self.assertTrue(self.store.record_review('ABBV', evidence('ABBV'), NOW)['eligible'])
        compared = self.store.rotation_comparison('JNJ', 'ABBV', NOW)
        self.assertFalse(compared['eligible'], compared)

    def test_verified_cut_does_not_hide_a_history_window_after_its_review(self):
        old = evidence('JNJ', cut=True)
        old['coverage']['numerator'] = 90
        old['dividend_history']['reviewed_at'] = '2026-12-26T12:00:00Z'
        self.assertEqual(self.store.record_review('JNJ', old, NOW)['status'], 'BLOCKED')
        self.store.record_review('ABBV', evidence('ABBV'), NOW)
        compared = self.store.rotation_comparison('JNJ', 'ABBV', NOW)
        self.assertFalse(compared['eligible'], compared)

    def test_more_recent_incomplete_review_supersedes_formerly_passing_evidence(self):
        self.store.record_review('JNJ', evidence('JNJ'), NOW)
        strong = evidence('ABBV')
        strong['coverage']['numerator'] = 200
        self.store.record_review('ABBV', strong, NOW)
        self.assertTrue(self.store.rotation_comparison('JNJ', 'ABBV', NOW)['eligible'])
        later = NOW + timedelta(seconds=1)
        self.store.record_review('ABBV', {'reviewed_at': later.isoformat()}, later)
        compared = self.store.rotation_comparison('JNJ', 'ABBV', later)
        self.assertFalse(compared['eligible'], compared)


class DividendRotationEntitlementIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / 'dividend.db'
        self.opened = datetime(2026, 12, 21, 16, tzinfo=timezone.utc)
        self.now = self.opened
        self.config = SimpleNamespace(DIVIDEND_PORTFOLIO_START_DATE='2026-12-21')
        self.book = DividendPortfolio(self.path, config=self.config, clock=lambda: self.now)
        for symbol in CANDIDATES:
            self.book.record_paper_buy(symbol, 24, 100, self.opened, 'original completed minute', now=self.opened)
        self.now = datetime(2027, 1, 21, 16, tzinfo=timezone.utc)
        self.book.mark_positions({symbol: self.quote() for symbol in CANDIDATES}, now=self.now)
        store = DividendSafetyStore(self.path, config=self.config)
        for symbol, funding in [('JNJ', 150), ('ABBV', 200)]:
            supplied = evidence(symbol)
            supplied['reviewed_at'] = '2027-01-20T12:00:00Z'
            supplied['coverage']['numerator'] = funding
            supplied['valuation']['observed_at'] = '2027-01-20T12:00:00Z'
            supplied['dividend_history'].update(lookback_start='2026-01-20', lookback_end='2027-01-20',
                                                 reviewed_at='2027-01-20T12:00:00Z')
            store.record_review(symbol, supplied, self.now)
            self.book.record_regular_rate(symbol, 1 if symbol == 'JNJ' else 2, 4,
                '2027-01-04T12:00:00Z', 'https://www.sec.gov/Archives/edgar/data/test/dividend.htm',
                now=self.now, tax_character='dividend')
        self.book.record_dividend('JNJ', 1, '2027-01-21', '2027-01-28', '2027-01-04T12:00:00Z',
            'https://www.sec.gov/Archives/edgar/data/test/dividend.htm', payments_per_year=4,
            tax_character='dividend', now=self.now)
        self.book.record_dividend('ABBV', 2, '2027-01-25', '2027-02-01', '2027-01-04T12:00:00Z',
            'https://www.sec.gov/Archives/edgar/data/test/dividend.htm', payments_per_year=4,
            tax_character='dividend', now=self.now)

    def quote(self, price=100):
        return {'price': price, 'observed_at': self.now, 'source': 'fresh completed minute'}

    def test_sale_on_ex_date_preserves_earned_cash_and_replay_is_idempotent(self):
        self.assertEqual(self.book.status(self.now)['dividend_receivable'], 24)
        receipt = self.book.record_rotation('earned-income-pair', 'JNJ', 'ABBV', self.quote(), self.quote(), self.now)
        after = self.book.status(self.now)
        self.assertEqual(after['dividend_receivable'], 24)
        self.assertNotIn('JNJ', {row['symbol'] for row in after['positions']})
        self.assertIn('ABBV', {row['symbol'] for row in after['positions']})
        restarted = DividendPortfolio(self.path, config=self.config, clock=lambda: self.now)
        repeated = restarted.record_rotation('earned-income-pair', 'JNJ', 'ABBV', self.quote(), self.quote(), self.now)
        self.assertEqual(repeated, receipt)
        self.assertEqual(restarted.status(self.now)['cash'], after['cash'])
        with sqlite3.connect(self.path) as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM dividend_trades').fetchone()[0], 12)
        paid = restarted.process_payments(self.now + timedelta(days=7))
        self.assertEqual(paid['dividends_received'], 24)
        self.assertEqual(paid['dividend_receivable'], 48)  # Replacement's later, earned payment remains unpaid.
        self.assertEqual(paid['new_payments'][0]['symbol'], 'JNJ')
        twice = restarted.process_payments(self.now + timedelta(days=7))
        self.assertEqual(twice['dividends_received'], 24)
        self.assertEqual(twice['cash'], paid['cash'])
        self.assertEqual(twice['new_payments'], [])


class TradingRotationIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.opened = datetime(2027, 1, 4, 16, tzinfo=timezone.utc)
        self.now = self.opened + timedelta(days=3)

    def book(self, **changes):
        config = SimpleNamespace(SWING_CAMPAIGN_MAX_POSITIONS=1, **changes)
        return SwingCampaign(self.root / 'trading.db', config=config, clock=lambda: self.now)

    @staticmethod
    def candidate(symbol, now, **changes):
        return {
            'symbol': symbol, 'sector': symbol, 'strategy': 'paper test',
            'entry_price': 100, 'stop_loss': 95, 'target_price': 112.5,
            'generated_at': now.isoformat(), 'research_run_id': 'current-paper-research',
            'research_generated_at': now.isoformat(), 'research_horizon': 'WEEK',
            'confidence': 60, 'confidence_floor': 30, **changes,
        }

    @staticmethod
    def observation(price, observed, *, researched=None, **changes):
        result = {'price': price, 'observed_at': observed.isoformat(), **changes}
        if researched is not None:
            result['rotation_research'] = {
                'research_run_id': 'current-incumbent-research',
                'research_generated_at': researched.isoformat(),
                'research_horizon': 'WEEK', 'action': 'BUY', 'confidence': 20,
            }
        return result

    def test_regressed_incumbent_quote_cannot_be_reused_for_a_discretionary_sale(self):
        book = self.book()
        book.process_scan([self.candidate('OLD', self.opened)],
                          {'OLD': self.observation(100, self.opened)}, self.opened)
        book.process_scan([], {'OLD': self.observation(105, self.now)}, self.now)
        later = self.now + timedelta(minutes=1)
        result = book.process_scan(
            [self.candidate('NEW', later - timedelta(minutes=2))],
            {'NEW': self.observation(100, later),
             'OLD': self.observation(105, self.now - timedelta(minutes=1),
                                     researched=self.now - timedelta(minutes=2))},
            later,
        )
        self.assertEqual([row['symbol'] for row in result['positions']], ['OLD'])
        self.assertEqual(result['new_exits'], [])
        self.assertEqual(result['new_entries'], [])
        self.assertEqual(result['rotations'], [])

    def test_failed_pair_does_not_roll_back_an_earlier_protective_exit(self):
        config = SimpleNamespace(
            SWING_CAMPAIGN_MAX_POSITIONS=2,
            SWING_CAMPAIGN_RISK_PER_TRADE_PCT=.1,
            SWING_CAMPAIGN_MAX_OPEN_RISK_PCT=.99,
            SWING_CAMPAIGN_SECTOR_CAP_PCT=.10,
        )
        book = SwingCampaign(self.root / 'trading.db', config=config, clock=lambda: self.now)
        book.process_scan([self.candidate('STOP', self.opened), self.candidate('OLD', self.opened)],
                          {symbol: self.observation(100, self.opened) for symbol in ('STOP', 'OLD')},
                          self.opened)
        enter = book._enter

        def fail_replacement(conn, candidate, symbol, observation, now, preview=False):
            if (symbol == 'NEW' and not preview and not conn.execute(
                    "SELECT 1 FROM campaign_trades WHERE symbol='OLD' AND exit_time IS NULL").fetchone()):
                raise RuntimeError('Injected replacement persistence failure')
            return enter(conn, candidate, symbol, observation, now, preview)

        with patch.object(book, '_enter', side_effect=fail_replacement):
            result = book.process_scan(
                [self.candidate('NEW', self.now, sector='OLD')],
                {'STOP': self.observation(94, self.now),
                 'OLD': self.observation(105, self.now, researched=self.now),
                 'NEW': self.observation(100, self.now)}, self.now)
        self.assertEqual([row['symbol'] for row in result['positions']], ['OLD'])
        self.assertEqual([row['symbol'] for row in result['new_exits']], ['STOP'])
        self.assertEqual(result['new_exits'][0]['reason'], 'Stop loss')
        self.assertEqual(result['new_entries'], [])
        self.assertEqual(result['rotations'], [])
        self.assertEqual([row['symbol'] for row in result['closed_trades']], ['STOP'])


class TradingRotationResearchIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / 'research.db'
        with sqlite3.connect(self.path) as conn:
            conn.execute('CREATE TABLE recommendation_runs(run_id TEXT PRIMARY KEY,generated_at TEXT,payload_json TEXT)')
        agent = SimpleNamespace(recommendation_engine=SimpleNamespace(db_path=self.path))
        self.scanner = SwingCampaignScanner(agent)

    def save(self, run_id, generated_at, recommendations, snapshot=None, horizon='WEEK'):
        payload = {'run_id': run_id, 'horizon': horizon,
                   'recommendations': recommendations, 'candidate_snapshot': snapshot or []}
        with sqlite3.connect(self.path) as conn:
            conn.execute('INSERT INTO recommendation_runs VALUES(?,?,?)',
                         (run_id, generated_at.isoformat(), json.dumps(payload)))

    @staticmethod
    def pick(**changes):
        return {'symbol': 'OLD', 'action': 'BUY', 'confidence': 70,
                'confidence_valid': True, 'horizon': 'WEEK', **changes}

    def test_conflicting_published_and_snapshot_directions_cannot_justify_sale(self):
        self.save('conflict', NOW, [self.pick()], [self.pick(action='SELL')])
        evidence = self.scanner._held_rotation_research(['OLD'], pd.Timestamp(NOW)).get('OLD')
        book = SwingCampaign(Path(self.folder.name) / 'trading.db', config=SimpleNamespace())
        with self.assertRaises((TypeError, ValueError)):
            book._rotation_research(evidence, NOW)

    def test_conflicting_same_batch_strengths_do_not_select_the_weaker_version(self):
        self.save('conflict', NOW, [self.pick()], [self.pick(confidence=10)])
        evidence = self.scanner._held_rotation_research(['OLD'], pd.Timestamp(NOW)).get('OLD')
        book = SwingCampaign(Path(self.folder.name) / 'trading.db', config=SimpleNamespace())
        with self.assertRaises((TypeError, ValueError)):
            book._rotation_research(evidence, NOW)

    def test_newer_incomplete_or_month_horizon_research_vetoes_older_weak_long(self):
        for number, changes in enumerate(({'confidence_valid': False}, {'horizon': 'MONTH'})):
            with self.subTest(changes=changes):
                older = NOW + timedelta(minutes=number*3)
                self.save('old-'+str(number), older, [self.pick(action='SELL', confidence=90)])
                newer = older + timedelta(minutes=1)
                self.save('new-'+str(number), newer, [self.pick(**changes)])
                evidence = self.scanner._held_rotation_research(['OLD'], pd.Timestamp(newer))['OLD']
                self.assertEqual(evidence['research_run_id'], 'new-'+str(number))
                book = SwingCampaign(Path(self.folder.name) / ('trading-'+str(number)+'.db'), config=SimpleNamespace())
                with self.assertRaises((TypeError, ValueError)):
                    book._rotation_research(evidence, newer)


if __name__ == '__main__':
    unittest.main()
