from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from swing_campaign import SwingCampaign
from swing_runner import format_campaign_signal


ENTERED = datetime(2027, 1, 4, 16, tzinfo=timezone.utc)
NOW = ENTERED + timedelta(days=3)


class SwingRotationTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / 'funded.db'
        self.config = SimpleNamespace(SWING_CAMPAIGN_MAX_POSITIONS=1)
        self.book = SwingCampaign(self.path, config=self.config)
        self.book.process_scan([self.pick('OLD', ENTERED, 30)], {'OLD': self.quote(100, ENTERED)}, ENTERED)

    @staticmethod
    def pick(symbol='NEW', now=NOW, score=50, **changes):
        return {'symbol': symbol, 'entry_price': 100, 'stop_loss': 95, 'target_price': 115,
                'sector': symbol, 'strategy': 'momentum_breakout', 'generated_at': now.isoformat(),
                'research_run_id': 'run-' + now.isoformat(), 'research_generated_at': now.isoformat(),
                'research_horizon': 'WEEK', 'confidence': score, 'confidence_floor': 30, **changes}

    @staticmethod
    def quote(price=100, now=NOW, **changes):
        return {'price': price, 'observed_at': now.isoformat(), **changes}

    @staticmethod
    def evidence(score=30, action='BUY', now=NOW, **changes):
        return {'research_run_id': 'latest-held', 'research_generated_at': now.isoformat(),
                'research_horizon': 'WEEK', 'confidence': score, 'action': action, **changes}

    def rotate(self, now=NOW, evidence=None, candidate=None, old_price=110, new_quote=None):
        return self.book.process_scan([candidate or self.pick(now=now)], {
            'OLD': self.quote(old_price, now, rotation_research=evidence or self.evidence(now=now)),
            'NEW': new_quote or self.quote(now=now)}, now)

    def test_atomic_rotation_records_linked_actual_fills_and_preserves_cost_accounting(self):
        result = self.rotate()
        self.assertEqual([p['symbol'] for p in result['positions']], ['NEW'])
        swap = result['rotations'][0]
        sell, buy = result['new_exits'][0], result['new_entries'][0]
        self.assertEqual(swap['sold_trade_id'], sell['trade_id'])
        self.assertEqual(swap['bought_trade_id'], buy['trade_id'])
        self.assertEqual(sell['rotation_id'], buy['rotation_id'])
        self.assertEqual(swap['comparison']['score_gap'], 20)
        self.assertGreater(swap['comparison']['new_remaining_rr'], swap['comparison']['held_remaining_rr'])
        self.assertAlmostEqual(result['cash'], 25000 - 1200.6 + 1319.34 - 1200.6)
        self.assertGreaterEqual(result['cash'], 5000)
        self.assertAlmostEqual(result['realized_pnl'], 118.74)
        signals = self.book.list_pending_signals()
        linked = [s for s in signals if s.get('rotation_id')]
        self.assertEqual(len(linked), 2)
        for signal in linked:
            message = format_campaign_signal(signal)
            self.assertIn('SELL OLD -> BUY NEW', message)
            self.assertIn(swap['rotation_id'], message)
            self.assertIn('Modeled sell + buy fees', message)
        restarted = SwingCampaign(self.path, config=self.config).status(NOW)
        self.assertEqual(restarted['rotation_history'][0]['rotation_id'], swap['rotation_id'])
        retried = self.rotate()
        self.assertEqual(retried['rotations'], [])
        self.assertEqual(len(retried['closed_trades']), 1)

    def test_fill_failure_rolls_back_only_discretionary_pair_and_outbox(self):
        original = self.book._enter
        def fail_fill(conn, candidate, symbol, observation, now, preview=False):
            if preview:
                return original(conn, candidate, symbol, observation, now, preview=True)
            if symbol == 'NEW' and not self.book._open(conn):
                raise RuntimeError('replacement unavailable at fill')
            return original(conn, candidate, symbol, observation, now, preview=False)
        with patch.object(self.book, '_enter', side_effect=fail_fill):
            result = self.rotate()
        self.assertEqual([p['symbol'] for p in result['positions']], ['OLD'])
        self.assertEqual(result['cash'], 23799.4)
        self.assertEqual(result['realized_pnl'], 0)
        self.assertEqual(result['new_exits'], [])
        self.assertEqual(result['rotations'], [])
        self.assertEqual(len(self.book.list_pending_signals()), 1)
        self.assertIn('replacement unavailable', result['rejections'][0]['rotation_reason'])

    def test_new_sell_direction_is_a_weak_long_not_high_buy_confidence(self):
        result = self.rotate(evidence=self.evidence(90, 'SELL'))
        comparison = result['rotations'][0]['comparison']
        self.assertEqual(comparison['held_strength'], -90)
        self.assertEqual(comparison['score_gap'], 140)

    def test_small_score_gap_does_not_rotate_even_with_better_price_plan(self):
        self.assertEqual(self.rotate(evidence=self.evidence(45))['rotations'], [])

    def test_higher_score_without_improved_remaining_payoff_does_not_rotate(self):
        result = self.rotate(old_price=100)
        self.assertEqual(result['rotations'], [])
        self.assertEqual(result['new_exits'], [])

    def test_both_research_records_must_be_current_valid_week_evidence(self):
        cases = [
            (self.evidence(now=NOW-timedelta(minutes=61)), self.pick()),
            (self.evidence(), self.pick(research_generated_at=(NOW-timedelta(minutes=61)).isoformat())),
            (self.evidence(research_horizon='MONTH'), self.pick()),
            (self.evidence(), self.pick(research_horizon='MONTH')),
            (self.evidence(confidence=True), self.pick()),
            (self.evidence(action='UNKNOWN'), self.pick()),
            (self.evidence(), self.pick(confidence=float('nan'))),
        ]
        for evidence, candidate in cases:
            with self.subTest(evidence=evidence, candidate=candidate):
                result = self.rotate(evidence=evidence, candidate=candidate)
                self.assertEqual(result['rotations'], [])
                self.assertEqual(result['new_exits'], [])

    def test_stale_held_or_replacement_quote_cannot_trigger_sale(self):
        result = self.rotate(new_quote=self.quote(now=NOW-timedelta(minutes=6)))
        self.assertEqual(result['new_exits'], [])
        result = self.book.process_scan([self.pick()], {
            'OLD': self.quote(110, NOW-timedelta(minutes=6), rotation_research=self.evidence()),
            'NEW': self.quote()}, NOW)
        self.assertEqual(result['new_exits'], [])

    def test_minimum_holding_period_and_daily_turnover_limit(self):
        early = ENTERED + timedelta(days=2)
        self.assertEqual(self.rotate(now=early)['rotations'], [])
        self.assertEqual(len(self.rotate()['rotations']), 1)
        later = NOW + timedelta(minutes=1)
        result = self.book.process_scan([self.pick('THIRD', later, 90)], {
            'NEW': self.quote(110, later, rotation_research=self.evidence(10, now=later)),
            'THIRD': self.quote(now=later)}, later)
        self.assertEqual(result['rotations'], [])
        self.assertIn('Daily rotation limit', result['rejections'][0]['rotation_reason'])

    def test_post_sale_cooldown_prevents_churning_back_into_old_pick(self):
        self.rotate()
        later = NOW + timedelta(days=5)  # Three exchange sessions later.
        result = self.book.process_scan([self.pick('OLD', later, 90)], {
            'NEW': self.quote(110, later, rotation_research=self.evidence(10, now=later)),
            'OLD': self.quote(now=later)}, later)
        self.assertEqual(result['rotations'], [])
        self.assertIn('cooldown', result['rejections'][0]['rotation_reason'])

    def test_existing_pause_blocks_rotation_but_protective_stop_still_exits(self):
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute('UPDATE campaign_meta SET paused=1,pause_reason=?', ('Test review',))
        result = self.rotate()
        self.assertEqual(result['new_exits'], [])
        result = self.book.process_scan([self.pick()], {'OLD': self.quote(90), 'NEW': self.quote()}, NOW)
        self.assertEqual(result['new_exits'][0]['reason'], 'Stop loss')
        self.assertEqual(result['rotations'], [])

    def test_new_buy_fee_cannot_push_discretionary_pair_through_drawdown_limit(self):
        # Baseline equity at the fresh $110 mark is $25,119.40. The sale
        # leaves $25,118.74; the replacement fee would cross this $25,118.50
        # floor, so the entire discretionary swap must remain unrecorded.
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute('UPDATE campaign_meta SET peak_equity=?', (25118.50/.95,))
        result = self.rotate()
        self.assertEqual([p['symbol'] for p in result['positions']], ['OLD'])
        self.assertEqual(result['new_exits'], [])
        self.assertEqual(result['rotations'], [])
        self.assertEqual(result['cash'], 23799.4)
        self.assertEqual(result['pause_reason'], '')
        self.assertEqual(len(self.book.list_pending_signals()), 1)
        self.assertIn('Both rotation fees', result['rejections'][0]['rotation_reason'])

    def test_invalid_replacement_plan_does_not_sell_incumbent(self):
        self.assertEqual(self.rotate(candidate=self.pick(stop_loss=105))['new_exits'], [])

    def test_replacement_that_still_cannot_fit_risk_budget_never_sells(self):
        result = self.rotate(candidate=self.pick(entry_price=1000, stop_loss=900, target_price=1300),
                             new_quote=self.quote(1000))
        self.assertEqual([p['symbol'] for p in result['positions']], ['OLD'])
        self.assertEqual(result['new_exits'], [])
        self.assertEqual(result['cash'], 23799.4)
        self.assertIn('insufficient cash', result['rejections'][0]['rotation_reason'])

    def test_cash_constrained_book_can_rotate_without_spending_protected_reserve(self):
        options = SimpleNamespace(SWING_CAMPAIGN_RISK_PER_TRADE_PCT=.1,
                                  SWING_CAMPAIGN_MAX_OPEN_RISK_PCT=.99,
                                  SWING_CAMPAIGN_SECTOR_CAP_PCT=.99)
        self.book = SwingCampaign(Path(self.folder.name)/'cash-bound.db', config=options)
        picks = [self.pick(f'OLD{i}', ENTERED, 30) for i in range(8)]
        funded = self.book.process_scan(picks, {p['symbol']: self.quote(100, ENTERED) for p in picks}, ENTERED)
        self.assertLess(funded['cash']-5000, 100)
        quotes = {p['symbol']: self.quote(110 if p['symbol']=='OLD0' else 100,
                                        rotation_research=self.evidence()) for p in picks}
        result = self.book.process_scan([self.pick()], {**quotes, 'NEW': self.quote()}, NOW)
        self.assertEqual(result['rotations'][0]['from_symbol'], 'OLD0')
        self.assertGreaterEqual(result['cash'], 5000)
        self.assertEqual(len(result['positions']), 8)

    def test_ordinary_available_capacity_is_used_before_any_rotation(self):
        path = Path(self.folder.name) / 'ordinary.db'
        self.book = SwingCampaign(path, config=SimpleNamespace())
        self.book.process_scan([self.pick('OLD', ENTERED, 30)], {'OLD': self.quote(100, ENTERED)}, ENTERED)
        result = self.rotate()
        self.assertEqual(len(result['positions']), 2)
        self.assertEqual(result['new_exits'], [])
        self.assertEqual(result['rotations'], [])


if __name__ == '__main__':
    unittest.main()
