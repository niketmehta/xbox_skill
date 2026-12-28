"""Real-ledger income rotations: funding, quality, rollback and audit receipts."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from dividend_portfolio import CANDIDATES, DividendPortfolio
from dividend_runner import DividendPortfolioMonitor
from dividend_safety import DividendSafetyStore
from tests.test_dividend_safety import review


NOW = datetime(2026, 12, 28, 15, 10, tzinfo=timezone.utc)
SOURCE = 'https://www.sec.gov/Archives/edgar/data/test/dividend.htm'


class DividendRotationTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name)/'income.db'
        self.config = SimpleNamespace(DIVIDEND_PORTFOLIO_ENABLED=True,
            DIVIDEND_PORTFOLIO_START_DATE='2026-12-21', DIVIDEND_SAFETY_REQUIRED=True,
            DIVIDEND_REQUIRE_VERIFIED_EVENT=True, OPENCLAW_ENABLED=False)
        self.initial = NOW-timedelta(days=42)
        self.portfolio = DividendPortfolio(self.path, config=self.config, clock=lambda: self.initial)
        for symbol in CANDIDATES:
            self.portfolio.record_paper_buy(symbol, 24, 100, self.initial, 'fresh', now=self.initial)
        self.portfolio.mark_positions({s:self.quote() for s in CANDIDATES}, now=NOW)
        self.safety = DividendSafetyStore(self.path, config=self.config)
        for symbol, coverage in [('JNJ', 1.3), ('ABBV', 1.8)]:
            evidence = review(symbol)
            evidence['coverage']['numerator'] = coverage*100
            self.safety.record_review(symbol, evidence, now=NOW)
            self.portfolio.record_regular_rate(symbol, 1 if symbol=='JNJ' else 1.5, 4,
                NOW-timedelta(days=5), SOURCE, tax_character='dividend', now=NOW)
        self.portfolio.record_dividend('ABBV', 1.5, '2027-01-05', '2027-01-15', NOW-timedelta(days=5),
            SOURCE, payments_per_year=4, tax_character='dividend', now=NOW)

    @staticmethod
    def quote(price=100, observed_at=NOW):
        return {'price': price, 'observed_at': observed_at, 'source': 'fresh minute close'}

    def rotate(self, **kwargs):
        args = dict(rotation_id='income:2026-12:JNJ:ABBV', from_symbol='JNJ', to_symbol='ABBV',
                    sell_quote=self.quote(), buy_quote=self.quote(), now=NOW)
        args.update(kwargs)
        return self.portfolio.record_rotation(**args)

    def rows(self, query):
        with sqlite3.connect(self.path) as conn:
            return conn.execute(query).fetchall()

    def finances(self):
        return {t:self.rows('SELECT * FROM '+t) for t in
                ['dividend_meta', 'dividend_positions', 'dividend_trades', 'dividend_rotations']}

    def test_atomic_funded_rotation_records_linked_audit_and_both_costs(self):
        receipt = self.rotate()
        state = self.portfolio.status(NOW)
        self.assertNotIn('JNJ', {p['symbol'] for p in state['positions']})
        self.assertIn('ABBV', {p['symbol'] for p in state['positions']})
        self.assertEqual(len(state['positions']), 10)
        self.assertAlmostEqual(state['cash'], 985.6)
        self.assertEqual((receipt['sell_trade_id'], receipt['buy_trade_id']), (11,12))
        evidence = json.loads(receipt['evidence_json'])
        self.assertAlmostEqual(evidence['modeled_switch_fees'], 2.4)
        self.assertEqual(evidence['old_annual_income'], 96)
        self.assertEqual(evidence['new_annual_income'], 144)
        self.assertTrue(evidence['provisional_policy'])

    def test_failure_during_replacement_rolls_back_sale_cash_and_receipt(self):
        before = self.finances()
        real = self.portfolio._trade_in_connection
        def fail(conn, side, symbol, *args, **kwargs):
            if side=='BUY' and symbol=='ABBV':
                raise RuntimeError('injected replacement failure')
            return real(conn, side, symbol, *args, **kwargs)
        with patch.object(self.portfolio, '_trade_in_connection', side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, 'injected'):
                self.rotate()
        self.assertEqual(self.finances(), before)

    def test_stale_quote_weak_quality_or_lower_income_cannot_sell_holding(self):
        before = self.finances()
        for invalid in [self.quote(observed_at=NOW-timedelta(minutes=6)), self.quote(price=float('nan'))]:
            with self.assertRaises(ValueError):
                self.rotate(buy_quote=invalid)
            self.assertEqual(self.finances(), before)
        weak = review('ABBV')
        self.safety.record_review('ABBV', weak, now=NOW)
        with self.assertRaisesRegex(ValueError, 'Current comparable'):
            self.rotate()
        self.assertEqual(self.finances(), before)

    def test_higher_yield_alone_and_missing_old_evidence_do_not_rotate(self):
        self.rows("DELETE FROM dividend_safety_reviews WHERE symbol='JNJ'")
        before = self.finances()
        with self.assertRaises(ValueError):
            self.rotate()
        self.assertEqual(self.finances(), before)

    def test_repeat_is_idempotent_and_restart_cannot_duplicate_notifications(self):
        first = self.rotate()
        before = self.finances()
        restarted = DividendPortfolio(self.path, config=self.config, clock=lambda: NOW)
        self.assertEqual(restarted.record_rotation(first['rotation_id'], 'JNJ', 'ABBV', self.quote(), self.quote(), now=NOW), first)
        self.assertEqual(self.finances(), before)
        monitor = DividendPortfolioMonitor(self.config, restarted, clock=lambda: NOW)
        monitor._synchronize_events(NOW)
        monitor._synchronize_events(NOW)
        messages = self.rows("SELECT body FROM dividend_monitor_outbox WHERE event_key LIKE 'rotation:%'")
        self.assertEqual(len(messages), 1)
        self.assertIn('SELL JNJ -> BUY ABBV', messages[0][0])
        self.assertEqual(self.rows("SELECT count(*) FROM dividend_monitor_outbox WHERE event_key IN ('trade:11','trade:12')")[0][0], 0)

    def test_minimum_hold_monthly_limit_and_drawdown_pause(self):
        with sqlite3.connect(self.path) as conn:
            conn.execute("UPDATE dividend_trades SET traded_at=? WHERE symbol='JNJ' AND side='BUY'",
                         ((NOW-timedelta(days=29)).isoformat(),))
        with self.assertRaisesRegex(ValueError, 'minimum holding'):
            self.rotate()
        with sqlite3.connect(self.path) as conn:
            conn.execute("UPDATE dividend_trades SET traded_at=? WHERE symbol='JNJ' AND side='BUY'",
                         (self.initial.isoformat(),))
        # Fresh marks at a large price loss cannot be ignored for a new buy.
        self.portfolio.mark_positions({s:self.quote(price=90) for s in CANDIDATES}, now=NOW)
        before = self.finances()
        with self.assertRaisesRegex(ValueError, 'drawdown'):
            self.rotate()
        self.assertEqual(self.finances(), before)

    def test_lower_income_and_a_second_monthly_rotation_are_rejected(self):
        self.portfolio.record_regular_rate('ABBV', .5, 4, NOW-timedelta(days=1), SOURCE,
                                           tax_character='dividend', now=NOW)
        before = self.finances()
        with self.assertRaisesRegex(ValueError, 'income does not improve'):
            self.rotate()
        self.assertEqual(self.finances(), before)
        self.portfolio.record_regular_rate('ABBV', 1.5, 4, NOW, SOURCE,
                                           tax_character='dividend', now=NOW)
        self.rotate()
        with self.assertRaisesRegex(ValueError, 'one dividend opportunity'):
            self.rotate(rotation_id='other', from_symbol='PG', to_symbol='PEP')

    def test_monitor_records_both_decisions_without_broker_confirmations(self):
        monitor = DividendPortfolioMonitor(self.config, self.portfolio, clock=lambda: NOW)
        monitor._quote = Mock(side_effect=lambda symbol, now, bounds: (self.quote(), NOW))
        decisions, checks = {}, {}
        monitor._try_rotation({'ABBV'}, decisions, [NOW-timedelta(hours=1),NOW+timedelta(hours=5)], checks)
        self.assertEqual(decisions['JNJ']['action'], 'SELL_RECORDED')
        self.assertEqual(decisions['ABBV']['action'], 'BUY_RECORDED')
        self.assertEqual(decisions['JNJ']['rotation_id'], decisions['ABBV']['rotation_id'])

    def test_different_financial_periods_cannot_create_a_comparison_advantage(self):
        data = review('ABBV')
        data['coverage']['numerator'] = 180
        data['period_start'] = data['coverage']['period_start'] = '2026-07-01'
        self.safety.record_review('ABBV', data, now=NOW)
        self.assertTrue(self.safety.evaluate('ABBV', NOW)['eligible'])
        before = self.finances()
        with self.assertRaisesRegex(ValueError, 'matching financial periods'):
            self.rotate()
        self.assertEqual(self.finances(), before)

    def test_slow_event_request_rechecks_the_actual_commit_clock(self):
        clock = [NOW]
        self.config.EVENT_RISK_ENABLED = True
        monitor = DividendPortfolioMonitor(self.config, self.portfolio, clock=lambda: clock[0])
        monitor._quote = Mock(side_effect=lambda symbol, now, bounds: (self.quote(), NOW))
        monitor.event_risk = Mock()
        def slow(*args):
            clock[0] += timedelta(minutes=6)
            return {'eligible': True, 'reasons': []}
        monitor.event_risk.entry_check.side_effect = slow
        before = self.finances()
        decisions = {}
        monitor._try_rotation({'ABBV'}, decisions, [NOW-timedelta(hours=1),NOW+timedelta(hours=5)], {})
        self.assertEqual(decisions['ABBV']['action'], 'WAIT')
        self.assertEqual(self.finances(), before)

    def test_persisted_api_evidence_can_drive_a_real_monitor_rotation_without_a_snapshot_edit(self):
        provider, calendar = Mock(), Mock()
        provider.get_intraday_data.side_effect = lambda *args, **kwargs: pd.DataFrame(
            {'Close':[100]}, index=pd.DatetimeIndex([NOW-timedelta(minutes=1)]))
        calendar.get_session.return_value = {'is_trading_day':True, 'open':'09:30', 'close':'16:00'}
        calendar.is_last_trading_day_of_month.return_value = False
        monitor = DividendPortfolioMonitor(self.config, self.portfolio, provider, calendar, clock=lambda:NOW)
        monitor._reference = Mock(side_effect=RuntimeError('bundled reference unavailable'))
        result = monitor.scan(deliver=False)
        decisions = {row['symbol']:row for row in result['paper_decisions']}
        self.assertEqual(decisions['ABBV']['action'], 'BUY_RECORDED')
        self.assertEqual(decisions['JNJ']['action'], 'SELL_RECORDED')
        self.assertEqual(len(self.rows('SELECT * FROM dividend_rotations')), 1)
        self.assertIn('ABBV', {row['symbol'] for row in result['positions']})

    def test_untrusted_event_source_cannot_qualify_an_alternative(self):
        with sqlite3.connect(self.path) as conn:
            conn.execute("UPDATE dividend_declarations SET source_url='https://attacker.example/announcement' WHERE symbol='ABBV'")
        monitor = DividendPortfolioMonitor(self.config, self.portfolio, clock=lambda:NOW)
        monitor.reference_checks = {}
        monitor.missing_verified_events = ['ABBV']
        qualified = set()
        monitor._qualify_persisted_research(qualified, NOW)
        self.assertNotIn('ABBV', qualified)
        before = self.finances()
        with self.assertRaises(ValueError):
            self.rotate()
        self.assertEqual(self.finances(), before)

    def test_available_cash_for_whole_share_target_does_not_force_a_sale(self):
        # Raising cash by a normal earlier reduction leaves $2,499.24: below
        # the nominal cap but enough for all24 target shares costing $2,401.20.
        self.portfolio.record_paper_sell('PG', 16, 94.5, NOW, 'fresh quote', now=NOW)
        before = self.finances()
        self.assertLess(self.portfolio.status(NOW)['cash'], 2500)
        self.assertGreater(self.portfolio.status(NOW)['cash'], 2401.2)
        with self.assertRaisesRegex(ValueError, 'sale is unnecessary'):
            self.rotate()
        self.assertEqual(self.finances(), before)
        monitor = DividendPortfolioMonitor(self.config, self.portfolio, clock=lambda:NOW)
        monitor._quote = Mock(side_effect=lambda symbol, now, bounds:(self.quote(),NOW))
        decisions = {}
        monitor._try_rotation({'ABBV'}, decisions, [NOW-timedelta(hours=1),NOW+timedelta(hours=5)], {})
        self.assertEqual(decisions, {})
        self.assertEqual(self.finances(), before)

    def test_superseded_unsent_risk_reviews_preserve_history_and_deliver_linked_receipt(self):
        monitor = DividendPortfolioMonitor(self.config, self.portfolio, clock=lambda:NOW)
        monitor._queue('price-sell:JNJ:1', 'OLD PRICE RISK REVIEW', NOW-timedelta(minutes=1))
        monitor._queue('financial-exit-review:JNJ:1', 'OLD FINANCIAL RISK REVIEW', NOW-timedelta(minutes=1))
        monitor._queue('portfolio-sell:JNJ:2026-12-28', 'PORTFOLIO RISK STILL APPLIES', NOW-timedelta(minutes=1))
        self.rotate()
        before = self.finances()
        monitor._synchronize_events(NOW)
        with monitor._connection() as conn:
            conn.execute("UPDATE dividend_monitor_outbox SET delivered_at=? WHERE event_key LIKE 'trade:%'", (NOW.isoformat(),))
        self.config.OPENCLAW_ENABLED = True
        monitor.notifications = Mock()
        monitor.notifications.send_openclaw_whatsapp.return_value = True
        monitor._deliver(NOW)
        sent = monitor.notifications.send_openclaw_whatsapp.call_args[0][0]
        self.assertIn('SELL JNJ -> BUY ABBV', sent)
        self.assertIn('PORTFOLIO RISK STILL APPLIES', sent)
        self.assertNotIn('OLD PRICE RISK REVIEW', sent)
        self.assertNotIn('OLD FINANCIAL RISK REVIEW', sent)
        with monitor._connection() as conn:
            archived = conn.execute("SELECT body,delivered_at,superseded_at FROM dividend_monitor_outbox "
                "WHERE event_key IN ('price-sell:JNJ:1','financial-exit-review:JNJ:1')").fetchall()
        self.assertEqual(len(archived),2)
        self.assertTrue(all(row[1] is None and row[2] is not None for row in archived))
        self.assertEqual(self.finances(), before)


if __name__ == '__main__':
    unittest.main()
