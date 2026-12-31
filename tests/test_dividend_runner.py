from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from dividend_portfolio import CANDIDATES, REVIEWED_CANDIDATES, DividendPortfolio
from dividend_runner import DividendPortfolioMonitor


NOW = datetime(2026, 12, 21, 15, 5, tzinfo=timezone.utc)


class DividendRunnerTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.now = NOW - timedelta(hours=1)
        self.config = SimpleNamespace(DIVIDEND_PORTFOLIO_ENABLED=True,
                                      DIVIDEND_PORTFOLIO_START_DATE='2026-12-21',
                                      DIVIDEND_PORTFOLIO_DB_PATH=str(Path(self.folder.name) / 'dividend.db'),
                                      DIVIDEND_PORTFOLIO_CAPITAL=25000,
                                      DIVIDEND_PORTFOLIO_GOAL_MONTHLY=1000, OPENCLAW_ENABLED=False)
        self.portfolio = DividendPortfolio(self.config.DIVIDEND_PORTFOLIO_DB_PATH,
                                           config=self.config, clock=lambda: self.now)
        self.now = NOW
        self.provider = Mock()
        self.provider.get_intraday_data.side_effect = lambda *args, **kwargs: self.minutes()
        self.calendar = Mock()
        self.calendar.get_session.side_effect = self.session
        self.calendar.is_last_trading_day_of_month.side_effect = lambda day: day == date(2026, 12, 31)
        self.notifications = Mock()
        self.notifications.send_openclaw_whatsapp.return_value = True
        self.monitor = DividendPortfolioMonitor(self.config, self.portfolio, self.provider,
                                                self.calendar, self.notifications, lambda: self.now)
        self.reference = {'as_of': '2026-12-20', 'stocks': {
            symbol: {'regular_amount': 1, 'payments_per_year': 12 if symbol in {'O', 'ADC', 'MAIN'} else 4,
                     'declared_at': '2026-12-01T15:00:00+00:00',
                     'source_url': 'https://www.sec.gov/Archives/edgar/data/dividend-declaration',
                     'events': []}
            for symbol in CANDIDATES}}
        self.monitor._reference = Mock(side_effect=lambda: self.reference)

    @staticmethod
    def session(day):
        closed = day.weekday() >= 5 or day in {date(2026, 12, 25), date(2027, 1, 1)}
        return {'is_trading_day': not closed, 'open': '09:30',
                'close': '13:00' if day == date(2026, 12, 24) else '16:00'}

    def minutes(self, price=100, at=None):
        at = at or self.now
        return pd.DataFrame({'Close': [price]},
                            index=pd.DatetimeIndex([at - timedelta(minutes=1)]))

    def outbox(self):
        with self.monitor._connection() as conn:
            return conn.execute('SELECT event_key,body,delivered_at FROM dividend_monitor_outbox ORDER BY event_key').fetchall()

    def test_scheduled_or_disabled_never_reads_sources_quotes_or_sends(self):
        self.now = NOW - timedelta(days=1)
        result = self.monitor.scan()
        self.assertEqual(result['status'], 'scheduled')
        self.monitor._reference.assert_not_called()
        self.calendar.get_session.assert_not_called()
        self.provider.get_intraday_data.assert_not_called()
        self.notifications.send_openclaw_whatsapp.assert_not_called()
        self.config.DIVIDEND_PORTFOLIO_ENABLED = False
        self.assertEqual(self.monitor.scan()['status'], 'disabled')

    def test_approved_weights_fund_whole_share_paper_entries_once_with_costs(self):
        result = self.monitor.scan(deliver=False)
        self.assertEqual(result['scan_errors'], [])
        self.assertEqual(len(result['positions']), 10)
        self.assertEqual({row['quantity'] for row in result['positions']}, {24})
        self.assertAlmostEqual(result['cash'], 988)
        self.assertEqual(result['projected_annual_regular_cash'], 1536)
        self.assertTrue(result['automatic_purchases'])
        with self.monitor._connection() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM dividend_trades').fetchone()[0], 10)
        self.now += timedelta(minutes=5)
        restarted = DividendPortfolioMonitor(self.config, self.portfolio, self.provider,
                                             self.calendar, self.notifications, lambda: self.now)
        restarted._reference = self.monitor._reference
        restarted.scan(deliver=False)
        with restarted._connection() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM dividend_trades').fetchone()[0], 10)
        self.assertEqual(len(self.outbox()), 11)  # ten entries and one weekly update
        for _, body, _ in self.outbox():
            self.assertTrue(body.startswith('DIVIDEND INCOME | $25,000.00 PAPER\n'))
            self.assertEqual(body.count('DIVIDEND INCOME | $25,000.00 PAPER'), 1)

    def test_initial_allocation_waits_thirty_minutes_and_uses_exact_session_hours(self):
        self.now = NOW.replace(hour=14, minute=45)
        self.assertEqual(self.monitor.scan(deliver=False)['positions'], [])
        self.calendar.get_session.side_effect = None
        self.calendar.get_session.return_value = {'is_trading_day': True}
        self.now = NOW
        self.assertEqual(self.monitor.scan(deliver=False)['positions'], [])
        self.assertEqual(self.portfolio.status(self.now)['cash'], 25000)

    def test_stale_future_and_afterhours_bars_cannot_create_purchases(self):
        for bars in (self.minutes(at=self.now - timedelta(minutes=6)),
                     self.minutes(at=self.now + timedelta(minutes=1)),
                     self.minutes(at=NOW.replace(hour=12))):
            self.provider.get_intraday_data.side_effect = None
            self.provider.get_intraday_data.return_value = bars
            result = self.monitor.scan(deliver=False)
            self.assertFalse(result['positions'])
        self.assertEqual(result['cash'], 25000)

    def test_slow_quote_reads_revalidate_data_and_session_at_commit(self):
        def slow(*args, **kwargs):
            bars = self.minutes()
            self.now += timedelta(minutes=6)
            return bars
        self.provider.get_intraday_data.side_effect = slow
        result = self.monitor.scan(deliver=False)
        self.assertFalse(result['positions'])
        self.assertTrue(result['scan_errors'])

    def test_failed_symbol_does_not_block_other_allocations(self):
        self.provider.get_intraday_data.side_effect = lambda symbol, **kwargs: pd.DataFrame() if symbol == 'O' else self.minutes()
        result = self.monitor.scan(deliver=False)
        self.assertEqual(len(result['positions']), 9)
        self.assertNotIn('O', {row['symbol'] for row in result['positions']})
        self.assertTrue(any(row.get('symbol') == 'O' for row in result['scan_errors']))

    def test_sold_holding_is_never_automatically_bought_again(self):
        self.monitor.scan(deliver=False)
        self.now += timedelta(minutes=1)
        self.portfolio.record_paper_sell('O', 24, 101, self.now, 'paper sell quote', now=self.now)
        self.now += timedelta(minutes=1)
        result = self.monitor.scan(deliver=False)
        self.assertEqual(len(result['positions']), 9)
        with self.monitor._connection() as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM dividend_trades WHERE side='BUY' AND symbol='O'").fetchone()[0], 1)

    def test_stale_or_missing_reference_blocks_new_entries_without_inventing_income(self):
        self.reference['as_of'] = '2026-06-01'
        result = self.monitor.scan(deliver=False)
        self.assertFalse(result['positions'])
        self.assertGreater(result['reference_age_days'], 90)
        self.monitor._reference.side_effect = RuntimeError('reference unavailable')
        result = self.monitor.scan(deliver=False)
        self.assertFalse(result['positions'])
        self.assertEqual(result['cash_distributions_received'], 0)

    def test_recorded_payments_and_events_are_idempotent_across_restart(self):
        event = dict(amount_per_share=1, ex_date='2026-12-22', pay_date='2026-12-28',
                     declared_at='2026-12-01T15:00:00+00:00',
                     source_url='https://www.sec.gov/Archives/edgar/data/dividend-declaration',
                     kind='regular', currency='USD', payments_per_year=12)
        self.reference['stocks']['O']['events'] = [event]
        self.monitor.scan(deliver=False)
        self.now = datetime(2026, 12, 28, 15, 5, tzinfo=timezone.utc)
        result = self.monitor.scan(deliver=False)
        self.assertEqual(result['cash_distributions_received'], 24)
        first_cash = result['cash']
        self.monitor.scan(deliver=False)
        self.assertEqual(self.portfolio.status(self.now)['cash'], first_cash)
        self.assertEqual(sum(key.startswith('payment:') for key, _, _ in self.outbox()), 1)

    def test_outbox_recovers_committed_fill_and_failed_delivery_retries_without_refill(self):
        self.portfolio.record_paper_buy('O', 10, 100, self.now, 'paper quote', now=self.now)
        self.config.OPENCLAW_ENABLED = True
        self.notifications.send_openclaw_whatsapp.return_value = False
        self.monitor.scan()
        self.assertTrue(any(key == 'trade:1' and delivered is None for key, _, delivered in self.outbox()))
        self.notifications.send_openclaw_whatsapp.return_value = True
        for _ in range(3):
            self.monitor.scan()
        self.assertTrue(all(delivered is not None for _, _, delivered in self.outbox()))
        with self.monitor._connection() as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM dividend_trades WHERE side='BUY' AND symbol='O'").fetchone()[0], 1)

    def test_reference_payout_cut_raises_review_but_does_not_sell(self):
        self.monitor.scan(deliver=False)
        self.now += timedelta(days=1)
        self.reference['as_of'] = '2026-12-22'
        self.reference['stocks']['O'].update(regular_amount=.5, declared_at=self.now.isoformat())
        result = self.monitor.scan(deliver=False)
        self.assertEqual(len(result['positions']), 10)
        self.assertEqual(sum(key.startswith('cut:O:') for key, _, _ in self.outbox()), 1)
        with self.monitor._connection() as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM dividend_trades WHERE side='SELL'").fetchone()[0], 0)

    def test_weekly_monthly_and_quarterly_messages_are_not_daily(self):
        self.monitor.scan(deliver=False)
        self.now += timedelta(days=1)
        self.monitor.scan(deliver=False)
        self.assertEqual(sum(key.startswith('week:') for key, _, _ in self.outbox()), 1)
        self.now = datetime(2026, 12, 31, 21, 10, tzinfo=timezone.utc)
        result = self.monitor.scan(deliver=False)
        keys = [key for key, _, _ in self.outbox()]
        self.assertIn('month:2026-12', keys)
        self.assertIn('quarter:2026-12', keys)
        self.assertEqual(result['cash_distributions_received'], 0)
        self.monitor.scan(deliver=False)
        self.assertEqual(sum(key.startswith('month:') for key, _, _ in self.outbox()), 1)

    def test_midweek_weekly_catchup_waits_until_ten_eastern(self):
        self.now = NOW + timedelta(days=3, minutes=-10)
        state = self.monitor.scan(deliver=False)
        self.assertEqual(state['scan_errors'], [])
        self.assertEqual(state['positions'], [])
        self.provider.get_intraday_data.assert_not_called()
        self.assertEqual(self.outbox(), [])

        self.now += timedelta(minutes=10)
        self.monitor.scan(deliver=False)
        self.monitor.scan(deliver=False)
        self.assertEqual(sum(key.startswith('week:') for key, _, _ in self.outbox()), 1)

    def test_competing_monitor_lease_blocks_all_quote_and_delivery_work(self):
        with self.monitor._connection() as conn:
            conn.execute('INSERT INTO dividend_monitor_lock VALUES(1,?,?)',
                         ('another', (self.now + timedelta(minutes=10)).isoformat()))
        result = self.monitor.scan()
        self.assertIn('another', result['scan_skipped'])
        self.monitor._reference.assert_not_called()
        self.provider.get_intraday_data.assert_not_called()
        self.notifications.send_openclaw_whatsapp.assert_not_called()

    def test_auto_allocation_can_be_disabled_without_disabling_cash_monitoring(self):
        self.config.DIVIDEND_PORTFOLIO_AUTO_ALLOCATE = False
        result = self.monitor.scan(deliver=False)
        self.assertEqual(result['status'], 'active')
        self.assertFalse(result['automatic_purchases'])
        self.assertEqual(result['positions'], [])
        self.provider.get_intraday_data.assert_not_called()
        self.assertEqual(len(self.outbox()), 1)

    def test_recent_snapshot_with_an_old_rate_cannot_authorize_a_new_purchase(self):
        self.reference['stocks']['O']['declared_at'] = '2026-01-01T15:00:00+00:00'
        result = self.monitor.scan(deliver=False)
        self.assertEqual(len(result['positions']), 9)
        self.assertNotIn('O', {row['symbol'] for row in result['positions']})

    def test_weekly_summary_exposes_reference_gaps_and_batches_fill_alerts(self):
        self.config.OPENCLAW_ENABLED = True
        self.monitor.scan()
        self.assertEqual(self.notifications.send_openclaw_whatsapp.call_count, 1)
        body = self.notifications.send_openclaw_whatsapp.call_args.args[0]
        self.assertGreater(body.count('DIVIDEND PAPER BUY:'), 1)
        self.assertLessEqual(len(body), 2400)
        weekly = next(body for key, body, _ in self.outbox() if key.startswith('week:'))
        self.assertIn('Verified reference as of: 2026-12-20', weekly)
        self.assertIn('Upcoming ex/pay dates still unverified: O', weekly)
        self.assertIn('Scan/data errors: 0', weekly)
        self.assertIn('Income allocations and holdings; separate from general trading picks.', weekly)

    def test_monthly_income_reports_month_cash_separately_from_inception_snapshot(self):
        self.monitor.scan(deliver=False)
        self.now = datetime(2026, 12, 31, 21, 10, tzinfo=timezone.utc)
        self.monitor.scan(deliver=False)
        body = next(body for key, body, _ in self.outbox() if key == 'month:2026-12')
        self.assertIn('Cash credited for 2026-12 declared pay dates: $0.00', body)
        self.assertIn('Since-inception portfolio snapshot follows:', body)

    def test_queued_dividend_summary_excludes_watchlist_decisions_at_delivery(self):
        self.config.OPENCLAW_ENABLED = True
        self.monitor._queue('week:2026-12-21', '\n'.join([
            'WEEKLY DIVIDEND PAPER UPDATE', 'Holdings: 1 | Equity $25,000.00',
            'WAIT: ADC | Valuation review is missing', 'REJECTED: MAIN | Coverage review failed',
            'WAIT: New dividend buys need passing financial reviews: ADC, MAIN',
            'ROTATION WAIT: Both linked dividend paper fills could not be verified.',
            'HOLD: PG | 10 shares recorded', 'BUY RECORDED: O | 10 shares @ $50.00 | trade #1',
        ]), self.now)
        self.monitor._queue('financial-exit-review:PG:1', 'SELL REVIEW: PG | DIVIDEND PAPER HOLDING', self.now)
        self.monitor._deliver(self.now)

        self.notifications.send_openclaw_whatsapp.assert_called_once()
        body = self.notifications.send_openclaw_whatsapp.call_args.args[0]
        self.assertNotIn('WAIT:', body)
        self.assertNotIn('REJECTED:', body)
        self.assertIn('Holdings: 1 | Equity $25,000.00', body)
        self.assertIn('HOLD: PG', body)
        self.assertIn('BUY RECORDED: O', body)
        self.assertIn('SELL REVIEW: PG', body)
        self.assertTrue(all(delivered is not None for _, _, delivered in self.outbox()))

    def test_late_dividend_cash_is_in_the_month_actually_credited(self):
        self.monitor.scan(deliver=False)
        self.portfolio.record_dividend(
            'O', 1, '2026-12-22', '2026-12-28', '2026-12-01T15:00:00Z',
            'https://www.sec.gov/Archives/edgar/data/dividend-declaration', now=self.now)
        self.now = datetime(2027, 1, 29, 21, 10, tzinfo=timezone.utc)
        self.calendar.is_last_trading_day_of_month.side_effect = lambda day: day == date(2027, 1, 29)
        self.monitor.scan(deliver=False)
        body = next(body for key, body, _ in self.outbox() if key == 'month:2027-01')
        self.assertIn('Actual ledger cash credited in 2027-01: $24.00', body)
        self.assertIn('Cash credited for 2027-01 declared pay dates: $0.00', body)

    def checked_candidate(self):
        """A complete sourced test review, never a production issuer assertion."""
        self.config.PAPER_PROPOSALS_ENABLED = False
        self.config.DIVIDEND_SAFETY_REQUIRED = self.config.DIVIDEND_REQUIRE_VERIFIED_EVENT = True
        self.reference['stocks'] = {'O': self.reference['stocks']['O']}
        item = self.reference['stocks']['O']
        item['ex_date_verified'] = True
        item['events'] = [dict(amount_per_share=1, ex_date='2026-12-22', pay_date='2026-12-28',
                              declared_at=item['declared_at'], source_url=item['source_url'],
                              kind='regular', currency='USD', payments_per_year=12)]
        source = item['source_url']
        self.review = {
            'period_start': '2026-01-01', 'period_end': '2026-09-30',
            'published_at': '2026-10-28T12:00:00Z', 'reviewed_at': '2026-12-20T12:00:00Z',
            'source_url': source,
            'coverage': {'method': 'affo', 'numerator': 130, 'regular_dividends': 100,
                         'unit': 'USD', 'period_start': '2026-01-01', 'period_end': '2026-09-30'},
            'debt': {'metric': self.monitor.safety.expected_debt_metric('O'), 'value': 3, 'as_of': '2026-09-30'},
            'valuation': {'acceptable': True, 'basis': 'Supplied current valuation review for the test fixture',
                          'observed_at': '2026-12-20T12:00:00Z', 'source_url': source},
            'dividend_history': {'cut_or_suspension': False, 'lookback_start': '2025-12-20',
                                 'lookback_end': '2026-12-20', 'reviewed_at': '2026-12-20T12:00:00Z',
                                 'source_url': source},
        }
        check = self.monitor.safety.record_review('O', self.review, now=self.now)
        self.assertTrue(check['eligible'], check)

    def test_one_research_scan_records_the_funded_buy_without_a_proposal_or_confirmation(self):
        self.checked_candidate()
        with patch('dividend_runner.PaperProposalStore') as proposals:
            result = self.monitor.scan(deliver=False)
        proposals.assert_not_called()
        by_symbol = {row['symbol']: row for row in result['paper_decisions']}
        self.assertEqual(set(by_symbol), set(REVIEWED_CANDIDATES))
        self.assertEqual(result['decisions'], result['paper_decisions'])
        decision = by_symbol['O']
        self.assertEqual(decision['action'], 'BUY_RECORDED')
        self.assertEqual(decision['quantity'], 24)
        self.assertGreater(decision['trade_id'], 0)
        self.assertAlmostEqual(result['cash'], 22598.8)
        self.assertEqual(result['positions'][0]['quantity'], decision['quantity'])
        with self.monitor._connection() as conn:
            trade = conn.execute('SELECT symbol,quantity,price FROM dividend_trades WHERE id=?',
                                 (decision['trade_id'],)).fetchone()
            self.assertEqual(trade, ('O', decision['quantity'], decision['price']))
            self.assertIsNone(conn.execute("SELECT name FROM sqlite_master WHERE name='paper_buy_proposals'").fetchone())
        summary = next(body for key, body, _ in self.outbox() if key.startswith('week:'))
        self.assertIn('BUY RECORDED: O | 24 shares @ $100.00', summary)
        self.assertIn('Cash $22,598.80', summary)
        self.assertIn('WAIT: ADC', summary)
        self.assertNotIn('Target allocation', summary)
        self.assertNotIn('Proposed allocation', summary)

    def test_restart_persists_hold_decisions_and_never_refills_the_initial_purchase(self):
        self.checked_candidate()
        self.monitor.scan(deliver=False)
        self.now += timedelta(minutes=5)
        again = self.monitor.scan(deliver=False)
        self.assertEqual(again['decision_counts']['BUY_RECORDED'], 0)
        self.assertEqual(again['decision_counts']['HOLD'], 1)
        restarted = DividendPortfolioMonitor(self.config, self.portfolio, clock=lambda: self.now)
        saved = restarted.status(self.now)
        self.assertEqual(saved['paper_decisions'], again['paper_decisions'])
        with self.monitor._connection() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM dividend_trades').fetchone()[0], 1)
        self.assertEqual(sum(key.startswith('trade:') for key, _, _ in self.outbox()), 1)

    def test_missing_and_failed_financial_research_waits_or_rejects_without_a_buy(self):
        self.checked_candidate()
        self.review['coverage']['numerator'] = 80
        self.monitor.safety.record_review('O', self.review, now=self.now)
        result = self.monitor.scan(deliver=False)
        decisions = {row['symbol']: row for row in result['paper_decisions']}
        self.assertEqual(decisions['O']['action'], 'REJECTED')
        self.assertEqual(decisions['O']['gate'], 'financial_review')
        self.assertIn('exceed', ' '.join(decisions['O']['reasons']))
        self.assertEqual(decisions['ADC']['action'], 'WAIT')
        self.assertEqual(result['cash'], 25000)
        self.provider.get_intraday_data.assert_not_called()

    def test_unknown_review_and_unverified_ex_date_each_explain_why_cash_waits(self):
        self.config.DIVIDEND_SAFETY_REQUIRED = True
        first = self.monitor.scan(deliver=False)
        one = first['paper_decisions'][0]
        self.assertEqual((one['action'], one['gate']), ('WAIT', 'financial_review'))
        self.assertIn('No sourced dividend-safety review', one['reasons'][0])
        self.checked_candidate()
        self.reference['stocks']['O']['ex_date_verified'] = False
        result = self.monitor.scan(deliver=False)
        decision = result['paper_decisions'][0]
        self.assertEqual((decision['action'], decision['gate']), ('WAIT', 'ex_date'))
        self.assertIn('not verified', decision['reasons'][0])
        self.assertFalse(result['positions'])

    def test_event_stale_quote_and_cash_gates_emit_no_unfilled_buy_decision(self):
        self.checked_candidate()
        self.config.EVENT_RISK_ENABLED = True
        self.monitor.event_risk = Mock()
        self.monitor.event_risk.entry_check.return_value = {'eligible': False, 'reasons': ['Known earnings event is too close']}
        result = self.monitor.scan(deliver=False)
        self.assertEqual(result['paper_decisions'][0]['gate'], 'event')
        self.assertEqual(result['paper_decisions'][0]['action'], 'WAIT')
        self.config.EVENT_RISK_ENABLED = False
        self.provider.get_intraday_data.side_effect = lambda *args, **kwargs: self.minutes(at=self.now-timedelta(minutes=6))
        result = self.monitor.scan(deliver=False)
        self.assertEqual(result['paper_decisions'][0]['gate'], 'quote')
        self.assertIn('stale', result['paper_decisions'][0]['reasons'][0])
        self.provider.get_intraday_data.side_effect = lambda *args, **kwargs: self.minutes(price=3000)
        result = self.monitor.scan(deliver=False)
        self.assertEqual(result['paper_decisions'][0]['gate'], 'cash')
        self.assertIn('one whole share', result['paper_decisions'][0]['reasons'][0])
        self.assertEqual(result['decision_counts']['BUY_RECORDED'], 0)
        self.assertFalse(result['positions'])

    def test_delivery_exception_cannot_undo_a_researched_and_recorded_paper_purchase(self):
        self.checked_candidate()
        self.config.OPENCLAW_ENABLED = True
        self.notifications.send_openclaw_whatsapp.side_effect = RuntimeError('test delivery outage')
        result = self.monitor.scan()
        self.assertEqual(result['delivery_error'], 'RuntimeError')
        self.assertEqual(result['paper_decisions'][0]['action'], 'BUY_RECORDED')
        self.assertEqual(result['positions'][0]['quantity'], 24)
        self.assertTrue(any(key.startswith('trade:') and sent is None for key, _, sent in self.outbox()))
        self.notifications.send_openclaw_whatsapp.side_effect = None
        self.notifications.send_openclaw_whatsapp.return_value = True
        retry = self.monitor.scan()
        self.assertEqual(retry['paper_decisions'][0]['action'], 'HOLD')
        with self.monitor._connection() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM dividend_trades').fetchone()[0], 1)

    def test_missing_session_and_reference_are_explicit_wait_decisions(self):
        self.calendar.get_session.side_effect = RuntimeError('test calendar unavailable')
        result = self.monitor.scan(deliver=False)
        self.assertEqual(result['decision_counts']['WAIT'], len(REVIEWED_CANDIDATES))
        self.assertTrue(all(row['gate'] == ('session' if row['symbol'] in CANDIDATES else 'reference')
                            for row in result['paper_decisions']))
        self.assertTrue(any('session' in error for error in result['scan_errors']))
        self.calendar.get_session.side_effect = self.session
        self.monitor._reference.side_effect = RuntimeError('test reference unavailable')
        result = self.monitor.scan(deliver=False)
        self.assertTrue(all(row['gate'] == 'reference' for row in result['paper_decisions']))
        self.assertIn('reference unavailable', result['paper_decisions'][0]['reasons'][0])
        self.assertEqual(result['cash'], 25000)


if __name__ == '__main__':
    unittest.main()
