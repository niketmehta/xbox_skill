from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from confirmed_holdings import ConfirmedHoldingsMonitor


NOW = datetime(2026, 12, 28, 16, 0, tzinfo=timezone.utc)


class ConfirmedHoldingsTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.now = NOW
        self.config = SimpleNamespace(OPENCLAW_ENABLED=True, SWING_CAMPAIGN_ENABLED=False,
                                      DIVIDEND_PORTFOLIO_ENABLED=False)
        self.provider = Mock()
        self.provider.get_intraday_data.return_value = self.minutes(100)
        self.calendar = Mock()
        self.calendar.get_session.side_effect = lambda day: {
            'date': day.isoformat(), 'is_trading_day': day.weekday()<5,
            'open': '09:30:00', 'close': '16:00:00', 'source': 'test_exchange_calendar'}
        self.notifications = Mock()
        self.notifications.send_openclaw_whatsapp.return_value = True
        self.monitor = ConfirmedHoldingsMonitor(self.config, self.provider, self.calendar,
                                                self.notifications, clock=lambda: self.now,
                                                db_path=Path(self.folder.name)/'confirmed.db')

    def minutes(self, price, stamp=None):
        return pd.DataFrame({'Close':[price]}, index=pd.DatetimeIndex([stamp or self.now-timedelta(minutes=1)]))

    def buy(self, book='trading', symbol='AAA', quantity=10, entry_price=100, **changes):
        options=dict(book=book, proposal_id='proposal-'+book+'-'+symbol, symbol=symbol,
                     quantity=quantity, entry_price=entry_price, entry_at=self.now-timedelta(minutes=5),
                     stop_price=None, target_price=None, fee=0)
        options.update(changes)
        return self.monitor.record_buy(**options)

    def test_no_confirmed_fills_means_no_inferred_holdings_or_market_requests(self):
        state=self.monitor.scan()
        self.assertEqual(state['positions'],[])
        self.assertEqual(state['books']['trading']['cash'],25000)
        self.provider.get_intraday_data.assert_not_called()
        self.calendar.get_session.assert_not_called()
        self.notifications.send_openclaw_whatsapp.assert_not_called()

    def test_fractional_actual_buys_and_independent_books_never_send_or_fetch(self):
        self.buy(quantity=1.25,fee=1)
        state=self.buy(book='dividend',quantity=2)
        self.assertEqual(len(state['positions']),2)
        self.assertEqual(state['books']['trading']['cash'],24874)
        self.assertEqual(state['books']['dividend']['cash'],24800)
        self.assertEqual(state['positions'][0]['source'],'user_confirmed_actual_fill')
        self.provider.get_intraday_data.assert_not_called()
        self.notifications.send_openclaw_whatsapp.assert_not_called()

    def test_buy_identity_is_idempotent_and_conflicts_fail(self):
        self.buy()
        self.buy()
        self.assertEqual(len(self.monitor.status()['positions']),1)
        with self.assertRaisesRegex(ValueError,'conflicts'):
            self.buy(quantity=11)
        with self.assertRaisesRegex(ValueError,'active holding'):
            self.buy(proposal_id='different-proposal')

    def test_overbudget_actual_fill_is_preserved_and_cash_requires_reconciliation(self):
        state=self.buy(quantity=300)
        self.assertEqual(state['positions'][0]['quantity'],300)
        book=state['books']['trading']
        self.assertTrue(book['cash_reconciliation_required'])
        self.assertIsNone(book['cash'])
        self.assertIsNone(book['equity'])
        self.assertIsNone(book['total_pnl'])
        self.assertEqual(book['unreconciled_cash_balance'],-5000)

    def test_record_truth_when_entry_crossed_original_stop_or_target(self):
        state=self.buy(entry_price=90,stop_price=95,target_price=89)
        position=state['positions'][0]
        self.assertAlmostEqual(position['stop_price'],82.8)
        self.assertIsNone(position['target_price'])
        self.assertIn('Proposal stop',position['policy_note'])
        self.assertIn('target review',position['policy_note'])

    def test_partial_and_full_actual_sells_only_update_confirmed_fills(self):
        self.buy(quantity=10,fee=2)
        state=self.monitor.record_sell('trading','AAA',4,110,self.now,fee=1,event_id='sell-part-1')
        self.assertEqual(state['positions'][0]['quantity'],6)
        self.assertAlmostEqual(state['books']['trading']['realized_pnl'],38.2)
        repeated=self.monitor.record_sell('trading','AAA',4,110,self.now,fee=1,event_id='sell-part-1')
        self.assertEqual(repeated['positions'][0]['quantity'],6)
        state=self.monitor.record_sell('trading','AAA',6,110,self.now,fee=1,event_id='sell-part-2')
        self.assertEqual(state['positions'],[])
        self.assertAlmostEqual(state['books']['trading']['cash'],25096)
        self.assertAlmostEqual(state['books']['trading']['realized_pnl'],96)
        with self.assertRaisesRegex(ValueError,'conflicts'):
            self.monitor.record_sell('trading','AAA',6,111,self.now,event_id='sell-part-2')

    def test_stop_signal_never_closes_position_or_credits_cash(self):
        before=self.buy(stop_price=95)
        self.provider.get_intraday_data.return_value=self.minutes(94)
        state=self.monitor.scan()
        self.assertEqual(state['positions'][0]['quantity'],10)
        self.assertEqual(state['books']['trading']['cash'],before['books']['trading']['cash'])
        self.assertIn('SELL_STOP',[row['kind'] for row in state['alerts']])
        body=self.notifications.send_openclaw_whatsapp.call_args.args[0]
        self.assertIn('CONFIRMED ACTUAL HOLDINGS | GENERAL TRADING',body)
        self.assertIn('SELL SIGNAL: AAA',body)
        self.assertIn('no brokerage order',body)
        self.monitor.scan()
        self.assertEqual(self.notifications.send_openclaw_whatsapp.call_count,1)

    def test_trading_target_and_dividend_trailing_stop_are_independent_of_paper_flags(self):
        self.buy(target_price=110)
        self.buy(book='dividend',symbol='JNJ')
        self.provider.get_intraday_data.return_value=self.minutes(115)
        state=self.monitor.scan(deliver=False)
        self.assertIn('SELL_TARGET',[row['kind'] for row in state['alerts']])
        self.assertAlmostEqual(next(row for row in state['positions'] if row['book']=='dividend')['stop_price'],105.8)
        self.provider.get_intraday_data.return_value=self.minutes(105)
        state=self.monitor.scan(deliver=False)
        self.assertTrue(any(row['kind']=='SELL_STOP' and row['book']=='dividend' for row in state['alerts']))
        self.assertEqual(len(state['positions']),2)

    def test_five_percent_book_drawdown_alerts_even_before_eight_percent_stock_stop(self):
        self.buy(book='dividend',symbol='JNJ',quantity=200)
        self.provider.get_intraday_data.return_value=self.minutes(93)
        state=self.monitor.scan(deliver=False)
        kinds=[row['kind'] for row in state['alerts']]
        self.assertIn('SELL_DRAWDOWN',kinds)
        self.assertNotIn('SELL_STOP',kinds)
        self.assertEqual(state['positions'][0]['quantity'],200)

    def test_bad_or_stale_prices_create_data_review_without_fake_marks_or_sells(self):
        self.buy(stop_price=95)
        cases=[pd.DataFrame(),self.minutes(1,self.now-timedelta(minutes=10)),
               self.minutes(1,self.now+timedelta(minutes=1)),self.minutes(float('nan')),
               self.minutes(True),self.minutes(0),self.minutes(1,self.now-timedelta(days=1))]
        for frame in cases:
            with self.subTest(frame=frame):
                self.provider.get_intraday_data.return_value=frame
                state=self.monitor.scan(deliver=False)
                self.assertEqual(state['positions'][0]['last_price'],100)
                self.assertNotIn('SELL_STOP',[row['kind'] for row in state['alerts']])
                self.assertIn('DATA_REVIEW',[row['kind'] for row in state['alerts']])

    def test_closed_session_skips_quotes_and_pending_alert_still_delivers(self):
        self.buy(book='dividend',symbol='JNJ')
        self.monitor.queue_critical('dividend','JNJ','Verified payout cut','issuer-review:1')
        self.now=self.now.replace(hour=23)
        state=self.monitor.scan()
        self.assertEqual(state['last_scan']['status'],'outside_regular_session')
        self.provider.get_intraday_data.assert_not_called()
        self.notifications.send_openclaw_whatsapp.assert_called_once()
        with self.assertRaises(ValueError):
            self.monitor.queue_critical('dividend','JNJ','Missing data','')

    def test_unconfirmed_calendar_does_not_monitor_a_guessed_session(self):
        self.buy()
        self.calendar.get_session.return_value={'date':'2026-12-28','is_trading_day':True,'source':'fallback_calendar'}
        self.calendar.get_session.side_effect=None
        state=self.monitor.scan(deliver=False)
        self.assertEqual(state['last_scan']['status'],'data_unavailable')
        self.provider.get_intraday_data.assert_not_called()
        self.assertEqual(state['alerts'][0]['kind'],'DATA_REVIEW')

    def test_even_a_fresh_minute_cannot_trigger_a_sell_before_the_actual_entry(self):
        self.buy(entry_at=self.now,stop_price=95)
        self.provider.get_intraday_data.return_value=self.minutes(94,self.now-timedelta(minutes=2))
        state=self.monitor.scan(deliver=False)
        self.assertEqual(state['positions'][0]['last_price'],100)
        self.assertEqual(state['alerts'][0]['kind'],'DATA_REVIEW')
        self.assertIn('predates',state['alerts'][0]['reason'])

    def test_pending_sell_is_cancelled_after_confirmed_partial_sale(self):
        self.buy(stop_price=95)
        self.provider.get_intraday_data.return_value=self.minutes(94)
        self.monitor.scan(deliver=False)
        self.monitor.record_sell('trading','AAA',5,94,self.now,event_id='partial')
        self.now=self.now.replace(hour=23)
        state=self.monitor.scan()
        self.notifications.send_openclaw_whatsapp.assert_not_called()
        self.assertIsNotNone(state['alerts'][0]['cancelled_at'])

    def test_invalid_or_future_actual_fill_rejected_without_partial_cash_change(self):
        for changes in ({'entry_at':self.now+timedelta(seconds=1)}, {'quantity':float('nan')},
                        {'quantity':True}, {'fee':-1}, {'entry_at':'2026-12-28T10:00:00'}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                self.buy(**changes)
        self.assertEqual(self.monitor.status()['books']['trading']['cash'],25000)
        self.assertEqual(self.monitor.status()['positions'],[])

    def test_delivery_failure_keeps_durable_alert_for_retry(self):
        self.buy(stop_price=95)
        self.provider.get_intraday_data.return_value=self.minutes(94)
        self.notifications.send_openclaw_whatsapp.return_value=False
        state=self.monitor.scan()
        self.assertIsNone(state['alerts'][0]['delivered_at'])
        self.notifications.send_openclaw_whatsapp.return_value=True
        state=self.monitor.scan()
        self.assertIsNotNone(state['alerts'][0]['delivered_at'])
        self.assertEqual(len(state['alerts']),1)

    def test_pending_sell_alerts_are_delivered_in_one_bounded_batch(self):
        for symbol in ('AAA','BBB','CCC'):
            self.buy(symbol=symbol,stop_price=95)
        self.provider.get_intraday_data.return_value=self.minutes(94)
        state=self.monitor.scan()
        self.notifications.send_openclaw_whatsapp.assert_called_once()
        body=self.notifications.send_openclaw_whatsapp.call_args.args[0]
        self.assertLessEqual(len(body),2400)
        for symbol in ('AAA','BBB','CCC'):
            self.assertIn('SELL SIGNAL: '+symbol,body)
        self.assertEqual(len(state['alerts']),3)
        self.assertTrue(all(row['delivered_at'] for row in state['alerts']))

    def test_batch_failure_leaves_every_selected_alert_pending(self):
        for symbol in ('AAA','BBB','CCC'):
            self.buy(symbol=symbol,stop_price=95)
        self.provider.get_intraday_data.return_value=self.minutes(94)
        self.notifications.send_openclaw_whatsapp.return_value=False
        state=self.monitor.scan()
        self.notifications.send_openclaw_whatsapp.assert_called_once()
        self.assertEqual(len(state['alerts']),3)
        self.assertTrue(all(row['delivered_at'] is None for row in state['alerts']))

    def test_delivery_batch_limits_keep_remainder_for_later_delivery(self):
        for symbol in ('AAA','BBB','CCC','DDD','EEE','FFF','GGG'):
            self.buy(symbol=symbol,stop_price=95)
        self.provider.get_intraday_data.return_value=self.minutes(94)
        state=self.monitor.scan(deliver=False)
        self.assertEqual(len(state['alerts']),7)
        self.monitor._deliver()
        state=self.monitor.status()
        count=sum(row['delivered_at'] is not None for row in state['alerts'])
        self.assertGreater(count,0)
        self.assertLessEqual(count,5)
        self.assertLess(count,7)
        self.notifications.send_openclaw_whatsapp.assert_called_once()
        self.assertLessEqual(len(self.notifications.send_openclaw_whatsapp.call_args.args[0]),2400)

    def test_network_deadline_returns_without_waiting_for_a_stuck_provider(self):
        release=threading.Event()
        try:
            with self.assertRaisesRegex(ValueError,'timed out'):
                self.monitor._bounded(lambda:release.wait(2),time.monotonic()+.01)
        finally:
            release.set()

    def test_a_slow_first_symbol_does_not_starve_deferred_holdings_next_scan(self):
        self.buy(symbol='AAA')
        self.buy(symbol='BBB')
        ticks = [100.0]
        checked = []
        def quote(symbol, bounds, deadline):
            checked.append(symbol)
            if symbol == 'AAA':
                ticks[0] = deadline + 1
                raise ValueError('Market-data request timed out; prices unverified')
            return 101.0, self.now
        with patch('confirmed_holdings.time.monotonic', side_effect=lambda: ticks[0]), \
                patch.object(self.monitor, '_quote', side_effect=quote):
            first = self.monitor.scan(deliver=False)
            self.assertEqual(checked, ['AAA'])
            self.assertEqual(first['last_scan']['deferred_symbols'], ['trading:BBB'])
            self.assertEqual(first['last_scan']['next_position_cursor'], 1)
            # Persisted cursor also survives constructing another monitor.
            ticks[0] = 200.0
            reopened = ConfirmedHoldingsMonitor(
                self.config, self.provider, self.calendar, self.notifications,
                clock=lambda: self.now, db_path=self.monitor.db_path)
            with patch.object(reopened, '_quote', side_effect=quote):
                second = reopened.scan(deliver=False)
        self.assertEqual(checked[:2], ['AAA', 'BBB'])
        self.assertIn('trading:BBB', second['last_scan']['observed_symbols'])
        self.assertEqual(next(row for row in second['positions'] if row['symbol'] == 'BBB')['last_price'], 101)

    def test_a_still_running_read_cannot_spawn_duplicate_provider_threads(self):
        release = threading.Event()
        calls = []
        def stuck():
            calls.append('called')
            return release.wait(2)
        try:
            with self.assertRaisesRegex(ValueError, 'timed out'):
                self.monitor._bounded(stuck, time.monotonic()+.01, 'quote:AAA')
            for _ in range(6):
                with self.assertRaisesRegex(ValueError, 'still running'):
                    self.monitor._bounded(stuck, time.monotonic()+.01, 'quote:AAA')
            self.assertEqual(calls, ['called'])
            self.assertEqual(len(self.monitor._inflight_reads), 1)
        finally:
            release.set()


if __name__=='__main__':
    unittest.main()
