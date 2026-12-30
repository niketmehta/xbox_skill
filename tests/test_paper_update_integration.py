"""Owner update delivery must not rerun decisions or mutate funded portfolios."""

from contextlib import closing
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from config import Config
from dividend_financial_reference import seed_partial_financial_reviews
from dividend_notifications import format_dividend_plan_message
from dividend_portfolio import DividendPortfolio
from dividend_runner import DividendPortfolioMonitor
from swing_campaign import SwingCampaign
from paper_updates import PaperUpdateOutbox, deliver_pending_updates, queue_research


NOW = datetime(2026, 12, 29, 16, 0, tzinfo=timezone.utc)


class PaperUpdateLedgerIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.now = NOW
        self.config = SimpleNamespace(**{key: getattr(Config, key)
                                        for key in dir(Config) if key.isupper()})
        self.config.SWING_CAMPAIGN_DB_PATH = str(self.root / 'trading.db')
        self.config.DIVIDEND_PORTFOLIO_DB_PATH = str(self.root / 'dividend.db')
        self.config.CONFIRMED_HOLDINGS_DB_PATH = str(self.root / 'actual-disabled.db')
        self.config.SWING_CAMPAIGN_ENABLED = True
        self.config.DIVIDEND_PORTFOLIO_ENABLED = True
        self.config.SWING_CAMPAIGN_START_DATE = '2026-12-28'
        self.config.DIVIDEND_PORTFOLIO_START_DATE = '2026-12-28'
        self.config.SWING_CAMPAIGN_CAPITAL = self.config.DIVIDEND_PORTFOLIO_CAPITAL = 25000
        self.config.PAPER_PROPOSALS_ENABLED = False
        self.config.BROKER_EXECUTION_ENABLED = False
        self.config.AUTO_TRADE_ENABLED = False
        self.config.CONFIRMED_HOLDINGS_ENABLED = False
        self.config.OPENCLAW_ENABLED = True
        self.config.OPENCLAW_RETRY_AMBIGUOUS_SENDS = False
        self.config.PAPER_RESEARCH_UPDATES_ENABLED = True
        self.config.TOP_RECOMMENDATIONS_MIN_CONFIDENCE = 30
        self.campaign = SwingCampaign(self.config.SWING_CAMPAIGN_DB_PATH,
                                      self.config, clock=lambda: self.now)
        self.dividend = DividendPortfolio(self.config.DIVIDEND_PORTFOLIO_DB_PATH,
                                          self.config, clock=lambda: self.now)
        self.research_path = self.root / 'saved-research.db'
        with closing(sqlite3.connect(self.research_path)) as conn, conn:
            conn.execute('CREATE TABLE recommendation_runs '
                         '(run_id TEXT PRIMARY KEY,generated_at TEXT,payload_json TEXT)')
        self.research, self.execution = self.batch('blocked-run-a')
        self.save_research(self.research)

    def batch(self, run_id):
        research = {'run_id': run_id, 'generated_at': self.now.isoformat(),
                    'horizon': 'WEEK', 'candidate_count': 99, 'actionable_count': 2,
                    'confidence_policy': {'minimum': 30, 'calibrated_probability': False},
                    'recommendations': [
                        {'symbol': 'IBM', 'action': 'BUY', 'actionable': True,
                         'confidence': 35.56, 'horizon': 'WEEK'},
                        {'symbol': 'SBUX', 'action': 'BUY', 'actionable': True,
                         'confidence': 31.25, 'horizon': 'WEEK'}], 'candidate_snapshot': []}
        execution = {**self.campaign.status(now=self.now),
                     'research_run_id': run_id, 'new_entries': [], 'new_exits': [],
                     'paper_decisions': [
                         {'symbol': 'IBM', 'action': 'WAIT',
                          'reason': 'Relative strength does not exceed the benchmark'},
                         {'symbol': 'SBUX', 'action': 'WAIT',
                          'reason': 'No fresh breakout or pullback entry trigger'}],
                     'scan_diagnostics': {'scanned_at': self.now.isoformat(),
                         'session_date': '2026-12-29', 'allow_entries': True,
                         'candidate_count': 2, 'entry_candidates': 0,
                         'status': 'no_entry', 'reason': 'No candidates passed all entry checks',
                         'entry_rejections': {'IBM': 'Relative strength does not exceed the benchmark',
                                              'SBUX': 'No fresh breakout or pullback entry trigger'},
                         'research_filter': {'selected_run_id': run_id}}}
        return research, execution

    def save_research(self, payload):
        with closing(sqlite3.connect(self.research_path)) as conn, conn:
            conn.execute('INSERT OR REPLACE INTO recommendation_runs VALUES(?,?,?)',
                         (payload['run_id'], payload['generated_at'], json.dumps(payload)))

    def financial_state(self):
        result = {}
        for label, path, tables in (
                ('trading', self.config.SWING_CAMPAIGN_DB_PATH,
                 ('campaign_meta', 'campaign_trades', 'campaign_sell_signals')),
                ('dividend', self.config.DIVIDEND_PORTFOLIO_DB_PATH,
                 ('dividend_meta', 'dividend_positions', 'dividend_trades',
                  'dividend_payments', 'dividend_declarations', 'dividend_regular_rates')),
                ('research', self.research_path, ('recommendation_runs',))):
            with closing(sqlite3.connect(path)) as conn:
                result[label] = {table: conn.execute('SELECT * FROM ' + table + ' ORDER BY 1').fetchall()
                                 for table in tables}
        return result

    def outbox(self):
        with closing(sqlite3.connect(self.config.SWING_CAMPAIGN_DB_PATH)) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(row) for row in conn.execute('SELECT * FROM paper_research_outbox ORDER BY created_at,run_id')]

    def book_buy(self):
        candidate = {'symbol': 'IBM', 'generated_at': self.now.isoformat(), 'entry_price': 100,
                     'stop_loss': 95, 'target_price': 112.5, 'sector': 'Technology',
                     'research_run_id': self.research['run_id'], 'research_generated_at': self.now.isoformat(),
                     'confidence': 35.56, 'confidence_floor': 30}
        state = self.campaign.process_scan([candidate],
                    {'IBM': {'price': 100, 'observed_at': self.now.isoformat()}}, now=self.now)
        self.assertEqual(len(state['new_entries']), 1, state.get('rejections'))
        return state, state['new_entries'][0]

    def queue_booked_receipt(self):
        state, fill = self.book_buy()
        self.execution = {**state, 'research_run_id': self.research['run_id'], 'paper_decisions': [
            {**fill, 'action': 'BUY_RECORDED'}, self.execution['paper_decisions'][1]]}
        outcome = queue_research(self.research, self.execution, config=self.config, now=self.now)
        self.assertTrue(outcome['queued'], outcome)

    def test_blocked_research_records_completion_without_queuing_a_message(self):
        before = self.financial_state()
        with patch('data_provider.MarketDataProvider') as provider, \
                patch('trading_agent.TradingAgent') as agent, \
                patch('broker_integration.AlpacaBroker') as broker:
            outcome = queue_research(self.research, self.execution, config=self.config, now=self.now)
        notifications = Mock()
        self.assertEqual(deliver_pending_updates(config=self.config, notifications=notifications, now=self.now), [])
        notifications.send_openclaw_whatsapp.assert_not_called()
        self.assertFalse(outcome['queued'])
        self.assertEqual(outcome['status'], 'SUPPRESSED')
        rows = self.outbox()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['kind'], 'TRADE_RECEIPT')
        self.assertEqual(rows[0]['status'], 'SUPPRESSED')
        self.assertEqual(rows[0]['body'], '')
        self.assertIsNone(rows[0]['delivered_at'])
        self.assertEqual(self.financial_state(), before)
        provider.assert_not_called()
        agent.assert_not_called()
        broker.assert_not_called()
        self.assertFalse(Path(self.config.CONFIRMED_HOLDINGS_DB_PATH).exists())

    def test_legacy_pending_and_uncertain_wait_receipts_are_never_delivered(self):
        now = self.now.isoformat()
        expires = (self.now + timedelta(minutes=45)).isoformat()
        legacy_body = 'GENERAL TRADING | AUTOMATIC PAPER DECISIONS\nWAIT: IBM | Entry checks did not pass'
        with PaperUpdateOutbox(self.config).connection() as conn:
            conn.executemany('''INSERT INTO paper_research_outbox
                (run_id,kind,session_date,hour_slot,research_at,body,created_at,expires_at,status,next_attempt_at)
                VALUES(?,'RESEARCH','2026-12-29','2026-12-29T11',?,?,?,?,?,?)''',
                [(run_id, now, legacy_body, now, expires, status, now)
                 for run_id, status in [('legacy-pending', 'PENDING'), ('legacy-uncertain', 'UNCERTAIN')]])
        before = self.financial_state()
        self.config.OPENCLAW_RETRY_AMBIGUOUS_SENDS = True
        notifications = Mock()
        deliver_pending_updates(config=self.config, notifications=notifications, now=self.now, limit=5)
        notifications.send_openclaw_whatsapp.assert_not_called()
        for row in self.outbox():
            self.assertEqual(row['status'], 'SUPPRESSED')
            self.assertIsNone(row['delivered_at'])
            self.assertEqual(row['attempt_count'], 0)
        self.assertEqual(self.financial_state(), before)

    def test_verified_hold_does_not_trigger_a_trade_receipt(self):
        self.book_buy()
        research, execution = self.batch('hold-only')
        execution['paper_decisions'] = [{'symbol': 'IBM', 'action': 'HOLD'}]
        self.assertEqual(len(self.campaign.status(now=self.now)['positions']), 1)
        before = self.financial_state()
        notifications = Mock()

        outcome = queue_research(research, execution, config=self.config, now=self.now)
        deliver_pending_updates(config=self.config, notifications=notifications, now=self.now)

        self.assertFalse(outcome['queued'])
        self.assertEqual(self.outbox()[0]['status'], 'SUPPRESSED')
        self.assertIsNone(self.outbox()[0]['delivered_at'])
        notifications.send_openclaw_whatsapp.assert_not_called()
        self.assertEqual(self.financial_state(), before)

    def test_queued_body_and_research_identity_are_immutable_on_restart_retry(self):
        self.queue_booked_receipt()
        original = self.outbox()[0]
        self.assertEqual(original['kind'], 'TRADE_RECEIPT')
        self.assertIn('BUY RECORDED: IBM', original['body'])
        self.assertNotIn('WAIT:', original['body'])
        self.assertNotIn('SBUX', original['body'])
        altered = deepcopy(self.research)
        altered['recommendations'][0]['symbol'] = 'NVDA'
        queue_research(altered, self.execution, config=self.config, now=self.now)
        self.assertEqual(self.outbox()[0]['body'], original['body'])
        notifications = Mock()
        notifications.send_openclaw_whatsapp.return_value = False
        notifications.get_last_error.return_value = 'OpenClaw connection refused before dispatch'
        before = self.financial_state()
        deliver_pending_updates(config=self.config, notifications=notifications, now=self.now)
        self.assertIsNone(self.outbox()[0]['delivered_at'])
        self.now += timedelta(minutes=3)
        notifications.send_openclaw_whatsapp.return_value = True
        deliver_pending_updates(config=self.config, notifications=notifications, now=self.now)
        self.assertEqual(notifications.send_openclaw_whatsapp.call_count, 2)
        for call in notifications.send_openclaw_whatsapp.call_args_list:
            self.assertEqual(call.args, (original['body'],))
            self.assertEqual(call.kwargs, {})
        self.assertEqual(self.outbox()[0]['status'], 'DELIVERED')
        self.assertEqual(self.outbox()[0]['run_id'], self.research['run_id'])
        self.assertEqual(self.financial_state(), before)

    def test_durable_delivered_record_cannot_be_sent_twice(self):
        self.queue_booked_receipt()
        notifications = Mock()
        notifications.send_openclaw_whatsapp.return_value = True
        before = self.financial_state()
        deliver_pending_updates(config=self.config, notifications=notifications, now=self.now)
        self.now += timedelta(minutes=3)
        queue_research(self.research, self.execution, config=self.config, now=self.now)
        deliver_pending_updates(config=self.config, notifications=notifications, now=self.now)
        notifications.send_openclaw_whatsapp.assert_called_once()
        self.assertEqual(len(self.outbox()), 1)
        self.assertIsNotNone(self.outbox()[0]['delivered_at'])
        self.assertEqual(self.financial_state(), before)

    def test_ambiguous_timeout_is_not_retried_after_a_worker_restart(self):
        self.queue_booked_receipt()
        notifications = Mock()
        notifications.send_openclaw_whatsapp.return_value = False
        notifications.get_last_error.return_value = 'gateway timeout after 10000ms; delivery status unknown'
        before = self.financial_state()
        deliver_pending_updates(config=self.config, notifications=notifications, now=self.now)
        self.assertEqual(self.outbox()[0]['status'], 'UNCERTAIN')
        self.assertIsNone(self.outbox()[0]['delivered_at'])
        self.now += timedelta(minutes=3)
        restarted_transport = Mock()
        restarted_transport.send_openclaw_whatsapp.return_value = True
        deliver_pending_updates(config=self.config, notifications=restarted_transport, now=self.now)
        restarted_transport.send_openclaw_whatsapp.assert_not_called()
        self.assertEqual(self.outbox()[0]['status'], 'UNCERTAIN')
        self.assertEqual(self.financial_state(), before)

    def test_missing_dividend_evidence_is_waiting_for_reviews_not_failed_stock_picks(self):
        seed_partial_financial_reviews(self.dividend.db_path, self.config, now=self.now)
        provider, calendar = Mock(), Mock()
        monitor = DividendPortfolioMonitor(config=self.config, portfolio=self.dividend,
                                          provider=provider, calendar=calendar, clock=lambda: self.now)
        with monitor._connection() as conn:
            for symbol in ('O', 'ADC', 'MAIN', 'ARCC', 'VZ', 'XOM', 'DUK', 'JNJ', 'PG', 'KO', 'PEP', 'ABBV'):
                check = monitor.safety.evaluate(symbol, now=self.now)
                decision = {'symbol': symbol, 'action': 'WAIT', 'gate': 'financial_review',
                            'reasons': check['reasons'], 'decided_at': self.now.isoformat()}
                conn.execute('INSERT INTO dividend_scan_decisions VALUES(?,?,?,?,?)',
                             (symbol, 'WAIT', json.dumps(decision), self.now.isoformat(), 'incomplete-reviews'))
        before = self.financial_state()
        status = monitor.status(now=self.now)
        body = format_dividend_plan_message(status, start_date=self.config.DIVIDEND_PORTFOLIO_START_DATE)
        self.assertEqual(status['decision_counts']['WAIT'], 12)
        self.assertEqual(status['decision_counts']['BUY_RECORDED'], 0)
        self.assertIn('WAIT: O', body)
        self.assertIn('Valuation review missing', body)
        self.assertIn('No sourced dividend-safety review is available', body)
        self.assertNotIn('BUY RECORDED:', body)
        self.assertNotIn('failed stock', body.lower())
        self.assertNotIn('GENERAL TRADING', body)
        self.assertEqual(self.financial_state(), before)
        provider.assert_not_called()
        calendar.get_session.assert_not_called()

    def test_expired_activity_is_retired_without_delivering_a_stale_instruction(self):
        self.queue_booked_receipt()
        before = self.financial_state()
        notifications = Mock()
        notifications.send_openclaw_whatsapp.return_value = True
        self.now += timedelta(hours=4)
        deliver_pending_updates(config=self.config, notifications=notifications, now=self.now)
        notifications.send_openclaw_whatsapp.assert_not_called()
        self.assertEqual(self.outbox()[0]['status'], 'EXPIRED')
        self.assertIsNone(self.outbox()[0]['delivered_at'])
        self.assertEqual(self.financial_state(), before)

    def test_missing_funded_ledger_cannot_be_replaced_by_an_empty_database(self):
        missing = self.root / 'missing-book.db'
        config = SimpleNamespace(**vars(self.config))
        config.SWING_CAMPAIGN_DB_PATH = str(missing)
        before = self.financial_state()
        with patch('data_provider.MarketDataProvider') as provider, \
                patch('swing_campaign.SwingCampaign') as funded:
            try:
                queue_research(self.research, self.execution, config=config, now=self.now)
            except (ValueError, OSError):
                pass  # Either an explicit rejection or an unqueued result fails closed.
        self.assertFalse(missing.exists())
        self.assertEqual(self.financial_state(), before)
        provider.assert_not_called()
        funded.assert_not_called()

    def test_active_delivery_lease_survives_receipt_expiry_until_acknowledgement(self):
        self.queue_booked_receipt()
        self.now += timedelta(minutes=89)
        before = self.financial_state()
        notifications = Mock()

        def acknowledgement_after_expiry(body):
            store = PaperUpdateOutbox(self.config)
            with store.connection() as conn:
                store._expire(conn, self.now + timedelta(minutes=2))
            self.assertEqual(self.outbox()[0]['status'], 'SENDING')
            self.assertIsNotNone(self.outbox()[0]['lease_owner'])
            return True

        notifications.send_openclaw_whatsapp.side_effect = acknowledgement_after_expiry
        outcomes = deliver_pending_updates(config=self.config, notifications=notifications, now=self.now)
        self.assertEqual(outcomes[0]['status'], 'DELIVERED')
        self.assertEqual(self.outbox()[0]['status'], 'DELIVERED')
        self.assertIsNotNone(self.outbox()[0]['delivered_at'])
        self.assertEqual(self.financial_state(), before)

    def test_claimed_buy_without_an_actual_saved_trade_is_suppressed(self):
        fake = {'id': 999, 'trade_id': 999, 'symbol': 'IBM', 'action': 'BUY_RECORDED',
                'quantity': 2, 'entry_price': 100, 'stop_loss': 95, 'target_price': 112.5}
        self.execution.update(paper_decisions=[fake], new_entries=[fake])
        before = self.financial_state()
        outcome = queue_research(self.research, self.execution, config=self.config, now=self.now)
        self.assertFalse(outcome['queued'])
        self.assertEqual(self.outbox()[0]['status'], 'SUPPRESSED')
        self.assertEqual(self.outbox()[0]['body'], '')
        self.assertEqual(self.financial_state(), before)

    def test_real_buy_receipt_uses_saved_stop_and_target_even_if_caller_plan_differs(self):
        state, fill = self.book_buy()
        forged_plan = {**fill, 'action': 'BUY_RECORDED', 'stop_loss': 1, 'target_price': 9999,
                       'confidence': 99}
        execution = {**state, 'research_run_id': self.research['run_id'],
                     'new_entries': [forged_plan], 'paper_decisions': [forged_plan]}
        before = self.financial_state()
        queue_research(self.research, execution, config=self.config, now=self.now)
        body = self.outbox()[0]['body']
        self.assertIn('BUY RECORDED: IBM', body)
        self.assertIn('Stop $95.00 | Target $112.50', body)
        self.assertIn('35.56/100', body)
        self.assertNotIn('$9,999.00', body)
        self.assertNotIn('99/100', body)
        self.assertEqual(self.financial_state(), before)

    def test_explicit_delivery_key_is_stable_across_definite_failure_retries(self):
        self.queue_booked_receipt()
        notifications = Mock()
        notifications.supports_delivery_keys = True
        notifications.send_openclaw_whatsapp.return_value = False
        notifications.get_last_error.return_value = 'Connection refused before dispatch'
        deliver_pending_updates(config=self.config, notifications=notifications, now=self.now)
        self.now += timedelta(minutes=3)
        notifications.send_openclaw_whatsapp.return_value = True
        deliver_pending_updates(config=self.config, notifications=notifications, now=self.now)
        self.assertEqual(notifications.send_openclaw_whatsapp.call_count, 2)
        for call in notifications.send_openclaw_whatsapp.call_args_list:
            self.assertEqual(call.kwargs, {'delivery_key': 'paper-research:' + self.research['run_id']})


if __name__ == '__main__':
    unittest.main()
