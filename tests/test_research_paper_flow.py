"""One saved research batch yields verified funded-paper decisions, never orders."""

from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from swing_campaign import SwingCampaign
from swing_runner import SwingCampaignMonitor
from swing_learning import paper_score_quality


NOW = datetime(2026, 12, 28, 16, tzinfo=timezone.utc)


class ResearchPaperFlowTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.now = NOW
        self.config = SimpleNamespace(
            PAPER_PROPOSALS_ENABLED=False, OPENCLAW_ENABLED=False,
            BROKER_EXECUTION_ENABLED=False, AUTO_TRADE_ENABLED=False,
            CONFIRMED_HOLDINGS_ENABLED=False,
            CONFIRMED_HOLDINGS_DB_PATH=str(self.root/'actual-disabled.db'),
            SWING_CAMPAIGN_DB_PATH=str(self.root/'trading.db'),
            SWING_CAMPAIGN_ENABLED=True, SWING_CAMPAIGN_START_DATE='2026-12-21',
            SWING_CAMPAIGN_CAPITAL=25000, SWING_CAMPAIGN_RESERVE_PCT=.20,
            SWING_CAMPAIGN_MAX_POSITION=2500, SWING_CAMPAIGN_MAX_POSITIONS=20,
            SWING_CAMPAIGN_RISK_PER_TRADE_PCT=.0025,
            SWING_CAMPAIGN_MAX_OPEN_RISK_PCT=.02, SWING_CAMPAIGN_SECTOR_CAP_PCT=.25,
            SWING_CAMPAIGN_MAX_DRAWDOWN_PCT=.05, SWING_CAMPAIGN_COST_BPS=5,
            SWING_CAMPAIGN_MAX_DATA_AGE_MINUTES=5, SWING_CAMPAIGN_CANDIDATE_LIMIT=30,
            TOP_RECOMMENDATIONS_MIN_CONFIDENCE=30, EVENT_RISK_ENABLED=False,
        )
        self.campaign = SwingCampaign(self.config.SWING_CAMPAIGN_DB_PATH, self.config, clock=lambda: self.now)
        self.research = self.root/'research.db'
        with closing(sqlite3.connect(self.research)) as conn, conn:
            conn.execute('CREATE TABLE recommendation_runs(run_id TEXT PRIMARY KEY,generated_at TEXT,payload_json TEXT)')
        self.stock = self.daily(70, 100)
        self.market = self.daily(90, 100)
        self.prices = {}
        self.provider = Mock()
        self.provider.get_daily_data.side_effect = lambda symbol, **kwargs: self.market if symbol == 'SPY' else self.stock
        self.provider.get_intraday_data.side_effect = self.minutes
        self.agent = SimpleNamespace(config=self.config, data_provider=self.provider,
                                     market_calendar=SimpleNamespace(get_session=self.session),
                                     recommendation_engine=SimpleNamespace(db_path=self.research),
                                     swing_campaign=self.campaign)
        self.notifications = Mock()
        self.notifications.send_openclaw_whatsapp.return_value = False
        self.monitor = SwingCampaignMonitor(self.config, self.campaign, self.agent,
                                            self.notifications, clock=lambda: self.now)
        self.broker = self.start_patch('broker_integration.AlpacaBroker')
        self.approval = self.start_patch('proposal_execution.PaperApprovalService.approve',
                                       side_effect=AssertionError('No approval in automatic paper flow'))
        self.actual = self.start_patch('confirmed_holdings.ConfirmedHoldingsMonitor',
                                     side_effect=AssertionError('No actual account in paper flow'))

    def start_patch(self, name, **options):
        operation = patch(name, **options)
        mocked = operation.start()
        self.addCleanup(operation.stop)
        return mocked

    @staticmethod
    def session(day):
        return {'is_trading_day': day.weekday() < 5 and day not in {date(2026, 12, 25), date(2027, 1, 1)},
                'open': '09:30', 'close': '16:00'}

    @staticmethod
    def daily(start, end):
        close = np.linspace(start, end, 220)
        return pd.DataFrame({'High': close + 1, 'Low': close - 1, 'Close': close, 'Volume': 1_000_000},
                            index=pd.bdate_range(end='2026-12-24', periods=220))

    def minutes(self, symbol, **kwargs):
        return pd.DataFrame({'Close': [100, self.prices.get(symbol, 101.2)]},
                            index=pd.date_range(end=self.now - timedelta(minutes=1), periods=2, freq='min'))

    @staticmethod
    def pick(symbol='ABC', **changes):
        return {'symbol': symbol, 'action': 'BUY', 'actionable': True,
                'confidence': 50, 'confidence_valid': True, 'council_score': 90,
                'sector': 'Technology', 'horizon': 'WEEK', **changes}

    def save(self, run_id='batch-a', picks=None, snapshot=None, generated_at=None):
        payload = {'run_id': run_id, 'generated_at': (generated_at or self.now - timedelta(minutes=30)).isoformat(),
                   'horizon': 'WEEK', 'recommendations': [self.pick()] if picks is None else picks,
                   'candidate_snapshot': snapshot or []}
        with closing(sqlite3.connect(self.research)) as conn, conn:
            conn.execute('INSERT INTO recommendation_runs VALUES(?,?,?)',
                         (run_id, payload['generated_at'], json.dumps(payload)))
        return payload

    def decisions(self, result):
        return {row['symbol']: row for row in result['paper_decisions']}

    def requests(self):
        with closing(sqlite3.connect(self.campaign.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            return {row['run_id']: dict(row) for row in conn.execute('SELECT * FROM campaign_research_requests')}

    def assert_paper_only(self):
        self.broker.assert_not_called()
        self.approval.assert_not_called()
        self.actual.assert_not_called()
        self.assertFalse(Path(self.config.CONFIRMED_HOLDINGS_DB_PATH).exists())

    def test_good_research_records_each_qualified_buy_and_rejects_weak_or_vetoed_ideas(self):
        self.save(picks=[self.pick(), self.pick('XYZ', confidence=65, sector='Healthcare')], snapshot=[
            self.pick(), self.pick('WEAK', confidence=29.99, actionable=False),
            self.pick('VETO', confidence=90, actionable=False, objections=['Council safety veto'])])
        result = self.monitor.scan(deliver=False, research_run_id='batch-a')
        decisions = self.decisions(result)
        self.assertEqual(result['research_run_id'], 'batch-a')
        self.assertEqual({symbol for symbol, row in decisions.items() if row['action'] == 'BUY_RECORDED'}, {'ABC', 'XYZ'})
        self.assertEqual(decisions['WEAK']['action'], 'REJECTED')
        self.assertEqual(decisions['VETO']['action'], 'REJECTED')
        self.assertEqual(len(result['new_entries']), 2)
        self.assertEqual(len(result['positions']), 2)
        self.assertLess(result['cash'], 25000)
        with closing(sqlite3.connect(self.campaign.db_path)) as conn:
            for symbol in ('ABC', 'XYZ'):
                decision = decisions[symbol]
                row = conn.execute('SELECT symbol,quantity,entry_price FROM campaign_trades WHERE id=?',
                                   (decision['trade_id'],)).fetchone()
                self.assertEqual(row, (symbol, decision['quantity'], decision['entry_price']))
                self.assertGreater(decision['signal_id'], 0)
                self.assertLess(decision['stop_loss'], decision['entry_price'])
                self.assertGreater(decision['target_price'], decision['entry_price'])
        self.notifications.send_openclaw_whatsapp.assert_not_called()
        self.assert_paper_only()

    def test_real_fill_score_evidence_follows_the_actual_closed_target_and_costs(self):
        self.save(picks=[self.pick(confidence=33.3)])
        result = self.monitor.scan(deliver=False, research_run_id='batch-a')
        self.assertEqual(len(result['new_entries']), 1)
        quality = paper_score_quality(self.campaign.db_path, now=self.now)
        self.assertEqual(quality['forward_trades'], 1)
        self.assertEqual(quality['closed_trades'], 0)
        self.assertEqual(quality['status'], 'unproven')
        self.assertIsNone(quality['observed_target_exit_rate'])
        entry = result['new_entries'][0]
        later = self.now + timedelta(minutes=1)
        closed = self.campaign.process_scan([], {'ABC': {
            'price': entry['target_price'] + .1, 'observed_at': later.isoformat()}}, now=later)
        quality = paper_score_quality(self.campaign.db_path, now=later)
        self.assertEqual(quality['closed_trades'], 1)
        self.assertEqual(quality['target_exits'], 1)
        self.assertEqual(quality['status'], 'descriptive_only')
        self.assertFalse(quality['calibrated_probability'])
        self.assertAlmostEqual(quality['net_realized_pnl'], closed['realized_pnl'], places=2)

    def test_exact_batch_binding_never_executes_a_newer_research_batch(self):
        self.save('batch-a', picks=[self.pick('ABC')])
        self.save('batch-b', picks=[self.pick('XYZ')], generated_at=self.now - timedelta(minutes=1))
        result = self.monitor.scan(deliver=False, research_run_id='batch-a')
        self.assertEqual([row['symbol'] for row in result['positions']], ['ABC'])
        self.assertEqual(set(self.decisions(result)), {'ABC'})
        self.assertEqual(result['scan_diagnostics']['research_filter']['selected_run_id'], 'batch-a')

    def test_unknown_batch_does_not_fall_back_to_current_research(self):
        self.save()
        result = self.monitor.scan(deliver=False, research_run_id='missing')
        self.assertEqual(result['research_run_id'], 'missing')
        self.assertEqual(result['positions'], [])
        self.assertEqual(result['paper_decisions'], [])
        self.assertIn('unavailable', result['paper_decision_error'])
        self.assertEqual(result['cash'], 25000)
        self.assertEqual(self.requests(), {})

    def test_busy_batch_is_durably_retried_even_after_a_newer_unrelated_batch_exists(self):
        self.save('batch-a', picks=[self.pick('ABC')])
        with closing(sqlite3.connect(self.campaign.db_path)) as conn, conn:
            conn.execute('INSERT INTO campaign_scan_lock VALUES(1,?,?)',
                         ('other-monitor', (self.now + timedelta(minutes=5)).isoformat()))
        first = self.monitor.scan(deliver=False, research_run_id='batch-a')
        self.assertEqual(self.decisions(first)['ABC']['action'], 'WAIT')
        self.save('batch-b', picks=[self.pick('XYZ', sector='Healthcare')],
                  generated_at=self.now - timedelta(minutes=1))
        self.monitor.scan(deliver=False, research_run_id='batch-b')
        self.assertEqual(set(self.requests()), {'batch-a', 'batch-b'})
        with closing(sqlite3.connect(self.campaign.db_path)) as conn, conn:
            conn.execute('DELETE FROM campaign_scan_lock')
        restarted = SwingCampaignMonitor(self.config, self.campaign, self.agent,
                                         self.notifications, clock=lambda: self.now)
        result = restarted.scan(deliver=False)
        self.assertEqual(result['research_run_id'], 'batch-a')
        self.assertEqual(self.decisions(result)['ABC']['action'], 'BUY_RECORDED')
        self.assertEqual(self.requests()['batch-a']['status'], 'DONE')
        next_result = restarted.scan(deliver=False)
        self.assertEqual(next_result['research_run_id'], 'batch-b')
        self.assertEqual(self.decisions(next_result)['XYZ']['action'], 'BUY_RECORDED')
        self.assertEqual(len(next_result['positions']), 2)
        self.assert_paper_only()

    def test_waiting_batches_rotate_fairly_instead_of_starving_later_requests(self):
        self.prices.update(ABC=99, XYZ=99)
        self.save('batch-a', picks=[self.pick('ABC')])
        self.monitor.scan(deliver=False, research_run_id='batch-a')
        self.save('batch-b', picks=[self.pick('XYZ')], generated_at=self.now - timedelta(minutes=1))
        self.monitor.scan(deliver=False, research_run_id='batch-b')
        self.now += timedelta(minutes=1)
        first = self.monitor.scan(deliver=False)
        second = self.monitor.scan(deliver=False)
        self.assertEqual((first['research_run_id'], second['research_run_id']), ('batch-a', 'batch-b'))
        self.assertTrue(all(row['status'] == 'PENDING' for row in self.requests().values()))
        self.assertEqual(self.campaign.status(self.now)['positions'], [])

    def test_afterhours_request_expires_but_its_symbol_gets_fresh_next_session_research(self):
        self.now = NOW.replace(hour=22)
        self.save('afterhours', picks=[self.pick('ABC')], generated_at=self.now - timedelta(minutes=1))
        waiting = self.monitor.scan(deliver=False, research_run_id='afterhours')
        self.assertEqual(self.decisions(waiting)['ABC']['action'], 'WAIT')
        self.assertEqual(self.requests()['afterhours']['status'], 'PENDING')
        self.now = NOW + timedelta(days=1)
        for frame in (self.stock, self.market):
            frame.index = pd.bdate_range(end='2026-12-28', periods=len(frame))
        no_old_fill = self.monitor.scan(deliver=False)
        self.assertEqual(no_old_fill['positions'], [])
        self.assertEqual(self.requests()['afterhours']['status'], 'EXPIRED')
        def fresh_research(**options):
            self.assertEqual(options['symbols'][0], 'ABC')
            self.assertLessEqual(len(options['symbols']), 120)
            return self.save('fresh-session', picks=[self.pick('ABC')])
        self.agent.recommendation_engine.get_top_recommendations = Mock(side_effect=fresh_research)
        with patch('stock_screener.StockScreener') as screener:
            screener.return_value.get_smart_watchlist.return_value = ['XYZ']
            result = self.monitor._refresh_research()
        self.assertEqual(result['research_run_id'], 'fresh-session')
        self.assertEqual(self.decisions(result)['ABC']['action'], 'BUY_RECORDED')
        self.assertEqual(result['new_entries'][0]['entry_time'], self.now.isoformat())
        self.assertEqual(self.requests()['afterhours']['status'], 'EXPIRED')

    def test_newer_weak_research_rejects_an_older_pending_buy_and_completes_its_request(self):
        self.save('batch-a', picks=[self.pick('ABC')])
        self.prices['ABC'] = 99
        self.monitor.scan(deliver=False, research_run_id='batch-a')
        self.save('batch-b', picks=[self.pick('ABC', confidence=20, actionable=False)],
                  generated_at=self.now - timedelta(minutes=1))
        self.prices['ABC'] = 101.2
        result = self.monitor.scan(deliver=False)
        self.assertEqual(result['research_run_id'], 'batch-a')
        self.assertEqual(self.decisions(result)['ABC']['action'], 'REJECTED')
        self.assertIn('Superseded', self.decisions(result)['ABC']['reason'])
        self.assertIn('batch-b', self.decisions(result)['ABC']['reason'])
        self.assertEqual(self.requests()['batch-a']['status'], 'DONE')
        self.assertEqual(result['positions'], [])

    def test_research_saved_during_price_fetch_supersedes_before_commit_and_completes_request(self):
        self.save('batch-a', picks=[self.pick('ABC')])
        def observe(symbol, **kwargs):
            self.save('during-quote', picks=[self.pick('ABC', confidence=20, actionable=False)],
                      generated_at=self.now - timedelta(seconds=1))
            self.provider.get_intraday_data.side_effect = self.minutes
            return self.minutes(symbol)
        self.provider.get_intraday_data.side_effect = observe
        result = self.monitor.scan(deliver=False, research_run_id='batch-a')
        self.assertEqual(self.decisions(result)['ABC']['action'], 'REJECTED')
        self.assertEqual(self.requests()['batch-a']['status'], 'DONE')
        self.assertEqual(result['new_entries'], [])
        self.assertEqual(result['cash'], 25000)

    def test_unbound_background_scan_resolves_the_batch_it_actually_used(self):
        self.save('batch-a', picks=[self.pick('ABC')])
        self.save('batch-b', picks=[self.pick('XYZ')], generated_at=self.now - timedelta(minutes=1))
        result = self.monitor.scan(deliver=False)
        self.assertEqual(result['research_run_id'], 'batch-b')
        self.assertEqual(self.decisions(result)['XYZ']['action'], 'BUY_RECORDED')
        self.assertEqual([row['symbol'] for row in result['positions']], ['XYZ'])

    def test_retry_is_hold_without_another_cash_debit_or_trade(self):
        self.save()
        first = self.monitor.scan(deliver=False, research_run_id='batch-a')
        second = self.monitor.scan(deliver=False, research_run_id='batch-a')
        decision = self.decisions(second)['ABC']
        self.assertEqual(decision['action'], 'HOLD')
        self.assertEqual(decision['trade_id'], self.decisions(first)['ABC']['trade_id'])
        self.assertEqual(first['cash'], second['cash'])
        self.assertEqual(second['new_entries'], [])
        with closing(sqlite3.connect(self.campaign.db_path)) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM campaign_trades').fetchone()[0], 1)

    def test_qualified_research_waits_for_the_existing_price_trigger(self):
        self.save()
        self.prices['ABC'] = 99
        result = self.monitor.scan(deliver=False, research_run_id='batch-a')
        decision = self.decisions(result)['ABC']
        self.assertEqual(decision['action'], 'WAIT')
        self.assertIn('breakout or constructive pullback', decision['reason'])
        self.assertNotIn('trade_id', decision)
        self.assertEqual(result['positions'], [])

    def test_stale_market_data_waits_without_a_paper_fill(self):
        self.save()
        self.provider.get_intraday_data.side_effect = None
        self.provider.get_intraday_data.return_value = pd.DataFrame({'Close': [100, 101.2]},
            index=pd.date_range(end=self.now - timedelta(minutes=10), periods=2, freq='min'))
        result = self.monitor.scan(deliver=False, research_run_id='batch-a')
        self.assertEqual(self.decisions(result)['ABC']['action'], 'WAIT')
        self.assertIn('older than five minutes', self.decisions(result)['ABC']['reason'])
        self.assertEqual(result['cash'], 25000)
        self.assertEqual(result['new_entries'], [])

    def test_event_pause_remains_required_for_a_strong_research_idea(self):
        self.save()
        self.config.EVENT_RISK_ENABLED = True
        with patch('event_risk.EventRiskService') as risk:
            risk.return_value.entry_check.return_value = {
                'eligible': False, 'reasons': ['Official event review pause'], 'coverage': {'status': 'available'}}
            result = self.monitor.scan(deliver=False, research_run_id='batch-a')
        self.assertEqual(self.decisions(result)['ABC']['action'], 'WAIT')
        self.assertIn('Official event review pause', self.decisions(result)['ABC']['reason'])
        self.assertEqual(result['new_entries'], [])
        self.assertEqual(result['cash'], 25000)
        risk.return_value.entry_check.assert_called_once()

    def test_book_position_capacity_blocks_an_additional_qualified_buy(self):
        self.config.SWING_CAMPAIGN_DB_PATH = str(self.root/'capacity-book.db')
        self.config.SWING_CAMPAIGN_MAX_POSITIONS = 1
        self.campaign = SwingCampaign(self.config.SWING_CAMPAIGN_DB_PATH, self.config, clock=lambda: self.now)
        self.agent.swing_campaign = self.campaign
        self.monitor = SwingCampaignMonitor(self.config, self.campaign, self.agent,
                                            self.notifications, clock=lambda: self.now)
        self.save(picks=[self.pick('ABC'), self.pick('XYZ', sector='Healthcare')])
        result = self.monitor.scan(deliver=False, research_run_id='batch-a')
        decisions = self.decisions(result)
        self.assertEqual(decisions['ABC']['action'], 'BUY_RECORDED')
        self.assertEqual(decisions['XYZ']['action'], 'WAIT')
        self.assertIn('maximum positions', decisions['XYZ']['reason'])
        self.assertEqual(len(result['new_entries']), 1)
        self.assertEqual(len(result['positions']), 1)

    def test_candidate_evaluation_limit_waits_without_claiming_a_fill(self):
        self.config.SWING_CAMPAIGN_CANDIDATE_LIMIT = 1
        self.save(picks=[self.pick('ABC'), self.pick('XYZ', sector='Healthcare')])
        result = self.monitor.scan(deliver=False, research_run_id='batch-a')
        decisions = self.decisions(result)
        self.assertEqual(decisions['ABC']['action'], 'BUY_RECORDED')
        self.assertEqual(decisions['XYZ']['action'], 'WAIT')
        self.assertIn('candidate evaluation limit', decisions['XYZ']['reason'])
        self.assertEqual(len(result['new_entries']), 1)

    def test_outside_session_keeps_the_same_batch_and_waits_without_prices(self):
        self.save()
        self.now = NOW.replace(hour=13)
        result = self.monitor.scan(deliver=False, research_run_id='batch-a')
        self.assertEqual(result['research_run_id'], 'batch-a')
        self.assertEqual(self.decisions(result)['ABC']['action'], 'WAIT')
        self.assertIn('outside confirmed', self.decisions(result)['ABC']['reason'])
        self.provider.get_daily_data.assert_not_called()
        self.provider.get_intraday_data.assert_not_called()
        self.assertEqual(result['cash'], 25000)

    def test_scheduled_portfolio_waits_without_fetches_or_a_backdated_fill(self):
        self.save()
        self.now = NOW.replace(day=18)
        result = self.monitor.scan(deliver=False, research_run_id='batch-a')
        self.assertEqual(result['research_run_id'], 'batch-a')
        self.assertEqual(self.decisions(result)['ABC']['action'], 'WAIT')
        self.assertIn('starts', self.decisions(result)['ABC']['reason'])
        self.provider.get_intraday_data.assert_not_called()
        self.assertEqual(result['positions'], [])

    def test_competing_scan_returns_wait_for_the_bound_batch(self):
        self.save()
        with closing(sqlite3.connect(self.campaign.db_path)) as conn, conn:
            conn.execute('INSERT INTO campaign_scan_lock VALUES(1,?,?)',
                         ('other-monitor', (self.now + timedelta(minutes=5)).isoformat()))
        result = self.monitor.scan(deliver=False, research_run_id='batch-a')
        self.assertEqual(result['research_run_id'], 'batch-a')
        self.assertEqual(self.decisions(result)['ABC']['action'], 'WAIT')
        self.assertIn('another monitor', self.decisions(result)['ABC']['reason'])
        self.provider.get_intraday_data.assert_not_called()

    def test_prior_or_future_research_cannot_create_historical_or_future_fills(self):
        for run_id, generated in (('prior', self.now - timedelta(days=4)),
                                  ('future', self.now + timedelta(minutes=5))):
            with self.subTest(run_id=run_id):
                self.save(run_id, generated_at=generated)
                result = self.monitor.scan(deliver=False, research_run_id=run_id)
                self.assertEqual(self.decisions(result)['ABC']['action'], 'WAIT')
                self.assertEqual(result['positions'], [])
                self.assertEqual(result['cash'], 25000)

    def test_five_percent_loss_pause_prevents_research_purchase(self):
        self.save()
        with closing(sqlite3.connect(self.campaign.db_path)) as conn, conn:
            conn.execute('UPDATE campaign_meta SET cash=23700 WHERE id=1')
        result = self.monitor.scan(deliver=False, research_run_id='batch-a')
        self.assertEqual(result['status'], 'paused')
        self.assertEqual(self.decisions(result)['ABC']['action'], 'WAIT')
        self.assertIn('loss limit', self.decisions(result)['ABC']['reason'])
        self.assertEqual(result['positions'], [])
        self.assertEqual(result['cash'], 23700)

    def test_exit_protection_precedes_new_entry_research_and_held_is_post_scan(self):
        self.save()
        self.monitor.scan(deliver=False, research_run_id='batch-a')
        self.now += timedelta(minutes=1)
        self.save('batch-b', picks=[self.pick('ABC'), self.pick('XYZ', sector='Healthcare')],
                  generated_at=self.now - timedelta(seconds=30))
        self.prices['ABC'] = 90
        events = []
        def observe(symbol, **kwargs):
            events.append(symbol)
            return self.minutes(symbol)
        self.provider.get_intraday_data.side_effect = observe
        result = self.monitor.scan(deliver=False, research_run_id='batch-b')
        decisions = self.decisions(result)
        self.assertEqual(events[0], 'ABC')
        self.assertEqual(decisions['XYZ']['action'], 'BUY_RECORDED')
        self.assertEqual(decisions['ABC']['action'], 'WAIT')
        self.assertNotEqual(decisions['ABC']['action'], 'HOLD')
        self.assertEqual([row['symbol'] for row in result['positions']], ['XYZ'])
        self.assertEqual(len(result['closed_trades']), 1)
        self.assert_paper_only()

    def test_reported_fill_without_a_persisted_trade_cannot_be_buy_recorded_or_hold(self):
        self.save()
        status = {**self.campaign.status(self.now),
                  'new_entries': [{'id': 999, 'trade_id': 999, 'symbol': 'ABC', 'quantity': 10, 'entry_price': 100}]}
        scanner = Mock(scan=Mock(return_value=status), last_scan={})
        with patch('swing_scanner.SwingCampaignScanner', return_value=scanner):
            result = self.monitor.scan(deliver=False, research_run_id='batch-a')
        self.assertEqual(self.decisions(result)['ABC']['action'], 'WAIT')
        self.assertNotIn('trade_id', self.decisions(result)['ABC'])
        self.assertIn('could not be verified', self.decisions(result)['ABC']['reason'])

    def test_failed_notification_does_not_roll_back_or_duplicate_a_recorded_buy(self):
        self.save()
        self.config.OPENCLAW_ENABLED = True
        result = self.monitor.scan(deliver=True, research_run_id='batch-a')
        self.assertEqual(self.decisions(result)['ABC']['action'], 'BUY_RECORDED')
        self.assertEqual(len(self.campaign.list_pending_signals()), 1)
        again = self.monitor.scan(deliver=True, research_run_id='batch-a')
        self.assertEqual(self.decisions(again)['ABC']['action'], 'HOLD')
        self.assertEqual(result['cash'], again['cash'])
        self.assert_paper_only()

    def test_background_research_immediately_uses_the_same_funded_decision_path(self):
        payload = self.save()
        self.agent.recommendation_engine.get_top_recommendations = Mock(return_value=payload)
        with patch('stock_screener.StockScreener') as screener:
            screener.return_value.get_smart_watchlist.return_value = ['ABC']
            result = self.monitor._refresh_research()
        self.assertEqual(result['research_run_id'], 'batch-a')
        self.assertEqual(self.decisions(result)['ABC']['action'], 'BUY_RECORDED')
        self.agent.recommendation_engine.get_top_recommendations.assert_called_once()
        self.assert_paper_only()


if __name__ == '__main__':
    unittest.main()
