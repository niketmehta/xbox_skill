"""Fast observations request real rescoring; they cannot manufacture entries."""

from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from gap_retest_shadow import PREBREAKOUT, STOP_BUFFER, _next_open, _reward_risk
from momentum_watch import MomentumWatch
import test_research_paper_flow as flow


NOW = datetime(2026, 12, 28, 16, 0, 25, tzinfo=timezone.utc)


def reference(symbol='ABC', **changes):
    return {'symbol': symbol, 'prior_close': 99, 'resistance20': 101, 'resistance30': 102,
            'reference_date': '2026-12-24', 'current_price': 99, 'setup_qualified': True, **changes}


def quote(price, now=NOW, **changes):
    return {'current_price': price, 'observed_at': now.isoformat(), 'source': 'alpaca_snapshot',
            'feed': 'iex', 'data_status': 'available', 'is_stale': False,
            'quote_kind': 'latest_trade', **changes}


def prebreakout(ref=None, now=NOW):
    ref = ref or reference()
    prior_close = ref['prior_close']
    support, level, trigger = (round(prior_close+offset, 2) for offset in (.06, .07, .08))
    completed = now.replace(second=0, microsecond=0)
    stop = support*(1-STOP_BUFFER)
    terms = {**ref, 'cost_bps_per_side': 5}
    return {**terms, 'version': PREBREAKOUT, 'stage': 'triggered', 'feed': 'iex',
            'candidate_at': (completed-timedelta(minutes=5)).timestamp(),
            'trigger_bar_at': (completed-timedelta(minutes=1)).timestamp(),
            'trigger_at': now.timestamp(), 'expected_entry_at': _next_open(now.timestamp()),
            'trigger_price': trigger, 'support': support, 'reclaim_level': level, 'initial_stop': stop,
            'trigger_reward_risk': _reward_risk(terms, trigger, stop)}


class MomentumWatchTests(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(ALPACA_DATA_FEED='iex', SWING_MOMENTUM_WATCH_LIMIT=40,
                                      SWING_MOMENTUM_RESCAN_COOLDOWN_SECONDS=120,
                                      SWING_MOMENTUM_FOCUS_SYMBOLS=('CRWD', 'PANW'))
        self.watch = MomentumWatch(self.config)

    def test_focus_is_retained_when_far_from_level_and_quote_batch_is_bounded(self):
        refs = {str(index): reference('S'+str(index), current_price=100.9) for index in range(65)}
        refs['CRWD'] = reference('CRWD', current_price=90)
        selected = self.watch.select(refs)
        self.assertEqual(len(selected), 40)
        self.assertEqual(selected[0]['symbol'], 'CRWD')

    def test_meaningful_approach_and_once_only_cross_override_respect_cooldown(self):
        refs = [reference()]
        approach = self.watch.observe(refs, {'ABC': quote(100.4)}, NOW)
        self.assertEqual(approach[0]['phase'], 'approach')
        self.watch.mark_started(approach, NOW)
        crossing = self.watch.observe(refs, {'ABC': quote(101.1, NOW+timedelta(seconds=20))}, NOW+timedelta(seconds=20))
        self.assertTrue(crossing[0]['cross_override'])
        self.watch.mark_started(crossing, NOW+timedelta(seconds=20))
        self.assertEqual(self.watch.observe(refs, {'ABC': quote(101.3, NOW+timedelta(seconds=40))},
                                           NOW+timedelta(seconds=40)), [])

    def test_pending_context_refreshes_while_busy_and_cancels_a_retreat(self):
        refs = [reference()]
        first = self.watch.observe(refs, {'ABC': quote(101.1)}, NOW)
        self.assertEqual(first[0]['phase'], 'cross')
        newer = self.watch.observe(refs, {'ABC': quote(101.2, NOW+timedelta(seconds=20))}, NOW+timedelta(seconds=20))
        self.assertEqual(newer[0]['price'], 101.2)
        self.assertEqual(newer[0]['quote']['observed_at'], (NOW+timedelta(seconds=20)).isoformat())
        self.assertEqual(self.watch.observe(refs, {'ABC': quote(100.8, NOW+timedelta(seconds=40))},
                                           NOW+timedelta(seconds=40)), [])

    def test_stale_future_regressed_extended_or_changed_same_timestamp_cannot_trigger(self):
        refs = [reference()]
        for row in (quote(100.5, NOW-timedelta(seconds=31)), quote(100.5, NOW+timedelta(seconds=1)),
                    quote(103), quote(True), quote(100.5, feed='sip'), quote(100.5, is_stale=True)):
            self.assertEqual(self.watch.observe(refs, {'ABC': row}, NOW), [])
        self.watch = MomentumWatch(self.config)
        self.watch.observe(refs, {'ABC': quote(100.5)}, NOW)
        self.assertEqual(self.watch.observe(refs, {'ABC': quote(100.6)}, NOW)[0]['price'], 100.5)

    def test_new_catalyst_can_wake_unchanged_fresh_quote_and_is_consumed_only_on_start(self):
        refs = [reference(prior_close=99, current_price=99.5)]
        row = quote(99.5)
        self.assertEqual(self.watch.observe(refs, {'ABC': row}, NOW), [])
        news = {'ABC': {'id': 'official-1', 'published_at': NOW.isoformat(), 'source': 'issuer'}}
        waiting = self.watch.observe(refs, {'ABC': row}, NOW+timedelta(seconds=1), catalysts=news)
        self.assertEqual(waiting[0]['phase'], 'catalyst')
        self.assertEqual(self.watch.pending(NOW+timedelta(seconds=2))[0]['catalyst']['id'], 'official-1')
        self.watch.mark_started(waiting, NOW+timedelta(seconds=2))
        self.assertEqual(self.watch.observe(refs, {'ABC': quote(99.5, NOW+timedelta(seconds=130))},
                                           NOW+timedelta(seconds=130), catalysts=news), [])

    def test_catalyst_still_needs_guarded_geometry_and_expires_or_cancels(self):
        refs = [reference(prior_close=99, current_price=99.5)]
        news = {'ABC': {'id': 'official-1', 'published_at': NOW.isoformat()}}
        self.assertEqual(self.watch.observe(refs, {'ABC': quote(98.9)}, NOW, catalysts=news), [])
        self.assertEqual(self.watch.observe(refs, {'ABC': quote(103, NOW+timedelta(seconds=1))},
                                           NOW+timedelta(seconds=1), catalysts=news), [])
        waiting = self.watch.observe(refs, {'ABC': quote(99.5, NOW+timedelta(seconds=2))},
                                     NOW+timedelta(seconds=2), catalysts=news)
        self.assertEqual(waiting[0]['phase'], 'catalyst')
        self.assertEqual(self.watch.observe(refs, {'ABC': quote(98.9, NOW+timedelta(seconds=3))},
                                           NOW+timedelta(seconds=3), catalysts=news), [])

    def test_real_cross_precedes_catalyst_which_precedes_ordinary_approach(self):
        refs = [reference('CROSS'), reference('NEWS', prior_close=99, current_price=99.5), reference('NEAR')]
        rows = {'CROSS': quote(101.1), 'NEWS': quote(99.5), 'NEAR': quote(100.9)}
        news = {'NEWS': {'id': 'official-news', 'published_at': NOW.isoformat()}}
        result = self.watch.observe(refs, rows, NOW, catalysts=news)
        self.assertEqual([item['symbol'] for item in result], ['CROSS', 'NEWS', 'NEAR'])

    def test_reclaim_is_prioritized_and_uses_reported_trade_without_requeueing(self):
        refs = {str(index): reference('S'+str(index), current_price=100.9) for index in range(65)}
        refs['ABC'] = reference(current_price=99.09)
        setup = prebreakout(refs['ABC'])
        self.assertEqual(self.watch.record_early_entry_setups([setup], NOW), 1)
        self.assertEqual(self.watch.select(refs, now=NOW)[0]['symbol'], 'ABC')
        indicative = quote(102.5, quote_kind='bid_ask_midpoint',
                           latest_trade_quote=quote(99.09, NOW-timedelta(seconds=10), symbol='ABC'))
        triggers = self.watch.observe([refs['ABC']], {'ABC': indicative}, NOW)
        self.assertEqual([row['phase'] for row in triggers], ['reclaim'])
        self.assertEqual(triggers[0]['quote']['current_price'], 99.09)
        self.assertEqual(triggers[0]['quote']['early_entry_setup']['trigger_bar_at'], setup['trigger_bar_at'])
        self.watch.mark_started(triggers, NOW)
        later = NOW+timedelta(seconds=20)
        self.assertEqual(self.watch.observe([refs['ABC']], {'ABC': quote(99.09, later, symbol='ABC')}, later), [])

    def test_reclaim_fails_with_only_midpoint_or_fading_trade_and_expires(self):
        ref = reference(current_price=99.09)
        self.watch.record_early_entry_setups([prebreakout(ref)], NOW)
        self.assertEqual(self.watch.observe([ref], {'ABC': quote(99.09, quote_kind='bid_ask_midpoint')}, NOW), [])
        later = NOW+timedelta(seconds=20)
        self.assertEqual(self.watch.observe([ref], {'ABC': quote(99.05, later, symbol='ABC')}, later), [])
        stale = NOW+timedelta(seconds=51)
        self.assertEqual(self.watch.observe([ref], {'ABC': quote(99.09, stale, symbol='ABC')}, stale), [])


class MomentumMonitorFlowTests(unittest.TestCase):
    def setUp(self):
        self.fixture = flow.ResearchPaperFlowTests('test_background_research_immediately_uses_the_same_funded_decision_path')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.now = NOW
        self.monitor, self.config = self.fixture.monitor, self.fixture.config
        self.config.SWING_MOMENTUM_WATCH_ENABLED = True
        self.config.SWING_MOMENTUM_WATCH_SECONDS = 20
        self.config.SWING_MOMENTUM_WATCH_LIMIT = 40
        self.config.SWING_MOMENTUM_RESCORE_LIMIT = 2
        self.config.SWING_MOMENTUM_RESCAN_COOLDOWN_SECONDS = 120
        self.config.ALPACA_DATA_FEED = 'iex'
        original = self.fixture.session
        self.fixture.agent.market_calendar.get_session = Mock(side_effect=lambda day: {
            **original(day), 'source': 'alpaca_calendar'})
        self.fixture.provider.get_live_quotes.return_value = {'ABC': quote(100.8)}
        broad = self.fixture.save('broad', picks=[], snapshot=[self.fixture.pick('ABC',
            action='HOLD', confidence=25, current_price=99, momentum_watch={
                'version': 1, 'eligible': True, 'reference_basis': 'completed_daily_sessions',
                'prior_close': 100, 'resistance_20': 101, 'resistance_30': 102, 'atr': 2,
                'reference_session_date': '2026-12-24', 'analysis_session_date': '2026-12-28'})])
        broad.update(momentum_watch_version=1, universe=['ABC']+['S'+str(index) for index in range(15)])
        with closing(sqlite3.connect(self.fixture.research)) as conn, conn:
            conn.execute('UPDATE recommendation_runs SET payload_json=? WHERE run_id=?', (json.dumps(broad), 'broad'))

    def test_real_targeted_batch_waits_then_priority_completed_bar_records_one_buy(self):
        def minutes(symbol, **options):
            end = self.fixture.now.replace(second=0, microsecond=0)-timedelta(minutes=1)
            return self.fixture.minutes(symbol, **options).set_axis(
                __import__('pandas').date_range(end=end, periods=2, freq='min'))
        self.fixture.provider.get_intraday_data.side_effect = minutes
        self.fixture.prices['ABC'] = 101.2
        def rescore(**options):
            self.assertEqual(options['symbols'], ['ABC'])
            self.assertEqual(options['source'], 'momentum_watch')
            self.assertEqual(options['quote_contexts']['ABC']['current_price'], 100.8)
            return self.fixture.save('targeted', generated_at=self.fixture.now)
        self.fixture.agent.recommendation_engine.get_top_recommendations = Mock(side_effect=rescore)
        first = self.monitor.watch_momentum_once()
        self.assertEqual(first['rescored'], 1)
        self.monitor.research_thread.join(timeout=5)
        self.assertFalse(self.monitor.research_thread.is_alive())
        self.assertEqual(self.fixture.campaign.status(NOW)['positions'], [])
        self.assertIn('targeted', self.monitor._momentum_pending)
        self.fixture.now = NOW.replace(minute=1, second=5)
        self.monitor.watch_momentum_once()
        state = self.fixture.campaign.status(self.fixture.now)
        self.assertEqual(len(state['positions']), 1)
        self.assertEqual(state['positions'][0]['symbol'], 'ABC')
        self.assertNotIn('targeted', self.monitor._momentum_pending)
        self.fixture.agent.recommendation_engine.get_top_recommendations.assert_called_once()
        self.fixture.notifications.send_openclaw_whatsapp.assert_not_called()

    def test_busy_scan_does_not_drop_the_priority_retry(self):
        self.monitor._momentum_pending['targeted'] = {'symbols': {'ABC'}, 'next_at': NOW,
            'expires': NOW+timedelta(minutes=2)}
        with patch.object(self.monitor, 'scan', return_value={'scan_skipped': 'another monitor is running'}):
            self.monitor._retry_momentum_once(NOW, self.monitor.momentum_session_bounds(NOW))
        self.assertIn('targeted', self.monitor._momentum_pending)

    def test_shadow_reclaim_gets_saved_week_research_without_funding(self):
        ref = reference(prior_close=100)
        self.fixture.provider.get_live_quotes.return_value = {'ABC': quote(100.09, symbol='ABC')}
        engine = self.fixture.agent.recommendation_engine

        def rescore(**options):
            self.assertEqual(options['symbols'], ['ABC'])
            self.assertEqual(options['source'], 'early_entry_watch')
            self.assertEqual(options['horizon'], 'WEEK')
            self.assertEqual(options['quote_contexts']['ABC']['early_entry_setup']['live_price'], 100.09)
            return self.fixture.save('early-only', generated_at=self.fixture.now)

        engine.get_top_recommendations = Mock(side_effect=rescore)
        self.assertEqual(self.monitor.record_early_entry_setups([prebreakout(ref)]), 1)
        with patch.object(self.monitor, 'scan', wraps=self.monitor.scan) as scan:
            self.assertEqual(self.monitor.watch_momentum_once()['rescored'], 1)
            self.monitor.research_thread.join(timeout=5)
            scan.assert_not_called()
        self.assertEqual(engine.get_top_recommendations.call_count, 1)
        self.assertIsNotNone(self.monitor._research_payload('early-only'))
        self.assertEqual(self.fixture.campaign.status(NOW)['positions'], [])
        self.fixture.provider.get_live_quotes.assert_called_once_with(['ABC'])
        self.fixture.notifications.send_openclaw_whatsapp.assert_not_called()

    def test_busy_initial_handoff_remembers_only_eligible_symbols_from_the_saved_batch(self):
        payload = self.fixture.save('fast-busy', picks=[self.fixture.pick('ABC')], generated_at=NOW)
        self.monitor._remember_momentum_retry(payload, {'scan_skipped': 'another monitor is running'})
        self.assertEqual(self.monitor._momentum_pending['fast-busy']['symbols'], {'ABC'})

    def test_session_cache_reuses_verified_day_and_retries_unavailable_bounds(self):
        calendar = self.fixture.agent.market_calendar.get_session
        self.assertIsNotNone(self.monitor.momentum_session_bounds(NOW))
        self.assertIsNotNone(self.monitor.momentum_session_bounds(NOW+timedelta(seconds=20)))
        calendar.assert_called_once()
        self.monitor._momentum_session_cache = None
        calendar.return_value = {'is_trading_day': True, 'open': '09:30', 'close': '16:00',
                                 'source': 'fallback_us_equities_calendar'}
        calendar.side_effect = None
        self.assertIsNone(self.monitor.momentum_session_bounds(NOW))
        self.assertIsNone(self.monitor.momentum_session_bounds(NOW+timedelta(seconds=20)))
        self.monitor.momentum_session_bounds(NOW+timedelta(seconds=61))
        self.assertEqual(calendar.call_count, 3)

    def test_preopen_retry_survives_until_first_completed_regular_bar(self):
        preopen = NOW.replace(hour=14, minute=5, second=0)
        research = {'run_id': 'preopen', 'generated_at': preopen.isoformat()}
        self.monitor._remember_momentum_retry(research, {'research_run_id': 'preopen',
            'paper_decisions': [{'symbol': 'ABC', 'action': 'WAIT'}]})
        pending = self.monitor._momentum_pending['preopen']
        self.assertGreaterEqual(pending['expires'], NOW.replace(hour=14, minute=33, second=0))
        self.assertGreaterEqual(pending['next_at'], NOW.replace(hour=14, minute=31, second=3))


if __name__ == '__main__':
    unittest.main()
