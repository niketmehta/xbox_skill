from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from gap_retest_shadow import GapRetestShadow, PREBREAKOUT, RALLY, VERSION


class GapRetestShadowTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / 'shadow.db'
        self.active = Path(root.name) / 'campaign.db'
        self.active.write_bytes(b'paper portfolio')
        self.open = datetime(2026, 12, 30, 14, 30, tzinfo=timezone.utc)
        self.close = self.open + timedelta(hours=6, minutes=30)
        self.config = SimpleNamespace(GAP_RETEST_SHADOW_ENABLED=True, GAP_RETEST_SHADOW_DB_PATH=str(self.path),
                                      SWING_CAMPAIGN_DB_PATH=str(self.active), ALPACA_DATA_FEED='iex',
                                      SWING_CAMPAIGN_COST_BPS=5)
        self.bars = []
        self.provider = Mock()
        self.provider.get_research_bars.side_effect = lambda *args, **kwargs: {'PANW': self.bars}
        self.now = self.open
        self.reference = {'PANW': {'prior_close': 500, 'resistance20': 513.5, 'reference_date': '2026-12-29'}}
        self.shadow = GapRetestShadow(self.config, self.provider, clock=lambda: self.now)
        self.version = VERSION

    def add(self, minute, op, close, low=None, high=None):
        time = self.open + timedelta(minutes=minute)
        self.bars.append({'t': time.isoformat(), 'o': op, 'c': close, 'v': 100,
                          'l': low if low is not None else min(op, close),
                          'h': high if high is not None else max(op, close)})

    def scan(self, minutes, seconds=10, watch=None):
        self.now = self.open + timedelta(minutes=minutes, seconds=seconds)
        return self.shadow.scan(self.reference if watch is None else watch, self.open, self.close)

    def row(self):
        return self.shadow.status(version=self.version)['observations'][0]

    def opening(self):
        self.add(0, 517.81, 520.415)

    def reclaim(self, close=515):
        self.add(2, 514, 513.25, low=513)
        self.add(3, 513.3, close)

    def triggered(self):
        self.opening()
        self.scan(1)
        self.reclaim()
        self.scan(4)

    def prebreakout_candidate(self):
        self.version = PREBREAKOUT
        self.reference['PANW'].update(prior_close=300, resistance20=329.88)
        self.add(14, 313, 314)
        self.assertEqual(self.scan(15)['changes_by_version'], {PREBREAKOUT: {'watching': 1}})

    def prebreakout_reclaim(self, close=316.60):
        self.add(16, 314, 316)
        self.add(17, 316, 314.75, low=314.50)
        self.add(18, 315, close, low=314.60)

    def prebreakout_entry(self):
        self.prebreakout_candidate()
        self.prebreakout_reclaim()
        self.scan(19)
        self.add(20, 316.70, 315.00)
        self.scan(21)
        self.assertEqual(self.row()['entry_price'], 316.70)

    def rally_candidate(self):
        self.version = RALLY
        self.reference['PANW'].update(prior_close=100, resistance20=101.50)
        self.add(99, 105.60, 105.80)
        self.assertEqual(self.scan(100)['changes_by_version'], {RALLY: {'watching': 1}})

    def rally_base(self, skip=None, reclaim=106.12):
        setup = ((101, 105.80, 105.77, 105.60, 106.02), (102, 105.77, 105.65, 105.54, 105.90),
                 (103, 105.65, 105.78, 105.58, 105.92), (104, 105.78, 105.85, 105.69, 105.89),
                 (105, 105.85, 105.98, 105.71, 106.00))
        for bar in setup:
            if bar[0] != skip:
                self.add(*bar)
        self.add(106, 105.98, reclaim, low=105.90)

    def test_opening_gap_then_forward_open_and_fee_adjusted_marks_after_restart(self):
        self.opening()
        self.assertEqual(self.scan(1)['changes'], {'watching': 1})
        self.assertEqual(self.row()['opening_price'], 517.81)
        self.assertEqual(self.row()['opening_close'], 520.415)
        self.reclaim()
        self.assertEqual(self.scan(4)['changes'], {'triggered': 1})
        signal = self.row()
        self.assertEqual(signal['trigger_price'], 515)
        self.assertEqual(signal['expected_entry_at'], (self.open + timedelta(minutes=5)).timestamp())
        # Minute four opened before publication, and minute five is still forming.
        self.add(4, 514, 515)
        self.add(5, 515, 516)
        self.scan(5)
        self.assertEqual(self.row()['stage'], 'triggered')

        self.shadow = GapRetestShadow(self.config, self.provider, clock=lambda: self.now)
        self.assertEqual(self.scan(6, watch={})['changes'], {'entered': 1})
        self.assertEqual(self.scan(6, watch={})['changes'], {})
        self.assertEqual(self.row()['entry_price'], 515)
        self.assertGreater(self.row()['entry_at'], signal['trigger_at'])
        self.add(19, 519, 520)
        self.add(64, 514, 510)
        self.scan(20, watch={})
        partial = self.row()
        self.assertAlmostEqual(partial['returns']['15']['net_return_pct'], (520 * .9995 / (515 * 1.0005) - 1) * 100)
        self.assertNotIn('60', partial['returns'])
        self.scan(65, watch={})
        self.assertEqual(self.row()['stage'], 'complete')
        self.assertAlmostEqual(self.row()['returns']['60']['net_return_pct'],
                               (510 * .9995 / (515 * 1.0005) - 1) * 100)
        self.assertEqual(self.active.read_bytes(), b'paper portfolio')

    def test_existing_intraday_move_does_not_create_backdated_trigger(self):
        self.opening()
        self.reclaim()
        self.scan(4)
        self.scan(4, seconds=40)
        self.assertEqual(self.row()['stage'], 'watching')
        self.scan(76)
        self.assertEqual(self.row()['reason'], 'entry_window_ended')
        self.scan(77)
        self.assertNotIn('trigger_at', self.row())

    def test_retest_must_precede_the_reclaim_in_consecutive_bars_and_stay_near_level(self):
        self.opening()
        self.scan(1)
        self.add(2, 514, 513.25, low=513)
        self.add(4, 513.3, 515)
        self.scan(5)
        self.assertEqual(self.row()['stage'], 'watching')
        self.add(5, 514, 513.25, low=513)
        self.add(6, 514, 520)
        self.scan(7)
        self.assertEqual(self.row()['stage'], 'watching')
        self.add(7, 510, 511)
        self.scan(8)
        self.assertEqual(self.row()['reason'], 'lost_breakout_level')

    def test_entry_bar_is_not_substituted_or_backfilled(self):
        self.triggered()
        self.add(6, 515, 516)
        self.scan(7)
        self.assertEqual(self.row()['stage'], 'triggered')
        self.scan(8)
        self.assertEqual(self.row()['reason'], 'entry_bar_unavailable_on_time')
        self.add(5, 515, 516)
        self.scan(9)
        self.assertNotIn('entry_price', self.row())

    def test_open_beyond_the_no_chase_limit_is_rejected(self):
        self.triggered()
        self.add(5, 521, 522)
        self.scan(6)
        self.assertEqual(self.row()['reason'], 'next_open_outside_entry_range')
        self.assertNotIn('entry_price', self.row())

    def test_missing_mark_expires_without_using_a_later_price(self):
        self.triggered()
        self.add(5, 515, 516)
        self.scan(6)
        self.add(20, 520, 521)
        self.scan(23)
        self.assertEqual(self.row()['returns']['15'], {'status': 'mark_unavailable_on_time'})
        self.add(19, 519, 529)
        self.scan(24)
        self.assertEqual(self.row()['returns']['15'], {'status': 'mark_unavailable_on_time'})

    def test_feed_change_does_not_mix_observations(self):
        self.triggered()
        self.config.ALPACA_DATA_FEED = 'sip'
        self.shadow = GapRetestShadow(self.config, self.provider, clock=lambda: self.now)
        self.add(5, 515, 516)
        self.scan(6)
        self.assertEqual(self.row()['reason'], 'market_data_feed_changed')
        self.assertEqual(self.row()['feed'], 'iex')

    def test_prebreakout_reclaim_records_a_forward_early_exit_and_both_comparisons(self):
        self.prebreakout_entry()
        self.assertEqual(self.row()['version'], PREBREAKOUT)
        self.assertGreaterEqual(self.row()['trigger_reward_risk'], 2)
        self.add(21, 315, 314.25)
        self.scan(22)
        self.assertEqual(self.row()['early_exit']['status'], 'watching')
        self.add(22, 314.25, 314.20)
        self.scan(23)
        self.assertEqual(self.row()['early_exit']['status'], 'triggered')
        self.add(23, 314.20, 314.15)
        self.add(24, 314.10, 313.00)
        self.scan(24)
        self.assertEqual(self.row()['early_exit']['status'], 'triggered')
        self.scan(25)
        early = self.row()['early_exit']
        self.assertEqual(early['status'], 'measured')
        self.assertEqual(early['exit_price'], 314.10)
        self.assertGreater(early['exit_at'], early['trigger_at'])
        self.add(34, 320, 321)
        self.add(79, 310, 309)
        self.scan(35)
        self.scan(80)
        marks = self.row()['returns']
        self.assertEqual(self.row()['stage'], 'complete')
        self.assertLess(marks['15']['early_exit_delta_pct'], 0)
        self.assertGreater(marks['60']['early_exit_delta_pct'], 0)
        self.assertEqual(len(self.shadow.status(version=PREBREAKOUT)['observations']), 1)

    def test_prebreakout_requires_a_later_live_reclaim_and_enough_room_after_costs(self):
        self.version = PREBREAKOUT
        self.prebreakout_reclaim()
        self.reference['PANW'].update(prior_close=300, resistance20=329.88)
        self.scan(19)
        self.scan(19, seconds=40)
        self.assertEqual(self.row()['stage'], 'watching')
        self.add(21, 319, 321)
        self.add(22, 321, 319)
        self.add(23, 319.50, 326)
        self.scan(24)
        self.assertEqual(self.row()['stage'], 'watching')

    def test_prebreakout_rechecks_reward_at_the_exact_next_open(self):
        self.prebreakout_candidate()
        self.prebreakout_reclaim()
        self.scan(19)
        self.add(20, 319, 319)
        self.scan(21)
        self.assertEqual(self.row()['reason'], 'next_open_outside_entry_range')

    def test_only_newly_committed_prebreakout_trigger_is_passed_to_research(self):
        self.prebreakout_candidate()
        self.prebreakout_reclaim()

        result = self.scan(19)

        trigger, = result['early_entry_setups']
        self.assertEqual(trigger, self.row())
        self.assertEqual(trigger['version'], PREBREAKOUT)
        self.assertEqual(trigger['stage'], 'triggered')
        self.assertEqual(self.scan(19, seconds=20)['early_entry_setups'], [])
        self.assertEqual(self.active.read_bytes(), b'paper portfolio')

    def test_shadow_lanes_share_one_fetch_and_keep_separate_evidence(self):
        self.opening()
        self.scan(1)
        self.add(14, 513, 512.50)
        self.scan(15)
        self.assertEqual(self.provider.get_research_bars.call_count, 2)
        self.assertEqual(self.provider.get_research_bars.call_args.args[0], ['PANW'])
        self.assertEqual(len(self.shadow.status()['observations']), 2)
        self.assertEqual(len(self.shadow.status(version=PREBREAKOUT)['observations']), 1)

    def test_prebreakout_requires_two_fresh_closes_and_no_earlier_stop_touch(self):
        self.prebreakout_entry()
        self.add(21, 315, 314.20, low=313)
        self.add(22, 314.20, 314.21)
        self.scan(23)
        self.assertEqual(self.row()['early_exit']['status'], 'initial_stop_touched')
        self.assertNotIn('expected_exit_at', self.row()['early_exit'])

    def test_prebreakout_missing_minute_invalidates_stop_attribution(self):
        self.prebreakout_entry()
        self.add(22, 315, 314.20)
        self.add(23, 314.20, 314.21)
        self.scan(24)
        self.assertEqual(self.row()['early_exit']['reason'], 'missing_stop_evidence')
        self.assertNotIn('expected_exit_at', self.row()['early_exit'])

    def test_rally_moves_beyond_opening_with_a_fresh_base_and_forward_marks(self):
        self.rally_candidate()
        self.assertAlmostEqual(self.row()['candidate_gain_pct'], 5.8)
        self.rally_base()
        self.scan(102)
        self.assertEqual(self.row()['detection_control']['entry_price'], 105.80)
        self.scan(107)
        self.assertEqual(self.row()['stage'], 'triggered')
        self.assertGreater(self.row()['reward_benchmark'], self.row()['trigger_price'])
        self.assertGreaterEqual(self.row()['trigger_reward_risk'], 2)
        self.add(107, 106.10, 106.12)
        self.add(108, 106.18, 106.50)
        self.scan(108)
        self.assertEqual(self.row()['stage'], 'triggered')
        self.scan(109, watch={})
        self.assertEqual(self.row()['entry_price'], 106.18)
        self.add(122, 108, 109)
        self.scan(123, watch={})
        mark = self.row()['returns']['15']
        self.assertGreater(mark['net_return_pct'], 0)
        pair = mark['paired_detection_comparison']
        self.assertAlmostEqual(pair['detection_net_return_pct'], (109 * .9995 / (105.80 * 1.0005) - 1) * 100)
        self.assertLess(pair['continuation_delta_pct'], 0)
        self.add(167, 105, 104)
        self.scan(168, watch={})
        mark = self.row()['returns']['60']
        self.assertLess(mark['net_return_pct'], 0)
        self.assertEqual(mark['paired_detection_comparison']['status'], 'measured')
        self.assertEqual(self.row()['stage'], 'complete')

    def test_rally_detection_control_does_not_backfill_late_open(self):
        self.rally_candidate()
        self.scan(105)
        self.assertEqual(self.row()['detection_control']['status'], 'unavailable')
        self.rally_base()
        self.scan(107)
        self.assertEqual(self.row()['stage'], 'triggered')
        self.add(108, 106.18, 106.50)
        self.scan(109)
        self.add(122, 108, 109)
        self.scan(123)
        self.assertEqual(self.row()['returns']['15']['paired_detection_comparison'], {'status': 'unavailable'})

    def test_rally_skips_a_chased_open(self):
        self.rally_candidate()
        self.rally_base()
        self.scan(107)
        self.add(108, 107, 107.50)
        self.scan(109)
        self.assertEqual(self.row()['reason'], 'next_open_outside_entry_range')

    def test_registered_rally_takes_priority_over_new_references(self):
        self.rally_candidate()
        self.rally_base()
        new_candidates = {f'W{number}': self.reference['PANW'] for number in range(40)}
        self.scan(107, watch=new_candidates)
        self.assertEqual(self.row()['stage'], 'triggered')
        symbols = self.provider.get_research_bars.call_args.args[0]
        self.assertEqual(len(symbols), 40)
        self.assertEqual(symbols[0], 'PANW')

    def test_rally_needs_a_complete_live_base_and_does_not_replay_late_data(self):
        self.rally_candidate()
        self.rally_base(skip=103)
        self.scan(107)
        self.assertNotIn('trigger_at', self.row())
        self.add(103, 105.65, 105.78, 105.58, 105.92)
        self.scan(109)
        self.assertEqual(self.row()['stage'], 'watching')

    def test_rally_closes_entry_window_with_time_for_sixty_minute_mark(self):
        self.rally_candidate()
        self.scan(331)
        self.assertEqual(self.row()['reason'], 'entry_window_ended')
        query = self.provider.get_research_bars.call_args.args
        self.assertEqual((query[3] - query[2]).total_seconds(), 5 * 60)

    def test_source_delay_is_applied_before_trigger_is_saved(self):
        self.opening()
        self.scan(1)
        self.reclaim()

        def delayed(*args, **kwargs):
            self.now += timedelta(seconds=20)
            return {'PANW': self.bars}

        self.provider.get_research_bars.side_effect = delayed
        self.scan(4, seconds=40)
        self.assertEqual(self.row()['trigger_at'], (self.open + timedelta(minutes=5)).timestamp())
        self.assertEqual(self.row()['expected_entry_at'], (self.open + timedelta(minutes=6)).timestamp())

    def test_future_and_stale_references_do_not_fetch_data(self):
        self.opening()
        for ref in ('2026-12-30', '2026-12-01'):
            self.reference['PANW']['reference_date'] = ref
            self.assertEqual(self.scan(1)['status'], 'idle')
        self.assertEqual(self.shadow.status()['observations'], [])
        self.provider.get_research_bars.assert_not_called()

    def test_disabled_and_outside_session_do_not_create_database(self):
        self.config.GAP_RETEST_SHADOW_ENABLED = False
        shadow = GapRetestShadow(self.config, self.provider, clock=lambda: self.now)
        self.assertEqual(shadow.scan({}, self.open, self.close)['status'], 'disabled')
        self.assertEqual(shadow.status()['observations'], [])
        self.assertEqual(self.scan(0)['status'], 'outside_session')
        self.assertFalse(self.path.exists())
        self.provider.get_research_bars.assert_not_called()

    def test_rejects_use_of_active_ledger(self):
        self.config.GAP_RETEST_SHADOW_DB_PATH = str(self.active)
        with self.assertRaises(ValueError):
            GapRetestShadow(self.config, self.provider)


if __name__ == '__main__':
    unittest.main()
