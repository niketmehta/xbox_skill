"""Restart-safe research leases and exact-batch owner activity dispatch."""

from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from swing_campaign import SwingCampaign
from swing_runner import (SwingCampaignMonitor, _lease_owner,
                          _lease_owner_is_dead, _process_state)


NOW = datetime(2026, 12, 29, 17, tzinfo=timezone.utc)


class SwingMonitorResilienceTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.config = SimpleNamespace(SWING_CAMPAIGN_ENABLED=True, OPENCLAW_ENABLED=False,
            SWING_CAMPAIGN_START_DATE='2026-12-21', SWING_CAMPAIGN_RESEARCH_MINUTES=60,
            TOP_RECOMMENDATIONS_UNIVERSE_SIZE=100)
        self.campaign = SwingCampaign(self.root/'trading.db', self.config, clock=lambda: NOW)
        self.config.SWING_CAMPAIGN_DB_PATH = str(self.campaign.db_path)
        self.research_path = self.root/'research.db'
        with closing(sqlite3.connect(self.research_path)) as conn, conn:
            conn.execute('CREATE TABLE recommendation_runs(run_id TEXT PRIMARY KEY,generated_at TEXT,payload_json TEXT)')
        self.engine = SimpleNamespace(db_path=self.research_path)
        self.agent = SimpleNamespace(recommendation_engine=self.engine, data_provider=Mock())
        self.monitor = SwingCampaignMonitor(self.config, self.campaign, self.agent, clock=lambda: NOW)

    def save_research(self, key, age=5, horizon='WEEK', count=20, stamp=None):
        generated = stamp or (NOW-timedelta(minutes=age)).isoformat()
        payload = {'run_id': key, 'generated_at': generated, 'horizon': horizon,
                   'universe': ['S'+str(index) for index in range(count)],
                   'recommendations': [], 'candidate_snapshot': []}
        with closing(sqlite3.connect(self.research_path)) as conn, conn:
            conn.execute('INSERT INTO recommendation_runs VALUES(?,?,?)',
                         (key, generated, json.dumps(payload)))
        return payload

    def set_lease(self, table, owner, expires=NOW+timedelta(hours=6)):
        with closing(sqlite3.connect(self.campaign.db_path)) as conn, conn:
            conn.execute('INSERT OR REPLACE INTO '+table+' VALUES(1,?,?)', (owner, expires.isoformat()))

    def lease(self, table):
        with closing(sqlite3.connect(self.campaign.db_path)) as conn:
            return conn.execute('SELECT owner FROM '+table+' WHERE id=1').fetchone()

    def killed_owner(self):
        child = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        try:
            owner = _lease_owner(child.pid)
            self.assertTrue(_process_state(child.pid)['alive'])
        finally:
            child.terminate()
            child.wait(timeout=10)
            child.stdin.close()
        self.assertTrue(_lease_owner_is_dead(owner))
        return owner

    def test_single_pair_or_month_requests_do_not_postpone_stale_broad_week_research(self):
        self.save_research('old-broad', age=90)
        self.save_research('one-stock', count=1)
        self.save_research('two-stocks', count=2)
        self.save_research('month-broad', horizon='MONTH')
        self.assertTrue(self.monitor._research_due(NOW))
        self.save_research('fresh-broad', age=1)
        self.assertFalse(self.monitor._research_due(NOW))

    def test_broad_clock_ignores_future_naive_and_bad_rows(self):
        self.save_research('future', stamp=(NOW+timedelta(minutes=5)).isoformat())
        self.save_research('naive', stamp=NOW.replace(tzinfo=None).isoformat())
        self.save_research('bad-payload', stamp=NOW.isoformat())
        with closing(sqlite3.connect(self.research_path)) as conn, conn:
            conn.execute("UPDATE recommendation_runs SET payload_json='{}' WHERE run_id='bad-payload'")
        self.assertTrue(self.monitor._research_due(NOW))

    def test_smaller_configured_universe_is_supported_and_threshold_boundary_is_due(self):
        self.config.TOP_RECOMMENDATIONS_UNIVERSE_SIZE = 3
        self.save_research('small', count=3, age=59)
        self.assertFalse(self.monitor._research_due(NOW))
        self.assertTrue(self.monitor._research_due(NOW+timedelta(minutes=1)))

    def test_inconsistent_batch_metadata_or_invalid_symbols_cannot_defer_research(self):
        for key, changes in (
            ('wrong-id', {'run_id': 'different'}),
            ('wrong-time', {'generated_at': (NOW-timedelta(hours=3)).isoformat()}),
            ('invalid-universe', {'universe': ['<invalid'+str(index)+'>' for index in range(20)]}),
        ):
            payload = self.save_research(key)
            payload.update(changes)
            with closing(sqlite3.connect(self.research_path)) as conn, conn:
                conn.execute('UPDATE recommendation_runs SET payload_json=? WHERE run_id=?',
                             (json.dumps(payload), key))
        self.assertTrue(self.monitor._research_due(NOW))

    def test_killed_scan_owner_recovers_before_lease_expiry(self):
        self.set_lease('campaign_scan_lock', self.killed_owner())
        with patch.object(self.monitor, '_session_open', return_value=False):
            result = self.monitor.scan(deliver=False)
        self.assertEqual(result['scan_skipped'], 'outside confirmed exchange session')
        self.assertIsNone(self.lease('campaign_scan_lock'))
        self.assertEqual(self.campaign.status(NOW)['cash'], 25000)

    def test_killed_research_owner_recovers_and_releases_its_own_lease(self):
        self.set_lease('campaign_research_lock', self.killed_owner())
        with patch.object(self.monitor, '_refresh_research') as refresh:
            self.monitor._start_research()
            self.monitor.research_thread.join(timeout=5)
        refresh.assert_called_once_with()
        self.assertFalse(self.monitor.research_thread.is_alive())
        self.assertIsNone(self.lease('campaign_research_lock'))

    def test_live_foreign_process_unknown_and_legacy_unexpired_leases_are_not_stolen(self):
        current = _lease_owner()
        foreign = json.loads(current); foreign['host'] += '-different-host'
        unknown = json.loads(current); unknown['started'] = None
        for owner in (current, json.dumps(foreign), 'legacy-uuid-owner'):
            for table in ('campaign_scan_lock', 'campaign_research_lock'):
                with self.subTest(owner=owner, table=table):
                    self.set_lease(table, owner)
                    self.assertIsNone(self.monitor._acquire_lease(table, NOW, timedelta(minutes=30)))
                    self.assertEqual(self.lease(table)[0], owner)
        with patch('swing_runner._process_state', return_value={'alive': None, 'started': None}):
            self.assertFalse(_lease_owner_is_dead(json.dumps(unknown)))

    def test_reused_pid_or_old_boot_can_recover_but_current_identity_cannot(self):
        current = json.loads(_lease_owner())
        self.assertFalse(_lease_owner_is_dead(json.dumps(current)))
        old = {**current, 'started': 'old-process-start'}
        with patch('swing_runner._process_state', return_value={'alive': True, 'started': 'new-process-start'}):
            self.assertTrue(_lease_owner_is_dead(json.dumps(old)))
        with patch('swing_runner._boot_identity', return_value='new-boot'):
            self.assertTrue(_lease_owner_is_dead(json.dumps({**current, 'boot': 'previous-boot'})))

    def test_expired_legacy_lease_can_renew_and_wrong_owner_cannot_release_new_lease(self):
        self.set_lease('campaign_scan_lock', 'old', NOW-timedelta(seconds=1))
        owner = self.monitor._acquire_lease('campaign_scan_lock', NOW, timedelta(minutes=30))
        self.assertIsNotNone(owner)
        self.monitor._release_lease('campaign_scan_lock', 'old')
        self.assertEqual(self.lease('campaign_scan_lock')[0], owner)
        self.monitor._release_lease('campaign_scan_lock', owner)
        self.assertIsNone(self.lease('campaign_scan_lock'))

    def test_notification_transport_runs_after_the_scan_lease_is_released(self):
        def deliver():
            self.assertIsNone(self.lease('campaign_scan_lock'))
        with patch.object(self.monitor, '_session_open', return_value=False), \
                patch.object(self.monitor, '_deliver_pending', side_effect=deliver) as delivery:
            self.monitor.scan()
        delivery.assert_called_once_with()

    def test_background_queue_is_exact_batch_and_never_sends_inline(self):
        payload = self.save_research('hourly-batch')
        self.engine.get_top_recommendations = Mock(return_value=payload)
        execution = {'research_run_id': 'hourly-batch', 'positions': [], 'paper_decisions': []}
        with patch('stock_screener.StockScreener') as screener, \
                patch.object(self.monitor, 'scan', return_value=execution) as scan, \
                patch.object(self.monitor, '_deliver_pending') as delivery, \
                patch('paper_updates.queue_research', return_value={'queued': True}) as queue:
            screener.return_value.get_smart_watchlist.return_value = ['ABC', 'XYZ']
            result = self.monitor._refresh_research()
        scan.assert_called_once_with(research_run_id='hourly-batch', deliver=False)
        queue.assert_called_once_with(payload, execution, config=self.config, now=NOW)
        delivery.assert_not_called()
        self.assertTrue(result['paper_update']['queued'])

    def test_queue_failure_does_not_discard_the_recorded_execution(self):
        payload = self.save_research('hourly-batch')
        self.engine.get_top_recommendations = Mock(return_value=payload)
        execution = {'research_run_id': 'hourly-batch', 'new_entries': [{'id': 3}], 'cash': 24000}
        with patch('stock_screener.StockScreener') as screener, \
                patch.object(self.monitor, 'scan', return_value=execution), \
                patch('paper_updates.queue_research', side_effect=sqlite3.OperationalError('unavailable')):
            screener.return_value.get_smart_watchlist.return_value = ['ABC', 'XYZ']
            result = self.monitor._refresh_research()
        self.assertEqual(result['new_entries'], execution['new_entries'])
        self.assertEqual(result['cash'], 24000)
        self.assertFalse(result['paper_update']['queued'])

    def test_campaign_receipt_key_is_stable_when_the_transport_supports_it(self):
        self.config.OPENCLAW_ENABLED = True
        signal = {'id': 7, 'created_at': NOW.isoformat(), 'action': 'PAUSE', 'reason': 'Existing risk pause'}
        self.monitor.notifications = SimpleNamespace(supports_delivery_keys=True,
            send_openclaw_whatsapp=Mock(return_value=False))
        with patch.object(self.campaign, 'list_pending_signals', return_value=[signal]):
            self.monitor._deliver_pending()
            self.monitor._deliver_pending()
        calls = self.monitor.notifications.send_openclaw_whatsapp.call_args_list
        self.assertEqual(calls[0].kwargs['delivery_key'], calls[1].kwargs['delivery_key'])
        self.assertTrue(calls[0].kwargs['delivery_key'].startswith('campaign:'))
        self.assertNotIn(str(self.root), calls[0].kwargs['delivery_key'])

    def test_pending_sell_and_pause_receipts_precede_buys_without_discarding_history(self):
        self.config.OPENCLAW_ENABLED = True
        pending = [{'id': key, 'action': action, 'created_at': NOW.isoformat()}
                   for key, action in ((1, 'BUY'), (2, 'SELL'), (3, 'BUY'), (4, 'PAUSE'), (5, 'SELL'))]
        sender = Mock(return_value=True)
        self.monitor.notifications = SimpleNamespace(send_openclaw_whatsapp=sender)
        with patch.object(self.campaign, 'list_pending_signals', return_value=pending), \
                patch.object(self.campaign, 'mark_signal_delivered') as delivered, \
                patch('swing_runner.format_campaign_signal', side_effect=lambda signal: str(signal['id'])):
            self.monitor._deliver_pending()
        self.assertEqual([call.args[0] for call in sender.call_args_list], ['2', '5', '4', '1', '3'])
        self.assertEqual([call.args[0] for call in delivered.call_args_list], [2, 5, 4, 1, 3])
        self.assertEqual([signal['id'] for signal in pending], [1, 2, 3, 4, 5])

    def test_research_failure_queues_one_durable_health_update_and_releases_its_lease(self):
        with patch.object(self.monitor, '_refresh_research', side_effect=RuntimeError('fixture-sensitive-detail')), \
                patch.object(self.monitor, '_deliver_pending') as delivery, \
                self.assertLogs('swing_runner', level='ERROR') as logs:
            for _ in range(2):
                self.monitor._start_research()
                self.monitor.research_thread.join(timeout=5)
                self.assertFalse(self.monitor.research_thread.is_alive())
                self.assertIsNone(self.lease('campaign_research_lock'))
        with closing(sqlite3.connect(self.campaign.db_path)) as conn:
            rows = conn.execute('SELECT kind,body,status FROM paper_research_outbox').fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0][0], rows[0][2]), ('HEALTH', 'PENDING'))
        self.assertIn('coverage incomplete', rows[0][1])
        self.assertNotIn('fixture-sensitive-detail', rows[0][1])
        self.assertNotIn('fixture-sensitive-detail', '\n'.join(logs.output))
        self.assertEqual(self.campaign.status(NOW)['cash'], 25000)
        delivery.assert_not_called()

    def test_failed_health_queue_cannot_keep_a_dead_research_lease(self):
        with patch.object(self.monitor, '_refresh_research', side_effect=RuntimeError('fixture-sensitive-detail')), \
                patch('paper_updates.queue_health', side_effect=sqlite3.OperationalError('fixture-sensitive-queue')), \
                self.assertLogs('swing_runner', level='ERROR') as logs:
            self.monitor._start_research()
            self.monitor.research_thread.join(timeout=5)
        self.assertFalse(self.monitor.research_thread.is_alive())
        self.assertIsNone(self.lease('campaign_research_lock'))
        self.assertIn('Research-health activity could not be queued', '\n'.join(logs.output))
        self.assertNotIn('fixture-sensitive', '\n'.join(logs.output))

    def test_refresh_clock_failure_and_health_queue_failure_leave_protective_scans_running(self):
        scanner = Mock()
        scanner.scan.return_value = self.campaign.status(NOW)
        scanner.last_scan = {}
        with patch('swing_scanner.SwingCampaignScanner', return_value=scanner), \
                patch.object(self.monitor, '_session_open', return_value=True), \
                patch.object(self.monitor, '_research_due', side_effect=RuntimeError('fixture-sensitive-detail')), \
                patch('paper_updates.queue_health', side_effect=sqlite3.OperationalError('fixture-sensitive-queue')), \
                self.assertLogs('swing_runner', level='WARNING') as logs:
            result = self.monitor.scan(deliver=False, refresh_research=True)
        self.assertEqual(scanner.scan.call_count, 2)
        self.assertEqual(scanner.scan.call_args_list[0].kwargs, {'allow_entries': False})
        self.assertIsNone(self.lease('campaign_scan_lock'))
        self.assertEqual(result['cash'], 25000)
        self.assertNotIn('fixture-sensitive', '\n'.join(logs.output))


if __name__ == '__main__':
    unittest.main()
