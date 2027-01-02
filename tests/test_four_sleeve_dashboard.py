from contextlib import closing
from datetime import date, datetime, timezone
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import app
from config import Config
from four_sleeve_paper import new_state


class FourSleeveDashboardTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / 'four.db'
        self.config = SimpleNamespace(**{name: getattr(Config, name) for name in dir(Config) if name.isupper()})
        self.config.FOUR_SLEEVE_PAPER_ENABLED = True
        self.config.FOUR_SLEEVE_PAPER_DB_PATH = str(self.path)
        self.config.FOUR_SLEEVE_PAPER_START_DATE = '2027-01-04'
        patcher = patch.object(app, 'Config', return_value=self.config)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = app.app.test_client()

    def test_active_view_counts_only_four_sleeves_and_keeps_saved_daily_marks(self):
        start = date.fromisoformat('2027-01-04')
        now = datetime(2027, 1, 4, 21, 30, tzinfo=timezone.utc)
        state = new_state(start, now)
        state['plans'].append({'signal_date': '2026-12-31', 'execution_date': str(start), 'target_weights': {'SGOV': 1.0}})
        state['marks'].append({'date': str(start), 'marked_at': now.isoformat(), 'recorded_at': now.isoformat(),
                               'books': {name: {'equity': 12510}
                                         for name in ('vti', 'dividends', 'rotation', 'treasury')}})
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('CREATE TABLE four_sleeve_paper (id INTEGER PRIMARY KEY, state_json TEXT NOT NULL)')
            db.execute('INSERT INTO four_sleeve_paper VALUES (1, ?)', (json.dumps(state),))
        original = self.path.read_bytes()
        response = self.client.get('/api/four-sleeve-paper')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers['Cache-Control'], 'no-store, max-age=0')
        data = response.get_json()
        self.assertEqual(data['initial_capital'], 50000)
        self.assertEqual(data['equity'], 50040)
        self.assertEqual(data['allocations']['rotation'], {'SGOV': 1.0})
        self.assertTrue(data['read_only'])
        legacy = {'portfolios': {'trading': {'equity': 99000}}, 'quotes': [{'symbol': 'SPY'}],
                  'market': {'is_open': False}, 'history': {'points': [{'trading_equity': 99000}]}}
        with patch('live_dashboard.LiveDashboardService.status', return_value=legacy):
            live = self.client.get('/api/market/live?window=1W').get_json()
        self.assertEqual(live['portfolios'], {})
        self.assertEqual(live['quotes'], [{'symbol': 'SPY'}])
        self.assertEqual(live['four_sleeve_paper']['equity'], 50040)
        self.assertEqual(live['history']['points'], [{'observed_at': now.isoformat(), 'combined_equity': 50040}])
        self.assertEqual(self.path.read_bytes(), original)

    def test_dashboard_hides_old_totals_and_legacy_controls(self):
        html = self.client.get('/').get_data(as_text=True)
        self.assertIn('Four paper sleeves', html)
        self.assertIn('Archived swing ledger', html)
        self.assertIn('Archived dividend ledger', html)
        self.assertNotIn('id="live-trading-value"', html)
        self.assertNotIn('id="live-dividend-value"', html)
        self.assertNotIn('onclick="scanEntryAlerts()"', html)
        self.assertNotIn('onclick="sendTopRecommendations()"', html)

    def test_missing_read_only_ledger_and_archived_mutations_are_safe(self):
        response = self.client.get('/api/four-sleeve-paper')
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.get_json()['status'], 'unavailable')
        self.assertFalse(self.path.exists())
        with patch('swing_runner.SwingCampaignMonitor') as monitor:
            for path in ('/api/campaign/scan', '/api/dividends/paper-trade', '/api/dividends/payments/process',
                         '/api/recommendations/entry-alerts/scan', '/api/trade'):
                with self.subTest(path=path):
                    self.assertEqual(self.client.post(path, json={}).status_code, 409)
        monitor.assert_not_called()


if __name__ == '__main__':
    unittest.main()
