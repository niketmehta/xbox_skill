from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from four_sleeve_paper import ALLOCATIONS, CAPITAL, MARKET_SYMBOLS, read_paper_status, run_paper


START = date(2027, 1, 4)


class FourSleevePaperTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.path = root / 'four.db'
        self.config = SimpleNamespace(SWING_CAMPAIGN_DB_PATH=root/'archived-swing.db',
                                      DIVIDEND_PORTFOLIO_DB_PATH=root/'archived-dividend.db')
        first, last = date(2026, 5, 1), date(2027, 3, 5)
        days = [first+timedelta(days=offset) for offset in range((last-first).days+1)]
        days = [day for day in days if day.weekday() < 5 and day != date(2027, 1, 1)]
        self.sessions = [{'date': str(day), 'open': '09:30', 'close': '16:00'} for day in days]
        self.bars = {symbol: {day: {'o': 100, 'c': 100} for day in days} for symbol in MARKET_SYMBOLS}
        patched = patch('four_sleeve_paper.read_market', return_value=(self.sessions, self.bars))
        self.market = patched.start()
        self.addCleanup(patched.stop)

    def run_on(self, day, hour=21, minute=30):
        return run_paper(self.path, START, datetime(2027, *day, hour, minute, tzinfo=timezone.utc), self.config)

    def receipts(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute('SELECT execution_date,body,status FROM four_paper_rotation_outbox ORDER BY execution_date').fetchall()

    def test_freezes_next_open_and_buys_four_sleeves_once(self):
        premarket = self.run_on((1, 2))
        self.assertEqual(premarket['status'], 'awaiting_first_close')
        self.assertEqual(premarket['cash'], CAPITAL)
        self.assertEqual(premarket['pending_rebalances'][0]['target_weights'], {'SGOV': 1})
        self.assertEqual(self.receipts(), [])
        self.assertEqual(self.run_on((1, 4), 21, 15)['completed_paper_sessions'], 0)
        completed = self.run_on((1, 4))
        self.assertEqual(set(completed['last_completed']['books']), set(ALLOCATIONS))
        self.assertEqual(completed['completed_paper_sessions'], 1)
        self.assertAlmostEqual(completed['equity'], 50000 / 1.0005)
        self.assertEqual(read_paper_status(self.path, START)['equity_history'], completed['equity_history'])
        self.run_on((1, 4))
        receipts = self.receipts()
        self.assertEqual(len(receipts), 1)
        self.assertIn('BUY SGOV', receipts[0][1])
        self.assertEqual(receipts[0][-1], 'PENDING')

    def test_second_month_queues_both_legs_when_rotation_changes(self):
        self.run_on((1, 4))
        self.bars['GLD'][date(2027, 1, 29)]['c'] = 120
        self.bars['VEA'][date(2027, 1, 29)]['c'] = 118
        end_of_month = self.run_on((1, 29))
        self.assertEqual(end_of_month['pending_rebalances'][-1]['target_weights'], {'GLD': .5, 'VEA': .5})
        feb = self.run_on((2, 1))
        self.assertEqual(set(feb['last_completed']['books']['rotation']['positions']), {'GLD', 'VEA'})
        date_text, body, _ = self.receipts()[-1]
        self.assertEqual(date_text, '2027-02-01')
        self.assertIn('SELL SGOV', body)
        self.assertIn('BUY GLD', body)
        self.assertIn('BUY VEA', body)
        for sleeve in ('vti', 'dividends', 'treasury'):
            self.assertEqual(feb['last_completed']['books'][sleeve]['open_trades'], [])

    def test_unchanged_monthly_targets_do_not_send_another_alert(self):
        self.run_on((1, 4))
        self.run_on((1, 29))
        self.run_on((2, 1))
        self.assertEqual(len(self.receipts()), 1)

    def test_rejects_the_archived_ledger_paths(self):
        now = datetime(2027, 1, 2, 21, 30, tzinfo=timezone.utc)
        with self.assertRaisesRegex(ValueError, 'dedicated paper ledger'):
            run_paper(self.config.SWING_CAMPAIGN_DB_PATH, START, now, self.config)
        self.market.assert_not_called()


if __name__ == '__main__':
    unittest.main()
