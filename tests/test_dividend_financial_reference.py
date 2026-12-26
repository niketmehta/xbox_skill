from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import sqlite3
from contextlib import closing
from types import SimpleNamespace
import unittest

from dividend_financial_reference import seed_partial_financial_reviews


class PartialFinancialReferenceTests(unittest.TestCase):
    def test_real_partial_numbers_never_become_a_buy_approval_or_refresh_their_review_date(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = Path(folder)/'income.db'
            now = datetime(2026, 12, 26, 12, tzinfo=timezone.utc)
            result = seed_partial_financial_reviews(path, config=SimpleNamespace(), now=now)
            self.assertFalse(result['O']['eligible'])
            self.assertFalse(result['MAIN']['eligible'])
            self.assertAlmostEqual(result['O']['metrics']['coverage_ratio'], 1.12/.813, places=6)
            with closing(sqlite3.connect(path)) as conn:
                original = conn.execute('SELECT * FROM dividend_safety_reviews ORDER BY id').fetchall()
            seed_partial_financial_reviews(path, config=SimpleNamespace(), now=datetime(2026, 12, 28, 12, tzinfo=timezone.utc))
            with closing(sqlite3.connect(path)) as conn:
                self.assertEqual(original, conn.execute('SELECT * FROM dividend_safety_reviews ORDER BY id').fetchall())


if __name__ == '__main__':
    unittest.main()
