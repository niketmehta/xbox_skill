from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from dividend_safety import DividendSafetyStore


NOW = datetime(2026, 12, 26, 12, tzinfo=timezone.utc)


def review(symbol='JNJ', **changes):
    method = 'affo' if symbol in {'O', 'ADC'} else 'nii' if symbol in {'MAIN', 'ARCC'} else 'fcf'
    source = 'https://www.sec.gov/Archives/edgar/data/test/company-report.htm'
    data = {
        'period_start': '2026-01-01', 'period_end': '2026-09-30',
        'published_at': '2026-10-28T12:00:00Z', 'reviewed_at': '2026-12-25T12:00:00Z',
        'source_url': source,
        'coverage': {'method': method, 'numerator': 130, 'regular_dividends': 100,
                     'unit': 'USD', 'period_start': '2026-01-01', 'period_end': '2026-09-30'},
        'debt': {'metric': DividendSafetyStore.expected_debt_metric(symbol),
                 'value': 1 if method == 'nii' else 3, 'as_of': '2026-09-30'},
        'valuation': {'acceptable': True, 'basis': 'Analyst reviewed the current valuation against sourced financial results',
                      'observed_at': '2026-12-25T12:00:00Z', 'source_url': source},
        'dividend_history': {'cut_or_suspension': False, 'lookback_start': '2025-12-25',
                             'lookback_end': '2026-12-25', 'reviewed_at': '2026-12-25T12:00:00Z',
                             'source_url': source},
    }
    data.update(changes)
    return data


class DividendSafetyTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / 'income.db'
        self.store = DividendSafetyStore(self.path, config=SimpleNamespace())

    def test_missing_review_never_defaults_to_pass_or_sell(self):
        result = self.store.evaluate('JNJ', NOW)
        self.assertEqual(result['status'], 'UNKNOWN')
        self.assertFalse(result['eligible'])
        self.assertFalse(result['automatic_sell'])
        self.assertIn('No sourced', result['reasons'][0])

    def test_reviewed_complete_evidence_passes_without_mutating_input(self):
        supplied = review()
        previous = deepcopy(supplied)
        result = self.store.record_review('JNJ', supplied, NOW)
        self.assertEqual(result['status'], 'PASS')
        self.assertTrue(result['eligible'])
        self.assertEqual(result['metrics']['coverage_ratio'], 1.3)
        self.assertEqual(supplied, previous)
        self.assertFalse(result['automatic_sell'])

    def test_business_types_require_distinct_coverage_and_debt_metrics(self):
        for symbol in ('O', 'ADC', 'MAIN', 'ARCC', 'JNJ'):
            with self.subTest(symbol=symbol):
                result = self.store.record_review(symbol, review(symbol), NOW)
                self.assertTrue(result['eligible'], result)
        bad = review('O')
        bad['coverage']['method'] = 'fcf'
        result = self.store.record_review('O', bad, NOW + timedelta(seconds=1))
        self.assertEqual(result['status'], 'UNKNOWN')
        self.assertIn('AFFO', ' '.join(result['reasons']))
        bad = review('MAIN')
        bad['debt']['metric'] = 'net_debt_to_ebitda'
        result = self.store.record_review('MAIN', bad, NOW + timedelta(seconds=1))
        self.assertFalse(result['eligible'])

    def test_uncertain_or_mismatched_periods_cannot_manufacture_coverage(self):
        for changes in ({'unit': 'USD_millions'}, {'period_start': '2026-07-01'},
                        {'period_end': '2026-06-30'}, {'regular_dividends': 0}):
            with self.subTest(changes=changes):
                supplied = review()
                supplied['coverage'].update(changes)
                result = self.store.record_review('JNJ', supplied, NOW)
                self.assertEqual(result['status'], 'UNKNOWN')
                self.assertFalse(result['eligible'])

    def test_cut_or_uncovered_dividends_block_even_when_other_evidence_missing(self):
        supplied = review()
        supplied['dividend_history']['cut_or_suspension'] = True
        del supplied['valuation']
        self.assertEqual(self.store.record_review('JNJ', supplied, NOW)['status'], 'BLOCKED')
        for funding in (-10, 0, 99):
            with self.subTest(funding=funding):
                supplied = review()
                supplied['coverage']['numerator'] = funding
                result = self.store.record_review('JNJ', supplied, NOW + timedelta(seconds=1))
                self.assertEqual(result['status'], 'BLOCKED')
                self.assertFalse(result['automatic_sell'])

    def test_marginal_coverage_high_debt_or_bad_valuation_require_review(self):
        cases = []
        supplied = review()
        supplied['coverage']['numerator'] = 110
        cases.append(supplied)
        supplied = review()
        supplied['debt']['value'] = 4.1
        cases.append(supplied)
        supplied = review()
        supplied['valuation']['acceptable'] = False
        cases.append(supplied)
        supplied = review()
        supplied['debt']['value'] = -1
        cases.append(supplied)
        for data in cases:
            with self.subTest(data=data):
                result = self.store.record_review('JNJ', data, NOW)
                self.assertEqual(result['status'], 'REVIEW')
                self.assertFalse(result['eligible'])
        zero_debt = review()
        zero_debt['debt']['value'] = 0
        self.assertTrue(self.store.record_review('JNJ', zero_debt, NOW)['eligible'])

    def test_freshness_expiry_and_new_incomplete_reviews_fail_closed(self):
        self.store.record_review('JNJ', review(), NOW)
        stale = self.store.evaluate('JNJ', NOW + timedelta(days=31))
        self.assertEqual(stale['status'], 'UNKNOWN')
        self.assertIn('stale', ' '.join(stale['reasons']))
        later = self.store.record_review('JNJ', {'reviewed_at': NOW.isoformat()}, NOW + timedelta(seconds=1))
        self.assertEqual(later['status'], 'UNKNOWN')
        with sqlite3.connect(self.path) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM dividend_safety_reviews').fetchone()[0], 2)

    def test_old_financial_period_or_history_window_cannot_pass(self):
        old = review(period_start='2025-01-01', period_end='2025-12-31')
        old['coverage'].update(period_start='2025-01-01', period_end='2025-12-31')
        old['debt']['as_of'] = '2025-12-31'
        result = self.store.record_review('JNJ', old, NOW)
        self.assertEqual(result['status'], 'UNKNOWN')
        short = review()
        short['dividend_history']['lookback_start'] = '2026-01-01'
        result = self.store.record_review('JNJ', short, NOW + timedelta(seconds=1))
        self.assertEqual(result['status'], 'UNKNOWN')

    def test_bad_sources_nonfinite_numbers_future_and_ambiguous_dates_are_rejected(self):
        cases = []
        for url in ('http://www.jnj.com/report', 'https://jnj.com.attacker.example/report',
                    'https://user:secret@www.jnj.com/report', 'https://www.pg.com/report',
                    'https://www.jnj.com/', 'https://www.sec.gov:8443/report'):
            cases.append(review(source_url=url))
        for field in ('published_at', 'reviewed_at'):
            cases.append(review(**{field: (NOW + timedelta(seconds=1)).isoformat()}))
        cases.append(review(published_at='2026-10-28T12:00:00'))
        cases.append(review(period_end='2026-12-27'))
        for number in (True, None, float('nan'), float('inf')):
            supplied = review()
            supplied['coverage']['numerator'] = number
            cases.append(supplied)
        for data in cases:
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.store.record_review('JNJ', data, NOW)
        with sqlite3.connect(self.path) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM dividend_safety_reviews').fetchone()[0], 0)

    def test_repeating_review_is_idempotent_and_older_evaluation_has_no_lookahead(self):
        first = self.store.record_review('JNJ', review(), NOW)
        second = self.store.record_review('JNJ', review(), NOW + timedelta(minutes=1))
        self.assertEqual(first['review_id'], second['review_id'])
        self.assertEqual(self.store.evaluate('JNJ', NOW - timedelta(seconds=1))['status'], 'UNKNOWN')
        with self.assertRaisesRegex(ValueError, 'backdated'):
            self.store.record_review('JNJ', review(), NOW - timedelta(minutes=1))
        with sqlite3.connect(self.path) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM dividend_safety_reviews').fetchone()[0], 1)

    def test_combined_reit_bdc_cap_counts_both_sectors_and_keeps_other_entries_separate(self):
        positions = [{'symbol': symbol, 'market_value': 2500} for symbol in ('O', 'ADC', 'MAIN')]
        result = self.store.allocation_check('ARCC', positions, 2500, 25000)
        self.assertTrue(result['eligible'])
        self.assertEqual(result['proposed_reit_bdc_weight'], .4)
        self.assertFalse(self.store.allocation_check('ARCC', positions, 2501, 25000)['eligible'])
        self.assertTrue(self.store.allocation_check('JNJ', positions, 2500, 25000)['eligible'])
        self.assertEqual(self.store.allocation_check('O', [{'symbol': 'MAIN'}], 2500, 25000)['status'], 'UNKNOWN')

    def test_configured_combined_cap_is_shared_with_the_ledger_policy(self):
        from types import SimpleNamespace
        store = DividendSafetyStore(self.path, config=SimpleNamespace(DIVIDEND_COMBINED_REIT_BDC_CAP_PCT=.30))
        self.assertFalse(store.allocation_check('MAIN', [{'symbol': 'O', 'market_value': 5000}], 2501, 25000)['eligible'])

    def test_safety_storage_does_not_create_financial_positions_or_fill_tables(self):
        self.store.record_review('JNJ', review(), NOW)
        with sqlite3.connect(self.path) as conn:
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertEqual(tables, {'dividend_safety_reviews'})


if __name__ == '__main__':
    unittest.main()
