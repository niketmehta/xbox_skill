from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from dividend_portfolio import DividendPortfolio


NOW = datetime(2026, 12, 31, 15, tzinfo=timezone.utc)
ACTION_URL = 'https://data.alpaca.markets/v1/corporate-actions?ids=133949c5-bac2-441b-b301-5818e48d798c'
SPONSOR_URL = 'https://www.schwabassetmanagement.com/products/schd#distributions'


class DividendFundPortfolioTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'dividend.db'

    def book(self, profile='etf_60_40'):
        return DividendPortfolio(self.path, config=SimpleNamespace(DIVIDEND_ALLOCATION_PROFILE=profile),
                                 clock=lambda: NOW)

    @staticmethod
    def buy(book, symbol, quantity, now=NOW):
        return book.record_paper_buy(symbol, quantity, 100, now, 'observed test quote', now=now)

    def test_frozen_60_40_weights_include_costs_and_exclude_stocks(self):
        book = self.book()
        self.assertEqual(book.status()['allocation_weights'], {'SCHD': .60, 'DGRO': .40})
        self.assertFalse(book.status()['rotation_policy']['enabled'])
        with self.assertRaisesRegex(ValueError, 'approved SCHD/DGRO'):
            self.buy(book, 'O', 1)
        with self.assertRaisesRegex(ValueError, 'target weight'):
            self.buy(book, 'SCHD', 150)
        self.buy(book, 'SCHD', 149)
        with self.assertRaisesRegex(ValueError, 'target weight'):
            self.buy(book, 'DGRO', 100)
        status = self.buy(book, 'DGRO', 99)
        self.assertAlmostEqual(status['cash'], 187.60)
        self.assertAlmostEqual(status['total_pnl'], -12.40)
        with self.assertRaisesRegex(ValueError, 'policy is frozen'):
            self.book('stocks')
        self.assertAlmostEqual(self.book().status()['cash'], status['cash'])

    def test_stock_book_cannot_be_reopened_as_fund_book(self):
        self.book('stocks')
        with self.assertRaisesRegex(ValueError, 'policy is frozen'):
            self.book()

    def test_current_marks_and_drawdown_gate_apply_before_new_fund_buy(self):
        book = self.book()
        self.buy(book, 'SCHD', 149)
        later = NOW + timedelta(minutes=6)
        with self.assertRaisesRegex(ValueError, 'Current holding prices'):
            self.buy(book, 'DGRO', 99, now=later)
        book.mark_positions({'SCHD': {'price': 80, 'observed_at': later, 'source': 'observed test quote'}}, now=later)
        with self.assertRaisesRegex(ValueError, 'drawdown limit'):
            self.buy(book, 'DGRO', 99, now=later)

    def test_verified_receipt_retry_and_later_sponsor_classification(self):
        book = self.book()
        self.buy(book, 'SCHD', 100)
        later = NOW + timedelta(days=5)
        evidence = dict(symbol='SCHD', amount_per_share=.28, ex_date='2027-01-04', pay_date='2027-01-05')
        book.record_dividend(**evidence, declared_at=later, source_url=ACTION_URL,
                             source_kind='alpaca_corporate_action', now=later)
        recheck = later + timedelta(minutes=1)
        result = book.record_dividend(**evidence, declared_at=recheck, source_url=ACTION_URL,
                                      source_kind='alpaca_corporate_action', now=recheck)
        self.assertEqual(len(result['payment_calendar']), 1)
        self.assertEqual(result['payment_calendar'][0]['declared_at'], later.isoformat())
        self.assertEqual(book.process_payments(recheck)['dividends_received'], 28)
        classified = book.record_dividend(**evidence, declared_at=recheck, source_url=SPONSOR_URL,
                                          source_kind='sponsor_distribution_history', tax_character='dividend',
                                          payments_per_year=4, now=recheck)
        self.assertEqual(classified['classified_dividend_income'], 28)
        self.assertEqual(book.process_payments(recheck)['new_payments'], [])
        self.assertEqual(book.status(recheck)['dividends_received'], 28)

    def test_receipt_sources_do_not_accept_unreviewed_urls(self):
        book = self.book()
        evidence = dict(symbol='SCHD', amount_per_share=.28, ex_date='2026-12-14', pay_date='2026-12-16',
                        declared_at=NOW, now=NOW)
        for source_kind in ('alpaca_corporate_action', 'sponsor_distribution_history'):
            with self.subTest(source_kind=source_kind), self.assertRaises(ValueError):
                book.record_dividend(**evidence, source_kind=source_kind,
                                     source_url='https://example.org/v1/corporate-actions?ids=invalid')


if __name__ == '__main__':
    unittest.main()
