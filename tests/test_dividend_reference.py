from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from dividend_portfolio import CANDIDATES, TARGET_WEIGHTS, DividendPortfolio
from dividend_reference import load_reference


NOW = datetime(2026, 12, 21, 16, 0, tzinfo=timezone.utc)


class DividendReferenceTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.engine = DividendPortfolio(Path(self.folder.name) / 'dividend.db',
                                        config=SimpleNamespace(), clock=lambda: NOW)

    def buy(self, symbol='O'):
        return self.engine.record_paper_buy(symbol, 10, 100, NOW, 'test fresh quote', now=NOW)

    def rate(self, symbol='O', **changes):
        data = dict(symbol=symbol, amount_per_share=.2745, payments_per_year=12,
                    declared_at='2026-12-08T00:00:00Z',
                    source_url='https://www.realtyincome.com/declared-rate', now=NOW)
        data.update(changes)
        return self.engine.record_regular_rate(**data)

    def test_reviewed_weights_cover_every_candidate_and_total_one(self):
        self.assertEqual(set(TARGET_WEIGHTS), set(CANDIDATES))
        self.assertAlmostEqual(sum(TARGET_WEIGHTS.values()), 1)
        status = self.engine.status(NOW)
        self.assertEqual(status['allocation_weights'], TARGET_WEIGHTS)
        self.assertTrue(all(item['weight_pct'] == 10 for item in status['allocation_plan']))
        self.assertEqual(sum(item['budget'] for item in status['allocation_plan']), 25000)

    def test_snapshot_has_usd_rates_but_never_infers_missing_ex_dates(self):
        reference = load_reference()
        self.assertEqual(reference['as_of'], '2026-12-20')
        self.assertEqual(set(reference['stocks']), set(CANDIDATES))
        for symbol, item in reference['stocks'].items():
            self.assertEqual(item['currency'], 'USD')
            self.assertIn(item['payments_per_year'], {4, 12})
            self.assertGreater(item['regular_amount'], 0)
            self.assertTrue(item['source_url'].startswith('https://'))
            for event in item['events']:
                self.assertTrue(item['ex_date_verified'])
                self.assertLessEqual(event['ex_date'], event['pay_date'])
                self.assertEqual(event['kind'], 'regular')
                self.assertEqual(event['amount_per_share'], item['regular_amount'])
        self.assertEqual(reference['stocks']['O']['events'], [])
        self.assertEqual(reference['stocks']['ADC']['events'], [])
        self.assertEqual(reference['stocks']['VZ']['events'][0]['ex_date'], '2027-01-08')
        self.assertEqual(reference['stocks']['VZ']['events'][0]['pay_date'], '2027-02-01')
        self.assertEqual(len(reference['stocks']['MAIN']['events']), 3)

    def test_mutating_snapshot_does_not_change_a_later_read(self):
        first = load_reference()
        first['stocks']['O']['regular_amount'] = 999
        first['stocks']['MAIN']['events'][0]['ex_date'] = '1900-01-01'
        second = load_reference()
        self.assertEqual(second['stocks']['O']['regular_amount'], .2745)
        self.assertEqual(second['stocks']['MAIN']['events'][0]['ex_date'], '2027-01-08')

    def test_rate_creates_forecast_without_cash_or_receivable(self):
        self.buy()
        result = self.rate()
        self.assertAlmostEqual(result['projected_annual_regular_cash'], 32.94)
        self.assertAlmostEqual(result['projected_monthly_regular_cash'], 2.745)
        self.assertEqual(result['cash_distributions_received'], 0)
        self.assertEqual(result['dividend_receivable'], 0)
        self.assertEqual(result['classified_projected_annual_dividend_income'], 0)
        self.assertEqual(result['missing_classification_symbols'], ['O'])
        self.assertEqual(result['payment_calendar'], [])
        paid = self.engine.process_payments(NOW)
        self.assertEqual(paid['new_payments'], [])
        self.assertEqual(paid['cash'], result['cash'])

    def test_repeated_rate_import_is_idempotent_and_conflicts_are_rejected(self):
        self.buy()
        once = self.rate()
        twice = self.rate()
        self.assertEqual(once['cash'], twice['cash'])
        with self.assertRaisesRegex(ValueError, 'rewritten'):
            self.rate(amount_per_share=2)
        self.assertEqual(self.engine.status(NOW)['projected_annual_regular_cash'], 32.94)

    def test_sourced_suspension_can_zero_forecast_without_fabricating_payment(self):
        self.buy()
        self.rate()
        later = NOW + timedelta(hours=1)
        result = self.rate(amount_per_share=0, declared_at=later, now=later)
        self.assertEqual(result['projected_annual_regular_cash'], 0)
        self.assertEqual(result['dividends_received'], 0)
        self.assertEqual(result['payment_calendar'], [])
        self.assertAlmostEqual(self.engine.status(NOW)['projected_annual_regular_cash'], 32.94)

    def test_latest_source_date_wins_across_forecast_rates_and_actual_events(self):
        self.buy()
        self.engine.record_dividend('O', .25, '2026-12-31', '2027-01-15',
                                    '2026-12-01T00:00:00Z', 'https://www.realtyincome.com/old',
                                    payments_per_year=12, now=NOW)
        self.assertAlmostEqual(self.rate()['projected_annual_regular_cash'], 32.94)
        result = self.engine.record_dividend('O', .28, '2027-01-29', '2027-02-15',
                                             '2026-12-19T00:00:00Z', 'https://www.realtyincome.com/new',
                                             payments_per_year=12, now=NOW)
        self.assertAlmostEqual(result['projected_annual_regular_cash'], 33.6)

    def test_invalid_rates_and_unreviewed_or_spoofed_sources_are_rejected(self):
        invalid = ({'amount_per_share': -1}, {'amount_per_share': float('nan')},
                   {'payments_per_year': 3}, {'declared_at': NOW + timedelta(seconds=1)},
                   {'currency': 'CAD'}, {'tax_character': 'unknown'},
                   {'source_url': 'http://www.realtyincome.com/dividend'},
                   {'source_url': 'https://realtyincome.com.attacker.example/dividend'},
                   {'source_url': 'https://www.mainstcapital.com/dividend'},
                   {'source_url': 'https://user:password@www.realtyincome.com/dividend'})
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.rate(**changes)
        self.assertEqual(self.engine.status(NOW)['cash'], 25000)

    def test_importing_full_reference_does_not_claim_dividend_cash(self):
        reference = load_reference()
        self.buy('MAIN')
        for symbol, item in reference['stocks'].items():
            self.engine.record_regular_rate(symbol, item['regular_amount'], item['payments_per_year'],
                                            item['declared_at'], item['source_url'], now=NOW)
            for event in item['events']:
                self.engine.record_dividend(symbol, **event, now=NOW)
        status = self.engine.status(NOW)
        self.assertAlmostEqual(status['projected_annual_regular_cash'], 32.4)
        self.assertEqual(status['dividend_receivable'], 0)
        self.assertEqual(status['cash_distributions_received'], 0)
        self.assertEqual(len(status['payment_calendar']), 4)
        self.assertEqual(status['missing_rate_symbols'], [])


if __name__ == '__main__':
    unittest.main()
