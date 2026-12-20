from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from dividend_portfolio import CANDIDATES, DividendPortfolio


NOW = datetime(2026, 12, 21, 15, tzinfo=timezone.utc)
EX_DAY = datetime(2026, 12, 22, 15, tzinfo=timezone.utc)
PAY_DAY = datetime(2026, 12, 28, 15, tzinfo=timezone.utc)


class DividendPortfolioTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / 'income.db'

    def engine(self, **values):
        return DividendPortfolio(self.path, config=SimpleNamespace(**values), clock=lambda: NOW)

    def buy(self, engine, symbol='O', quantity=10, price=100, now=NOW, **values):
        return engine.record_paper_buy(symbol, quantity, price, now, 'verified test quote', now=now, **values)

    def declaration(self, engine, symbol='O', amount=1, **values):
        options = dict(ex_date='2026-12-22', pay_date='2026-12-28',
                       declared_at=NOW - timedelta(days=7), source_url='https://issuer.example/dividend',
                       payments_per_year=12, now=NOW)
        options.update(values)
        return engine.record_dividend(symbol, amount, **options)

    def test_independent_cash_and_goal_are_not_projected_profits(self):
        result = self.engine().status(NOW)
        self.assertTrue(result['paper_only'])
        self.assertFalse(result['automatic_purchases'])
        self.assertEqual(result['status'], 'ready_for_review')
        self.assertEqual(result['cash'], 25000)
        self.assertEqual(result['equity'], 25000)
        self.assertEqual(result['required_annual_yield_pct'], 48)
        self.assertEqual(result['projected_monthly_regular_cash'], 0)
        self.assertEqual(result['dividends_received'], 0)
        self.assertEqual(result['total_pnl'], 0)
        self.assertEqual(len(result['allocation_plan']), 10)
        self.assertEqual(sum(item['budget'] for item in result['allocation_plan']), 25000)
        self.assertEqual(sum(item['weight_pct'] for item in result['allocation_plan']), 100)
        six = next(row for row in result['yield_scenarios'] if row['annual_yield_pct'] == 6)
        self.assertEqual(six['monthly_average'], 125)
        self.assertEqual(six['capital_needed_for_goal'], 200000)

    def test_paper_positions_fund_actual_costs_and_restore_across_restarts(self):
        engine = self.engine()
        result = self.buy(engine)
        self.assertAlmostEqual(result['cash'], 23999.5)
        self.assertAlmostEqual(result['total_pnl'], -.5)
        self.assertEqual(result['positions'][0]['quantity'], 10)
        self.assertIsNone(result['projected_monthly_dividends'])
        self.assertEqual(result['missing_rate_symbols'], ['O'])
        self.assertEqual(self.engine().status(NOW)['cash'], result['cash'])
        with self.assertRaisesRegex(ValueError, '10%'):
            self.buy(engine, quantity=15)
        self.assertEqual(len(self.engine().status(NOW)['positions']), 1)

    def test_quote_quantity_and_equity_universe_validation(self):
        engine = self.engine()
        invalid = [dict(symbol='SPY'), dict(quantity=1.5), dict(quantity=True),
                   dict(price=float('nan')), dict(price=0),
                   dict(observed_at=NOW - timedelta(minutes=6)),
                   dict(observed_at=NOW + timedelta(seconds=1)), dict(source='')]
        for changes in invalid:
            args = dict(symbol='O', quantity=10, price=100, observed_at=NOW, source='verified', now=NOW)
            args.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                engine.record_paper_buy(**args)
        self.assertEqual(engine.status(NOW)['cash'], 25000)

    def test_cash_limits_are_atomic_under_concurrent_purchases(self):
        first, second = self.engine(), self.engine()
        def fill(engine, symbol):
            try:
                return self.buy(engine, symbol, quantity=24)
            except ValueError:
                return None
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda args: fill(*args), [(first, 'O'), (second, 'O')]))
        self.assertEqual(sum(result is not None for result in results), 1)
        result = first.status(NOW)
        self.assertEqual(result['positions'][0]['quantity'], 24)
        self.assertAlmostEqual(result['cash'], 22598.8)

    def test_all_candidate_budgets_cannot_overdraw_cash(self):
        engine = self.engine()
        for symbol in CANDIDATES:
            result = self.buy(engine, symbol, quantity=24)
        self.assertGreaterEqual(result['cash'], 0)
        self.assertEqual(len(result['positions']), 10)
        self.assertAlmostEqual(result['cash'], 988)

    def test_market_gains_do_not_authorize_adding_past_stock_limit(self):
        engine = self.engine()
        self.buy(engine, quantity=20)
        later = NOW + timedelta(minutes=1)
        with self.assertRaisesRegex(ValueError, '10%'):
            self.buy(engine, quantity=1, price=150, now=later)

    def test_partial_sale_realizes_costs_without_counting_dividends(self):
        engine = self.engine()
        self.buy(engine)
        later = NOW + timedelta(minutes=1)
        result = engine.record_paper_sell('O', 4, 110, later, 'verified', now=later)
        self.assertEqual(result['positions'][0]['quantity'], 6)
        self.assertAlmostEqual(result['realized_pnl'], 39.58)
        self.assertEqual(result['dividends_received'], 0)
        self.assertAlmostEqual(result['realized_pnl'] + result['unrealized_pnl'], result['total_pnl'])
        with self.assertRaisesRegex(ValueError, 'more shares'):
            engine.record_paper_sell('O', 7, 110, later, 'verified', now=later)

    def test_ex_date_receivable_preserves_equity_then_moves_to_cash(self):
        engine = self.engine()
        initial = self.buy(engine)
        self.declaration(engine, tax_character='dividend')
        result = engine.mark_positions({'O': dict(price=99, observed_at=EX_DAY, source='verified')}, EX_DAY)
        self.assertEqual(result['dividend_receivable'], 10)
        self.assertEqual(result['cash_distributions_received'], 0)
        self.assertAlmostEqual(result['equity'], initial['equity'])
        self.assertAlmostEqual(result['total_pnl'], -.5)
        paid = engine.process_payments(PAY_DAY)
        self.assertEqual(paid['dividend_receivable'], 0)
        self.assertEqual(paid['cash_distributions_received'], 10)
        self.assertEqual(paid['classified_dividend_income'], 10)
        self.assertAlmostEqual(paid['equity'], result['equity'])
        self.assertAlmostEqual(paid['cash'], result['cash'] + 10)

    def test_cash_is_not_credited_before_pay_date_and_credit_is_idempotent(self):
        engine = self.engine()
        self.buy(engine)
        self.declaration(engine)
        early = engine.process_payments(EX_DAY)
        self.assertEqual(early['cash_distributions_received'], 0)
        self.assertEqual(early['new_payments'], [])
        once = engine.process_payments(PAY_DAY)
        twice = self.engine().process_payments(PAY_DAY)
        self.assertEqual(once['cash_distributions_received'], 10)
        self.assertEqual(twice['cash'], once['cash'])
        self.assertEqual(twice['new_payments'], [])

    def test_ex_date_purchase_has_no_entitlement(self):
        engine = self.engine()
        self.declaration(engine)
        self.buy(engine, now=EX_DAY)
        result = engine.process_payments(PAY_DAY)
        self.assertEqual(result['dividends_received'], 0)
        self.assertEqual(result['new_payments'], [])

    def test_sold_after_ex_date_still_receives_the_earned_distribution(self):
        engine = self.engine()
        self.buy(engine)
        self.declaration(engine)
        sold = engine.record_paper_sell('O', 10, 99, EX_DAY, 'verified', now=EX_DAY)
        self.assertFalse(sold['positions'])
        self.assertEqual(sold['dividend_receivable'], 10)
        result = engine.process_payments(PAY_DAY)
        self.assertEqual(result['dividends_received'], 10)
        self.assertEqual(result['new_payments'][0]['quantity'], 10)

    def test_sold_before_ex_date_has_no_entitlement(self):
        engine = self.engine()
        self.buy(engine)
        self.declaration(engine)
        later = NOW + timedelta(minutes=1)
        engine.record_paper_sell('O', 10, 100, later, 'verified', now=later)
        result = engine.process_payments(PAY_DAY)
        self.assertEqual(result['dividends_received'], 0)

    def test_supplemental_cash_is_not_annualized_into_regular_income(self):
        engine = self.engine()
        self.buy(engine)
        regular = self.declaration(engine, amount=.25)
        supplemental = self.declaration(engine, amount=1, kind='supplemental', payments_per_year=None)
        self.assertEqual(regular['projected_annual_regular_cash'], 30)
        self.assertEqual(supplemental['projected_annual_regular_cash'], 30)
        paid = engine.process_payments(PAY_DAY)
        self.assertEqual(paid['cash_distributions_received'], 12.5)
        self.assertEqual(paid['classified_dividend_income'], 0)
        self.assertEqual(paid['missing_classification_symbols'], ['O'])

    def test_known_return_of_capital_is_not_classified_income_or_projection(self):
        engine = self.engine()
        self.buy(engine)
        result = self.declaration(engine, tax_character='return_of_capital')
        self.assertEqual(result['excluded_income_symbols'], ['O'])
        self.assertIsNone(result['projected_annual_regular_cash'])
        paid = engine.process_payments(PAY_DAY)
        self.assertEqual(paid['cash_distributions_received'], 10)
        self.assertEqual(paid['classified_dividend_income'], 0)

    def test_future_declarations_and_unsupported_currency_are_rejected(self):
        engine = self.engine()
        invalid = [dict(declared_at=NOW + timedelta(hours=1)), dict(currency='CAD'),
                   dict(source_url='http://issuer.example/dividend'), dict(ex_date='2026-12-10'),
                   dict(pay_date='2026-12-20'), dict(amount=float('inf')),
                   dict(kind='supplemental'), dict(tax_character='guaranteed')]
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.declaration(engine, **changes)
        self.assertEqual(engine.status(NOW)['payment_calendar'], [])

    def test_declarations_cannot_be_rewritten_to_manufacture_income(self):
        engine = self.engine()
        self.declaration(engine)
        self.declaration(engine)
        with self.assertRaisesRegex(ValueError, 'rewritten'):
            self.declaration(engine, amount=2)
        self.assertEqual(len(engine.status(NOW)['payment_calendar']), 1)

    def test_financial_activity_cannot_be_backfilled_after_a_payment_scan(self):
        engine = self.engine()
        self.declaration(engine)
        engine.process_payments(PAY_DAY)
        with self.assertRaisesRegex(ValueError, 'backdated'):
            self.buy(engine)
        self.assertEqual(engine.status(PAY_DAY)['dividends_received'], 0)

    def test_capital_is_frozen_while_income_goal_is_only_metadata(self):
        self.engine()
        with self.assertRaisesRegex(ValueError, 'frozen'):
            self.engine(DIVIDEND_PORTFOLIO_CAPITAL=50000)
        result = self.engine(DIVIDEND_PORTFOLIO_GOAL_MONTHLY=500).status(NOW)
        self.assertEqual(result['cash'], 25000)
        self.assertEqual(result['required_annual_yield_pct'], 24)

    def test_projection_does_not_use_a_declaration_that_was_not_yet_known(self):
        engine = self.engine()
        self.buy(engine)
        later = NOW + timedelta(hours=1)
        self.declaration(engine, declared_at=later, now=later)
        before = engine.status(NOW)
        self.assertIsNone(before['projected_annual_regular_cash'])
        self.assertEqual(before['payment_calendar'], [])
        after = engine.status(later)
        self.assertEqual(after['projected_annual_regular_cash'], 120)


if __name__ == '__main__':
    unittest.main()
