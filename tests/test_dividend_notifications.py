from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from dividend_notifications import format_dividend_plan_message
from dividend_portfolio import DividendPortfolio


NOW = datetime(2026, 12, 21, 15, tzinfo=timezone.utc)


class DividendNotificationTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.portfolio = DividendPortfolio(Path(self.folder.name) / 'income.db',
                                           config=SimpleNamespace(), clock=lambda: NOW)

    def test_preview_uses_ledger_cash_without_requesting_trade_approval(self):
        status = self.portfolio.status(NOW)
        message = format_dividend_plan_message(status, test=True)
        self.assertTrue(message.startswith('TEST PREVIEW - DIVIDEND SIMULATION'))
        self.assertIn('DIVIDEND INCOME | $25,000.00 PAPER', message)
        self.assertIn('Preview start: Monday, Dec 21, 2026.', message)
        self.assertNotIn('pending your approval', message)
        self.assertIn('Separate paper capital $25,000.00 | Cash $25,000.00', message)
        self.assertIn('Holdings: 0', message)
        self.assertIn('Regular cash run-rate: $0.00/month (no holdings)', message)
        self.assertIn('Cash distributions received: $0.00', message)
        self.assertIn('Classified dividend income received: $0.00', message)
        self.assertIn('Preview only; no simulated trades recorded by this message.', message)
        self.assertIn('No reply or broker confirmation required', message)
        self.assertLessEqual(len(message), 1800)

    def test_goal_and_scenarios_are_not_reported_as_dividends_earned(self):
        message = format_dividend_plan_message(self.portfolio.status(NOW), test=True)
        self.assertIn('$1,000.00/month requires 48% annual cash yield before tax', message)
        self.assertIn('Goal is unfunded', message)
        self.assertIn('not a sustainable yield expectation', message)
        self.assertIn('4% -> $83.33 | 6% -> $125.00 | 8% -> $166.67', message)
        self.assertIn('Yield examples, not forecasts', message)

    def test_proposed_stock_allocation_and_cadence_remain_a_plan(self):
        message = format_dividend_plan_message(self.portfolio.status(NOW), test=True)
        self.assertIn('Proposed allocation: $2,500.00 per name', message)
        self.assertIn('O, ADC, MAIN, ARCC, VZ, XOM, DUK, JNJ, PG, KO', message)
        self.assertIn('Monthly payers: O, ADC, MAIN', message)
        self.assertIn('Entry caps: 10% per stock; 25% per sector', message)
        self.assertIn('review quarterly', message)
        self.assertIn('ex-date eligibility and the payment date', message)
        self.assertIn('Dividend capture is not free profit', message)

    def test_missing_held_dividend_rates_stay_unknown_instead_of_zero(self):
        status = self.portfolio.record_paper_buy('O', 10, 50, NOW, 'paper quote', now=NOW)
        self.assertIsNone(status['projected_monthly_regular_cash'])
        message = format_dividend_plan_message(status, test=True)
        self.assertIn('Holdings: 1', message)
        self.assertIn('Regular cash run-rate: unknown/month', message)
        self.assertNotIn('(no holdings)', message)
        self.assertNotIn('no holdings assumed', message)

    def test_formatter_does_not_mutate_the_status_or_portfolio(self):
        status = self.portfolio.status(NOW)
        previous = deepcopy(status)
        format_dividend_plan_message(status, test=True)
        self.assertEqual(status, previous)
        self.assertEqual(self.portfolio.status(NOW), previous)

    def test_non_test_format_does_not_claim_test_or_pending_deployment(self):
        message = format_dividend_plan_message(self.portfolio.status(NOW), start_date='2026-12-28')
        self.assertTrue(message.startswith('DIVIDEND PAPER SIMULATION'))
        self.assertIn('Monday, Dec 28, 2026', message)
        self.assertNotIn('TEST PREVIEW', message)
        self.assertNotIn('not deployed', message)
        self.assertNotIn('pending your approval', message)
        self.assertIn('Automatic paper simulation; BUY = recorded, then HOLD.', message)
        self.assertIn('SELL = recorded exit; SELL REVIEW = no exit recorded.', message)
        self.assertIn('No reply or broker confirmation required. No brokerage orders.', message)
        self.assertIn('Waiting for passing safety checks and fresh eligible prices', message)

    def test_nonfinite_values_do_not_turn_into_fake_income(self):
        status = self.portfolio.status(NOW)
        status.update(projected_monthly_regular_cash=float('nan'),
                      cash_distributions_received=None, classified_dividend_income=float('inf'))
        message = format_dividend_plan_message(status, test=True)
        self.assertIn('Regular cash run-rate: unknown/month', message)
        self.assertIn('Cash distributions received: unknown', message)
        self.assertNotIn('$nan', message)
        self.assertNotIn('$inf', message)

    def test_final_scan_decisions_replace_unfilled_allocation_recommendations(self):
        status = self.portfolio.record_paper_buy('O', 10, 50, NOW, 'paper quote', now=NOW)
        status['paper_decisions'] = [
            {'symbol': 'O', 'action': 'BUY_RECORDED', 'trade_id': 1, 'quantity': 10, 'price': 50,
             'reasons': ['Research and ledger checks passed']},
            {'symbol': 'ADC', 'action': 'WAIT', 'reasons': ['Valuation review is missing']},
            {'symbol': 'MAIN', 'action': 'REJECTED', 'reasons': ['Regular dividends exceed measured funding']},
        ]
        status['decision_as_of'] = NOW.isoformat()
        previous = deepcopy(status)
        message = format_dividend_plan_message(status)
        self.assertIn('BUY RECORDED: O | 10 shares @ $50.00 | trade #1', message)
        self.assertIn('WAIT: ADC | Valuation review is missing', message)
        self.assertIn('REJECTED: MAIN | Regular dividends exceed measured funding', message)
        self.assertNotIn('Target allocation', message)
        self.assertNotIn('Proposed allocation', message)
        self.assertNotIn('per name:', message)
        self.assertNotIn('PAPER BUY PROPOSAL', message)
        self.assertNotIn('Approve', message)
        self.assertEqual(status, previous)

    def test_unverified_buy_decision_cannot_be_formatted_as_a_recorded_purchase(self):
        for bad in ({'trade_id': None}, {'trade_id': -1}, {'quantity': 0}, {'price': float('nan')}):
            status = self.portfolio.status(NOW)
            status['paper_decisions'] = [dict(symbol='O', action='BUY_RECORDED', trade_id=1,
                                               quantity=10, price=50, **{})]
            status['paper_decisions'][0].update(bad)
            with self.subTest(bad=bad):
                message = format_dividend_plan_message(status)
                self.assertNotIn('BUY RECORDED: O', message)
                self.assertIn('WAIT: O | Recorded paper fill is not verified', message)

    def test_hold_decision_reports_existing_shares_without_a_new_purchase(self):
        status = self.portfolio.record_paper_buy('O', 10, 50, NOW, 'paper quote', now=NOW)
        status['paper_decisions'] = [{'symbol': 'O', 'action': 'HOLD', 'quantity': 10,
                                     'price': 50, 'reasons': ['Already recorded']}]
        message = format_dividend_plan_message(status)
        self.assertIn('HOLD: O | 10 shares recorded', message)
        self.assertNotIn('BUY RECORDED: O', message)


class DividendRotationReceiptTests(unittest.TestCase):
    def pair(self):
        common = {'rotation_id': 'income-rotation-1', 'from_symbol': 'PG', 'to_symbol': 'PEP',
                  'sell_trade_id': 4, 'buy_trade_id': 5,
                  'reasons': ['Stronger verified payout coverage and regular income after costs']}
        return [{'symbol': 'PG', 'action': 'SELL_RECORDED', 'trade_id': 4,
                 'quantity': 12, 'price': 175, **common},
                {'symbol': 'PEP', 'action': 'BUY_RECORDED', 'trade_id': 5,
                 'quantity': 15, 'price': 140, **common}]

    def test_both_sides_of_rotation_have_their_stock_fill_and_link(self):
        status = {'paper_decisions': self.pair()}
        before = deepcopy(status)
        message = format_dividend_plan_message(status)
        self.assertIn('DIVIDEND PAPER ROTATION RECORDED: PG -> PEP', message)
        self.assertIn('SELL PG: 12 shares @ $175.00 | trade #4', message)
        self.assertIn('BUY PEP: 15 shares @ $140.00 | trade #5', message)
        self.assertIn('Stronger verified payout coverage', message)
        self.assertIn('Linked rotation income-rotation-1', message)
        self.assertEqual(status, before)

    def test_missing_mismatched_or_invalid_pair_is_not_an_exit_receipt(self):
        for pair in (self.pair()[:1], self.pair()[1:],
                     [self.pair()[0], {**self.pair()[1], 'sell_trade_id': 88}],
                     [self.pair()[0], {**self.pair()[1], 'quantity': float('nan')}],
                     [{**self.pair()[0], 'price': True}, self.pair()[1]]):
            with self.subTest(pair=pair):
                message = format_dividend_plan_message({'paper_decisions': pair})
                self.assertIn('ROTATION WAIT: Both linked dividend paper fills could not be verified', message)
                self.assertNotIn('DIVIDEND PAPER ROTATION RECORDED:', message)
                self.assertNotIn('SELL PG:', message)
                self.assertNotIn('BUY PEP:', message)


if __name__ == '__main__':
    unittest.main()
