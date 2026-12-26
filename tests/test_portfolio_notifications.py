from copy import deepcopy
import unittest

from portfolio_notifications import format_portfolio_snapshot, format_trading_research_message


def trading(**changes):
    return {'initial_capital': 25000, 'cash': 25000, 'equity': 25000,
            'total_pnl': 0, 'positions': [], 'status': 'active', **changes}


def income(**changes):
    symbols = ('O', 'ADC', 'MAIN', 'ARCC', 'VZ', 'XOM', 'DUK', 'JNJ', 'PG', 'KO')
    return {'initial_capital': 25000, 'cash': 459.95, 'equity': 25035,
            'positions': [{'symbol': symbol} for symbol in symbols],
            'projected_monthly_regular_cash': 92.50, 'cash_distributions_received': 0,
            'classified_dividend_income': 0, **changes}


def candidate(symbol='AAPL', **changes):
    return {'symbol': symbol, 'action': 'BUY', 'actionable': True, 'buy_zone': 100,
            'stop_loss': 95, 'exit_price': 112.5, 'horizon': 'WEEK', **changes}


class PortfolioSnapshotTests(unittest.TestCase):
    def test_zero_trading_positions_and_ten_dividend_positions_are_separate(self):
        message = format_portfolio_snapshot(trading(), income(), as_of='2026-12-24T21:10:00Z')
        general, dividend = message.split('DIVIDEND INCOME')
        self.assertIn('GENERAL TRADING | Initial $25,000.00', general)
        self.assertIn('Cash $25,000.00 | Equity $25,000.00', general)
        self.assertIn('Open positions: 0', general)
        self.assertIn('Held: none', general)
        self.assertIn('Open positions: 10', dividend)
        self.assertIn('Cash $459.95 | Equity $25,035.00', dividend)
        self.assertIn('Held: O, ADC, MAIN, ARCC, VZ, XOM, DUK, JNJ, PG, KO', dividend)
        self.assertNotIn('Open positions: 0', dividend)
        self.assertIn('Total P/L since inception: $+0.00', general)
        self.assertIn('marks may be stale', message)
        self.assertIn('Paper holdings, P/L and income are simulated', message)
        self.assertIn('No reply or broker confirmation required', message)
        self.assertNotIn('CONFIRMED ACTUAL HOLDINGS', message)
        self.assertLessEqual(len(message), 2400)

    def test_estimated_income_is_distinct_from_received_cash(self):
        message = format_portfolio_snapshot(trading(), income())
        self.assertIn('Regular cash estimate: $92.50/month (before tax; not guaranteed)', message)
        self.assertIn('Cash distributions received: $0.00', message)
        self.assertIn('Classified dividend income received: $0.00', message)
        self.assertNotIn('Combined', message)

    def test_unavailable_dividend_status_does_not_invent_zero_holdings(self):
        for status, error in ((None, False), ({'error': 'database unavailable'}, False), (income(), True)):
            with self.subTest(status=status, error=error):
                message = format_portfolio_snapshot(trading(), status, dividend_error=error)
                dividend = message.split('DIVIDEND INCOME')[1]
                self.assertIn('Status unavailable', dividend)
                self.assertIn('Open positions: unknown', dividend)
                self.assertNotIn('Open positions: 0', dividend)
                self.assertNotIn('Cash $0.00', dividend)
                self.assertNotIn('Cash distributions received: $0.00', dividend)

    def test_missing_rates_and_nonfinite_numbers_remain_unknown(self):
        message = format_portfolio_snapshot(trading(), income(
            projected_monthly_regular_cash=None, cash_distributions_received=float('nan'),
            classified_dividend_income=float('inf')))
        self.assertIn('Open positions: 10', message)
        self.assertIn('Regular cash estimate: unknown/month', message)
        self.assertIn('Cash distributions received: unknown', message)
        self.assertIn('Classified dividend income received: unknown', message)
        self.assertNotIn('$nan', message)
        self.assertNotIn('$inf', message)

    def test_missing_position_field_is_not_a_confirmed_empty_book(self):
        status = income()
        del status['positions']
        dividend = format_portfolio_snapshot(trading(), status).split('DIVIDEND INCOME')[1]
        self.assertIn('Open positions: unknown', dividend)
        self.assertNotIn('Held: none', dividend)

    def test_actual_stale_symbols_are_identified_without_claiming_live_marks(self):
        message = format_portfolio_snapshot(trading(), income(stale_symbols=['O', 'ADC']))
        self.assertIn('Stale saved marks: O, ADC', message)

    def test_formatting_never_changes_status(self):
        general, dividend = trading(), income()
        before = deepcopy((general, dividend))
        format_portfolio_snapshot(general, dividend)
        self.assertEqual((general, dividend), before)

    def test_explicit_actual_status_retains_opt_in_reporting(self):
        actual = {'positions': [{'book': 'trading', 'symbol': 'XYZ',
                                 'quantity': 2, 'stop_price': 90}]}
        message = format_portfolio_snapshot(trading(), income(), confirmed_status=actual)
        self.assertIn('CONFIRMED ACTUAL HOLDINGS | User-recorded fills; alerts only', message)
        self.assertIn('trading: XYZ | 2 shares | Stop $90.00', message)


class TradingResearchMessageTests(unittest.TestCase):
    def test_research_references_and_planning_window_are_not_fills(self):
        # A stored score cannot override the score implied by displayed levels.
        research = {'generated_at': '2026-12-28T13:40:00Z', 'recommendations': [candidate(risk_reward_score=10)]}
        message = format_trading_research_message(trading(), research)
        self.assertIn('GENERAL TRADING | DAILY RESEARCH WATCHLIST', message)
        self.assertIn('Initial $25,000.00 | Cash $25,000.00', message)
        self.assertIn('Research candidates, not executed paper buys', message)
        self.assertIn('AAPL | Reference $100.00 | Stop $95.00 | Target $112.50', message)
        self.assertIn('R/R 5/10', message)
        self.assertIn('3-10 trading sessions (planning estimate) from entry', message)
        self.assertIn('Fresh prices, entry triggers and risk limits must pass', message)
        self.assertIn('Separate simulated BUY = recorded, then HOLD; simulated SELL = recorded exit.', message)
        self.assertIn('No reply or broker confirmation required', message)

    def test_at_most_five_unique_eligible_buy_candidates(self):
        picks = [candidate(action='SELL'), candidate(actionable=False), candidate('AAPL'), candidate('AAPL')]
        picks += [candidate(symbol) for symbol in ('NVDA', 'TSLA', 'SMCI', 'CRWD', 'AMD', 'MSFT')]
        message = format_trading_research_message(trading(), {'recommendations': picks})
        self.assertEqual(message.count(' | Reference '), 5)
        self.assertEqual(message.count('AAPL | Reference'), 1)
        self.assertNotIn('AMD | Reference', message)
        self.assertNotIn('MSFT | Reference', message)
        self.assertLessEqual(len(message), 2400)

    def test_invalid_or_nonfinite_levels_are_not_published(self):
        cases = [{'buy_zone': None}, {'buy_zone': float('nan')}, {'exit_price': float('inf')},
                 {'stop_loss': True}, {'stop_loss': 101}, {'exit_price': 99}, {'stop_loss': -1}]
        for changes in cases:
            with self.subTest(changes=changes):
                message = format_trading_research_message(trading(), {'recommendations': [candidate(**changes)]})
                self.assertNotIn(' | Reference ', message)
                self.assertIn('reference levels were incomplete', message)
                self.assertNotIn('$nan', message)
                self.assertNotIn('$inf', message)

    def test_unavailable_research_is_different_from_no_qualifying_candidates(self):
        no_picks = format_trading_research_message(trading(), {'recommendations': []})
        self.assertIn('No qualifying council research candidates', no_picks)
        for research, error in ((None, False), ({}, False), ({'recommendations': []}, True),
                                ({'recommendations': [], 'candidate_count': 0, 'errors': ['data unavailable']}, False)):
            with self.subTest(research=research, error=error):
                unavailable = format_trading_research_message(trading(), research, research_error=error)
                self.assertIn('Research unavailable; no fresh candidates published', unavailable)
                self.assertNotIn('No qualifying council research candidates', unavailable)

    def test_month_window_and_paused_status_are_preserved(self):
        message = format_trading_research_message(trading(status='paused', pause_reason='5% drawdown limit'),
                                                  {'recommendations': [candidate(horizon='MONTH')]})
        self.assertIn('New buys paused: 5% drawdown limit', message)
        self.assertIn('15-45 trading sessions', message)

    def test_partial_analysis_coverage_is_visible(self):
        message = format_trading_research_message(trading(),
            {'recommendations': [candidate()], 'errors': [{'symbol': 'NVDA'}, {'symbol': 'MSFT'}]})
        self.assertIn('Research coverage is partial; 2 analysis error(s) recorded', message)

    def test_research_formatter_does_not_mutate_inputs(self):
        status, research = trading(), {'recommendations': [candidate()]}
        before = deepcopy((status, research))
        format_trading_research_message(status, research)
        self.assertEqual((status, research), before)


if __name__ == '__main__':
    unittest.main()
