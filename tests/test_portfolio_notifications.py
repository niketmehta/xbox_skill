from copy import deepcopy
import unittest

from portfolio_notifications import (format_portfolio_snapshot,
                                     format_trading_decision_message,
                                     format_trading_research_message)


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
            'stop_loss': 95, 'exit_price': 112.5, 'horizon': 'WEEK', 'confidence': 70, **changes}


def signal_policy(minimum=30):
    return {'minimum': minimum, 'scale': '0-100 signal strength', 'calibrated_probability': False}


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

    def test_score_validation_history_is_descriptive_and_separate_from_income(self):
        message = format_portfolio_snapshot(trading(score_quality={
            'status': 'unproven', 'calibrated_probability': False,
            'closed_trades': 2, 'target_exits': 1,
            'observed_target_exit_rate': .5}), income())
        general, dividend = message.split('DIVIDEND INCOME')
        self.assertIn('Score validation: unproven | Scored closed paper trades 2 | Target exits 1', general)
        self.assertNotIn('Score validation:', dividend)
        self.assertNotIn('50%', message)


class TradingResearchMessageTests(unittest.TestCase):
    def test_research_references_and_planning_window_are_not_fills(self):
        # A stored score cannot override the score implied by displayed levels.
        research = {'generated_at': '2026-12-28T13:40:00Z', 'recommendations': [candidate(risk_reward_score=10)],
                    'confidence_policy': signal_policy()}
        message = format_trading_research_message(trading(), research)
        self.assertIn('GENERAL TRADING | DAILY RESEARCH WATCHLIST', message)
        self.assertIn('Initial $25,000.00 | Cash $25,000.00', message)
        self.assertIn('RESEARCH WATCHLIST: ideas only; this message records no paper trade.', message)
        self.assertIn('AAPL | Reference $100.00 | Stop $95.00 | Target $112.50', message)
        self.assertIn('R/R 5/10', message)
        self.assertIn('3-10 trading sessions (planning estimate) from entry', message)
        self.assertIn('Fresh prices, entry triggers and risk limits must pass', message)
        self.assertIn('Recorded fills arrive separately: PAPER BUY RECORDED - HOLD / PAPER EXIT RECORDED.', message)
        self.assertIn('No reply or broker confirmation required', message)
        self.assertIn('Signal strength 70/100 | shared minimum 30/100', message)
        self.assertIn('not a calibrated win probability', message)
        self.assertNotIn('70%', message)
        self.assertNotIn('confidence', message.lower())

    def test_recorded_shared_minimum_filters_scores_and_includes_exact_threshold(self):
        research = {'confidence_policy': signal_policy(30), 'recommendations': [
            candidate('LOW', confidence=29.9), candidate('EDGE', confidence=30),
            candidate('HIGH', confidence=85)]}
        message = format_trading_research_message(trading(), research)
        self.assertNotIn('LOW | Reference', message)
        self.assertIn('EDGE | Reference', message)
        self.assertIn('Signal strength 30/100 | shared minimum 30/100', message)
        self.assertIn('HIGH | Reference', message)
        self.assertIn('1 candidate(s) omitted: signal strength', message)

    def test_policy_uses_saved_floor_instead_of_inventing_a_current_default(self):
        message = format_trading_research_message(trading(), {
            'confidence_policy': signal_policy(45.5),
            'recommendations': [candidate('LOW', confidence=45.4), candidate('EDGE', confidence=45.5)]})
        self.assertNotIn('LOW | Reference', message)
        self.assertIn('Signal strength 45.5/100 | shared minimum 45.5/100', message)

    def test_new_policy_requires_finite_in_range_strength_without_boolean_coercion(self):
        for strength in (None, float('nan'), float('inf'), -1, 101, True, 'unknown'):
            with self.subTest(strength=strength):
                message = format_trading_research_message(trading(), {
                    'confidence_policy': signal_policy(), 'recommendations': [candidate(confidence=strength)]})
                self.assertNotIn('AAPL | Reference', message)
                self.assertIn('signal strength missing, invalid or below', message)
                self.assertNotIn('nan/100', message)
                self.assertNotIn('inf/100', message)

    def test_invalid_recorded_minimum_is_reported_without_publishing_unverified_rows(self):
        for policy in (None, {}, signal_policy(None), signal_policy(True), signal_policy(float('nan')),
                       signal_policy(float('inf')), signal_policy(-1), signal_policy(101)):
            with self.subTest(policy=policy):
                message = format_trading_research_message(trading(), {
                    'confidence_policy': policy, 'recommendations': [candidate()]})
                self.assertNotIn('AAPL | Reference', message)
                self.assertIn('recorded signal-strength policy is missing or invalid', message)
                self.assertNotIn('minimum 30/100', message)

    def test_legacy_research_remains_readable_without_assuming_a_shared_minimum_or_score(self):
        missing = candidate('OLD')
        del missing['confidence']
        message = format_trading_research_message(trading(), {
            'recommendations': [missing, candidate('LOW', confidence=20)]})
        self.assertIn('OLD | Reference', message)
        self.assertIn('Signal strength unknown | shared minimum not recorded', message)
        self.assertIn('LOW | Reference', message)
        self.assertIn('Signal strength 20/100 | shared minimum not recorded', message)
        self.assertNotIn('minimum 30/100', message)

    def test_status_accounting_and_saved_diagnostic_reason_remain_visible(self):
        status = trading(cash=23000, equity=25050, positions=[{'symbol': 'HELD'}],
                         action_summary={'action': 'WAIT', 'reason': 'Observed price did not reach the entry trigger.'})
        before = deepcopy(status)
        message = format_portfolio_snapshot(status, income())
        self.assertIn('Cash $23,000.00 | Equity $25,050.00', message)
        self.assertIn('Open positions: 1', message)
        self.assertIn('Action: WAIT - Observed price did not reach the entry trigger.', message)
        self.assertEqual(status, before)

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


class TradingDecisionMessageTests(unittest.TestCase):
    def research(self, picks=None, **changes):
        return {'run_id': 'research-20261228-134000',
                'recommendations': [candidate()] if picks is None else picks,
                'confidence_policy': signal_policy(), **changes}

    def execution(self, decisions=None, **changes):
        return {'research_run_id': 'research-20261228-134000',
                'paper_decisions': [] if decisions is None else decisions, **changes}

    def fill(self, symbol='AAPL', **changes):
        return {'symbol': symbol, 'action': 'BUY_RECORDED', 'trade_id': 17,
                'quantity': 9, 'entry_price': 102, 'stop_loss': 96,
                'target_price': 117, 'horizon': 'WEEK', 'confidence': 70,
                'reason': 'Entry trigger and portfolio risk checks passed.', **changes}

    def test_watch_decision_explains_the_setup_points_in_verified_research(self):
        research = self.research([candidate(confidence=31, score_components={
            'base_strength': 27, 'setup_reinforcement_points': 4, 'adjusted_strength': 31})])
        result = self.execution([{'symbol': 'AAPL', 'action': 'WAIT', 'confidence': 31, 'reason': 'Waiting for a breakout'}])
        message = format_trading_decision_message(trading(), research, result)
        self.assertIn('Signal strength 31/100 | shared minimum 30/100 | Base 27 + 4 setup points', message)
        self.assertIn('WAIT: AAPL', message)

    def test_receipt_uses_recorded_fill_levels_and_post_scan_finances(self):
        fill = self.fill()
        execution = self.execution([fill], new_entries=[dict(fill, id=17)])
        message = format_trading_decision_message(
            trading(cash=24081.08, equity=24999.08,
                    positions=[{'symbol': 'AAPL', 'quantity': 9}]),
            self.research(), execution, as_of='2026-12-28T14:35:00Z')
        self.assertIn('GENERAL TRADING | AUTOMATIC PAPER DECISIONS', message)
        self.assertIn('Initial $25,000.00 | Cash $24,081.08 | Equity $24,999.08', message)
        self.assertIn('Open positions: 1\nHeld: AAPL', message)
        self.assertIn('This check: 1 buys recorded | 0 holds | 0 waiting.', message)
        self.assertIn('BUY RECORDED: AAPL | Trade 17 | 9 shares @ $102.00', message)
        self.assertIn('Stop $96.00 | Target $117.00 | R/R 5/10', message)
        self.assertIn('Signal strength 70/100 | shared minimum 30/100', message)
        self.assertIn('Target window: 3-10 trading sessions (planning estimate) from entry.', message)
        self.assertNotIn('$100.00', message)
        self.assertNotIn('WATCHLIST', message)
        self.assertNotIn('70%', message)
        self.assertNotIn('confirm', message.lower())
        self.assertIn('No brokerage orders.', message)

    def test_unrecorded_research_buy_is_wait_even_when_strength_is_high(self):
        message = format_trading_decision_message(trading(),
            self.research([candidate(confidence=99)]), self.execution(
                reason='Observed price has not reached the entry trigger.'))
        self.assertIn('WAIT: AAPL | Observed price has not reached the entry trigger.', message)
        self.assertIn('0 buys recorded | 0 holds | 1 waiting.', message)
        self.assertNotIn('BUY RECORDED:', message)
        self.assertNotIn('Reference', message)

    def test_missing_or_invalid_fill_proof_never_becomes_a_buy_receipt(self):
        for changes in ({'trade_id': None}, {'trade_id': 0}, {'trade_id': True},
                        {'trade_id': 'abc'}, {'quantity': 0}, {'quantity': True},
                        {'quantity': float('nan')}, {'entry_price': float('inf')},
                        {'entry_price': -1}, {'entry_price': None}):
            with self.subTest(changes=changes):
                message = format_trading_decision_message(trading(), self.research(),
                    self.execution([self.fill(**changes)]))
                self.assertIn('WAIT: AAPL | No valid recorded fill ID, quantity and entry price', message)
                self.assertNotIn('BUY RECORDED:', message)
                self.assertNotIn('$nan', message)
                self.assertNotIn('$inf', message)

    def test_new_entries_when_supplied_must_match_claimed_fill(self):
        for entry in (None, self.fill(trade_id=18), self.fill(symbol='MSFT'),
                      self.fill(quantity=8), self.fill(entry_price=101)):
            with self.subTest(entry=entry):
                message = format_trading_decision_message(trading(), self.research(),
                    self.execution([self.fill()], new_entries=[] if entry is None else [entry]))
                self.assertIn("WAIT: AAPL | The claimed fill does not match this scan's recorded entries.", message)
                self.assertNotIn('BUY RECORDED:', message)
        # Canonical entries use a database id; the decision names it trade_id.
        ledger_entry = {'id': 17, 'symbol': 'AAPL', 'quantity': 9,
                        'entry_price': 102, 'stop_loss': 96, 'target_price': 117}
        message = format_trading_decision_message(trading(), self.research(),
            self.execution([self.fill(trade_id='17')], new_entries=[ledger_entry]))
        self.assertIn('BUY RECORDED: AAPL | Trade 17', message)

    def test_both_nonempty_research_run_ids_must_match_exactly(self):
        for research, execution in ((self.research(), self.execution(research_run_id='older-run')),
                                    (self.research(run_id=''), self.execution()),
                                    (self.research(run_id=None), self.execution()),
                                    (self.research(), self.execution(research_run_id=None))):
            with self.subTest(research=research, execution=execution):
                execution['paper_decisions'] = [self.fill()]
                message = format_trading_decision_message(trading(), research, execution)
                self.assertIn('WAIT: Research batch and paper execution could not be matched', message)
                self.assertNotIn('BUY RECORDED:', message)

    def test_hold_uses_post_scan_holding_quantity_and_requires_ownership(self):
        hold = {'symbol': 'AAPL', 'action': 'HOLD', 'quantity': 99,
                'reason': 'Position remains within its risk limits.'}
        message = format_trading_decision_message(
            trading(positions=[{'symbol': 'AAPL', 'quantity': 9}]),
            self.research(), self.execution([hold]))
        self.assertIn('HOLD: AAPL | 9 shares', message)
        self.assertNotIn('99 shares', message)
        self.assertIn('0 buys recorded | 1 holds | 0 waiting.', message)
        for status in (trading(), trading(positions=None),
                       trading(positions=[{'symbol': 'AAPL', 'quantity': 0}])):
            with self.subTest(status=status):
                message = format_trading_decision_message(status, self.research(), self.execution([hold]))
                self.assertIn('WAIT: AAPL | An open holding could not be verified', message)
                self.assertNotIn('HOLD: AAPL', message)

    def test_precise_rejections_are_visible_without_requesting_approval(self):
        decisions = [
            {'symbol': 'CASH', 'action': 'WAIT', 'reason': 'Available cash is below the minimum funded order.'},
            {'symbol': 'WEAK', 'action': 'REJECTED', 'reason': 'Signal strength 29/100 is below the shared minimum 30/100.'},
            {'symbol': 'DATA', 'action': 'WAIT', 'reason': 'A fresh eligible quote is unavailable.'},
        ]
        message = format_trading_decision_message(trading(), self.research([]), self.execution(decisions))
        for decision in decisions:
            self.assertIn(decision['reason'], message)
        self.assertIn('WAIT: WEAK | Entry rejected:', message)
        self.assertNotIn('BUY RECORDED:', message)
        for forbidden in ('approve', 'confirmation', 'click', 'reply'):
            self.assertNotIn(forbidden, message.lower())

    def test_closed_session_and_monitor_lock_remain_waiting_for_automatic_retry(self):
        for status, reason in (
                ('outside_session', 'Market session is closed; automatic checks resume at the next eligible session.'),
                ('locked', 'Another paper scan is running; a later automatic check will retry.')):
            with self.subTest(status=status):
                message = format_trading_decision_message(trading(), self.research(),
                    self.execution(status=status))
                self.assertIn('WAIT: AAPL | '+reason, message)
                self.assertNotIn('failed', message.lower())
                self.assertNotIn('BUY RECORDED:', message)

    def test_recorded_fill_is_not_hidden_or_given_invented_optional_data(self):
        fill = self.fill(confidence=None, stop_loss=None, target_price=None)
        message = format_trading_decision_message(trading(), self.research(), self.execution([fill]))
        self.assertIn('BUY RECORDED: AAPL | Trade 17 | 9 shares @ $102.00', message)
        self.assertIn('Stop unknown | Target unknown | R/R N/A', message)
        self.assertIn('Signal strength unknown | shared minimum 30/100', message)
        self.assertNotIn('$112.50', message)
        self.assertNotIn('$95.00', message)

    def test_malformed_optional_research_lists_do_not_hide_recorded_fill(self):
        research = self.research(recommendations=5, candidate_snapshot={'symbol': 'AAPL'})
        message = format_trading_decision_message(trading(), research, self.execution([self.fill()]))
        self.assertIn('BUY RECORDED: AAPL | Trade 17', message)

    def test_bounded_receipt_prioritizes_recorded_fills_and_reports_omissions(self):
        decisions = [{'symbol': f'W{i}', 'action': 'WAIT', 'reason': 'Risk gate is waiting.'}
                     for i in range(20)] + [self.fill()]
        message = format_trading_decision_message(trading(), self.research([]), self.execution(decisions))
        self.assertIn('This check: 1 buys recorded | 0 holds | 20 waiting.', message)
        self.assertIn('BUY RECORDED: AAPL', message)
        self.assertEqual(message.count('WAIT: W'), 9)
        self.assertIn('11 additional decision(s) not shown', message)
        self.assertLess(message.index('BUY RECORDED: AAPL'), message.index('WAIT: W0'))
        self.assertLessEqual(len(message), 3500)

    def test_dispatch_and_formatting_are_pure_and_preserve_month_window(self):
        status = trading(positions=[{'symbol': 'AAPL', 'quantity': 9}])
        research = self.research()
        execution = self.execution([self.fill(horizon='MONTH')])
        before = deepcopy((status, research, execution))
        message = format_trading_decision_message(status, research, execution)
        dispatched = format_trading_research_message(status, research, execution=execution)
        self.assertEqual(message, dispatched)
        self.assertIn('15-45 trading sessions', message)
        self.assertEqual((status, research, execution), before)

    def test_unified_receipt_shows_score_validation_without_forecasting_target_hits(self):
        message = format_trading_decision_message(trading(score_quality={
            'status': 'descriptive_only', 'calibrated_probability': False,
            'closed_trades': 4, 'target_exits': 3,
            'observed_target_exit_rate': .75}), self.research(), self.execution())
        self.assertIn('Score validation: descriptive only | Scored closed paper trades 4 | Target exits 3', message)
        self.assertNotIn('75%', message)
        self.assertIn('not a calibrated win probability', message)

    def test_rotation_receipt_requires_both_matching_recorded_fills(self):
        sold = {'trade_id': 8, 'symbol': 'MSFT', 'quantity': 10, 'fill_price': 101, 'rotation_id': 'rotation-1'}
        bought = {'id': 17, 'symbol': 'AAPL', 'quantity': 9, 'entry_price': 102, 'rotation_id': 'rotation-1'}
        rotation = {'rotation_id': 'rotation-1', 'from_symbol': 'MSFT', 'to_symbol': 'AAPL',
                    'sold_trade_id': 8, 'bought_trade_id': 17,
                    'reason': 'Stronger current signal and more remaining payoff after costs.',
                    'comparison': {'held_strength': -40, 'new_strength': 45,
                                   'modeled_incremental_fees': .964}}
        execution = self.execution([self.fill()], new_entries=[bought], new_exits=[sold], rotations=[rotation])
        before = deepcopy(execution)
        message = format_trading_decision_message(trading(), self.research(), execution)
        self.assertIn('PAPER ROTATION RECORDED: MSFT -> AAPL', message)
        self.assertIn('SELL MSFT: 10 shares @ $101.00 | trade 8', message)
        self.assertIn('BUY AAPL: 9 shares @ $102.00 | trade 17', message)
        self.assertIn('Current long signal: -40 -> 45/100 (direction included)', message)
        self.assertIn('Modeled SELL + BUY fees: $0.96', message)
        self.assertIn('Both paper trades recorded together', message)
        self.assertEqual(execution, before)
        for change in ({'new_exits': []}, {'new_entries': []},
                       {'new_exits': [{**sold, 'rotation_id': 'unrelated'}]},
                       {'new_exits': [{**sold, 'trade_id': 99}]},
                       {'new_entries': [{**bought, 'quantity': float('nan')}]},
                       {'new_exits': [{**sold, 'fill_price': True}]}):
            with self.subTest(change=change):
                invalid = format_trading_decision_message(trading(), self.research(), {**execution, **change})
                self.assertIn('ROTATION WAIT: Both linked paper fills could not be verified', invalid)
                self.assertNotIn('PAPER ROTATION RECORDED:', invalid)
                self.assertNotIn('SELL MSFT:', invalid)

    def test_rotation_receipt_cannot_bypass_exact_research_batch_binding(self):
        execution = self.execution(rotations=[{'from_symbol': 'MSFT', 'to_symbol': 'AAPL'}],
                                   research_run_id='unrelated')
        message = format_trading_decision_message(trading(), self.research(), execution)
        self.assertNotIn('ROTATION', message)


if __name__ == '__main__':
    unittest.main()
