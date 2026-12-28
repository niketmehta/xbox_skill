"""Action summaries must explain evidence gaps without creating holdings."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dividend_portfolio import CANDIDATES, REVIEWED_CANDIDATES, DividendPortfolio
from dividend_safety import DividendSafetyStore
from portfolio_actions import enrich_dividend_status, enrich_trading_status
from scan_health import record_scan_health
from swing_campaign import SwingCampaign
from trade_proposals import PaperProposalStore


NOW = datetime(2026, 12, 28, 16, tzinfo=timezone.utc)
SOURCE = 'https://www.sec.gov/Archives/edgar/data/offline/financial-review.htm'


def financial_review(symbol):
    """Synthetic financial evidence confined to temporary test databases."""
    return {
        'period_start': '2026-01-01', 'period_end': '2026-09-30',
        'published_at': '2026-10-28T12:00:00Z', 'reviewed_at': '2026-12-27T12:00:00Z',
        'source_url': SOURCE,
        'coverage': {'method': DividendSafetyStore.expected_method(symbol),
                     'numerator': 150, 'regular_dividends': 100, 'unit': 'USD',
                     'period_start': '2026-01-01', 'period_end': '2026-09-30'},
        'debt': {'metric': DividendSafetyStore.expected_debt_metric(symbol),
                 'value': 1, 'as_of': '2026-09-30'},
        'valuation': {'acceptable': True, 'basis': 'Offline test reviewed valuation evidence',
                      'observed_at': '2026-12-27T12:00:00Z', 'source_url': SOURCE},
        'dividend_history': {'cut_or_suspension': False, 'lookback_start': '2025-12-27',
                             'lookback_end': '2026-12-27', 'reviewed_at': '2026-12-27T12:00:00Z',
                             'source_url': SOURCE},
    }


def future_reference():
    return {'as_of': '2026-12-27', 'stocks': {symbol: {
        'ex_date_verified': True, 'events': [{'ex_date': '2027-01-08', 'pay_date': '2027-01-15',
                                             'declared_at': '2026-12-20T12:00:00Z'}]}
        for symbol in CANDIDATES}}


class PortfolioActionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)
        self.config = SimpleNamespace(SWING_CAMPAIGN_ENABLED=True, PAPER_PROPOSALS_ENABLED=True,
                                      SWING_CAMPAIGN_START_DATE='2026-12-28',
                                      SWING_CAMPAIGN_DB_PATH=str(Path(self.temp.name) / 'trading.db'),
                                      DIVIDEND_PORTFOLIO_START_DATE='2026-12-28',
                                      DIVIDEND_PORTFOLIO_DB_PATH=str(Path(self.temp.name) / 'income.db'))
        self.trading = SwingCampaign(self.config.SWING_CAMPAIGN_DB_PATH, config=self.config, clock=lambda: NOW)
        self.income = DividendPortfolio(self.config.DIVIDEND_PORTFOLIO_DB_PATH, config=self.config, clock=lambda: NOW)

    def audit(self, state='no_entry', reason='No fresh breakout or constructive pullback', stamp=NOW):
        record_scan_health(self.trading.db_path, {
            'scanned_at': stamp.isoformat(), 'session_date': stamp.date().isoformat(),
            'allow_entries': True, 'proposals_only': True,
            'status': state, 'reason': reason, 'feed': 'iex',
            'entry_rejections': {'ABC': reason}, 'observation_errors': {},
        })

    def proposals(self, book):
        path = self.trading.db_path if book == 'trading' else self.income.db_path
        return PaperProposalStore(path, config=self.config, clock=lambda: NOW)

    def proposal(self, book, symbol='ABC'):
        return self.proposals(book).create(book, symbol, 1, 100, NOW + timedelta(minutes=15),
                                           stop_loss=95 if book == 'trading' else None,
                                           target_price=112 if book == 'trading' else None, now=NOW)

    def all_reviews(self):
        store = DividendSafetyStore(self.income.db_path, config=self.config)
        for symbol in CANDIDATES:
            store.record_review(symbol, financial_review(symbol), now=NOW)

    def test_scheduled_books_wait_without_claiming_a_completed_entry_check(self):
        now = NOW - timedelta(days=2)
        for function, status in ((enrich_trading_status, self.trading.status(now=now)),
                                  (enrich_dividend_status, self.income.status(now=now))):
            result = function(status, self.config, now=now)
            self.assertEqual(result['action_summary']['action'], 'WAIT')
            self.assertIn('2026-12-28', result['action_summary']['reason'])
            self.assertEqual(result['positions'], [])

    def test_no_scan_is_not_reported_as_stocks_failing_the_buy_rules(self):
        result = enrich_trading_status(self.trading.status(now=NOW), self.config, now=NOW)
        self.assertEqual(result['action_summary']['action'], 'WAIT')
        self.assertIn('No completed entry check', result['action_summary']['reason'])
        self.assertFalse(result['scan_health']['available'])

    def test_trading_gives_the_recorded_reason_and_audit_age(self):
        for state, reason in (('no_entry', 'No fresh price trigger'),
                              ('data_unavailable', 'Benchmark history unavailable'),
                              ('risk_limited', 'Stop-risk capacity exhausted'),
                              ('no_research', 'No same-session council candidates')):
            with self.subTest(state=state):
                self.audit(state, reason)
                result = enrich_trading_status(self.trading.status(now=NOW), self.config,
                                                now=NOW + timedelta(minutes=1))
                action = result['action_summary']
                self.assertEqual(action['action'], 'WAIT')
                self.assertIn(reason, action['reason'])
                self.assertEqual(action['details']['audit_age_seconds'], 60)
                self.assertEqual(action['details']['audit_status'], state)

    def test_a_previous_date_is_explicit_and_no_market_open_claim_is_invented(self):
        earlier = NOW - timedelta(days=1)
        self.audit('no_entry', 'Prior saved check only', earlier)
        result = enrich_trading_status(self.trading.status(now=NOW), self.config, now=NOW)
        # Current campaign start excludes the old generation's earlier audits.
        self.assertIsNone(result['scan_health']['latest_entry_scan'])
        self.config.SWING_CAMPAIGN_START_DATE = '2026-12-21'
        status = self.trading.status(now=NOW)
        status['start_date'] = '2026-12-21'
        result = enrich_trading_status(status, self.config, now=NOW)
        self.assertIn('2026-12-27', result['action_summary']['reason'])
        self.assertIn('No entry check is recorded for the current', result['action_summary']['reason'])
        self.assertNotIn('market is closed', result['action_summary']['reason'].lower())

    def test_future_audit_cannot_explain_a_current_no_trade_decision(self):
        self.audit(stamp=NOW + timedelta(minutes=1))
        result = enrich_trading_status(self.trading.status(now=NOW), self.config, now=NOW)
        self.assertIn('invalid or future date', result['action_summary']['reason'])

    def test_delivered_proposal_is_review_not_a_recorded_holding(self):
        proposal = self.proposal('trading')
        self.proposals('trading').mark_delivered(proposal['id'], now=NOW)
        result = enrich_trading_status(self.trading.status(now=NOW), self.config, now=NOW)
        self.assertEqual(result['action_summary']['action'], 'REVIEW BUY PROPOSALS')
        self.assertEqual(result['proposal_summary']['open'], 1)
        self.assertEqual(result['positions'], [])
        self.assertEqual(result['cash'], 25000)

    def test_trading_hold_includes_exit_conditions_and_stale_mark_warning(self):
        candidate = dict(symbol='ABC', entry_price=100, stop_loss=95, target_price=112.5,
                         sector='Technology', generated_at=NOW.isoformat())
        self.trading.process_scan([candidate], {'ABC': {'price': 100, 'observed_at': NOW.isoformat()}}, now=NOW)
        status = self.trading.status(now=NOW + timedelta(minutes=6))
        result = enrich_trading_status(status, self.config, now=NOW + timedelta(minutes=6))
        self.assertEqual(result['action_summary']['action'], 'HOLD')
        self.assertEqual(result['action_summary']['details']['hold_conditions'][0]['stop_loss'], 95)
        self.assertIn('fresh check', result['action_summary']['reason'])

    def test_unknown_income_reviews_explain_wait_and_do_not_manufacture_passes(self):
        status = self.income.status(now=NOW)
        previous = deepcopy(status)
        result = enrich_dividend_status(status, self.config, now=NOW)
        self.assertEqual(status, previous)
        self.assertEqual(result['action_summary']['action'], 'WAIT')
        self.assertIn('10 dividend candidates need', result['action_summary']['reason'])
        self.assertTrue(all(check['status'] == 'UNKNOWN' for check in result['safety_checks'].values()))

    def test_passed_financial_reviews_do_not_replace_unverified_future_dates(self):
        self.all_reviews()
        result = enrich_dividend_status(self.income.status(now=NOW), self.config, now=NOW)
        self.assertEqual(result['action_summary']['action'], 'WAIT')
        self.assertIn('Verified upcoming', result['action_summary']['reason'])
        self.assertIn('JNJ', result['missing_verified_future_events'])
        self.assertTrue(all(result['safety_checks'][symbol]['status'] == 'PASS' for symbol in CANDIDATES))

    def test_reviewed_held_alternative_is_hold_and_uses_its_actual_safety_review(self):
        status = self.income.record_paper_buy('ABBV', 1, 100, NOW, 'Offline alternate paper price', now=NOW)
        DividendSafetyStore(self.income.db_path, config=self.config).record_review(
            'ABBV', financial_review('ABBV'), now=NOW)
        result = enrich_dividend_status(status, self.config, now=NOW)
        self.assertEqual(set(result['safety_checks']), set(REVIEWED_CANDIDATES))
        self.assertEqual(result['safety_checks']['ABBV']['status'], 'PASS')
        self.assertEqual(result['action_summary']['action'], 'HOLD')
        self.assertEqual(result['action_summary']['details']['review_held_symbols'], [])

    def test_unheld_alternatives_do_not_block_passing_initial_allocation_reviews(self):
        self.all_reviews()
        with patch('portfolio_actions.load_reference', return_value=future_reference()):
            result = enrich_dividend_status(self.income.status(now=NOW), self.config, now=NOW)
        self.assertEqual(result['safety_checks']['ABBV']['status'], 'UNKNOWN')
        self.assertEqual(result['action_summary']['details']['needs_financial_review'], [])
        self.assertNotIn('ABBV', result['missing_verified_future_events'])
        self.assertIn('waiting for a fresh session price', result['action_summary']['reason'])

    def test_recorded_alternative_dates_remain_visible_when_bundled_reference_is_unavailable(self):
        status = self.income.record_paper_buy('ABBV', 1, 100, NOW, 'Offline alternate paper price', now=NOW)
        DividendSafetyStore(self.income.db_path, config=self.config).record_review(
            'ABBV', financial_review('ABBV'), now=NOW)
        self.income.record_dividend('ABBV', 1, '2027-01-08', '2027-01-15',
            '2026-12-20T12:00:00Z', SOURCE, payments_per_year=4, tax_character='dividend', now=NOW)
        before = self.income.status(NOW)
        with patch('portfolio_actions.load_reference', side_effect=RuntimeError('Reference unavailable')):
            result = enrich_dividend_status(status, self.config, now=NOW)
        self.assertEqual(result['action_summary']['action'], 'HOLD')
        self.assertNotIn('ABBV', result['missing_verified_future_events'])
        dates = result['action_summary']['details']['verified_event_sources']
        self.assertEqual(dates['ABBV']['basis'], 'Recorded issuer-sourced declaration')
        self.assertEqual(self.income.status(NOW), before)

    def test_recorded_alternative_dates_require_a_trusted_current_declaration(self):
        status = self.income.record_paper_buy('ABBV', 1, 100, NOW, 'Offline alternate paper price', now=NOW)
        DividendSafetyStore(self.income.db_path, config=self.config).record_review(
            'ABBV', financial_review('ABBV'), now=NOW)
        self.income.record_dividend('ABBV', 1, '2027-01-08', '2027-01-15',
            '2026-12-20T12:00:00Z', 'https://attacker.example/payout', payments_per_year=4,
            tax_character='dividend', now=NOW)
        with patch('portfolio_actions.load_reference', return_value=future_reference()):
            result = enrich_dividend_status(status, self.config, now=NOW)
        self.assertIn('ABBV', result['missing_verified_future_events'])
        self.assertEqual(result['action_summary']['action'], 'HOLD')

    def test_unknown_held_income_position_requires_review_without_a_sell_claim(self):
        status = self.income.record_paper_buy('JNJ', 1, 100, NOW, 'Offline paper test price', now=NOW)
        result = enrich_dividend_status(status, self.config, now=NOW)
        self.assertEqual(result['action_summary']['action'], 'REVIEW')
        self.assertNotIn('SELL', result['action_summary']['action'])
        self.assertIn('Missing information does not trigger a sale', result['action_summary']['reason'])

    def test_verified_cut_in_an_existing_holding_requires_sell_review_not_an_automatic_sale(self):
        status = self.income.record_paper_buy('JNJ', 1, 100, NOW, 'Offline paper test price', now=NOW)
        review = financial_review('JNJ')
        review['dividend_history']['cut_or_suspension'] = True
        DividendSafetyStore(self.income.db_path, config=self.config).record_review('JNJ', review, now=NOW)
        result = enrich_dividend_status(status, self.config, now=NOW)
        self.assertEqual(result['action_summary']['action'], 'SELL REVIEW')
        self.assertIn('JNJ', result['action_summary']['details']['blocked_held_symbols'])
        self.assertEqual(len(self.income.status(now=NOW)['positions']), 1)

    def test_safe_recorded_income_holding_is_hold_even_if_unheld_candidates_need_work(self):
        status = self.income.record_paper_buy('JNJ', 1, 100, NOW, 'Offline paper test price', now=NOW)
        DividendSafetyStore(self.income.db_path, config=self.config).record_review('JNJ', financial_review('JNJ'), now=NOW)
        result = enrich_dividend_status(status, self.config, now=NOW)
        self.assertEqual(result['action_summary']['action'], 'HOLD')

    def test_unsafe_outstanding_proposal_is_not_promoted_for_approval(self):
        self.proposal('dividend', 'JNJ')
        result = enrich_dividend_status(self.income.status(now=NOW), self.config, now=NOW)
        self.assertEqual(result['action_summary']['action'], 'WAIT')
        self.assertIn('do not approve', result['action_summary']['reason'])

    def test_safe_income_proposal_requires_review_and_does_not_purchase(self):
        self.all_reviews()
        self.proposal('dividend', 'JNJ')
        with patch('portfolio_actions.load_reference', return_value=future_reference()):
            result = enrich_dividend_status(self.income.status(now=NOW), self.config, now=NOW)
        self.assertEqual(result['action_summary']['action'], 'REVIEW BUY PROPOSALS')
        self.assertEqual(result['positions'], [])

    def test_missing_current_ledgers_are_not_recreated_by_status_enrichment(self):
        missing_trading = Path(self.temp.name) / 'not-a-book.db'
        self.config.SWING_CAMPAIGN_DB_PATH = str(missing_trading)
        missing_income = Path(self.temp.name) / 'also-not-a-book.db'
        self.config.DIVIDEND_PORTFOLIO_DB_PATH = str(missing_income)
        for function in (enrich_trading_status, enrich_dividend_status):
            result = function({'positions': [], 'status': 'active'}, self.config, now=NOW)
            self.assertEqual(result['action_summary']['action'], 'WAIT')
            self.assertIn('ledger unavailable', result['action_summary']['reason'].lower())
        self.assertFalse(missing_trading.exists())
        self.assertFalse(missing_income.exists())

    def test_failed_proposal_read_is_unknown_instead_of_zero_active_proposals(self):
        self.all_reviews()
        with patch('portfolio_actions.PaperProposalStore', side_effect=ValueError('wrong generation')):
            for function, status in ((enrich_trading_status, self.trading.status(now=NOW)),
                                     (enrich_dividend_status, self.income.status(now=NOW))):
                result = function(status, self.config, now=NOW)
                self.assertFalse(result['proposal_summary']['available'])
                self.assertIn('proposal status unavailable', result['action_summary']['reason'].lower())


if __name__ == '__main__':
    unittest.main()
