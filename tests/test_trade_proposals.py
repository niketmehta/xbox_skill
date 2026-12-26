from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import shutil
import unittest

from trade_proposals import PaperProposalStore, format_buy_proposal


NOW = datetime(2026, 12, 28, 15, 5, tzinfo=timezone.utc)


class PaperProposalTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'trading.db'
        self.store = PaperProposalStore(self.path, clock=lambda: NOW)

    def create(self, store=None, **changes):
        values = dict(book='trading', symbol='AAPL', quantity=10, max_price=100,
                      stop_loss=95, target_price=112.5, valid_until=NOW + timedelta(minutes=15),
                      reason='Trend, liquidity and risk checks passed.', evidence={'price_as_of': NOW.isoformat()})
        values.update(changes)
        return (store or self.store).create(**values)

    def test_delivery_is_not_a_fill_and_approval_cannot_skip_delivery(self):
        proposal = self.create()
        self.assertEqual(proposal['status'], 'PENDING_DELIVERY')
        self.assertIsNone(self.store.claim_for_execution(proposal['id'], 'trading'))
        delivered = self.store.mark_delivered(proposal['id'])
        self.assertEqual(delivered['status'], 'OPEN')
        self.assertIsNone(delivered['result'])
        claimed = self.store.claim_for_execution(proposal['id'], 'trading')
        self.assertEqual(claimed['status'], 'EXECUTING')
        self.assertEqual(claimed['execution_key'], proposal['execution_key'])
        self.assertIsNone(self.store.claim_for_execution(proposal['id'], 'trading'))

    def test_expired_pending_or_delivered_proposal_is_never_claimed(self):
        proposal = self.create()
        expired = NOW + timedelta(minutes=15)
        self.assertEqual(self.store.mark_delivered(proposal['id'], now=expired)['status'], 'EXPIRED')
        self.assertIsNone(self.store.claim_for_execution(proposal['id'], 'trading', now=expired))
        another = self.create(symbol='MSFT')
        self.store.mark_delivered(another['id'])
        self.assertIsNone(self.store.claim_for_execution(another['id'], 'trading', now=expired))
        self.assertEqual(self.store.get(another['id'], now=expired)['status'], 'EXPIRED')

    def test_create_deduplicates_the_session_and_does_not_reopen_rejection(self):
        first = self.create()
        rejected = self.store.reject(first['id'], book='trading')
        self.assertEqual(rejected['status'], 'REJECTED')
        again = self.create(quantity=20, max_price=101)
        self.assertEqual(first['id'], again['id'])
        self.assertEqual(again['quantity'], 10)
        self.assertEqual(again['status'], 'REJECTED')
        self.assertEqual(len(self.store.list()), 1)

    def test_portfolio_mismatch_is_rejected_without_mutating_proposal(self):
        proposal = self.create()
        for action in (lambda: self.store.get(proposal['id'], book='dividend'),
                       lambda: self.store.claim_for_execution(proposal['id'], 'dividend'),
                       lambda: self.store.reject(proposal['id'], book='dividend'),
                       lambda: self.create(book='dividend', stop_loss=None, target_price=None)):
            with self.assertRaises(ValueError):
                action()
        self.assertEqual(self.store.get(proposal['id'])['status'], 'PENDING_DELIVERY')

    def test_config_binds_a_fresh_store_before_first_proposal(self):
        path = Path(self.temp.name) / 'income.db'
        config = SimpleNamespace(DIVIDEND_PORTFOLIO_DB_PATH=str(path), SWING_CAMPAIGN_DB_PATH=str(self.path))
        income = PaperProposalStore(path, config=config, clock=lambda: NOW)
        with self.assertRaises(ValueError):
            self.create(store=income)
        proposal = self.create(store=income, book='dividend', symbol='O', stop_loss=None, target_price=None)
        self.assertEqual(proposal['book'], 'dividend')

    def test_old_proposals_cannot_be_copied_into_another_ledger_generation(self):
        self.create()
        copied = Path(self.temp.name) / 'new_campaign.db'
        shutil.copy2(self.path, copied)
        with self.assertRaisesRegex(ValueError, 'different ledger path'):
            PaperProposalStore(copied)

    def test_only_one_concurrent_approval_can_claim_a_delivered_proposal(self):
        proposal = self.create()
        self.store.mark_delivered(proposal['id'])
        second = PaperProposalStore(self.path, clock=lambda: NOW)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda store: store.claim_for_execution(proposal['id'], 'trading'),
                                    [self.store, second]))
        self.assertEqual(sum(result is not None for result in results), 1)

    def test_committed_fill_can_be_reconciled_once_after_restart(self):
        proposal = self.create()
        self.store.mark_delivered(proposal['id'])
        self.store.claim_for_execution(proposal['id'], 'trading')
        reopened = PaperProposalStore(self.path, clock=lambda: NOW + timedelta(hours=2))
        self.assertIsNone(reopened.claim_for_execution(proposal['id'], 'trading'))
        self.assertEqual(reopened.get(proposal['id'])['status'], 'EXECUTING')
        filled = reopened.complete(proposal['id'], {'trade_id': 7, 'execution_key': proposal['execution_key']})
        self.assertEqual(filled['status'], 'FILLED')
        again = reopened.complete(proposal['id'], {'trade_id': 99})
        self.assertEqual(again['result']['trade_id'], 7)
        self.assertEqual(reopened.reject(proposal['id'])['status'], 'FILLED')

    def test_unclaimed_completion_is_blocked_and_failed_claim_never_retries(self):
        proposal = self.create()
        with self.assertRaises(ValueError):
            self.store.complete(proposal['id'], {'trade_id': 1})
        self.store.mark_delivered(proposal['id'])
        self.store.claim_for_execution(proposal['id'], 'trading')
        self.assertEqual(self.store.fail(proposal['id'], 'Fresh quote exceeded the limit')['status'], 'FAILED')
        self.assertIsNone(self.store.claim_for_execution(proposal['id'], 'trading'))

    def test_bad_prices_expiry_and_evidence_cannot_create_actionable_proposals(self):
        cases = ({'max_price': float('nan')}, {'quantity': True}, {'quantity': .5},
                 {'quantity': -1}, {'max_price': 0}, {'stop_loss': 101}, {'target_price': 99},
                 {'stop_loss': None}, {'valid_until': NOW},
                 {'valid_until': NOW.replace(tzinfo=None)},
                 {'session_date': '2026-12-24'}, {'evidence': {'unsafe': float('inf')}},
                 {'symbol': 'AAPL\nBUY NOW'}, {'book': 'everyone'})
        for values in cases:
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.create(**values)
        self.assertEqual(self.store.list(), [])

    def test_formatter_explains_limit_expiry_approval_and_paper_status(self):
        proposal = self.create(reason='Good trend\n\nnot a promise', evidence={'capital': 25000})
        original = dict(proposal)
        message = format_buy_proposal(proposal)
        self.assertTrue(message.startswith('GENERAL TRADING | PAPER BUY PROPOSAL'))
        self.assertIn('10 shares, only at or below $100.00', message)
        self.assertIn('10:20 AM EST', message)
        self.assertIn('07:20 AM PST', message)
        self.assertIn('Paper book initial capital: $25,000.00', message)
        self.assertIn('R/R 5/10', message)
        self.assertIn('3-10 trading sessions', message)
        self.assertIn('Delivery is not approval or a purchase', message)
        self.assertIn('No brokerage order', message)
        self.assertNotIn('Good trend\n', message)
        self.assertEqual(proposal, original)
        self.assertLessEqual(len(message), 2400)

    def test_income_proposal_has_no_fabricated_stop_or_target(self):
        proposal = self.create(book='dividend', symbol='O', stop_loss=None, target_price=None,
                               horizon='INCOME', reason='Verified dividend safety review passed.')
        message = format_buy_proposal(proposal)
        self.assertIn('DIVIDEND INCOME | PAPER BUY PROPOSAL', message)
        self.assertIn('If approved and filled on paper: HOLD for income', message)
        self.assertNotIn('Stop $', message)

    def test_pending_delivery_omits_delivered_and_expired_items(self):
        first = self.create()
        second = self.create(symbol='MSFT')
        self.store.mark_delivered(first['id'])
        self.assertEqual([row['id'] for row in self.store.pending_delivery()], [second['id']])
        self.assertEqual(self.store.pending_delivery(now=NOW + timedelta(minutes=20)), [])
        self.assertEqual(self.store.get(first['id'], now=NOW + timedelta(minutes=20))['status'], 'EXPIRED')

    def test_future_session_cannot_be_approved_early_or_delivery_backdated(self):
        future = NOW + timedelta(days=1)
        proposal = self.create(session_date=future.date().isoformat(), valid_until=future)
        self.assertEqual(self.store.mark_delivered(proposal['id'], now=NOW - timedelta(seconds=1))['status'],
                         'PENDING_DELIVERY')
        self.store.mark_delivered(proposal['id'])
        self.assertIsNone(self.store.claim_for_execution(proposal['id'], 'trading'))


if __name__ == '__main__':
    unittest.main()
