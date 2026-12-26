"""Production swing monitoring proposes buys without assuming user approval."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from config import Config
from swing_campaign import SwingCampaign
from swing_runner import SwingCampaignMonitor, format_campaign_signal
from trade_proposals import PaperProposalStore


NOW = datetime(2026, 12, 28, 16, tzinfo=timezone.utc)


class SwingProposalMonitorTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)
        self.config = SimpleNamespace(**{key: getattr(Config, key) for key in dir(Config) if key.isupper()})
        self.config.SWING_CAMPAIGN_DB_PATH = str(Path(self.temp.name) / 'trading.db')
        self.config.DIVIDEND_PORTFOLIO_DB_PATH = str(Path(self.temp.name) / 'income.db')
        self.config.SWING_CAMPAIGN_ENABLED = True
        self.config.SWING_CAMPAIGN_START_DATE = '2026-12-28'
        self.config.PAPER_PROPOSALS_ENABLED = True
        self.config.PAPER_PROPOSAL_VALID_SECONDS = 900
        self.config.PAPER_PROPOSAL_PRICE_BUFFER_PCT = .0025
        self.config.OPENCLAW_ENABLED = True
        self.now = NOW
        self.campaign = SwingCampaign(self.config.SWING_CAMPAIGN_DB_PATH, config=self.config,
                                      clock=lambda: self.now)
        self.calendar = SimpleNamespace(get_session=Mock(return_value={
            'is_trading_day': True, 'open': '09:30', 'close': '16:00'}))
        self.agent = SimpleNamespace(market_calendar=self.calendar, swing_campaign=self.campaign)
        self.notifications = Mock()
        self.notifications.send_openclaw_whatsapp.return_value = True
        self.monitor = SwingCampaignMonitor(self.config, self.campaign, self.agent,
                                            self.notifications, clock=lambda: self.now)
        self.scanner = Mock()
        self.candidate = dict(symbol='ABC', sector='Technology', strategy='momentum_breakout',
                              entry_price=100, stop_loss=95, target_price=112.5,
                              generated_at=(NOW - timedelta(minutes=1)).isoformat(),
                              observed_at=NOW.isoformat(), reason='Trend and price trigger passed')
        self.observation = dict(price=100, observed_at=NOW.isoformat(), reason='Fresh completed minute')
        self.scanner.last_observations = {'ABC': self.observation}
        self.scanner.last_scan = dict(scanned_at=NOW.isoformat(), session_date='2026-12-28',
                                     allow_entries=True, proposals_only=True,
                                     status='proposals_ready', entry_rejections={}, observation_errors={})
        self.scanner.scan.side_effect = lambda **options: {
            **self.campaign.status(now=self.now),
            **({'entry_proposals': [self.candidate]} if options.get('proposals_only') else {})}
        self.scanner_patch = patch('swing_scanner.SwingCampaignScanner', return_value=self.scanner)
        self.scanner_patch.start()
        self.addCleanup(self.scanner_patch.stop)

    def proposals(self):
        return PaperProposalStore(self.campaign.db_path, config=self.config).list(book='trading', now=self.now)

    def assert_no_paper_entry(self):
        status = self.campaign.status(now=self.now)
        self.assertEqual(status['positions'], [])
        self.assertEqual(status['cash'], 25000)
        self.assertEqual(self.campaign.list_pending_signals(), [])

    def test_scanning_without_delivery_never_opens_a_position(self):
        result = self.monitor.scan(deliver=False)
        self.assert_no_paper_entry()
        self.assertEqual(len(result['buy_proposals']), 1)
        self.assertEqual(self.proposals()[0]['status'], 'PENDING_DELIVERY')
        self.notifications.send_openclaw_whatsapp.assert_not_called()
        self.scanner.scan.assert_any_call(allow_entries=False)
        self.scanner.scan.assert_any_call(proposals_only=True)

    def test_successful_delivery_opens_only_the_proposal_for_review(self):
        self.monitor.scan()
        self.assert_no_paper_entry()
        proposal = self.proposals()[0]
        self.assertEqual(proposal['status'], 'OPEN')
        body = self.notifications.send_openclaw_whatsapp.call_args.args[0]
        self.assertIn('PAPER BUY PROPOSAL', body)
        self.assertIn('Delivery is not approval or a purchase', body)
        self.assertIn('only at or below $100.25', body)
        self.assertIn('Review and approve in the dashboard', body)

    def test_failed_delivery_does_not_allow_approval_or_a_fill(self):
        self.notifications.send_openclaw_whatsapp.return_value = False
        self.monitor.scan()
        self.assert_no_paper_entry()
        proposal = self.proposals()[0]
        self.assertEqual(proposal['status'], 'PENDING_DELIVERY')
        store = PaperProposalStore(self.campaign.db_path, config=self.config)
        self.assertIsNone(store.claim_for_execution(proposal['id'], 'trading', now=self.now))

    def test_expired_proposal_is_not_delivered_or_republished_later_that_session(self):
        self.monitor.scan(deliver=False)
        self.now += timedelta(minutes=16)
        self.monitor.scan()
        self.assert_no_paper_entry()
        self.assertEqual(len(self.proposals()), 1)
        self.assertEqual(self.proposals()[0]['status'], 'EXPIRED')
        self.notifications.send_openclaw_whatsapp.assert_not_called()

    def test_size_uses_maximum_price_without_changing_the_original_observation(self):
        self.monitor.scan(deliver=False)
        proposal = self.proposals()[0]
        self.assertEqual(proposal['max_price'], 100.25)
        self.assertEqual(proposal['quantity'], 11)
        self.assertLessEqual(proposal['budget'], 2500)
        self.assertEqual(proposal['evidence']['candidate']['entry_price'], 100)
        self.assertEqual(proposal['evidence']['observation']['price'], 100)
        self.assertEqual(self.observation['price'], 100)
        self.assertIn('not an observed fill', proposal['evidence']['sizing_basis'])

    def test_proposal_expires_at_confirmed_close_instead_of_after_hours(self):
        self.now = NOW.replace(hour=20, minute=55)
        self.candidate['generated_at'] = (self.now - timedelta(minutes=1)).isoformat()
        self.observation['observed_at'] = self.now.isoformat()
        self.monitor.scan(deliver=False)
        self.assertEqual(self.proposals()[0]['valid_until'], '2026-12-28T21:00:00+00:00')

    def test_deduplication_does_not_repeat_a_successfully_delivered_buy_proposal(self):
        self.monitor.scan()
        self.monitor.scan()
        self.assertEqual(len(self.proposals()), 1)
        self.assertEqual(self.notifications.send_openclaw_whatsapp.call_count, 1)
        self.assert_no_paper_entry()

    def test_protective_exit_and_its_message_precede_any_buy_proposal(self):
        held = {**self.candidate, 'symbol': 'HELD'}
        self.campaign.process_scan([held], {'HELD': self.observation}, now=self.now)
        for signal in self.campaign.list_pending_signals():
            self.campaign.mark_signal_delivered(signal['id'])
        events = []
        def scan(**options):
            if options.get('allow_entries') is False:
                events.append('protective exit')
                return self.campaign.process_scan([], {'HELD': {'price': 94, 'observed_at': self.now.isoformat()}}, now=self.now)
            events.append('entry research')
            return {**self.campaign.status(now=self.now), 'entry_proposals': [self.candidate]}
        self.scanner.scan.side_effect = scan
        original = self.monitor._create_entry_proposals
        self.notifications.send_openclaw_whatsapp.side_effect = lambda body: events.append(
            'sell message' if 'PAPER EXIT RECORDED' in body else 'buy proposal message') or True
        with patch.object(self.monitor, '_create_entry_proposals', side_effect=lambda *args:
                          events.append('proposal sizing') or original(*args)):
            self.monitor.scan()
        self.assertEqual(events, ['protective exit', 'entry research', 'proposal sizing', 'sell message', 'buy proposal message'])
        self.assertEqual(self.campaign.status(now=self.now)['positions'], [])

    def test_recorded_buy_receipt_explicitly_says_hold_and_does_not_repeat_buy_instruction(self):
        self.campaign.process_scan([self.candidate], {'ABC': self.observation}, now=self.now)
        message = format_campaign_signal(self.campaign.list_pending_signals()[0])
        self.assertIn('PAPER BUY RECORDED - HOLD', message)
        self.assertIn('Do not buy it again from this receipt', message)
        self.assertNotIn('PAPER BUY PROPOSAL', message)


if __name__ == '__main__':
    unittest.main()
