from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from dividend_runner import DividendPortfolioMonitor


class DividendFundMonitorTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temporary.cleanup)
        self.now = datetime(2026, 12, 31, 15, 5, tzinfo=timezone.utc)
        self.config = SimpleNamespace(DIVIDEND_ALLOCATION_PROFILE='etf_60_40',
                                      DIVIDEND_PORTFOLIO_DB_PATH=str(Path(temporary.name) / 'funds.db'),
                                      DIVIDEND_PORTFOLIO_ENABLED=True, DIVIDEND_SAFETY_REQUIRED=True,
                                      DIVIDEND_REQUIRE_VERIFIED_EVENT=True,
                                      DIVIDEND_PORTFOLIO_START_DATE='2026-12-31', OPENCLAW_ENABLED=True)
        self.provider = Mock()
        self.provider.get_intraday_data.side_effect = self.bars
        self.calendar = Mock()
        self.calendar.get_session.return_value = {'is_trading_day': True, 'open': '09:30', 'close': '16:00'}
        self.notifications = Mock()
        self.notifications.send_openclaw_whatsapp.return_value = True
        self.monitor = self.create_monitor()
        reference = patch('dividend_fund_reference.fund_reference', side_effect=self.reference)
        reference.start()
        self.addCleanup(reference.stop)

    def create_monitor(self):
        return DividendPortfolioMonitor(config=self.config, provider=self.provider, calendar=self.calendar,
                                        notifications=self.notifications, clock=lambda: self.now)

    def bars(self, symbol, **_):
        return pd.DataFrame({'Close': [40 if symbol == 'SCHD' else 80]},
                            index=pd.DatetimeIndex([self.now - timedelta(minutes=1)]))

    @staticmethod
    def reference(now, config):
        return {'as_of': '2026-12-30', 'market_data': {'status': 'ok'}, 'funds': {
            symbol: {'latest_distribution': {'ex_date': '2026-12-15'}, 'events': [],
                     'last_four_income_per_share': 1.5, 'expense_ratio': .0008}
            for symbol in ('SCHD', 'DGRO')}}

    def test_funds_fill_once_and_alert_with_approved_weights(self):
        state = self.monitor.scan(deliver=True)
        self.assertEqual(state['scan_errors'], [])
        self.assertEqual(state['allocation_profile'], 'etf_60_40')
        self.assertEqual(state['allocation_weights'], {'SCHD': .6, 'DGRO': .4})
        self.assertEqual({row['symbol']: row['quantity'] for row in state['positions']}, {'SCHD': 374, 'DGRO': 124})
        self.assertAlmostEqual(state['cash'], 107.56)
        self.assertEqual(state['cash_distributions_received'], 0)
        alerts = self.notifications.send_openclaw_whatsapp.call_args.args[0]
        self.assertIn('60% ($15,000.00)', alerts)
        self.assertIn('40% ($10,000.00)', alerts)
        self.assertIn('DIVIDEND PAPER BUY: SCHD', alerts)
        self.assertIn('DIVIDEND PAPER BUY: DGRO', alerts)
        self.now += timedelta(minutes=5)
        restarted = self.create_monitor()
        self.assertTrue(restarted.status()['safety_checks']['SCHD']['eligible'])
        restarted.scan(deliver=True)
        self.assertEqual(self.notifications.send_openclaw_whatsapp.call_count, 1)
        self.assertEqual(restarted.status()['decision_counts']['HOLD'], 2)

    def test_legacy_confirmation_config_does_not_enable_automatic_fund_entries(self):
        self.config.PAPER_PROPOSALS_ENABLED = True
        state = self.monitor.scan(deliver=False)
        self.assertFalse(state['automatic_purchases'])
        self.assertEqual(state['positions'], [])
        self.assertEqual(state['cash'], 25000)


if __name__ == '__main__':
    unittest.main()
