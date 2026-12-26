from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sqlite3
import unittest
from unittest.mock import Mock, patch

from config import Config
from data_provider import MarketDataProvider
from swing_campaign import SwingCampaign
from swing_runner import SwingCampaignMonitor, campaign_has_started, format_campaign_signal, format_campaign_summary
import daily_digest_runner
import trading_agent


NOW = datetime(2027, 1, 4, 16, 0, tzinfo=timezone.utc)


class SwingIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.config = SimpleNamespace(**{key: getattr(Config, key) for key in dir(Config) if key.isupper()})
        self.config.SWING_CAMPAIGN_DB_PATH = str(Path(self.folder.name) / 'paper.db')
        self.config.SWING_CAMPAIGN_ENABLED = True
        self.config.OPENCLAW_ENABLED = True
        self.campaign = SwingCampaign(self.config.SWING_CAMPAIGN_DB_PATH, self.config, clock=lambda: NOW)

    def monitor(self, now=NOW, **options):
        return SwingCampaignMonitor(config=self.config, campaign=self.campaign, clock=lambda: now, **options)

    def open_paper_position(self):
        pick = dict(symbol='AAA', entry_price=100, stop_loss=95, target_price=112.5,
                    generated_at=NOW.isoformat(), sector='Technology', strategy='momentum_breakout')
        self.campaign.process_scan([pick], {'AAA': dict(price=100, observed_at=NOW.isoformat())}, now=NOW)

    def test_scheduled_campaign_does_not_construct_market_or_execution_context(self):
        monitor = self.monitor(now=datetime(2026, 12, 18, tzinfo=timezone.utc))
        with patch.object(monitor, '_context') as context, patch.object(monitor, '_deliver_pending') as delivery:
            result = monitor.scan(refresh_research=True)
        self.assertEqual(result['status'], 'scheduled')
        self.assertEqual(result['equity'], 25000)
        context.assert_not_called()
        delivery.assert_not_called()

    def test_exit_scan_precedes_delivery_and_research_stays_in_background(self):
        events = []
        monitor = self.monitor(agent=SimpleNamespace())
        status = self.campaign.status(NOW)
        scanner = Mock()
        scanner.scan.side_effect = lambda **kwargs: events.append('exits' if kwargs.get('allow_entries') is False else 'entries') or status
        scanner.last_scan = {}
        with patch('swing_scanner.SwingCampaignScanner', return_value=scanner), \
             patch.object(monitor, '_session_open', return_value=True), \
             patch.object(monitor, '_research_due', return_value=True), \
             patch.object(monitor, '_start_research', side_effect=lambda: events.append('background research')), \
             patch.object(monitor, '_deliver_pending', side_effect=lambda: events.append('delivery')):
            monitor.scan(refresh_research=True)
        self.assertEqual(events, ['exits', 'background research', 'entries', 'delivery'])

    def test_failed_delivery_is_pending_until_a_later_success(self):
        self.open_paper_position()
        notifications = Mock()
        notifications.send_openclaw_whatsapp.side_effect = [False, True]
        monitor = self.monitor(notifications=notifications)
        with patch.object(monitor, '_session_open', return_value=False):
            monitor.scan()
            self.assertEqual(len(self.campaign.list_pending_signals()), 1)
            monitor.scan()
        self.assertEqual(self.campaign.list_pending_signals(), [])
        self.assertIn('12 shares @ $100.00', notifications.send_openclaw_whatsapp.call_args.args[0])
        self.assertIn('Stop $95.00 | Target $112.50', notifications.send_openclaw_whatsapp.call_args.args[0])

    def test_closed_or_unconfirmed_session_never_scans_prices(self):
        calendar = Mock()
        calendar.get_session.return_value = {'is_trading_day': True, 'source': 'fallback'}
        monitor = self.monitor(agent=SimpleNamespace(market_calendar=calendar))
        with patch('swing_scanner.SwingCampaignScanner') as scanner:
            result = monitor.scan(deliver=False)
        self.assertIn('outside confirmed', result['scan_skipped'])
        scanner.assert_not_called()
        calendar.get_session.return_value = {'is_trading_day': True, 'open': '09:30', 'close': '13:00'}
        self.assertFalse(monitor._session_open(NOW.replace(hour=18, minute=1)))
        self.assertTrue(monitor._session_open(NOW))

    def test_competing_monitor_cannot_scan_or_send_twice(self):
        monitor = self.monitor()
        with closing(sqlite3.connect(self.campaign.db_path)) as conn, conn:
            conn.execute('INSERT INTO campaign_scan_lock VALUES (1, ?, ?)',
                         ('another', (NOW + timedelta(minutes=10)).isoformat()))
        with patch.object(monitor, '_context') as context, patch.object(monitor, '_deliver_pending') as delivery:
            result = monitor.scan()
        self.assertIn('another monitor', result['scan_skipped'])
        context.assert_not_called()
        delivery.assert_not_called()

    def test_real_ledger_sell_fields_format_with_net_costs(self):
        self.open_paper_position()
        self.campaign.process_scan([], {'AAA': dict(price=113, observed_at=NOW.isoformat())}, now=NOW)
        signals = self.campaign.list_pending_signals()
        message = format_campaign_signal(signals[-1])
        self.assertTrue(message.startswith('GENERAL TRADING | PAPER\n'))
        self.assertIn('PAPER SELL: AAA', message)
        self.assertIn('12 shares @ $112.50', message)
        self.assertIn('Net modeled P/L $+148.72', message)
        self.assertIn('Target reached', message)
        summary = format_campaign_summary(self.campaign.status(NOW))
        self.assertTrue(summary.startswith('GENERAL TRADING | $25,000.00 PAPER\n'))
        self.assertIn('Open positions 0', summary)

    def test_intraday_cache_expires_before_a_protective_scan_goes_stale(self):
        provider = MarketDataProvider.__new__(MarketDataProvider)
        minute, daily = object(), object()
        timestamp = datetime.now() - timedelta(seconds=60)
        provider._history_cache = {
            ('alpaca', 'AAA', '5d', '1m'): {'data': minute, 'ts': timestamp},
            ('alpaca', 'AAA', '1y', '1d'): {'data': daily, 'ts': timestamp},
        }
        self.assertIsNone(provider._history_cache_get('alpaca', 'AAA', '5d', '1m'))
        self.assertIs(provider._history_cache_get('alpaca', 'AAA', '1y', '1d'), daily)

    def test_alert_mode_cannot_automatically_liquidate_legacy_broker_positions(self):
        agent = trading_agent.TradingAgent.__new__(trading_agent.TradingAgent)
        agent.config = SimpleNamespace(AUTO_TRADE_ENABLED=False)
        agent.last_scan_time = datetime.min
        agent.scan_interval = 300
        agent.portfolio_manager = Mock()
        agent.auto_watchlist_enabled = False
        agent._scan_watchlist = Mock()
        agent._execute_trades = Mock()
        agent.logger = Mock()
        agent._trading_loop()
        agent.portfolio_manager.update_positions.assert_called_once()
        agent.portfolio_manager.check_stop_loss_take_profit.assert_not_called()
        agent.portfolio_manager.should_liquidate_for_risk.assert_not_called()
        agent.portfolio_manager.liquidate_all_positions.assert_not_called()

    def test_eod_campaign_summary_keeps_period_snapshots(self):
        calendar = Mock()
        calendar.is_last_trading_day_of_week.return_value = True
        calendar.is_last_trading_day_of_month.return_value = False
        with patch.object(daily_digest_runner, 'campaign_has_started', return_value=True), \
             patch.object(daily_digest_runner, 'send_campaign_summary_once', return_value=True) as summary, \
             patch.object(daily_digest_runner, 'send_period_summary_once', return_value=True) as period, \
             patch.object(daily_digest_runner, 'MarketCalendar', return_value=calendar):
            self.assertTrue(daily_digest_runner.send_eod_summary_once(dry_run=True))
        summary.assert_called_once_with(dry_run=True, label='EOD')
        period.assert_called_once_with('WEEK', dry_run=True)

    def test_campaign_suppresses_unfunded_legacy_scheduled_alerts(self):
        with patch.object(daily_digest_runner, 'campaign_has_started', return_value=True), \
             patch.object(daily_digest_runner, 'send_trading_research_once', return_value=True) as research, \
             patch.object(daily_digest_runner, 'TradingAgent') as agent, \
             patch.object(daily_digest_runner, 'TradeSimulationEngine') as legacy:
            self.assertTrue(daily_digest_runner.monitor_entry_alerts_once())
            self.assertTrue(daily_digest_runner.monitor_council_alerts_once())
            self.assertTrue(daily_digest_runner.send_digest_once())
            self.assertTrue(daily_digest_runner.capture_open_simulation_once())
        research.assert_called_once_with()
        agent.assert_not_called()
        legacy.assert_not_called()

    def test_start_date_uses_eastern_calendar_day(self):
        self.assertFalse(campaign_has_started(self.config, datetime(2026, 12, 21, 0, 30, tzinfo=timezone.utc)))
        self.assertTrue(campaign_has_started(self.config, datetime(2026, 12, 21, 5, 0, tzinfo=timezone.utc)))


if __name__ == '__main__':
    unittest.main()
