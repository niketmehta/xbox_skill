"""Portfolio messaging must not turn research or status reads into fills."""

from contextlib import closing
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sqlite3
import unittest
from unittest.mock import Mock, patch

from config import Config
from dividend_portfolio import CANDIDATES, DividendPortfolio
import daily_digest_runner as runner


NOW = datetime(2026, 12, 25, 18, tzinfo=timezone.utc)


class PortfolioNotificationDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)
        self.config = SimpleNamespace(**{key: getattr(Config, key) for key in dir(Config) if key.isupper()})
        self.config.DIVIDEND_PORTFOLIO_DB_PATH = str(Path(self.temp.name) / 'income.db')
        self.config.DIVIDEND_PORTFOLIO_ENABLED = True
        self.config.CONFIRMED_HOLDINGS_DB_PATH = str(Path(self.temp.name) / 'confirmed.db')
        self.config.CONFIRMED_HOLDINGS_ENABLED = False
        self.config.TOP_RECOMMENDATIONS_ENABLED = True
        self.config.TOP_RECOMMENDATIONS_UNIVERSE_SIZE = 100
        self.config.TOP_RECOMMENDATIONS_HORIZON = 'WEEK'
        self.trading = dict(status='active', initial_capital=25000, cash=25000, equity=25000,
                            realized_pnl=0, unrealized_pnl=0, total_pnl=0, positions=[],
                            return_pct=0, drawdown_pct=0, start_date='2026-12-21')
        self.config_patch = patch.object(runner, 'Config', return_value=self.config)
        self.config_patch.start()
        self.addCleanup(self.config_patch.stop)

    def ledger_state(self):
        with closing(sqlite3.connect(self.config.DIVIDEND_PORTFOLIO_DB_PATH)) as conn:
            return (conn.execute('SELECT * FROM dividend_positions ORDER BY symbol').fetchall(),
                    conn.execute('SELECT * FROM dividend_trades ORDER BY id').fetchall(),
                    conn.execute('SELECT cash,dividends_received FROM dividend_meta').fetchone())

    def test_summary_reads_ten_income_holdings_without_trading_or_collecting_income(self):
        income = DividendPortfolio(self.config.DIVIDEND_PORTFOLIO_DB_PATH, config=self.config, clock=lambda: NOW)
        for symbol in CANDIDATES:
            income.record_paper_buy(symbol, 1, 50, NOW, 'Supplied paper test price', now=NOW)
        previous = self.ledger_state()
        with patch.object(runner, 'campaign_status', return_value=self.trading), \
                patch('data_provider.MarketDataProvider') as provider, \
                patch('broker_integration.AlpacaBroker') as broker, \
                patch.object(DividendPortfolio, 'process_payments') as payments:
            body = runner.build_portfolio_summary_message('MIDDAY')
        self.assertIn('GENERAL TRADING', body)
        self.assertIn('DIVIDEND INCOME', body)
        self.assertIn('MAIN', body)
        for symbol in CANDIDATES:
            self.assertIn(symbol, body)
        self.assertEqual(self.ledger_state(), previous)
        provider.assert_not_called()
        broker.assert_not_called()
        payments.assert_not_called()

    def test_missing_income_file_cannot_be_created_and_reported_as_empty(self):
        with patch.object(runner, 'campaign_status', return_value=self.trading), \
                patch('dividend_portfolio.DividendPortfolio') as income, \
                self.assertLogs('daily_digest_runner', level='ERROR'):
            body = runner.build_portfolio_summary_message()
        self.assertIn('unavailable', body.lower())
        self.assertFalse(Path(self.config.DIVIDEND_PORTFOLIO_DB_PATH).exists())
        income.assert_not_called()

    def test_paper_summary_never_reads_or_creates_actual_holdings_when_disabled(self):
        self.config.DIVIDEND_PORTFOLIO_ENABLED = False
        with patch.object(runner, 'campaign_status', return_value=self.trading), \
                patch('confirmed_holdings.ConfirmedHoldingsMonitor') as actual:
            body = runner.build_portfolio_summary_message()
        actual.assert_not_called()
        self.assertFalse(Path(self.config.CONFIRMED_HOLDINGS_DB_PATH).exists())
        self.assertNotIn('CONFIRMED ACTUAL HOLDINGS', body)
        self.assertNotIn('No actual buys recorded', body)

    def test_summary_reads_actual_holdings_only_with_explicit_opt_in(self):
        self.config.DIVIDEND_PORTFOLIO_ENABLED = False
        self.config.CONFIRMED_HOLDINGS_ENABLED = True
        with patch.object(runner, 'campaign_status', return_value=self.trading), \
                patch('confirmed_holdings.ConfirmedHoldingsMonitor') as actual:
            actual.return_value.status.return_value = {'positions': [
                {'book': 'trading', 'symbol': 'XYZ', 'quantity': 2, 'stop_price': 90}]}
            body = runner.build_portfolio_summary_message()
        actual.assert_called_once_with(config=self.config)
        actual.return_value.status.assert_called_once_with()
        self.assertIn('CONFIRMED ACTUAL HOLDINGS', body)
        self.assertIn('XYZ | 2 shares | Stop $90.00', body)

    def test_holiday_skips_research_and_summary_before_fetching_or_sending(self):
        with patch.object(runner, 'should_run_market_job', return_value=False), \
                patch.object(runner, 'campaign_status') as status, \
                patch('data_provider.MarketDataProvider') as provider, \
                patch('notifications.NotificationService') as notifications:
            self.assertTrue(runner.send_trading_research_once())
            self.assertTrue(runner.send_campaign_summary_once())
        status.assert_not_called()
        provider.assert_not_called()
        notifications.assert_not_called()

    def test_daily_research_uses_general_universe_and_no_fill_or_broker_path(self):
        result = {'candidate_count': 2, 'recommendations': [], 'errors': [],
                  'generated_at': NOW.isoformat()}
        with patch.object(runner, 'should_run_market_job', return_value=True), \
                patch.object(runner, 'campaign_status', return_value=self.trading), \
                patch('data_provider.MarketDataProvider') as provider, \
                patch('stock_screener.StockScreener') as screener, \
                patch('trading_strategy.TradingStrategy'), \
                patch('recommendation_engine.TopRecommendationEngine') as engine, \
                patch('notifications.NotificationService') as notifications, \
                patch('broker_integration.AlpacaBroker') as broker, \
                patch('swing_campaign.SwingCampaign.process_scan') as fill, \
                patch('dividend_runner.DividendPortfolioMonitor.scan') as allocate:
            screener.return_value.get_smart_watchlist.return_value = ['NVDA', 'AAPL', 'TSLA']
            engine.return_value.get_top_recommendations.return_value = result
            notifications.return_value.send_openclaw_whatsapp.return_value = True
            self.assertTrue(runner.send_trading_research_once())
        engine.return_value.get_top_recommendations.assert_called_once_with(
            symbols=['NVDA', 'AAPL', 'TSLA'], horizon='WEEK', limit=5, universe_size=100)
        body = notifications.return_value.send_openclaw_whatsapp.call_args.args[0]
        self.assertIn('GENERAL TRADING', body)
        self.assertNotIn('DIVIDEND PAPER BUY', body)
        broker.assert_not_called()
        fill.assert_not_called()
        allocate.assert_not_called()

    def test_analysis_outage_sends_explicit_research_gap_instead_of_empty_trade_claim(self):
        with patch.object(runner, 'should_run_market_job', return_value=True), \
                patch.object(runner, 'campaign_status', return_value=self.trading), \
                patch('data_provider.MarketDataProvider', side_effect=RuntimeError('offline')), \
                patch('notifications.NotificationService') as notifications, \
                self.assertLogs('daily_digest_runner', level='ERROR'):
            notifications.return_value.send_openclaw_whatsapp.return_value = True
            self.assertTrue(runner.send_trading_research_once())
        body = notifications.return_value.send_openclaw_whatsapp.call_args.args[0]
        self.assertIn('unavailable', body.lower())
        self.assertIn('$25,000', body)

    def test_summary_dry_run_prints_both_books_without_notification_service(self):
        with patch.object(runner, 'build_portfolio_summary_message', return_value='TRADING 0 | DIVIDEND 10'), \
                patch('notifications.NotificationService') as notifications, \
                patch('sys.stdout', new_callable=StringIO) as output:
            self.assertTrue(runner.send_campaign_summary_once(dry_run=True))
        self.assertIn('TRADING 0 | DIVIDEND 10', output.getvalue())
        notifications.assert_not_called()


if __name__ == '__main__':
    unittest.main()
