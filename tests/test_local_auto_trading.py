from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import broker_integration
import portfolio_manager
import trading_agent


class LocalAutoTradingTests(unittest.TestCase):
    def test_broker_disabled_skips_rest_client_even_with_credentials(self):
        config = SimpleNamespace(BROKER_EXECUTION_ENABLED=False, ALPACA_API_KEY="present",
                                 ALPACA_SECRET_KEY="present", ALPACA_BASE_URL="https://api.alpaca.markets")
        with patch.object(broker_integration, "Config", return_value=config), \
             patch.object(broker_integration.tradeapi, "REST") as rest:
            self.assertFalse(broker_integration.AlpacaBroker().is_connected())
            rest.assert_not_called()

    def test_local_entrypoint_refuses_broker_execution(self):
        config = SimpleNamespace(AUTO_TRADE_ENABLED=True, BROKER_EXECUTION_ENABLED=True)
        with patch.object(trading_agent, "Config", config), \
             patch.object(trading_agent, "TradingAgent") as agent, \
             patch("sys.argv", ["trading_agent.py", "--local-auto-trading"]), \
             patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                trading_agent.main()
            agent.assert_not_called()

    def test_local_entrypoint_runs_without_whatsapp_jobs(self):
        config = SimpleNamespace(AUTO_TRADE_ENABLED=True, BROKER_EXECUTION_ENABLED=False)
        with patch.object(trading_agent, "Config", config), \
             patch.object(trading_agent, "TradingAgent") as agent, \
             patch("sys.argv", ["trading_agent.py", "--local-auto-trading"]):
            trading_agent.main()
        agent.assert_called_once_with(portfolio_db_path="auto_simulation.db")
        agent.return_value.start.assert_called_once_with(schedule_alerts=False)
        agent.return_value.notifications.enable_openclaw.assert_called_once_with(False)
        self.assertIsNone(agent.return_value.portfolio_manager.notifications)

    def test_local_cash_restores_realized_pnl_and_existing_commitments(self):
        config = SimpleNamespace(BROKER_EXECUTION_ENABLED=False, MAX_PORTFOLIO_VALUE=10000,
                                 MAX_POSITIONS=5, MAX_POSITION_SIZE=5000, MAX_DAILY_LOSS=500)
        broker = Mock()
        broker.is_connected.return_value = False
        with TemporaryDirectory(ignore_cleanup_errors=True) as folder, \
             patch.object(portfolio_manager, "Config", return_value=config), \
             patch.object(portfolio_manager, "AlpacaBroker", return_value=broker), \
             patch.object(portfolio_manager, "Path", return_value=Path(folder) / "trades.db"):
            portfolio = portfolio_manager.PortfolioManager(Mock())
            self.assertTrue(portfolio.open_position("AAA", 10, 50))
            self.assertTrue(portfolio.close_position("AAA", 55))
            self.assertTrue(portfolio.open_position("BBB", 10, 100))
            restored = portfolio_manager.PortfolioManager(Mock())

        self.assertEqual(list(restored.positions), ["BBB"])
        self.assertEqual(restored.cash_balance, 9050)
        self.assertEqual(restored.daily_pnl, 50)
        self.assertEqual(restored.total_pnl, 50)
        broker.place_order.assert_not_called()
        broker.close_position.assert_not_called()


if __name__ == "__main__":
    unittest.main()
