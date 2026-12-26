from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import daily_digest_runner as runner


class RiskWorkerIndependenceTests(unittest.TestCase):
    def test_price_worker_never_sends_and_survives_financial_review_failure(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = Path(folder)/'income.db'
            path.touch()
            monitor = SimpleNamespace(
                config=SimpleNamespace(DIVIDEND_PORTFOLIO_DB_PATH=str(path), SWING_CAMPAIGN_DB_PATH=str(Path(folder)/'swing.db')),
                scan=Mock(), status=Mock(return_value={'positions': []}), _deliver=Mock())
            stop = Mock()
            stop.is_set.side_effect = [False, False, True]
            with patch.object(runner.time, 'monotonic', side_effect=[0, 1, 60, 61]), \
                    patch('dividend_safety.DividendSafetyStore', side_effect=RuntimeError('Temporary review failure')), \
                    self.assertLogs('daily_digest_runner', level='ERROR'):
                runner.run_confirmed_holdings_worker(monitor, stop)
            self.assertEqual(monitor.scan.call_count, 2)
            monitor.scan.assert_called_with(deliver=False)
            monitor._deliver.assert_not_called()
            self.assertEqual(stop.wait.call_args_list[0].args, (59,))

    def test_delivery_worker_retries_without_running_price_or_order_paths(self):
        monitor = SimpleNamespace(_deliver=Mock(side_effect=[RuntimeError('gateway unavailable'), None]), scan=Mock())
        stop = Mock()
        stop.is_set.side_effect = [False, False, True]
        with self.assertLogs('daily_digest_runner', level='ERROR'):
            runner.run_confirmed_delivery_worker(monitor, stop)
        self.assertEqual(monitor._deliver.call_count, 2)
        monitor.scan.assert_not_called()
        self.assertEqual(stop.wait.call_count, 2)
        stop.wait.assert_called_with(10)


if __name__ == '__main__':
    unittest.main()
