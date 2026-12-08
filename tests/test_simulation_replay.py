import unittest

from simulation_replay import capital_filter, metrics, replay_exit, timestamp


def trade(**changes):
    return {"id": 1, "symbol": "ABC", "trade_date": "2026-05-08",
            "entry_time": "2026-05-08T09:30:00-04:00", "entry_price": 100,
            "quantity": 10, "stop_loss": 98, "exit_target": 105,
            "open_source": "intraday_open", **changes}


def bar(minute, op=100, high=101, low=99, close=100):
    return {"t": f"2026-05-08T13:{minute:02d}:00Z", "o": op, "h": high, "l": low, "c": close}


class ReplayTests(unittest.TestCase):
    def test_parse_alpaca_nanosecond_and_short_fractional_timestamps(self):
        self.assertEqual(
            timestamp("2026-12-08T18:28:20.754302657Z").isoformat(),
            "2026-12-08T18:28:20.754302+00:00",
        )
        self.assertEqual(
            timestamp("2026-12-08T10:28:20.03-08:00").isoformat(),
            "2026-12-08T10:28:20.030000-08:00",
        )

    def test_stop_precedes_later_recovery(self):
        bars = [bar(30, low=97), bar(31, high=106, close=106)]
        self.assertEqual(replay_exit(trade(), bars, cost_bps=0)["gross_pnl"], -20)
        self.assertEqual(replay_exit(trade(), bars, "hold", 0)["gross_pnl"], 60)

    def test_stop_gap_uses_open_and_ambiguous_bar_is_conservative(self):
        self.assertEqual(replay_exit(trade(), [bar(30, op=96, low=95)])["exit_price"], 96)
        result = replay_exit(trade(), [bar(30, high=106, low=97)])
        self.assertTrue(result["ambiguous_bar"])
        self.assertEqual(result["reason"], "STOP")

    def test_target_before_later_stop_is_retained(self):
        self.assertEqual(replay_exit(trade(), [bar(30, high=106), bar(31, low=97)])["reason"], "TARGET")

    def test_close_entry_cannot_use_signal_candle_extremes(self):
        result = replay_exit(trade(open_source="intraday_dip_alert"), [bar(30, high=106, low=97), bar(31)])
        self.assertEqual(result["reason"], "SESSION_END")

    def test_entry_path_ignores_pre_entry_extremes_and_close_entry_signal_bar(self):
        bars = [bar(30, high=110, low=95), bar(31, high=108, low=96), bar(32, high=103, low=99)]
        entry = {
            **trade(), "open_source": "intraday_dip_alert:today_top",
            "entry_time": "2026-05-08T09:31:00-04:00",
        }
        result = replay_exit(entry, bars, "hold")
        self.assertAlmostEqual(result["favorable_excursion_pct"], 3)
        self.assertAlmostEqual(result["adverse_excursion_pct"], 1)
        self.assertAlmostEqual(result["target_distance_pct"], 5)
        self.assertAlmostEqual(result["stop_distance_pct"], 2)
        self.assertFalse(result["target_touched"])
        self.assertFalse(result["stop_touched"])

        open_result = replay_exit({**entry, "open_source": "intraday_open"}, bars, "hold")
        self.assertTrue(open_result["target_touched"])
        self.assertTrue(open_result["stop_touched"])

    def test_costs_on_both_sides(self):
        self.assertAlmostEqual(replay_exit(trade(), [bar(30)], cost_bps=5)["net_pnl"], -1)

    def test_reject_naive_time_and_bad_bracket(self):
        for changes in ({"entry_time": "2026-05-08T09:30:00"}, {"stop_loss": 101}):
            with self.assertRaises(ValueError):
                replay_exit(trade(**changes), [bar(30)])

    def test_capital_and_duplicate_symbol_limits(self):
        row = replay_exit(trade(), [bar(30), bar(31)])
        accepted, rejected = capital_filter([row, {**row, "id": 2}], 10000)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(rejected[0]["reason"], "overlapping_symbol")
        accepted, rejected = capital_filter([row, {**row, "id": 2, "symbol": "DEF"}], 1001)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(rejected[0]["reason"], "insufficient_cash")
        accepted, rejected = capital_filter([row], 1000)
        self.assertEqual(len(accepted), 0)  # Must also fund entry costs.

    def test_daily_drawdown_and_profit_factor(self):
        rows = [{"trade_date": "2026-05-08", "net_pnl": 10},
                {"trade_date": "2026-05-09", "net_pnl": -20}]
        result = metrics(rows)
        self.assertEqual(result["max_daily_closed_drawdown"], 20)
        self.assertEqual(result["profit_factor"], 0.5)


if __name__ == "__main__":
    unittest.main()
