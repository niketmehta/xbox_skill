from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import sqlite3
from unittest.mock import patch

from swing_campaign import SwingCampaign
from scripts.reschedule_swing_campaign import reschedule_campaign


NOW = datetime(2027, 1, 4, 15, 0, tzinfo=timezone.utc)


class SwingCampaignTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "campaign.db"

    def engine(self, **options):
        config = SimpleNamespace(**{"SWING_CAMPAIGN_" + name.upper(): value for name, value in options.items()})
        return SwingCampaign(self.path, config=config, clock=lambda: NOW)

    def candidate(self, symbol="AAA", now=NOW, **changes):
        return {"symbol": symbol, "entry_price": 100, "stop_loss": 95, "target_price": 115,
                "sector": symbol, "strategy": "Trend breakout", "generated_at": now.isoformat(), **changes}

    def observation(self, price=100, now=NOW, **changes):
        return {"price": price, "observed_at": now.isoformat(), **changes}

    def test_fresh_capital_is_scheduled_and_new_year_holiday_has_no_entries(self):
        engine = self.engine()
        self.assertEqual(engine.status(datetime(2026, 12, 18, 15, tzinfo=timezone.utc))["status"], "scheduled")
        holiday = NOW - timedelta(days=3)
        result = engine.process_scan([self.candidate(now=holiday)], {"AAA": self.observation(now=holiday)}, holiday)
        self.assertFalse(result["positions"])
        self.assertEqual(result["cash"], 25000)
        self.assertIn("closed", result["rejections"][0]["reason"])

    def test_no_entries_before_start_even_with_valid_prices(self):
        earlier = datetime(2026, 12, 18, 15, tzinfo=timezone.utc)
        result = self.engine().process_scan([self.candidate(now=earlier)], {"AAA": self.observation(now=earlier)}, earlier)
        self.assertFalse(result["new_entries"])
        self.assertIn("not started", result["rejections"][0]["reason"])

    def test_sizes_using_actual_stop_distance_and_modeled_costs(self):
        result = self.engine().process_scan([self.candidate()], {"AAA": self.observation()}, NOW)
        entry = result["new_entries"][0]
        self.assertEqual(entry["quantity"], 12)
        self.assertLessEqual(entry["stop_risk"], 62.50)
        self.assertAlmostEqual(result["cash"], 23799.4)
        self.assertAlmostEqual(result["equity"], 24999.4)
        self.assertAlmostEqual(result["unrealized_pnl"], -.6)
        self.assertAlmostEqual(result["realized_pnl"] + result["unrealized_pnl"], result["total_pnl"])

    def test_breakout_fill_uses_the_post_research_close_before_the_setup_expires(self):
        engine = self.engine()
        new_research = NOW - timedelta(seconds=40)
        crossed_at = NOW - timedelta(minutes=2)
        fill_at = NOW - timedelta(seconds=15)
        candidate = self.candidate(now=new_research, breakout_confirmed_at=crossed_at.isoformat(),
                                   research_source='momentum_watch', research_run_id='fresh-batch',
                                   research_generated_at=new_research.isoformat(), confidence=31, confidence_floor=30,
                                   score_components={'base_strength': 27, 'setup_reinforcement_points': 4,
                                                     'adjusted_strength': 31})
        result = engine.process_scan([candidate], {'AAA': self.observation(now=fill_at)}, NOW)
        self.assertEqual(len(result['new_entries']), 1)
        self.assertEqual(result['new_entries'][0]['breakout_confirmed_at'], crossed_at.isoformat())
        self.assertEqual(result['new_entries'][0]['entry_observed_at'], fill_at.isoformat())
        self.assertEqual(result['new_entries'][0]['research_source'], 'momentum_watch')
        self.assertEqual(result['new_entries'][0]['score_components']['base_strength'], 27)

    def test_older_price_or_confirmation_cannot_fund_a_breakout(self):
        engine = self.engine()
        new_research = NOW - timedelta(minutes=3)
        for crossing_age, price_age in ((120, 95), (181, 10)):
            with self.subTest(crossing_age=crossing_age, price_age=price_age):
                crossed_at = NOW - timedelta(seconds=crossing_age)
                candidate = self.candidate(now=new_research, breakout_confirmed_at=crossed_at.isoformat())
                fill_at = NOW - timedelta(seconds=price_age)
                result = engine.process_scan([candidate], {'AAA': self.observation(now=fill_at)}, NOW)
                self.assertEqual(result['new_entries'], [])
                self.assertIn('breakout confirmation or entry price became stale', result['rejections'][0]['reason'])

    def test_reserve_cash_and_positions_are_transactional_under_concurrent_scans(self):
        options = dict(risk_per_trade_pct=.1, max_open_risk_pct=.99, sector_cap_pct=.99)
        first, second = self.engine(**options), self.engine(**options)
        def scan(engine, prefix):
            candidates = [self.candidate(f"{prefix}{i}", stop_loss=99) for i in range(10)]
            observations = {c["symbol"]: self.observation() for c in candidates}
            return engine.process_scan(candidates, observations, NOW)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(scan, first, "A"), pool.submit(scan, second, "B")]
            for future in futures:
                future.result()
        result = first.status(NOW)
        self.assertGreaterEqual(result["cash"], 5000)
        self.assertLessEqual(len(result["positions"]), 20)
        self.assertTrue(all(p["quantity"] * p["entry_price"] <= 2500 for p in result["positions"]))
        self.assertAlmostEqual(result["cash"] + sum(p["quantity"] * p["entry_price"] + p["entry_fee"] for p in result["positions"]), 25000)

    def test_aggregate_stop_risk_and_unknown_sector_buckets(self):
        engine = self.engine()
        picks = [self.candidate(f"A{i}") for i in range(20)]
        result = engine.process_scan(picks, {c["symbol"]: self.observation() for c in picks}, NOW)
        self.assertLessEqual(result["open_stop_risk"], 500 + 1e-8)
        # A separate ledger isolates the sector-limit test from the stop-risk test.
        self.path = Path(self.folder.name) / "sector.db"
        engine = self.engine(risk_per_trade_pct=.1, max_open_risk_pct=.5, sector_cap_pct=.1)
        result = engine.process_scan([self.candidate("A", sector=None, stop_loss=99), self.candidate("B", sector="n/a", stop_loss=99)],
                                     {"A": self.observation(), "B": self.observation()}, NOW)
        self.assertEqual(len(result["positions"]), 1)
        self.assertEqual(result["positions"][0]["sector"], "Unknown")

    def test_stop_gap_uses_observed_price_net_costs_and_durable_sell(self):
        engine = self.engine()
        engine.process_scan([self.candidate()], {"AAA": self.observation()}, NOW)
        later = NOW + timedelta(days=1)
        result = engine.process_scan([], {"AAA": self.observation(90, later)}, later)
        self.assertFalse(result["positions"])
        self.assertEqual(result["new_exits"][0]["fill_price"], 90)
        self.assertAlmostEqual(result["realized_pnl"], -121.14)
        self.assertAlmostEqual(result["cash"], 24878.86)
        restarted = self.engine().status(later)
        self.assertEqual(len(restarted["sell_signals"]), 1)
        self.assertEqual(len(restarted["closed_trades"]), 1)
        self.assertEqual(restarted["realized_pnl"], result["realized_pnl"])
        self.assertEqual(restarted["closed_trades"][0]["id"], result["closed_trades"][0]["id"])

    def test_target_fill_is_conservative_and_reentry_same_day_rejected(self):
        engine = self.engine()
        engine.process_scan([self.candidate()], {"AAA": self.observation()}, NOW)
        later = NOW + timedelta(minutes=5)
        result = engine.process_scan([], {"AAA": self.observation(120, later)}, later)
        self.assertEqual(result["new_exits"][0]["fill_price"], 115)
        result = engine.process_scan([self.candidate(now=later)], {"AAA": self.observation(now=later)}, later)
        self.assertFalse(result["new_entries"])
        self.assertIn("reentry", result["rejections"][0]["reason"])

    def test_stale_and_future_prices_cannot_close_or_open_positions(self):
        engine = self.engine()
        engine.process_scan([self.candidate()], {"AAA": self.observation()}, NOW)
        later = NOW + timedelta(minutes=10)
        result = engine.process_scan([self.candidate("BBB", now=later)],
                                     {"AAA": self.observation(90), "BBB": self.observation(now=later + timedelta(seconds=1))}, later)
        self.assertEqual(len(result["positions"]), 1)
        self.assertFalse(result["new_exits"])
        self.assertFalse(result["new_entries"])
        self.assertEqual(result["stale_symbols"], ["AAA"])
        self.assertEqual(result["positions"][0]["last_price"], 100)

    def test_invalid_prices_timestamps_and_old_recommendations_rejected(self):
        engine = self.engine()
        cases = [(self.candidate(), self.observation(float("nan"))),
                 (self.candidate(), self.observation(0)),
                 (self.candidate(), {"price": 100, "observed_at": "2027-01-04T15:00:00"}),
                 (self.candidate(now=NOW - timedelta(days=1)), self.observation()),
                 (self.candidate(now=NOW + timedelta(seconds=1)), self.observation()),
                 (self.candidate(stop_loss=-1), self.observation()),
                 (self.candidate(target_price=99), self.observation())]
        for candidate, observation in cases:
            with self.subTest(observation=observation, candidate=candidate):
                self.assertFalse(engine.process_scan([candidate], {"AAA": observation}, NOW)["new_entries"])

    def test_old_positions_do_not_expire_or_sell_at_end_of_day(self):
        engine = self.engine()
        engine.process_scan([self.candidate()], {"AAA": self.observation()}, NOW)
        for later in (NOW.replace(hour=21), NOW + timedelta(days=60)):
            result = engine.process_scan([], {"AAA": self.observation(101, later)}, later)
            self.assertEqual(len(result["positions"]), 1)
            self.assertFalse(result["new_exits"])

    def test_thesis_exit_generates_sell_before_removing_position(self):
        engine = self.engine()
        engine.process_scan([self.candidate()], {"AAA": self.observation()}, NOW)
        later = NOW + timedelta(minutes=1)
        result = engine.process_scan([], {"AAA": self.observation(101, later, thesis_exit=True, reason="Trend support broke")}, later)
        self.assertFalse(result["positions"])
        self.assertEqual(result["sell_signals"][0]["reason"], "Trend support broke")

    def test_trailing_stop_arms_at_two_R_never_loosens_and_survives_restart(self):
        engine = self.engine()
        engine.process_scan([self.candidate(target_price=150)], {"AAA": self.observation()}, NOW)
        later = NOW + timedelta(minutes=1)
        result = engine.process_scan([], {"AAA": self.observation(110, later, atr=2)}, later)
        self.assertEqual(result["positions"][0]["stop_loss"], 106)
        later += timedelta(minutes=1)
        result = self.engine().process_scan([], {"AAA": self.observation(111, later, atr=5)}, later)
        self.assertEqual(result["positions"][0]["stop_loss"], 106)
        later += timedelta(minutes=1)
        result = self.engine().process_scan([], {"AAA": self.observation(105, later)}, later)
        self.assertEqual(result["new_exits"][0]["reason"], "Trailing stop")
        self.assertEqual(result["new_exits"][0]["fill_price"], 105)

    def test_peak_drawdown_latches_without_liquidating_and_outbox_is_durable(self):
        engine = self.engine(risk_per_trade_pct=.1, max_open_risk_pct=.5)
        engine.process_scan([self.candidate(target_price=500, stop_loss=10)], {"AAA": self.observation()}, NOW)
        later = NOW + timedelta(minutes=1)
        peak = engine.process_scan([], {"AAA": self.observation(200, later)}, later)["peak_equity"]
        later += timedelta(minutes=1)
        result = engine.process_scan([], {"AAA": self.observation(140, later)}, later)
        self.assertEqual(result["status"], "paused")
        self.assertEqual(len(result["positions"]), 1)
        self.assertEqual(result["peak_equity"], peak)
        restarted = self.engine(risk_per_trade_pct=.1, max_open_risk_pct=.5)
        later += timedelta(minutes=1)
        result = restarted.process_scan([], {"AAA": self.observation(220, later)}, later)
        self.assertEqual(result["status"], "paused")
        pending = restarted.list_pending_signals()
        self.assertEqual([p["action"] for p in pending], ["BUY", "PAUSE"])
        self.assertTrue(restarted.mark_signal_delivered(pending[0]["id"]))
        self.assertEqual([p["action"] for p in restarted.list_pending_signals()], ["PAUSE"])

    def test_initial_capital_drawdown_pauses_new_buys_and_cannot_reset_policy(self):
        engine = self.engine(risk_per_trade_pct=.1, max_open_risk_pct=.5)
        engine.process_scan([self.candidate(stop_loss=10, target_price=500)], {"AAA": self.observation()}, NOW)
        later = NOW + timedelta(minutes=1)
        result = engine.process_scan([self.candidate("BBB", now=later)], {"AAA": self.observation(40, later), "BBB": self.observation(now=later)}, later)
        self.assertEqual(result["status"], "paused")
        self.assertFalse(result["new_entries"])
        self.assertFalse(result["new_exits"])
        with self.assertRaisesRegex(ValueError, "frozen"):
            self.engine(capital=30000)

    def test_delayed_scan_does_not_reconstruct_unobserved_target_touches(self):
        engine = self.engine()
        engine.process_scan([self.candidate()], {"AAA": self.observation()}, NOW)
        later = NOW + timedelta(days=1)
        result = engine.process_scan([], {"AAA": self.observation(101, later)}, later)
        self.assertFalse(result["new_exits"])
        self.assertEqual(len(engine.list_pending_signals()), 1)

    def test_explicit_reschedule_preserves_pristine_balance_and_audits_change(self):
        self.engine(start_date='2027-01-01')
        today = datetime(2026, 12, 19, 16, tzinfo=timezone.utc)
        with patch('scripts.reschedule_swing_campaign.Config.SWING_CAMPAIGN_ENABLED', True):
            result = reschedule_campaign(self.path, '2026-12-21', now=today)
        self.assertEqual(result['status'], 'scheduled')
        self.assertEqual(result['start_date'], '2026-12-21')
        self.assertEqual(result['cash'], 25000)
        self.assertEqual(result['total_pnl'], 0)
        with closing(sqlite3.connect(self.path)) as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM campaign_policy_changes').fetchone()[0], 1)
        self.assertEqual(self.engine().status(today)['start_date'], '2026-12-21')

    def test_reschedule_cannot_erase_closed_trade_history(self):
        engine = self.engine()
        engine.process_scan([self.candidate()], {'AAA': self.observation()}, NOW)
        later = NOW + timedelta(minutes=1)
        closed = engine.process_scan([], {'AAA': self.observation(120, later)}, later)
        with self.assertRaisesRegex(ValueError, 'untouched'):
            engine.reschedule_start_date('2027-01-05', now=later)
        self.assertEqual(engine.status(later)['realized_pnl'], closed['realized_pnl'])
        self.assertEqual(len(engine.status(later)['closed_trades']), 1)

    def test_reschedule_rejects_backdating_without_changing_policy(self):
        engine = self.engine(start_date='2027-01-01')
        today = datetime(2026, 12, 22, 16, tzinfo=timezone.utc)
        with self.assertRaisesRegex(ValueError, 'backdated'):
            engine.reschedule_start_date('2026-12-21', now=today)
        self.assertEqual(engine.status(today)['start_date'], '2027-01-01')


if __name__ == "__main__":
    unittest.main()
