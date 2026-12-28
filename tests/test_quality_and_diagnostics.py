"""Offline checks for source timestamps, missing facts and durable no-action evidence."""

from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from data_provider import MarketDataProvider
from scan_health import read_scan_health, record_scan_health
from swing_scanner import SwingCampaignScanner
from trading_strategy import TradingStrategy


NOW = datetime(2026, 12, 24, 17, 55, tzinfo=timezone.utc)


class QuoteQualityTests(unittest.TestCase):
    def provider(self):
        provider = MarketDataProvider.__new__(MarketDataProvider)
        provider.logger = logging.getLogger('quality_test')
        provider.config = SimpleNamespace(ALPACA_DATA_FEED='iex', ALPHA_VANTAGE_API_KEY='offline-test')
        provider._fetch_alpaca_history = Mock(return_value=pd.DataFrame())
        return provider

    def test_daily_fallback_preserves_source_date_instead_of_faking_live_timestamp(self):
        frame = pd.DataFrame({'Close': [100, 102], 'Volume': [200, 300]},
                             index=pd.to_datetime(['2026-12-23', '2026-12-24']))
        with patch('data_provider.datetime') as clock:
            clock.now.return_value = NOW
            result = self.provider()._quote_from_history('ABC', frame, 'alpaca_daily_fallback')
        self.assertEqual(result['observed_at'], '2026-12-24')
        self.assertIsNone(result['timestamp'])
        self.assertEqual(result['fetched_at'], NOW.isoformat())
        self.assertEqual(result['data_status'], 'historical')
        self.assertEqual(result['timestamp_precision'], 'session_date')
        self.assertTrue(result['is_stale'])

    def test_missing_daily_date_and_invalid_prices_are_not_fresh_observations(self):
        provider = self.provider()
        undated = pd.DataFrame({'Close': [100, 102]})
        result = provider._quote_from_history('ABC', undated, 'fallback')
        self.assertEqual(result['data_status'], 'unavailable')
        self.assertIsNone(result['observed_at'])
        for price in (float('nan'), float('inf'), -1, 0):
            with self.subTest(price=price):
                self.assertEqual(provider._quote_from_history('ABC', pd.DataFrame({'Close': [100, price]}), 'fallback'), {})

    def test_daily_quote_paths_use_actual_session_dates(self):
        provider = self.provider()
        provider._fetch_stooq_history = Mock(return_value=pd.DataFrame(
            {'Close': [100, 101], 'Volume': [10, 12]},
            index=pd.to_datetime(['2026-12-23', '2026-12-24'])))
        stooq = provider._get_stooq_quote('ABC')
        provider._http = Mock()
        provider._http.get.return_value.json.return_value = {'Global Quote': {
            '05. price': '101', '08. previous close': '100', '06. volume': '12',
            '07. latest trading day': '2026-12-24'}}
        alpha = provider._get_alpha_vantage_quote('ABC')
        for quote in (stooq, alpha):
            self.assertEqual(quote['observed_at'], '2026-12-24')
            self.assertIsNone(quote['timestamp'])
            self.assertEqual(quote['data_status'], 'historical')

    def test_snapshot_price_never_borrows_an_unrelated_quote_timestamp(self):
        provider = self.provider()
        provider._get_alpaca_api = Mock(return_value=SimpleNamespace(get_snapshot=Mock(return_value=SimpleNamespace(
            latest_trade=SimpleNamespace(price=100),
            latest_quote=SimpleNamespace(bid_price=99, ask_price=101, timestamp=NOW),
            daily_bar=None, prev_daily_bar=SimpleNamespace(close=99)))))
        result = provider._get_alpaca_quote('ABC')
        self.assertEqual(result['current_price'], 100)
        self.assertEqual(result['data_status'], 'unavailable')
        self.assertIsNone(result['timestamp'])
        self.assertEqual(result['volume_coverage'], 'single_exchange')

    def test_naive_and_future_source_instants_are_unavailable(self):
        with patch('data_provider.datetime') as clock:
            clock.now.return_value = NOW
            for value in (NOW.replace(tzinfo=None), NOW + timedelta(seconds=1)):
                with self.subTest(value=value):
                    result = MarketDataProvider._quote_metadata(value)
                    self.assertEqual(result['data_status'], 'unavailable')
                    self.assertIsNone(result['timestamp'])

    def test_cached_quote_is_reaged_without_claiming_a_new_fetch(self):
        with patch('data_provider.datetime') as clock:
            clock.now.return_value = NOW
            quote = MarketDataProvider._quote_metadata(NOW - timedelta(minutes=4))
            self.assertEqual(quote['data_status'], 'available')
            clock.now.return_value = NOW + timedelta(minutes=2)
            cached = MarketDataProvider._cached_quote_quality(quote)
        self.assertEqual(cached['data_status'], 'stale')
        self.assertEqual(cached['observed_at'], quote['observed_at'])
        self.assertEqual(cached['fetched_at'], quote['fetched_at'])


class FundamentalQualityTests(unittest.TestCase):
    def provider(self):
        provider = MarketDataProvider.__new__(MarketDataProvider)
        provider.logger = logging.getLogger('quality_test')
        provider._fundamentals_cache = {}
        provider._prefer_yahoo = Mock(return_value=False)
        return provider

    def test_price_only_provider_returns_unknown_financials_and_explicit_neutral_vote(self):
        provider = self.provider()
        result = provider.get_stock_fundamentals('ABC')
        self.assertEqual(result['data_status'], 'unavailable')
        for key in ('pe_ratio', 'debt_to_equity', 'profit_margin', 'market_cap'):
            self.assertIsNone(result[key])
        self.assertIn('pe_ratio', result['missing_fields'])
        vote = TradingStrategy(provider)._fundamentals_strategy('ABC')
        self.assertEqual(vote['signal'], 'HOLD')
        self.assertEqual(vote['data_status'], 'unavailable')
        self.assertIn('not been verified', vote['reasons'][0])

    def test_partial_snapshot_preserves_real_zero_and_rejects_nonfinite_missing_fields(self):
        provider = self.provider()
        provider._prefer_yahoo.return_value = True
        with patch('data_provider._get_yfinance') as yahoo:
            yahoo.return_value.Ticker.return_value.info = {'profitMargins': 0, 'trailingPE': 20,
                                                         'debtToEquity': float('inf')}
            result = provider.get_stock_fundamentals('ABC')
        self.assertEqual(result['data_status'], 'partial')
        self.assertEqual(result['profit_margin'], 0)
        self.assertIsNone(result['debt_to_equity'])
        self.assertIsNone(result['revenue_growth'])
        vote = TradingStrategy(provider)._fundamentals_strategy('ABC')
        self.assertEqual(vote['data_status'], 'partial')
        self.assertIsNone(vote['earnings_growth'])


class DurableDecisionDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.book = Path(self.folder.name) / 'campaign.db'
        self.research = Path(self.folder.name) / 'research.db'
        with closing(sqlite3.connect(self.book)) as conn, conn:
            conn.execute('CREATE TABLE marker(value TEXT)')
        with closing(sqlite3.connect(self.research)) as conn, conn:
            conn.execute('CREATE TABLE recommendation_runs(generated_at TEXT,payload_json TEXT)')
        self.now = pd.Timestamp('2027-01-04T16:00:00Z')
        def daily(begin, end):
            closes = np.linspace(begin, end, 220)
            return pd.DataFrame({'Close': closes, 'High': closes + 1, 'Low': closes - 1, 'Volume': 1_000_000},
                                index=pd.bdate_range(end='2026-12-31', periods=220))
        self.stock, self.market = daily(70, 100), daily(90, 100)
        self.provider = SimpleNamespace(get_daily_data=Mock(side_effect=lambda symbol, period:
                                        self.market if symbol == 'SPY' else self.stock),
                                        get_intraday_data=Mock(return_value=pd.DataFrame({'Close': [100, 101.2]},
                                        index=pd.to_datetime(['2027-01-04T15:58:00Z', '2027-01-04T15:59:00Z']))))
        self.campaign = SimpleNamespace(db_path=self.book, status=Mock(return_value={'positions': []}),
                                        process_scan=Mock(return_value={'positions': [], 'new_entries': [], 'new_exits': []}))
        self.agent = SimpleNamespace(config=SimpleNamespace(SWING_CAMPAIGN_CANDIDATE_LIMIT=30, ALPACA_DATA_FEED='iex'),
                                     swing_campaign=self.campaign, data_provider=self.provider,
                                     market_calendar=SimpleNamespace(get_session=lambda day:
                                         {'is_trading_day': day.weekday() < 5 and str(day) != '2027-01-01',
                                          'open': '09:30', 'close': '16:00'}),
                                     recommendation_engine=SimpleNamespace(db_path=self.research))
        pick = {'symbol': 'ABC', 'action': 'BUY', 'actionable': True, 'confidence': 70, 'council_score': 90}
        with closing(sqlite3.connect(self.research)) as conn, conn:
            conn.execute('INSERT INTO recommendation_runs VALUES(?,?)',
                         ('2027-01-04T15:30:00Z', json.dumps({'recommendations': [pick]})))
        self.scanner = SwingCampaignScanner(self.agent)

    def test_proposal_mode_persists_passed_conditions_without_filling_any_entry(self):
        result = self.scanner.scan(self.now, proposals_only=True)
        entries, observations = self.campaign.process_scan.call_args.args
        self.assertEqual(entries, [])
        self.assertIn('ABC', observations)
        self.assertEqual(len(result['entry_proposals']), 1)
        health = read_scan_health(self.book)
        audit = health['latest_entry_scan']
        self.assertTrue(health['available'])
        self.assertEqual(audit['status'], 'proposals_ready')
        self.assertEqual((audit['candidate_count'], audit['observations_verified'], audit['entry_candidates']), (1, 1, 1))
        self.assertEqual(audit['source_timestamps']['ABC'], self.now.isoformat())
        self.assertEqual(audit['feed'], 'iex')

    def test_missing_data_is_distinct_from_a_price_trigger_not_firing(self):
        self.provider.get_intraday_data.return_value = pd.DataFrame()
        self.scanner.scan(self.now, proposals_only=True)
        missing = read_scan_health(self.book)['latest_entry_scan']
        self.assertEqual(missing['status'], 'partial_data')
        self.assertIn('minute data', missing['observation_errors']['ABC'])
        self.provider.get_intraday_data.return_value = pd.DataFrame({'Close': [98, 99]},
            index=pd.to_datetime(['2027-01-04T15:58:00Z', '2027-01-04T15:59:00Z']))
        self.scanner.scan(self.now + pd.Timedelta(minutes=1), proposals_only=True)
        trigger = read_scan_health(self.book)['latest_entry_scan']
        self.assertEqual(trigger['status'], 'no_entry')
        self.assertIn('breakout or constructive pullback', trigger['entry_rejections']['ABC'])
        self.assertTrue(read_scan_health(self.book)['recent_rejections'])

    def test_below_floor_research_is_saved_with_counts_scores_and_exact_rejections(self):
        self.agent.config.TOP_RECOMMENDATIONS_MIN_CONFIDENCE = 40
        payload = {'recommendations': [], 'candidate_snapshot': [
            {'symbol': 'LOW', 'action': 'BUY', 'actionable': False, 'confidence': 29.99, 'council_score': 90},
            {'symbol': 'OTHER', 'action': 'BUY', 'actionable': True, 'confidence': 25, 'council_score': 80}]}
        with closing(sqlite3.connect(self.research)) as conn, conn:
            conn.execute('UPDATE recommendation_runs SET payload_json=?', (json.dumps(payload),))
        self.scanner.scan(self.now)
        audit = read_scan_health(self.book)['latest_entry_scan']
        self.assertEqual(audit['status'], 'confidence_filtered')
        evidence = audit['research_filter']
        self.assertTrue(evidence['run_present'])
        self.assertEqual(evidence['generated_at'], '2027-01-04T15:30:00+00:00')
        self.assertEqual((evidence['research_buy_count'], evidence['below_floor_count']), (2, 2))
        self.assertEqual(evidence['confidence_floor'], 40)
        self.assertEqual(evidence['highest_buy_confidence'], 29.99)
        self.assertEqual(audit['paper_entries_recorded'], 0)
        self.assertIn('40/100', audit['entry_rejections']['LOW'])
        self.assertTrue(read_scan_health(self.book)['recent_rejections'])

    def test_invalid_scores_remain_invalid_in_a_finite_durable_audit(self):
        payload = {'recommendations': [
            {'symbol': 'BAD', 'action': 'BUY', 'actionable': True,
             'confidence': float('nan'), 'council_score': 90}]}
        with closing(sqlite3.connect(self.research)) as conn, conn:
            conn.execute('UPDATE recommendation_runs SET payload_json=?', (json.dumps(payload),))
        self.scanner.scan(self.now)
        audit = read_scan_health(self.book)['latest_entry_scan']
        self.assertEqual(audit['status'], 'research_filtered')
        evidence = audit['research_filter']
        self.assertEqual(evidence['invalid_confidence_count'], 1)
        self.assertIsNone(evidence['highest_buy_confidence'])
        self.assertIn('invalid', audit['entry_rejections']['BAD'])
        json.dumps(audit, allow_nan=False)

    def test_benchmark_data_failure_is_recorded_but_held_price_still_reaches_exit_checks(self):
        self.campaign.status.return_value = {'positions': [{'symbol': 'HELD'}]}
        self.provider.get_daily_data.side_effect = RuntimeError('daily data unavailable')
        self.scanner.scan(self.now)
        entries, observations = self.campaign.process_scan.call_args.args
        self.assertEqual(entries, [])
        self.assertIn('HELD', observations)
        self.assertEqual(read_scan_health(self.book)['latest_entry_scan']['status'], 'data_unavailable')

    def test_failed_scan_saves_audit_and_rethrows_without_inventing_no_trade_reason(self):
        self.campaign.status.side_effect = RuntimeError('book read failed')
        with self.assertRaises(RuntimeError):
            self.scanner.scan(self.now)
        self.assertEqual(read_scan_health(self.book)['latest_entry_scan']['status'], 'error')

    def test_health_is_read_only_and_can_exclude_an_archived_period(self):
        missing = Path(self.folder.name) / 'missing.db'
        self.assertFalse(read_scan_health(missing)['available'])
        self.assertFalse(missing.exists())
        self.scanner.scan(self.now, proposals_only=True)
        before = self.book.read_bytes()
        self.assertFalse(read_scan_health(self.book, start_date='2027-01-05')['available'])
        self.assertEqual(self.book.read_bytes(), before)

    def test_same_minute_replaces_mode_snapshot_but_preserves_protective_vs_entry_scans(self):
        self.scanner.scan(self.now, allow_entries=False, proposals_only=True)
        self.scanner.scan(self.now, proposals_only=True)
        self.scanner.scan(self.now + pd.Timedelta(seconds=10), proposals_only=True)
        with closing(sqlite3.connect(self.book)) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM campaign_scan_audits').fetchone()[0], 2)
        self.assertFalse(read_scan_health(self.book)['latest']['allow_entries'] is False)


if __name__ == '__main__':
    unittest.main()
