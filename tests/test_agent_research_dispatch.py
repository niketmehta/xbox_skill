"""Published top lists and ticker replies use the same funded paper ledger."""

from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import DEFAULT, Mock, patch

import numpy as np
import pandas as pd

from recommendation_engine import TopRecommendationEngine
from swing_campaign import SwingCampaign
from swing_runner import SwingCampaignMonitor
from trading_agent import TradingAgent


NOW = datetime(2026, 12, 28, 16, tzinfo=timezone.utc)


class AgentResearchDispatchTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.config = SimpleNamespace(
            SWING_CAMPAIGN_ENABLED=True, PAPER_PROPOSALS_ENABLED=False, OPENCLAW_ENABLED=True,
            BROKER_EXECUTION_ENABLED=False, AUTO_TRADE_ENABLED=False, CONFIRMED_HOLDINGS_ENABLED=False,
            CONFIRMED_HOLDINGS_DB_PATH=str(self.root/'actual-disabled.db'),
            SWING_CAMPAIGN_DB_PATH=str(self.root/'funded-trading.db'),
            SWING_CAMPAIGN_START_DATE='2026-12-21', SWING_CAMPAIGN_CAPITAL=25000,
            SWING_CAMPAIGN_RESERVE_PCT=.20, SWING_CAMPAIGN_MAX_POSITION=2500,
            SWING_CAMPAIGN_MAX_POSITIONS=20, SWING_CAMPAIGN_RISK_PER_TRADE_PCT=.0025,
            SWING_CAMPAIGN_MAX_OPEN_RISK_PCT=.02, SWING_CAMPAIGN_SECTOR_CAP_PCT=.25,
            SWING_CAMPAIGN_MAX_DRAWDOWN_PCT=.05, SWING_CAMPAIGN_COST_BPS=5,
            SWING_CAMPAIGN_MAX_DATA_AGE_MINUTES=5, SWING_CAMPAIGN_CANDIDATE_LIMIT=30,
            TOP_RECOMMENDATIONS_MIN_CONFIDENCE=30, EVENT_RISK_ENABLED=False)
        self.campaign = SwingCampaign(self.config.SWING_CAMPAIGN_DB_PATH, self.config, clock=lambda: NOW)
        self.engine = TopRecommendationEngine.__new__(TopRecommendationEngine)
        self.engine.config = self.config
        self.engine.db_path = self.root/'research.db'
        self.engine.logger = Mock()
        self.engine._init_database()
        self.engine.get_symbol_recommendation = Mock(return_value=self.pick())
        self.engine.get_top_recommendations = Mock(side_effect=self.saved_top)
        self.agent = TradingAgent.__new__(TradingAgent)
        self.agent.config = self.config
        self.agent.logger = Mock()
        self.agent.recommendation_engine = self.engine
        self.agent.build_recommendation_universe = Mock(return_value=['ABC'])
        self.agent.notifications = Mock()
        self.agent.notifications.send_openclaw_whatsapp.return_value = True
        self.agent.portfolio_manager = Mock()
        self.agent.trading_strategy = Mock()
        self.agent.market_calendar = SimpleNamespace(get_session=self.session)
        self.agent.data_provider = Mock()
        self.agent.data_provider.get_daily_data.side_effect = lambda symbol, **kwargs: self.daily(90 if symbol == 'SPY' else 70)
        self.agent.data_provider.get_intraday_data.return_value = pd.DataFrame({'Close': [100, 101.2]},
            index=pd.date_range(end=NOW-timedelta(minutes=1), periods=2, freq='min'))
        self.monitor = SwingCampaignMonitor(self.config, self.campaign, self.agent,
                                            self.agent.notifications, clock=lambda: NOW)
        self.agent._swing_campaign_monitor = self.monitor
        self.start_patch('trading_agent.datetime', wraps=datetime).now.return_value = NOW
        self.broker = self.start_patch('broker_integration.AlpacaBroker')
        self.approval = self.start_patch('proposal_execution.PaperApprovalService.approve',
                                       side_effect=AssertionError('No approval for published automatic paper research'))
        self.actual = self.start_patch('confirmed_holdings.ConfirmedHoldingsMonitor',
                                     side_effect=AssertionError('No actual brokerage account in paper flow'))

    def start_patch(self, name, **options):
        operation = patch(name, **options)
        mocked = operation.start()
        self.addCleanup(operation.stop)
        return mocked

    @staticmethod
    def session(day):
        return {'is_trading_day': day.weekday() < 5 and day not in {date(2026, 12, 25), date(2027, 1, 1)},
                'open': '09:30', 'close': '16:00'}

    @staticmethod
    def daily(start):
        close = np.linspace(start, 100, 220)
        return pd.DataFrame({'High': close+1, 'Low': close-1, 'Close': close, 'Volume': 1_000_000},
                            index=pd.bdate_range(end='2026-12-24', periods=220))

    @staticmethod
    def pick(**changes):
        return {'symbol': 'ABC', 'horizon': 'WEEK', 'action': 'BUY', 'actionable': True,
                'confidence': 50, 'confidence_valid': True, 'council_score': 90,
                'sector': 'Technology', 'current_price': 100, 'buy_zone': 100,
                'stop_loss': 95, 'exit_price': 112.5, 'risk_reward': 2.5,
                'message_preview': 'Old analysis-only BUY preview', **changes}

    def batch(self, run_id='published-top'):
        pick = {key: value for key, value in self.pick().items() if key != 'message_preview'}
        return {'run_id': run_id, 'generated_at': (NOW-timedelta(minutes=1)).isoformat(),
                'horizon': 'WEEK', 'limit': 5, 'candidate_count': 1, 'actionable_count': 1,
                'recommendations': [{**pick, 'rank': 1}], 'candidate_snapshot': [pick],
                'confidence_policy': {'minimum': 30, 'scale': '0-100 signal strength', 'calibrated_probability': False}}

    def saved_top(self, **kwargs):
        payload = self.batch()
        self.engine._save_run(payload)
        return payload

    def test_current_funded_holdings_join_the_replacement_research_universe(self):
        self.campaign.process_scan([{'symbol': 'HELD', 'entry_price': 100, 'stop_loss': 95,
            'target_price': 115, 'sector': 'Health', 'generated_at': NOW.isoformat()}],
            {'HELD': {'price': 100, 'observed_at': NOW.isoformat()}}, NOW)
        result = self.agent.get_top_recommendations()
        self.assertEqual(self.engine.get_top_recommendations.call_args.kwargs['symbols'], ['HELD', 'ABC'])
        self.assertEqual(self.engine.get_top_recommendations.call_args.kwargs['universe_size'], 2)
        self.assertIn('paper_execution', result)
        self.approval.assert_not_called()
        self.actual.assert_not_called()

    def trade_count(self):
        with closing(sqlite3.connect(self.campaign.db_path)) as conn:
            return conn.execute('SELECT COUNT(*) FROM campaign_trades').fetchone()[0]

    def assert_paper_only(self):
        self.broker.assert_not_called()
        self.approval.assert_not_called()
        self.actual.assert_not_called()
        self.assertFalse(Path(self.config.CONFIRMED_HOLDINGS_DB_PATH).exists())
        self.assertEqual(self.agent.portfolio_manager.mock_calls, [])

    def test_published_top_list_executes_saved_batch_and_returns_actual_paper_state(self):
        result = self.agent.get_top_recommendations()
        self.assertEqual(result['paper_execution']['research_run_id'], result['run_id'])
        self.assertEqual(result['paper_execution']['paper_decisions'][0]['action'], 'BUY_RECORDED')
        self.assertEqual(len(result['paper_state']['positions']), 1)
        self.assertLess(result['paper_state']['cash'], 25000)
        self.assertIn('BUY RECORDED: ABC | Trade 1', result['message_preview'])
        self.assertNotIn('Old analysis-only BUY', result['message_preview'])
        self.assertEqual(self.trade_count(), 1)
        self.agent.notifications.send_openclaw_whatsapp.assert_not_called()
        self.assertIs(self.agent.swing_campaign, self.campaign)
        self.assert_paper_only()

    def test_unsaved_top_batch_never_enters_the_execution_scan(self):
        self.engine.get_top_recommendations.side_effect = None
        self.engine.get_top_recommendations.return_value = self.batch()
        with patch.object(self.monitor, 'scan') as scan:
            result = self.agent.get_top_recommendations()
        scan.assert_not_called()
        self.assertIn('WAIT:', result['message_preview'])
        self.assertNotIn('BUY RECORDED:', result['message_preview'])
        self.assertEqual(self.trade_count(), 0)

    def test_published_core_payload_must_match_the_stored_batch(self):
        stored = self.batch()
        self.engine._save_run(stored)
        published = self.batch()
        published['recommendations'][0]['confidence'] = 99
        self.engine.get_top_recommendations.side_effect = None
        self.engine.get_top_recommendations.return_value = published
        with patch.object(self.monitor, 'scan') as scan:
            result = self.agent.get_top_recommendations()
        scan.assert_not_called()
        self.assertEqual(self.trade_count(), 0)
        self.assertIn('WAIT:', result['message_preview'])

    def test_reused_cached_batch_rechecks_as_hold_without_a_duplicate_fill(self):
        cached = self.batch()
        self.engine._save_run(cached)
        self.engine.get_top_recommendations.side_effect = None
        self.engine.get_top_recommendations.return_value = cached
        first = self.agent.get_top_recommendations()
        second = self.agent.get_top_recommendations()
        self.assertEqual(first['paper_execution']['paper_decisions'][0]['action'], 'BUY_RECORDED')
        self.assertEqual(second['paper_execution']['paper_decisions'][0]['action'], 'HOLD')
        self.assertEqual(first['paper_state']['cash'], second['paper_state']['cash'])
        self.assertEqual(self.trade_count(), 1)

    def test_symbol_reply_is_saved_as_one_aware_batch_before_execution(self):
        result = self.agent.get_symbol_council_recommendation('ABC')
        self.assertEqual(result['symbol'], 'ABC')
        self.assertIsNotNone(datetime.fromisoformat(result['generated_at']).utcoffset())
        self.assertEqual(result['limit'], 1)
        self.assertEqual(result['candidate_count'], 1)
        self.assertEqual(result['actionable_count'], 1)
        self.assertEqual(len(result['candidate_snapshot']), 1)
        self.assertEqual(result['confidence_policy']['minimum'], 30)
        self.assertFalse(result['confidence_policy']['calibrated_probability'])
        with closing(sqlite3.connect(self.engine.db_path)) as conn:
            stored = json.loads(conn.execute('SELECT payload_json FROM recommendation_runs WHERE run_id=?',
                                             (result['run_id'],)).fetchone()[0])
        self.assertEqual(stored['generated_at'], result['generated_at'])
        self.assertEqual(stored['recommendations'][0]['rank'], 1)
        self.assertEqual(result['paper_execution']['paper_decisions'][0]['action'], 'BUY_RECORDED')
        self.assertIn('BUY RECORDED: ABC', result['message_preview'])
        self.agent.notifications.send_openclaw_whatsapp.assert_not_called()
        self.assert_paper_only()

    def test_weak_symbol_reply_is_persisted_but_rejected_without_a_position(self):
        self.engine.get_symbol_recommendation.return_value = self.pick(confidence=20, actionable=False)
        result = self.agent.get_symbol_council_recommendation('ABC')
        self.assertEqual(result['recommendations'], [])
        self.assertEqual(result['actionable_count'], 0)
        self.assertEqual(result['paper_execution']['paper_decisions'][0]['action'], 'REJECTED')
        self.assertEqual(result['paper_state']['positions'], [])
        self.assertEqual(self.trade_count(), 0)
        self.assertIn('below the common floor', result['message_preview'])

    def test_monthly_research_receipt_uses_the_verified_weekly_funded_trade_plan(self):
        self.engine.get_symbol_recommendation.return_value = self.pick(horizon='MONTH')
        result = self.agent.get_symbol_council_recommendation('ABC', horizon='MONTH')
        decision = result['paper_execution']['paper_decisions'][0]
        self.assertEqual(result['horizon'], 'MONTH')
        self.assertEqual(decision['research_horizon'], 'MONTH')
        self.assertEqual(decision['horizon'], 'WEEK')
        self.assertIn('3-10 trading sessions', result['message_preview'])
        self.assertNotIn('15-45 trading sessions', result['message_preview'])

    def test_single_symbol_save_failure_cannot_infer_a_fill_from_its_score(self):
        with patch.object(self.engine, '_save_run', return_value=None), patch.object(self.monitor, 'scan') as scan:
            result = self.agent.get_symbol_council_recommendation('ABC')
        scan.assert_not_called()
        self.assertIn('WAIT:', result['message_preview'])
        self.assertNotIn('BUY RECORDED:', result['message_preview'])
        self.assertEqual(self.trade_count(), 0)

    def test_symbol_sell_analysis_does_not_create_a_short_or_broker_order(self):
        self.engine.get_symbol_recommendation.return_value = self.pick(action='SELL', actionable=False)
        result = self.agent.get_symbol_council_recommendation('ABC')
        self.assertEqual(result['recommendations'], [])
        self.assertEqual(result['paper_execution']['new_entries'], [])
        self.assertEqual(self.trade_count(), 0)
        self.assert_paper_only()

    def test_excluded_etf_or_leveraged_symbol_cannot_bypass_the_stock_universe(self):
        for symbol in ('SPY', 'TQQQ'):
            with self.subTest(symbol=symbol):
                self.engine.get_symbol_recommendation.return_value = self.pick(symbol=symbol, confidence=90)
                result = self.agent.get_symbol_council_recommendation(symbol)
                self.assertFalse(result['actionable'])
                self.assertFalse(result['candidate_snapshot'][0]['asset_scope_eligible'])
                self.assertTrue(any('stock-only universe' in reason for reason in result['objections']))
                self.assertEqual(result['recommendations'], [])
                self.assertEqual(result['paper_execution']['paper_decisions'][0]['action'], 'REJECTED')
                self.assertEqual(self.trade_count(), 0)
        self.assert_paper_only()

    def test_missing_symbol_analysis_does_not_save_or_scan_a_batch(self):
        self.engine.get_symbol_recommendation.return_value = {'symbol': 'ABC', 'error': 'No usable analysis'}
        with patch.object(self.engine, '_save_run') as save, patch.object(self.monitor, 'scan') as scan:
            result = self.agent.get_symbol_council_recommendation('ABC')
        save.assert_not_called()
        scan.assert_not_called()
        self.assertEqual(result['error'], 'No usable analysis')

    def test_send_top_whatsapp_uses_a_verified_paper_buy_once(self):
        with patch('trading_agent.format_top_recommendations_message', side_effect=AssertionError('No old research BUY preview')):
            result = self.agent.send_top_recommendations_whatsapp()
        body = result['delivery']['message']
        self.agent.notifications.send_openclaw_whatsapp.assert_called_once_with(body, target=None)
        self.assertNotIn('WAIT:', body)
        self.assertIn('BUY RECORDED: ABC', result['delivery']['message'])
        self.assertEqual(self.trade_count(), 1)

    def test_send_top_whatsapp_skips_wait_but_preserves_the_research_preview(self):
        self.agent.data_provider.get_intraday_data.return_value = pd.DataFrame(
            {'Close': [100, 100.1]}, index=pd.date_range(end=NOW-timedelta(minutes=1), periods=2, freq='min'))

        result = self.agent.send_top_recommendations_whatsapp()

        self.assertTrue(result['delivery']['skipped'])
        self.assertFalse(result['delivery']['sent'])
        self.assertIn('WAIT: ABC', result['message_preview'])
        self.agent.notifications.send_openclaw_whatsapp.assert_not_called()
        self.assertEqual(self.trade_count(), 0)

    def test_raw_stock_analysis_never_dispatches_a_funded_paper_entry(self):
        self.agent.trading_strategy.analyze_stock.return_value = {'symbol': 'ABC', 'recommendation': {'action': 'BUY'}}
        with patch.object(self.agent, '_apply_paper_research') as dispatch:
            self.agent.analyze_symbol('ABC')
            self.agent.analyze_symbol_all_horizons('ABC')
        dispatch.assert_not_called()
        self.assertEqual(self.trade_count(), 0)

    def test_missing_funded_book_waits_without_creating_replacement_capital(self):
        Path(self.config.SWING_CAMPAIGN_DB_PATH).unlink()
        result = self.agent.get_top_recommendations()
        self.assertNotIn('BUY RECORDED:', result['message_preview'])
        self.assertFalse(Path(self.config.SWING_CAMPAIGN_DB_PATH).exists())
        self.assertEqual(result['paper_execution']['paper_decisions'], [])

    def test_partial_legacy_config_without_funded_mode_keeps_analysis_only_contract(self):
        self.agent.config = SimpleNamespace()
        raw = self.pick()
        self.engine.get_symbol_recommendation.return_value = raw
        with patch.object(self.engine, '_save_run') as save, patch.object(self.monitor, 'scan') as scan:
            result = self.agent.get_symbol_council_recommendation('ABC')
        self.assertIs(result, raw)
        save.assert_not_called()
        scan.assert_not_called()

    def test_constructor_keeps_legacy_holdings_out_of_funded_research_eligibility(self):
        dependencies = {key: DEFAULT for key in (
            'MarketCalendar', 'MarketDataProvider', 'TradingStrategy', 'NotificationService',
            'PortfolioManager', 'StockScreener', 'TopRecommendationEngine', 'TradeSimulationEngine')}
        for enabled in (True, False):
            with self.subTest(funded=enabled), \
                    patch('trading_agent.Config', return_value=SimpleNamespace(SWING_CAMPAIGN_ENABLED=enabled)), \
                    patch.object(TradingAgent, '_setup_logging', return_value=Mock()), \
                    patch.multiple('trading_agent', **dependencies) as mocked:
                agent = TradingAgent()
                expected = None if enabled else mocked['PortfolioManager'].return_value
                self.assertIs(mocked['TopRecommendationEngine'].call_args.kwargs['portfolio_manager'], expected)
                self.assertEqual(agent.data_provider.mock_calls, [])
                self.assertEqual(agent.portfolio_manager.mock_calls, [])

    def test_legacy_proposal_setting_returns_wait_without_requesting_approval(self):
        self.config.PAPER_PROPOSALS_ENABLED = True
        with patch.object(self.monitor, 'scan') as scan:
            result = self.agent.get_top_recommendations()
        scan.assert_not_called()
        self.assertIn('legacy proposal mode', result['message_preview'])
        self.assertNotIn('BUY RECORDED:', result['message_preview'])
        self.assertEqual(self.trade_count(), 0)
        self.assert_paper_only()

    def test_saved_quality_evidence_is_attached_to_the_post_scan_state(self):
        def enrich(status, **kwargs):
            return {**status, 'score_quality': {'status': 'insufficient_history', 'closed_trades': 0}}
        with patch('portfolio_actions.enrich_trading_status', side_effect=enrich) as enriched:
            result = self.agent.get_top_recommendations()
        self.assertEqual(result['paper_state']['score_quality']['status'], 'insufficient_history')
        self.assertEqual(len(enriched.call_args.args[0]['positions']), 1)
        self.assertEqual(result['paper_execution']['paper_decisions'][0]['action'], 'BUY_RECORDED')


if __name__ == '__main__':
    unittest.main()
