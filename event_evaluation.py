"""Forward paper comparison of the event gate with an isolated no-event baseline.

No historical fills are reconstructed. The research ledger never sends alerts,
adds user capital, trains RAG, or writes to the active trading/dividend ledgers.
"""

from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pandas as pd
import pytz


UTC = timezone.utc
ET = pytz.timezone('America/New_York')
BASIS = ('Forward comparison using the same saved council research and frozen swing policy, '
         'with event entry gates disabled only in the isolated research baseline. '
         'Contemporaneous observations are not perfectly synchronized fills. '
         'Fixed modeled costs do not establish executable prices or improved returns.')


def _stamp(value):
    result = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError('Comparison timestamp requires a timezone')
    return result.astimezone(UTC)


class EventComparisonService:
    def __init__(self, config=None, provider=None, calendar=None, clock=None):
        if config is None:
            from config import Config
            config = Config()
        self.config, self.provider, self.calendar = config, provider, calendar
        self.clock = clock or (lambda: datetime.now(UTC))
        self.path = Path(getattr(config, 'EVENT_EVALUATION_DB_PATH', 'event_baseline.db'))
        self.active_path = Path(getattr(config, 'SWING_CAMPAIGN_DB_PATH', 'swing_campaign.db'))
        protected = [self.active_path, Path(getattr(config, 'DIVIDEND_PORTFOLIO_DB_PATH', 'dividend_paper.db')),
                     Path(getattr(config, 'EVENT_EVALUATION_RESEARCH_DB_PATH', 'trading_data.db'))]
        if self.path.resolve() in [path.resolve() for path in protected]:
            raise ValueError('The research baseline must use a separate ledger path')
        self.enabled = bool(getattr(config, 'EVENT_EVALUATION_ENABLED', False))
        self.scanner, self.baseline = None, None

    def _connect(self, readonly=False):
        if readonly:
            return closing(sqlite3.connect(self.path.resolve().as_uri()+'?mode=ro', uri=True, timeout=3))
        return closing(sqlite3.connect(self.path, timeout=10))

    def _read_book(self, path, now):
        from live_dashboard import read_paper_books
        settings = {key: getattr(self.config, key) for key in dir(self.config) if key.isupper()}
        settings.update(SWING_CAMPAIGN_DB_PATH=str(path),
                        DIVIDEND_PORTFOLIO_DB_PATH=str(getattr(self.config, 'DIVIDEND_PORTFOLIO_DB_PATH', 'dividend_paper.db')),
                        DIVIDEND_PORTFOLIO_START_DATE=str(getattr(self.config, 'SWING_CAMPAIGN_START_DATE', '2026-12-21')))
        state = read_paper_books(SimpleNamespace(**settings), now)['trading']
        if not state['available']:
            return state
        try:
            with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=3)) as conn:
                conn.row_factory = sqlite3.Row
                meta = dict(conn.execute('SELECT * FROM campaign_meta WHERE id=1').fetchone())
                total, closed, costs = conn.execute('SELECT COUNT(*),SUM(exit_time IS NOT NULL),'
                                                    'COALESCE(SUM(entry_fee+COALESCE(exit_fee,0)),0) FROM campaign_trades').fetchone()
            peak = max(meta['peak_equity'], state['equity'])
            return {**state, 'policy': json.loads(meta['policy_json']), 'trades': total, 'closed_trades': closed or 0,
                    'modeled_costs': costs, 'return_pct': state['total_pnl']/state['initial_capital']*100,
                    'drawdown_pct': max(0, (1-state['equity']/peak)*100),
                    'paused': bool(meta['paused']), 'pause_reason': meta['pause_reason'],
                    'stale_symbols': [position['symbol'] for position in state['positions']
                                      if not position.get('observed_at') or
                                      not 0 <= (now-_stamp(position['observed_at'])).total_seconds() <= 300]}
        except (sqlite3.Error, ValueError, KeyError, TypeError):
            return {'available': False, 'error': 'Comparison ledger data unavailable'}

    def status(self, now=None):
        """Read existing evidence only; no source calls, ledger creation or fills."""
        now = _stamp(now if now is not None else self.clock())
        result = {'enabled': self.enabled, 'status': 'disabled' if not self.enabled else 'not_started',
                  'as_of': now.isoformat(), 'paper_only': True, 'research_only': True,
                  'adds_user_capital': False, 'sends_notifications': False, 'basis': BASIS,
                  'matched_start': False, 'policy_match': False, 'observations': 0,
                  'active_event_gate_enabled': bool(getattr(self.config, 'EVENT_RISK_ENABLED', False)),
                  'event_filter_profitability_proven': False}
        if not self.enabled:
            return result
        active = self._read_book(self.active_path, now)
        baseline = self._read_book(self.path, now)
        result.update(active=active, baseline=baseline)
        if not active['available']:
            return {**result, 'status': 'active_unavailable'}
        if not baseline['available']:
            result['status'] = 'scheduled' if now.astimezone(ET).date().isoformat() < active['start_date'] else 'not_started'
            return result
        try:
            with self._connect(readonly=True) as conn:
                metadata = conn.execute('SELECT started_at,active_trades_at_start,active_equity_at_start '
                                        'FROM event_comparison_meta WHERE id=1').fetchone()
                count, maximum_active, maximum_baseline = conn.execute('SELECT COUNT(*),MAX(active_drawdown_pct),'
                                                                      'MAX(baseline_drawdown_pct) FROM event_comparison_observations').fetchone()
                latest = conn.execute('SELECT diagnostic_json FROM event_comparison_observations '
                                      'ORDER BY observed_at DESC LIMIT 1').fetchone()
                if conn.execute("SELECT 1 FROM sqlite_master WHERE name='event_comparison_latest'").fetchone():
                    latest = conn.execute('SELECT diagnostic_json FROM event_comparison_latest WHERE id=1').fetchone() or latest
            policy_match = active['policy'] == baseline['policy']
            matched = bool(metadata and metadata[1] == 0 and policy_match
                           and _stamp(metadata[0]).astimezone(ET).date().isoformat() == active['start_date'])
            result.update(status='collecting', started_at=metadata[0] if metadata else None,
                          matched_start=matched, policy_match=policy_match, observations=count,
                          active_equity_at_start=metadata[2] if metadata else None,
                          active_observed_max_drawdown_pct=maximum_active,
                          baseline_observed_max_drawdown_pct=maximum_baseline,
                          latest_scan=json.loads(latest[0]) if latest else None,
                          equity_difference=active['equity']-baseline['equity'] if matched else None,
                          comparison_warning=None if matched else
                          'Start conditions or risk policies differ; full-period returns are not a matched comparison')
            return result
        except (sqlite3.Error, ValueError, TypeError):
            return {**result, 'status': 'comparison_evidence_unavailable'}

    def _initialize(self, active, now):
        from swing_campaign import SwingCampaign
        from swing_scanner import SwingCampaignScanner
        settings = {key: getattr(self.config, key) for key in dir(self.config) if key.isupper()}
        # Use the active ledger's frozen policy, rather than changed environment
        # values that never governed the active strategy.
        settings.update({'SWING_CAMPAIGN_'+name.upper(): value for name, value in active['policy'].items()})
        settings.update(SWING_CAMPAIGN_DB_PATH=str(self.path), EVENT_RISK_ENABLED=False,
                        OPENCLAW_ENABLED=False, CONFIRMED_HOLDINGS_ENABLED=False,
                        PAPER_PROPOSALS_ENABLED=False, AUTO_TRADE_ENABLED=False,
                        BROKER_EXECUTION_ENABLED=False, SWING_LEARNING_ENABLED=False)
        config = SimpleNamespace(**settings)
        self.baseline = SwingCampaign(self.path, config=config, clock=self.clock)
        with self._connect() as conn, conn:
            conn.executescript('''
                CREATE TABLE IF NOT EXISTS event_comparison_meta (
                    id INTEGER PRIMARY KEY CHECK(id=1),started_at TEXT NOT NULL,
                    active_trades_at_start INTEGER NOT NULL,active_equity_at_start REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS event_comparison_observations (
                    observed_at TEXT PRIMARY KEY,active_equity REAL NOT NULL,baseline_equity REAL NOT NULL,
                    active_drawdown_pct REAL NOT NULL,baseline_drawdown_pct REAL NOT NULL,
                    diagnostic_json TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS event_comparison_latest (
                    id INTEGER PRIMARY KEY CHECK(id=1),diagnostic_json TEXT NOT NULL);
            ''')
            conn.execute('INSERT OR IGNORE INTO event_comparison_meta VALUES(1,?,?,?)',
                         (now.isoformat(), active['trades'], active['equity']))
        if self.provider is None:
            from data_provider import MarketDataProvider
            self.provider = MarketDataProvider()
        agent = SimpleNamespace(config=config, data_provider=self.provider, market_calendar=self.calendar,
                                recommendation_engine=SimpleNamespace(db_path=Path(
                                    getattr(self.config, 'EVENT_EVALUATION_RESEARCH_DB_PATH', 'trading_data.db'))),
                                swing_campaign=self.baseline)
        self.scanner = SwingCampaignScanner(agent, clock=self.clock)

    def scan(self):
        now = _stamp(self.clock())
        if not self.enabled or not getattr(self.config, 'SWING_CAMPAIGN_ENABLED', True):
            return {**self.status(now), 'scan_status': 'disabled'}
        active = self._read_book(self.active_path, now)
        if not active['available']:
            return {**self.status(now), 'scan_status': 'active_unavailable'}
        if now.astimezone(ET).date().isoformat() < active['start_date']:
            return {**self.status(now), 'scan_status': 'scheduled'}
        try:
            if self.calendar is None:
                from market_calendar import MarketCalendar
                self.calendar = MarketCalendar()
            day = now.astimezone(ET).date()
            session = self.calendar.get_session(day)
            if not session.get('is_trading_day'):
                return {**self.status(now), 'scan_status': 'market_closed'}
            if not session.get('open') or not session.get('close'):
                return {**self.status(now), 'scan_status': 'calendar_unavailable'}
            bounds = [ET.localize(datetime.combine(day, pd.Timestamp(str(session[key])).time())).astimezone(UTC)
                      for key in ('open', 'close')]
            if not bounds[0] <= now < bounds[1]:
                return {**self.status(now), 'scan_status': 'outside_session'}
            if self.scanner is None:
                self._initialize(active, now)
            self.scanner.scan()
            baseline = self._read_book(self.path, _stamp(self.clock()))
            diagnostics = dict(self.scanner.last_scan)
            compact = {key: diagnostics[key] for key in ['status', 'candidate_count', 'entry_candidates',
                       'observations_verified', 'paper_entries_recorded'] if key in diagnostics}
            compact.update(observation_error_count=len(diagnostics.get('observation_errors') or {}),
                           entry_rejection_count=len(diagnostics.get('entry_rejections') or {}))
            if baseline['available']:
                with self._connect() as conn, conn:
                    conn.execute('INSERT OR REPLACE INTO event_comparison_observations VALUES(?,?,?,?,?,?)',
                                 (now.isoformat(), active['equity'], baseline['equity'], active['drawdown_pct'],
                                  baseline['drawdown_pct'], json.dumps(compact, sort_keys=True)))
                    conn.execute('INSERT OR REPLACE INTO event_comparison_latest VALUES(1,?)',
                                 (json.dumps(diagnostics, sort_keys=True),))
            return {**self.status(), 'scan_status': diagnostics.get('status', 'complete')}
        except Exception as error:
            return {**self.status(), 'scan_status': 'unavailable', 'scan_error': type(error).__name__}
