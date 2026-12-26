"""Scheduled paper portfolio monitoring; deliberately has no broker dependency."""

import logging
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pandas as pd
import pytz

from config import Config
from swing_campaign import SwingCampaign
from trade_presentation import trade_presentation


def campaign_has_started(config=None, now=None):
    config = config or Config()
    now = now or datetime.now(timezone.utc)
    day = now.astimezone(pytz.timezone('US/Eastern')).date().isoformat()
    return config.SWING_CAMPAIGN_ENABLED and day >= config.SWING_CAMPAIGN_START_DATE


def campaign_status(config=None, now=None):
    config = config or Config()
    return SwingCampaign(db_path=config.SWING_CAMPAIGN_DB_PATH, config=config).status(now=now)


def format_campaign_summary(status):
    return '\n'.join([
        f"GENERAL TRADING | ${status['initial_capital']:,.2f} PAPER",
        'SWING PAPER PORTFOLIO - ' + str(status['status']).upper(),
        f"Start {status['start_date']} | Initial ${status['initial_capital']:,.2f}",
        f"Equity ${status['equity']:,.2f} | Cash ${status['cash']:,.2f}",
        f"Realized ${status['realized_pnl']:+,.2f} | Open ${status['unrealized_pnl']:+,.2f}",
        f"Total ${status['total_pnl']:+,.2f} ({status['return_pct']:+.2f}%)",
        f"Drawdown {status['drawdown_pct']:.2f}% | Open positions {len(status['positions'])}",
        'Positions remain open until a stop, target or trend-failure exit. No closing-bell sale.',
        'Modeled costs: 5 bps per side by default. Last observed marks may be stale.',
    ])


def format_campaign_signal(signal):
    action = signal['action']
    if action == 'PAUSE':
        return 'GENERAL TRADING | PAPER\nSWING PAPER PORTFOLIO: PAUSE NEW BUYS\n' + str(signal.get('reason', 'Drawdown limit reached'))
    price = signal.get('fill_price', signal.get('entry_price', 0))
    lines = ['GENERAL TRADING | PAPER', f"SWING PAPER {action}: {signal['symbol']}",
             f"{signal['quantity']} shares @ ${price:.2f}",
             str(signal.get('reason') or signal.get('strategy') or '')]
    if action == 'BUY':
        presentation = trade_presentation(signal.get('entry_price'), signal.get('stop_loss'),
                                           signal.get('target_price'), horizon='WEEK')
        lines.append(f"Stop ${signal.get('stop_loss', 0):.2f} | Target ${signal.get('target_price', 0):.2f}")
        lines.append(presentation['risk_reward_label'])
        lines.append('Target window from entry: ' + presentation['target_timeframe']['label'])
    elif 'realized_pnl' in signal:
        lines.append(f"Net modeled P/L ${signal['realized_pnl']:+.2f}")
    lines.extend([f"Signal {signal['id']} | {signal['created_at']}", 'Simulated fill; no brokerage order.'])
    return '\n'.join(lines)


class SwingCampaignMonitor:
    """Serialize scans and delivery across a daemon and manual invocations."""

    def __init__(self, config=None, campaign=None, agent=None, notifications=None, clock=None):
        self.config = config or Config()
        self.campaign = campaign or SwingCampaign(self.config.SWING_CAMPAIGN_DB_PATH, config=self.config)
        self.agent = agent
        self.notifications = notifications
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.logger = logging.getLogger(__name__)
        self.research_thread = None
        with closing(sqlite3.connect(self.campaign.db_path)) as conn, conn:
            conn.execute('CREATE TABLE IF NOT EXISTS campaign_scan_lock (id INTEGER PRIMARY KEY, owner TEXT, expires_at TEXT)')
            conn.execute('CREATE TABLE IF NOT EXISTS campaign_research_lock (id INTEGER PRIMARY KEY, owner TEXT, expires_at TEXT)')

    def _context(self):
        if self.agent is None:
            from data_provider import MarketDataProvider
            from market_calendar import MarketCalendar
            from recommendation_engine import TopRecommendationEngine
            from trading_strategy import TradingStrategy
            provider = MarketDataProvider()
            self.agent = SimpleNamespace(
                config=self.config, data_provider=provider, market_calendar=MarketCalendar(),
                recommendation_engine=TopRecommendationEngine(TradingStrategy(provider)),
                swing_campaign=self.campaign,
            )
        return self.agent

    def _session_open(self, now):
        eastern = now.astimezone(pytz.timezone('US/Eastern'))
        session = self._context().market_calendar.get_session(eastern.date())
        # Fail closed if the service cannot supply exact hours (early closes matter).
        if not session.get('is_trading_day') or not session.get('open') or not session.get('close'):
            return False
        def bound(key):
            clock_time = pd.Timestamp(str(session[key])).time()
            return pytz.timezone('US/Eastern').localize(datetime.combine(eastern.date(), clock_time))
        return bound('open') <= now < bound('close')

    def _research_due(self, now):
        with closing(sqlite3.connect(self._context().recommendation_engine.db_path)) as conn, conn:
            row = conn.execute('SELECT generated_at FROM recommendation_runs ORDER BY generated_at DESC LIMIT 1').fetchone()
        if not row:
            return True
        stamp = pd.Timestamp(row[0])
        stamp = stamp.tz_localize('UTC') if stamp.tzinfo is None else stamp.tz_convert('UTC')
        age = (now - stamp.to_pydatetime()).total_seconds()
        return age < 0 or stamp.tz_convert('US/Eastern').date() != now.astimezone(pytz.timezone('US/Eastern')).date() or age >= 60 * self.config.SWING_CAMPAIGN_RESEARCH_MINUTES

    def _refresh_research(self):
        from stock_screener import StockScreener
        agent = self._context()
        symbols = StockScreener(agent.data_provider).get_smart_watchlist(size=100)
        agent.recommendation_engine.get_top_recommendations(symbols=symbols, horizon='WEEK', limit=10, universe_size=100)

    def _start_research(self):
        """Research never blocks the next protective scan. Lease spans processes."""
        if self.research_thread and self.research_thread.is_alive():
            return
        owner, now = str(uuid4()), self.clock()
        with closing(sqlite3.connect(self.campaign.db_path)) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            row = conn.execute('SELECT expires_at FROM campaign_research_lock WHERE id=1').fetchone()
            if row and datetime.fromisoformat(row[0]) > now:
                return
            conn.execute('INSERT OR REPLACE INTO campaign_research_lock VALUES (1, ?, ?)',
                         (owner, (now + timedelta(hours=6)).isoformat()))
        def refresh():
            try:
                self._refresh_research()
            except Exception:
                self.logger.exception('Campaign research refresh failed')
            finally:
                with closing(sqlite3.connect(self.campaign.db_path)) as conn, conn:
                    conn.execute('DELETE FROM campaign_research_lock WHERE owner=?', (owner,))
        self.research_thread = threading.Thread(target=refresh, daemon=True)
        self.research_thread.start()

    def _deliver_pending(self):
        if not self.config.OPENCLAW_ENABLED:
            return
        if self.notifications is None:
            from notifications import NotificationService
            self.notifications = NotificationService()
        for signal in self.campaign.list_pending_signals():
            if not self.notifications.send_openclaw_whatsapp(format_campaign_signal(signal)):
                break
            self.campaign.mark_signal_delivered(signal['id'])

    def scan(self, deliver=True, refresh_research=False):
        from swing_scanner import SwingCampaignScanner
        now = self.clock()
        status = self.campaign.status(now=now)
        if not self.config.SWING_CAMPAIGN_ENABLED or status['status'] == 'scheduled':
            return status
        owner = str(uuid4())
        with closing(sqlite3.connect(self.campaign.db_path)) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            row = conn.execute('SELECT expires_at FROM campaign_scan_lock WHERE id=1').fetchone()
            if row and datetime.fromisoformat(row[0]) > now:
                return {**status, 'scan_skipped': 'another monitor is running'}
            conn.execute('INSERT OR REPLACE INTO campaign_scan_lock VALUES (1, ?, ?)',
                         (owner, (now + timedelta(minutes=30)).isoformat()))
        try:
            if not self._session_open(now):
                if deliver:
                    self._deliver_pending()
                return {**status, 'scan_skipped': 'outside confirmed exchange session'}
            scanner = SwingCampaignScanner(self._context(), clock=self.clock)
            # Protective exits run before the slower candidate research.
            status = scanner.scan(allow_entries=False)
            if status['status'] != 'paused':
                try:
                    if refresh_research and self._research_due(self.clock()):
                        self._start_research()
                except Exception as exc:
                    self.logger.warning('Campaign research refresh failed: %s', exc)
                current = self.clock()
                if self._session_open(current):
                    status = scanner.scan()
            if deliver:
                self._deliver_pending()
            return {**status, 'scan_diagnostics': getattr(scanner, 'last_scan', {})}
        finally:
            with closing(sqlite3.connect(self.campaign.db_path)) as conn, conn:
                conn.execute('DELETE FROM campaign_scan_lock WHERE owner=?', (owner,))
