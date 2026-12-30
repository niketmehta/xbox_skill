"""Scheduled paper portfolio monitoring; deliberately has no broker dependency."""

import hashlib
import json
import logging
import math
import os
import re
import socket
import sqlite3
import sys
import threading
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pandas as pd
import pytz

from config import Config, recommendation_confidence_floor
from swing_campaign import SwingCampaign
from trade_presentation import trade_presentation


def _process_state(pid):
    """Read process identity without signaling or terminating a Windows process."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return {'alive': None, 'started': None}
    if sys.platform == 'win32':
        try:
            import ctypes
            from ctypes import wintypes
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel.OpenProcess.restype = wintypes.HANDLE
            kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            kernel.GetExitCodeProcess.restype = wintypes.BOOL
            kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
            kernel.GetProcessTimes.restype = wintypes.BOOL
            kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            handle = kernel.OpenProcess(0x1000, False, pid)
            if not handle:
                return {'alive': False if ctypes.get_last_error() in {87, 1168} else None, 'started': None}
            try:
                code = wintypes.DWORD()
                queried = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
                alive = code.value == 259 if queried else None
                created, exited, system, user = (wintypes.FILETIME() for _ in range(4))
                started = None
                if kernel.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited),
                                          ctypes.byref(system), ctypes.byref(user)):
                    started = 'windows:' + str((created.dwHighDateTime << 32) | created.dwLowDateTime)
                return {'alive': alive, 'started': started}
            finally:
                kernel.CloseHandle(handle)
        except (OSError, ValueError, AttributeError):
            return {'alive': None, 'started': None}
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return {'alive': False, 'started': None}
    except PermissionError:
        return {'alive': None, 'started': None}
    except (OSError, OverflowError, ValueError):
        return {'alive': None, 'started': None}
    started = None
    if sys.platform.startswith('linux'):
        try:
            fields = Path('/proc/' + str(pid) + '/stat').read_text().rsplit(')', 1)[1].split()
            if fields[0] == 'Z':
                return {'alive': False, 'started': None}
            started = 'linux:' + fields[19]
        except FileNotFoundError:
            return {'alive': False, 'started': None}
        except (OSError, IndexError):
            pass
    return {'alive': True, 'started': started}


def _boot_identity():
    try:
        return Path('/proc/sys/kernel/random/boot_id').read_text().strip() or None
    except OSError:
        return None


def _lease_owner(pid=None):
    pid = os.getpid() if pid is None else pid
    return json.dumps({'lease_version': 1, 'token': str(uuid4()), 'pid': pid,
                       'started': _process_state(pid)['started'], 'host': socket.gethostname(),
                       'boot': _boot_identity()}, sort_keys=True)


def _lease_owner_is_dead(owner):
    """Recover only proven dead local owners; legacy/remote owners keep their lease."""
    try:
        identity = json.loads(owner)
        if (not isinstance(identity, dict) or identity.get('lease_version') != 1
                or identity.get('host') != socket.gethostname()):
            return False
        pid = identity.get('pid')
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            return False
        boot = _boot_identity()
        if boot and identity.get('boot') and boot != identity['boot']:
            return True
        state = _process_state(pid)
        return state['alive'] is False or bool(state['alive'] is True and identity.get('started')
            and state['started'] and state['started'] != identity['started'])
    except (ValueError, TypeError):
        return False


def _sector_key(value):
    value = str(value or 'Unknown').strip().casefold()
    return 'unknown' if value in {'unknown', 'n/a', 'none', 'unmapped', ''} else value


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
        lines.insert(1, 'PAPER BUY RECORDED - HOLD')
        presentation = trade_presentation(signal.get('entry_price'), signal.get('stop_loss'),
                                           signal.get('target_price'), horizon='WEEK')
        lines.append(f"Stop ${signal.get('stop_loss', 0):.2f} | Target ${signal.get('target_price', 0):.2f}")
        lines.append(presentation['risk_reward_label'])
        lines.append('Target window from entry: ' + presentation['target_timeframe']['label'])
        lines.append('This purchase is already recorded in the paper book. Do not buy it again from this receipt.')
    elif action == 'SELL':
        lines.insert(1, 'SELL SIGNAL - PAPER EXIT RECORDED')
        if 'realized_pnl' in signal:
            lines.append(f"Net modeled P/L ${signal['realized_pnl']:+.2f}")
    if signal.get('rotation_id'):
        lines.append(f"Linked paper rotation: SELL {signal['rotate_from']} -> BUY {signal['rotate_to']}")
        comparison = signal.get('comparison') or {}
        lines.append(f"Current signed strength {comparison.get('held_strength', 0):+g} -> "
                     f"{comparison.get('new_strength', 0):+g}; "
                     f"remaining reward/risk {comparison.get('held_remaining_rr', 0):.2f} -> "
                     f"{comparison.get('new_remaining_rr', 0):.2f}")
        lines.append(f"Research: {comparison.get('held_research_generated_at', '?')} / "
                     f"{comparison.get('new_research_generated_at', '?')}")
        lines.append(f"Modeled sell + buy fees ${comparison.get('modeled_incremental_fees', 0):.2f}")
        lines.append(f"Rotation {signal['rotation_id']} | trades "
                     f"{signal['sold_trade_id']} -> {signal['bought_trade_id']}")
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
        self.proposal_store = None
        self._momentum_watch = None
        self._momentum_lock = threading.RLock()
        self._momentum_poll_lock = threading.Lock()
        self._momentum_last_poll = None
        self._momentum_pending = {}
        self._momentum_session_cache = None
        with closing(sqlite3.connect(self.campaign.db_path)) as conn, conn:
            conn.execute('CREATE TABLE IF NOT EXISTS campaign_scan_lock (id INTEGER PRIMARY KEY, owner TEXT, expires_at TEXT)')
            conn.execute('CREATE TABLE IF NOT EXISTS campaign_research_lock (id INTEGER PRIMARY KEY, owner TEXT, expires_at TEXT)')
            conn.execute('''CREATE TABLE IF NOT EXISTS campaign_research_requests (
                run_id TEXT PRIMARY KEY, generated_at TEXT NOT NULL, session_date TEXT NOT NULL,
                requested_at TEXT NOT NULL, last_attempt_at TEXT, attempt_count INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL, symbols_json TEXT NOT NULL, outcome_json TEXT)''')
            conn.execute('CREATE INDEX IF NOT EXISTS campaign_research_requests_due '
                         'ON campaign_research_requests(status,session_date,last_attempt_at,requested_at)')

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
        """Isolated ticker and MONTH requests cannot postpone broad WEEK research."""
        now = pd.Timestamp(now)
        today = now.tz_convert('US/Eastern').date()
        minimum = min(10, max(2, int(getattr(self.config, 'TOP_RECOMMENDATIONS_UNIVERSE_SIZE', 100))))
        latest = None
        with closing(sqlite3.connect(self._context().recommendation_engine.db_path)) as conn:
            rows = conn.execute('SELECT run_id,generated_at,payload_json FROM recommendation_runs '
                                'WHERE substr(generated_at,1,10) IN (?,?)',
                                (today.isoformat(), now.date().isoformat())).fetchall()
        for run_id, generated_at, raw in rows:
            try:
                stamp = pd.Timestamp(generated_at)
                payload = json.loads(raw)
                if (pd.isna(stamp) or stamp.tzinfo is None or stamp > now
                        or stamp.tz_convert('US/Eastern').date() != today
                        or not isinstance(payload, dict)
                        or str(payload.get('horizon') or '').upper() != 'WEEK'
                        or not isinstance(run_id, str) or not run_id or payload.get('run_id') != run_id):
                    continue
                if (getattr(self.config, 'SWING_MOMENTUM_WATCH_ENABLED', False)
                        and payload.get('momentum_watch_version') != 1):
                    continue
                published = pd.Timestamp(payload.get('generated_at'))
                if pd.isna(published) or published.tzinfo is None or published != stamp:
                    continue
                symbols = set()
                for symbol in payload.get('universe') if isinstance(payload.get('universe'), list) else []:
                    if isinstance(symbol, str) and re.fullmatch(r'[A-Z][A-Z0-9.\-]{0,11}', symbol.strip().upper()):
                        symbols.add(symbol.strip().upper())
                for key in ('recommendations', 'candidate_snapshot'):
                    for pick in payload.get(key) if isinstance(payload.get(key), list) else []:
                        if (isinstance(pick, dict) and isinstance(pick.get('symbol'), str)
                                and re.fullmatch(r'[A-Z][A-Z0-9.\-]{0,11}', pick['symbol'].strip().upper())):
                            symbols.add(pick['symbol'].strip().upper())
                if len(symbols) >= minimum and (latest is None or stamp > latest):
                    latest = stamp
            except (ValueError, TypeError):
                continue
        return latest is None or (now - latest).total_seconds() >= 60 * self.config.SWING_CAMPAIGN_RESEARCH_MINUTES

    def _acquire_lease(self, table, now, duration):
        if table not in {'campaign_research_lock', 'campaign_scan_lock'}:
            raise ValueError('Unsupported campaign lease')
        owner = _lease_owner()
        with closing(sqlite3.connect(self.campaign.db_path, timeout=10)) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            row = conn.execute('SELECT owner,expires_at FROM '+table+' WHERE id=1').fetchone()
            if row:
                try:
                    expiry = pd.Timestamp(row[1])
                    expired = not pd.isna(expiry) and expiry.tzinfo is not None and expiry <= pd.Timestamp(now)
                except (ValueError, TypeError):
                    expired = False
                if not expired and not _lease_owner_is_dead(row[0]):
                    return None
            conn.execute('INSERT OR REPLACE INTO '+table+' VALUES(1,?,?)',
                         (owner, (now+duration).isoformat()))
        return owner

    def _release_lease(self, table, owner):
        if table not in {'campaign_research_lock', 'campaign_scan_lock'}:
            raise ValueError('Unsupported campaign lease')
        with closing(sqlite3.connect(self.campaign.db_path, timeout=10)) as conn, conn:
            conn.execute('DELETE FROM '+table+' WHERE owner=?', (owner,))

    def _refresh_research(self):
        from stock_screener import StockScreener
        from momentum_watch import focus_symbols
        agent = self._context()
        watched = self._requested_watch_symbols(self.clock())
        held = [position['symbol'] for position in self.campaign.status(now=self.clock()).get('positions', [])]
        smart = StockScreener(agent.data_provider).get_smart_watchlist(size=100)
        symbols = list(dict.fromkeys(focus_symbols(self.config) + held + watched + list(smart or [])))[:120]
        research = agent.recommendation_engine.get_top_recommendations(
            symbols=symbols, horizon='WEEK', limit=10, universe_size=len(symbols))
        if isinstance(research, dict) and research.get('run_id'):
            # The saved batch immediately enters the same funded decision path.
            # A concurrent scan lease returns WAIT; the normal monitor retries.
            execution = self.scan(research_run_id=research['run_id'], deliver=False)
            try:
                from paper_updates import queue_research
                activity = queue_research(research, execution, config=self.config, now=self.clock())
            except Exception as error:
                self.logger.error('Funded research activity could not be queued (%s); recorded paper outcomes remain in the ledger',
                                  type(error).__name__)
                activity = {'queued': False, 'reason': 'Paper activity outbox unavailable'}
            return {**execution, 'paper_update': activity}
        return research

    def _momentum_service(self):
        with self._momentum_lock:
            if self._momentum_watch is None:
                from momentum_watch import MomentumWatch
                self._momentum_watch = MomentumWatch(self.config)
            return self._momentum_watch

    def record_early_entry_setups(self, setups):
        """Offer newly saved shadow signals to the existing quote watch."""
        if (not setups or not getattr(self.config, 'SWING_MOMENTUM_WATCH_ENABLED', False)
                or not getattr(self.config, 'SWING_MOMENTUM_PRECURSOR_ENABLED', True)):
            return 0
        return self._momentum_service().record_early_entry_setups(setups, self.clock())

    def momentum_watch_references(self, now=None):
        """Read shared completed-session levels without downloading daily frames."""
        try:
            return self._momentum_service().references(
                self._context().recommendation_engine.db_path, now or self.clock())
        except (OSError, sqlite3.Error, ValueError, TypeError):
            return {}

    def momentum_session_bounds(self, now=None):
        """Cache confirmed regular bounds/holidays; unavailable coverage retries."""
        now = pd.Timestamp(now or self.clock())
        if pd.isna(now) or now.tzinfo is None:
            return None
        day = now.tz_convert('America/New_York').date()
        with self._momentum_lock:
            cache = self._momentum_session_cache
            if (cache and cache['day'] == day and
                    (cache['verified'] or 0 <= (now-cache['checked']).total_seconds() < 60)):
                return cache['bounds']
            bounds, verified = None, False
            try:
                session = self._context().market_calendar.get_session(day)
                source = str(session.get('source') or '')
                if (session.get('is_trading_day') and session.get('open') and session.get('close')
                        and not source.startswith('fallback')):
                    values = [pytz.timezone('America/New_York').localize(datetime.combine(
                        day, pd.Timestamp(str(session[key])).time())).astimezone(timezone.utc)
                        for key in ('open', 'close')]
                    if values[0] < values[1]:
                        bounds, verified = tuple(values), True
                elif session.get('is_trading_day') is False and session.get('source') == 'alpaca_calendar':
                    verified = True
            except Exception:
                pass
            self._momentum_session_cache = {'day': day, 'checked': now, 'bounds': bounds, 'verified': verified}
            return bounds

    def _remember_momentum_retry(self, research, execution):
        if (not isinstance(execution, dict) or not isinstance(research, dict)
                or execution.get('research_run_id') not in {None, research.get('run_id')}):
            return
        waiting = {row['symbol'] for row in execution.get('paper_decisions') or []
                   if row.get('action') == 'WAIT' and row.get('symbol')}
        if not waiting and (execution.get('scan_skipped') or execution.get('paper_decision_error')
                            or not execution.get('paper_decisions')):
            # A busy first handoff does not establish any fill, but the real
            # immutable batch can still be retried promptly after its first bar.
            try:
                stored = self._research_payload(research.get('run_id'))
                floor = recommendation_confidence_floor(self.config)
                for key in ('recommendations', 'candidate_snapshot'):
                    for item in stored.get(key) if isinstance(stored.get(key), list) else []:
                        if (not isinstance(item, dict) or item.get('action') != 'BUY'
                                or item.get('actionable') is not True or item.get('confidence_valid') is False
                                or isinstance(item.get('confidence'), bool)):
                            continue
                        score = float(item.get('confidence'))
                        if math.isfinite(score) and floor <= score <= 100 and isinstance(item.get('symbol'), str):
                            waiting.add(item['symbol'])
                research = stored
            except (ValueError, TypeError, sqlite3.Error, OSError):
                return
        if not waiting:
            return
        generated = pd.Timestamp(research['generated_at'])
        if generated.tzinfo is None:
            return
        bounds = self.momentum_session_bounds(self.clock())
        expiry = generated+pd.Timedelta(minutes=3)
        next_at = generated.floor('min')+pd.Timedelta(minutes=1, seconds=3)
        if bounds:
            expiry = max(expiry, pd.Timestamp(bounds[0])+pd.Timedelta(minutes=3))
            next_at = max(next_at, pd.Timestamp(bounds[0])+pd.Timedelta(minutes=1, seconds=3))
        with self._momentum_lock:
            for run_id, previous in list(self._momentum_pending.items()):
                previous['symbols'] -= waiting
                if not previous['symbols']:
                    self._momentum_pending.pop(run_id, None)
            self._momentum_pending[research['run_id']] = {
                'symbols': waiting, 'expires': expiry, 'next_at': next_at}
            if len(self._momentum_pending) > 8:
                oldest = min(self._momentum_pending, key=lambda key: self._momentum_pending[key]['expires'])
                self._momentum_pending.pop(oldest, None)

    def _retry_momentum_once(self, now, bounds):
        now = pd.Timestamp(now)
        if not bounds[0] <= now < bounds[1]:
            return None
        with self._momentum_lock:
            for key, pending in list(self._momentum_pending.items()):
                if pending['expires'] <= now:
                    self._momentum_pending.pop(key, None)
            due = [(key, item) for key, item in self._momentum_pending.items() if item['next_at'] <= now]
            if not due:
                return None
            run_id, pending = min(due, key=lambda item: item[1]['next_at'])
            pending['next_at'] = now+pd.Timedelta(seconds=max(10, int(getattr(
                self.config, 'SWING_MOMENTUM_WATCH_SECONDS', 20))))
        result = self.scan(research_run_id=run_id, deliver=False)
        if (result.get('research_run_id') != run_id or result.get('scan_skipped')
                or result.get('paper_decision_error') or not isinstance(result.get('paper_decisions'), list)
                or not result['paper_decisions']):
            return result
        unresolved = {row.get('symbol') for row in result.get('paper_decisions') or []
                      if row.get('action') == 'WAIT'}
        with self._momentum_lock:
            if run_id in self._momentum_pending:
                self._momentum_pending[run_id]['symbols'] &= unresolved
                if not self._momentum_pending[run_id]['symbols']:
                    self._momentum_pending.pop(run_id, None)
        return result

    def _start_momentum_research(self, triggers):
        if self.research_thread and self.research_thread.is_alive():
            return False
        owner = self._acquire_lease('campaign_research_lock', self.clock(), timedelta(hours=6))
        if owner is None:
            return False
        watch = self._momentum_service()
        early_only = triggers[0]['phase'] == 'reclaim'
        source = 'early_entry_watch' if early_only else 'momentum_watch'

        def refresh():
            try:
                now = self.clock()
                fresh = [item for item in triggers if watch.valid_trigger(item, now)]
                if not fresh:
                    return
                watch.mark_started(fresh, now)
                engine = self._context().recommendation_engine
                research = engine.get_top_recommendations(
                    symbols=[item['symbol'] for item in fresh], horizon='WEEK', limit=len(fresh),
                    universe_size=len(fresh), quote_contexts={item['symbol']: item['quote'] for item in fresh},
                    as_of=now, source=source)
                if not early_only and isinstance(research, dict) and research.get('run_id'):
                    execution = self.scan(research_run_id=research['run_id'], deliver=False)
                    self._remember_momentum_retry(research, execution)
                # Recorded fills already have durable campaign signals. Do not
                # send routine per-ticker research receipts from the watch lane.
            except Exception as error:
                self.logger.error('Targeted momentum research failed (%s)', type(error).__name__)
                if not early_only:
                    self._queue_research_failure()
            finally:
                self._release_lease('campaign_research_lock', owner)
        self.research_thread = threading.Thread(target=refresh, daemon=True)
        try:
            self.research_thread.start()
        except Exception:
            self._release_lease('campaign_research_lock', owner)
            raise
        return True

    def watch_momentum_once(self):
        """One bounded read-only watch pass; genuine rescoring runs separately."""
        if (not getattr(self.config, 'SWING_MOMENTUM_WATCH_ENABLED', False)
                or not self.config.SWING_CAMPAIGN_ENABLED
                or getattr(self.config, 'PAPER_PROPOSALS_ENABLED', False)):
            return {'status': 'disabled', 'rescored': 0}
        if not self._momentum_poll_lock.acquire(blocking=False):
            return {'status': 'busy', 'rescored': 0}
        try:
            now = pd.Timestamp(self.clock())
            interval = max(10, int(getattr(self.config, 'SWING_MOMENTUM_WATCH_SECONDS', 20)))
            if self._momentum_last_poll is not None and 0 <= (now-self._momentum_last_poll).total_seconds() < interval:
                return {'status': 'throttled', 'rescored': 0}
            self._momentum_last_poll = now
            state = self.campaign.status(now=now.to_pydatetime())
            if state.get('status') in {'scheduled', 'paused'}:
                return {'status': state['status'], 'rescored': 0}
            bounds = self.momentum_session_bounds(now)
            if not bounds or not bounds[0]-timedelta(minutes=30) <= now < bounds[1]:
                return {'status': 'outside_verified_watch_session', 'rescored': 0}
            self._retry_momentum_once(now, bounds)
            references = self.momentum_watch_references(now)
            if not references:
                if self._research_due(self.clock()):
                    self._start_research()
                return {'status': 'awaiting_versioned_broad_research', 'rescored': 0}
            watch = self._momentum_service()
            selected = watch.select(references, now=now)
            quotes = self._context().data_provider.get_live_quotes([item['symbol'] for item in selected])
            observed_now = self.clock()
            # Never use a previous session's observation as premarket evidence.
            quotes = {symbol: quote for symbol, quote in (quotes.items() if isinstance(quotes, dict) else [])
                      if watch.valid_quote(quote, observed_now)
                      and pd.Timestamp(quote['observed_at']) >= pd.Timestamp(bounds[0]-timedelta(minutes=30))}
            catalysts = {}
            store = getattr(self, 'momentum_event_store', None)
            if store is not None:
                try:
                    from catalyst_watch import recent_catalysts
                    catalysts = recent_catalysts(store, [item['symbol'] for item in selected], observed_now)
                except Exception as error:
                    self.logger.warning('Momentum catalyst context unavailable (%s)', type(error).__name__)
            triggers = watch.observe(selected, quotes, observed_now, catalysts=catalysts)
            limit = max(1, min(2, int(getattr(self.config, 'SWING_MOMENTUM_RESCORE_LIMIT', 2))))
            early_only = bool(triggers and triggers[0]['phase'] == 'reclaim')
            chosen = [item for item in triggers if (item['phase'] == 'reclaim') == early_only][:limit]
            started = self._start_momentum_research(chosen) if chosen else False
            return {'status': 'rescoring' if started else 'watching', 'watched': len(selected),
                    'triggered': [item['symbol'] for item in triggers],
                    'rescored': len(chosen) if started else 0}
        finally:
            self._momentum_poll_lock.release()

    def _queue_research_failure(self):
        """Report incomplete coverage without putting transport in a scan loop."""
        try:
            from paper_updates import queue_health
            queue_health('General trading research refresh failed; coverage incomplete. '
                         'No new paper purchase is implied by this update; the worker will retry.',
                         config=self.config, now=self.clock())
        except Exception as error:
            self.logger.error('Research-health activity could not be queued (%s); protective monitoring continues',
                              type(error).__name__)

    def _start_research(self):
        """Research never blocks the next protective scan. Lease spans processes."""
        if self.research_thread and self.research_thread.is_alive():
            return
        owner = self._acquire_lease('campaign_research_lock', self.clock(), timedelta(hours=6))
        if owner is None:
            return
        def refresh():
            try:
                self._refresh_research()
            except Exception as error:
                self.logger.error('Campaign research refresh failed (%s)', type(error).__name__)
                self._queue_research_failure()
            finally:
                self._release_lease('campaign_research_lock', owner)
        self.research_thread = threading.Thread(target=refresh, daemon=True)
        try:
            self.research_thread.start()
        except Exception:
            self._release_lease('campaign_research_lock', owner)
            raise

    def _deliver_pending(self):
        if not self.config.OPENCLAW_ENABLED:
            return
        if self.notifications is None:
            from notifications import NotificationService
            self.notifications = NotificationService()
        pending = self.campaign.list_pending_signals()
        # Preserve every dated receipt, but surface protective outcomes before
        # an older backlog of entry receipts. Sorting is stable within a type.
        priority = {'SELL': 0, 'PAUSE': 1, 'BUY': 2}
        for signal in sorted(pending, key=lambda item: priority.get(item.get('action'), 3)):
            options = {}
            if getattr(self.notifications, 'supports_delivery_keys', False) is True:
                identity = '\0'.join([str(self.campaign.db_path.resolve()), str(signal['id']),
                                      str(signal.get('created_at') or '')])
                options['delivery_key'] = 'campaign:' + hashlib.sha256(identity.encode()).hexdigest()
            if not self.notifications.send_openclaw_whatsapp(format_campaign_signal(signal), **options):
                return
            self.campaign.mark_signal_delivered(signal['id'])
        if getattr(self.config, 'PAPER_PROPOSALS_ENABLED', False):
            from trade_proposals import format_buy_proposal
            store = self._proposal_store()
            selected, messages = [], []
            for proposal in store.pending_delivery(book='trading', now=self.clock()):
                body = format_buy_proposal(proposal)
                if messages and sum(map(len, messages)) + len(body) + 2 * len(messages) > 2400:
                    break
                selected.append(proposal)
                messages.append(body)
            if messages and self.notifications.send_openclaw_whatsapp('\n\n'.join(messages)):
                for proposal in selected:
                    store.mark_delivered(proposal['id'], now=self.clock())

    def _proposal_store(self):
        if self.proposal_store is None:
            from trade_proposals import PaperProposalStore
            self.proposal_store = PaperProposalStore(self.campaign.db_path, config=self.config, clock=self.clock)
        return self.proposal_store

    def _proposal_expiry(self, now):
        eastern = now.astimezone(pytz.timezone('US/Eastern'))
        session = self._context().market_calendar.get_session(eastern.date())
        if not session.get('is_trading_day') or not session.get('open') or not session.get('close'):
            raise ValueError('Confirmed exchange hours unavailable for proposal')
        bounds = [pytz.timezone('US/Eastern').localize(datetime.combine(
            eastern.date(), pd.Timestamp(str(session[key])).time())) for key in ('open', 'close')]
        if not bounds[0] <= now < bounds[1]:
            raise ValueError('Proposal cannot be created outside the confirmed exchange session')
        ttl = float(getattr(self.config, 'PAPER_PROPOSAL_VALID_SECONDS', 900))
        if not math.isfinite(ttl) or not 0 < ttl <= 3600:
            raise ValueError('Proposal lifetime must be between 1 and 3600 seconds')
        return min(now + timedelta(seconds=ttl), bounds[1]).astimezone(timezone.utc)

    def _create_entry_proposals(self, scanner, candidates):
        if not candidates:
            return []
        store = self._proposal_store()
        now = self.clock()
        expiry = self._proposal_expiry(now)
        buffer = float(getattr(self.config, 'PAPER_PROPOSAL_PRICE_BUFFER_PCT', .0025))
        if not math.isfinite(buffer) or not 0 <= buffer <= .01:
            raise ValueError('Proposal price buffer must be between zero and 1%')
        active = store.list(book='trading', statuses=['PENDING_DELIVERY', 'OPEN', 'EXECUTING'], now=now)
        # Filled-but-unreconciled claims are already represented by holdings.
        # Read holdings AFTER this check; a concurrent approval can therefore
        # only double-reserve conservatively, never free unspent capacity.
        reserved = [proposal for proposal in active if self.campaign.proposal_fill(proposal['id']) is None]
        state = self.campaign.status(now=now)
        policy, fee = self.campaign.policy, self.campaign.policy['cost_bps'] / 10000
        capital = policy['capital']
        held = state['positions']
        existing_risk = sum(position['stop_risk'] for position in held)
        available = max(0, state['cash'] - capital * policy['reserve_pct'])
        actual_symbols, sector_exposure, unknown_actual = set(), {}, 0
        for position in held:
            sector = _sector_key(position.get('sector'))
            sector_exposure[sector] = sector_exposure.get(sector, 0) + position['market_value']
        actual_path = getattr(self.config, 'CONFIRMED_HOLDINGS_DB_PATH', None)
        if actual_path and Path(actual_path).is_file():
            from confirmed_holdings import ConfirmedHoldingsMonitor
            actual = ConfirmedHoldingsMonitor(config=self.config, clock=lambda: now).status()['books']['trading']
            if actual['cash'] is None or actual.get('cash_reconciliation_required'):
                return self._record_proposal_pause(scanner, 'Confirmed actual cash needs reconciliation; new buy proposals are paused')
            if actual.get('drawdown_pct', 0) >= policy['max_drawdown_pct'] * 100:
                return self._record_proposal_pause(scanner, 'Confirmed actual trading drawdown limit reached; new buy proposals are paused')
            available = min(available, max(0, actual['cash'] - capital * policy['reserve_pct']))
            actual_symbols = {position['symbol'] for position in actual['positions']}
            actual_risk = sum(max(0, position['quantity'] * (position['entry_price'] - position['stop_price']))
                              + max(0, position['cost_basis'] - position['quantity'] * position['entry_price'])
                              + position['quantity'] * position['stop_price'] * fee
                              for position in actual['positions'])
            existing_risk = max(existing_risk, actual_risk)
            proposal_sectors = {}
            for historical in reversed(store.list(book='trading', now=now)):
                proposal_sectors.setdefault(historical['symbol'], _sector_key(
                    (historical.get('evidence') or {}).get('candidate', {}).get('sector')))
            actual_sectors = {}
            for position in actual['positions']:
                sector = proposal_sectors.get(position['symbol'], 'unknown')
                actual_sectors[sector] = actual_sectors.get(sector, 0) + position['market_value']
            unknown_actual = actual_sectors.get('unknown', 0)
            for sector, value in actual_sectors.items():
                sector_exposure[sector] = max(sector_exposure.get(sector, 0), value)
        risk_available = max(0, capital * policy['max_open_risk_pct'] - existing_risk)
        held_symbols = {position['symbol'] for position in held} | actual_symbols
        position_capacity = max(0, policy['max_positions'] - len(held_symbols))
        for proposal in reserved:
            quantity, price, stop = proposal['quantity'], proposal['max_price'], proposal['stop_loss']
            available -= quantity * price * (1 + fee)
            risk_available -= quantity * (price - stop + fee * (price + stop))
            sector = _sector_key((proposal.get('evidence') or {}).get('candidate', {}).get('sector'))
            sector_exposure[sector] = sector_exposure.get(sector, 0) + quantity * price
        position_capacity -= len(reserved)
        active_symbols = {proposal['symbol'] for proposal in active}
        active_count = len(reserved)
        created, rejected = [], []
        for candidate in candidates:
            symbol = candidate['symbol']
            if symbol in actual_symbols:
                rejected.append({'symbol': symbol, 'reason': 'Already recorded as an actual holding; no duplicate buy proposal'})
                continue
            if symbol in active_symbols:
                # Its budget was reserved once above. Deduplication must never
                # consume the same cash/risk capacity again on a later scan.
                continue
            if active_count >= 5 or position_capacity <= 0:
                rejected.append({'symbol': symbol, 'reason': 'Active proposal or position-count limit reached'})
                continue
            observation = scanner.last_observations.get(symbol)
            if not observation:
                rejected.append({'symbol': symbol, 'reason': 'Fresh proposal price unavailable'})
                continue
            reference = float(observation['price'])
            maximum = round(reference * (1 + buffer), 6)
            # These prices are explicitly hypothetical sizing inputs, not marks
            # or fills. The ledger preview cannot change cash or positions.
            sizing_candidate = {**candidate, 'entry_price': maximum}
            sizing_observation = {**observation, 'price': maximum}
            preview = self.campaign.preview_entry(sizing_candidate, sizing_observation, now=now)
            if not isinstance(preview, dict):
                rejected.append({'symbol': symbol, 'reason': str(preview)})
                continue
            sector = _sector_key(preview.get('sector'))
            sector_remaining = max(0, capital * policy['sector_cap_pct'] - sector_exposure.get(sector, 0)
                                   - (unknown_actual if sector != 'unknown' else 0))
            unit_risk = maximum - float(candidate['stop_loss']) + fee * (maximum + float(candidate['stop_loss']))
            quantity = math.floor(min(preview['quantity'], available / (maximum * (1 + fee)),
                                      risk_available / unit_risk, sector_remaining / maximum) + 1e-10)
            if quantity < 1:
                rejected.append({'symbol': symbol, 'reason': 'Outstanding proposals and holdings exhaust cash, sector or stop-risk capacity'})
                continue
            cost = quantity * maximum * (1 + fee)
            proposal = store.create(
                book='trading', symbol=symbol, quantity=quantity, max_price=maximum,
                valid_until=expiry, stop_loss=float(candidate['stop_loss']),
                target_price=float(candidate['target_price']), horizon='WEEK', budget=cost,
                reason=str(candidate.get('reason') or candidate.get('strategy') or 'Entry conditions passed'),
                evidence={'candidate': candidate, 'observation': observation,
                          'original_reference_price': reference,
                          'sizing_basis': 'maximum permitted price; not an observed fill',
                          'initial_capital': self.campaign.policy['capital'],
                          'max_cost_including_modeled_fee': cost}, now=now,
            )
            if proposal['status'] in {'PENDING_DELIVERY', 'OPEN'}:
                created.append(proposal)
                available -= cost
                risk_available -= quantity * unit_risk
                sector_exposure[sector] = sector_exposure.get(sector, 0) + quantity * maximum
                position_capacity -= 1
                active_count += 1
                active_symbols.add(symbol)
            else:
                rejected.append({'symbol': symbol,
                                 'reason': 'Today\'s proposal is already ' + proposal['status'].lower() + '; no duplicate proposal sent'})
        scanner.last_scan['proposal_count'] = len(created)
        scanner.last_scan['proposal_rejections'] = rejected
        scanner.last_scan['proposal_capacity'] = {'remaining_cash_after_reserve': max(0, available),
                                                 'remaining_stop_risk': max(0, risk_available),
                                                 'active_proposal_count': active_count,
                                                 'maximum_active_proposals': 5}
        if rejected and not created:
            scanner.last_scan.update(status='risk_limited', reason='No paper buy proposals; ledger sizing/risk checks rejected candidates')
        try:
            from scan_health import record_scan_health
            record_scan_health(self.campaign.db_path, scanner.last_scan)
        except Exception as error:
            self.logger.warning('Proposal sizing audit unavailable (%s)', type(error).__name__)
        return created

    def _record_proposal_pause(self, scanner, reason):
        scanner.last_scan.update(status='risk_limited', reason=reason, proposal_count=0,
                                 proposal_rejections=[{'symbol': '*', 'reason': reason}])
        try:
            from scan_health import record_scan_health
            record_scan_health(self.campaign.db_path, scanner.last_scan)
        except Exception as error:
            self.logger.warning('Proposal pause audit unavailable (%s)', type(error).__name__)
        return []

    def _research_payload(self, run_id):
        """Read one stored research batch without creating or changing its DB."""
        path = Path(self._context().recommendation_engine.db_path)
        if not path.is_file():
            raise ValueError('Stored research batch unavailable')
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
            columns = {row[1] for row in conn.execute('PRAGMA table_info(recommendation_runs)')}
            if 'run_id' in columns:
                rows = conn.execute('SELECT payload_json FROM recommendation_runs WHERE run_id=? LIMIT 2',
                                    (run_id,)).fetchall()
            else:
                # Older local stores may identify runs only inside the payload.
                rows = conn.execute('SELECT payload_json FROM recommendation_runs '
                                    'ORDER BY generated_at DESC LIMIT 500').fetchall()
        matches = []
        for row in rows:
            try:
                payload = json.loads(row[0])
            except (TypeError, ValueError):
                continue
            if isinstance(payload, dict) and payload.get('run_id') == run_id:
                matches.append(payload)
        if len(matches) != 1:
            raise ValueError('Exact stored research batch unavailable or ambiguous')
        return matches[0]

    def _enqueue_research_request(self, run_id, now):
        """Remember valid published requests even when another scan owns the lease."""
        try:
            if (not isinstance(run_id, str) or not 0 < len(run_id) <= 128
                    or any(ord(char) < 32 for char in run_id)):
                return False
            payload = self._research_payload(run_id)
            if (not isinstance(payload.get('recommendations'), list)
                    or not isinstance(payload.get('candidate_snapshot', []), list)):
                return False
            generated = pd.Timestamp(payload.get('generated_at'))
            if pd.isna(generated) or generated.tzinfo is None or generated > pd.Timestamp(now):
                return False
            generated = generated.tz_convert('UTC')
            session_day = generated.tz_convert('US/Eastern').date().isoformat()
            today = now.astimezone(pytz.timezone('US/Eastern')).date().isoformat()
            symbols = []
            for key in ('recommendations', 'candidate_snapshot'):
                for pick in payload.get(key) if isinstance(payload.get(key), list) else []:
                    if (not isinstance(pick, dict) or str(pick.get('action') or '').upper() != 'BUY'
                            or pick.get('asset_scope_eligible') is False):
                        continue
                    symbol = str(pick.get('symbol') or '').strip().upper()
                    if (0 < len(symbol) <= 15 and symbol.replace('.', '').replace('-', '').isalnum()
                            and symbol not in symbols and len(symbols) < 120):
                        symbols.append(symbol)
            with closing(sqlite3.connect(self.campaign.db_path, timeout=10)) as conn, conn:
                conn.execute("UPDATE campaign_research_requests SET status='EXPIRED' "
                             "WHERE status='PENDING' AND session_date<?", (today,))
                conn.execute('''INSERT OR IGNORE INTO campaign_research_requests
                    (run_id,generated_at,session_date,requested_at,status,symbols_json) VALUES(?,?,?,?,?,?)''',
                    (run_id, generated.isoformat(), session_day, now.isoformat(),
                     'EXPIRED' if session_day < today else 'PENDING', json.dumps(symbols)))
            return True
        except (OSError, sqlite3.Error, ValueError, TypeError, AttributeError):
            return False

    def _pending_research_request(self, now):
        today = now.astimezone(pytz.timezone('US/Eastern')).date().isoformat()
        with closing(sqlite3.connect(self.campaign.db_path, timeout=10)) as conn, conn:
            conn.execute("UPDATE campaign_research_requests SET status='EXPIRED' "
                         "WHERE status='PENDING' AND session_date<?", (today,))
            conn.execute("DELETE FROM campaign_research_requests WHERE status!='PENDING' AND requested_at<?",
                         ((now - timedelta(days=30)).isoformat(),))
            row = conn.execute('''SELECT run_id FROM campaign_research_requests
                WHERE status='PENDING' AND session_date=?
                ORDER BY COALESCE(last_attempt_at,requested_at),attempt_count,requested_at,run_id LIMIT 1''',
                               (today,)).fetchone()
        return row[0] if row else None

    def _requested_watch_symbols(self, now):
        """Carry recent requested symbols into fresh research, never old fills."""
        symbols = []
        with closing(sqlite3.connect(self.campaign.db_path, timeout=10)) as conn:
            rows = conn.execute('''SELECT symbols_json FROM campaign_research_requests
                WHERE requested_at>=? ORDER BY requested_at DESC,run_id LIMIT 120''',
                                ((now - timedelta(days=7)).isoformat(),)).fetchall()
        for row in rows:
            try:
                values = json.loads(row[0])
            except (TypeError, ValueError):
                continue
            for symbol in values if isinstance(values, list) else []:
                if (not isinstance(symbol, str) or not 0 < len(symbol) <= 15
                        or not symbol.replace('.', '').replace('-', '').isalnum()):
                    continue
                if symbol not in symbols:
                    symbols.append(symbol)
                    if len(symbols) == 120:
                        return symbols
        return symbols

    def _report_paper_decisions(self, status, research_run_id=None):
        result = self._with_paper_decisions(status, research_run_id)
        run_id = result.get('research_run_id')
        now = self.clock()
        if run_id and self._enqueue_research_request(run_id, now):
            decisions = result.get('paper_decisions') or []
            complete = (not result.get('paper_decision_error') and
                        all(row.get('action') in {'BUY_RECORDED', 'HOLD', 'REJECTED'} for row in decisions))
            # A stored batch with no BUY ideas has no purchase to retry.
            outcome = json.dumps({'decisions': decisions, 'reason': result.get('scan_skipped')
                                  or result.get('paper_decision_error')}, allow_nan=False)
            with closing(sqlite3.connect(self.campaign.db_path, timeout=10)) as conn, conn:
                conn.execute('''UPDATE campaign_research_requests SET last_attempt_at=?,
                    attempt_count=attempt_count+1,status=?,outcome_json=? WHERE run_id=? AND status='PENDING' ''',
                    (now.isoformat(), 'DONE' if complete else 'PENDING', outcome, run_id))
        return result

    def _trade_proofs(self, status):
        """Verify entry/holding IDs against the funded paper ledger itself."""
        ids = set()
        for row in list(status.get('new_entries') or []) + list(status.get('positions') or []):
            if not isinstance(row, dict):
                continue
            value = row.get('trade_id', row.get('id'))
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                ids.add(value)
        if not ids:
            return {}
        path = Path(self.campaign.db_path)
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute('SELECT t.*,s.id AS signal_id FROM campaign_trades t '
                                "LEFT JOIN campaign_signals s ON s.event_key='BUY:' || t.id "
                                'WHERE t.id IN (' + ','.join('?' for _ in ids) + ')', sorted(ids)).fetchall()
        return {row['id']: dict(row) for row in rows}

    def _with_paper_decisions(self, status, research_run_id=None):
        """Describe recorded outcomes; research alone can never prove a buy."""
        diagnostics = status.get('scan_diagnostics') or {}
        run_id = research_run_id or (diagnostics.get('research_filter') or {}).get('selected_run_id')
        result = {**status, 'research_run_id': run_id, 'paper_decisions': []}
        if not run_id:
            return result
        try:
            payload = self._research_payload(run_id)
        except (OSError, sqlite3.Error, ValueError, AttributeError) as error:
            result['paper_decision_error'] = 'Stored research outcomes unavailable: ' + type(error).__name__
            return result
        try:
            proofs = self._trade_proofs(status)
        except (OSError, sqlite3.Error, ValueError):
            proofs = {}
            result['paper_decision_error'] = 'Recorded paper trades could not be verified'
        versions = {}
        for key in ('recommendations', 'candidate_snapshot'):
            for pick in payload.get(key) if isinstance(payload.get(key), list) else []:
                if not isinstance(pick, dict) or str(pick.get('action') or '').upper() != 'BUY':
                    continue
                symbol = str(pick.get('symbol') or '').strip().upper()
                if symbol:
                    versions.setdefault(symbol, []).append(pick)

        def safe_score(pick):
            raw = pick.get('confidence')
            try:
                number = float(raw)
                return number if (not isinstance(raw, bool) and math.isfinite(number)
                                  and 0 <= number <= 100 and pick.get('confidence_valid') is not False) else None
            except (TypeError, ValueError, OverflowError):
                return None

        entries = {row['symbol']: row for row in status.get('new_entries') or [] if isinstance(row, dict)}
        held = {row['symbol']: row for row in status.get('positions') or [] if isinstance(row, dict)}
        ledger_rejections = {
            row.get('symbol'): str(row.get('reason') or '') +
            ('; Rotation deferred: ' + str(row['rotation_reason']) if row.get('rotation_reason') else '')
            for row in diagnostics.get('ledger_rejections') or [] if isinstance(row, dict)}
        try:
            floor = recommendation_confidence_floor(self.config)
        except ValueError:
            floor = None
        for symbol, picks in versions.items():
            eligible = [pick for pick in picks if pick.get('actionable') and safe_score(pick) is not None
                        and floor is not None and safe_score(pick) >= floor]
            pick = (eligible or picks)[0]
            decision = {'symbol': symbol, 'action': 'WAIT',
                        'horizon': pick.get('horizon') or payload.get('horizon') or 'WEEK'}
            score = safe_score(pick)
            if score is not None:
                decision['confidence'] = score
            evidence, action = None, None
            for candidate, label in ((entries.get(symbol), 'BUY_RECORDED'), (held.get(symbol), 'HOLD')):
                if candidate is None:
                    continue
                proof = proofs.get(candidate.get('trade_id', candidate.get('id')))
                if (proof and proof['symbol'] == symbol and proof['exit_time'] is None
                        and proof['quantity'] > 0 and math.isfinite(proof['entry_price']) and proof['entry_price'] > 0):
                    evidence, action = proof, label
                    break
            if evidence is not None:
                decision.update(action=action, research_horizon=decision['horizon'], horizon='WEEK',
                                trade_id=evidence['id'], signal_id=evidence['signal_id'],
                                quantity=evidence['quantity'], entry_price=evidence['entry_price'],
                                stop_loss=evidence['stop_loss'], target_price=evidence['target_price'],
                                reason=('Paper purchase recorded in the funded trading book; hold until an exit rule applies.'
                                        if action == 'BUY_RECORDED' else
                                        'Already held in the funded paper book; no duplicate purchase.'))
            elif symbol in (diagnostics.get('research_filter') or {}).get('superseded_symbols', {}):
                replacement = diagnostics['research_filter']['superseded_symbols'][symbol]
                reason = (diagnostics.get('entry_rejections', {}).get(symbol)
                          or 'Superseded by newer same-session research; the older idea cannot purchase')
                if replacement.get('run_id'):
                    reason += ' [research batch ' + str(replacement['run_id']) + ']'
                decision.update(action='REJECTED', reason=reason)
            elif not eligible and floor is not None:
                reason = (diagnostics.get('research_filter') or {}).get('rejections', {}).get(symbol)
                if not reason:
                    notes = list(str(item) for item in pick.get('objections') or [])
                    if score is None:
                        notes.insert(0, 'Research confidence score is missing or invalid')
                    elif score < floor:
                        notes.insert(0, f'Signal confidence score {score:g}/100 is below the common floor {floor:g}/100')
                    if not pick.get('actionable') and not notes:
                        notes.append('Research BUY did not pass existing council checks')
                    reason = '; '.join(notes) or 'No actionable research version passed the common entry policy'
                decision.update(action='REJECTED', reason=reason)
            else:
                reason = (status.get('scan_skipped') or status.get('pause_reason')
                          or diagnostics.get('entry_rejections', {}).get(symbol)
                          or diagnostics.get('observation_errors', {}).get(symbol)
                          or ledger_rejections.get(symbol) or diagnostics.get('reason'))
                research_filter = diagnostics.get('research_filter') or {}
                selected_symbols = research_filter.get('selected_symbols')
                if (not status.get('scan_skipped') and not status.get('pause_reason')
                        and research_filter.get('selected_run_id') == run_id
                        and isinstance(selected_symbols, list) and symbol not in selected_symbols):
                    reason = 'Research qualified, but this scan reached its candidate evaluation limit; no simulated fill recorded'
                if not reason and status.get('status') == 'scheduled':
                    reason = 'Paper portfolio starts ' + str(status.get('start_date'))
                if not reason and symbol in (entries.keys() | held.keys()):
                    reason = 'Paper holding or fill was reported but its ledger record could not be verified'
                decision['reason'] = reason or 'No simulated fill recorded; fresh entry checks must pass'
            decision['reason'] = ' '.join(str(decision['reason']).split())[:700]
            result['paper_decisions'].append(decision)
        return result

    def scan(self, deliver=True, refresh_research=False, research_run_id=None):
        result = self._scan_once(refresh_research=refresh_research, research_run_id=research_run_id)
        # Compatibility for explicit/manual callers: the lease is already
        # released before any slow notification transport is invoked. The
        # normal price worker uses deliver=False and a dedicated delivery loop.
        if (deliver and self.config.SWING_CAMPAIGN_ENABLED and result.get('status') != 'scheduled'
                and result.get('scan_skipped') != 'another monitor is running'):
            self._deliver_pending()
        return result

    def _scan_once(self, refresh_research=False, research_run_id=None):
        from swing_scanner import SwingCampaignScanner
        now = self.clock()
        status = self.campaign.status(now=now)
        if research_run_id:
            self._enqueue_research_request(research_run_id, now)
        else:
            research_run_id = self._pending_research_request(now)
        if not self.config.SWING_CAMPAIGN_ENABLED or status['status'] == 'scheduled':
            return self._report_paper_decisions(status, research_run_id)
        owner = self._acquire_lease('campaign_scan_lock', now, timedelta(minutes=30))
        if owner is None:
            return self._report_paper_decisions({**status, 'scan_skipped': 'another monitor is running'}, research_run_id)
        try:
            if not self._session_open(now):
                return self._report_paper_decisions({**status, 'scan_skipped': 'outside confirmed exchange session'}, research_run_id)
            scanner = SwingCampaignScanner(self._context(), clock=self.clock)
            # Protective exits run before the slower candidate research.
            status = scanner.scan(allow_entries=False)
            if status['status'] != 'paused':
                try:
                    if refresh_research and self._research_due(self.clock()):
                        self._start_research()
                except Exception as exc:
                    self.logger.warning('Campaign research refresh failed (%s)', type(exc).__name__)
                    self._queue_research_failure()
                current = self.clock()
                if self._session_open(current):
                    if getattr(self.config, 'PAPER_PROPOSALS_ENABLED', False):
                        status = scanner.scan(proposals_only=True, **({'expected_run_id': research_run_id} if research_run_id else {}))
                        try:
                            proposals = self._create_entry_proposals(scanner, status.get('entry_proposals') or [])
                            status['buy_proposals'] = proposals
                        except Exception as error:
                            self.logger.exception('Paper proposal preparation failed; protective scans and recorded exits continue')
                            scanner.last_scan.update(status='proposal_unavailable',
                                                     reason='Buy proposals unavailable: ' + type(error).__name__)
                            status['buy_proposals'] = []
                            try:
                                from scan_health import record_scan_health
                                record_scan_health(self.campaign.db_path, scanner.last_scan)
                            except Exception:
                                pass  # An audit failure cannot suppress recorded exit delivery.
                    else:
                        status = scanner.scan(**({'expected_run_id': research_run_id} if research_run_id else {}))
            return self._report_paper_decisions({**status, 'scan_diagnostics': getattr(scanner, 'last_scan', {})}, research_run_id)
        finally:
            self._release_lease('campaign_scan_lock', owner)
