"""Durable owner-only research receipts. Retrying a receipt never runs a trade."""

from contextlib import closing, contextmanager
from datetime import datetime, time, timedelta, timezone
import json
import math
import os
from pathlib import Path
import sqlite3
from uuid import uuid4
from zoneinfo import ZoneInfo

import pandas as pd

from config import Config


UTC = timezone.utc
ET = ZoneInfo('America/New_York')


def _when(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError('An aware timestamp is required')
    return stamp.tz_convert('UTC')


def _now(value=None):
    return _when(value if value is not None else datetime.now(UTC))


def _number(value):
    try:
        number = float(value)
        return number if not isinstance(value, bool) and math.isfinite(number) else None
    except (ValueError, TypeError, OverflowError):
        return None


class PaperUpdateOutbox:
    """Nonfinancial bookkeeping inside an already initialized funded ledger."""

    def __init__(self, config=None):
        self.config = config or Config()
        self.path = Path(self.config.SWING_CAMPAIGN_DB_PATH)

    @contextmanager
    def connection(self):
        if not self.path.is_file():
            raise ValueError('The funded trading ledger is unavailable')
        # mode=rw also prevents creation if the file disappears after is_file().
        with closing(sqlite3.connect(self.path.resolve().as_uri()+'?mode=rw', uri=True, timeout=10)) as conn:
            conn.row_factory = sqlite3.Row
            if conn.execute('SELECT 1 FROM campaign_meta WHERE id=1').fetchone() is None:
                raise ValueError('The funded trading ledger is uninitialized')
            conn.executescript('''
                CREATE TABLE IF NOT EXISTS paper_research_outbox (
                    run_id TEXT PRIMARY KEY, kind TEXT NOT NULL,
                    session_date TEXT NOT NULL, hour_slot TEXT NOT NULL,
                    research_at TEXT NOT NULL, body TEXT NOT NULL,
                    created_at TEXT NOT NULL, expires_at TEXT NOT NULL,
                    status TEXT NOT NULL, attempt_count INTEGER NOT NULL DEFAULT 0,
                    next_attempt_at TEXT NOT NULL, lease_owner TEXT, lease_until TEXT,
                    delivered_at TEXT, last_error TEXT);
                CREATE INDEX IF NOT EXISTS paper_research_outbox_due
                    ON paper_research_outbox(status,next_attempt_at);
                CREATE TABLE IF NOT EXISTS paper_research_daily_jobs (
                    session_date TEXT PRIMARY KEY, status TEXT NOT NULL,
                    owner TEXT, lease_until TEXT, next_attempt_at TEXT NOT NULL,
                    run_id TEXT, updated_at TEXT NOT NULL);
            ''')
            with conn:
                conn.execute('BEGIN IMMEDIATE')
                yield conn

    def _expire(self, conn, now):
        day = now.astimezone(ET).date().isoformat()
        conn.execute("UPDATE paper_research_outbox SET status='EXPIRED',lease_owner=NULL,lease_until=NULL "
                     "WHERE status IN ('PENDING','UNCERTAIN') AND (session_date<>? OR expires_at<=?)",
                     (day, now.isoformat()))
        # A crash after handing a message to the gateway is not proof of failure.
        conn.execute("UPDATE paper_research_outbox SET status='UNCERTAIN',lease_owner=NULL,lease_until=NULL,"
                     "last_error='Delivery worker ended before acknowledgement' "
                     "WHERE status='SENDING' AND lease_until<=?", (now.isoformat(),))
        conn.execute("UPDATE paper_research_outbox SET status='EXPIRED' WHERE status='UNCERTAIN' "
                     'AND (session_date<>? OR expires_at<=?)', (day, now.isoformat()))

    def _enqueue(self, run_id, kind, generated, body, now):
        day, hour = now.astimezone(ET).date().isoformat(), now.astimezone(ET).strftime('%Y-%m-%dT%H')
        minutes = max(5, min(180, int(getattr(self.config, 'PAPER_RESEARCH_UPDATE_MAX_AGE_MINUTES', 90))))
        midnight = datetime.combine(now.astimezone(ET).date()+timedelta(days=1), time(), ET).astimezone(UTC)
        expires = min(generated+timedelta(minutes=minutes), midnight)
        if expires <= now:
            return {'queued': False, 'reason': 'Research receipt has expired', 'run_id': run_id}
        with self.connection() as conn:
            self._expire(conn, now)
            existing = conn.execute('SELECT status FROM paper_research_outbox WHERE run_id=?', (run_id,)).fetchone()
            if existing:
                return {'queued': False, 'reason': 'Research receipt already recorded', 'run_id': run_id,
                        'status': existing['status']}
            if kind == 'RESEARCH':
                newer = [row for row in conn.execute("SELECT run_id,research_at FROM paper_research_outbox "
                         "WHERE kind='RESEARCH' AND session_date=? AND status IN ('PENDING','SENDING','DELIVERED','UNCERTAIN')", (day,))
                         if _when(row['research_at']) > generated]
                if newer:
                    return {'queued': False, 'reason': 'A newer research receipt already exists', 'run_id': run_id}
                conn.execute("UPDATE paper_research_outbox SET status='SUPERSEDED' "
                             "WHERE kind='RESEARCH' AND session_date=? AND status IN ('PENDING','UNCERTAIN')", (day,))
            conn.execute('INSERT INTO paper_research_outbox '
                         '(run_id,kind,session_date,hour_slot,research_at,body,created_at,expires_at,status,next_attempt_at) '
                         "VALUES(?,?,?,?,?,?,?,?,'PENDING',?)",
                         (run_id, kind, day, hour, generated.isoformat(), body, now.isoformat(), expires.isoformat(), now.isoformat()))
            if kind == 'RESEARCH':
                conn.execute("UPDATE paper_research_daily_jobs SET status='QUEUED',run_id=?,updated_at=? "
                             'WHERE session_date=?', (run_id, now.isoformat(), day))
            return {'queued': True, 'run_id': run_id, 'status': 'PENDING'}

    def deliver_pending(self, notifications=None, now=None, limit=1):
        explicit_now = now
        now = _now(now)
        if (not getattr(self.config, 'OPENCLAW_ENABLED', False)
                or not getattr(self.config, 'PAPER_RESEARCH_UPDATES_ENABLED', True)):
            return []
        if notifications is None:
            from notifications import NotificationService
            notifications = NotificationService()
        outcomes = []
        for _ in range(max(0, min(5, int(limit)))):
            owner = str(uuid4())
            with self.connection() as conn:
                self._expire(conn, now)
                statuses = "status='PENDING'"
                if getattr(self.config, 'OPENCLAW_RETRY_AMBIGUOUS_SENDS', False):
                    statuses += " OR status='UNCERTAIN'"
                row = conn.execute('SELECT * FROM paper_research_outbox WHERE ('+statuses+') '
                                   'AND next_attempt_at<=? ORDER BY created_at DESC LIMIT 1', (now.isoformat(),)).fetchone()
                if row is None:
                    break
                conn.execute("UPDATE paper_research_outbox SET status='SENDING',attempt_count=attempt_count+1,"
                             'lease_owner=?,lease_until=? WHERE run_id=?',
                             (owner, (now+timedelta(minutes=15)).isoformat(), row['run_id']))
            sent, error = False, ''
            try:
                # Do not accept a destination argument; the configured owner is pinned.
                options = {'delivery_key': 'paper-research:'+row['run_id']} if getattr(notifications, 'supports_delivery_keys', False) is True else {}
                sent = bool(notifications.send_openclaw_whatsapp(row['body'], **options))
                if not sent:
                    getter = getattr(notifications, 'get_last_error', None)
                    error = getter() if callable(getter) else ''
                    error = error if isinstance(error, str) else ''
            except Exception as exc:
                error = 'Delivery raised '+type(exc).__name__
                if isinstance(exc, TimeoutError):
                    error = 'Delivery timed out; acknowledgement unavailable'
            from notifications import NotificationService
            getter = getattr(notifications, 'get_last_delivery_outcome', None)
            outcome = getter() if callable(getter) else None
            definite = any(marker in error for marker in NotificationService.RETRYABLE_NO_DELIVERY_ERRORS)
            ambiguous = not definite and any(marker.lower() in error.lower()
                        for marker in NotificationService.AMBIGUOUS_DELIVERY_ERRORS)
            if outcome == 'not_sent':
                ambiguous = False
            elif outcome == 'uncertain':
                sent, ambiguous = False, True
            completed_at = _now(explicit_now)
            state = 'DELIVERED' if sent else 'UNCERTAIN' if ambiguous else 'PENDING'
            retry = max(15, int(getattr(self.config, 'PAPER_RESEARCH_DELIVERY_RETRY_SECONDS', 120)))
            # Store classification, not gateway output that might contain credentials.
            safe_error = None if sent else ('Delivery acknowledgement uncertain' if ambiguous else 'Delivery failed; retry pending')
            with self.connection() as conn:
                completion = conn.execute('UPDATE paper_research_outbox SET status=?,next_attempt_at=?,delivered_at=?,last_error=?, '
                             'lease_owner=NULL,lease_until=NULL WHERE run_id=? AND lease_owner=?',
                             (state, (completed_at+timedelta(seconds=retry)).isoformat(), completed_at.isoformat() if sent else None,
                              safe_error, row['run_id'], owner))
                if completion.rowcount != 1:
                    outcomes.append({'run_id': row['run_id'], 'status': 'UNCERTAIN', 'attempt_count': row['attempt_count']+1})
                    break
                if sent:
                    conn.execute("UPDATE paper_research_daily_jobs SET status='DELIVERED',updated_at=? WHERE run_id=?",
                                 (completed_at.isoformat(), row['run_id']))
            outcomes.append({'run_id': row['run_id'], 'status': state, 'attempt_count': row['attempt_count']+1})
            if not sent:
                break
        return outcomes

    def status(self):
        with self.connection() as conn:
            return [dict(row) for row in conn.execute('SELECT run_id,kind,session_date,research_at,status,attempt_count,'
                        'created_at,expires_at,next_attempt_at,delivered_at,last_error FROM paper_research_outbox ORDER BY created_at')]


def _verified_execution(conn, research, execution, now):
    """Corroborate receipt BUY/HOLD evidence against the funded book itself."""
    result = dict(execution)
    positions = [dict(row) for row in conn.execute('SELECT * FROM campaign_trades WHERE exit_time IS NULL')]
    meta = conn.execute('SELECT * FROM campaign_meta WHERE id=1').fetchone()
    policy = json.loads(meta['policy_json'])
    result.update(positions=positions, initial_capital=policy['capital'], cash=meta['cash'],
                  equity=meta['cash']+sum(row['quantity']*row['last_price'] for row in positions),
                  status='paused' if meta['paused'] else 'active', pause_reason=meta['pause_reason'])
    proofs = {}
    for row in conn.execute("SELECT t.*,s.payload_json FROM campaign_trades t JOIN campaign_signals s "
                            "ON s.event_key='BUY:' || t.id WHERE t.exit_time IS NULL"):
        signal = json.loads(row['payload_json'])
        if signal.get('research_run_id') == research['run_id'] and _when(row['entry_time']) <= now:
            proofs[row['id']] = {**{key: value for key, value in dict(row).items() if key != 'payload_json'},
                                 'trade_id': row['id'], 'confidence': signal.get('confidence'),
                                 'rotation_id': signal.get('rotation_id')}
    decisions = []
    for raw in execution.get('paper_decisions') or []:
        if not isinstance(raw, dict):
            continue
        row = dict(raw)
        if row.get('action') == 'BUY_RECORDED':
            trade = proofs.get(_number(row.get('trade_id')))
            if (trade is None or trade['symbol'] != row.get('symbol')
                    or _number(row.get('quantity')) != trade['quantity']
                    or _number(row.get('entry_price')) != trade['entry_price']):
                row.update(action='WAIT', reason='The claimed paper entry could not be verified in the funded ledger')
            else:
                row.update({key: trade[key] for key in ('trade_id','quantity','entry_price','stop_loss','target_price','confidence')})
        decisions.append(row)
    result['paper_decisions'] = decisions
    result['new_entries'] = [dict(proofs[int(_number(row.get('trade_id', row.get('id'))))])
        for row in execution.get('new_entries') or [] if isinstance(row, dict)
        and _number(row.get('trade_id', row.get('id'))) in proofs
        and proofs[int(_number(row.get('trade_id', row.get('id'))))]['symbol'] == row.get('symbol')]
    # Rotations require the persisted linked pair, not a caller-constructed link.
    rotations = []
    for row in execution.get('rotations') or []:
        if not isinstance(row, dict):
            continue
        saved = conn.execute('SELECT payload_json FROM campaign_rotations WHERE rotation_id=?', (row.get('rotation_id'),)).fetchone()
        if saved:
            saved = json.loads(saved[0])
            if saved.get('bought_trade_id') in proofs:
                rotations.append(saved)
    result['rotations'] = rotations
    result['new_exits'] = [row['sell'] for row in rotations]
    return result


def queue_research(research, execution, config=None, now=None):
    """Persist one exact batch's verified paper outcomes, never place a trade."""
    config, now = config or Config(), _now(now)
    if not getattr(config, 'PAPER_RESEARCH_UPDATES_ENABLED', True):
        return {'queued': False, 'reason': 'Funded research updates are disabled', 'run_id': None}
    run_id = research.get('run_id') if isinstance(research, dict) else None
    if (not isinstance(run_id, str) or not run_id or len(run_id) > 180
            or not isinstance(execution, dict) or execution.get('research_run_id') != run_id):
        return {'queued': False, 'reason': 'Research and funded execution batches do not match', 'run_id': run_id}
    try:
        generated = _when(research.get('generated_at'))
        if generated > now or generated.astimezone(ET).date() != now.astimezone(ET).date():
            return {'queued': False, 'reason': 'Research is future-dated or from another New York session', 'run_id': run_id}
        store = PaperUpdateOutbox(config)
        with store.connection() as conn:
            verified = _verified_execution(conn, research, execution, now)
        from portfolio_notifications import format_trading_decision_message
        from config import recommendation_confidence_floor
        minimum = _number((research.get('confidence_policy') or {}).get('minimum'))
        if minimum is None:
            minimum = recommendation_confidence_floor(config)
        visible = {row['symbol'] for row in verified['paper_decisions']
                   if row.get('action') in {'BUY_RECORDED','HOLD'} and row.get('symbol')}
        for key in ('recommendations','candidate_snapshot'):
            for pick in research.get(key) or []:
                if (isinstance(pick, dict) and pick.get('action') == 'BUY'
                        and pick.get('actionable') is not False and pick.get('confidence_valid') is not False
                        and _number(pick.get('confidence')) is not None and _number(pick.get('confidence')) >= minimum):
                    visible.add(pick.get('symbol'))
        presentation = {**research, **{key: [row for row in research.get(key) or []
                                if isinstance(row, dict) and row.get('symbol') in visible]
                                for key in ('recommendations','candidate_snapshot')}}
        receipt = {**verified, 'paper_decisions': [row for row in verified['paper_decisions'] if row.get('symbol') in visible]}
        body = format_trading_decision_message(receipt, research=presentation, execution=receipt, as_of=now.isoformat())
        diagnostics = execution.get('scan_diagnostics') or {}
        research_filter = diagnostics.get('research_filter') or {}
        screened = research.get('candidate_count')
        qualified = research_filter.get('eligible_buy_count', research_filter.get('selected_buy_count'))
        if not isinstance(qualified, (int, float)):
            qualified = sum(1 for pick in research.get('recommendations') or [] if isinstance(pick, dict) and pick.get('action') == 'BUY')
        fills = sum(row.get('action') == 'BUY_RECORDED' for row in verified['paper_decisions'])
        screened = research.get('universe_size', screened)
        activity = 'Activity: '+(str(screened) if isinstance(screened, int) else 'Unknown')+' stocks screened | '+str(qualified)+' score-qualified | '+str(fills)+' paper buys recorded.'
        body = body.replace('\n', '\n'+activity+'\n', 1)
        body += ('\nOnly score-qualified ideas and verified holdings/fills are shown.'
                 '\nResearch run: '+run_id+'\nDated paper receipt; retries do not execute another trade.')
        return store._enqueue(run_id, 'RESEARCH', generated, body, now)
    except (OSError, ValueError, TypeError, sqlite3.Error, KeyError):
        return {'queued': False, 'reason': 'Funded research receipt could not be verified or persisted', 'run_id': run_id}


def queue_health(reason, config=None, now=None):
    config = config or Config()
    now = _now(now)
    key = 'health:'+now.astimezone(ET).strftime('%Y-%m-%dT%H')
    if not getattr(config, 'PAPER_RESEARCH_UPDATES_ENABLED', True):
        return {'queued': False, 'reason': 'Funded research updates are disabled', 'run_id': key}
    try:
        store = PaperUpdateOutbox(config)
        with store.connection() as conn:
            meta = conn.execute('SELECT policy_json,cash FROM campaign_meta WHERE id=1').fetchone()
            capital = json.loads(meta['policy_json'])['capital']
        body = ('GENERAL TRADING | RESEARCH COVERAGE UPDATE\n'
                f"Paper capital ${capital:,.2f} | Cash ${meta['cash']:,.2f}\n"
                +str(reason).replace('\n', ' ')[:240]+'\n'
                'No new paper purchase is verified by this update. Existing protective monitoring continues.\n'
                'This is a source/service status, not a stock recommendation. No brokerage orders.')
        return store._enqueue(key, 'HEALTH', now, body, now)
    except (OSError, ValueError, TypeError, sqlite3.Error):
        return {'queued': False, 'reason': 'Funded update ledger unavailable', 'run_id': key}


def deliver_pending_updates(config=None, notifications=None, now=None, limit=1):
    try:
        return PaperUpdateOutbox(config).deliver_pending(notifications=notifications, now=now, limit=limit)
    except (OSError, ValueError, TypeError, sqlite3.Error):
        return []


def claim_daily_research(config=None, now=None, calendar=None):
    """Claim one catch-up job per exchange date without running its research."""
    config, now = config or Config(), _now(now)
    if (not getattr(config, 'SWING_CAMPAIGN_ENABLED', False) or not getattr(config, 'TOP_RECOMMENDATIONS_ENABLED', False)
            or not getattr(config, 'PAPER_RESEARCH_UPDATES_ENABLED', True)):
        return None
    day = now.astimezone(ET).date()
    if calendar is None:
        from market_calendar import MarketCalendar
        calendar = MarketCalendar()
    session = calendar.get_session(day)
    if not session.get('is_trading_day'):
        return None
    zone = os.environ.get('TRADING_SCHEDULE_TIMEZONE')
    zone = ZoneInfo(zone) if zone else now.to_pydatetime(warn=False).astimezone().tzinfo
    due = datetime.combine(day, time.fromisoformat(config.TOP_RECOMMENDATIONS_TIME), zone)
    # Do not recreate yesterday's ideas or run a morning picker after the close.
    close = session.get('close')
    if not close or not session.get('open'):
        return None  # A fallback trading-day flag cannot establish session hours.
    if now < due or now >= datetime.combine(day, pd.Timestamp(str(close)).time(), ET):
        return None
    owner = str(uuid4())
    store = PaperUpdateOutbox(config)
    try:
        with store.connection() as conn:
            store._expire(conn, now)
            completed = conn.execute("SELECT run_id FROM paper_research_outbox WHERE kind='RESEARCH' AND session_date=? "
                                    "AND status IN ('PENDING','SENDING','UNCERTAIN','DELIVERED') LIMIT 1", (day.isoformat(),)).fetchone()
            if completed:
                return None
            prior = conn.execute('SELECT * FROM paper_research_daily_jobs WHERE session_date=?', (day.isoformat(),)).fetchone()
            if prior and ((prior['lease_until'] and _when(prior['lease_until']) > now)
                          or _when(prior['next_attempt_at']) > now):
                return None
            conn.execute("INSERT OR REPLACE INTO paper_research_daily_jobs VALUES(?,'RUNNING',?,?,?,?,?)",
                         (day.isoformat(), owner, (now+timedelta(minutes=10)).isoformat(), now.isoformat(), None, now.isoformat()))
            return owner
    except (OSError, ValueError, TypeError, sqlite3.Error):
        return None


def finish_daily_research(owner, config=None, now=None):
    config, now = config or Config(), _now(now)
    retry = max(60, int(getattr(config, 'PAPER_RESEARCH_CATCHUP_RETRY_SECONDS', 300)))
    try:
        with PaperUpdateOutbox(config).connection() as conn:
            conn.execute("UPDATE paper_research_daily_jobs SET status=CASE WHEN run_id IS NULL THEN 'FAILED' ELSE status END,"
                         'lease_until=NULL,owner=NULL,next_attempt_at=?,updated_at=? WHERE owner=?',
                         ((now+timedelta(seconds=retry)).isoformat(), now.isoformat(), owner))
    except (OSError, ValueError, TypeError, sqlite3.Error):
        pass
