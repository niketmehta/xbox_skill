"""Durable WhatsApp receipts for recorded four-sleeve paper rotations."""

from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import hashlib
import math
from pathlib import Path
import re
import sqlite3
from uuid import uuid4

from config import Config
from notifications import NotificationService
from whatsapp_recipient import validate_single_recipient


OUTBOX_TABLE = 'four_paper_rotation_outbox'
_TICKER = re.compile(r'[A-Z][A-Z0-9.\-]{0,11}', flags=re.ASCII)
_LEASE = timedelta(minutes=15)


def _time(now):
    stamp = now if now is not None else datetime.now(timezone.utc)
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError('The rotation alert clock must include a time zone')
    return stamp.astimezone(timezone.utc)


def initialize_rotation_outbox(conn):
    """Create the durable queue without committing the caller's transaction."""
    conn.execute('''CREATE TABLE IF NOT EXISTS four_paper_rotation_outbox (
        execution_date TEXT PRIMARY KEY, body TEXT NOT NULL, created_at TEXT NOT NULL,
        status TEXT NOT NULL CHECK(status IN ('PENDING','SENDING','DELIVERED','UNCERTAIN')),
        attempt_count INTEGER NOT NULL DEFAULT 0, next_attempt_at TEXT NOT NULL,
        lease_owner TEXT, lease_until TEXT, delivered_at TEXT, acknowledgement_hash TEXT)''')


def _ticker(symbol):
    if not isinstance(symbol, str) or _TICKER.fullmatch(symbol) is None:
        raise ValueError('Invalid rotation alert ticker')
    return symbol


def _money(value, allow_zero=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or value < 0 or (value == 0 and not allow_zero)):
        raise ValueError('Invalid rotation alert amount')
    return value


def queue_rotation_alert(conn, execution_date, rotation_book, previous_positions=None,
                         initial_capital=12500, now=None):
    """Queue a single receipt in the same transaction as its recorded paper trades.

    The caller decides whether target weights changed. Routine marks and
    unchanged-target rebalances stay out of this queue.
    """
    day = date.fromisoformat(execution_date).isoformat()
    trades = rotation_book['open_trades']
    if not trades:
        return False

    holdings = {_ticker(symbol): _money(value) for symbol, value in rotation_book['positions'].items()}
    equity = _money(rotation_book['equity'])
    title = 'REBALANCED' if previous_positions else 'OPENED'
    lines = [f'PAPER CROSS-ASSET ROTATION {title}',
             f'{day} market open | ${_money(initial_capital):,.0f} paper sleeve']
    side_entries = {'SELL': [], 'BUY': []}
    costs = []
    for trade in trades:
        action = trade['action']
        if action not in side_entries:
            raise ValueError('Invalid rotation alert trade action')
        side_entries[action].append((_ticker(trade['symbol']), _money(trade['open_notional'])))
        costs.append(_money(trade['cost'], allow_zero=True))
    for action, entries in side_entries.items():
        lines.extend(f'{action} {symbol} ${notional:,.2f}' for symbol, notional in sorted(entries))
    positions = ', '.join(f'{symbol} {100 * value / equity:.1f}%' for symbol, value in sorted(holdings.items()))
    lines.extend([f'Paper holdings at close {positions or "cash"}',
                  f'Modeled trading costs ${math.fsum(costs):,.2f}'])
    stamp = _time(now).isoformat()
    initialize_rotation_outbox(conn)
    return conn.execute('''INSERT OR IGNORE INTO four_paper_rotation_outbox
        (execution_date,body,created_at,status,next_attempt_at) VALUES (?,?,?,'PENDING',?)''',
        (day, '\n'.join(lines), stamp, stamp)).rowcount == 1


def _connect(path):
    db = sqlite3.connect(Path(path).resolve().as_uri()+'?mode=rw', uri=True, timeout=5)
    db.row_factory = sqlite3.Row
    return closing(db)


def _post(row, notifications, target):
    try:
        sent = notifications.send_openclaw_whatsapp(row['body'], target=target,
                                                     delivery_key='four-paper-rotation:'+row['execution_date'])
        outcome = notifications.get_last_delivery_outcome()
        acknowledgement = notifications.get_last_delivery_id()
    except Exception:
        # A transport failure after handoff can leave delivery unknown.
        return 'UNCERTAIN', None
    if sent is True and outcome == 'delivered' and isinstance(acknowledgement, str) and acknowledgement.strip():
        return 'DELIVERED', hashlib.sha256(acknowledgement.encode('utf-8')).hexdigest()
    if sent is False and outcome == 'not_sent':
        return 'PENDING', None
    return 'UNCERTAIN', None


def deliver_rotation_alerts(path, config=None, notifications=None, now=None, limit=5):
    """Deliver only to the pinned owner and retain unresolved acknowledgements."""
    config = config if config is not None else Config()
    if not getattr(config, 'OPENCLAW_ENABLED', False):
        return []
    if (getattr(config, 'OPENCLAW_CHANNEL', None) != 'whatsapp'
            or getattr(config, 'OPENCLAW_USE_GATEWAY_RPC', False) is not True):
        raise ValueError('Rotation alerts require the acknowledged WhatsApp gateway')
    target = validate_single_recipient(getattr(config, 'OPENCLAW_WHATSAPP_TARGET', None),
                                       getattr(config, 'OPENCLAW_ALLOWED_TARGETS', None))
    if notifications is None:
        notifications = NotificationService()
        notifications.config.OPENCLAW_AUTO_RESTART = False
        notifications.config.OPENCLAW_SEND_ATTEMPTS = 1
        notifications.config.OPENCLAW_RETRY_AMBIGUOUS_SENDS = False

    outcomes = []
    with _connect(path) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (OUTBOX_TABLE,)).fetchone():
            return outcomes
        for _ in range(max(0, min(5, int(limit)))):
            claimed_at = _time(now)
            owner = uuid4().hex
            with db:
                db.execute('BEGIN IMMEDIATE')
                db.execute("UPDATE four_paper_rotation_outbox SET status='UNCERTAIN',lease_owner=NULL,lease_until=NULL "
                           "WHERE status='SENDING' AND lease_until<=?", (claimed_at.isoformat(),))
                row = db.execute("SELECT * FROM four_paper_rotation_outbox WHERE status='PENDING' AND next_attempt_at<=? "
                                 'ORDER BY execution_date LIMIT 1', (claimed_at.isoformat(),)).fetchone()
                if row is None:
                    break
                db.execute("UPDATE four_paper_rotation_outbox SET status='SENDING',attempt_count=attempt_count+1, "
                           'lease_owner=?,lease_until=? WHERE execution_date=?',
                           (owner, (claimed_at + _LEASE).isoformat(), row['execution_date']))

            status, acknowledgement = _post(row, notifications, target)
            finished_at = _time(now)
            retry_seconds = max(15, int(getattr(config, 'PAPER_RESEARCH_DELIVERY_RETRY_SECONDS', 120)))
            retry = (finished_at + timedelta(seconds=retry_seconds)).isoformat()
            with db:
                stored = db.execute('UPDATE four_paper_rotation_outbox SET status=?,next_attempt_at=?,delivered_at=?, '
                                    'acknowledgement_hash=?,lease_owner=NULL,lease_until=NULL WHERE execution_date=? AND lease_owner=?',
                                    (status, retry, finished_at.isoformat() if status == 'DELIVERED' else None,
                                     acknowledgement, row['execution_date'], owner))
            outcomes.append({'execution_date': row['execution_date'], 'attempt_count': row['attempt_count'] + 1,
                             'status': status if stored.rowcount == 1 else 'UNCERTAIN'})
    return outcomes
