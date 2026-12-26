"""Durable, explicitly approved paper BUY proposals; no execution or delivery.

Each store is bound to one ledger path and one portfolio. Notification delivery
only opens a proposal for review. A caller must separately validate current
prices, session hours, available capital and safety checks before claiming it.
The stable execution key lets that caller reconcile a committed paper fill
after a crash; EXECUTING proposals are never automatically retried.
"""

from contextlib import contextmanager
from datetime import date, datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sqlite3
from uuid import uuid4
from zoneinfo import ZoneInfo

from trade_presentation import trade_presentation


UTC = timezone.utc
EASTERN = ZoneInfo('America/New_York')
PACIFIC = ZoneInfo('America/Los_Angeles')
BOOKS = frozenset({'trading', 'dividend'})
STATUSES = frozenset({'PENDING_DELIVERY', 'OPEN', 'EXECUTING', 'FILLED',
                      'EXPIRED', 'REJECTED', 'FAILED'})
_SYMBOL = re.compile(r'[A-Z0-9][A-Z0-9.\-]{0,9}', re.ASCII)


def _stamp(value):
    try:
        stamp = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace('Z', '+00:00'))
        if stamp.tzinfo is None or stamp.utcoffset() is None:
            raise ValueError('Timestamp must include a timezone')
        return stamp.astimezone(UTC)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('A valid timezone-aware timestamp is required') from error


def _number(value, name, positive=True):
    if isinstance(value, bool):
        raise ValueError(name + ' must be a finite number')
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(name + ' must be a finite number') from error
    if not math.isfinite(number) or (positive and number <= 0):
        raise ValueError(name + ' must be a finite positive number')
    return number


def _book(value):
    if not isinstance(value, str) or value not in BOOKS:
        raise ValueError('Portfolio must be trading or dividend')
    return value


def _reason(value):
    if not isinstance(value, str) or len(value) > 2000:
        raise ValueError('Reason must be text of at most 2000 characters')
    return value


def _evidence(value):
    value = {} if value is None else value
    if not isinstance(value, dict):
        raise ValueError('Evidence must be a JSON object')
    try:
        raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('Evidence must contain finite JSON values') from error
    if len(raw) > 20000:
        raise ValueError('Evidence is too large')
    return raw


class PaperProposalStore:
    """One book's proposal state machine, stored beside its paper ledger.

    ``create`` deduplicates a symbol for one exchange session, including after
    rejection or expiry. Only ``claim_for_execution`` authorizes one caller to
    attempt a paper fill. It returns None for every non-executable state.
    """

    def __init__(self, db_path, config=None, clock=None):
        self.db_path = Path(db_path).resolve()
        self.config = config
        self.clock = clock or (lambda: datetime.now(UTC))
        self.ledger_path = os.path.normcase(str(self.db_path))
        inferred = []
        for book, key in (('trading', 'SWING_CAMPAIGN_DB_PATH'),
                          ('dividend', 'DIVIDEND_PORTFOLIO_DB_PATH')):
            path = getattr(config, key, None)
            if path and os.path.normcase(str(Path(path).resolve())) == self.ledger_path:
                inferred.append(book)
        if len(inferred) > 1:
            raise ValueError('Trading and dividend ledgers must use separate files')
        with self._connection() as conn:
            conn.executescript('''
                CREATE TABLE IF NOT EXISTS paper_proposal_store (
                    id INTEGER PRIMARY KEY CHECK(id=1), ledger_path TEXT NOT NULL,
                    generation TEXT NOT NULL, book TEXT
                );
                CREATE TABLE IF NOT EXISTS paper_buy_proposals (
                    id TEXT PRIMARY KEY, book TEXT NOT NULL, symbol TEXT NOT NULL,
                    session_date TEXT NOT NULL, status TEXT NOT NULL,
                    quantity INTEGER NOT NULL, max_price REAL NOT NULL,
                    max_notional REAL NOT NULL, budget REAL NOT NULL,
                    stop_loss REAL, target_price REAL, horizon TEXT NOT NULL,
                    reason TEXT NOT NULL, evidence_json TEXT NOT NULL,
                    created_at TEXT NOT NULL, valid_until TEXT NOT NULL,
                    delivered_at TEXT, claimed_at TEXT, updated_at TEXT NOT NULL,
                    execution_key TEXT NOT NULL UNIQUE, result_json TEXT,
                    failure_reason TEXT,
                    UNIQUE(book,symbol,session_date)
                );
                CREATE INDEX IF NOT EXISTS paper_proposal_status
                    ON paper_buy_proposals(book,status,created_at);
            ''')
            conn.execute('BEGIN IMMEDIATE')
            conn.execute('INSERT OR IGNORE INTO paper_proposal_store VALUES(1,?,?,?)',
                         (self.ledger_path, uuid4().hex, inferred[0] if inferred else None))
            meta = conn.execute('SELECT * FROM paper_proposal_store WHERE id=1').fetchone()
            if meta['ledger_path'] != self.ledger_path:
                raise ValueError('Proposal store belongs to a different ledger path; do not reuse old proposals')
            if inferred:
                self._assert_book(conn, inferred[0], bind=True)

    @contextmanager
    def _connection(self):
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _now(self, value):
        return _stamp(value if value is not None else self.clock())

    @staticmethod
    def _assert_book(conn, book, bind=False):
        book = _book(book)
        row = conn.execute('SELECT book FROM paper_proposal_store WHERE id=1').fetchone()
        if row['book'] is not None and row['book'] != book:
            raise ValueError('Proposal belongs to a different portfolio')
        if bind and row['book'] is None:
            conn.execute('UPDATE paper_proposal_store SET book=? WHERE id=1', (book,))
        return book

    def _decode(self, row):
        if row is None:
            return None
        proposal = dict(row)
        proposal['evidence'] = json.loads(proposal.pop('evidence_json'))
        result = proposal.pop('result_json')
        proposal['result'] = json.loads(result) if result is not None else None
        proposal['ledger_path'] = self.ledger_path
        return proposal

    @staticmethod
    def _expire(conn, now):
        conn.execute("UPDATE paper_buy_proposals SET status='EXPIRED',updated_at=?,"
                     "failure_reason='Proposal expired without an approved paper fill' "
                     "WHERE status IN ('PENDING_DELIVERY','OPEN') AND valid_until<=?",
                     (now.isoformat(), now.isoformat()))

    def create(self, book, symbol, quantity, max_price, valid_until, stop_loss=None,
               target_price=None, reason='', evidence=None, session_date=None,
               horizon='WEEK', budget=None, now=None):
        now, valid_until = self._now(now), _stamp(valid_until)
        book = _book(book)
        symbol = str(symbol or '').strip().upper()
        if not _SYMBOL.fullmatch(symbol):
            raise ValueError('A valid stock symbol is required')
        quantity = _number(quantity, 'Quantity')
        if not quantity.is_integer() or quantity > 2147483647:
            raise ValueError('Quantity must be a positive whole number of shares')
        quantity = int(quantity)
        max_price = _number(max_price, 'Maximum price')
        notional = _number(quantity * max_price, 'Maximum notional')
        budget = notional if budget is None else _number(budget, 'Budget')
        if budget < notional:
            raise ValueError('Budget cannot be below the proposed maximum notional')
        stop = None if stop_loss is None else _number(stop_loss, 'Stop price')
        target = None if target_price is None else _number(target_price, 'Target price')
        if book == 'trading' and (stop is None or target is None):
            raise ValueError('Trading proposals require stop and target prices')
        if stop is not None and stop >= max_price or target is not None and target <= max_price:
            raise ValueError('BUY stop and target must surround the maximum buy price')
        day = date.fromisoformat(str(session_date)) if session_date is not None else now.astimezone(EASTERN).date()
        if day < now.astimezone(EASTERN).date():
            raise ValueError('Proposal session cannot be backdated')
        if valid_until <= now or valid_until.astimezone(EASTERN).date() != day:
            raise ValueError('Proposal expiry must be future and inside its intended session date')
        reason, raw_evidence = _reason(reason), _evidence(evidence)
        horizon = str(horizon or 'WEEK').upper()
        if horizon not in {'WEEK', 'MONTH', 'INCOME'}:
            raise ValueError('Unknown holding/review horizon')
        with self._connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            self._assert_book(conn, book, bind=True)
            self._expire(conn, now)
            existing = conn.execute('SELECT * FROM paper_buy_proposals WHERE book=? AND symbol=? AND session_date=?',
                                    (book, symbol, day.isoformat())).fetchone()
            if existing is not None:
                return self._decode(existing)
            proposal_id = uuid4().hex
            generation = conn.execute('SELECT generation FROM paper_proposal_store WHERE id=1').fetchone()[0]
            conn.execute('''INSERT INTO paper_buy_proposals
                (id,book,symbol,session_date,status,quantity,max_price,max_notional,budget,
                 stop_loss,target_price,horizon,reason,evidence_json,created_at,valid_until,
                 updated_at,execution_key)
                VALUES(?,?,?,?,'PENDING_DELIVERY',?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                (proposal_id, book, symbol, day.isoformat(), quantity, max_price, notional, budget,
                 stop, target, horizon, reason, raw_evidence, now.isoformat(), valid_until.isoformat(),
                 now.isoformat(), 'proposal:' + generation + ':' + proposal_id))
            return self._decode(conn.execute('SELECT * FROM paper_buy_proposals WHERE id=?', (proposal_id,)).fetchone())

    def get(self, proposal_id, book=None, now=None):
        now = self._now(now)
        with self._connection() as conn:
            if book is not None:
                self._assert_book(conn, book)
            self._expire(conn, now)
            row = conn.execute('SELECT * FROM paper_buy_proposals WHERE id=?', (str(proposal_id),)).fetchone()
            if row is not None and book is not None and row['book'] != book:
                raise ValueError('Proposal belongs to a different portfolio')
            return self._decode(row)

    def list(self, book=None, statuses=None, now=None):
        now = self._now(now)
        if statuses is not None:
            statuses = [statuses] if isinstance(statuses, str) else list(statuses)
            if any(status not in STATUSES for status in statuses):
                raise ValueError('Unknown proposal status')
            if not statuses:
                return []
        with self._connection() as conn:
            if book is not None:
                self._assert_book(conn, book)
            self._expire(conn, now)
            conditions, values = [], []
            if book is not None:
                conditions.append('book=?')
                values.append(book)
            if statuses is not None:
                conditions.append('status IN (' + ','.join('?' for _ in statuses) + ')')
                values.extend(statuses)
            sql = 'SELECT * FROM paper_buy_proposals'
            if conditions:
                sql += ' WHERE ' + ' AND '.join(conditions)
            sql += ' ORDER BY created_at,id'
            return [self._decode(row) for row in conn.execute(sql, values)]

    def mark_delivered(self, proposal_id, now=None):
        now = self._now(now)
        with self._connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            self._expire(conn, now)
            conn.execute("UPDATE paper_buy_proposals SET status='OPEN',delivered_at=?,updated_at=? "
                         "WHERE id=? AND status='PENDING_DELIVERY' AND valid_until>? AND created_at<=?",
                         (now.isoformat(), now.isoformat(), str(proposal_id), now.isoformat(), now.isoformat()))
            return self._decode(conn.execute('SELECT * FROM paper_buy_proposals WHERE id=?', (str(proposal_id),)).fetchone())

    def pending_delivery(self, book=None, now=None):
        """Only unexpired, unsent proposals may enter a delivery batch."""
        return self.list(book=book, statuses=['PENDING_DELIVERY'], now=now)

    def claim_for_execution(self, proposal_id, book, now=None):
        now = self._now(now)
        with self._connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            self._assert_book(conn, book)
            self._expire(conn, now)
            changed = conn.execute("UPDATE paper_buy_proposals SET status='EXECUTING',claimed_at=?,updated_at=? "
                                   "WHERE id=? AND book=? AND status='OPEN' AND delivered_at IS NOT NULL AND valid_until>? "
                                   "AND created_at<=? AND delivered_at<=? AND session_date=?",
                                   (now.isoformat(), now.isoformat(), str(proposal_id), book, now.isoformat(),
                                    now.isoformat(), now.isoformat(), now.astimezone(EASTERN).date().isoformat())).rowcount
            if changed != 1:
                return None
            return self._decode(conn.execute('SELECT * FROM paper_buy_proposals WHERE id=?', (str(proposal_id),)).fetchone())

    def complete(self, proposal_id, result, now=None, book=None):
        now = self._now(now)
        raw_result = _evidence(result)
        with self._connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            if book is not None:
                self._assert_book(conn, book)
            row = conn.execute('SELECT * FROM paper_buy_proposals WHERE id=?', (str(proposal_id),)).fetchone()
            if row is None:
                return None
            if row['status'] == 'FILLED':
                return self._decode(row)
            if row['status'] != 'EXECUTING':
                raise ValueError('Only a claimed proposal can be completed')
            conn.execute("UPDATE paper_buy_proposals SET status='FILLED',result_json=?,updated_at=?,failure_reason=NULL WHERE id=?",
                         (raw_result, now.isoformat(), str(proposal_id)))
            return self._decode(conn.execute('SELECT * FROM paper_buy_proposals WHERE id=?', (str(proposal_id),)).fetchone())

    def fail(self, proposal_id, reason, now=None, book=None):
        return self._finish_without_fill(proposal_id, 'FAILED', reason, now, book)

    def reject(self, proposal_id, book=None, reason='User declined the proposal', now=None):
        return self._finish_without_fill(proposal_id, 'REJECTED', reason, now, book)

    def _finish_without_fill(self, proposal_id, status, reason, now, book):
        now, reason = self._now(now), _reason(reason)
        with self._connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            if book is not None:
                self._assert_book(conn, book)
            self._expire(conn, now)
            allowed = ('EXECUTING',) if status == 'FAILED' else ('PENDING_DELIVERY', 'OPEN')
            conn.execute('UPDATE paper_buy_proposals SET status=?,failure_reason=?,updated_at=? WHERE id=? '
                         'AND status IN (' + ','.join('?' for _ in allowed) + ')',
                         (status, reason, now.isoformat(), str(proposal_id), *allowed))
            return self._decode(conn.execute('SELECT * FROM paper_buy_proposals WHERE id=?', (str(proposal_id),)).fetchone())


def format_buy_proposal(proposal):
    """Pure, bounded owner-facing instructions; this never records a fill."""
    def text(value, limit):
        return ' '.join(str(value or '').split())[:limit]

    book = _book(proposal.get('book'))
    title = 'GENERAL TRADING' if book == 'trading' else 'DIVIDEND INCOME'
    quantity = _number(proposal.get('quantity'), 'Quantity')
    price = _number(proposal.get('max_price'), 'Maximum price')
    if not quantity.is_integer():
        raise ValueError('Proposal quantity must use whole shares')
    expiry = _stamp(proposal.get('valid_until'))
    lines = [title + ' | PAPER BUY PROPOSAL']
    evidence = proposal.get('evidence') or {}
    if isinstance(evidence, dict):
        capital = evidence.get('initial_capital', evidence.get('capital'))
        if capital is not None:
            try:
                capital = _number(capital, 'Initial capital')
            except ValueError:
                pass
            else:
                lines.append(f'Paper book initial capital: ${capital:,.2f}')
    lines += [
             f"{text(proposal.get('symbol'), 12)}: up to {int(quantity)} shares, only at or below ${price:,.2f}",
             f"Maximum shares x price: ${quantity * price:,.2f}; modeled costs are additional.",
             'Valid until ' + expiry.astimezone(PACIFIC).strftime('%b %d, %Y %I:%M %p %Z')
             + ' / ' + expiry.astimezone(EASTERN).strftime('%I:%M %p %Z') + '.',
             'Reason: ' + text(proposal.get('reason') or 'See the recorded research and safety checks.', 350)]
    if book == 'trading':
        presentation = trade_presentation(price, proposal.get('stop_loss'), proposal.get('target_price'),
                                          horizon=proposal.get('horizon', 'WEEK'))
        if presentation['risk_reward_score'] is not None:
            lines += [f"Stop ${float(proposal['stop_loss']):,.2f} | Target ${float(proposal['target_price']):,.2f}",
                      presentation['risk_reward_label'],
                      'Target window from entry: ' + presentation['target_timeframe']['label'] + '.']
    else:
        lines.append('If approved and filled on paper: HOLD for income; review payout coverage, debt and dividend changes.')
    lines += ['Proposal ' + text(proposal.get('id'), 40),
              'Review and approve in the dashboard before expiry. Delivery is not approval or a purchase.',
              'Approval is paper-only and rechecks price, available cash and current safety rules.',
              'No brokerage order. Real purchases must be recorded separately.']
    return '\n'.join(lines)[:2400]
