"""Monitor user-confirmed actual fills. This module never submits an order.

These holdings are independent of both paper portfolios and their resets. A
proposal, delivered message, price touch or sell signal never creates/closes an
actual holding. Only record_buy/record_sell change quantities and cash.
"""

from contextlib import closing
from datetime import datetime, time as dt_time, timezone
import hashlib
import json
import math
from pathlib import Path
from queue import Empty, Queue
import re
import sqlite3
import threading
import time
from uuid import uuid4
from zoneinfo import ZoneInfo

import pandas as pd
import numpy as np

from config import Config


UTC = timezone.utc
ET = ZoneInfo('America/New_York')
_SYMBOL = re.compile(r'^[A-Z][A-Z0-9.\-]{0,9}$')
_BOOK_NAMES = {'trading': 'GENERAL TRADING', 'dividend': 'DIVIDEND INCOME'}


def _number(value, positive=False):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError('A finite numeric value is required')
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('A finite numeric value is required') from error
    if not math.isfinite(result) or (positive and result <= 0):
        raise ValueError('A positive finite value is required' if positive else 'A finite value is required')
    return result


def _stamp(value):
    try:
        stamp = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace('Z', '+00:00'))
        if stamp.tzinfo is None or stamp.utcoffset() is None:
            raise ValueError('Timezone missing')
        return stamp.astimezone(UTC)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('A valid timezone-aware timestamp is required') from error


def _book(value):
    if value not in _BOOK_NAMES:
        raise ValueError('Book must be trading or dividend')
    return value


def _token(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_.:\-]{1,160}', value):
        raise ValueError('An explicit fill/proposal identity is required')
    return value


def _symbol(value):
    symbol = str(value or '').strip().upper()
    if not _SYMBOL.fullmatch(symbol):
        raise ValueError('A valid stock symbol is required')
    return symbol


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))


class ConfirmedHoldingsMonitor:
    def __init__(self, config=None, provider=None, calendar=None, notifications=None,
                 clock=None, db_path=None):
        self.config = config if config is not None else Config()
        self.provider, self.calendar, self.notifications = provider, calendar, notifications
        self.clock = clock or (lambda: datetime.now(UTC))
        self.db_path = Path(db_path or getattr(self.config, 'CONFIRMED_HOLDINGS_DB_PATH', 'confirmed_holdings.db'))
        self.trailing_pct = _number(getattr(self.config, 'CONFIRMED_HOLDINGS_TRAILING_STOP_PCT', .08), True)
        self.drawdown_pct = _number(getattr(self.config, 'CONFIRMED_HOLDINGS_MAX_DRAWDOWN_PCT', .05), True)
        self.warning_pct = _number(getattr(self.config, 'CONFIRMED_HOLDINGS_WARNING_PCT', .03), True)
        if not 0 < self.warning_pct < self.drawdown_pct < 1 or not self.trailing_pct < 1:
            raise ValueError('Confirmed-holdings percentage thresholds are invalid')
        self._network_slots = threading.BoundedSemaphore(4)
        self._network_lock = threading.Lock()
        self._inflight_reads = {}
        with closing(sqlite3.connect(self.db_path, timeout=20)) as conn, conn:
            conn.executescript('''
                CREATE TABLE IF NOT EXISTS confirmed_books (
                    book TEXT PRIMARY KEY,initial_capital REAL NOT NULL,cash REAL NOT NULL,
                    realized_pnl REAL NOT NULL,peak_equity REAL NOT NULL,
                    cash_reconciliation_required INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS confirmed_positions (
                    id INTEGER PRIMARY KEY,book TEXT NOT NULL,symbol TEXT NOT NULL,
                    quantity REAL NOT NULL,entry_price REAL NOT NULL,entry_at TEXT NOT NULL,
                    cost_basis REAL NOT NULL,initial_stop REAL NOT NULL,stop_price REAL NOT NULL,
                    target_price REAL,peak_price REAL NOT NULL,last_price REAL NOT NULL,
                    observed_at TEXT NOT NULL,mark_source TEXT NOT NULL,policy_note TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,closed_at TEXT);
                CREATE UNIQUE INDEX IF NOT EXISTS confirmed_one_open_symbol
                    ON confirmed_positions(book,symbol) WHERE closed_at IS NULL;
                CREATE TABLE IF NOT EXISTS confirmed_fills (
                    event_id TEXT PRIMARY KEY,position_id INTEGER NOT NULL,book TEXT NOT NULL,
                    symbol TEXT NOT NULL,side TEXT NOT NULL,quantity REAL NOT NULL,price REAL NOT NULL,
                    fee REAL NOT NULL,filled_at TEXT NOT NULL,recorded_at TEXT NOT NULL,request_json TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS confirmed_alerts (
                    id INTEGER PRIMARY KEY,event_key TEXT NOT NULL UNIQUE,position_id INTEGER,
                    book TEXT NOT NULL,symbol TEXT,kind TEXT NOT NULL,reason TEXT NOT NULL,
                    body TEXT NOT NULL,created_at TEXT NOT NULL,delivered_at TEXT,cancelled_at TEXT);
                CREATE TABLE IF NOT EXISTS confirmed_monitor_state (
                    id INTEGER PRIMARY KEY CHECK(id=1),last_scan_at TEXT NOT NULL,diagnostics_json TEXT NOT NULL);
            ''')
            columns = {row[1] for row in conn.execute('PRAGMA table_info(confirmed_books)')}
            if 'cash_reconciliation_required' not in columns:
                conn.execute('ALTER TABLE confirmed_books ADD COLUMN cash_reconciliation_required INTEGER NOT NULL DEFAULT 0')
            for book in _BOOK_NAMES:
                conn.execute('INSERT OR IGNORE INTO confirmed_books(book,initial_capital,cash,realized_pnl,peak_equity) '
                             'VALUES(?,25000,25000,0,25000)', (book,))

    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=20)
        conn.row_factory = sqlite3.Row
        return conn

    def _now(self):
        return _stamp(self.clock())

    def record_buy(self, book, proposal_id, symbol, quantity, entry_price, entry_at,
                   stop_price=None, target_price=None, fee=0):
        """Record a fill the user explicitly confirms already happened."""
        book, identity, symbol = _book(book), _token(proposal_id), _symbol(symbol)
        quantity, price, fee = _number(quantity, True), _number(entry_price, True), _number(fee)
        entered, now = _stamp(entry_at), self._now()
        if entered > now or fee < 0:
            raise ValueError('Actual fill must not be future-dated and fees cannot be negative')
        supplied_stop = None if stop_price is None else _number(stop_price, True)
        supplied_target = None if target_price is None else _number(target_price, True)
        note = []
        stop = supplied_stop
        if stop is None or stop >= price:
            stop = price * (1 - self.trailing_pct)
            note.append('Initial monitoring stop uses the configured 8% fallback' if self.trailing_pct == .08 else
                        'Initial monitoring stop uses the configured percentage fallback')
            if supplied_stop is not None:
                note.append('Proposal stop was at/above the confirmed entry; review the entry thesis')
        target = supplied_target
        if target is not None and target <= price:
            target = None
            note.append('Proposal target is no longer above the confirmed entry; target review required')
        request = _json(dict(book=book, proposal_id=identity, symbol=symbol, quantity=quantity,
                             entry_price=price, entry_at=entered.isoformat(), stop_price=supplied_stop,
                             target_price=supplied_target, fee=fee))
        event = 'buy:' + book + ':' + identity
        with closing(self._connect()) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            existing = conn.execute('SELECT request_json FROM confirmed_fills WHERE event_id=?', (event,)).fetchone()
            if existing:
                if existing[0] != request:
                    raise ValueError('Confirmed fill identity conflicts with an already recorded purchase')
            else:
                if conn.execute('SELECT 1 FROM confirmed_positions WHERE book=? AND symbol=? AND closed_at IS NULL',
                                (book, symbol)).fetchone():
                    raise ValueError('This book already has an active holding for the symbol; reconcile additional fills explicitly')
                last = conn.execute('SELECT MAX(filled_at) FROM confirmed_fills WHERE book=? AND symbol=?',
                                    (book, symbol)).fetchone()[0]
                if last and entered < _stamp(last):
                    raise ValueError('Fill predates recorded transactions for this symbol; reconcile the history first')
                cash = conn.execute('SELECT cash FROM confirmed_books WHERE book=?', (book,)).fetchone()[0]
                cost = quantity * price + fee
                unreconciled = cost > cash + 1e-8
                if unreconciled:
                    note.append('Confirmed purchase exceeds the recorded $25,000 funding allocation; '
                                'cash/capital reconciliation required before book P/L is available')
                cursor = conn.execute('''INSERT INTO confirmed_positions
                    (book,symbol,quantity,entry_price,entry_at,cost_basis,initial_stop,stop_price,target_price,
                     peak_price,last_price,observed_at,mark_source,policy_note)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                    (book, symbol, quantity, price, entered.isoformat(), cost, stop, stop, target,
                     price, price, entered.isoformat(), 'user_confirmed_actual_fill', '; '.join(note)))
                conn.execute('INSERT INTO confirmed_fills VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                             (event, cursor.lastrowid, book, symbol, 'BUY', quantity, price, fee,
                              entered.isoformat(), now.isoformat(), request))
                conn.execute('UPDATE confirmed_books SET cash=cash-?,cash_reconciliation_required='
                             'MAX(cash_reconciliation_required,?) WHERE book=?', (cost, int(unreconciled), book))
        return self.status()

    def record_sell(self, book, symbol, quantity, exit_price, exit_at, fee=0, event_id=None):
        """Only a user-confirmed actual sale changes quantities/cash; alerts do not."""
        book, symbol = _book(book), _symbol(symbol)
        quantity, price, fee = _number(quantity, True), _number(exit_price, True), _number(fee)
        exited, now = _stamp(exit_at), self._now()
        if exited > now or fee < 0:
            raise ValueError('Sale time/fee is invalid')
        event = 'sell:' + _token(event_id or str(uuid4()))
        request = _json(dict(book=book, symbol=symbol, quantity=quantity, exit_price=price,
                             exit_at=exited.isoformat(), fee=fee))
        with closing(self._connect()) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            existing = conn.execute('SELECT request_json FROM confirmed_fills WHERE event_id=?', (event,)).fetchone()
            if existing:
                if existing[0] != request:
                    raise ValueError('Confirmed sale identity conflicts with an already recorded fill')
            else:
                row = conn.execute('SELECT * FROM confirmed_positions WHERE book=? AND symbol=? AND closed_at IS NULL',
                                   (book, symbol)).fetchone()
                if row is None or quantity > row['quantity'] + 1e-8:
                    raise ValueError('Sale exceeds the recorded actual holding')
                last = conn.execute('SELECT MAX(filled_at) FROM confirmed_fills WHERE position_id=?', (row['id'],)).fetchone()[0]
                if exited < _stamp(last):
                    raise ValueError('Sale predates the recorded fill history')
                remaining = max(0.0, row['quantity'] - quantity)
                allocated_cost = row['cost_basis'] * quantity / row['quantity']
                proceeds = quantity * price - fee
                conn.execute('UPDATE confirmed_books SET cash_reconciliation_required='
                             'MAX(cash_reconciliation_required,CASE WHEN cash+?<0 THEN 1 ELSE 0 END),'
                             'cash=cash+?,realized_pnl=realized_pnl+? WHERE book=?',
                             (proceeds, proceeds, proceeds - allocated_cost, book))
                conn.execute('UPDATE confirmed_positions SET quantity=?,cost_basis=?,closed_at=?,version=version+1 WHERE id=?',
                             (remaining, max(0.0, row['cost_basis'] - allocated_cost),
                              exited.isoformat() if remaining < 1e-8 else None, row['id']))
                conn.execute('INSERT INTO confirmed_fills VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                             (event, row['id'], book, symbol, 'SELL', quantity, price, fee,
                              exited.isoformat(), now.isoformat(), request))
                conn.execute('UPDATE confirmed_alerts SET cancelled_at=? WHERE position_id=? '
                             'AND delivered_at IS NULL AND cancelled_at IS NULL', (now.isoformat(), row['id']))
        return self.status()

    def status(self):
        now = self._now()
        with closing(self._connect()) as conn:
            positions = [dict(row) for row in conn.execute('SELECT * FROM confirmed_positions WHERE closed_at IS NULL ORDER BY book,symbol')]
            books = {row['book']: dict(row) for row in conn.execute('SELECT * FROM confirmed_books')}
            alerts = [dict(row) for row in conn.execute('SELECT * FROM confirmed_alerts ORDER BY id DESC LIMIT 50')]
            scan = conn.execute('SELECT diagnostics_json FROM confirmed_monitor_state WHERE id=1').fetchone()
        for position in positions:
            position.update(market_value=position['quantity'] * position['last_price'],
                            unrealized_pnl=position['quantity'] * position['last_price'] - position['cost_basis'],
                            mark_stale=not 0 <= (now - _stamp(position['observed_at'])).total_seconds() <= 300,
                            source='user_confirmed_actual_fill')
        for book, state in books.items():
            held = [row for row in positions if row['book'] == book]
            equity = state['cash'] + sum(row['market_value'] for row in held)
            state.update(positions=held, equity=equity, total_pnl=equity-state['initial_capital'],
                         unrealized_pnl=sum(row['unrealized_pnl'] for row in held),
                         drawdown_pct=max(0, 100*(state['peak_equity']-equity)/state['peak_equity']),
                         stale_symbols=[row['symbol'] for row in held if row['mark_stale']])
            state['cash_basis'] = 'Allocated starting capital minus user-confirmed fills; not broker-synchronized'
            state['cash_reconciliation_required'] = bool(state['cash_reconciliation_required'])
            if state['cash_reconciliation_required']:
                state.update(unreconciled_cash_balance=state['cash'], cash=None, equity=None,
                             total_pnl=None, drawdown_pct=None,
                             reconciliation_reason='Confirmed fills exceed recorded funding. '
                             'No borrowing or additional contribution is assumed; reconcile capital/cash.')
        return {'source': 'user_confirmed_actual_fills', 'broker_orders': False, 'books': books,
                'positions': positions, 'alerts': alerts, 'last_scan': json.loads(scan[0]) if scan else None,
                'monitoring': 'Regular-session completed minute prices only; alerts never execute or confirm a sale',
                'policy': {'trailing_stop_pct': self.trailing_pct, 'book_drawdown_alert_pct': self.drawdown_pct,
                           'book_warning_pct': self.warning_pct, 'capital_per_book': 25000}}

    def _queue(self, conn, book, position, kind, reason, now, evidence_id=None):
        identity = f"{position['id']}:{position['version']}" if position else 'book'
        detail = evidence_id or (hashlib.sha256(reason.encode()).hexdigest()[:12] if kind == 'DATA_REVIEW' else kind)
        key = ':'.join((book, identity, kind, now.astimezone(ET).date().isoformat(), str(detail)))
        symbol = position['symbol'] if position else None
        action = 'DATA REVIEW' if kind == 'DATA_REVIEW' else 'SELL REVIEW' if kind == 'SELL_REVIEW' else 'REVIEW' if kind == 'DRAWDOWN_WARNING' else 'SELL SIGNAL'
        lines = ['CONFIRMED ACTUAL HOLDINGS | ' + _BOOK_NAMES[book], action + (': ' + symbol if symbol else ''), reason]
        if position:
            lines += [f"Recorded holding: {position['quantity']:g} shares | Actual entry ${position['entry_price']:.2f}"]
            if kind not in {'DATA_REVIEW', 'SELL_REVIEW'}:
                lines += [f"Observed ${position['last_price']:.2f} at {position['observed_at']}",
                          f"Monitoring stop ${position['stop_price']:.2f}"]
        if evidence_id:
            lines.append('Evidence: ' + str(evidence_id))
        if kind == 'DATA_REVIEW':
            lines.append('No reliable current price; this is not a sell signal.')
        lines.append('Alert only; no brokerage order. Confirm any actual sale so quantities and P/L can be updated.')
        conn.execute('INSERT OR IGNORE INTO confirmed_alerts '
                     '(event_key,position_id,book,symbol,kind,reason,body,created_at) VALUES(?,?,?,?,?,?,?,?)',
                     (key, position['id'] if position else None, book, symbol, kind, reason, '\n'.join(lines), now.isoformat()))

    def queue_critical(self, book, symbol, reason, evidence_id):
        """Caller supplies verified adverse evidence; missing quotes alone never call this."""
        book, symbol = _book(book), _symbol(symbol)
        if not isinstance(reason, str) or not reason.strip() or not isinstance(evidence_id, str) or not evidence_id.strip():
            raise ValueError('A sourced reason and explicit evidence identity are required')
        now = self._now()
        with closing(self._connect()) as conn, conn:
            position = conn.execute('SELECT * FROM confirmed_positions WHERE book=? AND symbol=? AND closed_at IS NULL', (book, symbol)).fetchone()
            if position:
                self._queue(conn, book, dict(position), 'SELL_REVIEW', reason.strip()[:700], now, evidence_id[:300])
        return self.status()

    def _bounded(self, function, deadline, read_key=None):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError('Market-data time budget exhausted')
        # A timed-out thread can still be inside a provider call. Do not create
        # more copies of that request on later scans, or let hung requests grow
        # beyond four workers. Completed results are not silently reused.
        read_key = read_key or ('anonymous:' + str(uuid4()))
        token = object()
        with self._network_lock:
            if read_key in self._inflight_reads:
                raise ValueError('Previous market-data request is still running; prices unverified')
            if not self._network_slots.acquire(blocking=False):
                raise ValueError('Market-data workers are busy; prices unverified')
            self._inflight_reads[read_key] = token
        result = Queue(maxsize=1)
        def read():
            try:
                result.put((True, function()))
            except Exception:
                result.put((False, None))
            finally:
                with self._network_lock:
                    if self._inflight_reads.get(read_key) is token:
                        del self._inflight_reads[read_key]
                self._network_slots.release()
        threading.Thread(target=read, daemon=True).start()
        try:
            success, value = result.get(timeout=remaining)
        except Empty as error:
            raise ValueError('Market-data request timed out; prices unverified') from error
        if not success:
            raise ValueError('Market data is unavailable')
        return value

    def _bounds(self, now, deadline):
        if self.calendar is None:
            from market_calendar import MarketCalendar
            self.calendar = MarketCalendar()
        day = now.astimezone(ET).date()
        session = self._bounded(lambda: self.calendar.get_session(day), deadline, 'calendar:' + day.isoformat())
        if not session.get('is_trading_day'):
            return None
        if session.get('date', day.isoformat()) != day.isoformat() or 'fallback' in str(session.get('source', '')).lower():
            raise ValueError('Exchange session cannot be verified')
        bounds = []
        for key in ('open', 'close'):
            raw = session.get(key)
            if not raw:
                raise ValueError('Confirmed exchange session hours unavailable')
            try:
                clock = dt_time.fromisoformat(str(raw))
                stamp = datetime.combine(day, clock).replace(tzinfo=ET)
            except ValueError:
                stamp = _stamp(raw).astimezone(ET)
            if stamp.date() != day:
                raise ValueError('Exchange session date mismatch')
            bounds.append(stamp.astimezone(UTC))
        if bounds[0] >= bounds[1]:
            raise ValueError('Exchange session hours invalid')
        return bounds

    def _quote(self, symbol, bounds, deadline):
        if self.provider is None:
            from data_provider import MarketDataProvider
            self.provider = MarketDataProvider()
        raw = self._bounded(lambda: self.provider.get_intraday_data(symbol, period='5d', interval='1m'),
                            deadline, 'quote:' + symbol)
        if not isinstance(raw, pd.DataFrame) or raw.empty or 'Close' not in raw:
            raise ValueError('Completed minute data is unavailable')
        frame = raw.copy()
        try:
            frame.index = pd.to_datetime(frame.index, utc=True)
        except Exception as error:
            raise ValueError('Minute timestamps cannot be verified') from error
        frame = frame[~frame.index.duplicated(keep='last')].sort_index()
        now = self._now()
        if not bounds[0] <= now < bounds[1]:
            raise ValueError('Exchange session ended during the data request')
        completed = frame.index + pd.Timedelta(minutes=1)
        frame = frame.loc[(frame.index >= bounds[0]) & (completed <= bounds[1]) & (completed <= now)]
        if frame.empty:
            raise ValueError('No completed minute price in this exchange session')
        observed = (frame.index[-1]+pd.Timedelta(minutes=1)).to_pydatetime()
        if not 0 <= (now-observed).total_seconds() <= 300:
            raise ValueError('Latest completed minute price is more than five minutes old')
        return _number(frame.iloc[-1]['Close'], True), observed

    def _deliver(self):
        if not getattr(self.config, 'OPENCLAW_ENABLED', False):
            return
        with closing(self._connect()) as conn:
            pending = conn.execute('SELECT id,body FROM confirmed_alerts WHERE delivered_at IS NULL '
                                   "AND cancelled_at IS NULL ORDER BY CASE WHEN kind LIKE 'SELL%' THEN 0 ELSE 1 END,id LIMIT 5").fetchall()
        selected, messages, length = [], [], 0
        for identity, body in pending:
            next_length = length + len(body) + (2 if messages else 0)
            if next_length > 2400:
                break
            selected.append(identity)
            messages.append(body)
            length = next_length
        if not messages:
            return
        if self.notifications is None:
            from notifications import NotificationService
            self.notifications = NotificationService()
        if self.notifications.send_openclaw_whatsapp('\n\n'.join(messages)):
            with closing(self._connect()) as conn, conn:
                delivered = self._now().isoformat()
                conn.executemany('UPDATE confirmed_alerts SET delivered_at=? WHERE id=? '
                                 'AND delivered_at IS NULL AND cancelled_at IS NULL',
                                 [(delivered, identity) for identity in selected])

    def scan(self, deliver=True):
        started, now = time.monotonic(), self._now()
        deadline = started + 30
        state = self.status()
        positions = state['positions']
        cursor = int((state.get('last_scan') or {}).get('next_position_cursor', 0)) % max(1, len(positions))
        diagnostics = {'as_of': now.isoformat(), 'status': 'no_confirmed_holdings', 'data_errors': {},
                       'observed_symbols': [], 'mode': 'alert_only_no_orders',
                       'next_position_cursor': cursor, 'deferred_symbols': []}
        bounds, session_error = None, None
        if positions:
            try:
                bounds = self._bounds(now, deadline)
            except ValueError as error:
                session_error = str(error)
            if session_error:
                diagnostics.update(status='data_unavailable', session_error=session_error)
                with closing(self._connect()) as conn, conn:
                    for book in {row['book'] for row in positions}:
                        self._queue(conn, book, None, 'DATA_REVIEW', session_error, now)
            elif bounds is None or not bounds[0] <= now < bounds[1]:
                diagnostics['status'] = 'outside_regular_session'
            else:
                diagnostics['status'] = 'monitored'
                fresh_ids = set()
                ordered = positions[cursor:] + positions[:cursor]
                for offset, initial in enumerate(ordered):
                    if time.monotonic() >= deadline:
                        # Resume at the first deferred holding next time,
                        # instead of repeatedly spending the budget on the
                        # first symbol in the alphabetical/database order.
                        diagnostics['next_position_cursor'] = (cursor + offset) % len(positions)
                        reason = 'Market-data time budget exhausted; holding deferred to the next scan'
                        with closing(self._connect()) as conn, conn:
                            for deferred in ordered[offset:]:
                                key = deferred['book'] + ':' + deferred['symbol']
                                diagnostics['deferred_symbols'].append(key)
                                diagnostics['data_errors'][key] = reason
                                active = conn.execute('SELECT * FROM confirmed_positions WHERE id=? AND closed_at IS NULL',
                                                      (deferred['id'],)).fetchone()
                                if active:
                                    self._queue(conn, active['book'], dict(active), 'DATA_REVIEW', reason, self._now())
                        break
                    diagnostics['next_position_cursor'] = (cursor + offset + 1) % len(positions)
                    try:
                        price, observed = self._quote(initial['symbol'], bounds, deadline)
                    except ValueError as error:
                        diagnostics['data_errors'][initial['book']+':'+initial['symbol']] = str(error)
                        with closing(self._connect()) as conn, conn:
                            active = conn.execute('SELECT * FROM confirmed_positions WHERE id=? AND closed_at IS NULL', (initial['id'],)).fetchone()
                            if active:
                                self._queue(conn, initial['book'], dict(active), 'DATA_REVIEW', str(error), self._now())
                        continue
                    with closing(self._connect()) as conn, conn:
                        conn.execute('BEGIN IMMEDIATE')
                        row = conn.execute('SELECT * FROM confirmed_positions WHERE id=? AND closed_at IS NULL', (initial['id'],)).fetchone()
                        if row is None:
                            continue
                        position = dict(row)
                        if observed < _stamp(position['entry_at']):
                            reason = 'Latest completed minute price predates the confirmed actual entry'
                            diagnostics['data_errors'][position['book']+':'+position['symbol']] = reason
                            self._queue(conn, position['book'], position, 'DATA_REVIEW', reason, self._now())
                            continue
                        peak = max(position['peak_price'], price)
                        stop = max(position['initial_stop'], position['stop_price'], peak*(1-self.trailing_pct))
                        conn.execute('UPDATE confirmed_positions SET peak_price=?,stop_price=?,last_price=?,observed_at=?,mark_source=? WHERE id=?',
                                     (peak, stop, price, observed.isoformat(), 'completed_regular_session_minute_close', row['id']))
                        position.update(peak_price=peak, stop_price=stop, last_price=price, observed_at=observed.isoformat())
                        conn.execute("UPDATE confirmed_alerts SET cancelled_at=? WHERE position_id=? "
                                     "AND kind='DATA_REVIEW' AND delivered_at IS NULL AND cancelled_at IS NULL",
                                     (self._now().isoformat(), position['id']))
                        fresh_ids.add(position['id'])
                        diagnostics['observed_symbols'].append(position['book']+':'+position['symbol'])
                        if price <= stop:
                            self._queue(conn, position['book'], position, 'SELL_STOP',
                                        'Observed price reached the monitoring '+('trailing stop' if stop>position['initial_stop'] else 'stop'), self._now())
                        elif position['book']=='trading' and position['target_price'] is not None and price>=position['target_price']:
                            self._queue(conn, position['book'], position, 'SELL_TARGET', 'Observed price reached the recorded target', self._now())
                with closing(self._connect()) as conn, conn:
                    for book in _BOOK_NAMES:
                        held = [dict(row) for row in conn.execute('SELECT * FROM confirmed_positions WHERE book=? AND closed_at IS NULL', (book,))]
                        if not held or any(row['id'] not in fresh_ids for row in held):
                            continue
                        meta = conn.execute('SELECT * FROM confirmed_books WHERE book=?', (book,)).fetchone()
                        if meta['cash_reconciliation_required']:
                            self._queue(conn, book, None, 'DATA_REVIEW',
                                        'Cash/capital reconciliation required; book drawdown is unavailable', self._now())
                            continue
                        equity = meta['cash']+sum(row['quantity']*row['last_price'] for row in held)
                        peak = max(meta['peak_equity'], equity)
                        conn.execute('UPDATE confirmed_books SET peak_equity=? WHERE book=?', (peak, book))
                        drawdown = (peak-equity)/peak
                        if drawdown >= self.drawdown_pct:
                            for position in held:
                                self._queue(conn, book, position, 'SELL_DRAWDOWN',
                                            f'Confirmed-book equity is {drawdown*100:.2f}% below its peak; book risk limit reached', self._now())
                        elif drawdown >= self.warning_pct:
                            self._queue(conn, book, None, 'DRAWDOWN_WARNING',
                                        f'Confirmed-book equity is {drawdown*100:.2f}% below its peak; review risk', self._now())
        with closing(self._connect()) as conn, conn:
            conn.execute('INSERT OR REPLACE INTO confirmed_monitor_state VALUES(1,?,?)',
                         (self._now().isoformat(), _json(diagnostics)))
        if deliver:
            self._deliver()
        return self.status()
