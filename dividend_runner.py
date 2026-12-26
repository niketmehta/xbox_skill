"""Scheduled dividend paper allocation and quiet monitoring; no brokerage execution."""

from datetime import date, datetime, timedelta, timezone
import json
import logging
import math
import sqlite3
from uuid import uuid4

import pandas as pd
import pytz

from config import Config
from dividend_notifications import format_dividend_plan_message
from dividend_portfolio import CANDIDATES, DividendPortfolio


EASTERN = pytz.timezone('America/New_York')


class DividendPortfolioMonitor:
    """Invest the approved initial paper budgets once, then monitor and report.

    Verified reference updates can raise payout-cut alerts. This is not a live
    corporate-news or payout-coverage feed, and missing events never create cash.
    """

    def __init__(self, config=None, portfolio=None, provider=None, calendar=None,
                 notifications=None, clock=None):
        self.config = config or Config()
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.portfolio = portfolio or DividendPortfolio(
            getattr(self.config, 'DIVIDEND_PORTFOLIO_DB_PATH', 'dividend_paper.db'),
            config=self.config, clock=self.clock)
        self.provider, self.calendar, self.notifications = provider, calendar, notifications
        self.logger = logging.getLogger(__name__)
        with self._connection() as conn:
            conn.executescript('''
                CREATE TABLE IF NOT EXISTS dividend_monitor_lock
                    (id INTEGER PRIMARY KEY, owner TEXT, expires_at TEXT);
                CREATE TABLE IF NOT EXISTS dividend_monitor_outbox
                    (event_key TEXT PRIMARY KEY, body TEXT NOT NULL, created_at TEXT NOT NULL, delivered_at TEXT);
                CREATE TABLE IF NOT EXISTS dividend_monitor_rates
                    (symbol TEXT PRIMARY KEY, amount REAL NOT NULL, declared_at TEXT NOT NULL);
            ''')

    def _connection(self):
        # closing plus the connection context releases handles on Windows too.
        return _Connection(self.portfolio.db_path)

    def _now(self):
        value = pd.Timestamp(self.clock())
        if value.tzinfo is None:
            raise ValueError('Monitor clock must include a timezone')
        return value.tz_convert('UTC').to_pydatetime()

    def status(self, now=None):
        now = now or self._now()
        enabled = bool(getattr(self.config, 'DIVIDEND_PORTFOLIO_ENABLED', False))
        start = getattr(self.config, 'DIVIDEND_PORTFOLIO_START_DATE', '2026-12-21')
        result = self.portfolio.status(now)
        result.update(status='disabled' if not enabled else
                      'scheduled' if now.astimezone(EASTERN).date().isoformat() < start else 'active',
                      enabled=enabled, automatic_purchases=enabled and bool(getattr(
                          self.config, 'DIVIDEND_PORTFOLIO_AUTO_ALLOCATE', True)), start_date=start,
                      update_frequency={'weekly': 'First trading session each week, after 10:00 Eastern',
                                        'monthly': 'Final trading session of the month, after close',
                                        'quarterly': 'Quarter-end review reminder',
                                        'events': 'Paper fills, due sourced cash, and verified reference payout cuts'},
                      reference_basis='Dated verified reference snapshot; not a live news or coverage feed')
        return result

    def _calendar(self):
        if self.calendar is None:
            from market_calendar import MarketCalendar
            self.calendar = MarketCalendar()
        return self.calendar

    def _bounds(self, now):
        day = now.astimezone(EASTERN).date()
        session = self._calendar().get_session(day)
        if not session.get('is_trading_day') or not session.get('open') or not session.get('close'):
            return None
        bounds = [EASTERN.localize(datetime.combine(day, pd.Timestamp(str(session[key])).time()))
                  for key in ('open', 'close')]
        return bounds

    def _reference(self):
        from dividend_reference import load_reference
        return load_reference()

    def _queue(self, key, body, now):
        label = f"DIVIDEND INCOME | ${self.portfolio.policy['capital']:,.2f} PAPER"
        # Every event starts with its book, including batched fills and cash.
        # Planner text already contains the same label for standalone previews.
        body = label + '\n' + body.replace(label + '\n', '', 1)
        with self._connection() as conn:
            conn.execute('INSERT OR IGNORE INTO dividend_monitor_outbox VALUES(?,?,?,NULL)',
                         (key, body, now.isoformat()))

    def _import_reference(self, now, errors):
        reference = self._reference()
        age = (now.astimezone(EASTERN).date() - date.fromisoformat(reference['as_of'])).days
        if age < 0:
            raise ValueError('Dividend reference is dated in the future')
        qualified = set()
        self.reference_as_of = reference['as_of']
        self.missing_verified_events = []
        for symbol, item in reference.get('stocks', {}).items():
            if symbol not in CANDIDATES:
                continue
            try:
                amount = float(item['regular_amount'])
                declared = pd.Timestamp(item['declared_at'])
                if not math.isfinite(amount) or amount < 0 or declared.tzinfo is None:
                    raise ValueError('Invalid sourced regular payout')
                with self._connection() as conn:
                    previous = conn.execute('SELECT amount,declared_at FROM dividend_monitor_rates WHERE symbol=?',
                                            (symbol,)).fetchone()
                if previous and declared < pd.Timestamp(previous[1]):
                    raise ValueError('Reference rate regressed to an older declaration')
                self.portfolio.record_regular_rate(symbol, amount, item['payments_per_year'],
                                                   item['declared_at'], item['source_url'], now=now,
                                                   tax_character=item.get('tax_character', 'unclassified'))
                if previous and amount < previous[0]:
                    self._queue('cut:' + symbol + ':' + item['declared_at'],
                                f'DIVIDEND PAPER REVIEW: {symbol}\nVerified regular payment changed '
                                f'from ${previous[0]:.4f} to ${amount:.4f} per share. '
                                'Review the income thesis; no automatic sale.\n' + item['source_url'], now)
                with self._connection() as conn:
                    conn.execute('INSERT OR REPLACE INTO dividend_monitor_rates VALUES(?,?,?)',
                                 (symbol, amount, item['declared_at']))
                for event in item.get('events', []):
                    allowed = {'amount_per_share', 'ex_date', 'pay_date', 'declared_at', 'source_url',
                               'kind', 'currency', 'payments_per_year', 'tax_character'}
                    self.portfolio.record_dividend(symbol=symbol, now=now,
                                                   **{key: value for key, value in event.items() if key in allowed})
                if not any(event.get('pay_date', '') >= now.astimezone(EASTERN).date().isoformat()
                           for event in item.get('events', [])):
                    self.missing_verified_events.append(symbol)
                declared_age = (now - declared.to_pydatetime()).total_seconds() / 86400
                if age <= 90 and 0 <= declared_age <= 120 and amount > 0:
                    qualified.add(symbol)
            except (ValueError, KeyError, TypeError) as error:
                errors.append({'symbol': symbol, 'error': str(error)})
        return qualified, reference['as_of'], age

    def _quote(self, symbol, now, bounds):
        if self.provider is None:
            from data_provider import MarketDataProvider
            self.provider = MarketDataProvider()
        frame = self.provider.get_intraday_data(symbol, period='5d', interval='1m')
        if frame is None or frame.empty:
            raise ValueError('No minute data')
        frame = frame.copy()
        frame.index = pd.to_datetime(frame.index, utc=True)
        frame = frame[~frame.index.duplicated(keep='last')].sort_index()
        completed = frame.index + pd.Timedelta(minutes=1)
        frame = frame.loc[(frame.index >= bounds[0]) & (completed <= bounds[1]) & (completed <= now)]
        if frame.empty:
            raise ValueError('No completed regular-session minute')
        observed = (frame.index[-1] + pd.Timedelta(minutes=1)).to_pydatetime()
        price = float(frame.iloc[-1]['Close'])
        committed = self._now()
        if not math.isfinite(price) or price <= 0:
            raise ValueError('Invalid minute close')
        if not bounds[0] <= committed < bounds[1] or not 0 <= (committed - observed).total_seconds() <= 300:
            raise ValueError('Observation stale at commit or session ended')
        return {'price': price, 'observed_at': observed,
                'source': 'MarketDataProvider completed regular-session minute close'}, committed

    def _synchronize_events(self, now):
        # Stable ledger IDs recover an outbox event even if a process died just
        # after committing the paper fill/payment and before queuing its alert.
        with self._connection() as conn:
            trades = conn.execute('SELECT id,symbol,side,quantity,price,fee FROM dividend_trades').fetchall()
            payments = conn.execute('SELECT p.declaration_id,p.symbol,p.quantity,p.amount,d.pay_date,d.kind '
                                    'FROM dividend_payments p JOIN dividend_declarations d ON d.id=p.declaration_id '
                                    'WHERE p.amount>0').fetchall()
        for trade in trades:
            key, symbol, side, quantity, price, fee = trade
            budget = self.portfolio.policy['capital'] / 10
            self._queue('trade:' + str(key), f'DIVIDEND PAPER {side}: {symbol}\n{quantity} shares @ ${price:.2f}'
                        f' | modeled cost ${fee:.2f}\nApproved initial weight 10% (${budget:,.2f} budget). '
                        'Hold for income; quarterly review. No brokerage order.', now)
        for payment in payments:
            key, symbol, quantity, amount, pay_day, kind = payment
            self._queue('payment:' + str(key), f'DIVIDEND PAPER CASH: {symbol}\n${amount:.2f} '
                        f'{kind} distribution for {quantity} eligible shares; declared pay date {pay_day}. '
                        'Modeled cash; final tax character may be unclassified. No brokerage order.', now)

    def _summary_events(self, now, bounds):
        if bounds is None:
            return
        eastern = now.astimezone(EASTERN)
        day = eastern.date()
        week_start = day - timedelta(days=day.weekday())
        first = week_start
        while first < day and not self._calendar().get_session(first).get('is_trading_day'):
            first += timedelta(days=1)
        first_slot = EASTERN.localize(datetime.combine(first, datetime.min.time())) + timedelta(hours=10)
        status = self.status(now)
        body = format_dividend_plan_message(status, start_date=status['start_date'])
        body += '\nVerified reference as of: ' + str(getattr(self, 'reference_as_of', 'unavailable'))
        missing = getattr(self, 'missing_verified_events', list(CANDIDATES))
        body += '\nUpcoming ex/pay dates still unverified: ' + (', '.join(missing) if missing else 'none')
        body += '\nScan/data errors: ' + str(len(getattr(self, 'scan_errors', [])))
        body += '. Payout-cut checks use updated verified references, not a live news feed.'
        if now >= first_slot:
            self._queue('week:' + week_start.isoformat(), 'WEEKLY DIVIDEND PAPER UPDATE\n' + body, now)
        if now >= bounds[1] and self._calendar().is_last_trading_day_of_month(day):
            month = day.strftime('%Y-%m')
            with self._connection() as conn:
                paid = conn.execute('SELECT coalesce(sum(p.amount),0) FROM dividend_payments p '
                                    'JOIN dividend_declarations d ON d.id=p.declaration_id '
                                    'WHERE substr(d.pay_date,1,7)=?', (month,)).fetchone()[0]
                actual_credited = sum(amount for amount, stamp in conn.execute(
                    'SELECT amount,paid_at FROM dividend_payments')
                    if pd.Timestamp(stamp).tz_convert(EASTERN).strftime('%Y-%m') == month)
            self._queue('month:' + month, 'MONTHLY DIVIDEND PAPER INCOME\n'
                        f'Actual ledger cash credited in {month}: ${actual_credited:,.2f}\n'
                        f'Cash credited for {month} declared pay dates: ${paid:,.2f}\n'
                        'Since-inception portfolio snapshot follows:\n' + body, now)
            if day.month in {3, 6, 9, 12}:
                self._queue('quarter:' + day.strftime('%Y-%m'),
                            'QUARTERLY DIVIDEND PAPER REVIEW\nReview issuer results, payout coverage, debt, '
                            'credit quality, dividend changes and weights. Missing coverage data requires '
                            'research; this is a review reminder, not an automatic rebalance.\n' + body, now)

    def _deliver(self, now):
        if not getattr(self.config, 'OPENCLAW_ENABLED', False):
            return
        if self.notifications is None:
            from notifications import NotificationService
            self.notifications = NotificationService()
        with self._connection() as conn:
            pending = conn.execute('SELECT event_key,body FROM dividend_monitor_outbox '
                                   'WHERE delivered_at IS NULL ORDER BY created_at,event_key LIMIT 5').fetchall()
        selected, messages = [], []
        for key, body in pending:
            if messages and sum(map(len, messages)) + len(body) + 2 * len(messages) > 2400:
                break
            selected.append(key)
            messages.append(body)
        if messages and self.notifications.send_openclaw_whatsapp('\n\n'.join(messages)):
            with self._connection() as conn:
                for key in selected:
                    conn.execute('UPDATE dividend_monitor_outbox SET delivered_at=? WHERE event_key=?',
                                 (now.isoformat(), key))

    def scan(self, deliver=True):
        now = self._now()
        status = self.status(now)
        if not status['enabled'] or status['status'] == 'scheduled':
            return status
        owner = str(uuid4())
        with self._connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            old = conn.execute('SELECT expires_at FROM dividend_monitor_lock WHERE id=1').fetchone()
            if old and pd.Timestamp(old[0]) > now:
                return {**status, 'scan_skipped': 'another dividend monitor is running'}
            conn.execute('INSERT OR REPLACE INTO dividend_monitor_lock VALUES(1,?,?)',
                         (owner, (now + timedelta(minutes=30)).isoformat()))
        errors = []
        try:
            try:
                qualified, reference_date, reference_age = self._import_reference(now, errors)
            except Exception as error:
                errors.append({'reference': str(error)})
                qualified, reference_date, reference_age = set(), None, None
                self.reference_as_of = 'unavailable'
                self.missing_verified_events = list(CANDIDATES)
            self.portfolio.process_payments(now=self._now())
            bounds = self._bounds(self._now())
            if bounds and bounds[0] <= self._now() < bounds[1]:
                with self._connection() as conn:
                    already = {row[0] for row in conn.execute("SELECT DISTINCT symbol FROM dividend_trades WHERE side='BUY'")}
                held = {row['symbol'] for row in self.portfolio.status(self._now())['positions']}
                for symbol in CANDIDATES:
                    if symbol not in held and (not status['automatic_purchases']
                                                or symbol in already or symbol not in qualified):
                        continue
                    try:
                        quote, committed = self._quote(symbol, self._now(), bounds)
                        if symbol in held:
                            self.portfolio.mark_positions({symbol: quote}, now=committed)
                        elif committed >= bounds[0] + timedelta(minutes=30):
                            cash = self.portfolio.status(committed)['cash']
                            budget = min(self.portfolio.policy['capital'] / 10, cash)
                            quantity = math.floor(budget / (quote['price'] * 1.0005))
                            if quantity > 0:
                                self.portfolio.record_paper_buy(symbol, quantity, now=committed, **quote)
                    except Exception as error:
                        errors.append({'symbol': symbol, 'error': str(error)})
            completed = self._now()
            self.scan_errors = errors
            self._synchronize_events(completed)
            self._summary_events(completed, bounds)
            if deliver:
                self._deliver(completed)
            return {**self.status(self._now()), 'reference_as_of': reference_date,
                    'reference_age_days': reference_age, 'scan_errors': errors}
        finally:
            with self._connection() as conn:
                conn.execute('DELETE FROM dividend_monitor_lock WHERE owner=?', (owner,))


class _Connection:
    def __init__(self, path):
        self.connection = sqlite3.connect(path, timeout=30)

    def __enter__(self):
        self.connection.__enter__()
        return self.connection

    def __exit__(self, *args):
        try:
            return self.connection.__exit__(*args)
        finally:
            self.connection.close()
