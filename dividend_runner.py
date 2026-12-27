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
from dividend_safety import DividendSafetyStore
from trade_proposals import PaperProposalStore, format_buy_proposal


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
        self.safety = DividendSafetyStore(self.portfolio.db_path, config=self.config)
        self.event_risk = None
        with self._connection() as conn:
            conn.executescript('''
                CREATE TABLE IF NOT EXISTS dividend_monitor_lock
                    (id INTEGER PRIMARY KEY, owner TEXT, expires_at TEXT);
                CREATE TABLE IF NOT EXISTS dividend_monitor_outbox
                    (event_key TEXT PRIMARY KEY, body TEXT NOT NULL, created_at TEXT NOT NULL, delivered_at TEXT);
                CREATE TABLE IF NOT EXISTS dividend_monitor_rates
                    (symbol TEXT PRIMARY KEY, amount REAL NOT NULL, declared_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS dividend_price_risk
                    (symbol TEXT PRIMARY KEY, peak_price REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS dividend_equity_risk
                    (id INTEGER PRIMARY KEY CHECK(id=1), peak_equity REAL NOT NULL);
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
        proposal_mode = bool(getattr(self.config, 'PAPER_PROPOSALS_ENABLED', False))
        result.update(status='disabled' if not enabled else
                      'scheduled' if now.astimezone(EASTERN).date().isoformat() < start else 'active',
                      enabled=enabled, automatic_purchases=enabled and not proposal_mode and bool(getattr(
                          self.config, 'DIVIDEND_PORTFOLIO_AUTO_ALLOCATE', True)), start_date=start,
                      proposals_enabled=enabled and proposal_mode,
                      entry_research_enabled=enabled and bool(getattr(self.config, 'DIVIDEND_PORTFOLIO_AUTO_ALLOCATE', True)),
                      update_frequency={'weekly': 'First trading session each week, after 10:00 Eastern',
                                        'monthly': 'Final trading session of the month, after close',
                                        'quarterly': 'Quarter-end review reminder',
                                        'events': 'Paper fills, due sourced cash, and verified reference payout cuts'},
                      reference_basis='Dated verified reference snapshot; not a live news or coverage feed')
        if getattr(self.config, 'DIVIDEND_SAFETY_REQUIRED', False):
            result['safety_checks'] = {symbol: self.safety.evaluate(symbol, now=now) for symbol in CANDIDATES}
            result['cash_waiting_reasons'] = {symbol: check['reasons'] for symbol, check in result['safety_checks'].items()
                                              if not check['eligible']}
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
                    today = now.date()
                    self.safety.record_review(symbol, {
                        'published_at': item['declared_at'], 'reviewed_at': now.isoformat(),
                        'source_url': item['source_url'],
                        'dividend_history': {'cut_or_suspension': True,
                                             'lookback_start': (today-timedelta(days=365)).isoformat(),
                                             'lookback_end': today.isoformat(), 'reviewed_at': now.isoformat(),
                                             'source_url': item['source_url']},
                    }, now=now)
                    self._queue('cut:' + symbol + ':' + item['declared_at'],
                                f'SELL REVIEW: {symbol} | DIVIDEND PAPER HOLDING IF OWNED\nVerified regular payment changed '
                                f'from ${previous[0]:.4f} to ${amount:.4f} per share. '
                                'Review the income thesis promptly; new buys blocked, no automatic sale.\n' + item['source_url'], now)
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
                recent_rate = age <= int(getattr(self.config, 'DIVIDEND_REFERENCE_MAX_AGE_DAYS', 90)) and 0 <= declared_age <= 120 and amount > 0
                future_event = item.get('ex_date_verified') is True and any(event.get('ex_date', '') > now.astimezone(EASTERN).date().isoformat()
                                   and event.get('pay_date', '') >= event.get('ex_date', '')
                                   for event in item.get('events', []))
                checked = (not getattr(self.config, 'DIVIDEND_SAFETY_REQUIRED', False)
                           or self.safety.evaluate(symbol, now=now)['eligible'])
                dates_checked = not getattr(self.config, 'DIVIDEND_REQUIRE_VERIFIED_EVENT', False) or future_event
                if recent_rate and checked and dates_checked:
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
            trades = conn.execute('SELECT id,symbol,side,quantity,price,fee,traded_at FROM dividend_trades').fetchall()
            payments = conn.execute('SELECT p.declaration_id,p.symbol,p.quantity,p.amount,d.pay_date,d.kind '
                                    'FROM dividend_payments p JOIN dividend_declarations d ON d.id=p.declaration_id '
                                    'WHERE p.amount>0').fetchall()
        for trade in trades:
            key, symbol, side, quantity, price, fee, traded_at = trade
            budget = self.portfolio.policy['capital'] / 10
            action_label = 'PAPER BUY RECORDED - HOLD' if side == 'BUY' else 'PAPER SELL RECORDED'
            next_action = (f'Approved initial weight 10% (${budget:,.2f} budget). Hold for income; risk checks continue.'
                           if side == 'BUY' else 'This quantity was sold in the paper ledger. Review any remaining holding separately.')
            self._queue('trade:' + str(key), f'{action_label}\nDIVIDEND PAPER {side}: {symbol}\n{quantity} shares @ ${price:.2f}'
                        f' | modeled cost ${fee:.2f}\nRecorded {traded_at}\n' + next_action + ' No brokerage order.', now)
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
        checks = status.get('safety_checks') or {}
        missing_safety = [symbol for symbol, check in checks.items() if not check['eligible']]
        if missing_safety:
            body += '\nWAIT: New dividend buys need passing financial reviews: ' + ', '.join(missing_safety)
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

    def _risk_events(self, now):
        state = self.portfolio.status(now)
        positions = state['positions']
        stop_pct = float(getattr(self.config, 'DIVIDEND_STOP_LOSS_PCT', .08))
        trail_pct = float(getattr(self.config, 'DIVIDEND_TRAILING_STOP_PCT', .08))
        book_limit = float(getattr(self.config, 'DIVIDEND_PORTFOLIO_DRAWDOWN_PCT', .05))
        for position in positions:
            symbol = position['symbol']
            check = self.safety.evaluate(symbol, now=now)
            if check['status'] == 'BLOCKED':
                self._queue('financial-exit-review:' + symbol + ':' + str(check.get('review_id')),
                            f"SELL REVIEW: {symbol} | DIVIDEND PAPER HOLDING\n"
                            + '; '.join(check['reasons'][:2])
                            + '\nIncome thesis needs an exit review. No sale or brokerage order was placed.', now)
            if position['mark_stale']:
                continue
            price, entry = position['last_price'], position['average_cost']
            with self._connection() as conn:
                old = conn.execute('SELECT peak_price FROM dividend_price_risk WHERE symbol=?', (symbol,)).fetchone()
                peak = max(price, entry, old[0] if old else entry)
                conn.execute('INSERT OR REPLACE INTO dividend_price_risk VALUES(?,?)', (symbol, peak))
                last_buy = conn.execute("SELECT max(id) FROM dividend_trades WHERE symbol=? AND side='BUY'", (symbol,)).fetchone()[0]
            threshold = max(entry*(1-stop_pct), peak*(1-trail_pct))
            if price <= threshold:
                self._queue(f'price-sell:{symbol}:{last_buy}',
                            f"SELL SIGNAL: {symbol} | DIVIDEND PAPER HOLDING\n"
                            f"{position['quantity']} shares | observed ${price:.2f} | risk level ${threshold:.2f}\n"
                            'The entry-loss or trailing-price limit was breached. Review an exit promptly. '
                            'No paper sale or brokerage order was placed. Actual holdings are tracked separately.', now)
        if positions and not state['stale_symbols']:
            with self._connection() as conn:
                row = conn.execute('SELECT peak_equity FROM dividend_equity_risk WHERE id=1').fetchone()
                peak = max(state['initial_capital'], state['equity'], row[0] if row else state['initial_capital'])
                conn.execute('INSERT OR REPLACE INTO dividend_equity_risk VALUES(1,?)', (peak,))
            if state['equity'] <= max(peak*(1-book_limit), state['initial_capital']*(1-book_limit)):
                for position in positions:
                    self._queue('portfolio-sell:' + position['symbol'] + ':' + now.astimezone(EASTERN).date().isoformat(),
                                'SELL REVIEW: ' + position['symbol'] + ' | DIVIDEND PAPER HOLDING\n'
                                f'The dividend paper portfolio reached its {book_limit*100:g}% loss/drawdown alert. '
                                'Review reducing exposure promptly. No automatic sale or brokerage order.', now)

    def _deliver(self, now):
        if not getattr(self.config, 'OPENCLAW_ENABLED', False):
            return
        if self.notifications is None:
            from notifications import NotificationService
            self.notifications = NotificationService()
        with self._connection() as conn:
            pending = conn.execute('SELECT event_key,body FROM dividend_monitor_outbox '
                                   "WHERE delivered_at IS NULL ORDER BY CASE WHEN event_key LIKE 'price-sell:%' "
                                   "OR event_key LIKE 'financial-exit-review:%' OR event_key LIKE 'portfolio-sell:%' "
                                   'THEN 0 ELSE 1 END,created_at,event_key LIMIT 5').fetchall()
        selected, messages = [], []
        for key, body in pending:
            if messages and sum(map(len, messages)) + len(body) + 2 * len(messages) > 2400:
                break
            selected.append(key)
            messages.append(body)
        if messages and not self.notifications.send_openclaw_whatsapp('\n\n'.join(messages)):
            return
        if messages:
            with self._connection() as conn:
                for key in selected:
                    conn.execute('UPDATE dividend_monitor_outbox SET delivered_at=? WHERE event_key=?',
                                 (self._now().isoformat(), key))
        if getattr(self.config, 'PAPER_PROPOSALS_ENABLED', False):
            with self._connection() as conn:
                remaining_risk = conn.execute("SELECT 1 FROM dividend_monitor_outbox WHERE delivered_at IS NULL AND "
                                             "(event_key LIKE 'price-sell:%' OR event_key LIKE 'financial-exit-review:%' "
                                             "OR event_key LIKE 'portfolio-sell:%') LIMIT 1").fetchone()
            if remaining_risk:
                return
            store = PaperProposalStore(self.portfolio.db_path, config=self.config, clock=self.clock)
            for proposal in store.pending_delivery(book='dividend', now=self._now())[:3]:
                if not self.notifications.send_openclaw_whatsapp(format_buy_proposal(proposal)):
                    break
                store.mark_delivered(proposal['id'], now=self._now())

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
        errors, event_checks = [], {}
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
                proposal_mode = bool(getattr(self.config, 'PAPER_PROPOSALS_ENABLED', False))
                proposal_store = PaperProposalStore(self.portfolio.db_path, config=self.config, clock=self.clock) if proposal_mode else None
                active = proposal_store.list(book='dividend', statuses=['OPEN', 'PENDING_DELIVERY', 'EXECUTING'], now=self._now()) if proposal_store else []
                reserved_cash = sum(row['budget'] for row in active)
                used_today = {row['symbol'] for row in proposal_store.list(book='dividend', now=self._now())
                              if row['session_date'] == self._now().astimezone(EASTERN).date().isoformat()} if proposal_store else set()
                actual_cash, actual_held, actual_positions = None, set(), []
                actual_path = getattr(self.config, 'CONFIRMED_HOLDINGS_DB_PATH', None)
                if proposal_mode and actual_path:
                    from pathlib import Path
                    if Path(actual_path).is_file():
                        from confirmed_holdings import ConfirmedHoldingsMonitor
                        actual = ConfirmedHoldingsMonitor(config=self.config, clock=self.clock).status()['books']['dividend']
                        actual_cash = actual['cash'] if actual['cash'] is not None else 0
                        actual_positions = actual['positions']
                        actual_held = {row['symbol'] for row in actual['positions']}
                for symbol in CANDIDATES:
                    if symbol not in held and (symbol in used_today or symbol in actual_held):
                        continue
                    if symbol not in held and (not status['entry_research_enabled']
                                                or symbol in already or symbol not in qualified):
                        continue
                    try:
                        quote, committed = self._quote(symbol, self._now(), bounds)
                        if symbol in held:
                            self.portfolio.mark_positions({symbol: quote}, now=committed)
                        elif committed >= bounds[0] + timedelta(minutes=30):
                            if getattr(self.config, 'EVENT_RISK_ENABLED', False):
                                try:
                                    if self.event_risk is None:
                                        from event_risk import EventRiskService
                                        self.event_risk = EventRiskService(config=self.config)
                                    check = self.event_risk.entry_check(symbol, 'dividend', committed)
                                except Exception as error:
                                    required = bool(getattr(self.config, 'EVENT_RISK_REQUIRE_EARNINGS', False))
                                    check = {'eligible': not required,
                                             'reasons': ['Required event calendar unavailable'] if required else [],
                                             'coverage': {'status': 'unavailable', 'warnings': [type(error).__name__]}}
                                event_checks[symbol] = check
                                if not check['eligible']:
                                    errors.append({'symbol': symbol, 'event_gate': '; '.join(check['reasons'])})
                                    continue
                            cash = self.portfolio.status(committed)['cash']
                            available = min(cash, actual_cash) if actual_cash is not None else cash
                            budget = min(self.portfolio.policy['capital'] / 10, max(0, available-reserved_cash))
                            maximum = quote['price'] * (1 + float(getattr(self.config, 'PAPER_PROPOSAL_PRICE_BUFFER_PCT', .0025))) if proposal_mode else quote['price']
                            quantity = math.floor(budget / (maximum * 1.0005))
                            if quantity > 0:
                                exposure = self.safety.allocation_check(symbol, self.portfolio.status(committed)['positions'],
                                                                        quantity*maximum*1.0005, self.portfolio.policy['capital'])
                                if not exposure['eligible']:
                                    raise ValueError('; '.join(exposure['reasons']))
                                if actual_positions:
                                    real_exposure = self.safety.allocation_check(symbol, actual_positions,
                                                                                quantity*maximum*1.0005, self.portfolio.policy['capital'])
                                    real_sector = sum(max(row['cost_basis'], row['market_value']) for row in actual_positions
                                                      if CANDIDATES.get(row['symbol']) == CANDIDATES[symbol])
                                    if not real_exposure['eligible'] or real_sector+quantity*maximum*1.0005 > self.portfolio.policy['capital']*.25+1e-8:
                                        raise ValueError('Confirmed actual holdings leave insufficient sector or REIT/BDC capacity')
                                if proposal_mode:
                                    expiry = min(bounds[1], committed+timedelta(seconds=max(60, min(3600, int(getattr(self.config, 'PAPER_PROPOSAL_VALID_SECONDS', 900))))))
                                    check = self.safety.evaluate(symbol, now=committed)
                                    created = proposal_store.create(
                                        book='dividend', symbol=symbol, quantity=quantity, max_price=maximum,
                                        valid_until=expiry, budget=budget, horizon='INCOME', now=committed,
                                        reason='Reviewed regular payout, financial coverage, debt and dividend history; hold for income with ongoing risk review.',
                                        evidence={'initial_capital': self.portfolio.policy['capital'], 'safety_review_id': check.get('review_id'),
                                                  'quote': {**quote, 'observed_at': str(quote['observed_at'])}, 'reference_as_of': reference_date})
                                    if created['status'] in {'OPEN', 'PENDING_DELIVERY', 'EXECUTING'}:
                                        reserved_cash += created['budget']
                                        used_today.add(symbol)
                                else:
                                    self.portfolio.record_paper_buy(symbol, quantity, now=committed, **quote)
                    except Exception as error:
                        errors.append({'symbol': symbol, 'error': str(error)})
            completed = self._now()
            self.scan_errors = errors
            self._risk_events(completed)
            self._synchronize_events(completed)
            self._summary_events(completed, bounds)
            if deliver:
                self._deliver(completed)
            return {**self.status(self._now()), 'reference_as_of': reference_date,
                    'reference_age_days': reference_age, 'scan_errors': errors, 'event_risk_checks': event_checks}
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
