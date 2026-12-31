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
from dividend_portfolio import DividendPortfolio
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
        self.fund_profile = self.portfolio.is_fund_profile
        self.candidates = self.portfolio.reviewed_candidates
        self.weights = self.portfolio.target_weights
        self.safety = None if self.fund_profile else DividendSafetyStore(self.portfolio.db_path, config=self.config)
        self.fund_checks = {}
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
                CREATE TABLE IF NOT EXISTS dividend_scan_decisions
                    (symbol TEXT PRIMARY KEY, action TEXT NOT NULL, payload_json TEXT NOT NULL,
                     decided_at TEXT NOT NULL, scan_id TEXT NOT NULL);
            ''')
            conn.execute('BEGIN IMMEDIATE')
            columns = {row[1] for row in conn.execute('PRAGMA table_info(dividend_monitor_outbox)')}
            if 'superseded_at' not in columns:
                conn.execute('ALTER TABLE dividend_monitor_outbox ADD COLUMN superseded_at TEXT')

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
                      proposals_enabled=enabled and proposal_mode and not self.fund_profile,
                      entry_research_enabled=enabled and not (self.fund_profile and proposal_mode) and bool(
                          getattr(self.config, 'DIVIDEND_PORTFOLIO_AUTO_ALLOCATE', True)),
                      update_frequency={'weekly': 'First trading session each week, after 10:00 Eastern',
                                        'monthly': 'Final trading session of the month, after close',
                                        'quarterly': 'Quarter-end review reminder',
                                        'events': 'Paper fills, due sourced cash, and verified reference payout cuts'},
                      reference_basis=('Sponsor-reviewed funds with verified cash distributions' if self.fund_profile else
                                       'Dated verified reference snapshot; not a live news or coverage feed'))
        result['rotation_policy'] = {
            'enabled': not self.fund_profile and bool(getattr(self.config, 'DIVIDEND_ROTATION_ENABLED', True)),
            'minimum_hold_days': max(30, int(getattr(self.config, 'DIVIDEND_ROTATION_MIN_HOLD_DAYS', 30))),
            'maximum_per_calendar_month': 1, 'alternatives': sorted(set(self.candidates)-set(self.weights)),
            'basis': ('Fixed dividend fund allocation' if self.fund_profile else
                      'Current comparable payout coverage, leverage, approved valuation and regular dividend income after costs'),
            'provisional': True}
        result['entry_pause_reason'] = self.portfolio.entry_pause(now)
        with self._connection() as conn:
            saved = {row[0]: json.loads(row[1]) for row in conn.execute(
                'SELECT symbol,payload_json FROM dividend_scan_decisions')}
        decisions = [saved[symbol] for symbol in self.candidates if symbol in saved]
        inactive = not enabled or result['status'] == 'scheduled'
        if not decisions or inactive:
            held = {row['symbol']: row for row in result['positions']}
            reason = ('Dividend monitoring is disabled; no automatic paper purchase' if not enabled else
                      'Dividend paper start date has not arrived; no paper purchase' if result['status'] == 'scheduled' else
                      'No completed research/execution scan is available; no paper purchase')
            decisions = [self._decision(symbol, 'HOLD' if symbol in held else 'WAIT',
                'holding' if symbol in held else 'session' if inactive else 'research',
                ['Already held in the dividend paper ledger; ' + reason] if symbol in held else [reason],
                **({'quantity': held[symbol]['quantity'], 'price': held[symbol]['last_price']} if symbol in held else {}))
                for symbol in self.candidates]
        if decisions:
            result.update(paper_decisions=decisions, decisions=decisions,
                          decision_as_of=max((row['decided_at'] for row in decisions if row.get('decided_at')), default=None),
                          decision_counts={action: sum(row['action'] == action for row in decisions)
                                           for action in ('BUY_RECORDED', 'SELL_RECORDED', 'HOLD', 'WAIT', 'REJECTED')})
        if self.fund_profile:
            result['safety_checks'] = self.fund_checks or {
                decision['symbol']: decision.get('fund_check', {'status': 'UNKNOWN', 'eligible': False,
                                                                'reasons': decision['reasons']})
                for decision in decisions}
        elif getattr(self.config, 'DIVIDEND_SAFETY_REQUIRED', False):
            result['safety_checks'] = {symbol: self.safety.evaluate(symbol, now=now) for symbol in self.candidates}
        if 'safety_checks' in result:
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
            conn.execute('INSERT OR IGNORE INTO dividend_monitor_outbox(event_key,body,created_at,delivered_at) VALUES(?,?,?,NULL)',
                         (key, body, now.isoformat()))

    def _import_reference(self, now, errors):
        if self.fund_profile:
            return self._import_fund_reference(now, errors)
        self.reference_checks = {
            symbol: {'eligible': False, 'action': 'WAIT', 'gate': 'reference',
                     'reasons': ['No verified regular-payout reference is available for this candidate']}
            for symbol in self.candidates}
        reference = self._reference()
        age = (now.astimezone(EASTERN).date() - date.fromisoformat(reference['as_of'])).days
        if age < 0:
            raise ValueError('Dividend reference is dated in the future')
        qualified = set()
        self.reference_as_of = reference['as_of']
        self.missing_verified_events = []
        for symbol, item in reference.get('stocks', {}).items():
            if symbol not in self.candidates:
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
                safety_check = self.safety.evaluate(symbol, now=now) if getattr(
                    self.config, 'DIVIDEND_SAFETY_REQUIRED', False) else None
                checked = safety_check is None or safety_check['eligible']
                dates_checked = not getattr(self.config, 'DIVIDEND_REQUIRE_VERIFIED_EVENT', False) or future_event
                gates = []
                if age > int(getattr(self.config, 'DIVIDEND_REFERENCE_MAX_AGE_DAYS', 90)):
                    gates.append(('reference', 'WAIT', 'Verified dividend-reference snapshot is stale'))
                if not 0 <= declared_age <= 120:
                    gates.append(('payout', 'WAIT', 'Latest sourced regular-payout declaration is stale or unavailable'))
                if amount <= 0:
                    gates.append(('payout', 'REJECTED', 'Regular payout is zero or suspended; no new income position'))
                if not checked:
                    action = 'REJECTED' if safety_check.get('status') in {'BLOCKED', 'REVIEW'} else 'WAIT'
                    gates.extend(('financial_review', action, reason) for reason in safety_check['reasons'])
                if not dates_checked:
                    gates.append(('ex_date', 'WAIT', 'Upcoming ex-dividend and payment dates are not verified'))
                self.reference_checks[symbol] = {
                    'eligible': not gates, 'action': 'REJECTED' if any(row[1] == 'REJECTED' for row in gates) else 'WAIT',
                    'gate': gates[0][0] if gates else 'research',
                    'reasons': [row[2] for row in gates] or ['Current sourced payout and required financial/date reviews pass'],
                }
                if recent_rate and checked and dates_checked:
                    qualified.add(symbol)
            except (ValueError, KeyError, TypeError) as error:
                errors.append({'symbol': symbol, 'error': str(error)})
                self.reference_checks[symbol] = {'eligible': False, 'action': 'WAIT', 'gate': 'reference',
                                                 'reasons': ['Verified payout reference could not be used: ' + str(error)]}
        return qualified, reference['as_of'], age

    def _import_fund_reference(self, now, errors):
        from dividend_fund_reference import fund_reference

        reference = fund_reference(now, config=self.config)
        day = now.astimezone(EASTERN).date()
        as_of = reference.get('as_of')
        age = (day - date.fromisoformat(as_of)).days if as_of else None
        self.reference_as_of = as_of
        self.reference_checks = {}
        self.fund_checks = {}
        self.missing_verified_events = []
        qualified = set()
        market_data = reference.get('market_data') or {}
        if market_data.get('status') in {'unavailable', 'partial'}:
            errors.append({'fund_distributions': market_data.get('message', 'Distribution data unavailable')})
        for symbol in self.weights:
            item = reference['funds'].get(symbol, {})
            events = item.get('events') or []
            if not any(event['ex_date'] > day.isoformat() for event in events):
                self.missing_verified_events.append(symbol)
            reasons = []
            if not item or age is None or age < 0:
                reasons.append('Fund sponsor review is unavailable')
            for event in events:
                try:
                    self.portfolio.record_dividend(symbol=symbol, now=now, **event)
                except (ValueError, KeyError, TypeError) as error:
                    errors.append({'symbol': symbol, 'fund_distribution': str(error)})
                    reasons.append('A sourced fund distribution could not be reconciled')
            latest = item.get('latest_distribution') or {}
            latest_day = max((event['ex_date'] for event in [latest, *events]
                              if event.get('ex_date') and event['ex_date'] <= day.isoformat()), default=None)
            if not latest_day or not 0 <= (day - date.fromisoformat(latest_day)).days <= 120:
                reasons.append('No recent verified fund distribution is available')
            if float(item.get('last_four_income_per_share') or 0) <= 0:
                reasons.append('Verified fund distributions do not establish recurring income')
            checked = {'status': 'PASS' if not reasons else 'UNKNOWN', 'eligible': not reasons,
                       'reasons': reasons or ['Approved dividend fund and recent sourced cash distributions verified'],
                       'source_url': item.get('source_url'), 'expense_ratio': item.get('expense_ratio')}
            self.fund_checks[symbol] = checked
            self.reference_checks[symbol] = {**checked, 'action': 'WAIT', 'gate': 'fund_review'}
            if not reasons:
                qualified.add(symbol)
        return qualified, as_of, age

    def _qualify_persisted_research(self, qualified, now):
        """Reviewed API-supplied evidence can qualify names outside the snapshot.

        This never manufactures declarations, dates or financial reviews. It
        also permits a fresh sourced update to supersede an old bundled file.
        """
        if self.fund_profile:
            return
        for symbol in self.candidates:
            check = self.safety.evaluate(symbol, now)
            if not check['eligible']:
                continue
            try:
                with self.portfolio._connection() as conn:
                    rate = self.portfolio._regular_income_rate(conn, symbol, now)
                    event = self.portfolio._verified_upcoming_event(conn, symbol, now)
                if rate <= 0 or not event:
                    continue
            except ValueError:
                continue
            qualified.add(symbol)
            self.reference_checks[symbol] = {'eligible': True, 'action': 'WAIT', 'gate': 'reviewed_ledger_research',
                'reasons': ['Current issuer-sourced regular dividend, verified future dates and passing financial evidence are recorded'],
                'safety_review_id': check['review_id'], 'declaration_id': event['id']}
            if symbol in self.missing_verified_events:
                self.missing_verified_events.remove(symbol)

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
        if not bounds[0] <= committed < bounds[1]:
            raise ValueError('Confirmed exchange session ended before commit')
        if not 0 <= (committed - observed).total_seconds() <= 300:
            raise ValueError('Completed minute close is stale at commit')
        return {'price': price, 'observed_at': observed,
                'source': 'MarketDataProvider completed regular-session minute close'}, committed

    def _synchronize_events(self, now):
        # Stable ledger IDs recover an outbox event even if a process died just
        # after committing the paper fill/payment and before queuing its alert.
        with self._connection() as conn:
            trades = conn.execute('SELECT id,symbol,side,quantity,price,fee,traded_at FROM dividend_trades').fetchall()
            rotations = conn.execute('SELECT rotation_id,from_symbol,to_symbol,sell_trade_id,buy_trade_id,evidence_json,rotated_at '
                                     'FROM dividend_rotations ORDER BY rotated_at').fetchall()
            payments = conn.execute('SELECT p.declaration_id,p.symbol,p.quantity,p.amount,d.pay_date,d.kind '
                                    'FROM dividend_payments p JOIN dividend_declarations d ON d.id=p.declaration_id '
                                    'WHERE p.amount>0').fetchall()
        paired = {value for row in rotations for value in (row[3], row[4])}
        trade_map = {row[0]: row for row in trades}
        for rotation_id, old, new, sell_id, buy_id, evidence_text, rotated_at in rotations:
            sale, buy = trade_map[sell_id], trade_map[buy_id]
            evidence = json.loads(evidence_text)
            # Preserve unsent historical alerts without delivering a stale
            # instruction to exit a holding this pair has already replaced.
            with self._connection() as conn:
                conn.execute('UPDATE dividend_monitor_outbox SET superseded_at=? '
                             'WHERE delivered_at IS NULL AND superseded_at IS NULL AND created_at<=? AND '
                             '(event_key LIKE ? OR event_key LIKE ?)',
                             (now.isoformat(), rotated_at, 'financial-exit-review:'+old+':%', 'price-sell:'+old+':%'))
            self._queue('rotation:' + rotation_id,
                f'PAPER ROTATION RECORDED | SELL {old} -> BUY {new}\n'
                f'SELL {sale[3]} {old} @ ${sale[4]:.2f} | BUY {buy[3]} {new} @ ${buy[4]:.2f}\n'
                + evidence['reason'] + '\n'
                f'Modeled regular annual income: ${evidence["old_annual_income"]:.2f} -> ${evidence["new_annual_income"]:.2f}; '
                f'switch fees ${evidence["modeled_switch_fees"]:.2f}. Payouts are not guaranteed.\n'
                f'Linked paper trades SELL #{sell_id} / BUY #{buy_id}; rotation {rotation_id}. No brokerage order.', now)
        for trade in trades:
            key, symbol, side, quantity, price, fee, traded_at = trade
            if key in paired:
                continue
            weight = self.weights.get(symbol, .10)
            budget = self.portfolio.policy['capital'] * weight
            action_label = 'PAPER BUY RECORDED - HOLD' if side == 'BUY' else 'PAPER SELL RECORDED'
            next_action = (f'Recorded initial allocation within the {weight:.0%} (${budget:,.2f}) cap. Hold for income; risk checks continue.'
                           if side == 'BUY' else 'This quantity was sold in the paper ledger. Review any remaining holding separately.')
            self._queue('trade:' + str(key), f'{action_label}\nDIVIDEND PAPER {side}: {symbol}\n{quantity} shares @ ${price:.2f}'
                        f' | modeled cost ${fee:.2f}\nRecorded {traded_at}\n' + next_action + ' No brokerage order.', now)
        for payment in payments:
            key, symbol, quantity, amount, pay_day, kind = payment
            self._queue('payment:' + str(key), f'DIVIDEND PAPER CASH: {symbol}\n${amount:.2f} '
                        f'{kind} distribution for {quantity} eligible shares; declared pay date {pay_day}. '
                        'Modeled cash; final tax character may be unclassified. No brokerage order.', now)

    def _summary_events(self, now, bounds, status=None):
        if bounds is None:
            return
        eastern = now.astimezone(EASTERN)
        day = eastern.date()
        week_start = day - timedelta(days=day.weekday())
        # A midweek start or catch-up must also wait until today's morning slot.
        # The weekly outbox key still limits delivery to one report per week.
        weekly_slot = eastern.replace(hour=10, minute=0, second=0, microsecond=0)
        status = status if status is not None else self.status(now)
        body = format_dividend_plan_message(status, start_date=status['start_date'])
        body += '\nVerified reference as of: ' + str(getattr(self, 'reference_as_of', 'unavailable'))
        missing = getattr(self, 'missing_verified_events', list(self.candidates))
        body += '\nUpcoming ex/pay dates still unverified: ' + (', '.join(missing) if missing else 'none')
        body += '\nScan/data errors: ' + str(len(getattr(self, 'scan_errors', [])))
        if not self.fund_profile:
            body += '. Payout-cut checks use updated verified references, not a live news feed.'
        checks = status.get('safety_checks') or {}
        missing_safety = [symbol for symbol, check in checks.items() if not check['eligible']]
        if missing_safety:
            body += '\nWAIT: New dividend buys need passing financial reviews: ' + ', '.join(missing_safety)
        if eastern >= weekly_slot:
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
                review = ('Review fund distributions, costs, concentration, overlap and weights.' if self.fund_profile else
                          'Review issuer results, payout coverage, debt, credit quality, dividend changes and weights.')
                self._queue('quarter:' + day.strftime('%Y-%m'),
                            'QUARTERLY DIVIDEND PAPER REVIEW\n' + review + '\n' + body, now)

    def _risk_events(self, now):
        state = self.portfolio.status(now)
        positions = state['positions']
        stop_pct = float(getattr(self.config, 'DIVIDEND_STOP_LOSS_PCT', .08))
        trail_pct = float(getattr(self.config, 'DIVIDEND_TRAILING_STOP_PCT', .08))
        book_limit = float(getattr(self.config, 'DIVIDEND_PORTFOLIO_DRAWDOWN_PCT', .05))
        for position in positions:
            symbol = position['symbol']
            check = self.fund_checks.get(symbol, {}) if self.fund_profile else self.safety.evaluate(symbol, now=now)
            if check.get('status') == 'BLOCKED':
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
                            'No paper sale or brokerage order was placed.', now)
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
                                   "WHERE delivered_at IS NULL AND superseded_at IS NULL ORDER BY CASE WHEN event_key LIKE 'price-sell:%' "
                                   "OR event_key LIKE 'financial-exit-review:%' OR event_key LIKE 'portfolio-sell:%' "
                                   'THEN 0 ELSE 1 END,created_at,event_key LIMIT 5').fetchall()
        selected, messages = [], []
        for key, body in pending:
            if key.startswith(('week:', 'month:', 'quarter:')):
                # Old queued summaries can contain watchlist decisions as well.
                body = '\n'.join(line for line in body.splitlines()
                                 if not line.startswith(('WAIT:', 'REJECTED:', 'ROTATION WAIT:')))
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
                remaining_risk = conn.execute("SELECT 1 FROM dividend_monitor_outbox WHERE delivered_at IS NULL AND superseded_at IS NULL AND "
                                             "(event_key LIKE 'price-sell:%' OR event_key LIKE 'financial-exit-review:%' "
                                             "OR event_key LIKE 'portfolio-sell:%') LIMIT 1").fetchone()
            if remaining_risk:
                return
            store = PaperProposalStore(self.portfolio.db_path, config=self.config, clock=self.clock)
            for proposal in store.pending_delivery(book='dividend', now=self._now())[:3]:
                if not self.notifications.send_openclaw_whatsapp(format_buy_proposal(proposal)):
                    break
                store.mark_delivered(proposal['id'], now=self._now())

    @staticmethod
    def _decision(symbol, action, gate, reasons, **details):
        return {'symbol': symbol, 'action': action, 'gate': gate,
                'reasons': list(reasons), **details}

    def _try_rotation(self, qualified, decisions, bounds, event_checks):
        """One fully funded, checked income replacement, never a naked sale."""
        if (self.fund_profile or not getattr(self.config, 'DIVIDEND_ROTATION_ENABLED', True)
                or not getattr(self.config, 'DIVIDEND_PORTFOLIO_AUTO_ALLOCATE', True)
                or getattr(self.config, 'PAPER_PROPOSALS_ENABLED', False)):
            return
        now = self._now()
        if not bounds or not bounds[0]+timedelta(minutes=30) <= now < bounds[1]:
            return
        state = self.portfolio.status(now)
        if not state['positions'] or state['cash'] >= self.portfolio.policy['capital']*.10:
            return
        with self._connection() as conn:
            if any(pd.Timestamp(row[0]).tz_convert(EASTERN).strftime('%Y-%m') == now.astimezone(EASTERN).strftime('%Y-%m')
                   for row in conn.execute('SELECT rotated_at FROM dividend_rotations')):
                return
            buys = {row[0]: pd.Timestamp(row[1]) for row in conn.execute(
                "SELECT symbol,max(traded_at) FROM dividend_trades WHERE side='BUY' GROUP BY symbol")}
        pause = self.portfolio.entry_pause(now)
        if pause:
            return
        held = {row['symbol']: row for row in state['positions']}
        incoming = sorted(set(qualified)-set(held), key=lambda s: -self.safety.evaluate(s, now)['metrics'].get('coverage_ratio', 0))
        for new in incoming:
            # Cash can sometimes fund the complete whole-share target even
            # while falling a few dollars short of the nominal $2,500 cap.
            try:
                preview_quote, previewed = self._quote(new, self._now(), bounds)
                unit_cost = preview_quote['price']*(1+self.portfolio.policy['cost_bps']/10000)
                target_quantity = math.floor(self.portfolio.policy['capital']*.10/unit_cost)
                if target_quantity > 0 and state['cash'] >= target_quantity*unit_cost-1e-8:
                    continue
            except Exception as error:
                decisions[new] = self._decision(new, 'WAIT', 'opportunity_rotation',
                    ['No rotation recorded; existing holding retained: ' + str(error)])
                continue
            for old in sorted(held, key=lambda s: self.safety.evaluate(s, now)['metrics'].get('coverage_ratio', float('inf'))):
                if (old not in buys or (now-buys[old]).total_seconds() <
                        max(30, int(getattr(self.config, 'DIVIDEND_ROTATION_MIN_HOLD_DAYS', 30)))*86400):
                    continue
                comparison = self.safety.rotation_comparison(old, new, now)
                if not comparison['eligible']:
                    continue
                try:
                    old_quote, _ = self._quote(old, self._now(), bounds)
                    new_quote, committed = self._quote(new, self._now(), bounds)
                    if getattr(self.config, 'EVENT_RISK_ENABLED', False):
                        if self.event_risk is None:
                            from event_risk import EventRiskService
                            self.event_risk = EventRiskService(config=self.config)
                        check = self.event_risk.entry_check(new, 'dividend', committed)
                        event_checks[new] = check
                        if not check['eligible']:
                            raise ValueError('; '.join(check['reasons']))
                    # News/calendar requests can be slow. Judge both quotes
                    # against the actual post-check clock and session boundary.
                    committed = self._now()
                    if not bounds[0]+timedelta(minutes=30) <= committed < bounds[1]:
                        raise ValueError('Regular-session rotation window ended during checks')
                    rotation_id = f'dividend:{now.astimezone(EASTERN).strftime("%Y-%m")}:{old}:{new}'
                    receipt = self.portfolio.record_rotation(rotation_id, old, new, old_quote, new_quote, now=committed)
                    with self._connection() as conn:
                        sell = conn.execute('SELECT quantity,price,traded_at FROM dividend_trades WHERE id=?',
                                            (receipt['sell_trade_id'],)).fetchone()
                        buy = conn.execute('SELECT quantity,price,traded_at FROM dividend_trades WHERE id=?',
                                           (receipt['buy_trade_id'],)).fetchone()
                    evidence = json.loads(receipt['evidence_json'])
                    common = {'rotation_id': rotation_id, 'sell_trade_id': receipt['sell_trade_id'],
                              'buy_trade_id': receipt['buy_trade_id'], 'from_symbol': old, 'to_symbol': new}
                    decisions[old] = self._decision(old, 'SELL_RECORDED', 'opportunity_rotation',
                        [evidence['reason']], quantity=sell[0], price=sell[1], recorded_at=sell[2],
                        trade_id=receipt['sell_trade_id'], **common)
                    decisions[new] = self._decision(new, 'BUY_RECORDED', 'opportunity_rotation',
                        [evidence['reason']], quantity=buy[0], price=buy[1], recorded_at=buy[2],
                        trade_id=receipt['buy_trade_id'], **common)
                    return
                except Exception as error:
                    decisions[new] = self._decision(new, 'WAIT', 'opportunity_rotation',
                        ['No rotation recorded; existing holding retained: ' + str(error)])

    def _persist_decisions(self, decisions, now, scan_id):
        records = [{**decisions[symbol], 'decided_at': now.isoformat(), 'scan_id': scan_id}
                   for symbol in self.candidates]
        if self.fund_profile:
            for item in records:
                if item['symbol'] in self.fund_checks:
                    item['fund_check'] = self.fund_checks[item['symbol']]
        with self._connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            for item in records:
                conn.execute('INSERT OR REPLACE INTO dividend_scan_decisions VALUES(?,?,?,?,?)',
                             (item['symbol'], item['action'], json.dumps(item, allow_nan=False),
                              now.isoformat(), scan_id))
        return records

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
        self.reference_checks = {}
        try:
            try:
                qualified, reference_date, reference_age = self._import_reference(now, errors)
            except Exception as error:
                errors.append({'reference': str(error)})
                qualified, reference_date, reference_age = set(), None, None
                self.fund_checks = {}
                self.reference_as_of = 'unavailable'
                self.missing_verified_events = list(self.candidates)
                self.reference_checks = {symbol: {'eligible': False, 'action': 'WAIT', 'gate': 'reference',
                    'reasons': ['Verified dividend research is unavailable: ' + str(error)]} for symbol in self.candidates}
            self._qualify_persisted_research(qualified, self._now())
            self.portfolio.process_payments(now=self._now())
            try:
                bounds = self._bounds(self._now())
            except Exception as error:
                errors.append({'session': str(error)})
                bounds = None
            current = self.portfolio.status(self._now())
            held_positions = {row['symbol']: row for row in current['positions']}
            decisions = {}
            for symbol in self.candidates:
                if symbol in held_positions:
                    position = held_positions[symbol]
                    decisions[symbol] = self._decision(symbol, 'HOLD', 'holding',
                        ['Already held in the dividend paper ledger; no additional purchase'],
                        quantity=position['quantity'], price=position['last_price'])
                elif symbol not in qualified:
                    check = self.reference_checks.get(symbol, {})
                    decisions[symbol] = self._decision(symbol, check.get('action', 'WAIT'),
                        check.get('gate', 'reference'), check.get('reasons') or
                        ['Current verified dividend research is unavailable; no paper purchase'])
                elif not status['entry_research_enabled']:
                    decisions[symbol] = self._decision(symbol, 'WAIT', 'automation',
                        ['Automatic dividend allocation is disabled; no paper purchase'])
                else:
                    decisions[symbol] = self._decision(symbol, 'WAIT', 'session',
                        ['Waiting for a confirmed regular exchange session and the initial 30-minute window'])
            if bounds and bounds[0] <= self._now() < bounds[1]:
                with self._connection() as conn:
                    last_sells = {row[0]: pd.Timestamp(row[1]) for row in conn.execute(
                        "SELECT symbol,max(traded_at) FROM dividend_trades WHERE side='SELL' GROUP BY symbol")}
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
                scan_symbols = sorted(self.candidates, key=lambda symbol: symbol not in held) if self.fund_profile else self.candidates
                for symbol in scan_symbols:
                    if symbol not in held and symbol not in self.weights:
                        # Alternatives have no extra initial 10% allocation.
                        if symbol in qualified:
                            decisions[symbol] = self._decision(symbol, 'WAIT', 'rotation_only',
                                ['Reviewed alternative; eligible only as a fully checked replacement for an existing holding'])
                        continue
                    if symbol not in held and (symbol in used_today or symbol in actual_held):
                        decisions[symbol] = self._decision(symbol, 'WAIT', 'existing_request',
                            ['An existing proposal or separately confirmed holding prevents another paper entry'])
                        continue
                    if symbol not in held and (not status['entry_research_enabled']
                                                or symbol not in qualified
                                                or symbol in last_sells and (self._now()-last_sells[symbol]).total_seconds() <
                                                   max(30, int(getattr(self.config, 'DIVIDEND_ROTATION_COOLDOWN_DAYS', 30)))*86400):
                        if symbol in last_sells:
                            description = 'fund' if self.fund_profile else 'stock'
                            decisions[symbol] = self._decision(symbol, 'WAIT', 'prior_entry',
                                [f'Previously sold dividend {description} remains in its 30-day minimum re-entry cooldown'])
                        continue
                    if symbol not in held and self._now() < bounds[0] + timedelta(minutes=30):
                        continue
                    gate = 'quote'
                    try:
                        quote, committed = self._quote(symbol, self._now(), bounds)
                        if symbol in held:
                            self.portfolio.mark_positions({symbol: quote}, now=committed)
                            decisions[symbol] = self._decision(symbol, 'HOLD', 'holding',
                                ['Existing paper holding marked with a fresh price; no additional purchase'],
                                quantity=held_positions[symbol]['quantity'], price=quote['price'])
                        elif committed >= bounds[0] + timedelta(minutes=30):
                            pause = self.portfolio.entry_pause(committed)
                            if pause:
                                decisions[symbol] = self._decision(symbol, 'WAIT', 'drawdown_or_marks', [pause])
                                continue
                            if symbol in last_sells and not self.fund_profile:
                                refreshed = self.safety.evaluate(symbol, now=committed)
                                if (not refreshed['eligible'] or not refreshed.get('recorded_at')
                                        or pd.Timestamp(refreshed['recorded_at']) <= last_sells[symbol]):
                                    decisions[symbol] = self._decision(symbol, 'WAIT', 'reentry_review',
                                        ['Re-entry needs a new passing financial review recorded after the last sale'])
                                    continue
                            if not self.fund_profile and getattr(self.config, 'DIVIDEND_SAFETY_REQUIRED', False):
                                gate = 'financial_review'
                                safety = self.safety.evaluate(symbol, now=committed)
                                if not safety['eligible']:
                                    decisions[symbol] = self._decision(symbol,
                                        'REJECTED' if safety['status'] in {'BLOCKED', 'REVIEW'} else 'WAIT',
                                        gate, safety['reasons'])
                                    continue
                            if getattr(self.config, 'EVENT_RISK_ENABLED', False):
                                gate = 'event'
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
                                    decisions[symbol] = self._decision(symbol, 'WAIT', gate, check['reasons'])
                                    continue
                            gate = 'cash'
                            cash = self.portfolio.status(committed)['cash']
                            available = min(cash, actual_cash) if actual_cash is not None else cash
                            budget = min(self.portfolio.policy['capital'] * self.weights[symbol],
                                         max(0, available-reserved_cash))
                            maximum = quote['price'] * (1 + float(getattr(self.config, 'PAPER_PROPOSAL_PRICE_BUFFER_PCT', .0025))) if proposal_mode else quote['price']
                            cost_factor = 1 + self.portfolio.policy['cost_bps']/10000
                            quantity = math.floor(budget / (maximum * cost_factor))
                            if quantity > 0:
                                gate = 'allocation'
                                if not self.fund_profile:
                                    exposure = self.safety.allocation_check(symbol, self.portfolio.status(committed)['positions'],
                                                                            quantity*maximum*cost_factor, self.portfolio.policy['capital'])
                                    if not exposure['eligible']:
                                        raise ValueError('; '.join(exposure['reasons']))
                                if actual_positions:
                                    real_exposure = self.safety.allocation_check(symbol, actual_positions,
                                                                                quantity*maximum*1.0005, self.portfolio.policy['capital'])
                                    real_sector = sum(max(row['cost_basis'], row['market_value']) for row in actual_positions
                                                      if self.candidates.get(row['symbol']) == self.candidates[symbol])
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
                                    decisions[symbol] = self._decision(symbol, 'WAIT', 'proposal_mode',
                                        ['Legacy proposal mode produced no paper fill; automatic paper entries are disabled'],
                                        proposal_id=created['id'])
                                else:
                                    gate = 'ledger_fill'
                                    with self._connection() as conn:
                                        previous_id = conn.execute('SELECT coalesce(max(id),0) FROM dividend_trades').fetchone()[0]
                                    self.portfolio.record_paper_buy(symbol, quantity, now=committed, **quote)
                                    with self._connection() as conn:
                                        recorded = conn.execute("SELECT id,quantity,price,traded_at FROM dividend_trades "
                                            "WHERE id>? AND symbol=? AND side='BUY' ORDER BY id LIMIT 1",
                                            (previous_id, symbol)).fetchone()
                                    if not recorded or recorded[1] != quantity or abs(recorded[2]-quote['price']) > 1e-8:
                                        raise RuntimeError('No matching recorded paper trade could be verified')
                                    decisions[symbol] = self._decision(symbol, 'BUY_RECORDED', gate,
                                        ['Required research, fresh-price and cash/allocation checks passed; paper purchase recorded'],
                                        trade_id=recorded[0], quantity=recorded[1], price=recorded[2], recorded_at=recorded[3])
                            else:
                                decisions[symbol] = self._decision(symbol, 'WAIT', gate,
                                    ['Available funded budget cannot cover one whole share and modeled costs'])
                    except Exception as error:
                        errors.append({'symbol': symbol, 'error': str(error)})
                        decisions[symbol] = self._decision(symbol, 'HOLD' if symbol in held else 'WAIT', gate,
                            [('Existing paper holding retained; ' if symbol in held else 'No paper purchase: ') + str(error)],
                            **({'quantity': held_positions[symbol]['quantity'], 'price': held_positions[symbol]['last_price']}
                               if symbol in held else {}))
            self._try_rotation(qualified, decisions, bounds, event_checks)
            completed = self._now()
            self.scan_errors = errors
            self._risk_events(completed)
            self._synchronize_events(completed)
            self._persist_decisions(decisions, completed, owner)
            final_status = self.status(completed)
            final_status.update(reference_as_of=reference_date, reference_age_days=reference_age,
                                scan_errors=errors, event_risk_checks=event_checks)
            self._summary_events(completed, bounds, final_status)
            delivery_error = None
            if deliver:
                try:
                    self._deliver(completed)
                except Exception as error:
                    delivery_error = type(error).__name__
                    self.logger.warning('Dividend paper decisions are recorded; notification delivery will retry (%s)', delivery_error)
            return {**final_status, 'delivery_error': delivery_error}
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
