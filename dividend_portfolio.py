"""Separate dividend paper ledger. No network, broker, or delivery calls.

Cash dividends require a supplied issuer declaration, ex-date eligibility, and a
payment date that has arrived. Annualized regular dividends are planning rates,
not guaranteed future receipts. Corporate actions require separate reconciliation.
"""

from contextlib import contextmanager
from datetime import date, datetime, time, timedelta, timezone
import json
import math
from pathlib import Path
import sqlite3
from urllib.parse import parse_qs, urlparse
from uuid import UUID

import pytz

from config import Config


UTC = timezone.utc
EASTERN = pytz.timezone('America/New_York')
CANDIDATES = {
    'O': 'REIT', 'ADC': 'REIT', 'MAIN': 'BDC', 'ARCC': 'BDC',
    'VZ': 'Telecom', 'XOM': 'Energy', 'DUK': 'Utilities',
    'JNJ': 'Health Care', 'PG': 'Consumer Staples', 'KO': 'Consumer Staples',
}
# Research alternatives do not receive an additional initial allocation. They
# can replace a holding only after the same sourced entry checks pass.
ROTATION_CANDIDATES = {'PEP': 'Consumer Staples', 'ABBV': 'Health Care'}
REVIEWED_CANDIDATES = {**CANDIDATES, **ROTATION_CANDIDATES}
TARGET_WEIGHTS = {
    'O': .10, 'ADC': .10, 'MAIN': .10, 'ARCC': .10, 'VZ': .10,
    'XOM': .10, 'DUK': .10, 'JNJ': .10, 'PG': .10, 'KO': .10,
}
if set(TARGET_WEIGHTS) != set(CANDIDATES) or not math.isclose(sum(TARGET_WEIGHTS.values()), 1.0):
    raise ValueError('Dividend target weights must cover the candidates and total 100%')

ISSUER_DOMAINS = {
    'O': 'realtyincome.com', 'ADC': 'agreerealty.com', 'MAIN': 'mainstcapital.com',
    'ARCC': 'arescapitalcorp.com', 'VZ': 'verizon.com', 'XOM': 'exxonmobil.com',
    'DUK': 'duke-energy.com', 'JNJ': 'jnj.com', 'PG': 'pginvestor.com',
    'KO': 'coca-colacompany.com',
    'PEP': 'pepsico.com', 'ABBV': 'abbvie.com',
}
FUND_ALLOCATION_PROFILE = 'etf_60_40'
FUND_TARGET_WEIGHTS = {'SCHD': .60, 'DGRO': .40}
FUND_CANDIDATES = {symbol: 'Dividend Equity ETF' for symbol in FUND_TARGET_WEIGHTS}
FUND_ISSUER_DOMAINS = {'SCHD': 'schwabassetmanagement.com', 'DGRO': 'ishares.com'}


def _number(value):
    if isinstance(value, bool):
        raise ValueError('Invalid numeric value')
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('Invalid numeric value') from error
    if not math.isfinite(result):
        raise ValueError('Non-finite numeric value')
    return result


def _stamp(value):
    try:
        result = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace('Z', '+00:00'))
        if result.tzinfo is None or result.utcoffset() is None:
            raise ValueError('Timestamp must include timezone')
        return result.astimezone(UTC)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('A valid timezone-aware timestamp is required') from error


class DividendPortfolio:
    """Cash-funded, source-documented paper decisions; no brokerage execution."""

    def __init__(self, db_path='dividend_paper.db', config=None, clock=None):
        self.db_path = Path(db_path)
        self.config = config if config is not None else Config()
        self.clock = clock or (lambda: datetime.now(UTC))
        self.allocation_profile = getattr(self.config, 'DIVIDEND_ALLOCATION_PROFILE', 'stocks')
        if self.allocation_profile not in {'stocks', FUND_ALLOCATION_PROFILE}:
            raise ValueError('Unknown dividend allocation profile')
        self.is_fund_profile = self.allocation_profile == FUND_ALLOCATION_PROFILE
        self.candidates = dict(FUND_CANDIDATES if self.is_fund_profile else CANDIDATES)
        self.target_weights = dict(FUND_TARGET_WEIGHTS if self.is_fund_profile else TARGET_WEIGHTS)
        self.reviewed_candidates = dict(FUND_CANDIDATES if self.is_fund_profile else REVIEWED_CANDIDATES)
        self.issuer_domains = dict(FUND_ISSUER_DOMAINS if self.is_fund_profile else ISSUER_DOMAINS)
        self.policy = {'capital': _number(getattr(self.config, 'DIVIDEND_PORTFOLIO_CAPITAL', 25000)),
                       'cost_bps': 5.0, 'max_position_pct': .10, 'max_sector_pct': .25}
        if self.is_fund_profile:
            self.policy = {'capital': self.policy['capital'], 'cost_bps': self.policy['cost_bps'],
                           'allocation_profile': self.allocation_profile,
                           'target_weights': dict(self.target_weights)}
        self.goal_monthly = _number(getattr(self.config, 'DIVIDEND_PORTFOLIO_GOAL_MONTHLY', 1000))
        if self.policy['capital'] <= 0 or self.goal_monthly <= 0:
            raise ValueError('Capital and monthly goal must be positive')
        now = self._now(None)
        with self._connection() as conn:
            conn.executescript('''
                CREATE TABLE IF NOT EXISTS dividend_meta (
                    id INTEGER PRIMARY KEY CHECK(id=1), policy_json TEXT NOT NULL,
                    cash REAL NOT NULL, realized_pnl REAL NOT NULL DEFAULT 0,
                    dividends_received REAL NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL, last_activity TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS dividend_positions (
                    symbol TEXT PRIMARY KEY, quantity INTEGER NOT NULL,
                    cost_basis REAL NOT NULL, last_price REAL NOT NULL,
                    observed_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS dividend_trades (
                    id INTEGER PRIMARY KEY, symbol TEXT NOT NULL, side TEXT NOT NULL,
                    quantity INTEGER NOT NULL, price REAL NOT NULL, fee REAL NOT NULL,
                    traded_at TEXT NOT NULL, observed_at TEXT NOT NULL, source TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS dividend_declarations (
                    id INTEGER PRIMARY KEY, symbol TEXT NOT NULL,
                    amount_per_share REAL NOT NULL, ex_date TEXT NOT NULL,
                    pay_date TEXT NOT NULL, declared_at TEXT NOT NULL,
                    source_url TEXT NOT NULL, kind TEXT NOT NULL, currency TEXT NOT NULL,
                    payments_per_year INTEGER, tax_character TEXT NOT NULL DEFAULT 'unclassified',
                    UNIQUE(symbol,ex_date,pay_date,kind));
                CREATE TABLE IF NOT EXISTS dividend_payments (
                    declaration_id INTEGER PRIMARY KEY, symbol TEXT NOT NULL,
                    quantity INTEGER NOT NULL, amount REAL NOT NULL, paid_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS dividend_regular_rates (
                    symbol TEXT NOT NULL, amount_per_share REAL NOT NULL,
                    payments_per_year INTEGER NOT NULL, declared_at TEXT NOT NULL,
                    source_url TEXT NOT NULL, tax_character TEXT NOT NULL,
                    PRIMARY KEY(symbol,declared_at));
                CREATE TABLE IF NOT EXISTS dividend_rotations (
                    rotation_id TEXT PRIMARY KEY, from_symbol TEXT NOT NULL,
                    to_symbol TEXT NOT NULL, sell_trade_id INTEGER NOT NULL UNIQUE,
                    buy_trade_id INTEGER NOT NULL UNIQUE, rotated_at TEXT NOT NULL,
                    evidence_json TEXT NOT NULL);
            ''')
            columns = {row['name'] for row in conn.execute('PRAGMA table_info(dividend_declarations)')}
            if 'tax_character' not in columns:
                conn.execute("ALTER TABLE dividend_declarations ADD COLUMN tax_character TEXT NOT NULL DEFAULT 'unclassified'")
            trade_columns = {row['name'] for row in conn.execute('PRAGMA table_info(dividend_trades)')}
            if 'proposal_id' not in trade_columns:
                conn.execute('ALTER TABLE dividend_trades ADD COLUMN proposal_id TEXT')
            conn.execute('CREATE UNIQUE INDEX IF NOT EXISTS dividend_unique_proposal '
                         'ON dividend_trades(proposal_id) WHERE proposal_id IS NOT NULL')
            conn.execute('BEGIN IMMEDIATE')
            row = conn.execute('SELECT policy_json FROM dividend_meta WHERE id=1').fetchone()
            if row and json.loads(row[0]) != self.policy:
                raise ValueError('Dividend portfolio policy is frozen; cannot reset existing capital')
            if not row:
                conn.execute('INSERT INTO dividend_meta(id,policy_json,cash,created_at,last_activity) VALUES(1,?,?,?,?)',
                             (json.dumps(self.policy, sort_keys=True), self.policy['capital'], now.isoformat(), now.isoformat()))

    @contextmanager
    def _connection(self):
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _now(self, now):
        return _stamp(now if now is not None else self.clock())

    def _symbol(self, symbol):
        value = str(symbol or '').strip().upper()
        if value not in self.reviewed_candidates:
            if self.is_fund_profile:
                raise ValueError('Symbol is outside the approved SCHD/DGRO allocation')
            raise ValueError('Symbol is outside the reviewed dividend-stock candidate list')
        return value

    @staticmethod
    def _quote(price, observed_at, source, now):
        value, observed = _number(price), _stamp(observed_at)
        if value <= 0:
            raise ValueError('Price must be positive')
        if not str(source or '').strip():
            raise ValueError('Quote source is required')
        age = (now - observed).total_seconds()
        if age < 0 or age > 300:
            raise ValueError('Quote is stale or from the future')
        return value, observed

    @staticmethod
    def _advance(conn, now):
        old = conn.execute('SELECT last_activity FROM dividend_meta WHERE id=1').fetchone()[0]
        if now < _stamp(old):
            raise ValueError('Financial activity cannot be backdated')
        conn.execute('UPDATE dividend_meta SET last_activity=? WHERE id=1', (now.isoformat(),))

    def proposal_fill(self, proposal_id):
        with self._connection() as conn:
            row = conn.execute('SELECT * FROM dividend_trades WHERE proposal_id=?', (str(proposal_id),)).fetchone()
            return dict(row) if row else None

    def record_proposal_buy(self, proposal_id, symbol, quantity, price, observed_at, source, now=None):
        return self._trade('BUY', symbol, quantity, price, observed_at, source, now, proposal_id=str(proposal_id))

    def _trade(self, side, symbol, quantity, price, observed_at, source, now, proposal_id=None):
        now, symbol = self._now(now), self._symbol(symbol)
        number = _number(quantity)
        if number <= 0 or number != int(number):
            raise ValueError('Quantity must be a positive whole number')
        quantity = int(number)
        price, observed = self._quote(price, observed_at, source, now)
        with self._connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            if proposal_id and conn.execute('SELECT 1 FROM dividend_trades WHERE proposal_id=?', (proposal_id,)).fetchone():
                return self._status(conn, now)
            return self._trade_in_connection(conn, side, symbol, quantity, price, observed, source, now, proposal_id)

    def _trade_in_connection(self, conn, side, symbol, quantity, price, observed, source, now, proposal_id=None):
        value = quantity * price
        fee = value * self.policy['cost_bps'] / 10000
        self._advance(conn, now)
        meta = dict(conn.execute('SELECT * FROM dividend_meta WHERE id=1').fetchone())
        held = [dict(row) for row in conn.execute('SELECT * FROM dividend_positions')]
        position = next((row for row in held if row['symbol'] == symbol), None)
        if side == 'BUY':
            if value + fee > meta['cash'] + 1e-8:
                raise ValueError('Insufficient cash including modeled costs')
            old_basis = position['cost_basis'] if position else 0
            current_exposure = max(old_basis, position['quantity'] * price) if position else 0
            if self.is_fund_profile:
                pause = self._entry_pause(conn, now)
                if pause:
                    raise ValueError(pause)
                if current_exposure + value + fee > self.policy['capital'] * self.target_weights[symbol] + 1e-8:
                    raise ValueError(f'{symbol} allocation exceeds its target weight of initial capital')
            else:
                if current_exposure + value + fee > self.policy['capital'] * self.policy['max_position_pct'] + 1e-8:
                    raise ValueError('Stock allocation exceeds 10% of initial capital')
                sector = sum(max(row['cost_basis'], row['quantity'] * row['last_price'])
                             for row in held if self.reviewed_candidates[row['symbol']] == self.reviewed_candidates[symbol])
                if sector + value + fee > self.policy['capital'] * self.policy['max_sector_pct'] + 1e-8:
                    raise ValueError('Sector allocation exceeds 25% of initial capital')
                if self.reviewed_candidates[symbol] in {'REIT', 'BDC'}:
                    combined = sum(max(row['cost_basis'], row['quantity'] * row['last_price'])
                                   for row in held if self.reviewed_candidates[row['symbol']] in {'REIT', 'BDC'})
                    cap = float(getattr(self.config, 'DIVIDEND_COMBINED_REIT_BDC_CAP_PCT', .40))
                    if combined + value + fee > self.policy['capital'] * cap + 1e-8:
                        raise ValueError('Combined REIT/BDC allocation exceeds its portfolio cap')
            if not position and conn.execute("SELECT 1 FROM sqlite_master WHERE name='dividend_price_risk'").fetchone():
                conn.execute('DELETE FROM dividend_price_risk WHERE symbol=?', (symbol,))
            conn.execute('INSERT OR REPLACE INTO dividend_positions VALUES(?,?,?,?,?)',
                         (symbol, quantity + (position['quantity'] if position else 0),
                          old_basis + value + fee, price, observed.isoformat()))
            conn.execute('UPDATE dividend_meta SET cash=cash-? WHERE id=1', (value + fee,))
        else:
            if not position or quantity > position['quantity']:
                raise ValueError('Cannot sell more shares than are held')
            basis = position['cost_basis'] * quantity / position['quantity']
            remaining = position['quantity'] - quantity
            if remaining:
                conn.execute('UPDATE dividend_positions SET quantity=?,cost_basis=?,last_price=?,observed_at=? WHERE symbol=?',
                             (remaining, position['cost_basis'] - basis, price, observed.isoformat(), symbol))
            else:
                conn.execute('DELETE FROM dividend_positions WHERE symbol=?', (symbol,))
            conn.execute('UPDATE dividend_meta SET cash=cash+?,realized_pnl=realized_pnl+? WHERE id=1',
                         (value - fee, value - fee - basis))
        conn.execute('INSERT INTO dividend_trades(symbol,side,quantity,price,fee,traded_at,observed_at,source,proposal_id) VALUES(?,?,?,?,?,?,?,?,?)',
                     (symbol, side, quantity, price, fee, now.isoformat(), observed.isoformat(), str(source).strip(), proposal_id))
        return self._status(conn, now)

    def record_paper_buy(self, symbol, quantity, price, observed_at, source, now=None):
        return self._trade('BUY', symbol, quantity, price, observed_at, source, now)

    def record_paper_sell(self, symbol, quantity, price, observed_at, source, now=None):
        return self._trade('SELL', symbol, quantity, price, observed_at, source, now)

    def entry_pause(self, now=None):
        """Enforce the income book's drawdown entry guard, without a forced sale."""
        now = self._now(now)
        with self._connection() as conn:
            return self._entry_pause(conn, now)

    def _entry_pause(self, conn, now):
        state = self._status(conn, now)
        if state['stale_symbols']:
            return 'Current holding prices are required before new dividend allocations'
        table = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='dividend_equity_risk'").fetchone()
        row = conn.execute('SELECT peak_equity FROM dividend_equity_risk WHERE id=1').fetchone() if table else None
        peak = max(state['initial_capital'], state['equity'], row[0] if row else state['initial_capital'])
        limit = _number(getattr(self.config, 'DIVIDEND_PORTFOLIO_DRAWDOWN_PCT', .05))
        if not 0 < limit <= .05:
            raise ValueError('Dividend drawdown entry limit must be positive and no more than 5%')
        return 'Dividend drawdown limit reached; new buys and rotations paused' if state['equity'] <= peak * (1-limit) else None

    def _regular_income_rate(self, conn, symbol, now):
        # Only current regular, explicitly dividend-classified income may
        # justify a switch. Supplemental payouts and ROC never improve this.
        from dividend_safety import _source
        row = conn.execute('''SELECT amount_per_share,payments_per_year,declared_at,tax_character,source_url FROM (
            SELECT amount_per_share,payments_per_year,declared_at,tax_character,source_url,1 AS priority
            FROM dividend_declarations WHERE symbol=? AND kind='regular' AND declared_at<=?
            UNION ALL SELECT amount_per_share,payments_per_year,declared_at,tax_character,source_url,0 AS priority
            FROM dividend_regular_rates WHERE symbol=? AND declared_at<=?
            ) ORDER BY declared_at DESC,priority DESC LIMIT 1''',
            (symbol, now.isoformat(), symbol, now.isoformat())).fetchone()
        if (not row or row['tax_character'] != 'dividend' or not row['payments_per_year']
                or not 0 <= (now-_stamp(row['declared_at'])).total_seconds()/86400 <= 120):
            raise ValueError('Current sourced regular dividend-classified rates are required for both stocks')
        _source(symbol, row['source_url'])
        return row['amount_per_share'] * row['payments_per_year']

    def _verified_upcoming_event(self, conn, symbol, now):
        from dividend_safety import _source
        for row in conn.execute("SELECT * FROM dividend_declarations WHERE symbol=? AND kind='regular' "
                "AND declared_at<=? AND ex_date>? AND pay_date>=ex_date AND tax_character='dividend' "
                "ORDER BY declared_at DESC", (symbol, now.isoformat(), now.astimezone(EASTERN).date().isoformat())):
            try:
                _source(symbol, row['source_url'])
            except ValueError:
                continue
            if 0 <= (now-_stamp(row['declared_at'])).total_seconds()/86400 <= 120:
                return dict(row)
        return None

    def record_rotation(self, rotation_id, from_symbol, to_symbol, sell_quote, buy_quote, now=None):
        """Commit an audited opportunity SELL and BUY in one transaction or neither."""
        if self.is_fund_profile:
            raise ValueError('Dividend stock rotation is disabled for the fixed ETF allocation')
        from dividend_safety import DividendSafetyStore
        now = self._now(now)
        old, new = self._symbol(from_symbol), self._symbol(to_symbol)
        if not str(rotation_id).strip() or old == new:
            raise ValueError('A distinct replacement and stable rotation id are required')
        if not getattr(self.config, 'DIVIDEND_ROTATION_ENABLED', True):
            raise ValueError('Dividend opportunity rotation is disabled')
        safety = DividendSafetyStore(self.db_path, config=self.config)
        with self._connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            prior = conn.execute('SELECT * FROM dividend_rotations WHERE rotation_id=?', (str(rotation_id),)).fetchone()
            if prior:
                if prior['from_symbol'] != old or prior['to_symbol'] != new:
                    raise ValueError('Rotation id already belongs to a different pair')
                return dict(prior)
            sell_price, sold_at = self._quote(**sell_quote, now=now)
            buy_price, bought_at = self._quote(**buy_quote, now=now)
            state = self._status(conn, now)
            pause = self._entry_pause(conn, now)
            if pause:
                raise ValueError(pause)
            held = next((p for p in state['positions'] if p['symbol'] == old), None)
            if not held or any(p['symbol'] == new for p in state['positions']):
                raise ValueError('Rotation needs a held seller and an unheld replacement')
            if sold_at < _stamp(held['observed_at']):
                raise ValueError('Seller quote timestamp regressed')
            conn.execute('UPDATE dividend_positions SET last_price=?,observed_at=? WHERE symbol=?',
                         (sell_price, sold_at.isoformat(), old))
            pause = self._entry_pause(conn, now)
            if pause:
                raise ValueError(pause)
            last_buy = conn.execute("SELECT max(traded_at) FROM dividend_trades WHERE symbol=? AND side='BUY'", (old,)).fetchone()[0]
            minimum = max(30, int(getattr(self.config, 'DIVIDEND_ROTATION_MIN_HOLD_DAYS', 30)))
            if not last_buy or (now-_stamp(last_buy)).total_seconds() < minimum*86400:
                raise ValueError('Dividend rotation minimum holding period has not elapsed')
            month = now.astimezone(EASTERN).strftime('%Y-%m')
            if any(_stamp(r[0]).astimezone(EASTERN).strftime('%Y-%m') == month
                   for r in conn.execute('SELECT rotated_at FROM dividend_rotations')):
                raise ValueError('At most one dividend opportunity rotation is allowed each calendar month')
            last_sell = conn.execute("SELECT max(traded_at) FROM dividend_trades WHERE symbol=? AND side='SELL'", (new,)).fetchone()[0]
            cooldown = max(30, int(getattr(self.config, 'DIVIDEND_ROTATION_COOLDOWN_DAYS', 30)))
            if last_sell and (now-_stamp(last_sell)).total_seconds() < cooldown*86400:
                raise ValueError('Replacement is in its dividend re-entry cooldown')
            comparison = safety.rotation_comparison(old, new, now=now)
            if not comparison['eligible']:
                raise ValueError(comparison['reason'])
            if last_sell and (not comparison.get('to_review_recorded_at')
                              or _stamp(comparison['to_review_recorded_at']) <= _stamp(last_sell)):
                raise ValueError('Replacement re-entry requires a new passing review recorded after the last sale')
            # Latest verified future ex/pay dates must exist independently of
            # the monitor's reference snapshot, including in direct API calls.
            event = self._verified_upcoming_event(conn, new, now)
            if not event:
                raise ValueError('Replacement upcoming regular ex-dividend/payment dates are unverified')
            old_rate = self._regular_income_rate(conn, old, now)
            new_rate = self._regular_income_rate(conn, new, now)
            if new_rate <= 0:
                raise ValueError('Replacement regular dividend must be positive')
            cost_rate = self.policy['cost_bps']/10000
            sale_value = held['quantity'] * sell_price
            budget = self.policy['capital'] * self.policy['max_position_pct']
            target_quantity = math.floor(budget/(buy_price*(1+cost_rate)))
            if target_quantity > 0 and state['cash'] >= target_quantity*buy_price*(1+cost_rate)-1e-8:
                raise ValueError('Available cash can fund the target allocation; an opportunity sale is unnecessary')
            quantity = math.floor(min(budget, state['cash'] + sale_value * (1-cost_rate)) / (buy_price*(1+cost_rate)))
            if quantity <= 0:
                raise ValueError('Replacement cannot be funded with whole shares and costs')
            old_income, new_income = held['quantity']*old_rate, quantity*new_rate
            fees = (sale_value+quantity*buy_price)*cost_rate
            margin = max(.05, _number(getattr(self.config, 'DIVIDEND_ROTATION_MIN_ANNUAL_INCOME_IMPROVEMENT_PCT', .05)))
            if not comparison.get('safety_exit') and new_income < old_income*(1+margin)+fees:
                raise ValueError('Replacement regular annual income does not improve enough after both modeled fees')
            evidence = {**comparison, 'old_annual_income': old_income, 'new_annual_income': new_income,
                        'modeled_switch_fees': fees, 'sell_observed_at': sold_at.isoformat(),
                        'buy_observed_at': bought_at.isoformat(), 'provisional_policy': True}
            self._trade_in_connection(conn, 'SELL', old, held['quantity'], sell_price, sold_at,
                                      sell_quote['source'], now)
            sell_id = conn.execute('SELECT last_insert_rowid()').fetchone()[0]
            self._trade_in_connection(conn, 'BUY', new, quantity, buy_price, bought_at,
                                      buy_quote['source'], now)
            buy_id = conn.execute('SELECT last_insert_rowid()').fetchone()[0]
            if self._entry_pause(conn, now):
                raise ValueError('Dividend drawdown limit would be breached after rotation costs')
            conn.execute('INSERT INTO dividend_rotations VALUES(?,?,?,?,?,?,?)',
                         (str(rotation_id), old, new, sell_id, buy_id, now.isoformat(), json.dumps(evidence, sort_keys=True)))
            # An earlier holding in this name must not lend its trailing peak
            # to a new income position.
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name='dividend_price_risk'").fetchone():
                conn.execute('DELETE FROM dividend_price_risk WHERE symbol IN (?,?)', (old, new))
            return dict(conn.execute('SELECT * FROM dividend_rotations WHERE rotation_id=?', (str(rotation_id),)).fetchone())

    def mark_positions(self, observations, now=None):
        now = self._now(now)
        with self._connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            for row in conn.execute('SELECT symbol,observed_at FROM dividend_positions').fetchall():
                observation = observations.get(row['symbol'])
                if not observation:
                    continue
                price, observed = self._quote(observation.get('price'), observation.get('observed_at'),
                                              observation.get('source'), now)
                if observed < _stamp(row['observed_at']):
                    raise ValueError('Mark timestamp regressed')
                conn.execute('UPDATE dividend_positions SET last_price=?,observed_at=? WHERE symbol=?',
                             (price, observed.isoformat(), row['symbol']))
            return self._status(conn, now)

    def record_dividend(self, symbol, amount_per_share, ex_date, pay_date, declared_at, source_url,
                        kind='regular', currency='USD', payments_per_year=None, now=None,
                        tax_character='unclassified', source_kind=None):
        now, symbol = self._now(now), self._symbol(symbol)
        amount = _number(amount_per_share)
        ex_day, pay_day = date.fromisoformat(str(ex_date)), date.fromisoformat(str(pay_date))
        declared = _stamp(declared_at)
        parsed = urlparse(str(source_url))
        action_source = source_kind == 'alpaca_corporate_action'
        sponsor_history = source_kind == 'sponsor_distribution_history'
        verified_receipt = self.is_fund_profile and (action_source or sponsor_history)
        if source_kind is not None and not verified_receipt:
            raise ValueError('Unsupported dividend event source')
        if action_source:
            try:
                ids = parse_qs(parsed.query, strict_parsing=True)
                if set(ids) != {'ids'} or len(ids['ids']) != 1 or str(UUID(ids['ids'][0])) != ids['ids'][0]:
                    raise ValueError
            except (TypeError, ValueError) as exc:
                raise ValueError('Alpaca dividend event requires one verified corporate action ID') from exc
            if (parsed.scheme != 'https' or parsed.netloc != 'data.alpaca.markets'
                    or parsed.path != '/v1/corporate-actions' or parsed.fragment):
                raise ValueError('Alpaca dividend event requires the reviewed HTTPS corporate actions endpoint')
        elif self.is_fund_profile:
            self._validate_issuer_source(symbol, parsed)
        if amount <= 0 or pay_day < ex_day:
            raise ValueError('Dividend requires a positive amount and payment on or after the ex-date')
        if not verified_receipt and declared.astimezone(EASTERN).date() >= ex_day:
            raise ValueError('Dividend requires a declaration before the ex-date')
        if declared > now:
            raise ValueError('Future declarations are not verified information')
        if parsed.scheme != 'https' or not parsed.netloc:
            raise ValueError('An HTTPS issuer source URL is required')
        if currency != 'USD':
            raise ValueError('Only verified USD dividends are supported; currency conversion is not inferred')
        kind, tax_character = str(kind), str(tax_character)
        if kind not in {'regular', 'supplemental'}:
            raise ValueError('Dividend kind must be regular or supplemental')
        if tax_character not in {'unclassified', 'dividend', 'return_of_capital', 'capital_gain'}:
            raise ValueError('Unsupported distribution tax character')
        if payments_per_year is not None:
            frequency = _number(payments_per_year)
            if frequency not in {1, 2, 4, 12} or kind != 'regular':
                raise ValueError('Only regular dividends can have an annual payment frequency of 1, 2, 4 or 12')
            payments_per_year = int(frequency)
        data = (symbol, amount, ex_day.isoformat(), pay_day.isoformat(), declared.isoformat(),
                str(source_url), kind, currency, payments_per_year, tax_character)
        with self._connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            prior = conn.execute('SELECT * FROM dividend_declarations WHERE symbol=? AND ex_date=? AND pay_date=? AND kind=?',
                                 (symbol, ex_day.isoformat(), pay_day.isoformat(), kind)).fetchone()
            if prior:
                fields = ('symbol', 'amount_per_share', 'ex_date', 'pay_date', 'declared_at',
                          'source_url', 'kind', 'currency', 'payments_per_year', 'tax_character')
                previous_data = tuple(prior[field] for field in fields)
                # A repeated lookup observes the same payment at a later time.
                # Keep the first verification time and the original cash terms.
                same_payment = (previous_data[:4] == data[:4] and previous_data[6:8] == data[6:8]
                                and (payments_per_year is None or prior['payments_per_year'] in {None, payments_per_year}))
                same_evidence = (verified_receipt and same_payment and
                                 (tax_character == 'unclassified' or prior['tax_character'] == tax_character))
                if sponsor_history and same_payment and prior['tax_character'] == 'unclassified' and tax_character != 'unclassified':
                    conn.execute('UPDATE dividend_declarations SET tax_character=?,source_url=?,payments_per_year=? WHERE id=?',
                                 (tax_character, str(source_url), payments_per_year or prior['payments_per_year'], prior['id']))
                elif previous_data != data and not same_evidence:
                    raise ValueError('Existing dividend declaration cannot be silently rewritten')
            else:
                conn.execute('INSERT INTO dividend_declarations(symbol,amount_per_share,ex_date,pay_date,declared_at,source_url,kind,currency,payments_per_year,tax_character) VALUES(?,?,?,?,?,?,?,?,?,?)', data)
            return self._status(conn, now)

    def _validate_issuer_source(self, symbol, parsed):
        hostname = (parsed.hostname or '').lower()
        domains = (self.issuer_domains[symbol], 'sec.gov')
        if (parsed.scheme != 'https' or parsed.username or parsed.password
                or not any(hostname == domain or hostname.endswith('.' + domain) for domain in domains)):
            raise ValueError('An HTTPS source on the reviewed issuer domain or SEC is required')

    def record_regular_rate(self, symbol, amount_per_share, payments_per_year, declared_at, source_url,
                            now=None, tax_character='unclassified', currency='USD'):
        """Store a sourced USD regular cash run-rate without inventing a payment.

        A zero rate records a sourced suspension. This table never establishes
        ex-date entitlement, creates receivables, or changes cash balances.
        """
        now, symbol = self._now(now), self._symbol(symbol)
        amount, frequency = _number(amount_per_share), _number(payments_per_year)
        declared = _stamp(declared_at)
        if amount < 0 or frequency not in {1, 2, 4, 12}:
            raise ValueError('Regular rate must be nonnegative with a valid annual frequency')
        if declared > now:
            raise ValueError('Future regular rates are not verified information')
        if currency != 'USD':
            raise ValueError('Only verified USD rates are supported')
        self._validate_issuer_source(symbol, urlparse(str(source_url)))
        if tax_character not in {'unclassified', 'dividend', 'return_of_capital', 'capital_gain'}:
            raise ValueError('Unsupported distribution tax character')
        data = (symbol, amount, int(frequency), declared.isoformat(), str(source_url), tax_character)
        with self._connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            prior = conn.execute('SELECT * FROM dividend_regular_rates WHERE symbol=? AND declared_at=?',
                                 (symbol, declared.isoformat())).fetchone()
            if prior:
                if tuple(prior[key] for key in ('symbol', 'amount_per_share', 'payments_per_year',
                                               'declared_at', 'source_url', 'tax_character')) != data:
                    raise ValueError('Existing regular rate cannot be silently rewritten')
            else:
                conn.execute('INSERT INTO dividend_regular_rates VALUES(?,?,?,?,?,?)', data)
            return self._status(conn, now)

    @staticmethod
    def _entitled(conn, declaration):
        cutoff = EASTERN.localize(datetime.combine(date.fromisoformat(declaration['ex_date']), time.min)).astimezone(UTC)
        return sum(row['quantity'] * (1 if row['side'] == 'BUY' else -1)
                   for row in conn.execute('SELECT side,quantity,traded_at FROM dividend_trades WHERE symbol=?',
                                           (declaration['symbol'],)) if _stamp(row['traded_at']) < cutoff)

    def process_payments(self, now=None):
        now = self._now(now)
        today = now.astimezone(EASTERN).date().isoformat()
        with self._connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            self._advance(conn, now)
            payments = []
            for row in conn.execute('SELECT d.* FROM dividend_declarations d LEFT JOIN dividend_payments p '
                                    'ON p.declaration_id=d.id WHERE p.declaration_id IS NULL AND d.pay_date<=? '
                                    'AND d.declared_at<=? ORDER BY d.pay_date,d.id', (today, now.isoformat())).fetchall():
                declaration = dict(row)
                quantity = self._entitled(conn, declaration)
                amount = round(quantity * declaration['amount_per_share'], 2)
                conn.execute('INSERT INTO dividend_payments VALUES(?,?,?,?,?)',
                             (declaration['id'], declaration['symbol'], quantity, amount, now.isoformat()))
                conn.execute('UPDATE dividend_meta SET cash=cash+?,dividends_received=dividends_received+? WHERE id=1',
                             (amount, amount))
                if quantity:
                    payments.append({'symbol': declaration['symbol'], 'quantity': quantity, 'amount': amount,
                                     'kind': declaration['kind'], 'pay_date': declaration['pay_date']})
            return {**self._status(conn, now), 'new_payments': payments}

    @staticmethod
    def _fund_income_rate(conn, symbol, now):
        day = now.astimezone(EASTERN).date()
        rows = conn.execute('''SELECT amount_per_share,source_url,tax_character FROM dividend_declarations
            WHERE symbol=? AND kind='regular' AND declared_at<=? AND pay_date BETWEEN ? AND ?
            AND tax_character IN ('dividend', 'unclassified') ORDER BY pay_date DESC,id DESC LIMIT 4''',
            (symbol, now.isoformat(), (day-timedelta(days=400)).isoformat(), day.isoformat())).fetchall()
        if len(rows) != 4:
            return None
        return {'amount_per_share': sum(row['amount_per_share'] for row in rows)/4,
                'payments_per_year': 4, 'source_url': rows[0]['source_url'],
                'tax_character': 'dividend' if all(row['tax_character'] == 'dividend' for row in rows) else 'unclassified'}

    def _status(self, conn, now):
        meta = dict(conn.execute('SELECT * FROM dividend_meta WHERE id=1').fetchone())
        positions, missing, unclassified, excluded = [], [], [], []
        known_annual, classified_annual = 0.0, 0.0
        for row in conn.execute('SELECT * FROM dividend_positions ORDER BY symbol'):
            position = dict(row)
            position.update(sector=self.reviewed_candidates[position['symbol']],
                            market_value=position['quantity'] * position['last_price'],
                            average_cost=position['cost_basis'] / position['quantity'],
                            mark_stale=not 0 <= (now - _stamp(position['observed_at'])).total_seconds() <= 300)
            position['unrealized_pnl'] = position['market_value'] - position['cost_basis']
            # Explicit declarations and researched regular rates share a
            # forecast basis; only declarations can create cash entitlements.
            rate = self._fund_income_rate(conn, position['symbol'], now) if self.is_fund_profile else conn.execute(
                '''SELECT amount_per_share,payments_per_year,declared_at,source_url,tax_character
                FROM (
                    SELECT amount_per_share,payments_per_year,declared_at,source_url,tax_character,
                           ex_date AS rate_order,1 AS priority
                    FROM dividend_declarations WHERE symbol=? AND kind='regular' AND declared_at<=?
                    UNION ALL
                    SELECT amount_per_share,payments_per_year,declared_at,source_url,tax_character,
                           '' AS rate_order,0 AS priority
                    FROM dividend_regular_rates WHERE symbol=? AND declared_at<=?
                ) ORDER BY declared_at DESC,priority DESC,rate_order DESC LIMIT 1''',
                (position['symbol'], now.isoformat(), position['symbol'], now.isoformat())).fetchone()
            if not rate or rate['tax_character'] == 'unclassified':
                unclassified.append(position['symbol'])
            if rate and rate['tax_character'] in {'return_of_capital', 'capital_gain'}:
                excluded.append(position['symbol'])
                position['projected_annual_dividends'] = None
            elif rate and rate['payments_per_year']:
                annual = position['quantity'] * rate['amount_per_share'] * rate['payments_per_year']
                known_annual += annual
                if rate['tax_character'] == 'dividend':
                    classified_annual += annual
                position.update(projected_annual_dividends=annual, regular_dividend_per_share=rate['amount_per_share'],
                                payments_per_year=rate['payments_per_year'], rate_source=rate['source_url'],
                                tax_character=rate['tax_character'])
            else:
                missing.append(position['symbol'])
                position['projected_annual_dividends'] = None
            positions.append(position)
        market = sum(position['market_value'] for position in positions)
        annual = None if missing or excluded else known_annual
        calendar = []
        paid_ids = {row[0] for row in conn.execute('SELECT declaration_id FROM dividend_payments')}
        today = now.astimezone(EASTERN).date().isoformat()
        receivable = 0.0
        for row in conn.execute('SELECT * FROM dividend_declarations WHERE declared_at<=? ORDER BY pay_date,id', (now.isoformat(),)):
            declaration = dict(row)
            eligible = self._entitled(conn, declaration) if today >= declaration['ex_date'] else None
            held = next((position['quantity'] for position in positions if position['symbol'] == declaration['symbol']), 0)
            if eligible is not None and declaration['id'] not in paid_ids:
                receivable += round(eligible * declaration['amount_per_share'], 2)
            declaration.update(eligible_quantity=eligible, estimated_quantity_if_held=held,
                               projected_cash_if_held=round((eligible if eligible is not None else held) * declaration['amount_per_share'], 2),
                               payment_status='paid' if declaration['id'] in paid_ids else
                               'eligible_unpaid' if eligible is not None else 'conditional_on_holding_before_ex_date')
            calendar.append(declaration)
        equity = meta['cash'] + market + receivable
        classified_received = conn.execute("SELECT coalesce(sum(p.amount),0) FROM dividend_payments p "
                                           "JOIN dividend_declarations d ON d.id=p.declaration_id WHERE d.tax_character='dividend'").fetchone()[0]
        return {
            'status': 'ready_for_review', 'paper_only': True, 'automatic_purchases': False,
            'allocation_profile': self.allocation_profile,
            'rotation_policy': {
                'enabled': not self.is_fund_profile and bool(getattr(self.config, 'DIVIDEND_ROTATION_ENABLED', True)),
                'minimum_hold_days': max(30, int(getattr(self.config, 'DIVIDEND_ROTATION_MIN_HOLD_DAYS', 30))),
                'cooldown_days': max(30, int(getattr(self.config, 'DIVIDEND_ROTATION_COOLDOWN_DAYS', 30))),
                'maximum_per_calendar_month': 1,
                'minimum_coverage_improvement': float(getattr(self.config, 'DIVIDEND_ROTATION_MIN_COVERAGE_IMPROVEMENT', .25)),
                'minimum_annual_income_improvement_pct': float(getattr(self.config, 'DIVIDEND_ROTATION_MIN_ANNUAL_INCOME_IMPROVEMENT_PCT', .05)),
                'alternatives': [] if self.is_fund_profile else list(ROTATION_CANDIDATES), 'provisional': True},
            'rotation_history': [{**dict(row), 'evidence': json.loads(row['evidence_json'])}
                                 for row in conn.execute('SELECT * FROM dividend_rotations ORDER BY rotated_at DESC LIMIT 20')],
            'as_of': now.isoformat(), 'initial_capital': self.policy['capital'],
            'cash': meta['cash'], 'market_value': market, 'equity': equity,
            'realized_pnl': meta['realized_pnl'], 'unrealized_pnl': sum(position['unrealized_pnl'] for position in positions),
            'dividends_received': meta['dividends_received'], 'total_pnl': equity - self.policy['capital'],
            'cash_distributions_received': meta['dividends_received'],
            'classified_dividend_income': classified_received, 'dividend_receivable': receivable,
            'cash_distribution_basis': 'Cash distributions may include unclassified income or return of capital; classified dividend income is reported separately',
            'positions': positions, 'stale_symbols': [position['symbol'] for position in positions if position['mark_stale']],
            'goal_monthly': self.goal_monthly,
            'required_annual_yield_pct': self.goal_monthly * 12 / self.policy['capital'] * 100,
            'projected_annual_dividends': annual, 'projected_monthly_dividends': None if annual is None else annual / 12,
            'projected_annual_regular_cash': annual, 'projected_monthly_regular_cash': None if annual is None else annual / 12,
            'classified_projected_annual_dividend_income': classified_annual,
            'known_annual_dividends': known_annual, 'missing_rate_symbols': missing,
            'missing_classification_symbols': unclassified, 'excluded_income_symbols': excluded,
            'projection_complete': not missing and not excluded,
            'projection_basis': ('Last four regular quarterly fund distributions; gross before tax, with known return of capital and capital gains excluded'
                                 if self.is_fund_profile else
                                 'Last declared regular USD cash distribution annualized; gross before taxes, not guaranteed receipts or final tax-classified dividend income; known return of capital and capital gains excluded'),
            'uncertain_projected_months': ['Undeclared future payments and eligibility are not confirmed'],
            'payment_calendar': calendar,
            'allocation_weights': dict(self.target_weights),
            'candidate_universe': [{'symbol': symbol, 'sector': sector,
                                    'allocation_role': 'initial' if symbol in self.target_weights else 'replacement'}
                                   for symbol, sector in self.reviewed_candidates.items()],
            'allocation_plan': [{'symbol': symbol, 'sector': sector, 'weight_pct': self.target_weights[symbol] * 100,
                                 'budget': self.policy['capital'] * self.target_weights[symbol],
                                 'next_step': ('Verify fund listing, expense ratio, regular distributions and current price'
                                               if self.is_fund_profile else
                                               'Review issuer coverage and verify price, regular dividend and payment dates before paper purchase')}
                                for symbol, sector in self.candidates.items()],
            'yield_scenarios': [{'annual_yield_pct': rate, 'annual_income': self.policy['capital'] * rate / 100,
                                 'monthly_average': self.policy['capital'] * rate / 1200,
                                 'capital_needed_for_goal': self.goal_monthly * 1200 / rate, 'illustrative': True}
                                for rate in (4, 6, 8, 12)],
            'cost_assumption': '5 bps each side; paper fills, no brokerage orders',
            'limits': dict(self.policy),
        }

    def status(self, now=None):
        with self._connection() as conn:
            return self._status(conn, self._now(now))
