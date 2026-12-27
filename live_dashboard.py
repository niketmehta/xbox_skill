"""Read-only paper valuations and observed chart history, separate from ledgers."""

from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

from config import Config


ET = ZoneInfo('America/New_York')


def _stamp(value):
    value = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError('A timezone-aware observation is required')
    return value.astimezone(timezone.utc)


def read_paper_books(config=None, now=None):
    """SELECT only; never initialize a missing book, trade, or update a pause."""
    config, now = config or Config(), now or datetime.now(timezone.utc)
    books = {}
    for book, key in [('trading', 'SWING_CAMPAIGN_DB_PATH'), ('dividend', 'DIVIDEND_PORTFOLIO_DB_PATH')]:
        path = Path(getattr(config, key))
        try:
            if not path.is_file():
                raise ValueError('Active paper ledger unavailable')
            with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=2)) as conn:
                conn.row_factory = sqlite3.Row
                table = 'campaign_meta' if book == 'trading' else 'dividend_meta'
                meta = dict(conn.execute('SELECT * FROM '+table+' WHERE id=1').fetchone())
                policy = json.loads(meta['policy_json'])
                rows = conn.execute('SELECT * FROM campaign_trades WHERE exit_time IS NULL' if book == 'trading'
                                    else 'SELECT * FROM dividend_positions').fetchall()
                positions = [dict(row) for row in rows]
                receivable = 0.0
                if book == 'dividend':
                    from dividend_portfolio import DividendPortfolio
                    today = now.astimezone(ET).date().isoformat()
                    for row in conn.execute('SELECT d.* FROM dividend_declarations d '
                                            'LEFT JOIN dividend_payments p ON d.id=p.declaration_id '
                                            'WHERE p.declaration_id IS NULL AND d.ex_date<=? AND d.declared_at<=?',
                                            (today, now.isoformat())):
                        receivable += round(DividendPortfolio._entitled(conn, row)*row['amount_per_share'], 2)
                equity = meta['cash'] + receivable + sum(row['quantity']*row['last_price'] for row in positions)
                books[book] = {'initial_capital': policy['capital'], 'cash': meta['cash'], 'equity': equity,
                    'ledger_equity': equity, 'total_pnl': equity-policy['capital'], 'positions': positions,
                    'positions_count': len(positions), 'receivable': receivable,
                    'start_date': policy.get('start_date') or getattr(config, 'DIVIDEND_PORTFOLIO_START_DATE'),
                    'ledger_path': str(path.resolve()), 'available': True}
        except (sqlite3.Error, ValueError, TypeError, KeyError, OSError):
            books[book] = {'available': False, 'error': 'Active paper ledger unavailable', 'positions': [],
                           'positions_count': None, 'equity': None, 'cash': None, 'total_pnl': None,
                           'initial_capital': None, 'start_date': None, 'ledger_path': str(path.resolve())}
    return books


def _generation(books):
    identity = {book: [state['ledger_path'], state.get('start_date'), state.get('initial_capital')]
                for book, state in books.items()}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


class LiveDashboardService:
    def __init__(self, config=None, provider=None, session=None, clock=None, db_path=None):
        self.config = config or Config()
        self.provider, self.session = provider, session
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.path = Path(db_path or self.config.LIVE_DASHBOARD_DB_PATH)
        self._market_cache, self._market_cache_at = None, None

    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=3)
        conn.row_factory = sqlite3.Row
        return conn

    def _init(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.executescript('CREATE TABLE IF NOT EXISTS live_cache '
                '(generation TEXT PRIMARY KEY,payload TEXT NOT NULL);'
                'CREATE TABLE IF NOT EXISTS live_history '
                '(id INTEGER PRIMARY KEY,generation TEXT NOT NULL,observed_at TEXT NOT NULL,'
                'trading_equity REAL,dividend_equity REAL,combined_equity REAL,marks_stale INTEGER NOT NULL);'
                'CREATE INDEX IF NOT EXISTS live_history_generation ON live_history(generation,observed_at);')

    def _market(self, now):
        if self._market_cache_at and 0 <= (now-self._market_cache_at).total_seconds() < 900:
            result = dict(self._market_cache)
            opened, closed = result.get('open_at'), result.get('close_at')
            result['is_open'] = bool(opened and closed and _stamp(opened) <= now < _stamp(closed))
            if result.get('verified'):
                result['status'] = 'open' if result['is_open'] else 'closed'
            return result
        result = {'is_open': False, 'session_date': now.astimezone(ET).date().isoformat(),
                  'status': 'unknown', 'verified': False}
        try:
            import requests
            from urllib.parse import urlsplit
            if self.session is None:
                self.session = requests.Session()
            base = str(self.config.ALPACA_BASE_URL).rstrip('/')
            parsed = urlsplit(base)
            if (parsed.scheme != 'https' or parsed.username or parsed.password or parsed.port not in {None, 443}
                    or parsed.hostname not in {'paper-api.alpaca.markets', 'api.alpaca.markets'}
                    or parsed.path not in {'', '/'} or parsed.query or parsed.fragment):
                raise ValueError('Unrecognized calendar host')
            if not self.config.ALPACA_API_KEY or not self.config.ALPACA_SECRET_KEY:
                raise ValueError('Calendar access is not configured')
            response = self.session.get(base+'/v2/calendar',
                params={'start': result['session_date'], 'end': (now.astimezone(ET).date()+timedelta(days=9)).isoformat()},
                headers={'APCA-API-KEY-ID': self.config.ALPACA_API_KEY,
                         'APCA-API-SECRET-KEY': self.config.ALPACA_SECRET_KEY}, timeout=(3, 5), allow_redirects=False)
            response.raise_for_status()
            rows = response.json()
            if not isinstance(rows, list):
                raise ValueError('Calendar unavailable')
            result.update(status='closed', verified=True, source='Alpaca exchange calendar')
            for row in rows:
                day = row['date']
                opened = datetime.fromisoformat(day+'T'+row['open']).replace(tzinfo=ET).astimezone(timezone.utc)
                closed = datetime.fromisoformat(day+'T'+row['close']).replace(tzinfo=ET).astimezone(timezone.utc)
                if day == result['session_date']:
                    result.update(open_at=opened.isoformat(), close_at=closed.isoformat(),
                                  is_open=opened <= now < closed)
                    result['status'] = 'open' if result['is_open'] else 'closed'
                if opened > now and 'next_open' not in result:
                    result['next_open'] = opened.isoformat()
        except Exception:
            from market_calendar import MarketCalendar
            result = {'is_open': False, 'session_date': now.astimezone(ET).date().isoformat(),
                      'status': 'unknown', 'verified': False}
            if not MarketCalendar()._fallback_is_trading_day(now.astimezone(ET).date()):
                result.update(status='closed', source='Local closed-day calendar')
            result['reason'] = 'Exact exchange times unavailable' if result['status'] == 'unknown' else None
        self._market_cache, self._market_cache_at = dict(result), now
        return result

    @staticmethod
    def _quote_rows(raw, now=None):
        from data_provider import MarketDataProvider
        rows = []
        for symbol, quote in raw.items():
            quote = MarketDataProvider._cached_quote_quality(quote, now=now)
            rows.append({**quote, 'symbol': symbol, 'price': quote.get('current_price'),
                         'change_pct': quote.get('change_percent')})
        return rows

    @staticmethod
    def _value(books, quotes, now):
        lookup = {row['symbol']: row for row in quotes}
        result = {}
        for book, state in books.items():
            state = dict(state)
            value, stale, observations = state.get('cash'), [], []
            if state['available']:
                value += state.get('receivable', 0)
                for held in state['positions']:
                    quote = lookup.get(held['symbol']) or {}
                    price, observed = held['last_price'], held.get('observed_at')
                    try:
                        proposed = float(quote.get('price'))
                        if (math.isfinite(proposed) and proposed > 0 and quote.get('observed_at')
                                and _stamp(quote['observed_at']) <= now
                                and (not observed or _stamp(quote['observed_at']) >= _stamp(observed))):
                            price, observed = proposed, quote['observed_at']
                    except (ValueError, TypeError, OverflowError):
                        pass
                    value += held['quantity']*price
                    try:
                        if not 0 <= (now-_stamp(observed)).total_seconds() <= 300:
                            stale.append(held['symbol'])
                        observations.append(observed)
                    except (ValueError, TypeError):
                        stale.append(held['symbol'])
                state.update(equity=value, total_pnl=value-state['initial_capital'])
            state.update(observed_at=min(observations) if observations else now.isoformat(),
                         marks_stale=bool(stale), stale_symbols=stale, valuation_basis='Indicative paper valuation; no ledger changes')
            state.pop('positions', None)
            state.pop('ledger_path', None)
            result[book] = state
        return result

    def collect(self):
        now = self.clock()
        books = read_paper_books(self.config, now)
        symbols = list(getattr(self.config, 'LIVE_DASHBOARD_SYMBOLS', ['SPY', 'QQQ', 'NVDA', 'AAPL']))
        symbols += [row['symbol'] for state in books.values() for row in state['positions']]
        if self.provider is None:
            from data_provider import MarketDataProvider
            self.provider = MarketDataProvider()
        raw = self.provider.get_live_quotes(symbols)
        if not raw:
            previous = self.status()
            raw = {row['symbol']: row for row in previous.get('quotes', [])}
        market = self._market(self.clock())
        now = self.clock()
        quotes = self._quote_rows(raw, now)
        books = read_paper_books(self.config, now)
        portfolios = self._value(books, quotes, now)
        payload = {'enabled': True, 'as_of': now.isoformat(), 'market': market,
                   'refresh_seconds': max(10, self.config.LIVE_DASHBOARD_SCAN_SECONDS),
                   'portfolios': portfolios, 'quotes': quotes,
                   'feed_basis': 'Configured Alpaca market-data feed; IEX covers one exchange.',
                   'paper_only': True}
        values = [portfolios[key]['equity'] for key in ['trading', 'dividend']]
        combined = sum(values) if all(value is not None for value in values) else None
        generation = _generation(books)
        self._init()
        with closing(self._connect()) as conn, conn:
            conn.execute('INSERT OR REPLACE INTO live_cache VALUES(?,?)',
                         (generation, json.dumps(payload, default=str, allow_nan=False)))
            last = conn.execute('SELECT * FROM live_history WHERE generation=? ORDER BY id DESC LIMIT 1',
                                (generation,)).fetchone()
            changed = not last or list(values) != [last['trading_equity'], last['dividend_equity']]
            due = not last or (now-_stamp(last['observed_at'])).total_seconds() >= 60
            if due and (changed or payload['market']['is_open']):
                conn.execute('INSERT INTO live_history(generation,observed_at,trading_equity,dividend_equity,combined_equity,marks_stale) '
                             'VALUES(?,?,?,?,?,?)', (generation, now.isoformat(), *values, combined,
                                                  any(state['marks_stale'] for state in portfolios.values())))
            conn.execute('DELETE FROM live_history WHERE observed_at<?', ((now-timedelta(days=370)).isoformat(),))
            conn.execute('DELETE FROM live_cache WHERE generation<>?', (generation,))
        return self.status()

    def status(self, window='ALL'):
        now = self.clock()
        books = read_paper_books(self.config, now)
        generation = _generation(books)
        payload = {'enabled': bool(getattr(self.config, 'LIVE_DASHBOARD_ENABLED', True)), 'as_of': now.isoformat(),
                   'refresh_seconds': max(10, self.config.LIVE_DASHBOARD_SCAN_SECONDS), 'paper_only': True,
                   'portfolios': self._value(books, [], now), 'quotes': [],
                   'market': {'status': 'unknown', 'is_open': False}, 'reason': 'Waiting for the live value worker'}
        points, sampled = [], False
        window = window if window in {'1D', '1W', 'ALL'} else 'ALL'
        if self.path.is_file():
            try:
                with closing(sqlite3.connect(self.path.resolve().as_uri()+'?mode=ro', uri=True, timeout=2)) as conn:
                    conn.row_factory = sqlite3.Row
                    cached = conn.execute('SELECT payload FROM live_cache WHERE generation=?', (generation,)).fetchone()
                    cached_payload = json.loads(cached[0]) if cached else None
                    if cached_payload and _stamp(cached_payload['as_of']) <= now:
                        payload = cached_payload
                        payload['quotes'] = self._quote_rows({row['symbol']: row for row in payload.get('quotes', [])}, now)
                        payload['portfolios'] = self._value(books, payload['quotes'], now)
                        market = payload.get('market') or {}
                        if market.get('verified'):
                            market['is_open'] = bool(market.get('open_at') and market.get('close_at')
                                and _stamp(market['open_at']) <= now < _stamp(market['close_at']))
                            market['status'] = 'open' if market['is_open'] else 'closed'
                        payload['worker_stale'] = (now-_stamp(payload['as_of'])).total_seconds() > 120
                        if payload['worker_stale']:
                            market.update(status='unknown', is_open=False, reason='Live value worker has not refreshed recently')
                        payload['market'] = market
                    since = (now-timedelta(days=1 if window == '1D' else 7 if window == '1W' else 370)).isoformat()
                    counts = conn.execute('SELECT COUNT(*),MIN(id),MAX(id) FROM live_history WHERE generation=? AND observed_at>=? AND observed_at<=?',
                                          (generation, since, now.isoformat())).fetchone()
                    stride = max(1, math.ceil(counts[0]/1498))
                    sampled = stride > 1
                    points = [dict(row) for row in conn.execute('SELECT observed_at,trading_equity,dividend_equity,combined_equity,marks_stale '
                        'FROM live_history WHERE generation=? AND observed_at>=? AND observed_at<=? AND ((id-?)%?=0 OR id=?) ORDER BY observed_at',
                        (generation, since, now.isoformat(), counts[1] or 0, stride, counts[2] or 0))]
            except (sqlite3.Error, ValueError, TypeError, KeyError, OverflowError):
                payload['reason'] = 'Live cache unavailable; showing saved ledger values'
        payload['history'] = {'points': points, 'range': window, 'sampled': sampled,
                             'basis': 'Observed paper valuation snapshots only; no invented history'}
        return payload
