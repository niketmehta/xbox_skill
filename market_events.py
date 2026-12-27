"""Bounded public/existing-access event ingestion, independent of trading/orders.

Polling is not a real-time wire or comprehensive corporate-news coverage. News
timestamps identify publication; future calendar dates identify scheduled events.
No article body, filing link, redirect or arbitrary configured URL is fetched.
"""

from contextlib import closing
import csv
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import hashlib
import html
import ipaddress
from io import StringIO
import json
from pathlib import Path
import re
import sqlite3
import threading
import time
from urllib.parse import urlsplit, urlunsplit
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

import requests


UTC = timezone.utc
ET_ZONE = ZoneInfo('America/New_York')
_SYMBOL = re.compile(r'^[A-Z][A-Z0-9.\-]{0,9}$')
_SOURCE = re.compile(r'^[a-z][a-z0-9_]{0,39}$')
_SOURCES = ('alpaca_news', 'issuer_ir', 'sec', 'fed', 'bls', 'earnings')
_OFFICIAL = {'sec': {'www.sec.gov', 'data.sec.gov'},
             'fed': {'www.federalreserve.gov', 'federalreserve.gov'},
             'bls': {'www.bls.gov', 'bls.gov'},
             'issuer_ir': {'nvidianews.nvidia.com', 'www.apple.com'}}
ISSUER_FEEDS = {'NVDA': 'https://nvidianews.nvidia.com/cats/press_release.xml',
                'AAPL': 'https://www.apple.com/newsroom/rss-feed.rss'}
ALPACA_NEWS = 'https://data.alpaca.markets/v1beta1/news'
SEC_TICKERS = 'https://www.sec.gov/files/company_tickers.json'
FED_RSS = 'https://www.federalreserve.gov/feeds/press_monetary.xml'
FED_CALENDAR = 'https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm'
BLS_ICS = 'https://www.bls.gov/schedule/news_release/bls.ics'
AV_CALENDAR = 'https://www.alphavantage.co/query'
YAHOO_CALENDAR = 'https://query1.finance.yahoo.com/v10/finance/quoteSummary/'
_FETCH_HOSTS = {'data.alpaca.markets', 'www.sec.gov', 'data.sec.gov',
                'www.federalreserve.gov', 'www.bls.gov',
                'www.alphavantage.co', 'query1.finance.yahoo.com',
                'nvidianews.nvidia.com', 'www.apple.com'}


def _stamp(value):
    try:
        result = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace('Z', '+00:00'))
        if result.tzinfo is None or result.utcoffset() is None:
            raise ValueError('Timezone missing')
        return result.astimezone(UTC)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('A timezone-aware event timestamp is required') from error


def _text(value, limit):
    return ' '.join(re.sub(r'<[^>]*>', ' ', html.unescape(str(value or ''))).split())[:limit]


def _symbols(values):
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, (list, tuple, set)):
        raise ValueError('Event symbols must be a list')
    result = []
    for value in values:
        symbol = str(value).strip().upper()
        if not _SYMBOL.fullmatch(symbol):
            raise ValueError('Invalid event symbol')
        if symbol not in result:
            result.append(symbol)
    return result[:40]


def _url(value):
    try:
        parsed = urlsplit(str(value))
        host = parsed.hostname or ''
        try:
            ipaddress.ip_address(host)
            is_ip = True
        except ValueError:
            is_ip = False
        if (parsed.scheme != 'https' or parsed.username or parsed.password or parsed.port not in (None, 443)
                or not host or '.' not in host or is_ip
                or host.endswith(('.local', '.internal', '.localhost'))):
            raise ValueError('Invalid source URL')
        # Query strings may carry tracking or access tokens and are unnecessary
        # for stable article identity. Only the public canonical path is stored.
        result = urlunsplit(('https', host.lower(), parsed.path or '/', '', ''))
        if len(result) > 1800:
            raise ValueError('Publisher URL is oversized')
        return result
    except (TypeError, ValueError) as error:
        raise ValueError('A public HTTPS source URL is required') from error


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False)


class MarketEventStore:
    """Durable normalized evidence and explicit source coverage; no fetches."""

    def __init__(self, db_path, clock=None):
        self.db_path = Path(db_path)
        self.clock = clock or (lambda: datetime.now(UTC))
        with closing(self._connect()) as conn, conn:
            conn.executescript('''
                CREATE TABLE IF NOT EXISTS market_events (
                    id TEXT PRIMARY KEY, category TEXT NOT NULL, source TEXT NOT NULL,
                    source_id TEXT NOT NULL, source_url TEXT NOT NULL,
                    published_at TEXT, event_at TEXT, fetched_at TEXT NOT NULL,
                    data_json TEXT NOT NULL,event_type TEXT NOT NULL DEFAULT '',
                    UNIQUE(category,source,source_id));
                CREATE INDEX IF NOT EXISTS market_event_dates ON market_events(category,published_at,event_at);
                CREATE INDEX IF NOT EXISTS market_calendar_dates ON market_events(category,event_at);
                CREATE INDEX IF NOT EXISTS market_event_url ON market_events(category,source,source_url);
                CREATE TABLE IF NOT EXISTS market_event_symbols (
                    event_id TEXT NOT NULL REFERENCES market_events(id) ON DELETE CASCADE,
                    symbol TEXT NOT NULL,PRIMARY KEY(event_id,symbol));
                CREATE INDEX IF NOT EXISTS market_event_symbol_lookup ON market_event_symbols(symbol,event_id);
                CREATE TABLE IF NOT EXISTS market_event_schema (migration TEXT PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS market_event_health (
                    source TEXT PRIMARY KEY,data_json TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS market_event_cache (
                    cache_key TEXT PRIMARY KEY,updated_at TEXT NOT NULL,data_json TEXT NOT NULL);
            ''')
            columns = {row['name'] for row in conn.execute('PRAGMA table_info(market_events)')}
            migrated = conn.execute("SELECT 1 FROM market_event_schema WHERE migration='symbol_index_v1'").fetchone()
            if 'event_type' not in columns or not migrated:
                conn.execute('BEGIN IMMEDIATE')
                # Another process can finish this migration while this caller
                # waits for the write lock. The marker and rows commit together.
                columns = {row['name'] for row in conn.execute('PRAGMA table_info(market_events)')}
                if 'event_type' not in columns:
                    conn.execute("ALTER TABLE market_events ADD COLUMN event_type TEXT NOT NULL DEFAULT ''")
                conn.execute('CREATE INDEX IF NOT EXISTS market_event_kind ON market_events(category,event_type,event_at)')
                if not conn.execute("SELECT 1 FROM market_event_schema WHERE migration='symbol_index_v1'").fetchone():
                    for row in conn.execute('SELECT id,data_json FROM market_events'):
                        values = json.loads(row['data_json'])
                        names = _symbols(values.get('symbols', [])) or ['*']
                        conn.executemany('INSERT OR IGNORE INTO market_event_symbols VALUES(?,?)',
                                         [(row['id'], symbol) for symbol in names])
                        conn.execute('UPDATE market_events SET event_type=? WHERE id=?',
                                     (values.get('event_type') or values.get('kind') or '', row['id']))
                    conn.execute("INSERT INTO market_event_schema VALUES('symbol_index_v1')")

    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA foreign_keys=ON')
        return conn

    def _now(self):
        return _stamp(self.clock())

    def _normalize(self, raw, category):
        if not isinstance(raw, dict):
            raise ValueError('An event object is required')
        now = self._now()
        source = str(raw.get('source', ''))
        if not _SOURCE.fullmatch(source):
            raise ValueError('Invalid event source')
        url = _url(raw.get('source_url'))
        symbols = _symbols(raw.get('symbols', [raw['symbol']] if raw.get('symbol') else []))
        fetched = _stamp(raw.get('fetched_at', now))
        if fetched > now:
            raise ValueError('Event retrieval timestamp is in the future')
        published = _stamp(raw['published_at']) if raw.get('published_at') else None
        updated_value = raw.get('updated_at') or published
        updated = _stamp(updated_value) if updated_value else None
        status = raw.get('status', 'scheduled' if category == 'calendar' else 'published')
        if (published and published > now or updated and updated > now
                or published and updated and updated < published):
            raise ValueError('Publication/update timestamp is invalid or future-dated')
        informational = (source == 'issuer_ir' and raw.get('verification') == 'official'
                         and status == 'informational' and updated is not None)
        if category == 'news' and published is None and not informational:
            raise ValueError('Published events need a publication timestamp')
        kind = _text(raw.get('event_type') or raw.get('kind') or 'company_news', 60)
        if not re.fullmatch(r'[a-z][a-z0-9_]{0,59}', kind):
            raise ValueError('Invalid event type')
        allowed = {'scheduled', 'unknown', 'cancelled'} if category == 'calendar' else {'published', 'retracted', 'informational'}
        if status not in allowed:
            raise ValueError('Invalid event status')
        event_at = _stamp(raw['event_at']) if raw.get('event_at') else None
        if category == 'calendar' and status == 'scheduled' and event_at is None:
            raise ValueError('A scheduled event needs its event date')
        verification = raw.get('verification', 'reported')
        if verification not in {'official', 'reported'}:
            raise ValueError('Invalid source verification')
        if verification == 'official' and urlsplit(url).hostname not in _OFFICIAL.get(source, set()):
            raise ValueError('Official verification requires the known official source host')
        identity = _text(raw.get('source_id') or raw.get('id') or url, 240)
        if not identity:
            raise ValueError('An event identity is required')
        stable_id = source + ':' + hashlib.sha256((category + ':' + identity).encode()).hexdigest()[:32]
        metadata = raw.get('metadata') or {}
        if not isinstance(metadata, dict) or len(_json(metadata)) > 5000:
            raise ValueError('Event metadata is invalid or oversized')
        headline = _text(raw.get('headline'), 300)
        if not headline:
            raise ValueError('An event headline is required')
        precision = 'date' if raw.get('date_precision') == 'date' or raw.get('time_precision') == 'date' else 'datetime'
        event_date = (raw.get('event_date') or metadata.get('event_date') or
                      (event_at.astimezone(ET_ZONE).date().isoformat() if event_at else None))
        if event_date:
            event_date = date.fromisoformat(str(event_date)).isoformat()
            metadata = {**metadata, 'event_date': event_date}
        return dict(id=stable_id, source=source, source_id=identity, source_url=url,
                    symbols=symbols, symbol=symbols[0] if len(symbols) == 1 else None,
                    event_type=kind, kind=kind, headline=headline,
                    summary=_text(raw.get('summary'), 700),
                    published_at=published.isoformat() if published else None,
                    updated_at=updated.isoformat() if updated else None,
                    event_at=event_at.isoformat() if event_at else None,
                    fetched_at=fetched.isoformat(), verification=verification, status=status,
                    date_precision=precision, time_precision=('unknown' if category == 'news' and published is None else
                                                             'date' if precision == 'date' else 'instant'),
                    event_date=event_date,
                    reason=_text(raw.get('reason'), 240), metadata=metadata)

    def _upsert(self, items, category):
        if not isinstance(items, (list, tuple)) or len(items) > 10000:
            raise ValueError('A bounded event list is required')
        normalized = [self._normalize(item, category) for item in items]
        inserted, updated, ignored = 0, 0, 0
        with closing(self._connect()) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            for row in normalized:
                # A source may change its identifier when updating the same
                # article. Retain the original durable event identity by URL.
                if category == 'calendar':
                    existing = conn.execute('SELECT * FROM market_events WHERE category=? AND source=? AND source_id=?',
                                            (category, row['source'], row['source_id'])).fetchone()
                else:
                    existing = conn.execute('SELECT * FROM market_events WHERE category=? AND source=? '
                                            'AND (source_id=? OR source_url=?) ORDER BY fetched_at DESC LIMIT 1',
                                            (category, row['source'], row['source_id'], row['source_url'])).fetchone()
                if existing:
                    old = json.loads(existing['data_json'])
                    if (row['fetched_at'] < old['fetched_at'] or
                            old.get('updated_at') and row.get('updated_at') and row['updated_at'] < old['updated_at']):
                        ignored += 1
                        continue
                    row['id'] = old['id']
                    # Original publication time cannot be moved forward by a
                    # revised headline, making old news appear newly published.
                    if old.get('published_at') and row.get('published_at'):
                        row['published_at'] = min(old['published_at'], row['published_at'])
                    elif old.get('published_at') and not row.get('published_at'):
                        row['published_at'] = old['published_at']
                        row['time_precision'] = old.get('time_precision', 'instant')
                        if row['status'] == 'informational':
                            row['status'] = old['status']
                    conn.execute('UPDATE market_events SET source_id=?,source_url=?,published_at=?,event_at=?,'
                                 'fetched_at=?,data_json=?,event_type=? WHERE id=?',
                                 (row['source_id'], row['source_url'], row['published_at'], row['event_at'],
                                  row['fetched_at'], _json(row), row['event_type'], row['id']))
                    updated += 1
                else:
                    conn.execute('INSERT INTO market_events '
                                 '(id,category,source,source_id,source_url,published_at,event_at,fetched_at,data_json,event_type) '
                                 'VALUES(?,?,?,?,?,?,?,?,?,?)',
                                 (row['id'], category, row['source'], row['source_id'], row['source_url'],
                                  row['published_at'], row['event_at'], row['fetched_at'], _json(row), row['event_type']))
                    inserted += 1
                conn.execute('DELETE FROM market_event_symbols WHERE event_id=?', (row['id'],))
                conn.executemany('INSERT INTO market_event_symbols VALUES(?,?)',
                                 [(row['id'], symbol) for symbol in row['symbols'] or ['*']])
        return {'inserted': inserted, 'updated': updated, 'ignored': ignored}

    def upsert_events(self, events):
        return self._upsert(events, 'news')

    def upsert_calendar(self, items):
        return self._upsert(items, 'calendar')

    def _read(self, category, symbol, now, limit, kind=None, max_age_hours=None):
        now = _stamp(now or self.clock())
        requested = _symbols([symbol])[0] if symbol else None
        limit = max(1, min(10000, int(limit)))
        conditions, values = ['category=?', 'fetched_at<=?', '(published_at IS NULL OR published_at<=?)'], [category, now.isoformat(), now.isoformat()]
        if requested:
            conditions.append("id IN (SELECT event_id FROM market_event_symbols WHERE symbol IN (?, '*'))")
            values.append(requested)
        if kind:
            conditions.append('event_type=?')
            values.append(kind)
        if max_age_hours is not None:
            conditions.append('(published_at IS NULL OR published_at>=?)')
            values.append((now-timedelta(hours=max(0, float(max_age_hours)))).isoformat())
        with closing(self._connect()) as conn:
            rows = conn.execute('SELECT data_json FROM market_events WHERE '+' AND '.join(conditions)+
                                ' ORDER BY COALESCE(event_at,published_at) DESC LIMIT ?', values+[limit]).fetchall()
        result = []
        for raw in rows:
            row = json.loads(raw[0])
            if requested and row['symbols'] and requested not in row['symbols']:
                continue
            if kind and row['event_type'] != kind:
                continue
            if _stamp(row['fetched_at']) > now or row['published_at'] and _stamp(row['published_at']) > now:
                continue
            age = (now - _stamp(row['published_at'] or row['fetched_at'])).total_seconds() / 3600
            if max_age_hours is not None and age > max(0, float(max_age_hours)):
                continue
            row['is_stale'] = (now - _stamp(row['fetched_at'])).total_seconds() > (86400 if category == 'calendar' else 3600)
            row['publication_age_hours'] = round(age, 3) if row['published_at'] else None
            result.append(row)
            if len(result) >= limit:
                break
        return result

    def events(self, symbol=None, now=None, limit=100, max_age_hours=None):
        return self._read('news', symbol, now, limit, max_age_hours=max_age_hours)

    def calendar(self, symbol=None, kind=None, now=None, limit=100):
        return self._read('calendar', symbol, now, limit, kind=kind)

    def set_health(self, source, state):
        if source not in _SOURCES or not isinstance(state, dict):
            raise ValueError('Invalid source health')
        # Explicit allowlist prevents exception payloads, API keys and headers
        # from becoming durable health fields or public dashboard responses.
        allowed = {'status', 'reason', 'last_attempt_at', 'last_success_at', 'covered_symbols',
                   'uncovered_symbols', 'items', 'rejected', 'truncated', 'provider', 'interval_seconds'}
        clean = {key: value for key, value in state.items() if key in allowed}
        if clean.get('status') not in {'available', 'partial', 'unavailable', 'not_configured', 'disabled', 'unknown'}:
            raise ValueError('Invalid source health status')
        for key in ('last_attempt_at', 'last_success_at'):
            if clean.get(key):
                clean[key] = _stamp(clean[key]).isoformat()
        clean['reason'] = _text(clean.get('reason'), 300)
        for key in ('covered_symbols', 'uncovered_symbols'):
            if key in clean:
                clean[key] = _symbols(clean[key])
        with closing(self._connect()) as conn, conn:
            conn.execute('INSERT OR REPLACE INTO market_event_health VALUES(?,?)', (source, _json(clean)))

    def health(self):
        now = self._now()
        with closing(self._connect()) as conn:
            rows = conn.execute('SELECT source,data_json FROM market_event_health').fetchall()
        sources = {row[0]: json.loads(row[1]) for row in rows}
        for source in _SOURCES:
            state = sources.setdefault(source, {'status': 'unknown', 'reason': 'No source check recorded'})
            last = state.get('last_success_at')
            state['age_seconds'] = max(0, (now - _stamp(last)).total_seconds()) if last else None
            ttl = max(300, float(state.get('interval_seconds', 3600)) * 3)
            state['is_stale'] = last is None or state['age_seconds'] > ttl
        return {'as_of': now.isoformat(), 'sources': sources,
                'coverage': 'Bounded polling; source availability does not guarantee complete or real-time coverage'}

    def cache_get(self, key, max_age_seconds):
        with closing(self._connect()) as conn:
            row = conn.execute('SELECT updated_at,data_json FROM market_event_cache WHERE cache_key=?', (key,)).fetchone()
        if row and 0 <= (self._now() - _stamp(row[0])).total_seconds() <= max_age_seconds:
            return json.loads(row[1])
        return None

    def cache_set(self, key, value):
        with closing(self._connect()) as conn, conn:
            conn.execute('INSERT OR REPLACE INTO market_event_cache VALUES(?,?,?)',
                         (str(key)[:100], self._now().isoformat(), _json(value)))

    def prune(self, now=None, limit=5000):
        """Bound each cleanup batch; never touch financial or learning tables.

        A backlog returns ``more=True`` so the provider retries on its next
        cycle instead of waiting another day. Future calendar dates survive.
        """
        now = _stamp(now or self.clock())
        limit = max(1, min(20000, int(limit)))
        cut14 = (now-timedelta(days=14)).isoformat()
        cut30 = (now-timedelta(days=30)).isoformat()
        cut7 = (now-timedelta(days=7)).isoformat()
        removed, more = {}, False
        with closing(self._connect()) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            tasks = [
                ('news', 'market_events', "category='news' AND (published_at<? OR "
                 '(published_at IS NULL AND fetched_at<?))', (cut14, cut14)),
                ('calendar', 'market_events', "category='calendar' AND "
                 '((event_at IS NOT NULL AND event_at<?) OR (event_at IS NULL AND fetched_at<?))', (cut30, cut7)),
                ('cache', 'market_event_cache', 'updated_at<?', (cut30,)),
            ]
            if 'event_risk_evaluations' in tables:
                columns = {row['name'] for row in conn.execute('PRAGMA table_info(event_risk_evaluations)')}
                if 'evaluated_at' in columns:
                    conn.execute('CREATE INDEX IF NOT EXISTS event_risk_evaluation_retention '
                                 'ON event_risk_evaluations(evaluated_at)')
                    tasks.append(('risk_evaluations', 'event_risk_evaluations', 'evaluated_at<?', (cut14,)))
            if 'event_risk_outbox' in tables:
                columns = {row['name'] for row in conn.execute('PRAGMA table_info(event_risk_outbox)')}
                if {'delivered_at', 'expires_at'}.issubset(columns):
                    tasks.append(('risk_outbox', 'event_risk_outbox',
                                  '(delivered_at IS NOT NULL AND delivered_at<?) OR expires_at<?', (cut30, cut30)))
            for name, table, condition, values in tasks:
                # All identifiers are constants above; parameters contain only
                # timestamps and the batch size, never external SQL fragments.
                count = conn.execute('DELETE FROM '+table+' WHERE rowid IN '
                                     '(SELECT rowid FROM '+table+' WHERE '+condition+' LIMIT ?)',
                                     (*values, limit)).rowcount
                removed[name] = count
                if conn.execute('SELECT 1 FROM '+table+' WHERE '+condition+' LIMIT 1', values).fetchone():
                    more = True
        return {'as_of': now.isoformat(), 'removed': removed, 'more': more, 'batch_limit': limit}


class _SourceFailure(Exception):
    pass


class MarketEventProvider:
    """Fetch fixed sources using existing access; never upgrades subscriptions."""

    def __init__(self, config, session=None, clock=None):
        self.config = config
        self.session = session or requests.Session()
        self.clock = clock or (lambda: datetime.now(UTC))
        self._lock = threading.Lock()
        self._deadline = None
        self._last_sec_request = 0.0

    def _now(self):
        return _stamp(self.clock())

    def _get(self, url, params=None, headers=None, as_json=False):
        parsed = urlsplit(url)
        if parsed.scheme != 'https' or parsed.hostname not in _FETCH_HOSTS or parsed.query or parsed.username:
            raise _SourceFailure('Source URL is not allowed')
        remaining = (self._deadline - time.monotonic()) if self._deadline else 30
        if remaining <= .1:
            raise _SourceFailure('Refresh time budget reached; coverage is incomplete')
        if parsed.hostname in {'www.sec.gov', 'data.sec.gov'}:
            delay = max(0.0, .12-(time.monotonic()-self._last_sec_request))
            if remaining < delay+.1:
                raise _SourceFailure('Refresh time budget reached; coverage is incomplete')
            if delay:
                time.sleep(delay)
            self._last_sec_request = time.monotonic()
        response = None
        try:
            response = self.session.get(url, params=params, headers=headers or {},
                                        timeout=min(5, remaining), allow_redirects=False, stream=True)
            if response.status_code != 200:
                code = int(response.status_code)
                reason = ('Access not available with existing credentials' if code in {401, 403} else
                          'Source rate limit reached' if code == 429 else
                          'Source redirected; no redirect followed' if 300 <= code < 400 else 'Source request failed')
                raise _SourceFailure(reason)
            chunks, size = [], 0
            for chunk in response.iter_content(chunk_size=65536):
                if self._deadline and time.monotonic() > self._deadline:
                    raise _SourceFailure('Refresh time budget reached; coverage is incomplete')
                size += len(chunk)
                if size > 4_000_000:
                    raise _SourceFailure('Source response exceeded the size limit')
                chunks.append(chunk)
            text = b''.join(chunks).decode('utf-8-sig')
            return json.loads(text) if as_json else text
        except _SourceFailure:
            raise
        except Exception as error:
            # requests exceptions often contain a URL including apikey. Never
            # propagate, persist or log that exception text.
            raise _SourceFailure('Source unavailable or returned an invalid response') from None
        finally:
            if response is not None:
                response.close()

    def _state(self, store, source, status, reason='', **details):
        now = self._now().isoformat()
        previous = store.health()['sources'].get(source, {})
        state = dict(status=status, reason=reason, last_attempt_at=now,
                     last_success_at=now if status in {'available', 'partial'} else previous.get('last_success_at'),
                     **details)
        store.set_health(source, state)

    def _ingest(self, store, rows, calendar=False):
        valid, rejected = [], 0
        for row in rows[:6000]:
            try:
                store._normalize(row, 'calendar' if calendar else 'news')
                valid.append(row)
            except (ValueError, TypeError, OverflowError):
                rejected += 1
        (store.upsert_calendar if calendar else store.upsert_events)(valid)
        return len(valid), rejected

    def _news(self, symbols, store):
        key, secret = getattr(self.config, 'ALPACA_API_KEY', ''), getattr(self.config, 'ALPACA_SECRET_KEY', '')
        if not key or not secret:
            self._state(store, 'alpaca_news', 'not_configured', 'Existing Alpaca credentials are unavailable', interval_seconds=60)
            return
        if not symbols:
            self._state(store, 'alpaca_news', 'unknown', 'No held or watched symbols supplied', interval_seconds=60)
            return
        headers = {'APCA-API-KEY-ID': key, 'APCA-API-SECRET-KEY': secret}
        params = {'symbols': ','.join(symbols[:40]), 'limit': 50, 'sort': 'desc',
                  'include_content': 'false', 'start': (self._now()-timedelta(hours=96)).isoformat()}
        rows, token, incomplete = [], None, False
        for _ in range(2):
            if token:
                params['page_token'] = token
            try:
                payload = self._get(ALPACA_NEWS, params=params, headers=headers, as_json=True)
            except _SourceFailure:
                if not rows:
                    raise
                incomplete = True
                break
            if not isinstance(payload, dict) or not isinstance(payload.get('news'), list):
                raise _SourceFailure('News source returned an unsupported response')
            for item in payload['news'][:50]:
                if not isinstance(item, dict):
                    continue
                rows.append(dict(id=str(item.get('id') or item.get('url') or ''), source='alpaca_news',
                                 source_url=item.get('url'), symbols=item.get('symbols') or [],
                                 event_type='company_news', headline=item.get('headline'), summary=item.get('summary'),
                                 published_at=item.get('created_at'), updated_at=item.get('updated_at'),
                                 fetched_at=self._now(), verification='reported',
                                 metadata={'publisher': _text(item.get('source'), 100)}))
            token = payload.get('next_page_token')
            if not token:
                break
        count, rejected = self._ingest(store, rows)
        self._state(store, 'alpaca_news', 'partial' if token or rejected or incomplete else 'available',
                    'Polled existing news access; publication delay and complete coverage are not guaranteed',
                    items=count, rejected=rejected, truncated=bool(token) or incomplete, covered_symbols=symbols[:40], interval_seconds=60)

    def _sec(self, symbols, store):
        user_agent = str(getattr(self.config, 'SEC_USER_AGENT', '')).strip()
        contact = re.search(r'[A-Za-z0-9_.+\-]+@([A-Za-z0-9.\-]+\.[A-Za-z]{2,})', user_agent)
        if (not contact or len(user_agent) < 12 or contact.group(1).lower().endswith(('.test', '.invalid'))
                or contact.group(1).lower() in {'example.com', 'example.org', 'example.net'}):
            self._state(store, 'sec', 'not_configured',
                        'SEC_USER_AGENT needs an identifying name and a real contact email', interval_seconds=300)
            return
        if not symbols:
            self._state(store, 'sec', 'unknown', 'No held or watched symbols supplied', interval_seconds=300)
            return
        headers = {'User-Agent': user_agent, 'Accept-Encoding': 'gzip, deflate'}
        mapping = store.cache_get('sec_tickers', 86400)
        if mapping is None:
            payload = self._get(SEC_TICKERS, headers=headers, as_json=True)
            if not isinstance(payload, dict):
                raise _SourceFailure('SEC ticker map is unavailable')
            mapping = {}
            for item in list(payload.values())[:15000]:
                if isinstance(item, dict) and _SYMBOL.fullmatch(str(item.get('ticker', '')).upper()):
                    try:
                        cik = int(item['cik_str'])
                        if 0 < cik < 10**10:
                            mapping[str(item['ticker']).upper()] = str(cik).zfill(10)
                    except (KeyError, TypeError, ValueError):
                        pass
            if not mapping:
                raise _SourceFailure('SEC ticker map has no supported symbols')
            store.cache_set('sec_tickers', mapping)
        cursor = int(store.cache_get('sec_cursor', 86400) or 0)
        eligible = [symbol for symbol in symbols if symbol in mapping]
        selected = (eligible[cursor % len(eligible):] + eligible[:cursor % len(eligible)])[:5] if eligible else []
        rows, covered, failures = [], [], 0
        for symbol in selected:
            try:
                cik = mapping[symbol]
                payload = self._get('https://data.sec.gov/submissions/CIK' + cik + '.json', headers=headers, as_json=True)
                recent = payload.get('filings', {}).get('recent', {})
                if not isinstance(recent, dict) or not isinstance(recent.get('accessionNumber'), list):
                    raise _SourceFailure('SEC submissions have an unsupported format')
                for index, accession in enumerate(recent['accessionNumber'][:100]):
                    def cell(key):
                        values = recent.get(key, [])
                        return values[index] if isinstance(values, list) and index < len(values) else None
                    form, document = str(cell('form') or ''), str(cell('primaryDocument') or '')
                    if form not in {'8-K', '8-K/A', '6-K', '6-K/A', '10-Q', '10-K', '20-F', 'NT 10-Q', 'NT 10-K'}:
                        continue
                    if not re.fullmatch(r'\d{10}-\d{2}-\d{6}', str(accession)) or not re.fullmatch(r'[A-Za-z0-9_.\-]+', document):
                        continue
                    published = cell('acceptanceDateTime')
                    precision = 'datetime'
                    if not published and cell('filingDate'):
                        published, precision = str(cell('filingDate')) + 'T00:00:00Z', 'date'
                    try:
                        if self._now() - _stamp(published) > timedelta(days=7):
                            continue
                    except ValueError:
                        continue
                    rows.append(dict(id=accession, source='sec', source_url=(
                        'https://www.sec.gov/Archives/edgar/data/' + str(int(cik)) + '/' +
                        str(accession).replace('-', '') + '/' + document), symbols=[symbol],
                        event_type='sec_filing', headline=symbol + ' filed ' + form,
                        summary='SEC filing metadata; document content has not been analyzed.',
                        published_at=published, fetched_at=self._now(), verification='official',
                        date_precision=precision, metadata={'form': form, 'items': _text(cell('items'), 100)}))
                covered.append(symbol)
            except _SourceFailure:
                failures += 1
        if selected:
            store.cache_set('sec_cursor', (cursor + len(selected)) % len(eligible))
        count, rejected = self._ingest(store, rows)
        self._state(store, 'sec', 'unavailable' if not covered else 'partial' if failures or rejected or len(covered) < len(symbols) else 'available',
                    'Bounded rotating submissions metadata; full filings and releases are not downloaded',
                    items=count, rejected=rejected, covered_symbols=covered,
                    uncovered_symbols=[symbol for symbol in symbols if symbol not in covered], interval_seconds=300)

    def _issuer_ir(self, symbols, store):
        selected = [symbol for symbol in symbols if symbol in ISSUER_FEEDS]
        if not selected:
            self._state(store, 'issuer_ir', 'unknown',
                        'Direct issuer feeds currently cover AAPL and NVDA only; no requested issuer feed configured',
                        covered_symbols=[], uncovered_symbols=symbols, interval_seconds=300)
            return
        rows, covered, failures = [], [], 0
        atom = '{http://www.w3.org/2005/Atom}'
        for symbol in selected:
            try:
                text = self._get(ISSUER_FEEDS[symbol])
                if '<!DOCTYPE' in text.upper() or '<!ENTITY' in text.upper():
                    raise _SourceFailure('Issuer feed has unsupported XML declarations')
                root = ET.fromstring(text)
                entries = root.findall('.//item') if root.tag == 'rss' else root.findall(atom+'entry')
                if not entries:
                    raise _SourceFailure('Issuer feed format is unsupported or empty')
                for entry in entries[:50]:
                    if root.tag == 'rss':
                        headline, link = entry.findtext('title'), entry.findtext('link')
                        identity = entry.findtext('guid') or link
                        try:
                            published = parsedate_to_datetime(entry.findtext('pubDate'))
                        except (TypeError, ValueError):
                            published = None
                        updated, summary = published, entry.findtext('description')
                    else:
                        headline, identity = entry.findtext(atom+'title'), entry.findtext(atom+'id')
                        links = entry.findall(atom+'link')
                        link = next((item.get('href') for item in links
                                     if item.get('rel', 'alternate') == 'alternate'), None)
                        published, updated = entry.findtext(atom+'published'), entry.findtext(atom+'updated')
                        summary = entry.findtext(atom+'summary')
                    rows.append(dict(id=identity or link, source='issuer_ir', source_url=link,
                                     symbols=[symbol], event_type='company_announcement', headline=headline,
                                     summary=summary, published_at=published, updated_at=updated,
                                     fetched_at=self._now(), verification='official',
                                     status='published' if published else 'informational',
                                     reason='' if published else 'Original publication time is unavailable; update time is not a new publication; informational only',
                                     metadata={'publisher_symbol': symbol, 'direct_issuer_feed': True,
                                               'publication_time_known': bool(published),
                                               'publication_time_confirmed': bool(published),
                                               'original_time_unknown': not bool(published)}))
            except (_SourceFailure, ET.ParseError):
                failures += 1
        count, rejected = self._ingest(store, rows)
        for row in rows:
            if row.get('published_at'):
                try:
                    normalized = store._normalize(row, 'news')
                    covered.extend(symbol for symbol in normalized['symbols'] if symbol not in covered)
                except (ValueError, TypeError, OverflowError):
                    pass
        self._state(store, 'issuer_ir', 'unavailable' if not count else 'partial' if failures or rejected or len(covered) < len(symbols) else 'available',
                    'Direct feeds cover AAPL/NVDA only. Update-only items are informational: original publication time is UNKNOWN and cannot trigger news-based actions',
                    covered_symbols=covered, uncovered_symbols=[symbol for symbol in symbols if symbol not in covered],
                    items=count, rejected=rejected, interval_seconds=300)

    def _fed_releases(self, store):
        text = self._get(FED_RSS)
        if '<!DOCTYPE' in text.upper() or '<!ENTITY' in text.upper():
            raise _SourceFailure('Feed contains unsupported XML declarations')
        root = ET.fromstring(text)
        rows = []
        for item in root.findall('.//item')[:50]:
            raw_date = item.findtext('pubDate')
            try:
                published = parsedate_to_datetime(raw_date)
            except (ValueError, TypeError):
                continue
            rows.append(dict(id=item.findtext('guid') or item.findtext('link'), source='fed',
                             source_url=item.findtext('link'), symbols=[], event_type='fed_announcement',
                             headline=item.findtext('title'), summary=item.findtext('description'),
                             published_at=published, fetched_at=self._now(), verification='official'))
        count, rejected = self._ingest(store, rows)
        return count, rejected

    def _fomc(self, store):
        text = _text(self._get(FED_CALENDAR), 500000)
        sections = list(re.finditer(r'\b(20\d{2})\s+FOMC Meetings\b', text))
        if not sections:
            raise _SourceFailure('FOMC calendar layout is unsupported; upcoming policy dates are UNKNOWN')
        month_names = ['January', 'February', 'March', 'April', 'May', 'June',
                       'July', 'August', 'September', 'October', 'November', 'December']
        month_map = {value.lower(): index+1 for index, value in enumerate(month_names)}
        month_map.update(jan=1, feb=2, mar=3, apr=4, jun=6, jul=7, aug=8, sep=9, oct=10, nov=11, dec=12)
        months = '|'.join(month_names+['Jan/Feb', 'Apr/May', 'Oct/Nov'])
        rows = []
        for index, section in enumerate(sections):
            year = int(section.group(1))
            if year < self._now().year or year > self._now().year+1:
                continue
            body = text[section.end():sections[index+1].start() if index+1 < len(sections) else len(text)]
            for match in re.finditer(r'\b('+months+r')\s+(\d{1,2})(?:\s*[-\u2013]\s*(\d{1,2}))?\*?(?=\s|$)', body, re.I):
                # Minutes-release dates are not policy-decision meetings.
                if 'released' in body[max(0, match.start()-18):match.start()].lower():
                    continue
                month = month_map.get(match.group(1).split('/')[-1].lower())
                try:
                    event_at = datetime(year, month, int(match.group(3) or match.group(2)), 12, tzinfo=ET_ZONE)
                except (TypeError, ValueError):
                    continue
                if not self._now()-timedelta(days=1) <= event_at <= self._now()+timedelta(days=400):
                    continue
                rows.append(dict(id='fomc:'+event_at.date().isoformat(), source='fed',
                                 source_url=FED_CALENDAR, symbols=[], event_type='fed',
                                 headline='Scheduled FOMC policy meeting final day', event_at=event_at,
                                 fetched_at=self._now(), verification='official', date_precision='date',
                                 metadata={'event_date': event_at.date().isoformat(), 'tentative': True,
                                           'release_time_confirmed': False,
                                           'calendar_basis': 'Official meeting final date; exact decision release time is unconfirmed'}))
        if not rows:
            raise _SourceFailure('No supported upcoming FOMC dates found; policy calendar is UNKNOWN')
        return self._ingest(store, rows, calendar=True)

    def _fed(self, store):
        count = rejected = successes = 0
        for action in (self._fed_releases, self._fomc):
            try:
                accepted, failures = action(store)
                count += accepted
                rejected += failures
                successes += 1
            except (_SourceFailure, ValueError, ET.ParseError):
                rejected += 1
        self._state(store, 'fed', 'unavailable' if not successes else 'partial' if rejected else 'available',
                    'Official policy releases and tentative FOMC dates; unsupported/missing calendar coverage remains UNKNOWN',
                    items=count, rejected=rejected, interval_seconds=900)

    @staticmethod
    def _ics_date(key, value):
        if 'VALUE=DATE' in key or re.fullmatch(r'\d{8}', value):
            return datetime.strptime(value[:8], '%Y%m%d').replace(tzinfo=ET_ZONE), 'date'
        if value.endswith('Z'):
            return datetime.strptime(value, '%Y%m%dT%H%M%SZ').replace(tzinfo=UTC), 'datetime'
        # BLS documents release times as Eastern. Unrecognized explicit zones
        # are rejected rather than silently changing the scheduled time.
        zone = re.search(r'TZID=([^;:]+)', key)
        if zone and zone.group(1) not in {'America/New_York', 'US/Eastern', 'EST5EDT'}:
            raise ValueError('Unsupported calendar timezone')
        return datetime.strptime(value, '%Y%m%dT%H%M%S').replace(tzinfo=ET_ZONE), 'datetime'

    def _bls(self, store):
        text = self._get(BLS_ICS)
        # RFC 5545 folded lines continue with one leading space or tab.
        text = re.sub(r'\r?\n[ \t]', '', text)
        if 'BEGIN:VCALENDAR' not in text:
            raise _SourceFailure('BLS did not return a calendar')
        rows = []
        for block in text.split('BEGIN:VEVENT')[1:501]:
            fields = {}
            for line in block.split('END:VEVENT', 1)[0].splitlines():
                if ':' in line:
                    key, value = line.split(':', 1)
                    fields[key] = value
            start_key = next((key for key in fields if key.split(';')[0] == 'DTSTART'), None)
            if not start_key:
                continue
            headline = fields.get('SUMMARY', '').replace('\\,', ',').replace('\\n', ' ')
            lower = headline.lower()
            kind = ('inflation' if any(word in lower for word in ('consumer price', 'producer price', 'price index')) else
                    'jobs' if any(word in lower for word in ('employment situation', 'job openings', 'employment cost')) else None)
            if kind is None:
                continue
            try:
                event_at, precision = self._ics_date(start_key, fields[start_key])
                if not self._now()-timedelta(days=1) <= event_at <= self._now()+timedelta(days=180):
                    continue
            except (ValueError, OverflowError):
                continue
            rows.append(dict(id=fields.get('UID') or headline+event_at.isoformat(), source='bls',
                             source_url='https://www.bls.gov/schedule/', symbols=[], event_type=kind,
                             headline=headline, event_at=event_at, fetched_at=self._now(),
                             verification='official', date_precision=precision,
                             status='cancelled' if fields.get('STATUS') == 'CANCELLED' else 'scheduled'))
        if not rows:
            raise _SourceFailure('No supported upcoming BLS release dates found; macro calendar is UNKNOWN')
        count, rejected = self._ingest(store, rows, calendar=True)
        self._state(store, 'bls', 'partial' if rejected else 'available',
                    'Official scheduled BLS releases; schedules can change',
                    items=count, rejected=rejected, interval_seconds=900)

    def _earnings(self, symbols, store):
        now = self._now()
        dates, provider, errors = {}, None, []
        cached = store.cache_get('earnings_bulk', 21600)
        key = getattr(self.config, 'ALPHA_VANTAGE_API_KEY', '')
        if cached is None and key:
            try:
                text = self._get(AV_CALENDAR, params={'function': 'EARNINGS_CALENDAR', 'horizon': '3month', 'apikey': key})
                reader = csv.DictReader(StringIO(text))
                if not {'symbol', 'reportDate'}.issubset(reader.fieldnames or []):
                    raise _SourceFailure('Existing earnings-calendar access returned no supported calendar')
                cached = {}
                for index, row in enumerate(reader):
                    if index >= 30000:
                        break
                    symbol = str(row.get('symbol', '')).upper()
                    try:
                        event_day = date.fromisoformat(row.get('reportDate', ''))
                    except ValueError:
                        continue
                    if _SYMBOL.fullmatch(symbol) and event_day >= now.astimezone(ET_ZONE).date():
                        if symbol not in cached or row['reportDate'] < cached[symbol]:
                            cached[symbol] = row['reportDate']
                cached = {'dates': cached, 'fetched_at': now.isoformat()}
                store.cache_set('earnings_bulk', cached)
            except _SourceFailure as error:
                errors.append(str(error))
        if cached is not None:
            calendar_dates = cached.get('dates', {})
            dates = {symbol: {'event_at': datetime.combine(date.fromisoformat(event_day), datetime.min.time(), ET_ZONE),
                              'date_precision': 'date', 'source_url': 'https://www.alphavantage.co/documentation/',
                              'fetched_at': cached['fetched_at'], 'provider': 'alpha_vantage'}
                     for symbol, event_day in list(calendar_dates.items())[:5000]
                     if _SYMBOL.fullmatch(symbol) and date.fromisoformat(event_day) >= now.astimezone(ET_ZONE).date()}
            provider = 'alpha_vantage'
        # Yahoo is a best-effort free fallback, independent of selected price
        # feed. Authentication/entitlement failures remain explicit UNKNOWN.
        missing = [symbol for symbol in symbols if symbol not in dates]
        cursor = int(store.cache_get('earnings_cursor', 86400) or 0)
        selected = (missing[cursor % len(missing):] + missing[:cursor % len(missing)])[:3] if missing else []
        for symbol in selected:
            try:
                payload = self._get(YAHOO_CALENDAR+symbol, params={'modules': 'calendarEvents'}, as_json=True)
                results = payload.get('quoteSummary', {}).get('result') or []
                earnings = results[0].get('calendarEvents', {}).get('earnings', {}).get('earningsDate', []) if results else []
                future = []
                for item in earnings:
                    try:
                        stamp = datetime.fromtimestamp(float(item['raw']), UTC)
                        if stamp >= now-timedelta(days=1):
                            future.append(stamp)
                    except (ValueError, TypeError, KeyError, OverflowError):
                        pass
                if future:
                    # A provider's estimate range is preserved as such; the
                    # first date is not presented as a confirmed release time.
                    dates[symbol] = {'event_at': min(future), 'date_precision': 'date',
                                     'source_url': 'https://finance.yahoo.com/quote/'+symbol+'/calendar/',
                                     'provider': 'yahoo', 'estimated': True}
                else:
                    errors.append('Yahoo returned no usable upcoming earnings date')
            except _SourceFailure as error:
                errors.append(str(error))
        if selected:
            store.cache_set('earnings_cursor', (cursor+len(selected)) % len(missing))
        rows = []
        previous = {row.get('symbol'): row for row in store.calendar(kind='earnings', now=now, limit=10000)}
        for symbol in list(dict.fromkeys(list(dates)+symbols)):
            values = dates.get(symbol)
            if values is None and symbol in previous:
                old = previous[symbol]
                if old['status'] == 'scheduled' and (now-_stamp(old['fetched_at'])).total_seconds() <= 21600:
                    continue
            rows.append(dict(id='earnings:'+symbol, source='earnings', symbols=[symbol], event_type='earnings',
                             headline=symbol+' earnings calendar', fetched_at=(values or {}).get('fetched_at', now),
                             source_url=(values or {}).get('source_url', 'https://finance.yahoo.com/quote/'+symbol+'/calendar/'),
                             event_at=(values or {}).get('event_at'), date_precision='date',
                             verification='reported', status='scheduled' if values else 'unknown',
                             reason='' if values else 'Upcoming earnings date is unverified; calendar coverage is UNKNOWN',
                             metadata={'provider': (values or {}).get('provider'),
                                       'estimated': True, 'time_confirmed': False}))
        count, rejected = self._ingest(store, rows, calendar=True)
        covered = [symbol for symbol in symbols if symbol in dates]
        self._state(store, 'earnings', 'available' if symbols and len(covered) == len(symbols) else 'partial' if covered else 'unavailable',
                    'Provider-estimated calendar; missing dates remain UNKNOWN; no publication time is invented',
                    items=count, rejected=rejected, covered_symbols=covered,
                    uncovered_symbols=[symbol for symbol in symbols if symbol not in covered],
                    provider=provider or 'yahoo_fallback', interval_seconds=21600 if len(covered) == len(symbols) else 3600)

    def refresh(self, symbols, store):
        symbols = _symbols(symbols)[:40]
        if not self._lock.acquire(blocking=False):
            return store.health()
        self._deadline = time.monotonic()+30
        try:
            if store.cache_get('event_retention_checked', 86400) is None:
                cleanup = store.prune(now=self._now())
                if not cleanup['more']:
                    store.cache_set('event_retention_checked', {'completed_at': self._now().isoformat()})
            enabled = bool(getattr(self.config, 'MARKET_EVENTS_ENABLED', True))
            tasks = [('alpaca_news', 'NEWS', 60, lambda: self._news(symbols, store)),
                     ('fed', 'MACRO', 900, lambda: self._fed(store)),
                     ('bls', 'MACRO', 900, lambda: self._bls(store)),
                     ('earnings', 'EARNINGS', 21600, lambda: self._earnings(symbols, store)),
                     ('issuer_ir', 'IR', 300, lambda: self._issuer_ir(symbols, store)),
                     ('sec', 'SEC', 300, lambda: self._sec(symbols, store))]
            for source, flag, interval, action in tasks:
                if not enabled or not getattr(self.config, 'MARKET_EVENTS_'+flag+'_ENABLED', True):
                    self._state(store, source, 'disabled', 'Source polling is disabled', interval_seconds=interval)
                    continue
                old = store.health()['sources'].get(source, {})
                latest = old.get('last_attempt_at')
                wait = old.get('interval_seconds', interval)
                if latest and 0 <= (self._now()-_stamp(latest)).total_seconds() < wait:
                    continue
                try:
                    action()
                except Exception as error:
                    reason = str(error) if isinstance(error, _SourceFailure) else 'Source response could not be processed'
                    self._state(store, source, 'unavailable', reason, interval_seconds=interval)
            return store.health()
        finally:
            self._deadline = None
            self._lock.release()

    def refresh_earnings(self, symbols, store):
        """Use normal source cooldowns; this never bypasses disabled sources."""
        return self.refresh(symbols, store)
