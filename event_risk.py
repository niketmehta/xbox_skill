"""Bounded paper-entry event gates and durable owner-only review notifications.

Reads normalized persisted evidence only. It never fetches news, places orders,
changes a holding, or treats a news report as a verified corporate fact.
"""

from contextlib import closing
from datetime import datetime, time, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from uuid import uuid4
from types import SimpleNamespace

import pytz


UTC = timezone.utc
ET = pytz.timezone('America/New_York')
BOOKS = {'trading': 'GENERAL TRADING', 'dividend': 'DIVIDEND INCOME'}
SYMBOL = re.compile(r'^[A-Z0-9][A-Z0-9.\-]{0,9}$')
AMBIGUOUS = re.compile(r'\b(no|not|denies?|denied|avoids?|could|may|might|rumou?rs?|speculation|fears?|expected|analysts?)\b', re.I)
ADVERSE = re.compile(
    r'\b(?:cuts?|slashes?|lowers?|suspends?|eliminates?|withdraws?)\s+(?:its\s+|the\s+)?'
    r'(?:(?:quarterly|regular|cash|annual|full.year)\s+)?(?:dividend|guidance|outlook)\b'
    r'|\b(?:dividend|guidance|outlook)\s+(?:(?:was|is|has been)\s+)?(?:cut|reduced|suspended|slashed|withdrawn|eliminated)\b'
    r'|\b(?:files?|filed|filing)\s+(?:for\s+)?(?:chapter\s+11|bankruptcy)\b'
    r'|\b(?:announces?|reports?|discloses?)\s+(?:a\s+|an\s+)?(?:default|material weakness|restatement|going.concern)\b'
    r'|\b(?:ceo|cfo)\s+(?:resigns?|resigned|terminated)\b'
    r'|\b(?:charged with|indicted for)\s+(?:securities\s+)?fraud\b', re.I)
FOMC_RELEASE = re.compile(r'\b(?:issues|releases)\s+(?:the\s+|a\s+|an\s+)?FOMC statement\b', re.I)


def _stamp(value):
    result = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError('Event timestamp requires a timezone')
    return result.astimezone(UTC)


def _text(value, limit=260):
    return ' '.join(str(value or '').split())[:limit]


def _symbols(value):
    if isinstance(value, dict):
        values = [value['symbol']] if value.get('symbol') else value.keys()
    elif isinstance(value, str):
        values = [value]
    else:
        values = value or []
    result = set()
    for item in values:
        symbol = str(item.get('symbol', '') if isinstance(item, dict) else item).upper()
        if SYMBOL.fullmatch(symbol):
            result.add(symbol)
    return result


class EventRiskService:
    def __init__(self, config=None, store=None, clock=None, notifications=None, db_path=None):
        if config is None:
            from config import Config
            config = Config()
        self.config, self.clock, self.notifications = config, clock or (lambda: datetime.now(UTC)), notifications
        self.enabled = bool(getattr(config, 'EVENT_RISK_ENABLED', False))
        self.store = store
        self.db_path = Path(db_path or getattr(store, 'db_path', None)
                            or getattr(config, 'MARKET_EVENTS_DB_PATH', 'market_events.db'))
        if self.enabled:
            if self.store is None:
                from market_events import MarketEventStore
                self.store = MarketEventStore(self.db_path, clock=self.clock)
            self._init()

    def _connection(self):
        return closing(sqlite3.connect(self.db_path, timeout=10))

    def _init(self):
        with self._connection() as conn, conn:
            conn.executescript('''
                CREATE TABLE IF NOT EXISTS event_risk_outbox (
                    event_key TEXT PRIMARY KEY, body TEXT NOT NULL, created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL, delivered_at TEXT, lease_owner TEXT, lease_until TEXT,
                    attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT);
                CREATE TABLE IF NOT EXISTS event_risk_evaluations (
                    id INTEGER PRIMARY KEY, evaluated_at TEXT NOT NULL, symbol TEXT NOT NULL,
                    book TEXT NOT NULL, eligible INTEGER NOT NULL, evidence_json TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS event_risk_eval_symbol ON event_risk_evaluations(symbol,evaluated_at);
                CREATE INDEX IF NOT EXISTS event_risk_eval_latest ON event_risk_evaluations(symbol,book,id);
            ''')

    def _hours(self, name, default):
        return max(0.0, min(24 * 31, float(getattr(self.config, name, default))))

    def _read(self, symbol, now):
        coverage = {'status': 'partial', 'warnings': [], 'sources': {}, 'earnings': 'unknown',
                    'symbol': symbol, 'comprehensive': False, 'bounded_polling': True}
        try:
            coverage['sources'] = self.store.health().get('sources', {})
        except Exception as error:
            coverage['warnings'].append('Source health unavailable: ' + type(error).__name__)
        try:
            news = self.store.events(symbol=symbol, now=now, limit=200,
                                     max_age_hours=self._hours('EVENT_RISK_NEWS_MAX_AGE_HOURS', 96))
        except Exception as error:
            news = []
            coverage['warnings'].append('News evidence unavailable: ' + type(error).__name__)
        try:
            calendar = self.store.calendar(symbol=symbol, now=now, limit=200)
        except Exception as error:
            calendar = []
            coverage['warnings'].append('Calendar evidence unavailable: ' + type(error).__name__)
        for source, state in coverage['sources'].items():
            if state.get('status') not in {'available', 'ok', 'success'}:
                coverage['warnings'].append(_text(source, 30) + ' coverage: ' + _text(state.get('status') or 'unknown', 30))
            elif state.get('is_stale'):
                coverage['warnings'].append(_text(source, 30) + ' source health is stale')
            if source in {'alpaca_news', 'sec'} and state.get('status') in {'available', 'partial'}:
                covered = _symbols(state.get('covered_symbols'))
                if symbol not in covered:
                    coverage['warnings'].append(_text(source, 30) + ' has no current per-symbol coverage confirmation for ' + symbol)
        return news, calendar, coverage

    def _news_expiry(self, published, minutes):
        """Derive a bounded pause locally, without claiming verified session hours.

        Common US-equities holidays and 13:00 closes on Christmas Eve, July 3
        and the Friday after Thanksgiving are conservative clock assumptions.
        Unscheduled closures and exact exchange hours are not verified here.
        """
        from market_calendar import MarketCalendar
        calendar = MarketCalendar()
        local = published.astimezone(ET)
        day = local.date()
        is_session = calendar._fallback_is_trading_day(day)
        early = ((day.month, day.day) in {(12, 24), (7, 3)}
                 or day.month == 11 and day.weekday() == 4 and 23 <= day.day <= 29)
        opened = ET.localize(datetime.combine(day, time(9, 30)))
        closed = ET.localize(datetime.combine(day, time(13 if early else 16)))
        if is_session and opened <= local < closed:
            return published+timedelta(minutes=minutes), False
        # Pre-open news applies to today's opening window; after-hours,
        # holidays and weekends apply to the next expected regular session.
        if not (is_session and local < opened):
            for _ in range(10):
                day += timedelta(days=1)
                if calendar._fallback_is_trading_day(day):
                    break
            else:
                raise ValueError('Next expected regular session cannot be established locally')
        next_open = ET.localize(datetime.combine(day, time(9, 30))).astimezone(UTC)
        return next_open+timedelta(minutes=minutes), True

    def _adverse(self, event, now):
        if event.get('status', 'published') != 'published':
            return None
        published = _stamp(event.get('published_at'))
        if published > now or published < now - timedelta(hours=self._hours('EVENT_RISK_NEWS_MAX_AGE_HOURS', 96)):
            return None
        # A newly fetched/updated article about an old incident cannot renew a pause.
        anchor = published
        if event.get('event_at'):
            occurred = _stamp(event['event_at'])
            anchor = min(anchor, occurred)
        if anchor > now:
            return None
        metadata = event.get('metadata') or {}
        items = metadata.get('items') or []
        items = re.findall(r'\d\.\d\d', str(items)) if not isinstance(items, list) else items
        official = event.get('verification') == 'official'
        sec_material = official and event.get('source') == 'sec' and bool({'1.03', '2.06'} & set(items))
        headline = _text(event.get('headline'), 500)
        fed_release = official and event.get('source') == 'fed' and bool(FOMC_RELEASE.search(headline))
        if not sec_material and not fed_release and (AMBIGUOUS.search(headline) or not ADVERSE.search(headline)):
            return None
        minutes = (self._hours('EVENT_RISK_MACRO_AFTER_MINUTES', 90) if fed_release else
                   self._hours('EVENT_RISK_NEWS_BLOCK_MINUTES', 120))
        expires, next_session = self._news_expiry(anchor, minutes)
        return {'id': str(event.get('id') or hashlib.sha256((str(event.get('source_url'))+headline).encode()).hexdigest()),
                'kind': 'fed_release' if fed_release else 'adverse_news', 'scope': 'market' if fed_release else 'symbol',
                'headline': headline, 'source': _text(event.get('source'), 60),
                'source_url': _text(event.get('source_url'), 600), 'published_at': published.isoformat(),
                'event_at': event.get('event_at'), 'verification': 'official' if official else 'reported',
                'window_basis': ('Outside assumed regular hours; pause covers the next expected opening window. '
                                 'Local US-equities holiday/early-close rules; exact session hours unverified.' if next_session else
                                 'Intraday wall-clock pause using assumed regular US-equities hours; exact session hours unverified.'),
                'reason': 'Official FOMC statement published; rate direction is not inferred' if fed_release else
                          'Specific official filing item warrants review' if sec_material else
                          'Reported adverse headline warrants review; its claims have not been independently confirmed',
                'blocked_until': expires.isoformat(), 'active': anchor <= now < expires}

    def _earnings_window(self, event):
        from market_calendar import MarketCalendar
        calendar = MarketCalendar()
        when = _stamp(event['event_at']).astimezone(ET)
        date_hint = event.get('event_date') or (event.get('metadata') or {}).get('event_date')
        if event.get('date_precision') == 'date' and date_hint:
            when = ET.localize(datetime.combine(datetime.fromisoformat(str(date_hint)).date(), time(12)))
        before = max(0, min(10, int(getattr(self.config, 'EVENT_RISK_EARNINGS_BEFORE_SESSIONS', 2))))
        after = max(0, min(10, int(getattr(self.config, 'EVENT_RISK_EARNINGS_AFTER_SESSIONS', 1))))
        def shift(day, count, direction):
            while count:
                day += timedelta(days=direction)
                if calendar._fallback_is_trading_day(day):
                    count -= 1
            return day
        start = ET.localize(datetime.combine(shift(when.date(), before, -1), time.min)).astimezone(UTC)
        end = ET.localize(datetime.combine(shift(when.date(), after, 1), time(16))).astimezone(UTC)
        return start, end

    def _calendar_event(self, event, now):
        if event.get('status') != 'scheduled' or not event.get('event_at'):
            return None
        fetched = _stamp(event['fetched_at'])
        if fetched > now or now - fetched > timedelta(hours=self._hours('EVENT_RISK_CALENDAR_MAX_AGE_HOURS', 72)):
            return None
        if event.get('published_at') and _stamp(event['published_at']) > now:
            return None
        kind = event.get('event_type') or event.get('kind')
        when = _stamp(event['event_at'])
        reason = 'Known ' + str(kind) + ' event window'
        if kind == 'earnings':
            start, end = self._earnings_window(event)
            if event.get('date_precision') == 'date':
                reason = 'Known earnings window; date-only timing is approximate'
        elif kind in {'fed', 'inflation', 'jobs'}:
            if event.get('date_precision') == 'date':
                if kind != 'fed' or event.get('source') != 'fed' or event.get('verification') != 'official':
                    return None
                date_hint = event.get('event_date') or (event.get('metadata') or {}).get('event_date')
                day = datetime.fromisoformat(str(date_hint)).date() if date_hint else when.astimezone(ET).date()
                start = ET.localize(datetime.combine(day, time.min)).astimezone(UTC)
                end = ET.localize(datetime.combine(day+timedelta(days=1), time.min)).astimezone(UTC)
                reason = 'Scheduled FOMC decision date; release time unconfirmed; precautionary day pause'
            else:
                start = when - timedelta(minutes=self._hours('EVENT_RISK_MACRO_BEFORE_MINUTES', 60))
                end = when + timedelta(minutes=self._hours('EVENT_RISK_MACRO_AFTER_MINUTES', 90))
        else:
            return None
        return {'id': str(event['id']), 'kind': kind, 'headline': _text(event.get('headline') or kind + ' calendar event'),
                'source': _text(event.get('source'), 60), 'source_url': _text(event.get('source_url'), 600),
                'published_at': event.get('published_at'),
                'event_at': (str(event.get('event_date') or (event.get('metadata') or {}).get('event_date') or when.astimezone(ET).date())
                             + ' (date only; time unconfirmed)') if event.get('date_precision') == 'date' else when.isoformat(),
                'date_precision': event.get('date_precision', 'datetime'), 'blocked_until': end.isoformat(),
                'scope': 'market' if kind in {'fed', 'inflation', 'jobs'} and not _symbols(event.get('symbols') or event.get('symbol')) else 'symbol',
                'reason': reason, 'active': start <= now < end}

    def entry_check(self, symbol, book, now=None):
        now, symbol = _stamp(now if now is not None else self.clock()), str(symbol).upper()
        if book not in BOOKS or not SYMBOL.fullmatch(symbol):
            raise ValueError('Valid book and symbol required')
        if not self.enabled:
            return {'eligible': True, 'reasons': [], 'events': [], 'coverage': {'status': 'disabled', 'warnings': []}}
        news, calendar, coverage = self._read(symbol, now)
        events, seen, earnings_known = [], set(), False
        for event, is_calendar in [(item, False) for item in news] + [(item, True) for item in calendar]:
            try:
                names = _symbols(event.get('symbols') or event.get('symbol'))
                if names and symbol not in names:
                    continue
                global_fed = event.get('source') == 'fed' and event.get('verification') == 'official'
                if not names and ((not is_calendar and not global_fed) or (event.get('event_type') or event.get('kind')) == 'earnings'):
                    continue
                result = self._calendar_event(event, now) if is_calendar else self._adverse(event, now)
                if is_calendar and result is None:
                    coverage['warnings'].append('A calendar row has unknown, stale or insufficiently precise timing')
                if is_calendar and (event.get('event_type') or event.get('kind')) == 'earnings' and result:
                    earnings_known = True
                if result and result['active'] and result['id'] not in seen:
                    events.append(result)
                    seen.add(result['id'])
            except (KeyError, TypeError, ValueError, OverflowError):
                coverage['warnings'].append('An event has unusable or stale timing; it did not establish a safe calendar')
        coverage['earnings'] = 'known' if earnings_known else 'unknown'
        if not earnings_known:
            coverage['warnings'].append('Earnings calendar is unknown or stale; absence is not a clearance')
        reasons = [event['reason'] + '; pause new entries until ' + event['blocked_until'] for event in events]
        if not earnings_known and getattr(self.config, 'EVENT_RISK_REQUIRE_EARNINGS', False):
            reasons.append('Current earnings calendar is required by policy but unavailable')
        coverage['status'] = 'partial' if coverage['warnings'] else 'available'
        result = {'eligible': not reasons, 'reasons': reasons, 'events': events, 'coverage': coverage}
        with self._connection() as conn, conn:
            previous = conn.execute('SELECT evaluated_at,evidence_json FROM event_risk_evaluations '
                                    'WHERE symbol=? AND book=? ORDER BY id DESC LIMIT 1', (symbol, book)).fetchone()
            def signature(value):
                state = value['coverage']
                return (value['eligible'], value['reasons'], [item['id'] for item in value['events']],
                        state['status'], state['earnings'], state['warnings'])
            unchanged = bool(previous and signature(json.loads(previous[1])) == signature(result))
            age = (now-_stamp(previous[0])).total_seconds() if previous else None
            interval = max(60, int(getattr(self.config, 'EVENT_RISK_EVIDENCE_INTERVAL_SECONDS', 3600)))
            if not unchanged or age is None or age < 0 or age >= interval:
                conn.execute('INSERT INTO event_risk_evaluations(evaluated_at,symbol,book,eligible,evidence_json) VALUES(?,?,?,?,?)',
                             (now.isoformat(), symbol, book, int(result['eligible']), json.dumps(result, sort_keys=True)))
        return result

    def _queue(self, book, symbol, event, now, held):
        action = 'SELL REVIEW' if held and event['kind'] == 'adverse_news' else 'WAIT / EVENT REVIEW'
        scope = 'MARKET' if event.get('scope') == 'market' else symbol
        key = ':'.join((book, scope, event['id'], action))
        body = '\n'.join((BOOKS[book] + ' | PAPER', action + ': ' + scope,
                          event['reason'], _text(event['headline'], 220),
                          'Published: ' + str(event.get('published_at') or 'not supplied')
                          + ' | Event: ' + str(event.get('event_at') or 'not separately established'),
                          'Source: ' + event['source'] + ' | ' + event['source_url'],
                          'New entries paused until ' + event['blocked_until'] + '.',
                          event.get('window_basis', ''),
                          'Applies to this paper portfolio\'s new entries.' if scope == 'MARKET' else '',
                          'Review only; no simulated exit recorded. No reply or brokerage order.'))
        with self._connection() as conn, conn:
            changed = conn.execute('INSERT OR IGNORE INTO event_risk_outbox(event_key,body,created_at,expires_at) VALUES(?,?,?,?)',
                                   (key, body, now.isoformat(), event['blocked_until'])).rowcount
        return changed

    def _deliver(self, now):
        if self.notifications is None:
            from notifications import NotificationService
            self.notifications = NotificationService()
        owner, delivered = uuid4().hex, 0
        with self._connection() as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            rows = conn.execute('SELECT event_key,body FROM event_risk_outbox WHERE delivered_at IS NULL '
                                'AND expires_at>? AND (lease_until IS NULL OR lease_until<=?) '
                                "ORDER BY CASE WHEN event_key LIKE '%:SELL REVIEW' THEN 0 ELSE 1 END,created_at LIMIT 10",
                                (now.isoformat(), now.isoformat())).fetchall()
            selected, length = [], 0
            for row in rows:
                extra = len(row[1]) + (2 if selected else 0)
                if len(selected) >= 4 or length+extra > 2400:
                    break
                selected.append(row)
                length += extra
            rows = selected
            for key, _ in rows:
                conn.execute('UPDATE event_risk_outbox SET lease_owner=?,lease_until=?,attempts=attempts+1 WHERE event_key=?',
                             (owner, (now+timedelta(minutes=5)).isoformat(), key))
        if not rows:
            return 0
        error, sent = None, False
        try:
            # No target override: NotificationService enforces the sole owner.
            sent = self.notifications.send_openclaw_whatsapp('\n\n'.join(body for _, body in rows)) is True
            if not sent:
                error = 'Notification service did not confirm delivery'
        except Exception as caught:
            error = type(caught).__name__
        with self._connection() as conn, conn:
            for key, _ in rows:
                conn.execute('UPDATE event_risk_outbox SET delivered_at=?,lease_owner=NULL,lease_until=NULL,last_error=? '
                             'WHERE event_key=? AND lease_owner=?', (now.isoformat() if sent else None, error, key, owner))
                delivered += int(sent)
        return delivered

    def scan(self, held_by_book, watch_symbols=(), deliver=True, now=None):
        now = _stamp(now if now is not None else self.clock())
        result = {'queued': 0, 'delivered': 0, 'pending': 0, 'coverage': {}, 'errors': []}
        if not self.enabled:
            return {**result, 'status': 'disabled'}
        watch_map = (watch_symbols if isinstance(watch_symbols, dict) else {'trading': watch_symbols})
        for book in BOOKS:
            held = _symbols((held_by_book or {}).get(book))
            watches = _symbols(watch_map.get(book))
            for symbol in sorted(held | watches):
                try:
                    check = self.entry_check(symbol, book, now)
                    result['coverage'][book + ':' + symbol] = check['coverage']
                    for event in check['events']:
                        # No article-by-article watchlist broadcasts. Calendar windows
                        # matter for watched entries; adverse news alerts only holdings.
                        if symbol in held or event['kind'] != 'adverse_news':
                            result['queued'] += self._queue(book, symbol, event, now, symbol in held)
                except Exception as error:
                    result['errors'].append(book + ':' + symbol + ': ' + type(error).__name__)
        if deliver:
            result['delivered'] = self._deliver(now)
        with self._connection() as conn:
            result['pending'] = conn.execute('SELECT COUNT(*) FROM event_risk_outbox WHERE delivered_at IS NULL AND expires_at>?',
                                             (now.isoformat(),)).fetchone()[0]
        return result


def format_event_row(event, now=None, config=None):
    """Annotate persisted evidence for read-only APIs without opening a database."""
    service = EventRiskService.__new__(EventRiskService)
    service.config = config or SimpleNamespace()
    now = _stamp(now if now is not None else datetime.now(UTC))
    row = dict(event)
    row.update(title=row.get('headline') or row.get('event_type') or row.get('kind'),
               scheduled_at=row.get('event_at'), paper_action='INFORMATIONAL',
               entry_blocked=False, material=False)
    if row.get('status') == 'informational' and not row.get('published_at'):
        row['risk_reason'] = 'Original publication time is unconfirmed; an update timestamp alone does not trigger trading action'
    if row.get('date_precision') == 'date' and row.get('event_at'):
        try:
            row['scheduled_at'] = str(row.get('event_date') or (row.get('metadata') or {}).get('event_date')
                                      or _stamp(row['event_at']).astimezone(ET).date())
        except (TypeError, ValueError):
            row['scheduled_at'] = None
    kind = event.get('event_type') or event.get('kind')
    is_calendar = kind in {'earnings', 'fed', 'inflation', 'jobs'} and event.get('status') != 'published'
    try:
        evidence = service._calendar_event(event, now) if is_calendar else service._adverse(event, now)
        if evidence:
            row.update(entry_blocked=evidence['active'], material=evidence['kind'] == 'adverse_news',
                       risk_reason=evidence['reason'], blocked_until=evidence['blocked_until'])
            if evidence.get('window_basis'):
                row['window_basis'] = evidence['window_basis']
            if evidence['active']:
                row['paper_action'] = 'PAUSE / REVIEW'
        elif is_calendar:
            row.update(paper_action='COVERAGE UNKNOWN', risk_reason='Calendar timing is unknown, stale or not precise enough')
    except (KeyError, TypeError, ValueError, OverflowError):
        row.update(paper_action='COVERAGE UNKNOWN', risk_reason='Evidence timing could not be validated')
    return row
