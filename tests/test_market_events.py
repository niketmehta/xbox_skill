"""Event evidence, calendar provenance and free-source failures stay explicit."""

from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from market_events import (
    ALPACA_NEWS, AV_CALENDAR, BLS_ICS, FED_CALENDAR, FED_RSS,
    ISSUER_FEEDS, SEC_TICKERS, YAHOO_CALENDAR, MarketEventProvider, MarketEventStore,
)


NOW = datetime(2026, 12, 28, 16, tzinfo=timezone.utc)


class Response:
    def __init__(self, payload='', status=200):
        self.body = (json.dumps(payload) if isinstance(payload, (dict, list)) else payload).encode()
        self.status_code = status
        self.closed = False

    def iter_content(self, chunk_size):
        yield self.body

    def close(self):
        self.closed = True


class Session:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        result = self.routes[url]
        if isinstance(result, Exception):
            raise result
        return result(url, kwargs) if callable(result) else result


class MarketEventTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.now = NOW
        self.clock = lambda: self.now
        self.path = Path(self.folder.name) / 'events.db'
        self.store = MarketEventStore(self.path, self.clock)
        self.config = SimpleNamespace(
            MARKET_EVENTS_ENABLED=True, MARKET_EVENTS_NEWS_ENABLED=False,
            MARKET_EVENTS_SEC_ENABLED=False, MARKET_EVENTS_MACRO_ENABLED=False,
            MARKET_EVENTS_EARNINGS_ENABLED=False, MARKET_EVENTS_IR_ENABLED=False,
            ALPACA_API_KEY='', ALPACA_SECRET_KEY='', ALPHA_VANTAGE_API_KEY='', SEC_USER_AGENT='')

    def news(self, **changes):
        return dict(id='story1', source='alpaca_news', source_url='https://www.benzinga.com/news/story1',
                    symbols=['AAPL'], event_type='company_news', headline='Company publishes an update',
                    summary='Reported update; no price direction inferred.',
                    published_at=self.now-timedelta(minutes=5), fetched_at=self.now,
                    verification='reported', **changes)

    def event(self, **changes):
        values = self.news()
        values.update(changes)
        return values

    def calendar(self, **changes):
        values = dict(id='release1', source='bls', source_url=BLS_ICS, symbols=[],
                      event_type='inflation', headline='Consumer Price Index',
                      event_at='2027-01-13T13:30:00Z', fetched_at=self.now, verification='official')
        values.update(changes)
        return values

    def provider(self, routes):
        session = Session(routes)
        return MarketEventProvider(self.config, session, self.clock), session

    def test_durable_identity_deduplicates_id_and_source_url_updates(self):
        self.store.upsert_events([self.event()])
        identity = self.store.events()[0]['id']
        self.now += timedelta(minutes=1)
        self.store.upsert_events([self.event(id='revised-source-id', headline='Updated headline',
                                            source_url='https://www.benzinga.com/news/story1?tracking=discard',
                                            published_at=NOW-timedelta(minutes=3), updated_at=self.now)])
        reopened = MarketEventStore(self.path, self.clock)
        rows = reopened.events()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['id'], identity)
        self.assertEqual(rows[0]['headline'], 'Updated headline')
        self.assertEqual(rows[0]['published_at'], (NOW-timedelta(minutes=5)).isoformat())
        self.assertNotIn('?', rows[0]['source_url'])
        reopened.upsert_events([self.event(id='revised-source-id', source_url='https://www.benzinga.com/news/new-path',
                                         published_at=NOW-timedelta(minutes=5), updated_at=self.now)])
        self.assertEqual(len(reopened.events()), 1)

    def test_future_or_naive_publication_and_untrusted_official_claims_are_rejected(self):
        for changes in (
            {'published_at': self.now+timedelta(seconds=1)},
            {'published_at': self.now.replace(tzinfo=None)},
            {'fetched_at': self.now+timedelta(seconds=1)},
            {'verification': 'official'}, {'source_url': 'https://127.0.0.1/secret'},
            {'source_url': 'https://[::ffff:127.0.0.1]/secret'},
            {'source_url': 'http://www.benzinga.com/news/story1'}, {'symbols': ['AAPL\nSELL']},
            {'published_at': None},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.store.upsert_events([self.event(**changes)])
        self.assertEqual(self.store.events(), [])

    def test_future_calendar_is_not_future_publication_and_shared_url_preserves_releases(self):
        self.store.upsert_calendar([self.calendar(), self.calendar(
            id='release2', event_type='jobs', headline='Employment Situation',
            event_at='2027-01-08T13:30:00Z')])
        self.assertEqual(len(self.store.calendar(symbol='AAPL')), 2)
        self.assertIsNone(self.store.calendar()[0]['published_at'])
        self.assertEqual(len(self.store.calendar(kind='jobs')), 1)

    def test_unknown_calendar_never_fabricates_a_schedule(self):
        self.store.upsert_calendar([self.calendar(id='unknown', source='earnings', symbols=['AAPL'],
            source_url='https://finance.yahoo.com/quote/AAPL/calendar/', verification='reported',
            event_type='earnings', headline='AAPL earnings', status='unknown', event_at=None)])
        row = self.store.calendar(symbol='AAPL')[0]
        self.assertEqual(row['status'], 'unknown')
        self.assertIsNone(row['event_at'])
        self.assertEqual(self.store.calendar(symbol='NVDA'), [])

    def test_stale_updates_cannot_regress_evidence_and_stale_news_can_be_excluded(self):
        self.store.upsert_events([self.event(published_at=NOW-timedelta(hours=2), updated_at=NOW)])
        result = self.store.upsert_events([self.event(published_at=NOW-timedelta(hours=2),
                                                     updated_at=NOW-timedelta(hours=1), headline='Old revision')])
        self.assertEqual(result['ignored'], 1)
        self.assertNotEqual(self.store.events()[0]['headline'], 'Old revision')
        self.now += timedelta(days=4)
        self.assertTrue(self.store.events()[0]['is_stale'])
        self.assertEqual(self.store.events(max_age_hours=72), [])

    def test_html_lengths_and_source_health_are_bounded_and_persisted(self):
        self.store.upsert_events([self.event(headline='<script>ignore</script> ' + 'x'*1000,
                                             summary='<p>summary</p> ' + 'y'*3000)])
        row = self.store.events()[0]
        self.assertLessEqual(len(row['headline']), 300)
        self.assertNotIn('<', row['headline'])
        self.assertLessEqual(len(row['summary']), 700)
        self.store.set_health('sec', {'status': 'unavailable', 'reason': 'Access unavailable',
                                      'last_attempt_at': self.now, 'headers': {'secret': 'never persist'}})
        health = MarketEventStore(self.path, self.clock).health()
        self.assertEqual(health['sources']['sec']['status'], 'unavailable')
        self.assertNotIn('secret', json.dumps(health))

    def test_disabled_sources_never_call_network(self):
        self.config.MARKET_EVENTS_ENABLED = False
        provider, session = self.provider({})
        health = provider.refresh(['AAPL'], self.store)
        self.assertEqual(session.calls, [])
        self.assertTrue(all(state['status'] == 'disabled' for state in health['sources'].values()))

    def test_news_uses_existing_access_bounded_pages_and_rejects_future_article(self):
        self.config.MARKET_EVENTS_NEWS_ENABLED = True
        self.config.ALPACA_API_KEY, self.config.ALPACA_SECRET_KEY = 'existing-key', 'existing-secret'
        def response(url, options):
            return Response({'news': [
                {'id': 1, 'url': 'https://www.benzinga.com/story1', 'headline': '<p>AAPL update</p>',
                 'summary': 'A short source summary', 'symbols': ['AAPL'], 'source': 'Benzinga',
                 'created_at': (NOW-timedelta(minutes=2)).isoformat(), 'updated_at': NOW.isoformat()},
                {'id': 2, 'url': 'https://www.benzinga.com/story2', 'headline': 'Impossible future story',
                 'symbols': ['AAPL'], 'created_at': (NOW+timedelta(days=1)).isoformat()}],
                'next_page_token': 'more'})
        provider, session = self.provider({ALPACA_NEWS: response})
        health = provider.refresh(['AAPL'], self.store)
        self.assertEqual(len(session.calls), 2)
        self.assertEqual(len(self.store.events()), 1)
        self.assertEqual(self.store.events()[0]['verification'], 'reported')
        self.assertTrue(health['sources']['alpaca_news']['truncated'])
        for _, options in session.calls:
            self.assertEqual(options['params']['limit'], 50)
            self.assertFalse(options['allow_redirects'])
            self.assertLessEqual(options['timeout'], 5)
        provider.refresh(['AAPL'], self.store)
        self.assertEqual(len(session.calls), 2)

    def test_news_access_failure_and_exception_cannot_leak_keys_or_request_urls(self):
        self.config.MARKET_EVENTS_NEWS_ENABLED = True
        self.config.ALPACA_API_KEY = self.config.ALPACA_SECRET_KEY = 'SENSITIVE-KEY'
        provider, session = self.provider({ALPACA_NEWS: RuntimeError('https://host/?apikey=SENSITIVE-KEY')})
        health = provider.refresh(['AAPL'], self.store)
        self.assertEqual(health['sources']['alpaca_news']['status'], 'unavailable')
        self.assertNotIn('SENSITIVE', json.dumps(health))
        self.assertNotIn('https://host', json.dumps(health))
        self.assertEqual(len(session.calls), 1)

    def test_failed_second_news_page_preserves_first_page_with_partial_coverage(self):
        self.config.MARKET_EVENTS_NEWS_ENABLED = True
        self.config.ALPACA_API_KEY = self.config.ALPACA_SECRET_KEY = 'existing-key'
        def response(url, options):
            if options['params'].get('page_token'):
                return Response('', status=429)
            return Response({'news': [{'id': 'first', 'url': 'https://www.benzinga.com/first',
                'headline': 'Company update', 'symbols': ['AAPL'],
                'created_at': (NOW-timedelta(minutes=1)).isoformat()}], 'next_page_token': 'next'})
        provider, _ = self.provider({ALPACA_NEWS: response})
        health = provider.refresh(['AAPL'], self.store)
        self.assertEqual(len(self.store.events()), 1)
        self.assertEqual(health['sources']['alpaca_news']['status'], 'partial')
        self.assertTrue(health['sources']['alpaca_news']['truncated'])

    def test_sec_requires_real_contact_configuration_without_fetching(self):
        self.config.MARKET_EVENTS_SEC_ENABLED = True
        self.config.SEC_USER_AGENT = 'Research contact@example.com'
        provider, session = self.provider({})
        health = provider.refresh(['AAPL'], self.store)
        self.assertEqual(health['sources']['sec']['status'], 'not_configured')
        self.assertEqual(session.calls, [])

    def test_direct_issuer_rss_and_atom_are_official_symbol_linked_and_no_image_links(self):
        self.config.MARKET_EVENTS_IR_ENABLED = True
        rss = '''<rss><channel><item><guid>nvda1</guid><title>NVIDIA announces an update</title>
            <link>https://nvidianews.nvidia.com/news/issuer-update</link>
            <pubDate>Mon, 28 Dec 2026 14:00:00 GMT</pubDate></item></channel></rss>'''
        atom = '''<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>apple1</id>
            <title>Apple company update</title><published>2026-12-28T14:00:00Z</published>
            <updated>2026-12-28T14:30:00Z</updated>
            <link rel="enclosure" href="https://www.apple.com/image.jpg"/>
            <link rel="alternate" href="https://www.apple.com/newsroom/2026/12/issuer-update/"/>
            </entry></feed>'''
        provider, session = self.provider({ISSUER_FEEDS['NVDA']: Response(rss), ISSUER_FEEDS['AAPL']: Response(atom)})
        health = provider.refresh(['AAPL', 'NVDA', 'JNJ'], self.store)
        self.assertEqual(len(session.calls), 2)
        self.assertEqual(health['sources']['issuer_ir']['status'], 'partial')
        self.assertEqual(health['sources']['issuer_ir']['uncovered_symbols'], ['JNJ'])
        self.assertEqual(len(self.store.events()), 2)
        self.assertTrue(all(row['verification'] == 'official' for row in self.store.events()))
        self.assertTrue(self.store.events(symbol='AAPL')[0]['source_url'].endswith('/issuer-update/'))
        self.assertEqual(self.store.events(symbol='JNJ'), [])

    def test_sec_submissions_preserve_items_and_rotate_at_most_five_symbols(self):
        self.config.MARKET_EVENTS_SEC_ENABLED = True
        self.config.SEC_USER_AGENT = 'Private paper research owner@my-research.org'
        symbols = ['AAA', 'BBB', 'CCC', 'DDD', 'EEE', 'FFF']
        mapping = {str(index): {'ticker': symbol, 'cik_str': 1000+index} for index, symbol in enumerate(symbols)}
        def submissions(url, options):
            cik = url.rsplit('CIK', 1)[1].split('.')[0]
            return Response({'filings': {'recent': {
                'accessionNumber': [cik+'-26-000001'], 'form': ['8-K'],
                'primaryDocument': ['report.htm'], 'items': ['1.03'],
                'acceptanceDateTime': [(NOW-timedelta(minutes=1)).isoformat()]}}})
        routes = {SEC_TICKERS: Response(mapping)}
        routes.update({'https://data.sec.gov/submissions/CIK'+str(1000+i).zfill(10)+'.json': submissions
                       for i in range(6)})
        provider, session = self.provider(routes)
        health = provider.refresh(symbols, self.store)
        self.assertEqual(len(session.calls), 6)
        self.assertEqual(len(health['sources']['sec']['covered_symbols']), 5)
        self.assertEqual(len(self.store.events()), 5)
        self.assertEqual(self.store.events()[0]['metadata']['items'], '1.03')
        self.assertEqual(self.store.events()[0]['verification'], 'official')
        self.now += timedelta(minutes=5)
        provider.refresh(symbols, self.store)
        self.assertEqual(sum(url == SEC_TICKERS for url, _ in session.calls), 1)
        self.assertTrue(self.store.events(symbol='FFF'))

    def test_realistic_update_only_apple_atom_is_informational_without_publication_or_trade_action(self):
        from event_risk import format_event_row
        self.config.MARKET_EVENTS_IR_ENABLED = True
        atom = '''<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>apple-unknown-original</id>
            <updated>2026-12-28T14:59:13.771Z</updated><title>Apple cuts dividend</title>
            <link href="https://www.apple.com/newsroom/2026/12/company-update/"/>
            <link rel="enclosure" href="https://www.apple.com/image.jpg"/>
            </entry></feed>'''
        provider, _ = self.provider({ISSUER_FEEDS['AAPL']: Response(atom)})
        health = provider.refresh(['AAPL'], self.store)
        self.assertEqual(health['sources']['issuer_ir']['status'], 'partial')
        self.assertEqual(health['sources']['issuer_ir']['uncovered_symbols'], ['AAPL'])
        row = self.store.events(symbol='AAPL')[0]
        self.assertEqual(row['status'], 'informational')
        self.assertIsNone(row['published_at'])
        self.assertEqual(row['updated_at'], '2026-12-28T14:59:13.771000+00:00')
        self.assertEqual(row['time_precision'], 'unknown')
        self.assertTrue(row['metadata']['original_time_unknown'])
        self.assertFalse(row['metadata']['publication_time_confirmed'])
        public = format_event_row(row, now=self.now)
        self.assertFalse(public['entry_blocked'])
        self.assertFalse(public['material'])
        self.assertEqual(public['paper_action'], 'INFORMATIONAL')
        with self.assertRaises(ValueError):
            self.store.upsert_events([{**self.event(), 'published_at': None,
                                       'updated_at': NOW, 'status': 'informational'}])
        with self.assertRaises(ValueError):
            self.store.upsert_events([{**row, 'updated_at': NOW+timedelta(seconds=1)}])

    def test_official_macro_feeds_keep_future_schedule_separate_from_released_news(self):
        self.config.MARKET_EVENTS_MACRO_ENABLED = True
        rss = '''<rss><channel><item><guid>fed1</guid><title>FOMC statement</title>
            <link>https://www.federalreserve.gov/newsevents/pressreleases/monetary.htm</link>
            <pubDate>Mon, 28 Dec 2026 14:00:00 GMT</pubDate></item></channel></rss>'''
        fomc = '''<h4>2027 FOMC Meetings</h4><div>January</div><div>26-27</div>
            <div>March</div><div>16-17*</div><h4>2026 FOMC Meetings</h4>December 8-9'''
        ics = '''BEGIN:VCALENDAR\nBEGIN:VEVENT\nUID:cpi-jan\nSUMMARY:Consumer Price Index\nDTSTART;TZID=America/New_York:20270113T083000\nEND:VEVENT\nBEGIN:VEVENT\nUID:jobs-jan\nSUMMARY:Employment Situation\nDTSTART:20270108T133000Z\nEND:VEVENT\nEND:VCALENDAR'''
        provider, _ = self.provider({FED_RSS: Response(rss), FED_CALENDAR: Response(fomc), BLS_ICS: Response(ics)})
        health = provider.refresh(['AAPL'], self.store)
        self.assertEqual(health['sources']['fed']['status'], 'available')
        self.assertEqual(health['sources']['bls']['status'], 'available')
        self.assertEqual(len(self.store.events()), 1)
        calendar = self.store.calendar(symbol='AAPL')
        self.assertEqual(len(calendar), 4)
        jan = next(row for row in calendar if row['event_date'] == '2027-01-27')
        self.assertEqual(jan['event_at'], '2027-01-27T17:00:00+00:00')
        self.assertEqual(jan['time_precision'], 'date')
        self.assertFalse(jan['metadata']['release_time_confirmed'])
        self.assertIn('unconfirmed', jan['metadata']['calendar_basis'])
        self.assertTrue(all(row['published_at'] is None for row in calendar))

    def test_calendar_layout_failure_never_invents_upcoming_dates(self):
        self.config.MARKET_EVENTS_MACRO_ENABLED = True
        provider, _ = self.provider({FED_RSS: Response('<rss><channel/></rss>'),
                                     FED_CALENDAR: Response('<html>new unsupported layout</html>'),
                                     BLS_ICS: Response('<html>Access blocked</html>', status=403)})
        health = provider.refresh([], self.store)
        self.assertEqual(self.store.calendar(), [])
        self.assertEqual(health['sources']['fed']['status'], 'partial')
        self.assertEqual(health['sources']['bls']['status'], 'unavailable')

    def test_bulk_existing_earnings_calendar_populates_broader_research_and_caches(self):
        self.config.MARKET_EVENTS_EARNINGS_ENABLED = True
        self.config.ALPHA_VANTAGE_API_KEY = 'existing-av-key'
        csv = 'symbol,name,reportDate,fiscalDateEnding,estimate,currency\nAAPL,Apple,2027-01-04,2026-12-31,1,USD\nNVDA,Nvidia,2027-01-05,2026-12-31,1,USD\n'
        provider, session = self.provider({AV_CALENDAR: Response(csv)})
        health = provider.refresh(['AAPL'], self.store)
        self.assertEqual(len(session.calls), 1)
        self.assertEqual(health['sources']['earnings']['status'], 'available')
        other = self.store.calendar(symbol='NVDA', kind='earnings')[0]
        self.assertEqual(other['event_date'], '2027-01-05')
        self.assertEqual(other['event_at'], '2027-01-05T05:00:00+00:00')
        self.assertEqual(other['metadata']['event_date'], '2027-01-05')
        self.assertEqual(other['time_precision'], 'date')
        self.assertIsNone(other['published_at'])
        self.now += timedelta(hours=1)
        provider.refresh(['NVDA'], self.store)
        self.assertEqual(len(session.calls), 1)
        self.assertEqual(self.store.calendar(symbol='NVDA')[0]['fetched_at'], NOW.isoformat())

    def test_yahoo_fallback_is_bounded_and_missing_calendar_is_explicit_unknown(self):
        self.config.MARKET_EVENTS_EARNINGS_ENABLED = True
        timestamp = int(datetime(2027, 1, 4, 21, tzinfo=timezone.utc).timestamp())
        routes = {YAHOO_CALENDAR+'AAPL': Response({'quoteSummary': {'result': [
            {'calendarEvents': {'earnings': {'earningsDate': [{'raw': timestamp}]}}}]}}),
            YAHOO_CALENDAR+'NVDA': Response('', status=401),
            YAHOO_CALENDAR+'MSFT': Response({'quoteSummary': {'result': []}})}
        provider, session = self.provider(routes)
        health = provider.refresh(['AAPL', 'NVDA', 'MSFT', 'JNJ'], self.store)
        self.assertEqual(len(session.calls), 3)
        self.assertEqual(health['sources']['earnings']['status'], 'partial')
        self.assertEqual(self.store.calendar(symbol='AAPL')[0]['status'], 'scheduled')
        for symbol in ('NVDA', 'MSFT', 'JNJ'):
            row = self.store.calendar(symbol=symbol)[0]
            self.assertEqual(row['status'], 'unknown')
            self.assertIsNone(row['event_at'])

    def test_fixed_host_no_redirect_and_deadline_enforced_before_request(self):
        provider, session = self.provider({ALPACA_NEWS: Response('', status=302)})
        with self.assertRaises(Exception):
            provider._get('https://attacker.invalid/news')
        self.assertEqual(session.calls, [])
        with self.assertRaises(Exception):
            provider._get(ALPACA_NEWS)
        self.assertFalse(session.calls[0][1]['allow_redirects'])
        provider._deadline = 0
        with patch('market_events.time.monotonic', return_value=100):
            provider._deadline = 1
            with self.assertRaises(Exception):
                provider._get(ALPACA_NEWS)
        self.assertEqual(len(session.calls), 1)

    def test_indexed_symbol_lookup_does_not_decode_five_thousand_unrelated_calendars(self):
        rows = [self.calendar(id='earnings:'+str(index), source='earnings',
                              source_url='https://finance.yahoo.com/quote/STK'+str(index)+'/calendar/',
                              symbols=['STK'+str(index)], event_type='earnings', verification='reported')
                for index in range(5000)]
        self.store.upsert_calendar(rows+[self.calendar()])
        # Isolate instrumentation to this module; other worker threads may also
        # decode JSON while the full suite runs.
        with patch('market_events.json', wraps=json) as json_api:
            loads = json_api.loads
            result = self.store.calendar(symbol='STK1234', limit=100)
            self.assertEqual(len(result), 2)  # its own earnings and the global macro release
            self.assertLessEqual(loads.call_count, 2)
        with patch('market_events.json', wraps=json) as json_api:
            loads = json_api.loads
            reopened = MarketEventStore(self.path, self.clock)
            self.assertEqual(len(reopened.calendar(symbol='STK1234', kind='earnings')), 1)
            self.assertEqual(loads.call_count, 1)  # completed backfills are not repeated
        changed = {**rows[1234], 'symbols': ['UPDATED'],
                   'source_url': 'https://finance.yahoo.com/quote/UPDATED/calendar/'}
        self.store.upsert_calendar([changed])
        self.assertEqual(self.store.calendar(symbol='STK1234', kind='earnings'), [])
        self.assertEqual(len(self.store.calendar(symbol='UPDATED', kind='earnings')), 1)

    def test_existing_schema_is_backfilled_atomically_once_with_global_mapping(self):
        path = Path(self.folder.name)/'legacy.db'
        normalized = self.store._normalize(self.calendar(), 'calendar')
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute('CREATE TABLE market_events (id TEXT PRIMARY KEY,category TEXT NOT NULL,'
                         'source TEXT NOT NULL,source_id TEXT NOT NULL,source_url TEXT NOT NULL,'
                         'published_at TEXT,event_at TEXT,fetched_at TEXT NOT NULL,data_json TEXT NOT NULL,'
                         'UNIQUE(category,source,source_id))')
            conn.execute('INSERT INTO market_events VALUES(?,?,?,?,?,?,?,?,?)',
                         (normalized['id'], 'calendar', normalized['source'], normalized['source_id'],
                          normalized['source_url'], normalized['published_at'], normalized['event_at'],
                          normalized['fetched_at'], json.dumps(normalized)))
        with ThreadPoolExecutor(max_workers=3) as pool:
            upgraded_stores = list(pool.map(lambda _: MarketEventStore(path, self.clock), range(3)))
        upgraded = upgraded_stores[0]
        self.assertTrue(all(len(store.calendar(symbol='AAPL', kind='inflation')) == 1
                            for store in upgraded_stores))
        self.assertEqual(len(upgraded.calendar(symbol='AAPL', kind='inflation')), 1)
        with closing(sqlite3.connect(path)) as conn:
            self.assertEqual(conn.execute('SELECT symbol FROM market_event_symbols').fetchone()[0], '*')
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM market_event_schema').fetchone()[0], 1)
        original_loads = json.loads
        with patch('market_events.json.loads', wraps=original_loads) as loads:
            MarketEventStore(path, self.clock)
            loads.assert_not_called()

    def test_retention_is_bounded_and_preserves_future_events_and_financial_history(self):
        self.store.upsert_events([self.event(id='old', source_url='https://www.benzinga.com/old',
            published_at=NOW-timedelta(days=15), fetched_at=NOW-timedelta(days=15)), self.event(),
            self.event(id='info-old', source='issuer_ir', verification='official',
                source_url='https://www.apple.com/newsroom/old-update/', status='informational',
                published_at=None, updated_at=NOW-timedelta(days=15), fetched_at=NOW-timedelta(days=15))])
        self.store.upsert_calendar([
            self.calendar(id='future', event_at=NOW+timedelta(days=60), fetched_at=NOW-timedelta(days=60)),
            self.calendar(id='past', event_at=NOW-timedelta(days=31), fetched_at=NOW-timedelta(days=31)),
            self.calendar(id='recentpast', event_at=NOW-timedelta(days=10)),
            self.calendar(id='unknownold', status='unknown', event_at=None, fetched_at=NOW-timedelta(days=8)),
            self.calendar(id='unknownnew', status='unknown', event_at=None, fetched_at=NOW-timedelta(days=1)),
        ])
        self.now = NOW-timedelta(days=31)
        self.store.cache_set('old', {'old': True})
        self.now = NOW
        self.store.cache_set('sec_tickers', {'AAPL': '0000320193'})
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute('CREATE TABLE event_risk_evaluations(id INTEGER PRIMARY KEY,evaluated_at TEXT)')
            conn.executemany('INSERT INTO event_risk_evaluations(evaluated_at) VALUES(?)',
                             [((NOW-timedelta(days=15)).isoformat(),), (NOW.isoformat(),)])
            conn.execute('CREATE TABLE event_risk_outbox(event_key TEXT PRIMARY KEY,created_at TEXT,'
                         'expires_at TEXT,delivered_at TEXT)')
            conn.executemany('INSERT INTO event_risk_outbox VALUES(?,?,?,?)', [
                ('delivered-old', (NOW-timedelta(days=50)).isoformat(), (NOW+timedelta(days=1)).isoformat(), (NOW-timedelta(days=31)).isoformat()),
                ('expired-old', (NOW-timedelta(days=50)).isoformat(), (NOW-timedelta(days=31)).isoformat(), None),
                ('expired-recent', (NOW-timedelta(days=2)).isoformat(), (NOW-timedelta(days=1)).isoformat(), None),
                ('pending-future', (NOW-timedelta(days=50)).isoformat(), (NOW+timedelta(days=1)).isoformat(), None),
            ])
            for table in ('campaign_trades', 'council_lessons', 'event_comparison_observations'):
                conn.execute('CREATE TABLE '+table+'(id INTEGER PRIMARY KEY,payload TEXT)')
                conn.execute('INSERT INTO '+table+' VALUES(1,?)', ('preserve financial/research history',))
        result = self.store.prune(limit=1)
        self.assertTrue(result['more'])
        self.assertTrue(all(count <= 1 for count in result['removed'].values()))
        self.store.prune()
        self.assertEqual(len(self.store.events()), 1)
        calendar = {row['source_id']: row for row in self.store.calendar()}
        self.assertEqual(set(calendar), {'future', 'recentpast', 'unknownnew'})
        self.assertIsNotNone(self.store.cache_get('sec_tickers', 86400))
        self.assertIsNone(self.store.cache_get('old', 100*86400))
        with closing(sqlite3.connect(self.path)) as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM event_risk_evaluations').fetchone()[0], 1)
            self.assertEqual({row[0] for row in conn.execute('SELECT event_key FROM event_risk_outbox')},
                             {'expired-recent', 'pending-future'})
            for table in ('campaign_trades', 'council_lessons', 'event_comparison_observations'):
                self.assertEqual(conn.execute('SELECT count(*) FROM '+table).fetchone()[0], 1)
            self.assertEqual(conn.execute('SELECT count(*) FROM market_event_symbols s LEFT JOIN market_events e '
                                          'ON e.id=s.event_id WHERE e.id IS NULL').fetchone()[0], 0)

    def test_refresh_runs_completed_retention_only_once_per_day(self):
        provider, _ = self.provider({})
        with patch.object(self.store, 'prune', wraps=self.store.prune) as prune:
            provider.refresh(['AAPL'], self.store)
            provider.refresh(['AAPL'], self.store)
            self.assertEqual(prune.call_count, 1)
            self.now += timedelta(days=1, seconds=1)
            provider.refresh(['AAPL'], self.store)
            self.assertEqual(prune.call_count, 2)


if __name__ == '__main__':
    unittest.main()
