from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sqlite3
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from event_risk import EventRiskService, format_event_row


NOW = datetime(2027, 1, 4, 16, tzinfo=timezone.utc)


class Store:
    def __init__(self, path):
        self.db_path, self.news, self.schedule = path, [], []

    def events(self, **kwargs):
        return list(self.news)

    def calendar(self, **kwargs):
        return list(self.schedule)

    def health(self):
        return {'sources': {'alpaca_news': {'status': 'available'}}}


def news(**changes):
    return {'id': 'news-1', 'source': 'alpaca_news', 'source_url': 'https://example.com/report',
            'symbols': ['ABC'], 'event_type': 'news', 'headline': 'ABC cuts its quarterly dividend',
            'published_at': (NOW-timedelta(minutes=10)).isoformat(), 'fetched_at': NOW.isoformat(),
            'verification': 'reported', 'status': 'published', **changes}


def calendar(**changes):
    return {'id': 'calendar-1', 'source': 'fed', 'source_url': 'https://www.federalreserve.gov/calendar.htm',
            'symbols': [], 'event_type': 'fed', 'headline': 'FOMC decision', 'event_at': NOW.isoformat(),
            'fetched_at': '2027-01-04T12:00:00+00:00', 'verification': 'official', 'status': 'scheduled',
            'date_precision': 'datetime', **changes}


class EventRiskTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.now = NOW
        self.path = Path(self.folder.name) / 'events.db'
        self.store = Store(self.path)
        self.config = SimpleNamespace(EVENT_RISK_ENABLED=True, MARKET_EVENTS_DB_PATH=str(self.path))
        self.notifications = Mock()
        self.notifications.send_openclaw_whatsapp.return_value = True
        self.service = EventRiskService(self.config, self.store, lambda: self.now, self.notifications)

    def test_disabled_mode_creates_no_database_or_source_queries(self):
        path = Path(self.folder.name) / 'disabled.db'
        store = Mock()
        service = EventRiskService(SimpleNamespace(EVENT_RISK_ENABLED=False), store=store, db_path=path)
        self.assertTrue(service.entry_check('ABC', 'trading', NOW)['eligible'])
        self.assertEqual(service.scan({'trading': ['ABC']})['status'], 'disabled')
        store.events.assert_not_called()
        self.assertFalse(path.exists())

    def test_reported_material_headline_pauses_only_matching_new_entries_temporarily(self):
        self.store.news = [news()]
        result = self.service.entry_check('ABC', 'trading')
        self.assertFalse(result['eligible'])
        self.assertIn('not been independently confirmed', result['reasons'][0])
        self.assertTrue(self.service.entry_check('XYZ', 'trading')['eligible'])
        self.now = NOW + timedelta(hours=2)
        self.assertTrue(self.service.entry_check('ABC', 'trading')['eligible'])

    def test_generic_8k_is_informational_but_specific_official_items_prompt_review(self):
        event = news(source='sec', headline='ABC 8-K current report', verification='official', metadata={'items': ['2.02']})
        self.store.news = [event]
        self.assertTrue(self.service.entry_check('ABC', 'dividend')['eligible'])
        self.assertEqual(format_event_row(event, NOW)['paper_action'], 'INFORMATIONAL')
        event['metadata']['items'] = ['1.03']
        self.assertFalse(self.service.entry_check('ABC', 'dividend')['eligible'])

    def test_negation_speculation_and_mixed_irrelevant_keywords_cannot_invent_adversity(self):
        for headline in ('ABC denies dividend cut rumors', 'Analyst cuts ABC price target',
                         'ABC may cut its guidance', 'ABC gains as no dividend cut expected',
                         'ABC raises guidance; analyst cuts target', 'ABC cuts costs and raises dividend'):
            with self.subTest(headline=headline):
                self.store.news = [news(headline=headline)]
                self.assertTrue(self.service.entry_check('ABC', 'trading')['eligible'])

    def test_republished_old_incident_and_old_or_future_publication_do_not_restart_pause(self):
        for changes in ({'event_at': (NOW-timedelta(days=4)).isoformat()},
                        {'published_at': (NOW-timedelta(days=5)).isoformat()},
                        {'published_at': (NOW+timedelta(minutes=1)).isoformat()},
                        {'published_at': '2027-01-04T16:00:00'}, {'symbols': []}):
            with self.subTest(changes=changes):
                event = news()
                event.update(changes)
                self.store.news = [event]
                self.assertTrue(self.service.entry_check('ABC', 'trading')['eligible'])

    def test_afterhours_and_weekend_news_cover_next_expected_session_opening_window(self):
        cases = [('2027-01-05T16:05:00-05:00', '2027-01-06T10:00:00-05:00', '2027-01-06T11:30:00-05:00'),
                 ('2027-01-08T16:05:00-05:00', '2027-01-11T10:00:00-05:00', '2027-01-11T11:30:00-05:00'),
                 ('2027-01-09T12:00:00-05:00', '2027-01-11T10:00:00-05:00', '2027-01-11T11:30:00-05:00')]
        for published, check_at, expiry in cases:
            with self.subTest(published=published):
                self.now = datetime.fromisoformat(check_at)
                self.store.news = [news(published_at=published, fetched_at=self.now.isoformat())]
                with patch('requests.sessions.Session.request', side_effect=AssertionError('Entry gate cannot fetch session hours')):
                    check = self.service.entry_check('ABC', 'trading')
                self.assertFalse(check['eligible'])
                self.assertEqual(datetime.fromisoformat(check['events'][0]['blocked_until']), datetime.fromisoformat(expiry))
                self.assertIn('exact session hours unverified', check['events'][0]['window_basis'])
                self.now = datetime.fromisoformat(expiry)
                self.assertTrue(self.service.entry_check('ABC', 'trading')['eligible'])

    def test_common_early_closes_defer_news_to_next_expected_session(self):
        cases = [('2026-12-24T13:05:00-05:00', '2026-12-28T10:00:00-05:00', '2026-12-28T11:30:00-05:00'),
                 ('2026-11-27T13:05:00-05:00', '2026-11-30T10:00:00-05:00', '2026-11-30T11:30:00-05:00'),
                 ('2025-07-03T13:05:00-04:00', '2025-07-07T10:00:00-04:00', '2025-07-07T11:30:00-04:00')]
        for published, check_at, expiry in cases:
            with self.subTest(published=published):
                self.now = datetime.fromisoformat(check_at)
                self.store.news = [news(published_at=published, fetched_at=self.now.isoformat())]
                result = self.service.entry_check('ABC', 'dividend')
                self.assertFalse(result['eligible'])
                self.assertEqual(datetime.fromisoformat(result['events'][0]['blocked_until']), datetime.fromisoformat(expiry))

    def test_regular_session_pause_remains_two_hours_from_original_publication(self):
        published = datetime.fromisoformat('2027-01-05T11:00:00-05:00')
        self.now = published+timedelta(minutes=30)
        self.store.news = [news(published_at=published.isoformat(), fetched_at=self.now.isoformat())]
        result = self.service.entry_check('ABC', 'trading')
        self.assertFalse(result['eligible'])
        self.assertEqual(datetime.fromisoformat(result['events'][0]['blocked_until']), published+timedelta(hours=2))

    def test_updated_today_cannot_renew_expired_afterhours_story(self):
        self.now = datetime.fromisoformat('2027-01-07T10:00:00-05:00')
        self.store.news = [news(published_at='2027-01-05T16:05:00-05:00',
                                updated_at=self.now.isoformat(), fetched_at=self.now.isoformat())]
        self.assertTrue(self.service.entry_check('ABC', 'trading')['eligible'])

    def test_fomc_and_eight_thirty_releases_use_actual_timed_bounded_windows(self):
        self.store.schedule = [calendar(event_at='2027-01-04T14:00:00-05:00')]
        self.now = datetime(2027, 1, 4, 18, tzinfo=timezone.utc)  # 13:00 ET
        self.assertFalse(self.service.entry_check('ABC', 'trading')['eligible'])
        self.now = datetime(2027, 1, 4, 20, 31, tzinfo=timezone.utc)
        self.assertTrue(self.service.entry_check('ABC', 'trading')['eligible'])
        self.store.schedule = [calendar(event_type='inflation', event_at='2027-01-04T08:30:00-05:00')]
        self.now = datetime(2027, 1, 4, 14, 45, tzinfo=timezone.utc)  # 09:45 ET
        self.assertFalse(self.service.entry_check('ABC', 'dividend')['eligible'])
        self.now = datetime(2027, 1, 4, 15, tzinfo=timezone.utc)
        self.assertTrue(self.service.entry_check('ABC', 'dividend')['eligible'])

    def test_date_only_cpi_cannot_invent_release_time(self):
        self.store.schedule = [calendar(date_precision='date', event_type='inflation')]
        result = self.service.entry_check('ABC', 'trading')
        self.assertTrue(result['eligible'])
        self.assertEqual(result['coverage']['status'], 'partial')
        self.assertEqual(format_event_row(self.store.schedule[0], NOW)['paper_action'], 'COVERAGE UNKNOWN')

    def test_date_only_official_fomc_uses_precautionary_day_pause_without_inventing_time(self):
        self.store.schedule = [calendar(date_precision='date', event_date='2027-01-04')]
        self.now = datetime(2027, 1, 4, 13, tzinfo=timezone.utc)
        check = self.service.entry_check('ABC', 'trading')
        self.assertFalse(check['eligible'])
        self.assertIn('release time unconfirmed', check['reasons'][0])
        self.assertIn('date only; time unconfirmed', check['events'][0]['event_at'])
        self.now = datetime(2027, 1, 5, 5, tzinfo=timezone.utc)
        self.assertTrue(self.service.entry_check('ABC', 'trading')['eligible'])

    def test_official_fomc_statement_has_bounded_global_pause_without_rate_inference(self):
        self.store.news = [news(source='fed', source_url='https://www.federalreserve.gov/statement',
                                symbols=[], verification='official', event_type='fed',
                                headline='Federal Reserve issues FOMC statement')]
        check = self.service.entry_check('ABC', 'trading')
        self.assertFalse(check['eligible'])
        self.assertIn('rate direction is not inferred', check['reasons'][0])
        self.assertEqual(format_event_row(self.store.news[0], NOW)['paper_action'], 'PAUSE / REVIEW')
        result = self.service.scan({}, {'trading': ['ABC', 'XYZ']})
        self.assertEqual((result['queued'], result['delivered']), (0, 0))
        self.assertFalse(self.service.entry_check('XYZ', 'trading')['eligible'])
        self.notifications.send_openclaw_whatsapp.assert_not_called()
        self.now = NOW+timedelta(minutes=81)
        self.assertTrue(self.service.entry_check('ABC', 'trading')['eligible'])
        self.store.news = [news(source='fed', symbols=[], verification='official', headline='Federal Reserve releases FOMC minutes')]
        self.assertTrue(self.service.entry_check('ABC', 'trading')['eligible'])

    def test_earnings_window_counts_sessions_and_date_only_precision_is_explicit(self):
        self.store.schedule = [calendar(source='earnings', symbols=['ABC'], symbol='ABC',
                                       event_type='earnings', event_at='2027-01-05T12:00:00-05:00',
                                       date_precision='date')]
        result = self.service.entry_check('ABC', 'trading')
        self.assertFalse(result['eligible'])  # Two prior sessions includes Dec 31, skipping Jan 1.
        self.assertIn('approximate', result['reasons'][0])
        self.now = datetime(2027, 1, 6, 21, tzinfo=timezone.utc)
        self.assertTrue(self.service.entry_check('ABC', 'trading')['eligible'])

    def test_unknown_or_stale_earnings_warns_without_permanent_blanket_stop_unless_required(self):
        for schedule in ([], [calendar(symbols=['ABC'], event_type='earnings', status='unknown', event_at=None)],
                         [calendar(symbols=['ABC'], event_type='earnings', fetched_at=(NOW-timedelta(days=4)).isoformat())]):
            with self.subTest(schedule=schedule):
                self.store.schedule = schedule
                check = self.service.entry_check('ABC', 'trading')
                self.assertTrue(check['eligible'])
                self.assertEqual(check['coverage']['earnings'], 'unknown')
                self.assertTrue(check['coverage']['warnings'])
        self.config.EVENT_RISK_REQUIRE_EARNINGS = True
        self.assertFalse(self.service.entry_check('ABC', 'trading')['eligible'])

    def test_duplicate_evidence_and_successful_delivery_are_durable_across_restarts(self):
        self.store.news = [news(), news()]
        first = self.service.scan({'trading': [{'symbol': 'ABC'}], 'dividend': ['ABC']})
        self.assertEqual((first['queued'], first['delivered'], first['pending']), (2, 2, 0))
        body = self.notifications.send_openclaw_whatsapp.call_args.args[0]
        self.assertIn('GENERAL TRADING | PAPER', body)
        self.assertIn('DIVIDEND INCOME | PAPER', body)
        self.assertIn('SELL REVIEW: ABC', body)
        self.assertIn('no simulated exit recorded', body)
        self.assertIn('Published:', body)
        self.assertIn('https://example.com/report', body)
        self.assertEqual(self.notifications.send_openclaw_whatsapp.call_args.kwargs, {})
        reopened = EventRiskService(self.config, self.store, lambda: NOW, self.notifications)
        self.assertEqual(reopened.scan({'trading': ['ABC'], 'dividend': ['ABC']})['queued'], 0)
        self.assertEqual(self.notifications.send_openclaw_whatsapp.call_count, 1)

    def test_failed_delivery_retries_without_marking_delivered_and_expired_alerts_do_not_send(self):
        self.store.news = [news()]
        self.notifications.send_openclaw_whatsapp.return_value = False
        first = self.service.scan({'trading': ['ABC']})
        self.assertEqual((first['delivered'], first['pending']), (0, 1))
        with closing(sqlite3.connect(self.path)) as conn:
            self.assertIsNone(conn.execute('SELECT delivered_at FROM event_risk_outbox').fetchone()[0])
        self.notifications.send_openclaw_whatsapp.return_value = True
        self.assertEqual(self.service.scan({'trading': ['ABC']})['delivered'], 1)
        self.store.news = [news(id='news-2')]
        self.service.scan({'trading': ['ABC']}, deliver=False)
        self.now = NOW+timedelta(hours=3)
        self.assertEqual(self.service.scan({'trading': ['ABC']})['delivered'], 0)

    def test_legacy_wait_backlog_is_skipped_and_sell_review_message_size_is_bounded(self):
        with closing(sqlite3.connect(self.path)) as conn, conn:
            old = [(f'{index}:WAIT / EVENT REVIEW', 'WAIT / EVENT REVIEW: MARKET') for index in range(12)]
            reviews = [('first:SELL REVIEW', 'SELL REVIEW FIRST '+('x'*1185)),
                       ('second:SELL REVIEW', 'SELL REVIEW SECOND '+('x'*1185))]
            for key, body in old+reviews:
                conn.execute('INSERT INTO event_risk_outbox(event_key,body,created_at,expires_at) VALUES(?,?,?,?)',
                             (key, body, (NOW-timedelta(minutes=1)).isoformat(), (NOW+timedelta(hours=1)).isoformat()))
        self.assertEqual(self.service._deliver(NOW), 1)
        message = self.notifications.send_openclaw_whatsapp.call_args.args[0]
        self.assertTrue(message.startswith('SELL REVIEW'))
        self.assertLessEqual(len(message), 2400)
        result = self.service.scan({})
        self.assertEqual((result['delivered'], result['pending']), (1, 0))
        self.assertEqual(self.service._deliver(NOW), 0)
        self.assertTrue(all('WAIT' not in call.args[0] for call in self.notifications.send_openclaw_whatsapp.call_args_list))
        with closing(sqlite3.connect(self.path)) as conn:
            untouched = conn.execute("SELECT COUNT(*) FROM event_risk_outbox WHERE event_key LIKE '%:WAIT / EVENT REVIEW' "
                                     'AND attempts=0 AND delivered_at IS NULL').fetchone()[0]
            self.assertEqual(untouched, len(old))
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM event_risk_outbox WHERE lease_owner IS NOT NULL').fetchone()[0], 0)

    def test_update_only_issuer_item_is_information_without_a_new_trading_pause(self):
        item = news(source='issuer_ir', status='informational', published_at=None, updated_at=NOW.isoformat())
        self.store.news = [item]
        self.assertTrue(self.service.entry_check('ABC', 'trading')['eligible'])
        shown = format_event_row(item, NOW)
        self.assertEqual(shown['paper_action'], 'INFORMATIONAL')
        self.assertFalse(shown['entry_blocked'])
        self.assertIn('publication time is unconfirmed', shown['risk_reason'])

    def test_watchlist_articles_and_calendar_pauses_are_recorded_without_messages(self):
        self.store.news = [news()]
        self.assertEqual(self.service.scan({}, ['ABC'])['queued'], 0)
        self.store.schedule = [calendar()]
        result = self.service.scan({}, ['ABC'])
        self.assertEqual((result['queued'], result['delivered'], result['pending']), (0, 0, 0))
        self.notifications.send_openclaw_whatsapp.assert_not_called()
        with closing(sqlite3.connect(self.path)) as conn:
            eligible, evidence = conn.execute('SELECT eligible,evidence_json FROM event_risk_evaluations '
                                              'ORDER BY id DESC LIMIT 1').fetchone()
        self.assertEqual(eligible, 0)
        self.assertIn('news-1', evidence)
        self.assertIn('calendar-1', evidence)

    def test_global_macro_pauses_both_books_without_queued_messages(self):
        self.store.schedule = [calendar()]
        watches = {'trading': ['STK'+str(index) for index in range(50)], 'dividend': ['O', 'ADC']}
        result = self.service.scan({}, watches)
        self.assertEqual(len(result['coverage']), 52)
        self.assertEqual((result['queued'], result['delivered']), (0, 0))
        self.notifications.send_openclaw_whatsapp.assert_not_called()
        with closing(sqlite3.connect(self.path)) as conn:
            blocked = dict(conn.execute('SELECT book,COUNT(*) FROM event_risk_evaluations WHERE eligible=0 GROUP BY book'))
        self.assertEqual(blocked, {'trading': 50, 'dividend': 2})

    def test_earnings_pause_applies_only_to_the_named_stock_and_stays_internal(self):
        self.store.schedule = [calendar(event_type='earnings', source='earnings', symbols=['ABC'])]
        result = self.service.scan({}, {'trading': ['ABC'], 'dividend': ['O']})
        self.assertEqual(result['queued'], 0)
        self.notifications.send_openclaw_whatsapp.assert_not_called()
        self.assertFalse(self.service.entry_check('ABC', 'trading')['eligible'])
        self.assertTrue(self.service.entry_check('O', 'dividend')['eligible'])

    def test_decision_evidence_is_recorded_for_later_comparison_not_claimed_as_return(self):
        self.store.news = [news()]
        self.service.entry_check('ABC', 'trading')
        with closing(sqlite3.connect(self.path)) as conn:
            row = conn.execute('SELECT symbol,book,eligible,evidence_json FROM event_risk_evaluations').fetchone()
        self.assertEqual(row[:3], ('ABC', 'trading', 0))
        self.assertIn('news-1', row[3])
        self.assertNotIn('profit', row[3])

    def test_unchanged_worker_checks_do_not_write_full_evidence_each_minute(self):
        self.service.entry_check('ABC', 'trading')
        self.now += timedelta(minutes=1)
        self.service.entry_check('ABC', 'trading')
        with closing(sqlite3.connect(self.path)) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM event_risk_evaluations').fetchone()[0], 1)
        self.store.news = [news()]
        self.service.entry_check('ABC', 'trading')
        with closing(sqlite3.connect(self.path)) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM event_risk_evaluations').fetchone()[0], 2)

    def test_api_annotation_is_pure_and_does_not_claim_news_has_been_verified(self):
        event = news()
        result = format_event_row(event, NOW)
        self.assertEqual(result['paper_action'], 'PAUSE / REVIEW')
        self.assertEqual(result['verification'], 'reported')
        self.assertNotIn('paper_action', event)

    def test_real_persisted_store_contract_reads_without_network_or_article_fetches(self):
        from market_events import MarketEventStore
        store = MarketEventStore(self.path, clock=lambda: NOW)
        store.upsert_events([news()])
        store.upsert_calendar([calendar()])
        service = EventRiskService(self.config, store, lambda: NOW, self.notifications)
        with patch('requests.sessions.Session.request', side_effect=AssertionError('No network in risk checks')):
            result = service.entry_check('ABC', 'trading')
            scan = service.scan({'trading': ['ABC']}, deliver=False)
        self.assertFalse(result['eligible'])
        self.assertEqual(len(result['events']), 2)
        self.assertEqual((scan['queued'], scan['pending']), (1, 1))

    def test_source_failures_warn_and_only_required_calendar_policy_blocks(self):
        self.store.events = Mock(side_effect=RuntimeError('offline'))
        self.store.calendar = Mock(side_effect=RuntimeError('offline'))
        result = self.service.entry_check('ABC', 'trading')
        self.assertTrue(result['eligible'])
        self.assertEqual(result['coverage']['status'], 'partial')
        self.config.EVENT_RISK_REQUIRE_EARNINGS = True
        self.assertFalse(self.service.entry_check('ABC', 'trading')['eligible'])

    def test_global_healthy_source_does_not_claim_uncovered_symbol_has_complete_news(self):
        self.store.health = Mock(return_value={'sources': {'alpaca_news': {
            'status': 'available', 'covered_symbols': ['XYZ']}}})
        result = self.service.entry_check('ABC', 'trading')
        self.assertTrue(result['eligible'])
        self.assertFalse(result['coverage']['comprehensive'])
        self.assertTrue(any('per-symbol coverage' in warning for warning in result['coverage']['warnings']))

    def test_stale_source_health_cannot_claim_fresh_coverage_or_force_blanket_entry_stop(self):
        self.store.health = Mock(return_value={'sources': {'alpaca_news': {
            'status': 'available', 'covered_symbols': ['ABC'], 'is_stale': True}}})
        self.store.schedule = [calendar(event_type='earnings', symbols=['ABC'],
                                        event_at='2027-01-20T12:00:00-05:00')]
        result = self.service.entry_check('ABC', 'trading')
        self.assertTrue(result['eligible'])
        self.assertEqual(result['coverage']['earnings'], 'known')
        self.assertEqual(result['coverage']['status'], 'partial')
        self.assertTrue(any('source health is stale' in warning for warning in result['coverage']['warnings']))

    def test_unexpired_delivery_lease_prevents_concurrent_send_and_recovers_after_expiry(self):
        self.store.news = [news()]
        self.service.scan({'trading': ['ABC']}, deliver=False)
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute('UPDATE event_risk_outbox SET lease_owner=?,lease_until=?',
                         ('another-worker', (NOW+timedelta(minutes=5)).isoformat()))
        self.assertEqual(self.service.scan({'trading': ['ABC']})['delivered'], 0)
        self.notifications.send_openclaw_whatsapp.assert_not_called()
        self.now = NOW+timedelta(minutes=6)
        self.assertEqual(self.service.scan({'trading': ['ABC']})['delivered'], 1)


class EntryGateIntegrationTests(unittest.TestCase):
    def test_blocked_new_candidate_preserves_held_stop_observations_and_ledger_processing(self):
        from swing_scanner import SwingCampaignScanner
        config = SimpleNamespace(EVENT_RISK_ENABLED=True)
        campaign = SimpleNamespace(status=Mock(return_value={'positions': [{'symbol': 'HELD'}], 'start_date': '2027-01-04'}),
                                   process_scan=Mock(return_value={'new_exits': [{'symbol': 'HELD'}]}))
        scanner = SwingCampaignScanner(SimpleNamespace(config=config, swing_campaign=campaign))
        scanner.event_risk = Mock()
        scanner.event_risk.entry_check.return_value = {'eligible': False, 'reasons': ['Known FOMC window'], 'coverage': {}}
        daily = pd.DataFrame({'Close': [200]*6, 'sma50': [150]*6, 'sma200': [100]*6, 'atr': [2]*6})
        scanner._daily = Mock(return_value=daily)
        scanner._fresh_observation = Mock(return_value=({'price': 90, 'observed_at': NOW.isoformat()}, 91))
        scanner._latest_candidates = Mock(return_value=[{'symbol': 'ABC'}])
        scanner._entry = Mock(return_value=({'symbol': 'ABC', 'observed_at': NOW.isoformat()}, None))
        result = scanner.scan(NOW)
        entries, observations = campaign.process_scan.call_args.args
        self.assertEqual(entries, [])
        self.assertIn('HELD', observations)
        self.assertEqual(result['new_exits'][0]['symbol'], 'HELD')
        self.assertIn('FOMC', scanner.last_scan['entry_rejections']['ABC'])

    def test_dividend_gate_preserves_marks_and_never_bypasses_other_entry_safety(self):
        from dividend_portfolio import CANDIDATES, DividendPortfolio
        from dividend_runner import DividendPortfolioMonitor
        with TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            config = SimpleNamespace(EVENT_RISK_ENABLED=True, DIVIDEND_PORTFOLIO_ENABLED=True,
                                     DIVIDEND_PORTFOLIO_START_DATE='2027-01-04')
            portfolio = DividendPortfolio(Path(folder)/'dividend.db', config, clock=lambda: NOW)
            portfolio.record_paper_buy('O', 1, 100, NOW, 'supplied test quote', now=NOW)
            monitor = DividendPortfolioMonitor(config, portfolio, clock=lambda: NOW)
            monitor.event_risk = Mock()
            monitor.event_risk.entry_check.return_value = {'eligible': False, 'reasons': ['Known CPI window'], 'coverage': {}}
            monitor._import_reference = Mock(return_value=(set(CANDIDATES), '2027-01-04', 0))
            monitor._bounds = Mock(return_value=(NOW-timedelta(hours=1), NOW+timedelta(hours=4)))
            monitor._quote = Mock(return_value=({'price': 90, 'observed_at': NOW.isoformat(), 'source': 'supplied test quote'}, NOW))
            monitor._risk_events = monitor._summary_events = monitor._synchronize_events = Mock()
            result = monitor.scan(deliver=False)
            self.assertEqual(len(result['positions']), 1)
            self.assertEqual(result['positions'][0]['last_price'], 90)
            self.assertTrue(result['event_risk_checks'])
            self.assertTrue(all(not row['eligible'] for row in result['event_risk_checks'].values()))


if __name__ == '__main__':
    unittest.main()
