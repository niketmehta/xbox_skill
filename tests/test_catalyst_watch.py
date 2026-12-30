from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock

from catalyst_watch import recent_catalysts
from market_events import MarketEventStore


class CatalystWatchTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 30, 15, 5, tzinfo=timezone.utc)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = MarketEventStore(Path(directory.name) / 'events.sqlite', clock=lambda: self.now)

    def news(self, event_id, **overrides):
        fields = {
            'source_id': event_id, 'source': 'alpaca_news',
            'source_url': f'https://www.benzinga.com/news/{event_id}', 'symbols': ['LNG'],
            'published_at': self.now-timedelta(minutes=3), 'fetched_at': self.now-timedelta(minutes=1),
            'headline': 'Cheniere wins long-term supply contract', 'metadata': {'publisher': 'benzinga'},
        }
        return {**fields, **overrides}

    def test_only_recent_material_single_company_news_prioritizes_watched_symbols(self):
        self.store.upsert_events([
            self.news('catalog', headline='Should you buy Cheniere stock today?'),
            self.news('old', published_at=self.now-timedelta(minutes=31)),
            self.news('cross-company', symbols=['LNG', 'IBM']),
            self.news('speculation', headline='Cheniere reportedly signs supply agreement'),
            self.news('unsourced', metadata={}),
            self.news('as-yet-unfetched', fetched_at=self.now),
            self.news('good'),
        ])
        catalysts = recent_catalysts(self.store, ['LNG', 'IBM'], self.now-timedelta(seconds=30))
        self.assertEqual(set(catalysts), {'LNG'})
        self.assertEqual(catalysts['LNG']['headline'], 'Cheniere wins long-term supply contract')
        self.assertEqual(catalysts['LNG']['source'], 'alpaca_news')
        self.assertTrue(catalysts['LNG']['id'].startswith('alpaca_news:'))

    def test_issuer_announcement_requires_a_confirmed_original_timestamp(self):
        issuer = {
            'source': 'issuer_ir', 'source_url': 'https://nvidianews.nvidia.com/news/results',
            'symbols': ['NVDA'], 'verification': 'official', 'headline': 'NVIDIA reports financial results',
        }
        self.store.upsert_events([
            self.news('issuer-no-time', **issuer, metadata={'publisher_symbol': 'NVDA'}),
        ])
        self.assertEqual(recent_catalysts(self.store, ['NVDA'], self.now), {})
        self.store.upsert_events([
            self.news('issuer-timed', **issuer,
                      metadata={'publisher_symbol': 'NVDA', 'publication_time_confirmed': True}),
        ])
        self.assertEqual(recent_catalysts(self.store, ['NVDA'], self.now)['NVDA']['source'], 'issuer_ir')

    def test_unavailable_news_store_leaves_price_watch_usable(self):
        store = Mock()
        store.events.side_effect = sqlite3.OperationalError('unavailable')
        self.assertEqual(recent_catalysts(store, ['IBM'], self.now), {})
        self.assertEqual(recent_catalysts(None, ['IBM'], self.now), {})


if __name__ == '__main__':
    unittest.main()
