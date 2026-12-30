"""Select recent company announcements for research prioritization."""

from datetime import datetime, timedelta
import re
import sqlite3


_MAX_NEWS_AGE = timedelta(minutes=30)
_MATERIAL_HEADLINE = re.compile(
    r'\b(?:raises?|cuts?|lowers?|withdraws?|issues?|updates?|boosts?|slashes?)\b.{0,45}'
    r'\b(?:guidance|outlook|forecast)\b'
    r'|\b(?:reports?|posts?|announces?|releases?)\b.{0,36}'
    r'\b(?:financial results|quarterly results|quarterly earnings|earnings results)\b'
    r'|\b(?:wins?|awarded|secures?|signs?)\b.{0,45}\b(?:contract|order|supply agreement)\b'
    r'|\b(?:acquires?|to acquire|merger agreement|definitive agreement|'
    r'fda (?:approval|clearance)|chapter 11|data breach|cyberattack)\b',
    re.IGNORECASE,
)
_SPECULATION = re.compile(
    r'\b(?:rumou?rs?|speculation|reportedly|considering|may acquire|in talks|'
    r'what to expect|preview|why .{1,50} (?:shares|stock))\b',
    re.IGNORECASE,
)


def recent_catalysts(store, symbols, now):
    """Return at most one timely, sourced, single-company event per watched symbol.

    Headlines are an invitation to rescore. Their direction is deliberately unclassified.
    """
    wanted = set(symbols)
    if store is None or not wanted:
        return {}
    try:
        events = store.events(now=now, limit=100, max_age_hours=0.5)
    except (sqlite3.Error, ValueError, TypeError):
        return {}
    catalysts = {}
    for event in events:
        names = event.get('symbols') or []
        if len(names) != 1 or names[0] not in wanted or names[0] in catalysts:
            continue
        source, verification = event.get('source'), event.get('verification')
        metadata = event.get('metadata') or {}
        official = (source == 'issuer_ir' and verification == 'official'
                    and metadata.get('publisher_symbol') == names[0]
                    and metadata.get('publication_time_confirmed') is True)
        reported = (source == 'alpaca_news' and verification == 'reported'
                    and bool(metadata.get('publisher')))
        headline = event.get('headline', '')
        if (not (official or reported) or event.get('status') != 'published'
                or event.get('time_precision') != 'instant' or event.get('is_stale')
                or not event.get('id') or not event.get('source_url')
                or not _MATERIAL_HEADLINE.search(headline) or _SPECULATION.search(headline)):
            continue
        try:
            published = datetime.fromisoformat(event['published_at'])
            fetched = datetime.fromisoformat(event['fetched_at'])
            if not (now - _MAX_NEWS_AGE <= published <= fetched <= now):
                continue
        except (KeyError, TypeError, ValueError):
            continue
        catalysts[names[0]] = {'id': event['id'], 'published_at': event['published_at'],
                               'source': source, 'headline': headline}
    return catalysts
