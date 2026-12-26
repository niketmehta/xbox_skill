"""Dated, deliberately partial issuer facts reviewed on December 26, 2026.

No valuation or dividend-history approval is inferred. These records cannot
make a stock eligible on their own. Publication times are date-only UTC
normalizations. Each numerator and payout uses the same reported quarter.
"""

from copy import deepcopy
from contextlib import closing
from datetime import datetime, timezone
import sqlite3

from dividend_safety import DividendSafetyStore


_REVIEWS = {
    'O': {
        'period_start': '2026-07-01', 'period_end': '2026-09-30',
        'published_at': '2026-11-02T00:00:00+00:00',
        'reviewed_at': '2026-12-26T06:00:00+00:00',
        'source_url': 'https://www.sec.gov/Archives/edgar/data/726728/000072672826000056/o-991q32026.htm',
        'coverage': {'method': 'affo', 'numerator': 1.12, 'regular_dividends': .813,
                     'unit': 'USD_per_share', 'period_start': '2026-07-01', 'period_end': '2026-09-30'},
        'debt': {'metric': 'net_debt_to_annualized_pro_forma_adjusted_ebitdare',
                 'value': 5.4, 'as_of': '2026-09-30'},
    },
    'MAIN': {
        'period_start': '2026-07-01', 'period_end': '2026-09-30',
        'published_at': '2026-11-06T00:00:00+00:00',
        'reviewed_at': '2026-12-26T06:00:00+00:00',
        'source_url': 'https://www.mainstcapital.com/investors/sec-filings/all-sec-filings/content/0001396440-26-000161/q32026maininvestorlender.htm',
        'coverage': {'method': 'nii', 'numerator': .89, 'regular_dividends': .795,
                     'unit': 'USD_per_share', 'period_start': '2026-07-01', 'period_end': '2026-09-30'},
        'debt': {'metric': 'debt_to_equity', 'value': 2588928/3207678, 'as_of': '2026-09-30'},
    },
}


def load_financial_reference():
    return deepcopy(_REVIEWS)


def seed_partial_financial_reviews(db_path, config=None, now=None):
    """Install missing partial records once; never overwrite a later review."""
    now = now or datetime.now(timezone.utc)
    store = DividendSafetyStore(db_path, config=config)
    results = {}
    for symbol, review in load_financial_reference().items():
        with closing(sqlite3.connect(db_path)) as conn:
            exists = conn.execute('SELECT 1 FROM dividend_safety_reviews WHERE symbol=? LIMIT 1', (symbol,)).fetchone()
        if not exists:
            results[symbol] = store.record_review(symbol, review, now=now)
        else:
            results[symbol] = store.evaluate(symbol, now=now)
    return results
