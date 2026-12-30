"""Issuer-reviewed facts and documented cash events for the dividend ETF mix."""

from datetime import date, datetime, timedelta, timezone
import math
from threading import Lock
from uuid import UUID
from zoneinfo import ZoneInfo

import requests


UTC = timezone.utc
EASTERN = ZoneInfo('America/New_York')
SPONSOR_REVIEW = datetime(2026, 12, 30, 22, 18, tzinfo=UTC)
CORPORATE_ACTIONS_URL = 'https://data.alpaca.markets/v1/corporate-actions'
_FUNDS = {
    'SCHD': {
        'name': 'Schwab U.S. Dividend Equity ETF',
        'issuer': 'Schwab Asset Management',
        'index': 'Dow Jones U.S. Dividend 100 Index',
        'source_url': 'https://www.schwabassetmanagement.com/products/schd#distributions',
        'target_weight': .60, 'expense_ratio': .0006,
        'distribution_history': (
            ('2026-03-25', '2026-03-30', .2569),
            ('2026-06-24', '2026-06-29', .2525),
            ('2026-09-23', '2026-09-28', .2665),
            ('2026-12-09', '2026-12-14', .2798),
        ),
    },
    'DGRO': {
        'name': 'iShares Core Dividend Growth ETF',
        'issuer': 'BlackRock',
        'index': 'Morningstar US Dividend Growth Index',
        'source_url': 'https://www.ishares.com/us/products/264623/ishares-core-dividend-growth-etf#distributions',
        'target_weight': .40, 'expense_ratio': .0008,
        'distribution_history': (
            ('2026-03-17', '2026-03-20', .331063),
            ('2026-06-15', '2026-06-18', .330603),
            ('2026-09-15', '2026-09-18', .384996),
            ('2026-12-15', '2026-12-18', .528779),
        ),
    },
}

_cache_lock = Lock()
_cached_actions = None


def _sponsor_event(symbol, ex_date, pay_date, amount):
    return {
        'amount_per_share': amount, 'ex_date': ex_date, 'pay_date': pay_date,
        'declared_at': SPONSOR_REVIEW.isoformat(), 'source_url': _FUNDS[symbol]['source_url'],
        'source_kind': 'sponsor_distribution_history', 'kind': 'regular',
        'payments_per_year': 4, 'currency': 'USD', 'tax_character': 'dividend',
    }


def _action_event(row, checked_at):
    if (row.get('symbol') not in _FUNDS or row.get('foreign') is True
            or row.get('currency') not in (None, '', 'USD')
            or row.get('due_bill_on_date') or row.get('due_bill_off_date')
            or row.get('sub_type') not in (None, '', 'dividend')):
        return None
    try:
        identifier = UUID(row['id'])
        ex_day = date.fromisoformat(row['ex_date'])
        pay_day = date.fromisoformat(row['payable_date'])
        if isinstance(row['rate'], bool):
            return None
        rate = float(row['rate'])
    except (KeyError, AttributeError, TypeError, ValueError):
        return None
    if not math.isfinite(rate) or rate <= 0 or pay_day < ex_day:
        return None
    supplemental = row.get('special') is True
    return {
        'amount_per_share': rate, 'ex_date': ex_day.isoformat(), 'pay_date': pay_day.isoformat(),
        'declared_at': checked_at.isoformat(), 'source_url': f'{CORPORATE_ACTIONS_URL}?ids={identifier}',
        'source_kind': 'alpaca_corporate_action', 'kind': 'supplemental' if supplemental else 'regular',
        'payments_per_year': None if supplemental else 4, 'currency': 'USD', 'tax_character': 'unclassified',
    }


def _lookup_actions(now, credentials):
    today = now.astimezone(EASTERN).date()
    try:
        response = requests.get(CORPORATE_ACTIONS_URL, params={
            'symbols': ','.join(_FUNDS), 'region': 'us', 'types': 'cash_dividend',
            'data_quality': 'complete', 'start': '2026-12-01', 'end': today.isoformat(), 'limit': 1000,
        }, headers={'APCA-API-KEY-ID': credentials[0], 'APCA-API-SECRET-KEY': credentials[1]},
            timeout=5, allow_redirects=False)
        response.raise_for_status()
        payload = response.json()
        if payload.get('next_page_token'):
            return 'unavailable', 'Alpaca returned an incomplete corporate-action page', ()
        rows = payload['corporate_actions'].get('cash_dividends') or []
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError('Invalid cash-event records')
    except (requests.RequestException, AttributeError, KeyError, TypeError, ValueError):
        return 'unavailable', 'Alpaca cash events could not be verified', ()
    events = tuple((row['symbol'], event) for row in rows if (event := _action_event(row, now)) is not None)
    return 'ok', 'Verified USD cash-distribution records from Alpaca', events


def _market_events(now, config):
    global _cached_actions
    credentials = (getattr(config, 'ALPACA_API_KEY', None), getattr(config, 'ALPACA_SECRET_KEY', None))
    if (not all(credentials) or now < SPONSOR_REVIEW):
        return None, 'sponsor_only', 'Dated sponsor history', ()
    with _cache_lock:
        if _cached_actions:
            cached_credentials, checked_at, status, message, events = _cached_actions
            lifetime = timedelta(hours=1) if status == 'ok' else timedelta(minutes=5)
            if cached_credentials == credentials and timedelta(0) <= now - checked_at < lifetime:
                return checked_at, status, message, events
        status, message, events = _lookup_actions(now, credentials)
        _cached_actions = credentials, now, status, message, events
        return now, status, message, events


def fund_reference(now=None, config=None):
    """Return dated fund facts and payable events from sponsor history and Alpaca.

    The historical sponsor rows and missing-date Alpaca rows record when the
    terms were verified. They do not assert an original announcement time.
    """
    now = now if now is not None else datetime.now(UTC)
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError('Fund reference requires timezone-aware time')
    now = now.astimezone(UTC)
    checked_at, status, message, market = _market_events(now, config)
    today = now.astimezone(EASTERN).date().isoformat()
    funds = {}
    for symbol, specification in _FUNDS.items():
        sponsor = [_sponsor_event(symbol, *row) for row in specification['distribution_history']
                   if now >= SPONSOR_REVIEW]
        events = {(event['ex_date'], event['pay_date'], event['kind']): event for event in sponsor}
        seen = set(events)
        disputed = set()
        for market_symbol, event in market:
            if market_symbol != symbol:
                continue
            key = event['ex_date'], event['pay_date'], event['kind']
            if key in seen:
                if events[key]['amount_per_share'] != event['amount_per_share']:
                    status = 'partial'
                    message = 'Alpaca returned conflicting cash amounts for at least one ETF distribution'
                    if events[key]['source_kind'] != 'sponsor_distribution_history':
                        disputed.add(key)
                continue
            events[key] = event
            seen.add(key)
        ordered = [events[key].copy() for key in sorted(events) if key not in disputed]
        regular = [event for event in ordered if event['kind'] == 'regular']
        paid = [event for event in regular if event['pay_date'] <= today]
        latest = regular[-1].copy() if regular else None
        funds[symbol] = {
            **{field: value for field, value in specification.items() if field != 'distribution_history'},
            'sector': 'Dividend Equity ETF', 'events': ordered, 'latest_distribution': latest,
            'regular_amount': latest['amount_per_share'] if latest else None, 'payments_per_year': 4,
            'last_four_income_per_share': (round(sum(event['amount_per_share'] for event in paid[-4:]), 8)
                                           if len(paid) >= 4 else None),
            'reviewed_at': SPONSOR_REVIEW.isoformat() if sponsor else None,
        }
    return {
        'as_of': SPONSOR_REVIEW.astimezone(EASTERN).date().isoformat() if now >= SPONSOR_REVIEW else None,
        'funds': funds,
        'market_data': {'status': status, 'checked_at': checked_at.isoformat() if checked_at else None, 'message': message},
    }
