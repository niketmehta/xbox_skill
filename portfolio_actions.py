"""Explain paper-book actions from recorded evidence, without market fetches.

These summaries do not approve proposals, enter trades, mark prices or collect
dividends. Missing evidence must remain visible rather than implying a completed
entry or financial-safety check.
"""

from contextlib import closing
from copy import deepcopy
from datetime import date, datetime, timezone
import json
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

from config import Config
from dividend_portfolio import CANDIDATES, FUND_ALLOCATION_PROFILE, FUND_TARGET_WEIGHTS, REVIEWED_CANDIDATES
from dividend_reference import load_reference
from dividend_safety import DividendSafetyStore, _source
from scan_health import read_scan_health
from trade_proposals import PaperProposalStore
from swing_learning import paper_score_quality


ET = ZoneInfo('America/New_York')


def _now(value):
    value = value if value is not None else datetime.now(timezone.utc)
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError('Action summary requires a timezone-aware report time')
    return value.astimezone(timezone.utc)


def _text(value, maximum=220):
    return ' '.join(str(value or '').split())[:maximum]


def _positions(status):
    positions = status.get('positions')
    if isinstance(positions, dict):
        return [dict(value, symbol=symbol) if isinstance(value, dict) else {'symbol': symbol}
                for symbol, value in positions.items()]
    return positions if isinstance(positions, (list, tuple)) else None


def _ledger(config, key, table):
    raw = getattr(config, key, None)
    if not isinstance(raw, (str, Path)):
        return None
    path = Path(raw)
    if not path.is_file():
        return None
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                return None
    except sqlite3.Error:
        return None
    return path


def _proposal_state(path, book, config, now):
    result = {'available': False, 'open': 0, 'pending_delivery': 0,
              'executing': 0, 'proposals': [], 'error': None}
    if not getattr(config, 'PAPER_PROPOSALS_ENABLED', False):
        return {**result, 'available': True, 'enabled': False}
    result['enabled'] = True
    if path is None:
        result['error'] = 'Current paper ledger unavailable'
        return result
    try:
        store = PaperProposalStore(path, config=config, clock=lambda: now)
        proposals = store.list(book=book, statuses=['OPEN', 'PENDING_DELIVERY', 'EXECUTING'], now=now)
        result.update(available=True, open=sum(item['status'] == 'OPEN' for item in proposals),
                      pending_delivery=sum(item['status'] == 'PENDING_DELIVERY' for item in proposals),
                      executing=sum(item['status'] == 'EXECUTING' for item in proposals),
                      proposals=[{key: item[key] for key in ('id', 'symbol', 'status', 'valid_until')} for item in proposals])
    except (sqlite3.Error, ValueError, TypeError) as error:
        result['error'] = 'Proposal status unavailable: ' + type(error).__name__
    return result


def _scheduled(status, config, key, now):
    start = status.get('start_date') or getattr(config, key, None)
    try:
        return status.get('status') == 'scheduled' or date.fromisoformat(str(start)) > now.astimezone(ET).date(), start
    except ValueError:
        return status.get('status') == 'scheduled', start


def _set_action(result, action, reason, details):
    result['action_summary'] = {'action': action, 'reason': _text(reason, 360), 'details': details}
    return result


def enrich_trading_status(status, config=None, now=None):
    """Add HOLD/WAIT/proposal review guidance from this book's saved checks."""
    config, now = config or Config(), _now(now)
    result = deepcopy(status)
    path = _ledger(config, 'SWING_CAMPAIGN_DB_PATH', 'campaign_meta')
    start = status.get('start_date') or getattr(config, 'SWING_CAMPAIGN_START_DATE', None)
    health = read_scan_health(path, start_date=start) if path is not None else {
        'available': False, 'latest': None, 'latest_entry_scan': None,
        'recent_rejections': [], 'errors': ['Current trading ledger unavailable']}
    proposals = _proposal_state(path, 'trading', config, now)
    positions = _positions(status)
    held = positions is not None and len(positions) > 0
    details = {'proposal_summary': proposals, 'holdings_available': positions is not None,
               'report_time': now.isoformat(), 'audit_date': None, 'audit_age_seconds': None}
    result.update(scan_health=health, proposal_summary=proposals,
                  score_quality=paper_score_quality(path, now=now))
    scheduled, start = _scheduled(status, config, 'SWING_CAMPAIGN_START_DATE', now)
    if scheduled:
        return _set_action(result, 'WAIT', 'General trading starts ' + str(start) + '; no paper buys before that session.', details)
    if status.get('status') == 'disabled' or status.get('enabled') is False:
        return _set_action(result, 'WAIT', 'General trading is disabled; no new paper buys are being proposed.', details)
    if path is None:
        return _set_action(result, 'REVIEW' if held else 'WAIT', 'Trading ledger unavailable; current entry checks cannot be verified.', details)
    if status.get('status') == 'paused':
        return _set_action(result, 'HOLD' if held else 'WAIT',
                           'New buys paused: ' + _text(status.get('pause_reason') or 'Portfolio risk limit reached'), details)
    if not proposals['available']:
        return _set_action(result, 'REVIEW' if held else 'WAIT',
                           'Paper proposal status unavailable; review that data gap before considering an additional buy.', details)
    if proposals['open'] or proposals['pending_delivery']:
        return _set_action(result, 'REVIEW BUY PROPOSALS',
                           'Review time-limited paper buy proposals; delivery alone does not record a purchase.', details)
    if proposals['executing']:
        return _set_action(result, 'WAIT', 'A paper approval is being processed; do not approve the same proposal again.', details)
    if held:
        details['hold_conditions'] = [{key: position.get(key) for key in
                                      ('symbol', 'quantity', 'stop_loss', 'target_price', 'observed_at')}
                                     for position in positions if isinstance(position, dict)]
        stale = status.get('stale_symbols') or [position.get('symbol') for position in positions
                    if isinstance(position, dict) and (position.get('mark_stale') or position.get('stale'))]
        details['stale_symbols'] = stale
        reason = 'Hold recorded paper positions; stop, target and trend-failure rules remain under review.'
        if stale or any(not position.get('observed_at') for position in positions if isinstance(position, dict)):
            reason += ' Some saved marks are old or lack timestamps; a fresh check is needed.'
        return _set_action(result, 'HOLD', reason, details)
    if positions is None:
        return _set_action(result, 'WAIT', 'Holdings unavailable; neither a buy nor hold decision can be verified.', details)
    audit = health.get('latest_entry_scan')
    if not audit:
        return _set_action(result, 'WAIT',
                           'No completed entry check is recorded for this book; this does not mean stocks failed the rules.', details)
    try:
        observed = datetime.fromisoformat(str(audit['scanned_at']).replace('Z', '+00:00'))
        if observed.tzinfo is None or observed.utcoffset() is None:
            raise ValueError('Undated audit')
        age = (now - observed.astimezone(timezone.utc)).total_seconds()
        if age < 0:
            raise ValueError('Future audit')
        details.update(audit_date=audit.get('session_date'), audit_age_seconds=round(age, 1),
                       audit_status=audit.get('status'), audit_feed=audit.get('feed'),
                       audit_time=audit.get('scanned_at'),
                       entry_rejections=audit.get('entry_rejections') or {},
                       observation_errors=audit.get('observation_errors') or {},
                       proposal_rejections=audit.get('proposal_rejections') or [],
                       ledger_rejections=audit.get('ledger_rejections') or [])
    except (KeyError, ValueError, TypeError):
        return _set_action(result, 'WAIT', 'The saved entry check has an invalid or future date; current conditions are unverified.', details)
    if audit.get('session_date') != now.astimezone(ET).date().isoformat():
        return _set_action(result, 'WAIT', 'No entry check is recorded for the current New York date. Latest saved check: '
                           + str(audit.get('session_date')) + '; ' + _text(audit.get('reason'), 150), details)
    reason = audit.get('reason')
    if audit.get('proposal_rejections'):
        reason = 'No active buy proposal: ' + _text(audit['proposal_rejections'][0].get('reason'), 200)
    elif audit.get('status') in {'proposals_ready', 'entries_ready'}:
        reason = ('Last entry check found candidates, but no active buy proposal remains. No additional purchase is assumed.'
                  if proposals['enabled'] else
                  'The last check found candidates; only recorded simulated fills count as positions. No confirmation is required.')
    elif not reason:
        reason = 'The saved entry check did not record a complete explanation; no new entry is assumed.'
    return _set_action(result, 'WAIT', 'Latest recorded check: ' + _text(reason, 280), details)


def _future_event_status(now, config, symbols=None, path=None):
    """Read bundled or recorded date evidence without creating a ledger."""
    symbols = list(dict.fromkeys(symbols if symbols is not None else CANDIDATES))
    try:
        reference = load_reference()
        age = (now.astimezone(ET).date() - date.fromisoformat(reference['as_of'])).days
        fresh = 0 <= age <= int(getattr(config, 'DIVIDEND_REFERENCE_MAX_AGE_DAYS', 30))
    except (ValueError, KeyError, TypeError, OSError, RuntimeError):
        reference, age, fresh = {}, None, False
    verified = {}
    for symbol in symbols:
        item = reference.get('stocks', {}).get(symbol, {})
        if fresh and item.get('ex_date_verified'):
            for event in item.get('events', []):
                try:
                    ex_day, pay_day = date.fromisoformat(event['ex_date']), date.fromisoformat(event['pay_date'])
                    declared = datetime.fromisoformat(event['declared_at'].replace('Z', '+00:00'))
                    if (declared.tzinfo is not None and declared <= now
                            and ex_day > now.astimezone(ET).date() and pay_day >= ex_day):
                        verified[symbol] = {'basis': 'Bundled verified reference'}
                except (ValueError, KeyError, TypeError):
                    pass
    if path is not None:
        try:
            with closing(sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)) as conn:
                conn.row_factory = sqlite3.Row
                for row in conn.execute("SELECT * FROM dividend_declarations WHERE kind='regular' "
                        "AND declared_at<=? AND ex_date>? AND pay_date>=ex_date "
                        "AND tax_character='dividend' AND currency='USD' ORDER BY declared_at DESC",
                        (now.isoformat(), now.astimezone(ET).date().isoformat())):
                    symbol = row['symbol']
                    if symbol not in symbols or symbol in verified:
                        continue
                    try:
                        declared = datetime.fromisoformat(row['declared_at'].replace('Z', '+00:00'))
                        _source(symbol, row['source_url'])
                        if declared.tzinfo is None or not 0 <= (now-declared).total_seconds() <= 120*86400:
                            continue
                        verified[symbol] = {'basis': 'Recorded issuer-sourced declaration',
                                            'declaration_id': row['id'], 'source_url': row['source_url']}
                    except (ValueError, KeyError, TypeError):
                        continue
        except sqlite3.Error:
            pass  # A missing date-evidence table remains an explicit data gap.
    return {'reference_as_of': reference.get('as_of'), 'reference_age_days': age,
            'reference_fresh': fresh, 'missing_verified_events': [symbol for symbol in symbols if symbol not in verified],
            'verified_event_sources': verified}


def dividend_fund_enabled(config):
    return getattr(config, 'DIVIDEND_ALLOCATION_PROFILE', 'stocks') == FUND_ALLOCATION_PROFILE


def read_dividend_fund_state(path):
    checks = {symbol: {'status': 'UNKNOWN', 'eligible': False,
                       'reasons': ['Waiting for a saved fund review from the paper monitor.']}
              for symbol in FUND_TARGET_WEIGHTS}
    decisions = []
    if path is None:
        return checks, decisions
    try:
        with closing(sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True, timeout=3)) as db:
            rows = db.execute('SELECT symbol,payload_json,decided_at FROM dividend_scan_decisions').fetchall()
    except sqlite3.Error:
        return checks, decisions
    for symbol, payload, decided_at in rows:
        if symbol not in checks:
            continue
        try:
            decision = json.loads(payload)
        except (TypeError, ValueError):
            continue
        if not isinstance(decision, dict):
            continue
        decisions.append({**decision, 'symbol': symbol, 'decided_at': decided_at})
        review = decision.get('fund_check')
        if isinstance(review, dict) and isinstance(review.get('status'), str):
            checks[symbol] = {**review, 'eligible': review.get('eligible') is True, 'checked_at': decided_at}
        elif isinstance(decision.get('reasons'), list) and decision['reasons']:
            checks[symbol]['reasons'] = decision['reasons']
    return checks, decisions


def _enrich_dividend_funds(result, config, now, path):
    checks, decisions = read_dividend_fund_state(path)
    held = [row['symbol'] for row in _positions(result) or [] if isinstance(row, dict) and row.get('symbol')]
    pending = [symbol for symbol, check in checks.items() if not check['eligible']]
    details = {'held_symbols': held, 'fund_reviews_pending': pending, 'report_time': now.isoformat()}
    result.update(safety_checks=checks, paper_decisions=decisions)
    scheduled, start = _scheduled(result, config, 'DIVIDEND_PORTFOLIO_START_DATE', now)
    if scheduled:
        return _set_action(result, 'WAIT', f'Dividend ETF investing starts {start}.', details)
    if (result.get('status') == 'disabled' or result.get('enabled') is False or
            not getattr(config, 'DIVIDEND_PORTFOLIO_ENABLED', False)):
        return _set_action(result, 'WAIT', 'Dividend ETF monitoring is disabled.', details)
    if path is None:
        return _set_action(result, 'REVIEW' if held else 'WAIT', 'Dividend ETF ledger unavailable.', details)
    unknown_held = [symbol for symbol in held if symbol in pending]
    if unknown_held:
        return _set_action(result, 'REVIEW', 'Check the latest saved fund review for ' + ', '.join(unknown_held) + '.', details)
    if held:
        return _set_action(result, 'HOLD', 'Hold recorded ETF positions and review fund distributions and risk quarterly.', details)
    if pending:
        return _set_action(result, 'WAIT', 'Waiting for a passing fund review for ' + ', '.join(pending) + '.', details)
    return _set_action(result, 'WAIT', 'Fund reviews pass. Paper purchases require a qualifying session price and risk checks.', details)


def enrich_dividend_status(status, config=None, now=None):
    """Add source-aware income guidance. Unknown coverage never means SELL."""
    config, now = config or Config(), _now(now)
    result = deepcopy(status)
    path = _ledger(config, 'DIVIDEND_PORTFOLIO_DB_PATH', 'dividend_meta')
    if dividend_fund_enabled(config):
        return _enrich_dividend_funds(result, config, now, path)
    proposals = _proposal_state(path, 'dividend', config, now)
    positions = _positions(status)
    held = [position.get('symbol') for position in positions or [] if isinstance(position, dict) and position.get('symbol')]
    relevant = list(dict.fromkeys(list(CANDIDATES) + held +
                                 [item['symbol'] for item in proposals['proposals']]))
    checks = {}
    safety_error = None
    if path is not None:
        try:
            store = DividendSafetyStore(path, config=config)
            checks = {symbol: store.evaluate(symbol, now=now) for symbol in REVIEWED_CANDIDATES}
        except (sqlite3.Error, ValueError, TypeError) as error:
            safety_error = type(error).__name__
    for symbol in REVIEWED_CANDIDATES:
        checks.setdefault(symbol, {'symbol': symbol, 'status': 'UNKNOWN', 'eligible': False,
                                   'reasons': ['Dividend-safety evidence unavailable'], 'automatic_sell': False})
    try:
        dates = _future_event_status(now, config, symbols=relevant, path=path)
    except (ValueError, KeyError, TypeError):
        dates = {'reference_as_of': None, 'reference_age_days': None, 'reference_fresh': False,
                 'missing_verified_events': relevant}
    blocked = [symbol for symbol in held if checks.get(symbol, {}).get('status') == 'BLOCKED']
    held_unknown = [symbol for symbol in held if checks.get(symbol, {}).get('status') != 'PASS']
    need_review = [symbol for symbol in relevant if checks.get(symbol, {}).get('status') != 'PASS']
    details = {'proposal_summary': proposals, 'held_symbols': held, 'blocked_held_symbols': blocked,
               'review_held_symbols': held_unknown, 'needs_financial_review': need_review,
               'safety_reasons': {symbol: check.get('reasons', []) for symbol, check in checks.items() if check['status'] != 'PASS'},
               'safety_error': safety_error, 'report_time': now.isoformat(), **dates}
    result.update(safety_checks=checks, proposal_summary=proposals,
                  missing_verified_future_events=dates['missing_verified_events'])
    scheduled, start = _scheduled(status, config, 'DIVIDEND_PORTFOLIO_START_DATE', now)
    if scheduled:
        return _set_action(result, 'WAIT', 'Dividend investing starts ' + str(start) + '; no paper purchases before that session.', details)
    if status.get('status') == 'disabled' or status.get('enabled') is False:
        return _set_action(result, 'WAIT', 'Dividend investing is disabled; no new paper buys are being proposed.', details)
    if path is None:
        return _set_action(result, 'REVIEW' if held else 'WAIT', 'Dividend ledger unavailable; holdings and financial checks cannot be verified.', details)
    if blocked:
        return _set_action(result, 'SELL REVIEW', 'Review an exit for ' + ', '.join(blocked)
                           + ': verified payout-safety concerns require a decision. No automatic sale.', details)
    if held_unknown:
        return _set_action(result, 'REVIEW', 'Update the safety review for existing holdings: '
                           + ', '.join(held_unknown) + '. Missing information does not trigger a sale.', details)
    if not proposals['available']:
        return _set_action(result, 'HOLD' if held else 'WAIT',
                           'Paper proposal status unavailable; no additional buy instruction can be confirmed.', details)
    active = proposals['proposals']
    if active:
        unsafe = [item['symbol'] for item in active if checks.get(item['symbol'], {}).get('status') != 'PASS'
                  or item['symbol'] in dates['missing_verified_events']]
        if unsafe:
            details['unsafe_outstanding_proposals'] = unsafe
            return _set_action(result, 'HOLD' if held else 'WAIT',
                               'An outstanding proposal needs refreshed safety or dividend-date checks; do not approve it yet.', details)
        if proposals['open'] or proposals['pending_delivery']:
            return _set_action(result, 'REVIEW BUY PROPOSALS',
                               'Review the time-limited dividend paper buy proposals; approval rechecks safety, price and cash.', details)
        return _set_action(result, 'WAIT', 'A paper approval is being processed; do not approve it again.', details)
    if held:
        details['stale_symbols'] = status.get('stale_symbols') or []
        return _set_action(result, 'HOLD', 'Hold recorded income positions; current safety reviews pass. '
                           'Review payout coverage, debt and dividend changes at the next scheduled review.', details)
    if positions is None:
        return _set_action(result, 'WAIT', 'Dividend holdings are unavailable; no buy or hold instruction is assumed.', details)
    if need_review:
        return _set_action(result, 'WAIT', str(len(need_review))
                           + ' dividend candidates need current coverage, debt, valuation or payout-history reviews.', details)
    if dates['missing_verified_events']:
        return _set_action(result, 'WAIT', 'Verified upcoming ex-dividend and payment dates are still needed for '
                           + ', '.join(dates['missing_verified_events']) + '.', details)
    next_step = ('buy proposal' if proposals['enabled'] else 'automatic simulated entry; no confirmation is required')
    return _set_action(result, 'WAIT', 'Financial reviews and dividend dates pass; waiting for a fresh session price and ' + next_step + '.', details)
