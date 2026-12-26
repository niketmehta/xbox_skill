"""Prepare two new paper ledgers without activating them or rewriting history.

The caller must stop workers, back up existing ledgers, apply the returned
environment changes and restart services. This script never edits .env, sends
messages, submits orders, or touches the existing paper-ledger files.
"""

import argparse
from contextlib import closing
from datetime import date, datetime, time, timedelta, timezone
import json
import math
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace

import pytz


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config
from dividend_portfolio import DividendPortfolio
from market_calendar import MarketCalendar
from swing_campaign import SwingCampaign


ET = pytz.timezone('America/New_York')
UTC = timezone.utc
CAPITAL_PER_PORTFOLIO = 25000.0
_INTEGER_ENVIRONMENT_FIELDS = {
    'SWING_CAMPAIGN_MAX_POSITIONS', 'SWING_CAMPAIGN_MAX_DATA_AGE_MINUTES',
}
_BOOLEAN_ENVIRONMENT_FIELDS = {'SWING_CAMPAIGN_ENABLED', 'DIVIDEND_PORTFOLIO_ENABLED'}


def activation_environment(settings):
    """Serialize restart settings using the types consumed by ``Config``.

    Frozen ledger numbers include integral floats. Config uses ``int(text)``
    for position counts and data age, so those values must be emitted as e.g.
    ``5``, never ``5.0``. This helper also safely normalizes a prepared manifest
    before activation; it does not modify that manifest or its ledger files.
    """
    if not isinstance(settings, dict):
        raise ValueError('Activation settings must be a dictionary')
    result = {}
    for key, value in settings.items():
        if not isinstance(key, str) or value is None:
            raise ValueError('Activation settings require named, nonempty values')
        if key in _INTEGER_ENVIRONMENT_FIELDS:
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(key + ' must be an integer') from error
            if isinstance(value, bool) or not math.isfinite(number) or not number.is_integer():
                raise ValueError(key + ' must be an integer')
            result[key] = str(int(number))
        elif key in _BOOLEAN_ENVIRONMENT_FIELDS:
            text = str(value).lower()
            if text not in {'true', 'false'}:
                raise ValueError(key + ' must be true or false')
            result[key] = text
        else:
            result[key] = str(value)
    return result


def _now(value):
    value = value if value is not None else datetime.now(UTC)
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError('Restart time must be a timezone-aware datetime')
    return value.astimezone(UTC)


def _session_bound(day, raw):
    """MarketCalendar uses Eastern session clocks or aware absolute stamps."""
    text = str(raw or '')
    if not text:
        raise ValueError('Confirmed exchange session hours are required')
    try:
        clock = time.fromisoformat(text)
    except ValueError:
        bound = datetime.fromisoformat(text.replace('Z', '+00:00'))
        if bound.tzinfo is None or bound.utcoffset() is None:
            raise ValueError('Absolute exchange session hours require a timezone')
        bound = bound.astimezone(ET)
    else:
        if clock.tzinfo is not None:
            bound = datetime.combine(day, clock).astimezone(ET)
        else:
            bound = ET.localize(datetime.combine(day, clock), is_dst=None)
    if bound.date() != day:
        raise ValueError('Exchange session hours do not match the requested date')
    return bound.astimezone(UTC)


def _next_session(start_date, now, calendar):
    requested = date.fromisoformat(str(start_date))
    today = now.astimezone(ET).date()
    if requested <= today:
        raise ValueError('Restart date must be strictly after today in New York')
    if requested > today + timedelta(days=31):
        raise ValueError('Restart must use the coming exchange session, within 31 days')
    check = today + timedelta(days=1)
    while check <= requested:
        session = calendar.get_session(check)
        source = str(session.get('source') or '')
        if not source or 'fallback' in source.lower():
            raise ValueError('An authoritative exchange calendar is required for the restart')
        if session.get('date') != check.isoformat():
            raise ValueError('Exchange calendar returned a mismatched session date')
        if session.get('is_trading_day'):
            opened = _session_bound(check, session.get('open'))
            closed = _session_bound(check, session.get('close'))
            if closed <= opened:
                raise ValueError('Exchange session close must be after its open')
            if check != requested:
                raise ValueError('Restart date must be the next confirmed exchange session')
            return {'date': requested.isoformat(), 'open': str(session['open']),
                    'close': str(session['close']), 'source': source,
                    'opens_at': opened.isoformat(), 'closes_at': closed.isoformat()}
        check += timedelta(days=1)
    raise ValueError('Restart date is not a confirmed exchange session')


def _read_policy(path, table):
    if not path.exists():
        return None
    if not path.is_file():
        raise ValueError('Existing ledger path must be a file')
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as conn:
        row = conn.execute('SELECT policy_json FROM ' + table + ' WHERE id=1').fetchone()
    if not row:
        raise ValueError('Existing ledger has no frozen policy: ' + str(path))
    policy = json.loads(row[0])
    if not isinstance(policy, dict):
        raise ValueError('Existing ledger policy is invalid: ' + str(path))
    return policy


def prepare_restart(config, start_date, output_dir=None, now=None, calendar=None):
    """Create fresh $25K ledgers and return a non-activated restart manifest.

    Existing files are read only. New date-suffixed files are exclusively
    reserved, and any incomplete preparation is removed on failure. Repeating
    an already prepared restart fails rather than overwriting that generation.
    """
    now = _now(now)
    session = _next_session(start_date, now, calendar or MarketCalendar())
    start_date = session['date']
    old_trading = Path(getattr(config, 'SWING_CAMPAIGN_DB_PATH', 'swing_campaign.db')).resolve()
    old_dividend = Path(getattr(config, 'DIVIDEND_PORTFOLIO_DB_PATH', 'dividend_paper.db')).resolve()
    if old_trading == old_dividend:
        raise ValueError('The existing paper ledgers must be separate files')
    old_trading_policy = _read_policy(old_trading, 'campaign_meta')
    old_dividend_policy = _read_policy(old_dividend, 'dividend_meta')
    directory = Path(output_dir).resolve() if output_dir is not None else old_trading.parent
    if directory.exists() and not directory.is_dir():
        raise ValueError('Restart output path must be a directory')
    directory.mkdir(parents=True, exist_ok=True)
    suffix = date.fromisoformat(start_date).strftime('%Y%m%d')
    new_trading = directory / ('swing_campaign_' + suffix + '.db')
    new_dividend = directory / ('dividend_paper_' + suffix + '.db')
    manifest_path = directory / ('paper_restart_' + suffix + '.json')
    targets = (new_trading, new_dividend, manifest_path)
    if any(path in (old_trading, old_dividend) for path in targets):
        raise ValueError('A restart cannot target an existing ledger path')
    if any(path.exists() or path.is_symlink() for path in targets):
        raise FileExistsError('Restart generation already exists; no files were replaced')

    options = {key: getattr(config, key) for key in dir(config) if key.isupper()}
    # Use the frozen live-book risk policy, rather than an accidental env drift.
    if old_trading_policy is not None:
        if set(old_trading_policy) != set(SwingCampaign.DEFAULTS):
            raise ValueError('Existing trading policy fields need explicit migration')
        options.update({'SWING_CAMPAIGN_' + key.upper(): value
                        for key, value in old_trading_policy.items()})
    options.update(SWING_CAMPAIGN_ENABLED=True,
                   SWING_CAMPAIGN_START_DATE=start_date,
                   SWING_CAMPAIGN_CAPITAL=CAPITAL_PER_PORTFOLIO,
                   SWING_CAMPAIGN_DB_PATH=str(new_trading),
                   DIVIDEND_PORTFOLIO_ENABLED=True,
                   DIVIDEND_PORTFOLIO_START_DATE=start_date,
                   DIVIDEND_PORTFOLIO_CAPITAL=CAPITAL_PER_PORTFOLIO,
                   DIVIDEND_PORTFOLIO_DB_PATH=str(new_dividend))
    fresh_config = SimpleNamespace(**options)
    created = []
    try:
        # Exclusive reservations prevent another run from claiming these names.
        for path in targets:
            with path.open('xb'):
                pass
            created.append(path)
        trading = SwingCampaign(new_trading, config=fresh_config, clock=lambda: now)
        dividend = DividendPortfolio(new_dividend, config=fresh_config, clock=lambda: now)
        if (old_dividend_policy is not None
                and dividend.policy != {**old_dividend_policy, 'capital': CAPITAL_PER_PORTFOLIO}):
            raise ValueError('Existing dividend risk policy needs explicit migration')
        statuses = {'trading': trading.status(now=now), 'dividend': dividend.status(now=now)}
        for status in statuses.values():
            if (status['cash'] != CAPITAL_PER_PORTFOLIO or status['equity'] != CAPITAL_PER_PORTFOLIO
                    or status['total_pnl'] != 0 or status['positions']):
                raise ValueError('Prepared ledger is not a pristine $25,000 portfolio')
        # Include every frozen swing-policy value. Otherwise an env drift could
        # make the freshly prepared ledger impossible to reopen at activation.
        environment_keys = ('SWING_CAMPAIGN_ENABLED', 'SWING_CAMPAIGN_DB_PATH',
                            'DIVIDEND_PORTFOLIO_ENABLED', 'DIVIDEND_PORTFOLIO_DB_PATH',
                            'DIVIDEND_PORTFOLIO_START_DATE', 'DIVIDEND_PORTFOLIO_CAPITAL')
        environment_keys += tuple('SWING_CAMPAIGN_' + key.upper() for key in trading.policy)
        policy_options = {**options, **{'SWING_CAMPAIGN_' + key.upper(): value
                                       for key, value in trading.policy.items()}}
        env_changes = activation_environment({key: policy_options[key] for key in environment_keys})
        manifest = {
            'version': 1, 'status': 'prepared_not_activated', 'prepared_at': now.isoformat(),
            'start_date': start_date, 'session': session,
            'preserved_old_ledgers': {'trading': str(old_trading), 'dividend': str(old_dividend)},
            'new_ledgers': {'trading': str(new_trading), 'dividend': str(new_dividend)},
            'manifest_path': str(manifest_path), 'env_changes': env_changes,
            'portfolios': {book: {'start_date': start_date, 'status': 'scheduled',
                                  'initial_capital': status['initial_capital'], 'cash': status['cash'],
                                  'equity': status['equity'], 'total_pnl': status['total_pnl'],
                                  'positions': status['positions']}
                           for book, status in statuses.items()},
            'activation': 'Stop workers, back up old ledgers, apply env_changes, then restart services. '
                          'No environment or service changes were made by this preparation.',
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        return manifest
    except BaseException:
        # Only paths exclusively created above may be removed. Old files and
        # pre-existing collisions never enter this list, including on Windows.
        for path in reversed(created):
            assert path.parent == directory
            for suffix in ('-wal', '-shm', '-journal') if path.suffix == '.db' else ():
                Path(str(path) + suffix).unlink(missing_ok=True)
            path.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start-date', required=True,
                        help='Next confirmed exchange date, YYYY-MM-DD; must be after today in New York.')
    parser.add_argument('--output-dir', help='Destination for new versioned ledgers and manifest.')
    args = parser.parse_args()
    result = prepare_restart(Config(), args.start_date, output_dir=args.output_dir)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
