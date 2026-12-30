"""Collect forward opening-gap, pre-breakout and rally studies on the swing watch.

Candidate, reclaim, and exit decisions are saved during the session. Results
are individual hypothetical forward returns without portfolio accounting.
"""

from collections import Counter
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import json
import logging
from math import isclose, isfinite
from pathlib import Path
import re
import sqlite3

from intraday_paper import EASTERN, clean_bars, utc_time
from simulation_replay import timestamp


VERSION = 'opening_gap_retest_v1'
PREBREAKOUT = 'prebreakout_reclaim_v1'
RALLY = 'intraday_rally_continuation_v1'
VERSIONS = (VERSION, PREBREAKOUT, RALLY)
VERSION_PARAMS = ','.join('?' for _ in VERSIONS)
MINUTE = 60
MAX_SYMBOLS = 40
ENTRY_WINDOW = 75 * MINUTE
CANDIDATE_WINDOW = 15 * MINUTE
MAX_TRIGGER_AGE = 75
PUBLICATION_BUFFER = 5
BAR_GRACE = 120
RETENTION_DAYS = 90
HORIZONS = (15, 60)
MAX_EXTENSION = 0.01
RETEST_TOLERANCE = 0.005
STOP_BUFFER = 0.0025
MAX_MODELED_RISK = 0.02
MIN_MODELED_REWARD_RISK = 2.0
PREBREAKOUT_MAX_CHASE = 0.005
RALLY_START = 20 * MINUTE
RALLY_BASE_MINUTES = 5
RALLY_GAIN = 0.04
RALLY_SUPPORT_GAIN = 0.03
RALLY_MAX_BASE_WIDTH = 0.0125
RALLY_MAX_CHASE = 0.005
ACTIVE = ('watching', 'triggered', 'entered')
SYMBOL = re.compile(r'[A-Z][A-Z0-9.\-]{0,11}')


def _positive(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value) and value > 0


def _reference(symbol, ref, day):
    if not isinstance(symbol, str) or not SYMBOL.fullmatch(symbol) or not isinstance(ref, dict):
        return None
    try:
        prior_day = date.fromisoformat(str(ref['reference_date']))
        close, high = ref['prior_close'], ref['resistance20']
    except (KeyError, ValueError):
        return None
    if not 0 < (day - prior_day).days <= 10 or not _positive(close) or not _positive(high) or high < close:
        return None
    return {'reference_date': prior_day.isoformat(), 'prior_close': close, 'resistance20': high}


def _next_open(published_at):
    return (int(published_at + PUBLICATION_BUFFER) // MINUTE + 1) * MINUTE


def _fresh(bar, published_at):
    return 0 <= published_at - (bar['t'] + MINUTE) <= MAX_TRIGGER_AGE


def _net_return(row, mark):
    fee = row['cost_bps_per_side'] / 10000
    return (mark * (1 - fee) / (row['entry_price'] * (1 + fee)) - 1) * 100


def _reward_risk(row, price, stop):
    fee = row['cost_bps_per_side'] / 10000
    buy_cost = price * (1 + fee)
    risk = buy_cost - stop * (1 - fee)
    reward = row.get('reward_benchmark', row['resistance20']) * (1 - fee) - buy_cost
    if 0 < stop < price and 0 < risk <= buy_cost * MAX_MODELED_RISK:
        return reward / risk
    return 0


def validate_reclaim_quote(quote, reference, now, *, feed, cost_bps):
    """Confirm a saved reclaim and recheck its terms against a fresh trade."""
    if not isinstance(quote, dict):
        return None
    setup = quote.get('early_entry_setup')
    if (not isinstance(setup, dict) or setup.get('version') != PREBREAKOUT
            or setup.get('stage') != 'triggered' or setup.get('symbol') != quote.get('symbol')
            or setup.get('feed') != feed or quote.get('feed') != feed
            or quote.get('source') != 'alpaca_snapshot' or quote.get('quote_kind') != 'latest_trade'
            or quote.get('data_status') != 'available' or quote.get('is_stale') is not False
            or quote.get('timestamp_precision') not in (None, 'instant')
            or not _positive(quote.get('current_price'))):
        return None
    try:
        clock = timestamp(now)
        quoted = timestamp(quote['observed_at'])
        ref = _reference(setup['symbol'], reference, clock.astimezone(EASTERN).date())
        price_fields = ('prior_close', 'resistance20', 'trigger_price', 'support', 'reclaim_level',
                        'initial_stop', 'trigger_reward_risk')
        time_fields = ('candidate_at', 'trigger_bar_at', 'trigger_at', 'expected_entry_at')
        if (not ref or setup['reference_date'] != ref['reference_date']
                or not all(_positive(setup.get(key)) for key in (*price_fields, *time_fields))
                or cost_bps != setup.get('cost_bps_per_side') or not 0 <= cost_bps < 10000
                or not all(isclose(setup[key], ref[key], rel_tol=1e-8)
                           for key in ('prior_close', 'resistance20'))):
            return None
        start, published = setup['trigger_bar_at'], setup['trigger_at']
        completed = start + MINUTE
        if (start % MINUTE or setup['candidate_at'] >= start - 2 * MINUTE
                or not completed <= published <= clock.timestamp() <= completed + MAX_TRIGGER_AGE
                or setup['expected_entry_at'] != _next_open(published)
                or utc_time(setup['candidate_at']).astimezone(EASTERN).date() != clock.astimezone(EASTERN).date()
                or quoted.timestamp() < start or not 0 <= (clock - quoted).total_seconds() <= 30):
            return None
        price, trigger = quote['current_price'], setup['trigger_price']
        support, level, stop = setup['support'], setup['reclaim_level'], setup['initial_stop']
        if (not ref['prior_close'] < support <= level < trigger < ref['resistance20']
                or not isclose(stop, support * (1 - STOP_BUFFER), rel_tol=1e-9)
                or not level < price <= trigger * (1 + PREBREAKOUT_MAX_CHASE)
                or (quoted.timestamp() < completed and not isclose(price, trigger, rel_tol=1e-9))):
            return None
        terms = {**ref, 'cost_bps_per_side': cost_bps}
        trigger_rr = _reward_risk(terms, trigger, stop)
        live_rr = _reward_risk(terms, price, stop)
        if (min(trigger_rr, live_rr) < MIN_MODELED_REWARD_RISK
                or not isclose(trigger_rr, setup['trigger_reward_risk'], rel_tol=1e-6)):
            return None
    except (KeyError, OSError, OverflowError, TypeError, ValueError):
        return None
    return {**terms, 'version': PREBREAKOUT, 'stage': 'triggered', 'symbol': setup['symbol'], 'feed': feed,
            **{key: setup[key] for key in (*price_fields, *time_fields)},
            'live_price': price, 'live_reward_risk': live_rr, 'quote_observed_at': quoted.isoformat()}


class GapRetestShadow:
    """Record a bounded study in a distinct, durable SQLite ledger."""

    def __init__(self, config, provider, clock=None):
        self.enabled = bool(getattr(config, 'GAP_RETEST_SHADOW_ENABLED', False))
        self.provider = provider
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.path = Path(getattr(config, 'GAP_RETEST_SHADOW_DB_PATH', 'gap_retest_shadow.db'))
        self.feed = str(getattr(config, 'ALPACA_DATA_FEED', 'unknown'))
        self.cost_bps = float(getattr(config, 'SWING_CAMPAIGN_COST_BPS', 5))
        self.logger = logging.getLogger(__name__)
        self._last_maintenance = None
        if self.enabled:
            protected = ('SWING_CAMPAIGN_DB_PATH', 'DIVIDEND_PORTFOLIO_DB_PATH',
                         'CONFIRMED_HOLDINGS_DB_PATH', 'EVENT_EVALUATION_DB_PATH')
            defaults = ('swing_campaign.db', 'dividend_paper.db', 'confirmed_holdings.db', 'event_baseline.db')
            active_paths = [Path(getattr(config, key, default)) for key, default in zip(protected, defaults)]
            active_paths.extend(map(Path, ('trading_data.db', 'intraday_paper.db')))
            if any(self.path.resolve() == path.resolve() or (
                    self.path.exists() and path.exists() and self.path.samefile(path)) for path in active_paths):
                raise ValueError('Gap retest study requires a separate SQLite path')
            if not 0 <= self.cost_bps < 10000:
                raise ValueError('Invalid modeled cost for gap retest study')

    def _initialize(self):
        with closing(sqlite3.connect(self.path, timeout=3)) as conn, conn:
            conn.execute(
                'CREATE TABLE IF NOT EXISTS gap_retest_observations ('
                'version TEXT NOT NULL, session_date TEXT NOT NULL, symbol TEXT NOT NULL, '
                'stage TEXT NOT NULL, evidence TEXT NOT NULL, '
                'PRIMARY KEY (version, session_date, symbol))'
            )

    def _load(self, conn, day):
        return {(version, symbol): {**json.loads(evidence), 'version': version}
                for version, symbol, evidence in conn.execute(
                    'SELECT version,symbol,evidence FROM gap_retest_observations '
                    f'WHERE version IN ({VERSION_PARAMS}) AND session_date=?', (*VERSIONS, day.isoformat()))}

    def _save(self, conn, day, version, symbol, row):
        conn.execute('INSERT INTO gap_retest_observations VALUES (?,?,?,?,?) '
                     'ON CONFLICT(version, session_date, symbol) DO UPDATE SET '
                     'stage=excluded.stage, evidence=excluded.evidence',
                     (version, day.isoformat(), symbol, row['stage'], json.dumps(row, allow_nan=False)))

    def _expire_old(self, conn, day):
        older = conn.execute(
            "SELECT version,session_date,symbol,evidence FROM gap_retest_observations "
            f"WHERE version IN ({VERSION_PARAMS}) AND session_date<? AND stage IN ('watching','triggered','entered')",
            (*VERSIONS, day.isoformat())).fetchall()
        for version, previous_day, symbol, evidence in older:
            row = json.loads(evidence)
            row.update(stage='expired', reason='session_ended_before_followup')
            self._save(conn, date.fromisoformat(previous_day), version, symbol, row)
        conn.execute(f'DELETE FROM gap_retest_observations WHERE version IN ({VERSION_PARAMS}) AND session_date<?',
                     (*VERSIONS, (day - timedelta(days=RETENTION_DAYS)).isoformat()))

    def status(self, session_date=None, version=None):
        """Read study evidence without querying sources or creating a ledger."""
        versions = VERSIONS if version is None else (version,)
        result = {'enabled': self.enabled, 'versions': versions, 'research_only': True,
                  'modeled_forward_returns': True, 'observations': []}
        if not self.enabled or not self.path.is_file():
            return result
        with closing(sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro', uri=True, timeout=3)) as conn:
            if session_date is None:
                if version is None:
                    session_date = conn.execute(
                        f'SELECT MAX(session_date) FROM gap_retest_observations WHERE version IN ({VERSION_PARAMS})',
                        versions).fetchone()[0]
                else:
                    session_date = conn.execute(
                        'SELECT MAX(session_date) FROM gap_retest_observations WHERE version=?',
                        versions).fetchone()[0]
            if session_date is not None:
                observations = self._load(conn, date.fromisoformat(str(session_date)))
                result.update(session_date=str(session_date), observations=[
                    row for row in observations.values() if row['version'] in versions])
        return result

    def _opening_candidate(self, symbol, ref, bars, opened, closed, published_at):
        opening = bars.get(opened)
        if not opening or published_at >= opened + CANDIDATE_WINDOW:
            return None
        high, prior = ref['resistance20'], ref['prior_close']
        if not (prior * 1.01 <= opening['o'] <= prior * 1.08 and opening['o'] > high
                and opening['c'] > high * (1 + MAX_EXTENSION)):
            return None
        return {**ref, 'symbol': symbol, 'version': VERSION, 'stage': 'watching', 'candidate_at': published_at,
                'opening_bar_at': opened, 'opening_price': opening['o'], 'opening_close': opening['c'],
                'opening_gap_pct': (opening['o'] / prior - 1) * 100,
                'feed': self.feed, 'cost_bps_per_side': self.cost_bps, 'returns': {}}

    @staticmethod
    def _watch(row, bars, opened, closed, published_at):
        if published_at >= min(closed, opened + ENTRY_WINDOW):
            return {**row, 'stage': 'expired', 'reason': 'entry_window_ended'}
        high = row['resistance20']
        lower = high * (1 - RETEST_TOLERANCE)
        after_candidate = [bar for bar in bars.values() if bar['t'] > row['candidate_at']]
        if any(bar['l'] < lower for bar in after_candidate):
            return {**row, 'stage': 'expired', 'reason': 'lost_breakout_level'}
        if len(after_candidate) < 2:
            return row
        retest, reclaim = after_candidate[-2:]
        if not (reclaim['t'] - retest['t'] == MINUTE and
                _fresh(reclaim, published_at) and
                lower <= retest['l'] <= retest['c'] <= high < reclaim['c'] <= high * (1 + MAX_EXTENSION)):
            return row
        next_open = _next_open(published_at)
        if next_open >= min(closed, opened + ENTRY_WINDOW):
            return {**row, 'stage': 'expired', 'reason': 'next_open_outside_entry_window'}
        return {**row, 'stage': 'triggered', 'trigger_at': published_at,
                'retest_bar_at': retest['t'], 'trigger_bar_at': reclaim['t'],
                'trigger_price': reclaim['c'], 'expected_entry_at': next_open}

    def _prebreakout_candidate(self, symbol, ref, bars, opened, closed, published_at):
        if not (opened + CANDIDATE_WINDOW <= published_at < opened + ENTRY_WINDOW and bars):
            return None
        latest = bars[max(bars)]
        if not (_fresh(latest, published_at) and ref['prior_close'] < latest['c'] < ref['resistance20']):
            return None
        return {**ref, 'symbol': symbol, 'version': PREBREAKOUT, 'stage': 'watching',
                'candidate_at': published_at, 'candidate_bar_at': latest['t'], 'candidate_price': latest['c'],
                'feed': self.feed, 'cost_bps_per_side': self.cost_bps, 'returns': {}}

    @staticmethod
    def _prebreakout_watch(row, bars, opened, closed, published_at):
        if published_at >= min(closed, opened + ENTRY_WINDOW):
            return {**row, 'stage': 'expired', 'reason': 'entry_window_ended'}
        if not bars:
            return row
        latest = max(bars)
        impulse, dip, reclaim = (bars.get(latest - offset * MINUTE) for offset in (2, 1, 0))
        if impulse is None or dip is None or impulse['t'] <= row['candidate_at'] or not _fresh(reclaim, published_at):
            return row
        high, prior = row['resistance20'], row['prior_close']
        if not (prior < impulse['l'] < impulse['c'] and impulse['o'] < impulse['c'] and
                max(impulse['h'], dip['h'], reclaim['h']) < high and
                prior < dip['l'] <= reclaim['l'] and dip['c'] < impulse['c'] and
                reclaim['c'] > max(dip['h'], reclaim['o'])):
            return row
        support = dip['l']
        stop = support * (1 - STOP_BUFFER)
        ratio = _reward_risk(row, reclaim['c'], stop)
        if ratio < MIN_MODELED_REWARD_RISK:
            return row
        next_open = _next_open(published_at)
        if next_open >= min(closed, opened + ENTRY_WINDOW):
            return {**row, 'stage': 'expired', 'reason': 'next_open_outside_entry_window'}
        return {**row, 'stage': 'triggered', 'trigger_at': published_at, 'trigger_bar_at': reclaim['t'],
                'retest_bar_at': dip['t'], 'trigger_price': reclaim['c'], 'expected_entry_at': next_open,
                'support': support, 'reclaim_level': dip['h'], 'initial_stop': stop, 'trigger_reward_risk': ratio}

    def _rally_candidate(self, symbol, ref, bars, opened, closed, published_at):
        if not (opened + RALLY_START <= published_at < closed - max(HORIZONS) * MINUTE and bars):
            return None
        latest = bars[max(bars)]
        gain = latest['c'] / ref['prior_close'] - 1
        if latest['c'] < ref['prior_close'] * (1 + RALLY_GAIN) or not _fresh(latest, published_at):
            return None
        return {**ref, 'symbol': symbol, 'version': RALLY, 'stage': 'watching',
                'candidate_at': published_at, 'candidate_bar_at': latest['t'], 'candidate_price': latest['c'],
                'candidate_gain_pct': gain * 100, 'feed': self.feed, 'cost_bps_per_side': self.cost_bps, 'returns': {},
                'detection_control': {'status': 'pending', 'expected_entry_at': _next_open(published_at)}}

    @staticmethod
    def _capture_detection_open(row, bars, published_at):
        """Capture the first-detection control for paired marks only."""
        control = row.get('detection_control', {'status': 'unavailable'})
        if control['status'] != 'pending':
            return row
        expected = control['expected_entry_at']
        completes = expected + MINUTE
        if published_at < completes:
            return row
        if published_at > completes + BAR_GRACE:
            return {**row, 'detection_control': {**control, 'status': 'unavailable'}}
        if (bar := bars.get(expected)) is not None:
            return {**row, 'detection_control': {**control, 'status': 'measured',
                    'entry_price': bar['o'], 'observed_at': published_at}}
        return row

    @staticmethod
    def _rally_watch(row, bars, opened, closed, published_at):
        """Wait for a live base before entering an already-extended stock."""
        row = GapRetestShadow._capture_detection_open(row, bars, published_at)
        if published_at >= closed - max(HORIZONS) * MINUTE:
            return {**row, 'stage': 'expired', 'reason': 'entry_window_ended'}
        if not bars:
            return row
        last = max(bars)
        reclaim = bars[last]
        base_start = last - RALLY_BASE_MINUTES * MINUTE
        base = [bars.get(stamp) for stamp in range(base_start, last, MINUTE)]
        if base_start <= row['candidate_at'] or None in base or not _fresh(reclaim, published_at):
            return row
        high = max(bar['h'] for bar in base)
        support = min(bar['l'] for bar in base)
        width = high / support - 1
        if not (support >= row['prior_close'] * (1 + RALLY_SUPPORT_GAIN) and
                0 < width <= RALLY_MAX_BASE_WIDTH and support <= reclaim['l'] and
                high < reclaim['c'] <= high * (1 + RALLY_MAX_CHASE)):
            return row
        # Project a fraction of the prior advance from the base ceiling, with a
        # cap. This benchmark is fixed before the forward open and later marks.
        benchmark = high + min((high - row['prior_close']) / 2, high * .03)
        stop = support * (1 - STOP_BUFFER)
        ratio = _reward_risk({**row, 'reward_benchmark': benchmark}, reclaim['c'], stop)
        if ratio < MIN_MODELED_REWARD_RISK:
            return row
        next_open = _next_open(published_at)
        if next_open + max(HORIZONS) * MINUTE > closed:
            return {**row, 'stage': 'expired', 'reason': 'next_open_outside_entry_window'}
        return {**row, 'stage': 'triggered', 'trigger_at': published_at, 'trigger_bar_at': last,
                'base_start_at': base_start, 'trigger_price': reclaim['c'], 'expected_entry_at': next_open,
                'support': support, 'reclaim_level': high, 'initial_stop': stop,
                'reward_benchmark': benchmark, 'trigger_reward_risk': ratio}

    @staticmethod
    def _early_exit(row, bars, closed, published_at):
        """Track a two-close failure through a forward next-open comparison."""
        state = dict(row.get('early_exit') or {'status': 'watching', 'through': row['entry_at'] - MINUTE,
                                               'below_support': 0})
        if state['status'] not in ('watching', 'triggered'):
            return state
        last_mark = min(closed, row['entry_at'] + max(HORIZONS) * MINUTE)
        end = state.get('expected_exit_at', last_mark)
        # Every completed bar through the decision is checked for a prior stop
        # touch. Missing bars block that attribution once their grace expires.
        while state['through'] + MINUTE < end:
            stamp = state['through'] + MINUTE
            if published_at < stamp + MINUTE:
                break
            bar = bars.get(stamp)
            if bar is None:
                if published_at > stamp + MINUTE + BAR_GRACE:
                    return {**state, 'status': 'unavailable', 'reason': 'missing_stop_evidence'}
                break
            if bar['l'] <= row['initial_stop']:
                return {**state, 'status': 'initial_stop_touched', 'stop_touched_at': stamp}
            state['through'] = stamp
            state['below_support'] = state['below_support'] + 1 if bar['c'] < row['support'] else 0

        if state['status'] == 'triggered':
            if published_at < end + MINUTE:
                return state
            fill = bars.get(end)
            if published_at > end + MINUTE + BAR_GRACE:
                return {**state, 'status': 'unavailable', 'reason': 'exit_bar_unavailable_on_time'}
            if fill is not None and state['through'] == end - MINUTE:
                if fill['o'] <= row['initial_stop']:
                    return {**state, 'status': 'initial_stop_touched', 'stop_touched_at': end}
                return {**state, 'status': 'measured', 'exit_at': end, 'observed_at': published_at,
                        'exit_price': fill['o'], 'net_return_pct': _net_return(row, fill['o'])}
            return state
        next_open = _next_open(published_at)
        latest = bars.get(state['through'])
        if next_open < last_mark and latest is not None and _fresh(latest, published_at) and state['below_support'] >= 2:
            return {**state, 'status': 'triggered', 'trigger_at': published_at,
                    'trigger_bar_at': latest['t'], 'expected_exit_at': next_open}
        if next_open >= last_mark:
            return {**state, 'status': 'window_ended'}
        return state

    @staticmethod
    def _measure(row, bars, closed, published_at):
        if row['stage'] == 'triggered':
            expected = row['expected_entry_at']
            if published_at < expected + MINUTE:
                return row
            entry = bars.get(expected)
            if published_at > expected + MINUTE + BAR_GRACE:
                return {**row, 'stage': 'expired', 'reason': 'entry_bar_unavailable_on_time'}
            if entry is None:
                return row
            if row['version'] in (PREBREAKOUT, RALLY):
                ratio = _reward_risk(row, entry['o'], row['initial_stop'])
                chase = PREBREAKOUT_MAX_CHASE if row['version'] == PREBREAKOUT else RALLY_MAX_CHASE
                valid = (row['reclaim_level'] < entry['o'] <= row['trigger_price'] * (1 + chase)
                         and ratio >= MIN_MODELED_REWARD_RISK)
            else:
                level = row['resistance20']
                valid = level < entry['o'] <= level * (1 + MAX_EXTENSION)
            if not valid:
                return {**row, 'stage': 'expired', 'reason': 'next_open_outside_entry_range'}
            row = {**row, 'stage': 'entered', 'entry_at': expected, 'entry_price': entry['o'],
                   'entry_observed_at': published_at}

        early = None
        if row['version'] in (PREBREAKOUT, RALLY):
            early = GapRetestShadow._early_exit(row, bars, closed, published_at)
            row = {**row, 'early_exit': early}
        returns = dict(row['returns'])
        for minutes in HORIZONS:
            key = str(minutes)
            completes = row['entry_at'] + minutes * MINUTE
            if key in returns:
                continue
            if completes > closed:
                returns[key] = {'status': 'outside_session'}
                continue
            if published_at > completes + BAR_GRACE:
                returns[key] = {'status': 'mark_unavailable_on_time'}
                continue
            bar = bars.get(completes - MINUTE)
            if bar is None:
                continue
            returns[key] = {'status': 'measured', 'mark_at': completes, 'observed_at': published_at,
                            'mark_price': bar['c'], 'net_return_pct': _net_return(row, bar['c'])}
        if early:
            for key, mark in returns.items():
                if mark['status'] != 'measured':
                    continue
                unresolved_before_mark = (
                    early['status'] in ('watching', 'triggered', 'unavailable')
                    and early.get('expected_exit_at', early['through'] + MINUTE) < mark['mark_at']
                )
                if unresolved_before_mark:
                    mark = dict(mark)
                    mark.pop('early_exit_net_return_pct', None)
                    mark.pop('early_exit_delta_pct', None)
                    returns[key] = {**mark, 'early_exit_comparison_status': early['status']}
                    continue
                sold_early = early['status'] == 'measured' and early['exit_at'] < mark['mark_at']
                modeled = early['net_return_pct'] if sold_early else mark['net_return_pct']
                returns[key] = {**mark, 'early_exit_comparison_status': 'exited' if sold_early else 'held',
                                'early_exit_net_return_pct': modeled,
                                'early_exit_delta_pct': modeled - mark['net_return_pct']}
        if row['version'] == RALLY:
            control = row.get('detection_control', {'status': 'unavailable'})
            for key, mark in returns.items():
                if mark['status'] != 'measured':
                    continue
                pair = {'status': control['status']}
                if control['status'] == 'measured':
                    detection_net = _net_return({**row, 'entry_price': control['entry_price']}, mark['mark_price'])
                    pair.update(detection_net_return_pct=detection_net,
                                continuation_delta_pct=mark['net_return_pct'] - detection_net)
                returns[key] = {**mark, 'paired_detection_comparison': pair}
        complete = len(returns) == len(HORIZONS) and (not early or early['status'] not in ('watching', 'triggered'))
        return {**row, 'returns': returns, 'stage': 'complete' if complete else 'entered'}

    def scan(self, watch, opens, closes):
        """Observe only up-to-date regular-session bars and persist live decisions.

        The caller supplies a mapping of watch symbols to prior close and
        20-session resistance, using a reference_date verified by its scanner.
        Candle timestamps are minute starts. The open that follows publication
        is a fixed model mark, observable after that candle completes.
        """
        if not self.enabled:
            return {'status': 'disabled'}
        started = timestamp(self.clock())
        opens, closes = timestamp(opens), timestamp(closes)
        opened, closed = int(opens.timestamp()), int(closes.timestamp())
        if not opened + MINUTE <= started.timestamp() <= closed + BAR_GRACE:
            return {'status': 'outside_session'}
        day = opens.astimezone(EASTERN).date()
        if self._last_maintenance != day or not self.path.is_file():
            self._initialize()
            with closing(sqlite3.connect(self.path, timeout=3)) as conn, conn:
                self._expire_old(conn, day)
            self._last_maintenance = day
        with closing(sqlite3.connect(self.path, timeout=3)) as conn:
            known = self._load(conn, day)
        references = {}
        since_open = started.timestamp() - opened
        before_rally_cutoff = started.timestamp() < closed - max(HORIZONS) * MINUTE
        eligible = []
        if since_open < ENTRY_WINDOW:
            eligible.append(VERSION if since_open < CANDIDATE_WINDOW else PREBREAKOUT)
        if RALLY_START <= since_open and before_rally_cutoff:
            eligible.append(RALLY)
        if eligible:
            for symbol, value in watch.items():
                ref = _reference(symbol, value, day)
                if ref and any((version, symbol) not in known for version in eligible):
                    references[symbol] = ref
        pending = [symbol for (_, symbol), row in known.items() if row['stage'] in ('triggered', 'entered')]
        opening_watch = [symbol for (version, symbol), row in known.items()
                         if version != RALLY and row['stage'] == 'watching']
        rally_watch = [symbol for (version, symbol), row in known.items()
                       if version == RALLY and row['stage'] == 'watching']
        symbols = list(dict.fromkeys(pending + opening_watch + rally_watch + list(references)))[:MAX_SYMBOLS]
        if not symbols:
            return {'status': 'idle', 'session_date': day.isoformat()}

        cutoff = min(int(started.timestamp()), closed)
        # Opening setups need their initial path. Later scans need only the
        # rally base or the short follow-up tail once entries are closed.
        tail = RALLY_BASE_MINUTES + 2 if before_rally_cutoff else 5
        start = opened if cutoff < opened + ENTRY_WINDOW else max(opened, cutoff - tail * MINUTE)
        source = self.provider.get_research_bars(symbols, '1Min', utc_time(start), utc_time(cutoff))
        completed = {
            symbol: {bar['t']: bar for bar in clean_bars(source.get(symbol, []), start, cutoff, MINUTE)}
            for symbol in symbols
        }
        counts = {version: Counter() for version in VERSIONS}
        early_entry_setups = []
        with closing(sqlite3.connect(self.path, timeout=3)) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            current = self._load(conn, day)
            observed = timestamp(self.clock()).timestamp()
            # An overlapping worker may have registered some of this session's
            # candidates while this request was in flight.
            for version, qualify, detect in (
                    (VERSION, self._opening_candidate, self._watch),
                    (PREBREAKOUT, self._prebreakout_candidate, self._prebreakout_watch),
                    (RALLY, self._rally_candidate, self._rally_watch)):
                remaining = MAX_SYMBOLS - sum(saved_version == version for saved_version, _ in current)
                for symbol, bars in completed.items():
                    saved = current.get((version, symbol))
                    row = saved
                    if row is None and remaining > 0 and symbol in references:
                        row = qualify(symbol, references[symbol], bars, opened, closed, observed)
                        if row is not None:
                            remaining -= 1
                    elif row is not None and row['stage'] in ACTIVE and row['feed'] != self.feed:
                        row = {**row, 'stage': 'expired', 'reason': 'market_data_feed_changed'}
                    elif row is not None and row['stage'] == 'watching':
                        row = detect(row, bars, opened, closed, observed)
                    elif row is not None and row['stage'] in ('triggered', 'entered'):
                        row = self._measure(row, bars, closed, observed)
                    if row is not None and row != saved:
                        self._save(conn, day, version, symbol, row)
                        counts[version][row['stage']] += 1
                        if version == PREBREAKOUT and row['stage'] == 'triggered':
                            early_entry_setups.append(row)
        changed = {version: dict(totals) for version, totals in counts.items() if totals}
        if changed:
            self.logger.info('Entry and exit shadow studies %s stages %s', day.isoformat(), changed)
        return {'status': 'recorded' if any(completed.values()) else 'no_completed_data', 'session_date': day.isoformat(),
                'symbols': len(symbols), 'changes': dict(sum(counts.values(), Counter())), 'changes_by_version': changed,
                'early_entry_setups': early_entry_setups}
