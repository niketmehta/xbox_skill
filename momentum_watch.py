"""Bounded near-breakout observations. This module never trades or sends messages."""

from contextlib import closing
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sqlite3
import threading

import pandas as pd

from gap_retest_shadow import MAX_TRIGGER_AGE, MINUTE, PREBREAKOUT, validate_reclaim_quote


SYMBOL = re.compile(r'^[A-Z][A-Z0-9.\-]{0,11}$')


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) and result > 0 else None
    except (ValueError, TypeError, OverflowError):
        return None


def _stamp(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError('A timezone-aware observation is required')
    return stamp.tz_convert('UTC')


def focus_symbols(config):
    raw = getattr(config, 'SWING_MOMENTUM_FOCUS_SYMBOLS', ())
    raw = raw.split(',') if isinstance(raw, str) else raw
    return list(dict.fromkeys(str(value).strip().upper() for value in raw or ()
                             if SYMBOL.fullmatch(str(value).strip().upper())))[:20]


class MomentumWatch:
    """Read persisted broad research and retain only fresh, meaningful quote edges."""

    APPROACH_PCT = .0075
    EXTENSION_PCT = .01
    MIN_PROGRESS_PCT = .001
    MAX_QUOTE_AGE_SECONDS = 30

    def __init__(self, config):
        self.config = config
        self._lock = threading.RLock()
        self._states = {}
        self._pending = {}
        self._early_setups = {}

    @staticmethod
    def _early_age_valid(setup, now):
        try:
            bar_start = _number(setup.get('trigger_bar_at'))
            trigger = _number(setup.get('trigger_at'))
            current = _stamp(now).timestamp()
            return (bar_start is not None and trigger is not None
                    and bar_start + MINUTE <= trigger <= current
                    and current - (bar_start + MINUTE) <= MAX_TRIGGER_AGE)
        except (AttributeError, TypeError, ValueError, OverflowError):
            return False

    def record_early_entry_setups(self, setups, now):
        """Accept new shadow-study triggers without retaining stale observations."""
        if not isinstance(setups, (list, tuple)):
            return 0
        feed = str(getattr(self.config, 'ALPACA_DATA_FEED', '') or 'iex').lower()
        accepted = 0
        with self._lock:
            self._early_setups = {symbol: setup for symbol, setup in self._early_setups.items()
                                  if self._early_age_valid(setup, now)}
            for setup in setups:
                if not isinstance(setup, dict):
                    continue
                symbol = setup.get('symbol')
                if not (isinstance(symbol, str) and SYMBOL.fullmatch(symbol)
                        and setup.get('version') == PREBREAKOUT and setup.get('stage') == 'triggered'
                        and setup.get('feed') == feed and self._early_age_valid(setup, now)):
                    continue
                existing = self._early_setups.get(symbol)
                if existing and float(existing['trigger_bar_at']) >= float(setup['trigger_bar_at']):
                    continue
                self._early_setups[symbol] = dict(setup)
                accepted += 1
            self._early_setups = dict(sorted(self._early_setups.items(),
                                      key=lambda item: float(item[1]['trigger_bar_at']), reverse=True)[:50])
        return accepted

    def references(self, db_path, now):
        """Current-session completed reference levels; SELECT only, no fabrication."""
        now = _stamp(now)
        day = now.tz_convert('America/New_York').date()
        path = Path(db_path)
        if not path.is_file():
            return {}
        minimum = min(10, max(2, int(getattr(self.config, 'TOP_RECOMMENDATIONS_UNIVERSE_SIZE', 100))))
        with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=3)) as conn:
            rows = conn.execute('SELECT rowid,run_id,generated_at,payload_json FROM recommendation_runs '
                                'WHERE substr(generated_at,1,10) IN (?,?)',
                                (day.isoformat(), now.date().isoformat())).fetchall()
        latest = None
        for rowid, run_id, generated_at, raw in rows:
            try:
                generated, payload = _stamp(generated_at), json.loads(raw)
                if (generated > now or generated.tz_convert('America/New_York').date() != day
                        or not isinstance(payload, dict) or payload.get('run_id') != run_id
                        or str(payload.get('horizon', '')).upper() != 'WEEK'
                        or payload.get('momentum_watch_version') != 1
                        or _stamp(payload.get('generated_at')) != generated):
                    continue
                universe = {str(symbol).strip().upper() for symbol in payload.get('universe', [])
                            if isinstance(symbol, str) and SYMBOL.fullmatch(symbol.strip().upper())}
                picks = [pick for key in ('candidate_snapshot', 'recommendations')
                         for pick in (payload.get(key) if isinstance(payload.get(key), list) else [])
                         if isinstance(pick, dict)]
                universe.update(str(pick.get('symbol', '')).strip().upper() for pick in picks
                                if SYMBOL.fullmatch(str(pick.get('symbol', '')).strip().upper()))
                if len(universe) < minimum:
                    continue
                if latest is None or (generated, rowid) > latest[0]:
                    latest = ((generated, rowid), run_id, picks)
            except (ValueError, TypeError, OverflowError):
                continue
        if latest is None:
            return {}
        (generated, _), run_id, picks = latest
        result = {}
        focused = set(focus_symbols(self.config))
        for pick in picks:
            symbol = str(pick.get('symbol', '')).strip().upper()
            watch = pick.get('momentum_watch')
            action = str(pick.get('action', '')).upper()
            if (not SYMBOL.fullmatch(symbol) or (action not in {'BUY', 'HOLD'} and not (symbol in focused and action == 'SELL'))
                    or not isinstance(watch, dict) or watch.get('version') != 1
                    or watch.get('reference_basis') != 'completed_daily_sessions'):
                continue
            try:
                reference_day = pd.Timestamp(watch.get('reference_session_date')).date()
                if (pd.isna(reference_day) or not 0 < (day-reference_day).days <= 7
                        or watch.get('analysis_session_date') != day.isoformat()):
                    continue
            except (ValueError, TypeError, OverflowError):
                continue
            prior, resistance = _number(watch.get('prior_close')), _number(watch.get('resistance_20'))
            if prior is None or resistance is None:
                continue
            result[symbol] = {'symbol': symbol, 'prior_close': prior, 'resistance20': resistance,
                'resistance30': _number(watch.get('resistance_30')), 'atr': _number(watch.get('atr')),
                'reference_date': reference_day.isoformat(), 'current_price': _number(pick.get('current_price')),
                'confidence': pick.get('confidence'), 'action': pick.get('action'), 'sector': pick.get('sector'),
                'setup_qualified': watch.get('setup_qualified') is True,
                'discovery_only': action == 'SELL',
                'source_run_id': run_id, 'generated_at': generated.isoformat()}
        return result

    def select(self, references, now=None):
        focused = set(focus_symbols(self.config))
        limit = max(1, min(50, int(getattr(self.config, 'SWING_MOMENTUM_WATCH_LIMIT', 40))))
        with self._lock:
            early = {symbol for symbol, setup in self._early_setups.items() if now is not None
                     and self._early_age_valid(setup, now) and symbol in references
                     and setup.get('reference_date') == references[symbol].get('reference_date')}
        def rank(item):
            price, level = item.get('current_price'), item['resistance20']
            distance = abs(price/level-1) if price else float('inf')
            return (item['symbol'] not in focused, item['symbol'] not in early,
                    distance, not item.get('setup_qualified'), item['symbol'])
        return sorted(references.values(), key=rank)[:limit]

    def valid_quote(self, quote, now):
        if not isinstance(quote, dict) or _number(quote.get('current_price')) is None:
            return False
        try:
            age = (_stamp(now)-_stamp(quote.get('observed_at'))).total_seconds()
            feed = str(getattr(self.config, 'ALPACA_DATA_FEED', '') or 'iex').lower()
            return (0 <= age <= self.MAX_QUOTE_AGE_SECONDS and quote.get('source') == 'alpaca_snapshot'
                    and str(quote.get('feed', '')).lower() == feed
                    and quote.get('data_status') == 'available' and quote.get('is_stale') is False
                    and quote.get('quote_kind') in {'latest_trade', 'bid_ask_midpoint'})
        except (ValueError, TypeError, OverflowError):
            return False

    @staticmethod
    def _catalyst(event, now):
        if not isinstance(event, dict) or not isinstance(event.get('id'), str) or not event['id']:
            return None
        try:
            age = (_stamp(now)-_stamp(event.get('published_at'))).total_seconds()
            return event if 0 <= age <= 1800 else None
        except (ValueError, TypeError, OverflowError):
            return None

    def _verified_reclaim(self, quote, reference, now):
        return validate_reclaim_quote(quote, reference, now,
                                      feed=str(getattr(self.config, 'ALPACA_DATA_FEED', '') or 'iex').lower(),
                                      cost_bps=getattr(self.config, 'SWING_CAMPAIGN_COST_BPS', 5))

    def _reclaim_quote(self, quote, reference, state, now):
        setup = self._early_setups.get(reference['symbol'])
        if (not setup or state.get('rescored_reclaim') == setup['trigger_bar_at']
                or not self._early_age_valid(setup, now)):
            return None
        trade = quote if quote.get('quote_kind') == 'latest_trade' else quote.get('latest_trade_quote')
        if not self.valid_quote(trade, now):
            return None
        context = {**trade, 'early_entry_setup': setup}
        evidence = self._verified_reclaim(context, reference, now)
        return {**context, 'early_entry_setup': evidence} if evidence else None

    def valid_trigger(self, item, now):
        quote = item['quote']
        return self.valid_quote(quote, now) and (
            item['phase'] != 'reclaim' or self._verified_reclaim(quote, item['reference'], now) is not None)

    def observe(self, references, quotes, now, catalysts=None):
        now = _stamp(now)
        focused = set(focus_symbols(self.config))
        cooldown = max(30, int(getattr(self.config, 'SWING_MOMENTUM_RESCAN_COOLDOWN_SECONDS', 120)))
        with self._lock:
            wanted = {item['symbol'] for item in references}
            self._pending = {key: value for key, value in self._pending.items() if key in wanted}
            for ref in references:
                symbol, level = ref['symbol'], ref['resistance20']
                quote = quotes.get(symbol) if isinstance(quotes, dict) else None
                if not self.valid_quote(quote, now):
                    continue
                observed = _stamp(quote['observed_at'])
                price = _number(quote['current_price'])
                state = self._states.setdefault(symbol, {})
                identity = (ref['reference_date'], level)
                if state.get('reference') != identity:
                    state.clear()
                    initial = ref.get('current_price')
                    phase = ('approach' if initial and level*(1-self.APPROACH_PCT) <= initial <= level else
                             'cross' if initial and level < initial <= level*(1+self.EXTENSION_PCT) else 'outside')
                    state.update(reference=identity, previous_price=initial, phase=phase)
                last_observed = state.get('observed_at')
                if last_observed is not None and observed < last_observed:
                    continue
                new_observation = last_observed is None or observed > last_observed
                previous = state.get('previous_price')
                if not new_observation and price != previous:
                    continue
                phase = ('approach' if level*(1-self.APPROACH_PCT) <= price <= level else
                         'cross' if level < price <= level*(1+self.EXTENSION_PCT) else 'outside')
                previous_phase = state.get('phase')
                if new_observation:
                    state.update(previous_price=price, observed_at=observed, phase=phase)
                reclaim_quote = self._reclaim_quote(quote, ref, state, now)
                event = self._catalyst(catalysts.get(symbol) if isinstance(catalysts, dict) else None, now)
                prior = ref['prior_close']
                news_window = prior <= price <= prior*1.02 and price <= level*(1+self.EXTENSION_PCT)
                news_edge = bool(event and event['id'] not in state.get('consumed_catalysts', set()) and news_window)
                pending = self._pending.get(symbol)
                if pending and pending['phase'] == 'cross' and phase != 'cross':
                    self._pending.pop(symbol, None)
                    pending = None
                    if not reclaim_quote:
                        continue
                if pending and pending['phase'] == 'approach' and phase == 'outside':
                    self._pending.pop(symbol, None)
                    pending = None
                if pending and pending['phase'] == 'catalyst' and (not news_edge or not news_window):
                    self._pending.pop(symbol, None)
                    pending = None
                if pending and pending['phase'] == 'reclaim' and not reclaim_quote:
                    self._pending.pop(symbol, None)
                    pending = None
                if phase == 'outside' and not (news_edge or reclaim_quote):
                    self._pending.pop(symbol, None)
                    continue
                last = state.get('last_rescore_at')
                old_price = state.get('last_rescore_price') or ref.get('current_price')
                progressed = bool(new_observation and old_price and price >= old_price*(1+self.MIN_PROGRESS_PCT))
                crossed = new_observation and phase == 'cross' and previous is not None and previous <= level
                entered = new_observation and phase == 'approach' and previous_phase != 'approach'
                bypass = (crossed and state.get('last_rescore_phase') in {'approach', 'catalyst', 'reclaim'}
                          and not state.get('cross_override_used') and progressed)
                due = last is None or (now-last).total_seconds() >= cooldown
                ordinary = phase != 'outside' and ((due and (crossed or entered or progressed)) or bypass)
                if not pending and not (ordinary or (due and (news_edge or reclaim_quote))):
                    continue
                trigger_phase = phase if ordinary else pending['phase'] if pending else 'catalyst'
                chosen_quote = quote
                if reclaim_quote and trigger_phase != 'cross':
                    trigger_phase, chosen_quote = 'reclaim', reclaim_quote
                self._pending[symbol] = {'symbol': symbol, 'phase': trigger_phase,
                    'price': _number(chosen_quote['current_price']),
                    'quote': dict(chosen_quote), 'reference': dict(ref), 'observed_at': chosen_quote['observed_at'],
                    'cross_override': bypass or bool(pending and pending['cross_override']), 'focus': symbol in focused,
                    'catalyst': dict(event) if news_edge and trigger_phase != 'reclaim' else None}
            return self.pending(now)

    def pending(self, now):
        with self._lock:
            self._pending = {key: value for key, value in self._pending.items()
                             if self.valid_trigger(value, now)
                             and (value['phase'] != 'catalyst' or self._catalyst(value.get('catalyst'), now))}
            return sorted(self._pending.values(), key=lambda item: (
                {'cross': 0, 'reclaim': 1, 'catalyst': 2, 'approach': 3}.get(item['phase'], 4), not item['focus'],
                abs(item['price']/item['reference']['resistance20']-1), item['symbol']))

    def mark_started(self, triggers, now):
        with self._lock:
            for item in triggers:
                state = self._states[item['symbol']]
                if item['cross_override']:
                    state['cross_override_used'] = True
                elif item['phase'] in {'approach', 'catalyst', 'reclaim'}:
                    state['cross_override_used'] = False
                if item['phase'] == 'reclaim':
                    state['rescored_reclaim'] = item['quote']['early_entry_setup']['trigger_bar_at']
                if item.get('catalyst'):
                    consumed = state.setdefault('consumed_catalysts', set())
                    consumed.add(item['catalyst']['id'])
                state.update(last_rescore_at=_stamp(now), last_rescore_price=item['price'],
                             last_rescore_phase=item['phase'])
                self._pending.pop(item['symbol'], None)
