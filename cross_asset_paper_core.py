"""Shared prices, allocation rules and accounting for paper ETF portfolios."""

from datetime import date, datetime, time, timedelta, timezone
import math
from zoneinfo import ZoneInfo

from data_provider import MarketDataProvider
from market_calendar import MarketCalendar
from simulation_replay import timestamp


EASTERN = ZoneInfo('America/New_York')
UNIVERSE = ('VTI', 'VEA', 'VWO', 'IEF', 'GLD')
BILLS = 'SGOV'
SYMBOLS = (*UNIVERSE, BILLS)
LOOKBACK = 126
CAPITAL = 10_000
SIDE_COST = .0005
PUBLICATION_DELAY = timedelta(minutes=16)


def rank_targets(closes, index):
    if index < LOOKBACK:
        raise ValueError('The rotation needs 127 verified completed closing prices')
    returns = {symbol: closes[symbol][index] / closes[symbol][index - LOOKBACK] - 1 for symbol in SYMBOLS}
    ranked = sorted(((returns[symbol], symbol) for symbol in UNIVERSE), reverse=True)
    weights = {symbol: .5 for change, symbol in ranked[:2] if change > returns[BILLS]}
    if len(weights) < 2:
        weights[BILLS] = 1 - .5 * len(weights)
    return weights, returns


def _session_index(sessions, now):
    ordered = sorted(sessions, key=lambda item: item['date'])
    days = [date.fromisoformat(item['date']) for item in ordered]
    if len(set(days)) != len(days):
        raise ValueError('Duplicate exchange session')
    complete = [i for i, data in enumerate(ordered)
                if datetime.combine(days[i], time.fromisoformat(data['close']), EASTERN) + PUBLICATION_DELAY <= now]
    return days, max(complete, default=-1)


def _usable_prices(symbol, day, prices):
    row = prices.get(symbol, {}).get(day)
    if (not row or any(not isinstance(row.get(key), (float, int)) or isinstance(row[key], bool)
                       or not math.isfinite(row[key]) or row[key] <= 0 for key in ('o', 'c'))):
        raise ValueError(f'Missing or invalid consolidated price for {symbol} on {day}')
    return row


def _plan(days, index, closes, now):
    target, returns = rank_targets(closes, index-1)
    return {'signal_date': str(days[index-1]), 'execution_date': str(days[index]),
            'prepared_at': now.isoformat(), 'prepared_on_execution_date_or_later': now.astimezone(EASTERN).date() >= days[index],
            'target_weights': target, 'lookback_returns': returns}


def _advance_book(previous, now_open, now_close, prior_close, weights, capital):
    if previous is None:
        open_values, equity = {}, capital
    else:
        open_values = {symbol: value * now_open[symbol] / prior_close[symbol]
                       for symbol, value in previous['positions'].items()}
        equity = sum(open_values.values())
    trading_cost, trades = 0.0, []
    if weights is not None:
        traded_symbols = set(open_values) | set(weights)
        remaining = equity
        for _ in range(10):
            volume = sum(abs(remaining*weights.get(s, 0) - open_values.get(s, 0)) for s in traded_symbols)
            remaining = equity - volume*SIDE_COST
        for symbol in sorted(traded_symbols):
            change = remaining*weights.get(symbol, 0) - open_values.get(symbol, 0)
            if abs(change) > 1e-8:
                trades.append({'symbol': symbol, 'action': 'BUY' if change > 0 else 'SELL',
                               'open_notional': abs(change), 'cost': abs(change)*SIDE_COST})
        trading_cost = sum(row['cost'] for row in trades)
        open_values = {symbol: remaining * weight for symbol, weight in weights.items()}
    closing_values = {symbol: value * now_close[symbol] / now_open[symbol] for symbol, value in open_values.items()}
    closing_equity = sum(closing_values.values())
    peak = max(closing_equity, previous['peak'] if previous else capital)
    worst = min(closing_equity / peak - 1, previous['max_drawdown'] if previous else 0.0)
    return {'positions': closing_values, 'equity': closing_equity, 'peak': peak, 'max_drawdown': worst,
            'cost_to_date': trading_cost + (previous['cost_to_date'] if previous else 0.0), 'open_trades': trades}


def advance_allocations(state, sessions, prices, now, allocations, capital):
    symbols = tuple(dict.fromkeys((*SYMBOLS, *(s for weights in allocations.values() if weights for s in weights))))
    days, completed = _session_index(sessions, now)
    closes_at = {item['date']: time.fromisoformat(item['close']) for item in sessions}
    start = date.fromisoformat(state['start_date'])
    if start not in days:
        raise ValueError('Trial start must be a verified regular exchange session')
    if completed < 0:
        return state
    start_index = days.index(start)
    closes = {symbol: [_usable_prices(symbol, day, prices)['c'] for day in days[:completed+1]] for symbol in symbols}
    plans = {item['execution_date']: item for item in state['plans']}
    last_mark = state['marks'][-1] if state['marks'] else None
    first_new = days.index(date.fromisoformat(last_mark['date'])) + 1 if last_mark else start_index
    for index in range(first_new, completed+1):
        day = str(days[index])
        weights = None
        if index == start_index or days[index-1].month != days[index].month:
            if day not in plans:
                plans[day] = _plan(days, index, closes, now)
                state['plans'].append(plans[day])
            weights = plans[day]['target_weights']
        opens = {symbol: _usable_prices(symbol, days[index], prices)['o'] for symbol in symbols}
        current = {symbol: series[index] for symbol, series in closes.items()}
        previous = {symbol: series[index-1] for symbol, series in closes.items()}
        books = {name: _advance_book(last_mark['books'][name] if last_mark else None, opens, current, previous,
                                    weights if name == 'rotation' else initial if not last_mark else None, capital)
                 for name, initial in allocations.items()}
        closed = datetime.combine(days[index], closes_at[day], EASTERN).astimezone(timezone.utc)
        last_mark = {'date': day, 'recorded_at': now.isoformat(), 'marked_at': closed.isoformat(), 'books': books}
        state['marks'].append(last_mark)
    next_open = completed + 1
    if (start_index <= next_open < len(days) and str(days[next_open]) not in plans
            and (next_open == start_index or days[completed].month != days[next_open].month)):
        state['plans'].append(_plan(days, next_open, closes, now))
    return state


def read_market(start, now, symbols=SYMBOLS):
    warmup = start - timedelta(days=240)
    through = max(start, now.astimezone(EASTERN).date()) + timedelta(days=35)
    sessions = MarketCalendar().exchange_sessions(warmup, through)
    days, complete = _session_index(sessions, now)
    if complete < 0:
        raise ValueError('There is no completed regular exchange session')
    close_time = next(item['close'] for item in sessions if item['date'] == str(days[complete]))
    last_close = datetime.combine(days[complete], time.fromisoformat(close_time), EASTERN)
    raw = MarketDataProvider(research_feed='sip').get_research_bars(
        symbols, '1Day', datetime.combine(warmup, time(), EASTERN), last_close, adjustment='all')
    prices = {symbol: {timestamp(item['t']).astimezone(EASTERN).date(): item for item in records}
              for symbol, records in raw.items()}
    return sessions, prices
