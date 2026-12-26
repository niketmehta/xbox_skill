"""Pure messages for the two independent paper portfolios.

Research references are never presented as ledger fills. Each portfolio keeps
its own cash, valuation, position count and income reporting.
"""

import math
import re

from trade_presentation import trade_presentation


_SYMBOL = re.compile(r'^[A-Z0-9][A-Z0-9.\-]{0,9}$')


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _money(value, signed=False):
    number = _number(value)
    if number is None:
        return 'unknown'
    return f'${number:+,.2f}' if signed else f'${number:,.2f}'


def _text(value, limit=120):
    return ' '.join(str(value or '').split())[:limit]


def _positions(status):
    positions = status.get('positions')
    if isinstance(positions, dict):
        # Older general-portfolio representations use symbols as keys.
        return [dict(value, symbol=key) if isinstance(value, dict) else {'symbol': key}
                for key, value in positions.items()]
    if not isinstance(positions, (list, tuple)):
        return None
    return positions


def _holding_lines(status):
    positions = _positions(status)
    if positions is None:
        return ['Open positions: unknown', 'Holdings unavailable.']
    symbols = []
    for position in positions:
        raw = position.get('symbol') if isinstance(position, dict) else position
        symbol = _text(raw, 12).upper()
        if _SYMBOL.fullmatch(symbol) and symbol not in symbols:
            symbols.append(symbol)
    held = ', '.join(symbols[:20])
    if len(symbols) > 20:
        held += f' (+{len(symbols) - 20} more)'
    return [f'Open positions: {len(positions)}',
            'Held: ' + (held if symbols else 'none' if not positions else 'symbols unavailable')]


def _book_lines(title, status):
    if not isinstance(status, dict) or status.get('error'):
        return [title + ' | Status unavailable', 'Open positions: unknown']
    lines = [title + ' | Initial ' + _money(status.get('initial_capital')),
             f"Cash {_money(status.get('cash'))} | Equity {_money(status.get('equity'))}",
             *_holding_lines(status)]
    action = status.get('action_summary') or {}
    if action:
        lines.append('Action: ' + _text(action.get('action'), 40) + ' - ' + _text(action.get('reason'), 240))
    stale = [_text(symbol, 12).upper() for symbol in (status.get('stale_symbols') or [])]
    stale = [symbol for symbol in stale if _SYMBOL.fullmatch(symbol)]
    if stale:
        lines.append('Stale saved marks: ' + ', '.join(stale[:20]))
    return lines


def format_portfolio_snapshot(trading_status, dividend_status=None, label='EOD',
                              as_of=None, dividend_error=False, confirmed_status=None):
    """Render both books without aggregating their cash or position counts.

    ``as_of`` identifies the report, not a promise that each saved mark is live.
    A failed dividend read remains unknown rather than becoming zero holdings.
    """
    lines = [_text(label, 64) + ' | TWO SEPARATE PAPER PORTFOLIOS']
    if as_of:
        lines.append('Report as of ' + _text(as_of, 64))
    lines.extend(_book_lines('GENERAL TRADING', trading_status))
    if isinstance(trading_status, dict) and not trading_status.get('error'):
        lines.append('Total P/L since inception: ' + _money(trading_status.get('total_pnl'), signed=True))
        if trading_status.get('status') == 'paused':
            lines.append('New buys paused: ' + _text(trading_status.get('pause_reason') or 'See portfolio risk status.'))
    lines.append('')
    if dividend_error or not isinstance(dividend_status, dict) or dividend_status.get('error'):
        lines.extend(['DIVIDEND INCOME | Status unavailable',
                      'Open positions: unknown; dividend ledger could not be read.'])
    else:
        lines.extend(_book_lines('DIVIDEND INCOME', dividend_status))
        lines.extend([
            'Regular cash estimate: ' + _money(dividend_status.get('projected_monthly_regular_cash'))
            + '/month (before tax; not guaranteed).',
            'Cash distributions received: ' + _money(dividend_status.get('cash_distributions_received')),
            'Classified dividend income received: ' + _money(dividend_status.get('classified_dividend_income')),
        ])
    lines.append('')
    if confirmed_status is not None:
        actual = confirmed_status.get('positions') or []
        lines.append('CONFIRMED ACTUAL HOLDINGS | User-recorded fills; alerts only')
        if actual:
            for position in actual[:10]:
                lines.append(f"{_text(position.get('book'), 12)}: {_text(position.get('symbol'), 12)} "
                             f"| {position.get('quantity')} shares | Stop {_money(position.get('stop_price'))}")
        else:
            lines.append('No actual buys recorded. Paper proposals and fills do not establish actual ownership.')
    lines.extend(['', 'Paper holdings, P/L and income are simulated; each book keeps separate cash and positions.',
                  'Automatic simulation. No reply or broker confirmation required. No brokerage orders.',
                  'Equity uses last observed marks; marks may be stale.'])
    return '\n'.join(lines)


def format_trading_research_message(trading_status, research=None,
                                    research_error=False, as_of=None):
    """Render at most five council BUY research candidates, never paper fills.

    Invalid directional price levels are omitted, including NaN/Inf. Reward/
    risk is recalculated from displayed references using the shared 1-10 scale.
    """
    lines = ['GENERAL TRADING | DAILY RESEARCH WATCHLIST']
    if isinstance(trading_status, dict) and not trading_status.get('error'):
        lines.extend([
            f"Initial {_money(trading_status.get('initial_capital'))} | Cash {_money(trading_status.get('cash'))}",
            _holding_lines(trading_status)[0],
        ])
        if trading_status.get('status') == 'paused':
            lines.append('New buys paused: ' + _text(trading_status.get('pause_reason') or 'See portfolio risk status.'))
    else:
        lines.append('Trading ledger status unavailable; cash and holdings unknown.')
    generated = as_of or (research.get('generated_at') if isinstance(research, dict) else None)
    if generated:
        lines.append('Research as of ' + _text(generated, 64))
    lines.extend(['Research candidates, not executed paper buys.',
                  'This watchlist belongs to the general trading book, separate from dividend income.'])

    picks = research.get('recommendations') if isinstance(research, dict) else None
    unavailable = (research_error or not isinstance(picks, (list, tuple))
                   or (not picks and bool(research.get('errors'))
                       and _number(research.get('candidate_count')) == 0))
    if unavailable:
        lines.append('Research unavailable; no fresh candidates published. This does not mean no stocks qualified.')
    else:
        published, invalid, seen = 0, 0, set()
        for pick in picks:
            if not isinstance(pick, dict) or not pick.get('actionable') or str(pick.get('action', '')).upper() != 'BUY':
                continue
            symbol = _text(pick.get('symbol'), 12).upper()
            if not _SYMBOL.fullmatch(symbol) or symbol in seen:
                continue
            seen.add(symbol)
            entry = _number(pick.get('buy_zone', pick.get('current_price')))
            stop = _number(pick.get('stop_loss'))
            target = _number(pick.get('exit_price', pick.get('target_price')))
            if entry is None or stop is None or target is None or not 0 < stop < entry < target:
                invalid += 1
                continue
            presentation = trade_presentation(entry, stop, target,
                                              horizon=pick.get('horizon') or research.get('horizon', 'WEEK'))
            if presentation['risk_reward_score'] is None:
                invalid += 1
                continue
            lines.extend([
                '',
                f"{symbol} | Reference {_money(entry)} | Stop {_money(stop)} | Target {_money(target)}",
                f"R/R {presentation['risk_reward_score']}/10 | Target window: "
                + presentation['target_timeframe']['label'] + ' from entry.',
            ])
            published += 1
            if published == 5:
                break
        if not published:
            lines.append('No publishable research candidates; reference levels were incomplete.' if invalid else
                         'No qualifying council research candidates in this run.')
        elif invalid:
            lines.append(f'{invalid} candidate(s) omitted because reference levels were incomplete.')
        if research.get('errors'):
            lines.append(f"Research coverage is partial; {len(research['errors'])} analysis error(s) recorded.")
    lines.extend(['', 'Fresh prices, entry triggers and risk limits must pass before an automatic simulated fill.',
                  'Separate simulated BUY = recorded, then HOLD; simulated SELL = recorded exit.',
                  'No reply or broker confirmation required. No brokerage orders.',
                  'R/R describes planned reward/risk, not probability of profit.'])
    return '\n'.join(lines)
