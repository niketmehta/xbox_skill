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


def _score_quality_lines(status):
    quality = status.get('score_quality') if isinstance(status, dict) else None
    if not isinstance(quality, dict):
        return []
    label = {'unproven': 'unproven', 'descriptive_only': 'descriptive only'}.get(
        quality.get('status'), 'unknown')

    def count(key):
        number = _number(quality.get(key))
        return str(int(number)) if number is not None and number >= 0 and number.is_integer() else 'unknown'

    return [f"Score validation: {label} | Scored closed paper trades {count('closed_trades')} "
            f"| Target exits {count('target_exits')}"]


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
        lines.extend(_score_quality_lines(trading_status))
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


def _trade_id(value):
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    if isinstance(value, str) and re.fullmatch(r'[1-9][0-9]{0,18}', value):
        return int(value)
    return None


def _execution_reason(execution):
    for key in ('reason', 'scan_skipped', 'error'):
        reason = execution.get(key)
        if isinstance(reason, str) and reason.strip():
            return _text(reason, 220)
    diagnostics = execution.get('scan_diagnostics')
    if isinstance(diagnostics, dict) and isinstance(diagnostics.get('reason'), str):
        return _text(diagnostics['reason'], 220)
    status = str(execution.get('status') or execution.get('scan_status') or '').lower()
    if status in {'outside_session', 'market_closed', 'closed'}:
        return 'Market session is closed; automatic checks resume at the next eligible session.'
    if status in {'locked', 'already_running', 'another_monitor_running', 'lock_unavailable'}:
        return 'Another paper scan is running; a later automatic check will retry.'
    if status == 'scheduled':
        return 'Waiting for the configured portfolio start session.'
    if status in {'paused', 'disabled'}:
        return 'New paper entries are '+status+'; see the portfolio status.'
    return 'No recorded paper entry decision was returned for this check.'


def _trading_rotation_lines(execution, actions_only=False):
    """Describe a switch only when both sides match this scan's fill proofs."""
    rotations = execution.get('rotations')
    if not isinstance(rotations, (list, tuple)):
        return []
    entries, exits = execution.get('new_entries'), execution.get('new_exits')
    entries = entries if isinstance(entries, (list, tuple)) else []
    exits = exits if isinstance(exits, (list, tuple)) else []
    lines = []
    for rotation in rotations[:1]:
        if not isinstance(rotation, dict):
            continue
        old, new = (_text(rotation.get(key), 12).upper() for key in ('from_symbol', 'to_symbol'))
        rotation_id = rotation.get('rotation_id')
        sell_id, buy_id = (_trade_id(rotation.get(key)) for key in ('sold_trade_id', 'bought_trade_id'))
        sold = next((row for row in exits if isinstance(row, dict)
                     and sell_id is not None and _trade_id(row.get('trade_id')) == sell_id
                     and row.get('symbol') == old), None)
        bought = next((row for row in entries if isinstance(row, dict)
                       and buy_id is not None and _trade_id(row.get('trade_id', row.get('id'))) == buy_id
                       and row.get('symbol') == new), None)
        if (not isinstance(rotation_id, str) or not rotation_id
                or not _SYMBOL.fullmatch(old) or not _SYMBOL.fullmatch(new) or old == new
                or sold is None or bought is None
                or sold.get('rotation_id') != rotation_id or bought.get('rotation_id') != rotation_id
                or any(_number(row.get(key)) is None or _number(row.get(key)) <= 0
                       for row, key in ((sold, 'quantity'), (sold, 'fill_price'),
                                        (bought, 'quantity'), (bought, 'entry_price')))):
            if not actions_only:
                lines.append('ROTATION WAIT: Both linked paper fills could not be verified in this scan.')
            continue
        lines.extend(['PAPER ROTATION RECORDED: '+old+' -> '+new,
                      f"SELL {old}: {_number(sold['quantity']):g} shares @ {_money(sold['fill_price'])} | trade {sell_id}",
                      f"BUY {new}: {_number(bought['quantity']):g} shares @ {_money(bought['entry_price'])} | trade {buy_id}",
                      'Why: '+_text(rotation.get('reason') or 'Replacement passed the rotation checks.', 190)])
        comparison = rotation.get('comparison')
        comparison = comparison if isinstance(comparison, dict) else {}
        before, after = (_number(comparison.get(key)) for key in ('held_strength', 'new_strength'))
        if before is not None and after is not None:
            lines.append(f'Current long signal: {before:g} -> {after:g}/100 (direction included).')
        fees = _number(comparison.get('modeled_incremental_fees'))
        if fees is not None and fees >= 0:
            lines.append('Modeled SELL + BUY fees: '+_money(fees))
        lines.append('Rotation '+_text(rotation.get('rotation_id'), 64)+' | Both paper trades recorded together.')
    return lines


def format_trading_decision_message(trading_status, research=None, execution=None,
                                    research_error=False, as_of=None, actions_only=False):
    """Render one research batch's automatic paper execution receipt.

    The monitor supplies ledger-verified decisions. A score or research BUY
    cannot establish a fill. Supplied new_entries are checked for agreement;
    HOLD is checked against the post-scan holdings. For WhatsApp, actions_only
    returns no message unless the batch verifies a purchase or linked rotation.
    """
    lines = ['GENERAL TRADING | AUTOMATIC PAPER DECISIONS']
    status_valid = isinstance(trading_status, dict) and not trading_status.get('error')
    positions = _positions(trading_status) if status_valid else None
    held = {}
    if positions is not None:
        for position in positions:
            symbol = _text(position.get('symbol') if isinstance(position, dict) else position, 12).upper()
            if _SYMBOL.fullmatch(symbol):
                held[symbol] = position if isinstance(position, dict) else {'symbol': symbol}
    if status_valid:
        lines.extend([f"Initial {_money(trading_status.get('initial_capital'))} | Cash {_money(trading_status.get('cash'))} "
                      f"| Equity {_money(trading_status.get('equity'))}", *_holding_lines(trading_status)])
        lines.extend(_score_quality_lines(trading_status))
        if trading_status.get('status') == 'paused':
            lines.append('New buys paused: '+_text(trading_status.get('pause_reason') or 'Portfolio risk pause.', 160))
    else:
        lines.append('Trading ledger status unavailable; cash and holdings unknown.')
    if as_of:
        lines.append('Decision check as of '+_text(as_of, 64))
    policy = research.get('confidence_policy') if isinstance(research, dict) else None
    minimum = _number(policy.get('minimum')) if isinstance(policy, dict) else None
    minimum = minimum if minimum is not None and 0 <= minimum <= 100 else None
    lines.append(f'Shared minimum {minimum:g}/100 signal strength.' if minimum is not None else
                 'Shared signal-strength minimum unavailable in this research batch.')
    footer = ['', 'Automatic paper simulation. No brokerage orders.',
              'Signal strength is a rule-based score, not a calibrated win probability. R/R measures planned payoff.']
    run_id = research.get('run_id') if isinstance(research, dict) else None
    if (not isinstance(execution, dict) or not isinstance(run_id, str) or not run_id
            or execution.get('research_run_id') != run_id):
        if actions_only:
            return None
        lines.append('WAIT: Research batch and paper execution could not be matched; this receipt verifies no new fill.')
        return '\n'.join(lines+footer)
    if research_error:
        lines.append('Research coverage is incomplete; only verified ledger outcomes are reported.')
    rotation_lines = _trading_rotation_lines(execution, actions_only=actions_only)
    if rotation_lines:
        lines.extend(['', *rotation_lines])
    picks = {}
    for key in ('recommendations', 'candidate_snapshot'):
        candidates = research.get(key)
        for pick in candidates if isinstance(candidates, (list, tuple)) else []:
            if isinstance(pick, dict):
                picks.setdefault(_text(pick.get('symbol'), 12).upper(), pick)
    raw_decisions = execution.get('paper_decisions')
    decisions = [row for row in raw_decisions if isinstance(row, dict)] if isinstance(raw_decisions, (list, tuple)) else []
    seen, rows = set(), []
    for row in decisions:
        symbol = _text(row.get('symbol'), 12).upper()
        if not _SYMBOL.fullmatch(symbol) or symbol in seen:
            continue
        seen.add(symbol)
        action = str(row.get('action') or '').upper()
        reason = _text(row.get('reason'), 150)
        quantity, price, trade_id = _number(row.get('quantity')), _number(row.get('entry_price')), _trade_id(row.get('trade_id'))
        fill = row
        if action == 'BUY_RECORDED':
            if trade_id is None or quantity is None or price is None or quantity <= 0 or price <= 0:
                action, reason = 'WAIT', 'No valid recorded fill ID, quantity and entry price were supplied.'
            elif 'new_entries' in execution:
                entries = execution.get('new_entries')
                match = next((entry for entry in entries if isinstance(entry, dict)
                              and _trade_id(entry.get('trade_id', entry.get('id'))) == trade_id
                              and _text(entry.get('symbol'), 12).upper() == symbol), None) if isinstance(entries, (list, tuple)) else None
                if (match is None or _number(match.get('quantity')) != quantity
                        or _number(match.get('entry_price')) != price):
                    action, reason = 'WAIT', 'The claimed fill does not match this scan\'s recorded entries.'
                else:
                    fill = {**match, **row}
        elif action == 'HOLD':
            position = held.get(symbol)
            held_quantity = _number(position.get('quantity')) if position else None
            if position is None or (position.get('quantity') is not None and (held_quantity is None or held_quantity <= 0)):
                action, reason = 'WAIT', 'An open holding could not be verified in the post-scan ledger.'
            else:
                quantity = held_quantity
        elif action not in {'WAIT', 'REJECTED'}:
            action, reason = 'WAIT', 'No recorded paper fill or supported holding decision was supplied.'
        if actions_only and action != 'BUY_RECORDED':
            continue
        pick = picks.get(symbol) or {}
        strength = _number(row.get('confidence', pick.get('confidence')))
        strength = strength if strength is not None and 0 <= strength <= 100 else None
        score_line = ('Signal strength '+(f'{strength:g}/100' if strength is not None else 'unknown')
                      +(f' | shared minimum {minimum:g}/100' if minimum is not None else ' | shared minimum unknown'))
        components = fill.get('score_components') if action == 'BUY_RECORDED' else pick.get('score_components')
        if isinstance(components, dict) and strength is not None:
            base = _number(components.get('base_strength'))
            bonus = _number(components.get('setup_reinforcement_points'))
            if base is not None and 0 <= base < strength and bonus is not None and 0 < bonus <= 4:
                if math.isclose(min(100, base + bonus), strength):
                    score_line += f' | Base {base:g} + {bonus:g} setup points'
        if action == 'BUY_RECORDED':
            stop, target = _number(fill.get('stop_loss')), _number(fill.get('target_price'))
            presentation = trade_presentation(price, stop, target,
                horizon=row.get('horizon') or pick.get('horizon') or research.get('horizon', 'WEEK'))
            block = [f'BUY RECORDED: {symbol} | Trade {trade_id} | {quantity:g} shares @ {_money(price)}',
                     f"Stop {_money(stop)} | Target {_money(target)} | R/R "
                     +(f"{presentation['risk_reward_score']}/10" if presentation['risk_reward_score'] is not None else 'N/A'),
                     score_line, 'Target window: '+presentation['target_timeframe']['label']+' from entry.',
                     'Reason: '+(reason or 'Paper purchase recorded in the ledger.')]
        elif action == 'HOLD':
            block = ['HOLD: '+symbol+(f' | {quantity:g} shares' if quantity is not None else ' | Recorded paper holding'),
                     reason or 'Existing paper position remains open.', score_line]
        else:
            block = ['WAIT: '+symbol+' | '+('Entry rejected: ' if action == 'REJECTED' else '')
                     +(reason or _execution_reason(execution)), score_line]
        rows.append((action, block))
    if actions_only:
        if not rows and not rotation_lines:
            return None
    else:
        # A missing symbol decision must never fall back to the research BUY label.
        for symbol in picks:
            if symbol not in seen and _SYMBOL.fullmatch(symbol):
                rows.append(('WAIT', ['WAIT: '+symbol+' | '+_execution_reason(execution)]))
        counts = {action: sum(row[0] == action for row in rows) for action in ('BUY_RECORDED', 'HOLD')}
        lines.append(f"This check: {counts['BUY_RECORDED']} buys recorded | {counts['HOLD']} holds | "
                     f"{len(rows)-sum(counts.values())} waiting.")
        if not rows:
            lines.append('WAIT: '+_execution_reason(execution))
    rows.sort(key=lambda row: {'BUY_RECORDED': 0, 'HOLD': 1}.get(row[0], 2))
    rendered = 0
    for _, block in rows[:10]:
        # Reserve space for a complete footer and the omission count; never
        # truncate a fill mid-line or hide that additional outcomes exist.
        if len('\n'.join(lines+['']+block+footer))+90 > 3500:
            break
        lines.extend(['', *block])
        rendered += 1
    if len(rows) > rendered:
        lines.append(f'{len(rows)-rendered} additional decision(s) not shown in this receipt.')
    return '\n'.join(lines+footer)


def format_trading_research_message(trading_status, research=None,
                                    research_error=False, as_of=None, execution=None):
    """Render a bound decision receipt or a legacy read-only research summary.

    Supplying execution selects the unified receipt. Without it, at most five
    saved references are shown without claiming any recorded fill. Reward/risk
    is recalculated from displayed levels using the 1-10 scale.
    """
    if execution is not None:
        return format_trading_decision_message(trading_status, research, execution,
                                              research_error=research_error, as_of=as_of)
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
    lines.extend(['RESEARCH WATCHLIST: ideas only; this message records no paper trade.',
                  'This watchlist belongs to the general trading book, separate from dividend income.'])
    policy_present = isinstance(research, dict) and 'confidence_policy' in research
    policy = research.get('confidence_policy') if policy_present else None
    minimum = _number(policy.get('minimum')) if isinstance(policy, dict) else None
    policy_valid = not policy_present or (minimum is not None and 0 <= minimum <= 100)
    if policy_present and policy_valid:
        lines.append(f'Shared minimum {minimum:g}/100 signal strength for this research run.')
    elif policy_present:
        lines.append('Shared signal-strength minimum is unavailable; research eligibility cannot be verified.')
    else:
        lines.append('Shared minimum not recorded in this saved research.')

    picks = research.get('recommendations') if isinstance(research, dict) else None
    unavailable = (research_error or not isinstance(picks, (list, tuple))
                   or (not picks and bool(research.get('errors'))
                       and _number(research.get('candidate_count')) == 0))
    if unavailable:
        lines.append('Research unavailable; no fresh candidates published. This does not mean no stocks qualified.')
    elif not policy_valid:
        lines.append('Research unavailable; the recorded signal-strength policy is missing or invalid.')
    else:
        published, invalid, invalid_strength, seen = 0, 0, 0, set()
        for pick in picks:
            if not isinstance(pick, dict) or not pick.get('actionable') or str(pick.get('action', '')).upper() != 'BUY':
                continue
            symbol = _text(pick.get('symbol'), 12).upper()
            if not _SYMBOL.fullmatch(symbol) or symbol in seen:
                continue
            seen.add(symbol)
            raw_strength = pick.get('confidence')
            strength = _number(raw_strength)
            if strength is None or not 0 <= strength <= 100:
                if policy_present or raw_strength is not None:
                    invalid_strength += 1
                    continue
            elif minimum is not None and strength < minimum:
                invalid_strength += 1
                continue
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
                'Signal strength ' + (f'{strength:g}/100' if strength is not None else 'unknown')
                + (f' | shared minimum {minimum:g}/100' if minimum is not None else ' | shared minimum not recorded'),
                f"R/R {presentation['risk_reward_score']}/10 | Target window: "
                + presentation['target_timeframe']['label'] + ' from entry.',
            ])
            published += 1
            if published == 5:
                break
        if not published:
            lines.append('No publishable research candidates; reference levels were incomplete.' if invalid else
                         'No publishable research candidates meet the recorded signal-strength policy.' if invalid_strength else
                         'No qualifying council research candidates in this run.')
        elif invalid:
            lines.append(f'{invalid} candidate(s) omitted because reference levels were incomplete.')
        if invalid_strength:
            lines.append(f'{invalid_strength} candidate(s) omitted: signal strength missing, invalid or below the shared minimum.'
                         if policy_present else
                         f'{invalid_strength} candidate(s) omitted because the supplied signal strength was invalid.')
        if research.get('errors'):
            lines.append(f"Research coverage is partial; {len(research['errors'])} analysis error(s) recorded.")
    lines.extend(['', 'Fresh prices, entry triggers and risk limits must pass before an automatic simulated fill.',
                  'Recorded fills arrive separately: PAPER BUY RECORDED - HOLD / PAPER EXIT RECORDED.',
                  'No reply or broker confirmation required. No brokerage orders.',
                  'Signal strength is a rule-based score, not a calibrated win probability.',
                  'R/R describes planned reward/risk, not probability of profit.'])
    return '\n'.join(lines)
