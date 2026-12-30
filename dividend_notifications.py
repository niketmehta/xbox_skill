"""Pure WhatsApp-ready dividend-plan text; never sends messages or changes a ledger."""

from datetime import date
import math


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _money(value):
    value = _number(value)
    return 'unknown' if value is None else f'${value:,.2f}'


def _percent(value):
    value = _number(value)
    return 'unknown' if value is None else f'{value:g}%'


def _decision_lines(decisions):
    """Summarize final scan outcomes. A research budget is never a BUY receipt."""
    lines = ['Final research and paper-ledger decisions:']
    rotations = {}
    for item in decisions:
        key = item.get('rotation_id')
        if isinstance(key, str) and key:
            rotations.setdefault(key, []).append(item)
    rendered = set()
    for item in decisions:
        symbol = str(item.get('symbol') or '?').replace('\n', ' ')[:12]
        action = str(item.get('action') or 'WAIT')
        quantity, price, trade_id = (_number(item.get(key)) for key in ('quantity', 'price', 'trade_id'))
        rotation_id = item.get('rotation_id')
        if rotation_id:
            if not isinstance(rotation_id, str):
                lines.append('ROTATION WAIT: Both linked dividend paper fills could not be verified.')
                continue
            if rotation_id in rendered:
                continue
            rendered.add(rotation_id)
            pair = rotations.get(rotation_id, [])
            sell = next((row for row in pair if row.get('action') == 'SELL_RECORDED'), None)
            buy = next((row for row in pair if row.get('action') == 'BUY_RECORDED'), None)
            valid = sell is not None and buy is not None and len(pair) == 2
            if valid:
                for row in (sell, buy):
                    values = [_number(row.get(key)) for key in ('quantity', 'price', 'trade_id')]
                    valid = valid and all(value is not None and value > 0 for value in values)
                    valid = valid and all(value is not None and value == int(value) for value in (values[0], values[2]))
                valid = (valid and sell.get('from_symbol') == buy.get('from_symbol') == sell.get('symbol')
                         and sell.get('to_symbol') == buy.get('to_symbol') == buy.get('symbol')
                         and sell.get('symbol') != buy.get('symbol')
                         and _number(sell.get('sell_trade_id')) == _number(buy.get('sell_trade_id')) == _number(sell.get('trade_id'))
                         and _number(sell.get('buy_trade_id')) == _number(buy.get('buy_trade_id')) == _number(buy.get('trade_id')))
            if not valid:
                lines.append('ROTATION WAIT: Both linked dividend paper fills could not be verified.')
                continue
            old, new = (str(row['symbol']).replace('\n', ' ')[:12] for row in (sell, buy))
            lines.extend([f'DIVIDEND PAPER ROTATION RECORDED: {old} -> {new}',
                          f"SELL {old}: {int(_number(sell['quantity']))} shares @ {_money(sell['price'])} | trade #{int(_number(sell['trade_id']))}",
                          f"BUY {new}: {int(_number(buy['quantity']))} shares @ {_money(buy['price'])} | trade #{int(_number(buy['trade_id']))}",
                          'Why: '+str((buy.get('reasons') or ['Verified income replacement checks passed'])[0]).replace('\n', ' ')[:190],
                          'Linked rotation '+str(rotation_id).replace('\n', ' ')[:80]+'. Both paper trades recorded.'])
            continue
        if (action == 'BUY_RECORDED' and trade_id is not None and trade_id > 0
                and trade_id == int(trade_id) and quantity is not None and quantity > 0
                and quantity == int(quantity) and price is not None and price > 0):
            lines.append(f'BUY RECORDED: {symbol} | {int(quantity)} shares @ {_money(price)} | trade #{int(trade_id)}')
        elif action == 'HOLD':
            shares = f' | {int(quantity)} shares recorded' if quantity is not None and quantity > 0 else ''
            lines.append(f'HOLD: {symbol}{shares} | existing dividend paper holding')
        else:
            label = 'REJECTED' if action == 'REJECTED' else 'WAIT'
            reasons = item.get('reasons') or ['No recorded paper purchase']
            reason = ('Recorded paper fill is not verified' if action == 'BUY_RECORDED'
                      else str(reasons[0]).replace('\n', ' '))
            if len(reason) > 90:
                reason = reason[:87] + '...'
            lines.append(f'{label}: {symbol} | {reason}')
    return lines


def format_dividend_plan_message(status, start_date='2026-12-21', test=False):
    """Render current paper state separately from allocations and yield scenarios.

    A test message previews the format without claiming to change the ledger.
    A zero estimate is shown only when supplied by the ledger; unknown verified
    rates remain unknown. Monthly averages never stand in for actual receipts.
    """
    start = date.fromisoformat(str(start_date))
    start_label = start.strftime('%A, %b %d, %Y')
    positions = status.get('positions') or []
    goal = _number(status.get('goal_monthly'))
    estimate = _number(status.get('projected_monthly_regular_cash'))
    plan = status.get('allocation_plan') or []
    decisions = status.get('paper_decisions') or status.get('decisions') or []
    limits = status.get('limits') or {}
    lines = [
        'TEST PREVIEW - DIVIDEND SIMULATION' if test else 'DIVIDEND PAPER SIMULATION',
        f"DIVIDEND INCOME | {_money(status.get('initial_capital'))} PAPER",
        ('Preview start: ' if test else 'Simulation start: ') + start_label + '.',
        f"Separate paper capital {_money(status.get('initial_capital'))} | Cash {_money(status.get('cash'))}",
        f"Holdings: {len(positions)} | Equity {_money(status.get('equity'))}",
        'Income allocations and holdings; separate from general trading picks.',
    ]
    if not positions:
        lines.append('Waiting for passing safety checks and fresh eligible prices; no simulated holdings opened yet.')
    lines.extend([
        f"Regular cash run-rate: {_money(estimate)}/month"
        + (' (no holdings).' if not positions and estimate == 0 else ' (not guaranteed).'),
        f"Cash distributions received: {_money(status.get('cash_distributions_received'))}",
        f"Classified dividend income received: {_money(status.get('classified_dividend_income'))}",
        '',
        f"Income goal: {_money(goal)}/month requires {_percent(status.get('required_annual_yield_pct'))} annual cash yield before tax.",
    ])
    if goal is not None and (estimate is None or estimate < goal):
        lines.append('Goal is unfunded; this is not a sustainable yield expectation.')
    if decisions:
        lines.extend(['', *_decision_lines(decisions)])
        if status.get('decision_as_of'):
            lines.append('Decision scan: ' + str(status['decision_as_of']))
    else:
        lines.append('Yield examples, not forecasts (gross monthly averages):')
    scenarios = []
    for scenario in status.get('yield_scenarios') or []:
        rate = _number(scenario.get('annual_yield_pct'))
        if rate in {4, 6, 8}:
            scenarios.append(f"{rate:g}% -> {_money(scenario.get('monthly_average'))}")
    if not decisions:
        lines.append(' | '.join(scenarios) if scenarios else 'Scenarios unavailable.')
    if plan and not decisions:
        budgets = [_number(item.get('budget')) for item in plan]
        same_budget = budgets[0] is not None and all(value == budgets[0] for value in budgets)
        lines.extend([
            '',
            ('Proposed allocation' + (f': {_money(budgets[0])} per name:' if same_budget else ':')
             if test else 'Research watchlist (names and budgets are not paper fills):'),
            ', '.join(str(item['symbol']) for item in plan),
        ])
        monthly = [item['symbol'] for item in plan if item.get('symbol') in {'O', 'ADC', 'MAIN'}]
        if monthly:
            lines.append('Monthly payers: ' + ', '.join(monthly) + '; other candidates pay quarterly.')
    stock_limit = _number(limits.get('max_position_pct'))
    sector_limit = _number(limits.get('max_sector_pct'))
    if status.get('allocation_profile') == 'etf_60_40':
        allocations = (f"{item['symbol']} {_percent(item.get('weight_pct'))} ({_money(item.get('budget'))})"
                       for item in plan)
        allocation_line = 'Dividend ETF targets: ' + ' | '.join(allocations)
        review_line = 'Review weights, fund expenses and distributions quarterly.'
    else:
        allocation_line = (f"Entry caps: {_percent(None if stock_limit is None else stock_limit * 100)} per stock; "
                           f"{_percent(None if sector_limit is None else sector_limit * 100)} per sector.")
        review_line = 'Hold for months/years; review quarterly or when payout coverage deteriorates.'
    lines.extend([
        allocation_line,
        review_line,
        'Cash requires ex-date eligibility and the payment date. Supplemental cash and return of capital stay separate.',
        'Dividend capture is not free profit: the share price can adjust for the payout.',
        'Preview only; no simulated trades recorded by this message.' if test else
        'Automatic paper simulation; BUY = recorded, then HOLD. SELL = recorded exit; SELL REVIEW = no exit recorded.',
        'No reply or broker confirmation required. No brokerage orders.',
    ])
    return '\n'.join(lines)
