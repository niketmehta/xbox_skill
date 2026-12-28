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
    for item in decisions:
        symbol = str(item.get('symbol') or '?').replace('\n', ' ')[:12]
        action = str(item.get('action') or 'WAIT')
        quantity, price, trade_id = (_number(item.get(key)) for key in ('quantity', 'price', 'trade_id'))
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
    lines.extend([
        f"Entry caps: {_percent(None if stock_limit is None else stock_limit * 100)} per stock; "
        f"{_percent(None if sector_limit is None else sector_limit * 100)} per sector.",
        'Hold for months/years; review quarterly or when payout coverage deteriorates.',
        'Cash requires ex-date eligibility and the payment date. Supplemental cash and return of capital stay separate.',
        'Dividend capture is not free profit: the share price can adjust for the payout.',
        'Preview only; no simulated trades recorded by this message.' if test else
        'Automatic paper simulation; BUY = recorded, then HOLD. SELL = recorded exit; SELL REVIEW = no exit recorded.',
        'No reply or broker confirmation required. No brokerage orders.',
    ])
    return '\n'.join(lines)
