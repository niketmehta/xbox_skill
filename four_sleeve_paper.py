"""Four funded ETF paper sleeves with a durable cross-asset rotation receipt."""

import argparse
from contextlib import closing
from datetime import date, datetime, timezone
import json
from pathlib import Path
import sqlite3

from config import Config
from cross_asset_paper_core import SIDE_COST, SYMBOLS, advance_allocations, read_market


CAPITAL_PER_SLEEVE = 12_500
ALLOCATIONS = {'vti': {'VTI': 1.0}, 'dividends': {'SCHD': .6, 'DGRO': .4},
               'rotation': None, 'treasury': {'SGOV': 1.0}}
CAPITAL = CAPITAL_PER_SLEEVE * len(ALLOCATIONS)
MARKET_SYMBOLS = (*SYMBOLS, 'SCHD', 'DGRO')
VERSION = 'four_sleeve_126_v1'
TABLES = {'four_sleeve_paper', 'four_paper_rotation_outbox'}


def new_state(start, now):
    return {'version': VERSION, 'paper_only': True, 'start_date': str(start), 'created_at': now.isoformat(),
            'capital_per_sleeve': CAPITAL_PER_SLEEVE, 'cost_bps_per_side': SIDE_COST * 10000,
            'plans': [], 'marks': []}


def _status(state):
    latest = state['marks'][-1] if state['marks'] else None
    current = [plan for plan in state['plans'] if latest and plan['execution_date'] <= latest['date']]
    pending = [plan for plan in state['plans'] if not latest or plan['execution_date'] > latest['date']]
    rotation_plan = current[-1] if current else pending[0] if pending else None
    cash = 0 if latest else CAPITAL
    equity = sum(book['equity'] for book in latest['books'].values()) if latest else CAPITAL
    history = [{'observed_at': mark['marked_at'], 'combined_equity': sum(book['equity'] for book in mark['books'].values())}
               for mark in state['marks'][-365:]]
    return {'paper_only': True, 'version': VERSION, 'status': 'tracking' if latest else
            'awaiting_first_close' if pending else 'scheduled', 'start_date': state['start_date'],
            'initial_capital': CAPITAL, 'capital_per_sleeve': CAPITAL_PER_SLEEVE,
            'allocations': {**ALLOCATIONS, 'rotation': rotation_plan['target_weights'] if rotation_plan else {}},
            'last_completed': latest, 'pending_rebalances': pending, 'completed_paper_sessions': len(state['marks']),
            'cash': cash, 'equity': equity, 'total_pnl': equity - CAPITAL, 'equity_history': history,
            'cost_bps_per_side': state['cost_bps_per_side']}


def _load(db, start, now):
    row = db.execute('SELECT state_json FROM four_sleeve_paper WHERE id=1').fetchone()
    state = json.loads(row[0]) if row else new_state(start, now)
    if (state['version'] != VERSION or state['paper_only'] is not True or state['start_date'] != str(start)
            or state['capital_per_sleeve'] != CAPITAL_PER_SLEEVE
            or state['cost_bps_per_side'] != SIDE_COST * 10000):
        raise ValueError('The paper ledger has a different frozen policy or start date')
    return state


def read_paper_status(path, start):
    now = datetime.now(timezone.utc)
    path = Path(path)
    if not path.is_file():
        return {**_status(new_state(start, now)), 'status': 'unavailable'}
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=5)) as db:
        return _status(_load(db, start, now))


def run_paper(path, start, now, config):
    from four_paper_alerts import initialize_rotation_outbox, queue_rotation_alert

    path = Path(path)
    protected = (config.SWING_CAMPAIGN_DB_PATH, config.DIVIDEND_PORTFOLIO_DB_PATH)
    if path.suffix != '.db' or path.resolve() in {Path(item).resolve() for item in protected}:
        raise ValueError('Use a dedicated paper ledger outside the prior portfolio databases')
    sessions, prices = read_market(start, now, MARKET_SYMBOLS)
    with closing(sqlite3.connect(path, timeout=30)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
        if tables - TABLES:
            raise ValueError('The selected database contains other application tables')
        db.execute('CREATE TABLE IF NOT EXISTS four_sleeve_paper '
                   '(id INTEGER PRIMARY KEY CHECK(id=1), state_json TEXT NOT NULL)')
        initialize_rotation_outbox(db)
        state = _load(db, start, now)
        previous_count = len(state['marks'])
        previous = state['marks'][-1] if previous_count else None
        plan_weights = {plan['execution_date']: plan['target_weights'] for plan in state['plans']}
        earlier_plans = [key for key in plan_weights if previous and key <= previous['date']]
        last_targets = plan_weights[max(earlier_plans)] if earlier_plans else {}
        advance_allocations(state, sessions, prices, now, ALLOCATIONS, CAPITAL_PER_SLEEVE)
        plan_weights.update((plan['execution_date'], plan['target_weights']) for plan in state['plans'])
        for mark in state['marks'][previous_count:]:
            targets = plan_weights.get(mark['date'])
            if targets is not None and targets != last_targets:
                prior_positions = previous['books']['rotation']['positions'] if previous else None
                queue_rotation_alert(db, mark['date'], mark['books']['rotation'], prior_positions,
                                     initial_capital=CAPITAL_PER_SLEEVE, now=now)
                last_targets = targets
            previous = mark
        db.execute('INSERT OR REPLACE INTO four_sleeve_paper(id,state_json) VALUES (1,?)',
                   (json.dumps(state, allow_nan=False, separators=(',', ':')),))
    return _status(state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--status', action='store_true')
    mode.add_argument('--no-delivery', action='store_true')
    mode.add_argument('--delivery-only', action='store_true')
    args = parser.parse_args()
    config = Config()
    now = datetime.now(timezone.utc)
    path = Path(config.FOUR_SLEEVE_PAPER_DB_PATH)
    start = date.fromisoformat(config.FOUR_SLEEVE_PAPER_START_DATE)
    if args.status:
        result = read_paper_status(path, start)
    else:
        if (not config.FOUR_SLEEVE_PAPER_ENABLED or config.SWING_CAMPAIGN_ENABLED
                or config.DIVIDEND_PORTFOLIO_ENABLED or config.AUTO_TRADE_ENABLED or config.BROKER_EXECUTION_ENABLED):
            raise SystemExit('Four-sleeve paper mode requires exclusive paper funding and disabled broker execution')
        result = {} if args.delivery_only else run_paper(path, start, now, config)
        if not args.no_delivery:
            from four_paper_alerts import deliver_rotation_alerts

            result['rotation_delivery'] = deliver_rotation_alerts(path, config=config)
    print(json.dumps(result, allow_nan=False, separators=(',', ':')))


if __name__ == '__main__':
    main()
