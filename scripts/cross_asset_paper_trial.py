"""Run an isolated, close-reconciled ETF paper comparison on the SIP tape."""

import argparse
from contextlib import closing
from datetime import date, datetime, timezone
import json
from pathlib import Path
import sqlite3

from config import Config
from cross_asset_paper_core import (CAPITAL, LOOKBACK, PUBLICATION_DELAY, SIDE_COST, SYMBOLS,
                                    advance_allocations, rank_targets, read_market)


BENCHMARKS = {'vti': {'VTI': 1.0}, 'vti_sgov_70_30': {'VTI': .7, 'SGOV': .3}}
VERSION = 'cross_asset_126_v1'


def new_state(start, now):
    return {'version': VERSION, 'start_date': start.isoformat(), 'created_at': now.isoformat(),
            'paper_only': True, 'initial_capital': CAPITAL, 'cost_bps_per_side': SIDE_COST*10000,
            'plans': [], 'marks': []}


def advance_state(state, sessions, prices, now):
    return advance_allocations(state, sessions, prices, now, {'rotation': None, **BENCHMARKS}, CAPITAL)


def _status(state):
    latest = state['marks'][-1] if state['marks'] else None
    pending = [item for item in state['plans'] if not latest or item['execution_date'] > latest['date']]
    return {'paper_only': True, 'version': VERSION, 'initial_capital_per_book': CAPITAL,
            'cost_bps_per_side': state['cost_bps_per_side'], 'start_date': state['start_date'],
            'status': 'tracking' if latest else 'awaiting_first_close' if pending else 'scheduled',
            'completed_paper_sessions': len(state['marks']), 'last_completed': latest,
            'pending_rebalances': pending}


def _open_trial(path, writable):
    config = Config()
    active = (config.SWING_CAMPAIGN_DB_PATH, config.DIVIDEND_PORTFOLIO_DB_PATH)
    if path.suffix != '.db' or path.resolve() in {Path(item).resolve() for item in active}:
        raise ValueError('Use a dedicated trial .db file outside the two active portfolios')
    if writable:
        return closing(sqlite3.connect(path, timeout=30))
    return closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=5))


def run_trial(path, start, now, read_only=False):
    with _open_trial(path, not read_only) as db, db:
        if not read_only:
            db.execute('BEGIN IMMEDIATE')
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if tables - {'cross_asset_paper_trial'}:
                raise ValueError('The selected database contains other application tables')
            db.execute('CREATE TABLE IF NOT EXISTS cross_asset_paper_trial '
                       '(id INTEGER PRIMARY KEY CHECK(id=1), state_json TEXT NOT NULL)')
        row = db.execute('SELECT state_json FROM cross_asset_paper_trial WHERE id=1').fetchone()
        state = json.loads(row[0]) if row else new_state(start, now)
        if state['start_date'] != str(start) or state['version'] != VERSION or not state['paper_only']:
            raise ValueError('The existing trial has a different frozen policy or start date')
        if not read_only:
            sessions, prices = read_market(start, now)
            advance_state(state, sessions, prices, now)
            db.execute('INSERT OR REPLACE INTO cross_asset_paper_trial(id,state_json) VALUES (1,?)',
                       (json.dumps(state, allow_nan=False, separators=(',', ':')),))
        return _status(state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ledger', type=Path, required=True)
    parser.add_argument('--start', type=date.fromisoformat, required=True)
    parser.add_argument('--status', action='store_true')
    args = parser.parse_args()
    print(json.dumps(run_trial(args.ledger, args.start, datetime.now(timezone.utc), args.status), allow_nan=False))
