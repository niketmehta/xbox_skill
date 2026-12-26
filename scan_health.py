"""Durable, bounded evidence explaining general-paper entry decisions."""

from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3


def record_scan_health(db_path, diagnostics):
    """Persist only in an existing campaign ledger; never create an empty book."""
    path = Path(db_path)
    if not path.is_file():
        raise ValueError('Campaign ledger unavailable for scan audit')
    payload = json.dumps(diagnostics, sort_keys=True, allow_nan=False)
    key = (diagnostics['scanned_at'][:16] + ':' + str(int(diagnostics['allow_entries']))
           + ':' + str(int(diagnostics.get('proposals_only', False))))
    with closing(sqlite3.connect(path, timeout=10)) as conn, conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS campaign_scan_audits (
            id INTEGER PRIMARY KEY, scan_key TEXT NOT NULL UNIQUE,
            scanned_at TEXT NOT NULL, session_date TEXT NOT NULL,
            allow_entries INTEGER NOT NULL, diagnostics_json TEXT NOT NULL)''')
        conn.execute('''INSERT INTO campaign_scan_audits
            (scan_key,scanned_at,session_date,allow_entries,diagnostics_json) VALUES (?,?,?,?,?)
            ON CONFLICT(scan_key) DO UPDATE SET scanned_at=excluded.scanned_at,
                diagnostics_json=excluded.diagnostics_json''',
                     (key, diagnostics['scanned_at'], diagnostics['session_date'],
                      int(diagnostics['allow_entries']), payload))
        conn.execute('''DELETE FROM campaign_scan_audits WHERE id NOT IN
            (SELECT id FROM campaign_scan_audits ORDER BY scanned_at DESC,id DESC LIMIT 10000)''')


def read_scan_health(db_path, start_date=None):
    """Read saved evidence only. No clients, scans, orders or database creation."""
    result = {'available': False, 'latest': None, 'latest_entry_scan': None,
              'recent_rejections': [], 'errors': []}
    path = Path(db_path)
    if not path.is_file():
        result['errors'] = ['Campaign ledger unavailable']
        return result
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='campaign_scan_audits'").fetchone():
                return result
            rows = conn.execute('''SELECT allow_entries,diagnostics_json FROM campaign_scan_audits
                WHERE session_date >= ? ORDER BY scanned_at DESC,id DESC LIMIT 100''',
                                (str(start_date or '0001-01-01'),)).fetchall()
        for allow_entries, raw in rows:
            data = json.loads(raw)
            if result['latest'] is None:
                result['latest'] = data
            if allow_entries and result['latest_entry_scan'] is None:
                result['latest_entry_scan'] = data
        latest = result['latest_entry_scan'] or {}
        reasons = Counter(str(reason) for reason in (latest.get('entry_rejections') or {}).values())
        result['recent_rejections'] = [{'reason': reason, 'symbols': sorted(
            symbol for symbol, rejected in latest['entry_rejections'].items() if str(rejected) == reason),
            'count': count} for reason, count in reasons.most_common()]
        result['available'] = bool(rows)
    except (sqlite3.Error, ValueError, TypeError) as error:
        result['errors'] = ['Scan audit unavailable: ' + type(error).__name__]
    return result
