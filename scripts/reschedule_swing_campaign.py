"""Move an untouched paper campaign's start date without resetting any results."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config
from swing_campaign import SwingCampaign


def reschedule_campaign(db_path, start_date, now=None):
    path = Path(db_path)
    if path.exists():
        with closing(sqlite3.connect(path)) as conn:
            row = conn.execute('SELECT policy_json FROM campaign_meta WHERE id=1').fetchone()
        if not row:
            raise ValueError('Existing file has no campaign policy')
        policy = json.loads(row[0])
    else:
        policy = {name: getattr(Config, 'SWING_CAMPAIGN_' + name.upper(), value)
                  for name, value in SwingCampaign.DEFAULTS.items()}
    config = SimpleNamespace(**{'SWING_CAMPAIGN_' + name.upper(): value for name, value in policy.items()},
                             SWING_CAMPAIGN_ENABLED=Config.SWING_CAMPAIGN_ENABLED)
    campaign = SwingCampaign(path, config=config)
    return campaign.reschedule_start_date(start_date, now=now)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start-date', required=True, help='New start date, YYYY-MM-DD; cannot be backdated.')
    parser.add_argument('--db-path', default=Config.SWING_CAMPAIGN_DB_PATH)
    args = parser.parse_args()
    result = reschedule_campaign(args.db_path, args.start_date)
    print(json.dumps({key: result[key] for key in
                      ('start_date', 'status', 'cash', 'equity', 'total_pnl', 'positions')}, indent=2))


if __name__ == '__main__':
    main()
