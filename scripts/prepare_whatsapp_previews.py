"""Prepare two review messages without placing orders or sending anything."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config
from dividend_notifications import format_dividend_plan_message
from dividend_portfolio import DividendPortfolio
from swing_runner import format_campaign_signal


def build_previews(now=None):
    now = now or datetime.now(timezone.utc)
    stock = '\n'.join([
        'TEST 1/2 - UPDATED STOCK PICKER',
        'Format preview only. DEMO is a placeholder; all prices below are hypothetical.',
        '',
        format_campaign_signal({
            'action': 'BUY', 'symbol': 'DEMO', 'quantity': 12,
            'entry_price': 100, 'stop_loss': 95, 'target_price': 112.5,
            'reason': 'Example of a qualifying trend entry',
            'id': 'PREVIEW', 'created_at': now.isoformat(),
        }),
        '',
        'Example allocation $1,200 from the $25,000 swing paper portfolio.',
        'R/R scale: 1 lowest, 10 highest; payoff magnitude, not win probability.',
        'Hold overnight until target, stop or trend failure. New buys pause at 5% drawdown.',
        'Review the stock-picker update for Monday, December 21, 2026.',
        'Preview only: no paper entry or brokerage order was recorded. Deployment awaits your approval.',
    ])
    config = Config()
    status = DividendPortfolio(config.DIVIDEND_PORTFOLIO_DB_PATH, config=config).status(now=now)
    dividend = format_dividend_plan_message(status, start_date='2026-12-21', test=True)
    return [{'key': 'stock_picker', 'body': stock}, {'key': 'dividend_planner', 'body': dividend}]


def main():
    now = datetime.now(timezone.utc)
    messages = build_previews(now)
    path = ROOT / 'logs' / ('whatsapp_previews_' + now.strftime('%Y%m%dT%H%M%SZ') + '.json')
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(messages, indent=2), encoding='utf-8')
    for item in messages:
        print(item['body'])
        print()
    print('PREVIEW_PAYLOAD=' + str(path))


if __name__ == '__main__':
    main()
