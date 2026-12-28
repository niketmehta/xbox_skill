"""Recurring council research alerts, independent of simulation entries."""

import json
import logging
import math
import sqlite3
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pytz

from recommendation_engine import format_symbol_recommendation_message


def council_session_bounds(config, calendar, now):
    eastern = now.astimezone(pytz.timezone('US/Eastern'))
    session = calendar.get_session(eastern.date())
    if not session.get('is_trading_day'):
        return None
    def bound(value, fallback):
        parsed = pd.Timestamp(str(value or fallback)).time()
        return pytz.timezone('US/Eastern').localize(datetime.combine(eastern.date(), parsed))
    start = bound(session.get('open'), config.MARKET_OPEN)
    end = bound(session.get('close'), config.MARKET_CLOSE)
    return (start + timedelta(minutes=config.ENTRY_ALERT_SKIP_OPEN_MINUTES),
            end - timedelta(minutes=config.INTRADAY_COUNCIL_SKIP_CLOSE_MINUTES))


class IntradayCouncilAlerts:
    def __init__(self, agent, db_path=None, clock=None):
        self.agent = agent
        self.config = agent.config
        self.db_path = Path(db_path or agent.recommendation_engine.db_path)
        self.clock = clock or (lambda: datetime.now(pytz.UTC))
        self.logger = logging.getLogger(__name__)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS intraday_council_alerts (
                trade_date TEXT, symbol TEXT, horizon TEXT, action TEXT,
                price REAL, sent_at TEXT,
                PRIMARY KEY (trade_date, symbol, horizon))""")
            conn.execute('CREATE TABLE IF NOT EXISTS intraday_council_scan_lock '
                         '(id INTEGER PRIMARY KEY, owner TEXT, expires_at TEXT)')

    def _window(self, now):
        bounds = council_session_bounds(self.config, self.agent.market_calendar, now)
        return bool(bounds and bounds[0] <= now < bounds[1])

    def _symbols(self, day):
        held = list(self.agent.portfolio_manager.positions)
        previous = []
        with sqlite3.connect(self.db_path) as conn:
            previous = [r[0] for r in conn.execute(
                'SELECT symbol FROM intraday_council_alerts WHERE trade_date = ?', (day,))]
            row = conn.execute('SELECT payload_json FROM recommendation_runs ORDER BY generated_at DESC LIMIT 1').fetchone()
        picks = []
        if row:
            payload = json.loads(row[0])
            picks = [p['symbol'] for p in payload.get('recommendations', [])]
        size = max(1, self.config.INTRADAY_COUNCIL_UNIVERSE_SIZE)
        universe = self.agent.build_recommendation_universe(size)
        # Always retain positions and previously alerted stocks for reversals.
        priority = list(dict.fromkeys(held + previous))
        extra = list(dict.fromkeys(picks + list(self.agent.manual_watchlist) + universe))
        return priority + [s for s in extra if s not in priority][:max(0, size - len(priority))]

    def _fresh_price(self, symbol, now):
        frame = self.agent.data_provider.get_intraday_data(symbol, period='5d', interval='1m')
        if frame.empty:
            return None, 'no intraday data'
        frame = frame.sort_index()
        stamp = pd.Timestamp(frame.index[-1])
        stamp = stamp.tz_localize('UTC') if stamp.tzinfo is None else stamp.tz_convert('UTC')
        age = (now - stamp.to_pydatetime()).total_seconds()
        if age < -60 or age > self.config.INTRADAY_COUNCIL_MAX_DATA_AGE_MINUTES * 60:
            return None, 'stale intraday data'
        price = float(frame.iloc[-1]['Close'])
        if not math.isfinite(price) or price <= 0:
            return None, 'invalid intraday price'
        return price, None

    def _eligible(self, result, price):
        action = result.get('council_action')
        if result.get('error') or action not in {'BUY', 'SELL'}:
            return 'council HOLD or unavailable'
        if action == 'BUY' and not result.get('actionable'):
            return 'BUY rejected by eligibility checks'
        values = [float(result.get(k) or 0) for k in ('current_price', 'confidence', 'risk_reward')]
        if not all(math.isfinite(v) for v in values):
            return 'invalid council values'
        current, confidence, reward_risk = values
        if current <= 0 or abs(current / price - 1) > .01:
            return 'council price differs from fresh intraday price'
        if confidence < self.config.INTRADAY_COUNCIL_MIN_CONFIDENCE:
            return 'confidence below floor'
        if reward_risk < self.config.INTRADAY_COUNCIL_MIN_RISK_REWARD:
            return 'reward/risk below floor'
        return None

    def _due(self, result, now, day):
        with sqlite3.connect(self.db_path) as conn:
            old = conn.execute('SELECT action, price, sent_at FROM intraday_council_alerts '
                               'WHERE trade_date=? AND symbol=? AND horizon=?',
                               (day, result['symbol'], result['horizon'])).fetchone()
        if not old or old[0] != result['council_action']:
            return True
        elapsed = (now - datetime.fromisoformat(old[2])).total_seconds() / 60
        movement = abs(float(result['current_price']) / old[1] - 1) * 100
        return elapsed >= self.config.INTRADAY_COUNCIL_COOLDOWN_MINUTES and movement >= self.config.INTRADAY_COUNCIL_PRICE_CHANGE_PCT

    def scan(self):
        # Multiple one-shot tasks or daemon instances must not deliver the same update.
        now = self.clock().astimezone(pytz.UTC)
        owner = str(uuid4())
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('BEGIN IMMEDIATE')
            row = conn.execute('SELECT expires_at FROM intraday_council_scan_lock WHERE id=1').fetchone()
            if row and datetime.fromisoformat(row[0]) > now:
                return {'evaluated': 0, 'sent': 0, 'skipped': {'scan already running': 1}, 'errors': []}
            conn.execute('INSERT OR REPLACE INTO intraday_council_scan_lock VALUES (1, ?, ?)',
                         (owner, (now + timedelta(minutes=30)).isoformat()))
        try:
            return self._scan(owner)
        finally:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute('DELETE FROM intraday_council_scan_lock WHERE id=1 AND owner=?', (owner,))

    def _scan(self, owner):
        now = self.clock()
        summary = {'evaluated': 0, 'sent': 0, 'skipped': Counter(), 'errors': []}
        if not self.config.INTRADAY_COUNCIL_ALERTS_ENABLED or not self._window(now):
            summary['skipped']['outside council window or disabled'] += 1
            return summary
        day = now.astimezone(pytz.timezone('US/Eastern')).date().isoformat()
        candidates = []
        for symbol in self._symbols(day):
            try:
                with sqlite3.connect(self.db_path) as conn:
                    conn.execute('UPDATE intraday_council_scan_lock SET expires_at=? WHERE id=1 AND owner=?',
                                 ((self.clock() + timedelta(minutes=30)).isoformat(), owner))
                price, reason = self._fresh_price(symbol, self.clock())
                if reason:
                    summary['skipped'][reason] += 1
                    self.logger.info('Intraday council %s skipped: %s', symbol, reason)
                    continue
                # Internal alert screening is analysis, not a published user
                # stock-picker request. Do not invoke the funded dispatch hook.
                engine = getattr(self.agent, 'recommendation_engine', None)
                analyze = getattr(engine, 'get_symbol_recommendation', None)
                if callable(analyze):
                    result = analyze(symbol, self.config.TOP_RECOMMENDATIONS_HORIZON)
                else:
                    result = self.agent.get_symbol_council_recommendation(
                        symbol, self.config.TOP_RECOMMENDATIONS_HORIZON)
                summary['evaluated'] += 1
                reason = self._eligible(result, price)
                if reason:
                    summary['skipped'][reason] += 1
                    self.logger.info('Intraday council %s skipped: %s', symbol, reason)
                elif self._due(result, self.clock(), day):
                    candidates.append(result)
                else:
                    summary['skipped']['duplicate or cooldown'] += 1
            except Exception as exc:
                summary['errors'].append({'symbol': symbol, 'error': str(exc)})
        candidates.sort(key=lambda r: (r['council_action'] == 'SELL', r.get('confidence', 0)), reverse=True)
        for result in candidates[:max(1, self.config.INTRADAY_COUNCIL_MAX_ALERTS)]:
            # Analysis may take minutes. Revalidate the window and price before sending.
            now = self.clock()
            if not self._window(now):
                summary['skipped']['window ended during scan'] += 1
                break
            try:
                price, reason = self._fresh_price(result['symbol'], now)
                reason = reason or self._eligible(result, price)
                if reason:
                    summary['skipped'][reason] += 1
                    continue
                body = 'Intraday update\n' + format_symbol_recommendation_message(result)
                if result['council_action'] == 'SELL':
                    body += '\nReview an exit if held; bearish watch if unheld.'
                if not self.agent.notifications.send_openclaw_whatsapp(body):
                    summary['errors'].append({'symbol': result['symbol'], 'error': 'delivery failed'})
                    continue
                with sqlite3.connect(self.db_path) as conn:
                    conn.execute('INSERT OR REPLACE INTO intraday_council_alerts VALUES (?, ?, ?, ?, ?, ?)',
                                 (day, result['symbol'], result['horizon'], result['council_action'],
                                  result['current_price'], self.clock().isoformat()))
                summary['sent'] += 1
            except Exception as exc:
                summary['errors'].append({'symbol': result['symbol'], 'error': str(exc)})
        self.logger.info('Intraday council scan evaluated=%s sent=%s skipped=%s errors=%s',
                         summary['evaluated'], summary['sent'], dict(summary['skipped']), summary['errors'])
        return summary
