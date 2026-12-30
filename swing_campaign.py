"""Persistent, cash-funded swing research. This module cannot submit orders.

Only contemporaneous observations are modeled. A scan does not reconstruct
missed intraday stop/target touches or infer broker fills from recommendations.
"""

import json
import math
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytz

from config import Config
from market_calendar import MarketCalendar
from trade_presentation import trade_presentation


UTC = timezone.utc
EASTERN = pytz.timezone("America/New_York")


def _number(value):
    if isinstance(value, bool):
        raise ValueError("invalid numeric value")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite numeric value")
    return number


def _stamp(value):
    result = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError("timestamp must include timezone")
    return result.astimezone(UTC)


class SwingCampaign:
    """A separate paper ledger with a frozen policy and durable SELL history.

    Prices and P/L include a fixed modeled transaction cost (5 bps per side by
    default), not a claim about executable prices. The caller supplies fresh
    regular-session observations and performs entry strategy qualification.
    """

    DEFAULTS = {
        "start_date": "2026-12-21", "capital": 25000.0,
        "reserve_pct": .20, "max_position": 2500.0, "max_positions": 20,
        "risk_per_trade_pct": .0025, "max_open_risk_pct": .02,
        "sector_cap_pct": .25, "max_drawdown_pct": .05,
        "cost_bps": 5.0, "max_data_age_minutes": 5.0,
    }
    # These provisional selection safeguards do not alter the frozen cash/risk
    # policy or reset an existing campaign. They are not calibrated probabilities.
    ROTATION_DEFAULTS = {
        'enabled': True, 'min_score_gap': 10.0, 'min_hold_sessions': 3,
        'cooldown_sessions': 5, 'max_per_session': 1,
        'max_research_age_minutes': 60.0, 'min_rr_improvement': .25,
        'min_reward_pct_improvement': .005,
    }

    def __init__(self, db_path="swing_campaign.db", config=None, clock=None):
        self.db_path = Path(db_path)
        self.config = config if config is not None else Config()
        self.clock = clock or (lambda: datetime.now(UTC))
        self.enabled = bool(getattr(self.config, "SWING_CAMPAIGN_ENABLED", True))
        self.calendar = MarketCalendar()
        policy = {name: getattr(self.config, "SWING_CAMPAIGN_" + name.upper(), default)
                  for name, default in self.DEFAULTS.items()}
        policy["start_date"] = date.fromisoformat(str(policy["start_date"])).isoformat()
        for name in policy:
            if name != "start_date":
                policy[name] = _number(policy[name])
        if policy["max_positions"] != int(policy["max_positions"]):
            raise ValueError("max_positions must be a positive integer")
        policy["max_positions"] = int(policy["max_positions"])
        for name in ("capital", "max_position", "max_positions", "max_data_age_minutes"):
            if policy[name] <= 0:
                raise ValueError(name + " must be positive")
        for name in ("reserve_pct", "risk_per_trade_pct", "max_open_risk_pct", "sector_cap_pct", "max_drawdown_pct"):
            if not 0 < policy[name] < 1:
                raise ValueError(name + " must be between zero and one")
        if not 0 <= policy["cost_bps"] < 100:
            raise ValueError("cost_bps must be between zero and 100")
        self.policy = policy
        self.rotation_policy = {name: getattr(self.config, 'SWING_ROTATION_' + name.upper(), default)
                                for name, default in self.ROTATION_DEFAULTS.items()}
        for name, value in self.rotation_policy.items():
            if name != 'enabled':
                value = _number(value)
                if value < 0 or (name.endswith('sessions') or name == 'max_per_session') and value != int(value):
                    raise ValueError('invalid rotation policy: ' + name)
                self.rotation_policy[name] = value
        with self._connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS campaign_meta (
                    id INTEGER PRIMARY KEY CHECK(id=1), policy_json TEXT NOT NULL,
                    cash REAL NOT NULL, realized_pnl REAL NOT NULL DEFAULT 0,
                    peak_equity REAL NOT NULL, paused INTEGER NOT NULL DEFAULT 0,
                    pause_reason TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS campaign_trades (
                    id INTEGER PRIMARY KEY, symbol TEXT NOT NULL, sector TEXT NOT NULL,
                    strategy TEXT NOT NULL, quantity INTEGER NOT NULL,
                    entry_price REAL NOT NULL, entry_fee REAL NOT NULL,
                    entry_time TEXT NOT NULL, entry_day TEXT NOT NULL,
                    initial_stop REAL NOT NULL, stop_loss REAL NOT NULL,
                    target_price REAL NOT NULL, peak_price REAL NOT NULL,
                    last_price REAL NOT NULL, observed_at TEXT NOT NULL,
                    exit_price REAL, exit_fee REAL, exit_time TEXT,
                    exit_reason TEXT, realized_pnl REAL,
                    UNIQUE(symbol, entry_day)
                );
                CREATE UNIQUE INDEX IF NOT EXISTS campaign_one_open_symbol
                    ON campaign_trades(symbol) WHERE exit_time IS NULL;
                CREATE TABLE IF NOT EXISTS campaign_sell_signals (
                    id INTEGER PRIMARY KEY, trade_id INTEGER NOT NULL UNIQUE,
                    symbol TEXT NOT NULL, quantity INTEGER NOT NULL,
                    reason TEXT NOT NULL, observed_price REAL NOT NULL,
                    fill_price REAL NOT NULL, triggered_at TEXT NOT NULL,
                    action TEXT NOT NULL DEFAULT 'SELL'
                );
                CREATE TABLE IF NOT EXISTS campaign_signals (
                    id INTEGER PRIMARY KEY, event_key TEXT NOT NULL UNIQUE,
                    payload_json TEXT NOT NULL, created_at TEXT NOT NULL,
                    delivered_at TEXT
                );
                CREATE TABLE IF NOT EXISTS campaign_policy_changes (
                    id INTEGER PRIMARY KEY, changed_at TEXT NOT NULL,
                    old_policy_json TEXT NOT NULL, new_policy_json TEXT NOT NULL,
                    reason TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS campaign_rotations (
                    rotation_id TEXT PRIMARY KEY, session_date TEXT NOT NULL,
                    sold_trade_id INTEGER NOT NULL UNIQUE, bought_trade_id INTEGER NOT NULL UNIQUE,
                    created_at TEXT NOT NULL, payload_json TEXT NOT NULL
                );
            """)
            columns = {row['name'] for row in conn.execute('PRAGMA table_info(campaign_trades)')}
            if 'proposal_id' not in columns:
                conn.execute('ALTER TABLE campaign_trades ADD COLUMN proposal_id TEXT')
            conn.execute('CREATE UNIQUE INDEX IF NOT EXISTS campaign_unique_proposal '
                         'ON campaign_trades(proposal_id) WHERE proposal_id IS NOT NULL')
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute("SELECT policy_json FROM campaign_meta WHERE id=1").fetchone()
            if existing and json.loads(existing[0]) != policy:
                raise ValueError("Campaign policy is frozen; changing configuration cannot reset an existing campaign")
            if not existing:
                conn.execute("INSERT INTO campaign_meta (id,policy_json,cash,peak_equity) VALUES(1,?,?,?)",
                             (json.dumps(policy, sort_keys=True), policy["capital"], policy["capital"]))

    @contextmanager
    def _connection(self):
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _record_signal(self, conn, key, payload, now):
        payload = {**payload, "created_at": now.isoformat()}
        conn.execute("INSERT OR IGNORE INTO campaign_signals(event_key,payload_json,created_at) VALUES(?,?,?)",
                     (key, json.dumps(payload, sort_keys=True), now.isoformat()))

    def list_pending_signals(self):
        with self._connection() as conn:
            signals = [{**json.loads(row["payload_json"]), "id": row["id"]} for row in conn.execute(
                "SELECT * FROM campaign_signals WHERE delivered_at IS NULL ORDER BY id")]
        for signal in signals:
            if signal.get('action') == 'BUY':
                signal.update(trade_presentation(signal.get('entry_price'), signal.get('stop_loss'),
                                                 signal.get('target_price'), horizon='WEEK'))
        return signals

    def mark_signal_delivered(self, signal_id):
        with self._connection() as conn:
            changed = conn.execute("UPDATE campaign_signals SET delivered_at=? WHERE id=? AND delivered_at IS NULL",
                                   (self._now(None).isoformat(), int(signal_id))).rowcount
        return bool(changed)

    def reschedule_start_date(self, start_date, now=None):
        """Explicitly reschedule a pristine portfolio; never rewrite trades or P/L."""
        now = self._now(now)
        requested = date.fromisoformat(str(start_date)).isoformat()
        if requested < self._day(now):
            raise ValueError("Start date cannot be backdated")
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            meta = dict(conn.execute("SELECT * FROM campaign_meta WHERE id=1").fetchone())
            stored = json.loads(meta["policy_json"])
            if stored != self.policy:
                raise ValueError("Campaign policy changed; reopen the ledger before rescheduling")
            if (conn.execute("SELECT 1 FROM campaign_trades LIMIT 1").fetchone()
                    or conn.execute("SELECT 1 FROM campaign_signals LIMIT 1").fetchone()
                    or conn.execute("SELECT 1 FROM campaign_sell_signals LIMIT 1").fetchone()
                    or meta["paused"] or meta["pause_reason"]
                    or abs(meta["cash"] - stored["capital"]) > 1e-8
                    or abs(meta["peak_equity"] - stored["capital"]) > 1e-8
                    or abs(meta["realized_pnl"]) > 1e-8):
                raise ValueError("Only an untouched campaign can be rescheduled")
            updated = {**stored, "start_date": requested}
            if updated != stored:
                conn.execute("INSERT INTO campaign_policy_changes "
                             "(changed_at,old_policy_json,new_policy_json,reason) VALUES(?,?,?,?)",
                             (now.isoformat(), json.dumps(stored, sort_keys=True),
                              json.dumps(updated, sort_keys=True), "Explicit start-date reschedule"))
                conn.execute("UPDATE campaign_meta SET policy_json=? WHERE id=1",
                             (json.dumps(updated, sort_keys=True),))
        self.policy = updated
        return self.status(now=now)

    def _now(self, now):
        return _stamp(now if now is not None else self.clock())

    def _day(self, now):
        return now.astimezone(EASTERN).date().isoformat()

    @property
    def _cost(self):
        return self.policy["cost_bps"] / 10000

    def _fresh(self, observation, now):
        if not isinstance(observation, dict):
            return None, "missing observation"
        try:
            price = _number(observation.get("price"))
            observed = _stamp(observation.get("observed_at"))
        except (ValueError, TypeError, OverflowError):
            return None, "invalid observation"
        age = (now - observed).total_seconds()
        if price <= 0:
            return None, "invalid price"
        if self._day(observed) != self._day(now) or age < 0 or age > self.policy["max_data_age_minutes"] * 60:
            return None, "stale or future observation"
        return (price, observed), None

    def _open(self, conn):
        return [dict(row) for row in conn.execute("SELECT * FROM campaign_trades WHERE exit_time IS NULL ORDER BY id")]

    def _stop_risk(self, position):
        """Dollar downside to stop, plus modeled entry and exit costs.

        Gap losses may exceed this modeled budget. A raised stop cannot create a
        negative risk credit for another position.
        """
        quantity = position["quantity"]
        return max(0.0, quantity * (position["entry_price"] - position["stop_loss"]) +
                   position["entry_fee"] + quantity * position["stop_loss"] * self._cost)

    def _account(self, conn):
        meta = dict(conn.execute("SELECT * FROM campaign_meta WHERE id=1").fetchone())
        positions = self._open(conn)
        equity = meta["cash"] + sum(p["quantity"] * p["last_price"] for p in positions)
        return meta, positions, equity

    def _update_pause(self, conn, now):
        meta, _, equity = self._account(conn)
        peak = max(meta["peak_equity"], equity)
        reason = meta["pause_reason"]
        if self._day(now) >= self.policy["start_date"] and not meta["paused"]:
            floor = self.policy["capital"] * (1 - self.policy["max_drawdown_pct"])
            if equity <= floor:
                reason = "Campaign loss limit reached; review required before a new campaign"
            elif equity <= peak * (1 - self.policy["max_drawdown_pct"]):
                reason = "Peak equity drawdown limit reached; review required before a new campaign"
        conn.execute("UPDATE campaign_meta SET peak_equity=?,paused=?,pause_reason=? WHERE id=1",
                     (peak, int(bool(reason) or meta["paused"]), reason))
        if reason and not meta["paused"]:
            self._record_signal(conn, "PAUSE", {"action": "PAUSE", "symbol": "", "quantity": 0,
                                                "reason": reason, "equity": equity}, now)

    def _status(self, conn, now):
        self._update_pause(conn, now)
        meta, positions, equity = self._account(conn)
        for position in positions:
            # Show the original trade's planned reward/risk even after a stop tightens.
            position.update(trade_presentation(position['entry_price'], position['initial_stop'],
                                               position['target_price'], horizon='WEEK'))
            position["unrealized_pnl"] = position["quantity"] * (position["last_price"] - position["entry_price"]) - position["entry_fee"]
            position["market_value"] = position["quantity"] * position["last_price"]
            position["stop_risk"] = self._stop_risk(position)
            position["mark_stale"] = self._fresh({"price": position["last_price"], "observed_at": position["observed_at"]}, now)[1] is not None
        state = "scheduled" if self._day(now) < self.policy["start_date"] else "active"
        if not self.enabled or meta["paused"]:
            state = "paused"
        total = equity - self.policy["capital"]
        return {
            "status": state, "enabled": self.enabled, "paper_only": True,
            "as_of": now.isoformat(), "start_date": self.policy["start_date"],
            "initial_capital": self.policy["capital"], "cash": meta["cash"],
            "equity": equity, "realized_pnl": meta["realized_pnl"],
            "unrealized_pnl": sum(p["unrealized_pnl"] for p in positions),
            "total_pnl": total, "return_pct": total / self.policy["capital"] * 100,
            "peak_equity": meta["peak_equity"],
            "drawdown_pct": (1 - equity / meta["peak_equity"]) * 100,
            "pause_reason": meta["pause_reason"] or ("Disabled by configuration" if not self.enabled else ""),
            "positions": positions,
            "closed_trades": [dict(row) for row in conn.execute("SELECT * FROM campaign_trades WHERE exit_time IS NOT NULL ORDER BY id")],
            "sell_signals": [dict(row) for row in conn.execute("SELECT * FROM campaign_sell_signals ORDER BY id")],
            "stale_symbols": [p["symbol"] for p in positions if p["mark_stale"]],
            "open_stop_risk": sum(p["stop_risk"] for p in positions),
            "limits": dict(self.policy),
            "rotation_policy": dict(self.rotation_policy),
            "rotation_history": [json.loads(row[0]) for row in conn.execute(
                'SELECT payload_json FROM campaign_rotations ORDER BY created_at DESC LIMIT 20')],
            "cost_assumption": f"{self.policy['cost_bps']:g} bps per side; modeled fills, no brokerage orders",
        }

    def status(self, now=None):
        now = self._now(now)
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            return self._status(conn, now)

    def process_scan(self, candidates, observations, now=None):
        """Atomically mark and exit held stocks, then allocate remaining cash.

        Stops use the observed price when it has gapped below the stop. Targets
        fill at the target; no fills are invented between scans. Original entry
        risk anchors the 2R trailing trigger. Missing marks retain their previous
        value and are explicitly labeled stale in status.
        """
        now = self._now(now)
        day = self._day(now)
        observations = observations or {}
        new_entries, new_exits, rejections, rotations = [], [], [], []
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for position in self._open(conn):
                symbol = position["symbol"]
                observation = observations.get(symbol)
                usable, error = self._fresh(observation, now)
                if error:
                    rejections.append({"symbol": symbol, "reason": error})
                    continue
                price, observed = usable
                if observed < _stamp(position["observed_at"]):
                    rejections.append({"symbol": symbol, "reason": "observation regressed"})
                    continue
                peak_price = max(position["peak_price"], price)
                conn.execute("UPDATE campaign_trades SET last_price=?,observed_at=?,peak_price=? WHERE id=?",
                             (price, observed.isoformat(), peak_price, position["id"]))
                reason = ""
                fill = price
                if price <= position["stop_loss"]:
                    reason = "Stop loss" if position["stop_loss"] <= position["entry_price"] else "Trailing stop"
                    fill = min(price, position["stop_loss"])
                elif price >= position["target_price"]:
                    reason, fill = "Target reached", position["target_price"]
                elif observation.get("thesis_exit") is True:
                    reason = str(observation.get("reason") or "Strategy thesis invalidated")
                if reason:
                    new_exits.append(self._exit(conn, position, price, fill, reason, now))
                else:
                    try:
                        atr = _number(observation.get("atr"))
                    except (ValueError, TypeError, OverflowError):
                        atr = 0
                    original_risk = position["entry_price"] - position["initial_stop"]
                    if atr > 0 and peak_price >= position["entry_price"] + 2 * original_risk:
                        raised = max(position["stop_loss"], peak_price - 2 * atr)
                        # Never set a new stop above the current tradable observation.
                        if raised < price:
                            conn.execute("UPDATE campaign_trades SET stop_loss=? WHERE id=?", (raised, position["id"]))
            self._update_pause(conn, now)
            for raw in candidates or []:
                candidate = raw if isinstance(raw, dict) else {}
                symbol = str(candidate.get("symbol") or "").strip().upper()
                try:
                    rejection = self._enter(conn, candidate, symbol, observations.get(symbol), now)
                except (ValueError, TypeError, OverflowError) as exc:
                    rejection = str(exc) or "invalid candidate"
                if isinstance(rejection, dict):
                    new_entries.append(rejection)
                else:
                    rotation, rotation_reason = self._try_rotation(conn, candidate, observations, now, rejection)
                    if rotation:
                        rotations.append(rotation)
                        new_entries.append(rotation['buy'])
                        new_exits.append(rotation['sell'])
                    else:
                        rejections.append({"symbol": symbol, "reason": rejection,
                                           **({'rotation_reason': rotation_reason} if rotation_reason else {})})
            result = self._status(conn, now)
            result.update(new_entries=new_entries, new_exits=new_exits, rejections=rejections, rotations=rotations)
            return result

    def _exit(self, conn, position, price, fill, reason, now):
        exit_fee = position['quantity'] * fill * self._cost
        pnl = position['quantity'] * (fill - position['entry_price']) - position['entry_fee'] - exit_fee
        cursor = conn.execute('''INSERT INTO campaign_sell_signals
            (trade_id,symbol,quantity,reason,observed_price,fill_price,triggered_at)
            VALUES(?,?,?,?,?,?,?)''', (position['id'], position['symbol'], position['quantity'], reason,
                                     price, fill, now.isoformat()))
        conn.execute('''UPDATE campaign_trades SET exit_price=?,exit_fee=?,exit_time=?,exit_reason=?,realized_pnl=?
            WHERE id=?''', (fill, exit_fee, now.isoformat(), reason, pnl, position['id']))
        conn.execute('UPDATE campaign_meta SET cash=cash+?,realized_pnl=realized_pnl+? WHERE id=1',
                     (position['quantity'] * fill - exit_fee, pnl))
        result = {'id': cursor.lastrowid, 'trade_id': position['id'], 'symbol': position['symbol'],
                  'action': 'SELL', 'quantity': position['quantity'], 'reason': reason,
                  'observed_price': price, 'fill_price': fill, 'triggered_at': now.isoformat(),
                  'exit_fee': exit_fee, 'realized_pnl': pnl}
        self._record_signal(conn, f"SELL:{position['id']}", result, now)
        return result

    def _sessions_since(self, earlier, now):
        day, end = date.fromisoformat(str(earlier)[:10]), date.fromisoformat(self._day(now))
        if day > end:
            return -1
        # Avoid unbounded work for an old or malformed historical date.
        if (end - day).days > 365:
            return 250
        count = 0
        while day < end:
            day += timedelta(days=1)
            count += bool(self.calendar._fallback_is_trading_day(day))
        return count

    def _rotation_research(self, evidence, now):
        if not isinstance(evidence, dict) or not evidence.get('research_run_id'):
            raise ValueError('Fresh current research is missing')
        if evidence.get('research_horizon') != 'WEEK':
            raise ValueError('Rotation requires current WEEK research for both stocks')
        stamp = _stamp(evidence.get('research_generated_at'))
        age = (now - stamp).total_seconds()
        if self._day(stamp) != self._day(now) or not 0 <= age <= self.rotation_policy['max_research_age_minutes'] * 60:
            raise ValueError('Rotation research is stale or from another session')
        score = _number(evidence.get('confidence'))
        action = str(evidence.get('action') or '').upper()
        if not 0 <= score <= 100 or action not in {'BUY', 'HOLD', 'SELL'}:
            raise ValueError('Rotation direction or signal strength is invalid')
        return {'BUY': score, 'HOLD': 0.0, 'SELL': -score}[action], stamp

    def _try_rotation(self, conn, candidate, observations, now, rejection):
        """A discretionary pair has one savepoint; protective exits precede it."""
        if not self.rotation_policy['enabled'] or rejection not in {
                'maximum positions reached', 'insufficient cash, sector capacity or stop-risk budget for one share'}:
            return None, None
        meta, positions, _ = self._account(conn)
        if meta['paused'] or not self.enabled:
            return None, 'Rotation cannot bypass a campaign pause'
        count = conn.execute('SELECT COUNT(*) FROM campaign_rotations WHERE session_date=?',
                             (self._day(now),)).fetchone()[0]
        if count >= self.rotation_policy['max_per_session']:
            return None, 'Daily rotation limit reached'
        symbol = str(candidate.get('symbol') or '').strip().upper()
        if any(p['symbol'] == symbol for p in positions):
            return None, 'Replacement is already held'
        last_sale = conn.execute('SELECT MAX(exit_time) FROM campaign_trades WHERE symbol=?', (symbol,)).fetchone()[0]
        if last_sale and self._sessions_since(self._day(_stamp(last_sale)), now) < self.rotation_policy['cooldown_sessions']:
            return None, 'Replacement remains in its post-sale cooldown'
        try:
            new_strength, new_stamp = self._rotation_research({**candidate, 'action': 'BUY'}, now)
            new_price, new_observed = self._fresh(observations.get(symbol), now)[0] or (None, None)
            if not new_price or new_observed < new_stamp:
                raise ValueError('Fresh replacement quote is missing or predates research')
            stop, target = _number(candidate.get('stop_loss')), _number(candidate.get('target_price'))
            if not 0 < stop < new_price < target:
                raise ValueError('Invalid replacement risk plan')
            new_reward = target * (1 - self._cost) - new_price * (1 + self._cost)
            new_rr = new_reward / (new_price - stop + self._cost * (new_price + stop))
            new_reward_pct = new_reward / new_price
        except (TypeError, ValueError, OverflowError) as error:
            return None, str(error)
        options = []
        for held in positions:
            try:
                if self._sessions_since(held['entry_day'], now) < self.rotation_policy['min_hold_sessions']:
                    continue
                observation = observations.get(held['symbol']) or {}
                usable, error = self._fresh(observation, now)
                if error:
                    continue
                price, observed = usable
                if observed < _stamp(held['observed_at']):
                    continue
                evidence = observation.get('rotation_research')
                held_strength, held_stamp = self._rotation_research(evidence, now)
                if observed < held_stamp or new_strength - held_strength < self.rotation_policy['min_score_gap']:
                    continue
                if not 0 < held['stop_loss'] < price < held['target_price']:
                    continue
                held_reward = (held['target_price'] - price) * (1 - self._cost)
                held_risk = (price - held['stop_loss']) * (1 - self._cost)
                held_rr, held_reward_pct = held_reward / held_risk, held_reward / price
                if (new_rr < held_rr + self.rotation_policy['min_rr_improvement'] or
                        new_reward_pct < held_reward_pct + self.rotation_policy['min_reward_pct_improvement']):
                    continue
                comparison = {'held_strength': held_strength, 'new_strength': new_strength,
                              'score_gap': new_strength - held_strength,
                              'held_remaining_rr': held_rr, 'new_remaining_rr': new_rr,
                              'held_reward_pct': held_reward_pct, 'new_reward_pct': new_reward_pct,
                              'held_research_run_id': evidence['research_run_id'],
                              'new_research_run_id': candidate['research_run_id'],
                              'held_research_generated_at': held_stamp.isoformat(),
                              'new_research_generated_at': new_stamp.isoformat(),
                              'held_price_observed_at': observed.isoformat(),
                              'new_price_observed_at': new_observed.isoformat()}
                options.append((held_strength, held_rr, held, price, comparison))
            except (TypeError, ValueError, OverflowError):
                continue
        for _, _, held, price, comparison in sorted(options, key=lambda option: (option[0], option[1])):
            conn.execute('SAVEPOINT opportunity_rotation')
            try:
                reason = (f"Opportunity rotation: {held['symbol']} -> {symbol}; current signed strength "
                          f"{comparison['held_strength']:+g} -> {new_strength:+g}, improved remaining reward/risk")
                sell = self._exit(conn, held, price, price, reason, now)
                self._update_pause(conn, now)
                preview = self._enter(conn, candidate, symbol, observations.get(symbol), now, preview=True)
                if not isinstance(preview, dict):
                    raise ValueError(str(preview))
                buy = self._enter(conn, candidate, symbol, observations.get(symbol), now)
                if not isinstance(buy, dict):
                    raise ValueError(str(buy))
                self._update_pause(conn, now)
                if conn.execute('SELECT paused FROM campaign_meta WHERE id=1').fetchone()[0]:
                    raise ValueError('Both rotation fees would breach the campaign drawdown limit')
                rotation_id = str(uuid4())
                comparison['modeled_incremental_fees'] = sell['exit_fee'] + buy['entry_fee']
                common = {'rotation_id': rotation_id, 'rotate_from': held['symbol'], 'rotate_to': symbol,
                          'sold_trade_id': held['id'], 'bought_trade_id': buy['trade_id'],
                          'comparison': comparison}
                for side in (sell, buy):
                    side.update(common)
                    conn.execute('UPDATE campaign_signals SET payload_json=? WHERE event_key=?',
                                 (json.dumps({**side, 'created_at': now.isoformat()}, sort_keys=True),
                                  f"{side['action']}:{side['trade_id']}"))
                rotation = {**common, 'from_symbol': held['symbol'], 'to_symbol': symbol,
                            'reason': reason, 'created_at': now.isoformat(), 'sell': sell, 'buy': buy}
                conn.execute('INSERT INTO campaign_rotations VALUES(?,?,?,?,?,?)',
                             (rotation_id, self._day(now), held['id'], buy['trade_id'], now.isoformat(),
                              json.dumps(rotation, sort_keys=True)))
                conn.execute('RELEASE opportunity_rotation')
                return rotation, None
            except Exception as error:
                conn.execute('ROLLBACK TO opportunity_rotation')
                conn.execute('RELEASE opportunity_rotation')
                # Failed discretionary swaps leave the old holding, cash, fees,
                # and outbox intact; genuine protective exits remain committed.
                last_error = type(error).__name__ + ': ' + str(error)
        return None, (last_error if options else 'No holding met the fresh score, holding-period and payoff improvement checks')

    def proposal_fill(self, proposal_id):
        with self._connection() as conn:
            row = conn.execute('SELECT * FROM campaign_trades WHERE proposal_id=?', (str(proposal_id),)).fetchone()
            return dict(row) if row else None

    def preview_entry(self, candidate, observation, now=None):
        now = self._now(now)
        with self._connection() as conn:
            return self._enter(conn, candidate, str(candidate.get('symbol') or '').upper(), observation, now, preview=True)

    def execute_proposed_entry(self, proposal_id, candidate, observation, quantity, now=None):
        now = self._now(now)
        with self._connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            existing = conn.execute('SELECT * FROM campaign_trades WHERE proposal_id=?', (str(proposal_id),)).fetchone()
            if existing:
                return dict(existing)
            self._update_pause(conn, now)
            candidate = {**candidate, 'proposal_id': str(proposal_id), 'max_quantity': quantity}
            result = self._enter(conn, candidate, str(candidate.get('symbol') or '').upper(), observation, now)
            if not isinstance(result, dict):
                raise ValueError(result)
            return result

    def _enter(self, conn, candidate, symbol, observation, now, preview=False):
        meta, positions, _ = self._account(conn)
        if not self.enabled:
            return "campaign disabled"
        if self._day(now) < self.policy["start_date"]:
            return "campaign has not started"
        if not self.calendar._fallback_is_trading_day(date.fromisoformat(self._day(now))):
            return "US equities market is closed"
        if meta["paused"]:
            return "campaign paused: " + meta["pause_reason"]
        if not symbol or not symbol.replace(".", "").replace("-", "").isalnum():
            return "invalid symbol"
        if len(positions) >= self.policy["max_positions"]:
            return "maximum positions reached"
        if any(p["symbol"] == symbol for p in positions):
            return "symbol already held"
        if conn.execute("SELECT 1 FROM campaign_trades WHERE symbol=? AND entry_day=?", (symbol, self._day(now))).fetchone():
            return "same-day reentry is disabled"
        generated = _stamp(candidate.get("generated_at"))
        if self._day(generated) != self._day(now) or generated > now:
            return "recommendation is from another session or the future"
        usable, error = self._fresh(observation, now)
        if error:
            return error
        price, observed = usable
        if observed < generated:
            return "observation precedes recommendation"
        crossing = candidate.get('breakout_confirmed_at')
        if crossing is not None:
            crossing = _stamp(crossing)
            if (crossing > observed or (now - crossing).total_seconds() > 180
                    or (now - observed).total_seconds() > 90):
                return "breakout confirmation or entry price became stale before the paper fill"
        planned = _number(candidate.get("entry_price"))
        stop = _number(candidate.get("stop_loss"))
        target = _number(candidate.get("target_price"))
        if not 0 < stop < price < target or planned <= 0:
            return "invalid entry, stop or target"
        # Avoid modeling an entry outside the candidate's proposed executable zone.
        if abs(price / planned - 1) > .01:
            return "price moved more than 1% from proposed entry"
        sector = str(candidate.get("sector") or "Unknown").strip() or "Unknown"
        if sector.casefold() in {"unknown", "n/a", "none", "unmapped"}:
            sector = "Unknown"
        strategy = str(candidate.get("strategy") or "Council swing")
        capital = self.policy["capital"]
        available = max(0, meta["cash"] - capital * self.policy["reserve_pct"])
        sector_value = sum(p["quantity"] * p["last_price"] for p in positions if p["sector"].casefold() == sector.casefold())
        sector_remaining = max(0, capital * self.policy["sector_cap_pct"] - sector_value)
        stop_unit_risk = price - stop + self._cost * (price + stop)
        existing_risk = sum(self._stop_risk(p) for p in positions)
        risk_available = max(0, capital * self.policy["max_open_risk_pct"] - existing_risk)
        quantity = math.floor(min(
            self.policy["max_position"] / price,
            available / (price * (1 + self._cost)),
            sector_remaining / price,
            capital * self.policy["risk_per_trade_pct"] / stop_unit_risk,
            risk_available / stop_unit_risk,
        ) + 1e-10)
        if candidate.get('max_quantity') is not None:
            maximum = _number(candidate['max_quantity'])
            if maximum != int(maximum) or maximum <= 0:
                return 'proposal quantity must be a positive whole number'
            quantity = min(quantity, int(maximum))
        if quantity < 1:
            return "insufficient cash, sector capacity or stop-risk budget for one share"
        fee = quantity * price * self._cost
        if preview:
            return {'symbol': symbol, 'quantity': quantity, 'entry_price': price,
                    'stop_loss': stop, 'target_price': target, 'entry_fee': fee,
                    'sector': sector, 'strategy': strategy, 'stop_risk': quantity * stop_unit_risk}
        cursor = conn.execute("""INSERT INTO campaign_trades
            (symbol,sector,strategy,quantity,entry_price,entry_fee,entry_time,entry_day,
             initial_stop,stop_loss,target_price,peak_price,last_price,observed_at,proposal_id)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                              (symbol, sector, strategy, quantity, price, fee, now.isoformat(), self._day(now),
                               stop, stop, target, price, price, observed.isoformat(), candidate.get('proposal_id')))
        conn.execute("UPDATE campaign_meta SET cash=cash-? WHERE id=1", (quantity * price + fee,))
        result = {"id": cursor.lastrowid, "trade_id": cursor.lastrowid, "symbol": symbol, "action": "BUY", "quantity": quantity,
                "entry_price": price, "stop_loss": stop, "target_price": target, "sector": sector,
                "strategy": strategy, "entry_fee": fee, "entry_time": now.isoformat(),
                "stop_risk": quantity * stop_unit_risk}
        result.update(trade_presentation(price, stop, target, horizon='WEEK'))
        if crossing is not None:
            result.update(breakout_confirmed_at=crossing.isoformat(), entry_observed_at=observed.isoformat())
        # Save the decision inputs with the fill, so later outcome reviews never
        # reconstruct a historical entry from a newer score or research run.
        if candidate.get('research_run_id'):
            try:
                score = _number(candidate.get('confidence'))
                minimum = _number(candidate.get('confidence_floor'))
                generated = _stamp(candidate.get('research_generated_at'))
                if 0 <= score <= 100 and 0 <= minimum <= 100 and generated <= now:
                    result.update(research_run_id=str(candidate['research_run_id']),
                                  research_generated_at=generated.isoformat(),
                                  confidence=score, confidence_floor=minimum,
                                  calibrated_probability=False)
                    if candidate.get('research_source') == 'momentum_watch':
                        result['research_source'] = 'momentum_watch'
                    components = candidate.get('score_components')
                    if isinstance(components, dict):
                        base = _number(components.get('base_strength'))
                        bonus = _number(components.get('setup_reinforcement_points'))
                        adjusted = _number(components.get('adjusted_strength'))
                        if (0 <= base <= 100 and 0 <= bonus <= 4
                                and math.isclose(min(100, base + bonus), adjusted)
                                and math.isclose(score, adjusted)):
                            result['score_components'] = {'base_strength': base,
                                'setup_reinforcement_points': bonus, 'adjusted_strength': adjusted}
            except (TypeError, ValueError, OverflowError):
                pass  # A missing audit field cannot undo a committed paper fill.
        self._record_signal(conn, f"BUY:{cursor.lastrowid}", result, now)
        return result
