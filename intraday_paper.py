"""Collect live observations in a local database used only by paper research."""

from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict, replace
from datetime import datetime, time, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from statistics import median

import pytz

from config import Config
from council_memory import CouncilLearningMemory
from data_provider import MarketDataProvider
from intraday_strategy import ARMS, BENCHMARKS, Rules, evaluate_symbol, market_move, rank_candidates, valid_number
from market_calendar import MarketCalendar
from simulation_replay import timestamp


PAPER_DB = Path("intraday_paper.db")
EASTERN = pytz.timezone("America/New_York")


def epoch(value):
    return int(timestamp(value).timestamp())


def utc_time(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc)


def session_times(day, session):
    return tuple(int(EASTERN.localize(datetime.combine(
        day, time.fromisoformat(session[key]),
    )).timestamp()) for key in ("open", "close"))


def clean_bars(rows, start, end, seconds):
    result = {}
    for row in rows:
        stamp = epoch(row["t"])
        if not start <= stamp or stamp + seconds > end:
            continue
        if not all(valid_number(row.get(key)) and row[key] > 0 for key in ("o", "h", "l", "c", "v")):
            continue
        if not row["l"] <= min(row["o"], row["c"]) <= max(row["o"], row["c"]) <= row["h"]:
            continue
        bar = {key: row[key] for key in ("o", "h", "l", "c", "v")}
        bar["vw"] = row["vw"] if valid_number(row.get("vw")) and row["vw"] > 0 else row["c"]
        result[stamp] = {**bar, "t": stamp}
    return [result[stamp] for stamp in sorted(result)]


def select_universe(daily, day, size, dollar_floor, sectors):
    eligible = []
    benchmarks = {}
    latest_session = max(
        (local_day for bars in daily.values() for bar in bars
         if (local_day := timestamp(bar["t"]).astimezone(EASTERN).date()) < day),
        default=None,
    )
    for symbol, rows in daily.items():
        completed = sorted(
            (bar for bar in rows if timestamp(bar["t"]).astimezone(EASTERN).date() < day
             and valid_number(bar.get("c")) and bar["c"] > 0
             and valid_number(bar.get("v")) and bar["v"] > 0),
            key=lambda bar: bar["t"],
        )[-10:]
        if not completed or timestamp(completed[-1]["t"]).astimezone(EASTERN).date() != latest_session:
            continue
        previous_close = completed[-1]["c"]
        dollar_volume = median(bar["c"] * bar["v"] for bar in completed)
        reference = {"previous_close": previous_close, "dollar_volume": dollar_volume,
                     "sector": sectors.get(symbol)}
        if symbol in BENCHMARKS:
            benchmarks[symbol] = reference
        elif previous_close >= 5 and len(completed) >= 5 and dollar_volume >= dollar_floor:
            eligible.append((symbol, reference))
    eligible.sort(key=lambda item: (-item[1]["dollar_volume"], item[0]))
    return {**dict(eligible[:size]), **benchmarks}, dict(eligible)


def volume_history(history, opens, closes):
    histories = {}
    for symbol, raw in history.items():
        sessions = defaultdict(dict)
        for bar in raw:
            local = timestamp(bar["t"]).astimezone(EASTERN)
            if opens <= local.time() < closes and valid_number(bar.get("v")) and bar["v"] > 0:
                minutes = (local.hour - opens.hour) * 60 + local.minute - opens.minute
                sessions[local.date()][minutes] = bar["v"]
        histories[symbol] = list(sessions.values())
    return histories


def open_paper_db(path=PAPER_DB, readonly=False):
    path = Path(path)
    if readonly:
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        conn.execute("BEGIN")
    else:
        conn = sqlite3.connect(path, timeout=20)
        conn.execute("PRAGMA journal_mode=WAL")
        with conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS paper_sessions (
                    day TEXT PRIMARY KEY, opens INTEGER, closes INTEGER, feed TEXT,
                    settings TEXT, universe TEXT, volume_history TEXT, cursor INTEGER
                );
                CREATE TABLE IF NOT EXISTS paper_scans (
                    day TEXT, slot INTEGER, observation_at INTEGER, available_at INTEGER,
                    diagnostics TEXT, PRIMARY KEY (day, slot)
                );
                CREATE TABLE IF NOT EXISTS paper_minutes (
                    day TEXT, symbol TEXT, minute INTEGER, bar TEXT, PRIMARY KEY (day, symbol, minute)
                );
                CREATE TABLE IF NOT EXISTS paper_liquid_universe (
                    day TEXT PRIMARY KEY, candidates TEXT, close_movers TEXT
                );
            """)
    conn.row_factory = sqlite3.Row
    return conn


def stored_bars(conn, day):
    results = defaultdict(list)
    for row in conn.execute("SELECT symbol, bar FROM paper_minutes WHERE day=? ORDER BY symbol, minute", (day,)):
        results[row["symbol"]].append(json.loads(row["bar"]))
    return results


def paper_status(path=PAPER_DB):
    if not Path(path).is_file():
        return {"status": "no_scans"}
    with closing(open_paper_db(path, readonly=True)) as conn:
        session = conn.execute("SELECT day, feed, closes FROM paper_sessions ORDER BY day DESC LIMIT 1").fetchone()
        if session is None:
            return {"status": "no_scans"}
        day = session["day"]
        scans = conn.execute("SELECT available_at, diagnostics FROM paper_scans WHERE day=? "
                             "ORDER BY available_at DESC, slot DESC", (day,)).fetchall()
    if not scans:
        return {"status": "universe_ready", "day": day, "feed": session["feed"]}
    latest = json.loads(scans[0]["diagnostics"])
    signals = []
    seen = set()
    for scan in scans:
        for row in json.loads(scan["diagnostics"]):
            symbol = row["symbol"]
            for arm in ARMS:
                decision = row["arms"][arm]
                if (arm, symbol) not in seen and decision["state"] == "selected":
                    signals.append({"symbol": symbol, "strategy": arm, "price": decision["signal_price"],
                                    "stop": decision["stop"], "target": decision["target"],
                                    "published_at": utc_time(scan["available_at"]).isoformat()})
                    seen.add((arm, symbol))
        if len(signals) >= 20:
            break
    latest_at = scans[0]["available_at"]
    movers = sorted((row for row in latest if row["features"].get("gain_pct", 0) > 0
                     and row["features"]["bar_at"] >= min(latest_at, session["closes"]) - 240),
                    key=lambda row: -row["features"]["gain_pct"])
    return {
        "status": "ok", "day": day, "feed": session["feed"], "scan_count": len(scans),
        "published_at": utc_time(scans[0]["available_at"]).isoformat(), "universe_size": len(latest),
        "signals": signals[:20],
        "top_gainers": [
            {"symbol": row["symbol"], **row["features"], "decisions": row["arms"]} for row in movers[:10]
        ],
    }


class IntradayPaperScanner:
    def __init__(self, provider=None, calendar=None, config=None, db_path=PAPER_DB, clock=None):
        self.config = config or Config()
        self.feed = getattr(self.config, "INTRADAY_PAPER_DATA_FEED", "") or self.config.ALPACA_DATA_FEED
        self.provider = provider or MarketDataProvider(research_feed=self.feed)
        self.calendar = calendar or MarketCalendar()
        self.db_path = db_path
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self._calendar_cache = {}

    def _sectors(self):
        result = dict(CouncilLearningMemory.SECTOR_FALLBACKS)
        path = Path("trading_data.db")
        if path.is_file():
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
                if conn.execute("SELECT 1 FROM sqlite_master WHERE name='council_symbol_sectors'").fetchone():
                    result.update((symbol, sector) for symbol, sector in conn.execute(
                        "SELECT symbol, sector FROM council_symbol_sectors"
                    ) if sector and sector.lower() not in {"unknown", "none", "nan"})
        return result

    def _get_session(self, conn, day, opens, closes):
        key = day.isoformat()
        saved = conn.execute("SELECT * FROM paper_sessions WHERE day=?", (key,)).fetchone()
        if saved:
            if saved["feed"] != self.feed:
                raise RuntimeError("Paper session feed changed during the session")
            return saved

        config = self.config
        slot_minutes = max(1, config.INTRADAY_PAPER_SCAN_MINUTES)
        settings = {
            "rules": asdict(replace(Rules(), signal_lookback_seconds=slot_minutes * 60)),
            "capital": config.INTRADAY_PAPER_CAPITAL, "risk_per_trade": config.INTRADAY_PAPER_RISK_PER_TRADE,
            "max_notional": config.INTRADAY_PAPER_MAX_NOTIONAL,
            "alert_delay_seconds": config.INTRADAY_PAPER_ALERT_DELAY_SECONDS,
            "scan_minutes": slot_minutes, "universe_size": config.INTRADAY_PAPER_UNIVERSE_SIZE,
            "min_prior_dollar_volume": config.INTRADAY_PAPER_MIN_DOLLAR_VOLUME,
        }
        positive = (settings["capital"], settings["risk_per_trade"], settings["max_notional"],
                    settings["universe_size"])
        floor = settings["min_prior_dollar_volume"]
        if (not all(valid_number(value) and value > 0 for value in positive)
                or settings["alert_delay_seconds"] < 0 or not valid_number(floor) or floor < 0):
            raise ValueError("Invalid intraday paper research settings")
        local_midnight = EASTERN.localize(datetime.combine(day, time.min))
        first_day = EASTERN.localize(datetime.combine(day - timedelta(days=17), time.min))
        symbols = set(self.provider.list_research_equities()) | BENCHMARKS
        previous_session_end = local_midnight - timedelta(seconds=1)
        daily = self.provider.get_research_bars(symbols, "1Day", first_day, previous_session_end, adjustment="split")
        references, liquid = select_universe(daily, day, settings["universe_size"],
                                             settings["min_prior_dollar_volume"], self._sectors())
        if not (set(references) - BENCHMARKS) or "SPY" not in references:
            raise RuntimeError("No prior-session liquid universe or market benchmark on this feed")
        first_volume_day = EASTERN.localize(datetime.combine(day - timedelta(days=11), time.min))
        history = self.provider.get_research_bars(set(references) - BENCHMARKS, "5Min",
                                                  first_volume_day, previous_session_end, adjustment="split")
        normal_close = time.fromisoformat(self.config.MARKET_CLOSE)
        volumes = volume_history(history, utc_time(opens).astimezone(EASTERN).time(), normal_close)
        with conn:
            conn.execute("INSERT OR IGNORE INTO paper_sessions VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
                key, opens, closes, self.feed, json.dumps(settings),
                json.dumps(references), json.dumps(volumes), opens,
            ))
            conn.execute("INSERT OR IGNORE INTO paper_liquid_universe VALUES (?, ?, NULL)", (
                key, json.dumps({symbol: value["previous_close"] for symbol, value in liquid.items()}),
            ))
        return conn.execute("SELECT * FROM paper_sessions WHERE day=?", (key,)).fetchone()

    def scan(self):
        observed = self.clock()
        local = observed.astimezone(EASTERN)
        day = local.date()
        key = day.isoformat()
        if day.weekday() >= 5:
            return {"status": "market_closed", "day": key}
        nominal_open = datetime.combine(day, time.fromisoformat(Config.MARKET_OPEN))
        nominal_close = datetime.combine(day, time.fromisoformat(Config.MARKET_CLOSE))
        if not nominal_open - timedelta(minutes=45) <= local.replace(tzinfo=None) <= nominal_close + timedelta(minutes=30):
            return {"status": "outside_scan_window", "day": key}
        if key not in self._calendar_cache:
            schedule = self.calendar.get_session(day)
            if schedule.get("is_trading_day") and not (schedule.get("open") and schedule.get("close")):
                raise RuntimeError("Exchange session hours are unavailable")
            self._calendar_cache = {key: schedule}
        schedule = self._calendar_cache[key]
        if not schedule.get("is_trading_day"):
            return {"status": "market_closed", "day": key}
        opens, closes = session_times(day, schedule)
        if observed.timestamp() < opens - 45 * 60 or observed.timestamp() > closes + 30 * 60:
            return {"status": "outside_scan_window", "day": key}
        with closing(open_paper_db(self.db_path)) as conn:
            session = self._get_session(conn, day, opens, closes)
            observed = int(self.clock().timestamp())
            if observed < opens:
                return {"status": "universe_ready", "day": key}
            result = self._observe(conn, session, observed)
            if observed >= closes + 5 * 60:
                self._save_close_movers(conn, session)
            return result

    def _save_close_movers(self, conn, session):
        day = session["day"]
        universe = conn.execute("SELECT * FROM paper_liquid_universe WHERE day=?", (day,)).fetchone()
        if not universe or universe["close_movers"] is not None:
            return
        references = json.loads(universe["candidates"])
        midnight = EASTERN.localize(datetime.combine(datetime.fromisoformat(day).date(), time.min))
        daily = self.provider.get_research_bars(references, "1Day", midnight, utc_time(session["closes"]))
        observed = {}
        for symbol, bars in daily.items():
            for bar in bars:
                if (timestamp(bar["t"]).astimezone(EASTERN).date().isoformat() == day
                        and valid_number(bar.get("c")) and bar["c"] > 0):
                    observed[symbol] = (bar["c"] / references[symbol] - 1) * 100
        if not observed:
            raise RuntimeError("No end-of-session daily bars for coverage audit")
        with conn:
            conn.execute("UPDATE paper_liquid_universe SET close_movers=? WHERE day=?", (
                json.dumps({"daily_bar_count": len(observed),
                            "gainers_pct": {s: pct for s, pct in observed.items() if pct >= 2}}), day,
            ))

    def _observe(self, conn, session, observed):
        key, opens, closes = session["day"], session["opens"], session["closes"]
        settings = json.loads(session["settings"])
        rules = Rules(**settings["rules"])
        slot = (min(observed, closes) - opens) // (settings["scan_minutes"] * 60)
        if observed >= closes:
            slot += 1
        if conn.execute("SELECT 1 FROM paper_scans WHERE day=? AND slot=?", (key, slot)).fetchone():
            return {"status": "already_observed", "day": key}
        as_of = min(observed, closes)
        if as_of < opens + 60:
            return {"status": "awaiting_completed_bars", "day": key}
        references = json.loads(session["universe"])
        raw_start = max(opens, session["cursor"] - 300)
        quotes = self.provider.get_research_quotes(set(references) - BENCHMARKS) if as_of < closes else {}
        # Quotes can arrive during the HTTP request. Only completed bars before this observation are scored.
        observation_at = int(self.clock().timestamp())
        raw = self.provider.get_research_bars(references, "1Min", utc_time(raw_start), utc_time(as_of))
        updates = {symbol: clean_bars(rows, opens, as_of, 60) for symbol, rows in raw.items()}
        if not any(updates.values()):
            raise RuntimeError("No completed minute bars from the configured feed")
        bars_by_symbol = stored_bars(conn, key)
        for symbol, rows in updates.items():
            existing = {bar["t"]: bar for bar in bars_by_symbol[symbol]}
            existing.update((bar["t"], bar) for bar in rows)
            bars_by_symbol[symbol] = [existing[stamp] for stamp in sorted(existing) if stamp + 60 <= as_of]
        benchmark_moves = {
            symbol: market_move(bars_by_symbol[symbol], references[symbol]["previous_close"],
                                observation_at, rules.max_bar_age_seconds)
            for symbol in BENCHMARKS & references.keys()
        }
        histories = json.loads(session["volume_history"])
        rows = []
        for symbol in sorted(set(references) - BENCHMARKS):
            quote = quotes.get(symbol)
            quote = {**quote, "t": epoch(quote["t"])} if quote and quote.get("t") else None
            history = [{int(k): v for k, v in prior.items()} for prior in histories.get(symbol, [])]
            row = evaluate_symbol(symbol, bars_by_symbol[symbol], quote, references[symbol], history,
                                  benchmark_moves, opens, closes, observation_at, rules)
            row["quote"] = {key: quote.get(key) for key in ("t", "bp", "ap")} if quote else None
            rows.append(row)
        available = int(self.clock().timestamp())
        rank_candidates(rows, rules.max_signals_per_scan)
        for row in rows:
            reason = None
            if available >= closes - rules.last_entry_minutes * 60:
                reason = "entry_window_ended_before_publication"
            elif row["features"].get("bar_at") and available - (row["features"]["bar_at"] + 60) > rules.max_bar_age_seconds:
                reason = "bar_stale_at_publication"
            elif row["quote"] and available - row["quote"]["t"] > rules.max_quote_age_seconds:
                reason = "quote_stale_at_publication"
            if reason:
                for decision in row["arms"].values():
                    if decision["state"] == "selected":
                        decision.update(state="rejected", reasons=[reason])
        with conn:
            cur = conn.execute("INSERT OR IGNORE INTO paper_scans VALUES (?, ?, ?, ?, ?)",
                               (key, slot, observation_at, available, json.dumps(rows, allow_nan=False)))
            if not cur.rowcount:
                return {"status": "already_observed", "day": key}
            conn.executemany("INSERT OR IGNORE INTO paper_minutes VALUES (?, ?, ?, ?)", (
                (key, sym, bar["t"], json.dumps(bar))
                for sym, sequence in updates.items() for bar in sequence
            ))
            # Calendar and available-at timestamps are kept independently of the provider cursor.
            conn.execute("UPDATE paper_sessions SET cursor=max(cursor, ?) WHERE day=?", (as_of, key))
        counts = {arm: dict(Counter(row["arms"][arm]["state"] for row in rows)) for arm in ARMS}
        return {"status": "recorded", "day": key, "universe": len(rows), "states": counts,
                "observed_at": utc_time(observation_at).isoformat(), "available_at": utc_time(available).isoformat()}
