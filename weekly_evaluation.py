"""Evaluate saved weekly picks and matched RAG-off picks over five exchange sessions."""

from bisect import bisect_left
from collections import Counter
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from math import floor
import json
from pathlib import Path
import sqlite3

import pytz

from data_provider import MarketDataProvider
from intraday_paper import EASTERN, session_times, utc_time
from market_calendar import MarketCalendar
from simulation_replay import capital_filter, metrics, timestamp


def saved_weekly_runs(path, start, end):
    pacific = pytz.timezone("America/Los_Angeles")
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        rows = conn.execute("SELECT generated_at, payload_json FROM recommendation_runs WHERE horizon='WEEK'")
        runs = []
        for value, payload in rows:
            generated = datetime.fromisoformat(value)
            if generated.tzinfo is None:
                generated = pacific.localize(generated)
            local_day = generated.astimezone(EASTERN).date()
            if start <= local_day <= end:
                runs.append((generated, json.loads(payload)))
    return sorted(runs, key=lambda item: item[0])


def weekly_trade(pick, path, cost_bps, max_notional, risk_per_trade):
    entry = path[0][1]["o"]
    stop, target = float(pick.get("stop_loss") or 0), float(pick.get("exit_price") or 0)
    if not 0 < stop < entry < target:
        return None, "entry_outside_bracket"
    cost_rate = cost_bps / 10000
    quantity = min(floor(max_notional / (entry * (1 + cost_rate))),
                   floor(risk_per_trade / (entry - stop + (entry + stop) * cost_rate)))
    if quantity < 1:
        return None, "position_below_one_share"
    reason, ambiguous = "FIFTH_SESSION_CLOSE", False
    exit_day, exit_price = path[-1][0], path[-1][1]["c"]
    for session, bar in path:
        if bar["o"] <= stop:
            exit_day, exit_price, reason = session, bar["o"], "STOP_GAP"
        elif bar["o"] >= target:
            exit_day, exit_price, reason = session, target, "TARGET_GAP"
        elif bar["l"] <= stop:
            exit_day, exit_price, reason = session, stop, "STOP"
            ambiguous = bar["h"] >= target
        elif bar["h"] >= target:
            exit_day, exit_price, reason = session, target, "TARGET"
        else:
            continue
        break
    gross = (exit_price - entry) * quantity
    costs = (entry + exit_price) * quantity * cost_rate
    return {
        "symbol": pick["symbol"], "trade_date": path[0][0]["date"], "pnl_date": exit_day["date"],
        "entry_time": utc_time(path[0][0]["open_epoch"]).isoformat(),
        "exit_time": utc_time(exit_day["close_epoch"]).isoformat(),
        "entry_price": entry, "exit_price": exit_price, "entry_value": entry * quantity,
        "entry_cost": entry * quantity * cost_rate, "costs": costs,
        "reason": reason, "net_pnl": gross - costs, "quantity": quantity, "ambiguous_bar": ambiguous,
    }, None


def evaluate_weekly(db, start, end, costs=10, capital=10000, max_notional=2000,
                    risk_per_trade=100, delay=60, provider=None, calendar=None, now=None):
    runs = saved_weekly_runs(db, start, end)
    if not runs:
        return {"status": "no_saved_weekly_runs"}
    provider = provider or MarketDataProvider()
    calendar = calendar or MarketCalendar()
    now = now or datetime.now(timezone.utc)
    data_start = runs[0][0].astimezone(EASTERN).date()
    today = now.astimezone(EASTERN).date()
    end_of_data = min(min(end, today) + timedelta(days=16), today)
    indexed = []
    for session in calendar.exchange_sessions(data_start, end_of_data):
        opens, closes = session_times(date.fromisoformat(session["date"]), session)
        indexed.append({**session, "open_epoch": opens, "close_epoch": closes})
    indexed.sort(key=lambda session: session["open_epoch"])
    openings = [item["open_epoch"] for item in indexed]

    # Use the first generated run per date and the first paired run per date.
    original, paired = {}, {}
    for generated, payload in runs:
        day = generated.astimezone(EASTERN).date()
        if payload.get("recommendations"):
            original.setdefault(day, (generated, payload))
        shadow = payload.get("rag_shadow") or {}
        if shadow.get("rag_enabled") and "recommendations" in shadow:
            paired.setdefault(day, (generated, payload))
    arms = {
        "weekly_council": [(ts, run, run["recommendations"]) for ts, run in original.values()],
        "matched_rag_on": [(ts, run, run.get("recommendations", [])) for ts, run in paired.values()],
        "matched_rag_off": [(ts, run, run["rag_shadow"]["recommendations"]) for ts, run in paired.values()],
    }
    by_symbol = {str(pick["symbol"]).replace("-", ".") for arm in arms.values()
                 for _, _, picks in arm for pick in picks if pick.get("symbol")}
    if not indexed or not by_symbol:
        return {"status": "no_weekly_entries_with_calendar", "saved_runs": len(runs)}
    start_at = utc_time(indexed[0]["open_epoch"]).replace(hour=0, minute=0)
    end_at = utc_time(indexed[-1]["close_epoch"])
    raw = provider.get_research_bars(by_symbol, "1Day", start_at, min(end_at, now))
    bars = {
        symbol: {timestamp(bar["t"]).astimezone(EASTERN).date().isoformat(): bar for bar in rows
                 if all(isinstance(bar.get(k), (float, int)) and bar[k] > 0 for k in ("o", "h", "l", "c"))}
        for symbol, rows in raw.items()
    }
    result = {}
    for arm, arm_runs in arms.items():
        trades = []
        excluded = Counter()
        for generated, payload, picks in arm_runs:
            index = bisect_left(openings, generated.timestamp() + delay)
            holding = indexed[index:index + 5]
            for pick in picks:
                if len(holding) < 5 or holding[-1]["close_epoch"] + 3600 > now.timestamp():
                    excluded["five_completed_sessions_not_available"] += 1
                    continue
                symbol = pick["symbol"].replace("-", ".")
                series = bars.get(symbol, {})
                if any(session["date"] not in series for session in holding):
                    excluded["missing_daily_bars"] += 1
                    continue
                path = [(session, series[session["date"]]) for session in holding]
                trade, reason = weekly_trade(pick, path, costs, max_notional, risk_per_trade)
                if trade:
                    trades.append({**trade, "id": f"{payload.get('run_id', generated.isoformat())}:{symbol}"})
                else:
                    excluded[reason] += 1
        accepted, rejected = capital_filter(trades, capital)
        result[arm] = {"run_count": len(arm_runs), "exclusions": dict(excluded),
                       "capital_rejections": dict(Counter(row["reason"] for row in rejected)),
                       "metrics": metrics([{**row, "trade_date": row["pnl_date"]} for row in accepted]),
                       "trades": accepted}
    return {
        "status": "ok", "saved_runs": len(runs), "matched_rag_runs": len(paired),
        "market_data_feed": provider.config.ALPACA_DATA_FEED,
        "assumptions": {
            "horizon": "Five regular exchange sessions including the first eligible open",
            "execution": "Daily OHLC, stop first on ambiguous days, cash reserved through exit day close",
            "cost_bps_per_side": costs, "alert_delay_seconds": delay,
            "capital": capital, "risk_per_trade": risk_per_trade, "max_notional": max_notional,
            "limitations": "Daily raw bars, split/dividend effects and human execution are not modeled; legacy timestamps use Pacific time",
        },
        "portfolios": result,
    }
