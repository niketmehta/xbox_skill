"""Read-only, long-position exit replay. No broker or notification imports.

Minute bars use start timestamps. Close-based entries cannot exit inside their
signal candle. Ambiguous stop/target candles resolve stop first. This models
standing protective orders, not the latency of a human responding to an alert.
"""
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import math
import re


FRACTIONAL_SECONDS = re.compile(r"(?<=:\d{2})\.(\d+)(?=[+-]\d{2}:\d{2}$|$)")


def timestamp(value):
    normalized = str(value).replace("Z", "+00:00")
    # Alpaca can emit nanoseconds. Python 3.10 accepts microsecond precision.
    normalized = FRACTIONAL_SECONDS.sub(lambda match: "." + match[1][:6].ljust(6, "0"), normalized)
    result = datetime.fromisoformat(normalized)
    if result.tzinfo is None:
        raise ValueError("Replay requires timezone-aware timestamps")
    return result


def replay_exit(trade, bars, policy="bracket", cost_bps=5.0):
    if policy not in ("hold", "bracket") or not 0 <= cost_bps < 10000:
        raise ValueError("Invalid exit policy or per-side cost")
    entry = float(trade["entry_price"])
    quantity = float(trade["quantity"])
    stop, target = float(trade["stop_loss"] or 0), float(trade["exit_target"] or 0)
    if not all(math.isfinite(x) for x in (entry, quantity, stop, target)):
        raise ValueError("Non-finite trade values")
    if entry <= 0 or quantity <= 0 or not 0 < stop < entry < target:
        raise ValueError("Invalid entry, quantity or bracket")
    entered = timestamp(trade["entry_time"])
    # Saved open entries occur at bar open; dip alerts use a completed bar close.
    open_entry = trade.get("open_source") in ("intraday_open", "alpaca")
    available = entered if open_entry else entered + timedelta(minutes=1)
    ordered = sorted((b for b in bars if timestamp(b["t"]) >= available), key=lambda b: b["t"])
    if not ordered:
        raise ValueError("No post-entry bars")
    exit_bar, exit_price, reason, ambiguous = ordered[-1], float(ordered[-1]["c"]), "SESSION_END", False
    if policy == "bracket":
        for b in ordered:
            op, high, low = float(b["o"]), float(b["h"]), float(b["l"])
            if op <= stop:
                exit_bar, exit_price, reason = b, op, "STOP_GAP"
            elif op >= target:
                exit_bar, exit_price, reason = b, target, "TARGET_GAP"
            elif low <= stop:
                exit_bar, exit_price, reason = b, stop, "STOP"
                ambiguous = high >= target
            elif high >= target:
                exit_bar, exit_price, reason = b, target, "TARGET"
            else:
                continue
            break
    gross = (exit_price - entry) * quantity
    costs = (entry + exit_price) * quantity * cost_bps / 10000
    result = {
        "id": trade.get("id"), "symbol": trade["symbol"], "trade_date": trade["trade_date"],
        "entry_time": available.isoformat(), "exit_time": exit_bar["t"],
        "entry_value": entry * quantity, "exit_price": exit_price,
        "entry_cost": entry * quantity * cost_bps / 10000,
        "gross_pnl": gross, "costs": costs, "net_pnl": gross - costs,
        "reason": reason, "ambiguous_bar": ambiguous,
    }
    if policy == "hold":
        session_high = max(float(b["h"]) for b in ordered)
        session_low = min(float(b["l"]) for b in ordered)
        result.update({
            "horizon": trade.get("horizon") or "unknown",
            "open_source": trade.get("open_source") or "unknown",
            "favorable_excursion_pct": max(0.0, (session_high / entry - 1) * 100),
            "adverse_excursion_pct": max(0.0, (1 - session_low / entry) * 100),
            "target_distance_pct": (target / entry - 1) * 100,
            "stop_distance_pct": (1 - stop / entry) * 100,
            "target_touched": session_high >= target,
            "stop_touched": session_low <= stop,
        })
    return result


def capital_filter(rows, capital=10000.0, one_entry_per_session=False):
    """Cash-only portfolio, one position per symbol; entry costs reserve cash.

    Conservatively retain funds through the exit candle. No intrabar reuse.
    """
    cash, active, accepted, rejected = capital, [], [], []
    sessions = set()
    for row in sorted(rows, key=lambda r: (timestamp(r["entry_time"]), r.get("id") or 0)):
        remaining = []
        for old in active:
            if timestamp(old["exit_time"]) + timedelta(minutes=1) <= timestamp(row["entry_time"]):
                cash += old["entry_value"] + old.get("entry_cost", 0) + old["net_pnl"]
            else:
                remaining.append(old)
        active = remaining
        key = (row["trade_date"], row["symbol"])
        if one_entry_per_session and key in sessions:
            rejected.append({"id": row.get("id"), "reason": "already_traded_this_session"})
        elif any(old["symbol"] == row["symbol"] for old in active):
            rejected.append({"id": row.get("id"), "reason": "overlapping_symbol"})
        elif row["entry_value"] + row.get("entry_cost", 0) > cash:
            rejected.append({"id": row.get("id"), "reason": "insufficient_cash"})
        else:
            cash -= row["entry_value"] + row.get("entry_cost", 0)
            accepted.append(row)
            active.append(row)
            sessions.add(key)
    return accepted, rejected


def metrics(rows):
    pnl = [r["net_pnl"] for r in rows]
    gains, losses = sum(max(x, 0) for x in pnl), -sum(min(x, 0) for x in pnl)
    daily = defaultdict(float)
    for r in rows:
        daily[r["trade_date"]] += r["net_pnl"]
    equity = peak = drawdown = 0.0
    for day in sorted(daily):
        equity += daily[day]
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
    return {
        "trades": len(rows), "net_pnl": round(sum(pnl), 2),
        "costs": round(sum(r.get("costs", 0) for r in rows), 2),
        "win_rate": round(sum(x > 0 for x in pnl) / len(pnl), 4) if pnl else None,
        "profit_factor": round(gains / losses, 3) if losses else None,
        "expectancy": round(sum(pnl) / len(pnl), 2) if pnl else None,
        "max_daily_closed_drawdown": round(drawdown, 2),
        "exit_reasons": dict(Counter(r.get("reason", "MARK") for r in rows)),
        "ambiguous_bars": sum(r.get("ambiguous_bar", False) for r in rows),
        "monthly_pnl": {
            month: round(sum(v for d, v in daily.items() if d.startswith(month)), 2)
            for month in sorted({d[:7] for d in daily})
        },
    }
