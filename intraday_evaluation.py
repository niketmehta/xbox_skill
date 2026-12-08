"""Replay recorded paper decisions without recomputing historical signals."""

from collections import Counter, defaultdict
from contextlib import closing
from math import ceil, floor
import json
from statistics import median

from intraday_paper import open_paper_db, stored_bars, utc_time
from intraday_strategy import ARMS, BASELINE, BENCHMARKS
from simulation_replay import capital_filter, metrics, replay_exit, timestamp


def iso(seconds):
    return utc_time(seconds).isoformat()


def simulate_signal(signal, bars, settings, closes, observed_through, cost_floor_bps):
    available = signal["available_at"] + settings["alert_delay_seconds"]
    first_minute = ceil(available / 60) * 60
    fill_deadline = min(first_minute + 120, closes - 60)
    if first_minute >= closes:
        return None, "out_of_session"
    fill = next((bar for bar in bars if first_minute <= bar["t"] <= fill_deadline), None)
    if fill is None:
        state = "entry_pending" if observed_through <= fill_deadline else "no_entry_bar"
        return None, state
    entry = fill["o"]
    stop = signal["stop"]
    target = signal["target"]
    if not stop < entry < target:
        return None, "entry_outside_bracket"
    if (entry - stop) / entry * 100 > settings["rules"]["max_stop_pct"]:
        return None, "entry_risk_too_high"
    if (target - entry) / (entry - stop) < 1:
        return None, "remaining_reward_below_risk"

    cost_bps = max(cost_floor_bps, signal["spread_bps"] / 2 + 2)
    qty = min(floor(settings["max_notional"] / (entry * (1 + cost_bps / 10000))),
              floor(settings["risk_per_trade"] / (entry - stop + (entry + stop) * cost_bps / 10000)))
    if qty < 1:
        return None, "position_below_one_share"
    cutoff = min(closes, fill["t"] + settings["rules"]["max_hold_minutes"] * 60)
    trade = {
        "id": signal["id"], "symbol": signal["symbol"], "trade_date": signal["day"],
        "entry_time": iso(fill["t"]), "open_source": "intraday_open", "entry_price": entry,
        "stop_loss": stop, "exit_target": target, "quantity": qty,
    }
    ordered = [bar for bar in bars if fill["t"] <= bar["t"] < cutoff]
    usable = []
    for bar in ordered:
        if usable and bar["t"] - usable[-1]["t"] > 180:
            break
        usable.append(bar)
    result = replay_exit(trade, [{**bar, "t": iso(bar["t"])} for bar in usable], "bracket", cost_bps)
    result.update(entry_price=entry, quantity=qty, signal_at=iso(signal["available_at"]), stop=stop,
                  target=target, cost_bps_per_side=cost_bps, scan_slot=signal["slot"])
    if result["reason"] != "SESSION_END":
        return result, "closed"
    if usable[-1]["t"] == cutoff - 60:
        result["reason"] = "SESSION_CLOSE" if cutoff == closes else "TIME_EXIT"
        return result, "closed"
    # An unresolved position still ties up its cash during a replay.
    state = "position_pending" if observed_through < cutoff and len(usable) == len(ordered) else "missing_exit_data"
    result.update(exit_time=iso(closes - 60), net_pnl=-result["entry_cost"], reason=state,
                  exit_price=None, gross_pnl=None, costs=result["entry_cost"])
    return result, state


def capture_opportunities(day, bars, references, observations, close_audit, delay):
    """Find a +2% completed bar with at least 1% absolute upside still ahead."""
    result = []
    for symbol, ref in references.items():
        if symbol in BENCHMARKS:
            continue
        path = bars.get(symbol, [])
        trigger = next((i for i, bar in enumerate(path) if bar["c"] >= ref["previous_close"] * 1.02), None)
        if trigger is None:
            continue
        first = path[trigger]
        upside = next((bar for bar in path[trigger + 1:] if bar["h"] >= first["c"] * 1.01), None)
        if upside is None:
            continue
        first_available = first["t"] + 60
        end_available = upside["t"]
        latest_publication = end_available - delay - 60
        relevant = [(scan, row) for scan, row in observations[symbol]
                    if first_available <= scan["available_at"] <= latest_publication]
        outcomes = {}
        for arm in ARMS:
            early = [(scan, row) for scan, row in observations[symbol] if
                     scan["available_at"] < first_available and scan["available_at"] <= latest_publication
                     and row["arms"][arm]["state"] == "selected"]
            if early:
                outcome = {"stage": "selected_before_threshold", "at": iso(early[0][0]["available_at"])}
            else:
                stage = "no_scan_before_move"
                outcome = {"stage": stage}
                for scan, row in relevant:
                    decision = row["arms"][arm]
                    if decision["state"] == "selected":
                        outcome = {"stage": "selected_before_remaining_move", "at": iso(scan["available_at"])}
                        break
                    if decision["state"] == "rank_limited":
                        outcome = {"stage": "rank_limited", "rank": decision["rank"]}
                    elif outcome["stage"] != "rank_limited":
                        outcome = {"stage": "data_or_window_gate" if row["data_failures"] else "setup_rejected",
                                   "reasons": decision["reasons"]}
                if not early and outcome["stage"] != "selected_before_remaining_move":
                    later = next((scan for scan, row in observations[symbol]
                                  if scan["available_at"] > latest_publication
                                  and row["arms"][arm]["state"] == "selected"), None)
                    if later:
                        outcome["later_selected_at"] = iso(later["available_at"])
            outcomes[arm] = outcome
        result.append({"day": day, "symbol": symbol, "first_threshold_at": iso(first_available),
                       "remaining_move_at": iso(end_available), "arms": outcomes})
    outside = []
    if close_audit:
        outside = [{"symbol": symbol, "close_gain_pct": round(gain, 3)}
                   for symbol, gain in sorted(close_audit["gainers_pct"].items(), key=lambda x: -x[1])
                   if symbol not in references]
    return {"in_universe_intraday_opportunities": result, "outside_universe_close_gainers": outside,
            "market_close_audit_available": close_audit is not None}


def attach_opportunity_fills(audit, portfolios, cost):
    for arm in ARMS:
        portfolio = portfolios[f"{arm}@{cost:g}bps"]
        fills = {row["symbol"]: row for row in portfolio["trades"] + portfolio["open_or_unresolved"]}
        for opportunity in audit["in_universe_intraday_opportunities"]:
            trade = fills.get(opportunity["symbol"])
            decision = opportunity["arms"][arm]
            decision["filled_before_remaining_move"] = bool(
                trade and timestamp(trade["entry_time"]) <= timestamp(opportunity["remaining_move_at"])
            )
            if trade:
                decision["fill_at"] = trade["entry_time"]
                decision["exit_reason"] = trade["reason"]


def evaluate_recorded_sessions(db, start=None, end=None, holdout_start=None, cost_floors=(5, 10)):
    """Reconstruct each portfolio with persisted inputs and a user-selected chronological split."""
    with closing(open_paper_db(db, readonly=True)) as conn:
        sessions = conn.execute("SELECT * FROM paper_sessions WHERE day BETWEEN ? AND ? ORDER BY day",
                                (start or "0000", end or "9999")).fetchall()
        daily = []
        for session in sessions:
            day = session["day"]
            scans = conn.execute("SELECT * FROM paper_scans WHERE day=? ORDER BY available_at, slot",
                                 (day,)).fetchall()
            settings = json.loads(session["settings"])
            references = json.loads(session["universe"])
            bars = stored_bars(conn, day)
            through = session["cursor"]
            observations = defaultdict(list)
            signals = defaultdict(list)
            funnel = {arm: Counter() for arm in ARMS}
            reasons = {arm: Counter() for arm in ARMS}
            for scan in scans:
                for row in json.loads(scan["diagnostics"]):
                    symbol = row["symbol"]
                    observations[symbol].append((scan, row))
                    for arm, decision in row["arms"].items():
                        funnel[arm][decision["state"]] += 1
                        reasons[arm].update(decision["reasons"])
                        if decision["state"] == "selected":
                            signals[arm].append({
                                **decision, "id": f"{day}:{scan['slot']}:{symbol}",
                                "day": day, "symbol": symbol, "available_at": scan["available_at"],
                                "spread_bps": row["features"]["spread_bps"], "slot": scan["slot"],
                            })
            arms = {}
            for cost in cost_floors:
                for arm in ARMS:
                    candidates = []
                    states = Counter()
                    for signal in signals[arm]:
                        result, state = simulate_signal(signal, bars[signal["symbol"]], settings,
                                                        session["closes"], through, cost)
                        states[state] += 1
                        if result:
                            candidates.append(result)
                    accepted, rejected = capital_filter(candidates, settings["capital"], one_entry_per_session=True)
                    closed = [row for row in accepted if row["exit_price"] is not None]
                    arms[f"{arm}@{cost:g}bps"] = {
                        "metrics": metrics(closed), "trades": closed,
                        "open_or_unresolved": [row for row in accepted if row["exit_price"] is None],
                        "signal_states_before_capital_limits": dict(states),
                        "capital_rejections": dict(Counter(row["reason"] for row in rejected)),
                    }
            audited = conn.execute("SELECT candidates, close_movers FROM paper_liquid_universe WHERE day=?",
                                   (day,)).fetchone()
            close_audit = json.loads(audited["close_movers"]) if audited and audited["close_movers"] else None
            audit = capture_opportunities(day, bars, references, observations, close_audit,
                                          settings["alert_delay_seconds"])
            attach_opportunity_fills(audit, arms, cost_floors[0])
            audit["liquid_catalog_size"] = len(json.loads(audited["candidates"])) if audited else None
            audit["catalog_daily_bars"] = close_audit["daily_bar_count"] if close_audit else None
            daily.append({
                "day": day, "feed": session["feed"], "scan_count": len(scans),
                "scanned_universe_size": len(set(references) - BENCHMARKS),
                "first_scan_at": iso(scans[0]["available_at"]) if scans else None,
                "last_scan_at": iso(scans[-1]["available_at"]) if scans else None,
                "minute_coverage_through": iso(through), "session_close": iso(session["closes"]),
                "decision_counts": {arm: dict(funnel[arm]) for arm in ARMS},
                "reason_counts": {arm: dict(reasons[arm]) for arm in ARMS},
                "opportunity_audit": audit, "portfolios": arms,
            })
    segments = {"all": daily} if holdout_start is None else {
        "earlier": [day for day in daily if day["day"] < holdout_start],
        "holdout": [day for day in daily if day["day"] >= holdout_start],
    }
    summary = {}
    for label, days in segments.items():
        summaries = {}
        for cost in cost_floors:
            for arm in ARMS:
                key = f"{arm}@{cost:g}bps"
                trades = [trade for day in days for trade in day["portfolios"][key]["trades"]]
                opportunities = [item["arms"][arm] for day in days for item in
                                 day["opportunity_audit"]["in_universe_intraday_opportunities"]]
                timing = [(timestamp(trade["entry_time"]) - timestamp(trade["signal_at"])).total_seconds() / 60
                          for trade in trades]
                summaries[key] = {**metrics(trades),
                                  "opportunity_stages": dict(Counter(row["stage"] for row in opportunities)),
                                  "median_minutes_from_signal_to_fill": round(median(timing), 2) if timing else None}
                if cost == cost_floors[0]:
                    captured = sum(item["filled_before_remaining_move"] for item in opportunities)
                    summaries[key]["timely_fill_rate"] = round(captured / len(opportunities), 4) if opportunities else None
            baseline = summaries[f"{BASELINE}@{cost:g}bps"]
            for arm in ARMS:
                if arm != BASELINE:
                    strategy = summaries[f"{arm}@{cost:g}bps"]
                    strategy["net_pnl_delta_vs_baseline"] = round(strategy["net_pnl"] - baseline["net_pnl"], 2)
        summary[label] = {"sessions": len(days), "sessions_with_scans": sum(bool(day["scan_count"]) for day in days),
                          "portfolios": summaries}
    return {
        "status": "ok" if daily else "no_recorded_sessions", "holdout_start": holdout_start,
        "assumptions": {
            "capital": "Each arm starts each session with the configured cash balance",
            "costs": "Per side, greater of scenario floor and observed half-spread plus 2 bps slippage",
            "fills": "Next available regular-session minute open after publication and alert delay",
            "opportunities": "First +2% completed bar with at least 1% subsequent high; separate daily-close coverage for the broader liquid catalog",
        },
        "segments": summary, "sessions": daily,
    }
