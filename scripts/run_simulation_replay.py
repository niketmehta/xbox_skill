"""Audit saved trades and optionally fetch historical Alpaca minute bars.

Usage: py -3 scripts/run_simulation_replay.py --fetch
Database is opened read-only. Outputs and market-data cache are local only.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import json
from pathlib import Path
import sqlite3
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simulation_replay import capital_filter, metrics, replay_exit, timestamp


def fetch_day(day, symbols, cache, config):
    import requests
    path = cache / (day + ".json")
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get("feed") == config.ALPACA_DATA_FEED and set(symbols) <= set(saved.get("symbols", [])):
            return saved["bars"]
    if not config.ALPACA_API_KEY or not config.ALPACA_SECRET_KEY:
        raise RuntimeError("Alpaca market-data credentials are not configured")
    params = {"symbols": ",".join(sorted(symbols)), "timeframe": "1Min",
              "start": day, "end": (datetime.fromisoformat(day) + timedelta(days=1)).date().isoformat(),
              "limit": 10000, "feed": config.ALPACA_DATA_FEED, "adjustment": "raw", "sort": "asc"}
    bars = defaultdict(list)
    for _ in range(100):
        response = requests.get("https://data.alpaca.markets/v2/stocks/bars", params=params,
                                headers={"APCA-API-KEY-ID": config.ALPACA_API_KEY,
                                         "APCA-API-SECRET-KEY": config.ALPACA_SECRET_KEY}, timeout=30)
        if response.status_code != 200:
            raise RuntimeError("Alpaca historical bars HTTP " + str(response.status_code))
        payload = response.json()
        for symbol, values in (payload.get("bars") or {}).items():
            bars[symbol].extend(values)
        token = payload.get("next_page_token")
        if not token:
            break
        params["page_token"] = token
    else:
        raise RuntimeError("Historical bars pagination limit reached")
    cache.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"feed": config.ALPACA_DATA_FEED, "symbols": sorted(symbols), "bars": bars}))
    return bars


def summarize_entry_paths(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["horizon"], row["open_source"].split(":", 1)[0]].append(row)
    return [
        {
            "horizon": horizon,
            "entry_source": source,
            "trades": len(group),
            "targets_touched": sum(row["target_touched"] for row in group),
            "stops_touched": sum(row["stop_touched"] for row in group),
            **{
                f"median_{field}": round(median(row[field] for row in group), 4)
                for field in (
                    "favorable_excursion_pct", "adverse_excursion_pct",
                    "target_distance_pct", "stop_distance_pct",
                )
            },
        }
        for (horizon, source), group in sorted(groups.items())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "trading_data.db")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "simulation_replay.json")
    parser.add_argument("--cache", type=Path, default=ROOT / "reports" / "bar_cache")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--cost-bps", type=float, default=5.0, help="Cost on each side, including spread/slippage")
    parser.add_argument("--capital", type=float, default=10000.0)
    args = parser.parse_args()
    if args.capital <= 0 or not 0 <= args.cost_bps < 10000:
        parser.error("Capital must be positive and costs between 0 and 10000 bps")
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        trades = [dict(r) for r in conn.execute("SELECT * FROM simulated_recommendation_trades ORDER BY trade_date, id")]
        runs = {r["run_id"]: dict(r) for r in conn.execute("SELECT * FROM recommendation_runs")}
    for run in runs.values():
        run["payload"] = json.loads(run["payload_json"])
    # Legacy generated_at values have no timezone. Explicit deployment assumption,
    # reported in the output; do not silently compare them with UTC entries.
    import pytz
    pacific, eastern = pytz.timezone("America/Los_Angeles"), pytz.timezone("America/New_York")
    report = {
        "assumptions": {"capital": args.capital, "cost_bps_per_side": args.cost_bps,
                        "legacy_run_timezone": "America/Los_Angeles", "same_bar_policy": "stop_first",
                        "exit_execution": "standing orders; not human alert execution",
                        "exit_cutoff": "last regular-session minute; early-close sessions excluded",
                        "validation": "fixed exploratory rules; not optimized or proven out of sample"},
        "saved_trades": len(trades), "date_range": [trades[0]["trade_date"], trades[-1]["trade_date"]] if trades else [],
        "sources": dict(Counter(t.get("open_source") for t in trades)),
        "saved_mark_metrics": metrics([{**t, "net_pnl": t["pnl"]} for t in trades if t["pnl"] is not None]),
        "rag_evaluation": {
            "status": "No causal historical RAG comparison without matched saved arms",
            "runs": len(runs),
            "paired_shadow_runs": sum("rag_shadow" in r["payload"] for r in runs.values()),
            "note": "Subtracting history_adjustment cannot reconstruct changed eligibility or missing candidate outcomes.",
        },
        "excluded": [], "fetch_errors": [], "scenarios": {},
    }
    day_symbols = defaultdict(set)
    for t in trades:
        day_symbols[t["trade_date"]].add(t["symbol"])
    bars_by_day = {}
    if args.fetch:
        from config import Config
        for day, symbols in sorted(day_symbols.items()):
            try:
                bars_by_day[day] = fetch_day(day, symbols, args.cache, Config)
                print(day, "bars", sum(map(len, bars_by_day[day].values())), flush=True)
            except Exception as exc:
                report["fetch_errors"].append({"day": day, "error": str(exc)})
                # Auth failures will affect all remaining dates; avoid repeated calls.
                if "HTTP 401" in str(exc) or "HTTP 403" in str(exc) or "credentials" in str(exc):
                    break
    else:
        for day in day_symbols:
            path = args.cache / (day + ".json")
            if path.exists():
                bars_by_day[day] = json.loads(path.read_text())["bars"]
    scenarios = {"hold": [], "bracket": [], "stop_1pct_target_2pct": [], "stop_2pct_target_3pct": []}
    for t in trades:
        try:
            if str(t.get("open_source", "")).startswith("historical_backfill:"):
                raise ValueError("historical_backfill")
            run = runs.get(t["run_id"])
            if not run:
                raise ValueError("missing_recommendation")
            generated = datetime.fromisoformat(run["generated_at"])
            if generated.tzinfo is None:
                generated = pacific.localize(generated)
            entered = timestamp(t["entry_time"])
            if generated > entered:
                raise ValueError("recommendation_after_entry")
            bars = bars_by_day.get(t["trade_date"], {}).get(t["symbol"], [])
            regular = []
            for b in bars:
                dt = timestamp(b["t"]).astimezone(eastern)
                if dt.date().isoformat() == t["trade_date"] and (9, 30) <= (dt.hour, dt.minute) < (16, 0):
                    regular.append(b)
            regular.sort(key=lambda b: b["t"])
            if not regular:
                raise ValueError("missing_intraday_bars")
            last_local = timestamp(regular[-1]["t"]).astimezone(eastern)
            if (last_local.hour, last_local.minute) < (15, 57):
                raise ValueError("early_close_or_missing_close_bars")
            after_entry = [b for b in regular if timestamp(b["t"]) >= entered]
            if not after_entry or timestamp(after_entry[0]["t"]) > entered + timedelta(minutes=2):
                raise ValueError("missing_entry_bars")
            # Require data through the saved mark, rather than closing at a stale
            # last quote and mistaking absent data for improved performance.
            if t.get("mark_time") and timestamp(regular[-1]["t"]) < timestamp(t["mark_time"]) - timedelta(minutes=2):
                raise ValueError("incomplete_session")
            results = {p: replay_exit(t, regular, p, args.cost_bps) for p in ("hold", "bracket")}
            for name, stop_pct, target_pct in (("stop_1pct_target_2pct", .01, .02), ("stop_2pct_target_3pct", .02, .03)):
                adjusted = {**t, "stop_loss": t["entry_price"] * (1 - stop_pct),
                            "exit_target": t["entry_price"] * (1 + target_pct)}
                results[name] = replay_exit(adjusted, regular, "bracket", args.cost_bps)
            for p, r in results.items():
                scenarios[p].append(r)
        except (ValueError, TypeError) as exc:
            report["excluded"].append({"id": t["id"], "symbol": t["symbol"], "reason": str(exc)})
    for name, rows in scenarios.items():
        accepted, rejected = capital_filter(rows, args.capital)
        report["scenarios"][name] = {"metrics": metrics(accepted), "capital_rejections": rejected, "trades": accepted}
        report["scenarios"][name]["calendar_segments"] = {
            "May": metrics([r for r in accepted if r["trade_date"] < "2026-06-01"]),
            "June_July": metrics([r for r in accepted if r["trade_date"] >= "2026-06-01"]),
        }
    report["exclusion_counts"] = dict(Counter(r["reason"] for r in report["excluded"]))
    report["entry_path_diagnostics"] = {
        "basis": "Post-entry prices through session close for all replay-eligible entries before capital filtering",
        "by_horizon_and_entry_source": summarize_entry_paths(scenarios["hold"]),
    }
    report["market_data"] = {
        "provider": "Alpaca historical minute bars", "adjustment": "raw",
        "feeds": sorted({json.loads(p.read_text())["feed"] for p in args.cache.glob("*.json")}),
        "limitations": "Bar data does not model order book liquidity or human alert latency. Legacy dip entries cannot be reliably separated from backfills.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("excluded", "scenarios")}, indent=2))
    print(json.dumps({k: v["metrics"] for k, v in report["scenarios"].items()}, indent=2))
    print("Report:", args.output)


if __name__ == "__main__":
    main()
