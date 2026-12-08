"""Evaluate recorded intraday sessions or the council's weekly recommendations."""

import argparse
from datetime import date
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from intraday_evaluation import evaluate_recorded_sessions
from intraday_paper import PAPER_DB
from weekly_evaluation import evaluate_weekly


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strategy", choices=("intraday", "weekly"))
    parser.add_argument("--db", type=Path, help="Source database, opened read-only.")
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat)
    parser.add_argument("--holdout-start", type=date.fromisoformat,
                        help="Split recorded intraday scans into earlier and holdout sessions.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.start and args.end and args.start > args.end:
        parser.error("--start must be on or before --end")
    if args.strategy == "weekly" and args.holdout_start:
        parser.error("--holdout-start applies to intraday research")
    db = args.db or ROOT / (PAPER_DB if args.strategy == "intraday" else "trading_data.db")
    if not db.is_file():
        print(f"No saved research database at {db}")
        return 1
    if args.strategy == "intraday":
        report = evaluate_recorded_sessions(
            db, args.start.isoformat() if args.start else None, args.end.isoformat() if args.end else None,
            args.holdout_start.isoformat() if args.holdout_start else None,
        )
    else:
        report = evaluate_weekly(db, args.start or date.min, args.end or date.today())
    rendered = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"Report saved to {args.output}")
        summary = report.get("segments") or {
            arm: values["metrics"] for arm, values in report.get("portfolios", {}).items()
        }
        print(json.dumps({"status": report["status"], "summary": summary}, indent=2))
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
