"""Point-in-time rules for three independently scored paper portfolios."""

from dataclasses import dataclass
from math import isfinite
from statistics import median


OPENING_RANGE = "opening_range"
VWAP_RECLAIM = "vwap_reclaim"
BASELINE = "breakout_baseline"
ARMS = (OPENING_RANGE, VWAP_RECLAIM, BASELINE)
SECTOR_BENCHMARKS = {
    "Mega-cap Technology": "XLK", "Technology": "XLK", "Enterprise Software": "IGV",
    "Semiconductors": "SMH", "Semiconductor Equipment": "SMH", "Memory": "SMH",
    "Storage": "XLK", "AI Infrastructure": "XLK", "Consumer Internet": "XLC",
    "Communication Services": "XLC", "Healthcare": "XLV", "Health Care": "XLV",
    "Financials": "XLF", "Financial Services": "XLF", "Payments": "XLF",
    "Energy": "XLE", "Consumer Staples": "XLP", "Consumer Defensive": "XLP",
    "Industrials": "XLI", "Consumer Cyclical": "XLY", "Basic Materials": "XLB",
    "Utilities": "XLU", "Real Estate": "XLRE",
}
BENCHMARKS = frozenset({"SPY", *SECTOR_BENCHMARKS.values()})


@dataclass(frozen=True)
class Rules:
    opening_minutes: int = 15
    last_entry_minutes: int = 45
    max_bar_age_seconds: int = 180
    max_quote_age_seconds: int = 180
    signal_lookback_seconds: int = 180
    max_spread_bps: float = 35
    min_relative_volume: float = 1.3
    max_extension_pct: float = 0.65
    min_stop_pct: float = 0.25
    max_stop_pct: float = 1.5
    max_hold_minutes: int = 75
    reward_risk: float = 1.8
    max_signals_per_scan: int = 3
    min_session_dollar_volume: float = 250000


def valid_number(value):
    return isinstance(value, (int, float)) and isfinite(value)


def cumulative_reference(buckets, minutes):
    """Median same-time cumulative volume across prior comparable sessions."""
    if minutes <= 0:
        return None
    observations = [
        sum(session.get(offset, 0) for offset in range(0, minutes, 5))
        for session in buckets
        if any(offset in session for offset in range(max(0, minutes - 15), minutes, 5))
    ]
    positive = [value for value in observations if value > 0]
    return median(positive) if len(positive) >= 3 else None


def market_move(bars, previous_close, as_of, max_age):
    if not bars or not previous_close or as_of - (bars[-1]["t"] + 60) > max_age:
        return None
    return (bars[-1]["c"] / previous_close - 1) * 100


def quote_spread(quote, as_of, max_age):
    bid, ask, stamp = (quote or {}).get("bp"), (quote or {}).get("ap"), (quote or {}).get("t")
    if not all(valid_number(value) for value in (bid, ask, stamp)):
        return None
    if not 0 < bid <= ask or not 0 <= as_of - stamp <= max_age:
        return None
    return (ask - bid) / ((bid + ask) / 2) * 10000


def anchored_vwap(bars):
    volume = sum(bar["v"] for bar in bars)
    if volume <= 0:
        return None
    return sum(bar.get("vw", bar["c"]) * bar["v"] for bar in bars) / volume


def evaluate_symbol(symbol, bars, quote, reference, history, benchmark_moves, opens, closes, observed, rules):
    features = {"sector": reference.get("sector"), "prior_close": reference["previous_close"]}
    failures = []
    if not bars:
        failures.append("no_session_bars")
    elif observed - (bars[-1]["t"] + 60) > rules.max_bar_age_seconds:
        failures.append("stale_minute_bar")
    spread = quote_spread(quote, observed, rules.max_quote_age_seconds)
    if spread is None:
        failures.append("missing_or_stale_quote")
    elif spread > rules.max_spread_bps:
        failures.append("wide_spread")
    features["spread_bps"] = spread
    if bars:
        features["bar_at"] = bars[-1]["t"]
        features["price"] = bars[-1]["c"]
        features["gain_pct"] = (bars[-1]["c"] / reference["previous_close"] - 1) * 100
        dollar_volume = sum(bar.get("vw", bar["c"]) * bar["v"] for bar in bars)
        features["session_dollar_volume"] = dollar_volume
        if dollar_volume < rules.min_session_dollar_volume:
            failures.append("low_session_dollar_volume")
    if observed < opens + rules.opening_minutes * 60:
        failures.append("opening_range_forming")
    if observed >= closes - rules.last_entry_minutes * 60:
        failures.append("entry_window_ended")

    features["market_relative_pct"] = None
    features["sector_relative_pct"] = None
    market = benchmark_moves.get("SPY")
    sector = benchmark_moves.get(SECTOR_BENCHMARKS.get(reference.get("sector")))
    if bars and market is not None:
        features["market_relative_pct"] = features["gain_pct"] - market
    if bars and sector is not None:
        features["sector_relative_pct"] = features["gain_pct"] - sector
    if failures:
        return {"symbol": symbol, "features": features, "data_failures": failures, "arms": {
            arm: {"state": "rejected", "reasons": failures} for arm in ARMS
        }}

    price = bars[-1]["c"]
    range_end = opens + rules.opening_minutes * 60
    opening = [b for b in bars if b["t"] < range_end]
    after_range = [b for b in bars if b["t"] >= range_end]
    if len(opening) < max(3, rules.opening_minutes // 2) or not after_range:
        return {"symbol": symbol, "features": features, "data_failures": ["incomplete_opening_range"], "arms": {
            arm: {"state": "rejected", "reasons": ["incomplete_opening_range"]} for arm in ARMS
        }}

    completed_minutes = min((observed - opens) // 300, (bars[-1]["t"] + 60 - opens) // 300) * 5
    expected = cumulative_reference(history, completed_minutes)
    current = sum(bar["v"] for bar in bars if bar["t"] < opens + completed_minutes * 60)
    relative_volume = current / expected if expected else None
    opening_high = max(bar["h"] for bar in opening)
    opening_low = min(bar["l"] for bar in opening)
    vwap = anchored_vwap(bars)
    recent = bars[-6:]
    recent_closes = [bar["c"] for bar in bars[:-1]
                     if bars[-1]["t"] - bar["t"] <= rules.signal_lookback_seconds]
    recent_low = min(bar["l"] for bar in recent)
    features.update({
        "relative_volume": relative_volume, "opening_high": opening_high, "opening_low": opening_low,
        "vwap": vwap, "opening_extension_pct": (price / opening_high - 1) * 100,
    })
    trend_failures = []
    if relative_volume is None:
        trend_failures.append("missing_relative_volume_reference")
    elif relative_volume < rules.min_relative_volume:
        trend_failures.append("low_relative_volume")
    if features["market_relative_pct"] is None:
        trend_failures.append("missing_market_benchmark")
    elif features["market_relative_pct"] <= 0 or features["gain_pct"] <= 0:
        trend_failures.append("weak_market_relative_strength")
    if features["sector_relative_pct"] is not None and features["sector_relative_pct"] < 0:
        trend_failures.append("weak_sector_relative_strength")

    arms = {}
    breakout = price > opening_high and any(close <= opening_high for close in recent_closes)
    price_risk = max(price * rules.min_stop_pct / 100, (opening_high - opening_low) / 2)
    for arm in ARMS:
        reasons = [] if arm == BASELINE else list(trend_failures)
        risk = price_risk
        if arm in (BASELINE, OPENING_RANGE):
            if not breakout:
                reasons.append("no_opening_range_cross")
            if arm == OPENING_RANGE and features["opening_extension_pct"] > rules.max_extension_pct:
                reasons.append("extended_above_breakout")
        else:
            if not (vwap and recent_low <= vwap < price and any(close <= vwap for close in recent_closes)):
                reasons.append("no_vwap_reclaim")
            if not (vwap and any(bar["c"] > vwap for bar in bars[-16:-4])):
                reasons.append("no_prior_strength_before_pullback")
            if vwap and (price / vwap - 1) * 100 > rules.max_extension_pct:
                reasons.append("extended_above_vwap")
            risk = max(price * rules.min_stop_pct / 100, price - recent_low)
        if risk / price * 100 > rules.max_stop_pct:
            reasons.append("setup_stop_too_wide")
        if reasons:
            arms[arm] = {"state": "rejected", "reasons": reasons}
            continue
        score = features["gain_pct"]
        if arm != BASELINE:
            score = (
                min(relative_volume, 5) + features["market_relative_pct"]
                + (features["sector_relative_pct"] or 0) / 2
            )
        arms[arm] = {
            "state": "eligible", "reasons": [], "score": round(score, 6),
            "signal_price": price, "risk_per_share": risk,
            "stop": price - risk, "target": price + risk * rules.reward_risk,
        }
    return {"symbol": symbol, "features": features, "data_failures": [], "arms": arms}


def rank_candidates(rows, limit):
    for arm in ARMS:
        eligible = sorted(
            (row for row in rows if row["arms"][arm]["state"] == "eligible"),
            key=lambda row: (-row["arms"][arm]["score"], row["symbol"]),
        )
        for rank, row in enumerate(eligible, 1):
            decision = row["arms"][arm]
            decision["rank"] = rank
            decision["state"] = "selected" if rank <= limit else "rank_limited"
