"""Shared, deterministic presentation of trade levels and planning windows.

Scores describe reward/risk magnitude only. A distant, unlikely target can earn
a high score; the score is not a probability of profit or a safety rating.
Timeframes describe the strategy's intended review window, not a prediction
that a target will be reached or an instruction to sell when time runs out.
"""

import math


RISK_REWARD_SCALE = {
    'minimum': 1,
    'maximum': 10,
    'formula': 'floor(2 x reward/risk), bounded to 1-10',
    'highest_score_at_ratio': 5.0,
    'meaning': 'Reward/risk magnitude, not probability or safety',
}


def _positive_number(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def reward_risk_ratio(entry, stop, target):
    """Directional planned reward / planned loss, matching legacy 2dp ratios."""
    entry, stop, target = [_positive_number(value) for value in (entry, stop, target)]
    if entry is None or stop is None or target is None:
        return 0.0
    if stop < entry < target:
        risk, reward = entry - stop, target - entry
    elif target < entry < stop:
        risk, reward = stop - entry, entry - target
    else:
        return 0.0
    ratio = reward / risk
    return round(ratio, 2) if math.isfinite(ratio) else 0.0


def reward_risk_score(ratio):
    """Fixed half-R steps: 1R=2, 2R=4, 2.5R=5, and 5R or more=10.

    Valid positive ratios below 1R map to 1. Invalid or unavailable levels have
    no score, rather than falsely suggesting that their risk is merely low.
    """
    ratio = _positive_number(ratio)
    if ratio is None:
        return None
    # Clamp before multiplication so extremely large finite inputs cannot
    # overflow while being converted to an integer.
    return min(10, max(1, math.floor(2 * min(ratio, 5))))


def format_reward_risk(ratio):
    score = reward_risk_score(ratio)
    if score is None:
        return 'R/R N/A'
    return f'R/R {score}/10 (reward/risk {float(ratio):.2f}x)'


def target_timeframe(horizon='WEEK'):
    """Return a planning estimate with an explicit non-expiry review point."""
    horizon = str(horizon or 'WEEK').upper()
    horizon = horizon if horizon in {'WEEK', 'MONTH'} else 'WEEK'
    minimum, maximum = (15, 45) if horizon == 'MONTH' else (3, 10)
    return {
        'horizon': horizon,
        'min_trading_days': minimum,
        'max_trading_days': maximum,
        'review_after_sessions': maximum,
        'reference': 'entry',
        'label': f'{minimum}-{maximum} trading sessions (planning estimate)',
        'basis': 'Strategy planning window; not a calibrated target-hit forecast',
        'exit_on_expiry': False,
    }


def format_target_timeframe(horizon_or_dict='WEEK'):
    if isinstance(horizon_or_dict, dict):
        # Only render a supplied label when it is actually present. Older
        # saved recommendation payloads can be enriched from their horizon.
        return str(horizon_or_dict.get('label') or target_timeframe(
            horizon_or_dict.get('horizon', 'WEEK'))['label'])
    return target_timeframe(horizon_or_dict)['label']


def trade_presentation(entry, stop, target, horizon='WEEK', atr=None):
    """Presentation metadata without modifying price levels or trade gates.

    ``atr`` is accepted for caller compatibility. We intentionally do not turn
    ATR into a target-hit forecast without an independently validated model.
    """
    ratio = reward_risk_ratio(entry, stop, target)
    return {
        'risk_reward': ratio,
        'risk_reward_score': reward_risk_score(ratio),
        'risk_reward_label': format_reward_risk(ratio),
        'risk_reward_scale': dict(RISK_REWARD_SCALE),
        'target_timeframe': target_timeframe(horizon),
    }
