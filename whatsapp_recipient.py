"""Fail-closed validation for the trading app's single WhatsApp recipient.

Only a configured E.164 phone number is a destination. Contact aliases,
WhatsApp group/channel/broadcast identifiers and multi-recipient strings are
never expanded or passed to the delivery CLI.
"""

import re


E164_RE = re.compile(r'\+[1-9][0-9]{7,14}', flags=re.ASCII)


def normalize_e164(value):
    """Canonicalize outer ASCII spaces; reject other formatting and controls."""
    if not isinstance(value, str):
        raise ValueError('WhatsApp recipient must be one E.164 phone number')
    canonical = value.strip(' ')
    if not E164_RE.fullmatch(canonical):
        raise ValueError('WhatsApp recipient must be one E.164 phone number; groups and multiple recipients are blocked')
    return canonical


def validate_single_recipient(configured_target, allowed_targets, requested_target=None):
    """Return the pinned recipient only when configuration and request agree.

    An empty allowlist never means unrestricted access. Multiple configured
    entries, including duplicate entries, are invalid. A caller may repeat the
    configured recipient but cannot override it with another destination.
    """
    pinned = normalize_e164(configured_target)
    if not isinstance(allowed_targets, (list, tuple, set, frozenset)) or len(allowed_targets) != 1:
        raise ValueError('OPENCLAW_ALLOWED_TARGETS must explicitly contain exactly the configured recipient')
    allowed = normalize_e164(next(iter(allowed_targets)))
    if allowed != pinned:
        raise ValueError('WhatsApp allowlist must match the configured recipient')
    requested = pinned if requested_target is None else normalize_e164(requested_target)
    if requested != pinned:
        raise ValueError('WhatsApp destination is pinned to the configured recipient; overrides are blocked')
    return pinned
