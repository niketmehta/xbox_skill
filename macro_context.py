"""Read-only, dated macro observations from FRED's public CSV download.

These are latest revised observations, not historical publication vintages.
They must not be treated as point-in-time backtest inputs or trade signals.
"""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from io import StringIO
import math

import pandas as pd
import requests


class MacroContextProvider:
    CSV_URL = 'https://fred.stlouisfed.org/graph/fredgraph.csv'
    SERIES = {
        'DFF': ('Effective federal funds rate (policy-rate proxy)', 'percent', 10),
        'DGS2': ('2-year Treasury constant maturity yield', 'percent', 10),
        'DGS10': ('10-year Treasury constant maturity yield', 'percent', 10),
        'CPIAUCSL': ('Consumer price index, all items, seasonally adjusted',
                    'index 1982-1984=100', 75),
        'UNRATE': ('Civilian unemployment rate, seasonally adjusted', 'percent', 75),
    }
    BASIS = ('Latest revised FRED observations; publication times and historical '
             'vintages are unavailable. Context for live review only, not '
             'point-in-time backtest data.')

    def __init__(self, config=None, session=None, clock=None):
        self.config = config
        self._session = session
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._cache = None
        self._cache_time = None

    def _now(self):
        value = self._clock()
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def _empty_series(self, series_id, reason, fetched_at):
        name, unit, max_age = self.SERIES[series_id]
        return {
            'series_id': series_id, 'name': name, 'value': None,
            'observed_at': None, 'previous_value': None,
            'previous_observed_at': None, 'change': None, 'unit': unit,
            'source': 'FRED',
            'source_url': f'https://fred.stlouisfed.org/series/{series_id}',
            'download_url': f'{self.CSV_URL}?id={series_id}',
            'fetched_at': fetched_at, 'data_status': 'unavailable',
            'is_stale': False, 'max_age_days': max_age, 'reason': reason,
            'publication_time': None, 'vintage': None,
        }

    def _fetch_series(self, series_id, now):
        """Only the fixed SERIES allowlist can reach the fixed official host."""
        if series_id not in self.SERIES:
            raise ValueError('Unsupported FRED series')
        result = self._empty_series(series_id, None, now.isoformat())
        if self._session is None:
            self._session = requests.Session()
        response = self._session.get(
            self.CSV_URL,
            params={'id': series_id,
                    'cosd': (now.date() - timedelta(days=800)).isoformat(),
                    'coed': now.date().isoformat()},
            timeout=5,
        )
        response.raise_for_status()
        frame = pd.read_csv(StringIO(response.text), keep_default_na=False)
        date_column = next((c for c in ('observation_date', 'DATE')
                            if c in frame.columns), None)
        if date_column is None or series_id not in frame.columns:
            raise ValueError('Unexpected FRED CSV columns')
        observations = {}
        for date_text, value_text in zip(frame[date_column], frame[series_id]):
            if str(value_text).strip() in ('', '.'):
                continue  # Official missing-observation markers, e.g. holidays.
            stamp = pd.Timestamp(date_text)
            if pd.isna(stamp):
                raise ValueError('Invalid FRED observation date')
            day = stamp.date()
            value = float(value_text)
            if not math.isfinite(value):
                raise ValueError('Non-finite FRED observation')
            if day > now.date():
                raise ValueError('Future-dated FRED observation')
            if series_id in ('CPIAUCSL', 'UNRATE', 'DFF') and value < 0:
                raise ValueError('Invalid negative FRED observation')
            if series_id == 'CPIAUCSL' and value == 0:
                raise ValueError('Invalid zero CPI index')
            if day in observations:
                raise ValueError('Duplicate FRED observation date')
            observations[day] = value
        if not observations:
            raise ValueError('No usable FRED observations')
        ordered = sorted(observations.items())
        day, value = ordered[-1]
        result['observed_at'] = day.isoformat()
        result['age_days'] = (now.date() - day).days
        if result['age_days'] > result['max_age_days']:
            result.update(data_status='stale', is_stale=True,
                          reason='Latest observation exceeds freshness limit',
                          last_known_value=value)
            return result
        result.update(value=value, data_status='available', reason=None)
        if len(ordered) > 1:
            previous_day, previous_value = ordered[-2]
            result.update(previous_value=previous_value,
                          previous_observed_at=previous_day.isoformat(),
                          change=value - previous_value)
        if series_id == 'DFF':
            result['interpretation'] = ('Effective rate proxy; this is not the '
                                        'announced FOMC target range or a policy decision.')
        if series_id == 'CPIAUCSL':
            def year_over_year(at_day, at_value):
                base = observations.get(at_day.replace(year=at_day.year - 1))
                return (at_value / base - 1) * 100 if base and base > 0 else None

            result['year_over_year_pct'] = year_over_year(day, value)
            result['previous_year_over_year_pct'] = (
                year_over_year(*ordered[-2]) if len(ordered) > 1 else None)
        return result

    def get_context(self):
        now = self._now()
        enabled = bool(getattr(self.config, 'MACRO_CONTEXT_ENABLED', False))
        base = {
            'enabled': enabled, 'data_status': 'disabled', 'series': {},
            'as_of': None, 'fetched_at': None, 'basis': self.BASIS,
            'point_in_time': False, 'affects_strategy': False,
            'usage': 'Read-only context; no automatic strategy or risk-budget changes',
        }
        if not enabled:
            base['reason'] = 'Macro context is disabled'
            return base
        ttl = max(0, float(getattr(self.config, 'MACRO_CONTEXT_CACHE_SECONDS', 3600)))
        if self._cache is not None and self._cache_time is not None:
            age = (now - self._cache_time).total_seconds()
            if 0 <= age < ttl and now.date() == self._cache_time.date():
                return deepcopy(self._cache)
        base.update(fetched_at=now.isoformat(), as_of=now.isoformat())
        for series_id in self.SERIES:
            try:
                base['series'][series_id] = self._fetch_series(series_id, now)
            except Exception as error:
                base['series'][series_id] = self._empty_series(
                    series_id, f'{type(error).__name__}: {error}', now.isoformat())
        available = sum(item['data_status'] == 'available'
                        for item in base['series'].values())
        base['data_status'] = ('available' if available == len(self.SERIES)
                               else 'partial' if available else 'unavailable')
        base['reason'] = None if available == len(self.SERIES) else (
            'Some macro observations are unavailable or stale' if available else
            'No fresh macro observations are available')
        self._cache, self._cache_time = deepcopy(base), now
        return base
