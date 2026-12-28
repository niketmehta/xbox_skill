"""Source-documented entry checks for the separate dividend paper portfolio.

This module does not fetch company data or certify a company as safe. A reviewed
issuer/SEC document and explicitly comparable numbers must be supplied. Missing
evidence never becomes a zero, a pass, or a sell order. The thresholds below are
conservative review rules, not calibrated predictions of future dividends.

``record_review(symbol, review)`` accepts this schema (sections may be omitted;
omitted required evidence produces UNKNOWN):

    period_start, period_end: ISO dates for the financial statement period
    published_at, reviewed_at: timezone-aware ISO timestamps
    source_url: HTTPS issuer or SEC report URL
    coverage: {method: fcf|affo|nii, numerator, regular_dividends,
               unit: USD|USD_per_share, period_start, period_end}
    debt: {metric: net_debt_to_ebitda|debt_to_equity|
                   net_debt_to_annualized_pro_forma_adjusted_ebitdare, value, as_of}
    valuation: {acceptable: bool, basis, observed_at, source_url}
    dividend_history: {cut_or_suspension: bool, lookback_start, lookback_end,
                       reviewed_at, source_url}

Coverage's two values must have the same unit and stated period. FCF means cash
from operations less capital expenditure; AFFO and NII must be the issuer's
common-share measure, with regular common cash dividends on the same basis.
Valuation is a sourced human review, not a fabricated P/E or fair-value model.
``cut_or_suspension`` refers to the supplied approximately one-year lookback.
No default reviews are seeded from dividend rates alone.
"""

from contextlib import closing
from copy import deepcopy
from datetime import date, datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from urllib.parse import urlsplit

from config import Config
from dividend_portfolio import REVIEWED_CANDIDATES as CANDIDATES, ISSUER_DOMAINS


UTC = timezone.utc
REIT_BDC = frozenset({'O', 'ADC', 'MAIN', 'ARCC'})
_TOP_FIELDS = {'period_start', 'period_end', 'published_at', 'reviewed_at',
               'source_url', 'coverage', 'debt', 'valuation', 'dividend_history'}
_SECTION_FIELDS = {
    'coverage': {'method', 'numerator', 'regular_dividends', 'unit', 'period_start', 'period_end'},
    'debt': {'metric', 'value', 'as_of'},
    'valuation': {'acceptable', 'basis', 'observed_at', 'source_url'},
    'dividend_history': {'cut_or_suspension', 'lookback_start', 'lookback_end',
                         'reviewed_at', 'source_url'},
}


def _number(value):
    if isinstance(value, bool):
        raise ValueError('A finite numeric value is required')
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('A finite numeric value is required') from error
    if not math.isfinite(number):
        raise ValueError('A finite numeric value is required')
    return number


def _stamp(value):
    try:
        stamp = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace('Z', '+00:00'))
        if stamp.tzinfo is None or stamp.utcoffset() is None:
            raise ValueError('Timestamp requires a timezone')
        return stamp.astimezone(UTC)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('A valid timezone-aware timestamp is required') from error


def _day(value):
    if isinstance(value, datetime):
        raise ValueError('Financial periods require ISO dates, not timestamps')
    try:
        return value if isinstance(value, date) else date.fromisoformat(str(value))
    except (TypeError, ValueError) as error:
        raise ValueError('A valid ISO financial-period date is required') from error


def _source(symbol, value):
    if not isinstance(value, str) or any(ord(char) <= 32 for char in value):
        raise ValueError('A sourced issuer or SEC HTTPS report URL is required')
    try:
        parsed = urlsplit(value)
        host = (parsed.hostname or '').lower()
        domain = ISSUER_DOMAINS[symbol]
        allowed = any(host == item or host.endswith('.' + item) for item in (domain, 'sec.gov'))
        valid = (parsed.scheme == 'https' and allowed and not parsed.username
                 and not parsed.password and parsed.port in (None, 443)
                 and parsed.path not in ('', '/'))
    except ValueError as error:
        raise ValueError('A sourced issuer or SEC HTTPS report URL is required') from error
    if not valid:
        raise ValueError('Source must be this issuer or SEC, using an HTTPS report URL')
    return value


def _symbol(symbol):
    symbol = str(symbol or '').strip().upper()
    if symbol not in CANDIDATES:
        raise ValueError('Symbol is outside the reviewed dividend candidate list')
    return symbol


class DividendSafetyStore:
    """Append-only reviews, entry eligibility and REIT/BDC concentration checks."""

    def __init__(self, db_path, config=None):
        self.db_path = Path(db_path)
        self.config = config if config is not None else Config()
        self.policy = {
            'minimum_coverage': _number(getattr(self.config, 'DIVIDEND_MIN_COVERAGE', 1.2)),
            'max_corporate_net_debt_ebitda': _number(getattr(self.config, 'DIVIDEND_MAX_CORPORATE_LEVERAGE', 4)),
            'max_reit_net_debt_ebitda': _number(getattr(self.config, 'DIVIDEND_MAX_REIT_LEVERAGE', 6)),
            'max_bdc_debt_equity': _number(getattr(self.config, 'DIVIDEND_MAX_BDC_LEVERAGE', 1.25)),
            'max_financial_age_days': _number(getattr(self.config, 'DIVIDEND_FINANCIAL_MAX_AGE_DAYS', 180)),
            'max_review_age_days': _number(getattr(self.config, 'DIVIDEND_SAFETY_REVIEW_MAX_AGE_DAYS', 30)),
            'max_reit_bdc_weight': _number(getattr(self.config, 'DIVIDEND_COMBINED_REIT_BDC_CAP_PCT',
                                                  getattr(self.config, 'DIVIDEND_REIT_BDC_MAX_PCT', .40))),
        }
        if self.policy['minimum_coverage'] < 1 or any(value <= 0 for value in self.policy.values()):
            raise ValueError('Dividend safety thresholds must be positive; coverage must be at least one')
        if not self.policy['max_reit_bdc_weight'] <= 1:
            raise ValueError('REIT/BDC weight cap must not exceed 100%')
        with closing(sqlite3.connect(self.db_path, timeout=30)) as conn, conn:
            conn.execute('''CREATE TABLE IF NOT EXISTS dividend_safety_reviews (
                id INTEGER PRIMARY KEY, symbol TEXT NOT NULL, recorded_at TEXT NOT NULL,
                review_json TEXT NOT NULL, fingerprint TEXT NOT NULL,
                UNIQUE(symbol,fingerprint))''')

    @staticmethod
    def expected_method(symbol):
        sector = CANDIDATES[_symbol(symbol)]
        return 'affo' if sector == 'REIT' else 'nii' if sector == 'BDC' else 'fcf'

    @staticmethod
    def expected_debt_metric(symbol):
        sector = CANDIDATES[_symbol(symbol)]
        if sector == 'REIT':
            return 'net_debt_to_annualized_pro_forma_adjusted_ebitdare'
        return 'debt_to_equity' if sector == 'BDC' else 'net_debt_to_ebitda'

    def _normalize(self, symbol, review, now):
        if not isinstance(review, dict) or set(review) - _TOP_FIELDS:
            raise ValueError('Review must be an object using the documented evidence fields')
        result = deepcopy(review)
        for section, fields in _SECTION_FIELDS.items():
            if section not in result:
                continue
            if not isinstance(result[section], dict) or set(result[section]) - fields:
                raise ValueError(section + ' must use the documented evidence fields')
        for container in (result, result.get('valuation', {}), result.get('dividend_history', {})):
            for key in ('published_at', 'reviewed_at', 'observed_at'):
                if key in container:
                    stamp = _stamp(container[key])
                    if stamp > now:
                        raise ValueError('Evidence cannot be published, observed or reviewed in the future')
                    container[key] = stamp.isoformat()
            if 'source_url' in container:
                container['source_url'] = _source(symbol, container['source_url'])
        for container in (result, result.get('coverage', {}), result.get('debt', {}),
                          result.get('dividend_history', {})):
            for key in ('period_start', 'period_end', 'as_of', 'lookback_start', 'lookback_end'):
                if key in container:
                    day = _day(container[key])
                    if day > now.date():
                        raise ValueError('Financial and history evidence cannot use future dates')
                    container[key] = day.isoformat()
            for first, last in (('period_start', 'period_end'), ('lookback_start', 'lookback_end')):
                if first in container and last in container and container[first] > container[last]:
                    raise ValueError('Evidence period begins after it ends')
        if all(key in result for key in ('period_end', 'published_at')):
            if _day(result['period_end']) > _stamp(result['published_at']).date():
                raise ValueError('Financial results cannot precede the financial-period end')
        if all(key in result for key in ('published_at', 'reviewed_at')):
            if _stamp(result['reviewed_at']) < _stamp(result['published_at']):
                raise ValueError('Evidence review cannot precede its publication')
        coverage = result.get('coverage', {})
        for key in ('numerator', 'regular_dividends'):
            if key in coverage:
                coverage[key] = _number(coverage[key])
        if coverage.get('regular_dividends', 0) < 0:
            raise ValueError('Regular common dividends cannot be negative')
        if 'value' in result.get('debt', {}):
            result['debt']['value'] = _number(result['debt']['value'])
        for section, key in (('valuation', 'acceptable'), ('dividend_history', 'cut_or_suspension')):
            if key in result.get(section, {}) and not isinstance(result[section][key], bool):
                raise ValueError(section + '.' + key + ' requires a boolean observation')
        return result

    def record_review(self, symbol, review, now=None):
        """Append supplied evidence, rejecting malformed/future data; never trade."""
        symbol, now = _symbol(symbol), _stamp(now or datetime.now(UTC))
        review = self._normalize(symbol, review, now)
        text = json.dumps(review, sort_keys=True, allow_nan=False, separators=(',', ':'))
        digest = hashlib.sha256(text.encode()).hexdigest()
        with closing(sqlite3.connect(self.db_path, timeout=30)) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            latest = conn.execute('SELECT recorded_at FROM dividend_safety_reviews WHERE symbol=? '
                                  'ORDER BY recorded_at DESC,id DESC LIMIT 1', (symbol,)).fetchone()
            if latest and now < _stamp(latest[0]):
                raise ValueError('Safety reviews cannot be backdated over recorded evidence')
            conn.execute('INSERT OR IGNORE INTO dividend_safety_reviews(symbol,recorded_at,review_json,fingerprint) '
                         'VALUES(?,?,?,?)', (symbol, now.isoformat(), text, digest))
        return self.evaluate(symbol, now=now)

    def evaluate(self, symbol, now=None):
        """Only complete, current reviews can PASS. Unknown data causes no sale."""
        symbol, now = _symbol(symbol), _stamp(now or datetime.now(UTC))
        base = {'symbol': symbol, 'status': 'UNKNOWN', 'eligible': False, 'review_id': None,
                'reasons': [], 'metrics': {}, 'evidence': {}, 'policy': dict(self.policy),
                'review_required': True, 'automatic_sell': False,
                'basis': 'Supplied source-reviewed evidence; no automatic news or financial-statement feed'}
        with closing(sqlite3.connect(self.db_path, timeout=30)) as conn:
            row = conn.execute('SELECT id,recorded_at,review_json FROM dividend_safety_reviews '
                               'WHERE symbol=? AND recorded_at<=? ORDER BY recorded_at DESC,id DESC LIMIT 1',
                               (symbol, now.isoformat())).fetchone()
        if row is None:
            base['reasons'] = ['No sourced dividend-safety review is available; new entry blocked']
            return base
        review = json.loads(row[2])
        base.update(review_id=row[0], recorded_at=row[1], evidence=deepcopy(review))
        unknown, concerns, blocked = [], [], []
        metrics = base['metrics']

        def complete(section, fields, label):
            missing = sorted(set(fields) - set(section))
            if missing:
                unknown.append(label + ' missing: ' + ', '.join(missing))
            return not missing

        financial_valid = complete(review, ('period_start', 'period_end', 'published_at', 'reviewed_at', 'source_url'),
                                   'Financial evidence')
        if financial_valid:
            financial_age = (now.date() - _day(review['period_end'])).days
            review_age = (now - _stamp(review['reviewed_at'])).total_seconds() / 86400
            metrics.update(financial_age_days=financial_age, review_age_days=round(review_age, 2))
            if financial_age > self.policy['max_financial_age_days']:
                unknown.append('Financial period is too old for a new entry')
                financial_valid = False
            if review_age > self.policy['max_review_age_days']:
                unknown.append('Dividend-safety review is stale')
                financial_valid = False

        coverage = review.get('coverage', {})
        if complete(coverage, _SECTION_FIELDS['coverage'], 'Payout coverage'):
            expected = self.expected_method(symbol)
            metrics['coverage_method'] = coverage['method']
            if coverage['method'] != expected:
                unknown.append(f'Payout coverage needs {expected.upper()} for this business type')
            elif coverage['unit'] not in {'USD', 'USD_per_share'}:
                unknown.append('Payout coverage unit must be the same USD or USD-per-share basis for both values')
            elif not financial_valid or any(coverage.get(key) != review.get(key) for key in ('period_start', 'period_end')):
                unknown.append('Funding and regular dividends need the same current financial period')
            elif coverage['regular_dividends'] == 0:
                unknown.append('No positive regular-dividend denominator establishes payout coverage')
            else:
                ratio = coverage['numerator'] / coverage['regular_dividends']
                metrics['coverage_ratio'] = round(ratio, 6)
                if ratio < 1:
                    blocked.append('Regular dividends exceed the measured funding; new entry blocked')
                elif ratio < self.policy['minimum_coverage']:
                    concerns.append('Payout coverage has insufficient headroom for a new entry')

        debt = review.get('debt', {})
        if complete(debt, _SECTION_FIELDS['debt'], 'Debt review'):
            bdc, reit = CANDIDATES[symbol] == 'BDC', CANDIDATES[symbol] == 'REIT'
            expected = self.expected_debt_metric(symbol)
            limit = self.policy['max_bdc_debt_equity' if bdc else 'max_reit_net_debt_ebitda' if reit
                                else 'max_corporate_net_debt_ebitda']
            metrics.update(debt_metric=debt['metric'], debt_value=debt['value'], debt_limit=limit)
            if debt['metric'] != expected or debt['as_of'] != review.get('period_end') or not financial_valid:
                unknown.append('Debt needs the correct business-specific metric and current financial-period date')
            elif debt['value'] < 0:
                concerns.append('Negative leverage needs a separate net-cash or negative-earnings review')
            elif debt['value'] > limit:
                concerns.append('Debt exceeds this business type\'s review limit')

        valuation = review.get('valuation', {})
        if complete(valuation, _SECTION_FIELDS['valuation'], 'Valuation review'):
            age = (now - _stamp(valuation['observed_at'])).total_seconds() / 86400
            metrics['valuation_age_days'] = round(age, 2)
            if not isinstance(valuation['basis'], str) or not valuation['basis'].strip():
                unknown.append('Valuation review lacks an explanation')
            elif age > self.policy['max_review_age_days']:
                unknown.append('Valuation review is stale')
            elif not valuation['acceptable']:
                concerns.append('Sourced valuation review does not approve a new entry')

        history = review.get('dividend_history', {})
        if complete(history, _SECTION_FIELDS['dividend_history'], 'Dividend history'):
            days = (_day(history['lookback_end']) - _day(history['lookback_start'])).days
            age = (now - _stamp(history['reviewed_at'])).total_seconds() / 86400
            end_age = (now.date() - _day(history['lookback_end'])).days
            metrics['dividend_history_days'] = days
            if (not 365 <= days <= 400 or age > self.policy['max_review_age_days']
                    or end_age > self.policy['max_review_age_days']
                    or _day(history['lookback_end']) > _stamp(history['reviewed_at']).date()):
                unknown.append('Dividend history needs a current, sourced approximately one-year review')
            elif history['cut_or_suspension']:
                blocked.append('A recent dividend cut or suspension requires review; new entry blocked')

        base['status'] = 'BLOCKED' if blocked else 'UNKNOWN' if unknown else 'REVIEW' if concerns else 'PASS'
        base['evidence_complete'] = not unknown
        base['eligible'] = base['status'] == 'PASS'
        base['review_required'] = not base['eligible']
        base['reasons'] = blocked + unknown + concerns
        if base['eligible']:
            base['reasons'] = ['Current supplied coverage, debt, dividend-history and valuation reviews pass the entry policy']
        return base

    def rotation_comparison(self, from_symbol, to_symbol, now=None):
        """Compare current, same-method evidence; unknown is never a weak holding.

        These margins are provisional turnover controls, not return forecasts.
        Income and transaction-cost tests are applied separately by the ledger.
        """
        old, new = self.evaluate(from_symbol, now), self.evaluate(to_symbol, now)
        result = {'eligible': False, 'from_review_id': old.get('review_id'),
                  'to_review_id': new.get('review_id'), 'from_status': old['status'],
                  'to_review_recorded_at': new.get('recorded_at'),
                  'to_status': new['status'], 'from_metrics': old['metrics'],
                  'to_metrics': new['metrics'], 'reason': 'Current comparable financial evidence is required'}
        if (not new['eligible'] or old['status'] not in {'PASS', 'BLOCKED'}
                or not old.get('evidence_complete', False)):
            return result
        evidence, metrics = old['evidence'], old['metrics']
        # BLOCKED takes precedence over UNKNOWN in the entry check. Explicitly
        # demand every field and freshness measure before an automatic sale.
        if (any(not fields.issubset(evidence.get(section, {})) for section, fields in _SECTION_FIELDS.items())
                or not {'period_start', 'period_end', 'published_at', 'reviewed_at', 'source_url'}.issubset(evidence)
                or metrics.get('financial_age_days', float('inf')) > self.policy['max_financial_age_days']
                or metrics.get('review_age_days', float('inf')) > self.policy['max_review_age_days']
                or metrics.get('valuation_age_days', float('inf')) > self.policy['max_review_age_days']
                or not 365 <= metrics.get('dividend_history_days', 0) <= 400):
            return result
        history = evidence['dividend_history']
        current = _stamp(now or datetime.now(UTC))
        if ((current - _stamp(history['reviewed_at'])).total_seconds() / 86400 > self.policy['max_review_age_days']
                or (current.date() - _day(history['lookback_end'])).days > self.policy['max_review_age_days']):
            return result
        newer = new['metrics']
        if (metrics.get('coverage_method') != newer.get('coverage_method')
                or metrics.get('debt_metric') != newer.get('debt_metric')
                or not {'coverage_ratio', 'debt_value'}.issubset(metrics)):
            return result
        if old['status'] == 'BLOCKED':
            if metrics['coverage_ratio'] >= 1 and not history['cut_or_suspension']:
                return result
            result.update(eligible=True, reason='Verified current payout deterioration replaced by passing income evidence',
                          safety_exit=True)
            return result
        if any(evidence.get(key) != new['evidence'].get(key) for key in ('period_start', 'period_end')):
            result['reason'] = 'Voluntary rotation needs coverage and debt from matching financial periods'
            return result
        gap = _number(getattr(self.config, 'DIVIDEND_ROTATION_MIN_COVERAGE_IMPROVEMENT', .25))
        if gap < .25:
            raise ValueError('Dividend rotation coverage improvement must be at least 0.25')
        if (newer['coverage_ratio'] >= metrics['coverage_ratio'] + gap
                and newer['debt_value'] <= metrics['debt_value']):
            result.update(eligible=True, safety_exit=False,
                          reason='Stronger verified payout coverage, no higher same-method leverage and approved valuation')
        return result

    def allocation_check(self, symbol, positions, proposed_notional, equity):
        """Check combined REIT/BDC exposure; no order, rebalance or ledger write."""
        symbol = _symbol(symbol)
        proposed, equity = _number(proposed_notional), _number(equity)
        if proposed <= 0 or equity <= 0 or not isinstance(positions, (list, tuple)):
            raise ValueError('A positive proposed notional, equity and position list are required')
        current = 0.0
        for position in positions:
            if not isinstance(position, dict) or position.get('symbol') not in CANDIDATES:
                return {'eligible': False, 'status': 'UNKNOWN', 'reasons': ['Position exposure cannot be verified']}
            if position['symbol'] in REIT_BDC:
                try:
                    value = _number(position.get('market_value'))
                    if value < 0:
                        raise ValueError('Invalid long-only market value')
                except ValueError:
                    return {'eligible': False, 'status': 'UNKNOWN', 'reasons': ['REIT/BDC market value is unavailable']}
                current += value
        after = current + (proposed if symbol in REIT_BDC else 0)
        cap = self.policy['max_reit_bdc_weight']
        eligible = symbol not in REIT_BDC or after <= equity * cap + 1e-8
        return {'eligible': eligible, 'status': 'PASS' if eligible else 'BLOCKED',
                'reasons': ['Combined REIT/BDC exposure is within the entry cap'] if eligible else
                           ['New entry would exceed the combined REIT/BDC concentration cap'],
                'current_reit_bdc_value': current, 'proposed_reit_bdc_value': after,
                'proposed_reit_bdc_weight': after / equity, 'max_reit_bdc_weight': cap}
