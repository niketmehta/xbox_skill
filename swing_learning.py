"""Audited swing-paper learning, independent of reporting and message delivery.

Closed ledger outcomes and dated market observations have separate provenance.
The job never creates orders, assumes intraday fills, or sends notifications.
"""

import hashlib
import json
import math
import sqlite3
import time
import uuid
from contextlib import closing
from datetime import date, datetime, time as dt_time, timezone
from pathlib import Path

import pytz

from config import Config
from council_memory import CouncilLearningMemory


ET = pytz.timezone('America/New_York')
UTC = timezone.utc


def _stamp(value):
    value = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError('timestamp lacks timezone')
    return value.astimezone(UTC)


def _number(value):
    if isinstance(value, bool):
        raise ValueError('invalid number')
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('non-finite number')
    return result


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def paper_score_quality(db_path, now=None):
    """Describe scored forward paper fills without reconstructing old scores.

    A score is usable only when the matching immutable BUY event records its
    contemporaneous research identity. Rates describe already closed paper
    trades; they never validate a threshold or estimate future win probability.
    """
    reported = _stamp(now if now is not None else datetime.now(UTC))

    def metrics():
        return {'forward_trades': 0, 'open_trades': 0, 'closed_trades': 0,
                'unknown_outcome_trades': 0, 'target_exits': 0, 'stop_exits': 0,
                'trend_exits': 0, 'other_exits': 0,
                'observed_target_exit_rate': None, 'net_realized_pnl': None}

    result = {**metrics(), 'status': 'unproven', 'calibrated_probability': False,
              'as_of': reported.isoformat(), 'unknown_score_trades': 0,
              'excluded_future_trades': 0, 'excluded_backfill_trades': 0,
              'exclusion_reasons': {}, 'recorded_confidence_floors': [],
              'confidence_bands': {name: metrics() for name in ('below_30', '30-35', '35-40', '40+')},
              'limitations': [
                  'Descriptive closed-paper outcomes only; not a calibrated probability, optimal-score-floor test, or proof of an investment edge.',
                  'Open trades remain unresolved and are excluded from the observed target-exit rate.',
                  'Target exits are recorded paper exit reasons, not proof of every intraday target touch or an executable brokerage fill.',
                  'Only matching BUY metadata is used; historical scores are never inferred from newer research.',
                  'Net realized P/L includes recorded entry and exit modeled costs; taxes and actual execution differences are excluded.',
              ]}

    def unavailable(reason):
        result.update(status='unavailable', reason=reason, confidence_bands={})
        result.update({key: None for key in metrics()})
        result['unknown_score_trades'] = None
        return result

    try:
        path = Path(db_path) if db_path is not None else None
        if path is None or not path.is_file():
            return unavailable('Current paper ledger unavailable')
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if 'campaign_trades' not in tables:
                return unavailable('Paper trade history unavailable')
            if 'campaign_signals' in tables:
                rows = conn.execute("SELECT t.*,s.payload_json AS quality_payload,"
                                    "s.created_at AS quality_created_at,s.event_key AS quality_event_key "
                                    "FROM campaign_trades t LEFT JOIN campaign_signals s "
                                    "ON s.event_key='BUY:' || CAST(t.id AS TEXT) ORDER BY t.id").fetchall()
            else:
                rows = conn.execute('SELECT t.*,NULL AS quality_payload,NULL AS quality_created_at,'
                                    'NULL AS quality_event_key FROM campaign_trades t ORDER BY t.id').fetchall()
    except (OSError, ValueError, TypeError, sqlite3.Error):
        return unavailable('Paper score evidence could not be read')

    grouped = {}
    for row in rows:
        grouped.setdefault(row['id'], []).append(dict(row))
    floors = set()

    def exclude(reason):
        result['unknown_score_trades'] += 1
        result['exclusion_reasons'][reason] = result['exclusion_reasons'].get(reason, 0) + 1

    def increment(target, outcome, reason=None, pnl=None):
        target['forward_trades'] += 1
        target[outcome + '_trades'] += 1
        if outcome != 'closed':
            return
        target['net_realized_pnl'] = (target['net_realized_pnl'] or 0.0) + pnl
        if reason == 'Target reached':
            target['target_exits'] += 1
        elif reason in ('Stop loss', 'Trailing stop'):
            target['stop_exits'] += 1
        elif reason == 'Strategy thesis invalidated' or 'declining 50-session average' in reason:
            target['trend_exits'] += 1
        else:
            target['other_exits'] += 1

    for alternatives in grouped.values():
        row = alternatives[0]
        try:
            entered = _stamp(row['entry_time'])
            if entered > reported:
                result['excluded_future_trades'] += 1
                continue
        except (TypeError, ValueError, KeyError, OverflowError):
            exclude('unverifiable_entry_time')
            continue
        try:
            if len(alternatives) != 1 or not row.get('quality_payload'):
                raise ValueError('missing_or_ambiguous_buy_metadata')
            payload = json.loads(row['quality_payload'])
            if not isinstance(payload, dict):
                raise ValueError('invalid_buy_metadata')
            origin = ' '.join(str(item.get(key) or '') for item in (row, payload)
                              for key in ('strategy', 'source', 'open_source', 'research_run_id')).lower()
            if 'backfill' in origin:
                result['excluded_backfill_trades'] += 1
                raise ValueError('backfill_evidence')
            if (payload.get('action') != 'BUY' or isinstance(payload.get('trade_id'), bool)
                    or payload.get('trade_id') != row['id'] or payload.get('id') != row['id']
                    or payload.get('symbol') != row['symbol']
                    or payload.get('calibrated_probability') is not False):
                raise ValueError('mismatched_buy_identity')
            run_id = payload.get('research_run_id')
            if not isinstance(run_id, str) or not run_id.strip() or run_id.strip().lower() in {'unknown', 'none', 'unavailable'}:
                raise ValueError('unknown_research_identity')
            generated = _stamp(payload['research_generated_at'])
            created = _stamp(row['quality_created_at'])
            if (generated > entered or generated.astimezone(ET).date() != entered.astimezone(ET).date()
                    or created != entered or _stamp(payload['created_at']) != created
                    or _stamp(payload['entry_time']) != entered):
                raise ValueError('noncontemporaneous_buy_metadata')
            score, minimum = _number(payload['confidence']), _number(payload['confidence_floor'])
            if not 0 <= minimum <= score <= 100:
                raise ValueError('invalid_score_metadata')
            quantity, entry, entry_fee, target = [_number(row[key]) for key in
                                                ('quantity', 'entry_price', 'entry_fee', 'target_price')]
            buy_target = _number(payload['target_price'])
            if (quantity <= 0 or quantity != int(quantity) or entry <= 0 or entry_fee < 0
                    or target <= entry or buy_target <= entry):
                raise ValueError('invalid_entry_ledger')
            for key in ('quantity', 'entry_price', 'entry_fee', 'target_price'):
                if not math.isclose(_number(payload[key]), _number(row[key]), rel_tol=1e-10, abs_tol=1e-8):
                    raise ValueError('mismatched_entry_ledger')
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            reason = str(error) if str(error) in {
                'missing_or_ambiguous_buy_metadata', 'invalid_buy_metadata', 'backfill_evidence',
                'mismatched_buy_identity', 'unknown_research_identity', 'noncontemporaneous_buy_metadata',
                'invalid_score_metadata', 'invalid_entry_ledger', 'mismatched_entry_ledger',
            } else 'unverifiable_buy_metadata'
            exclude(reason)
            continue
        floors.add(minimum)
        band = 'below_30' if score < 30 else '30-35' if score < 35 else '35-40' if score < 40 else '40+'
        outcome, reason, pnl = 'open', None, None
        try:
            if row.get('exit_time'):
                exited = _stamp(row['exit_time'])
                if exited <= reported:
                    if exited < entered:
                        raise ValueError('Exit predates entry')
                    exit_price, exit_fee, pnl = [_number(row[key]) for key in ('exit_price', 'exit_fee', 'realized_pnl')]
                    expected = quantity * (exit_price - entry) - entry_fee - exit_fee
                    reason = row.get('exit_reason')
                    if (exit_price <= 0 or exit_fee < 0 or not isinstance(reason, str) or not reason
                            or not math.isclose(pnl, expected, rel_tol=1e-8, abs_tol=.011)):
                        raise ValueError('Invalid closed ledger outcome')
                    if reason == 'Target reached' and not math.isclose(exit_price, _number(row['target_price']), rel_tol=1e-8, abs_tol=1e-8):
                        raise ValueError('Target exit differs from recorded target')
                    outcome = 'closed'
        except (TypeError, ValueError, KeyError, OverflowError):
            outcome, reason, pnl = 'unknown_outcome', None, None
        increment(result, outcome, reason, pnl)
        increment(result['confidence_bands'][band], outcome, reason, pnl)
    result['recorded_confidence_floors'] = sorted(floors)
    for item in (result, *result['confidence_bands'].values()):
        if item['closed_trades']:
            item['observed_target_exit_rate'] = item['target_exits'] / item['closed_trades']
            item['net_realized_pnl'] = round(item['net_realized_pnl'], 2)
    if result['closed_trades']:
        result['status'] = 'descriptive_only'
    return result


class SwingLearningJob:
    def __init__(self, config=None, campaign_db=None, memory_db=None, provider=None, calendar=None, clock=None):
        self.config = config or Config()
        self.campaign_db = Path(campaign_db or getattr(self.config, 'SWING_CAMPAIGN_DB_PATH', 'swing_campaign.db'))
        self.memory_db = Path(memory_db or 'trading_data.db')
        self.provider = provider
        self.calendar = calendar
        self.clock = clock or (lambda: datetime.now(UTC))
        self._sessions = {}

    def _session(self, day):
        if day not in self._sessions:
            if self.calendar is None:
                from market_calendar import MarketCalendar
                self.calendar = MarketCalendar()
            session = self.calendar.get_session(day)
            if not session.get('is_trading_day'):
                self._sessions[day] = None
            else:
                # A guessed closing time can teach from an unfinished session.
                bounds = []
                for key in ('open', 'close'):
                    raw = str(session.get(key) or '')
                    if not raw:
                        raise ValueError('authoritative session hours unavailable: ' + day.isoformat())
                    try:
                        clock = dt_time.fromisoformat(raw)
                        bound = ET.localize(datetime.combine(day, clock))
                    except ValueError:
                        bound = _stamp(raw).astimezone(ET)
                    if bound.date() != day:
                        raise ValueError('session date mismatch')
                    bounds.append(bound.astimezone(UTC))
                if bounds[0] >= bounds[1]:
                    raise ValueError('invalid session hours')
                self._sessions[day] = tuple(bounds)
        return self._sessions[day]

    def _init_audit(self):
        with closing(sqlite3.connect(self.memory_db, timeout=20)) as conn, conn:
            conn.execute('CREATE TABLE IF NOT EXISTS swing_learning_runs ('
                         'lesson_date TEXT PRIMARY KEY, closed_digest TEXT, missed_digest TEXT, '
                         'result_json TEXT NOT NULL, updated_at TEXT NOT NULL)')
            conn.execute('CREATE TABLE IF NOT EXISTS swing_learning_lock ('
                         'id INTEGER PRIMARY KEY CHECK(id=1), owner TEXT, expires_at REAL)')

    def _acquire(self):
        token = uuid.uuid4().hex
        with closing(sqlite3.connect(self.memory_db, timeout=20)) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            conn.execute('DELETE FROM swing_learning_lock WHERE expires_at < ?', (time.time(),))
            if conn.execute('SELECT 1 FROM swing_learning_lock').fetchone():
                return None
            conn.execute('INSERT INTO swing_learning_lock VALUES (1,?,?)', (token, time.time() + 600))
        return token

    def run(self, now=None):
        now = _stamp(now if now is not None else self.clock())
        day = now.astimezone(ET).date()
        start = date.fromisoformat(str(getattr(self.config, 'SWING_CAMPAIGN_START_DATE', '2026-12-21')))
        base = {'lesson_date': day.isoformat(), 'errors': []}
        if not all(getattr(self.config, key, True) for key in
                   ('COUNCIL_RAG_ENABLED', 'SWING_CAMPAIGN_ENABLED', 'SWING_LEARNING_ENABLED')):
            return {**base, 'status': 'disabled'}
        if day < start:
            return {**base, 'status': 'scheduled', 'start_date': start.isoformat()}
        # Refresh calendar answers between invocations so an outage can recover.
        self._sessions = {}
        try:
            session = self._session(day)
        except Exception as exc:
            return {**base, 'status': 'calendar_unavailable', 'errors': [str(exc)]}
        if session is None:
            return {**base, 'status': 'market_closed'}
        if now < session[1]:
            return {**base, 'status': 'awaiting_close'}
        self._init_audit()
        token = self._acquire()
        if token is None:
            return {**base, 'status': 'already_running'}
        try:
            memory = CouncilLearningMemory(self.memory_db, self.config)
            rows = self._campaign_rows()
            # Recover missed closed-outcome days after downtime, without querying
            # today's movers as though they described any historical session.
            days = {day}
            for row in rows:
                if row.get('exit_time'):
                    try:
                        exited = _stamp(row['exit_time']).astimezone(ET).date()
                        if start <= exited <= day:
                            days.add(exited)
                    except (ValueError, TypeError):
                        pass
            results = []
            for learn_day in sorted(days):
                results.append(self._learn_day(learn_day, now, rows, memory, current=learn_day == day))
            current = results[-1]
            current['catchup_sessions'] = [result for result in results[:-1]]
            return current
        except Exception as exc:
            return {**base, 'status': 'error', 'errors': [str(exc)]}
        finally:
            with closing(sqlite3.connect(self.memory_db, timeout=20)) as conn, conn:
                conn.execute('DELETE FROM swing_learning_lock WHERE owner=?', (token,))

    def _campaign_rows(self):
        if not self.campaign_db.exists():
            raise ValueError('campaign ledger unavailable')
        with closing(sqlite3.connect(self.campaign_db)) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(row) for row in conn.execute('SELECT * FROM campaign_trades ORDER BY id')]

    def _audit(self, day):
        with closing(sqlite3.connect(self.memory_db)) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute('SELECT * FROM swing_learning_runs WHERE lesson_date=?', (day.isoformat(),)).fetchone()
            return dict(row) if row else {}

    def _closed(self, day, now, rows):
        valid, rejected = [], []
        bounds = self._session(day)
        if bounds is None or now < bounds[1]:
            raise ValueError('outcome date has no completed authoritative session')
        for row in rows:
            if not row.get('exit_time'):
                continue
            try:
                exited = _stamp(row['exit_time'])
                if exited.astimezone(ET).date() != day:
                    continue
                entered = _stamp(row['entry_time'])
                if entered > exited or exited > now or not bounds[0] <= exited <= bounds[1]:
                    raise ValueError('invalid entry/exit timing')
                start = date.fromisoformat(str(getattr(self.config, 'SWING_CAMPAIGN_START_DATE', '2026-12-21')))
                if entered.astimezone(ET).date() < start:
                    raise ValueError('entry predates campaign')
                entry_bounds = self._session(entered.astimezone(ET).date())
                if entry_bounds is None or not entry_bounds[0] <= entered <= entry_bounds[1]:
                    raise ValueError('entry is outside an authoritative regular session')
                if any(str(row.get(field, '')).lower().startswith('historical_backfill')
                       for field in ('strategy', 'source', 'open_source')):
                    raise ValueError('historical backfill is not an observed trade')
                quantity, entry, exit_price, entry_fee, exit_fee, reported = [
                    _number(row[field]) for field in ('quantity', 'entry_price', 'exit_price', 'entry_fee', 'exit_fee', 'realized_pnl')]
                if min(quantity, entry, exit_price) <= 0 or min(entry_fee, exit_fee) < 0:
                    raise ValueError('invalid price, quantity or costs')
                pnl = quantity * (exit_price - entry) - entry_fee - exit_fee
                if not math.isclose(pnl, reported, rel_tol=1e-8, abs_tol=0.011):
                    raise ValueError('ledger net P/L disagrees with modeled costs')
                symbol = str(row.get('symbol') or '').strip().upper()
                if not symbol or int(row['id']) <= 0:
                    raise ValueError('missing trade identity')
                valid.append({'trade_id': int(row['id']), 'symbol': symbol, 'sector': row.get('sector'),
                              'source': 'swing_campaign_closed', 'entry_time': entered.isoformat(),
                              'exit_time': exited.isoformat(), 'pnl': round(pnl, 8),
                              'pnl_pct': 100 * pnl / (quantity * entry),
                              'entry_notional': quantity * entry, 'fees': entry_fee + exit_fee})
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                rejected.append({'trade_id': row.get('id'), 'reason': str(exc)})
        return valid, rejected

    def _recommendations(self, day, close, now):
        runs, published, candidates, universe, errors = [], set(), {}, set(), []
        with closing(sqlite3.connect(self.memory_db)) as conn:
            conn.row_factory = sqlite3.Row
            try:
                rows = conn.execute('SELECT run_id,generated_at,payload_json FROM recommendation_runs').fetchall()
            except sqlite3.OperationalError:
                return runs, published, candidates, universe, ['recommendation run history unavailable']
        for row in rows:
            try:
                generated = _stamp(row['generated_at'])
                if generated.astimezone(ET).date() != day or generated > min(close, now):
                    continue
                payload = json.loads(row['payload_json'])
                if not isinstance(payload, dict):
                    raise ValueError('recommendation payload is not an object')
                if payload.get('source') == 'early_entry_watch':
                    continue
                runs.append(str(row['run_id']))
                universe.update(str(symbol).upper() for symbol in payload.get('universe', []) if isinstance(symbol, str))
                for pick in payload.get('recommendations', []) or []:
                    symbol = pick.get('symbol') if isinstance(pick, dict) else pick
                    if symbol:
                        published.add(str(symbol).upper())
                for candidate in payload.get('candidate_snapshot', []) or []:
                    if isinstance(candidate, dict) and candidate.get('symbol'):
                        candidates.setdefault(str(candidate['symbol']).upper(), []).append(candidate)
            except (ValueError, TypeError, KeyError):
                # Ambiguous historical timestamps cannot establish contemporaneity.
                if str(row['generated_at']).startswith(day.isoformat()):
                    errors.append(f"run {row['run_id']}: timestamp or payload cannot establish contemporaneous coverage")
                continue
        if not runs:
            errors.append('no contemporaneous same-session recommendation runs')
        return sorted(runs), published, candidates, universe, errors

    @staticmethod
    def _held(rows, opened, closed):
        held = set()
        for row in rows:
            try:
                entry = _stamp(row['entry_time'])
                exit_time = _stamp(row['exit_time']) if row.get('exit_time') else None
                if entry <= closed and (exit_time is None or exit_time >= opened):
                    held.add(str(row['symbol']).upper())
            except (ValueError, TypeError, KeyError):
                pass
        return held

    def _misses(self, day, runs, published, candidates, universe, held):
        if self.provider is None:
            from data_provider import MarketDataProvider
            self.provider = MarketDataProvider()
        movers = self.provider.get_market_movers(120)
        if not isinstance(movers, list) or not movers:
            return [], ['current-session mover coverage unavailable']
        observations, errors = [], []
        threshold = float(getattr(self.config, 'COUNCIL_RAG_MISSED_MOVER_MIN_CHANGE_PCT', 3.0))
        seen = set()
        checked = 0
        for mover in movers:
            symbol = str(mover.get('symbol') or '').upper()
            if not symbol or symbol in seen or symbol in published or symbol in held:
                continue
            seen.add(symbol)
            try:
                if _number(mover.get('change_percent')) < threshold:
                    continue
                checked += 1
                if checked > 20:
                    break
                # Snapshot daily fallbacks can stamp old prices with today's
                # clock. Verify actual dated bars, not the quote wall clock.
                bars = self.provider.get_daily_data(symbol, period='1mo')
                if bars is None or len(bars) < 2:
                    raise ValueError('dated daily bars unavailable')
                current_date = bars.index[-1].date()
                previous_date = bars.index[-2].date()
                if current_date != day or previous_date >= day:
                    raise ValueError('daily close is stale or misdated')
                # There must be no intervening trading session between bars.
                from datetime import timedelta
                probe = previous_date + timedelta(days=1)
                while probe < day:
                    if self._session(probe) is not None:
                        raise ValueError('previous daily close skips a session')
                    probe += timedelta(days=1)
                last, previous = _number(bars['Close'].iloc[-1]), _number(bars['Close'].iloc[-2])
                if min(last, previous) <= 0:
                    raise ValueError('invalid daily close')
                change = 100 * (last / previous - 1)
                if change < threshold:
                    continue
                screened = candidates.get(symbol, [])
                if any(item.get('actionable') for item in screened):
                    screening_result = 'actionable_but_unpublished'
                elif screened:
                    screening_result = 'screened_not_actionable'
                elif symbol in universe:
                    screening_result = 'in_universe_without_candidate_snapshot'
                else:
                    screening_result = 'outside_recorded_universe'
                observations.append({'symbol': symbol, 'sector': next((item.get('sector') for item in screened if item.get('sector')), None),
                                     'observed_change_pct': round(change, 6), 'observation_date': day.isoformat(),
                                     'source': 'verified_session_daily_close', 'discovery_source': mover.get('source'),
                                     'close': last, 'previous_close': previous, 'previous_session': previous_date.isoformat(),
                                     'run_ids': runs, 'screened': symbol in universe or bool(screened),
                                     'screening_result': screening_result,
                                     'candidate_snapshots': screened, 'observation_only': True})
            except Exception as exc:
                errors.append(f'{symbol}: {exc}')
        return observations, errors

    def _learn_day(self, day, now, rows, memory, current):
        old = self._audit(day)
        result = {'lesson_date': day.isoformat(), 'errors': [], 'closed_lessons_written': 0,
                  'missed_lessons_written': 0, 'missed_observations': 0, 'missed_coverage': 'historical_not_reconstructed',
                  'missed_discovery_scope': 'provider_market_movers_120; at most 20 positive candidates verified'}
        try:
            valid, rejected = self._closed(day, now, rows)
        except Exception as exc:
            return {**result, 'status': 'calendar_unavailable', 'errors': [str(exc)]}
        result.update(closed_trade_count=len(valid), rejected_closed_count=len(rejected), rejected_closed=rejected)
        closed_digest = _digest(valid)
        if closed_digest != old.get('closed_digest'):
            result['closed_lessons_written'] = memory.learn_from_swing_trades(day.isoformat(), valid)['lessons_written']
        missed_digest = old.get('missed_digest')
        previous = json.loads(old.get('result_json', '{}'))
        if not current and previous:
            # A catch-up ledger check must not erase an already completed,
            # contemporaneous missed-opportunity audit from an earlier day.
            for key in ('missed_coverage', 'missed_observations', 'recommendation_run_count',
                        'recommendation_run_ids', 'published_symbols', 'held_symbols'):
                if key in previous:
                    result[key] = previous[key]
        if current:
            opened, close = self._session(day)
            runs, published, candidates, universe, errors = self._recommendations(day, close, now)
            held = self._held(rows, opened, close)
            inputs = _digest({'runs': runs, 'published': sorted(published), 'candidates': candidates,
                              'universe': sorted(universe), 'held': sorted(held)})
            result.update(recommendation_run_count=len(runs), recommendation_run_ids=runs,
                          published_symbols=sorted(published), held_symbols=sorted(held))
            if not errors and previous.get('missed_coverage') == 'complete' and missed_digest == inputs:
                result.update(missed_observations=previous.get('missed_observations', 0), missed_coverage='complete')
            elif not errors:
                try:
                    observations, errors = self._misses(day, runs, published, candidates, universe, held)
                    result['missed_lessons_written'] = memory.learn_from_swing_misses(day.isoformat(), observations)['lessons_written']
                    result.update(missed_observations=len(observations), missed_coverage='partial' if errors else 'complete')
                    missed_digest = inputs
                except Exception as exc:
                    errors = [str(exc)]
                    result['missed_coverage'] = 'unavailable'
            else:
                result['missed_coverage'] = 'unavailable'
            result['errors'].extend(errors)
        result['errors'].extend(f"trade {item['trade_id']}: {item['reason']}" for item in rejected)
        result['outcome_status'] = 'partial' if rejected else 'complete'
        if not current and result['missed_coverage'] != 'complete':
            result['errors'].append('historical missed-opportunity coverage unavailable; market data not replayed')
        result['status'] = 'partial' if result['errors'] else 'complete'
        result['updated_at'] = now.isoformat()
        with closing(sqlite3.connect(self.memory_db, timeout=20)) as conn, conn:
            conn.execute('INSERT OR REPLACE INTO swing_learning_runs VALUES (?,?,?,?,?)',
                         (day.isoformat(), closed_digest, missed_digest, _json(result), now.isoformat()))
        return result

    def health(self):
        """Cheap read-only operational evidence; never initializes a provider."""
        result = {'enabled': all(getattr(self.config, key, True) for key in
                                 ('COUNCIL_RAG_ENABLED', 'SWING_CAMPAIGN_ENABLED', 'SWING_LEARNING_ENABLED')),
                  'start_date': str(getattr(self.config, 'SWING_CAMPAIGN_START_DATE', '2026-12-21')),
                  'last_successful_date': None, 'last_run': None, 'lesson_count': 0,
                  'last_outcome_date': None, 'latest_lesson_date': None,
                  'days_since_latest_lessons': None, 'closed_outcomes_learned': 0, 'errors': []}
        start_date = result['start_date']
        if not self.memory_db.exists():
            return result
        with closing(sqlite3.connect(f'file:{self.memory_db.as_posix()}?mode=ro', uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if 'swing_learning_runs' in tables:
                rows = conn.execute('SELECT lesson_date,result_json FROM swing_learning_runs '
                                    'WHERE lesson_date >= ? ORDER BY lesson_date DESC', (start_date,)).fetchall()
                for row in rows:
                    audit = json.loads(row['result_json'])
                    if result['last_run'] is None:
                        result['last_run'] = audit
                    result['closed_outcomes_learned'] += audit.get('closed_trade_count', 0)
                    if result['last_successful_date'] is None and audit.get('status') == 'complete':
                        result['last_successful_date'] = row['lesson_date']
                    if result['last_outcome_date'] is None and audit.get('outcome_status') == 'complete':
                        result['last_outcome_date'] = row['lesson_date']
            if 'council_learning_lessons' in tables:
                row = conn.execute("SELECT COUNT(*),MAX(lesson_date) FROM council_learning_lessons "
                                   "WHERE scope_type LIKE 'SWING_%' AND lesson_date >= ?", (start_date,)).fetchone()
                result['lesson_count'], result['latest_lesson_date'] = row
                row = conn.execute('SELECT COUNT(*),MAX(lesson_date) FROM council_learning_lessons').fetchone()
                result['all_sources_lesson_count'], result['all_sources_latest_lesson_date'] = row
                if result['latest_lesson_date']:
                    result['days_since_latest_lessons'] = max(0, (_stamp(self.clock()).astimezone(ET).date()
                                                                 - date.fromisoformat(result['latest_lesson_date'])).days)
        return result
