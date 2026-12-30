"""Fresh-data adapter for the isolated, long-only swing paper campaign."""

import json
import logging
import math
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pandas as pd

from config import recommendation_confidence_floor


BREAKOUT_EXTENSION = 0.01
BREAKOUT_HOLD_MINUTES = 2


class SwingCampaignScanner:
    """Read council research and market data; never submit orders or messages."""

    def __init__(self, agent, clock=None):
        self.agent = agent
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.logger = logging.getLogger(__name__)
        self.last_scan = {}
        self._expected_day = None
        self._session = None
        self.last_candidates = []
        self.last_observations = {}
        self.event_risk = None

    @staticmethod
    def _utc(value):
        stamp = pd.Timestamp(value)
        if pd.isna(stamp):
            raise ValueError("missing timestamp")
        return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")

    @staticmethod
    def _number(value, default=0):
        try:
            number = float(value)
            return number if math.isfinite(number) else default
        except (TypeError, ValueError, OverflowError):
            return default

    def _daily(self, symbol, now):
        raw = self.agent.data_provider.get_daily_data(symbol, period="1y")
        if raw is None or raw.empty:
            raise ValueError("daily data unavailable")
        frame = raw.copy()
        # Daily candles are session-date labels. Use only prior sessions, even
        # after today's close, to avoid ever consuming a partially cached bar.
        session_day = now.tz_convert("America/New_York").date()
        dates = pd.Index([pd.Timestamp(value).date() for value in frame.index])
        frame.index = dates
        frame = frame.loc[frame.index < session_day]
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        columns = ["High", "Low", "Close", "Volume"]
        frame = frame[columns].apply(pd.to_numeric, errors="coerce")
        frame = frame.replace([float("inf"), -float("inf")], float("nan")).dropna()
        frame = frame.loc[(frame[["High", "Low", "Close"]] > 0).all(axis=1)
                          & (frame["High"] >= frame["Low"])
                          & (frame["Close"] >= frame["Low"])
                          & (frame["Close"] <= frame["High"])
                          & (frame["Volume"] >= 0)]
        if len(frame) < 200:
            raise ValueError("fewer than 200 completed valid daily bars")
        if self._expected_day is None:
            check = pd.Timestamp(session_day) - pd.Timedelta(days=1)
            for _ in range(10):
                if self.agent.market_calendar.get_session(check.date()).get("is_trading_day"):
                    self._expected_day = check.date()
                    break
                check -= pd.Timedelta(days=1)
        if self._expected_day is None or frame.index[-1] != self._expected_day:
            raise ValueError("daily data does not include the last completed exchange session")
        close = frame["Close"]
        previous = close.shift(1)
        true_range = pd.concat([
            frame["High"] - frame["Low"],
            (frame["High"] - previous).abs(),
            (frame["Low"] - previous).abs(),
        ], axis=1).max(axis=1)
        frame["atr"] = true_range.rolling(14).mean()
        frame["sma50"] = close.rolling(50).mean()
        frame["sma200"] = close.rolling(200).mean()
        frame["ema20"] = close.ewm(span=20, adjust=False).mean()
        return frame

    def _fresh_observation(self, symbol, now):
        raw = self.agent.data_provider.get_intraday_data(symbol, period="5d", interval="1m")
        if raw is None or raw.empty:
            raise ValueError("minute data unavailable")
        frame = raw.copy()
        frame.index = pd.DatetimeIndex([self._utc(value) for value in frame.index])
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        if self._session is None:
            day = now.tz_convert("America/New_York").date()
            session = self.agent.market_calendar.get_session(day)
            if not session.get("is_trading_day") or not session.get("open") or not session.get("close"):
                raise ValueError("confirmed exchange session hours unavailable")
            bounds = [pd.Timestamp(str(day) + " " + str(pd.Timestamp(str(session[key])).time()))
                      .tz_localize("America/New_York").tz_convert("UTC") for key in ("open", "close")]
            self._session = bounds
        opened, closed = self._session
        frame = frame.loc[(frame.index >= opened)
                          & (frame.index + pd.Timedelta(minutes=1) <= closed)]
        # Provider timestamps identify minute starts; the close is available
        # only one minute later. Exclude the active minute and all future bars.
        frame = frame.loc[frame.index + pd.Timedelta(minutes=1) <= now]
        if frame.empty:
            raise ValueError("no completed minute bar")
        completed_at = frame.index[-1] + pd.Timedelta(minutes=1)
        if now - completed_at > pd.Timedelta(minutes=5):
            raise ValueError("minute data older than five minutes")
        price = self._number(frame.iloc[-1].get("Close"))
        if price <= 0:
            raise ValueError("invalid minute price")
        previous_price = self._number(frame.iloc[-2].get("Close")) if len(frame) >= 2 else None
        recent = [(start + pd.Timedelta(minutes=1), self._number(value))
                  for start, value in frame['Close'].tail(BREAKOUT_HOLD_MINUTES + 2).items()]
        return {"price": price, "observed_at": completed_at.isoformat(),
                "recent_completed_closes": recent,
                "thesis_exit": False, "reason": "Fresh completed minute close"}, previous_price

    def _latest_candidates(self, now, expected_run_id=None):
        """Use one latest eligible same-day council run, never historical fills."""
        floor = recommendation_confidence_floor(self.agent.config)
        research_filter = {
            'run_present': False, 'generated_at': None, 'confidence_floor': floor,
            'requested_run_id': expected_run_id, 'selected_run_id': None,
            'research_buy_count': 0, 'actionable_buy_count': 0, 'eligible_buy_count': 0,
            'below_floor_count': 0, 'invalid_confidence_count': 0,
            'highest_buy_confidence': None, 'rejections': {},
            'superseded_symbols': {},
        }
        if isinstance(self.last_scan, dict):
            self.last_scan['research_filter'] = research_filter
        day = now.tz_convert("America/New_York").date()
        eligible_runs, current_runs = [], []
        with closing(sqlite3.connect(self.agent.recommendation_engine.db_path)) as conn:
            rows = conn.execute(
                "SELECT generated_at, payload_json FROM recommendation_runs "
                "WHERE substr(generated_at, 1, 10) IN (?, ?)",
                (day.isoformat(), now.date().isoformat()),
            ).fetchall()
        for generated_at, raw_payload in rows:
            try:
                generated = self._utc(generated_at)
                if generated > now or generated.tz_convert("America/New_York").date() != day:
                    continue
                payload = json.loads(raw_payload)
                if not isinstance(payload, dict) or payload.get('source') == 'early_entry_watch':
                    continue
                current_runs.append((generated, payload))
                if expected_run_id is not None and payload.get('run_id') != expected_run_id:
                    continue
                eligible_runs.append((generated, payload))
            except (TypeError, ValueError):
                continue
        if not eligible_runs:
            return []
        generated, payload = max(eligible_runs, key=lambda item: item[0])
        research_filter.update(run_present=True, generated_at=generated.isoformat(),
                               selected_run_id=payload.get('run_id'))
        newer_symbols = {}
        for observed, newer in sorted(current_runs, key=lambda item: item[0]):
            if observed <= generated:
                continue
            for key in ('recommendations', 'candidate_snapshot'):
                for item in newer.get(key) if isinstance(newer.get(key), list) else []:
                    if isinstance(item, dict) and item.get('symbol'):
                        newer_symbols[str(item['symbol']).strip().upper()] = {
                            'run_id': newer.get('run_id'), 'generated_at': observed.isoformat()}
        by_symbol, research_buys = {}, {}
        picks = [pick for key in ('recommendations', 'candidate_snapshot')
                 for pick in (payload.get(key) if isinstance(payload.get(key), (list, tuple)) else [])]
        for pick in picks:
            if not isinstance(pick, dict):
                continue
            symbol = str(pick.get("symbol") or "").strip().upper()
            if not symbol or str(pick.get("action") or "").upper() != "BUY":
                continue
            research_buys.setdefault(symbol, []).append(pick)
        research_filter['research_buy_count'] = len(research_buys)
        for symbol, versions in research_buys.items():
            if symbol in newer_symbols:
                replacement = newer_symbols[symbol]
                reason = ('Superseded by newer research for this stock at '
                          + replacement['generated_at'] + '; the older idea cannot create a purchase')
                research_filter['superseded_symbols'][symbol] = replacement
                research_filter['rejections'][symbol] = reason
                self.last_scan.setdefault('entry_rejections', {})[symbol] = reason
                continue
            scored, eligible = [], []
            for pick in versions:
                value = pick.get('confidence')
                if pick.get('confidence_valid') is False:
                    continue
                score = self._number(value, default=None) if not isinstance(value, bool) else None
                if score is None or not 0 <= score <= 100:
                    continue
                scored.append(score)
                if pick.get('actionable') and score >= floor:
                    eligible.append({**pick, 'symbol': symbol, 'confidence': score,
                                     'research_run_id': payload.get('run_id'),
                                     'research_source': payload.get('source'),
                                     'horizon': str(pick.get('horizon') or payload.get('horizon') or '').upper(),
                                     'confidence_floor': floor,
                                     'generated_at': generated.isoformat()})
            actionable = any(pick.get('actionable') for pick in versions)
            research_filter['actionable_buy_count'] += int(actionable)
            invalid = len(scored) != len(versions)
            research_filter['invalid_confidence_count'] += int(invalid)
            if scored:
                highest = research_filter['highest_buy_confidence']
                research_filter['highest_buy_confidence'] = max(scored + ([highest] if highest is not None else []))
            below_floor = bool(scored) and not invalid and max(scored) < floor
            research_filter['below_floor_count'] += int(below_floor)
            if eligible:
                by_symbol[symbol] = max(eligible, key=lambda pick: self._number(pick.get('council_score')))
                continue
            reasons = []
            if below_floor:
                reasons.append(f'Signal confidence score {max(scored):g}/100 is below the common floor {floor:g}/100')
            if invalid:
                reasons.append('Research confidence score is missing or invalid; a finite score from 0 to 100 is required')
            if not actionable:
                reasons.append('Research idea was not actionable; existing research vetoes remain in force')
            if not reasons:
                reasons.append('No actionable research version meets the common confidence floor')
            reason = '; '.join(reasons)
            research_filter['rejections'][symbol] = reason
            if isinstance(self.last_scan, dict):
                self.last_scan.setdefault('entry_rejections', {})[symbol] = reason
        research_filter['eligible_buy_count'] = len(by_symbol)
        limit = max(0, int(getattr(self.agent.config, "SWING_CAMPAIGN_CANDIDATE_LIMIT", 30)))
        selected = sorted(by_symbol.values(), key=lambda pick: self._number(pick.get("council_score")),
                          reverse=True)[:limit]
        research_filter['selected_symbols'] = [pick['symbol'] for pick in selected]
        research_filter.update(candidate_limit=limit, selected_buy_count=len(selected))
        return selected

    def _breakout_crossing(self, high, observation, previous_price):
        """Find a recent cross followed by consecutive closes inside the entry band."""
        latest = observation['price']
        maximum = high * (1 + BREAKOUT_EXTENSION)
        if not high < latest <= maximum:
            return None
        closes = observation.get('recent_completed_closes')
        observed_at = self._utc(observation['observed_at'])
        if closes is None:
            return observed_at if previous_price is not None and 0 < previous_price <= high else None
        if not closes or closes[-1] != (observed_at, latest):
            return None
        next_time = observed_at
        for index in range(len(closes) - 2, -1, -1):
            stamp, price = closes[index]
            if (next_time - stamp != pd.Timedelta(minutes=1)
                    or observed_at - next_time > pd.Timedelta(minutes=BREAKOUT_HOLD_MINUTES)):
                break
            if 0 < price <= high:
                return next_time
            if not high < price <= maximum:
                break
            next_time = stamp
        return None

    def _entry(self, pick, daily, benchmark, observation, previous_price):
        last = daily.iloc[-1]
        price = observation["price"]
        if self._utc(observation["observed_at"]) < self._utc(pick["generated_at"]):
            return None, "fresh price predates the council recommendation"
        if not last["Close"] > last["sma50"] > last["sma200"]:
            return None, "daily trend does not confirm an uptrend"
        matched = pd.concat([daily["Close"].rename("stock"),
                             benchmark["Close"].rename("market")], axis=1).dropna()
        if len(matched) < 64:
            return None, "insufficient aligned relative-strength history"
        returns = matched.iloc[-1] / matched.iloc[-64] - 1
        if returns["stock"] <= returns["market"]:
            return None, "63-session return does not exceed SPY"
        if (daily["Close"] * daily["Volume"]).tail(20).median() < 5_000_000:
            return None, "median 20-session dollar volume below $5 million"
        high = daily["High"].tail(20).max()
        crossing = self._breakout_crossing(high, observation, previous_price)
        pullback = abs(price / last["ema20"] - 1) <= .01 and price > last["Close"]
        if crossing is None and not pullback:
            return None, "no fresh breakout or constructive pullback"
        distance = max(2 * last["atr"], .02 * price)
        if not math.isfinite(distance) or distance <= 0 or distance / price > .08:
            return None, "initial stop exceeds 8% or has invalid distance"
        strategy = "momentum_breakout" if crossing is not None else "trend_pullback"
        return {
            "symbol": pick["symbol"], "sector": str(pick.get("sector") or "Unknown"),
            "entry_price": price, "stop_loss": price - distance,
            "target_price": price + 2.5 * distance, "strategy": strategy,
            "generated_at": pick["generated_at"], "observed_at": observation["observed_at"],
            "confidence": self._number(pick.get("confidence")),
            "confidence_floor": pick.get('confidence_floor'),
            "breakout_confirmed_at": crossing.isoformat() if crossing is not None else None,
            "score_components": pick.get('score_components'),
            "research_run_id": pick.get('research_run_id'),
            "research_source": pick.get('research_source'),
            "research_generated_at": pick.get('generated_at'),
            "research_horizon": str(pick.get('horizon') or '').upper(),
            "council_score": self._number(pick.get("council_score")),
            "reason": "Confirmed trend, relative strength, liquidity and " + strategy.replace("_", " "),
        }, None

    def _held_rotation_research(self, symbols, now):
        """Latest per-stock directions, including weak BUY, HOLD and SELL.

        A newer invalid, MONTH, or incomplete record vetoes an older record;
        research ranking and the incoming batch's candidate limit do not select
        the incumbent evidence used to justify a discretionary sale.
        """
        wanted, latest = set(symbols), {}
        day = now.tz_convert('America/New_York').date()
        with closing(sqlite3.connect(self.agent.recommendation_engine.db_path)) as conn:
            rows = conn.execute('SELECT rowid,generated_at,payload_json FROM recommendation_runs '
                                'WHERE substr(generated_at,1,10) IN (?,?) ORDER BY rowid',
                                (day.isoformat(), now.date().isoformat())).fetchall()
        for row_id, generated_at, raw in rows:
            try:
                generated = pd.Timestamp(generated_at)
                if generated.tzinfo is None:
                    continue
                generated = generated.tz_convert('UTC')
                if generated > now or generated.tz_convert('America/New_York').date() != day:
                    continue
                payload = json.loads(raw)
                if not isinstance(payload, dict) or payload.get('source') == 'early_entry_watch':
                    continue
                picks = [pick for key in ('recommendations', 'candidate_snapshot')
                         for pick in (payload.get(key) if isinstance(payload.get(key), list) else [])]
                current = {}
                for pick in picks:
                    if not isinstance(pick, dict):
                        continue
                    symbol = str(pick.get('symbol') or '').strip().upper()
                    if symbol not in wanted or (symbol in latest and latest[symbol][0] > (generated, row_id)):
                        continue
                    score = (self._number(pick.get('confidence'), default=None)
                             if not isinstance(pick.get('confidence'), bool) and pick.get('confidence_valid') is not False
                             else None)
                    evidence = {'research_run_id': payload.get('run_id'),
                                'research_generated_at': generated.isoformat(),
                                'research_horizon': str(pick.get('horizon') or payload.get('horizon') or '').upper(),
                                'action': str(pick.get('action') or '').upper(),
                                'confidence': score}
                    if symbol in current and current[symbol] != evidence:
                        # Contradictory versions cannot make a holding look weak
                        # merely because one happened to be serialized last.
                        evidence = {**evidence, 'action': 'INVALID', 'confidence': None}
                    current[symbol] = evidence
                for symbol, evidence in current.items():
                    latest[symbol] = ((generated, row_id), evidence)
            except (TypeError, ValueError):
                continue
        return {symbol: evidence for symbol, (_, evidence) in latest.items()}

    def scan(self, now=None, allow_entries=True, proposals_only=False, expected_run_id=None):
        """Audit entry decisions even when data fails, preserving protective exits."""
        self.last_scan = {}
        try:
            return self._scan(now=now, allow_entries=allow_entries, proposals_only=proposals_only,
                              expected_run_id=expected_run_id)
        except Exception as error:
            self.last_scan.update(status='error', reason='Scan failed: ' + type(error).__name__)
            raise
        finally:
            path = getattr(self.agent.swing_campaign, 'db_path', None)
            if path is not None and self.last_scan.get('scanned_at'):
                try:
                    from scan_health import record_scan_health
                    record_scan_health(path, self.last_scan)
                except Exception as error:
                    # Reporting cannot prevent a hard stop or target observation.
                    self.last_scan['audit_error'] = type(error).__name__
                    self.logger.warning('Scan audit could not be saved (%s)', type(error).__name__)

    def _scan(self, now=None, allow_entries=True, proposals_only=False, expected_run_id=None):
        fixed_time = now is not None
        now = self._utc(now if fixed_time else self.clock())
        observations, candidates, daily_cache, previous_prices = {}, [], {}, {}
        self._expected_day, self._session = None, None
        self.last_candidates, self.last_observations = [], {}
        self.last_scan = {"version": 1, "scanned_at": now.isoformat(),
                          "session_date": now.tz_convert('America/New_York').date().isoformat(),
                          "allow_entries": bool(allow_entries), "proposals_only": bool(proposals_only),
                          "status": "monitoring", "reason": "Protective exits and saved marks checked",
                          "observation_errors": {}, "entry_rejections": {}, "benchmark": "not_checked",
                          "benchmark_status": "not_checked", "held_candidates": [],
                          "candidate_count": 0, "observations_verified": 0, "entry_candidates": 0,
                          "source_timestamps": {}, "feed": getattr(self.agent.config, 'ALPACA_DATA_FEED', 'unknown')}
        status = self.agent.swing_campaign.status(now=now.to_pydatetime())
        if (status.get("status") == "scheduled" or not status.get("enabled", True)
                or not getattr(self.agent.config, "SWING_CAMPAIGN_ENABLED", True)):
            self.last_scan.update(status='scheduled' if status.get('status') == 'scheduled' else 'disabled',
                                  reason='Waiting for portfolio start date' if status.get('status') == 'scheduled' else 'Portfolio disabled')
            return status
        positions = status.get("positions") or []
        held = list(positions) if isinstance(positions, dict) else [row["symbol"] for row in positions]

        def observe(symbol):
            if symbol in observations:
                return observations[symbol]
            try:
                observation, previous_prices[symbol] = self._fresh_observation(symbol, now)
            except Exception as exc:
                self.last_scan["observation_errors"][symbol] = str(exc)
                return None
            observations[symbol] = observation
            self.last_scan['source_timestamps'][symbol] = observation['observed_at']
            self.last_scan['observations_verified'] += 1
            try:
                daily = daily_cache[symbol] = self._daily(symbol, now)
                observation["atr"] = float(daily.iloc[-1]["atr"])
                if symbol in held and (daily.iloc[-1]["Close"] < daily.iloc[-1]["sma50"]
                                       and daily.iloc[-1]["sma50"] < daily.iloc[-6]["sma50"]):
                    observation.update(thesis_exit=True,
                                       reason="Completed daily close below a declining 50-session average")
            except Exception as exc:
                # Hard stop/target observations survive unavailable daily data.
                self.last_scan["observation_errors"][symbol] = str(exc)
            return observation

        # Held positions always precede benchmark reads and entry research.
        for symbol in dict.fromkeys(held):
            observe(symbol)
        start_date = status.get("start_date", getattr(self.agent.config, "SWING_CAMPAIGN_START_DATE", "2026-12-21"))
        if allow_entries and now.tz_convert("America/New_York").date().isoformat() >= start_date:
            try:
                benchmark = self._daily("SPY", now)
                regime_ok = benchmark.iloc[-1]["Close"] > benchmark.iloc[-1]["sma200"]
                self.last_scan["benchmark"] = "uptrend" if regime_ok else "entries paused: SPY below SMA200"
                self.last_scan['benchmark_status'] = 'available'
                picks = (self._latest_candidates(now, expected_run_id=expected_run_id)
                         if regime_ok else [])
                if not regime_ok:
                    self.last_scan.update(status='no_entry', reason='SPY is below its 200-session average; new entries paused')
                elif not picks:
                    research_filter = self.last_scan.get('research_filter') or {}
                    if not research_filter.get('run_present'):
                        self.last_scan.update(status='no_research', reason='No same-session council research run is available')
                    elif (research_filter['research_buy_count'] > 0
                          and research_filter['below_floor_count'] == research_filter['research_buy_count']):
                        self.last_scan.update(status='confidence_filtered', reason=(
                            f"Same-session research contains {research_filter['research_buy_count']} BUY idea(s), "
                            f"all below the common confidence score floor {research_filter['confidence_floor']:g}/100; "
                            f"highest score {research_filter['highest_buy_confidence']:g}/100. "
                            'Other research vetoes may also apply.'))
                    else:
                        self.last_scan.update(status='research_filtered', reason=(
                            'Same-session research is available, but no actionable BUY candidates passed '
                            f"the common confidence score floor {research_filter['confidence_floor']:g}/100 "
                            'and existing research checks or candidate limit.'))
            except Exception as exc:
                self.last_scan["benchmark"] = str(exc)
                self.last_scan['benchmark_status'] = 'unavailable'
                self.last_scan.update(status='data_unavailable', reason='Benchmark or research data unavailable: ' + str(exc))
                picks = []
            self.last_scan['candidate_count'] = len(picks)
            for pick in picks:
                symbol = pick["symbol"]
                if symbol in held:
                    self.last_scan['held_candidates'].append(symbol)
                    continue
                try:
                    observation = observe(symbol)
                    if observation is None or symbol not in daily_cache:
                        continue
                    candidate, rejection = self._entry(pick, daily_cache[symbol], benchmark,
                                                       observation, previous_prices[symbol])
                    if candidate:
                        candidates.append(candidate)
                    else:
                        self.last_scan["entry_rejections"][symbol] = rejection
                except Exception as exc:
                    self.last_scan["entry_rejections"][symbol] = str(exc)
        # HTTP and calendar reads can take minutes. The ledger must judge data
        # freshness at commit time, not at the beginning of a slow scan. An
        # explicitly supplied time remains fixed for deterministic replay/tests.
        committed_at = now if fixed_time else self._utc(self.clock())
        if proposals_only:
            current_candidates = []
            for candidate in candidates:
                age = (committed_at - self._utc(candidate['observed_at'])).total_seconds()
                if 0 <= age <= 300:
                    current_candidates.append(candidate)
                else:
                    self.last_scan['entry_rejections'][candidate['symbol']] = 'Price became stale before proposal creation'
            candidates = current_candidates
        if self._session is not None and not self._session[0] <= committed_at < self._session[1]:
            candidates, observations = [], {}
            self.last_scan["deferred_outside_session"] = True
            self.last_scan.update(status='outside_session', reason='Session ended before the scan could commit')
        if candidates and getattr(self.agent.config, 'EVENT_RISK_ENABLED', False):
            permitted = []
            self.last_scan['event_risk_checks'] = {}
            for candidate in candidates:
                symbol = candidate['symbol']
                try:
                    if self.event_risk is None:
                        from event_risk import EventRiskService
                        self.event_risk = EventRiskService(config=self.agent.config)
                    check = self.event_risk.entry_check(symbol, 'trading', committed_at.to_pydatetime())
                except Exception as error:
                    required = bool(getattr(self.agent.config, 'EVENT_RISK_REQUIRE_EARNINGS', False))
                    check = {'eligible': not required,
                             'reasons': ['Required event calendar unavailable'] if required else [],
                             'coverage': {'status': 'unavailable', 'warnings': [type(error).__name__]}}
                self.last_scan['event_risk_checks'][symbol] = check
                if check['eligible']:
                    permitted.append(candidate)
                else:
                    self.last_scan['entry_rejections'][symbol] = '; '.join(check['reasons'])
            candidates = permitted
            if not fixed_time:
                committed_at = self._utc(self.clock())
                if self._session is not None and not self._session[0] <= committed_at < self._session[1]:
                    candidates, observations = [], {}
                    self.last_scan.update(status='outside_session', reason='Session ended during the event check')
        selected_run_id = (self.last_scan.get('research_filter') or {}).get('selected_run_id')
        if candidates and selected_run_id:
            # A slow quote/event request may overlap a newer research decision.
            # Recheck this exact batch; never substitute another batch's picks.
            current_symbols = {pick['symbol'] for pick in self._latest_candidates(
                committed_at, expected_run_id=selected_run_id)}
            candidates = [candidate for candidate in candidates if candidate['symbol'] in current_symbols]
        if candidates and not proposals_only:
            try:
                held_research = self._held_rotation_research(held, committed_at)
                for symbol in held:
                    if symbol in observations and symbol in held_research:
                        observations[symbol]['rotation_research'] = held_research[symbol]
            except Exception as error:
                # Missing comparison research only defers discretionary swaps;
                # protective exits and ordinary funded entries remain available.
                self.last_scan['rotation_research_error'] = type(error).__name__
        self.last_candidates, self.last_observations = list(candidates), dict(observations)
        self.last_scan['entry_candidates'] = len(candidates)
        self.last_scan['committed_at'] = committed_at.isoformat()
        if candidates:
            self.last_scan.update(status='proposals_ready' if proposals_only else 'entries_ready',
                                  reason='Entry conditions passed; paper approval still required' if proposals_only else
                                         'Entry candidates passed scanner checks; ledger risk checks still apply')
        elif self.last_scan['candidate_count'] and self.last_scan['status'] != 'outside_session':
            self.last_scan.update(status='partial_data' if self.last_scan['observation_errors'] else 'no_entry',
                                  reason='No entry candidates; some price/history checks unavailable' if self.last_scan['observation_errors'] else
                                         'No candidates met all trend, liquidity, price-trigger and stop-distance checks')
        if not candidates and self.last_scan['status'] != 'outside_session':
            event_reasons = [reason for check in self.last_scan.get('event_risk_checks', {}).values()
                             if not check['eligible'] for reason in check.get('reasons', [])]
            if event_reasons:
                self.last_scan.update(status='event_paused', reason='New entries paused by event review: '
                                      + '; '.join(dict.fromkeys(event_reasons))[:500])
        result = self.agent.swing_campaign.process_scan([] if proposals_only else candidates, observations,
                                                       now=committed_at.to_pydatetime())
        self.last_scan['ledger_rejections'] = result.get('rejections', [])
        self.last_scan['paper_entries_recorded'] = len(result.get('new_entries') or [])
        self.last_scan['paper_exits_recorded'] = len(result.get('new_exits') or [])
        if candidates and not proposals_only and self.last_scan['ledger_rejections'] and not self.last_scan['paper_entries_recorded']:
            self.last_scan.update(status='risk_limited', reason='Ledger checks rejected entries; see recorded rejection reasons')
        if proposals_only:
            return {**result, 'entry_proposals': list(candidates)}
        return result
