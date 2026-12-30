"""
Trading strategy engine with 6 signal legs:
  1. Momentum          – SMA crossovers, MACD, price momentum, ADX
  2. Mean Reversion    – RSI, Bollinger Bands, Stochastic, distance from SMA
  3. Breakout          – N-period high/low break with volume confirmation
  4. Volume / OBV      – Volume ratio + On-Balance Volume trend
  5. Fundamentals      – P/E, earnings growth, profit margin, revenue growth  (NEW)
  6. Relative Strength – Performance vs SPY                                   (NEW)

Market-regime overlay (VIX) modulates position sizing.
ATR-based dynamic stop losses adapt to each stock's volatility.
Earnings-awareness penalises risk when a report is imminent.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple
import logging
from data_provider import MarketDataProvider
from config import Config
from trade_presentation import trade_presentation


class TradingStrategy:
    """
    Swing / position trading strategies for WEEK and MONTH horizons.
    """

    def __init__(self, data_provider: MarketDataProvider):
        self.data_provider = data_provider
        self.config = Config()
        self.logger = logging.getLogger(__name__)
        # The provider owns VIX freshness and its five-minute cache.
        self._regime_cache: Optional[Dict] = None
        self._regime_cache_time: datetime = datetime.min

    # ── Public entry points ─────────────────────────────────────────

    def analyze_stock(self, symbol: str, horizon: str = 'WEEK',
                      quote_context: Optional[Dict] = None,
                      as_of: Optional[datetime] = None) -> Dict:
        """Comprehensive analysis of a stock for a given time horizon.

        Args:
            symbol: Ticker symbol
            horizon: 'WEEK' or 'MONTH'
        """
        try:
            horizon = horizon.upper()
            if horizon not in ('WEEK', 'MONTH'):
                horizon = 'WEEK'

            if quote_context is None:
                quote = self.data_provider.get_real_time_quote(symbol)
            else:
                # A targeted rescore may bypass the two-minute quote cache,
                # while retaining its non-price liquidity context. It never
                # authorizes a fill from an indicative quote or midpoint.
                cached = getattr(self.data_provider, '_quote_cache', {})
                cached = cached.get(symbol, {}) if isinstance(cached, dict) else {}
                quote = self._research_quote_context(symbol, cached, quote_context, as_of)
            if not quote:
                return {}
            clock = pd.Timestamp(as_of if as_of is not None else datetime.now(timezone.utc))
            if pd.isna(clock) or clock.tzinfo is None:
                raise ValueError('Research requires a timezone-aware analysis clock')

            # Fetch horizon-appropriate data
            data = self._get_data_for_horizon(symbol, horizon)
            if data is None or data.empty:
                return {}

            # Market regime
            regime = self._get_market_regime()

            # Run the 6 strategy legs
            momentum_signal = self._momentum_strategy(data, quote, horizon)
            reversal_signal = self._mean_reversion_strategy(data, quote, horizon)
            breakout_signal = self._breakout_strategy(data, quote, horizon, as_of=clock)
            volume_signal = self._volume_obv_strategy(data, quote, horizon)
            fundamental_signal = self._fundamentals_strategy(symbol)
            rs_signal = self._relative_strength_strategy(symbol, horizon)
            momentum_watch = self._momentum_watch_setup(data, quote, horizon=horizon, as_of=clock)
            if (quote_context is not None and momentum_watch.get('eligible')
                    and 'early_entry_setup' in quote):
                from gap_retest_shadow import validate_reclaim_quote

                reclaim = validate_reclaim_quote(
                    quote, {'reference_date': momentum_watch['reference_session_date'],
                            'prior_close': momentum_watch['prior_close'],
                            'resistance20': momentum_watch['resistance_20']}, clock,
                    feed=quote['feed'], cost_bps=getattr(self.config, 'SWING_CAMPAIGN_COST_BPS', 5))
                if reclaim:
                    momentum_watch['early_entry_setup'] = reclaim
            breakout_signal['momentum_watch'] = momentum_watch

            # Combine all 6
            combined_score = self._combine_signals(
                momentum_signal, reversal_signal, breakout_signal,
                volume_signal, fundamental_signal, rs_signal, horizon
            )
            momentum_watch['reinforcement_points'] = combined_score.get('setup_reinforcement_points', 0.0)

            # Risk assessment (includes earnings awareness)
            risk_score = self._assess_risk(data, quote, symbol, horizon)

            # Recommendation with ATR-based stops
            recommendation = self._generate_recommendation(
                combined_score, risk_score, quote, data, horizon, regime
            )

            return {
                'symbol': symbol,
                'horizon': horizon,
                'timestamp': datetime.now(),
                'current_price': quote.get('current_price', 0),
                'analysis_as_of': clock.isoformat(),
                'momentum_watch': momentum_watch,
                'quote_context': {key: quote.get(key) for key in
                                  ('current_price', 'previous_close', 'change_percent', 'observed_at',
                                   'source', 'feed', 'quote_kind', 'research_quote_override',
                                   'volume_data_status', 'volume_context_observed_at')},
                'data_quality': {
                    'quote': {key: quote.get(key) for key in
                              ('source', 'feed', 'data_status', 'observed_at', 'fetched_at',
                               'timestamp_precision', 'is_stale', 'reason', 'volume_coverage',
                               'quote_kind', 'research_quote_override', 'volume_data_status',
                               'volume_context_observed_at', 'execution_basis')},
                    'fundamentals': {key: fundamental_signal.get(key) for key in
                                     ('data_status', 'source', 'missing_fields', 'reason')},
                },
                'market_regime': regime,
                'macro_context': self._get_macro_context(),
                'signals': {
                    'momentum': momentum_signal,
                    'reversal': reversal_signal,
                    'breakout': breakout_signal,
                    'volume': volume_signal,
                    'fundamentals': fundamental_signal,
                    'relative_strength': rs_signal,
                    'combined_score': combined_score
                },
                'risk_score': risk_score,
                'recommendation': recommendation
            }

        except Exception as e:
            self.logger.error(f"Error analyzing {symbol} ({horizon}): {e}")
            return {}

    def analyze_stock_all_horizons(self, symbol: str) -> Dict:
        """Run analysis for WEEK and MONTH horizons."""
        results = {}
        for h in ('WEEK', 'MONTH'):
            analysis = self.analyze_stock(symbol, horizon=h)
            if analysis:
                results[h] = analysis
        return results

    # ── Helpers ──────────────────────────────────────────────────────

    def _get_market_regime(self) -> Dict:
        """Let the provider validate freshness; do not extend its cache here."""
        self._regime_cache = self.data_provider.get_market_regime()
        self._regime_cache_time = datetime.now()
        return self._regime_cache

    def _get_macro_context(self) -> Dict:
        """Context is informational and cannot interrupt technical analysis."""
        fetch = getattr(self.data_provider, 'get_macro_context', None)
        if callable(fetch):
            try:
                return fetch()
            except Exception as error:
                self.logger.warning(f'Macro context unavailable: {error}')
        return {
            'enabled': False, 'data_status': 'unavailable', 'series': {},
            'fetched_at': None, 'as_of': None, 'point_in_time': False,
            'affects_strategy': False,
            'reason': 'Macro context provider is unavailable',
        }

    def _get_data_for_horizon(self, symbol: str, horizon: str) -> Optional[pd.DataFrame]:
        if horizon == 'MONTH':
            return self.data_provider.get_weekly_data(symbol, period='1y')
        else:  # WEEK
            return self.data_provider.get_daily_data(symbol, period='3mo')

    def _research_quote_context(self, symbol, cached, context, as_of=None):
        """Accept a fresh, dated discovery quote; reject fallback timestamps."""
        if not isinstance(context, dict) or context.get('symbol') != symbol:
            return {}
        try:
            now = pd.Timestamp(as_of if as_of is not None else datetime.now(timezone.utc))
            observed = pd.Timestamp(context.get('observed_at') or context.get('timestamp'))
            price = context.get('current_price')
            price = float(price) if not isinstance(price, (bool, np.bool_)) else float('nan')
            feed = str(getattr(self.config, 'ALPACA_DATA_FEED', 'iex') or 'iex')
            if (pd.isna(now) or now.tzinfo is None or pd.isna(observed) or observed.tzinfo is None
                    or not np.isfinite(price) or price <= 0
                    or context.get('source') != 'alpaca_snapshot' or context.get('feed') != feed
                    or context.get('data_status') != 'available' or context.get('is_stale') is not False
                    or context.get('timestamp_precision') not in (None, 'instant')
                    or context.get('quote_kind') not in (None, 'latest_trade', 'bid_ask_midpoint')
                    or not 0 <= (now - observed).total_seconds() <= 120
                    or observed.tz_convert('America/New_York').date() != now.tz_convert('America/New_York').date()):
                return {}
            quote = dict(cached) if isinstance(cached, dict) else {}
            old_volume_time = quote.get('volume_observed_at') or quote.get('observed_at') or quote.get('timestamp')
            volume = None
            try:
                volume_time = pd.Timestamp(old_volume_time)
                candidate_volume = quote.get('volume')
                candidate_volume = float(candidate_volume) if not isinstance(candidate_volume, (bool, np.bool_)) else float('nan')
                if (quote.get('source') == 'alpaca_snapshot' and quote.get('feed') == feed
                        and pd.notna(volume_time) and volume_time.tzinfo is not None
                        and 0 <= (now-volume_time).total_seconds() <= 120
                        and volume_time.tz_convert('America/New_York').date() == now.tz_convert('America/New_York').date()
                        and np.isfinite(candidate_volume) and candidate_volume >= 0):
                    volume = candidate_volume
                    old_volume_time = volume_time.isoformat()
            except (TypeError, ValueError, OverflowError):
                pass
            quote.pop('early_entry_setup', None)
            quote.update(context)
            quote.update(current_price=price, observed_at=observed.isoformat(),
                         timestamp=observed.floor('us').to_pydatetime(), research_quote_override=True,
                         execution_basis='Discovery/research quote only; funded entries require a completed trade bar',
                         volume=volume, volume_context_observed_at=old_volume_time if volume is not None else None,
                         volume_data_status='available' if volume is not None else 'unavailable',
                         previous_close=None, change=None, change_percent=None)
            # A missing prior close or same-session volume is unknown, never
            # carried across sessions from the older cached research quote.
            previous = context.get('previous_close')
            if previous is not None and not isinstance(previous, (bool, np.bool_)):
                previous = float(previous)
                if np.isfinite(previous) and previous > 0:
                    quote.update(previous_close=previous, change=price-previous,
                                 change_percent=100*(price/previous-1))
            return quote
        except (TypeError, ValueError, OverflowError):
            return {}

    @staticmethod
    def _completed_reference(data, clock):
        """Use daily session labels strictly before the analysis New York date."""
        day = clock.tz_convert('America/New_York').date()
        positions, labels = [], []
        for index, value in enumerate(data.index):
            if isinstance(value, (int, float, bool, np.integer, np.floating, np.bool_)):
                continue
            try:
                stamp = pd.Timestamp(value)
                if pd.notna(stamp) and stamp.date() < day:
                    positions.append(index)
                    labels.append(stamp.date())
            except (TypeError, ValueError, OverflowError):
                continue
        frame = data.iloc[positions].copy()
        frame.index = pd.Index(labels)
        return frame[~frame.index.duplicated(keep='last')].sort_index()

    def _momentum_watch_setup(self, data, quote, horizon='WEEK', as_of=None):
        """Describe a completed-session tightening setup, not a price forecast.

        Existing trend/relative-strength legs are gates, never extra votes.
        Only the new range-contraction evidence can reinforce an already BUY
        decision, by at most four provisional strength points. Today's partial
        daily range/volume and a subsequent large gain cannot supply evidence.
        """
        result = {'version': 1, 'eligible': False, 'setup_qualified': False,
                  'reinforcement_points': 0.0, 'maximum_reinforcement_points': 4.0,
                  'resistance_20': None, 'resistance_30': None, 'prior_close': None,
                  'atr': None, 'reference_session_date': None,
                  'reference_basis': 'completed_daily_sessions',
                  'calibrated_probability': False,
                  'reason': 'Completed WEEK setup evidence unavailable'}
        if horizon != 'WEEK' or data is None or data.empty:
            return result
        try:
            clock = pd.Timestamp(as_of if as_of is not None else datetime.now(timezone.utc))
            if pd.isna(clock) or clock.tzinfo is None:
                return result
            day = clock.tz_convert('America/New_York').date()
            result['analysis_session_date'] = day.isoformat()
            frame = self._completed_reference(data, clock)
            columns = ['High', 'Low', 'Close', 'Volume']
            frame = frame[columns].apply(pd.to_numeric, errors='coerce')
            if (len(frame) < 30 or not np.isfinite(frame.to_numpy()).all()
                    or not (frame[['High', 'Low', 'Close']] > 0).all().all()
                    or not (frame['High'] >= frame['Close']).all()
                    or not (frame['Close'] >= frame['Low']).all() or not (frame['Volume'] >= 0).all()):
                return result
            close = frame['Close']
            ranges = pd.concat([frame['High']-frame['Low'],
                                (frame['High']-close.shift()).abs(),
                                (frame['Low']-close.shift()).abs()], axis=1).max(axis=1)
            resistance20 = float(frame['High'].tail(20).max())
            resistance30 = float(frame['High'].tail(30).max())
            prior_close, atr = float(close.iloc[-1]), float(ranges.tail(14).mean())
            result.update(resistance_20=resistance20, resistance_30=resistance30,
                          prior_close=prior_close, atr=atr,
                          reference_session_date=frame.index[-1].isoformat())
            # Keep usable reference levels even for rejected/extended setups.
            source = self._research_quote_context(str(quote.get('symbol') or ''), {}, quote, clock)
            if not source or not 0 < (day-frame.index[-1]).days <= 7:
                result['reason'] = 'Fresh dated quote or recent completed reference unavailable'
                return result
            result['eligible'] = True
            price = source['current_price']
            rise = price/prior_close-1
            prior_range = float(ranges.iloc[-20:-5].mean())
            contraction = float(ranges.tail(5).mean()/prior_range) if prior_range > 0 else None
            width = float((frame['High'].tail(5).max()-frame['Low'].tail(5).min())/prior_close)
            ema = close.ewm(span=20, adjust=False).mean()
            result.update(range_contraction_ratio=contraction, five_session_range_pct=100*width,
                          change_from_prior_close_pct=100*rise,
                          volume_basis='Completed sessions only; current partial volume is not a precursor')
            near_level = .98*resistance20 <= price <= 1.002*resistance20
            tight = contraction is not None and contraction <= .75 and width <= .06
            trending = prior_close >= ema.iloc[-1] >= ema.iloc[-6]
            liquid = float((close*frame['Volume']).tail(20).median()) >= 5_000_000
            if not (near_level and -.01 <= rise <= .02 and tight and trending and liquid):
                result['reason'] = 'No qualified pre-breakout contraction; levels remain available for rescoring'
                return result
            market = self.data_provider.get_daily_data('SPY', period='1y')
            if market is None or market.empty:
                result['reason'] = 'Completed market comparison unavailable'
                return result
            market = self._completed_reference(market, clock)
            market_close = pd.to_numeric(market['Close'], errors='coerce')
            if (len(market_close) < 200 or market.index[-1] != frame.index[-1]
                    or not np.isfinite(market_close.to_numpy()).all() or not (market_close > 0).all()):
                result['reason'] = 'Completed market comparison is incomplete or misaligned'
                return result
            matched = pd.concat([close.rename('stock'), market_close.rename('market')], axis=1).dropna()
            if len(matched) < 21:
                result['reason'] = 'Insufficient aligned completed relative-strength history'
                return result
            returns = matched.iloc[-1]/matched.iloc[-21]-1
            market_ok = (market_close.iloc[-1] > market_close.tail(200).mean()
                         and market_close.iloc[-1] >= market_close.iloc[-21])
            outperforming = returns['stock'] > max(0, returns['market'])
            result.update(completed_stock_return_pct=100*float(returns['stock']),
                          completed_market_return_pct=100*float(returns['market']),
                          relative_strength_sessions=20,
                          market_reference_session_date=market.index[-1].isoformat(),
                          market_uptrend=bool(market_ok), completed_outperformance=bool(outperforming))
            result['setup_qualified'] = bool(market_ok and outperforming)
            result['reason'] = ('Tight completed-session consolidation near resistance with completed-market support; not a price prediction'
                                if result['setup_qualified'] else 'Completed market trend or relative strength does not confirm the setup')
        except Exception:
            # Optional setup discovery must never erase the six-leg analysis.
            result['reason'] = 'Setup evidence is incomplete or invalid; no reinforcement'
        return result

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # STRATEGY 1: Momentum
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _momentum_strategy(self, data: pd.DataFrame, quote: Dict, horizon: str = 'WEEK') -> Dict:
        if data.empty or len(data) < 20:
            return {'signal': 'HOLD', 'strength': 0, 'score': 0, 'reasons': ['Insufficient data']}

        latest = data.iloc[-1]
        current_price = quote.get('current_price', latest['Close'])

        above_sma20 = current_price > latest.get('SMA_20', 0)
        above_sma50 = current_price > latest.get('SMA_50', 0)
        above_sma200 = current_price > latest.get('SMA_200', 0) if latest.get('SMA_200', 0) > 0 else None

        macd_bullish = (latest.get('MACD', 0) > latest.get('MACD_Signal', 0) and
                       latest.get('MACD_Histogram', 0) > 0)
        macd_bearish = (latest.get('MACD', 0) < latest.get('MACD_Signal', 0) and
                       latest.get('MACD_Histogram', 0) < 0)

        lookback = 5 if horizon == 'WEEK' else 4
        if len(data) >= lookback:
            price_momentum = (current_price - data.iloc[-lookback]['Close']) / data.iloc[-lookback]['Close'] * 100
        else:
            price_momentum = 0

        adx = latest.get('ADX', 0)
        strong_trend = adx > 25

        score = 0
        reasons = []

        # SMA alignment (trend structure)
        if above_sma200 is not None:
            if above_sma20 and above_sma50 and above_sma200:
                score += 3
                reasons.append("Above SMA20/50/200 — strong uptrend")
            elif above_sma20 and above_sma50:
                score += 2
                reasons.append("Above SMA20/50")
            elif above_sma20:
                score += 1
                reasons.append("Above SMA20")
            elif not above_sma20 and not above_sma50 and not above_sma200:
                score -= 2
                reasons.append("Below all key moving averages")
            elif not above_sma20 and not above_sma50:
                score -= 1
                reasons.append("Below SMA20 and SMA50")
        else:
            if above_sma20 and above_sma50:
                score += 2
                reasons.append("Above SMA20/50")
            elif not above_sma20 and not above_sma50:
                score -= 1
                reasons.append("Below key moving averages")

        # MACD
        if macd_bullish:
            score += 2
            reasons.append("MACD bullish crossover")
        elif macd_bearish:
            score -= 2
            reasons.append("MACD bearish crossover")

        # Momentum thresholds by horizon
        mom_strong = 4.0 if horizon == 'WEEK' else 6.0
        mom_mild = 1.5 if horizon == 'WEEK' else 2.5

        if price_momentum > mom_strong:
            score += 2
            reasons.append(f"Strong momentum ({price_momentum:.1f}%)")
        elif price_momentum > mom_mild:
            score += 1
            reasons.append(f"Positive momentum ({price_momentum:.1f}%)")
        elif price_momentum < -mom_strong:
            score -= 2
            reasons.append(f"Strong negative momentum ({price_momentum:.1f}%)")
        elif price_momentum < -mom_mild:
            score -= 1
            reasons.append(f"Negative momentum ({price_momentum:.1f}%)")

        # ADX confirmation
        if strong_trend and abs(score) >= 2:
            score += 1 if score > 0 else -1
            reasons.append(f"Strong trend confirmed (ADX {adx:.0f})")

        # Downtrend detection
        if len(data) >= 10:
            recent_highs = data['High'].tail(10)
            if (recent_highs.iloc[-1] < recent_highs.iloc[-2] < recent_highs.iloc[-3]
                    and price_momentum < -1):
                score -= 1
                reasons.append("Downtrend detected (lower highs)")

        if score >= 2:
            signal = 'BUY'
        elif score <= -2:
            signal = 'SELL'
        else:
            signal = 'HOLD'

        return {
            'signal': signal,
            'strength': min(abs(score) / 9 * 100, 100),
            'score': score,
            'reasons': reasons,
            'momentum': price_momentum
        }

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # STRATEGY 2: Mean Reversion (+ Stochastic)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _mean_reversion_strategy(self, data: pd.DataFrame, quote: Dict, horizon: str = 'WEEK') -> Dict:
        if data.empty or len(data) < 20:
            return {'signal': 'HOLD', 'strength': 0, 'score': 0, 'reasons': ['Insufficient data']}

        latest = data.iloc[-1]
        current_price = quote.get('current_price', latest['Close'])

        rsi = latest.get('RSI', 50)
        stoch_k = latest.get('Stoch_K', 50)
        stoch_d = latest.get('Stoch_D', 50)

        bb_upper = latest.get('BB_Upper', 0)
        bb_lower = latest.get('BB_Lower', 0)
        bb_position = 0
        if bb_upper and bb_lower and bb_upper != bb_lower:
            bb_position = (current_price - bb_lower) / (bb_upper - bb_lower)

        sma20 = latest.get('SMA_20', 0)
        distance_from_sma = (current_price - sma20) / sma20 * 100 if sma20 else 0

        score = 0
        reasons = []

        # RSI
        if rsi < self.config.RSI_OVERSOLD:
            score += 3
            reasons.append(f"RSI oversold ({rsi:.1f})")
        elif rsi > self.config.RSI_OVERBOUGHT:
            score -= 3
            reasons.append(f"RSI overbought ({rsi:.1f})")

        # Stochastic confirmation
        if stoch_k < 20 and stoch_d < 20:
            score += 2
            reasons.append(f"Stochastic oversold (K={stoch_k:.0f}, D={stoch_d:.0f})")
        elif stoch_k > 80 and stoch_d > 80:
            score -= 2
            reasons.append(f"Stochastic overbought (K={stoch_k:.0f}, D={stoch_d:.0f})")
        # Stochastic crossover
        if stoch_k > stoch_d and stoch_k < 30:
            score += 1
            reasons.append("Stochastic bullish crossover in oversold zone")
        elif stoch_k < stoch_d and stoch_k > 70:
            score -= 1
            reasons.append("Stochastic bearish crossover in overbought zone")

        # Bollinger Bands
        if bb_position < 0.10:
            score += 2
            reasons.append("At Bollinger lower band")
        elif bb_position > 0.90:
            score -= 2
            reasons.append("At Bollinger upper band")

        # Distance from SMA
        dist_thresh = 4 if horizon == 'WEEK' else 6
        if distance_from_sma < -dist_thresh:
            score += 1
            reasons.append(f"Significantly below SMA20 ({distance_from_sma:.1f}%)")
        elif distance_from_sma > dist_thresh:
            score -= 1
            reasons.append(f"Significantly above SMA20 ({distance_from_sma:.1f}%)")

        if score >= 2:
            signal = 'BUY'
        elif score <= -2:
            signal = 'SELL'
        else:
            signal = 'HOLD'

        return {
            'signal': signal,
            'strength': min(abs(score) / 8 * 100, 100),
            'score': score,
            'reasons': reasons,
            'rsi': rsi,
            'stochastic': {'k': stoch_k, 'd': stoch_d},
            'bb_position': bb_position
        }

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # STRATEGY 3: Breakout
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _breakout_strategy(self, data: pd.DataFrame, quote: Dict, horizon: str = 'WEEK',
                           as_of: Optional[datetime] = None) -> Dict:
        reference = data
        session_day = None
        if horizon == 'WEEK' and not data.empty:
            # Daily indexes label exchange sessions. Today's partial candle
            # must not raise its own breakout boundary or dilute completed-day
            # volume. Match the funded scanner's prior-session convention.
            clock = pd.Timestamp(as_of if as_of is not None else datetime.now(timezone.utc))
            if pd.isna(clock) or clock.tzinfo is None:
                raise ValueError('Breakout analysis requires a timezone-aware clock')
            session_day = clock.tz_convert('America/New_York').date()
            reference = self._completed_reference(data, clock)

        if reference.empty or len(reference) < 20:
            return {'signal': 'HOLD', 'strength': 0, 'score': 0, 'reasons': ['Insufficient data']}

        current_price = quote.get('current_price', reference.iloc[-1]['Close'])

        lookback = 30 if horizon == 'WEEK' else 40
        lookback = min(lookback, len(reference))

        high_n = reference['High'].tail(lookback).max()
        low_n = reference['Low'].tail(lookback).min()

        avg_volume = reference['Volume'].tail(20).mean()
        recent_volume = reference['Volume'].tail(3).mean()
        volume_confirmation = recent_volume > avg_volume * 1.5

        # 52-week proximity
        pct_from_high = reference.iloc[-1].get('Pct_from_52w_high', 0)

        score = 0
        reasons = []

        resistance_breakout = current_price > high_n * 1.002
        support_breakdown = current_price < low_n * 0.998

        if resistance_breakout and volume_confirmation:
            score += 4
            reasons.append("Resistance breakout with volume confirmation")
        elif resistance_breakout:
            score += 2
            reasons.append("Resistance breakout (weak volume)")

        if support_breakdown and volume_confirmation:
            score -= 4
            reasons.append("Support breakdown with volume")
        elif support_breakdown:
            score -= 2
            reasons.append("Support breakdown (weak volume)")

        # Near 52-week high is bullish for momentum breakout
        if pct_from_high is not None and pct_from_high > -3:
            score += 1
            reasons.append(f"Near 52-week high ({pct_from_high:.1f}%)")

        if score >= 2:
            signal = 'BUY'
        elif score <= -2:
            signal = 'SELL'
        else:
            signal = 'HOLD'

        result = {
            'signal': signal,
            'strength': min(abs(score) / 5 * 100, 100),
            'score': score,
            'reasons': reasons,
            'resistance': high_n,
            'support': low_n,
            'volume_confirmation': volume_confirmation,
            'pct_from_52w_high': pct_from_high
        }
        if session_day is not None:
            result.update(reference_basis='completed_daily_sessions',
                          reference_session_date=reference.index[-1].isoformat(),
                          analysis_session_date=session_day.isoformat(),
                          reference_lookback_sessions=lookback)
        return result

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # STRATEGY 4: Volume + OBV
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _volume_obv_strategy(self, data: pd.DataFrame, quote: Dict, horizon: str = 'WEEK') -> Dict:
        if data.empty or len(data) < 20:
            return {'signal': 'HOLD', 'strength': 0, 'score': 0, 'reasons': ['Insufficient data']}

        latest = data.iloc[-1]
        if quote.get('research_quote_override') and (quote.get('volume') is None or quote.get('change_percent') is None):
            return {'signal': 'HOLD', 'strength': 0, 'score': 0,
                    'data_status': 'unavailable',
                    'reasons': ['Fresh same-session volume or prior close unavailable; volume evidence is neutral']}
        current_volume = quote.get('volume', latest['Volume'])
        avg_volume_20 = data['Volume'].tail(20).mean()
        volume_ratio = current_volume / avg_volume_20 if avg_volume_20 > 0 else 1

        price_change = quote.get('change_percent', 0)

        # OBV trend
        obv = latest.get('OBV', 0)
        obv_sma = latest.get('OBV_SMA', 0)
        obv_bullish = obv > obv_sma
        obv_bearish = obv < obv_sma

        score = 0
        reasons = []

        # Volume ratio
        if volume_ratio > 3:
            score += 3
            reasons.append(f"Extremely high volume ({volume_ratio:.1f}× avg)")
        elif volume_ratio > 2:
            score += 2
            reasons.append(f"High volume ({volume_ratio:.1f}× avg)")
        elif volume_ratio > 1.5:
            score += 1
            reasons.append(f"Above average volume ({volume_ratio:.1f}× avg)")

        # Price + volume agreement
        if price_change > 1 and volume_ratio > 1.5:
            score += 1
            reasons.append("Volume confirms price move up")
        elif price_change < -1 and volume_ratio > 1.5:
            score -= 1
            reasons.append("Volume confirms price move down")

        # Low volume warning
        if volume_ratio < 0.5:
            score -= 1
            reasons.append("Low volume — lack of interest")

        # OBV trend
        if obv_bullish:
            score += 1
            reasons.append("OBV trending up (accumulation)")
        elif obv_bearish:
            score -= 1
            reasons.append("OBV trending down (distribution)")

        # OBV divergence (price up but OBV down = bearish divergence)
        if price_change > 0 and obv_bearish:
            score -= 1
            reasons.append("Bearish OBV divergence (price up, volume out)")
        elif price_change < 0 and obv_bullish:
            score += 1
            reasons.append("Bullish OBV divergence (price down, volume in)")

        signal = 'HOLD'
        if score >= 2:
            signal = 'BUY' if price_change >= 0 else 'SELL'
        elif score <= -2:
            signal = 'SELL' if price_change <= 0 else 'HOLD'

        return {
            'signal': signal,
            'strength': min(abs(score) / 6 * 100, 100),
            'score': score,
            'reasons': reasons,
            'volume_ratio': volume_ratio,
            'obv_bullish': obv_bullish
        }

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # STRATEGY 5: Fundamentals  ★ NEW
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _fundamentals_strategy(self, symbol: str) -> Dict:
        """Score a stock based on fundamental quality."""
        try:
            fund = self.data_provider.get_stock_fundamentals(symbol)
            if not fund or fund.get('data_status') == 'unavailable':
                return {'signal': 'HOLD', 'strength': 0, 'score': 0,
                        'data_status': 'unavailable', 'source': fund.get('source') if fund else None,
                        'missing_fields': fund.get('missing_fields', []) if fund else [],
                        'reason': 'Fundamental data unavailable; financial quality has not been verified',
                        'reasons': ['Fundamental data unavailable; financial quality has not been verified']}

            score = 0
            reasons = []
            if fund.get('data_status') == 'partial':
                reasons.append('Partial fundamental coverage; missing financial fields are unknown')

            # P/E ratio
            pe = fund.get('pe_ratio') or 0
            if 0 < pe < 15:
                score += 2
                reasons.append(f"Attractive P/E ({pe:.1f})")
            elif 0 < pe < 25:
                score += 1
                reasons.append(f"Reasonable P/E ({pe:.1f})")
            elif pe > self.config.MAX_PE_RATIO:
                score -= 2
                reasons.append(f"Very high P/E ({pe:.1f})")
            elif pe > 40:
                score -= 1
                reasons.append(f"Elevated P/E ({pe:.1f})")

            # Earnings growth
            eg = fund.get('earnings_growth', 0) or 0
            if eg > 0.20:
                score += 2
                reasons.append(f"Strong earnings growth ({eg*100:.0f}%)")
            elif eg > 0.05:
                score += 1
                reasons.append(f"Positive earnings growth ({eg*100:.0f}%)")
            elif eg < -0.10:
                score -= 1
                reasons.append(f"Earnings declining ({eg*100:.0f}%)")

            # Revenue growth
            rg = fund.get('revenue_growth', 0) or 0
            if rg > 0.15:
                score += 1
                reasons.append(f"Strong revenue growth ({rg*100:.0f}%)")
            elif rg < -0.05:
                score -= 1
                reasons.append(f"Revenue declining ({rg*100:.0f}%)")

            # Profit margins
            pm = fund.get('profit_margin', 0) or 0
            if pm > 0.20:
                score += 1
                reasons.append(f"High profit margin ({pm*100:.0f}%)")
            elif pm < 0:
                score -= 1
                reasons.append(f"Unprofitable (margin {pm*100:.0f}%)")

            # ROE
            roe = fund.get('return_on_equity', 0) or 0
            if roe > 0.15:
                score += 1
                reasons.append(f"Strong ROE ({roe*100:.0f}%)")
            elif roe < 0:
                score -= 1
                reasons.append(f"Negative ROE ({roe*100:.0f}%)")

            # Debt-to-equity
            de = fund.get('debt_to_equity', 0) or 0
            if 0 < de < 50:
                score += 1
                reasons.append(f"Low debt (D/E {de:.0f})")
            elif de > 200:
                score -= 1
                reasons.append(f"High debt (D/E {de:.0f})")

            # Market cap filter
            mc = fund.get('market_cap', 0) or 0
            if mc < self.config.MIN_MARKET_CAP and mc > 0:
                score -= 1
                reasons.append(f"Small cap (${mc/1e6:.0f}M)")

            if score >= 2:
                signal = 'BUY'
            elif score <= -2:
                signal = 'SELL'
            else:
                signal = 'HOLD'

            return {
                'signal': signal,
                'strength': min(abs(score) / 7 * 100, 100),
                'score': score,
                'reasons': reasons,
                'pe_ratio': fund.get('pe_ratio'),
                'earnings_growth': fund.get('earnings_growth'),
                'profit_margin': fund.get('profit_margin'),
                'sector': fund.get('sector') or 'Unknown',
                'data_status': fund.get('data_status', 'unverified'),
                'source': fund.get('source'), 'missing_fields': fund.get('missing_fields', []),
                'reason': fund.get('reason')
            }

        except Exception as e:
            self.logger.error(f"Error in fundamentals strategy for {symbol}: {e}")
            return {'signal': 'HOLD', 'strength': 0, 'score': 0, 'reasons': [f'Error: {e}']}

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # STRATEGY 6: Relative Strength vs SPY  ★ NEW
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _relative_strength_strategy(self, symbol: str, horizon: str = 'WEEK') -> Dict:
        """Compare stock performance to SPY."""
        try:
            period = '3mo' if horizon == 'WEEK' else '6mo'
            rs = self.data_provider.get_relative_strength(symbol, period=period)
            if not rs:
                return {'signal': 'HOLD', 'strength': 0, 'score': 0, 'reasons': ['No RS data']}

            relative = rs.get('relative_strength', 0)
            stock_ret = rs.get('stock_return', 0)
            spy_ret = rs.get('spy_return', 0)

            score = 0
            reasons = []

            if relative > 10:
                score += 3
                reasons.append(f"Strong outperformance vs SPY (+{relative:.1f}%)")
            elif relative > 5:
                score += 2
                reasons.append(f"Outperforming SPY (+{relative:.1f}%)")
            elif relative > 0:
                score += 1
                reasons.append(f"Slightly outperforming SPY (+{relative:.1f}%)")
            elif relative < -10:
                score -= 2
                reasons.append(f"Significantly underperforming SPY ({relative:.1f}%)")
            elif relative < -5:
                score -= 1
                reasons.append(f"Underperforming SPY ({relative:.1f}%)")

            if score >= 2:
                signal = 'BUY'
            elif score <= -1:
                signal = 'SELL'
            else:
                signal = 'HOLD'

            return {
                'signal': signal,
                'strength': min(abs(score) / 3 * 100, 100),
                'score': score,
                'reasons': reasons,
                'stock_return': stock_ret,
                'spy_return': spy_ret,
                'relative_strength': relative
            }

        except Exception as e:
            self.logger.error(f"Error in RS strategy for {symbol}: {e}")
            return {'signal': 'HOLD', 'strength': 0, 'score': 0, 'reasons': [f'Error: {e}']}

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Signal combiner (6 legs)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _combine_signals(self, momentum: Dict, reversal: Dict, breakout: Dict,
                         volume: Dict, fundamentals: Dict, relative_strength: Dict,
                         horizon: str = 'WEEK') -> Dict:
        """Combine 6 strategy signals into one recommendation."""

        # Weights differ by horizon
        if horizon == 'MONTH':
            # Position trading: fundamentals & RS weigh more
            weights = {
                'momentum': 0.15, 'reversal': 0.10, 'breakout': 0.15,
                'volume': 0.10, 'fundamentals': 0.25, 'relative_strength': 0.25
            }
        else:  # WEEK
            # Swing trading: technicals still dominate, but fundamentals matter
            weights = {
                'momentum': 0.20, 'reversal': 0.15, 'breakout': 0.20,
                'volume': 0.10, 'fundamentals': 0.15, 'relative_strength': 0.20
            }

        signal_map = {'BUY': 1, 'SELL': -1, 'HOLD': 0}

        strategies = {
            'momentum': momentum,
            'reversal': reversal,
            'breakout': breakout,
            'volume': volume,
            'fundamentals': fundamentals,
            'relative_strength': relative_strength
        }

        signals = {
            name: signal_map.get(strat.get('signal', 'HOLD'), 0)
            for name, strat in strategies.items()
        }

        weighted_score = sum(
            signals[name] * weights[name] * max(strategies[name].get('strength', 0) / 100, 0.5)
            for name in strategies
        )

        threshold = 0.12

        if weighted_score > threshold:
            final_signal = 'BUY'
        elif weighted_score < -threshold:
            final_signal = 'SELL'
        else:
            final_signal = 'HOLD'

        buy_count = sum(1 for v in signals.values() if v > 0)
        sell_count = sum(1 for v in signals.values() if v < 0)

        if final_signal == 'BUY' and buy_count < 2:
            final_signal = 'HOLD'
        if final_signal == 'SELL' and sell_count < 2:
            final_signal = 'HOLD'

        base_score = weighted_score
        reinforcement = 0.0
        reinforcement_source = None
        setup = breakout.get('momentum_watch') or {}
        if (horizon == 'WEEK' and final_signal == 'BUY' and buy_count >= 2
                and breakout.get('signal') == 'HOLD'
                and getattr(getattr(self, 'config', None), 'SWING_MOMENTUM_PRECURSOR_ENABLED', False)
                and setup.get('eligible') is True):
            # The evidence adds no seventh vote and cannot flip HOLD/SELL.
            # One overlay covers either setup; an actual breakout has its own leg.
            if setup.get('early_entry_setup'):
                reinforcement_source = 'prebreakout_reclaim'
            elif setup.get('setup_qualified') is True:
                reinforcement_source = 'completed_session_contraction'
            if reinforcement_source:
                reinforcement = 4.0
                weighted_score = min(1.0, weighted_score + reinforcement/100)

        if abs(weighted_score) > 0.12:
            self.logger.info(
                f"Signal ({horizon}): {final_signal} (score: {weighted_score:.3f}, "
                f"buy_agree: {buy_count}, sell_agree: {sell_count})"
            )

        return {
            'signal': final_signal,
            'score': weighted_score,
            'strength': min(abs(weighted_score) * 100, 100),
            'base_score': base_score,
            'base_strength': min(abs(base_score) * 100, 100),
            'setup_reinforcement_points': reinforcement,
            'setup_reinforcement_source': reinforcement_source,
            'score_version': 'six_leg_setup_v2',
            'individual_signals': signals,
            'buy_agreement': buy_count,
            'sell_agreement': sell_count,
            'strategy_details': strategies
        }

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Risk assessment (with earnings awareness)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _assess_risk(self, data: pd.DataFrame, quote: Dict,
                     symbol: str, horizon: str = 'WEEK') -> Dict:
        risk_factors = []
        risk_score = 0

        current_price = quote.get('current_price', 0)

        # Volatility
        if not data.empty and len(data) >= 20:
            returns = data['Close'].pct_change().dropna()
            volatility = returns.std() * np.sqrt(252) * 100

            vol_high = 40 if horizon == 'WEEK' else 35
            vol_mod = 25 if horizon == 'WEEK' else 20

            if volatility > vol_high:
                risk_score += 3
                risk_factors.append(f"High volatility ({volatility:.1f}%)")
            elif volatility > vol_mod:
                risk_score += 2
                risk_factors.append(f"Moderate volatility ({volatility:.1f}%)")

        # Low volume / liquidity
        volume = quote.get('volume', 0)
        avg_volume = quote.get('avg_volume', 0)
        if avg_volume and volume is not None and volume < avg_volume * 0.5:
            risk_score += 1
            risk_factors.append("Low volume — liquidity risk")

        # Market cap
        market_cap = quote.get('market_cap', 0)
        if market_cap and market_cap < 1e9:
            risk_score += 2
            risk_factors.append("Small cap stock — higher risk")
        elif market_cap and market_cap < 5e9:
            risk_score += 1
            risk_factors.append("Mid-small cap")

        # ── Earnings proximity ── NEW ──────────────────────
        try:
            earnings_date = self.data_provider.get_next_earnings_date(symbol)
            if earnings_date:
                # Sources may return aware datetimes; normalize before comparing.
                stamp = pd.Timestamp(earnings_date)
                stamp = stamp.tz_localize('America/New_York') if stamp.tzinfo is None else stamp
                days_to_earnings = (stamp.tz_convert('America/New_York').date()
                                    - pd.Timestamp.now(tz='America/New_York').date()).days
                if 0 <= days_to_earnings <= 3:
                    risk_score += 3
                    risk_factors.append(f"Earnings in {days_to_earnings} days — HIGH RISK")
                elif 0 <= days_to_earnings <= 7:
                    risk_score += 2
                    risk_factors.append(f"Earnings in {days_to_earnings} days")
                elif 0 <= days_to_earnings <= 14:
                    risk_score += 1
                    risk_factors.append(f"Earnings in {days_to_earnings} days")
            else:
                risk_factors.append('Earnings calendar unavailable; event risk is not cleared')
        except Exception:
            risk_factors.append('Earnings calendar unavailable; event risk is not cleared')

        # Market regime penalty
        regime = self._get_market_regime()
        if regime.get('regime') == 'HIGH_VOL':
            risk_score += 1
            risk_factors.append(f"High VIX ({regime.get('vix', 0):.1f})")
        elif regime.get('regime') == 'EXTREME_FEAR':
            risk_score += 2
            risk_factors.append(f"Extreme fear (VIX {regime.get('vix', 0):.1f})")
        elif regime.get('regime') == 'UNKNOWN':
            risk_factors.append(
                'VIX data unavailable or stale; market regime is unknown')

        return {
            'score': risk_score,
            'level': 'HIGH' if risk_score >= 5 else 'MEDIUM' if risk_score >= 3 else 'LOW',
            'factors': risk_factors
        }

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Recommendation with ATR-based stops
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _generate_recommendation(self, combined_signal: Dict, risk_assessment: Dict,
                                  quote: Dict, data: pd.DataFrame,
                                  horizon: str = 'WEEK',
                                  regime: Optional[Dict] = None) -> Dict:
        signal = combined_signal.get('signal', 'HOLD')
        signal_strength = combined_signal.get('strength', 0)
        risk_score = risk_assessment.get('score', 0)
        current_price = quote.get('current_price', 0)

        hp = self.config.get_horizon_params(horizon)

        # ── ATR-based dynamic stops ────────────────────────
        atr = 0
        if not data.empty:
            atr = float(data.iloc[-1].get('ATR', 0))

        if atr > 0 and current_price > 0:
            # Use ATR multipliers from config
            stop_loss_distance = atr * hp['atr_sl_mult']
            take_profit_distance = atr * hp['atr_tp_mult']
            # Clamp to percentage-based limits as floor/ceiling
            min_sl = current_price * hp['stop_loss_pct']
            min_tp = current_price * hp['take_profit_pct']
            stop_loss_distance = max(stop_loss_distance, min_sl)
            take_profit_distance = max(take_profit_distance, min_tp)
        else:
            stop_loss_distance = current_price * hp['stop_loss_pct']
            take_profit_distance = current_price * hp['take_profit_pct']

        # ── Position sizing ────────────────────────────────
        base_position_size = self.config.MAX_POSITION_SIZE

        # Risk-based multiplier
        if risk_score >= 5:
            risk_mult = 0.25
        elif risk_score >= 3:
            risk_mult = 0.5
        else:
            risk_mult = 0.8

        # Signal strength multiplier
        strength_mult = signal_strength / 100

        # Market regime multiplier
        regime_mult = 1.0
        if regime:
            regime_mult = regime.get('position_multiplier', 1.0)

        recommended_size = base_position_size * risk_mult * strength_mult * regime_mult

        # Stop / take-profit prices (always compute so HOLD signals show levels too)
        if signal == 'SELL' and current_price:
            stop_loss_price = current_price + stop_loss_distance
            take_profit_price = current_price - take_profit_distance
        elif current_price:
            stop_loss_price = current_price - stop_loss_distance
            take_profit_price = current_price + take_profit_distance
        else:
            stop_loss_price = 0
            take_profit_price = 0

        return {
            'action': signal,
            'confidence': signal_strength,
            'score_components': {
                'version': combined_signal.get('score_version', 'six_leg_v1'),
                'base_strength': combined_signal.get('base_strength', signal_strength),
                'setup_reinforcement_points': combined_signal.get('setup_reinforcement_points', 0.0),
                'setup_reinforcement_source': combined_signal.get('setup_reinforcement_source'),
                'adjusted_strength': signal_strength,
                'calibrated_probability': False,
            },
            'position_size': recommended_size,
            'stop_loss': stop_loss_price,
            'take_profit': take_profit_price,
            **trade_presentation(current_price, stop_loss_price, take_profit_price, horizon, atr),
            'risk_level': risk_assessment.get('level', 'MEDIUM'),
            'max_risk_amount': recommended_size * hp['stop_loss_pct'],
            'horizon': horizon,
            'atr': atr,
            'atr_stop_distance': stop_loss_distance if atr > 0 else 0,
            'regime_multiplier': regime_mult,
            'reasoning': combined_signal.get('strategy_details', {}),
            'timestamp': datetime.now()
        }
