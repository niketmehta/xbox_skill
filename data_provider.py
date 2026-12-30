import pandas as pd
import numpy as np
import requests
from csv import DictReader
from datetime import datetime, timedelta, timezone
from io import StringIO
from typing import Dict, List, Optional, Tuple
import logging
import math
from config import Config
import pytz
import re
import sqlite3

try:
    import alpaca_trade_api as tradeapi
except ImportError:
    tradeapi = None

_yf = None


def _positive_price(value):
    return bool(np.isfinite(value) and value > 0)


def _get_yfinance():
    global _yf
    if _yf is None:
        import yfinance as yf
        _yf = yf
    return _yf


class MarketDataProvider:
    """
    Provides real-time and historical market data from multiple sources.
    Supports daily (swing/week) and weekly (position/month) timeframes.
    Also provides market-regime (VIX) and relative-strength data.

    Includes an in-memory quote cache to avoid Yahoo Finance rate limits.
    """

    # Cache TTLs (seconds)
    QUOTE_CACHE_TTL = 120        # 2 minutes for individual quotes
    MOVERS_CACHE_TTL = 180       # 3 minutes for market movers
    VIX_CACHE_TTL = 300          # 5 minutes for VIX / market regime
    FUNDAMENTALS_CACHE_TTL = 600 # 10 minutes for fundamentals
    HISTORY_CACHE_TTL = 900      # 15 minutes for daily / weekly candles
    MINUTE_HISTORY_CACHE_TTL = 30  # Held-position exits need fresh minute closes.

    def __init__(self, research_feed=None):
        self.config = Config()
        self._research_feed = research_feed
        self.logger = logging.getLogger(__name__)
        self.eastern_tz = pytz.timezone('US/Eastern')
        self._http = requests.Session()
        self._http.headers.update({
            'User-Agent': 'Mozilla/5.0 trading-agent/1.0'
        })

        # ── Caches ───────────────────────────────────────────
        # Quote cache:  symbol -> {data: dict, ts: datetime}
        self._quote_cache: Dict[str, Dict] = {}
        # Market movers cache
        self._movers_cache: Optional[List[Dict]] = None
        self._movers_cache_time: Optional[datetime] = None
        # VIX / market regime cache
        self._regime_cache: Optional[Dict] = None
        self._regime_cache_time: Optional[datetime] = None
        self._last_good_regime: Optional[Dict] = None
        self._macro_context_provider = None
        # Fundamentals cache
        self._fundamentals_cache: Dict[str, Dict] = {}
        # SPY data for relative-strength calculations
        self._spy_cache: Dict[str, pd.DataFrame] = {}
        self._spy_cache_time: Dict[str, datetime] = {}
        # Historical candle cache: (source, symbol, period, interval) -> {data, ts}
        self._history_cache: Dict[Tuple[str, str, str, str], Dict] = {}
        self._yahoo_blocked_until: Optional[datetime] = None
        self._alpaca_api = None

    def _cache_valid(self, ts: Optional[datetime], ttl: float) -> bool:
        """Check if a cached entry is still valid."""
        if ts is None:
            return False
        return (datetime.now() - ts).total_seconds() < ttl

    def _is_rate_limit_error(self, e):
        msg = str(e)
        patterns = [
            r"429", r"rate limit", r"too many requests",
            r"temporarily blocked", r"try again later"
        ]
        return any(re.search(p, msg, re.IGNORECASE) for p in patterns)

    def _prefer_yahoo(self) -> bool:
        if not self.config.USE_YAHOO_FINANCE:
            return False
        if self.config.MARKET_DATA_PRIMARY in ('stooq', 'alpaca', 'alpha_vantage'):
            return False
        if self._yahoo_blocked_until and datetime.now() < self._yahoo_blocked_until:
            return False
        return True

    def _prefer_alpaca(self) -> bool:
        return (
            self.config.USE_ALPACA_MARKET_DATA
            and self.config.MARKET_DATA_PRIMARY == 'alpaca'
            and bool(self.config.ALPACA_API_KEY)
            and bool(self.config.ALPACA_SECRET_KEY)
        )

    def _mark_yahoo_rate_limited(self, reason: str):
        cooldown = max(self.config.YAHOO_COOLDOWN_SECONDS, 60)
        self._yahoo_blocked_until = datetime.now() + timedelta(seconds=cooldown)
        self.logger.warning(
            "Yahoo rate-limited/unavailable; using fallback for %s seconds. Reason: %s",
            cooldown,
            reason,
        )

    def _history_cache_get(self, source: str, symbol: str, period: str, interval: str) -> Optional[pd.DataFrame]:
        key = (source, symbol.upper(), period, interval)
        cached = self._history_cache.get(key)
        ttl = self.MINUTE_HISTORY_CACHE_TTL if interval.lower().endswith('m') else self.HISTORY_CACHE_TTL
        if cached and self._cache_valid(cached.get('ts'), ttl):
            return cached.get('data')
        return None

    def _history_cache_set(self, source: str, symbol: str, period: str, interval: str, data: pd.DataFrame):
        key = (source, symbol.upper(), period, interval)
        self._history_cache[key] = {'data': data, 'ts': datetime.now()}

    def _stooq_symbol(self, symbol: str) -> str:
        symbol = symbol.strip().lower().replace('-', '.')
        if symbol.startswith('^'):
            return symbol[1:]
        if symbol in ('spy', 'qqq', 'iwm', 'dia') or re.match(r'^[a-z.]+$', symbol):
            return f"{symbol}.us"
        return symbol

    def _period_start(self, period: str) -> datetime:
        period = (period or '3mo').lower()
        amount = int(re.sub(r'\D', '', period) or 1)
        if period.endswith('d'):
            return datetime.now() - timedelta(days=amount + 5)
        if period.endswith('mo'):
            return datetime.now() - timedelta(days=amount * 31 + 10)
        if period.endswith('y'):
            return datetime.now() - timedelta(days=amount * 366 + 10)
        return datetime.now() - timedelta(days=120)

    def _get_alpaca_api(self):
        if self._alpaca_api is not None:
            return self._alpaca_api
        if tradeapi is None:
            self.logger.warning("alpaca-trade-api is not installed")
            return None
        if not self.config.ALPACA_API_KEY or not self.config.ALPACA_SECRET_KEY:
            return None

        self._alpaca_api = tradeapi.REST(
            key_id=self.config.ALPACA_API_KEY,
            secret_key=self.config.ALPACA_SECRET_KEY,
            base_url=self.config.ALPACA_BASE_URL,
            api_version='v2',
        )
        return self._alpaca_api

    def _alpaca_timeframe(self, interval: str):
        if tradeapi is None:
            return None
        interval = (interval or '1d').lower()
        if interval in ('1wk', '1w', 'wk'):
            return tradeapi.TimeFrame.Week
        if interval in ('1d', 'd', 'day'):
            return tradeapi.TimeFrame.Day
        match = re.match(r'^(\d+)m$', interval)
        if match:
            return tradeapi.TimeFrame(int(match.group(1)), tradeapi.TimeFrameUnit.Minute)
        if interval in ('1h', '60m'):
            return tradeapi.TimeFrame.Hour
        return tradeapi.TimeFrame.Day

    def _alpaca_symbol(self, symbol: str) -> str:
        return symbol.strip().upper().replace('-', '.')

    def list_research_equities(self) -> List[str]:
        """Intersect active broker assets with exchange-listed non-fund securities."""
        api = self._get_alpaca_api()
        if api is None:
            raise RuntimeError("Alpaca credentials are required for paper research")
        assets = api.list_assets(status="active", asset_class="us_equity")
        stocks = set()
        for filename, symbol_columns in (
            ("nasdaqlisted.txt", ("Symbol",)),
            ("otherlisted.txt", ("ACT Symbol", "CQS Symbol", "NASDAQ Symbol")),
        ):
            response = self._http.get(f"https://www.nasdaqtrader.com/dynamic/SymDir/{filename}", timeout=15)
            if not response.ok:
                raise RuntimeError(f"Nasdaq symbol directory returned HTTP {response.status_code}")
            rows = DictReader(response.text.splitlines(), delimiter="|")
            if not {"ETF", "Test Issue", "Security Name", *symbol_columns} <= set(rows.fieldnames or []):
                raise RuntimeError("Nasdaq symbol directory format was not recognized")
            for row in rows:
                if row["ETF"] != "N" or row["Test Issue"] != "N":
                    continue
                description = row["Security Name"] or ""
                if re.search(r"\b(?:ETN|exchange.traded note|preferred stock|warrants?|rights)\b",
                             description, flags=re.IGNORECASE):
                    continue
                stocks.update(self._alpaca_symbol(row[col]) for col in symbol_columns if row[col])
        return sorted({
            asset.symbol for asset in assets
            if asset.tradable and asset.exchange != "OTC" and self._alpaca_symbol(asset.symbol) in stocks
        })

    def _research_data(self, endpoint, params):
        if not self.config.ALPACA_API_KEY or not self.config.ALPACA_SECRET_KEY:
            raise RuntimeError("Alpaca credentials are required for paper research")
        response = self._http.get(
            f"https://data.alpaca.markets/v2/stocks/{endpoint}",
            params={**params, "feed": self._research_feed or self.config.ALPACA_DATA_FEED},
            headers={
                "APCA-API-KEY-ID": self.config.ALPACA_API_KEY,
                "APCA-API-SECRET-KEY": self.config.ALPACA_SECRET_KEY,
            },
            timeout=20,
        )
        if not response.ok:
            raise RuntimeError(f"Alpaca {endpoint} returned HTTP {response.status_code}")
        return response.json()

    def get_research_bars(self, symbols, timeframe, start, end, adjustment="raw"):
        """Read timestamped bars in bounded batches from a single market-data feed."""
        results = {}
        aliases = {symbol: self._alpaca_symbol(symbol) for symbol in sorted(set(symbols))}
        symbols = sorted(set(aliases.values()))
        for offset in range(0, len(symbols), 500):
            params = {
                "symbols": ",".join(symbols[offset:offset + 500]),
                "timeframe": timeframe, "start": start.isoformat(), "end": end.isoformat(),
                "limit": 10000, "sort": "asc", "adjustment": adjustment,
            }
            for _ in range(100):
                page = self._research_data("bars", params)
                for symbol, bars in (page.get("bars") or {}).items():
                    results.setdefault(symbol, []).extend(bars)
                token = page.get("next_page_token")
                if not token:
                    break
                params = {**params, "page_token": token}
            else:
                raise RuntimeError("Alpaca research bars exceeded the pagination limit")
        return {symbol: results[alias] for symbol, alias in aliases.items() if alias in results}

    def get_research_quotes(self, symbols):
        """Batch latest bid/ask quotes with exchange timestamps."""
        results = {}
        symbols = sorted(set(symbols))
        for offset in range(0, len(symbols), 500):
            page = self._research_data("quotes/latest", {
                "symbols": ",".join(symbols[offset:offset + 500]),
            })
            results.update(page.get("quotes") or {})
        return results

    def _fetch_alpaca_history(self, symbol: str, period: str = '3mo', interval: str = '1d') -> pd.DataFrame:
        cached = self._history_cache_get('alpaca', symbol, period, interval)
        if cached is not None:
            return cached.copy()
        if symbol.startswith('^'):
            return pd.DataFrame()

        api = self._get_alpaca_api()
        timeframe = self._alpaca_timeframe(interval)
        if api is None or timeframe is None:
            return pd.DataFrame()

        start = self._period_start(period).strftime('%Y-%m-%dT%H:%M:%SZ')
        alpaca_symbol = self._alpaca_symbol(symbol)
        try:
            kwargs = {
                'start': start,
                'adjustment': 'all',
            }
            if self.config.ALPACA_DATA_FEED:
                kwargs['feed'] = self.config.ALPACA_DATA_FEED
            bars = api.get_bars(alpaca_symbol, timeframe, **kwargs)
            data = bars.df
            if data is None or data.empty:
                return pd.DataFrame()

            if 'symbol' in data.columns:
                data = data[data['symbol'] == alpaca_symbol]
            rename = {
                'open': 'Open',
                'high': 'High',
                'low': 'Low',
                'close': 'Close',
                'volume': 'Volume',
            }
            data = data.rename(columns=rename)
            keep = [col for col in ['Open', 'High', 'Low', 'Close', 'Volume'] if col in data.columns]
            data = data[keep].copy()
            if not isinstance(data.index, pd.DatetimeIndex):
                data.index = pd.to_datetime(data.index)
            if getattr(data.index, 'tz', None) is not None:
                data.index = data.index.tz_convert(None)
            data = data.sort_index()
            for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
                if col in data.columns:
                    data[col] = pd.to_numeric(data[col], errors='coerce')
            data = data.dropna(subset=['Open', 'High', 'Low', 'Close'])
            if 'Volume' not in data.columns:
                data['Volume'] = 0
            data['Volume'] = data['Volume'].fillna(0)
            if not data.empty:
                self._history_cache_set('alpaca', symbol, period, interval, data)
            return data.copy()
        except Exception as e:
            self.logger.error(f"Error fetching Alpaca data for {symbol}: {e}")
            return pd.DataFrame()

    def _fetch_stooq_history(self, symbol: str, period: str = '3mo', interval: str = '1d') -> pd.DataFrame:
        cached = self._history_cache_get('stooq', symbol, period, interval)
        if cached is not None:
            return cached.copy()
        if not self.config.STOOQ_API_KEY:
            self.logger.debug("Stooq fallback skipped because STOOQ_API_KEY is not configured")
            return pd.DataFrame()

        start = self._period_start(period).strftime('%Y%m%d')
        end = datetime.now().strftime('%Y%m%d')
        stooq_interval = 'w' if interval in ('1wk', '1w', 'wk') else 'd'
        stooq_symbol = self._stooq_symbol(symbol)
        url = 'https://stooq.com/q/d/l/'
        params = {
            's': stooq_symbol,
            'd1': start,
            'd2': end,
            'i': stooq_interval,
            'apikey': self.config.STOOQ_API_KEY,
        }

        try:
            response = self._http.get(url, params=params, timeout=15)
            response.raise_for_status()
            text = response.text.strip()
            if not text or text.lower().startswith('no data'):
                self.logger.warning(f"No Stooq data returned for {symbol}")
                return pd.DataFrame()

            from io import StringIO
            data = pd.read_csv(StringIO(text))
            if data.empty or 'Date' not in data.columns:
                return pd.DataFrame()
            data['Date'] = pd.to_datetime(data['Date'])
            data = data.set_index('Date').sort_index()
            numeric_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
            for col in numeric_cols:
                if col in data.columns:
                    data[col] = pd.to_numeric(data[col], errors='coerce')
            data = data.dropna(subset=['Open', 'High', 'Low', 'Close'])
            if 'Volume' not in data.columns:
                data['Volume'] = 0
            data['Volume'] = data['Volume'].fillna(0)
            self._history_cache_set('stooq', symbol, period, interval, data)
            return data.copy()
        except Exception as e:
            self.logger.error(f"Error fetching Stooq data for {symbol}: {e}")
            return pd.DataFrame()

    def _fetch_yahoo_history(self, symbol: str, period: str, interval: str, prepost: bool = False) -> pd.DataFrame:
        cached = self._history_cache_get('yahoo', symbol, period, interval)
        if cached is not None:
            return cached.copy()
        ticker = _get_yfinance().Ticker(symbol)
        data = ticker.history(period=period, interval=interval, prepost=prepost)
        if not data.empty:
            self._history_cache_set('yahoo', symbol, period, interval, data)
        return data

    def _get_history(self, symbol: str, period: str, interval: str, prepost: bool = False) -> pd.DataFrame:
        if self._prefer_alpaca():
            data = self._fetch_alpaca_history(symbol, period=period, interval=interval)
            if not data.empty:
                return data

        if self.config.MARKET_DATA_PRIMARY == 'stooq' and self.config.USE_STOOQ_FALLBACK:
            data = self._fetch_stooq_history(symbol, period=period, interval=interval)
            if not data.empty:
                return data

        if self._prefer_yahoo():
            try:
                data = self._fetch_yahoo_history(symbol, period, interval, prepost=prepost)
                if not data.empty:
                    return data
            except Exception as e:
                if self._is_rate_limit_error(e):
                    self._mark_yahoo_rate_limited(str(e))
                else:
                    self.logger.error(f"Error getting Yahoo history for {symbol}: {e}")

        if self.config.USE_ALPACA_MARKET_DATA:
            data = self._fetch_alpaca_history(symbol, period=period, interval=interval)
            if not data.empty:
                return data

        if self.config.USE_STOOQ_FALLBACK:
            return self._fetch_stooq_history(symbol, period=period, interval=interval)

        return pd.DataFrame()

    # ── Real-time quote (cached) ─────────────────────────────────────
    @staticmethod
    def _quote_metadata(observed, date_only=False, now=None):
        """Separate source observation time from retrieval time.

        A daily session label cannot establish a live price timestamp. Missing,
        naive or future source timestamps never inherit the wall clock.
        """
        now = now or datetime.now(timezone.utc)
        result = {'timestamp': None, 'observed_at': None, 'fetched_at': now.isoformat(),
                  'data_status': 'unavailable', 'is_stale': True,
                  'timestamp_precision': 'session_date' if date_only else 'instant',
                  'reason': 'Source observation timestamp unavailable'}
        if observed is None or isinstance(observed, (int, float, bool, np.integer, np.floating)):
            return result
        try:
            stamp = pd.Timestamp(observed)
            if pd.isna(stamp):
                return result
            if date_only:
                day = stamp.date()
                if day > now.astimezone(pytz.timezone('America/New_York')).date():
                    result['reason'] = 'Source session date is in the future'
                    return result
                result.update(observed_at=day.isoformat(), data_status='historical',
                              reason='Dated daily price reference; not a live observation')
                return result
            if stamp.tzinfo is None:
                result['reason'] = 'Source observation timestamp lacks a timezone'
                return result
            stamp = stamp.tz_convert('UTC')
            if stamp > pd.Timestamp(now):
                result['reason'] = 'Source observation timestamp is in the future'
                return result
            # Compare at source precision; datetime supports microseconds only.
            age = (pd.Timestamp(now) - stamp).total_seconds()
            if age < 0:
                result['reason'] = 'Source observation timestamp is in the future'
                return result
            result.update(timestamp=stamp.floor('us').to_pydatetime(), observed_at=stamp.isoformat(),
                          data_status='available' if age <= 300 else 'stale',
                          is_stale=age > 300, reason=None if age <= 300 else 'Source observation is older than five minutes')
        except (ValueError, TypeError, OverflowError):
            pass
        return result

    @classmethod
    def _cached_quote_quality(cls, quote, now=None):
        result = dict(quote)
        metadata = cls._quote_metadata(quote.get('observed_at') or quote.get('timestamp'),
                                       date_only=quote.get('timestamp_precision') == 'session_date', now=now)
        metadata['fetched_at'] = quote.get('fetched_at')
        result.update(metadata)
        return result

    def get_real_time_quote(self, symbol: str) -> Dict:
        """Get real-time quote for a symbol (with 2-minute cache)."""
        # Check cache first
        cached = self._quote_cache.get(symbol)
        if cached and self._cache_valid(cached.get('_cache_ts'), self.QUOTE_CACHE_TTL):
            return self._cached_quote_quality(cached)

        if self._prefer_alpaca():
            quote = self._get_alpaca_quote(symbol)
            if quote:
                self._quote_cache[symbol] = quote
                return quote

        if self._prefer_yahoo():
            try:
                ticker = _get_yfinance().Ticker(symbol)
                info = ticker.info

                current_price = float(info.get('regularMarketPrice', info.get('currentPrice', 0)) or 0)
                previous_close = float(info.get('previousClose', 0) or 0)
                if not np.isfinite(current_price) or current_price <= 0 or not np.isfinite(previous_close):
                    return {}
                epoch = info.get('regularMarketTime')
                observed = datetime.fromtimestamp(epoch, timezone.utc) if isinstance(epoch, (int, float)) and not isinstance(epoch, bool) else None

                quote = {
                    'symbol': symbol,
                    'current_price': current_price,
                    'previous_close': previous_close,
                    'change': current_price - previous_close if current_price and previous_close else 0,
                    'change_percent': ((current_price - previous_close) / previous_close * 100) if previous_close else 0,
                    'volume': info.get('volume', 0),
                    'avg_volume': info.get('averageVolume', 0),
                    'market_cap': info.get('marketCap', 0),
                    'bid': info.get('bid', 0),
                    'ask': info.get('ask', 0),
                    **self._quote_metadata(observed),
                    '_cache_ts': datetime.now(),
                    'source': 'yahoo',
                }

                self._quote_cache[symbol] = quote
                return quote

            except Exception as e:
                if self._is_rate_limit_error(e):
                    self.logger.error(f"RATE LIMIT: quote for {symbol}: {e}")
                    self._mark_yahoo_rate_limited(str(e))
                    if cached:
                        self.logger.info(f"Returning stale cache for {symbol}")
                        return self._cached_quote_quality(cached)
                else:
                    self.logger.error(f"Error getting quote for {symbol}: {e}")

        if self.config.USE_ALPACA_MARKET_DATA:
            quote = self._get_alpaca_quote(symbol)
            if quote:
                self._quote_cache[symbol] = quote
                return quote

        if self.config.USE_STOOQ_FALLBACK:
            quote = self._get_stooq_quote(symbol)
            if quote:
                self._quote_cache[symbol] = quote
                return quote

        return {}

    def _get_alpaca_quote(self, symbol: str) -> Dict:
        """Get Alpaca's latest trade/quote snapshot, with daily bars as fallback."""
        api = self._get_alpaca_api()
        alpaca_symbol = self._alpaca_symbol(symbol)
        if api is not None and not symbol.startswith('^'):
            try:
                snapshot = api.get_snapshot(
                    alpaca_symbol,
                    feed=self.config.ALPACA_DATA_FEED or None,
                )
                latest_trade = getattr(snapshot, 'latest_trade', None)
                latest_quote = getattr(snapshot, 'latest_quote', None)
                daily_bar = getattr(snapshot, 'daily_bar', None)
                previous_bar = getattr(snapshot, 'prev_daily_bar', None)

                current_price = float(getattr(latest_trade, 'price', 0) or 0)
                bid = float(getattr(latest_quote, 'bid_price', 0) or 0)
                ask = float(getattr(latest_quote, 'ask_price', 0) or 0)
                timestamp = getattr(latest_trade, 'timestamp', None) if current_price > 0 else None
                if current_price <= 0:
                    if bid > 0 and ask > 0:
                        current_price = (bid + ask) / 2
                    else:
                        current_price = max(bid, ask)
                    timestamp = getattr(latest_quote, 'timestamp', None)

                previous_close = float(getattr(previous_bar, 'close', 0) or 0)
                volume = int(getattr(daily_bar, 'volume', 0) or 0)
                if current_price > 0 and np.isfinite(current_price):
                    change = current_price - previous_close if previous_close else 0
                    return {
                        'symbol': symbol,
                        'current_price': current_price,
                        'previous_close': previous_close,
                        'change': change,
                        'change_percent': (change / previous_close * 100) if previous_close else 0,
                        'volume': volume,
                        'avg_volume': 0,
                        'market_cap': 0,
                        'bid': bid,
                        'ask': ask,
                        **self._quote_metadata(timestamp),
                        '_cache_ts': datetime.now(),
                        'source': 'alpaca_snapshot',
                        'feed': self.config.ALPACA_DATA_FEED or 'unknown',
                        'volume_coverage': 'single_exchange' if self.config.ALPACA_DATA_FEED == 'iex' else
                                           'consolidated' if self.config.ALPACA_DATA_FEED == 'sip' else 'unknown',
                    }
                self.logger.warning("Alpaca snapshot contained no usable price for %s", symbol)
            except Exception as e:
                self.logger.warning("Error getting Alpaca snapshot for %s: %s", symbol, e)

        data = self._fetch_alpaca_history(symbol, period='10d', interval='1d')
        if data.empty:
            return {}
        return self._quote_from_history(symbol, data, source='alpaca_daily_fallback')

    def get_live_quotes(self, symbols) -> Dict:
        """One bounded, read-only snapshot request for the dashboard's ticker.

        This bypasses the research cache without multiplying per-symbol calls.
        It never upgrades the configured market-data subscription or places orders.
        """
        symbols = list(dict.fromkeys(str(symbol).upper() for symbol in symbols
                                    if re.fullmatch(r'[A-Za-z][A-Za-z0-9.\-]{0,11}', str(symbol))))[:50]
        if (not symbols or not self.config.USE_ALPACA_MARKET_DATA
                or not self.config.ALPACA_API_KEY or not self.config.ALPACA_SECRET_KEY):
            return {}
        aliases = {symbol: self._alpaca_symbol(symbol) for symbol in symbols}
        try:
            response = self._http.get('https://data.alpaca.markets/v2/stocks/snapshots',
                params={'symbols': ','.join(dict.fromkeys(aliases.values())), 'feed': self.config.ALPACA_DATA_FEED or 'iex'},
                headers={'APCA-API-KEY-ID': self.config.ALPACA_API_KEY,
                         'APCA-API-SECRET-KEY': self.config.ALPACA_SECRET_KEY},
                timeout=(3, 5), allow_redirects=False)
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                return {}
            quotes = {}
            for symbol in symbols:
                item = data.get(aliases[symbol])
                if not isinstance(item, dict):
                    continue
                def positive(value):
                    try:
                        number = float(value)
                        return number if not isinstance(value, (bool, np.bool_)) and math.isfinite(number) and number > 0 else None
                    except (ValueError, TypeError, OverflowError):
                        return None
                trade = item.get('latestTrade') if isinstance(item.get('latestTrade'), dict) else {}
                quote = item.get('latestQuote') if isinstance(item.get('latestQuote'), dict) else {}
                choices = []
                traded = positive(trade.get('p'))
                trade_meta = self._quote_metadata(trade.get('t'))
                if traded is not None and trade_meta['data_status'] != 'unavailable':
                    choices.append((pd.Timestamp(trade_meta['observed_at']), 1, traded, 'latest_trade', trade_meta))
                bid, ask = positive(quote.get('bp')), positive(quote.get('ap'))
                quote_meta = self._quote_metadata(quote.get('t'))
                if bid is not None and ask is not None and bid <= ask and quote_meta['data_status'] != 'unavailable':
                    choices.append((pd.Timestamp(quote_meta['observed_at']), 0, (bid+ask)/2, 'bid_ask_midpoint', quote_meta))
                if not choices:
                    continue
                _, _, price, kind, metadata = max(choices, key=lambda row: (row[0], row[1]))
                previous_bar = item.get('prevDailyBar') if isinstance(item.get('prevDailyBar'), dict) else {}
                previous = positive(previous_bar.get('c'))
                identity = {'symbol': symbol, 'previous_close': previous, 'source': 'alpaca_snapshot',
                            'feed': self.config.ALPACA_DATA_FEED or 'iex'}
                quotes[symbol] = {**identity, 'current_price': price,
                    'change_percent': (price/previous-1)*100 if previous is not None else None,
                    'quote_kind': kind, **metadata}
                # Keep the reported trade available for research rules that need it.
                # The ticker may still display the more recent indicative midpoint.
                if kind == 'bid_ask_midpoint' and traded is not None and trade_meta['data_status'] != 'unavailable':
                    quotes[symbol]['latest_trade_quote'] = {
                        **identity, 'current_price': traded, 'quote_kind': 'latest_trade',
                        'change_percent': (traded/previous-1)*100 if previous is not None else None,
                        **trade_meta}
            return quotes
        except (requests.RequestException, ValueError, TypeError, OverflowError) as error:
            self.logger.warning('Dashboard snapshot unavailable (%s)', type(error).__name__)
            return {}

    def _get_stooq_quote(self, symbol: str) -> Dict:
        """Get a delayed quote from Stooq daily candles."""
        try:
            data = self._fetch_stooq_history(symbol, period='10d', interval='1d')
            if data.empty:
                return {}
            quote = self._quote_from_history(symbol, data, source='stooq')
            if quote:
                quote['avg_volume'] = int(data['Volume'].tail(20).mean()) if 'Volume' in data.columns else 0
            return quote
        except Exception as e:
            self.logger.error(f"Error getting Stooq quote for {symbol}: {e}")
            return {}

    def _get_alpha_vantage_quote(self, symbol: str) -> Dict:
        """Optional Alpha Vantage quote fallback, limited by free API quotas."""
        if not self.config.ALPHA_VANTAGE_API_KEY:
            return {}
        try:
            response = self._http.get(
                'https://www.alphavantage.co/query',
                params={
                    'function': 'GLOBAL_QUOTE',
                    'symbol': symbol,
                    'apikey': self.config.ALPHA_VANTAGE_API_KEY,
                },
                timeout=15,
            )
            response.raise_for_status()
            payload = response.json()
            quote = payload.get('Global Quote', {})
            if not quote:
                return {}
            current_price = float(quote.get('05. price') or 0)
            previous_close = float(quote.get('08. previous close') or 0)
            if not np.isfinite(current_price) or current_price <= 0 or not np.isfinite(previous_close):
                return {}
            volume = int(float(quote.get('06. volume') or 0))
            return {
                'symbol': symbol,
                'current_price': current_price,
                'previous_close': previous_close,
                'change': current_price - previous_close if previous_close else 0,
                'change_percent': ((current_price - previous_close) / previous_close * 100) if previous_close else 0,
                'volume': volume,
                'avg_volume': 0,
                'market_cap': 0,
                'bid': 0,
                'ask': 0,
                **self._quote_metadata(quote.get('07. latest trading day'), date_only=True),
                '_cache_ts': datetime.now(),
                'source': 'alpha_vantage',
            }
        except Exception as e:
            self.logger.error(f"Error getting Alpha Vantage quote for {symbol}: {e}")
            return {}

    def get_real_time_quote_alpha(self, symbol: str) -> Dict:
        return self._get_alpha_vantage_quote(symbol)

    # ── Daily data (for WEEK / swing trading) ───────────────────────
    def get_daily_data(self, symbol: str, period: str = "3mo") -> pd.DataFrame:
        """Get daily candles for swing-trade / weekly analysis."""
        try:
            data = self._get_history(symbol, period=period, interval="1d")

            if data.empty:
                self.logger.warning(f"No daily data returned for {symbol}")
                return pd.DataFrame()

            data = self._add_technical_indicators(data)
            return data

        except Exception as e:
            if self._is_rate_limit_error(e):
                self.logger.error(f"RATE LIMIT: daily data for {symbol}: {e}")
            else:
                self.logger.error(f"Error getting daily data for {symbol}: {e}")
            return pd.DataFrame()

    # ── Weekly data (for MONTH / position trading) ──────────────────
    def get_weekly_data(self, symbol: str, period: str = "1y") -> pd.DataFrame:
        """Get weekly candles for position-trade / monthly analysis."""
        try:
            data = self._get_history(symbol, period=period, interval="1wk")

            if data.empty:
                self.logger.warning(f"No weekly data returned for {symbol}")
                return pd.DataFrame()

            data = self._add_technical_indicators(data)
            return data

        except Exception as e:
            if self._is_rate_limit_error(e):
                self.logger.error(f"RATE LIMIT: weekly data for {symbol}: {e}")
            else:
                self.logger.error(f"Error getting weekly data for {symbol}: {e}")
            return pd.DataFrame()

    # ── Intraday data (kept for chart display, not used for signals) ─
    def get_intraday_data(self, symbol: str, period: str = "5d", interval: str = "5m") -> pd.DataFrame:
        """Get intraday data (for chart display only, not for trading signals)."""
        try:
            data = self._get_history(symbol, period=period, interval=interval, prepost=True)
            if data.empty:
                return pd.DataFrame()
            data = self._add_technical_indicators(data)
            return data
        except Exception as e:
            self.logger.error(f"Error getting intraday data for {symbol}: {e}")
            return pd.DataFrame()

    # ── Market regime (VIX) — cached for 5 minutes ─────────────────
    def get_market_regime(self) -> Dict:
        """Classify a recent, completed daily VIX observation, never a default.

        Unknown data retains the existing 0.8 sizing fallback for compatibility;
        that fallback is a policy value and is not an observed market regime.
        Daily date labels are not represented as live quote timestamps.
        """
        now = self._regime_now()
        today = now.astimezone(pytz.timezone('US/Eastern')).date()
        cached = getattr(self, '_regime_cache', None)
        cached_at = getattr(self, '_regime_cache_time', None)
        if cached is not None and cached_at is not None:
            if cached_at.tzinfo is None:
                cached_at = cached_at.replace(tzinfo=timezone.utc)
            age = (now - cached_at).total_seconds()
            observation = cached.get('observed_at')
            date_valid = (cached.get('data_status') != 'available' or not observation or
                          0 <= (today - pd.Timestamp(observation).date()).days <= 4)
            if 0 <= age < self.VIX_CACHE_TTL and date_valid:
                return dict(cached)

        failures = []
        last_observation = None
        source = 'configured_history_provider'
        sources = [('configured_history_provider', self._get_vix_history)]
        if getattr(self.config, 'VIX_CBOE_FALLBACK_ENABLED', True):
            sources.append(('cboe_daily_csv', self._get_cboe_vix_history))
        for source, fetch in sources:
            try:
                data = fetch()
                vix, observation = self._validated_vix_close(data, today)
                last_observation = observation
                if (today - pd.Timestamp(observation).date()).days > 4:
                    raise ValueError('Latest completed daily VIX observation is stale')
                if vix < self.config.VIX_LOW:
                    regime, multiplier = 'LOW_VOL', 1.0
                elif vix < self.config.VIX_MODERATE:
                    regime, multiplier = 'NORMAL', 0.8
                elif vix < self.config.VIX_HIGH:
                    regime, multiplier = 'HIGH_VOL', 0.5
                else:
                    regime, multiplier = 'EXTREME_FEAR', 0.25
                result = {
                    'vix': vix, 'regime': regime,
                    'position_multiplier': multiplier,
                    'position_multiplier_basis': 'observed_daily_vix_band',
                    'data_status': 'available', 'is_stale': False,
                    'source': source, 'observed_at': observation,
                    'fetched_at': now.isoformat(), 'reason': None,
                    'observation_type': 'completed_daily_close',
                }
                if source == 'cboe_daily_csv':
                    result['source_url'] = self.CBOE_VIX_URL
                self._last_good_regime = dict(result)
                self._regime_cache, self._regime_cache_time = dict(result), now
                return result
            except Exception as error:
                failures.append(f'{source}: {type(error).__name__}: {error}')

        last_good = getattr(self, '_last_good_regime', None)
        stale = bool(last_good or last_observation)
        result = {
            'vix': None, 'regime': 'UNKNOWN', 'position_multiplier': 0.8,
            'position_multiplier_basis': 'conservative_legacy_fallback_not_observed',
            'data_status': 'stale' if stale else 'unavailable',
            'is_stale': stale, 'source': source,
            'observed_at': last_observation or (
                last_good.get('observed_at') if last_good else None),
            'fetched_at': now.isoformat(), 'reason': '; '.join(failures),
            'observation_type': 'completed_daily_close',
        }
        if last_good:
            result['last_known_vix'] = last_good['vix']
            result['last_known_source'] = last_good['source']
            result['last_known_observed_at'] = last_good['observed_at']
        self._regime_cache, self._regime_cache_time = dict(result), now
        return result

    CBOE_VIX_URL = 'https://cdn-api.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv'

    def _regime_now(self):
        clock = getattr(self, '_clock', None)
        now = clock() if clock else datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        return now.astimezone(timezone.utc)

    def _get_vix_history(self):
        return self._get_history('^VIX', period='5d', interval='1d')

    def _get_cboe_vix_history(self):
        """Official daily history linked from Cboe's VIX historical-data page."""
        response = self._http.get(self.CBOE_VIX_URL, timeout=5)
        response.raise_for_status()
        frame = pd.read_csv(StringIO(response.text))
        if 'DATE' not in frame.columns or 'CLOSE' not in frame.columns:
            raise ValueError('Unexpected Cboe VIX CSV columns')
        frame.index = pd.to_datetime(frame['DATE'], format='%m/%d/%Y', errors='raise')
        return frame.rename(columns={'CLOSE': 'Close'})

    @staticmethod
    def _validated_vix_close(data, today):
        if data is None or data.empty or 'Close' not in data.columns:
            raise ValueError('No daily VIX history is available')
        dates = [pd.Timestamp(value).date() for value in data.index]
        if any(pd.isna(value) for value in dates):
            raise ValueError('Invalid VIX observation date')
        if any(day > today for day in dates):
            raise ValueError('Future-dated VIX observation')
        # Current-session daily bars can still be forming. Use completed past days.
        completed = [(day, value) for day, value in zip(dates, data['Close'])
                     if day < today]
        if not completed:
            raise ValueError('No completed daily VIX observation is available')
        day, raw_value = max(completed, key=lambda row: row[0])
        value = float(raw_value)
        if not np.isfinite(value) or value <= 0:
            raise ValueError('Invalid daily VIX close')
        return value, day.isoformat()

    def get_macro_context(self) -> Dict:
        """Lazy read-only FRED context, independently cached for one hour."""
        if getattr(self, '_macro_context_provider', None) is None:
            from macro_context import MacroContextProvider
            self._macro_context_provider = MacroContextProvider(
                config=self.config, session=getattr(self, '_http', None),
                clock=getattr(self, '_clock', None))
        return self._macro_context_provider.get_context()

    # ── Relative strength vs SPY ────────────────────────────────────
    def get_relative_strength(self, symbol: str, period: str = '3mo') -> Dict:
        """Compare a stock's recent performance to SPY.

        Returns:
            dict with keys: stock_return, spy_return, relative_strength, outperforming (bool)
        """
        try:
            # Get or cache SPY data (refresh every 30 min)
            cache_key = period
            now = datetime.now()
            if (cache_key not in self._spy_cache or
                    (now - self._spy_cache_time.get(cache_key, datetime.min)).total_seconds() > 1800):
                self._spy_cache[cache_key] = self._get_history('SPY', period=period, interval='1d')
                self._spy_cache_time[cache_key] = now

            spy_data = self._spy_cache[cache_key]
            if spy_data.empty:
                return {}

            stock_data = self._get_history(symbol, period=period, interval='1d')
            if stock_data.empty or len(stock_data) < 5:
                return {}

            stock_return = (stock_data['Close'].iloc[-1] / stock_data['Close'].iloc[0] - 1) * 100
            spy_return = (spy_data['Close'].iloc[-1] / spy_data['Close'].iloc[0] - 1) * 100
            rs = stock_return - spy_return

            return {
                'stock_return': float(stock_return),
                'spy_return': float(spy_return),
                'relative_strength': float(rs),
                'outperforming': rs > 0
            }

        except Exception as e:
            self.logger.error(f"Error computing relative strength for {symbol}: {e}")
            return {}

    # ── Earnings calendar ───────────────────────────────────────────
    def get_next_earnings_date(self, symbol: str) -> Optional[datetime]:
        """Return the next earnings date for a symbol, or None."""
        context = self.get_earnings_context(symbol)
        if context.get('event_at'):
            return datetime.fromisoformat(context['event_at'].replace('Z', '+00:00'))
        return None

    def get_earnings_context(self, symbol: str) -> Dict:
        """Use the sourced local calendar even when price research uses Alpaca."""
        if getattr(self.config, 'MARKET_EVENTS_ENABLED', False):
            from pathlib import Path
            from market_events import MarketEventStore
            path = Path(self.config.MARKET_EVENTS_DB_PATH)
            if path.is_file():
                try:
                    now = datetime.now(timezone.utc)
                    rows = MarketEventStore(path).calendar(symbol=symbol.upper(), kind='earnings', now=now)
                    for row in sorted(rows, key=lambda item: item.get('event_at') or '9999'):
                        stamp = pd.Timestamp(row.get('event_at'))
                        fetched = pd.Timestamp(row.get('fetched_at'))
                        if (row.get('status') == 'scheduled' and stamp.tzinfo is not None and fetched.tzinfo is not None
                                and stamp >= pd.Timestamp(now)-pd.Timedelta(days=1)
                                and 0 <= (pd.Timestamp(now)-fetched).total_seconds() <= 72*3600):
                            return {**row, 'data_status': 'available'}
                except (ValueError, TypeError, OSError, sqlite3.Error):
                    pass
            return {'data_status': 'unavailable', 'event_at': None,
                    'reason': 'A fresh sourced earnings date is unavailable; earnings risk is not cleared'}
        return self._legacy_earnings_context(symbol)

    def _legacy_earnings_context(self, symbol):
        """Best-effort compatibility when the local event calendar is disabled."""
        if not self._prefer_yahoo():
            return {'data_status': 'unavailable', 'event_at': None}
        try:
            ticker = _get_yfinance().Ticker(symbol)
            cal = ticker.calendar
            dates = cal.get('Earnings Date', []) if isinstance(cal, dict) else (
                cal.loc['Earnings Date'] if isinstance(cal, pd.DataFrame) and 'Earnings Date' in cal.index else [])
            if dates is not None and len(dates):
                value = dates.iloc[0] if isinstance(dates, pd.Series) else dates[0]
                stamp = pd.Timestamp(value)
                stamp = stamp.tz_localize('America/New_York') if stamp.tzinfo is None else stamp
                return {'data_status': 'available', 'event_at': stamp.isoformat(), 'source': 'Yahoo calendar',
                        'fetched_at': datetime.now(timezone.utc).isoformat(), 'time_precision': 'date'}
            if hasattr(ticker, 'earnings_dates') and ticker.earnings_dates is not None:
                upcoming = ticker.earnings_dates
                if not upcoming.empty:
                    future_dates = pd.to_datetime(upcoming.index, utc=True)
                    future_dates = future_dates[future_dates >= pd.Timestamp.now(tz='UTC')]
                    if len(future_dates) > 0:
                        return {'data_status': 'available', 'event_at': future_dates[0].isoformat(),
                                'source': 'Yahoo earnings dates', 'fetched_at': datetime.now(timezone.utc).isoformat()}
        except Exception as e:
            self.logger.debug('Earnings calendar unavailable for %s (%s)', symbol, type(e).__name__)
        return {'data_status': 'unavailable', 'event_at': None}

    # ── Market movers (cached, batch-downloaded) ───────────────────
    MOVERS_SYMBOLS = [
        'SNDK', 'WDC', 'STX', 'MU', 'MRVL', 'SMCI', 'ARM', 'DELL',
        'PSTG', 'NTAP', 'AVGO', 'AMD', 'NVDA', 'QCOM', 'ADI', 'LRCX',
        'KLAC', 'AMAT', 'TSM', 'ASML', 'SPY', 'QQQ', 'AAPL', 'TSLA',
        'MSFT', 'GOOGL', 'GOOG', 'AMZN', 'META', 'NFLX', 'BABA', 'DIS',
        'V', 'JPM', 'BAC', 'XOM', 'JNJ', 'PG', 'KO', 'PFE', 'T', 'VZ',
        'WMT', 'HD', 'UNH', 'CVX', 'LLY', 'ABBV', 'CRM', 'ORCL', 'ACN',
        'TMO', 'COST', 'ABT', 'DHR', 'TXN', 'NEE', 'LIN', 'NKE',
        'CMCSA', 'INTC', 'COP', 'HON', 'UPS', 'LOW', 'IBM', 'CSCO',
        'NOW', 'PANW', 'CRWD', 'SNOW', 'PLTR', 'COIN', 'HOOD', 'RBLX'
    ]

    def get_market_movers(self, count: int = 25) -> List[Dict]:
        """Get top market movers — cached for 3 minutes, batch-downloaded."""
        # Return cache if fresh
        if (self._movers_cache is not None and
                self._cache_valid(self._movers_cache_time, self.MOVERS_CACHE_TTL)):
            return self._movers_cache[:count]

        try:
            scan_count = min(len(self.MOVERS_SYMBOLS), max(int(count or 25), 100))
            symbols = list(dict.fromkeys(self.MOVERS_SYMBOLS))[:scan_count]
            if self._prefer_yahoo():
                try:
                    # Use one batch HTTP request instead of N calls
                    batch = _get_yfinance().download(
                        symbols,
                        period='2d',
                        interval='1d',
                        group_by='ticker',
                        progress=False,
                        threads=True,
                    )
                except Exception as e:
                    if self._is_rate_limit_error(e):
                        self._mark_yahoo_rate_limited(str(e))
                    else:
                        self.logger.error(f"Error getting Yahoo market movers: {e}")
                    batch = pd.DataFrame()
            else:
                batch = pd.DataFrame()

            movers = []
            if not batch.empty:
                for sym in symbols:
                    try:
                        if len(symbols) == 1:
                            df = batch
                        else:
                            df = batch[sym] if sym in batch.columns.get_level_values(0) else None
                        quote = self._quote_from_history(sym, df, source='yahoo_batch')
                        if quote:
                            self._quote_cache[sym] = quote
                            movers.append(quote)
                    except Exception:
                        continue

            if not movers and self.config.USE_ALPACA_MARKET_DATA:
                for sym in symbols:
                    quote = self._get_alpaca_quote(sym)
                    if quote:
                        self._quote_cache[sym] = quote
                        movers.append(quote)

            if not movers and self.config.USE_STOOQ_FALLBACK:
                for sym in symbols:
                    quote = self._get_stooq_quote(sym)
                    if quote:
                        self._quote_cache[sym] = quote
                        movers.append(quote)

            movers.sort(key=lambda x: abs(x.get('change_percent', 0)), reverse=True)
            self._movers_cache = movers
            self._movers_cache_time = datetime.now()
            return movers[:count]

        except Exception as e:
            self.logger.error(f"Error getting market movers: {e}")
            # Return stale cache if available
            if self._movers_cache is not None:
                return self._movers_cache[:count]
            return []

    def _quote_from_history(self, symbol: str, df: Optional[pd.DataFrame], source: str) -> Dict:
        if df is None or df.empty or len(df) < 2:
            return {}
        current_price = float(df['Close'].iloc[-1])
        previous_close = float(df['Close'].iloc[-2])
        volume = int(df['Volume'].iloc[-1]) if 'Volume' in df.columns and not pd.isna(df['Volume'].iloc[-1]) else 0
        if not np.isfinite(current_price) or not np.isfinite(previous_close) or min(current_price, previous_close) <= 0:
            return {}
        change = current_price - previous_close
        change_pct = (change / previous_close) * 100
        return {
            'symbol': symbol,
            'current_price': current_price,
            'previous_close': previous_close,
            'change': change,
            'change_percent': change_pct,
            'volume': volume,
            'avg_volume': 0,
            'market_cap': 0,
            'bid': 0,
            'ask': 0,
            **self._quote_metadata(df.index[-1], date_only=True),
            '_cache_ts': datetime.now(),
            'source': source,
        }

    # ── Technical indicators ────────────────────────────────────────
    def _add_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add comprehensive technical indicators to price data."""
        try:
            if data.empty:
                return data

            close = data['Close']
            high = data['High']
            low = data['Low']
            volume = data['Volume']

            # ── Moving Averages ────────────────────────────
            data['SMA_20'] = close.rolling(window=20).mean()
            data['SMA_50'] = close.rolling(window=50).mean()
            data['SMA_200'] = close.rolling(window=200).mean()  # NEW: key long-term level

            data['EMA_12'] = close.ewm(span=12).mean()
            data['EMA_26'] = close.ewm(span=26).mean()

            # ── MACD ───────────────────────────────────────
            data['MACD'] = data['EMA_12'] - data['EMA_26']
            data['MACD_Signal'] = data['MACD'].ewm(span=9).mean()
            data['MACD_Histogram'] = data['MACD'] - data['MACD_Signal']

            # ── RSI ────────────────────────────────────────
            delta = close.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            rs = rs.fillna(0).replace([np.inf, -np.inf], 0)
            data['RSI'] = 100 - (100 / (1 + rs))
            data['RSI'] = data['RSI'].fillna(50)

            # Fill NaN before Bollinger Bands
            data = data.ffill().bfill()

            # ── Bollinger Bands ────────────────────────────
            data['BB_Middle'] = close.rolling(window=20).mean()
            bb_std = close.rolling(window=20).std()
            data['BB_Upper'] = data['BB_Middle'] + (bb_std * 2)
            data['BB_Lower'] = data['BB_Middle'] - (bb_std * 2)

            # ── Volume indicators ──────────────────────────
            data['Volume_SMA'] = volume.rolling(window=20).mean()
            data['Volume_Ratio'] = volume / data['Volume_SMA']

            # ── OBV (On-Balance Volume) ── NEW ─────────────
            obv = [0]
            for i in range(1, len(close)):
                if close.iloc[i] > close.iloc[i - 1]:
                    obv.append(obv[-1] + volume.iloc[i])
                elif close.iloc[i] < close.iloc[i - 1]:
                    obv.append(obv[-1] - volume.iloc[i])
                else:
                    obv.append(obv[-1])
            data['OBV'] = obv
            data['OBV_SMA'] = data['OBV'].rolling(window=20).mean()

            # ── Stochastic Oscillator ── NEW ───────────────
            low_14 = low.rolling(window=14).min()
            high_14 = high.rolling(window=14).max()
            denom = high_14 - low_14
            denom = denom.replace(0, np.nan)
            data['Stoch_K'] = ((close - low_14) / denom * 100).fillna(50)
            data['Stoch_D'] = data['Stoch_K'].rolling(window=3).mean().fillna(50)

            # ── ATR (Average True Range) ── NEW ────────────
            tr1 = high - low
            tr2 = (high - close.shift()).abs()
            tr3 = (low - close.shift()).abs()
            true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            data['ATR'] = true_range.rolling(window=14).mean()
            data['ATR_pct'] = (data['ATR'] / close * 100)  # ATR as % of price

            # ── ADX (Average Directional Index) ────────────
            data = self._add_adx(data)

            # ── 52-Week High / Low Proximity ── NEW ────────
            if len(data) >= 52:
                data['High_52w'] = high.rolling(window=min(252, len(data))).max()
                data['Low_52w'] = low.rolling(window=min(252, len(data))).min()
                range_52w = data['High_52w'] - data['Low_52w']
                range_52w = range_52w.replace(0, np.nan)
                data['Pct_from_52w_high'] = ((close - data['High_52w']) / data['High_52w'] * 100).fillna(0)
                data['Pct_from_52w_low'] = ((close - data['Low_52w']) / data['Low_52w'] * 100).fillna(0)
            else:
                data['High_52w'] = high.max()
                data['Low_52w'] = low.min()
                data['Pct_from_52w_high'] = 0
                data['Pct_from_52w_low'] = 0

            return data

        except Exception as e:
            self.logger.error(f"Error adding technical indicators: {e}")
            return data

    def _add_adx(self, data: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Calculate ADX for trend-strength filtering."""
        try:
            high = data['High']
            low = data['Low']
            close = data['Close']

            plus_dm = high.diff()
            minus_dm = -low.diff()

            plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
            minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

            tr1 = high - low
            tr2 = (high - close.shift()).abs()
            tr3 = (low - close.shift()).abs()
            true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

            atr = true_range.rolling(window=period).mean()
            plus_di = 100 * (plus_dm.rolling(window=period).mean() / atr)
            minus_di = 100 * (minus_dm.rolling(window=period).mean() / atr)

            dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di))
            dx = dx.fillna(0).replace([np.inf, -np.inf], 0)
            data['ADX'] = dx.rolling(window=period).mean().fillna(0)
            data['Plus_DI'] = plus_di.fillna(0)
            data['Minus_DI'] = minus_di.fillna(0)
        except Exception as e:
            self.logger.error(f"Error computing ADX: {e}")
            data['ADX'] = 0
            data['Plus_DI'] = 0
            data['Minus_DI'] = 0
        return data

    # ── Fundamentals (cached 10 min) ────────────────────────────────
    def get_stock_fundamentals(self, symbol: str) -> Dict:
        """Return sourced fields with missing values explicitly unavailable.

        A price-feed subscription is not a financial-statement source. Zero is
        reserved for an actual supplied numeric zero, never a missing field.
        """
        cached = self._fundamentals_cache.get(symbol)
        if cached and self._cache_valid(cached.get('_cache_ts'), self.FUNDAMENTALS_CACHE_TTL):
            return cached
        fields = {
            'pe_ratio': 'trailingPE', 'forward_pe': 'forwardPE', 'peg_ratio': 'pegRatio',
            'price_to_book': 'priceToBook', 'debt_to_equity': 'debtToEquity',
            'return_on_equity': 'returnOnEquity', 'profit_margin': 'profitMargins',
            'revenue_growth': 'revenueGrowth', 'earnings_growth': 'earningsGrowth',
            'beta': 'beta', 'dividend_yield': 'dividendYield', 'market_cap': 'marketCap',
            'enterprise_value': 'enterpriseValue', 'shares_outstanding': 'sharesOutstanding',
            'float_shares': 'floatShares', 'short_ratio': 'shortRatio',
            'short_percent_of_float': 'shortPercentOfFloat', 'current_ratio': 'currentRatio',
            'operating_margins': 'operatingMargins',
        }
        fetched = datetime.now(timezone.utc)
        result = {key: None for key in fields}
        result.update(sector=None, industry=None, data_status='unavailable', source=None,
                      observed_at=None, fetched_at=fetched.isoformat(),
                      reason='Selected market-data provider does not supply verified fundamentals',
                      missing_fields=list(fields), _cache_ts=datetime.now())
        if self._prefer_yahoo():
            try:
                info = _get_yfinance().Ticker(symbol).info
                for key, remote in fields.items():
                    value = info.get(remote)
                    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) and np.isfinite(value):
                        result[key] = float(value)
                result.update(sector=info.get('sector') or None, industry=info.get('industry') or None,
                              source='yahoo_financial_snapshot')
                result['missing_fields'] = [key for key in fields if result[key] is None]
                covered = len(fields) - len(result['missing_fields'])
                result['data_status'] = 'available' if covered == len(fields) else 'partial' if covered else 'unavailable'
                result['reason'] = None if covered == len(fields) else 'Some fundamental fields are unavailable; retrieval time is not a financial publication date'
            except Exception as error:
                if self._is_rate_limit_error(error):
                    self._mark_yahoo_rate_limited(str(error))
                self.logger.warning('Fundamental data unavailable for %s (%s)', symbol, type(error).__name__)
                result['reason'] = 'Fundamental provider unavailable'
        self._fundamentals_cache[symbol] = result
        return result

    # ── Time helpers ────────────────────────────────────────────────
    def _get_eastern_time(self) -> datetime:
        utc_now = datetime.now(pytz.UTC)
        return utc_now.astimezone(self.eastern_tz)

    def get_eastern_time_string(self) -> str:
        return self._get_eastern_time().strftime("%H:%M:%S")

    def is_market_open(self) -> bool:
        now = self._get_eastern_time()
        if now.weekday() >= 5:
            return False
        current_time = now.time()
        market_open = datetime.strptime(self.config.MARKET_OPEN, "%H:%M").time()
        market_close = datetime.strptime(self.config.MARKET_CLOSE, "%H:%M").time()
        return market_open <= current_time <= market_close

    def is_extended_hours(self) -> bool:
        now = self._get_eastern_time()
        if now.weekday() >= 5:
            return False
        current_time = now.time()
        extended_start = datetime.strptime(self.config.EXTENDED_HOURS_START, "%H:%M").time()
        extended_end = datetime.strptime(self.config.EXTENDED_HOURS_END, "%H:%M").time()
        return extended_start <= current_time <= extended_end
