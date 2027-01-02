from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
import json
import math
import numpy as np
import re
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
import pytz
import threading
import time as _time
import logging
from pathlib import Path
import sqlite3
from urllib.parse import urlsplit

from config import Config
from intraday_paper import paper_status
from trading_agent import TradingAgent
from swing_runner import campaign_status, SwingCampaignMonitor
from trade_presentation import trade_presentation
from dividend_portfolio import DividendPortfolio, FUND_ALLOCATION_PROFILE, FUND_TARGET_WEIGHTS
from portfolio_actions import dividend_fund_enabled, enrich_dividend_status, read_dividend_fund_state
from swing_learning import SwingLearningJob
from macro_context import MacroContextProvider

# JSON encoder to handle numpy types
class NumpyJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, datetime):
            return obj.isoformat()
        return super().default(obj)

app = Flask(__name__)
app.json_encoder = NumpyJSONEncoder
CORS(app)

# Global trading agent instance
trading_agent = None
agent_thread = None
_macro_provider = None
_macro_lock = threading.Lock()
_watchlist_quote_service = None
_watchlist_quote_signature = None
_watchlist_quote_lock = threading.Lock()

def start_trading_agent():
    global trading_agent
    if trading_agent:
        trading_agent.start()

# ── Helpers ─────────────────────────────────────────────────────

def _safe_float(v):
    """Return 0 for NaN / Inf so JSON stays valid."""
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return 0
    return v

def convert_numpy_types(obj):
    """Recursively convert numpy types to Python native types (NaN/Inf → 0)."""
    if isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        v = float(obj)
        return _safe_float(v)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, float):
        return _safe_float(obj)
    elif isinstance(obj, datetime):
        return obj.isoformat()
    elif hasattr(obj, 'item'):
        return _safe_float(obj.item()) if isinstance(obj.item(), float) else obj.item()
    return obj

# ── Simple in-memory recommendations cache ─────────────────────
_rec_cache = {}          # {horizon: {'data': [...], 'ts': float}}
_REC_CACHE_TTL = 60      # seconds – serve cached data if < 60 s old
_REC_ANALYSIS_SYMBOLS = 80
_REC_DISPLAY_SYMBOLS = 25
_REC_WORKERS = 5
_top5_cache = {}         # {(horizon, limit, universe): {'data': {...}, 'ts': float}}
_TOP5_CACHE_TTL = 300    # seconds

_SYMBOL_RE = re.compile(r'^[A-Z0-9][A-Z0-9.\-]{0,9}$')

def _parse_symbol_list(value):
    raw_items = value if isinstance(value, list) else [value]
    symbols = []
    seen = set()
    for raw in raw_items:
        for token in re.split(r'[^A-Za-z0-9.\-]+', str(raw or '')):
            symbol = token.strip().upper()
            if not symbol or symbol in seen or not _SYMBOL_RE.match(symbol):
                continue
            seen.add(symbol)
            symbols.append(symbol)
    return symbols

def _watchlist_symbols_for_analysis():
    manual = getattr(trading_agent, 'manual_watchlist', []) or []
    symbols = manual + list(getattr(trading_agent, 'watchlist', []) or [])
    return trading_agent._unique_symbols(symbols)[:_REC_ANALYSIS_SYMBOLS]

def _watchlist_assessment(symbol, horizon):
    try:
        analysis = trading_agent.analyze_symbol(symbol, horizon=horizon)
        if analysis and 'recommendation' in analysis:
            rec = analysis['recommendation']
            return {
                'symbol': symbol,
                'current_price': analysis.get('current_price', 0),
                'action': rec.get('action', 'HOLD'),
                'confidence': rec.get('confidence', 0),
                'position_size': rec.get('position_size', 0),
                'stop_loss': rec.get('stop_loss', 0),
                'take_profit': rec.get('take_profit', 0),
                **trade_presentation(analysis.get('current_price'), rec.get('stop_loss'),
                                     rec.get('take_profit'), horizon=horizon),
                'horizon': horizon,
                'timestamp': analysis.get('timestamp', datetime.now())
            }
    except Exception as e:
        app.logger.error(f"Error analysing {symbol}: {e}")

    return _watchlist_error_assessment(symbol, horizon)

def _watchlist_error_assessment(symbol, horizon):
    return {
        'symbol': symbol,
        'current_price': 0,
        'action': 'ERROR',
        'confidence': 0,
        'position_size': 0,
        'stop_loss': 0,
        'take_profit': 0,
        **trade_presentation(0, 0, 0, horizon=horizon),
        'horizon': horizon,
        'timestamp': datetime.now()
    }

def _rank_watchlist_recommendations(recommendations):
    manual = trading_agent._unique_symbols(getattr(trading_agent, 'manual_watchlist', []) or [])
    manual_order = {symbol: idx for idx, symbol in enumerate(manual)}
    action_order = {'BUY': 0, 'SELL': 1, 'HOLD': 2, 'ERROR': 3}

    def auto_rank(rec):
        confidence = _safe_float(rec.get('confidence') or 0)
        action = str(rec.get('action') or '').upper()
        return (-confidence, action_order.get(action, 9), rec.get('symbol') or '')

    manual_rows = []
    auto_rows = []
    seen = set()
    for rec in recommendations:
        symbol = rec.get('symbol')
        if not symbol or symbol in seen:
            continue
        seen.add(symbol)
        rec['manual'] = symbol in manual_order
        if rec['manual']:
            manual_rows.append(rec)
        else:
            auto_rows.append(rec)

    manual_rows.sort(key=lambda rec: manual_order.get(rec.get('symbol'), len(manual_order)))
    auto_rows.sort(key=auto_rank)
    return (manual_rows + auto_rows)[:_REC_DISPLAY_SYMBOLS]

def _build_watchlist_recommendations(symbols, horizon):
    if not symbols:
        return []
    workers = min(_REC_WORKERS, len(symbols))
    recommendations = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_symbol = {
            executor.submit(_watchlist_assessment, symbol, horizon): symbol
            for symbol in symbols
        }
        for future in as_completed(future_to_symbol):
            try:
                recommendations.append(future.result())
            except Exception as e:
                symbol = future_to_symbol[future]
                app.logger.error(f"Error analysing {symbol}: {e}")
                recommendations.append(_watchlist_error_assessment(symbol, horizon))
    return _rank_watchlist_recommendations(recommendations)

# ── Dashboard ───────────────────────────────────────────────────

_ARCHIVED_PAPER_ACTIONS = frozenset({
    'start_agent', 'manual_trade', 'liquidate_positions', 'scan_swing_campaign',
    'approve_paper_proposal', 'reject_paper_proposal', 'record_dividend_safety_review',
    'record_dividend_paper_trade', 'record_dividend_declaration', 'process_dividend_payments',
    'capture_recommendation_simulation_open', 'scan_recommendation_entry_alerts',
    'send_top_recommendations_whatsapp', 'send_recommendation_simulation_eod_whatsapp',
    'send_recommendation_simulation_period_whatsapp',
})


def _four_sleeve_enabled(config):
    return bool(getattr(config, 'FOUR_SLEEVE_PAPER_ENABLED', False))


@app.before_request
def protect_archived_paper_books():
    if (request.method == 'POST' and request.endpoint in _ARCHIVED_PAPER_ACTIONS
            and _four_sleeve_enabled(Config())):
        return jsonify({'error': 'This action belongs to an archived portfolio.',
                        'paper_only': True, 'archived': True}), 409


def _read_four_sleeve_status(config):
    from four_sleeve_paper import read_paper_status

    try:
        start = date.fromisoformat(config.FOUR_SLEEVE_PAPER_START_DATE)
        data = read_paper_status(Path(config.FOUR_SLEEVE_PAPER_DB_PATH), start)
        if data.get('status') != 'unavailable':
            return {**data, 'enabled': True, 'read_only': True}
    except (sqlite3.Error, OSError, ValueError, AttributeError, KeyError, TypeError):
        pass
    return {'paper_only': True, 'enabled': True, 'read_only': True, 'status': 'unavailable',
            'error': 'The four-sleeve ledger is unavailable.'}


@app.route('/api/four-sleeve-paper')
def get_four_sleeve_paper():
    config = Config()
    if not _four_sleeve_enabled(config):
        return jsonify({'paper_only': True, 'enabled': False, 'read_only': True, 'status': 'disabled'})
    data = _read_four_sleeve_status(config)
    response = jsonify(convert_numpy_types(data))
    response.headers['Cache-Control'] = 'no-store, max-age=0'
    return response, 503 if data.get('status') == 'unavailable' else 200


@app.route('/')
def dashboard():
    config = Config()

    def amount(setting):
        value = getattr(config, setting, None)
        try:
            number = float(value)
            return number if not isinstance(value, bool) and math.isfinite(number) and number > 0 else None
        except (TypeError, ValueError, OverflowError):
            return None

    def money(value):
        if value is None or not math.isfinite(value):
            return 'Unknown'
        return f'${value:,.0f}' if value.is_integer() else f'${value:,.2f}'

    trading = amount('SWING_CAMPAIGN_CAPITAL')
    dividend = amount('DIVIDEND_PORTFOLIO_CAPITAL')
    goal = amount('DIVIDEND_PORTFOLIO_GOAL_MONTHLY')
    required_yield = goal * 12 / dividend * 100 if goal is not None and dividend is not None else None
    paper_capital = {'trading': money(trading), 'dividend': money(dividend),
                     'combined': money(trading + dividend) if trading is not None and dividend is not None else 'Unknown',
                     'monthly_goal': money(goal),
                     'required_yield': f'{required_yield:g}%' if required_yield is not None and math.isfinite(required_yield) else 'Unknown'}
    return render_template('dashboard.html', paper_capital=paper_capital,
                           dividend_fund_profile=dividend_fund_enabled(config),
                           four_sleeve_enabled=_four_sleeve_enabled(config))

# ── Agent status & control ──────────────────────────────────────

@app.route('/api/status')
def get_status():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        status = trading_agent.get_status()
        return jsonify(status)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/learning')
def get_learning_health():
    """Read audited learning coverage without running a job or fetching prices."""
    try:
        return jsonify(SwingLearningJob(config=Config()).health())
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/macro')
def get_macro_context():
    global _macro_provider
    try:
        with _macro_lock:
            if _macro_provider is None:
                _macro_provider = MacroContextProvider(config=Config())
            return jsonify(_macro_provider.get_context())
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/start-agent', methods=['POST'])
def start_agent():
    global trading_agent, agent_thread
    if trading_agent and trading_agent.is_running:
        return jsonify({'message': 'Trading agent is already running'})
    try:
        if not trading_agent:
            trading_agent = TradingAgent()
        if not agent_thread or not agent_thread.is_alive():
            agent_thread = threading.Thread(target=start_trading_agent, daemon=True)
            agent_thread.start()
        return jsonify({'message': 'Trading agent started'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/stop-agent', methods=['POST'])
def stop_agent():
    global trading_agent
    if not trading_agent:
        return jsonify({'message': 'Trading agent is not running'})
    try:
        trading_agent.stop()
        return jsonify({'message': 'Trading agent stopped'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ── Portfolio ───────────────────────────────────────────────────

@app.route('/api/portfolio')
def get_portfolio():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        portfolio = trading_agent.portfolio_manager.get_portfolio_summary()
        return jsonify(portfolio)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/performance')
def get_performance():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        performance = trading_agent.portfolio_manager.get_performance_metrics()
        return jsonify(performance)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/positions')
def get_positions():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        positions = [pos.to_dict() for pos in trading_agent.portfolio_manager.positions.values()]
        for position in positions:
            position.update(trade_presentation(position.get('entry_price'), position.get('stop_loss'),
                                               position.get('take_profit'), position.get('horizon', 'WEEK')))
        return jsonify({'positions': positions})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/liquidate', methods=['POST'])
def liquidate_positions():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        trading_agent.force_liquidate()
        return jsonify({'message': 'All positions liquidated'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ── Manual Buy / Sell ──────────────────────────────────────

@app.route('/api/trade', methods=['POST'])
def manual_trade():
    """Place a manual buy or sell order via Alpaca.

    Body JSON:
        symbol   (str, required) – e.g. "AAPL"
        side     (str, required) – "buy" or "sell"
        quantity (int, optional) – number of shares (default: auto-size)
        order_type (str, optional) – "market" (default) or "limit"
        limit_price (float, optional) – required when order_type is "limit"
        horizon  (str, optional) – "WEEK" or "MONTH" (default "WEEK")
    """
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500

    data = request.get_json() or {}
    symbol = (data.get('symbol') or '').upper()
    side = (data.get('side') or '').lower()
    if not symbol:
        return jsonify({'error': 'Symbol is required'}), 400
    if side not in ('buy', 'sell'):
        return jsonify({'error': 'Side must be "buy" or "sell"'}), 400

    horizon = (data.get('horizon') or 'WEEK').upper()
    if horizon not in ('WEEK', 'MONTH'):
        horizon = 'WEEK'
    order_type = data.get('order_type', 'market')
    limit_price = data.get('limit_price')

    try:
        pm = trading_agent.portfolio_manager
        broker = pm.broker

        if not broker.is_connected():
            return jsonify({'error': 'Broker not connected'}), 503

        # ── SELL path: close existing position ──────────────
        if side == 'sell':
            if symbol not in pm.positions:
                # Try Alpaca-only close
                result = broker.close_position(symbol)
                if result.get('success'):
                    trading_agent.notifications.notify_trade_closed(
                        symbol, 0, 0, 0, 'Manual sell')
                    return jsonify({'message': f'Closed Alpaca position for {symbol}', **result})
                return jsonify({'error': f'No open position in {symbol}'}), 400

            pos = pm.positions[symbol]
            quote = trading_agent.data_provider.get_real_time_quote(symbol)
            exit_price = quote.get('current_price', pos.current_price) if quote else pos.current_price
            pos.update_price(exit_price)
            pnl = pos.unrealized_pnl
            success = pm.close_position(symbol, exit_price, 'Manual sell')
            if success:
                trading_agent.notifications.notify_trade_closed(
                    symbol, pos.quantity, exit_price, pnl, 'Manual sell')
                return jsonify({
                    'message': f'Sold {symbol}',
                    'exit_price': exit_price,
                    'pnl': pnl,
                    'success': True
                })
            return jsonify({'error': f'Failed to close position for {symbol}'}), 500

        # ── BUY path ────────────────────────────────────────
        quote = trading_agent.data_provider.get_real_time_quote(symbol)
        if not quote or not quote.get('current_price'):
            return jsonify({'error': f'Cannot get price for {symbol}'}), 400

        current_price = quote['current_price']

        # Auto-size if quantity not given
        quantity = data.get('quantity')
        if not quantity:
            max_pos = pm.config.MAX_POSITION_SIZE
            quantity = max(1, int(max_pos / current_price))

        quantity = int(quantity)
        if quantity <= 0:
            return jsonify({'error': 'Quantity must be > 0'}), 400

        # Pre-check risk limits (return specific reason)
        position_size = quantity * current_price
        can_open, reason = pm.can_open_position(symbol, position_size)
        if not can_open:
            return jsonify({'error': reason}), 400

        # Get stop-loss / take-profit from strategy analysis
        stop_loss = 0
        take_profit = 0
        try:
            analysis = trading_agent.trading_strategy.analyze_stock(symbol, horizon=horizon)
            if analysis and 'recommendation' in analysis:
                rec = analysis['recommendation']
                stop_loss = rec.get('stop_loss', 0)
                take_profit = rec.get('take_profit', 0)
        except Exception:
            pass  # proceed without SL/TP

        # Check if market is open to inform user about order timing
        market_open = broker.is_market_open()

        success = pm.open_position(
            symbol=symbol, quantity=quantity,
            entry_price=current_price, position_type='LONG',
            stop_loss=stop_loss, take_profit=take_profit,
            horizon=horizon
        )

        if success:
            if market_open:
                msg = f'Bought {quantity} x {symbol} @ ${current_price:.2f}'
            else:
                msg = (f'Order for {quantity} x {symbol} queued @ ~${current_price:.2f}. '
                       f'Market is closed — it will fill at next market open.')
            trading_agent.notifications.notify_trade_opened(
                symbol, 'BUY', quantity, current_price, horizon)
            return jsonify({
                'message': msg,
                'symbol': symbol,
                'quantity': quantity,
                'price': current_price,
                'stop_loss': stop_loss,
                'take_profit': take_profit,
                'horizon': horizon,
                'market_open': market_open,
                'success': True
            })
        else:
            return jsonify({'error': f'Order for {symbol} was rejected by the broker. Check logs for details.'}), 400

    except Exception as e:
        app.logger.error(f"Manual trade error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/trading-history')
def get_trading_history():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        days = request.args.get('days', 30, type=int)
        history = trading_agent.portfolio_manager.get_trading_history(days)
        if not history.empty:
            return jsonify({'history': history.to_dict('records')})
        else:
            return jsonify({'history': []})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ── Returns by window (NEW) ────────────────────────────────────

@app.route('/api/returns')
def get_returns():
    """Get realised + unrealised returns for 1W / 1M windows."""
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        returns = trading_agent.portfolio_manager.get_returns_by_window()
        returns = convert_numpy_types(returns)
        return jsonify(returns)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ── Watchlist ───────────────────────────────────────────────────

@app.route('/api/watchlist')
def get_watchlist():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        return jsonify({'watchlist': trading_agent.watchlist})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/watchlist/add', methods=['POST'])
def add_to_watchlist():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    data = request.get_json() or {}
    symbols = _parse_symbol_list(data.get('symbols') or data.get('symbol'))
    if not symbols:
        return jsonify({'error': 'At least one valid symbol is required'}), 400
    try:
        horizon = (data.get('horizon') or 'WEEK').upper()
        if horizon not in ('WEEK', 'MONTH'):
            horizon = 'WEEK'
        added = []
        already_present = []
        for symbol in symbols:
            if trading_agent.add_to_watchlist(symbol):
                added.append(symbol)
            else:
                already_present.append(symbol)

        _rec_cache.clear()
        _top5_cache.clear()
        assessments = [
            _watchlist_assessment(symbol, horizon)
            for symbol in symbols
        ]
        return jsonify(convert_numpy_types({
            'message': f"Added/updated {len(symbols)} symbol(s): {', '.join(symbols)}",
            'symbols': symbols,
            'added': added,
            'already_present': already_present,
            'assessments': assessments,
            'watchlist': trading_agent.watchlist,
            'horizon': horizon
        }))
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/watchlist/remove', methods=['POST'])
def remove_from_watchlist():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    data = request.get_json()
    symbol = data.get('symbol', '').upper()
    if not symbol:
        return jsonify({'error': 'Symbol is required'}), 400
    try:
        removed = trading_agent.remove_from_watchlist(symbol)
        _rec_cache.clear()
        _top5_cache.clear()
        return jsonify({
            'message': f"{'Removed' if removed else 'Did not find'} {symbol} in watchlist",
            'removed': removed,
            'watchlist': trading_agent.watchlist
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/watchlist/recommendations')
def get_watchlist_recommendations():
    """Get recommendations for watchlist symbols."""
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        horizon = request.args.get('horizon', 'WEEK').upper()
        if horizon not in ('WEEK', 'MONTH'):
            horizon = 'WEEK'
        refresh = request.args.get('refresh', 'false').lower() == 'true'
        symbols = _watchlist_symbols_for_analysis()

        # ── Return cached data if fresh enough ─────────────────
        cached = _rec_cache.get(horizon)
        if (
            not refresh
            and cached
            and cached.get('symbols') == symbols
            and (_time.time() - cached['ts']) < _REC_CACHE_TTL
        ):
            return jsonify({
                'recommendations': cached['data'],
                'generated_at': cached.get('generated_at') or datetime.fromtimestamp(cached['ts'], timezone.utc).isoformat(),
                'horizon': horizon,
                'cached': True,
                'analyzed_count': cached.get('analyzed_count', len(symbols)),
                'returned_count': len(cached['data']),
                'candidate_count': len(symbols),
                'analysis_limit': _REC_ANALYSIS_SYMBOLS,
                'display_limit': _REC_DISPLAY_SYMBOLS,
            })

        # ── Build fresh recommendations ────────────────────────
        recommendations = _build_watchlist_recommendations(symbols, horizon)

        recommendations = convert_numpy_types(recommendations)

        # ── Store in cache ─────────────────────────────────────
        _rec_cache[horizon] = {
            'data': recommendations,
            'ts': _time.time(),
            'generated_at': datetime.now(timezone.utc).isoformat(),
            'symbols': symbols,
            'analyzed_count': len(symbols),
        }

        return jsonify({
            'recommendations': recommendations,
            'generated_at': _rec_cache[horizon]['generated_at'],
            'horizon': horizon,
            'analyzed_count': len(symbols),
            'returned_count': len(recommendations),
            'candidate_count': len(symbols),
            'analysis_limit': _REC_ANALYSIS_SYMBOLS,
            'display_limit': _REC_DISPLAY_SYMBOLS,
        })
    except Exception as e:
        app.logger.error(f"Error getting watchlist recommendations: {e}")
        return jsonify({'error': str(e)}), 500

# ── Analysis ────────────────────────────────────────────────────

@app.route('/api/recommendations/top5')
def get_top_recommendations():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        horizon = request.args.get('horizon', 'WEEK').upper()
        if horizon not in ('WEEK', 'MONTH'):
            horizon = 'WEEK'
        refresh = request.args.get('refresh', 'false').lower() == 'true'
        limit = max(1, min(request.args.get('limit', 5, type=int), 10))
        default_universe_size = Config.TOP_RECOMMENDATIONS_UNIVERSE_SIZE
        universe_size = max(limit, min(request.args.get('universe_size', default_universe_size, type=int), 120))
        cache_key = (horizon, limit, universe_size)

        cached = _top5_cache.get(cache_key)
        if not refresh and cached and (_time.time() - cached['ts']) < _TOP5_CACHE_TTL:
            data = dict(cached['data'])
            data['cached'] = True
            return jsonify(convert_numpy_types(data))

        result = trading_agent.get_top_recommendations(
            horizon=horizon,
            limit=limit,
            universe_size=universe_size,
        )
        result = convert_numpy_types(result)
        _top5_cache[cache_key] = {'data': result, 'ts': _time.time()}
        return jsonify(result)
    except Exception as e:
        app.logger.error(f"Error getting top recommendations: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/recommendations/symbol/<symbol>')
def get_symbol_council_recommendation(symbol):
    """Run the trading council for one validated ticker symbol."""
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        symbol = str(symbol or '').strip().upper()
        if not _SYMBOL_RE.fullmatch(symbol):
            return jsonify({'error': 'Invalid ticker symbol'}), 400
        horizon = str(request.args.get('horizon', 'WEEK')).strip().upper()
        if horizon not in {'WEEK', 'MONTH'}:
            return jsonify({'error': 'horizon must be WEEK or MONTH'}), 400

        result = trading_agent.get_symbol_council_recommendation(symbol, horizon)
        status = 404 if result.get('error') else 200
        return jsonify(convert_numpy_types(result)), status
    except Exception as e:
        app.logger.error(f"Error getting symbol council recommendation: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/recommendations/top5/send-whatsapp', methods=['POST'])
def send_top_recommendations_whatsapp():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        data = request.get_json() or {}
        horizon = (data.get('horizon') or 'WEEK').upper()
        if horizon not in ('WEEK', 'MONTH'):
            horizon = 'WEEK'
        limit = max(1, min(int(data.get('limit') or 5), 10))
        default_universe_size = Config.TOP_RECOMMENDATIONS_UNIVERSE_SIZE
        universe_size = max(limit, min(int(data.get('universe_size') or default_universe_size), 120))
        target = data.get('target') or None

        result = trading_agent.send_top_recommendations_whatsapp(
            horizon=horizon,
            limit=limit,
            universe_size=universe_size,
            target=target,
        )
        result = convert_numpy_types(result)
        if result.get('delivery', {}).get('sent') or result.get('delivery', {}).get('skipped'):
            return jsonify(result)
        detail = trading_agent.notifications.get_last_error()
        return jsonify({
            'error': 'Failed to send OpenClaw WhatsApp message. Check OpenClaw config.',
            'detail': detail,
            **result
        }), 400
    except Exception as e:
        app.logger.error(f"Error sending top recommendations: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/recommendations/simulation/open', methods=['POST'])
def capture_recommendation_simulation_open():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        data = request.get_json() or {}
        top_n = data.get('top_n') or None
        result = trading_agent.trade_simulator.capture_open_trades(top_n=top_n)
        return jsonify(convert_numpy_types(result))
    except Exception as e:
        app.logger.error(f"Error capturing simulated open trades: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/recommendations/entry-alerts/scan', methods=['POST'])
def scan_recommendation_entry_alerts():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        data = request.get_json() or {}
        top_n = data.get('top_n') or None
        max_alerts = data.get('max_alerts') or None
        historical = bool(data.get('historical', False))
        send_whatsapp = bool(data.get('send_whatsapp', False))
        result = trading_agent.trade_simulator.capture_entry_alerts(
            top_n=top_n,
            max_alerts=max_alerts,
            historical=historical,
        )
        if send_whatsapp and result.get('captured', 0) > 0:
            result = trading_agent.trade_simulator.send_entry_alerts_whatsapp(result)
        return jsonify(convert_numpy_types(result))
    except Exception as e:
        app.logger.error(f"Error scanning entry alerts: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/recommendations/simulation/eod')
def get_recommendation_simulation_eod():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        result = trading_agent.trade_simulator.build_eod_summary()
        return jsonify(convert_numpy_types(result))
    except Exception as e:
        app.logger.error(f"Error getting simulated EOD summary: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/recommendations/simulation/eod/send-whatsapp', methods=['POST'])
def send_recommendation_simulation_eod_whatsapp():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        result = trading_agent.trade_simulator.send_eod_summary_whatsapp()
        result = convert_numpy_types(result)
        if result.get('delivery', {}).get('sent'):
            return jsonify(result)
        return jsonify({
            'error': 'Failed to send simulated EOD WhatsApp summary.',
            **result
        }), 400
    except Exception as e:
        app.logger.error(f"Error sending simulated EOD summary: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/recommendations/simulation/period/<period>')
def get_recommendation_simulation_period(period):
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        result = trading_agent.trade_simulator.build_period_summary(period.upper())
        return jsonify(convert_numpy_types(result))
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        app.logger.error(f"Error getting simulated period summary: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/recommendations/simulation/period/<period>/send-whatsapp', methods=['POST'])
def send_recommendation_simulation_period_whatsapp(period):
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        result = trading_agent.trade_simulator.send_period_summary_whatsapp(period.upper())
        result = convert_numpy_types(result)
        if result.get('delivery', {}).get('sent'):
            return jsonify(result)
        return jsonify({'error': 'Failed to send period summary.', **result}), 400
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        app.logger.error(f"Error sending simulated period summary: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/analyze/<symbol>')
def analyze_symbol(symbol):
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        horizon = request.args.get('horizon', 'WEEK').upper()
        analysis = trading_agent.analyze_symbol(symbol.upper(), horizon=horizon)
        analysis = convert_numpy_types(analysis)
        return jsonify(analysis)
    except Exception as e:
        app.logger.error(f"Error analysing {symbol}: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/analyze/<symbol>/all')
def analyze_symbol_all(symbol):
    """Analyse a symbol across all three horizons."""
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        analysis = trading_agent.analyze_symbol_all_horizons(symbol.upper())
        analysis = convert_numpy_types(analysis)
        return jsonify(analysis)
    except Exception as e:
        app.logger.error(f"Error analysing {symbol} (all horizons): {e}")
        return jsonify({'error': str(e)}), 500

# ── Market movers ───────────────────────────────────────────────

def _archived_book_status(book, config):
    from live_dashboard import read_paper_books

    saved = read_paper_books(config)[book]
    fields = ('available', 'initial_capital', 'cash', 'equity', 'total_pnl', 'positions',
              'positions_count', 'receivable', 'start_date')
    archived = {**{key: saved.get(key) for key in fields}, 'status': 'archived', 'archived': True,
                'read_only': True, 'paper_only': True, 'automatic_purchases': False, 'proposals_enabled': False}
    if saved.get('available'):
        table = 'campaign_trades' if book == 'trading' else 'dividend_trades'
        try:
            with closing(sqlite3.connect(Path(saved['ledger_path']).as_uri() + '?mode=ro', uri=True, timeout=2)) as conn:
                conn.row_factory = sqlite3.Row
                archived['trades'] = [dict(row) for row in conn.execute(f'SELECT * FROM {table} ORDER BY id DESC LIMIT 50')]
        except (sqlite3.Error, OSError, ValueError):
            archived['trade_history_unavailable'] = True
    return archived


@app.route('/api/campaign')
def get_swing_campaign():
    try:
        from portfolio_actions import enrich_trading_status
        config = Config()
        if _four_sleeve_enabled(config):
            return jsonify(convert_numpy_types(_archived_book_status('trading', config)))
        if not Path(config.SWING_CAMPAIGN_DB_PATH).is_file():
            raise ValueError('The active trading ledger is missing; no empty replacement was created')
        state = enrich_trading_status(campaign_status(config=config), config=config)
        state['automatic_purchases'] = bool(config.SWING_CAMPAIGN_ENABLED and not config.PAPER_PROPOSALS_ENABLED)
        state['proposals_enabled'] = bool(config.SWING_CAMPAIGN_ENABLED and config.PAPER_PROPOSALS_ENABLED)
        return jsonify(convert_numpy_types(state))
    except (ValueError, OSError) as exc:
        return jsonify({'error': str(exc)}), 400


@app.route('/api/watchlist/quotes')
def get_watchlist_quotes():
    """Read prices only; never construct a trading agent or rerun research."""
    from live_dashboard import WatchlistQuoteService
    global _watchlist_quote_service, _watchlist_quote_signature
    try:
        symbols = WatchlistQuoteService.parse_symbols(request.args.get('symbols'))
    except ValueError as error:
        return jsonify({'error': str(error), 'quotes': [], 'read_only': True}), 400
    try:
        config = Config()
        signature = tuple(getattr(config, name, None) for name in (
            'USE_ALPACA_MARKET_DATA', 'ALPACA_API_KEY', 'ALPACA_SECRET_KEY', 'ALPACA_DATA_FEED'))
        with _watchlist_quote_lock:
            if _watchlist_quote_service is None or _watchlist_quote_signature != signature:
                _watchlist_quote_service = WatchlistQuoteService(config=config)
                _watchlist_quote_signature = signature
            service = _watchlist_quote_service
        response = jsonify(convert_numpy_types(service.get_quotes(symbols)))
        response.headers['Cache-Control'] = 'no-store, max-age=0'
        return response
    except Exception:
        app.logger.warning('Watchlist quote service unavailable')
        return jsonify({'error': 'Market quotes temporarily unavailable', 'quotes': [], 'read_only': True}), 503


@app.route('/api/market/live')
def get_live_paper_values():
    from live_dashboard import LiveDashboardService
    # Reads only local observations: slow external sources never hold this route.
    config = Config()
    window = request.args.get('window', 'ALL')
    result = LiveDashboardService(config=config).status(window)
    if _four_sleeve_enabled(config):
        account = _read_four_sleeve_status(config)
        points = account.pop('equity_history', [])
        result['four_sleeve_paper'] = account
        result['portfolios'] = {}
        result['history'] = {'points': points, 'range': window,
                             'basis': 'Saved marks from completed trading sessions'}
    return jsonify(convert_numpy_types(result))


@app.route('/api/events')
def get_market_events():
    import sqlite3
    from market_events import MarketEventStore
    from event_risk import format_event_row
    from ipaddress import ip_address
    config, now = Config(), datetime.now(timezone.utc)
    path = Path(config.MARKET_EVENTS_DB_PATH)
    if not config.MARKET_EVENTS_ENABLED or not path.is_file():
        return jsonify({'enabled': bool(config.MARKET_EVENTS_ENABLED), 'events': [], 'calendar': [],
                        'health': {'status': 'unknown', 'sources': {}, 'reason': 'Waiting for source checks'}})
    try:
        store = MarketEventStore(path)
        def public_row(raw):
            row = format_event_row(raw, now=now, config=config)
            url = str(row.get('source_url') or '')
            parsed = urlsplit(url)
            host = parsed.hostname or ''
            trusted = (parsed.scheme == 'https' and not parsed.username and not parsed.password
                       and parsed.port in {None, 443} and '.' in host
                       and not host.endswith(('.local', '.internal', '.localhost'))
                       and not any(ord(char) < 33 for char in url))
            try:
                ip_address(host)
                trusted = False
            except ValueError:
                pass
            row.update(url=url, url_verified=bool(trusted))
            return row
        health = store.health()
        states = [value for value in health.get('sources', {}).values() if value.get('status') != 'disabled']
        successes = sum(value.get('status') in {'available', 'partial', 'ok', 'healthy'} and not value.get('is_stale') for value in states)
        complete = states and all(value.get('status') in {'available', 'ok', 'healthy'} and not value.get('is_stale') for value in states)
        health['status'] = 'available' if complete else 'partial' if successes else 'unavailable'
        news = [public_row(row) for row in store.events(now=now, limit=40, max_age_hours=72)]
        calendar = [public_row(row) for row in store.calendar(now=now, limit=10000)]
        calendar = sorted([row for row in calendar if row.get('event_at') and row['event_at'] >= now.isoformat()],
                          key=lambda row: row['event_at'])[:30]
        return jsonify({'enabled': True, 'events': news, 'calendar': calendar, 'health': health,
                        'paper_only': True, 'automatic_news_sales': False})
    except (ValueError, OSError, sqlite3.Error) as error:
        return jsonify({'enabled': True, 'events': [], 'calendar': [],
                        'health': {'status': 'unavailable', 'reason': type(error).__name__}})


@app.route('/api/events/evaluation')
def get_event_evaluation():
    from event_evaluation import EventComparisonService
    return jsonify(convert_numpy_types(EventComparisonService(config=Config()).status()))


@app.route('/api/campaign/scan', methods=['POST'])
def scan_swing_campaign():
    # Paper ledger only. The dashboard/API call does not send messages.
    try:
        return jsonify(convert_numpy_types(SwingCampaignMonitor().scan(deliver=False)))
    except (ValueError, OSError) as exc:
        return jsonify({'error': str(exc)}), 400


@app.route('/api/research/intraday')
def get_intraday_paper_research():
    return jsonify(paper_status())


def _dividend_portfolio():
    config = Config()
    if not Path(config.DIVIDEND_PORTFOLIO_DB_PATH).is_file():
        raise ValueError('The active dividend ledger is missing; no empty replacement was created')
    return DividendPortfolio(db_path=config.DIVIDEND_PORTFOLIO_DB_PATH, config=config)


def _dividend_public_status(state):
    config = Config()
    enabled = config.DIVIDEND_PORTFOLIO_ENABLED
    fund_profile = dividend_fund_enabled(config)
    confirmation_required = bool(getattr(config, 'PAPER_PROPOSALS_ENABLED', False))
    proposal_mode = not fund_profile and confirmation_required
    automatic = enabled and config.DIVIDEND_PORTFOLIO_AUTO_ALLOCATE and not confirmation_required
    today = datetime.now(timezone.utc).astimezone(pytz.timezone('America/New_York')).date().isoformat()
    state = dict(state)
    state['start_date'] = config.DIVIDEND_PORTFOLIO_START_DATE
    state['automatic_purchases'] = automatic
    state['proposals_enabled'] = enabled and proposal_mode
    state['status'] = ('scheduled' if today < state['start_date'] else 'active') if enabled else 'ready_for_review'
    state['automation'] = {
        'enabled': enabled, 'paper_only': True, 'one_time_allocation': automatic,
        'scan_seconds': config.DIVIDEND_PORTFOLIO_SCAN_SECONDS,
        'weekly_update': 'First trading session each week, after 10:00 a.m. Eastern',
        'monthly_update': 'Final trading session of the month, after the close',
        'quarterly_review': 'Final trading session of each calendar quarter',
        'event_alerts': ('Time-limited buy proposals, ' if proposal_mode else 'Automatic simulated buys, ')
                        + 'recorded paper fills, SELL risk signals and verified payout reviews',
        'research_coverage': ('Saved fund reviews and verified cash distribution declarations' if fund_profile else
                              'Verified declaration reference; not a comprehensive live corporate-news feed'),
    }
    if automatic:
        held = {position['symbol'] for position in state['positions']}
        state['allocation_plan'] = [
            {**item, 'next_step': 'Held; review quarterly' if item['symbol'] in held else
             'Scheduled paper allocation after fund and session checks' if fund_profile else
             'Scheduled paper allocation when fresh regular-session prices and sourced rates qualify'}
            for item in state['allocation_plan']]
    return state


def _action_json():
    origin = request.headers.get('Origin')
    if origin and urlsplit(origin).netloc != request.host:
        raise ValueError('Portfolio actions must originate from this dashboard')
    value = request.get_json(silent=True)
    if not isinstance(value, dict):
        raise ValueError('A JSON action object is required')
    return value


@app.route('/api/paper-proposals')
def get_paper_proposals():
    from proposal_execution import book_path
    from trade_proposals import PaperProposalStore
    config, rows = Config(), []
    if _four_sleeve_enabled(config) or not config.PAPER_PROPOSALS_ENABLED:
        return jsonify({'paper_only': True, 'enabled': False, 'proposals': [],
                        'actual_holdings_enabled': bool(config.CONFIRMED_HOLDINGS_ENABLED)})
    for book in ('trading', 'dividend'):
        path = book_path(config, book)
        if path.is_file():
            rows.extend(PaperProposalStore(path, config=config).list(book=book))
    return jsonify({'paper_only': True, 'enabled': bool(config.PAPER_PROPOSALS_ENABLED),
                    'actual_holdings_enabled': bool(config.CONFIRMED_HOLDINGS_ENABLED),
                    'proposals': sorted(rows, key=lambda row: row['created_at'], reverse=True)[:50]})


@app.route('/api/paper-proposals/<book>/<proposal_id>/approve', methods=['POST'])
def approve_paper_proposal(book, proposal_id):
    from proposal_execution import PaperApprovalService
    try:
        data = _action_json()
        if data.get('acknowledge_proposal') is not True:
            raise ValueError('Explicitly acknowledge this proposal before approving a paper entry')
        return jsonify(convert_numpy_types(PaperApprovalService(config=Config()).approve(
            book, proposal_id, acknowledge_proposal=True)))
    except (ValueError, OSError) as error:
        return jsonify({'error': str(error), 'paper_only': True}), 400


@app.route('/api/paper-proposals/<book>/<proposal_id>/reject', methods=['POST'])
def reject_paper_proposal(book, proposal_id):
    from proposal_execution import book_path
    from trade_proposals import PaperProposalStore
    try:
        _action_json()
        config = Config()
        path = book_path(config, book)
        if not path.is_file():
            raise ValueError('Active portfolio unavailable')
        store = PaperProposalStore(path, config=config)
        store.reject(proposal_id, book=book)
        return jsonify({'paper_only': True, 'proposal': store.get(proposal_id, book=book)})
    except (ValueError, OSError) as error:
        return jsonify({'error': str(error)}), 400


@app.route('/api/dividends/safety')
def get_dividend_safety():
    from dividend_safety import DividendSafetyStore
    from dividend_portfolio import CANDIDATES, REVIEWED_CANDIDATES
    config = Config()
    if _four_sleeve_enabled(config):
        return jsonify({'archived': True, 'read_only': True, 'checks': {}, 'paper_decisions': []})
    path = Path(config.DIVIDEND_PORTFOLIO_DB_PATH)
    if not path.is_file():
        return jsonify({'error': 'Dividend ledger unavailable'}), 400
    if dividend_fund_enabled(config):
        checks, decisions = read_dividend_fund_state(path)
        return jsonify({'allocation_profile': FUND_ALLOCATION_PROFILE, 'checks': checks,
                        'paper_decisions': decisions, 'initial_allocation_symbols': list(FUND_TARGET_WEIGHTS),
                        'rotation_only_symbols': [], 'basis': 'Saved fund reviews from the dividend paper monitor'})
    store = DividendSafetyStore(path, config=config)
    return jsonify({'checks': {symbol: store.evaluate(symbol) for symbol in REVIEWED_CANDIDATES}, 'policy': store.policy,
                    'initial_allocation_symbols': list(CANDIDATES),
                    'rotation_only_symbols': [symbol for symbol in REVIEWED_CANDIDATES if symbol not in CANDIDATES],
                    'basis': 'Sourced financial reviews; unknown or non-passing reviews block new dividend buys'})


@app.route('/api/dividends/safety-review', methods=['POST'])
def record_dividend_safety_review():
    from dividend_safety import DividendSafetyStore
    try:
        data = _action_json()
        config = Config()
        if dividend_fund_enabled(config):
            raise ValueError('ETF reviews are recorded by the dividend paper monitor')
        if not Path(config.DIVIDEND_PORTFOLIO_DB_PATH).is_file():
            raise ValueError('Dividend ledger unavailable')
        result = DividendSafetyStore(config.DIVIDEND_PORTFOLIO_DB_PATH, config=config).record_review(
            data.get('symbol'), data.get('review'))
        return jsonify(result)
    except (ValueError, OSError) as error:
        return jsonify({'error': str(error)}), 400


@app.route('/api/confirmed-holdings')
def get_confirmed_holdings():
    if not Config().CONFIRMED_HOLDINGS_ENABLED:
        return jsonify({'enabled': False, 'positions': [], 'alerts': [], 'broker_orders': False})
    from confirmed_holdings import ConfirmedHoldingsMonitor
    return jsonify({**ConfirmedHoldingsMonitor(config=Config()).status(), 'enabled': True})


@app.route('/api/confirmed-holdings/buy', methods=['POST'])
def record_confirmed_actual_buy():
    from confirmed_holdings import ConfirmedHoldingsMonitor
    from proposal_execution import book_path
    from trade_proposals import PaperProposalStore
    try:
        if not Config().CONFIRMED_HOLDINGS_ENABLED:
            raise ValueError('Actual-holdings recording is disabled; this system is paper simulation only')
        data = _action_json()
        if data.get('confirmed_actual_fill') is not True:
            raise ValueError('Confirm that this BUY was already executed in your brokerage account')
        config, book = Config(), data.get('book')
        path = book_path(config, book)
        if not path.is_file():
            raise ValueError('Active proposal ledger unavailable')
        proposal = PaperProposalStore(path, config=config).get(data.get('proposal_id'), book=book)
        if not proposal:
            raise ValueError('Proposal was not found in this portfolio')
        result = ConfirmedHoldingsMonitor(config=config).record_buy(
            book=book, proposal_id=proposal['id'], symbol=proposal['symbol'],
            quantity=data.get('quantity'), entry_price=data.get('entry_price'), entry_at=data.get('entry_at'),
            stop_price=proposal.get('stop_loss'), target_price=proposal.get('target_price'), fee=data.get('fee', 0))
        return jsonify(result)
    except (ValueError, OSError) as error:
        return jsonify({'error': str(error), 'brokerage_order_placed': False}), 400


@app.route('/api/confirmed-holdings/sell', methods=['POST'])
def record_confirmed_actual_sell():
    from confirmed_holdings import ConfirmedHoldingsMonitor
    try:
        if not Config().CONFIRMED_HOLDINGS_ENABLED:
            raise ValueError('Actual-holdings recording is disabled; this system is paper simulation only')
        data = _action_json()
        if data.get('confirmed_actual_fill') is not True:
            raise ValueError('Confirm that this SELL was already executed in your brokerage account')
        result = ConfirmedHoldingsMonitor(config=Config()).record_sell(
            book=data.get('book'), symbol=data.get('symbol'), quantity=data.get('quantity'),
            exit_price=data.get('exit_price'), exit_at=data.get('exit_at'), event_id=data.get('event_id'), fee=data.get('fee', 0))
        return jsonify(result)
    except (ValueError, OSError) as error:
        return jsonify({'error': str(error), 'brokerage_order_placed': False}), 400


@app.route('/api/dividends')
def get_dividend_portfolio():
    try:
        config = Config()
        if _four_sleeve_enabled(config):
            return jsonify(convert_numpy_types(_archived_book_status('dividend', config)))
        state = enrich_dividend_status(_dividend_portfolio().status(), config=config)
        return jsonify(convert_numpy_types(_dividend_public_status(state)))
    except (ValueError, OSError) as exc:
        return jsonify({'error': str(exc)}), 400


@app.route('/api/dividends/paper-trade', methods=['POST'])
def record_dividend_paper_trade():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'error': 'A JSON paper-trade object is required'}), 400
    side = str(data.get('side') or '').upper()
    if side not in {'BUY', 'SELL'}:
        return jsonify({'error': 'side must be BUY or SELL'}), 400
    try:
        config = Config()
        if side == 'BUY':
            if dividend_fund_enabled(config):
                raise ValueError('ETF paper entries require the fund and session checks performed by the dividend monitor')
            if getattr(config, 'PAPER_PROPOSALS_ENABLED', False):
                raise ValueError('Use an unexpired buy proposal and explicit paper approval; this endpoint cannot bypass entry checks')
        portfolio = _dividend_portfolio()
        method = portfolio.record_paper_buy if side == 'BUY' else portfolio.record_paper_sell
        result = method(symbol=data.get('symbol'), quantity=data.get('quantity'), price=data.get('price'),
                        observed_at=data.get('observed_at'), source=data.get('source'))
        return jsonify(convert_numpy_types(_dividend_public_status(result)))
    except (ValueError, OSError) as exc:
        return jsonify({'error': str(exc)}), 400


@app.route('/api/dividends/declarations', methods=['POST'])
def record_dividend_declaration():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'error': 'A sourced dividend declaration is required'}), 400
    try:
        result = _dividend_portfolio().record_dividend(
            symbol=data.get('symbol'), amount_per_share=data.get('amount_per_share'),
            ex_date=data.get('ex_date'), pay_date=data.get('pay_date'), declared_at=data.get('declared_at'),
            source_url=data.get('source_url'), kind=data.get('kind', 'regular'),
            currency=data.get('currency', 'USD'), payments_per_year=data.get('payments_per_year'),
            tax_character=data.get('tax_character', 'unclassified'))
        return jsonify(convert_numpy_types(_dividend_public_status(result)))
    except (ValueError, OSError) as exc:
        return jsonify({'error': str(exc)}), 400


@app.route('/api/dividends/payments/process', methods=['POST'])
def process_dividend_payments():
    try:
        return jsonify(convert_numpy_types(_dividend_public_status(_dividend_portfolio().process_payments())))
    except (ValueError, OSError) as exc:
        return jsonify({'error': str(exc)}), 400


@app.route('/api/market-movers')
def get_market_movers():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        count = request.args.get('count', 20, type=int)
        movers = trading_agent.data_provider.get_market_movers(count)
        return jsonify({'movers': movers})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ── Config ──────────────────────────────────────────────────────

@app.route('/api/config')
def get_config():
    try:
        config = Config()
        config_dict = {
            'MAX_PORTFOLIO_VALUE': config.MAX_PORTFOLIO_VALUE,
            'MAX_POSITION_SIZE': config.MAX_POSITION_SIZE,
            'WEEK_STOP_LOSS_PCT': config.WEEK_STOP_LOSS_PCT,
            'WEEK_TAKE_PROFIT_PCT': config.WEEK_TAKE_PROFIT_PCT,
            'MONTH_STOP_LOSS_PCT': config.MONTH_STOP_LOSS_PCT,
            'MONTH_TAKE_PROFIT_PCT': config.MONTH_TAKE_PROFIT_PCT,
            'MAX_DAILY_LOSS': config.MAX_DAILY_LOSS,
            'MAX_POSITIONS': config.MAX_POSITIONS,
            'AUTO_TRADE_ENABLED': config.AUTO_TRADE_ENABLED,
            'ENTRY_ALERTS_ENABLED': config.ENTRY_ALERTS_ENABLED,
            'ENTRY_ALERT_START_TIME': config.ENTRY_ALERT_START_TIME,
            'ENTRY_ALERT_END_TIME': config.ENTRY_ALERT_END_TIME,
            'ENTRY_ALERT_SCAN_INTERVAL_MINUTES': config.ENTRY_ALERT_SCAN_INTERVAL_MINUTES,
            'ENTRY_ALERT_SKIP_OPEN_MINUTES': config.ENTRY_ALERT_SKIP_OPEN_MINUTES,
            'ENTRY_ALERT_SKIP_CLOSE_MINUTES': config.ENTRY_ALERT_SKIP_CLOSE_MINUTES,
            'ENTRY_ALERT_MIN_DIP_PCT': config.ENTRY_ALERT_MIN_DIP_PCT,
            'ENTRY_ALERT_MIN_BOUNCE_PCT': config.ENTRY_ALERT_MIN_BOUNCE_PCT,
            'ENTRY_ALERT_MIN_RISK_REWARD': config.ENTRY_ALERT_MIN_RISK_REWARD,
            'PROFIT_TARGET_WEEKLY': config.PROFIT_TARGET_WEEKLY,
            'PROFIT_TARGET_MONTHLY': config.PROFIT_TARGET_MONTHLY,
            'RSI_OVERSOLD': config.RSI_OVERSOLD,
            'RSI_OVERBOUGHT': config.RSI_OVERBOUGHT,
            'VOLUME_SPIKE_THRESHOLD': config.VOLUME_SPIKE_THRESHOLD
        }
        return jsonify(config_dict)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ── Broker ──────────────────────────────────────────────────────

@app.route('/api/broker/account')
def get_broker_account():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        if hasattr(trading_agent.portfolio_manager, 'broker'):
            account_info = trading_agent.portfolio_manager.broker.get_account_info()
            broker_connected = trading_agent.portfolio_manager.broker.is_connected()
            return jsonify({'connected': broker_connected, 'account_info': account_info})
        else:
            return jsonify({'connected': False, 'account_info': {}})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/broker/orders')
def get_broker_orders():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        if hasattr(trading_agent.portfolio_manager, 'broker'):
            orders = trading_agent.portfolio_manager.broker.get_orders(limit=50)
            return jsonify({'orders': orders})
        else:
            return jsonify({'orders': []})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ── Auto watchlist / screening ──────────────────────────────────

@app.route('/api/auto-watchlist/enable', methods=['POST'])
def enable_auto_watchlist():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        data = request.get_json() or {}
        enabled = data.get('enabled', True)
        trading_agent.enable_auto_watchlist(enabled)
        return jsonify({
            'message': f"Auto watchlist {'enabled' if enabled else 'disabled'}",
            'enabled': enabled
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/screen-stocks')
def screen_stocks():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        screen_type = request.args.get('type', 'swing')
        max_stocks = request.args.get('max_stocks', 25, type=int)
        screened_stocks = trading_agent.screen_stocks_manual(screen_type, max_stocks)

        added = []
        for sym in screened_stocks:
            if sym not in trading_agent.watchlist:
                added.append(sym)
        if added:
            trading_agent._set_watchlist(trading_agent.watchlist + added)
            app.logger.info(f"Screen added {len(added)} new symbols to watchlist")

        _rec_cache.clear()

        return jsonify({
            'screen_type': screen_type,
            'stocks': screened_stocks,
            'count': len(screened_stocks),
            'added_to_watchlist': len(added)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/screening-options')
def get_screening_options():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        options = trading_agent.get_screening_options()
        return jsonify({'options': options})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/auto-watchlist/status')
def get_auto_watchlist_status():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        return jsonify({
            'enabled': trading_agent.auto_watchlist_enabled,
            'last_update': trading_agent.last_watchlist_update.isoformat()
                if trading_agent.last_watchlist_update != trading_agent.last_watchlist_update.min else None,
            'watchlist_size': len(trading_agent.watchlist)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ── Notifications (NEW) ────────────────────────────────────────

@app.route('/api/notifications/config', methods=['GET'])
def get_notification_config():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        ns = trading_agent.notifications
        return jsonify({
            'enabled': ns.is_enabled(),
            'openclaw_enabled': ns.is_openclaw_enabled(),
            'openclaw_target': ns.get_openclaw_target(),
            'recipient_locked': True,
            'openclaw_allowed_targets': ns.get_openclaw_allowed_targets()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/notifications/config', methods=['POST'])
def update_notification_config():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        data = request.get_json() or {}
        ns = trading_agent.notifications
        
        if 'enabled' in data:
            ns.enable(data['enabled'])
        if 'openclaw_enabled' in data:
            ns.enable_openclaw(data['openclaw_enabled'])
        if 'openclaw_target' in data:
            if not ns.set_openclaw_target(data['openclaw_target']):
                return jsonify({
                    'error': 'Unsafe or unapproved OpenClaw WhatsApp target.',
                    'detail': ns.get_last_error()
                }), 400
        
        return jsonify({
            'message': 'Notification settings updated',
            'enabled': ns.is_enabled(),
            'openclaw_enabled': ns.is_openclaw_enabled(),
            'openclaw_target': ns.get_openclaw_target(),
            'openclaw_allowed_targets': ns.get_openclaw_allowed_targets()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ── Error handlers ──────────────────────────────────────────────

@app.route('/api/notifications/test-whatsapp', methods=['POST'])
def test_openclaw_whatsapp():
    if not trading_agent:
        return jsonify({'error': 'Trading agent not initialized'}), 500
    try:
        data = request.get_json() or {}
        target = data.get('target') or None
        success = trading_agent.notifications.send_openclaw_test(target=target)
        if success:
            return jsonify({'message': 'Test OpenClaw WhatsApp sent successfully'})
        return jsonify({
            'error': 'Failed to send OpenClaw WhatsApp. Check OpenClaw configuration.',
            'detail': trading_agent.notifications.get_last_error()
        }), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

# ── Main ────────────────────────────────────────────────────────

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    trading_agent = TradingAgent()
    config = Config()
    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=config.FLASK_DEBUG
    )
