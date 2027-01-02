import os
import math
from dotenv import load_dotenv

# A portable profile must never discover another installation's .env file.
_explicit_env_file = os.environ.get('TRADING_ENV_FILE')
if _explicit_env_file:
    load_dotenv(dotenv_path=_explicit_env_file)
else:
    load_dotenv()

DEFAULT_RECOMMENDATION_CONFIDENCE_FLOOR = 30.0


def recommendation_confidence_floor(config):
    """Shared research/entry signal-strength floor; not a win probability."""
    raw = getattr(config, 'TOP_RECOMMENDATIONS_MIN_CONFIDENCE',
                  DEFAULT_RECOMMENDATION_CONFIDENCE_FLOOR)
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        raise ValueError('Signal-strength minimum must be a finite number from 0 to 100') from None
    if isinstance(raw, bool) or not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError('Signal-strength minimum must be a finite number from 0 to 100')
    return value


class Config:
    # API Keys (set these in .env file)
    ALPHA_VANTAGE_API_KEY = os.getenv('ALPHA_VANTAGE_API_KEY', '')
    ALPACA_API_KEY = os.getenv('ALPACA_API_KEY', '')
    ALPACA_SECRET_KEY = os.getenv('ALPACA_SECRET_KEY', '')
    ALPACA_BASE_URL = os.getenv('ALPACA_BASE_URL', 'https://paper-api.alpaca.markets')
    ALPACA_DATA_FEED = os.getenv('ALPACA_DATA_FEED', 'iex')
    BROKER_EXECUTION_ENABLED = os.getenv('BROKER_EXECUTION_ENABLED', 'false').lower() == 'true'
    STOOQ_API_KEY = os.getenv('STOOQ_API_KEY', '')
    
    # OpenClaw WhatsApp delivery
    OPENCLAW_ENABLED = os.getenv('OPENCLAW_ENABLED', 'false').lower() == 'true'
    OPENCLAW_CLI = os.getenv('OPENCLAW_CLI', 'openclaw')
    OPENCLAW_CHANNEL = os.getenv('OPENCLAW_CHANNEL', 'whatsapp')
    OPENCLAW_ACCOUNT = os.getenv('OPENCLAW_ACCOUNT', '')
    OPENCLAW_WHATSAPP_TARGET = os.getenv('OPENCLAW_WHATSAPP_TARGET', '')
    # An absent or empty allowlist must never widen WhatsApp delivery.
    _OPENCLAW_ALLOWED_TARGETS_RAW = os.getenv('OPENCLAW_ALLOWED_TARGETS', '')
    OPENCLAW_ALLOWED_TARGETS = [
        target.strip()
        for target in _OPENCLAW_ALLOWED_TARGETS_RAW.split(',')
        if target.strip()
    ]
    OPENCLAW_TIMEOUT_SECONDS = int(os.getenv('OPENCLAW_TIMEOUT_SECONDS', 45))
    OPENCLAW_HANDSHAKE_TIMEOUT_MS = int(os.getenv('OPENCLAW_HANDSHAKE_TIMEOUT_MS', 120000))
    OPENCLAW_SEND_ATTEMPTS = int(os.getenv('OPENCLAW_SEND_ATTEMPTS', 4))
    OPENCLAW_AUTO_RESTART = os.getenv('OPENCLAW_AUTO_RESTART', 'true').lower() == 'true'
    OPENCLAW_RETRY_AMBIGUOUS_SENDS = os.getenv('OPENCLAW_RETRY_AMBIGUOUS_SENDS', 'false').lower() == 'true'
    # Gateway RPC exposes a response timeout; message send otherwise uses 10s.
    OPENCLAW_USE_GATEWAY_RPC = os.getenv('OPENCLAW_USE_GATEWAY_RPC', 'true').lower() == 'true'
    OPENCLAW_RPC_TIMEOUT_MS = int(os.getenv('OPENCLAW_RPC_TIMEOUT_MS', '120000'))

    PAPER_RESEARCH_UPDATES_ENABLED = os.getenv('PAPER_RESEARCH_UPDATES_ENABLED', 'true').lower() == 'true'
    PAPER_RESEARCH_UPDATE_MAX_AGE_MINUTES = int(os.getenv('PAPER_RESEARCH_UPDATE_MAX_AGE_MINUTES', '90'))
    PAPER_RESEARCH_DELIVERY_RETRY_SECONDS = int(os.getenv('PAPER_RESEARCH_DELIVERY_RETRY_SECONDS', '120'))
    PAPER_RESEARCH_CATCHUP_RETRY_SECONDS = int(os.getenv('PAPER_RESEARCH_CATCHUP_RETRY_SECONDS', '300'))

    # Live execution is opt-in. The default flow produces alerts and simulations only.
    AUTO_TRADE_ENABLED = os.getenv('AUTO_TRADE_ENABLED', 'false').lower() == 'true'

    # Automatic paper simulation by default; manual proposal review is optional.
    PAPER_PROPOSALS_ENABLED = os.getenv('PAPER_PROPOSALS_ENABLED', 'false').lower() == 'true'
    PAPER_PROPOSAL_VALID_SECONDS = int(os.getenv('PAPER_PROPOSAL_VALID_SECONDS', '900'))
    PAPER_PROPOSAL_PRICE_BUFFER_PCT = float(os.getenv('PAPER_PROPOSAL_PRICE_BUFFER_PCT', '0.0025'))
    DIVIDEND_SAFETY_REQUIRED = os.getenv('DIVIDEND_SAFETY_REQUIRED', 'true').lower() == 'true'
    DIVIDEND_REQUIRE_VERIFIED_EVENT = os.getenv('DIVIDEND_REQUIRE_VERIFIED_EVENT', 'true').lower() == 'true'
    DIVIDEND_REFERENCE_MAX_AGE_DAYS = int(os.getenv('DIVIDEND_REFERENCE_MAX_AGE_DAYS', '30'))
    DIVIDEND_MIN_COVERAGE = float(os.getenv('DIVIDEND_MIN_COVERAGE', '1.2'))
    DIVIDEND_MAX_CORPORATE_LEVERAGE = float(os.getenv('DIVIDEND_MAX_CORPORATE_LEVERAGE', '4'))
    DIVIDEND_MAX_REIT_LEVERAGE = float(os.getenv('DIVIDEND_MAX_REIT_LEVERAGE', '6'))
    DIVIDEND_MAX_BDC_LEVERAGE = float(os.getenv('DIVIDEND_MAX_BDC_LEVERAGE', '1.25'))
    DIVIDEND_FINANCIAL_MAX_AGE_DAYS = int(os.getenv('DIVIDEND_FINANCIAL_MAX_AGE_DAYS', '180'))
    DIVIDEND_SAFETY_REVIEW_MAX_AGE_DAYS = int(os.getenv('DIVIDEND_SAFETY_REVIEW_MAX_AGE_DAYS', '30'))
    DIVIDEND_COMBINED_REIT_BDC_CAP_PCT = float(os.getenv('DIVIDEND_COMBINED_REIT_BDC_CAP_PCT', '0.40'))
    DIVIDEND_STOP_LOSS_PCT = float(os.getenv('DIVIDEND_STOP_LOSS_PCT', '0.08'))
    DIVIDEND_TRAILING_STOP_PCT = float(os.getenv('DIVIDEND_TRAILING_STOP_PCT', '0.08'))
    DIVIDEND_PORTFOLIO_DRAWDOWN_PCT = float(os.getenv('DIVIDEND_PORTFOLIO_DRAWDOWN_PCT', '0.05'))
    CONFIRMED_HOLDINGS_DB_PATH = os.getenv('CONFIRMED_HOLDINGS_DB_PATH', 'confirmed_holdings.db')
    CONFIRMED_HOLDINGS_ENABLED = os.getenv('CONFIRMED_HOLDINGS_ENABLED', 'false').lower() == 'true'
    CONFIRMED_HOLDINGS_TRAILING_STOP_PCT = float(os.getenv('CONFIRMED_HOLDINGS_TRAILING_STOP_PCT', '0.08'))
    CONFIRMED_HOLDINGS_MAX_DRAWDOWN_PCT = float(os.getenv('CONFIRMED_HOLDINGS_MAX_DRAWDOWN_PCT', '0.05'))
    CONFIRMED_HOLDINGS_WARNING_PCT = float(os.getenv('CONFIRMED_HOLDINGS_WARNING_PCT', '0.03'))

    # Independent, cash-funded swing paper portfolio. Never routes broker orders.
    SWING_CAMPAIGN_ENABLED = os.getenv('SWING_CAMPAIGN_ENABLED', 'true').lower() == 'true'
    SWING_CAMPAIGN_DB_PATH = os.getenv('SWING_CAMPAIGN_DB_PATH', 'swing_campaign.db')
    SWING_CAMPAIGN_START_DATE = os.getenv('SWING_CAMPAIGN_START_DATE', '2026-12-21')
    SWING_CAMPAIGN_CAPITAL = float(os.getenv('SWING_CAMPAIGN_CAPITAL', '25000'))
    SWING_CAMPAIGN_RESERVE_PCT = float(os.getenv('SWING_CAMPAIGN_RESERVE_PCT', '0.20'))
    SWING_CAMPAIGN_MAX_POSITION = float(os.getenv('SWING_CAMPAIGN_MAX_POSITION', '2500'))
    SWING_CAMPAIGN_MAX_POSITIONS = int(os.getenv('SWING_CAMPAIGN_MAX_POSITIONS', '20'))
    SWING_CAMPAIGN_RISK_PER_TRADE_PCT = float(os.getenv('SWING_CAMPAIGN_RISK_PER_TRADE_PCT', '0.0025'))
    SWING_CAMPAIGN_MAX_OPEN_RISK_PCT = float(os.getenv('SWING_CAMPAIGN_MAX_OPEN_RISK_PCT', '0.02'))
    SWING_CAMPAIGN_SECTOR_CAP_PCT = float(os.getenv('SWING_CAMPAIGN_SECTOR_CAP_PCT', '0.25'))
    SWING_CAMPAIGN_MAX_DRAWDOWN_PCT = float(os.getenv('SWING_CAMPAIGN_MAX_DRAWDOWN_PCT', '0.05'))
    SWING_CAMPAIGN_COST_BPS = float(os.getenv('SWING_CAMPAIGN_COST_BPS', '5'))
    SWING_CAMPAIGN_MAX_DATA_AGE_MINUTES = int(os.getenv('SWING_CAMPAIGN_MAX_DATA_AGE_MINUTES', '5'))
    SWING_CAMPAIGN_CANDIDATE_LIMIT = int(os.getenv('SWING_CAMPAIGN_CANDIDATE_LIMIT', '30'))
    SWING_CAMPAIGN_SCAN_SECONDS = int(os.getenv('SWING_CAMPAIGN_SCAN_SECONDS', '60'))
    SWING_CAMPAIGN_RESEARCH_MINUTES = int(os.getenv('SWING_CAMPAIGN_RESEARCH_MINUTES', '60'))
    # Targeted rescoring and an isolated opening-gap comparison.
    SWING_MOMENTUM_WATCH_ENABLED = os.getenv('SWING_MOMENTUM_WATCH_ENABLED', 'true').lower() == 'true'
    SWING_MOMENTUM_WATCH_SECONDS = int(os.getenv('SWING_MOMENTUM_WATCH_SECONDS', '20'))
    SWING_MOMENTUM_WATCH_LIMIT = int(os.getenv('SWING_MOMENTUM_WATCH_LIMIT', '40'))
    SWING_MOMENTUM_RESCORE_LIMIT = int(os.getenv('SWING_MOMENTUM_RESCORE_LIMIT', '2'))
    SWING_MOMENTUM_RESCAN_COOLDOWN_SECONDS = int(os.getenv('SWING_MOMENTUM_RESCAN_COOLDOWN_SECONDS', '120'))
    SWING_MOMENTUM_FOCUS_SYMBOLS = tuple(symbol.strip().upper() for symbol in
                                        os.getenv('SWING_MOMENTUM_FOCUS_SYMBOLS', '').split(',') if symbol.strip())
    SWING_MOMENTUM_PRECURSOR_ENABLED = os.getenv('SWING_MOMENTUM_PRECURSOR_ENABLED', 'true').lower() == 'true'
    GAP_RETEST_SHADOW_ENABLED = os.getenv('GAP_RETEST_SHADOW_ENABLED', 'true').lower() == 'true'
    GAP_RETEST_SHADOW_DB_PATH = os.getenv('GAP_RETEST_SHADOW_DB_PATH', 'gap_retest_shadow.db')
    # Conservative opportunity-rotation heuristics for the paper trial.
    SWING_ROTATION_ENABLED = os.getenv('SWING_ROTATION_ENABLED', 'true').lower() == 'true'
    SWING_ROTATION_MIN_SCORE_GAP = float(os.getenv('SWING_ROTATION_MIN_SCORE_GAP', '10'))
    SWING_ROTATION_MIN_HOLD_SESSIONS = int(os.getenv('SWING_ROTATION_MIN_HOLD_SESSIONS', '3'))
    SWING_ROTATION_COOLDOWN_SESSIONS = int(os.getenv('SWING_ROTATION_COOLDOWN_SESSIONS', '5'))
    SWING_ROTATION_MAX_PER_SESSION = int(os.getenv('SWING_ROTATION_MAX_PER_SESSION', '1'))
    SWING_ROTATION_MAX_RESEARCH_AGE_MINUTES = int(os.getenv('SWING_ROTATION_MAX_RESEARCH_AGE_MINUTES', '60'))
    SWING_ROTATION_MIN_RR_IMPROVEMENT = float(os.getenv('SWING_ROTATION_MIN_RR_IMPROVEMENT', '0.25'))
    SWING_ROTATION_MIN_REWARD_PCT_IMPROVEMENT = float(os.getenv('SWING_ROTATION_MIN_REWARD_PCT_IMPROVEMENT', '0.005'))
    SWING_LEARNING_ENABLED = os.getenv('SWING_LEARNING_ENABLED', 'true').lower() == 'true'
    SWING_LEARNING_SCAN_SECONDS = int(os.getenv('SWING_LEARNING_SCAN_SECONDS', '300'))

    # Dated, official macro observations are context, not an unvalidated strategy switch.
    MACRO_CONTEXT_ENABLED = os.getenv('MACRO_CONTEXT_ENABLED', 'false').lower() == 'true'
    MACRO_CONTEXT_CACHE_SECONDS = int(os.getenv('MACRO_CONTEXT_CACHE_SECONDS', '3600'))
    VIX_CBOE_FALLBACK_ENABLED = os.getenv('VIX_CBOE_FALLBACK_ENABLED', 'true').lower() == 'true'

    # Read-only news/calendar sources; no subscriptions or brokerage orders.
    MARKET_EVENTS_ENABLED = os.getenv('MARKET_EVENTS_ENABLED', 'true').lower() == 'true'
    MARKET_EVENTS_DB_PATH = os.getenv('MARKET_EVENTS_DB_PATH', 'market_events.db')
    MARKET_EVENTS_NEWS_ENABLED = os.getenv('MARKET_EVENTS_NEWS_ENABLED', 'true').lower() == 'true'
    MARKET_EVENTS_IR_ENABLED = os.getenv('MARKET_EVENTS_IR_ENABLED', 'true').lower() == 'true'
    MARKET_EVENTS_SEC_ENABLED = os.getenv('MARKET_EVENTS_SEC_ENABLED', 'false').lower() == 'true'
    MARKET_EVENTS_MACRO_ENABLED = os.getenv('MARKET_EVENTS_MACRO_ENABLED', 'true').lower() == 'true'
    MARKET_EVENTS_EARNINGS_ENABLED = os.getenv('MARKET_EVENTS_EARNINGS_ENABLED', 'true').lower() == 'true'
    MARKET_EVENTS_SCAN_SECONDS = int(os.getenv('MARKET_EVENTS_SCAN_SECONDS', '60'))
    SEC_USER_AGENT = os.getenv('SEC_USER_AGENT', '')
    EVENT_RISK_ENABLED = os.getenv('EVENT_RISK_ENABLED', 'true').lower() == 'true'
    EVENT_RISK_REQUIRE_EARNINGS = os.getenv('EVENT_RISK_REQUIRE_EARNINGS', 'false').lower() == 'true'
    EVENT_RISK_NEWS_MAX_AGE_HOURS = int(os.getenv('EVENT_RISK_NEWS_MAX_AGE_HOURS', '96'))
    EVENT_RISK_NEWS_BLOCK_MINUTES = int(os.getenv('EVENT_RISK_NEWS_BLOCK_MINUTES', '120'))
    EVENT_RISK_MACRO_BEFORE_MINUTES = int(os.getenv('EVENT_RISK_MACRO_BEFORE_MINUTES', '60'))
    EVENT_RISK_MACRO_AFTER_MINUTES = int(os.getenv('EVENT_RISK_MACRO_AFTER_MINUTES', '90'))
    EVENT_RISK_EARNINGS_BEFORE_SESSIONS = int(os.getenv('EVENT_RISK_EARNINGS_BEFORE_SESSIONS', '2'))
    EVENT_RISK_EARNINGS_AFTER_SESSIONS = int(os.getenv('EVENT_RISK_EARNINGS_AFTER_SESSIONS', '1'))
    EVENT_RISK_CALENDAR_MAX_AGE_HOURS = int(os.getenv('EVENT_RISK_CALENDAR_MAX_AGE_HOURS', '72'))
    EVENT_RISK_EVIDENCE_INTERVAL_SECONDS = int(os.getenv('EVENT_RISK_EVIDENCE_INTERVAL_SECONDS', '3600'))
    EVENT_EVALUATION_ENABLED = os.getenv('EVENT_EVALUATION_ENABLED', 'true').lower() == 'true'
    EVENT_EVALUATION_DB_PATH = os.getenv('EVENT_EVALUATION_DB_PATH', 'event_baseline.db')

    LIVE_DASHBOARD_ENABLED = os.getenv('LIVE_DASHBOARD_ENABLED', 'true').lower() == 'true'
    LIVE_DASHBOARD_DB_PATH = os.getenv('LIVE_DASHBOARD_DB_PATH', 'dashboard_live.db')
    LIVE_DASHBOARD_SCAN_SECONDS = int(os.getenv('LIVE_DASHBOARD_SCAN_SECONDS', '15'))
    LIVE_DASHBOARD_SYMBOLS = [symbol.strip().upper() for symbol in
                              os.getenv('LIVE_DASHBOARD_SYMBOLS', 'SPY,QQQ,NVDA,AAPL').split(',') if symbol.strip()]

    # Separate dividend-only paper ledger; enable its worker explicitly after review.
    DIVIDEND_PORTFOLIO_ENABLED = os.getenv('DIVIDEND_PORTFOLIO_ENABLED', 'false').lower() == 'true'
    DIVIDEND_ALLOCATION_PROFILE = os.getenv('DIVIDEND_ALLOCATION_PROFILE', 'stocks').strip().lower()
    DIVIDEND_PORTFOLIO_START_DATE = os.getenv('DIVIDEND_PORTFOLIO_START_DATE', '2026-12-21')
    DIVIDEND_PORTFOLIO_AUTO_ALLOCATE = os.getenv('DIVIDEND_PORTFOLIO_AUTO_ALLOCATE', 'true').lower() == 'true'
    DIVIDEND_PORTFOLIO_SCAN_SECONDS = int(os.getenv('DIVIDEND_PORTFOLIO_SCAN_SECONDS', '300'))
    DIVIDEND_ROTATION_ENABLED = os.getenv('DIVIDEND_ROTATION_ENABLED', 'true').lower() == 'true'
    DIVIDEND_ROTATION_MIN_HOLD_DAYS = int(os.getenv('DIVIDEND_ROTATION_MIN_HOLD_DAYS', '30'))
    DIVIDEND_ROTATION_COOLDOWN_DAYS = int(os.getenv('DIVIDEND_ROTATION_COOLDOWN_DAYS', '30'))
    DIVIDEND_ROTATION_MIN_COVERAGE_IMPROVEMENT = float(os.getenv('DIVIDEND_ROTATION_MIN_COVERAGE_IMPROVEMENT', '0.25'))
    DIVIDEND_ROTATION_MIN_ANNUAL_INCOME_IMPROVEMENT_PCT = float(os.getenv('DIVIDEND_ROTATION_MIN_ANNUAL_INCOME_IMPROVEMENT_PCT', '0.05'))
    DIVIDEND_PORTFOLIO_DB_PATH = os.getenv('DIVIDEND_PORTFOLIO_DB_PATH', 'dividend_paper.db')
    DIVIDEND_PORTFOLIO_CAPITAL = float(os.getenv('DIVIDEND_PORTFOLIO_CAPITAL', '25000'))
    DIVIDEND_PORTFOLIO_GOAL_MONTHLY = float(os.getenv('DIVIDEND_PORTFOLIO_GOAL_MONTHLY', '1000'))

    FOUR_SLEEVE_PAPER_ENABLED = os.getenv('FOUR_SLEEVE_PAPER_ENABLED', 'false').lower() == 'true'
    FOUR_SLEEVE_PAPER_DB_PATH = os.getenv('FOUR_SLEEVE_PAPER_DB_PATH', 'four_sleeve_paper.db')
    FOUR_SLEEVE_PAPER_START_DATE = os.getenv('FOUR_SLEEVE_PAPER_START_DATE', '2027-01-04')

    # Local intraday paper research, independent of broker execution.
    INTRADAY_PAPER_ENABLED = os.getenv('INTRADAY_PAPER_ENABLED', 'true').lower() == 'true'
    INTRADAY_PAPER_SCAN_MINUTES = int(os.getenv('INTRADAY_PAPER_SCAN_MINUTES', '3'))
    INTRADAY_PAPER_UNIVERSE_SIZE = int(os.getenv('INTRADAY_PAPER_UNIVERSE_SIZE', '300'))
    INTRADAY_PAPER_MIN_DOLLAR_VOLUME = float(os.getenv('INTRADAY_PAPER_MIN_DOLLAR_VOLUME', '5000000'))
    INTRADAY_PAPER_CAPITAL = float(os.getenv('INTRADAY_PAPER_CAPITAL', '10000'))
    INTRADAY_PAPER_RISK_PER_TRADE = float(os.getenv('INTRADAY_PAPER_RISK_PER_TRADE', '25'))
    INTRADAY_PAPER_MAX_NOTIONAL = float(os.getenv('INTRADAY_PAPER_MAX_NOTIONAL', '2000'))
    INTRADAY_PAPER_ALERT_DELAY_SECONDS = int(os.getenv('INTRADAY_PAPER_ALERT_DELAY_SECONDS', '30'))
    INTRADAY_PAPER_DATA_FEED = os.getenv('INTRADAY_PAPER_DATA_FEED', '').strip().lower()

    # Scheduled council digest
    TOP_RECOMMENDATIONS_ENABLED = os.getenv('TOP_RECOMMENDATIONS_ENABLED', 'false').lower() == 'true'
    TOP_RECOMMENDATIONS_TIME = os.getenv('TOP_RECOMMENDATIONS_TIME', '06:15')
    TOP_RECOMMENDATIONS_HORIZON = os.getenv('TOP_RECOMMENDATIONS_HORIZON', 'WEEK')
    TOP_RECOMMENDATIONS_UNIVERSE_SIZE = int(os.getenv('TOP_RECOMMENDATIONS_UNIVERSE_SIZE', 100))
    TOP_RECOMMENDATIONS_SMART_UNIVERSE = os.getenv('TOP_RECOMMENDATIONS_SMART_UNIVERSE', 'true').lower() == 'true'
    # One provisional paper-trial floor for council research and funded entries.
    # This deterministic signal strength is not a calibrated probability.
    TOP_RECOMMENDATIONS_MIN_CONFIDENCE = float(os.getenv(
        'TOP_RECOMMENDATIONS_MIN_CONFIDENCE', DEFAULT_RECOMMENDATION_CONFIDENCE_FLOOR))
    TOP_RECOMMENDATIONS_HISTORY_LOOKBACK_DAYS = int(os.getenv('TOP_RECOMMENDATIONS_HISTORY_LOOKBACK_DAYS', 30))
    TOP_RECOMMENDATIONS_HISTORY_MIN_TRADES = int(os.getenv('TOP_RECOMMENDATIONS_HISTORY_MIN_TRADES', 2))
    TOP_RECOMMENDATIONS_MAX_PER_SECTOR = int(os.getenv('TOP_RECOMMENDATIONS_MAX_PER_SECTOR', 2))
    COUNCIL_RAG_ENABLED = os.getenv('COUNCIL_RAG_ENABLED', 'true').lower() == 'true'
    COUNCIL_RAG_LOOKBACK_DAYS = int(os.getenv('COUNCIL_RAG_LOOKBACK_DAYS', 45))
    COUNCIL_RAG_MAX_LESSONS = int(os.getenv('COUNCIL_RAG_MAX_LESSONS', 6))
    COUNCIL_RAG_SYMBOL_WEIGHT = float(os.getenv('COUNCIL_RAG_SYMBOL_WEIGHT', 1.0))
    COUNCIL_RAG_SECTOR_WEIGHT = float(os.getenv('COUNCIL_RAG_SECTOR_WEIGHT', 0.45))
    COUNCIL_RAG_MARKET_WEIGHT = float(os.getenv('COUNCIL_RAG_MARKET_WEIGHT', 0.20))
    COUNCIL_RAG_MAX_SCORE_ADJUSTMENT = float(os.getenv('COUNCIL_RAG_MAX_SCORE_ADJUSTMENT', 14.0))
    COUNCIL_RAG_MISSED_MOVER_MIN_CHANGE_PCT = float(os.getenv('COUNCIL_RAG_MISSED_MOVER_MIN_CHANGE_PCT', 3.0))
    COUNCIL_RAG_MISSED_MOVER_WEIGHT = float(os.getenv('COUNCIL_RAG_MISSED_MOVER_WEIGHT', 0.60))
    HELD_MOMENTUM_ALERT_LIMIT = int(os.getenv('HELD_MOMENTUM_ALERT_LIMIT', 3))
    INTRADAY_BREAKOUT_ALERT_LIMIT = int(os.getenv('INTRADAY_BREAKOUT_ALERT_LIMIT', 5))
    INTRADAY_BREAKOUT_MIN_CHANGE_PCT = float(os.getenv('INTRADAY_BREAKOUT_MIN_CHANGE_PCT', 2.0))
    INTRADAY_BREAKOUT_MIN_VOLUME_RATIO = float(os.getenv('INTRADAY_BREAKOUT_MIN_VOLUME_RATIO', 1.1))

    # Simulated entry alerts / end-of-day P&L summary
    SIMULATION_ENABLED = os.getenv('SIMULATION_ENABLED', 'true').lower() == 'true'
    SIMULATION_TOP_N = int(os.getenv('SIMULATION_TOP_N', 5))
    SIMULATION_NOTIONAL_PER_PICK = float(os.getenv('SIMULATION_NOTIONAL_PER_PICK', 1000))
    SIMULATION_OPEN_TIME = os.getenv('SIMULATION_OPEN_TIME', '06:35')
    SIMULATION_MIDDAY_TIME = os.getenv('SIMULATION_MIDDAY_TIME', '09:00')
    SIMULATION_EOD_TIME = os.getenv('SIMULATION_EOD_TIME', '13:10')
    SIMULATION_OPEN_WHATSAPP_ENABLED = os.getenv('SIMULATION_OPEN_WHATSAPP_ENABLED', 'true').lower() == 'true'
    SIMULATION_BACKFILL_ON_SUMMARY = os.getenv('SIMULATION_BACKFILL_ON_SUMMARY', 'true').lower() == 'true'

    # Intraday dip-entry alerts. Times are scheduler-local; market filters use Eastern market hours.
    ENTRY_ALERTS_ENABLED = os.getenv('ENTRY_ALERTS_ENABLED', 'true').lower() == 'true'
    ENTRY_ALERT_START_TIME = os.getenv('ENTRY_ALERT_START_TIME', '07:00')
    ENTRY_ALERT_END_TIME = os.getenv('ENTRY_ALERT_END_TIME', '12:30')
    ENTRY_ALERT_SCAN_INTERVAL_MINUTES = int(os.getenv('ENTRY_ALERT_SCAN_INTERVAL_MINUTES', 10))
    ENTRY_ALERT_SKIP_OPEN_MINUTES = int(os.getenv('ENTRY_ALERT_SKIP_OPEN_MINUTES', 30))
    ENTRY_ALERT_SKIP_CLOSE_MINUTES = int(os.getenv('ENTRY_ALERT_SKIP_CLOSE_MINUTES', 45))
    ENTRY_ALERT_MIN_DIP_PCT = float(os.getenv('ENTRY_ALERT_MIN_DIP_PCT', 1.00))
    ENTRY_ALERT_MIN_BOUNCE_PCT = float(os.getenv('ENTRY_ALERT_MIN_BOUNCE_PCT', 0.15))
    ENTRY_ALERT_MAX_CHASE_PCT = float(os.getenv('ENTRY_ALERT_MAX_CHASE_PCT', 0.50))
    ENTRY_ALERT_STOP_BUFFER_PCT = float(os.getenv('ENTRY_ALERT_STOP_BUFFER_PCT', 0.35))
    ENTRY_ALERT_MIN_RISK_REWARD = float(os.getenv('ENTRY_ALERT_MIN_RISK_REWARD', 2.00))
    ENTRY_ALERT_MIN_TARGET_UPSIDE_PCT = float(os.getenv('ENTRY_ALERT_MIN_TARGET_UPSIDE_PCT', 1.0))
    ENTRY_ALERT_MAX_ALERTS_PER_SCAN = int(os.getenv('ENTRY_ALERT_MAX_ALERTS_PER_SCAN', 2))
    # Keep prior council picks eligible for dip alerts, and also consider
    # actionable candidates that ranked below the published top-N list.
    ENTRY_ALERT_RECOMMENDATION_LOOKBACK_DAYS = int(os.getenv('ENTRY_ALERT_RECOMMENDATION_LOOKBACK_DAYS', 90))
    ENTRY_ALERT_INCLUDE_OVERFLOW_CANDIDATES = os.getenv('ENTRY_ALERT_INCLUDE_OVERFLOW_CANDIDATES', 'true').lower() == 'true'
    ENTRY_ALERT_OVERFLOW_LIMIT = int(os.getenv('ENTRY_ALERT_OVERFLOW_LIMIT', 20))
    ENTRY_ALERT_WHATSAPP_ENABLED = os.getenv('ENTRY_ALERT_WHATSAPP_ENABLED', 'true').lower() == 'true'
    INTRADAY_COUNCIL_ALERTS_ENABLED = os.getenv('INTRADAY_COUNCIL_ALERTS_ENABLED', 'true').lower() == 'true'
    INTRADAY_COUNCIL_UNIVERSE_SIZE = int(os.getenv('INTRADAY_COUNCIL_UNIVERSE_SIZE', 30))
    INTRADAY_COUNCIL_MIN_CONFIDENCE = float(os.getenv('INTRADAY_COUNCIL_MIN_CONFIDENCE', 60))
    INTRADAY_COUNCIL_MIN_RISK_REWARD = float(os.getenv('INTRADAY_COUNCIL_MIN_RISK_REWARD', 1.5))
    INTRADAY_COUNCIL_MAX_ALERTS = int(os.getenv('INTRADAY_COUNCIL_MAX_ALERTS', 5))
    INTRADAY_COUNCIL_COOLDOWN_MINUTES = int(os.getenv('INTRADAY_COUNCIL_COOLDOWN_MINUTES', 60))
    INTRADAY_COUNCIL_PRICE_CHANGE_PCT = float(os.getenv('INTRADAY_COUNCIL_PRICE_CHANGE_PCT', 2))
    INTRADAY_COUNCIL_MAX_DATA_AGE_MINUTES = int(os.getenv('INTRADAY_COUNCIL_MAX_DATA_AGE_MINUTES', 5))
    INTRADAY_COUNCIL_SKIP_CLOSE_MINUTES = int(os.getenv('INTRADAY_COUNCIL_SKIP_CLOSE_MINUTES', 15))
    PERIOD_SUMMARIES_ENABLED = os.getenv('PERIOD_SUMMARIES_ENABLED', 'true').lower() == 'true'
    PROFIT_TARGET_WEEKLY = float(os.getenv('PROFIT_TARGET_WEEKLY', 500))
    PROFIT_TARGET_MONTHLY = float(os.getenv('PROFIT_TARGET_MONTHLY', 2000))
    
    # Trading Parameters
    MAX_PORTFOLIO_VALUE = float(os.getenv('MAX_PORTFOLIO_VALUE', 10000))
    MAX_POSITION_SIZE = float(os.getenv('MAX_POSITION_SIZE', 5000))
    
    # Risk Management
    MAX_DAILY_LOSS = float(os.getenv('MAX_DAILY_LOSS', 500))
    MAX_POSITIONS = int(os.getenv('MAX_POSITIONS', 5))
    
    # ── Time-Horizon Settings (WEEK = swing, MONTH = position) ────
    # No more DAY horizon — we focus on swing and position trades.
    
    # WEEK (swing trade, held ~3-10 trading days)
    WEEK_STOP_LOSS_PCT = float(os.getenv('WEEK_STOP_LOSS_PCT', 0.04))     # 4%
    WEEK_TAKE_PROFIT_PCT = float(os.getenv('WEEK_TAKE_PROFIT_PCT', 0.08)) # 8%
    WEEK_MIN_CONFIDENCE = float(os.getenv('WEEK_MIN_CONFIDENCE', 60))      # 60%
    WEEK_ATR_SL_MULT = float(os.getenv('WEEK_ATR_SL_MULT', 2.0))          # Stop = 2× ATR
    WEEK_ATR_TP_MULT = float(os.getenv('WEEK_ATR_TP_MULT', 3.0))          # Profit = 3× ATR
    
    # MONTH (position trade, held ~15-45 trading days)
    MONTH_STOP_LOSS_PCT = float(os.getenv('MONTH_STOP_LOSS_PCT', 0.07))   # 7%
    MONTH_TAKE_PROFIT_PCT = float(os.getenv('MONTH_TAKE_PROFIT_PCT', 0.15)) # 15%
    MONTH_MIN_CONFIDENCE = float(os.getenv('MONTH_MIN_CONFIDENCE', 55))    # 55%
    MONTH_ATR_SL_MULT = float(os.getenv('MONTH_ATR_SL_MULT', 3.0))        # Stop = 3× ATR
    MONTH_ATR_TP_MULT = float(os.getenv('MONTH_ATR_TP_MULT', 5.0))        # Profit = 5× ATR
    
    # Legacy aliases (for any old code paths)
    STOP_LOSS_PERCENTAGE = WEEK_STOP_LOSS_PCT
    TAKE_PROFIT_PERCENTAGE = WEEK_TAKE_PROFIT_PCT
    
    # ── Market Regime / VIX Thresholds ────────────────────────────
    VIX_LOW = float(os.getenv('VIX_LOW', 15))       # Low vol → full position sizes
    VIX_MODERATE = float(os.getenv('VIX_MODERATE', 25))  # Moderate → reduce sizes
    VIX_HIGH = float(os.getenv('VIX_HIGH', 35))      # High fear → very selective
    
    # ── Fundamental Filters ───────────────────────────────────────
    MIN_MARKET_CAP = float(os.getenv('MIN_MARKET_CAP', 500e6))   # $500M minimum
    MAX_PE_RATIO = float(os.getenv('MAX_PE_RATIO', 60))          # Avoid extreme P/E
    MIN_PROFIT_MARGIN = float(os.getenv('MIN_PROFIT_MARGIN', 0.0))  # 0% = allow unprofitable growth
    
    # Trading Hours (Eastern Time) — still needed for market-open detection
    MARKET_OPEN = "09:30"
    MARKET_CLOSE = "16:00"
    EXTENDED_HOURS_START = "04:00"
    EXTENDED_HOURS_END = "20:00"
    
    # Data Sources
    USE_YAHOO_FINANCE = True
    USE_ALPHA_VANTAGE = True
    USE_ALPACA_MARKET_DATA = os.getenv('USE_ALPACA_MARKET_DATA', 'true').lower() == 'true'
    MARKET_DATA_PRIMARY = os.getenv('MARKET_DATA_PRIMARY', 'yahoo').lower()
    USE_STOOQ_FALLBACK = os.getenv('USE_STOOQ_FALLBACK', 'true').lower() == 'true'
    YAHOO_COOLDOWN_SECONDS = int(os.getenv('YAHOO_COOLDOWN_SECONDS', 900))
    
    # Strategy Parameters
    RSI_OVERSOLD = 30
    RSI_OVERBOUGHT = 70
    VOLUME_SPIKE_THRESHOLD = 2.0
    
    # Flask Settings
    FLASK_HOST = os.getenv('FLASK_HOST', '0.0.0.0')
    FLASK_PORT = int(os.getenv('FLASK_PORT', 5001))
    FLASK_DEBUG = os.getenv('FLASK_DEBUG', 'true').lower() == 'true'
    
    # ── Helpers ─────────────────────────────────────────────────────
    @classmethod
    def get_horizon_params(cls, horizon: str) -> dict:
        """Return stop-loss %, take-profit %, min confidence, and ATR multipliers."""
        horizon = horizon.upper()
        if horizon == 'MONTH':
            return {
                'stop_loss_pct': cls.MONTH_STOP_LOSS_PCT,
                'take_profit_pct': cls.MONTH_TAKE_PROFIT_PCT,
                'min_confidence': cls.MONTH_MIN_CONFIDENCE,
                'atr_sl_mult': cls.MONTH_ATR_SL_MULT,
                'atr_tp_mult': cls.MONTH_ATR_TP_MULT,
            }
        else:  # WEEK (default)
            return {
                'stop_loss_pct': cls.WEEK_STOP_LOSS_PCT,
                'take_profit_pct': cls.WEEK_TAKE_PROFIT_PCT,
                'min_confidence': cls.WEEK_MIN_CONFIDENCE,
                'atr_sl_mult': cls.WEEK_ATR_SL_MULT,
                'atr_tp_mult': cls.WEEK_ATR_TP_MULT,
            }
