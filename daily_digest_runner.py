import argparse
import json
import logging
import os
import threading
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
import pytz
from logging.handlers import RotatingFileHandler
from pathlib import Path
from types import SimpleNamespace

import schedule

from config import Config
from market_calendar import MarketCalendar
from trading_agent import TradingAgent
from intraday_alerts import council_session_bounds
from intraday_paper import IntradayPaperScanner, paper_status
from swing_runner import SwingCampaignMonitor, campaign_status, campaign_has_started, format_campaign_summary
from portfolio_notifications import format_portfolio_snapshot, format_trading_research_message
from trade_simulator import (
    TradeSimulationEngine,
    format_entry_alert_message,
    format_open_capture_message,
    format_period_summary_message,
    format_simulation_summary_message,
)


LOG_DIR = Path("logs")
LOG_FILE = LOG_DIR / "daily_digest.log"


def configure_logging():
    LOG_DIR.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            RotatingFileHandler(
                LOG_FILE,
                maxBytes=1_000_000,
                backupCount=3,
                encoding="utf-8",
            ),
            logging.StreamHandler(),
        ],
    )


def should_run_market_job(job_name: str) -> bool:
    session = MarketCalendar().get_session()
    if session.get("is_trading_day"):
        return True

    logging.getLogger("daily_digest_runner").info(
        "Skipping %s: market is closed on %s (%s via %s)",
        job_name,
        session.get("date", "today"),
        session.get("reason", "no market session"),
        session.get("source", "unknown"),
    )
    return False


def schedule_weekdays(run_time: str, job_func, *args, **kwargs):
    schedule_timezone = os.environ.get('TRADING_SCHEDULE_TIMEZONE')
    for weekday in (
        schedule.every().monday,
        schedule.every().tuesday,
        schedule.every().wednesday,
        schedule.every().thursday,
        schedule.every().friday,
    ):
        job = weekday.at(run_time, schedule_timezone) if schedule_timezone else weekday.at(run_time)
        job.do(job_func, *args, **kwargs)


def send_digest_once() -> bool:
    config = Config()
    logger = logging.getLogger("daily_digest_runner")
    if campaign_has_started(config):
        return send_trading_research_once()

    if not config.TOP_RECOMMENDATIONS_ENABLED:
        logger.warning("Top recommendations digest is disabled")
        return False
    if not should_run_market_job("top recommendations digest"):
        return True

    logger.info(
        "Generating scheduled top recommendations digest [%s]",
        config.TOP_RECOMMENDATIONS_HORIZON,
    )
    agent = TradingAgent()
    result = agent.send_top_recommendations_whatsapp(
        horizon=config.TOP_RECOMMENDATIONS_HORIZON,
        limit=5,
        universe_size=config.TOP_RECOMMENDATIONS_UNIVERSE_SIZE,
    )
    if result.get("delivery", {}).get("skipped"):
        logger.info("Digest completed without a paper trade to report")
        return True
    sent = bool(result.get("delivery", {}).get("sent"))
    symbols = [pick.get("symbol") for pick in result.get("recommendations", [])]
    logger.info("Digest sent=%s symbols=%s", sent, symbols)
    if not sent:
        logger.error("Digest delivery failed: %s", result.get("delivery", {}).get("error"))
    return sent


def send_trading_research_once(dry_run=False):
    """Research, make the funded paper decision, then report the recorded outcome."""
    from data_provider import MarketDataProvider
    from recommendation_engine import TopRecommendationEngine
    from stock_screener import StockScreener
    from trading_strategy import TradingStrategy
    from notifications import NotificationService

    config = Config()
    logger = logging.getLogger('daily_digest_runner')
    if not config.TOP_RECOMMENDATIONS_ENABLED:
        logger.info('General trading research digest is disabled')
        return True
    if not dry_run and not should_run_market_job('general trading research'):
        return True
    ledger_path = Path(config.SWING_CAMPAIGN_DB_PATH)
    status = (campaign_status(config=config) if ledger_path.is_file() else
              {'error': 'The active funded paper ledger is missing; no empty replacement was created'})
    from portfolio_actions import enrich_trading_status
    status = enrich_trading_status(status, config=config)
    research, research_error = None, False
    execution = {'research_run_id': None, 'paper_decisions': [],
                 'scan_skipped': 'Research unavailable; no new paper decision could be verified'}
    try:
        # This context has market data and the funded paper book, no broker.
        provider = MarketDataProvider()
        size = max(5, min(120, int(config.TOP_RECOMMENDATIONS_UNIVERSE_SIZE)))
        symbols = StockScreener(provider).get_smart_watchlist(size=size)
        held = status.get('positions') or []
        held_symbols = (list(held) if isinstance(held, dict) else
                        [row['symbol'] for row in held if isinstance(row, dict) and row.get('symbol')])
        symbols = list(dict.fromkeys(held_symbols + list(symbols or [])))[:120]
        engine = TopRecommendationEngine(TradingStrategy(provider))
        research = engine.get_top_recommendations(
            symbols=symbols, horizon=config.TOP_RECOMMENDATIONS_HORIZON,
            limit=5, universe_size=len(symbols),
        )
        research_error = not research.get('candidate_count')
        if not dry_run and research.get('run_id'):
            if not ledger_path.is_file():
                raise ValueError('The active funded paper ledger is missing')
            context = SimpleNamespace(config=config, data_provider=provider,
                                      market_calendar=MarketCalendar(), recommendation_engine=engine)
            monitor = SwingCampaignMonitor(config=config, agent=context)
            context.swing_campaign = monitor.campaign
            execution = monitor.scan(research_run_id=research['run_id'], deliver=False)
            status = execution
        elif dry_run:
            execution = {'research_run_id': research.get('run_id'), 'preview': True,
                         'paper_decisions': [], 'scan_skipped': 'Preview only; paper trading was not run.'}
    except Exception:
        research_error = True
        logger.exception('General trading research unavailable; reporting the data gap')
        if ledger_path.is_file():
            status = campaign_status(config=config)
    status = enrich_trading_status(status, config=config)
    if dry_run:
        body = format_trading_research_message(status, research=research,
                                              research_error=research_error,
                                              as_of=datetime.now(timezone.utc), execution=execution)
        print(body)
        return True
    from paper_updates import queue_research, queue_health, deliver_pending_updates
    if not research_error and research and execution.get('research_run_id') == research.get('run_id'):
        queued = queue_research(research, {**execution, **status}, config=config)
    else:
        queued = queue_health('Current stock research is unavailable. The research worker will retry; '
                              'no new paper purchase is claimed.', config=config)
    if not queued.get('queued') and queued.get('status') in {'DELIVERED', 'SUPPRESSED'}:
        return True
    if not queued.get('queued') and not queued.get('status'):
        logger.error('General trading update was not queued: %s', queued.get('reason'))
        return False
    outcomes = deliver_pending_updates(config=config, notifications=NotificationService(), limit=1)
    sent = any(row['status'] == 'DELIVERED' for row in outcomes)
    logger.info('General trading research queued=%s sent=%s research_unavailable=%s',
                queued.get('queued'), sent, research_error)
    return sent


def capture_open_simulation_once() -> bool:
    config = Config()
    logger = logging.getLogger("daily_digest_runner")
    if campaign_has_started(config):
        return True

    if not config.SIMULATION_ENABLED:
        logger.warning("Recommendation simulation is disabled")
        return False
    if not should_run_market_job("open simulation capture"):
        return True

    simulator = TradeSimulationEngine()
    result = simulator.capture_open_trades(top_n=config.SIMULATION_TOP_N)
    if result.get("error") == "No recommendation run found for today":
        logger.warning("No recommendation run found for today; generating digest before capture")
        if send_digest_once():
            simulator = TradeSimulationEngine()
            result = simulator.capture_open_trades(top_n=config.SIMULATION_TOP_N)

    logger.info(
        "Open simulation captured %s/%s trades",
        result.get("captured", 0),
        result.get("requested", 0),
    )
    if result.get("errors"):
        logger.warning("Open simulation errors: %s", result.get("errors"))

    if config.SIMULATION_OPEN_WHATSAPP_ENABLED and result.get("captured", 0) > 0:
        result = simulator.send_open_capture_whatsapp(result)
        sent = bool(result.get("delivery", {}).get("sent"))
        logger.info("Open simulation WhatsApp sent=%s", sent)
        if not sent:
            logger.error(
                "Open simulation WhatsApp failed: %s",
                result.get("delivery", {}).get("error"),
            )
        return sent

    return result.get("captured", 0) > 0


def monitor_entry_alerts_once(historical: bool = False) -> bool:
    config = Config()
    logger = logging.getLogger("daily_digest_runner")
    if campaign_has_started(config) and not historical:
        # The independent minute worker owns funded campaign alerts.
        return True

    council_ok = monitor_council_alerts_once() if not historical else True

    if not config.SIMULATION_ENABLED or not config.ENTRY_ALERTS_ENABLED:
        logger.info("Entry-alert monitor is disabled")
        return council_ok
    if not should_run_market_job("intraday entry-alert monitor"):
        return council_ok

    simulator = TradeSimulationEngine()
    window = simulator.entry_alert_window_status()
    if not historical and not window.get("is_open"):
        logger.info("Entry-alert monitor idle: %s", window.get("reason"))
        return council_ok

    result = simulator.capture_entry_alerts(
        top_n=config.SIMULATION_TOP_N,
        max_alerts=config.ENTRY_ALERT_MAX_ALERTS_PER_SCAN,
        historical=historical,
    )
    if result.get("error") in {
        "No recommendation run found for today",
        "No current or historical recommendation candidates found",
    }:
        logger.warning("No eligible recommendation candidates found; generating digest before entry scan")
        if send_digest_once():
            simulator = TradeSimulationEngine()
            result = simulator.capture_entry_alerts(
                top_n=config.SIMULATION_TOP_N,
                max_alerts=config.ENTRY_ALERT_MAX_ALERTS_PER_SCAN,
                historical=historical,
            )

    logger.info(
        "Entry-alert scan captured %s/%s alerts; skipped_existing=%s",
        result.get("captured", 0),
        result.get("requested", 0),
        result.get("skipped_existing", []),
    )
    if result.get("errors"):
        logger.warning("Entry-alert scan errors: %s", result.get("errors"))

    if result.get("captured", 0) <= 0:
        logger.info("Dip-entry rejections: %s", [
            {"symbol": row.get("symbol"), "reasons": row.get("fail_reasons", [])}
            for row in result.get("evaluated", []) if not row.get("qualified")
        ])
        return council_ok

    if config.ENTRY_ALERT_WHATSAPP_ENABLED:
        result = simulator.send_entry_alerts_whatsapp(result)
        sent = bool(result.get("delivery", {}).get("sent"))
        logger.info("Entry-alert WhatsApp sent=%s", sent)
        if not sent:
            logger.error(
                "Entry-alert WhatsApp failed: %s",
                result.get("delivery", {}).get("error"),
            )
        return sent and council_ok

    return council_ok


def monitor_council_alerts_once() -> bool:
    if campaign_has_started():
        return True
    if not Config.INTRADAY_COUNCIL_ALERTS_ENABLED:
        return True
    try:
        result = TradingAgent().monitor_intraday_council_alerts()
        return not result.get("errors")
    except Exception:
        logging.getLogger("daily_digest_runner").exception("Intraday council scan failed")
        return False


def run_entry_alert_window() -> bool:
    config = Config()
    logger = logging.getLogger("daily_digest_runner")
    interval_seconds = max(1, int(config.ENTRY_ALERT_SCAN_INTERVAL_MINUTES)) * 60
    end_at = _local_datetime_for_time(config.ENTRY_ALERT_END_TIME)
    if config.INTRADAY_COUNCIL_ALERTS_ENABLED:
        bounds = council_session_bounds(config, MarketCalendar(), datetime.now(pytz.UTC))
        if not bounds:
            logger.info("No trading session for the alert window")
            return True
        end_at = bounds[1].astimezone().replace(tzinfo=None)

    if datetime.now() > end_at:
        logger.info("Alert window already ended at %s", end_at.isoformat())
        return True

    logger.info(
        "Entry-alert window monitor running until %s every %s minutes",
        end_at.isoformat(),
        config.ENTRY_ALERT_SCAN_INTERVAL_MINUTES,
    )
    ok = True
    while datetime.now() <= end_at:
        ok = monitor_entry_alerts_once() and ok
        remaining_seconds = max(0, (end_at - datetime.now()).total_seconds())
        if remaining_seconds <= 0:
            break
        time.sleep(min(interval_seconds, remaining_seconds))
    return ok


def _local_datetime_for_time(value: str) -> datetime:
    parsed_time = datetime.strptime(value, "%H:%M").time()
    return datetime.combine(datetime.now().date(), parsed_time)


def send_eod_summary_once(dry_run: bool = False, label: str = "EOD") -> bool:
    config = Config()
    logger = logging.getLogger("daily_digest_runner")

    if campaign_has_started(config):
        sent = send_campaign_summary_once(dry_run=dry_run, label=label)
        if label.upper() == 'EOD' and config.PERIOD_SUMMARIES_ENABLED:
            calendar = MarketCalendar()
            today = calendar.today_eastern()
            if calendar.is_last_trading_day_of_week(today):
                sent = send_period_summary_once('WEEK', dry_run=dry_run) and sent
            if calendar.is_last_trading_day_of_month(today):
                sent = send_period_summary_once('MONTH', dry_run=dry_run) and sent
        return sent

    if not config.SIMULATION_ENABLED:
        logger.warning("Recommendation simulation is disabled")
        return False
    if not dry_run and not should_run_market_job(f"{label} simulation summary"):
        return True

    simulator = TradeSimulationEngine()
    if dry_run:
        summary = simulator.build_eod_summary(
            backfill_missing=config.SIMULATION_BACKFILL_ON_SUMMARY and label.upper() == "EOD",
            top_n=config.SIMULATION_TOP_N,
        )
        print(format_simulation_summary_message(summary, label=label))
        return summary.get("trade_count", 0) > 0

    summary = simulator.send_eod_summary_whatsapp(label=label)
    backfill = summary.get("backfill") or {}
    if backfill:
        logger.info(
            "%s simulation backfill captured %s/%s trades",
            label,
            backfill.get("captured", 0),
            backfill.get("requested", 0),
        )
        if backfill.get("errors"):
            logger.warning("%s simulation backfill errors: %s", label, backfill.get("errors"))
    sent = bool(summary.get("delivery", {}).get("sent"))
    logger.info(
        "%s simulation summary sent=%s trades=%s total_pnl=%.2f",
        label,
        sent,
        summary.get("trade_count", 0),
        summary.get("total_pnl", 0),
    )
    if not sent:
        logger.error(
            "%s simulation delivery failed: %s",
            label,
            summary.get("delivery", {}).get("error"),
        )
    period_ok = True
    if label.upper() == "EOD" and config.PERIOD_SUMMARIES_ENABLED:
        calendar = MarketCalendar()
        today = calendar.today_eastern()
        periods = []
        if calendar.is_last_trading_day_of_week(today):
            periods.append("WEEK")
        if calendar.is_last_trading_day_of_month(today):
            periods.append("MONTH")
        for period in periods:
            period_ok = send_period_summary_once(period) and period_ok
    return sent and period_ok


def send_period_summary_once(period: str, dry_run: bool = False) -> bool:
    config = Config()
    logger = logging.getLogger("daily_digest_runner")
    if campaign_has_started(config):
        return send_campaign_summary_once(dry_run=dry_run, label=period.upper() + ' SNAPSHOT (since inception)')
    if not config.SIMULATION_ENABLED or not config.PERIOD_SUMMARIES_ENABLED:
        logger.info("Period summaries are disabled")
        return True

    simulator = TradeSimulationEngine()
    if dry_run:
        summary = simulator.build_period_summary(period)
        print(format_period_summary_message(summary))
        return True

    summary = simulator.send_period_summary_whatsapp(period)
    sent = bool(summary.get("delivery", {}).get("sent"))
    logger.info(
        "%s simulation summary sent=%s trades=%s total_pnl=%.2f",
        period.upper(),
        sent,
        summary.get("trade_count", 0),
        summary.get("total_pnl", 0),
    )
    if not sent:
        logger.error(
            "%s simulation summary delivery failed: %s",
            period.upper(),
            summary.get("delivery", {}).get("error"),
        )
    return sent


def build_portfolio_summary_message(label='EOD'):
    """Read both ledgers without marking prices, trading, or collecting income."""
    from dividend_portfolio import DividendPortfolio

    config = Config()
    now = datetime.now(timezone.utc)
    trading = campaign_status(config=config, now=now)
    from portfolio_actions import enrich_trading_status, enrich_dividend_status
    trading = enrich_trading_status(trading, config=config, now=now)
    dividend, dividend_error = None, False
    if getattr(config, 'DIVIDEND_PORTFOLIO_ENABLED', False):
        try:
            path = Path(config.DIVIDEND_PORTFOLIO_DB_PATH)
            if not path.is_file():
                raise FileNotFoundError('Dividend ledger unavailable')
            dividend = enrich_dividend_status(DividendPortfolio(path, config=config).status(now=now),
                                              config=config, now=now)
        except Exception:
            dividend_error = True
            logging.getLogger('daily_digest_runner').exception('Dividend snapshot unavailable; keeping trading summary')
    confirmed = None
    if getattr(config, 'CONFIRMED_HOLDINGS_ENABLED', False):
        from confirmed_holdings import ConfirmedHoldingsMonitor
        confirmed = ConfirmedHoldingsMonitor(config=config).status()
    return format_portfolio_snapshot(trading, dividend_status=dividend, label=label,
                                     as_of=now, dividend_error=dividend_error, confirmed_status=confirmed)


def run_confirmed_holdings_worker(monitor, stop):
    """Watch recorded actual holdings independently of paper fills and research."""
    while not stop.is_set():
        started = time.monotonic()
        try:
            # Delivery runs on a separate thread; a slow gateway cannot hold
            # up the next protective price check.
            monitor.scan(deliver=False)
        except Exception:
            logging.getLogger('daily_digest_runner').exception('Confirmed-holding price watch will retry')
        try:
            from dividend_safety import DividendSafetyStore
            state = monitor.status()
            path = Path(monitor.config.DIVIDEND_PORTFOLIO_DB_PATH)
            if path.is_file():
                safety = DividendSafetyStore(path, config=monitor.config)
                for position in state['positions']:
                    if position['book'] == 'dividend':
                        check = safety.evaluate(position['symbol'])
                        if check['status'] == 'BLOCKED':
                            monitor.queue_critical('dividend', position['symbol'],
                                                   '; '.join(check['reasons'][:2]), str(check.get('review_id')))
            trading_path = Path(monitor.config.SWING_CAMPAIGN_DB_PATH)
            if trading_path.is_file():
                import sqlite3
                from contextlib import closing
                with closing(sqlite3.connect(trading_path, timeout=2)) as conn:
                    for position in state['positions']:
                        if position['book'] != 'trading':
                            continue
                        row = conn.execute('SELECT id,reason,triggered_at FROM campaign_sell_signals '
                                           'WHERE symbol=? ORDER BY id DESC LIMIT 1', (position['symbol'],)).fetchone()
                        if (row and 'declining 50' in row[1].lower()
                                and datetime.fromisoformat(row[2]) >= datetime.fromisoformat(position['entry_at'])):
                            monitor.queue_critical('trading', position['symbol'], row[1], 'verified-trend-exit:'+str(row[0]))
        except Exception:
            logging.getLogger('daily_digest_runner').exception('Confirmed-holding financial/trend review will retry')
        stop.wait(max(1, 60 - (time.monotonic()-started)))


def run_confirmed_delivery_worker(monitor, stop):
    while not stop.is_set():
        try:
            monitor._deliver()
        except Exception:
            logging.getLogger('daily_digest_runner').exception('Confirmed-holding alert delivery will retry')
        stop.wait(10)


def send_campaign_summary_once(dry_run=False, label='EOD'):
    from notifications import NotificationService
    if not dry_run and not should_run_market_job('portfolio summary'):
        return True
    body = build_portfolio_summary_message(label=label)
    if dry_run:
        print(body)
        return True
    return NotificationService().send_openclaw_whatsapp(body)


def run_swing_campaign_worker(monitor, stop):
    interval = max(15, monitor.config.SWING_CAMPAIGN_SCAN_SECONDS)
    while not stop.is_set():
        started = time.monotonic()
        try:
            monitor.scan(refresh_research=True, deliver=False)
        except Exception:
            logging.getLogger('daily_digest_runner').exception('Swing campaign monitor will retry')
        stop.wait(max(1, interval - (time.monotonic() - started)))


def run_swing_momentum_worker(monitor, stop):
    """Sample a bounded watch separately from protective scans and delivery."""
    interval = max(15, int(getattr(monitor.config, 'SWING_MOMENTUM_WATCH_SECONDS', 20)))
    logger = logging.getLogger('daily_digest_runner')
    logger.info('Momentum watch started with a %s-second interval', interval)
    last_status = None
    while not stop.is_set():
        started = time.monotonic()
        try:
            result = monitor.watch_momentum_once()
            state = result.get('status') if isinstance(result, dict) else None
            if state and state != last_status:
                logger.info('Momentum watch status %s', state)
                last_status = state
        except Exception as error:
            logger.warning('Momentum watch will retry (%s)', type(error).__name__)
        stop.wait(max(1, interval - (time.monotonic() - started)))


def run_gap_retest_shadow_worker(monitor, stop):
    """Follow entry and exit setups in an isolated comparison store."""
    from data_provider import MarketDataProvider
    from gap_retest_shadow import GapRetestShadow
    from momentum_watch import focus_symbols

    shadow = None
    calendar = MarketCalendar()
    focused = set(focus_symbols(monitor.config))
    logger = logging.getLogger('daily_digest_runner')
    logger.info('Entry and exit studies started with a 60-second interval')
    verified_day, previous_session = None, None
    while not stop.is_set():
        started = time.monotonic()
        try:
            now = monitor.clock()
            bounds = monitor.momentum_session_bounds(now)
            if bounds and bounds[0] <= now <= bounds[1]+timedelta(minutes=2):
                watch = monitor.momentum_watch_references(now) if now < bounds[1] else {}
                day = now.astimezone(pytz.timezone('America/New_York')).date()
                if watch and verified_day != day:
                    sessions = calendar.exchange_sessions(day-timedelta(days=10), day-timedelta(days=1))
                    previous_session = max((row['date'] for row in sessions if row.get('open') and row.get('close')),
                                           default=None)
                    if previous_session:
                        verified_day = day
                watch = {symbol: watch[symbol] for symbol in sorted(watch, key=lambda symbol: symbol not in focused)
                         if verified_day == day and watch[symbol].get('reference_date') == previous_session}
                if shadow is None:
                    shadow = GapRetestShadow(monitor.config, MarketDataProvider(), clock=monitor.clock)
                result = shadow.scan(watch, *bounds)
                if getattr(monitor.config, 'SWING_MOMENTUM_WATCH_ENABLED', False) and result.get('early_entry_setups'):
                    monitor.record_early_entry_setups(result['early_entry_setups'])
        except Exception as error:
            logger.warning('Entry and exit studies will retry (%s)', type(error).__name__)
        stop.wait(max(1, 60 - (time.monotonic() - started)))


def run_swing_delivery_worker(monitor, stop):
    """Slow message transport must not hold up protective price scans."""
    from paper_updates import deliver_pending_updates
    while not stop.is_set():
        started = time.monotonic()
        try:
            monitor._deliver_pending()
            # Recorded protective/trade signals have priority over research.
            if not monitor.campaign.list_pending_signals():
                deliver_pending_updates(config=monitor.config, notifications=monitor.notifications, limit=1)
        except Exception:
            logging.getLogger('daily_digest_runner').exception('Paper message delivery will retry independently')
        stop.wait(max(1, 15-(time.monotonic()-started)))


def run_paper_research_catchup_worker(config, stop):
    """Persisted once-per-session scheduling survives restarts and missed jobs."""
    from paper_updates import claim_daily_research, finish_daily_research
    while not stop.is_set():
        owner = None
        try:
            if campaign_has_started(config):
                owner = claim_daily_research(config=config)
                if owner:
                    send_trading_research_once()
        except Exception:
            logging.getLogger('daily_digest_runner').exception('Daily paper research catch-up will retry')
        finally:
            if owner:
                finish_daily_research(owner, config=config)
        stop.wait(30)


def run_dividend_portfolio_worker(monitor, stop):
    interval = max(60, monitor.config.DIVIDEND_PORTFOLIO_SCAN_SECONDS)
    previous_health = None
    while not stop.is_set():
        started = time.monotonic()
        try:
            result = monitor.scan()
            if isinstance(result, dict):
                actions = result.get('decision_counts') or {}
                actions = {key: int(value) for key, value in actions.items()
                           if key in {'BUY_RECORDED','SELL_RECORDED','HOLD','WAIT','REJECTED'}
                           and isinstance(value, int) and not isinstance(value, bool) and value >= 0}
                decisions = result.get('paper_decisions') or []
                gates = Counter(str(row.get('gate') or 'unknown') for row in decisions if isinstance(row, dict))
                # Log fixed coverage categories, never raw provider exceptions or keys.
                categories = []
                for error in result.get('scan_errors') or []:
                    text = str(error).lower()
                    if 'calendar' in text or 'session' in text:
                        categories.append('calendar_unavailable')
                    elif 'reference' in text or 'research' in text or 'snapshot' in text:
                        categories.append('reference_unavailable')
                    elif 'quote' in text or 'price' in text or 'minute' in text:
                        categories.append('price_unavailable')
                    elif 'safety' in text or 'coverage' in text or 'review' in text:
                        categories.append('financial_evidence_unavailable')
                    elif 'sqlite' in text or 'database' in text or 'locked' in text:
                        categories.append('ledger_unavailable')
                    else:
                        categories.append('scan_error')
                allowed_gates = {'startup','disabled','scheduled','session','reference','safety','financial_safety',
                                 'event','event_risk','price','quote','cash','allocation','ledger_fill','already_held',
                                 'rotation_only','opportunity_rotation','initial_allocation','proposal_mode','unknown'}
                allowed_gates.update({'holding','automation','existing_request','prior_entry',
                                      'financial_review','verified_event','rate','valuation','coverage',
                                      'payout','ex_date','research','reviewed_ledger_research'})
                safe_gates = Counter()
                for gate, count in gates.items():
                    safe_gates[gate if gate in allowed_gates else 'other_entry_check'] += count
                health = json.dumps({'actions': actions, 'gates': dict(safe_gates),
                                     'error_codes': dict(Counter(categories))}, sort_keys=True)
                if health != previous_health:
                    logger = logging.getLogger('daily_digest_runner')
                    (logger.warning if categories else logger.info)('Dividend monitor health: %s', health)
                    previous_health = health
        except Exception:
            logging.getLogger('daily_digest_runner').exception('Dividend paper monitor will retry')
        stop.wait(max(1, interval - (time.monotonic() - started)))


def event_watch_context(config):
    """Read current funded books and recent ideas without research or trading."""
    from contextlib import closing
    import sqlite3
    from live_dashboard import read_paper_books
    from dividend_portfolio import CANDIDATES
    from momentum_watch import focus_symbols
    books = read_paper_books(config)
    held = {book: [row['symbol'] for row in state['positions']] for book, state in books.items()}
    focused = list(focus_symbols(config)) if getattr(config, 'SWING_MOMENTUM_WATCH_ENABLED', False) else []
    watches = {'trading': focused + list(getattr(config, 'LIVE_DASHBOARD_SYMBOLS', ['NVDA', 'AAPL'])),
               'dividend': list(CANDIDATES)}
    path = Path('trading_data.db')
    if path.is_file():
        try:
            with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=2)) as conn:
                rows = conn.execute('SELECT symbol FROM recommendation_picks ORDER BY id DESC LIMIT 100').fetchall()
                watches['trading'] += [row[0] for row in rows]
        except sqlite3.Error:
            pass
    watches = {book: list(dict.fromkeys(held[book]+symbols))[:40] for book, symbols in watches.items()}
    symbols = list(dict.fromkeys(held['trading']+held['dividend']+focused+watches['dividend']+watches['trading']))[:40]
    return held, watches, symbols


def run_market_event_worker(provider, store, config, stop):
    """Source polling cannot block protective prices or WhatsApp delivery."""
    while not stop.is_set():
        started = time.monotonic()
        try:
            _, _, symbols = event_watch_context(config)
            provider.refresh(symbols, store)
        except Exception as error:
            logging.getLogger('daily_digest_runner').error('Event sources will retry (%s)', type(error).__name__)
        interval = max(30, int(getattr(config, 'MARKET_EVENTS_SCAN_SECONDS', 60)))
        stop.wait(max(1, interval-(time.monotonic()-started)))


def run_market_event_alert_worker(service, config, stop):
    while not stop.is_set():
        try:
            held, watches, _ = event_watch_context(config)
            service.scan(held, watch_symbols=watches, deliver=True)
        except Exception as error:
            logging.getLogger('daily_digest_runner').error('Event alerts will retry (%s)', type(error).__name__)
        stop.wait(15)


def run_live_dashboard_worker(service, stop):
    while not stop.is_set():
        started = time.monotonic()
        interval = max(10, int(getattr(service.config, 'LIVE_DASHBOARD_SCAN_SECONDS', 15)))
        try:
            result = service.collect()
            if not result.get('market', {}).get('is_open'):
                interval = max(60, interval)
        except Exception as error:
            logging.getLogger('daily_digest_runner').error('Live paper valuations will retry (%s)', type(error).__name__)
        stop.wait(max(1, interval-(time.monotonic()-started)))


def run_event_comparison_worker(service, stop):
    while not stop.is_set():
        started = time.monotonic()
        try:
            service.scan()
        except Exception as error:
            logging.getLogger('daily_digest_runner').error('Event comparison will retry (%s)', type(error).__name__)
        stop.wait(max(1, 60-(time.monotonic()-started)))


def run_swing_learning_worker(job, stop):
    interval = max(60, job.config.SWING_LEARNING_SCAN_SECONDS)
    while not stop.is_set():
        started = time.monotonic()
        try:
            result = job.run()
            if result.get('status') not in {'scheduled', 'before_close', 'awaiting_close', 'disabled', 'market_closed'}:
                logging.getLogger('daily_digest_runner').info('Swing learning audit: %s', result)
        except Exception:
            logging.getLogger('daily_digest_runner').exception('Swing learning job will retry independently of message delivery')
        stop.wait(max(1, interval - (time.monotonic() - started)))


def scan_intraday_paper(scanner):
    logger = logging.getLogger("daily_digest_runner")
    try:
        result = scanner.scan()
        if result["status"] == "recorded":
            logger.info("Intraday paper scan %s", result)
        return result
    except (RuntimeError, ValueError, OSError) as exc:
        logger.warning("Intraday paper scan failed: %s", exc)
        return {"status": "error", "error": str(exc)}


def run_intraday_paper_worker(scanner, stop):
    interval = 60 * max(1, scanner.config.INTRADAY_PAPER_SCAN_MINUTES)
    while not stop.is_set():
        started = time.monotonic()
        try:
            scan_intraday_paper(scanner)
        except Exception:
            logging.getLogger("daily_digest_runner").exception("Intraday paper worker will retry")
        stop.wait(max(1, interval - (time.monotonic() - started)))


def _scheduled_legacy_digest_once():
    if campaign_has_started(Config()):
        return True
    return send_digest_once()


def run_daemon():
    config = Config()
    logger = logging.getLogger("daily_digest_runner")
    # The funded worker owns durable daily scheduling, including restart catch-up.
    # Keep the legacy scheduler only until the independent paper campaign starts.
    schedule_weekdays(config.TOP_RECOMMENDATIONS_TIME,
                      _scheduled_legacy_digest_once if config.SWING_CAMPAIGN_ENABLED else send_digest_once)
    if config.INTRADAY_COUNCIL_ALERTS_ENABLED or (config.SIMULATION_ENABLED and config.ENTRY_ALERTS_ENABLED):
        schedule.every(max(1, config.ENTRY_ALERT_SCAN_INTERVAL_MINUTES)).minutes.do(monitor_entry_alerts_once)
    if config.SIMULATION_ENABLED or config.SWING_CAMPAIGN_ENABLED:
        if not config.ENTRY_ALERTS_ENABLED:
            schedule_weekdays(config.SIMULATION_OPEN_TIME, capture_open_simulation_once)
        schedule_weekdays(
            config.SIMULATION_MIDDAY_TIME,
            send_eod_summary_once,
            label="MIDDAY",
        )
        schedule_weekdays(
            config.SIMULATION_EOD_TIME,
            send_eod_summary_once,
            label="EOD",
        )
    logger.info(
        "Daily digest scheduler running at %s on weekdays; market holidays are skipped",
        config.TOP_RECOMMENDATIONS_TIME,
    )
    if config.SIMULATION_ENABLED:
        if config.ENTRY_ALERTS_ENABLED:
            logger.info(
                "Entry-alert monitor scanning every %s minutes after open+%s min until close-%s min; summaries at midday=%s and eod=%s",
                config.ENTRY_ALERT_SCAN_INTERVAL_MINUTES,
                config.ENTRY_ALERT_SKIP_OPEN_MINUTES,
                config.ENTRY_ALERT_SKIP_CLOSE_MINUTES,
                config.SIMULATION_MIDDAY_TIME,
                config.SIMULATION_EOD_TIME,
            )
        else:
            logger.info(
                "Simulation scheduler running at open=%s, midday=%s, and eod=%s on weekdays; market holidays are skipped",
                config.SIMULATION_OPEN_TIME,
                config.SIMULATION_MIDDAY_TIME,
                config.SIMULATION_EOD_TIME,
            )

    stop = threading.Event()
    event_store = None
    if getattr(config, 'MARKET_EVENTS_ENABLED', False):
        from market_events import MarketEventProvider, MarketEventStore
        from event_risk import EventRiskService
        event_store = MarketEventStore(config.MARKET_EVENTS_DB_PATH)
        event_provider = MarketEventProvider(config)
        event_service = EventRiskService(config=config, store=event_store)
        threading.Thread(target=run_market_event_worker, args=(event_provider, event_store, config, stop), daemon=True).start()
        threading.Thread(target=run_market_event_alert_worker, args=(event_service, config, stop), daemon=True).start()
    if getattr(config, 'LIVE_DASHBOARD_ENABLED', False):
        from live_dashboard import LiveDashboardService
        live_service = LiveDashboardService(config=config)
        threading.Thread(target=run_live_dashboard_worker, args=(live_service, stop), daemon=True).start()
    if getattr(config, 'EVENT_EVALUATION_ENABLED', False):
        from event_evaluation import EventComparisonService
        comparison = EventComparisonService(config=config)
        threading.Thread(target=run_event_comparison_worker, args=(comparison, stop), daemon=True).start()
    if getattr(config, 'CONFIRMED_HOLDINGS_ENABLED', False):
        from confirmed_holdings import ConfirmedHoldingsMonitor
        confirmed_monitor = ConfirmedHoldingsMonitor(config=config)
        threading.Thread(target=run_confirmed_holdings_worker, args=(confirmed_monitor, stop), daemon=True).start()
        threading.Thread(target=run_confirmed_delivery_worker, args=(confirmed_monitor, stop), daemon=True).start()
    if config.SWING_CAMPAIGN_ENABLED and getattr(config, 'SWING_LEARNING_ENABLED', True):
        from swing_learning import SwingLearningJob
        learning_job = SwingLearningJob(config=config)
        threading.Thread(target=run_swing_learning_worker, args=(learning_job, stop), daemon=True).start()
    if getattr(config, 'DIVIDEND_PORTFOLIO_ENABLED', False):
        from dividend_runner import DividendPortfolioMonitor
        dividend_monitor = DividendPortfolioMonitor(config=config)
        threading.Thread(target=run_dividend_portfolio_worker, args=(dividend_monitor, stop), daemon=True).start()
    if config.SWING_CAMPAIGN_ENABLED:
        monitor = SwingCampaignMonitor(config=config)
        monitor.momentum_event_store = event_store
        threading.Thread(target=run_swing_campaign_worker, args=(monitor, stop), daemon=True).start()
        threading.Thread(target=run_swing_delivery_worker, args=(monitor, stop), daemon=True).start()
        threading.Thread(target=run_paper_research_catchup_worker, args=(config, stop), daemon=True).start()
        if getattr(config, 'SWING_MOMENTUM_WATCH_ENABLED', False):
            threading.Thread(target=run_swing_momentum_worker, args=(monitor, stop), daemon=True).start()
        if getattr(config, 'GAP_RETEST_SHADOW_ENABLED', False):
            threading.Thread(target=run_gap_retest_shadow_worker, args=(monitor, stop), daemon=True).start()
    if getattr(config, "INTRADAY_PAPER_ENABLED", False):
        scanner = IntradayPaperScanner(config=config)
        threading.Thread(target=run_intraday_paper_worker, args=(scanner, stop), daemon=True).start()
    try:
        while True:
            schedule.run_pending()
            time.sleep(15)
    finally:
        stop.set()


def main():
    parser = argparse.ArgumentParser(description="Run the trading council WhatsApp digest.")
    parser.add_argument(
        "--run-once",
        action="store_true",
        help="Send one digest immediately and exit.",
    )
    parser.add_argument(
        "--capture-open",
        action="store_true",
        help="Capture simulated entries for the latest recommendations and exit.",
    )
    parser.add_argument(
        "--monitor-council-alerts",
        action="store_true",
        help="Scan fresh BUY/SELL council decisions and send relevant changes once.",
    )
    parser.add_argument("--scan-intraday-paper", action="store_true",
                        help="Record one local-only intraday research scan.")
    parser.add_argument("--run-intraday-paper", action="store_true",
                        help="Run only the intraday paper worker.")
    parser.add_argument("--intraday-paper-status", action="store_true",
                        help="Show saved paper signals and current upside movers.")
    parser.add_argument('--swing-campaign-status', action='store_true',
                        help='Show the independent swing paper portfolio without market-data calls.')
    parser.add_argument('--scan-swing-campaign', action='store_true',
                        help='Scan held exits and new paper entries once; --dry-run suppresses delivery.')
    parser.add_argument('--run-swing-campaign', action='store_true',
                        help='Run only the paper portfolio monitor; never connects a broker for execution.')
    parser.add_argument('--dividend-portfolio-status', action='store_true',
                        help='Show the separate dividend paper portfolio without market-data calls.')
    parser.add_argument('--swing-learning-status', action='store_true',
                        help='Inspect learning freshness and audit coverage without sending messages.')
    parser.add_argument('--learn-swing-once', action='store_true',
                        help='Run the independent post-close swing learning job once; never sends messages.')
    parser.add_argument('--scan-dividend-portfolio', action='store_true',
                        help='Run one dividend paper scan; --dry-run suppresses message delivery.')
    parser.add_argument(
        "--monitor-entry-alerts",
        action="store_true",
        help="Scan top recommendations for intraday dip-entry alerts and exit.",
    )
    parser.add_argument(
        "--run-window",
        action="store_true",
        help="Keep scanning entry alerts until ENTRY_ALERT_END_TIME.",
    )
    parser.add_argument(
        "--historical-entry-backfill",
        action="store_true",
        help="Score the full entry window instead of only the latest candle.",
    )
    parser.add_argument(
        "--send-eod-summary",
        action="store_true",
        help="Send the simulated end-of-day P&L WhatsApp summary and exit.",
    )
    parser.add_argument(
        "--send-midday-summary",
        action="store_true",
        help="Send the simulated midday P&L WhatsApp summary and exit.",
    )
    parser.add_argument(
        "--send-weekly-summary",
        action="store_true",
        help="Send the current calendar-week simulated P/L summary and exit.",
    )
    parser.add_argument(
        "--send-monthly-summary",
        action="store_true",
        help="Send the current calendar-month simulated P/L summary and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the end-of-day summary instead of sending WhatsApp.",
    )
    parser.add_argument(
        "--print-open-message",
        action="store_true",
        help="Print the latest open capture message shape and exit.",
    )
    parser.add_argument(
        "--print-entry-alert-message",
        action="store_true",
        help="Print the latest entry-alert message shape and exit.",
    )
    args = parser.parse_args()

    configure_logging()
    if args.swing_learning_status or args.learn_swing_once:
        from swing_learning import SwingLearningJob
        job = SwingLearningJob()
        print(json.dumps(job.run() if args.learn_swing_once else job.health(), indent=2))
        return
    if args.dividend_portfolio_status:
        from dividend_portfolio import DividendPortfolio
        print(json.dumps(DividendPortfolio(Config.DIVIDEND_PORTFOLIO_DB_PATH).status(), indent=2))
        return
    if args.scan_dividend_portfolio:
        from dividend_runner import DividendPortfolioMonitor
        print(json.dumps(DividendPortfolioMonitor().scan(deliver=not args.dry_run), indent=2))
        return
    if args.swing_campaign_status:
        print(json.dumps(campaign_status(), indent=2))
        return
    if args.scan_swing_campaign:
        print(json.dumps(SwingCampaignMonitor().scan(deliver=not args.dry_run), indent=2))
        return
    if args.run_swing_campaign:
        try:
            run_swing_campaign_worker(SwingCampaignMonitor(), threading.Event())
        except KeyboardInterrupt:
            return
        return
    if args.run_intraday_paper:
        try:
            run_intraday_paper_worker(IntradayPaperScanner(), threading.Event())
        except KeyboardInterrupt:
            return
        return
    if args.scan_intraday_paper:
        result = scan_intraday_paper(IntradayPaperScanner())
        print(json.dumps(result, indent=2))
        raise SystemExit(1 if result["status"] == "error" else 0)
    if args.intraday_paper_status:
        print(json.dumps(paper_status(), indent=2))
        return
    if args.run_once:
        raise SystemExit(0 if send_digest_once() else 1)
    if args.print_open_message:
        simulator = TradeSimulationEngine()
        capture = simulator.capture_open_trades(top_n=Config.SIMULATION_TOP_N)
        print(format_open_capture_message(capture))
        raise SystemExit(0 if capture.get("captured", 0) > 0 else 1)
    if args.print_entry_alert_message:
        simulator = TradeSimulationEngine()
        capture = simulator.capture_entry_alerts(
            top_n=Config.SIMULATION_TOP_N,
            historical=args.historical_entry_backfill,
        )
        print(format_entry_alert_message(capture))
        raise SystemExit(0 if capture.get("captured", 0) > 0 else 1)
    if args.capture_open:
        raise SystemExit(0 if capture_open_simulation_once() else 1)
    if args.monitor_council_alerts:
        raise SystemExit(0 if monitor_council_alerts_once() else 1)
    if args.monitor_entry_alerts:
        if args.run_window:
            raise SystemExit(0 if run_entry_alert_window() else 1)
        raise SystemExit(
            0 if monitor_entry_alerts_once(historical=args.historical_entry_backfill) else 1
        )
    if args.send_midday_summary:
        raise SystemExit(0 if send_eod_summary_once(dry_run=args.dry_run, label="MIDDAY") else 1)
    if args.send_weekly_summary:
        raise SystemExit(0 if send_period_summary_once("WEEK", dry_run=args.dry_run) else 1)
    if args.send_monthly_summary:
        raise SystemExit(0 if send_period_summary_once("MONTH", dry_run=args.dry_run) else 1)
    if args.send_eod_summary:
        raise SystemExit(0 if send_eod_summary_once(dry_run=args.dry_run, label="EOD") else 1)
    run_daemon()


if __name__ == "__main__":
    main()
