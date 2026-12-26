"""Scheduled paper portfolio monitoring; deliberately has no broker dependency."""

import logging
import math
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pandas as pd
import pytz

from config import Config
from swing_campaign import SwingCampaign
from trade_presentation import trade_presentation


def _sector_key(value):
    value = str(value or 'Unknown').strip().casefold()
    return 'unknown' if value in {'unknown', 'n/a', 'none', 'unmapped', ''} else value


def campaign_has_started(config=None, now=None):
    config = config or Config()
    now = now or datetime.now(timezone.utc)
    day = now.astimezone(pytz.timezone('US/Eastern')).date().isoformat()
    return config.SWING_CAMPAIGN_ENABLED and day >= config.SWING_CAMPAIGN_START_DATE


def campaign_status(config=None, now=None):
    config = config or Config()
    return SwingCampaign(db_path=config.SWING_CAMPAIGN_DB_PATH, config=config).status(now=now)


def format_campaign_summary(status):
    return '\n'.join([
        f"GENERAL TRADING | ${status['initial_capital']:,.2f} PAPER",
        'SWING PAPER PORTFOLIO - ' + str(status['status']).upper(),
        f"Start {status['start_date']} | Initial ${status['initial_capital']:,.2f}",
        f"Equity ${status['equity']:,.2f} | Cash ${status['cash']:,.2f}",
        f"Realized ${status['realized_pnl']:+,.2f} | Open ${status['unrealized_pnl']:+,.2f}",
        f"Total ${status['total_pnl']:+,.2f} ({status['return_pct']:+.2f}%)",
        f"Drawdown {status['drawdown_pct']:.2f}% | Open positions {len(status['positions'])}",
        'Positions remain open until a stop, target or trend-failure exit. No closing-bell sale.',
        'Modeled costs: 5 bps per side by default. Last observed marks may be stale.',
    ])


def format_campaign_signal(signal):
    action = signal['action']
    if action == 'PAUSE':
        return 'GENERAL TRADING | PAPER\nSWING PAPER PORTFOLIO: PAUSE NEW BUYS\n' + str(signal.get('reason', 'Drawdown limit reached'))
    price = signal.get('fill_price', signal.get('entry_price', 0))
    lines = ['GENERAL TRADING | PAPER', f"SWING PAPER {action}: {signal['symbol']}",
             f"{signal['quantity']} shares @ ${price:.2f}",
             str(signal.get('reason') or signal.get('strategy') or '')]
    if action == 'BUY':
        lines.insert(1, 'PAPER BUY RECORDED - HOLD')
        presentation = trade_presentation(signal.get('entry_price'), signal.get('stop_loss'),
                                           signal.get('target_price'), horizon='WEEK')
        lines.append(f"Stop ${signal.get('stop_loss', 0):.2f} | Target ${signal.get('target_price', 0):.2f}")
        lines.append(presentation['risk_reward_label'])
        lines.append('Target window from entry: ' + presentation['target_timeframe']['label'])
        lines.append('This purchase is already recorded in the paper book. Do not buy it again from this receipt.')
    elif action == 'SELL':
        lines.insert(1, 'SELL SIGNAL - PAPER EXIT RECORDED')
        if 'realized_pnl' in signal:
            lines.append(f"Net modeled P/L ${signal['realized_pnl']:+.2f}")
    lines.extend([f"Signal {signal['id']} | {signal['created_at']}", 'Simulated fill; no brokerage order.'])
    return '\n'.join(lines)


class SwingCampaignMonitor:
    """Serialize scans and delivery across a daemon and manual invocations."""

    def __init__(self, config=None, campaign=None, agent=None, notifications=None, clock=None):
        self.config = config or Config()
        self.campaign = campaign or SwingCampaign(self.config.SWING_CAMPAIGN_DB_PATH, config=self.config)
        self.agent = agent
        self.notifications = notifications
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.logger = logging.getLogger(__name__)
        self.research_thread = None
        self.proposal_store = None
        with closing(sqlite3.connect(self.campaign.db_path)) as conn, conn:
            conn.execute('CREATE TABLE IF NOT EXISTS campaign_scan_lock (id INTEGER PRIMARY KEY, owner TEXT, expires_at TEXT)')
            conn.execute('CREATE TABLE IF NOT EXISTS campaign_research_lock (id INTEGER PRIMARY KEY, owner TEXT, expires_at TEXT)')

    def _context(self):
        if self.agent is None:
            from data_provider import MarketDataProvider
            from market_calendar import MarketCalendar
            from recommendation_engine import TopRecommendationEngine
            from trading_strategy import TradingStrategy
            provider = MarketDataProvider()
            self.agent = SimpleNamespace(
                config=self.config, data_provider=provider, market_calendar=MarketCalendar(),
                recommendation_engine=TopRecommendationEngine(TradingStrategy(provider)),
                swing_campaign=self.campaign,
            )
        return self.agent

    def _session_open(self, now):
        eastern = now.astimezone(pytz.timezone('US/Eastern'))
        session = self._context().market_calendar.get_session(eastern.date())
        # Fail closed if the service cannot supply exact hours (early closes matter).
        if not session.get('is_trading_day') or not session.get('open') or not session.get('close'):
            return False
        def bound(key):
            clock_time = pd.Timestamp(str(session[key])).time()
            return pytz.timezone('US/Eastern').localize(datetime.combine(eastern.date(), clock_time))
        return bound('open') <= now < bound('close')

    def _research_due(self, now):
        with closing(sqlite3.connect(self._context().recommendation_engine.db_path)) as conn, conn:
            row = conn.execute('SELECT generated_at FROM recommendation_runs ORDER BY generated_at DESC LIMIT 1').fetchone()
        if not row:
            return True
        stamp = pd.Timestamp(row[0])
        stamp = stamp.tz_localize('UTC') if stamp.tzinfo is None else stamp.tz_convert('UTC')
        age = (now - stamp.to_pydatetime()).total_seconds()
        return age < 0 or stamp.tz_convert('US/Eastern').date() != now.astimezone(pytz.timezone('US/Eastern')).date() or age >= 60 * self.config.SWING_CAMPAIGN_RESEARCH_MINUTES

    def _refresh_research(self):
        from stock_screener import StockScreener
        agent = self._context()
        symbols = StockScreener(agent.data_provider).get_smart_watchlist(size=100)
        agent.recommendation_engine.get_top_recommendations(symbols=symbols, horizon='WEEK', limit=10, universe_size=100)

    def _start_research(self):
        """Research never blocks the next protective scan. Lease spans processes."""
        if self.research_thread and self.research_thread.is_alive():
            return
        owner, now = str(uuid4()), self.clock()
        with closing(sqlite3.connect(self.campaign.db_path)) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            row = conn.execute('SELECT expires_at FROM campaign_research_lock WHERE id=1').fetchone()
            if row and datetime.fromisoformat(row[0]) > now:
                return
            conn.execute('INSERT OR REPLACE INTO campaign_research_lock VALUES (1, ?, ?)',
                         (owner, (now + timedelta(hours=6)).isoformat()))
        def refresh():
            try:
                self._refresh_research()
            except Exception:
                self.logger.exception('Campaign research refresh failed')
            finally:
                with closing(sqlite3.connect(self.campaign.db_path)) as conn, conn:
                    conn.execute('DELETE FROM campaign_research_lock WHERE owner=?', (owner,))
        self.research_thread = threading.Thread(target=refresh, daemon=True)
        self.research_thread.start()

    def _deliver_pending(self):
        if not self.config.OPENCLAW_ENABLED:
            return
        if self.notifications is None:
            from notifications import NotificationService
            self.notifications = NotificationService()
        for signal in self.campaign.list_pending_signals():
            if not self.notifications.send_openclaw_whatsapp(format_campaign_signal(signal)):
                return
            self.campaign.mark_signal_delivered(signal['id'])
        if getattr(self.config, 'PAPER_PROPOSALS_ENABLED', False):
            from trade_proposals import format_buy_proposal
            store = self._proposal_store()
            selected, messages = [], []
            for proposal in store.pending_delivery(book='trading', now=self.clock()):
                body = format_buy_proposal(proposal)
                if messages and sum(map(len, messages)) + len(body) + 2 * len(messages) > 2400:
                    break
                selected.append(proposal)
                messages.append(body)
            if messages and self.notifications.send_openclaw_whatsapp('\n\n'.join(messages)):
                for proposal in selected:
                    store.mark_delivered(proposal['id'], now=self.clock())

    def _proposal_store(self):
        if self.proposal_store is None:
            from trade_proposals import PaperProposalStore
            self.proposal_store = PaperProposalStore(self.campaign.db_path, config=self.config, clock=self.clock)
        return self.proposal_store

    def _proposal_expiry(self, now):
        eastern = now.astimezone(pytz.timezone('US/Eastern'))
        session = self._context().market_calendar.get_session(eastern.date())
        if not session.get('is_trading_day') or not session.get('open') or not session.get('close'):
            raise ValueError('Confirmed exchange hours unavailable for proposal')
        bounds = [pytz.timezone('US/Eastern').localize(datetime.combine(
            eastern.date(), pd.Timestamp(str(session[key])).time())) for key in ('open', 'close')]
        if not bounds[0] <= now < bounds[1]:
            raise ValueError('Proposal cannot be created outside the confirmed exchange session')
        ttl = float(getattr(self.config, 'PAPER_PROPOSAL_VALID_SECONDS', 900))
        if not math.isfinite(ttl) or not 0 < ttl <= 3600:
            raise ValueError('Proposal lifetime must be between 1 and 3600 seconds')
        return min(now + timedelta(seconds=ttl), bounds[1]).astimezone(timezone.utc)

    def _create_entry_proposals(self, scanner, candidates):
        if not candidates:
            return []
        store = self._proposal_store()
        now = self.clock()
        expiry = self._proposal_expiry(now)
        buffer = float(getattr(self.config, 'PAPER_PROPOSAL_PRICE_BUFFER_PCT', .0025))
        if not math.isfinite(buffer) or not 0 <= buffer <= .01:
            raise ValueError('Proposal price buffer must be between zero and 1%')
        active = store.list(book='trading', statuses=['PENDING_DELIVERY', 'OPEN', 'EXECUTING'], now=now)
        # Filled-but-unreconciled claims are already represented by holdings.
        # Read holdings AFTER this check; a concurrent approval can therefore
        # only double-reserve conservatively, never free unspent capacity.
        reserved = [proposal for proposal in active if self.campaign.proposal_fill(proposal['id']) is None]
        state = self.campaign.status(now=now)
        policy, fee = self.campaign.policy, self.campaign.policy['cost_bps'] / 10000
        capital = policy['capital']
        held = state['positions']
        existing_risk = sum(position['stop_risk'] for position in held)
        available = max(0, state['cash'] - capital * policy['reserve_pct'])
        actual_symbols, sector_exposure, unknown_actual = set(), {}, 0
        for position in held:
            sector = _sector_key(position.get('sector'))
            sector_exposure[sector] = sector_exposure.get(sector, 0) + position['market_value']
        actual_path = getattr(self.config, 'CONFIRMED_HOLDINGS_DB_PATH', None)
        if actual_path and Path(actual_path).is_file():
            from confirmed_holdings import ConfirmedHoldingsMonitor
            actual = ConfirmedHoldingsMonitor(config=self.config, clock=lambda: now).status()['books']['trading']
            if actual['cash'] is None or actual.get('cash_reconciliation_required'):
                return self._record_proposal_pause(scanner, 'Confirmed actual cash needs reconciliation; new buy proposals are paused')
            if actual.get('drawdown_pct', 0) >= policy['max_drawdown_pct'] * 100:
                return self._record_proposal_pause(scanner, 'Confirmed actual trading drawdown limit reached; new buy proposals are paused')
            available = min(available, max(0, actual['cash'] - capital * policy['reserve_pct']))
            actual_symbols = {position['symbol'] for position in actual['positions']}
            actual_risk = sum(max(0, position['quantity'] * (position['entry_price'] - position['stop_price']))
                              + max(0, position['cost_basis'] - position['quantity'] * position['entry_price'])
                              + position['quantity'] * position['stop_price'] * fee
                              for position in actual['positions'])
            existing_risk = max(existing_risk, actual_risk)
            proposal_sectors = {}
            for historical in reversed(store.list(book='trading', now=now)):
                proposal_sectors.setdefault(historical['symbol'], _sector_key(
                    (historical.get('evidence') or {}).get('candidate', {}).get('sector')))
            actual_sectors = {}
            for position in actual['positions']:
                sector = proposal_sectors.get(position['symbol'], 'unknown')
                actual_sectors[sector] = actual_sectors.get(sector, 0) + position['market_value']
            unknown_actual = actual_sectors.get('unknown', 0)
            for sector, value in actual_sectors.items():
                sector_exposure[sector] = max(sector_exposure.get(sector, 0), value)
        risk_available = max(0, capital * policy['max_open_risk_pct'] - existing_risk)
        held_symbols = {position['symbol'] for position in held} | actual_symbols
        position_capacity = max(0, policy['max_positions'] - len(held_symbols))
        for proposal in reserved:
            quantity, price, stop = proposal['quantity'], proposal['max_price'], proposal['stop_loss']
            available -= quantity * price * (1 + fee)
            risk_available -= quantity * (price - stop + fee * (price + stop))
            sector = _sector_key((proposal.get('evidence') or {}).get('candidate', {}).get('sector'))
            sector_exposure[sector] = sector_exposure.get(sector, 0) + quantity * price
        position_capacity -= len(reserved)
        active_symbols = {proposal['symbol'] for proposal in active}
        active_count = len(reserved)
        created, rejected = [], []
        for candidate in candidates:
            symbol = candidate['symbol']
            if symbol in actual_symbols:
                rejected.append({'symbol': symbol, 'reason': 'Already recorded as an actual holding; no duplicate buy proposal'})
                continue
            if symbol in active_symbols:
                # Its budget was reserved once above. Deduplication must never
                # consume the same cash/risk capacity again on a later scan.
                continue
            if active_count >= 5 or position_capacity <= 0:
                rejected.append({'symbol': symbol, 'reason': 'Active proposal or position-count limit reached'})
                continue
            observation = scanner.last_observations.get(symbol)
            if not observation:
                rejected.append({'symbol': symbol, 'reason': 'Fresh proposal price unavailable'})
                continue
            reference = float(observation['price'])
            maximum = round(reference * (1 + buffer), 6)
            # These prices are explicitly hypothetical sizing inputs, not marks
            # or fills. The ledger preview cannot change cash or positions.
            sizing_candidate = {**candidate, 'entry_price': maximum}
            sizing_observation = {**observation, 'price': maximum}
            preview = self.campaign.preview_entry(sizing_candidate, sizing_observation, now=now)
            if not isinstance(preview, dict):
                rejected.append({'symbol': symbol, 'reason': str(preview)})
                continue
            sector = _sector_key(preview.get('sector'))
            sector_remaining = max(0, capital * policy['sector_cap_pct'] - sector_exposure.get(sector, 0)
                                   - (unknown_actual if sector != 'unknown' else 0))
            unit_risk = maximum - float(candidate['stop_loss']) + fee * (maximum + float(candidate['stop_loss']))
            quantity = math.floor(min(preview['quantity'], available / (maximum * (1 + fee)),
                                      risk_available / unit_risk, sector_remaining / maximum) + 1e-10)
            if quantity < 1:
                rejected.append({'symbol': symbol, 'reason': 'Outstanding proposals and holdings exhaust cash, sector or stop-risk capacity'})
                continue
            cost = quantity * maximum * (1 + fee)
            proposal = store.create(
                book='trading', symbol=symbol, quantity=quantity, max_price=maximum,
                valid_until=expiry, stop_loss=float(candidate['stop_loss']),
                target_price=float(candidate['target_price']), horizon='WEEK', budget=cost,
                reason=str(candidate.get('reason') or candidate.get('strategy') or 'Entry conditions passed'),
                evidence={'candidate': candidate, 'observation': observation,
                          'original_reference_price': reference,
                          'sizing_basis': 'maximum permitted price; not an observed fill',
                          'initial_capital': self.campaign.policy['capital'],
                          'max_cost_including_modeled_fee': cost}, now=now,
            )
            if proposal['status'] in {'PENDING_DELIVERY', 'OPEN'}:
                created.append(proposal)
                available -= cost
                risk_available -= quantity * unit_risk
                sector_exposure[sector] = sector_exposure.get(sector, 0) + quantity * maximum
                position_capacity -= 1
                active_count += 1
                active_symbols.add(symbol)
            else:
                rejected.append({'symbol': symbol,
                                 'reason': 'Today\'s proposal is already ' + proposal['status'].lower() + '; no duplicate proposal sent'})
        scanner.last_scan['proposal_count'] = len(created)
        scanner.last_scan['proposal_rejections'] = rejected
        scanner.last_scan['proposal_capacity'] = {'remaining_cash_after_reserve': max(0, available),
                                                 'remaining_stop_risk': max(0, risk_available),
                                                 'active_proposal_count': active_count,
                                                 'maximum_active_proposals': 5}
        if rejected and not created:
            scanner.last_scan.update(status='risk_limited', reason='No paper buy proposals; ledger sizing/risk checks rejected candidates')
        try:
            from scan_health import record_scan_health
            record_scan_health(self.campaign.db_path, scanner.last_scan)
        except Exception as error:
            self.logger.warning('Proposal sizing audit unavailable (%s)', type(error).__name__)
        return created

    def _record_proposal_pause(self, scanner, reason):
        scanner.last_scan.update(status='risk_limited', reason=reason, proposal_count=0,
                                 proposal_rejections=[{'symbol': '*', 'reason': reason}])
        try:
            from scan_health import record_scan_health
            record_scan_health(self.campaign.db_path, scanner.last_scan)
        except Exception as error:
            self.logger.warning('Proposal pause audit unavailable (%s)', type(error).__name__)
        return []

    def scan(self, deliver=True, refresh_research=False):
        from swing_scanner import SwingCampaignScanner
        now = self.clock()
        status = self.campaign.status(now=now)
        if not self.config.SWING_CAMPAIGN_ENABLED or status['status'] == 'scheduled':
            return status
        owner = str(uuid4())
        with closing(sqlite3.connect(self.campaign.db_path)) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            row = conn.execute('SELECT expires_at FROM campaign_scan_lock WHERE id=1').fetchone()
            if row and datetime.fromisoformat(row[0]) > now:
                return {**status, 'scan_skipped': 'another monitor is running'}
            conn.execute('INSERT OR REPLACE INTO campaign_scan_lock VALUES (1, ?, ?)',
                         (owner, (now + timedelta(minutes=30)).isoformat()))
        try:
            if not self._session_open(now):
                if deliver:
                    self._deliver_pending()
                return {**status, 'scan_skipped': 'outside confirmed exchange session'}
            scanner = SwingCampaignScanner(self._context(), clock=self.clock)
            # Protective exits run before the slower candidate research.
            status = scanner.scan(allow_entries=False)
            if status['status'] != 'paused':
                try:
                    if refresh_research and self._research_due(self.clock()):
                        self._start_research()
                except Exception as exc:
                    self.logger.warning('Campaign research refresh failed: %s', exc)
                current = self.clock()
                if self._session_open(current):
                    if getattr(self.config, 'PAPER_PROPOSALS_ENABLED', False):
                        status = scanner.scan(proposals_only=True)
                        try:
                            proposals = self._create_entry_proposals(scanner, status.get('entry_proposals') or [])
                            status['buy_proposals'] = proposals
                        except Exception as error:
                            self.logger.exception('Paper proposal preparation failed; protective scans and recorded exits continue')
                            scanner.last_scan.update(status='proposal_unavailable',
                                                     reason='Buy proposals unavailable: ' + type(error).__name__)
                            status['buy_proposals'] = []
                            try:
                                from scan_health import record_scan_health
                                record_scan_health(self.campaign.db_path, scanner.last_scan)
                            except Exception:
                                pass  # An audit failure cannot suppress recorded exit delivery.
                    else:
                        status = scanner.scan()
            if deliver:
                self._deliver_pending()
            return {**status, 'scan_diagnostics': getattr(scanner, 'last_scan', {})}
        finally:
            with closing(sqlite3.connect(self.campaign.db_path)) as conn, conn:
                conn.execute('DELETE FROM campaign_scan_lock WHERE owner=?', (owner,))
