"""Explicit paper approvals with fresh checks; no brokerage dependencies."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
import math

import pandas as pd
import pytz

from config import Config
from dividend_portfolio import DividendPortfolio
from dividend_safety import DividendSafetyStore
from swing_campaign import SwingCampaign
from trade_proposals import PaperProposalStore


EASTERN = pytz.timezone('America/New_York')


def book_path(config, book):
    if book == 'trading':
        return Path(config.SWING_CAMPAIGN_DB_PATH)
    if book == 'dividend':
        return Path(config.DIVIDEND_PORTFOLIO_DB_PATH)
    raise ValueError('Choose the trading or dividend portfolio')


def session_bounds(calendar, now):
    day = now.astimezone(EASTERN).date()
    session = calendar.get_session(day)
    if (not session.get('is_trading_day') or not session.get('open') or not session.get('close')
            or 'fallback' in str(session.get('source', '')).lower()):
        raise ValueError('No confirmed regular exchange session; no paper entry')
    bounds = [EASTERN.localize(datetime.combine(day, pd.Timestamp(str(session[key])).time()))
              .astimezone(timezone.utc) for key in ('open', 'close')]
    if not bounds[0] <= now < bounds[1]:
        raise ValueError('Paper entries are available during the confirmed regular session only')
    return bounds


def fresh_minute_quote(provider, calendar, symbol, now):
    opened, closed = session_bounds(calendar, now)
    frame = provider.get_intraday_data(symbol, period='5d', interval='1m')
    if frame is None or frame.empty:
        raise ValueError('Fresh minute prices are unavailable; no paper entry')
    frame = frame.copy()
    frame.index = pd.to_datetime(frame.index, utc=True)
    frame = frame[~frame.index.duplicated(keep='last')].sort_index()
    completed = frame.index + pd.Timedelta(minutes=1)
    frame = frame.loc[(frame.index >= opened) & (completed <= closed) & (completed <= now)]
    if frame.empty:
        raise ValueError('No completed regular-session minute price')
    observed = (frame.index[-1] + pd.Timedelta(minutes=1)).to_pydatetime()
    price = float(frame.iloc[-1]['Close'])
    if not math.isfinite(price) or price <= 0 or not 0 <= (now-observed).total_seconds() <= 300:
        raise ValueError('Price is invalid, stale or from the future')
    return {'price': price, 'observed_at': observed.isoformat(),
            'source': 'Fresh completed regular-session minute close; explicit paper approval'}


class PaperApprovalService:
    def __init__(self, config=None, provider=None, calendar=None, clock=None):
        self.config = config or Config()
        self.provider, self.calendar = provider, calendar
        self.clock = clock or (lambda: datetime.now(timezone.utc))

    def _context(self):
        if self.provider is None:
            from data_provider import MarketDataProvider
            self.provider = MarketDataProvider()
        if self.calendar is None:
            from market_calendar import MarketCalendar
            self.calendar = MarketCalendar()

    def approve(self, book, proposal_id, acknowledge_proposal=False):
        if acknowledge_proposal is not True:
            raise ValueError('Explicit acknowledgement is required before a paper entry')
        path = book_path(self.config, book)
        if not path.is_file():
            raise ValueError('The active paper ledger is unavailable')
        store = PaperProposalStore(path, config=self.config, clock=self.clock)
        now = self.clock()
        proposal = store.get(proposal_id, book=book, now=now)
        if not proposal:
            raise ValueError('Proposal was not found in this active portfolio')
        ledger = (SwingCampaign(path, config=self.config, clock=self.clock) if book == 'trading'
                  else DividendPortfolio(path, config=self.config, clock=self.clock))
        existing = ledger.proposal_fill(proposal_id)
        if existing:
            store.complete(proposal_id, existing, now=now, book=book)
            return {'paper_only': True, 'proposal': store.get(proposal_id, book=book, now=now),
                    'fill': existing, 'portfolio': ledger.status(now=now), 'already_recorded': True}
        enabled = (self.config.SWING_CAMPAIGN_ENABLED if book == 'trading'
                   else self.config.DIVIDEND_PORTFOLIO_ENABLED)
        if not enabled or not getattr(self.config, 'PAPER_PROPOSALS_ENABLED', False):
            raise ValueError('This portfolio is not accepting paper proposal approvals')
        if proposal['status'] == 'PENDING_DELIVERY' and acknowledge_proposal is True:
            # Explicit dashboard acknowledgement is also delivery to the owner.
            store.mark_delivered(proposal_id, now=now)
            proposal = store.get(proposal_id, book=book, now=now)
        if proposal['status'] != 'OPEN':
            raise ValueError('Proposal is not open: ' + proposal['status'])
        start = (self.config.SWING_CAMPAIGN_START_DATE if book == 'trading'
                 else self.config.DIVIDEND_PORTFOLIO_START_DATE)
        if now.astimezone(EASTERN).date().isoformat() < start:
            raise ValueError('This portfolio has not reached its start date')
        self._context()
        quote = fresh_minute_quote(self.provider, self.calendar, proposal['symbol'], now)
        if quote['price'] > proposal['max_price']:
            raise ValueError('Current price exceeds the proposal maximum; no chasing')
        evidence = proposal.get('evidence') or {}
        candidate = evidence.get('candidate') or {}
        if book == 'dividend':
            safety = DividendSafetyStore(path, config=self.config).evaluate(proposal['symbol'], now=now)
            if not safety['eligible']:
                raise ValueError('Dividend safety review does not pass: ' + '; '.join(safety['reasons'][:2]))
            from dividend_runner import DividendPortfolioMonitor
            monitor = DividendPortfolioMonitor(config=self.config, portfolio=ledger,
                                                provider=self.provider, calendar=self.calendar, clock=self.clock)
            errors = []
            qualified, _, _ = monitor._import_reference(now, errors)
            if proposal['symbol'] not in qualified:
                raise ValueError('Dividend rate or upcoming payment dates no longer qualify')
            state = ledger.status(now=now)
            exposure = DividendSafetyStore(path, config=self.config).allocation_check(
                proposal['symbol'], state['positions'], proposal['quantity']*quote['price']*1.0005,
                ledger.policy['capital'])
            if not exposure['eligible']:
                raise ValueError('; '.join(exposure['reasons']))
        else:
            from swing_scanner import SwingCampaignScanner
            agent = SimpleNamespace(config=self.config, data_provider=self.provider,
                                    market_calendar=self.calendar, swing_campaign=ledger)
            scanner = SwingCampaignScanner(agent, clock=self.clock)
            stamp = pd.Timestamp(now)
            benchmark, daily = scanner._daily('SPY', stamp), scanner._daily(proposal['symbol'], stamp)
            if benchmark.iloc[-1]['Close'] <= benchmark.iloc[-1]['sma200']:
                raise ValueError('Market trend no longer permits a new trading entry')
            observation, previous = scanner._fresh_observation(proposal['symbol'], stamp)
            _, rejection = scanner._entry({**candidate, 'symbol': proposal['symbol']}, daily,
                                          benchmark, observation, previous)
            if rejection:
                raise ValueError('Entry conditions no longer qualify: ' + rejection)
            quote = {**observation, 'source': quote['source']}
            if quote['price'] > proposal['max_price']:
                raise ValueError('Current price exceeds the proposal maximum')
            candidate = {**candidate, 'symbol': proposal['symbol'], 'entry_price': proposal['max_price'],
                         'stop_loss': proposal['stop_loss'], 'target_price': proposal['target_price']}
        committed = self.clock()
        session_bounds(self.calendar, committed)
        observed = datetime.fromisoformat(quote['observed_at'].replace('Z', '+00:00'))
        if not 0 <= (committed-observed).total_seconds() <= 300:
            raise ValueError('Price became stale while checks ran; retry with fresh data')
        if getattr(self.config, 'EVENT_RISK_ENABLED', False):
            from event_risk import EventRiskService
            event_check = EventRiskService(config=self.config).entry_check(proposal['symbol'], book, now=committed)
            if not event_check['eligible']:
                raise ValueError('Paper entry paused for an event: ' + '; '.join(event_check['reasons'][:2]))
            committed = self.clock()
            session_bounds(self.calendar, committed)
            if not 0 <= (committed-observed).total_seconds() <= 300:
                raise ValueError('Price became stale while event checks ran; retry with fresh data')
        claimed = store.claim_for_execution(proposal_id, book=book, now=committed)
        if not claimed:
            raise ValueError('Proposal expired or was already claimed')
        try:
            if book == 'trading':
                fill = ledger.execute_proposed_entry(proposal_id, candidate, quote,
                                                     proposal['quantity'], now=committed)
            else:
                ledger.record_proposal_buy(proposal_id, proposal['symbol'], proposal['quantity'],
                                           quote['price'], quote['observed_at'], quote['source'], now=committed)
                fill = ledger.proposal_fill(proposal_id)
            store.complete(proposal_id, fill, now=committed, book=book)
        except Exception:
            # A committed fill is reconciled on the next request, never repeated.
            if ledger.proposal_fill(proposal_id) is None:
                store.fail(proposal_id, 'Approval could not record a paper fill; review required',
                           now=self.clock(), book=book)
            raise
        return {'paper_only': True, 'proposal': store.get(proposal_id, book=book, now=committed),
                'fill': fill, 'portfolio': ledger.status(now=committed), 'already_recorded': False}


def proposal_expiry(config, now, closed):
    return min(closed, now+timedelta(seconds=max(60, min(3600, config.PAPER_PROPOSAL_VALID_SECONDS))))
