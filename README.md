# 🤖 Day Trading Agent

An equities research and paper trading system with explicit entry, target, stop and sell signals. The swing paper portfolio holds positions overnight until an exit rule triggers.

## Shareable skill

The self-contained **Paper Stock Council** skill packages this application with
an isolated installer, dashboard, scheduler, optional owner-only WhatsApp adapter,
and setup/maintenance instructions. Each recipient starts with their own two
paper portfolios and supplies their own data credentials. Your private runtime
directory is separate from the shareable files.

Build the clean archive with `py -3 scripts/build_shareable_skill.py`. The result
is `dist/paper-stock-council-v1.0.6.zip`, with a SHA-256 checksum beside it.
Share that archive, then follow the included
[setup guide](skills/paper-stock-council/references/setup.md). The recipient can
invoke `$paper-stock-council` in a compatible skill host or use the included
commands directly. Python 3.10 or 3.11 is required for the pinned application
dependencies. Installing the skill does not deploy services or keep a computer
running; unattended use needs the documented process supervision.

The build uses an explicit source allowlist and checksums. It excludes credentials,
pairings, logs, databases, personal configuration, and Git history. The archive
does not transfer market-data entitlements or a model subscription. Dividend
evidence still needs periodic review; this is a paper simulation, with no
brokerage execution.

The black dashboard now shows indicative values for the two funded paper books,
a 15-second quote ticker, and an interactive chart of recorded observations.
The Research Watchlist independently refreshes prices every five seconds with
quote timestamps and feed/freshness labels; scores and targets remain dated
research. Dividend allocations and safety checks appear in one candidate table.
Public/existing-access news and dated event calendars can pause new paper entries
and produce source-linked review alerts. See [news and live dashboard notes](reports/news-and-live-dashboard.md)
for source coverage, unavailable feeds, event rules, and the forward comparison.

## Current buy, hold and sell workflow

The system automatically simulates two separate **$25,000 paper portfolios**:
general stock trading and dividend income. Eligible entries pass current price,
session, cash, position-size and risk checks before the ledger records a simulated
fill. No dashboard approval, WhatsApp reply or broker confirmation is required.
Simulation continues independently of WhatsApp delivery; a missed message does
not prevent a qualifying paper trade or erase its record. No brokerage orders
are placed, and paper gains do not represent profits in a brokerage account.

Regular broad research also queues an owner-only decision update, normally hourly
during the session, including WAIT reasons when no purchase qualifies. A missed
morning job can catch up after a restart. Saved receipts retry independently of
price monitoring; delivery retries never repeat paper trades. Gateway RPC uses
an explicit response timeout and requires a confirmed message ID; an uncertain
acknowledgement remains visible rather than being counted as delivered.

**PAPER BUY RECORDED — HOLD** means the simulation bought shares and now holds
them. **SELL SIGNAL — PAPER EXIT RECORDED** means the simulation recorded an
exit. **SELL REVIEW** identifies a concern without claiming a sale. Trading
positions stay open until a stop, target, trend exit or qualifying opportunity rotation triggers. Dividend paper
holdings receive 8% entry-loss/trailing and 5% book drawdown reviews; these
review alerts do not themselves record exits. Gaps, stale data and notification
delays can exceed these levels. Monitoring uses completed regular-session
minute bars; it does not provide continuous after-hours coverage or a
comprehensive breaking-news service.

When a new eligible pick cannot fit, either paper portfolio can consider an
opportunity rotation. A linked SELL -> BUY receipt identifies the old holding,
replacement, simulated fills and reason. Both discretionary trades are recorded
together or neither is. Trading requires a meaningful current signal and remaining
payoff improvement; dividends require verified income-quality evidence and
appropriate regular-income improvement. Minimum holding periods, cooldowns,
turnover limits, allocation caps and loss pauses limit churn. See the
[rotation rules](skills/paper-stock-council/references/operations.md#opportunity-rotation).
These settings are provisional; a higher score or yield alone does not trigger a sale.

Actual-holding recording and monitoring are disabled by default
(`CONFIRMED_HOLDINGS_ENABLED=false`). The optional legacy actual-holdings
workflow remains separate from the two paper ledgers.

Dividend entries require current sourced coverage, business-specific debt,
valuation and dividend-history reviews, plus verified future ex/pay dates.
Unknown evidence blocks new entries. Policy thresholds are review heuristics,
not guarantees of dividend safety. Two deliberately partial issuer reviews are
included; neither establishes entry eligibility. Financial and valuation coverage
must still be completed before those names can qualify. The combined REIT/BDC
entry cap is 40% of initial capital.

The dashboard and midday/EOD messages explain **WAIT**, **HOLD**, simulated
**BUY/SELL** and **SELL REVIEW** separately. Scan audits retain missing-price,
unmet-trigger and cash/risk rejection reasons. Missing fundamentals and historical
quote dates remain explicit rather than appearing as current verified facts.

See [quality and action upgrade notes](reports/quality-and-actions-upgrade.md).

## Recommendation displays and dividend paper portfolio

The two paper portfolios each have $25,000 of initial capital: **general stock
trading** in `swing_campaign.db` and **dividend income** in `dividend_paper.db`.
General trading does not require a stock to pay dividends. Each WhatsApp alert
names its portfolio. Midday and EOD snapshots show both books with separate
position counts, holdings, cash and equity; a trading count of zero does not
describe dividend holdings. Missing income-ledger data is reported as unavailable.

The daily general-trading decision report runs at `TOP_RECOMMENDATIONS_TIME`
(05:35 Pacific on the deployed host). Published research immediately invokes the
same funded paper-entry checks; BUY is reported only after a recorded simulated
fill. Premarket and failed checks show WAIT with a reason and retry automatically
through the regular-session monitor. No reply or approval is needed. Research
outages and empty candidate lists are reported explicitly. Midday and EOD snapshots run at 09:00
and 13:10 Pacific on exchange trading days. Dividend-specific recommendations
retain their weekly/monthly/event cadence; including holdings in a daily status
message does not generate daily dividend trades. All messages use the same
single-owner WhatsApp guard.

Recommendations, watchlist rows, held swing positions and message previews now
include a fixed **1-10 reward/risk score** beside the raw payoff ratio. The score
is `floor(2 * reward/risk)`, bounded to 1-10: 2R maps to 4/10, 2.5R to 5/10,
and 5R or more to 10/10. Invalid levels show N/A. This measures payoff magnitude,
not trade probability or safety. Trade filters continue to use the raw ratio.

Targets also show a planning window from entry: 3-10 trading sessions for WEEK,
15-45 for MONTH. These are strategy review windows, not calibrated arrival
forecasts. The swing campaign still exits by stop, target or trend failure.

The separate **dividend-stock paper portfolio** starts with another $25,000 in
`dividend_paper.db`. Its $1,000 monthly goal needs a 48% annual cash yield before
tax; the planner treats that as an unfunded goal and shows yield/capital scenarios.
The approved ten-stock allocation assigns **10% ($2,500 including costs)** to
each of O, ADC, MAIN, ARCC, VZ, XOM, DUK, JNJ, PG and KO. Whole-share sizing
leaves residual cash. See the [dividend income plan](reports/dividend-income-plan.md).

`GET /api/dividends` shows the ledger and allocation plan. Source-documented
paper buys/sells can be recorded with `POST /api/dividends/paper-trade`; it takes
`side`, `symbol`, `quantity`, `price`, a timezone-aware `observed_at` and `source`.
Only fresh prices and cash-funded allowed stocks qualify. Record verified USD
declarations at `POST /api/dividends/declarations`, including the actual ex-date
and payment date; `POST /api/dividends/payments/process` posts due eligible paper
cash once. Regular versus supplemental payments, receivables, unclassified cash,
and classified dividend income remain separate. No endpoint places broker orders.

The full digest daemon owns the dividend paper worker when
`DIVIDEND_PORTFOLIO_ENABLED=true`. From the configured start session, automatic
paper allocation uses fresh completed regular-session minute prices after the
first 30 minutes. Missing/stale prices, failed financial reviews or portfolio
limits prevent an entry; later scans can try again when the gates pass. Manual
sales are never automatically bought back. Cash receipts are not automatically
reinvested. No operation routes an order to a broker.

Quiet checks run every five minutes. WhatsApp updates are weekly after 10 a.m.
Eastern on the first trading session of the week, monthly after the final
session closes, and quarterly for a review reminder. Funded paper purchases,
verified payments and verified reference-rate cuts can trigger separate events.
Durable event keys suppress repeats after restarts. Broader corporate news and
payout coverage still require research; this is not a comprehensive live news
feed. The December 20 reference has all ten regular rates and four verified
future payment events. Missing ex-dates remain flagged and never create cash.

`py -3 daily_digest_runner.py --dividend-portfolio-status` reads the ledger.
`--scan-dividend-portfolio --dry-run` runs a paper scan without delivery;
it can change the paper ledger when the worker is enabled and the session qualifies.

## Learning, macro context and delivery boundaries

The digest service runs an independent swing-learning check every five minutes.
After an authoritative session close, it records net closed paper-trade outcomes
from the swing ledger, with stable identities and separate `SWING_*` memory scopes.
It can recover closed outcomes after downtime. Missed-mover observations compare
all eligible same-session published runs and holdings against a limited mover
sample, then verify dated daily closes. They are observations, not assumed trades
or profits. Historical missed movers are not reconstructed from today's prices.
Coverage gaps remain visible. Existing lessons are preserved; retrieval is not
model retraining or evidence of improved returns.

`GET /api/learning` and `--swing-learning-status` read the audit without running
learning or sending messages. `--learn-swing-once` runs the guarded post-close job.
`SWING_LEARNING_ENABLED` controls the independent worker.

VIX data carries its source, observation date and freshness status. Unavailable
or stale observations produce `UNKNOWN`, never an invented normal market. The
legacy sizing factor remains a labeled conservative fallback when data is absent.
`MACRO_CONTEXT_ENABLED=true` enables cached, dated FRED observations for the
effective federal funds rate, 2- and 10-year Treasury yields, CPI and unemployment.
`GET /api/macro` exposes their status. These latest revised observations are
read-only context, lack publication vintages and do not automatically change
strategy weights or the campaign's risk limits.

WhatsApp delivery requires an explicit `OPENCLAW_ALLOWED_TARGETS` containing
exactly the configured E.164 `OPENCLAW_WHATSAPP_TARGET`. Each sender checks that
pin before invoking OpenClaw. API settings and test requests cannot redirect it.
Groups, broadcasts, contact aliases and multiple recipients are blocked. Gateway
configuration also uses one direct-message owner and disables groups. Learning
continues when WhatsApp is disabled or delivery fails.

## Swing paper portfolio

An explicitly requested restart can create new date-suffixed paper ledgers
without replacing the previous ones. `scripts/restart_paper_portfolios.py`
prepares two fresh $25,000 books for the next confirmed exchange session and
returns an activation manifest. Operators must stop workers, preserve backups,
apply its environment settings and restart services. Preparation itself never
activates a portfolio or sends messages. Historical research is retained;
learning-health counts for the new book begin at its new start date.
See the [December 28 restart review](reports/2026-12-28-restart-review.md) for
the data limitations and strategy-validation work identified during the reset.

The independent campaign starts Monday, December 21, 2026 with $25,000. It
preserves historical research in its existing databases and keeps its own
cash, positions and realized/unrealized P/L in
`swing_campaign.db`. The dashboard shows this portfolio separately from legacy
positions and returns. No campaign operation submits a brokerage order.

The initial policy caps each position at $2,500, keeps at least $5,000 cash,
budgets at most $62.50 stop risk per trade and $500 across open positions, and
pauses purchases at 5% drawdown or a $1,250 loss from initial capital. Stops,
targets, and completed-daily trend failure produce persistent SELL events.
There is no EOD or age-based liquidation. See the
[research and operating plan](reports/2027-trading-plan.md) for entry rules,
sources, accounting assumptions, and limitations.

The goal is $100,000 by December 31, 2027: a 300% gain from the starting capital.
This is an aspiration, not a forecast or a reason to relax the 5% loss pause.
The current swing rules remain the baseline. More frequent $10-profit trades
need a separate comparison of all wins, losses and trading costs before they
can justify changing the portfolio's strategy.

```powershell
py -3 daily_digest_runner.py --swing-campaign-status
py -3 daily_digest_runner.py --run-swing-campaign
```

For an existing untouched ledger initialized with the previous January date,
run `py -3 scripts/reschedule_swing_campaign.py --start-date 2026-12-21`
before restarting. This records an explicit date change and refuses any ledger
with trades, signals or changed balances; it cannot reset past results. Match
`SWING_CAMPAIGN_START_DATE=2026-12-21` in any existing environment override.

Restart the existing digest daemon after updating it; it includes a separate
campaign monitoring worker and background hourly candidate research. The
standalone worker above also refreshes research. A one-shot
`--scan-swing-campaign --dry-run` uses available saved research, updates only
the paper ledger and suppresses message delivery. Exact exchange hours and
fresh minute data are required; no scan reconstructs missed historical fills.
WhatsApp signals require the existing OpenClaw connection to be enabled.
From the campaign start, scheduled funded campaign signals and cumulative
portfolio snapshots replace unfunded legacy picks and same-day profit messages.

## 🌟 Features

### Core Trading Capabilities
- **Market Data**: Alpaca-first market data, with optional Yahoo/Stooq fallback configuration
- **Automatic Stock Picking**: Multi-agent council for Top N recommendations
- **Multi-Strategy Analysis**: Momentum, mean reversion, breakout, and volume-based strategies
- **Automatic Risk Management**: Stop-loss and take-profit mechanisms
- **WhatsApp Council**: OpenClaw replies to a ticker with a BUY, SELL, or HOLD council decision, plus scheduled picks, dip-entry alerts, and EOD P/L
- **Portfolio Management**: Position tracking, P&L calculation, and performance metrics

### Web Dashboard
- **Real-time Monitoring**: Live portfolio and position updates
- **Automatic Stock Screening**: Multiple screening criteria (swing, momentum, breakout, high volume)
- **Smart Watchlist**: Auto-generated and periodically updated watchlists
- **Market Analysis**: Interactive stock analysis with technical indicators
- **Risk Metrics**: Portfolio drawdown, win rate, and profit factor tracking
- **Watchlist Management**: Both automatic and manual stock selection
- **Manual Controls**: Start/stop agent, send digests, force liquidation, and configuration

### Risk Controls
- **Position Sizing**: Automatic position sizing based on risk tolerance
- **Stop Loss**: 2% default stop loss on all positions
- **Take Profit**: 5% default take profit target
- **Daily Loss Limit**: Maximum daily loss protection
- **Maximum Positions**: Limit on concurrent open positions

## 🚀 Quick Start

### Prerequisites
- Python 3.10 or 3.11 (the pinned dependency set)
- Internet connection for market data

### Installation

1. **Clone and Navigate**
   ```bash
   cd /path/to/trading-agent
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment**
   ```bash
   cp .env.example .env
   # Edit .env with your own API keys
   ```

4. **Run the Web Dashboard**
   ```bash
   python app.py
   ```

5. **Access Dashboard**
   Open http://localhost:5000 in your browser

### Command Line Usage

Run the trading agent directly:
```bash
python trading_agent.py
```

## 📊 Configuration

### Environment Variables (.env)

```bash
# Optional Alpha Vantage API (supply your own key)
ALPHA_VANTAGE_API_KEY=QLKXLIUQUBNYQEJU

# Optional: Alpaca for live trading (paper trading by default)
ALPACA_API_KEY=your_alpaca_api_key_here
ALPACA_SECRET_KEY=your_alpaca_secret_key_here

# Trading Parameters
MAX_PORTFOLIO_VALUE=10000      # Maximum portfolio value
MAX_POSITION_SIZE=5000         # Maximum per position
AUTO_TRADE_ENABLED=false       # Alerts/manual approval by default
STOP_LOSS_PERCENTAGE=0.02      # 2% stop loss
TAKE_PROFIT_PERCENTAGE=0.05    # 5% take profit
MAX_DAILY_LOSS=500            # Maximum daily loss
MAX_POSITIONS=5               # Maximum concurrent positions

# Optional: OpenClaw WhatsApp delivery
OPENCLAW_ENABLED=false
OPENCLAW_CLI=openclaw
OPENCLAW_CHANNEL=whatsapp
OPENCLAW_ACCOUNT=
OPENCLAW_WHATSAPP_TARGET=+1234567890
OPENCLAW_ALLOWED_TARGETS=+1234567890
OPENCLAW_TIMEOUT_SECONDS=45
OPENCLAW_HANDSHAKE_TIMEOUT_MS=120000
OPENCLAW_SEND_ATTEMPTS=4
OPENCLAW_AUTO_RESTART=true
OPENCLAW_RETRY_AMBIGUOUS_SENDS=false

# Optional scheduled WhatsApp digest
TOP_RECOMMENDATIONS_ENABLED=false
TOP_RECOMMENDATIONS_TIME=05:35
TOP_RECOMMENDATIONS_HORIZON=WEEK
TOP_RECOMMENDATIONS_UNIVERSE_SIZE=100
TOP_RECOMMENDATIONS_SMART_UNIVERSE=true
TOP_RECOMMENDATIONS_MIN_CONFIDENCE=20
TOP_RECOMMENDATIONS_HISTORY_LOOKBACK_DAYS=30
TOP_RECOMMENDATIONS_HISTORY_MIN_TRADES=2
TOP_RECOMMENDATIONS_MAX_PER_SECTOR=2
COUNCIL_RAG_ENABLED=true
COUNCIL_RAG_LOOKBACK_DAYS=45
COUNCIL_RAG_MAX_LESSONS=6
COUNCIL_RAG_SYMBOL_WEIGHT=1.0
COUNCIL_RAG_SECTOR_WEIGHT=0.45
COUNCIL_RAG_MARKET_WEIGHT=0.20
COUNCIL_RAG_MAX_SCORE_ADJUSTMENT=14
COUNCIL_RAG_MISSED_MOVER_MIN_CHANGE_PCT=3
COUNCIL_RAG_MISSED_MOVER_WEIGHT=0.60
HELD_MOMENTUM_ALERT_LIMIT=3
INTRADAY_BREAKOUT_ALERT_LIMIT=5
INTRADAY_BREAKOUT_MIN_CHANGE_PCT=2.0
INTRADAY_BREAKOUT_MIN_VOLUME_RATIO=1.1
SIMULATION_ENABLED=true
SIMULATION_TOP_N=5
SIMULATION_NOTIONAL_PER_PICK=1000
SIMULATION_OPEN_TIME=06:35
SIMULATION_MIDDAY_TIME=09:00
SIMULATION_EOD_TIME=13:10
SIMULATION_OPEN_WHATSAPP_ENABLED=true
SIMULATION_BACKFILL_ON_SUMMARY=true
ENTRY_ALERTS_ENABLED=true
ENTRY_ALERT_START_TIME=07:00
ENTRY_ALERT_END_TIME=12:30
ENTRY_ALERT_SCAN_INTERVAL_MINUTES=10
ENTRY_ALERT_SKIP_OPEN_MINUTES=30
ENTRY_ALERT_SKIP_CLOSE_MINUTES=45
ENTRY_ALERT_MIN_DIP_PCT=1.00
ENTRY_ALERT_MIN_BOUNCE_PCT=0.15
ENTRY_ALERT_MAX_CHASE_PCT=0.50
ENTRY_ALERT_STOP_BUFFER_PCT=0.35
ENTRY_ALERT_MIN_RISK_REWARD=2.00
ENTRY_ALERT_MIN_TARGET_UPSIDE_PCT=1.0
ENTRY_ALERT_MAX_ALERTS_PER_SCAN=2
ENTRY_ALERT_RECOMMENDATION_LOOKBACK_DAYS=90
ENTRY_ALERT_INCLUDE_OVERFLOW_CANDIDATES=true
ENTRY_ALERT_OVERFLOW_LIMIT=20
ENTRY_ALERT_WHATSAPP_ENABLED=true
PERIOD_SUMMARIES_ENABLED=true
PROFIT_TARGET_WEEKLY=500
PROFIT_TARGET_MONTHLY=2000
```

### OpenClaw Trading Council
- `GET /api/recommendations/top5?horizon=WEEK&limit=5` runs the multi-agent council and returns challenged BUY candidates with buy zone, exit target, stop loss, risk/reward, objections, and a WhatsApp-ready digest.
- `GET /api/recommendations/symbol/NVDA?horizon=WEEK` runs the full council for one ticker and returns a WhatsApp-ready BUY, SELL, or HOLD decision. The deployed `stock-council-router` OpenClaw plugin intercepts allowlisted direct WhatsApp ticker requests and calls this endpoint without an LLM; it never places an order. The `stock-council` skill also remains available for explicit skill commands.
- `POST /api/recommendations/top5/send-whatsapp` regenerates the council digest and sends it through OpenClaw WhatsApp when `OPENCLAW_ENABLED=true`.
- OpenClaw sends are restricted to `OPENCLAW_ALLOWED_TARGETS`; contact-list, broadcast, group-ish, multi-recipient, or unapproved targets are blocked before OpenClaw is invoked.
- The council uses momentum, breakout, mean-reversion, volume, fundamentals, relative strength, macro risk, skeptic, and arbiter agents. Picks are saved to `trading_data.db` for audit.
- Scheduled digests use a smart universe by default: current movers, momentum/breakout screens, the smart watchlist, default liquid names, and currently held positions.
- The smart universe now uses an internal broad sector-discovery map plus live movers/screens, so emerging themes such as storage, memory, software, health care, energy, industrials, financials, and consumer names are evaluated without maintaining a user focus list.
- Broad and leveraged ETFs are filtered automatically inside the council, keeping the output focused on individual equities without a user-maintained exclude list.
- Recommendation ranking applies recent simulated entry-alert performance feedback, cooling down repeated simulated losers and modestly rewarding symbols whose recent picks have worked.
- The council has a local SQLite RAG memory: EOD simulation results write daily lessons by symbol, sector, and market; the next recommendation run retrieves those lessons and adjusts scoring before ranking.
- EOD learning also scans automatic market movers and records missed-opportunity lessons for strong positive movers that were not recommended, so the council learns from stocks it failed to surface.
- Top picks are sector-balanced by default with `TOP_RECOMMENDATIONS_MAX_PER_SECTOR=2`, so one crowded theme does not consume every recommendation slot.
- Recommendation payloads save the screened universe and a lightweight candidate snapshot for later missed-pick audits.
- Digests include supplemental "held momentum review" and "intraday breakout watch" sections so strong existing positions or fast movers can surface even when the conservative council does not mark them as fresh top BUY picks.
- Scheduled digest/simulation jobs run on weekdays and also check the Alpaca US equities calendar at runtime, so weekends and market holidays are skipped cleanly.
- Intraday entry alerts scan after the opening volatility window and require at least a 1% discount to the council's original buy zone, a bounce, usable stop distance, and at least 2.00x reward/risk before sending a WhatsApp buy alert. A pullback from the session high is still reported but does not count as the required bargain. The scan includes today's top picks, recommendations from the prior 90 days, and up to 20 actionable BUY candidates that ranked below the displayed top five. Each alert reports whether the stock was previously published within cumulative 30/60/90-day windows, the first pick and lowest earlier price in each window, and the hindsight difference versus today's dip for the configured simulated notional. Each symbol can alert only once per trading day. Alerts are simulated entries only; live orders still require manual approval unless `AUTO_TRADE_ENABLED=true`.
- Simulation summaries include all captured same-day recommendation runs so earlier picks are not hidden. EOD summaries can backfill entry-alert rows when the monitor was missed.
- Recurring council alerts (`INTRADAY_COUNCIL_ALERTS_ENABLED=true`) refresh BUY/SELL decisions every 10 minutes, including after 9 a.m. Pacific, until 15 minutes before the exchange session closes (normally 12:45 p.m. Pacific). They scan held positions, previously alerted stocks, latest picks, manual watchlist, and a refreshed universe of up to 30 stocks; held and previously alerted stocks remain included even if that exceeds the limit. Alerts require council approval, at least 60% confidence, 1.5x reward/risk, and minute bars no older than five minutes. BUY alerts retain the council's eligibility checks; SELL alerts label held exits versus unheld bearish watches. A direction change can alert immediately; a repeat in the same direction requires both a 60-minute cooldown and a 2% price move. Successful deliveries are persisted across restarts, independently of simulated entries. Each scan sends at most five alerts, prioritizing SELLs, and logs rejection reasons. `py -3 daily_digest_runner.py --monitor-council-alerts` runs one scan; existing `--monitor-entry-alerts` jobs also run this scan. Restart an existing daemon to load these changes, or schedule that one-shot command every 10 minutes through the session.
- MIDDAY summaries no longer backfill missing entries, so a 9 a.m. summary cannot consume later live alert opportunities. EOD summaries retain historical backfill. Council alerts never place orders.
- End-of-week and end-of-month simulated P/L summaries are sent after EOD on the final US-equities session of each period, including holiday-shortened weeks/months. Manual endpoints are `GET /api/recommendations/simulation/period/WEEK|MONTH` and `POST /api/recommendations/simulation/period/WEEK|MONTH/send-whatsapp`.
- Backfill or inspect learning with `py -3 scripts\rebuild_council_memory.py` and `py -3 scripts\analyze_recommendation_history.py`.

### Intraday paper research

The digest daemon collects paper scans independently every three minutes by
default. It prepares the session universe before the open when possible. You can
also run only the research worker, record one scan, or inspect recent results.

```powershell
py -3 daily_digest_runner.py --run-intraday-paper
py -3 daily_digest_runner.py --scan-intraday-paper
py -3 daily_digest_runner.py --intraday-paper-status
```

The dashboard's **Intraday Paper Research** card and
`GET /api/research/intraday` show recent paper signals and explain why leaders
were filtered. The worker stores its observations in `intraday_paper.db`. It
uses market-data and calendar reads and records simulated decisions locally.

- The scanner ranks roughly 300 exchange-listed stocks by median prior dollar
  volume. The Nasdaq listing directory flags ETFs, and market and sector ETFs
  are added as benchmarks. The universe is frozen for the session.
- Three independent portfolios compare a relative-volume and relative-strength
  opening-range breakout, a VWAP reclaim after a pullback, and a simple
  opening-range breakout. They share data-quality filters, cash, risk budgets,
  and time limits. The enriched rules use a sector ETF when a stored sector is
  available. Unmapped stocks still receive the market comparison.
- Completed minute bars, bid/ask spread, market and sector strength, ranks, and
  rejection reasons are saved with each scan. The latest scan and the broader
  after-close coverage audit distinguish missed, late, rejected, and
  rank-limited movers. Out-of-universe names use daily close gains. Their
  intraday opportunity timestamps are unknown.
- The paper replay uses the next available minute open after the modeled alert
  delay, with a narrow fill window. It sizes whole shares by cash and risk, limits
  repeat entries, and reports incomplete data separately. Cost floors are 5
  and 10 basis points per side. The model uses the observed half-spread plus
  slippage when that exceeds the floor.

```powershell
py -3 scripts/evaluate_trading_research.py intraday --output reports/intraday_research.json
# Choose the cutoff before reviewing results from the holdout period.
py -3 scripts/evaluate_trading_research.py intraday --holdout-start YYYY-MM-DD --output reports/intraday_research.json
py -3 scripts/evaluate_trading_research.py weekly --output reports/weekly_council_evaluation.json
```

Intraday evaluation replays stored decisions and reports net expectancy,
daily closed-equity drawdown, timing, timely fills, and P/L relative to the
simple breakout. Historical trade caches omit much of the universe and lack
contemporaneous quotes, so the intraday comparison starts with the new scans.
Set `INTRADAY_PAPER_DATA_FEED=sip` if the account has real-time SIP access.
The default inherits the configured feed, usually IEX. IEX spreads and volumes
describe one exchange and can materially change qualification. The feed is
fixed once a session starts.

The weekly evaluator uses the first eligible exchange open after a saved
recommendation and follows the original bracket for five sessions. It compares
RAG-on and RAG-off picks for dates with saved paired rankings. Earlier records
without those rankings are only eligible for the original-council evaluation.
This weekly evaluation and the existing same-day mark summaries answer
different questions.

### Read-only exit replay and RAG comparison

Run `py -3 scripts/run_simulation_replay.py --fetch` to fetch historical Alpaca
minute bars and compare saved entries under hold-to-close, original brackets,
1% stop/2% target, and 2% stop/3% target rules. Later runs omit `--fetch` to use
the cache. Use `--cost-bps 10 --output reports/simulation_replay_10bps.json`
for a higher-cost sensitivity check. Default assumptions are $10,000 cash and
5 basis points per side. The script opens the trading database read-only and
does not send messages, place orders, or update learning memory.

Results include exclusions, per-trade exits, monthly P/L, profit factor and
daily closed-equity drawdown (not intraday drawdown). Recommendations created
after entry, missing bars, ambiguous timestamps and tagged historical backfills
are excluded. Legacy recommendation timestamps are assumed to be Pacific time;
new top-pick runs timestamp the finished analysis and store timezone offsets.
The entry-path diagnostics compare median post-entry upside and downside with
the original target and stop distances by horizon and entry source. They measure
touches through the close before applying capital limits.
Early-close sessions are excluded.
Minute-bar replay assumes standing orders, stop-first treatment when a candle
touches both levels, and conservative target fills. It cannot establish the
performance of human responses to sell alerts. IEX covers only one exchange;
missing-data exclusions and unknown legacy backfill provenance limit conclusions.

The initial May–July 2026 replay retained 117 of 176 entries. At 5 bps per side,
hold-to-close and original brackets both returned $227.95; the original brackets
never triggered. The 1%/2% rule returned -$122.01 and the 2%/3% rule $134.18.
Daily closed-equity drawdown was $272.17, $183.61 and $169.61 respectively.
At 10 bps per side, returns were $110.78, -$239.01 and $17.05. These are
exploratory historical comparisons, not out-of-sample validation or a reason to
change live risk settings. Running the replay writes the detailed JSON report to
`reports/simulation_replay.json`; generated reports are intentionally git-ignored.

Future top-pick payloads include `rag_shadow`: independently ranked RAG-off
candidates from the same analyses, retaining recent-history feedback and sector
limits. This captures an evaluable counterfactual without sending extra picks.
Old snapshots cannot support an exact RAG ablation because eligibility and
unselected candidate outcomes were not fully recorded. No RAG improvement is
claimed from these exit simulations.

Historical dip backfills now select the first qualifying candle after the
recommendation, carry a `historical_backfill:` source, and are excluded from
outcome learning. Open simulations reject recommendations generated after the
entry timestamp. Existing summaries still use marked P/L; the new replay is a
separate analysis and does not rewrite historical results.

### Trading Hours
- **Market Hours**: 9:30 AM - 4:00 PM ET
- **Extended Hours**: 4:00 AM - 8:00 PM ET
- **Swing Campaign Exits**: Stop, target or trend failure; positions remain open at the close

## 🎯 Trading Strategies

### 1. Momentum Strategy
- Moving average crossovers (SMA 20/50)
- MACD bullish/bearish signals
- Price momentum analysis
- Volume confirmation

### 2. Mean Reversion Strategy
- RSI oversold/overbought levels (30/70)
- Bollinger Bands positioning
- Distance from moving averages
- Support/resistance bounces

### 3. Breakout Strategy
- 20-period high/low breakouts
- Volume confirmation required
- Support/resistance level analysis
- Momentum continuation signals

### 4. Volume Analysis
- Volume spike detection (2x average)
- Price-volume relationship
- Institutional activity indicators
- Liquidity assessment

## 📈 Risk Management

### Position Risk Controls
- **Maximum Loss per Trade**: 2% of position value
- **Position Sizing**: Dynamic based on volatility and confidence
- **Correlation Limits**: Avoid overexposure to similar assets
- **Liquidity Requirements**: Minimum volume thresholds

### Portfolio Risk Controls
- **Daily Loss Limit**: Stop trading if daily loss exceeds limit
- **Drawdown Protection**: Reduce position sizes during drawdowns
- **Concentration Limits**: Maximum positions per sector/asset class
- **Market Condition Adaptation**: Adjust strategies based on volatility

## 🖥️ Web Dashboard

### Main Features
- **Agent Status**: Real-time monitoring of agent state
- **Portfolio Summary**: Cash, positions, P&L, and total value
- **Performance Metrics**: Win rate, profit factor, Sharpe ratio
- **Current Positions**: Live position tracking with P&L
- **Watchlist**: Monitor and analyze specific stocks
- **Market Movers**: Top gainers and losers

### API Endpoints
- `GET /api/status` - Agent and market status
- `GET /api/portfolio` - Portfolio summary
- `GET /api/positions` - Current positions
- `GET /api/watchlist` - Watchlist management
- `POST /api/start-agent` - Start trading agent
- `POST /api/stop-agent` - Stop trading agent
- `POST /api/liquidate` - Force liquidation

## 📁 Project Structure

```
trading-agent/
├── app.py                 # Flask web application
├── trading_agent.py       # Main trading agent
├── data_provider.py       # Market data integration
├── trading_strategy.py    # Trading strategies and analysis
├── portfolio_manager.py   # Portfolio and risk management
├── config.py             # Configuration management
├── requirements.txt      # Python dependencies
├── .env                  # Environment variables
├── templates/
│   └── dashboard.html    # Web dashboard template
└── README.md            # This file
```

## 🔧 Customization

### Adding New Strategies
1. Extend `TradingStrategy` class in `trading_strategy.py`
2. Implement strategy logic with entry/exit signals
3. Add to strategy combination in `_combine_signals()`

### Custom Risk Rules
1. Modify `PortfolioManager` class in `portfolio_manager.py`
2. Add new risk checks in `should_liquidate_for_risk()`
3. Implement custom position sizing logic

### Data Sources
1. Add new providers in `MarketDataProvider` class
2. Implement data normalization methods
3. Update configuration for new API keys

## ⚠️ Important Disclaimers

### Risk Warning
- **This is for educational purposes only**
- **Day trading involves significant financial risk**
- **Past performance does not guarantee future results**
- **Only trade with money you can afford to lose**

### Paper Trading Recommended
- Start with paper trading to test strategies
- Validate performance over extended periods
- Understand all risk controls before live trading
- Never trade without proper risk management

### Legal Compliance
- Ensure compliance with local trading regulations
- Understand tax implications of day trading
- Consider professional financial advice
- Review broker terms and conditions

## 📊 Performance Monitoring

### Key Metrics
- **Win Rate**: Percentage of profitable trades
- **Profit Factor**: Ratio of gross profit to gross loss
- **Sharpe Ratio**: Risk-adjusted return measure
- **Maximum Drawdown**: Largest peak-to-trough decline
- **Average Trade Duration**: Typical holding period

### Database Tracking
All trades and portfolio snapshots are stored in SQLite database (`trading_data.db`) for analysis and backtesting.

## 🛠️ Troubleshooting

### Common Issues
1. **API Rate Limits**: Reduce scan frequency or use Alpaca-first data if hitting limits
2. **Market Data Delays**: Alpaca IEX and other free feeds may be delayed or partial
3. **WebSocket Connections**: Restart agent if connection issues
4. **Database Locks**: Ensure only one agent instance running

### Logging
Check `trading_agent.log` for detailed execution logs and error messages.

## 🔄 Updates and Maintenance

### Regular Tasks
- Monitor API key usage and limits
- Review and adjust risk parameters
- Update watchlists based on market conditions
- Backup trading database regularly

### Performance Reviews
- Weekly strategy performance analysis
- Monthly risk parameter optimization
- Quarterly system maintenance and updates

## 📞 Support

For issues or questions:
1. Check the logs for error messages
2. Verify API keys and network connectivity
3. Review configuration parameters
4. Test with paper trading first

---

**Remember**: This system is a tool to assist with trading decisions. Always maintain oversight and never rely solely on automated systems for financial decisions.
