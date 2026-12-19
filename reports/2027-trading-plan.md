# Swing paper portfolio: December 2026 start and 2027 goal

The new campaign starts with **$25,000 on Monday, December 21, 2026** and tracks its own cash, holdings, realized profit, unrealized profit, and sell signals. Picks and dollar targets are determined from fresh data when the campaign is active. That first week includes a 1 p.m. Eastern close on December 24 and a full market holiday on December 25; the monitor requires the exchange's confirmed session hours. [NYSE calendar](https://www.nyse.com/trade/hours-calendars)

The goal is **$100,000 by December 31, 2027**, with no assumed additional deposits. This requires a **$75,000 profit, or a 300% return**. It is an aspiration rather than a forecast: neither the swing rules nor a frequent-trading alternative has evidence here that it can deliver that result. The existing 5% loss and drawdown pause remains in force; the return target does not authorize larger risk limits, leverage or a trade quota.

This implementation is a separate **paper portfolio**. It models decisions and records BUY/SELL signals; it does not place brokerage orders, fund an account, reset actual holdings, or erase the older research history. Existing intraday experiments remain separate from the swing campaign's profits.

## What we learned from published methods

- **Asness/AQR: relative strength and momentum.** Their research documents momentum across many markets and long samples. We adapt the idea by requiring a stock's 63-session return to exceed SPY's. Published factor evidence concerns different portfolios and holding periods; it does not establish that these particular swing rules will make money. [Momentum research](https://www.aqr.com/insights/research/journal-article/fact-fiction-and-momentum-investing)
- **William O'Neil/IBD: plan the exit before the purchase.** IBD's swing guide describes entry plans, typical 5–10% profit objectives, and 2–3% loss cutting. Its longer holding guide describes wider stops and objectives. We borrow the discipline of predefined exits; our volatility-based stops and 2.5R targets are our own testable parameters. [SwingTrader guide](https://get.investors.com/wp-content/uploads/2025/01/How-To-Use-SwingTrader-2025.pdf), [selling guide](https://marketsurge-files.investors.com/2023/12/StockGuide-Q4-2023.pdf)
- **Quality as a research input.** AQR's quality work studies profitability, growth, and financial safety. The existing council already includes fundamentals, which remain part of ranking. The new scanner's mandatory filters are trend, relative strength, liquidity, and risk; it does not claim to replicate AQR's quality factor or require positive earnings for every candidate. [Quality research and data](https://www.aqr.com/Insights/Datasets/Quality-Minus-Junk-Six-Portfolios-Formed-on-Size-and-Quality-Monthly)

There is no verified universal ranking of the most profitable stock trading agents established by this review. Short contest results, simulated leaderboards, proprietary fund returns, and audited client records are different kinds of evidence. Nof1 itself describes current general-purpose LLMs as struggling with investing tasks. Use agent components to collect research and enforce rules, then evaluate actual outcomes. [Nof1 research overview](https://www.nof1.ai/)

## Capital and position sizing

These starting parameters are conservative design choices for a new strategy, not an optimized or validated allocation:

| Rule | Starting value |
| --- | --- |
| Initial capital | $25,000 |
| Minimum cash reserve | $5,000, or 20% of initial capital |
| Maximum stock allocation | $2,500 |
| Maximum open positions | 20; there is no minimum quota |
| Planned loss at the initial stop per trade | Up to $62.50, or 0.25% of initial capital, including modeled costs |
| Combined open stop risk | Up to $500, or 2% of initial capital |
| Allocation to one sector | Up to $6,250, or 25% of initial capital, for new entries |
| Pause new purchases | At a 5% portfolio drawdown from the recorded equity peak, or a $1,250 loss from initial capital |
| Modeled transaction cost | 5 basis points on each side |

The reserve, per-name limit, and risk budgets can leave substantially more than $5,000 uninvested. At the full $62.50 initial risk per trade, the aggregate risk cap generally permits about eight new positions. More positions can fit when each risks less or profitable holdings' trailing stops release risk capacity. Twenty positions are a ceiling, not a requirement to buy weak setups. Existing price appreciation can move a sector above its entry limit; the scanner stops adding to that sector rather than selling solely to rebalance it.

Shares are rounded down to the smallest limit imposed by the cash reserve, the stock cap, sector capacity, and stop-risk budgets. A hypothetical $100 entry with a $95 stop and a $112.50 target buys **12 shares, or $1,200**, under the default risk budget. Planned stop loss including the two modeled trading costs is $61.17. A $1,000 allocation is acceptable when it fits these rules; equal dollars alone do not equal equal risk.

The policy is stored with the ledger and frozen. Restarting the worker or editing an environment variable cannot silently rewrite an existing campaign's capital or past results.

## Comparing frequent $10 trades with swing trades

Trading a smaller watchlist more often is a separate strategy hypothesis. If the proposal means **50 completed buy-and-sell trades per day**, 50 winners at $10 each would produce $500 gross, but a trade target is not an expected profit. A fair calculation includes losing trades and every round trip's costs. With the current 5-basis-point-per-side model, a roughly $1,000 position costs about **$1 per round trip**, leaving about **$9 from a $10 gross winner**. A $50 gross loss plus costs consumes roughly six such winners. Zero broker commission would still leave spread and execution slippage to measure. The SEC recommends considering the rationale and total costs when evaluating frequent trading. [SEC guidance on excessive trading](https://www.investor.gov/introduction-investing/general-resources/news-alerts/alerts-bulletins/investor-alerts/investor-42)

The current swing portfolio remains the baseline; this review does **not** establish that it outperforms frequent trading. Compare both approaches on forward paper data with the same starting capital, cash limits and risk budget. Report net profit per completed trade, total portfolio return, drawdown, cost sensitivity and missed or unfilled signals. Repeated trades in the same few names also concentrate exposure. Increase trade frequency only if the observed after-cost expectancy supports it, rather than to reach a daily number of trades or dollars.

The saved legacy council evaluation contains 74 completed trades, with entries
from May 8 through July 29, 2026. On a modeled $10,000 portfolio it lost
$1,055.22 after 10 basis points of costs per side. That model used five-session
exits and daily bars; it does not test these new stop/target/trend-failure rules.
The saved intraday report contains zero executed trades and cannot establish
that a frequent-trading alternative works. These results support gathering
forward evidence rather than claiming either strategy is already profitable.
[Legacy council evaluation](weekly_council_evaluation.json),
[intraday research](intraday_research.json)

## Entry rules

Only the latest same-day council run available at scan time supplies candidates. Actionable BUY picks and actionable overflow candidates are combined, deduplicated, and ranked. The scanner examines at most 30 candidate names per scan. A score of at least 60 is required in the existing `confidence` field; this field is an indicator score, **not a calibrated probability of profit**.

Every new entry must satisfy all of the following:

1. SPY's last completed daily close is above its 200-session moving average. Missing benchmark data pauses new purchases.
2. At least 200 valid completed daily bars are available, including the last completed exchange session. Today's daily candle and all future daily rows are excluded.
3. The stock's completed daily close is above its 50-session average, which is above its 200-session average.
4. The stock's 63-session return exceeds SPY's over aligned trading dates.
5. Median daily dollar volume over 20 sessions is at least $5 million.
6. A fresh price confirms one of two entry patterns: a completed minute close crosses above the prior 20-session high with no more than 1% extension, or a constructive pullback trades within 1% of the 20-session exponential average and above the prior daily close.
7. The stop distance is the larger of two 14-session average true ranges and 2% of price. Distances above 8% are rejected. The initial target is 2.5 times that stop distance above entry.

The scanner uses completed regular-session minute bars no older than five minutes. It rejects an observation that predates the recommendation. It never invents an earlier fill from a recommendation's historical buy price. Unknown sectors share one concentration bucket.

## Sell signals and holding rules

Holdings survive the closing bell, weekends, and arbitrary WEEK/MONTH expiry dates. They receive priority over candidate research. Every held symbol is monitored even when the entry universe is empty, SPY data is missing, or another symbol's data request fails.

Exit priority is:

1. **Stop loss:** an observed price reaches or falls below the stored stop. A gap below the stop is modeled at the worse observed price.
2. **Target reached:** an observed price reaches the stored target. The paper model uses the target price and subtracts its modeled exit cost.
3. **Trend failure:** the last completed daily close is below the 50-session average and that average has declined over five sessions. This is a held-position thesis exit, independent of whether a fresh short-sale proposal would pass council entry filters.

After a holding reaches a modeled gain of 2R, the engine can raise its stop to the highest observed price less two daily ATRs. A trailing stop only tightens. It can exit a holding before the original target if the trend reverses. The 5% drawdown rule pauses new entries while held-position monitoring continues; it does not force a closing-bell sale of every holding.

Each exit is recorded as a durable SELL event with the symbol, quantity, reason, observed price, modeled fill, and timestamp. The worker can send campaign BUY/SELL events through the existing configured WhatsApp delivery. Pending delivery survives restarts; paper sell records remain available even if message delivery fails.

These are sampled-price paper exits. A minute close can miss a stop or target touched between observations. Stops and alerts do not guarantee an executable exit price, and overnight gaps can exceed the planned loss budget. Missing observations retain the last mark and are labeled stale. [SEC explanation of stop and stop-limit orders](https://www.investor.gov/introduction-investing/general-resources/news-alerts/alerts-bulletins/investor-bulletins-15)

## Running and checking the campaign

The digest daemon includes the campaign worker. After deploying the changed files, restart the relevant existing daemon to load the new code. A separate local worker or a one-shot scan is also available:

```text
python daily_digest_runner.py --swing-campaign-status
python daily_digest_runner.py --scan-swing-campaign
python daily_digest_runner.py --run-swing-campaign
```

Status is also available at `GET /api/campaign`; `POST /api/campaign/scan` requests a fresh paper scan without sending messages. The daemon and standalone worker refresh candidate research in the background, so research does not block protective scans. A one-shot scan uses already saved research; add `--dry-run` to suppress message delivery while still recording paper decisions. Monitoring requires a running worker and working data access. It does not run merely because this document exists. The monitor skips scans when exact exchange opening/closing hours cannot be confirmed, including holidays and early-close uncertainty. It does not substitute after-hours prices. After activation, scheduled legacy unfunded entry/council alerts are suppressed in favor of the campaign's funded events; end-of-week and month messages are labeled cumulative portfolio snapshots rather than standalone period profits.

## Evidence before scaling

Use the swing ledger's realized and unrealized returns together, after its modeled costs. Compare the full cash-funded portfolio with an equal-date SPY investment, while also reporting cash exposure, drawdown, turnover, missed observations, and transaction-cost sensitivity. A profitable market period or a few winning picks alone does not demonstrate selection skill.

Keep the initial policy and entry definitions fixed while gathering forward data. Evaluate any proposed improvement on a later untouched period, compare it with the unchanged baseline, and account for trials that failed. Strong recent movers are research observations, not hindsight entries or profit. Functional unit tests establish that accounting and signal rules operate as specified; they do not establish a profitable strategy.
