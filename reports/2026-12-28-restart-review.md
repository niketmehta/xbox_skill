# Paper restart and strategy review

Prepared December 25, 2026 Pacific time. The exchange calendar identifies
Monday, December 28, 2026, 09:30–16:00 Eastern as the next regular session.

## New accounting period

The requested restart creates two new, independently funded ledgers: $25,000
for general stock trading and $25,000 for dividend income. Each starts with
cash, zero positions and zero P/L. Existing ledgers and delivery histories are
retained; old paper gains are not rolled into the new balances. The previous
dividend book showed +$659.88 unrealized P/L and no cash distributions received,
using saved December 24 marks. These were modeled holdings, not brokerage fills.

New entries require prices observed in the new eligible session. A December 28
purchase cannot inherit an earlier holding's dividend eligibility or entry price.
The existing risk policy, paper-only execution and sole WhatsApp recipient are
preserved. Restarting capital does not validate the strategy.

## Findings and recommended changes

| Priority | Finding | Recommendation |
| --- | --- | --- |
| 1 | The funded swing book has no executed forward paper trades in its first week. The heuristic council, confidence and reward/risk score have no demonstrated out-of-sample edge. Existing replay reports evaluate different entry/exit assumptions. | Measure the actual funded rules against simple benchmarks in chronological forward tests, including drawdown, costs, exposure and uncertainty. Do not present passing software tests as profitable-strategy evidence. |
| 1 | Deployed Alpaca data uses IEX, a single exchange. Volume and liquidity filters therefore do not observe consolidated market volume. | Obtain and verify consolidated data where available, or explicitly calibrate and label filters for IEX. Independently reconcile a sample of prices and timestamps. |
| 1 | The Alpaca-primary fundamentals branch returns zero-filled fields and Unknown sector rather than verified financial statements. Historical quote fallbacks stamp a daily close with the retrieval clock. | Represent missing data explicitly; retain actual observation dates; avoid claiming valuation, debt or dividend-safety screening without verified inputs. The funded entry scanners' separate minute-bar checks do not repair research metadata. |
| 1 | Paper entries are recorded before WhatsApp delivery. A human receiving a later alert cannot assume the modeled fill was available to them. | Distinguish proposals, paper fills and confirmed brokerage fills. Evaluate human response latency, spread and slippage. Real P/L must use confirmed real entries. |
| 2 | The dividend basket is a fixed equal-weight allocation, not an optimized income or payout-safety model. O/ADC/MAIN/ARCC alone make up 40% of target capital across REITs and BDCs. Static payout rates do not establish financial coverage. | Review cash-flow/AFFO/NII payout coverage as appropriate, debt, valuation, dividend cuts and correlated risk. Optimize sustainable total return and income rather than payment frequency. |
| 2 | Most dividend names lack a verified future ex-date/payment event in the current reference. An old declaration does not promise a new buyer the next payment. | Refresh declarations and calendar events from issuers; keep estimates separate from eligibility and cash actually received. Never roll old dates forward mechanically. |
| 2 | All Alpaca historical bars currently request adjustment=all; the ledgers lack split/spin-off reconciliation. | Separate adjusted indicator series from execution/valuation prices and reconcile corporate actions, quantities and cost basis. |
| 2 | The scanner produces benchmark, data-error and entry-rejection diagnostics, but the daemon does not retain a historical record of them. Zero trades could reflect rules or data gaps. | Persist rejection and coverage diagnostics before relaxing filters to force activity. Maintain separately labeled no-entry and data-unavailable states. |
| 2 | RAG can retrieve lessons and change scores; missed gainers are observations, not counterfactual executable profits. | Evaluate RAG-on versus RAG-off prospectively. Do not assume more retrieval means better returns, and retain rejected ideas for unbiased assessment. |

## Expectations and existing limits

- $1,000 per month from $25,000 requires 48% annual cash yield before tax.
  The old holdings' modeled regular cash estimate was about $94/month, not
  $1,000, and was neither guaranteed nor already received.
- Turning the separate trading book from $25,000 into $100,000 requires a 300%
  gain. It is a goal, not a supported forecast or reason to increase risk.
- The 5% trading pause limits new buys when triggered. Overnight gaps, delayed
  data and execution can exceed planned losses; it is not guaranteed insurance.
- WEEK/MONTH target windows are fixed review/planning windows, not calibrated
  predictions of when a target will be reached. The 1–10 R/R score measures
  payoff geometry, not a win probability.

## Primary-source checks

Alpaca documents [IEX versus consolidated SIP coverage](https://docs.alpaca.markets/us/v1.1/docs/market-data-faq)
and the [raw, split, dividend and all bar adjustments](https://docs.alpaca.markets/us/reference/stockbars).

Sample checks matched the stored JNJ $1.34 and PG $1.0885 quarterly rates, but
their cited payments were already past. These checks do not verify every issuer
or every new payment. Sources: [JNJ declaration](https://www.jnj.com/media-center/press-releases/johnson-johnson-announces-quarterly-dividend-for-fourth-quarter-2026),
[PG filing](https://www.sec.gov/Archives/edgar/data/80424/000008042426000214/pg-20261013.htm).
[MAIN's schedule](https://www.mainstcapital.com/investors/sec-filings/all-sec-filings/content/0001396440-26-000142/main-q32026xdividendprxexx.htm)
requires December 18 eligibility for its December 28 supplemental payment;
the restarted book must not claim that payment.

These recommendations are a review backlog. The restart changes accounting
and scheduling; it does not silently substitute a new trading strategy.
