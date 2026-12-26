# Quality, proposals and sell-alert upgrade

The two December 28 paper books remain separate at $25,000 each. Their prior
archived books and research history are retained. No brokerage orders are enabled.

## Decisions and ownership

- A research watchlist is an idea list, not an executed buy.
- A BUY PROPOSAL includes a maximum price, size, reason and session expiry.
  Delivery or explicit dashboard acknowledgement makes it reviewable. Only
  explicit paper approval can record a paper purchase, after fresh checks.
- A paper fill receipt means HOLD the recorded paper position subject to its
  exit rules. Protective trading paper exits keep running before research.
- Real holdings exist in the tracker only after the owner confirms an actual
  brokerage fill. Actual quantities, prices, fees and times can differ from the
  paper trade. Real exits require separately confirmed sales; an alert never
  closes a real position or places an order.
- Same-proposal retries cannot duplicate paper fills. Unique trade references
  reconcile the case where a fill commits before the acknowledgement is saved.
- Outstanding proposals reserve their combined cash and risk budget. General
  trading has at most five active buy proposals, with fees, reserve cash, stop
  risk and sector capacity considered together. Confirmed actual spending also
  constrains future proposals, and already recorded actual holdings are not
  proposed again. A proposal list is not permission to exceed its share counts
  or price limits at a broker.

## Dividend entry checks

Financial reviews require issuer/SEC sources, comparable financial periods and
units, coverage (FCF for normal companies, issuer common-share AFFO for REITs,
or NII for BDCs), business-specific debt measures, a current valuation review
and a sourced dividend-history review. Missing evidence is UNKNOWN and blocks
entry. Verified cuts or suspensions block new buys and produce exit reviews for
owned holdings. A rate reference does not itself establish payout safety.

Coverage headroom 1.2x, leverage review thresholds 4x corporate, 6x the specified
REIT adjusted EBITDAre measure, and 1.25x BDC debt/equity are conservative review
policies, not universally calibrated safety ratings. High or marginal values
require review; unknown values never become zeros. The existing per-name/sector
limits remain, with an explicit 40% combined REIT/BDC entry cap.

The dated partial reference has O quarterly AFFO/dividend coverage about 1.38x
and its stated leverage 5.4x; MAIN quarterly NII/regular-dividend coverage is about
1.12x. Neither has an asserted valuation/history approval, so neither is eligible
from those partial facts alone. Sources: [O issuer filing](https://www.sec.gov/Archives/edgar/data/726728/000072672826000056/o-991q32026.htm),
[MAIN presentation](https://www.mainstcapital.com/investors/sec-filings/all-sec-filings/content/0001396440-26-000161/q32026maininvestorlender.htm).
Other financial reviews remain missing until researched and recorded. No live
fundamentals/news connector was installed; available finance plugins were not
enabled for this workspace. Issuer-source verification remains required.

## Sell alerts and practical limits

Confirmed actual holdings use their recorded stop/target, an 8% trailing stop,
a 3% per-book warning and a 5% per-book loss/drawdown alert. Dividend holdings
without a proposal stop use an 8% initial price stop. Paper dividend positions
also receive loss/trailing and book-risk alerts; these are reviews, not automatic
real sales. Unknown financial evidence calls for REVIEW, not an invented SELL.

Actual-price monitoring and WhatsApp delivery run independently. Delivery batches
alerts, prioritizes SELL/risk warnings and retains failures. Slow market reads are
bounded, outstanding requests are capped and deferred symbols rotate forward.
Daily summaries identify both paper books and separately confirmed actual holdings.

Price alerts use fresh completed regular-session minute bars. They do not provide
after-hours execution, guaranteed stop prices, comprehensive corporate-action
reconciliation, every breaking-news event, or a guaranteed maximum loss. Gaps,
feed outages and human execution remain material risks. Out-of-sample investment
performance and the value of RAG still need separate measurement.

## Operation

The dashboard stays on the existing private loopback service. POST actions check
same-origin requests and explicit paper/actual confirmation. Do not expose these
owner actions through an unauthenticated public proxy. WhatsApp still uses the
single pinned owner; groups, broadcast identifiers and recipient overrides fail
before delivery. No additional recipients or messaging services were configured.
