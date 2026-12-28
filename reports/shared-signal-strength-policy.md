# Shared general-trading signal-strength policy

The general-trading research picker and funded paper scanner now read the same
`TOP_RECOMMENDATIONS_MIN_CONFIDENCE` setting. The provisional paper-trial default
is **30 out of 100**, replacing the research default of 20 and scanner's separate
hard-coded 60. The score is deterministic signal strength, not a calibrated
probability of profit. The council ranking score and 1–10 reward/risk score are
different quantities.

The combiner can mathematically reach 100. Supporting and opposing strategy legs
add and subtract weighted contributions; HOLD or missing legs supply no support.
Consequently a 60 floor can be attainable but overly restrictive for the score
distribution produced by the current inputs.

Read-only production inspection on December 28, 2026 found 33 timezone-aware saved
research runs across December 21, 22, 23, 24 and 28. Their highest actionable BUY
strength was 35.56; none reached 60. These include repeated observations, and they
are descriptive score counts, not an outcome backtest or independent samples.
At 12:44 Pacific on December 28, the latest saved run contained 22 research BUY
ideas at the old floor, 3 at a floor of 30, and none at 40 or 60. Passing the floor
alone does not establish a paper fill or a profitable strategy.

New research records save `confidence_policy.minimum`, score units and the fact
that this is not a calibrated probability. A candidate must still be an actionable
BUY; lowering a floor never promotes an old rejected idea. Scanner audits now
distinguish absent same-session research from below-floor strength or other
research vetoes, retaining run time, counts, highest strength and symbol reasons.
Research notifications identify a watchlist; actual simulated purchases and exits
have separate recorded-fill receipts. No broker confirmation is required.

This adjustment retains fresh completed-session data, trend, relative strength,
liquidity, entry trigger, stop-distance, event, cash, position/sector exposure and
5% book drawdown checks. Existing holdings continue through protective monitoring
even if new research is unavailable. Dividend quality/entry policy is separate.

Thirty is an explicit trial policy rather than an optimized cutoff. Evaluate its
future eligible signals, actual simulated fills, after-cost outcomes and drawdown
before claiming improvement. Paper results have execution limitations and cannot
establish live profitability; see [Alpaca's paper-trading limitations](https://docs.alpaca.markets/docs/paper-trading).

A separate code review identified a possible research-breakout timing issue when
resistance includes the current session's high. It depends on the daily frame's
as-of date and requires separate data-timing validation. This release does not
change the score formula, fill history, funded balances, or candidate ranking to
manufacture a desired score or trade count.
