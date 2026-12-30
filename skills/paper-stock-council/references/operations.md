# Run and understand the app

Use one runtime home consistently. All examples assume the current directory is the installed skill folder and `STATE_HOME` is the owner's absolute runtime path.

```text
python scripts/paper_agent.py doctor --home "STATE_HOME"
python scripts/paper_agent.py status --home "STATE_HOME"
python scripts/paper_agent.py serve --home "STATE_HOME" --host 127.0.0.1 --port 5001
python scripts/paper_agent.py scheduler --home "STATE_HOME"
```

Run `serve` and `scheduler` in separate terminals or supervised processes. The dashboard binds to loopback; making it accessible from another device is a separate hosting task, not a default installation step. Codex does not need to stay open once the processes are running under their supervisor.

## Analyze one stock

With this owner's app serving, request a single-symbol council analysis from the skill directory:

```text
python assets/app/scripts/whatsapp_symbol_council.py NVDA --horizon WEEK
```

Use `--horizon MONTH` for longer-horizon research. The helper defaults to `http://127.0.0.1:5001`; set `TRADING_DASHBOARD_URL` to the owner's loopback origin for another port. This published stock-picker request runs the funded paper decision automatically. Its final response reports a recorded BUY, an existing HOLD, or WAIT/REJECTED with a reason. The funded book's actual stop, target and planning window govern any fill. The helper itself prints locally rather than sending a WhatsApp message; the owner-only scheduler can separately deliver its recorded-fill receipt. No brokerage order is submitted.

## What runs automatically

The scheduler maintains paper scans, protective price checks, sourced news and calendar evidence, optional owner notifications, live-value observations, and learning/comparison jobs. Independent workers prevent slow source polling or message delivery from holding up price monitoring. They retry temporary failures; a running process alone does not prove every source is healthy.

The dashboard normally polls observed portfolio values every 15 seconds while visible. Research Watchlist prices use a separate lightweight five-second refresh. This reads market prices without rerunning research or submitting paper trades. Research scores, stop-loss prices and targets retain their research timestamp; quote observations show their own timestamp, feed and freshness. A poll is not proof that a new trade occurred. The existing feed can be partial, delayed, closed or unavailable; the display retains and labels older observations instead of inventing fresh prices. Polling pauses in a hidden tab and resumes when visible.

General-trading scans, candidate research, dividend reviews, and provider caches have different cadences; consult the owner's configuration and timestamps instead of treating every value as a new tick. The dividend section combines allocation, sector, quality, eligibility and missing evidence in one row per candidate. Replacement alternatives appear in that same table without adding initial allocation weights or capital.

These services operate without LLM calls. The local learning memory retrieves saved outcomes and adjusts bounded research inputs; it does not retrain a language model or prove the strategy will improve. Skill invocation uses the host assistant. Optional OpenClaw free-form messages, heartbeats, or agent jobs may independently use a model even when its console is idle.

### Research updates and delivery

During confirmed market sessions, broad trading research normally runs hourly. WAIT and rejected ideas remain in research and scan records. WhatsApp reports recorded paper buys and sells, protective alerts for holdings, portfolio pauses, and scheduled portfolio summaries. A research run with no recorded trade completes quietly. Genuine research coverage failures can still produce a service notice. Dividend summaries report holdings, fills, and income without individual WAIT decisions. The earlier independent sandbox alert streams remain disabled for a funded installation.

The momentum watch checks a bounded subset of the broad universe every 20 seconds by default. It prioritizes configured focus symbols and can rescore up to two names when a fresh observation shows an approach to resistance, a new break, or a timely material news item for a ticker that still has room to move. The news check uses existing issuer announcements and attributed news in the local event store. News advances research priority and the usual entry criteria still apply. The council may award up to four provisional strength points for a tight, qualifying setup. The paper scanner requires a completed minute after the research was saved. For a confirmed 20-session breakout, it can use a later close if the crossing was within the previous two minutes and successive closes held above resistance within the 1% entry range. This gives a fresh rescore time to reach the paper scanner. Cooldowns and separate workers bound work during busy periods, and the available market data governs actual timing.

The shadow studies in `gap_retest_shadow.db` cover opening-gap retests, earlier pullback reclaims below prior resistance, and a potential second leg after a large intraday rally. The continuation study waits for a tight base, a fresh break above it, and at least twice as much modeled reward as risk at the next eligible minute open. When that entry occurs, the study compares it with buying on first detection using the same 15- and 60-minute marks. The early reclaim uses the prior resistance as its reward benchmark. These separate studies record forward returns after costs. The reclaim and continuation studies also compare exiting after two closes lose support against continuing to hold over the same windows. Study records use their own ledger. Funded fills appear in the paper ledger and owner receipts.

A newly recorded early reclaim can trigger a targeted WEEK rescore. It uses a reported trade and verifies that the entry still offers enough reward relative to stop risk. The research can add up to four setup points to an existing BUY, with a single cap across the intraday and completed-session setups. The saved run identifies the source of those points. These experimental scores are used for evaluation and are kept out of funded entries, rotations, and missed-pick learning while the setup is being tested.

The morning research job has a durable once-per-session catch-up. Restarting after its configured time can catch up before the exchange closes; a missing verified session calendar remains a coverage gap. A run with no trade is recorded as SUPPRESSED for delivery and counts as completed research. Delivery retries use the saved receipt and run ID without rerunning research or repeating paper fills. Trade receipts expire after 90 minutes by default.

The preferred OpenClaw transport uses the gateway's supported send RPC with a 120-second response window and a stable delivery key. Only an acknowledged message ID establishes delivery. Definite send failures remain pending for a later attempt; a lost acknowledgement is UNCERTAIN, not delivered. When `OPENCLAW_RETRY_AMBIGUOUS_SENDS=false`, uncertain sends are not blindly repeated. The gateway's deduplication is an additional safeguard, not a guarantee of exactly-once delivery across every restart. Consult the saved `paper_research_outbox` status and `paper_research_daily_jobs` records when diagnosing a quiet owner inbox.

Notification delivery runs separately from normal protective price scans. Process-aware scan/research leases can recover a proven dead local owner after a restart; live, foreign-host and unidentifiable legacy leases remain protected. Research timing uses valid broad WEEK batches, so inspecting one ticker does not postpone the portfolio-wide refresh.

## Read the two books correctly

General-trading research and funded paper entries share one signal-strength
minimum, provisionally 30/100 for a new installation. This is a rule-based score,
not a probability of profit. Passing it allows further price, entry, event and
risk checks; it does not record a purchase. Saved research and scan diagnostics
identify the applied threshold and rejection reasons. Dividend safety is separate.

| Display or alert | Meaning |
| --- | --- |
| General trading / dividend income | Separate paper portfolios, normally $25,000 each at initialization |
| Combined paper equity | The sum of those two books, not a third investment |
| Paper equity estimate | Cash plus held-share values and applicable unpaid dividend receivables; latest marks may differ from saved ledger marks |
| Screening candidate | Internal research input; final paper-entry checks run before a published BUY decision |
| Recorded PAPER BUY | A simulated holding exists; no broker purchase or reply is required |
| Trading PAPER SELL / recorded exit | A simulated trading position was closed according to the recorded rule |
| PAPER ROTATION RECORDED / linked SELL -> BUY | Both simulated trades were recorded together to replace one holding; the receipt names both stocks and its reason |
| Dividend SELL REVIEW | A risk or income-thesis review is needed; this alert does not record a sale |
| Research baseline / old sandbox | Evaluation records outside the two funded books |

The history chart contains only saved observations for this installation. A single point or empty time window is valid. Longer histories may be sampled; stale marks are labeled. Source news has publication times, while calendar events describe scheduled times. Date-only events remain date-only and show that their release time is unconfirmed.

## Diagnose a quiet portfolio

Start with `doctor`, `status`, the dashboard's source-health chips, and the affected process log under `STATE_HOME/logs`. Use saved entry diagnostics and dividend safety reasons before fetching more data or changing thresholds.

Typical causes are an upcoming start session, a closed market, stale data, insufficient cash or risk capacity, the loss pause, an entry price outside its rules, a known event window, or missing dividend evidence. Keep the allocation in cash until its actual condition clears. Do not fabricate an entry to make the dashboard look active.

News coverage is bounded polling, not a comprehensive wire. An unavailable earnings or BLS source is missing coverage, not a clearance to trade. SEC being disabled by choice should remain visible as disabled. Macro observations provide dated context; the app does not automatically infer the direction of an interest-rate decision or rewrite its strategy.

Dividend stocks need current payout-coverage, leverage, valuation, dividend-history, and verified future ex-date/payment evidence. Bundled records may be partial or old. Automatic scanning can therefore continue with no dividend purchases until those reviews are supplied. See [maintenance.md](maintenance.md).

News and event ingestion does not produce the required structured dividend financial reviews. Missing reviews are a data-maintenance gap, not a finding that every candidate is unsafe. The dividend worker logs changed decision counts and source-error categories; inspect each saved WAIT reason before changing its entry rules.

## Opportunity rotation

Protection checks run first, then ordinary cash-funded entries. If an eligible new idea cannot fit, the monitors can consider a linked paper sale and replacement purchase within the same portfolio. A replacement must pass its normal price, session, event, cash and allocation checks after modeled sale and purchase costs. Both discretionary fills commit together or neither does; earlier protective exits remain recorded. This paper cash model credits sale proceeds immediately and does not model brokerage settlement restrictions.

General trading compares fresh current research for the held stock and the incoming stock. A SELL score is negative long strength; a HOLD score is zero. The default rules require a 10-point improvement, a minimum holding age of three exchange sessions, a five-session post-sale cooldown before rotating back into that stock, and at most one switch per exchange session. Research must be no older than 60 minutes. The replacement must also improve remaining reward/risk by 0.25 and remaining upside by 0.5 percentage points after modeled costs. These rules can reject a higher-scoring candidate, particularly when an existing holding still has ample upside. The trading reserve, stop-risk limits and loss pause still apply.

Dividend rotation compares verified income evidence rather than the trading score. Initial target weights remain the original ten names, totaling 100%. PEP and ABBV are additional research alternatives for replacement only; being on that list does not establish eligibility. A current complete PASS review is required for the replacement. A passing incumbent can be replaced only when both reviews use the same coverage and debt methods and financial period, with at least 0.25 more payout coverage, no worse leverage and enough regular annual cash income improvement to exceed 5% plus the modeled switch costs. A verified, current income-safety failure has a separate replacement path; missing or stale evidence alone cannot justify selling. Current sourced rates, verified declarations and financial reviews recorded in the database can qualify a replacement even when its bundled reference record is missing. The default minimum holding period and reentry cooldown are 30 calendar days, with at most one switch per calendar month. A 5% dividend-book drawdown blocks new purchases and rotations; existing risk alerts remain separately labeled.

Read the saved rotation record and linked SELL/BUY trade IDs, comparison timestamps and reason before reporting success. A rejected switch means no opportunity sale was recorded. Previously earned dividends remain eligible according to their saved ex-date entitlement even after a sale; unpaid receivables cannot fund a purchase. Rotation messages are automatic paper receipts, with no reply or broker confirmation required. All rotation thresholds are conservative trial settings, not measured optimal values or a promise of better returns.

## Keep it running

For unattended operation, supervise the web and scheduler processes independently, set their working directory to the installed skill, and pass the same absolute `--home` to both. The helper runs application children from the home's `work` directory with its private configuration. Use the helper's selected environment rather than an unrelated system Python.

An operating-system service or scheduled task should restart a failed process and start it after reboot. Avoid launching duplicate schedulers for the same home. Closing an unsupervised terminal stops the service; leaving the assistant chat open does not replace process supervision.

### Linux: systemd user services

This example assumes the skill is at `~/.agents/skills/paper-stock-council` and state is at `~/.paper-stock-council/personal`. Adjust both paths if installed elsewhere. Create `~/.config/systemd/user/paper-stock-scheduler.service`:

```ini
[Unit]
Description=Paper Stock Council scheduler

[Service]
Type=simple
WorkingDirectory=%h/.agents/skills/paper-stock-council
ExecStart="%h/.paper-stock-council/personal/venv/bin/python" "%h/.agents/skills/paper-stock-council/scripts/paper_agent.py" scheduler --home "%h/.paper-stock-council/personal"
Restart=on-failure
RestartSec=15

[Install]
WantedBy=default.target
```

Create a second file, `paper-stock-web.service`, with the same settings and a web description, replacing `ExecStart` with:

```ini
ExecStart="%h/.paper-stock-council/personal/venv/bin/python" "%h/.agents/skills/paper-stock-council/scripts/paper_agent.py" serve --home "%h/.paper-stock-council/personal" --host 127.0.0.1 --port 5001
```

After stopping any foreground copies, enable both services:

```sh
systemctl --user daemon-reload
systemctl --user enable --now paper-stock-web.service paper-stock-scheduler.service
systemctl --user status paper-stock-web.service paper-stock-scheduler.service
```

To start this user's services at boot and retain them after logout, enable lingering for the current account with `loginctl enable-linger`; host policy may require administrator authorization. These examples follow systemd's [service configuration](https://www.freedesktop.org/software/systemd/man/latest/systemd.service.html) and [user-session lingering](https://www.freedesktop.org/software/systemd/man/257/systemd-run.html) behavior.

### Windows: Task Scheduler

Create two tasks with **Create Task**, named `Paper Stock Council Web` and `Paper Stock Council Scheduler`. Use the owner's account and **Run whether user is logged on or not** for unattended startup. Windows may ask for that account's sign-in credentials; enter them into Windows.

Give each task an **At startup** trigger with a short delay. Configure **Start a program** as follows, replacing `STATE_HOME` and `SKILL_DIR` with absolute paths:

| Field | Web task | Scheduler task |
| --- | --- | --- |
| Program/script | `STATE_HOME\venv\Scripts\python.exe` | Same interpreter |
| Arguments | `"SKILL_DIR\scripts\paper_agent.py" serve --home "STATE_HOME" --host 127.0.0.1 --port 5001` | `"SKILL_DIR\scripts\paper_agent.py" scheduler --home "STATE_HOME"` |
| Start in | `SKILL_DIR`, without quote characters | Same directory |

In **Settings**, allow on-demand runs, enable restart on failure every minute, and select **Do not start a new instance** if already running. Clear the maximum running-time limit so a healthy daemon is not stopped after several days. Review power/sleep conditions for the machine. See Microsoft's [Task Scheduler](https://learn.microsoft.com/en-us/windows/win32/taskschd/task-scheduler-start-page) and [restart/runtime settings](https://learn.microsoft.com/en-us/powershell/module/scheduledtasks/new-scheduledtasksettingsset) references.

Stop foreground copies, run both tasks, and check that they remain **Running**. Verify fresh source timestamps and the local dashboard, then confirm startup after a planned reboot. A sleeping or powered-off computer cannot monitor markets.

Check log growth, free disk space, data-provider access, and source health periodically. The paper app can keep collecting unattended, but credentials, provider changes, and source-reviewed dividend facts still need maintenance.
