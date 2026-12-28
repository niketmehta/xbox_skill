---
name: paper-stock-council
description: Install, run, review, and troubleshoot the bundled paper stock-trading and dividend-income app, its market dashboard, and optional WhatsApp alerts.
---

# Paper Stock Council

Operate the Python application bundled in `assets/app` through `scripts/paper_agent.py`. It maintains separate general-trading and dividend-income paper portfolios, a market dashboard, sourced event checks, and local learning records. Installation includes the application; copying this instruction file alone is insufficient.

## Choose the relevant workflow

- For a new installation, credentials, or a friend's copy, read [references/setup.md](references/setup.md).
- To start processes, analyze a stock, inspect performance, or diagnose missing entries or alerts, read [references/operations.md](references/operations.md).
- For dividend evidence, upgrades, backups, or changes to the strategy, read [references/maintenance.md](references/maintenance.md).

Run commands from this skill's directory. Use the recipient's own runtime home and credentials. Resolve an existing home from their supplied path or installation manifest before creating another one.

## Preserve the portfolio model

Keep general trading and dividend income in independent ledgers. A new installation normally starts with $25,000 of simulated capital in each book; their combined starting capital is $50,000. The amounts are configurable at initialization. Research and comparison ledgers are not additional funded portfolios.

Published stock-picker requests run research and funded paper-entry checks as one operation. Qualifying entries are recorded automatically after price, cash, risk, and quality checks pass. Publish BUY only with a recorded ledger fill; failed or premarket checks show WAIT/REJECTED and require no reply. The regular-session monitor retries eligible decisions automatically. Dividend decisions follow the same pattern while retaining their payout and financial checks. Retain the paper-only switches; this skill does not place brokerage orders.

When available cash cannot fund an eligible replacement, the monitors can rotate an existing paper holding under separate trading and dividend rules. Report a completed switch only with both linked ledger fills; an unsuccessful replacement must leave the discretionary sale unrecorded. Read the rotation rules in [references/operations.md](references/operations.md) before explaining a switch or changing its thresholds. These thresholds are provisional paper-trial heuristics.

Read saved status and source health before explaining a result. Distinguish recorded paper fills, research ideas, SELL REVIEW alerts, and recorded paper exits. A dividend SELL REVIEW does not mean a sale occurred. Explain stale or missing observations rather than inventing prices, history, payment dates, or completed actions.

Preserve the configured loss limits and dividend checks. Missing or incomplete evidence can leave a portfolio in cash. The 30/100 signal-strength minimum is a provisional paper-trial rule, not a validated probability that a target will be reached. Read saved score-quality evidence and distinguish open trades from closed target exits and realized results; do not reconstruct an old score from a newer research run. A requested income or growth goal is not an expected or guaranteed result. Dividend safety and payout records require periodic review. ETFs, including LVHD, are not an implemented substitute for the stock-only dividend portfolio.

## Install and operate within the requested scope

Use `init` only for a new home. An existing initialized home must not be reset, overwritten, or replaced as a troubleshooting shortcut. Use `doctor` and `status` first, then repair the specific issue. A reset requires an explicit reset request and preservation of the prior records.

Keep configuration, credentials, logs, and generated databases in the private runtime home. Share the clean skill package rather than that home. WhatsApp is optional and starts disabled; if requested, configure the recipient's own OpenClaw connection and exactly one owner destination. Do not reuse another person's pairing, recipient, or host configuration.

The app's scheduler, local learning retrieval, and dashboard do not invoke an LLM. Using this skill through Codex uses the host assistant; an optional OpenClaw gateway can separately use a model for free-form chat or its own background jobs. Do not promise zero AI usage for an existing gateway without reviewing its configuration. Do not modify unrelated heartbeat, model, billing, or subscription settings as part of installing this app.

After a change, report the home used, processes started, checks completed, current source gaps, and any remaining action needed to keep it running. Never report deployment, message delivery, or a paper trade as completed without evidence.
