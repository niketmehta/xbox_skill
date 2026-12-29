# Maintain evidence and update safely

## Dividend evidence

The dividend portfolio is stock-only. The original ten candidate weights express intended initial allocation, not a command to buy every candidate. Additional reviewed names are replacement alternatives and do not add initial allocation weights. Current quality and verified payout checks must pass before an automatic paper entry or replacement. An ETF such as LVHD needs a separately implemented and tested fund workflow; do not silently insert it into the stock safety model.

Review financial evidence after an earnings release, a changed dividend, or a material debt event, and before its configured freshness period expires. Revisit the income thesis quarterly even when prices are calm. Maintain sourced records for:

- Payout coverage using the appropriate earnings, cash-flow, AFFO, or NII measure and dividends from the same financial period.
- Corporate/REIT leverage or BDC debt-to-equity using the implemented category and limits.
- Valuation with an explicit date, source, basis, and conclusion.
- Dividend history with a dated lookback and an explicit cut/suspension review.
- Declared regular cash amount, payment frequency, verified ex-dividend date, payment date, and issuer source.

Start from the bundled schemas in `assets/app/dividend_safety.py`, `assets/app/dividend_reference.py`, and `assets/app/dividend_financial_reference.py`. The dashboard/API review routes use these checks; follow the current schema rather than inventing fields. Use official issuer or SEC reports as appropriate. SEC's optional automated ingestion being off does not make an otherwise valid public filing unusable as a manually reviewed source.

Record the actual publication, reporting-period, and review dates. Do not change timestamps to make old facts pass. A record date is not automatically an ex-date. Do not extrapolate undeclared payments, count supplemental payouts as regular income, or classify return of capital as sustainable dividend income. UNKNOWN and incomplete reviews should remain blocked; filling every allocation is not a validation objective.

A $1,000 monthly income goal on $25,000 implies 48% annual cash yield before tax. That arithmetic is not a sustainable-income forecast. Monthly averages differ from actual payment dates, and share-price losses can exceed dividends received.

## Review strategy changes

Use saved research evidence, model costs, observed slippage assumptions, source coverage, and independent forward comparisons before changing entry rules. Missed movers are hindsight observations; they do not establish an executable past trade. A separate comparison ledger does not add capital or establish better returns.

Keep price-protection checks active when changing research, event sources, or message formatting. Preserve separate funding, loss limits, source timestamps, and paper-only execution. Assess news changes as evidence: reported adverse news can trigger a review or temporary entry pause without proving the headline's claims or automatically liquidating dividend holdings.

When recommendations appear quiet, check saved broad research runs, entry-scan rejections, actual ledger fills and owner-delivery acknowledgements separately. A failed WhatsApp update does not establish a failed research job, and a research idea is not a recorded purchase. Preserve delivery evidence and uncertain outcomes when changing transports; never clear an outbox or replay research to make its counters appear healthy.

Opportunity rotations have explicit cooldown, turnover and improvement rules documented in [operations.md](operations.md). Assess their saved outcomes after costs before loosening those rules. Preserve both linked trade IDs, immutable comparison evidence, earned dividend entitlements and the atomic replacement transaction. Do not convert missing financial evidence into a reason to sell, reinterpret absolute SELL confidence as bullish strength, or fund one book from the other.

## Upgrade and recover

Keep runtime state outside the installed skill. The backup helper creates consistent SQLite snapshots of the databases under the home's `data` and `work` directories:

```text
python scripts/paper_agent.py backup --home "STATE_HOME" --output "BACKUP_ZIP"
```

Choose a new `.zip` path in an existing private directory; an existing file is never overwritten. The archive includes database snapshots, `profile.json`, and `configuration-without-credentials.json`. It excludes `.env`, logs, provider credentials, and WhatsApp recipient/account fields. It still contains private financial records and local path metadata, so do not use it as a shareable installation.

Each database is consistent individually; the archive is not an atomic transaction across both books. Stop the web and scheduler before a coordinated upgrade backup. Preserve `.env` and any needed owner-specific gateway configuration separately in the owner's private backup storage; the archive does not replace those settings or credentials. Avoid copying an actively changing SQLite file by itself.

Install a new clean skill package in a separate location. Read its package/version information, bootstrap the supported environment, and validate it against an isolated test home before pointing an existing profile at it. Do not initialize over an established profile or copy new empty databases onto it. Make any required migration explicit and verify cash, positions, receivables, and recorded P/L before restarting normal collection.

If a store is damaged, preserve it and report that source or book as unavailable. Do not replace it with an empty ledger to clear an error. Restore from an owner-approved backup or repair a copy, then reconcile the result against saved records.

## Share another clean copy

Share the released skill archive containing the scripts, references, pinned application source, and package metadata. Keep `.env`, runtime manifests, credentials, private keys, pairings, databases, journals, logs, caches, and the creator's `.git` history out of that archive. Do not use another owner's runtime home as a template.

The recipient initializes a new home, chooses their own capital/start date, supplies their own provider credentials, and optionally pairs their own messaging gateway. They do not need access to the creator's server or portfolio. Model subscriptions and provider entitlements are never transferred with this skill.
