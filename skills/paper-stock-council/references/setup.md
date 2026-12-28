# Set up a personal installation

The complete skill folder contains `SKILL.md`, `scripts/`, `references/`, and the application in `assets/app`. Each recipient supplies their own market-data access and starts with fresh paper ledgers. No account, portfolio history, WhatsApp pairing, or server access is transferred.

## Install the folder

Extract the whole `paper-stock-council` directory. Codex discovers personal skills under `~/.agents/skills` and project skills under `.agents/skills`; use one of those locations. A custom or legacy installation may use other paths. Restart Codex if a newly added skill does not appear. See the official [skill discovery locations](https://learn.chatgpt.com/docs/build-skills#where-to-save-skills).

For OpenClaw, use the recipient's configured workspace skills directory, normally `~/.openclaw/workspace/skills`, and refresh that host's skill discovery if needed. The app can also be operated from another extracted location using its scripts directly.

Use Python 3.10 or 3.11 for the bundled dependency set. A newer system Python is not automatically compatible with its pinned packages. The bootstrap accepts `--python` when a specific supported interpreter is needed. It does not install Python, OpenClaw, a model subscription, or a paid data plan.

Choose a private runtime directory outside the extracted skill, such as `~/.paper-stock-council/personal`. In the commands below, replace `STATE_HOME` with that directory's absolute path. From the skill directory:

```text
python scripts/bootstrap.py --home "STATE_HOME" --trading-capital 25000 --dividend-capital 25000
```

The bootstrap creates a private environment, installs the pinned dependencies, and initializes the fresh profile. If the system command is not a supported Python, invoke the bootstrap with a supported interpreter and pass its path through `--python` as needed. The runtime helper prefers the private environment created under `STATE_HOME/venv`. Advanced installations with dependencies already provided can use `scripts/paper_agent.py init` directly; do not run that after a successful bootstrap.

The initial start date should be the next eligible U.S. equities session. Use `--start-date YYYY-MM-DD` only when the recipient chooses a specific date; verify that date against the exchange calendar. Do not copy a previous owner's campaign dates. Initialization refuses an existing initialized profile or portfolio state rather than resetting it.

If dependency installation fails before a profile is created, fix the reported cause and rerun the same bootstrap command with `--resume`. It accepts only that bootstrap's unfinished dependency phase, using the same home, bundle, and interpreter. If a profile already exists but book initialization did not finish, use the idempotent recovery command instead:

```text
python scripts/paper_agent.py initialize --home "STATE_HOME"
```

This completes missing initialization without resetting existing balances. Do not delete the profile or use `init` again to get past a failure.

The runtime directory contains:

| Path | Purpose |
| --- | --- |
| `.env` | Private application settings and market-data credentials |
| `.paper-agent.json` | Runtime manifest identifying the application and interpreter |
| `data/` | Independent paper books, learning records, event evidence, and chart observations |
| `logs/` | Local process and diagnostic logs |
| `work/` | Process working directory, separated from the distributed source |
| `venv/` | Private Python environment and installed dependencies |

## Add the recipient's market-data credentials

The default market-data provider is Alpaca using its IEX feed. An account must have access to that feed; paper simulation does not require submitting brokerage orders. No market-data keys come with the package. A fresh profile can pass structural checks while market-data readiness remains false until its own credentials are configured. Feed coverage and account entitlements are separate from whether the ledger is simulated. IEX represents one exchange rather than every U.S. trade.

Set `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` with the recipient's own credentials. The simplest interactive setup uses hidden input:

```text
python scripts/paper_agent.py configure --home "STATE_HOME" --key ALPACA_API_KEY --prompt
python scripts/paper_agent.py configure --home "STATE_HOME" --key ALPACA_SECRET_KEY --prompt
```

`--prompt` can be omitted in an interactive terminal. For automation, the helper also reads standard input or an explicitly named environment variable; it does not accept secrets as `--value` arguments. If the keys are already in the user's private shell environment:

```text
python scripts/paper_agent.py configure --home "STATE_HOME" --key ALPACA_API_KEY --from-env ALPACA_API_KEY
python scripts/paper_agent.py configure --home "STATE_HOME" --key ALPACA_SECRET_KEY --from-env ALPACA_SECRET_KEY
```

Enter or inject secrets locally rather than including them in a shared archive or a chat transcript. Do not echo values while checking configuration.

`ALPHA_VANTAGE_API_KEY` is optional for its earnings-calendar source and fallback data. Account quotas can limit it; the application does not buy access or upgrade subscriptions. Official Federal Reserve sources and selected issuer feeds supply other evidence. SEC ingestion starts off and needs a contact identity explicitly supplied by that owner if enabled later. Some networks deny access to the BLS calendar; source health must show the gap. Unavailable sources do not establish that no event exists.

## Verify and start

```text
python scripts/paper_agent.py doctor --home "STATE_HOME"
python scripts/paper_agent.py status --home "STATE_HOME"
python scripts/paper_agent.py serve --home "STATE_HOME" --host 127.0.0.1 --port 5001
```

Open `http://127.0.0.1:5001` on the same machine. Run the scheduler in a second terminal:

```text
python scripts/paper_agent.py scheduler --home "STATE_HOME"
```

`doctor` and `status` inspect local state; they do not validate external credentials by making provider requests, send messages, or place orders. Once the scheduler runs, inspect dashboard source health and observation timestamps to establish that live data collection works. Empty initial chart history is normal: the app does not invent earlier performance.

The web process and scheduler are separate foreground processes. Installing a Codex skill does not keep them alive after exit or reboot. For unattended operation, configure the recipient's chosen operating-system supervisor for both commands; see [operations.md](operations.md).

## Optional WhatsApp

Keep `OPENCLAW_ENABLED=false` unless this recipient requests WhatsApp. On their own gateway host, configure their single E.164 owner number; this command pins both the destination and its allowlist:

```text
python scripts/paper_agent.py configure --home "STATE_HOME" --key OPENCLAW_WHATSAPP_TARGET --prompt
```

The following examples use OpenClaw's default gateway/state location and `default` account. If another account is intended, set `OPENCLAW_ACCOUNT` through `configure --prompt` and use the same account for login. Install OpenClaw separately if needed.

For an advanced custom gateway location, explicitly set `OPENCLAW_STATE_DIR` and/or `OPENCLAW_CONFIG_PATH` in this app profile using `paper_agent.py configure --key ... --prompt` with the same `--home`. Use absolute paths owned by the recipient. The app and setup helper deliberately ignore inherited shell selectors. Direct `openclaw` plugin, QR login, and status commands instead use their shell environment, so set those same path values there before running the commands below. Otherwise the CLI and app could select different gateways.

Install its WhatsApp plugin if absent, then link this package's adapter without enabling it yet:

```text
openclaw plugins install @openclaw/whatsapp
openclaw plugins install --link "./assets/app/openclaw/plugins/stock-council-router" --no-enable
```

These are local plugin installation commands, not app dependency installation. Review OpenClaw's own source/capability prompts. Linking requires keeping the extracted folder in place. See the official [local plugin installation](https://docs.openclaw.ai/cli/plugins/install) instructions.

Preview the scoped owner policy and local app URL, then apply that plan as part of the requested WhatsApp setup:

```text
python assets/app/scripts/configure_openclaw_symbol_council.py --app-root assets/app --env-file "STATE_HOME/.env" --base-url http://127.0.0.1:5001 --dry-run
python assets/app/scripts/configure_openclaw_symbol_council.py --app-root assets/app --env-file "STATE_HOME/.env" --base-url http://127.0.0.1:5001 --apply
```

Use the profile's Python environment if running the helper with another Python reports a missing dependency. The preview redacts the owner number. Applying preserves the existing plugin loading policy, configures this adapter and the selected WhatsApp account, blocks groups, and leaves other accounts, models, and heartbeats unchanged. It sends no messages and does not restart the gateway.

Link the owner's phone through the QR login, enable the adapter, and inspect the connection:

```text
openclaw channels login --channel whatsapp --account default
openclaw plugins enable stock-council-router
openclaw plugins inspect stock-council-router --runtime --json
openclaw channels status
```

The gateway must be running. If OpenClaw reports that the adapter needs reloading, use `openclaw plugins reload stock-council-router`. For QR setup and account selection, follow [OpenClaw's WhatsApp guide](https://docs.openclaw.ai/channels/whatsapp).

Finally, enable this profile's delivery setting and enter `true` at the hidden prompt:

```text
python scripts/paper_agent.py configure --home "STATE_HOME" --key OPENCLAW_ENABLED --prompt
```

Restart this profile's app/scheduler to load the setting. Group, broadcast, alias, and multiple-recipient delivery remain blocked. Send a test only when sending one is part of the recipient's request.

This package does not install a model subscription or alter an existing gateway's heartbeat. Transport availability, gateway model usage, and any provider charges are separate from the Python paper app.
