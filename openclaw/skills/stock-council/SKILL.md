---
name: stock-council
description: Run the deployed trading council whenever the user sends a stock ticker or asks whether to buy, sell, or hold a specific symbol.
user-invocable: true
---

# Stock council

Use this skill for a direct stock-symbol request received through WhatsApp, including
plain messages such as `NVDA`, `$AAPL`, `MSFT week`, or `Should I buy AMD?`.

1. Extract exactly one ticker and uppercase it. Remove one leading `$`. Accept only
   `A-Z`, digits, dot, and hyphen, with a maximum length of 10 characters.
2. Use `WEEK` unless the user explicitly says `month` or `monthly`; then use `MONTH`.
3. If there is no clear ticker or there are multiple tickers, ask for exactly one
   ticker and do not run a command.
4. Resolve the owner's installed app and loopback dashboard URL from their
   existing setup. In the portable `paper-stock-council` skill, the app lives
   under `assets/app`; use the owner's private runtime Python. Run
   `scripts/whatsapp_symbol_council.py SYMBOL --horizon HORIZON` from that app.
   For a custom dashboard port, set `TRADING_DASHBOARD_URL` to its configured
   loopback origin for this command. Do not reuse another owner's server path.

5. Return the command's stdout as the reply. Do not reinterpret or override its
   verdict. If it fails, return its error text.

The published stock-picker response includes its automatic funded paper decision.
BUY requires a recorded simulated fill; HOLD requires an existing paper holding.
Other checks show WAIT/REJECTED and need no reply. Preserve the paper-only switches;
never place, submit, modify, or cancel a brokerage order from a symbol message.
