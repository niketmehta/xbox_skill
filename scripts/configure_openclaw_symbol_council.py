"""Restrict inbound OpenClaw WhatsApp DMs to the app's approved target."""

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whatsapp_recipient import validate_single_recipient


def read_env(path: Path) -> dict:
    values = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def read_allowed_plugins() -> list:
    """Read the existing allowlist before making any configuration changes."""
    result = subprocess.run(
        ["openclaw", "config", "get", "plugins.allow", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    allowed = json.loads(result.stdout)
    if not isinstance(allowed, list) or any(not isinstance(item, str) or not item for item in allowed):
        raise ValueError("OpenClaw plugins.allow must be a JSON list of plugin names")
    return allowed


def main() -> int:
    env = read_env(ROOT / ".env")
    try:
        owner = validate_single_recipient(
            env.get("OPENCLAW_WHATSAPP_TARGET", ""),
            env.get("OPENCLAW_ALLOWED_TARGETS", "").split(","),
        )
    except ValueError as error:
        raise SystemExit(str(error)) from None

    try:
        plugins = read_allowed_plugins()
    except (OSError, subprocess.CalledProcessError, ValueError):
        raise SystemExit("Cannot verify existing OpenClaw plugins.allow; no configuration was changed") from None
    for required in ("whatsapp", "stock-council-router"):
        if required not in plugins:
            plugins.append(required)
    targets = [owner]

    operations = {
        "plugins.allow": plugins,
        "plugins.entries.stock-council-router.hooks.allowConversationAccess": True,
        "channels.whatsapp.dmPolicy": "allowlist",
        "channels.whatsapp.allowFrom": targets,
        "channels.whatsapp.groupPolicy": "disabled",
        "channels.whatsapp.groupAllowFrom": [],
        "channels.whatsapp.accounts.default.dmPolicy": "allowlist",
        "channels.whatsapp.accounts.default.allowFrom": targets,
        "channels.whatsapp.accounts.default.groupPolicy": "disabled",
        "channels.whatsapp.accounts.default.groupAllowFrom": [],
        "channels.whatsapp.selfChatMode": True,
        "channels.whatsapp.accounts.default.selfChatMode": True,
    }
    for path, value in operations.items():
        subprocess.run(
            ["openclaw", "config", "set", path, json.dumps(value), "--strict-json"],
            check=True,
        )

    redacted = [f"***{target[-4:]}" for target in targets]
    print(f"Inbound WhatsApp allowlist configured for {', '.join(redacted)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
