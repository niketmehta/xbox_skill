"""Preview optional owner-only WhatsApp setup; live changes require --apply.

Only the app plugin and selected WhatsApp account are configured. Other
accounts, channels, authentication, AI providers and heartbeats are untouched.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whatsapp_recipient import validate_single_recipient


DEFAULT_BASE_URL = "http://127.0.0.1:5001"
GATEWAY_SELECTORS = ('OPENCLAW_STATE_DIR', 'OPENCLAW_CONFIG_PATH')


def validate_base_url(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Council base URL must be an HTTP loopback origin")
    match = re.fullmatch(r'http://(localhost|127\.0\.0\.1|\[::1\])(?::([0-9]{1,5}))?/?', value)
    if not match:
        raise ValueError("Council base URL must be an HTTP loopback origin with no credentials, path, query or fragment")
    port = int(match[2]) if match[2] is not None else 80
    if not 1 <= port <= 65535:
        raise ValueError("Council base URL port must be between 1 and 65535")
    return 'http://' + match[1] + (':' + str(port) if port != 80 else '')


def read_env(path: Path) -> dict:
    """Read simple dotenv lines, including the launcher's JSON-quoted strings."""
    values = {}
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if value.startswith(('"', "'")):
            quote = value[0]
            if len(value) < 2 or value[-1] != quote:
                raise ValueError('Environment values must use closed single-line quotes')
            if quote == '"':
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    # Legacy dotenv double quotes can contain literal unknown
                    # escapes, e.g. a Windows path with an unescaped \\U.
                    value = value[1:-1]
            else:
                value = value[1:-1]
        if not isinstance(value, str) or any(ord(char) < 32 or ord(char) == 127 for char in value):
            raise ValueError('Environment values must be single-line strings without control characters')
        values[key.strip()] = value
    return values


def cli_environment(recipient_env):
    """Select only this recipient's authored gateway profile, never an inherited one."""
    environment = dict(os.environ)
    for key in GATEWAY_SELECTORS:
        environment.pop(key, None)
        value = recipient_env.get(key, '')
        if not isinstance(value, str) or any(ord(char) < 32 or ord(char) == 127 for char in value):
            raise ValueError(key+' must be an absolute single-line path')
        if value:
            if not Path(value).is_absolute():
                raise ValueError(key+' must be an absolute single-line path')
            environment[key] = value
    return environment


def read_allowed_plugins(cli_env=None) -> list | None:
    """Return None for a schema-valid unset key; [] also means unrestricted.

    Only the current CLI's structured, exact valid-but-unset response is
    accepted on exit 1. Other failures must never relax plugin policy.
    """
    try:
        result = subprocess.run(
            ["openclaw", "config", "get", "plugins.allow", "--json"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
            env=cli_env if cli_env is not None else cli_environment({}),
        )
    except subprocess.CalledProcessError as error:
        try:
            failure = json.loads(error.stdout or '')
        except (ValueError, TypeError):
            raise error from None
        detail = failure.get('error') if isinstance(failure, dict) else None
        message = detail.get('message') if isinstance(detail, dict) else None
        prefix = 'Config path is valid but unset: plugins.allow.'
        if (error.returncode == 1 and isinstance(failure, dict) and failure.get('ok') is False
                and isinstance(detail, dict) and detail.get('type') == 'cli_error'
                and isinstance(message, str) and (message == prefix or message.startswith(prefix+' '))):
            return None
        raise
    allowed = json.loads(result.stdout)
    if not isinstance(allowed, list) or any(not isinstance(item, str) or not item for item in allowed):
        raise ValueError("OpenClaw plugins.allow must be a JSON list of plugin names")
    return allowed


def configuration_operations(env, plugins, base_url):
    """Build exact scoped writes without changing the supplied plugin list."""
    owner = validate_single_recipient(
        env.get("OPENCLAW_WHATSAPP_TARGET", ""),
        env.get("OPENCLAW_ALLOWED_TARGETS", "").split(","),
    )
    account = env.get('OPENCLAW_ACCOUNT', '').strip() or 'default'
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', account):
        raise ValueError('OPENCLAW_ACCOUNT must be a single account ID using letters, digits, underscore or hyphen')
    if plugins is not None and (not isinstance(plugins, list)
                                or any(not isinstance(item, str) or not item for item in plugins)):
        raise ValueError('OpenClaw plugins.allow must be a JSON list or a verified unset key')
    prefix = 'channels.whatsapp.accounts.' + account
    operations = {
        "plugins.entries.stock-council-router.enabled": True,
        "plugins.entries.stock-council-router.hooks.allowConversationAccess": True,
        "plugins.entries.stock-council-router.config.baseUrl": validate_base_url(base_url),
        prefix + '.dmPolicy': 'allowlist',
        prefix + '.allowFrom': [owner],
        prefix + '.groupPolicy': 'disabled',
        prefix + '.groupAllowFrom': [],
        prefix + '.selfChatMode': True,
    }
    # Unset and [] are unrestricted, not empty restrictive allowlists. Keep
    # that authored policy intact instead of silently disabling other plugins.
    if plugins:
        allowed = list(plugins)
        for required in ("whatsapp", "stock-council-router"):
            if required not in allowed:
                allowed.append(required)
        operations = {'plugins.allow': allowed, **operations}
    return operations


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--app-root', type=Path, default=ROOT, help='App directory; defaults to the directory containing scripts/')
    parser.add_argument('--env-file', type=Path, help='Recipient environment file; relative paths resolve under --app-root (default .env)')
    parser.add_argument('--base-url', default=DEFAULT_BASE_URL, help='HTTP loopback app origin (default %(default)s)')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Print redacted planned operations without writing config (the default)')
    mode.add_argument('--apply', action='store_true', help='Explicitly apply the displayed scoped OpenClaw configuration')
    args = parser.parse_args(argv)
    app_root = args.app_root.expanduser().resolve()
    env_arg = args.env_file.expanduser() if args.env_file else Path('.env')
    env_file = (env_arg if env_arg.is_absolute() else app_root / env_arg).resolve()
    try:
        env = read_env(env_file)
        # Validate all user-supplied inputs before even reading live config.
        configuration_operations(env, [], args.base_url)
        gateway_env = cli_environment(env)
    except (ValueError, OSError) as error:
        if isinstance(error, OSError):
            raise SystemExit('Cannot read the recipient environment file; no configuration was changed') from None
        raise SystemExit(str(error)) from None

    try:
        plugins = read_allowed_plugins(gateway_env)
    except (OSError, subprocess.SubprocessError, ValueError):
        raise SystemExit("Cannot verify existing OpenClaw plugins.allow; no configuration was changed") from None
    operations = configuration_operations(env, plugins, args.base_url)
    redacted = {path: ['<configured-owner>'] if path.endswith('.allowFrom') else value
                for path, value in operations.items()}
    policy = 'unset-unrestricted' if plugins is None else 'empty-unrestricted' if not plugins else 'explicit-allowlist'
    print(json.dumps({'mode': 'apply' if args.apply else 'dry-run', 'app_root': str(app_root),
                      'existing_plugin_allow_policy': policy,
                      'gateway_profile': {'state_dir_configured': bool(env.get('OPENCLAW_STATE_DIR')),
                                          'config_path_configured': bool(env.get('OPENCLAW_CONFIG_PATH')),
                                          'uses_default_profile': not any(env.get(key) for key in GATEWAY_SELECTORS)},
                      'env_file': str(env_file), 'operations': redacted}, indent=2))
    if not args.apply:
        print('No configuration was changed. Use --apply only after reviewing the plan.')
        return 0
    try:
        for path, value in operations.items():
            subprocess.run(
                ["openclaw", "config", "set", path, json.dumps(value), "--strict-json"],
                check=True, capture_output=True, text=True, timeout=30, env=gateway_env,
            )
    except (OSError, subprocess.SubprocessError):
        raise SystemExit('OpenClaw setup stopped; earlier displayed operations may already be applied. No messages were sent.') from None
    print('Owner-only WhatsApp account and local council adapter configured. No messages were sent; gateway was not restarted.')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
