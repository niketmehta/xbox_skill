"""
Notification service using OpenClaw WhatsApp.

Sends alerts for:
  - Trade executions (open / close)
  - High-confidence BUY / SELL signals
  - Stop-loss / take-profit triggers
  - Risk alerts
  - Trading council digests
"""

import hashlib
import json
import logging
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional
from uuid import uuid4

from config import Config
from whatsapp_recipient import normalize_e164, validate_single_recipient

logger = logging.getLogger(__name__)


def _format_signed_dollars(value: float) -> str:
    amount = float(value or 0.0)
    sign = "+" if amount >= 0 else "-"
    return f"{sign}${abs(amount):.2f}"


class NotificationService:
    """Thin wrapper around OpenClaw WhatsApp delivery."""

    supports_delivery_keys = True

    RETRYABLE_NO_DELIVERY_ERRORS = (
        "No active WhatsApp Web listener",
        "Gateway not reachable",
        "ECONNREFUSED",
        "gateway closed (1006",
    )
    AMBIGUOUS_DELIVERY_ERRORS = (
        "GatewayTransportError",
        "gateway timeout",
        "send timed out",
        "timed out",
        "gateway closed",
        "delivery status uncertain",
    )
    BLOCKED_TARGET_TOKENS = {
        "all",
        "everyone",
        "contacts",
        "all contacts",
        "broadcast",
        "broadcasts",
        "groups",
        "group",
    }

    def __init__(self):
        self.config = Config()
        self._openclaw_enabled = self.config.OPENCLAW_ENABLED
        # Snapshot the reviewed policy. Runtime API settings may confirm this
        # recipient but cannot widen the allowlist or select a different user.
        self._configured_target = self.config.OPENCLAW_WHATSAPP_TARGET
        allowed = self.config.OPENCLAW_ALLOWED_TARGETS
        self._configured_allowed_targets = tuple(allowed) if isinstance(allowed, (list, tuple, set, frozenset)) else allowed
        try:
            self._pinned_target = normalize_e164(self._configured_target)
        except ValueError:
            self._pinned_target = ''
        self._openclaw_target = self._pinned_target
        self._allowed_targets = set()
        if isinstance(self._configured_allowed_targets, tuple):
            for value in self._configured_allowed_targets:
                try:
                    self._allowed_targets.add(normalize_e164(value))
                except ValueError:
                    pass
        self._last_error = ""
        self._last_delivery_outcome = 'not_sent'
        self._last_delivery_id = None

    def is_enabled(self) -> bool:
        return self._openclaw_enabled

    def enable(self, enabled: bool = True):
        """Compatibility alias for toggling notifications at runtime."""
        self.enable_openclaw(enabled)

    def is_openclaw_enabled(self) -> bool:
        return self._openclaw_enabled

    def enable_openclaw(self, enabled: bool = True):
        """Toggle OpenClaw WhatsApp delivery at runtime."""
        self._openclaw_enabled = bool(enabled)

    def set_openclaw_target(self, target: str) -> bool:
        """Confirm the pinned recipient; changing it requires reviewed config."""
        if target is None:
            return self._set_last_error('OpenClaw blocked: confirming the pinned recipient requires an explicit phone number')
        if not self._validate_openclaw_target(target):
            return False
        self._openclaw_target = self._pinned_target
        logger.info("OpenClaw WhatsApp recipient confirmed as %s", self._redact_target(self._pinned_target))
        return True

    def get_openclaw_target(self) -> str:
        return self._pinned_target or ""

    def get_openclaw_allowed_targets(self) -> List[str]:
        return sorted(self._redact_target(target) for target in self._allowed_targets)

    def get_last_error(self) -> str:
        return self._last_error

    def get_last_delivery_outcome(self) -> str:
        return self._last_delivery_outcome

    def get_last_delivery_id(self):
        return self._last_delivery_id

    def _set_last_error(self, message: str) -> bool:
        self._last_error = message
        logger.error(message)
        return False

    def _redact_target(self, target: str) -> str:
        target = str(target or "")
        if len(target) <= 4:
            return "***"
        return f"{target[:3]}...{target[-2:]}"

    def _validate_openclaw_target(self, target: str) -> bool:
        if self.config.OPENCLAW_CHANNEL != "whatsapp":
            return self._set_last_error("OpenClaw blocked: only the WhatsApp channel is allowed")
        try:
            validated = validate_single_recipient(
                self._configured_target, self._configured_allowed_targets, target)
        except ValueError as error:
            return self._set_last_error('OpenClaw blocked: ' + str(error))
        if validated != self._pinned_target:
            return self._set_last_error('OpenClaw blocked: the configured recipient changed; restart after reviewing configuration')
        return True

    def _resolve_openclaw_cli(self) -> str:
        configured = self.config.OPENCLAW_CLI or "openclaw"
        resolved = shutil.which(configured)
        if resolved:
            return resolved

        if os.name == "nt":
            if not configured.lower().endswith((".cmd", ".exe", ".bat")):
                resolved = shutil.which(f"{configured}.cmd")
                if resolved:
                    return resolved

            appdata = os.environ.get("APPDATA")
            if appdata:
                npm_shim = Path(appdata) / "npm" / "openclaw.cmd"
                if npm_shim.exists():
                    return str(npm_shim)

        return configured

    def _resolve_openclaw_command_prefix(self) -> List[str]:
        configured = self.config.OPENCLAW_CLI or "openclaw"

        if os.name == "nt" and Path(configured).name.lower() in {
            "openclaw",
            "openclaw.cmd",
            "openclaw.ps1",
        }:
            appdata = os.environ.get("APPDATA")
            if appdata:
                npm_dir = Path(appdata) / "npm"
                entrypoint = npm_dir / "node_modules" / "openclaw" / "openclaw.mjs"
                node = shutil.which("node")
                if not node:
                    default_node = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "nodejs" / "node.exe"
                    if default_node.exists():
                        node = str(default_node)
                if node and entrypoint.exists():
                    return [node, str(entrypoint)]

        return [self._resolve_openclaw_cli()]

    def _is_recoverable_gateway_error(self, output: str) -> bool:
        return self._is_retryable_no_delivery_error(output) or (
            self.config.OPENCLAW_RETRY_AMBIGUOUS_SENDS
            and self._is_ambiguous_delivery_error(output)
        )

    def _is_retryable_no_delivery_error(self, output: str) -> bool:
        return any(marker in output for marker in self.RETRYABLE_NO_DELIVERY_ERRORS)

    def _is_ambiguous_delivery_error(self, output: str) -> bool:
        return any(marker in output for marker in self.AMBIGUOUS_DELIVERY_ERRORS)

    def _openclaw_process_timeout(self, timeout: int) -> int:
        handshake_ms = max(10000, int(self.config.OPENCLAW_HANDSHAKE_TIMEOUT_MS or 0))
        handshake_seconds = (handshake_ms + 999) // 1000
        response_seconds = 0
        if getattr(self.config, 'OPENCLAW_USE_GATEWAY_RPC', False):
            response_seconds = (self._rpc_timeout_ms() + 999) // 1000 + 30
        return max(int(timeout or 0), handshake_seconds + 15, response_seconds)

    def _rpc_timeout_ms(self):
        value = getattr(self.config, 'OPENCLAW_RPC_TIMEOUT_MS', 120000)
        if isinstance(value, bool):
            raise ValueError('Gateway response timeout must be between 30000 and 300000 milliseconds')
        value = int(value)
        if not 30000 <= value <= 300000:
            raise ValueError('Gateway response timeout must be between 30000 and 300000 milliseconds')
        return value

    @staticmethod
    def _rpc_receipt(output):
        """A CLI exit code alone cannot establish that a send was acknowledged."""
        output = str(output or '')[:65536]
        decoder = json.JSONDecoder()
        cursor = 0
        for _ in range(32):
            index = output.find('{', cursor)
            if index < 0:
                break
            try:
                value, consumed = decoder.raw_decode(output[index:])
            except ValueError:
                cursor = index+1
                continue
            cursor = index+consumed
            if (not isinstance(value, dict) or ('ok' in value and value['ok'] is not True)
                    or value.get('error') is not None or value.get('channel', 'whatsapp') != 'whatsapp'):
                continue
            for candidate in (value, value.get('result'), value.get('payload')):
                if (not isinstance(candidate, dict) or ('ok' in candidate and candidate['ok'] is not True)
                        or candidate.get('error') is not None):
                    continue
                message_id = candidate.get('messageId')
                if (isinstance(message_id, str) and message_id.strip()
                        and candidate.get('channel', 'whatsapp') == 'whatsapp'):
                    return message_id
        return None

    def _run_openclaw_command(self, cmd, timeout: int):
        env = os.environ.copy()
        env["OPENCLAW_HANDSHAKE_TIMEOUT_MS"] = str(self.config.OPENCLAW_HANDSHAKE_TIMEOUT_MS)
        kwargs = {
            "capture_output": True,
            "text": True,
            "timeout": self._openclaw_process_timeout(timeout),
            "check": False,
            "env": env,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startupinfo.wShowWindow = subprocess.SW_HIDE
            kwargs["startupinfo"] = startupinfo
        return subprocess.run(cmd, **kwargs)

    def _restart_openclaw_gateway(self, openclaw_cmd: List[str]) -> bool:
        logger.warning("Restarting OpenClaw gateway before retrying WhatsApp delivery")
        try:
            result = self._run_openclaw_command(
                openclaw_cmd + ["gateway", "restart"],
                timeout=90,
            )
            output = (result.stderr or result.stdout or "").strip()
            restart_was_started = "Restarted Windows login item" in output
            if result.returncode != 0 and not restart_was_started:
                logger.error(
                    "OpenClaw gateway restart failed (%s): %s",
                    result.returncode,
                    output,
                )
                return False
            if result.returncode != 0:
                logger.warning(
                    "OpenClaw gateway restart reported non-zero exit but appears started: %s",
                    output,
                )
            time.sleep(15)
            return True
        except Exception as e:
            logger.error("OpenClaw gateway restart error: %s", e)
            return False

    def _send_openclaw_with_retries(self, cmd: List[str], attempts: int) -> tuple:
        last_returncode = 1
        last_output = ""
        attempts = max(1, int(attempts or 1))

        for attempt in range(1, attempts + 1):
            try:
                result = self._run_openclaw_command(
                    cmd,
                    timeout=self.config.OPENCLAW_TIMEOUT_SECONDS,
                )
            except subprocess.TimeoutExpired:
                last_returncode = "timeout"
                last_output = "OpenClaw WhatsApp send timed out"
            else:
                if result.returncode == 0:
                    rpc = any(cmd[index:index+3] == ['gateway', 'call', 'send']
                              for index in range(max(0, len(cmd)-2)))
                    if not rpc:
                        return True, result.returncode, ""
                    receipt = self._rpc_receipt(result.stdout)
                    if receipt:
                        self._last_delivery_id = receipt
                        return True, result.returncode, ""
                    last_returncode = 'unconfirmed'
                    last_output = 'OpenClaw gateway returned no confirmed message id; delivery status uncertain'
                else:
                    last_returncode = result.returncode
                    last_output = (result.stderr or result.stdout or "").strip()

            if (
                attempt < attempts
                and self._is_ambiguous_delivery_error(last_output)
                and not self._is_retryable_no_delivery_error(last_output)
                and not self.config.OPENCLAW_RETRY_AMBIGUOUS_SENDS
            ):
                logger.warning(
                    "OpenClaw WhatsApp attempt %s/%s returned ambiguous delivery status; not retrying to avoid duplicate WhatsApp messages: %s",
                    attempt,
                    attempts,
                    last_output,
                )
                break

            if attempt < attempts and self._is_recoverable_gateway_error(last_output):
                sleep_seconds = min(8 * attempt, 24)
                logger.warning(
                    "OpenClaw WhatsApp attempt %s/%s failed; retrying in %ss: %s",
                    attempt,
                    attempts,
                    sleep_seconds,
                    last_output,
                )
                time.sleep(sleep_seconds)
                continue
            break

        return False, last_returncode, last_output

    def send_openclaw_whatsapp(self, body: str, target: Optional[str] = None,
                              delivery_key: Optional[str] = None) -> bool:
        """Send a WhatsApp message through OpenClaw's CLI gateway."""
        self._last_error = ""
        self._last_delivery_outcome = 'not_sent'
        self._last_delivery_id = None
        body = str(body or "").strip()
        if not body:
            return self._set_last_error("OpenClaw WhatsApp message body is empty")

        if not self._openclaw_enabled:
            return self._set_last_error("OpenClaw WhatsApp delivery disabled")

        destination = self._pinned_target if target is None else target
        if not self._validate_openclaw_target(destination):
            return False
        # Never pass a caller's raw formatting or a mutable runtime target to
        # the CLI, even when it canonicalizes to the same approved recipient.
        destination = self._pinned_target

        if delivery_key is not None and (not isinstance(delivery_key, str) or not delivery_key.strip()
                                         or len(delivery_key) > 512):
            return self._set_last_error('OpenClaw delivery key is invalid')

        openclaw_cmd = self._resolve_openclaw_command_prefix()
        first_line = body.splitlines()[0] if body else ""
        logger.info(
            "OpenClaw WhatsApp message prepared chars=%s lines=%s cli=%s target=%s first_line=%r",
            len(body),
            len(body.splitlines()),
            Path(openclaw_cmd[0]).name,
            self._redact_target(destination),
            first_line[:120],
        )

        if getattr(self.config, 'OPENCLAW_USE_GATEWAY_RPC', False):
            identity = delivery_key if delivery_key is not None else uuid4().hex
            idempotency_key = hashlib.sha256((destination+'\0'+identity+'\0'+body).encode('utf-8')).hexdigest()
            params = {'to': destination, 'message': body, 'channel': 'whatsapp',
                      'idempotencyKey': idempotency_key}
            if self.config.OPENCLAW_ACCOUNT:
                params['accountId'] = self.config.OPENCLAW_ACCOUNT
            try:
                rpc_timeout = self._rpc_timeout_ms()
            except (ValueError, TypeError, OverflowError):
                return self._set_last_error('OpenClaw gateway response timeout is invalid')
            cmd = openclaw_cmd + ['gateway', 'call', 'send', '--params',
                                 json.dumps(params, ensure_ascii=False, separators=(',', ':')),
                                 '--timeout', str(rpc_timeout), '--json']
        else:
            cmd = openclaw_cmd + ["message", "send"]
            if self.config.OPENCLAW_ACCOUNT:
                cmd.extend(["--account", self.config.OPENCLAW_ACCOUNT])
            cmd.extend(["--channel", self.config.OPENCLAW_CHANNEL, "--target", destination,
                        "--message", body, "--json"])

        try:
            sent, returncode, output = self._send_openclaw_with_retries(
                cmd,
                self.config.OPENCLAW_SEND_ATTEMPTS,
            )
            if sent:
                self._last_delivery_outcome = 'delivered'
                logger.info("OpenClaw WhatsApp sent")
                return True
            if (
                self.config.OPENCLAW_AUTO_RESTART
                and self._is_recoverable_gateway_error(output)
                and self._restart_openclaw_gateway(openclaw_cmd)
            ):
                sent, returncode, output = self._send_openclaw_with_retries(
                    cmd,
                    self.config.OPENCLAW_SEND_ATTEMPTS,
                )
                if sent:
                    self._last_delivery_outcome = 'delivered'
                    logger.info("OpenClaw WhatsApp sent after gateway restart")
                    return True
            if self._is_ambiguous_delivery_error(output):
                self._last_delivery_outcome = 'uncertain'
            return self._set_last_error(
                "OpenClaw WhatsApp failed "
                f"({returncode}): {output}"
            )
        except FileNotFoundError:
            return self._set_last_error(f"OpenClaw CLI not found: {' '.join(openclaw_cmd)}")
        except Exception as e:
            self._last_delivery_outcome = 'uncertain'
            return self._set_last_error(f"OpenClaw WhatsApp send error: {e}")

    def send_openclaw_test(self, target: Optional[str] = None) -> bool:
        """Send a test WhatsApp message through OpenClaw."""
        return self.send_openclaw_whatsapp(
            "Trading Agent test notification via OpenClaw WhatsApp.",
            target=target,
        )

    def notify_trade_opened(
        self,
        symbol: str,
        side: str,
        quantity: int,
        price: float,
        horizon: str = "WEEK",
    ):
        body = (
            f"TRADE OPENED: {side.upper()} {quantity} x {symbol} @ ${price:.2f}\n"
            f"Horizon: {horizon}\n"
            f"Time: {datetime.now().strftime('%H:%M:%S')}"
        )
        self.send_openclaw_whatsapp(body)

    def notify_trade_closed(
        self,
        symbol: str,
        quantity: int,
        exit_price: float,
        pnl: float,
        reason: str,
    ):
        outcome = "PROFIT" if pnl >= 0 else "LOSS"
        body = (
            (
                f"TRADE CLOSED - {outcome}: {symbol} x{quantity} "
                f"@ ${exit_price:.2f}, P/L {_format_signed_dollars(pnl)}"
            )
            + "\n"
            f"Reason: {reason}\n"
            f"Time: {datetime.now().strftime('%H:%M:%S')}"
        )
        self.send_openclaw_whatsapp(body)

    def notify_signal(
        self,
        symbol: str,
        action: str,
        confidence: float,
        price: float,
        horizon: str = "WEEK",
    ):
        body = (
            f"SIGNAL: {action} {symbol}\n"
            f"Confidence: {confidence:.1f}%\n"
            f"Price: ${price:.2f}\n"
            f"Horizon: {horizon}\n"
            f"Time: {datetime.now().strftime('%H:%M:%S')}"
        )
        self.send_openclaw_whatsapp(body)

    def notify_risk_alert(self, message: str):
        body = f"RISK ALERT: {message}\nTime: {datetime.now().strftime('%H:%M:%S')}"
        self.send_openclaw_whatsapp(body)

    def notify_stop_loss(self, symbol: str, price: float, pnl: float):
        body = (
            f"STOP LOSS HIT: {symbol} @ ${price:.2f}, P/L {_format_signed_dollars(pnl)}\n"
            f"Time: {datetime.now().strftime('%H:%M:%S')}"
        )
        self.send_openclaw_whatsapp(body)

    def notify_take_profit(self, symbol: str, price: float, pnl: float):
        body = (
            f"TAKE PROFIT HIT: {symbol} @ ${price:.2f}, P/L {_format_signed_dollars(pnl)}\n"
            f"Time: {datetime.now().strftime('%H:%M:%S')}"
        )
        self.send_openclaw_whatsapp(body)
