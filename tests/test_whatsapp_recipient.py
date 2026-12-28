"""Recipient-policy checks are offline: no real CLI, subprocess, or sends."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import notifications
from scripts import configure_openclaw_symbol_council as configure_council
from whatsapp_recipient import normalize_e164, validate_single_recipient


OWNER = '+15555550123'
OTHER = '+15555550124'


class WhatsappRecipientTests(unittest.TestCase):
    def setUp(self):
        self.error_log = patch.object(notifications.logger, 'error')
        self.error_log.start()
        self.addCleanup(self.error_log.stop)

    def config(self, **changes):
        values = dict(
            OPENCLAW_ENABLED=True, OPENCLAW_WHATSAPP_TARGET=OWNER,
            OPENCLAW_ALLOWED_TARGETS=[OWNER], OPENCLAW_CHANNEL='whatsapp',
            OPENCLAW_CLI='openclaw', OPENCLAW_ACCOUNT='',
            OPENCLAW_TIMEOUT_SECONDS=45, OPENCLAW_HANDSHAKE_TIMEOUT_MS=30000,
            OPENCLAW_SEND_ATTEMPTS=1, OPENCLAW_AUTO_RESTART=False,
            OPENCLAW_RETRY_AMBIGUOUS_SENDS=False,
        )
        values.update(changes)
        return SimpleNamespace(**values)

    def service(self, **changes):
        with patch.object(notifications, 'Config', return_value=self.config(**changes)):
            return notifications.NotificationService()

    def assert_blocked_before_cli(self, service, target=None):
        with patch.object(service, '_resolve_openclaw_command_prefix') as resolve, \
             patch.object(notifications.subprocess, 'run') as run:
            self.assertFalse(service.send_openclaw_whatsapp('Offline policy check', target=target))
        resolve.assert_not_called()
        run.assert_not_called()
        self.assertTrue(service.get_last_error())
        self.assertNotIn(OWNER, service.get_last_error())
        self.assertNotIn(OTHER, service.get_last_error())

    def test_single_pinned_owner_is_the_only_cli_destination(self):
        service = self.service()
        with patch.object(service, '_resolve_openclaw_command_prefix', return_value=['mock-openclaw']), \
             patch.object(service, '_run_openclaw_command', return_value=SimpleNamespace(
                 returncode=0, stdout='', stderr='')) as command, \
             patch.object(notifications.subprocess, 'run') as run:
            self.assertTrue(service.send_openclaw_whatsapp('Offline preview'))
        args = command.call_args.args[0]
        self.assertEqual(args[args.index('--target') + 1], OWNER)
        self.assertEqual(args.count('--target'), 1)
        self.assertEqual(args[args.index('--message') + 1], 'Offline preview')
        run.assert_not_called()

    def test_canonical_format_is_sent_even_if_confirmation_has_outer_spaces(self):
        service = self.service(OPENCLAW_WHATSAPP_TARGET=' ' + OWNER + ' ',
                               OPENCLAW_ALLOWED_TARGETS=[' ' + OWNER + ' '])
        with patch.object(service, '_resolve_openclaw_command_prefix', return_value=['mock-openclaw']), \
             patch.object(service, '_run_openclaw_command', return_value=SimpleNamespace(
                 returncode=0, stdout='', stderr='')) as command:
            self.assertTrue(service.send_openclaw_whatsapp('Offline preview', target=' ' + OWNER + ' '))
        self.assertEqual(command.call_args.args[0][command.call_args.args[0].index('--target') + 1], OWNER)
        self.assertEqual(service.get_openclaw_target(), OWNER)

    def test_empty_or_mismatched_allowlist_never_means_unrestricted(self):
        for allowed in ([], (), None, '', OWNER, [OTHER]):
            with self.subTest(allowed=allowed):
                self.assert_blocked_before_cli(self.service(OPENCLAW_ALLOWED_TARGETS=allowed))

    def test_multiple_entries_even_duplicates_fail_closed(self):
        for allowed in ([OWNER, OTHER], [OWNER, OWNER], {OWNER, OTHER}, [OWNER, 'broadcast']):
            with self.subTest(allowed=allowed):
                self.assert_blocked_before_cli(self.service(OPENCLAW_ALLOWED_TARGETS=allowed))

    def test_missing_or_invalid_configured_owner_fails_closed(self):
        for value in (None, '', 'broadcast', '12345', '120363123456789012@g.us', 'status@broadcast'):
            with self.subTest(owner=value):
                self.assert_blocked_before_cli(self.service(OPENCLAW_WHATSAPP_TARGET=value,
                                                           OPENCLAW_ALLOWED_TARGETS=[value]))

    def test_arbitrary_explicit_recipient_is_blocked(self):
        self.assert_blocked_before_cli(self.service(), target=OTHER)

    def test_groups_broadcasts_contact_aliases_and_multiple_targets_are_blocked(self):
        values = ('all', 'everyone', 'contacts', 'all contacts', 'broadcast', 'broadcasts',
                  'group', 'groups', 'status@broadcast', '120363123456789012@g.us',
                  OWNER + '@s.whatsapp.net', OWNER + ',' + OTHER, OWNER + ';' + OTHER,
                  OWNER + ' ' + OTHER, OWNER + '\t' + OTHER, [OWNER, OTHER])
        for value in values:
            with self.subTest(target=value):
                self.assert_blocked_before_cli(self.service(), target=value)

    def test_controls_unicode_digits_and_malformed_numbers_are_rejected(self):
        values = ('\n' + OWNER, OWNER + '\r', OWNER + '\t', OWNER + '\x00',
                  OWNER + '\u2028', '+١٥٥٥٥٥٥٠١٢٣', '15555550123', '+05555550123',
                  '+1', '+1234567890123456', '+1-555-555-0123', '', ' ')
        for value in values:
            with self.subTest(target=value):
                self.assert_blocked_before_cli(self.service(), target=value)

    def test_runtime_setter_can_confirm_owner_but_cannot_redirect(self):
        service = self.service()
        self.assertTrue(service.set_openclaw_target(OWNER))
        self.assertTrue(service.set_openclaw_target(' ' + OWNER + ' '))
        for value in (OTHER, 'broadcast', None, '', OWNER + '\n'):
            with self.subTest(target=value):
                self.assertFalse(service.set_openclaw_target(value))
                self.assertEqual(service.get_openclaw_target(), OWNER)

    def test_mutable_legacy_fields_cannot_widen_or_change_the_pin(self):
        service = self.service()
        service._allowed_targets.add(OTHER)
        service._openclaw_target = OTHER
        self.assert_blocked_before_cli(service, target=OTHER)
        with patch.object(service, '_resolve_openclaw_command_prefix', return_value=['mock-openclaw']), \
             patch.object(service, '_run_openclaw_command', return_value=SimpleNamespace(
                 returncode=0, stdout='', stderr='')) as command:
            self.assertTrue(service.send_openclaw_whatsapp('Offline preview'))
        self.assertEqual(command.call_args.args[0][command.call_args.args[0].index('--target') + 1], OWNER)
        self.assertEqual(service.get_openclaw_target(), OWNER)

    def test_config_changes_require_a_new_service_instance(self):
        config = self.config()
        with patch.object(notifications, 'Config', return_value=config):
            previous = notifications.NotificationService()
            config.OPENCLAW_WHATSAPP_TARGET = OTHER
            config.OPENCLAW_ALLOWED_TARGETS[:] = [OTHER]
            self.assert_blocked_before_cli(previous, target=OTHER)
            current = notifications.NotificationService()
        self.assertEqual(previous.get_openclaw_target(), OWNER)
        self.assertEqual(current.get_openclaw_target(), OTHER)
        self.assertTrue(current._validate_openclaw_target(OTHER))
        self.assertFalse(current._validate_openclaw_target(OWNER))

    def test_non_whatsapp_channel_cannot_send(self):
        self.assert_blocked_before_cli(self.service(OPENCLAW_CHANNEL='telegram'))

    def test_all_public_notification_flows_share_the_guard(self):
        service = self.service(OPENCLAW_ALLOWED_TARGETS=[])
        actions = (
            lambda: service.send_openclaw_test(),
            lambda: service.notify_trade_opened('DEMO', 'BUY', 1, 100),
            lambda: service.notify_trade_closed('DEMO', 1, 101, 1, 'test'),
            lambda: service.notify_signal('DEMO', 'BUY', 60, 100),
            lambda: service.notify_risk_alert('test'),
            lambda: service.notify_stop_loss('DEMO', 95, -5),
            lambda: service.notify_take_profit('DEMO', 112.5, 12.5),
        )
        with patch.object(notifications.subprocess, 'run') as run:
            for action in actions:
                action()
        run.assert_not_called()

    def test_disabled_delivery_and_empty_body_never_resolve_cli(self):
        service = self.service(OPENCLAW_ENABLED=False)
        self.assert_blocked_before_cli(service)
        with patch.object(service, '_resolve_openclaw_command_prefix') as resolve:
            self.assertFalse(service.send_openclaw_whatsapp(''))
        resolve.assert_not_called()

    def test_shared_validator_is_reusable_without_a_notifier_or_cli(self):
        self.assertEqual(validate_single_recipient(OWNER, [OWNER]), OWNER)
        self.assertEqual(validate_single_recipient(OWNER, (OWNER,), OWNER), OWNER)
        self.assertEqual(normalize_e164(' ' + OWNER + ' '), OWNER)
        for allowed in ([], [OWNER, OWNER], [OTHER], 'broadcast'):
            with self.subTest(allowed=allowed), self.assertRaises(ValueError):
                validate_single_recipient(OWNER, allowed)


class WhatsappConfigurationTests(unittest.TestCase):
    def env(self, **changes):
        values = dict(OPENCLAW_WHATSAPP_TARGET=OWNER, OPENCLAW_ALLOWED_TARGETS=OWNER)
        values.update(changes)
        return values

    def test_script_preserves_plugins_and_limits_inbound_to_owner_without_groups(self):
        existing = ['other-service', 'whatsapp', 'another-plugin']
        with patch.object(configure_council, 'read_env', return_value=self.env()), \
             patch.object(configure_council.subprocess, 'run', return_value=SimpleNamespace(
                 stdout=json.dumps(existing))) as run, patch('builtins.print'):
            self.assertEqual(configure_council.main(['--apply']), 0)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(commands[0], ['openclaw', 'config', 'get', 'plugins.allow', '--json'])
        operations = {}
        for command in commands[1:]:
            self.assertEqual(command[:3], ['openclaw', 'config', 'set'])
            self.assertEqual(command[-1], '--strict-json')
            operations[command[3]] = json.loads(command[4])
        self.assertEqual(operations['plugins.allow'], existing + ['stock-council-router'])
        self.assertTrue(operations['plugins.entries.stock-council-router.hooks.allowConversationAccess'])
        for prefix in ('channels.whatsapp.accounts.default',):
            self.assertEqual(operations[prefix + '.dmPolicy'], 'allowlist')
            self.assertEqual(operations[prefix + '.allowFrom'], [OWNER])
            self.assertEqual(operations[prefix + '.groupPolicy'], 'disabled')
            self.assertEqual(operations[prefix + '.groupAllowFrom'], [])
            self.assertTrue(operations[prefix + '.selfChatMode'])
        self.assertNotIn('channels.whatsapp.dmPolicy', operations)
        self.assertNotIn('channels.whatsapp.selfChatMode', operations)
        self.assertEqual(operations['plugins.entries.stock-council-router.config.baseUrl'], 'http://127.0.0.1:5001')

    def test_invalid_owner_policies_cannot_even_read_or_mutate_live_config(self):
        invalid = (
            self.env(OPENCLAW_ALLOWED_TARGETS=''),
            {'OPENCLAW_WHATSAPP_TARGET': OWNER},
            self.env(OPENCLAW_ALLOWED_TARGETS=OTHER),
            self.env(OPENCLAW_ALLOWED_TARGETS=OWNER + ',' + OTHER),
            self.env(OPENCLAW_ALLOWED_TARGETS=OWNER + ',' + OWNER),
            self.env(OPENCLAW_ALLOWED_TARGETS='status@broadcast'),
            self.env(OPENCLAW_WHATSAPP_TARGET='', OPENCLAW_ALLOWED_TARGETS=OWNER),
        )
        for env in invalid:
            with self.subTest(env=env), \
                 patch.object(configure_council, 'read_env', return_value=env), \
                 patch.object(configure_council.subprocess, 'run') as run:
                with self.assertRaises(SystemExit):
                    configure_council.main([])
                run.assert_not_called()

    def test_unreadable_plugin_allowlist_prevents_all_mutations(self):
        invalid = ('not JSON', 'null', '{}', '[1]', '[""]')
        for stdout in invalid:
            with self.subTest(stdout=stdout), \
                 patch.object(configure_council, 'read_env', return_value=self.env()), \
                 patch.object(configure_council.subprocess, 'run', return_value=SimpleNamespace(stdout=stdout)) as run:
                with self.assertRaisesRegex(SystemExit, 'no configuration was changed'):
                    configure_council.main(['--apply'])
                self.assertEqual(run.call_count, 1)
                self.assertEqual(run.call_args.args[0][2], 'get')

    def test_failed_plugin_read_prevents_all_mutations(self):
        errors = (OSError('Offline test'), configure_council.subprocess.CalledProcessError(1, 'mock-openclaw'))
        for error in errors:
            with self.subTest(error=type(error).__name__), \
                 patch.object(configure_council, 'read_env', return_value=self.env()), \
                 patch.object(configure_council.subprocess, 'run', side_effect=error) as run:
                with self.assertRaisesRegex(SystemExit, 'no configuration was changed'):
                    configure_council.main(['--apply'])
                self.assertEqual(run.call_count, 1)
                self.assertEqual(run.call_args.args[0][2], 'get')


if __name__ == '__main__':
    unittest.main()
