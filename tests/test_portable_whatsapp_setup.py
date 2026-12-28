"""Portable setup tests never invoke a real CLI or mutate a gateway."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import configure_openclaw_symbol_council as setup


OWNER = '+15555550123'


class PortableWhatsappSetupTests(unittest.TestCase):
    def env(self, **changes):
        return {'OPENCLAW_WHATSAPP_TARGET': OWNER, 'OPENCLAW_ALLOWED_TARGETS': OWNER,
                'ALPACA_SECRET_KEY': 'test-secret-never-display', **changes}

    def test_default_and_explicit_dry_run_only_read_config_and_redact_recipient(self):
        for argv in ([], ['--dry-run']):
            with self.subTest(argv=argv), patch.object(setup, 'read_env', return_value=self.env()), \
                    patch.object(setup.subprocess, 'run', return_value=SimpleNamespace(stdout='["other-plugin"]')) as run, \
                    patch('builtins.print') as output:
                self.assertEqual(setup.main(argv), 0)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0][2], 'get')
            plan = json.loads(output.call_args_list[0].args[0])
            self.assertEqual(plan['mode'], 'dry-run')
            self.assertEqual(plan['operations']['channels.whatsapp.accounts.default.allowFrom'], ['<configured-owner>'])
            rendered = str(output.call_args_list)
            self.assertNotIn(OWNER, rendered)
            self.assertNotIn('test-secret-never-display', rendered)

    @staticmethod
    def unset_error(**changes):
        payload = {'ok': False, 'error': {'type': 'cli_error', 'message':
                   'Config path is valid but unset: plugins.allow. The runtime default applies until you set an authored value.'}}
        payload.update(changes)
        return setup.subprocess.CalledProcessError(1, 'mock-openclaw', output=json.dumps(payload))

    def test_unset_and_empty_plugin_policies_are_distinct_and_neither_is_restricted(self):
        for state in ('unset', 'empty'):
            with self.subTest(state=state):
                def command(argv, **kwargs):
                    if argv[2] == 'get':
                        if state == 'unset':
                            raise self.unset_error()
                        return SimpleNamespace(stdout='[]')
                    return SimpleNamespace(stdout='')
                with patch.object(setup.subprocess, 'run', side_effect=command):
                    allowed = setup.read_allowed_plugins()
                self.assertIsNone(allowed) if state == 'unset' else self.assertEqual(allowed, [])
                with patch.object(setup, 'read_env', return_value=self.env()), \
                        patch.object(setup.subprocess, 'run', side_effect=command) as run, \
                        patch('builtins.print') as output:
                    self.assertEqual(setup.main(['--apply']), 0)
                writes = {call.args[0][3]: json.loads(call.args[0][4]) for call in run.call_args_list[1:]}
                self.assertNotIn('plugins.allow', writes)
                self.assertEqual(writes['channels.whatsapp.accounts.default.allowFrom'], [OWNER])
                self.assertEqual(writes['channels.whatsapp.accounts.default.groupPolicy'], 'disabled')
                self.assertTrue(writes['plugins.entries.stock-council-router.enabled'])
                plan = json.loads(output.call_args_list[0].args[0])
                self.assertEqual(plan['existing_plugin_allow_policy'], state+'-unrestricted')
                self.assertNotIn('plugins.allow', plan['operations'])

    def test_valid_unset_dry_run_has_no_writes(self):
        with patch.object(setup, 'read_env', return_value=self.env()), \
                patch.object(setup.subprocess, 'run', side_effect=self.unset_error()) as run, \
                patch('builtins.print') as output:
            self.assertEqual(setup.main([]), 0)
        self.assertEqual(run.call_count, 1)
        self.assertNotIn('plugins.allow', json.loads(output.call_args_list[0].args[0])['operations'])

    def test_inherited_gateway_selectors_cannot_misroute_reads_or_writes(self):
        inherited = {'OPENCLAW_STATE_DIR': 'inherited-private-home', 'OPENCLAW_CONFIG_PATH': 'inherited-private-config',
                     'PATH': 'test-search-path', 'OPENCLAW_TRANSPORT_SETTING': 'preserved'}
        with patch.dict(os.environ, inherited, clear=True), \
                patch.object(setup, 'read_env', return_value=self.env()), \
                patch.object(setup.subprocess, 'run', return_value=SimpleNamespace(stdout='[]')) as run, \
                patch('builtins.print') as output:
            self.assertEqual(setup.main(['--apply']), 0)
        self.assertGreater(run.call_count, 1)
        selected = run.call_args_list[0].kwargs['env']
        for call in run.call_args_list:
            self.assertIs(call.kwargs['env'], selected)
            self.assertNotIn('OPENCLAW_STATE_DIR', call.kwargs['env'])
            self.assertNotIn('OPENCLAW_CONFIG_PATH', call.kwargs['env'])
            self.assertEqual(call.kwargs['env']['PATH'], 'test-search-path')
            self.assertEqual(call.kwargs['env']['OPENCLAW_TRANSPORT_SETTING'], 'preserved')
        self.assertEqual(json.loads(output.call_args_list[0].args[0])['gateway_profile'],
                         {'state_dir_configured': False, 'config_path_configured': False, 'uses_default_profile': True})

    def test_explicit_recipient_gateway_selectors_are_shared_by_every_config_operation(self):
        with TemporaryDirectory() as folder:
            state = str(Path(folder)/'recipient-gateway')
            config = str(Path(folder)/'recipient-config.json')
            authored = self.env(OPENCLAW_STATE_DIR=state, OPENCLAW_CONFIG_PATH=config)
            with patch.dict(os.environ, {'OPENCLAW_STATE_DIR': 'inherited'}, clear=True), \
                    patch.object(setup, 'read_env', return_value=authored), \
                    patch.object(setup.subprocess, 'run', return_value=SimpleNamespace(stdout='[]')) as run, \
                    patch('builtins.print') as output:
                setup.main(['--apply'])
            for call in run.call_args_list:
                self.assertEqual(call.kwargs['env']['OPENCLAW_STATE_DIR'], state)
                self.assertEqual(call.kwargs['env']['OPENCLAW_CONFIG_PATH'], config)
            plan = json.loads(output.call_args_list[0].args[0])
            self.assertEqual(plan['gateway_profile'],
                             {'state_dir_configured': True, 'config_path_configured': True, 'uses_default_profile': False})
            self.assertNotIn(state, str(output.call_args_list))
            self.assertNotIn(config, str(output.call_args_list))

    def test_json_quoted_native_and_unicode_gateway_paths_round_trip_exactly(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            state = str(root/'Gateway café 你好')
            config = str(root/'settings café 你好.json')
            secret = 'private-test-value-never-echo'
            for ensure_ascii in (True, False):
                with self.subTest(ensure_ascii=ensure_ascii):
                    values = self.env(OPENCLAW_STATE_DIR=state, OPENCLAW_CONFIG_PATH=config, ALPACA_SECRET_KEY=secret)
                    env_file = root/'profile.env'
                    env_file.write_text('\n'.join(key+'='+json.dumps(value, ensure_ascii=ensure_ascii)
                                                  for key, value in values.items())+'\n', encoding='utf-8')
                    decoded = setup.read_env(env_file)
                    self.assertEqual(decoded['OPENCLAW_STATE_DIR'], state)
                    self.assertEqual(decoded['OPENCLAW_CONFIG_PATH'], config)
                    with patch.object(setup.subprocess, 'run', return_value=SimpleNamespace(stdout='[]')) as run, \
                            patch('builtins.print') as output:
                        setup.main(['--app-root', str(root), '--env-file', str(env_file), '--apply'])
                    for call in run.call_args_list:
                        self.assertEqual(call.kwargs['env']['OPENCLAW_STATE_DIR'], state)
                        self.assertEqual(call.kwargs['env']['OPENCLAW_CONFIG_PATH'], config)
                    self.assertNotIn(secret, str(output.call_args_list))
                    self.assertNotIn(OWNER, str(output.call_args_list))

    def test_legacy_unquoted_single_quoted_and_literal_windows_paths_remain_strings(self):
        with TemporaryDirectory() as folder:
            env_file = Path(folder)/'legacy.env'
            env_file.write_text('PLAIN=value\nDOUBLE="simple value"\nSINGLE=\'simple value\'\n'
                                + r'WINDOWS="C:\Users\portable\Gateway"'+'\n', encoding='utf-8')
            values = setup.read_env(env_file)
        self.assertEqual(values, {'PLAIN': 'value', 'DOUBLE': 'simple value', 'SINGLE': 'simple value',
                                  'WINDOWS': r'C:\Users\portable\Gateway'})

    def test_multiline_or_control_values_and_non_string_selector_literals_cannot_reach_cli(self):
        with TemporaryDirectory() as folder:
            env_file = Path(folder)/'invalid.env'
            cases = ['"first\nsecond"', json.dumps('path\nsecond'), json.dumps('path\tsecond'),
                     json.dumps('path\x00second'), '{"path":"profile"}', '["profile"]', 'null']
            for value in cases:
                with self.subTest(value=repr(value)):
                    env_file.write_text('OPENCLAW_WHATSAPP_TARGET='+OWNER+'\nOPENCLAW_ALLOWED_TARGETS='+OWNER
                                        +'\nOPENCLAW_STATE_DIR='+value+'\n', encoding='utf-8')
                    with patch.object(setup.subprocess, 'run') as run:
                        with self.assertRaises(SystemExit):
                            setup.main(['--env-file', str(env_file), '--apply'])
                    run.assert_not_called()

    def test_invalid_gateway_selectors_fail_before_live_config_is_read(self):
        for key in setup.GATEWAY_SELECTORS:
            for value in ('relative/profile', '~/profile', '\n', 'profile\nother', 'invalid\x00path'):
                with self.subTest(key=key, value=repr(value)), \
                        patch.object(setup, 'read_env', return_value=self.env(**{key: value})), \
                        patch.object(setup.subprocess, 'run') as run:
                    with self.assertRaisesRegex(SystemExit, 'absolute single-line path'):
                        setup.main(['--apply'])
                    run.assert_not_called()

    def test_only_exact_structured_valid_unset_key_on_exit_one_is_accepted(self):
        valid = json.loads(self.unset_error().output)
        failures = [
            setup.subprocess.CalledProcessError(1, 'mock', output='Config path is valid but unset: plugins.allow.'),
            setup.subprocess.CalledProcessError(1, 'mock', output='[]'),
            setup.subprocess.CalledProcessError(1, 'mock', output='', stderr=json.dumps(valid)),
            setup.subprocess.CalledProcessError(2, 'mock', output=json.dumps(valid)),
            self.unset_error(ok=True),
            self.unset_error(error='Config path is valid but unset: plugins.allow.'),
            self.unset_error(error={'type': 'cli_error', 'message': 'Unknown config path: plugins.allow.'}),
            self.unset_error(error={'type': 'cli_error', 'message': 'Config path is valid but unset: plugins.other.'}),
            self.unset_error(error={'type': 'cli_error', 'message': 'Config path is valid but unset: plugins.allow.bad.'}),
            self.unset_error(error={'type': 'transport_error', 'message': valid['error']['message']}),
            setup.subprocess.TimeoutExpired('mock', 30),
        ]
        for index, failure in enumerate(failures):
            with self.subTest(case=index), patch.object(setup, 'read_env', return_value=self.env()), \
                    patch.object(setup.subprocess, 'run', side_effect=failure) as run:
                with self.assertRaisesRegex(SystemExit, 'no configuration was changed'):
                    setup.main(['--apply'])
                self.assertEqual(run.call_count, 1)

    def test_relocated_app_and_recipient_environment_are_resolved_without_mutations(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(setup, 'read_env', return_value=self.env()) as read, \
                    patch.object(setup.subprocess, 'run', return_value=SimpleNamespace(stdout='[]')) as run, \
                    patch('builtins.print') as output:
                setup.main(['--app-root', str(root), '--env-file', 'private/settings.env', '--base-url', 'http://[::1]:5020/'])
            read.assert_called_once_with((root/'private/settings.env').resolve())
            self.assertEqual(run.call_count, 1)
            plan = json.loads(output.call_args_list[0].args[0])
            self.assertEqual(plan['operations']['plugins.entries.stock-council-router.config.baseUrl'], 'http://[::1]:5020')

    def test_explicit_apply_changes_only_own_plugin_and_selected_account_preserving_other_plugins(self):
        original = ['whatsapp', 'another-plugin']
        with patch.object(setup, 'read_env', return_value=self.env(OPENCLAW_ACCOUNT='personal-two')), \
                patch.object(setup.subprocess, 'run', return_value=SimpleNamespace(stdout=json.dumps(original))) as run, \
                patch('builtins.print'):
            setup.main(['--apply', '--base-url', 'http://localhost:5020'])
        writes = {call.args[0][3]: json.loads(call.args[0][4]) for call in run.call_args_list[1:]}
        self.assertEqual(writes['plugins.allow'], original+['stock-council-router'])
        self.assertEqual(writes['channels.whatsapp.accounts.personal-two.allowFrom'], [OWNER])
        self.assertEqual(writes['channels.whatsapp.accounts.personal-two.groupPolicy'], 'disabled')
        self.assertTrue(all(key == 'plugins.allow' or key.startswith('plugins.entries.stock-council-router.')
                            or key.startswith('channels.whatsapp.accounts.personal-two.') for key in writes))
        self.assertFalse(any('heartbeat' in key or 'auth' in key or key.startswith('agents.') for key in writes))
        self.assertFalse(any(key.startswith('channels.whatsapp.accounts.default.') for key in writes))

    def test_invalid_base_urls_and_account_paths_fail_before_any_live_config_reads(self):
        invalid_urls = ['https://localhost:5001', 'http://example.com:5001', 'http://127.1:5001',
                        'http://user:secret@localhost:5001', 'http://localhost:5001/path',
                        'http://localhost:5001?secret=1', 'http://localhost:5001#fragment',
                        'http://localhost:0', 'http://localhost:65536', 'http://localhost:Infinity',
                        'http://localhost:NaN', 'http://localhost:', 'http://localhost:5001/\n']
        for url in invalid_urls:
            with self.subTest(url=url), patch.object(setup, 'read_env', return_value=self.env()), \
                    patch.object(setup.subprocess, 'run') as run:
                with self.assertRaises(SystemExit):
                    setup.main(['--apply', '--base-url', url])
                run.assert_not_called()
        with patch.object(setup, 'read_env', return_value=self.env(OPENCLAW_ACCOUNT='default.auth.token')), \
                patch.object(setup.subprocess, 'run') as run:
            with self.assertRaises(SystemExit):
                setup.main(['--apply'])
            run.assert_not_called()

    def test_valid_loopback_origins_normalize_consistently(self):
        for raw, normalized in [('http://localhost:80/', 'http://localhost'),
                                ('http://127.0.0.1:5001/', 'http://127.0.0.1:5001'),
                                ('http://[::1]:65535', 'http://[::1]:65535')]:
            self.assertEqual(setup.validate_base_url(raw), normalized)

    def test_apply_failure_does_not_print_recipient_from_subprocess_exception(self):
        failure = setup.subprocess.CalledProcessError(1, ['openclaw', 'config', 'set', 'allowFrom', OWNER],
                                                      stderr='test-secret-never-display')
        with patch.object(setup, 'read_env', return_value=self.env()), \
                patch.object(setup.subprocess, 'run', side_effect=[SimpleNamespace(stdout='[]'), failure]), \
                patch('builtins.print') as output:
            with self.assertRaisesRegex(SystemExit, 'earlier displayed operations may already be applied') as caught:
                setup.main(['--apply'])
        self.assertNotIn(OWNER, str(caught.exception)+str(output.call_args_list))
        self.assertNotIn('test-secret-never-display', str(caught.exception)+str(output.call_args_list))


if __name__ == '__main__':
    unittest.main()
