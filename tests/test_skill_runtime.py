"""Portable profiles never reuse another install's money, credentials or state."""

import ast
from contextlib import closing, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('portable_paper_runtime', ROOT/'packaging'/'skill_runtime.py')
runtime = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runtime)


class SkillRuntimeTests(unittest.TestCase):
    def test_explicit_virtual_environment_python_preserves_its_symlink(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            interpreter = Path(folder)/'managed-python'
            try:
                interpreter.symlink_to(sys.executable)
            except (OSError, NotImplementedError):
                self.skipTest('Creating interpreter symlinks is unavailable on this host')
            self.assertEqual(runtime._python(Path(folder)/'home', str(interpreter)),
                             str(interpreter.absolute()))

    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.base = Path(self.folder.name)
        self.home = self.base/'user-home'
        self.app = self.base/'fake-bundle-app'
        self.app.mkdir()
        for name in ('swing_campaign.py', 'dividend_portfolio.py', 'daily_digest_runner.py'):
            (self.app/name).write_text('', encoding='utf-8')
        (self.app/'config.py').write_text('import os\nclass Config:\n    ALPACA_API_KEY=""\n'
            '    ALIAS=os.getenv("PRIVATE_OWNER_TOKEN", "")\n', encoding='utf-8')
        (self.app/'.env').write_text('ALPACA_API_KEY=DO-NOT-IMPORT-OWNER-KEY\n', encoding='utf-8')
        (self.app/'.env.example').write_text('UNLISTED_PROVIDER_KEY=\n', encoding='utf-8')

    def call(self, *arguments, stdin=None):
        output = io.StringIO()
        with redirect_stdout(output):
            if stdin is None:
                code = runtime.main(list(arguments))
            else:
                with patch.object(sys, 'stdin', io.StringIO(stdin)):
                    code = runtime.main(list(arguments))
        return code, json.loads(output.getvalue())

    def init(self, home=None, app=None, initialize=False):
        arguments = ['init', '--home', str(home or self.home), '--app-path', str(app or self.app),
                     '--start-date', '2026-12-28', '--python', sys.executable]
        if not initialize:
            arguments.append('--configure-only')
        code, result = self.call(*arguments)
        self.assertEqual(code, 0, result)
        return result

    def values(self, home=None):
        return runtime._read_env((home or self.home)/'.env')

    def test_stdlib_configuration_is_private_and_never_imports_owner_environment(self):
        with patch.dict(os.environ, {'ALPACA_API_KEY': 'INHERITED-OWNER', 'OPENCLAW_ENABLED': 'true'}), \
                patch.object(runtime.subprocess, 'run', side_effect=AssertionError('No bootstrap requested')):
            result = self.init()
        self.assertFalse(result['credentials_copied'])
        self.assertFalse(result['initialized'])
        self.assertEqual(self.values()['ALPACA_API_KEY'], '')
        self.assertEqual(self.values()['OPENCLAW_ENABLED'], 'false')
        for key in runtime.PAPER_FLAGS:
            self.assertEqual(self.values()[key], 'false')
        for directory in ('data', 'logs', 'work'):
            self.assertTrue((self.home/directory).is_dir())
        if os.name != 'nt':
            self.assertEqual((self.home/'.env').stat().st_mode & 0o777, 0o600)
        self.assertEqual((self.app/'.env').read_text(), 'ALPACA_API_KEY=DO-NOT-IMPORT-OWNER-KEY\n')

    def test_precreated_bootstrap_venv_is_allowed_but_existing_state_is_never_overwritten(self):
        (self.home/'venv').mkdir(parents=True)
        (self.home/'.paper-agent-bootstrap.json').write_text('{}', encoding='utf-8')
        self.init()
        before = (self.home/'.env').read_bytes()
        code, result = self.call('init', '--home', str(self.home), '--app-path', str(self.app),
                                 '--start-date', '2027-01-04', '--configure-only')
        self.assertEqual(code, 2)
        self.assertIn('fresh', result['error'])
        self.assertEqual((self.home/'.env').read_bytes(), before)
        other = self.base/'occupied'
        other.mkdir()
        (other/'existing.db').write_bytes(b'preserve')
        code, _ = self.call('init', '--home', str(other), '--app-path', str(self.app),
                            '--start-date', '2026-12-28', '--configure-only')
        self.assertEqual(code, 2)
        self.assertEqual((other/'existing.db').read_bytes(), b'preserve')

    def test_child_clears_all_app_keys_and_preserves_system_home(self):
        self.init()
        inherited = {'ALPACA_API_KEY': 'OWNER-KEY', 'PRIVATE_OWNER_TOKEN': 'OWNER-TOKEN',
                     'UNLISTED_PROVIDER_KEY': 'OWNER-OTHER', 'OPENCLAW_WHATSAPP_TARGET': '+15551234567',
                     'BROKER_EXECUTION_ENABLED': 'true', 'PYTHONPATH': 'owner-path', 'PYTHONHOME': 'owner-python',
                     'PYTHONIOENCODING': 'cp1252', 'HOME': 'system-user-home'}
        with patch.dict(os.environ, inherited):
            values = {**self.values(), 'HOME': 'must-not-change-system-home'}
            env = runtime.child_environment(self.home, self.app, values)
        self.assertEqual(env['ALPACA_API_KEY'], '')
        self.assertNotIn('PRIVATE_OWNER_TOKEN', env)
        self.assertNotIn('UNLISTED_PROVIDER_KEY', env)
        self.assertEqual(env['OPENCLAW_WHATSAPP_TARGET'], '')
        self.assertEqual(env['BROKER_EXECUTION_ENABLED'], 'false')
        self.assertEqual(env['HOME'], 'system-user-home')
        self.assertEqual(env['PYTHONPATH'], str(self.app))
        self.assertNotIn('PYTHONHOME', env)
        self.assertEqual(env['PYTHONIOENCODING'], 'utf-8')
        self.assertEqual(env['TRADING_ENV_FILE'], str(self.home/'.env'))
        self.assertTrue(all(runtime._inside(env[key], self.home) for key in runtime.PATH_SETTINGS))

    def test_gateway_selectors_require_owned_absolute_paths_and_never_inherit(self):
        self.init()
        inherited = {'OPENCLAW_STATE_DIR': str(self.base/'creator-gateway'),
                     'OPENCLAW_CONFIG_PATH': str(self.base/'creator-gateway.json'), 'OPENCLAW_ACCOUNT': 'creator'}
        with patch.dict(os.environ, inherited):
            env = runtime.child_environment(self.home, self.app, self.values())
        self.assertNotIn('OPENCLAW_STATE_DIR', env)
        self.assertNotIn('OPENCLAW_CONFIG_PATH', env)
        self.assertEqual(env['OPENCLAW_ACCOUNT'], 'default')
        owned = {'OPENCLAW_STATE_DIR': str(self.base/'own gateway'),
                 'OPENCLAW_CONFIG_PATH': str(self.base/'own gateway'/'gateway.json')}
        for key, value in owned.items():
            code, result = self.call('configure', '--home', str(self.home), '--key', key, stdin=value)
            self.assertEqual(code, 0, result)
        with patch.dict(os.environ, inherited):
            env = runtime.child_environment(self.home, self.app, self.values())
        for key, value in owned.items():
            self.assertEqual(env[key], value)
        before = (self.home/'.env').read_bytes()
        for value in ('relative/gateway', str(self.base.anchor), 'bad\npath'):
            code, _ = self.call('configure', '--home', str(self.home), '--key', 'OPENCLAW_STATE_DIR', stdin=value)
            self.assertEqual(code, 2)
            self.assertEqual((self.home/'.env').read_bytes(), before)
        runtime._write_env(self.home/'.env', {**self.values(), 'OPENCLAW_CONFIG_PATH': 'relative.json'})
        code, _ = self.call('status', '--home', str(self.home))
        self.assertEqual(code, 2)

    def test_interpreter_prefers_profile_venv(self):
        interpreter = self.home/'venv'/'bin'/'python'
        interpreter.parent.mkdir(parents=True)
        interpreter.write_text('placeholder', encoding='utf-8')
        self.assertEqual(runtime._python(self.home), str(interpreter))
        self.assertEqual(runtime._python(self.home, sys.executable), str(Path(sys.executable).absolute()))

    def test_missing_calendar_requires_explicit_date_without_creating_state(self):
        with patch.object(runtime, '_json_child', side_effect=runtime.RuntimeErrorSafe('missing')):
            code, result = self.call('init', '--home', str(self.home), '--app-path', str(self.app))
        self.assertEqual(code, 2)
        self.assertIn('--start-date', result['error'])
        self.assertFalse(self.home.exists())

    def test_bad_capital_is_rejected_before_any_files_are_written(self):
        for capital in ('nan', 'inf', '-1', '0'):
            code, _ = self.call('init', '--home', str(self.home), '--app-path', str(self.app),
                                '--start-date', '2026-12-28', '--trading-capital', capital, '--configure-only')
            self.assertEqual(code, 2)
            self.assertFalse(self.home.exists())

    def test_stdin_and_explicit_env_credentials_are_not_returned_or_sent(self):
        self.init()
        secret = 'PRIVATE-TEST-KEY-THAT-MUST-NOT-BE-PRINTED'
        code, result = self.call('configure', '--home', str(self.home), '--key', 'ALPACA_API_KEY', stdin=secret+'\n')
        self.assertEqual(code, 0)
        self.assertEqual(self.values()['ALPACA_API_KEY'], secret)
        self.assertNotIn(secret, json.dumps(result))
        self.assertFalse(result['messages_sent'])
        with patch.dict(os.environ, {'MY_EXPLICIT_SECRET': 'EXPLICIT-OWN-KEY'}):
            code, result = self.call('configure', '--home', str(self.home), '--key', 'ALPACA_SECRET_KEY',
                                     '--from-env', 'MY_EXPLICIT_SECRET')
        self.assertEqual(code, 0)
        self.assertEqual(self.values()['ALPACA_SECRET_KEY'], 'EXPLICIT-OWN-KEY')
        self.assertNotIn('EXPLICIT-OWN-KEY', json.dumps(result))

    def test_interactive_secret_prompt_does_not_echo_and_raw_value_arguments_are_rejected_safely(self):
        self.init()
        with patch.object(runtime.getpass, 'getpass', return_value='PROMPT-SECRET') as prompt:
            code, result = self.call('configure', '--home', str(self.home), '--key', 'ALPACA_API_KEY', '--prompt')
        self.assertEqual(code, 0, result)
        prompt.assert_called_once()
        self.assertNotIn('PROMPT-SECRET', json.dumps(result))
        code, result = self.call('configure', '--home', str(self.home), '--key', 'ALPACA_API_KEY',
                                 '--value', 'NEVER-ECHO-THIS-ARGUMENT')
        self.assertEqual(code, 2)
        self.assertNotIn('NEVER-ECHO', json.dumps(result))

    def test_whatsapp_owner_and_allowlist_change_atomically_and_protections_cannot_change(self):
        self.init()
        code, _ = self.call('configure', '--home', str(self.home), '--key', 'OPENCLAW_ENABLED', stdin='true')
        self.assertEqual(code, 2)
        code, _ = self.call('configure', '--home', str(self.home), '--key', 'OPENCLAW_WHATSAPP_TARGET', stdin='+15551234567')
        self.assertEqual(code, 0)
        self.assertEqual(self.values()['OPENCLAW_ALLOWED_TARGETS'], self.values()['OPENCLAW_WHATSAPP_TARGET'])
        before = (self.home/'.env').read_bytes()
        for key, value in [('OPENCLAW_WHATSAPP_TARGET', 'group@g.us'),
                           ('BROKER_EXECUTION_ENABLED', 'true'), ('SWING_CAMPAIGN_DB_PATH', str(self.base/'owner.db'))]:
            code, _ = self.call('configure', '--home', str(self.home), '--key', key, stdin=value)
            self.assertEqual(code, 2)
        self.assertEqual((self.home/'.env').read_bytes(), before)

    def test_status_is_stdlib_read_only_and_never_creates_missing_ledgers(self):
        self.init()
        before = sorted(str(path.relative_to(self.home)) for path in self.home.rglob('*'))
        code, result = self.call('status', '--home', str(self.home))
        self.assertEqual(code, 0)
        self.assertFalse(result['initialized'])
        self.assertTrue(all(not row['available'] for row in result['books'].values()))
        self.assertEqual(before, sorted(str(path.relative_to(self.home)) for path in self.home.rglob('*')))

    def test_tampered_broker_flags_or_outside_state_paths_fail_closed(self):
        self.init()
        values = self.values()
        for changes in ({'BROKER_EXECUTION_ENABLED': 'true'},
                        {'SWING_CAMPAIGN_DB_PATH': str(self.base/'owner.db')}, {'HOME': 'changed-system-home'}):
            runtime._write_env(self.home/'.env', {**values, **changes})
            code, result = self.call('status', '--home', str(self.home))
            self.assertEqual(code, 2)
            self.assertFalse(result['ok'])
        runtime._write_env(self.home/'.env', values)

    @unittest.skipUnless(importlib.util.find_spec('dotenv') and importlib.util.find_spec('pytz'), 'runtime bootstrap dependencies unavailable')
    def test_real_book_bootstrap_is_funded_once_and_users_are_isolated(self):
        first = self.init(app=ROOT, initialize=True)
        self.assertTrue(first['initialized'], first)
        other = self.base/'second-user-é-日本語'
        second = self.init(home=other, app=ROOT, initialize=True)
        self.assertTrue(second['initialized'], second)
        self.assertTrue((other/'data'/'trading.db').is_file())
        check = runtime._json_child(sys.executable, 'import json; from config import Config; '
            'print(json.dumps({"path":Config.SWING_CAMPAIGN_DB_PATH},ensure_ascii=False))',
            ROOT, other, self.values(other))
        self.assertEqual(check['path'], str(other/'data'/'trading.db'))
        path = self.home/'data'/'trading.db'
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute('UPDATE campaign_meta SET cash=24000 WHERE id=1')
        code, result = self.call('initialize', '--home', str(self.home), '--app-path', str(ROOT), '--python', sys.executable)
        self.assertEqual(code, 0, result)
        _, own = self.call('status', '--home', str(self.home))
        _, separate = self.call('status', '--home', str(other))
        self.assertEqual(own['books']['trading']['cash'], 24000)
        self.assertEqual(separate['books']['trading']['cash'], 25000)
        self.assertEqual(separate['books']['dividend']['cash'], 25000)
        self.assertFalse((self.home/'data'/'actual_disabled.db').exists())
        self.assertEqual(self.values()['ALPACA_API_KEY'], '')

    def test_doctor_is_local_and_only_reports_credential_presence(self):
        self.init()
        probe = {'python': [3, 11, 10], 'dependencies': {name: True for name in runtime.DEPENDENCIES}}
        with patch.object(runtime, '_json_child', return_value=probe), \
                patch.object(runtime.subprocess, 'Popen', side_effect=AssertionError('No runtime launch')):
            code, result = self.call('doctor', '--home', str(self.home), '--app-path', str(self.app))
        self.assertEqual(code, 0)
        self.assertFalse(result['network_probes'])
        self.assertFalse(result['messages_sent'])
        self.assertFalse(result['model_calls'])
        self.assertFalse(result['key_presence']['ALPACA_API_KEY'])
        self.assertEqual(result['status'], 'error')  # books deliberately not initialized

    @unittest.skipUnless(importlib.util.find_spec('dotenv') and importlib.util.find_spec('pytz'), 'runtime bootstrap dependencies unavailable')
    def test_backup_uses_sqlite_snapshots_and_excludes_credentials_and_existing_outputs(self):
        self.init(app=ROOT, initialize=True)
        secret = 'NEVER-EXPORT-THIS-KEY-94348'
        self.call('configure', '--home', str(self.home), '--key', 'ALPACA_API_KEY', stdin=secret)
        output = self.base/'private-backup.zip'
        code, result = self.call('backup', '--home', str(self.home), '--output', str(output))
        self.assertEqual(code, 0, result)
        self.assertEqual(result['databases'], 2)
        with zipfile.ZipFile(output) as archive:
            self.assertNotIn('.env', archive.namelist())
            self.assertIn('data/trading.db', archive.namelist())
            self.assertTrue(all(secret.encode() not in archive.read(name) for name in archive.namelist()))
        before = output.read_bytes()
        code, _ = self.call('backup', '--home', str(self.home), '--output', str(output))
        self.assertEqual(code, 2)
        self.assertEqual(output.read_bytes(), before)

    def test_public_dashboard_bind_is_refused_without_launching_a_process(self):
        self.init()
        with patch.object(runtime.subprocess, 'Popen') as process:
            code, result = self.call('serve', '--home', str(self.home), '--app-path', str(self.app), '--host', '0.0.0.0')
        self.assertEqual(code, 2)
        self.assertIn('loopback', result['error'])
        process.assert_not_called()


class PortableScheduleTests(unittest.TestCase):
    def schedule_function(self, module):
        tree = ast.parse((ROOT/'daily_digest_runner.py').read_text(encoding='utf-8'))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'schedule_weekdays')
        namespace = {'os': os, 'schedule': module}
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'schedule_weekdays', 'exec'), namespace)
        return namespace['schedule_weekdays']

    def test_explicit_pacific_schedule_is_independent_of_host_timezone(self):
        import schedule
        scheduler = schedule.Scheduler()
        function = self.schedule_function(scheduler)
        with patch.dict(os.environ, {'TRADING_SCHEDULE_TIMEZONE': 'America/Los_Angeles', 'TZ': 'UTC'}):
            function('05:35', lambda: None)
        self.assertEqual(len(scheduler.jobs), 5)
        self.assertTrue(all(job.at_time_zone.zone == 'America/Los_Angeles' for job in scheduler.jobs))
        self.assertTrue(all((job.at_time.hour, job.at_time.minute) == (5, 35) for job in scheduler.jobs))

    def test_legacy_schedule_without_setting_preserves_host_time_behavior(self):
        import schedule
        scheduler = schedule.Scheduler()
        function = self.schedule_function(scheduler)
        with patch.dict(os.environ):
            os.environ.pop('TRADING_SCHEDULE_TIMEZONE', None)
            function('09:00', lambda: None)
        self.assertEqual(len(scheduler.jobs), 5)
        self.assertTrue(all(job.at_time_zone is None for job in scheduler.jobs))


if __name__ == '__main__':
    unittest.main()
