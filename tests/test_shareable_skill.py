"""Release builds use only source allowlists, never personal runtime state."""

import hashlib
import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from scripts import build_shareable_skill as builder


class ShareableSkillTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)/'source'
        self.output = Path(self.folder.name)/'release.zip'
        for name in builder.source_map():
            path = self.root/name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix == '.py':
                path.write_text('pass\n', encoding='utf-8')
            elif path.suffix == '.json':
                path.write_text('{}\n', encoding='utf-8')
            else:
                path.write_text('Portable source\n', encoding='utf-8')
        (self.root/'app.py').write_text('import requests\n', encoding='utf-8')
        (self.root/'packaging/requirements.txt').write_text('requests==2.31.0\npandas==2.1.4\n', encoding='utf-8')
        self.tracked = set(builder.ROOT_MODULES+builder.APP_ASSETS)
        metadata = patch.object(builder, '_git_metadata', side_effect=lambda _: ('a'*40, self.tracked, True))
        metadata.start()
        self.addCleanup(metadata.stop)

    def build(self, **kwargs):
        return builder.build_package(self.root, self.output, **kwargs)

    def test_zip_and_folder_have_complete_hashed_manifest_and_reproducible_metadata(self):
        result = self.build()
        second = builder.build_package(self.root, self.output.with_name('second.zip'))
        self.assertEqual(self.output.read_bytes(), Path(second['zip']).read_bytes())
        with zipfile.ZipFile(self.output) as archive:
            names = archive.namelist()
            self.assertTrue(all(name.startswith('paper-stock-council/') and '\\' not in name for name in names))
            self.assertTrue(all(info.date_time == builder.ZIP_DATE for info in archive.infolist()))
            manifest = json.loads(archive.read('paper-stock-council/manifest.json'))
            self.assertEqual(manifest['version'], builder.DEFAULT_VERSION)
            self.assertEqual(manifest['source_commit'], 'a'*40)
            self.assertTrue(manifest['source_dirty'])
            self.assertEqual({row['path'] for row in manifest['files']},
                             {name.removeprefix('paper-stock-council/') for name in names}-{'manifest.json'})
            for entry in manifest['files']:
                data = archive.read('paper-stock-council/'+entry['path'])
                self.assertEqual(entry['sha256'], hashlib.sha256(data).hexdigest())
                self.assertEqual(entry['bytes'], len(data))
                self.assertEqual((Path(result['folder'])/entry['path']).read_bytes(), data)
        self.assertIn(hashlib.sha256(self.output.read_bytes()).hexdigest(), Path(result['checksum']).read_text())
        self.assertEqual(Path(result['manifest']).read_bytes(), (Path(result['folder'])/'manifest.json').read_bytes())
        self.assertIn(hashlib.sha256(Path(result['manifest']).read_bytes()).hexdigest(), Path(result['manifest_checksum']).read_text())

    def test_source_runtime_state_and_unexpected_untracked_files_are_never_copied(self):
        private = ['.env', '.env.production', 'trading_data.db', 'logs/private.log',
                   '.ssh/id_rsa', 'private_extra.py', 'skills/paper-stock-council/private-notes.txt']
        for name in private:
            path = self.root/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('DO NOT PACKAGE\n', encoding='utf-8')
        authored = {name: (self.root/'skills/paper-stock-council'/name).read_bytes() for name in builder.SKILL_DOCS}
        result = self.build()
        with zipfile.ZipFile(self.output) as archive:
            self.assertTrue(all(b'DO NOT PACKAGE' not in archive.read(name) for name in archive.namelist()))
            self.assertNotIn('paper-stock-council/assets/app/openclaw/skills/stock-council/SKILL.md', archive.namelist())
        self.assertFalse((self.root/'skills/paper-stock-council/assets').exists())
        self.assertEqual(authored, {name: (self.root/'skills/paper-stock-council'/name).read_bytes() for name in builder.SKILL_DOCS})
        self.assertEqual(result['files'], len(builder.source_map())+1)

    def test_missing_bootstrap_or_untracked_required_app_source_fails_before_output(self):
        (self.root/'packaging/bootstrap.py').unlink()
        with self.assertRaisesRegex(builder.BuildError, 'missing'):
            self.build()
        self.assertFalse(self.output.exists())
        (self.root/'packaging/bootstrap.py').write_text('pass\n')
        self.tracked.remove('data_provider.py')
        with self.assertRaisesRegex(builder.BuildError, 'not Git-tracked'):
            self.build()
        self.assertFalse(self.output.exists())

    def test_missing_external_and_unallowlisted_local_dependencies_fail(self):
        (self.root/'packaging/requirements.txt').write_text('pandas==2.1.4\n')
        with self.assertRaisesRegex(builder.BuildError, 'Undeclared runtime dependency: requests'):
            self.build()
        (self.root/'app.py').write_text('import secret_helper\n')
        (self.root/'secret_helper.py').write_text('pass\n')
        with self.assertRaisesRegex(builder.BuildError, 'not explicitly allowlisted'):
            self.build()
        self.assertFalse(self.output.exists())

    def test_portable_helpers_cannot_gain_a_prebootstrap_third_party_dependency(self):
        (self.root/'packaging/bootstrap.py').write_text('import requests\n')
        with self.assertRaisesRegex(builder.BuildError, 'only the standard library'):
            self.build()

    def test_broken_relative_plugin_import_fails_before_output(self):
        for code in ('import { parse } from "./missing.js";\n', 'const load = () => import("./missing.js");\n'):
            (self.root/'openclaw/plugins/stock-council-router/router.js').write_text(code)
            with self.assertRaisesRegex(builder.BuildError, 'Missing relative JavaScript dependency'):
                self.build()
        self.assertFalse(self.output.exists())

    def test_private_markers_are_rejected_without_echoing_the_matching_value(self):
        examples = ['-----BEGIN OPENSSH PRIVATE KEY-----', 'C:\\Users\\private-person\\state',
                    '/home/private-person/project', 'https://203.0.113.123/private',
                    'swing_campaign_2026-12-28.db', '+15555550123', 'niketm']
        path = self.root/'templates/dashboard.html'
        for value in examples:
            with self.subTest(kind=value[:12]):
                path.write_text(value, encoding='utf-8')
                with self.assertRaises(builder.BuildError) as caught:
                    self.build()
                self.assertNotIn(value, str(caught.exception))
                self.assertIn('assets/app/templates/dashboard.html', str(caught.exception))
        self.assertFalse(self.output.exists())

    def test_generic_env_instructions_loopback_and_default_bind_addresses_are_allowed(self):
        builder.scan_content('references/setup.md', b'Create your own .env. Use http://127.0.0.1:5001 or http://[::1]:5001; default bind 0.0.0.0.')
        self.build()

    def test_path_traversal_private_paths_and_unsafe_versions_are_rejected(self):
        for path in ('../private.py', '/absolute.py', 'C:\\private.py', 'assets/app/../.env',
                     'assets/app/.env.example', 'assets/app/logs/private.py', 'assets/app/state.db'):
            with self.subTest(path=path), self.assertRaises(builder.BuildError):
                builder._relative(path)
        with self.assertRaises(builder.BuildError):
            self.build(version='../1.0.0')
        with self.assertRaisesRegex(builder.BuildError, 'authored skill'):
            builder.build_package(self.root, self.root/'skills/paper-stock-council/release.zip')
        with self.assertRaisesRegex(builder.BuildError, 'authored skill'):
            builder.build_package(self.root, self.root/'skills/paper-stock-council.zip')

    def test_rebuild_refuses_unexpected_existing_package_files_without_replacing_zip(self):
        result = self.build()
        original = self.output.read_bytes()
        (Path(result['folder'])/'assets/app/.env').write_text('owner private runtime state')
        with self.assertRaisesRegex(builder.BuildError, 'Unexpected existing package file'):
            self.build()
        self.assertEqual(self.output.read_bytes(), original)

    def test_source_symlink_is_rejected(self):
        path = self.root/'templates/dashboard.html'
        target = Path(self.folder.name)/'outside.html'
        target.write_text('outside the source tree')
        path.unlink()
        try:
            path.symlink_to(target)
        except OSError:
            self.skipTest('Host does not permit creating symlinks')
        with self.assertRaisesRegex(builder.BuildError, 'Symlink'):
            self.build()
        self.assertFalse(self.output.exists())

    def test_source_reparse_point_guard_is_enforced_without_host_symlink_privilege(self):
        with patch.object(Path, 'lstat', return_value=SimpleNamespace(st_mode=stat.S_IFREG, st_file_attributes=0x400)):
            self.assertTrue(builder._is_link(Path('dummy')))
        original = builder._is_link
        target = self.root/'templates/dashboard.html'
        with patch.object(builder, '_is_link', side_effect=lambda path: path == target or original(path)):
            with self.assertRaisesRegex(builder.BuildError, 'Symlink or reparse-point source'):
                self.build()
        self.assertFalse(self.output.exists())


class ActualRuntimeBundleTests(unittest.TestCase):
    def test_current_source_dependencies_are_complete_and_package_is_source_only(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            result = builder.build_package(output=Path(folder)/'actual.zip')
            with zipfile.ZipFile(result['zip']) as archive:
                names = archive.namelist()
                self.assertIn('paper-stock-council/scripts/bootstrap.py', names)
                self.assertIn('paper-stock-council/scripts/paper_agent.py', names)
                self.assertIn('paper-stock-council/assets/app/wsgi.py', names)
                self.assertIn('paper-stock-council/assets/app/templates/dashboard.html', names)
                self.assertTrue(all(not name.endswith(('.db', '.log', '.pyc')) for name in names))
                self.assertTrue(all('/tests/' not in name and '/.env' not in name for name in names))


if __name__ == '__main__':
    unittest.main()
