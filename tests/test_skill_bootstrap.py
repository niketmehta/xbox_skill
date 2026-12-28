"""Offline protection checks for a recipient's fresh installation."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('paper_bootstrap', ROOT/'packaging/bootstrap.py')
bootstrap = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bootstrap)


class BootstrapTests(unittest.TestCase):
    def bundle(self, root):
        entries = []
        for name in ('scripts/paper_agent.py', 'scripts/bootstrap.py', 'assets/app/requirements.txt'):
            path = root/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('# fixture\n', encoding='utf-8')
            raw = path.read_bytes()
            entries.append({'path': name, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()})
        (root/'manifest.json').write_text(json.dumps({'version': 'test', 'files': entries}), encoding='utf-8')

    def test_changed_or_extra_files_block_installation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.bundle(root)
            self.assertEqual(bootstrap.verify_bundle(root)['version'], 'test')
            (root/'assets/app/requirements.txt').write_text('unexpected-package', encoding='utf-8')
            with self.assertRaises(bootstrap.SetupError):
                bootstrap.verify_bundle(root)
            self.bundle(root)
            (root/'.env').write_text('SHOULD_NOT_BE_SHARED=true', encoding='utf-8')
            with self.assertRaises(bootstrap.SetupError):
                bootstrap.verify_bundle(root)

    def test_manifest_cannot_reference_files_outside_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.bundle(root)
            manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
            manifest['files'][0]['path'] = '../private.env'
            (root/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            with self.assertRaises(bootstrap.SetupError):
                bootstrap.verify_bundle(root)

    def test_existing_state_is_preserved_and_resume_cannot_adopt_an_unrelated_venv(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)/'private'
            home.mkdir()
            record = home/'trading.db'
            record.write_bytes(b'existing-state')
            for resume in (False, True):
                with self.subTest(resume=resume), self.assertRaises(bootstrap.SetupError):
                    bootstrap.prepare_home(home, Path(directory)/'bundle', 'python', resume)
            self.assertEqual(record.read_bytes(), b'existing-state')
            record.unlink()
            (home/'venv').mkdir()
            with self.assertRaises(bootstrap.SetupError):
                bootstrap.prepare_home(home, Path(directory)/'bundle', 'python', True)

    def test_only_owned_unfinished_installation_can_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            home, bundle = Path(directory)/'private', Path(directory)/'bundle'
            bootstrap.prepare_home(home, bundle, 'python')
            (home/'venv').mkdir()
            bootstrap.prepare_home(home, bundle, 'python', True)
            with self.assertRaises(bootstrap.SetupError):
                bootstrap.prepare_home(home, bundle, 'other-python', True)
            (home/'.paper-agent.json').write_text('{}', encoding='utf-8')
            with self.assertRaises(bootstrap.SetupError):
                bootstrap.prepare_home(home, bundle, 'python', True)

    def test_unsupported_python_is_rejected_before_installing(self):
        with patch.object(bootstrap.shutil, 'which', return_value='python'), \
                patch.object(bootstrap.subprocess, 'run', return_value=SimpleNamespace(stdout='["python",3,13]')):
            with self.assertRaises(bootstrap.SetupError):
                bootstrap.choose_python('python')


if __name__ == '__main__':
    unittest.main()
