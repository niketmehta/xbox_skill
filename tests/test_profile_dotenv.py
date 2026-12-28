"""A portable profile must not discover another installation's .env."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class ProfileDotenvTests(unittest.TestCase):
    def test_explicit_profile_file_prevents_neighbor_env_discovery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copyfile(Path(__file__).resolve().parents[1]/'config.py', root/'config.py')
            (root/'.env').write_text('ALPACA_API_KEY=wrong-neighbor\n', encoding='utf-8')
            (root/'personal.env').write_text('ALPACA_API_KEY=chosen-profile\n', encoding='utf-8')
            environment = {key: value for key, value in os.environ.items()
                           if key not in {'ALPACA_API_KEY', 'PYTHONPATH', 'TRADING_ENV_FILE'}}
            environment['TRADING_ENV_FILE'] = str(root/'personal.env')
            result = subprocess.run([sys.executable, '-c',
                'from config import Config; print(Config.ALPACA_API_KEY == "chosen-profile")'],
                cwd=root, env=environment, capture_output=True, text=True, check=True)
            self.assertEqual(result.stdout.strip(), 'True')
            environment['TRADING_ENV_FILE'] = str(root/'does-not-exist.env')
            result = subprocess.run([sys.executable, '-c',
                'from config import Config; print(Config.ALPACA_API_KEY == "")'],
                cwd=root, env=environment, capture_output=True, text=True, check=True)
            self.assertEqual(result.stdout.strip(), 'True')


if __name__ == '__main__':
    unittest.main()
