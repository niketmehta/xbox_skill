"""Install the bundled app into a fresh, private paper-agent home."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys


MARKER = '.paper-agent-bootstrap.json'
SUPPORTED = {(3, 10), (3, 11)}


class SetupError(Exception):
    pass


def verify_bundle(root):
    """Check the delivered files before running or installing bundled code."""
    try:
        manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
        entries = manifest['files']
        if not entries or not isinstance(entries, list):
            raise ValueError('Missing file list')
        names = set()
        for entry in entries:
            name = entry['path']
            relative = PurePosixPath(name)
            if (not isinstance(name, str) or relative.is_absolute() or '\\' in name
                    or ':' in name or any(part in {'..', '.'} for part in relative.parts)
                    or str(relative) != name or name in names or name == 'manifest.json'):
                raise ValueError('Unsafe file path')
            names.add(name)
            path = root.joinpath(*relative.parts)
            if any(parent.is_symlink() for parent in [path, *path.parents] if parent != root.parent):
                raise ValueError('Linked file')
            data = path.read_bytes()
            if len(data) != entry['bytes'] or hashlib.sha256(data).hexdigest() != entry['sha256']:
                raise ValueError('File mismatch')
        actual = {p.relative_to(root).as_posix() for p in root.rglob('*')
                  if p.is_file() and '__pycache__' not in p.relative_to(root).parts
                  and p.suffix != '.pyc' and p.name != 'manifest.json'}
        if actual != names:
            raise ValueError('Unexpected or missing files')
        for required in ('scripts/paper_agent.py', 'scripts/bootstrap.py', 'assets/app/requirements.txt'):
            if required not in names:
                raise ValueError('Incomplete bundle')
        return manifest
    except (OSError, ValueError, KeyError, TypeError):
        raise SetupError('The skill bundle is incomplete or changed. Extract a fresh copy of the complete ZIP.') from None


def choose_python(requested=None):
    candidates = [[requested]] if requested else [[sys.executable], ['python3.11'], ['python3.10']]
    if not requested and os.name == 'nt':
        candidates += [['py', '-3.11'], ['py', '-3.10']]
    for candidate in candidates:
        if not candidate[0]:
            continue
        resolved = shutil.which(candidate[0])
        if not resolved and Path(candidate[0]).is_file():
            resolved = str(Path(candidate[0]).resolve())
        if not resolved:
            continue
        try:
            result = subprocess.run([resolved, *candidate[1:], '-c',
                'import json,sys; print(json.dumps([sys.executable,*sys.version_info[:2]]))'],
                capture_output=True, text=True, timeout=20, check=True)
            path, major, minor = json.loads(result.stdout)
            if (major, minor) in SUPPORTED:
                return path
        except (OSError, ValueError, subprocess.SubprocessError):
            continue
    raise SetupError('Install Python 3.10 or 3.11, then pass its executable using --python. No global packages were changed.')


def _private_json(path, value):
    descriptor = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8', newline='\n') as handle:
        json.dump(value, handle, indent=2)
        handle.write('\n')


def prepare_home(home, bundle, python, resume=False):
    if home.exists() and not home.is_dir():
        raise SetupError('Choose a fresh private runtime directory.')
    contents = set(p.name for p in home.iterdir()) if home.exists() else set()
    if resume:
        try:
            marker = json.loads((home/MARKER).read_text(encoding='utf-8'))
            if (contents - {'venv', MARKER} or marker['home'] != str(home)
                    or marker['bundle'] != str(bundle) or marker['python'] != python
                    or (home/MARKER).is_symlink() or (home/'venv').is_symlink()):
                raise ValueError('Not an unfinished installation')
        except (OSError, ValueError, KeyError):
            raise SetupError('Resume is only for this bootstrap\'s unfinished dependency installation. Existing profiles are never reset.') from None
    elif contents:
        raise SetupError('Home already contains files. Choose a fresh directory, or use --resume only after a failed dependency installation.')
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(home, 0o700)
    if not resume:
        _private_json(home/MARKER, {'home': str(home), 'bundle': str(bundle), 'python': python})


def run(args):
    root = Path(__file__).resolve().parents[1]
    manifest = verify_bundle(root)
    home = Path(args.home).expanduser().resolve()
    # Source and generated state must be independent, even on a recipient's PC.
    if home == root or root in home.parents or home in root.parents:
        raise SetupError('Choose a private --home outside the extracted skill directory.')
    python = choose_python(args.python)
    prepare_home(home, root, python, args.resume)
    venv = home/'venv'
    interpreter = venv/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if not interpreter.is_file():
        subprocess.run([python, '-m', 'venv', str(venv)], check=True)
    environment = dict(os.environ)
    environment.pop('PYTHONPATH', None)
    environment.pop('PYTHONHOME', None)
    # All application packages go into this profile, never the host assistant.
    subprocess.run([str(interpreter), '-m', 'pip', 'install', '--disable-pip-version-check',
                    '--no-cache-dir', '-r', str(root/'assets/app/requirements.txt')],
                   env=environment, check=True)
    subprocess.run([str(interpreter), '-m', 'pip', 'check'], env=environment, check=True)
    command = [str(interpreter), str(root/'scripts/paper_agent.py'), 'init', '--home', str(home),
               '--python', str(interpreter), '--trading-capital', args.trading_capital,
               '--dividend-capital', args.dividend_capital]
    if args.start_date:
        command += ['--start-date', args.start_date]
    subprocess.run(command, env=environment, check=True)
    # init can report a configured profile before schemas are ready; finish it
    # explicitly and fail visibly if dependencies or schemas are still broken.
    subprocess.run([str(interpreter), str(root/'scripts/paper_agent.py'), 'initialize',
                    '--home', str(home), '--python', str(interpreter)], env=environment, check=True)
    (home/MARKER).unlink()
    print(json.dumps({'ok': True, 'version': manifest['version'], 'home': str(home),
                      'paper_only': True, 'credentials_copied': False,
                      'next_step': 'Configure your own market-data keys, then run doctor, serve and scheduler.'}))
    return 0


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--home', required=True)
    result.add_argument('--python', help='Supported Python executable (3.10 or 3.11)')
    result.add_argument('--trading-capital', default='25000')
    result.add_argument('--dividend-capital', default='25000')
    result.add_argument('--start-date')
    result.add_argument('--resume', action='store_true', help='Resume only an unfinished dependency installation')
    return result


def main(argv=None):
    try:
        return run(parser().parse_args(argv))
    except SetupError as error:
        print(json.dumps({'ok': False, 'error': str(error)}), file=sys.stderr)
        return 2
    except (OSError, subprocess.SubprocessError):
        print(json.dumps({'ok': False, 'error': 'Installation did not finish. Review the installation output; existing portfolios were not reset.'}), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
