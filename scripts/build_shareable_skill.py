"""Build the portable paper-stock-council release from an explicit allowlist.

Only source files are read. Credentials, runtime state and the authored skill
directory are never copied wholesale. The package manifest hashes normalized
UTF-8/LF payload bytes; ZIP metadata is fixed for repeatable builds.
"""

import argparse
import ast
import hashlib
from io import BytesIO
import ipaddress
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_NAME = 'paper-stock-council'
DEFAULT_VERSION = '1.0.6'
ZIP_DATE = (1980, 1, 1, 0, 0, 0)
ROOT_MODULES = (
    'app.py', 'broker_integration.py', 'config.py', 'confirmed_holdings.py', 'council_memory.py',
    'daily_digest_runner.py', 'data_provider.py', 'dividend_financial_reference.py', 'dividend_fund_reference.py',
    'dividend_notifications.py', 'dividend_portfolio.py', 'dividend_reference.py',
    'dividend_runner.py', 'dividend_safety.py', 'event_evaluation.py', 'event_risk.py',
    'catalyst_watch.py', 'cross_asset_paper_core.py', 'four_paper_alerts.py', 'four_sleeve_paper.py',
    'gap_retest_shadow.py', 'momentum_watch.py',
    'intraday_alerts.py', 'intraday_paper.py', 'intraday_strategy.py', 'live_dashboard.py',
    'macro_context.py', 'market_calendar.py', 'market_events.py', 'notifications.py',
    'paper_updates.py', 'portfolio_actions.py', 'portfolio_manager.py', 'portfolio_notifications.py',
    'proposal_execution.py', 'recommendation_engine.py', 'scan_health.py', 'simulation_replay.py',
    'stock_screener.py', 'swing_campaign.py', 'swing_learning.py', 'swing_runner.py',
    'swing_scanner.py', 'trade_presentation.py', 'trade_proposals.py', 'trade_simulator.py',
    'trading_agent.py', 'trading_strategy.py', 'whatsapp_recipient.py', 'wsgi.py',
)
APP_ASSETS = (
    'templates/dashboard.html',
    'scripts/configure_openclaw_symbol_council.py', 'scripts/whatsapp_symbol_council.py',
    'openclaw/plugins/stock-council-router/index.js',
    'openclaw/plugins/stock-council-router/router.js',
    'openclaw/plugins/stock-council-router/parser.js',
    'openclaw/plugins/stock-council-router/openclaw.plugin.json',
    'openclaw/plugins/stock-council-router/package.json',
)
SKILL_DOCS = ('SKILL.md', 'agents/openai.yaml', 'references/setup.md',
              'references/operations.md', 'references/maintenance.md')
HELPERS = {'packaging/skill_runtime.py': 'scripts/paper_agent.py',
           'packaging/bootstrap.py': 'scripts/bootstrap.py',
           'packaging/requirements.txt': 'assets/app/requirements.txt'}
EXTERNAL_IMPORTS = {'alpaca_trade_api': 'alpaca-trade-api', 'dotenv': 'python-dotenv',
                    'flask': 'flask', 'flask_cors': 'flask-cors', 'numpy': 'numpy',
                    'pandas': 'pandas', 'pytz': 'pytz', 'requests': 'requests',
                    'schedule': 'schedule', 'yfinance': 'yfinance', 'ta': 'ta',
                    'gunicorn': 'gunicorn', 'websocket': 'websocket-client'}
FORBIDDEN_PARTS = {'.git', '.ssh', '.aws', '.codex', '.agents', '__pycache__',
                   'logs', 'state', 'data', '.venv', 'venv'}
PRIVATE_PATTERNS = (
    (re.compile(r'-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----'), 'private-key marker'),
    (re.compile(r'\bAKIA[A-Z0-9]{16}\b'), 'credential marker'),
    (re.compile(r'\b(?:gh[pousr]_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{15,})\b'), 'credential marker'),
    (re.compile(r'niketm|xbox_skill', re.I), 'source-owner identifier'),
    (re.compile(r'[A-Za-z]:[\\/]+Users[\\/]+[^\s\\/"\']+|/home/[^\s/"\']+', re.I), 'personal host path'),
    (re.compile(r'(?<![A-Za-z0-9])\+[1-9][0-9]{7,14}(?![0-9])'), 'literal recipient number'),
    (re.compile(r'\b(?:swing_campaign|dividend_paper|trading|income)[-_]\d{4}[-_]\d{2}[-_]\d{2}[^\s"\']*\.(?:db|sqlite3?)\b', re.I),
     'dated campaign-state filename'),
)


class BuildError(ValueError):
    pass


def _relative(value):
    if not isinstance(value, str) or '\\' in value or ':' in value:
        raise BuildError('Package paths must be relative POSIX paths')
    path = PurePosixPath(value)
    if not value or path.is_absolute() or any(part in {'', '.', '..'} for part in value.split('/')):
        raise BuildError('Package path traversal is blocked')
    if any(part.lower() in FORBIDDEN_PARTS or part.lower().startswith('.env') for part in path.parts):
        raise BuildError('Runtime or private paths are not package assets')
    if path.suffix.lower() in {'.db', '.sqlite', '.sqlite3', '.log', '.pem', '.key', '.pyc'}:
        raise BuildError('Runtime or private file types are not package assets')
    return path


def _is_link(path):
    metadata = path.lstat()
    return stat.S_ISLNK(metadata.st_mode) or bool(getattr(metadata, 'st_file_attributes', 0)
                                                & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400))


def _source(root, name):
    relative = _relative(name)
    current = root
    for part in ('', *relative.parts):
        current = current / part
        if not current.exists() and not current.is_symlink():
            raise BuildError('Required source asset is missing: ' + name)
        if _is_link(current):
            raise BuildError('Symlink or reparse-point source is blocked: ' + name)
    if not current.is_file() or not current.resolve().is_relative_to(root.resolve()):
        raise BuildError('Required asset is not a regular source file: ' + name)
    return current


def scan_content(path, data):
    try:
        text = data.decode('utf-8')
    except UnicodeDecodeError:
        raise BuildError('Only UTF-8 source assets are allowed: ' + path) from None
    for pattern, reason in PRIVATE_PATTERNS:
        if pattern.search(text):
            raise BuildError('Private content rejected in ' + path + ': ' + reason)
    candidates = re.findall(r'(?<![A-Za-z0-9])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![A-Za-z0-9])', text)
    candidates += re.findall(r'(?<![A-Za-z0-9])(?:[a-fA-F0-9]{0,4}:){2,7}[a-fA-F0-9]{0,4}(?![A-Za-z0-9])', text)
    for candidate in candidates:
        try:
            address = ipaddress.ip_address(candidate)
        except ValueError:
            continue
        if not (address.is_loopback or address.is_unspecified):
            raise BuildError('Non-loopback host address rejected in ' + path)


def _git_metadata(root):
    try:
        commit = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], check=True,
                                capture_output=True, text=True, timeout=15).stdout.strip()
        tracked = subprocess.run(['git', '-C', str(root), 'ls-files', '-z'], check=True,
                                 capture_output=True, timeout=15).stdout.decode('utf-8').split('\0')
        dirty = bool(subprocess.run(['git', '-C', str(root), 'status', '--porcelain'], check=True,
                                    capture_output=True, timeout=15).stdout.strip())
    except (OSError, UnicodeError, subprocess.SubprocessError):
        raise BuildError('Git source provenance could not be verified') from None
    if not re.fullmatch(r'[a-f0-9]{40,64}', commit):
        raise BuildError('Git returned an invalid source commit')
    return commit, set(tracked), dirty


def source_map():
    result = {name: 'assets/app/'+name for name in (*ROOT_MODULES, *APP_ASSETS)}
    result.update({'skills/'+PACKAGE_NAME+'/'+name: name for name in SKILL_DOCS})
    result.update(HELPERS)
    if len(set(result.values())) != len(result):
        raise BuildError('Duplicate package destination')
    return result


def _imports(data, path):
    try:
        tree = ast.parse(data.decode('utf-8'), filename=path)
    except SyntaxError:
        raise BuildError('Invalid Python source: ' + path) from None
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(item.name.split('.')[0] for item in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split('.')[0])
    return imports


def _validate_dependencies(payload, root):
    requirements = set()
    for line in payload['assets/app/requirements.txt'].decode('utf-8').splitlines():
        if line.strip() and not line.lstrip().startswith('#'):
            match = re.match(r'\s*([A-Za-z0-9][A-Za-z0-9._-]*)', line)
            if not match:
                raise BuildError('Unsupported requirement declaration')
            requirements.add(re.sub(r'[-_.]+', '-', match[1]).lower())
    if not requirements:
        raise BuildError('No runtime dependencies are declared')
    local = {Path(name).stem for name in ROOT_MODULES}
    for path, data in payload.items():
        if path.endswith('.py'):
            for module in _imports(data, path):
                if module in sys.stdlib_module_names or module == '__future__':
                    continue
                if path in {'scripts/paper_agent.py', 'scripts/bootstrap.py'}:
                    raise BuildError('Portable launcher/bootstrap must use only the standard library: ' + module)
                if module in local:
                    if 'assets/app/'+module+'.py' not in payload:
                        raise BuildError('Missing local runtime dependency: ' + module)
                elif (root/(module+'.py')).exists():
                    raise BuildError('Local dependency is not explicitly allowlisted: ' + module)
                elif module not in EXTERNAL_IMPORTS or EXTERNAL_IMPORTS[module] not in requirements:
                    raise BuildError('Undeclared runtime dependency: ' + module)
        if path.endswith('.js'):
            for imported in re.findall(r'(?:from\s+|import\s*(?:\(\s*)?)["\'](\.[^"\']+)["\']', data.decode('utf-8')):
                target = str(PurePosixPath(path).parent/PurePosixPath(imported))
                if target not in payload:
                    raise BuildError('Missing relative JavaScript dependency: ' + target)


def _existing_tree(folder, expected):
    allowed_dirs = {str(parent) for path in expected for parent in PurePosixPath(path).parents if str(parent) != '.'}
    stack = [(folder, '')]
    while stack:
        parent, relative = stack.pop()
        if _is_link(parent):
            raise BuildError('Symlink or reparse-point output is blocked')
        with os.scandir(parent) as entries:
            for entry in entries:
                path = Path(entry.path)
                name = relative+'/'+entry.name if relative else entry.name
                if _is_link(path):
                    raise BuildError('Symlink or reparse-point output is blocked')
                if entry.is_dir(follow_symlinks=False):
                    if name not in allowed_dirs:
                        raise BuildError('Unexpected existing package directory: ' + name)
                    stack.append((path, name))
                elif not entry.is_file(follow_symlinks=False) or name not in expected:
                    raise BuildError('Unexpected existing package file: ' + name)


def _output_target(path):
    for parent in (path, *path.parents):
        if (parent.exists() or parent.is_symlink()) and _is_link(parent):
            raise BuildError('Symlink or reparse-point output is blocked')
    if path.exists() and not path.is_file():
        raise BuildError('An output file path is occupied by another file type')


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.paper-release-', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(data)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def build_package(root=ROOT, output=None, version=DEFAULT_VERSION):
    root = Path(root).expanduser().absolute()
    if not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9.-]+)?', version):
        raise BuildError('Version must be a safe semantic version')
    output = Path(output or root/'dist'/(PACKAGE_NAME+'-v'+version+'.zip')).expanduser().absolute()
    if output.suffix.lower() != '.zip':
        raise BuildError('Output must be a .zip path')
    authored = root/'skills'/PACKAGE_NAME
    if any(path.resolve().is_relative_to(authored.resolve()) for path in (output, output.with_suffix(''))):
        raise BuildError('Build output cannot be placed in the authored skill directory')
    commit, tracked, dirty = _git_metadata(root)
    payload = {}
    for name, destination in source_map().items():
        _relative(destination)
        if name in (*ROOT_MODULES, *APP_ASSETS) and name not in tracked:
            raise BuildError('Runtime source asset is not Git-tracked: ' + name)
        path = _source(root, name)
        data = path.read_bytes().decode('utf-8-sig').replace('\r\n', '\n').replace('\r', '\n').encode('utf-8')
        scan_content(destination, data)
        payload[destination] = data
    _validate_dependencies(payload, root)
    manifest = {'version': version, 'source_commit': commit, 'source_dirty': dirty,
                'files': [{'path': path, 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
                          for path, data in sorted(payload.items())]}
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True)+'\n').encode('utf-8')
    payload['manifest.json'] = manifest_bytes
    folder = output.with_suffix('')
    side_manifest = output.with_suffix('.manifest.json')
    checksum = Path(str(output)+'.sha256')
    manifest_checksum = output.with_suffix('.manifest.sha256')
    for target in (output, side_manifest, checksum, manifest_checksum):
        _output_target(target)
    if folder.exists() or folder.is_symlink():
        if not folder.is_dir() or _is_link(folder):
            raise BuildError('Portable folder output must be a regular directory')
        _existing_tree(folder, set(payload))
    else:
        _output_target(folder)
    archive_bytes = BytesIO()
    with zipfile.ZipFile(archive_bytes, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path, data in sorted(payload.items()):
            info = zipfile.ZipInfo(PACKAGE_NAME+'/'+path, date_time=ZIP_DATE)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    zipped = archive_bytes.getvalue()
    digest = hashlib.sha256(zipped).hexdigest()
    for path, data in sorted(payload.items()):
        _write(folder/Path(path), data)
    _write(output, zipped)
    _write(side_manifest, manifest_bytes)
    _write(checksum, (digest+'  '+output.name+'\n').encode('ascii'))
    _write(manifest_checksum, (hashlib.sha256(manifest_bytes).hexdigest()+'  '+side_manifest.name+'\n').encode('ascii'))
    return {'zip': str(output), 'folder': str(folder), 'manifest': str(side_manifest),
            'checksum': str(checksum), 'manifest_checksum': str(manifest_checksum),
            'version': version, 'source_commit': commit, 'source_dirty': dirty, 'files': len(payload),
            'bytes': len(zipped), 'sha256': digest}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Output ZIP path (default dist/paper-stock-council-vVERSION.zip)')
    parser.add_argument('--version', default=DEFAULT_VERSION)
    args = parser.parse_args(argv)
    try:
        result = build_package(output=args.output, version=args.version)
    except (BuildError, OSError, UnicodeError) as error:
        raise SystemExit('Release build failed: '+str(error)) from None
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
