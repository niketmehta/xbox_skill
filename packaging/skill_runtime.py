"""Portable, standard-library launcher for isolated paper-stock-council homes.

The bundle builder installs this file as scripts/paper_agent.py. Application
dependencies belong in the user's private home/venv, never in this launcher.
"""

import argparse
import ast
from contextlib import closing
from datetime import date, datetime, timezone
import getpass
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from uuid import uuid4
import zipfile


VERSION = 1
MANIFEST = '.paper-agent.json'
SECRET_KEYS = {'ALPACA_API_KEY', 'ALPACA_SECRET_KEY', 'ALPHA_VANTAGE_API_KEY', 'STOOQ_API_KEY'}
PAPER_FLAGS = {'BROKER_EXECUTION_ENABLED': 'false', 'AUTO_TRADE_ENABLED': 'false',
               'CONFIRMED_HOLDINGS_ENABLED': 'false', 'PAPER_PROPOSALS_ENABLED': 'false',
               'SIMULATION_ENABLED': 'false', 'ENTRY_ALERTS_ENABLED': 'false',
               'INTRADAY_COUNCIL_ALERTS_ENABLED': 'false', 'INTRADAY_PAPER_ENABLED': 'false',
               'FLASK_DEBUG': 'false'}
PATH_SETTINGS = {'SWING_CAMPAIGN_DB_PATH': 'trading.db', 'DIVIDEND_PORTFOLIO_DB_PATH': 'dividend.db',
                 'CONFIRMED_HOLDINGS_DB_PATH': 'actual_disabled.db', 'MARKET_EVENTS_DB_PATH': 'market_events.db',
                 'EVENT_EVALUATION_DB_PATH': 'event_baseline.db', 'LIVE_DASHBOARD_DB_PATH': 'dashboard_live.db'}
CONFIGURE_KEYS = SECRET_KEYS | {'OPENCLAW_WHATSAPP_TARGET', 'OPENCLAW_ENABLED', 'OPENCLAW_ACCOUNT',
    'OPENCLAW_CLI', 'OPENCLAW_STATE_DIR', 'OPENCLAW_CONFIG_PATH',
    'ALPACA_DATA_FEED', 'MARKET_DATA_PRIMARY', 'TOP_RECOMMENDATIONS_TIME',
    'SIMULATION_MIDDAY_TIME', 'SIMULATION_EOD_TIME', 'MACRO_CONTEXT_ENABLED'}
DEPENDENCIES = ['dotenv', 'pytz', 'flask', 'pandas', 'numpy', 'requests', 'schedule',
                'alpaca_trade_api', 'ta', 'waitress']
OS_KEYS = {'HOME', 'USERPROFILE', 'SYSTEMROOT', 'WINDIR', 'PATH', 'PYTHONHOME', 'COMSPEC',
           'SHELL', 'LD_PRELOAD', 'DYLD_INSERT_LIBRARIES'}
APP_PREFIXES = ('ALPACA_', 'ALPHA_VANTAGE_', 'OPENCLAW_', 'SWING_', 'DIVIDEND_', 'INTRADAY_',
                'TOP_RECOMMENDATIONS_', 'SIMULATION_', 'EVENT_', 'MARKET_EVENTS_', 'LIVE_DASHBOARD_',
                'COUNCIL_', 'BROKER_', 'AUTO_TRADE_', 'FLASK_', 'ENTRY_ALERT_', 'STOOQ_',
                'YAHOO_', 'MACRO_', 'VIX_', 'TRADING_', 'SMTP_', 'EMAIL_', 'GAP_RETEST_')


class RuntimeErrorSafe(Exception):
    pass


def _home(value):
    return Path(value).expanduser().resolve()


def _inside(path, home):
    try:
        Path(path).resolve().relative_to(home.resolve())
        return True
    except ValueError:
        return False


def _private_write(path, text, exclusive=False):
    if path.is_symlink():
        raise RuntimeErrorSafe('Managed configuration cannot be a symbolic link')
    temporary = path if exclusive else path.with_name(path.name+'.tmp-'+uuid4().hex)
    descriptor = os.open(str(temporary), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8', newline='\n') as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        if not exclusive:
            os.replace(temporary, path)
        os.chmod(path, 0o600)
    finally:
        if not exclusive and temporary.exists():
            temporary.unlink()


def _read_env(path):
    values = {}
    try:
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            key, separator, value = line.partition('=')
            key, value = key.strip(), value.strip()
            if not separator or not re.fullmatch(r'[A-Z_][A-Z0-9_]*', key):
                raise ValueError('Invalid configuration')
            if value.startswith('"'):
                value = json.loads(value)
            elif value.startswith("'"):
                value = ast.literal_eval(value)
            if not isinstance(value, str) or any(char in value for char in '\r\n\0'):
                raise ValueError('Invalid configuration')
            values[key] = value
    except (OSError, ValueError, SyntaxError):
        raise RuntimeErrorSafe('Private configuration is missing or invalid') from None
    return values


def _write_env(path, values, exclusive=False):
    body = '# Private paper-agent configuration. Never share this file.\n'
    body += ''.join(key+'='+json.dumps(str(value), ensure_ascii=False)+'\n' for key, value in sorted(values.items()))
    _private_write(path, body, exclusive)


def _selector_path(value):
    path = Path(value)
    if (not path.is_absolute() or str(path) == path.anchor or any(ord(char) < 32 for char in value)):
        raise RuntimeErrorSafe('Gateway selectors require an explicit absolute local path below its filesystem root')
    return str(path.resolve())


def _profile(home):
    try:
        path = home/MANIFEST
        if path.is_symlink() or (home/'.env').is_symlink():
            raise ValueError('Linked configuration')
        profile = json.loads(path.read_text(encoding='utf-8'))
        if profile['version'] != VERSION or _home(profile['home']) != home:
            raise ValueError('Wrong profile')
        values = _read_env(home/'.env')
        if set(values) - set(_defaults(home, profile['trading_capital'], profile['dividend_capital'], profile['start_date'])) - CONFIGURE_KEYS:
            raise ValueError('Unexpected profile setting')
        for name in ('data', 'logs', 'work'):
            directory = home/name
            if not directory.is_dir() or directory.is_symlink() or not _inside(directory, home):
                raise ValueError('State directory changed')
        for key, expected in PAPER_FLAGS.items():
            if values.get(key, '').lower() != expected:
                raise ValueError('Paper protection changed')
        for key, filename in PATH_SETTINGS.items():
            expected = home/'data'/filename
            if _home(values.get(key, '')) != expected or not _inside(expected, home):
                raise ValueError('State path changed')
        if values.get('FLASK_HOST') not in {'127.0.0.1', 'localhost', '::1'}:
            raise ValueError('Public listener')
        for selector in ('OPENCLAW_STATE_DIR', 'OPENCLAW_CONFIG_PATH'):
            if values.get(selector):
                _selector_path(values[selector])
        if values.get('OPENCLAW_ENABLED') == 'true':
            _recipient(values)
        return profile, values
    except (OSError, ValueError, KeyError, TypeError):
        raise RuntimeErrorSafe('Home is not an intact isolated paper profile; no runtime was started') from None


def _app_path(args, profile=None):
    bundled = Path(__file__).resolve().parents[1]/'assets'/'app'
    raw = getattr(args, 'app_path', None)
    path = _home(raw) if raw else bundled if bundled.is_dir() else _home((profile or {}).get('app_path') or bundled)
    if not all((path/name).is_file() for name in ('config.py', 'swing_campaign.py', 'dividend_portfolio.py', 'daily_digest_runner.py')):
        raise RuntimeErrorSafe('Bundled application is missing; specify its installed --app-path')
    return path.resolve()


def _python(home, explicit=None):
    if explicit:
        path = Path(explicit).expanduser()
        # POSIX virtual environments use a symlinked executable. Resolving it
        # selects the base interpreter and loses the environment's packages.
        found = str(path.absolute()) if path.is_file() else shutil.which(explicit)
        if not found:
            raise RuntimeErrorSafe('Requested Python interpreter was not found')
        return found
    for path in (home/'venv'/'Scripts'/'python.exe', home/'venv'/'bin'/'python'):
        if path.is_file():
            return str(path)
    return sys.executable


def _app_keys(app):
    result = set(SECRET_KEYS) | set(PAPER_FLAGS) | set(PATH_SETTINGS)
    try:
        for node in ast.walk(ast.parse((app/'config.py').read_text(encoding='utf-8'))):
            if isinstance(node, ast.Assign):
                result.update(target.id for target in node.targets if isinstance(target, ast.Name) and target.id.isupper())
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'getenv'
                    and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                result.add(node.args[0].value)
        sample = app/'.env.example'
        if sample.is_file():
            for line in sample.read_text(encoding='utf-8').splitlines():
                key = line.partition('=')[0].strip()
                if re.fullmatch(r'[A-Z_][A-Z0-9_]*', key):
                    result.add(key)
    except (OSError, SyntaxError):
        raise RuntimeErrorSafe('Bundled configuration cannot be inspected safely') from None
    return result


def child_environment(home, app, values):
    """Use only the selected user's application settings, preserving OS HOME."""
    keys = _app_keys(app)
    environment = {key: value for key, value in os.environ.items()
                   if key not in keys and not key.startswith(APP_PREFIXES)
                   and key not in {'PYTHONPATH', 'PYTHONHOME', 'DOTENV_PATH', 'PYTHON_DOTENV_DISABLED'}}
    environment.update({key: '' for key in SECRET_KEYS})
    environment.update({key: value for key, value in values.items() if key not in OS_KEYS
                        and (key not in {'OPENCLAW_STATE_DIR', 'OPENCLAW_CONFIG_PATH'} or value)})
    environment.update(PAPER_FLAGS)
    environment.update({key: str(home/'data'/filename) for key, filename in PATH_SETTINGS.items()})
    environment.update(TRADING_ENV_FILE=str(home/'.env'), PYTHONPATH=str(app),
                       PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8', FLASK_HOST='127.0.0.1', TZ='America/Los_Angeles')
    return environment


def _json_child(python, code, app, home, values, arguments=(), timeout=30):
    try:
        process = subprocess.run([python, '-c', code, str(app), *map(str, arguments)],
            cwd=str(home/'work') if (home/'work').is_dir() else None,
            env=child_environment(home, app, values), capture_output=True, text=True, encoding='utf-8', timeout=timeout)
        if process.returncode:
            raise ValueError('Child failure')
        return json.loads(process.stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        raise RuntimeErrorSafe('Local runtime check failed; install the supported application dependencies and run doctor') from None


def _defaults(home, trading, dividend, start):
    values = {**PAPER_FLAGS, **{key: '' for key in SECRET_KEYS},
        'SWING_CAMPAIGN_ENABLED': 'true', 'DIVIDEND_PORTFOLIO_ENABLED': 'true',
        'DIVIDEND_PORTFOLIO_AUTO_ALLOCATE': 'true', 'SWING_CAMPAIGN_CAPITAL': str(trading),
        'SWING_CAMPAIGN_MAX_POSITION': str(trading/10), 'DIVIDEND_PORTFOLIO_CAPITAL': str(dividend),
        'SWING_CAMPAIGN_MAX_DRAWDOWN_PCT': '0.05', 'DIVIDEND_PORTFOLIO_DRAWDOWN_PCT': '0.05',
        'SWING_CAMPAIGN_START_DATE': start, 'DIVIDEND_PORTFOLIO_START_DATE': start,
        'OPENCLAW_ENABLED': 'false', 'OPENCLAW_WHATSAPP_TARGET': '', 'OPENCLAW_ALLOWED_TARGETS': '',
        'OPENCLAW_CLI': 'openclaw', 'OPENCLAW_ACCOUNT': 'default', 'OPENCLAW_CHANNEL': 'whatsapp',
        'OPENCLAW_USE_GATEWAY_RPC': 'true', 'OPENCLAW_RPC_TIMEOUT_MS': '120000',
        'PAPER_RESEARCH_UPDATES_ENABLED': 'true',
        'OPENCLAW_STATE_DIR': '', 'OPENCLAW_CONFIG_PATH': '',
        'MARKET_EVENTS_ENABLED': 'true', 'MARKET_EVENTS_SEC_ENABLED': 'false', 'SEC_USER_AGENT': '',
        'EVENT_RISK_ENABLED': 'true', 'EVENT_EVALUATION_ENABLED': 'true', 'LIVE_DASHBOARD_ENABLED': 'true',
        'DIVIDEND_SAFETY_REQUIRED': 'true', 'DIVIDEND_REQUIRE_VERIFIED_EVENT': 'true',
        'SWING_LEARNING_ENABLED': 'true', 'COUNCIL_RAG_ENABLED': 'true',
        'SWING_ROTATION_ENABLED': 'true', 'DIVIDEND_ROTATION_ENABLED': 'true',
        'TOP_RECOMMENDATIONS_ENABLED': 'true', 'MACRO_CONTEXT_ENABLED': 'true',
        'MARKET_DATA_PRIMARY': 'alpaca', 'USE_ALPACA_MARKET_DATA': 'true', 'ALPACA_DATA_FEED': 'iex',
        'ALPACA_BASE_URL': 'https://paper-api.alpaca.markets', 'FLASK_HOST': '127.0.0.1', 'FLASK_PORT': '5001',
        'TRADING_SCHEDULE_TIMEZONE': 'America/Los_Angeles', 'TOP_RECOMMENDATIONS_TIME': '05:35',
        'TOP_RECOMMENDATIONS_MIN_CONFIDENCE': '30',
        'SIMULATION_MIDDAY_TIME': '09:00', 'SIMULATION_EOD_TIME': '13:10'}
    values.update({key: str(home/'data'/filename) for key, filename in PATH_SETTINGS.items()})
    return values


def _capital(value):
    try:
        result = float(value)
        if not math.isfinite(result) or not 1 <= result <= 1_000_000_000:
            raise ValueError('Invalid capital')
        return round(result, 2)
    except (TypeError, ValueError, OverflowError):
        raise RuntimeErrorSafe('Paper capital must be a finite amount between 1 and 1000000000') from None


def _next_start(python, app, home):
    code = '''import json,sys
sys.path.insert(0,sys.argv[1])
from datetime import timedelta
from market_calendar import MarketCalendar
calendar=MarketCalendar()
day=calendar.today_eastern()+timedelta(days=1)
for _ in range(15):
    if calendar._fallback_is_trading_day(day):
        break
    day+=timedelta(days=1)
else:
    raise ValueError('Calendar unavailable')
print(json.dumps({'start_date':day.isoformat()}))
'''
    try:
        return _json_child(python, code, app, home, _defaults(home, 25000, 25000, '2099-01-01'))['start_date']
    except (RuntimeErrorSafe, KeyError):
        raise RuntimeErrorSafe('Local US calendar support is unavailable; supply --start-date YYYY-MM-DD explicitly') from None


def initialize(args):
    home = _home(args.home)
    profile, values = _profile(home)
    app = _app_path(args, profile)
    code = '''import json,sys
sys.path.insert(0,sys.argv[1])
from config import Config
from swing_campaign import SwingCampaign
from dividend_portfolio import DividendPortfolio
c=Config()
assert not c.BROKER_EXECUTION_ENABLED and not c.AUTO_TRADE_ENABLED and not c.CONFIRMED_HOLDINGS_ENABLED
t=SwingCampaign(c.SWING_CAMPAIGN_DB_PATH,c)
d=DividendPortfolio(c.DIVIDEND_PORTFOLIO_DB_PATH,c)
print(json.dumps({'initialized':True,'paper_only':True}))
'''
    _json_child(_python(home, getattr(args, 'python', None)), code, app, home, values)
    profile['initialized'] = True
    _private_write(home/MANIFEST, json.dumps(profile, indent=2)+'\n')
    return {'ok': True, 'home': str(home), 'initialized': True, 'paper_only': True}


def init_home(args):
    home = _home(args.home)
    if home.exists() and any(path.name not in {'venv', '.paper-agent-bootstrap.json'} for path in home.iterdir()):
        raise RuntimeErrorSafe('Home already contains files or state; choose a fresh isolated home. Nothing was overwritten')
    if home.exists() and (home.is_symlink() or not home.is_dir()):
        raise RuntimeErrorSafe('A fresh local directory is required')
    app = _app_path(args)
    trading, dividend = _capital(args.trading_capital), _capital(args.dividend_capital)
    python = _python(home, getattr(args, 'python', None))
    try:
        start = date.fromisoformat(args.start_date).isoformat() if args.start_date else _next_start(python, app, home)
    except ValueError:
        raise RuntimeErrorSafe('Start date must be a valid YYYY-MM-DD date') from None
    home.mkdir(parents=True, exist_ok=True)
    os.chmod(home, 0o700)
    for name in ('data', 'logs', 'work'):
        (home/name).mkdir(mode=0o700)
    values = _defaults(home, trading, dividend, start)
    _write_env(home/'.env', values, exclusive=True)
    profile = {'version': VERSION, 'home': str(home), 'app_path': str(app), 'initialized': False,
               'created_at': datetime.now(timezone.utc).isoformat(), 'start_date': start,
               'trading_capital': trading, 'dividend_capital': dividend}
    _private_write(home/MANIFEST, json.dumps(profile, indent=2)+'\n', exclusive=True)
    result = {'ok': True, 'home': str(home), 'paper_only': True, 'initialized': False,
              'credentials_copied': False, 'start_date': start, 'configuration': str(home/'.env'),
              'start_date_basis': 'provided' if args.start_date else 'Local US-equities holiday fallback; execution still requires confirmed exchange hours'}
    if not args.configure_only:
        try:
            result.update(initialize(args))
        except RuntimeErrorSafe:
            result.update(status='configured_only', next_step='Install runtime dependencies, then run initialize with this home')
    return result


def status(args):
    home = _home(args.home)
    profile, values = _profile(home)
    books = {}
    for book, key, meta, positions in (
        ('trading', 'SWING_CAMPAIGN_DB_PATH', 'campaign_meta', 'campaign_trades'),
        ('dividend', 'DIVIDEND_PORTFOLIO_DB_PATH', 'dividend_meta', 'dividend_positions')):
        path = Path(values[key])
        state = {'available': False, 'positions_count': None}
        if path.is_file():
            try:
                with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=2)) as conn:
                    conn.row_factory = sqlite3.Row
                    row = dict(conn.execute('SELECT * FROM '+meta+' WHERE id=1').fetchone())
                    count = conn.execute('SELECT COUNT(*) FROM '+positions+
                                         (' WHERE exit_time IS NULL' if book == 'trading' else '')).fetchone()[0]
                    state.update(available=True, initial_capital=json.loads(row['policy_json'])['capital'],
                                 cash=row['cash'], realized_pnl=row['realized_pnl'], positions_count=count)
                    if book == 'dividend':
                        state['cash_distributions_received'] = row['dividends_received']
            except (sqlite3.Error, TypeError, KeyError, ValueError):
                state['reason'] = 'Paper ledger could not be read'
        books[book] = state
    return {'ok': True, 'home': str(home), 'initialized': profile['initialized'], 'paper_only': True,
            'broker_orders': False, 'books': books,
            'valuation_note': 'Saved cash, realized results and position counts only; dashboard values include marks and dividend receivables'}


def doctor(args):
    home = _home(args.home)
    profile, values = _profile(home)
    app = _app_path(args, profile)
    errors, warnings = [], []
    code = 'import sys,json,importlib.util; print(json.dumps({"python":list(sys.version_info[:3]),"dependencies":{name:importlib.util.find_spec(name) is not None for name in '+repr(DEPENDENCIES)+'}}))'
    try:
        runtime = _json_child(_python(home, getattr(args, 'python', None)), code, app, home, values)
        if runtime['python'][:2] not in ([3, 10], [3, 11]):
            errors.append('Use the supported Python 3.10 or 3.11 runtime')
        missing = [name for name, present in runtime['dependencies'].items() if not present]
        if missing:
            errors.append('Missing runtime dependencies: '+', '.join(missing))
    except RuntimeErrorSafe:
        runtime = {'python': None, 'dependencies': {}}
        errors.append('Selected Python runtime could not be checked')
    books = status(args)['books']
    if not all(book['available'] for book in books.values()):
        errors.append('Initialize both private paper books')
    keys = {key: bool(values.get(key)) for key in sorted(SECRET_KEYS)}
    if not keys['ALPACA_API_KEY'] or not keys['ALPACA_SECRET_KEY']:
        warnings.append('Own Alpaca market-data credentials are missing; no live source access was tested')
    if not keys['ALPHA_VANTAGE_API_KEY']:
        warnings.append('Earnings calendar access is unconfigured; missing coverage remains UNKNOWN')
    if values.get('OPENCLAW_ENABLED') == 'true':
        if not shutil.which(values.get('OPENCLAW_CLI', 'openclaw')):
            warnings.append('OpenClaw executable is unavailable')
        warnings.append('WhatsApp pairing and delivery have not been tested; doctor never sends')
    if os.name != 'nt' and (home/'.env').stat().st_mode & 0o077:
        errors.append('Private configuration must have owner-only permissions')
    if os.name == 'nt':
        warnings.append('Windows privacy relies on the private directory ACLs')
    warnings.append('Dividend financial reviews and verified declaration dates still require maintenance')
    coverage = {}
    event_path = Path(values['MARKET_EVENTS_DB_PATH'])
    if event_path.is_file():
        try:
            with closing(sqlite3.connect(event_path.as_uri()+'?mode=ro', uri=True, timeout=2)) as conn:
                for source, raw in conn.execute('SELECT source,data_json FROM market_event_health'):
                    item = json.loads(raw)
                    coverage[source] = {key: item.get(key) for key in ('status', 'last_attempt_at', 'last_success_at')}
        except (sqlite3.Error, ValueError):
            warnings.append('Existing source health could not be read')
    return {'ok': True, 'status': 'error' if errors else 'degraded' if warnings else 'ready',
            'ready': not errors and keys['ALPACA_API_KEY'] and keys['ALPACA_SECRET_KEY'],
            'home': str(home), 'initialized': profile['initialized'], 'paper_only': True, 'loopback_only': True, 'runtime': runtime,
            'key_presence': keys, 'books': books, 'source_coverage': coverage,
            'errors': errors, 'warnings': warnings, 'network_probes': False, 'messages_sent': False,
            'model_calls': False}


def _recipient(values):
    owner = values.get('OPENCLAW_WHATSAPP_TARGET', '')
    if not re.fullmatch(r'\+[1-9]\d{7,14}', owner) or values.get('OPENCLAW_ALLOWED_TARGETS') != owner:
        raise RuntimeErrorSafe('Configure one valid owner recipient before enabling WhatsApp')
    return owner


def configure(args):
    home = _home(args.home)
    _, values = _profile(home)
    key = args.key
    if key not in CONFIGURE_KEYS:
        raise RuntimeErrorSafe('That setting is not configurable; paper protections, funding and state paths are fixed')
    if args.from_env:
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', args.from_env) or args.from_env not in os.environ:
            raise RuntimeErrorSafe('The explicitly named environment value is unavailable')
        value = os.environ[args.from_env]
    elif args.prompt or sys.stdin.isatty():
        value = getpass.getpass('New private configuration value: ')
    else:
        value = sys.stdin.read(8193).rstrip('\r\n')
    if len(value) > 4096 or any(char in value for char in '\r\n\0'):
        raise RuntimeErrorSafe('Configuration values must be bounded single-line text')
    if key == 'OPENCLAW_WHATSAPP_TARGET':
        values.update(OPENCLAW_WHATSAPP_TARGET=value, OPENCLAW_ALLOWED_TARGETS=value)
        _recipient(values)
    elif key in {'OPENCLAW_ENABLED', 'MACRO_CONTEXT_ENABLED'}:
        if value.lower() not in {'true', 'false'}:
            raise RuntimeErrorSafe('This setting requires true or false')
        values[key] = value.lower()
        if key == 'OPENCLAW_ENABLED' and value.lower() == 'true':
            _recipient(values)
    elif key.endswith('_TIME'):
        if not re.fullmatch(r'(?:[01]\d|2[0-3]):[0-5]\d', value):
            raise RuntimeErrorSafe('Schedule times must use HH:MM')
        values[key] = value
    elif key in {'OPENCLAW_STATE_DIR', 'OPENCLAW_CONFIG_PATH'}:
        values[key] = _selector_path(value)
    elif key == 'OPENCLAW_ACCOUNT':
        if not re.fullmatch(r'[A-Za-z0-9_.:\-]{1,80}', value):
            raise RuntimeErrorSafe('Choose a single explicit OpenClaw account name')
        values[key] = value
    elif key == 'MARKET_DATA_PRIMARY':
        if value not in {'alpaca', 'yahoo', 'stooq', 'alpha_vantage'}:
            raise RuntimeErrorSafe('Choose a supported market-data provider')
        values[key] = value
    elif key == 'ALPACA_DATA_FEED':
        if value not in {'iex', 'sip'}:
            raise RuntimeErrorSafe('Choose an existing entitled Alpaca feed')
        values[key] = value
    else:
        values[key] = value
    _write_env(home/'.env', values)
    return {'ok': True, 'setting': key, 'value_disclosed': False, 'messages_sent': False,
            'restart_required': True, 'note': 'No account, subscription or WhatsApp connection was created'}


def launch(args):
    home = _home(args.home)
    profile, values = _profile(home)
    app = _app_path(args, profile)
    host = getattr(args, 'host', '127.0.0.1')
    if host not in {'127.0.0.1', 'localhost', '::1'}:
        raise RuntimeErrorSafe('The portable dashboard can bind only to loopback')
    port = getattr(args, 'port', 5001)
    if not 1 <= port <= 65535:
        raise RuntimeErrorSafe('Port must be between 1 and 65535')
    if not all(book['available'] for book in status(args)['books'].values()):
        raise RuntimeErrorSafe('Initialize both paper books before starting a runtime')
    prelude = 'import sys,os,time; sys.path.insert(0,sys.argv[1]); time.tzset() if hasattr(time,"tzset") else None; '
    if args.command == 'serve':
        code = prelude + '''from wsgi import app
try:
    from waitress import serve
except ImportError:
    print('Waitress is unavailable; using the loopback-only Flask development server',flush=True)
    app.run(host=sys.argv[2],port=int(sys.argv[3]),debug=False,use_reloader=False)
else:
    serve(app,host=sys.argv[2],port=int(sys.argv[3]),threads=4)
'''
        extra = [host, str(port)]
    else:
        code = prelude + 'import runpy; sys.argv=["daily_digest_runner.py"]; runpy.run_module("daily_digest_runner",run_name="__main__")'
        extra = []
    log = home/'logs'/(args.command+'.console.log')
    with log.open('a', encoding='utf-8') as output:
        process = subprocess.Popen([_python(home, getattr(args, 'python', None)), '-c', code, str(app), *extra],
                                   cwd=home/'work', env=child_environment(home, app, values),
                                   stdout=output, stderr=subprocess.STDOUT)
        print(json.dumps({'ok': True, 'command': args.command, 'pid': process.pid,
                          'paper_only': True, 'log': str(log), 'foreground': True}), flush=True)
        try:
            return process.wait()
        except KeyboardInterrupt:
            process.terminate()
            return process.wait()


def backup(args):
    home = _home(args.home)
    profile, values = _profile(home)
    output = _home(args.output)
    if output.exists():
        raise RuntimeErrorSafe('Backup output already exists; it was not overwritten')
    paths = []
    for directory in (home/'data', home/'work'):
        for path in directory.rglob('*.db'):
            if path.is_file() and not path.is_symlink() and _inside(path, home):
                paths.append(path)
    if len(paths) > 100:
        raise RuntimeErrorSafe('Too many databases for one bounded backup')
    with tempfile.TemporaryDirectory() as temporary:
        snapshots = []
        for index, path in enumerate(paths):
            target = Path(temporary)/(str(index)+'.db')
            with closing(sqlite3.connect(path.as_uri()+'?mode=ro', uri=True, timeout=3)) as source, \
                    closing(sqlite3.connect(target)) as destination:
                source.backup(destination)
            snapshots.append((target, str(path.relative_to(home)).replace('\\', '/')))
        descriptor = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, 'wb') as handle, zipfile.ZipFile(handle, 'w', zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('profile.json', json.dumps(profile, indent=2))
            public = {key: value for key, value in values.items() if key not in SECRET_KEYS
                      and key not in {'OPENCLAW_WHATSAPP_TARGET', 'OPENCLAW_ALLOWED_TARGETS', 'OPENCLAW_ACCOUNT'}}
            archive.writestr('configuration-without-credentials.json', json.dumps(public, indent=2))
            for path, name in snapshots:
                archive.write(path, name)
    return {'ok': True, 'output': str(output), 'databases': len(paths), 'credentials_included': False,
            'basis': 'Consistent snapshot of each database; not an atomic transaction across databases'}


class SafeParser(argparse.ArgumentParser):
    def error(self, message):
        raise RuntimeErrorSafe('Invalid arguments; use --help. Configuration values belong in stdin, --prompt or --from-env')


def parser():
    root = SafeParser(description=__doc__)
    commands = root.add_subparsers(dest='command', required=True, parser_class=SafeParser)
    for name in ('init', 'initialize', 'doctor', 'serve', 'scheduler', 'status', 'configure', 'backup'):
        command = commands.add_parser(name)
        command.add_argument('--home', required=True)
        if name in {'init', 'initialize', 'doctor', 'serve', 'scheduler'}:
            command.add_argument('--app-path')
            command.add_argument('--python')
        if name == 'init':
            command.add_argument('--trading-capital', default='25000')
            command.add_argument('--dividend-capital', default='25000')
            command.add_argument('--start-date')
            command.add_argument('--configure-only', action='store_true')
        if name == 'serve':
            command.add_argument('--host', default='127.0.0.1')
            command.add_argument('--port', type=int, default=5001)
        if name == 'configure':
            command.add_argument('--key', required=True)
            source = command.add_mutually_exclusive_group()
            source.add_argument('--from-env')
            source.add_argument('--prompt', action='store_true')
        if name == 'backup':
            command.add_argument('--output', required=True)
    return root


def main(argv=None):
    try:
        args = parser().parse_args(argv)
        actions = {'init': init_home, 'initialize': initialize, 'doctor': doctor, 'status': status,
                   'configure': configure, 'backup': backup}
        if args.command in {'serve', 'scheduler'}:
            return launch(args)
        print(json.dumps(actions[args.command](args), sort_keys=True))
        return 0
    except (RuntimeErrorSafe, OSError) as error:
        reason = str(error) if isinstance(error, RuntimeErrorSafe) else 'Local filesystem or process operation failed'
        print(json.dumps({'ok': False, 'error': reason, 'secrets_disclosed': False}))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
