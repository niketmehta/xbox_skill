"""Run the dashboard's market view against a small DOM and deterministic requests."""

from pathlib import Path
import shutil
import subprocess
import unittest


@unittest.skipUnless(shutil.which('node'), 'Node is required for dashboard behavior checks')
class DashboardLiveViewTests(unittest.TestCase):
    def test_observed_values_chart_safe_events_and_polling_lifecycle(self):
        template = Path(__file__).resolve().parents[1] / 'templates' / 'dashboard.html'
        harness = r'''
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const start = html.indexOf('// Live market view');
const end = html.indexOf('// End live market view', start);
assert.ok(start > 0 && end > start);
assert.ok(html.includes('background: #050505'));
assert.ok(html.includes('Paper equity estimate'));
assert.ok(html.includes('Legacy sandbox history'));
assert.ok(html.includes('excluded from their {{ paper_capital.combined }} starting capital'));
const nodes = {};
function descendants(element) { return element.children.flatMap(child => [child, ...descendants(child)]); }
class Element {
    constructor(tag) { this.tagName = tag; this.children = []; this.attributes = {}; this.dataset = {}; this.style = {}; this.handlers = {}; this.hidden = false; this._text = ''; }
    set textContent(value) { this._text = String(value); this.children = []; }
    get textContent() { return this._text + this.children.map(child => child.textContent).join(' '); }
    set innerHTML(value) { throw new Error('Live view must render external text with DOM text nodes'); }
    append(...children) { this.children.push(...children); }
    replaceChildren(...children) { this.children = []; this._text = ''; this.append(...children); }
    setAttribute(key, value) { this.attributes[key] = String(value); if (key === 'id') nodes[value] = this; }
    querySelector(selector) { return descendants(this).find(node => selector.startsWith('.') && String(node.className || '').split(' ').includes(selector.slice(1))) || null; }
    addEventListener(key, handler) { this.handlers[key] = handler; }
    getBoundingClientRect() { return {width: 1000, height: 310, left: 0, top: 0}; }
}
const ranges = ['1D', '1W', 'ALL'].map(range => { const button = new Element('button'); button.dataset.liveRange = range; return button; });
const document = {hidden: false, handlers: {}, createElement: tag => new Element(tag),
    createElementNS: (ns, tag) => new Element(tag), getElementById: id => nodes[id] ||= new Element('div'),
    querySelectorAll: selector => selector === '[data-live-range]' ? ranges : [],
    addEventListener(name, handler) { this.handlers[name] = handler; }};
const timers = new Map(); let timerId = 0;
function setTimeoutFake(fn, delay) { timers.set(++timerId, {fn, delay}); return timerId; }
function clearTimeoutFake(id) { timers.delete(id); }
const now = Date.now() - 1000;
const stamp = offset => new Date(now + offset).toISOString();
const eventPayload = {enabled: true, events: [], calendar: [], health: {status: 'available'}};
const payload = {as_of: stamp(0), market: {is_open: false, session_date: stamp(0).slice(0, 10)},
    portfolios: {trading: {initial_capital: 25000, cash: 15000, equity: 25125, total_pnl: 125, positions_count: 1, observed_at: stamp(-10000), marks_stale: false},
        dividend: {initial_capital: 25000, cash: 25000, equity: 25000, total_pnl: 0, positions_count: 0, observed_at: null, marks_stale: false}},
    quotes: [{symbol: 'SPY', price: 600, change_pct: 1.23, observed_at: stamp(-10000), source: 'Alpaca', feed: 'iex', data_status: 'available', is_stale: false},
        {symbol: 'NVDA', price: 100, change_pct: 8, observed_at: stamp(-86400000), source: 'Alpaca', feed: 'iex', data_status: 'stale', is_stale: true},
        {symbol: '<script>', price: 1, change_pct: 4, data_status: 'available', is_stale: false}],
    history: {points: [], basis: 'Observed snapshots only; no invented history'}, events: eventPayload};
const requests = []; let mode = 'ok', deferred = null;
const response = data => ({ok: true, json: async () => data});
async function fetch(url, options = {}) {
    requests.push({url, options});
    if (mode === 'fail') return {ok: false};
    if (mode === 'defer') return new Promise((resolve, reject) => {
        deferred = {resolve: () => resolve(response(payload)), signal: options.signal};
        options.signal.addEventListener('abort', () => reject(new Error('Aborted')));
    });
    if (url.startsWith('/api/market/live?window=')) return response(payload);
    if (url === '/api/events') return response(eventPayload);
    throw new Error('Unexpected request ' + url);
}
const context = {document, fetch, Date, Intl, Number, String, Object, Array, Set, Map, JSON, Math, Promise, URL,
    AbortController, encodeURIComponent, setTimeout: setTimeoutFake, clearTimeout: clearTimeoutFake, console};
context.globalThis = context;
vm.createContext(context);
vm.runInContext(html.slice(start, end), context);
const state = vm.runInContext('liveMarketView', context);
(async () => {
    context.renderLiveMarket(payload);
    assert.equal(nodes['live-combined-value'].textContent, '$50,125.00');
    assert.ok(nodes['live-combined-note'].textContent.includes('$50,000.00 starting capital'));
    assert.ok(nodes['live-combined-note'].textContent.includes('$40,000.00 in cash'));
    assert.ok(nodes['live-combined-change'].textContent.includes('+$125.00'));
    assert.equal(nodes['live-market-state'].textContent, 'Market closed');
    assert.ok(nodes['live-dividend-note'].textContent.includes('All cash'));
    assert.equal(nodes['live-quote-rail'].children.length, 2);
    assert.ok(nodes['live-quote-rail'].children[0].textContent.includes('Last market observation'));
    assert.ok(!nodes['live-quote-rail'].children[1].textContent.includes('8.00%'));
    assert.ok(nodes['live-quote-rail'].children[1].textContent.includes('$100.00'));
    context.renderLiveMarket({...payload, four_sleeve_paper: {status: 'awaiting_first_close', start_date: '2027-01-04',
        initial_capital: 50000, equity: 50000, cash: 50000, total_pnl: 0, capital_per_sleeve: 12500,
        allocations: {vti: {VTI: 1}, dividends: {SCHD: .6, DGRO: .4}, rotation: {SGOV: 1}, treasury: {SGOV: 1}},
        pending_rebalances: [{execution_date: '2027-01-04', target_weights: {SGOV: 1}}]}});
    assert.equal(nodes['live-combined-value'].textContent, '$50,000.00');
    assert.equal(nodes['four-sleeve-positions'].children.length, 4);
    assert.ok(nodes['four-sleeve-positions'].textContent.includes('SCHD 60% + DGRO 40%'));
    assert.ok(nodes['four-sleeve-next'].textContent.includes('SGOV 100%'));
    context.renderLiveMarket(payload);
    assert.equal(nodes['live-chart-empty'].hidden, false);
    assert.equal(descendants(nodes['live-equity-chart']).filter(node => node.tagName === 'path').length, 0);
    assert.equal(context.liveMoney(null), '\u2014');
    assert.equal(context.liveNumber(false), null);
    assert.equal(context.liveNumber(' '), null);
    assert.ok(context.liveDate('2027-01-01').includes('Jan 1'));
    const basePoint = {observed_at: stamp(-1000), trading_equity: 25125, dividend_equity: 25000, combined_equity: 50125};
    const normalized = context.normalizeLiveHistory([basePoint, {...basePoint}, {observed_at: 'invalid', combined_equity: 99},
        {observed_at: stamp(99999999), combined_equity: 99}]);
    assert.equal(normalized.length, 1);
    state.points = normalized;
    context.renderLiveChart();
    assert.equal(nodes['live-chart-empty'].hidden, true);
    assert.equal(descendants(nodes['live-equity-chart']).filter(node => node.tagName === 'path').length, 0);
    assert.ok(nodes['live-equity-chart'].textContent.includes('First saved observation'));
    context.showLiveChartPoint(0, 10000);
    assert.equal(nodes['live-chart-tooltip'].hidden, false);
    assert.ok(nodes['live-chart-tooltip'].textContent.includes('$50,125.00'));
    assert.equal(nodes['live-chart-tooltip'].style.left, '770px');
    state.points = context.normalizeLiveHistory([{...basePoint, observed_at: stamp(-86400000 * 10)},
        {...basePoint, observed_at: stamp(-86400000 * 2)}, {...basePoint, observed_at: stamp(-10000)}, basePoint]);
    assert.equal(context.liveHistoryWindow(state.points, 'ALL').length, 4);
    assert.equal(context.liveHistoryWindow(state.points, '1W').length, 3);
    context.setLiveChartRange('ALL');
    assert.equal(state.visiblePoints.length, 4);
    assert.equal(ranges[2].attributes['aria-pressed'], 'true');
    const line = descendants(nodes['live-equity-chart']).find(node => node.tagName === 'path' && node.attributes.fill === 'none');
    assert.equal((line.attributes.d.match(/L/g) || []).length, 3);
    assert.equal(context.liveSourceUrl('javascript:alert(1)', true), null);
    assert.equal(context.liveSourceUrl('https://user:secret@sec.gov/report', true), null);
    assert.equal(context.liveSourceUrl('https://127.0.0.1/report', true), null);
    assert.equal(context.liveSourceUrl('https://example.localhost/report', true), null);
    assert.equal(context.liveSourceUrl('https://unknown.example/story'), null);
    assert.equal(context.liveSourceUrl('https://unknown.example/story', true), 'https://unknown.example/story');
    context.renderLiveEvents({enabled: true, health: {status: 'partial'}, events: [{title: '<img src=x onerror=bad()>',
        summary: '<script>bad()</script>', source: 'Alpaca', url: 'https://unknown.example/story', url_verified: true,
        published_at: stamp(0), material: true, paper_action: {action: 'WAIT', reason: 'Fresh checks required'}}],
        calendar: [{title: 'FOMC meeting', scheduled_at: '2027-01-01', source: 'Federal Reserve', url: 'https://federalreserve.gov/calendar'}]});
    assert.ok(nodes['live-events-list'].textContent.includes('<img src=x onerror=bad()>'));
    assert.ok(nodes['live-events-list'].textContent.includes('Fresh checks required'));
    const link = descendants(nodes['live-events-list']).find(node => node.tagName === 'a');
    assert.equal(link.rel, 'noopener noreferrer nofollow');
    assert.equal(link.target, '_blank');
    assert.ok(nodes['live-calendar-list'].textContent.includes('FOMC meeting'));
    assert.ok(nodes['live-calendar-list'].textContent.includes('Jan 1'));
    assert.ok(nodes['live-calendar-list'].textContent.includes('time unconfirmed'));
    assert.equal(nodes['live-events-health'].textContent, 'Some sources need attention');
    context.renderLiveEvents({enabled: true, health: {status: 'partial'},
        events: [{title: 'Issuer update', source: 'issuer_ir', status: 'informational', updated_at: stamp(0)}], calendar: []});
    assert.ok(nodes['live-events-list'].textContent.includes('publication time unconfirmed'));
    state.range = '1D';
    mode = 'defer';
    const before = requests.length;
    const first = context.refreshLiveMarket();
    const second = context.refreshLiveMarket();
    assert.equal(requests.length, before + 1);
    assert.equal(requests.at(-1).url, '/api/market/live?window=1D');
    deferred.resolve();
    await Promise.all([first, second]);
    mode = 'fail';
    await context.refreshLiveMarket();
    assert.equal(nodes['live-combined-value'].textContent, '$50,125.00');
    assert.equal(nodes['live-market-state'].textContent, 'Market update unavailable');
    assert.ok(nodes['live-refresh-status'].textContent.includes('Update unavailable'));
    assert.ok(!nodes['live-quote-rail'].textContent.includes('1.23%'));
    state.eventsFetchedAt = 0;
    await context.refreshLiveEvents();
    assert.ok(nodes['live-events-health'].textContent.includes('update unavailable'));
    assert.ok(nodes['live-events-list'].textContent.includes('Verified news is unavailable.'));
    document.hidden = true;
    const pausedCount = requests.length;
    await context.refreshLiveMarket();
    assert.equal(requests.length, pausedCount);
    document.hidden = false;
    mode = 'defer';
    state.started = true;
    const pending = context.refreshLiveMarket();
    document.hidden = true;
    context.handleLiveVisibility();
    assert.equal(deferred.signal.aborted, true);
    await pending;
    assert.equal(state.timer, null);
    mode = 'ok'; document.hidden = false;
    context.handleLiveVisibility();
    await state.inFlight;
    assert.ok([...timers.values()].some(timer => timer.delay === 15000));
    context.setLiveChartRange('1W');
    await state.inFlight;
    assert.equal(requests.filter(request => request.url.startsWith('/api/market/live')).at(-1).url, '/api/market/live?window=1W');
    state.started = false;
})().catch(error => { console.error(error); process.exitCode = 1; });
'''
        result = subprocess.run([shutil.which('node'), '-e', harness, str(template)],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
