"""Exercise automatic watchlist quote updates independently of paper research."""

from pathlib import Path
import shutil
import subprocess
import unittest


@unittest.skipUnless(shutil.which('node'), 'Node is required for dashboard behavior checks')
class WatchlistLiveViewTests(unittest.TestCase):
    def test_prices_refresh_without_research_mutation_and_preserve_timestamp_order(self):
        template = Path(__file__).resolve().parents[1] / 'templates' / 'dashboard.html'
        harness = r'''
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
assert.ok(!html.includes('<th>SL</th>'));
assert.ok(html.includes('Stop-loss price'));
const start = html.indexOf('let _watchlistLoading = false;');
const end = html.indexOf('// End watchlist rendering.', start);
assert.ok(start > 0 && end > start);
let now = Date.parse('2026-12-29T15:00:00Z');
class Clock extends Date { constructor(...args) { super(...(args.length ? args : [now])); } static now() { return now; } }
const nodes = {};
class Element {
    constructor() { this.value = ''; this.textContent = ''; this.innerHTML = ''; }
    querySelector(selector) { return selector === 'table' && this.innerHTML.includes('<table>') ? {} : null; }
}
const document = {hidden: false, handlers: {}, getElementById: id => nodes[id] ||= new Element(),
    addEventListener(name, handler) { this.handlers[name] = handler; }};
document.getElementById('sort-select').value = 'price-desc';
document.getElementById('horizon-select').value = 'WEEK';
const timers = new Map(); let timerId = 0;
const requests = [];
let mode = 'ok', deferred = null, version = 0;
const at = offset => new Date(now + offset).toISOString();
const research = [{symbol:'AAPL', action:'BUY', current_price:100, confidence:45, stop_loss:95, take_profit:112.5},
    {symbol:'MSFT', action:'HOLD', current_price:200, confidence:30, stop_loss:190, take_profit:220}];
const encode = value => String(value ?? '').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
function quotePayload(url) {
    const symbols = decodeURIComponent(url.split('symbols=')[1]).split(',');
    return {feed_basis:'IEX partial exchange coverage <unsafe>', quotes:symbols.map(symbol => ({symbol,
        price:symbol === 'AAPL' ? 105 + version : symbol === 'MSFT' ? 205 + version : 50,
        observed_at:at(mode === 'older' ? -10000 : mode === 'stale' ? -60000 : -1000), feed:'iex',
        change_pct:1.25, quote_kind:symbol==='MSFT'?'bid_ask_midpoint':'latest_trade', delayed:mode === 'stale'}))};
}
async function fetch(url, options = {}) {
    requests.push({url, options});
    if (url.startsWith('/api/watchlist/recommendations')) return {ok:true, json:async()=>({recommendations:research,
        cached:true, generated_at:'2026-12-29T14:50:00Z'})};
    assert.ok(url.startsWith('/api/watchlist/quotes?symbols='), url);
    assert.equal(options.cache,'no-store');
    if (mode === 'fail') throw new Error('Source unavailable');
    if (mode === 'defer') return new Promise((resolve,reject) => {
        deferred = {signal:options.signal, resolve:() => resolve({ok:true,json:async()=>quotePayload(url)})};
        options.signal.addEventListener('abort',()=>reject(Object.assign(new Error('aborted'),{name:'AbortError'})),{once:true});
    });
    return {ok:true,json:async()=>quotePayload(url)};
}
const context = {document, fetch, Date:Clock, AbortController, Promise, Map, Set, console,
    setTimeout(callback, delay) { const id = ++timerId; timers.set(id,{callback,delay}); return id; },
    clearTimeout(id) { timers.delete(id); }, escapeHtml:encode};
context.globalThis = context;
vm.createContext(context);
vm.runInContext(html.slice(start,end),context);
vm.runInContext('globalThis.state=watchlistQuoteView; globalThis.rows=()=>_watchlistData; globalThis.setRows=rows=>{_watchlistData=rows;renderWatchlistTable();};',context);
(async()=>{
    context.setRows(research);
    const saved = JSON.stringify(research);
    context.startWatchlistQuoteUpdates();
    await context.refreshWatchlistQuotes();
    assert.ok(nodes['watchlist-table'].innerHTML.includes('$105.00'));
    assert.ok(nodes['watchlist-table'].innerHTML.includes('$205.00'));
    assert.ok(nodes['watchlist-table'].innerHTML.includes('Observed quote'));
    assert.ok(nodes['watchlist-table'].innerHTML.includes('Last trade'));
    assert.ok(nodes['watchlist-table'].innerHTML.includes('Indicative bid/ask midpoint'));
    assert.ok(nodes['watchlist-table'].innerHTML.includes('1.25%'));
    assert.ok(nodes['watchlist-quote-status'].textContent.includes('IEX partial exchange coverage <unsafe>'));
    assert.ok([...timers.values()].some(timer=>timer.delay===5000));
    assert.equal(JSON.stringify(context.rows()),saved);
    assert.equal(requests.filter(request=>!request.url.startsWith('/api/watchlist/quotes')).length,0);
    // A cached research refresh must not undo a newer quote or change its source timestamp.
    const observed = context.state.quotes.get('AAPL').observed_at;
    await context.refreshWatchlist();
    assert.ok(nodes['watchlist-table'].innerHTML.includes('$105.00'));
    assert.ok(nodes['watchlist-research-status'].textContent.includes('cached assessment'));
    assert.ok(!nodes['watchlist-research-status'].textContent.includes('time unavailable'));
    assert.equal(context.state.quotes.get('AAPL').observed_at,observed);
    mode='older'; version=20;
    await context.refreshWatchlistQuotes();
    assert.ok(nodes['watchlist-table'].innerHTML.includes('$105.00'));
    assert.equal(context.state.quotes.get('AAPL').observed_at,observed);
    mode='defer';
    const before=requests.length;
    const first=context.refreshWatchlistQuotes(), second=context.refreshWatchlistQuotes();
    assert.equal(requests.length,before+1);
    deferred.resolve(); await Promise.all([first,second]);
    mode='fail';
    await context.refreshWatchlistQuotes();
    assert.ok(nodes['watchlist-table'].innerHTML.includes('$125.00'));
    assert.ok(nodes['watchlist-table'].innerHTML.includes('Last quote · update unavailable'));
    assert.ok(nodes['watchlist-quote-status'].textContent.includes('unavailable'));
    assert.equal(JSON.stringify(context.rows()),saved);
    now += 61000;
    mode='stale';
    await context.refreshWatchlistQuotes();
    assert.ok(nodes['watchlist-table'].innerHTML.includes('Stale quote · delayed'));
    mode='defer';
    const timedOut=context.refreshWatchlistQuotes();
    [...timers.values()].find(timer=>timer.delay===10000).callback();
    await timedOut;
    assert.ok(nodes['watchlist-table'].innerHTML.includes('Last quote · update unavailable'));
    document.hidden=true;
    const paused=requests.length;
    context.handleWatchlistVisibility(); await context.refreshWatchlistQuotes();
    assert.equal(requests.length,paused); assert.equal(context.state.timer,null);
    document.hidden=false; mode='defer';
    const pending=context.refreshWatchlistQuotes();
    const priorPrice=context.state.quotes.get('AAPL').price;
    context.setRows([{symbol:'NVDA',current_price:80,action:'BUY',confidence:50,stop_loss:75,take_profit:92}]);
    assert.equal(deferred.signal.aborted,true);
    await pending;
    assert.ok(!context.state.quotes.has('AAPL'));
    assert.ok(!nodes['watchlist-table'].innerHTML.includes('$'+priorPrice.toFixed(2)));
    mode='ok'; await context.refreshWatchlistQuotes();
    assert.ok(nodes['watchlist-table'].innerHTML.includes('$50.00'));
    // Every row gets a quote even when the research universe needs multiple batches.
    context.setRows(Array.from({length:65},(_,i)=>({symbol:'S'+i,current_price:1})));
    const batchesBefore=requests.length;
    await context.refreshWatchlistQuotes();
    assert.equal(requests.length,batchesBefore+2);
    assert.equal(context.state.quotes.size,65);
    assert.ok(requests.slice(batchesBefore).every(row=>decodeURIComponent(row.url.split('symbols=')[1]).split(',').length<=50));
    context.state.started=false;
})().catch(error=>{console.error(error);process.exitCode=1;});
'''
        result = subprocess.run([shutil.which('node'), '-e', harness, str(template)],
                                capture_output=True, text=True, timeout=25)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
