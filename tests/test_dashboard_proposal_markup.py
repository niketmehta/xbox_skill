"""Exercise the real dashboard action handlers without network or a browser."""

from pathlib import Path
import shutil
import subprocess
import unittest


@unittest.skipUnless(shutil.which('node'), 'Node is required for dashboard behavior checks')
class DashboardProposalBehaviorTests(unittest.TestCase):
    def test_proposal_gates_safe_rendering_and_distinct_actual_fill_payloads(self):
        template = Path(__file__).resolve().parents[1] / 'templates' / 'dashboard.html'
        harness = r'''
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const crypto = require('node:crypto').webcrypto;
const html = fs.readFileSync(process.argv[1], 'utf8');
assert.ok(html.includes('id="dividend-candidates-table"'));
assert.ok(!html.includes('id="dividend-plan"'));
assert.ok(!html.includes('id="dividend-safety-rows"'));
const start = html.indexOf('const paperProposalActions = new Set();');
const end = html.indexOf('async function refreshCampaign()', start);
assert.ok(start > 0 && end > start);
assert.match(html, /id="paper-proposal-panel"[^>]*\bhidden\b/);
assert.match(html, /id="actual-holdings-panel"[^>]*\bhidden\b/);
function descendants(element) {
    return element.children.flatMap(child => [child, ...descendants(child)]);
}
class Element {
    constructor(tag) { this.tagName = tag; this.children = []; this.dataset = {}; this.handlers = {}; this._text = ''; this.open = false; this.hidden = false; }
    set textContent(value) { this._text = String(value); this.children = []; }
    get textContent() { return this._text + this.children.map(child => child.textContent).join(' '); }
    set innerHTML(value) { throw new Error('Untrusted proposal/holding content must not use innerHTML'); }
    append(...children) { for (const child of children) { child.parentElement = this; this.children.push(child); } }
    replaceChildren(...children) { this.children = []; this._text = ''; this.append(...children); }
    addEventListener(name, handler) { this.handlers[name] = handler; }
    querySelector(selector) { return descendants(this).find(child => selector === 'details[open]' && child.tagName === 'details' && child.open) || null; }
    reportValidity() { return true; }
}
const nodes = {};
const document = {
    createElement: tag => new Element(tag),
    getElementById: id => nodes[id] ||= new Element('div'),
    querySelectorAll: selector => Object.values(nodes).flatMap(node => descendants(node))
        .filter(node => selector === '[data-proposal-action]' && node.dataset.proposalAction
            || selector === '[data-actual-trade]' && node.dataset.actualTrade)
};
const future = new Date(Date.now() + 600000).toISOString();
const past = new Date(Date.now() - 600000).toISOString();
const record = (id, symbol, status, valid_until = future) => ({id: id.repeat(32), book: 'trading', symbol,
    status, valid_until, quantity: 10, max_price: 100, stop_loss: 95, target_price: 112.5,
    reason: '<img src=x onerror=bad()>', created_at: new Date().toISOString()});
const proposals = [record('a', 'AAPL', 'OPEN'), record('b', 'MSFT', 'PENDING_DELIVERY'),
    record('c', 'NVDA', 'OPEN', past), record('d', 'PG', 'FILLED', past)];
const requests = [];
let firstSaleFails = true;
let proposalsEnabled = true;
let actualEnabled = true;
let includeModeFlags = true;
const response = data => ({ok: true, json: async () => data});
async function fetch(url, options = {}) {
    const body = options.body ? JSON.parse(options.body) : null;
    requests.push({url, method: options.method || 'GET', body});
    if (url === '/api/paper-proposals') return response({proposals,
        ...(includeModeFlags ? {enabled: proposalsEnabled, actual_holdings_enabled: actualEnabled} : {})});
    if (url.endsWith('/approve')) {
        assert.deepEqual(body, {acknowledge_proposal: true});
        proposals[0].status = 'FILLED';
        return response({status: 'FILLED'});
    }
    if (url === '/api/confirmed-holdings/buy') return response({recorded: true});
    if (url === '/api/confirmed-holdings/sell') {
        if (firstSaleFails) { firstSaleFails = false; throw new Error('Uncertain response'); }
        return response({recorded: true});
    }
    if (url === '/api/confirmed-holdings') return response({positions: [], alerts: [],
        ...(includeModeFlags ? {enabled: actualEnabled} : {})});
    if (url === '/api/dividends/safety') return response({checks: {O: {status: 'UNKNOWN', eligible: false,
        reasons: ['Current payout coverage unavailable', '<img src=x onerror=bad()>']}}});
    throw new Error('Unexpected URL ' + url);
}
const context = {document, fetch, crypto, Date, Intl, Number, String, Object, Array, Set, JSON,
    Promise, Uint8Array, encodeURIComponent, console,
    refreshCampaign: async () => {}, refreshDividendPortfolio: async () => {}};
context.globalThis = context;
vm.createContext(context);
vm.runInContext(html.slice(start, end), context);
function card(symbol) { return nodes['paper-proposal-list'].children.find(node => node.textContent.includes('— ' + symbol)); }
function approve(symbol) { return descendants(card(symbol)).find(node => node.tagName === 'button' && node.dataset.proposalAction === 'approve'); }
function formInputs(details) { return descendants(details).filter(node => node.tagName === 'input'); }
function formOf(details) { return descendants(details).find(node => node.tagName === 'form'); }
function fillActualForm(details, quantity, price, checked) {
    const inputs = formInputs(details);
    inputs[0].value = String(quantity); inputs[1].value = String(price); inputs[3].checked = checked;
    return formOf(details);
}
(async () => {
    await context.refreshPaperProposals();
    assert.equal(nodes['paper-proposal-panel'].hidden, false);
    await context.refreshConfirmedHoldings();
    assert.equal(nodes['actual-holdings-panel'].hidden, false);
    assert.equal(context.paperMoney(null), 'Unknown');
    assert.equal(context.paperMoney(false), 'Unknown');
    assert.equal(context.paperProposalReady({...proposals[0], max_price: null}), false);
    assert.equal(approve('AAPL').disabled, false);
    assert.equal(approve('MSFT').disabled, false);
    for (const symbol of ['NVDA', 'PG']) assert.equal(approve(symbol).disabled, true);
    assert.ok(card('AAPL').textContent.includes('<img src=x onerror=bad()>'));
    const postsBefore = requests.filter(request => request.method === 'POST').length;
    await context.submitPaperProposalAction(proposals[2], 'approve');
    assert.equal(requests.filter(request => request.method === 'POST').length, postsBefore);
    await context.submitPaperProposalAction(proposals[0], 'approve');
    assert.equal(approve('AAPL').disabled, true);
    const buy = context.actualTradeRecordForm('BUY', proposals[0]);
    const buyForm = fillActualForm(buy, .5, 123.45, false);
    await buyForm.handlers.submit({preventDefault() {}});
    assert.equal(requests.filter(request => request.url === '/api/confirmed-holdings/buy').length, 0);
    formInputs(buy)[3].checked = true;
    await buyForm.handlers.submit({preventDefault() {}});
    const actualBuy = requests.find(request => request.url === '/api/confirmed-holdings/buy').body;
    assert.equal(actualBuy.confirmed_actual_fill, true);
    assert.equal(actualBuy.quantity, .5);
    assert.equal(actualBuy.entry_price, 123.45);
    assert.equal(actualBuy.proposal_id, proposals[0].id);
    assert.ok(actualBuy.entry_at.endsWith('Z'));
    const sell = context.actualTradeRecordForm('SELL', {book: 'trading', symbol: 'AAPL', quantity: .5});
    const sellForm = fillActualForm(sell, .25, 141, true);
    await sellForm.handlers.submit({preventDefault() {}});
    await sellForm.handlers.submit({preventDefault() {}});
    const sales = requests.filter(request => request.url === '/api/confirmed-holdings/sell');
    assert.equal(sales.length, 2);
    assert.equal(sales[0].body.event_id, sales[1].body.event_id);
    assert.equal(sales[0].body.confirmed_actual_fill, true);
    assert.equal(sales[0].body.quantity, .25);
    assert.equal(sales[0].body.exit_price, 141);
    await context.refreshDividendSafety();
    const quality = nodes['dividend-candidate-rows'].textContent;
    assert.ok(quality.includes('UNKNOWN'));
    assert.ok(quality.includes('Wait / review required'));
    assert.ok(quality.includes('Current payout coverage unavailable'));
    assert.ok(quality.includes('<img src=x onerror=bad()>'));
    vm.runInContext('globalThis.candidateState = dividendCandidateView;', context);
    const initial = ['O','ADC','MAIN','ARCC','VZ','XOM','DUK','JNJ','PG','KO'];
    context.candidateState.plan = initial.map(symbol=>({symbol,sector:'Initial sector',weight_pct:10,budget:2500}));
    context.candidateState.universe = initial.map(symbol=>({symbol,allocation_role:'initial'})).concat([
        {symbol:'ABBV',sector:'Health Care',allocation_role:'replacement'},
        {symbol:'PEP',sector:'Consumer Staples',allocation_role:'replacement'}]);
    context.candidateState.checks = {...context.candidateState.checks, ABBV:{status:'PASS',eligible:true,reasons:['Reviewed coverage passes']}};
    context.candidateState.holdings = [{symbol:'ABBV',quantity:2}];
    context.renderDividendCandidates();
    const candidateRows = nodes['dividend-candidate-rows'].children;
    assert.equal(candidateRows.length,12);
    assert.equal(new Set(candidateRows.map(row=>row.children[0].textContent)).size,12);
    const abbv = candidateRows.find(row=>row.children[0].textContent==='ABBV').textContent;
    assert.ok(abbv.includes('Replacement only'));
    assert.ok(abbv.includes('Uses replacement proceeds'));
    assert.ok(abbv.includes('Health Care'));
    assert.ok(abbv.includes('HOLD · 2 paper shares'));
    assert.ok(abbv.includes('PASS'));
    assert.ok(!abbv.includes('$2,500.00'));
    assert.ok(candidateRows.find(row=>row.children[0].textContent==='PG').textContent.includes('10%'));
    assert.ok(candidateRows.find(row=>row.children[0].textContent==='PG').textContent.includes('UNKNOWN'));
    const totalPosts = requests.filter(request => request.method === 'POST').length;
    proposalsEnabled = false;
    actualEnabled = false;
    await context.refreshPaperProposals();
    await context.refreshConfirmedHoldings();
    assert.equal(nodes['paper-proposal-panel'].hidden, true);
    assert.equal(nodes['actual-holdings-panel'].hidden, true);
    assert.equal(nodes['paper-proposal-list'].children.length, 0);
    assert.equal(nodes['actual-holdings-rows'].children.length, 0);
    assert.equal(nodes['actual-holdings-alerts'].children.length, 0);
    await context.submitPaperProposalAction(proposals[1], 'approve');
    await buyForm.handlers.submit({preventDefault() {}});
    assert.equal(requests.filter(request => request.method === 'POST').length, totalPosts);
    proposalsEnabled = true;
    await context.refreshPaperProposals();
    assert.equal(nodes['paper-proposal-panel'].hidden, false);
    assert.ok(!descendants(nodes['paper-proposal-list']).some(node => node.dataset.actualTrade));
    includeModeFlags = false;
    await context.refreshPaperProposals();
    await context.refreshConfirmedHoldings();
    assert.equal(nodes['paper-proposal-panel'].hidden, true);
    assert.equal(nodes['actual-holdings-panel'].hidden, true);
    assert.equal(nodes['paper-proposal-list'].children.length, 0);
    assert.ok(!html.includes('onclick="quickBuy('));
    assert.ok(!html.includes('onclick="quickSell('));
})().catch(error => { console.error(error); process.exitCode = 1; });
'''
        result = subprocess.run([shutil.which('node'), '-e', harness, str(template)],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
