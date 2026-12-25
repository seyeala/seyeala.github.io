#!/usr/bin/env node
/* ==========================================================================
   Optional check of Follow the Number (no dependencies). From the repository root:

       node tools/test-follow-number.js
       node tools/test-follow-number.js companyfacts.json

   The second form also compares every filing figure with the SEC's public data
   (https://data.sec.gov/api/xbrl/companyfacts/CIK0001058290.json, saved to disk).

   1. data/follow-number.json: allowed content only, and its numbers agree.
   2. The valuation gives every saved value, also by a formula written separately here.
   3. The breakdown: every number follows from the numbers below it.
   4. What-ifs, the matching sets, the checks and the tool rules.
   5. The interface: every view and link, the disclaimer, damaged links, the static summary.
   ========================================================================== */
'use strict';
var fs = require('fs'), path = require('path'), assert = require('assert');
var ROOT = path.join(__dirname, '..');
function read(f) { return fs.readFileSync(path.join(ROOT, f), 'utf8'); }
var engine = require(path.join(ROOT, 'assets/js/follow-number-engine.js'));
var ui = require(path.join(ROOT, 'assets/js/follow-number.js'));
var text = read('data/follow-number.json'), data = JSON.parse(text), before = JSON.stringify(data), passed = 0;
var NAMES = ['low', 'base', 'high'];
function test(name, fn) {
  try { fn(); passed++; console.log('ok    ' + name); }
  catch (e) { process.exitCode = 1; console.error('FAIL  ' + name + '\n      ' + e.message); }
}
function get(list, id) { return list.filter(function (x) { return x.id === id; })[0]; }
function near(a, b, tolerance, what) { assert.ok(Math.abs(a - b) <= tolerance, (what || '') + ' ' + a + ' is not ' + b); }
function clone(x) { return JSON.parse(JSON.stringify(x)); }
/* Optional: a file outside this repository with one pattern per line that must not occur. */
var PRIVATE = process.env.FOLLOW_NUMBER_PRIVATE ? fs.readFileSync(process.env.FOLLOW_NUMBER_PRIVATE, 'utf8').split('\n').filter(Boolean).map(function (x) { return new RegExp(x, 'i'); }) : [];
function inputs(s) { return get(data.scenarios, s).inputs; }

/* Written separately from the engine: values per share straight from the ten rates. */
function plainValue(i) {
  function years(y, m, d) { return (Date.UTC(y, m - 1, d) - Date.UTC(2026, 8, 27)) / 86400000 / 365.25; }
  var total = 0, sales = i.revenue, profit;
  for (var k = 0; k < 10; k++) {
    sales += sales * i.growth[k];
    profit = (1 - i.tax) * sales * (i.marginStart * (9 - k) + i.marginEnd * (k + 1)) / 10;
    total += profit * (i.roic - i.growth[k]) / i.roic * Math.pow(1 + i.wacc, -years(2027 + k, 6, 30));
  }
  var later = profit * (1 + i.terminalGrowth) * (i.terminalRoic - i.terminalGrowth) / i.terminalRoic / (i.wacc - i.terminalGrowth);
  return (total + later * Math.pow(1 + i.wacc, -years(2036, 12, 31)) + i.cash - i.debt - i.reserve) / i.shares;
}

/* ---- 1. Data ---------------------------------------------------------------- */
test('the file holds only the parts, links and tags that are allowed', function () {
  assert.deepStrictEqual(Object.keys(data), ['schema', 'subject', 'disclaimer', 'tags', 'sources', 'rechecked', 'facts', 'dates', 'inputs', 'scenarios', 'saved_base', 'knobs', 'min_gap', 'match', 'versions', 'authors', 'left_out', 'limits', 'tools']);
  assert.strictEqual(data.schema, 'follow-number/1');
  assert.deepStrictEqual(text.match(/https?:\/\/[^"\s]+/g).sort(), ['https://cognizant.q4cdn.com/123993165/files/doc_earnings/2026/q2/earnings-result/Q2-26-Earnings-Press-Release.pdf', 'https://data.sec.gov/api/xbrl/companyfacts/CIK0001058290.json', 'https://www.sec.gov/Archives/edgar/data/1058290/000105829026000031/']);
  assert.deepStrictEqual(Object.keys(data.tags), ['filing', 'guidance', 'judgment', 'computed', 'whatif']);
  assert.strictEqual(data.disclaimer.short, 'Demo only. Not financial advice.');
  assert.ok(/September 27, 2026/.test(data.disclaimer.long) && /not a recommendation to buy, sell or hold/.test(data.disclaimer.long) && /No relation to Cognizant is implied/.test(data.disclaimer.long) && /not the stock price, and not a prediction/.test(data.disclaimer.long) && /not a statement by New Mexico State University/.test(data.disclaimer.long));
});
test('no private detail or advice word is in the data or the engine', function () {
  var all = text + read('assets/js/follow-number-engine.js');
  [/fair value/i, /undervalued|overvalued/i, /\bupside\b|\bdownside\b/i, /price target|target price|market price/i, /\brating\b/i, /broker/i, /\btrad(e|ing)\b/i, /drive\.google|docs\.google/i, /arn:aws|\bi-[0-9a-f]{8,}|\b\d{12}\b/, /\b\d{1,3}(\.\d{1,3}){3}\b/, /\/home\/|\/tmp\/|\/opt\/|ssh /, /proven wrong/i, /\u2014|\u2013/].concat(PRIVATE)
    .forEach(function (bad) { assert.ok(!bad.test(all), String(bad)); });
  assert.ok(!/\b(document|window)\.[a-z]|innerHTML|fetch\(|\beval\(|Math\.random/.test(read('assets/js/follow-number-engine.js')), 'the engine has no page access');
});
test('a version holds only its Low, Base and High values per share', function () {
  assert.deepStrictEqual(data.versions.map(function (v) { return v.id + ' ' + JSON.stringify(v.values); }), [
    'v0.3.0 {"low":59.1654909716,"base":92.5027697319,"high":148.940281246}', 'v0.4.0 null', 'v0.4.1 {"low":54.92228533,"base":87.35215694,"high":143.3098874}']);
  data.versions.forEach(function (v) {
    var rest = clone(v); delete rest.values; delete rest.id;
    assert.ok(Object.keys(rest).every(function (k) { return ['name', 'date', 'short', 'story', 'status', 'recorded', 'status_plain', 'artifacts', 'holds', 'lacks', 'missing_inputs', 'quotes', 'repair', 'next'].indexOf(k) !== -1; }), v.id);
    assert.ok(!/\d+\.\d/.test(JSON.stringify(rest).replace(/v\d\.\d\.\d/g, '')), v.id + ': another value');
  });
});
test('every input has a tag and a source, and equals the facts it comes from', function () {
  assert.deepStrictEqual(data.inputs.map(function (d) { return d.id + ':' + d.tag; }), ['revenue:guidance', 'growth:judgment', 'marginStart:judgment', 'marginEnd:judgment', 'tax:judgment', 'roic:judgment', 'wacc:judgment', 'terminalGrowth:judgment', 'terminalRoic:judgment', 'cash:filing', 'debt:filing', 'reserve:judgment', 'shares:judgment']);
  data.inputs.forEach(function (d) {
    assert.ok(data.sources[d.source], d.id);
    assert.strictEqual(d.source, { filing: 'filing', guidance: 'release', judgment: 'analyst' }[d.tag], d.id);
    assert.strictEqual(!!d.facts, d.tag !== 'judgment', d.id);
    NAMES.forEach(function (s) {
      assert.notStrictEqual(inputs(s)[d.id], undefined, d.id + ' ' + s);
      if (!d.facts) return;
      var parts = d.facts[s].map(function (id) { var f = get(data.facts, id); assert.ok(f.used && f.source === d.source, id); return f.value; });
      var total = parts.reduce(function (a, b) { return a + b; }, 0);
      assert.strictEqual(inputs(s)[d.id], d.combine === 'average' ? total / parts.length : total, d.id + ' ' + s);
    });
  });
  NAMES.forEach(function (s) { assert.deepStrictEqual(Object.keys(inputs(s)).sort(), data.inputs.map(function (d) { return d.id; }).sort()); });
});
if (process.argv[2]) test('every filing figure equals the SEC data for the same filing', function () {
  var sec = JSON.parse(fs.readFileSync(process.argv[2], 'utf8')), n = 0;
  assert.strictEqual(sec.cik, 1058290);
  data.facts.filter(function (f) { return f.source === 'filing'; }).forEach(function (f) {
    var c = f.concept.split('/'), unit = f.unit === 'shares_m' ? 'shares' : 'USD';
    var hits = sec.facts[c[0]][c[1]].units[unit].filter(function (x) { return x.accn === data.sources.filing.accession && x.end === f.end && x.start === f.start; });
    assert.strictEqual(hits.length, 1, f.id);
    assert.strictEqual(hits[0].val, Math.round(f.value * 1e6), f.id);
    assert.strictEqual(hits[0].filed + hits[0].form, data.sources.filing.date + '10-Q', f.id);
    n++;
  });
  assert.strictEqual(n, 11);
});

/* ---- 2. Valuation ------------------------------------------------------------- */
test('the three saved values per share come out, by three separate formulas', function () {
  NAMES.forEach(function (s) {
    var saved = get(data.versions, 'v0.4.1').values[s], r = engine.value(inputs(s), data.dates);
    near(r.perShare, saved, 1e-6, s);
    near(engine.valueAgain(inputs(s), data.dates), r.perShare, 1e-9, s + ' second path');
    near(plainValue(inputs(s)), r.perShare, 1e-9, s + ' test path');
  });
});
test('the saved Base schedule comes out, to the ten digits that were saved', function () {
  var r = engine.value(inputs('base'), data.dates), b = data.saved_base;
  ['revenue', 'fcf', 'pv'].forEach(function (k) { ['1', '10'].forEach(function (n) { near(r.rows[n - 1][k], b[k][n], 1e-5, k + n); }); });
  near(r.terminal.value, b.terminal, 1e-5, 'terminal');
  near(r.operating, b.operating, 1e-5, 'operating');
  near(r.equity, b.equity, 1e-5, 'equity');
  assert.deepStrictEqual([r.rows[0].date, r.rows[9].date, r.terminal.date], ['2027-06-30', '2036-06-30', '2036-12-31']);
  near(r.rows[9].margin, 0.17, 1e-12);
  near(r.rows[0].margin, 0.161, 1e-12);
});
test('the share of the value after year ten, and the change between versions', function () {
  assert.deepStrictEqual(NAMES.map(function (s) { return (engine.value(inputs(s), data.dates).terminalShare * 100).toFixed(1); }), ['47.6', '58.3', '68.6']);
  assert.deepStrictEqual(engine.compareVersions(data).map(function (x) { return x.change.toFixed(2) + ' ' + (x.share * 100).toFixed(1); }), ['-4.24 -7.2', '-5.15 -5.6', '-5.63 -3.8']);
});
test('the bridge adds up', function () {
  NAMES.forEach(function (s) {
    var r = engine.value(inputs(s), data.dates), b = engine.bridge(r);
    near(b.slice(0, -1).reduce(function (a, x) { return a + x.perShare; }, 0), r.perShare, 1e-9, s);
    near(b[b.length - 1].perShare, r.perShare, 1e-9, s);
  });
});

/* ---- 3. Breakdown --------------------------------------------------------------- */
var OPS = {
  sum: function (v) { return v.reduce(function (a, b) { return a + b; }, 0); },
  average: function (v) { return OPS.sum(v) / v.length; },
  same: function (v) { return v[0]; },
  divide: function (v) { return v[0] / v[1]; },
  times: function (v) { return v[0] * v[1]; },
  minus: function (v) { return v[0] - v[1]; },
  equity: function (v) { return v[0] + v[1] - v[2] - v[3]; },
  grow: function (v) { return v[0] * (1 + v[1]); },
  line: function (v, n) { return v[0] + (v[1] - v[0]) * n.step; },
  profit: function (v) { return v[0] * v[1] * (1 - v[2]); },
  reinvest: function (v) { return v[0] * v[1] / v[2]; },
  discount: function (v) { return Math.pow(1 + v[0], -v[1]); },
  forever: function (v) { return v[0] / (v[1] - v[2]); }
};
test('every number in the breakdown follows from the numbers below it', function () {
  NAMES.forEach(function (s) {
    [{}, { growth: 0.004, wacc: 0.09, reserve: 700 }].forEach(function (changes) {
      var b = engine.breakdown(data, s, changes), ids = Object.keys(b.nodes);
      assert.ok(ids.length > 110);
      ids.forEach(function (id) {
        var n = b.nodes[id], v = n.children.map(function (c) { assert.strictEqual(b.nodes[c.id], c); return c.value; });
        assert.ok(n.id === id && n.label && n.plain && n.text && data.tags[n.tag], id);
        if (n.op) { assert.ok(n.formula, id); near(OPS[n.op](v, n), n.value, 1e-6, id); }
        else assert.ok(!v.length && n.formula === null && n.tag !== 'computed', id);
        if (n.tag === 'computed' || n.tag === 'whatif') assert.strictEqual(n.source, null, id);
        else assert.ok(data.sources[n.source], id);
        var way = b.trail(id);
        assert.ok(way && way[0] === b.root && way[way.length - 1] === n, id + ' can be reached');
      });
      assert.strictEqual(b.root.value, b.result.perShare);
    });
  });
  assert.strictEqual(engine.breakdown(data, 'base').root.text, '$87.35');
  assert.strictEqual(engine.breakdown(data, 'base').trail('constructor'), null);
});
test('a changed input is marked as a what-if and keeps its saved value', function () {
  var b = engine.breakdown(data, 'base', { wacc: 0.09 });
  assert.deepStrictEqual([b.nodes.wacc.tag, b.nodes.wacc.savedText, b.nodes.wacc.savedTag, b.isWhatIf], ['whatif', '8.5%', 'judgment', true]);
  assert.strictEqual(b.nodes.reserve.tag, 'judgment');
  assert.strictEqual(engine.breakdown(data, 'base', { growth: 0.01 }).nodes['growth-3'].tag, 'whatif');
  assert.strictEqual(b.nodes.shares.compare.text, '450.4 million');
});

/* ---- 4. What-ifs, matches, checks, tools ------------------------------------------ */
test('what-ifs are bounded, and going back to the saved value is no change', function () {
  NAMES.forEach(function (s) {
    engine.knobsOf(data, s).forEach(function (k) {
      assert.ok(k.min <= k.saved && k.saved <= k.max, s + ' ' + k.id);
      near(Math.round((k.saved - k.min) / k.step) * k.step + k.min, k.saved, 1e-9, 'on a step: ' + s + ' ' + k.id);
      var same = {}; same[k.id] = k.saved;
      assert.strictEqual(engine.run(data, s, same).isWhatIf, false);
      [k.min, k.max].forEach(function (x) {
        var c = {}; c[k.id] = x;
        var r = engine.run(data, s, c);
        if (r.result) { near(r.result.perShare, plainValue(r.inputs), 1e-8, s + ' ' + k.id); assert.ok(r.result.rows.every(function (y) { return y.reinvest >= 0 && y.fcf > 0; }), s + ' ' + k.id + ' ' + x); }
        else assert.ok(r.problem);
        near(r.saved.perShare, get(data.versions, 'v0.4.1').values[s], 1e-6);
      });
    });
  });
  var far = engine.whatIf(data, 'base', { wacc: 9 });
  assert.ok(far.inputs.wacc === 0.12 && far.notes.length === 1);
  assert.throws(function () { engine.whatIf(data, 'base', { wacc: NaN }); }, /not a number/);
  assert.throws(function () { engine.whatIf(data, 'base', { shares: 1 }); }, /unknown slider/);
  assert.throws(function () { engine.run(data, 'toString', {}); }, /unknown scenario/);
});
test('the discount rate must exceed long-run growth', function () {
  [[0.05, 0.05, 'gap'], [0.05, 0.045, 'close'], [0.05, 0.04, null]].forEach(function (x) {
    var r = engine.run(data, 'base', { wacc: x[0], terminalGrowth: x[1] });
    assert.strictEqual(r.problem && r.problem.id, x[2]);
    assert.strictEqual(r.result === null, x[2] !== null);
  });
  var i = clone(inputs('base')); i.terminalGrowth = i.wacc;
  assert.throws(function () { engine.value(i, data.dates); }, /higher than long-run growth/);
});
test('five different sets of assumptions show 92.50, inside the Low to High range', function () {
  var m = engine.findMatches(data), at = m.ranges;
  assert.strictEqual(m.target, 92.5);
  assert.ok(/not the original inputs/.test(m.label));
  assert.strictEqual(m.stories.length, 5);
  m.stories.forEach(function (s) {
    assert.strictEqual(s.text, '$92.50', s.id);
    assert.strictEqual(plainValue(s.inputs).toFixed(2), '92.50', s.id);
    Object.keys(at).forEach(function (k) { assert.ok(at[k].indexOf(s.changes[k]) !== -1, s.id + ' ' + k); });
    assert.deepStrictEqual(engine.run(data, 'base', s.changes).notes, []);
    assert.ok(engine.check(data, 'base', s.changes).every(function (c) { return c.state === 'pass'; }), s.id);
    var lean = get(data.match.stories, s.id).lean, base = inputs('base');
    Object.keys(lean).forEach(function (k) { assert.ok((s.changes[k] - (k === 'growth' ? 0 : base[k])) * lean[k] > 0, s.id + ' leans as its name says: ' + k); });
  });
  for (var a = 0; a < 5; a++) for (var b = a + 1; b < 5; b++) {
    var differ = Object.keys(at).filter(function (k) { return Math.abs(m.stories[a].changes[k] - m.stories[b].changes[k]) >= 3 * (k === 'reserve' ? 50 : 0.001) - 1e-9; });
    assert.ok(differ.length >= 2, m.stories[a].id + ' and ' + m.stories[b].id + ' are too alike');
  }
  assert.deepStrictEqual(engine.findMatches(data).stories, m.stories, 'the same every time');
});
test('the number of combinations tried and found is right', function () {
  var m = engine.findMatches(data), at = m.ranges, tried = 0, found = 0, base = inputs('base');
  at.growth.forEach(function (g) { at.marginEnd.forEach(function (e) { at.wacc.forEach(function (w) { at.terminalGrowth.forEach(function (t) {
    var i = Object.assign({}, base, { growth: base.growth.map(function (x) { return x + g; }), marginEnd: e, wacc: w, terminalGrowth: t, reserve: 0 }), top = plainValue(i);
    at.reserve.forEach(function (r) { tried++; if ((top - r / i.shares).toFixed(2) === '92.50') found++; });
  }); }); }); });
  assert.deepStrictEqual([m.tried, m.found], [tried, found]);
});
test('the game and the solver', function () {
  assert.strictEqual(engine.game(data, 'base', {}).hit, false);
  ['growth', 'marginEnd', 'wacc', 'terminalGrowth'].forEach(function (k) {
    var c = {}; c[k] = engine.solve(data, 'base', {}, k);
    near(engine.run(data, 'base', c).result.perShare, 92.5, 1e-6, k);
    assert.strictEqual(engine.game(data, 'base', c).hit, true);
  });
  assert.strictEqual(engine.solve(data, 'base', {}, 'reserve'), null, 'no reserve can do it alone');
  assert.strictEqual(engine.game(data, 'base', { wacc: 0.05, terminalGrowth: 0.05 }).hit, false);
});
test('the checks run for real: the new version passes, the old one cannot be checked', function () {
  var now = engine.audit(data, 'v0.4.1'), old = engine.audit(data, 'v0.3.0');
  assert.deepStrictEqual([now.passed, now.failed, now.blocked, now.reproducible], [8, 0, 0, true]);
  assert.deepStrictEqual(old.checks.map(function (c) { return c.state; }), ['fail', 'blocked', 'pass', 'blocked', 'blocked', 'blocked', 'blocked', 'blocked']);
  assert.strictEqual(old.reproducible, false);
  assert.throws(function () { engine.audit(data, 'v0.4.0'); }, /no valuation/);
  function broken(id, change) {
    var d = clone(data); change(d);
    assert.strictEqual(get(engine.audit(d, 'v0.4.1').checks, id).state, 'fail', id + ' must notice');
  }
  broken('saved', function (d) { delete get(d.scenarios, 'low').inputs.tax; });
  broken('recalculate', function (d) { get(d.versions, 'v0.4.1').values.base += 0.01; });
  broken('order', function (d) { get(d.scenarios, 'low').inputs.wacc = 0.05; });
  broken('gap', function (d) { get(d.scenarios, 'base').inputs.terminalGrowth = 0.085; });
  broken('reinvestment', function (d) { get(d.scenarios, 'base').inputs.growth[4] = -0.01; });
  broken('half-year', function (d) { get(d.inputs, 'cash').facts.low = ['h1-operating-cash']; });
});
test('the tool rules accept and refuse as listed', function () {
  var said = {};
  data.tools.requests.forEach(function (q) { var r = engine.simulate(data, q); assert.ok(r.simulated && r.reason); said[q.id] = r.accepted ? 'yes' : r.rule; });
  assert.deepStrictEqual(said, { 'list-ok': 'yes', 'list-11': 'filings', 'list-hurry': 'wait', 'list-name': 'company', 'get-ok': 'yes', 'get-late': 'cutoff', 'get-form': 'form', 'get-window': 'window', 'fred-ok': 'yes', 'fred-other': 'series', 'fred-many': 'values', key: 'no-key' });
  function ask(tool, args) { var r = engine.simulate(data, { tool: tool, args: args }); return r.accepted ? 'yes' : r.rule; }
  function files(n) { return Array(n).fill({ form: '10-K/A', filed: '2024-01-01' }); }
  var ok = { company: '1058290', from: '2020-09-27', to: '2026-09-27', cutoff: '2026-09-27' };
  assert.strictEqual(ask('filing-downloader', Object.assign({ filings: files(8) }, ok)), 'yes', 'eight filings, exactly six years');
  assert.strictEqual(ask('filing-downloader', Object.assign({ filings: files(9) }, ok)), 'filings');
  assert.strictEqual(ask('filing-downloader', Object.assign({ filings: files(1) }, ok, { from: '2020-09-26' })), 'window');
  assert.strictEqual(ask('filing-downloader', Object.assign({ filings: files(1) }, ok, { cutoff: undefined })), 'cutoff');
  assert.strictEqual(ask('filing-downloader', Object.assign({ filings: files(1) }, ok, { from: '2025-01-01' })), 'in-window');
  assert.strictEqual(ask('filing-downloader', Object.assign({ filings: 3 }, ok)), 'filings');
  assert.strictEqual(ask('sec.submissions', { company: '1058290', filings: 10, wait: 1 }), 'yes');
  assert.strictEqual(ask('sec.submissions', { company: '0', filings: 1 }), 'company');
  assert.strictEqual(ask('fred.observations', { series: 'DFF', values: 5000 }), 'yes');
  assert.strictEqual(ask('fred.observations', { series: 'DFF' }), 'values');
  assert.strictEqual(ask('sec.local_status', {}), 'yes');
  assert.strictEqual(ask('anything', {}), 'registered');
  assert.strictEqual(get(data.tools.list, 'fred.observations').rules.series.length, 12);
  data.tools.list.forEach(function (t) { assert.strictEqual(t.used, /^fred/.test(t.id) ? 'no' : 'unknown', t.id); });
});
test('numbers are written the same way everywhere', function () {
  assert.deepStrictEqual([[87.352, 'usd_share'], [-4.243, 'usd_share'], [-0.001, 'usd_share'], [39745.23, 'usd_m'], [-1560, 'usd_m'], [455, 'shares_m'], [450.444209, 'shares_m'], [0.085, 'pct'], [0.2, 'pct'], [0.1, 'pct'], [0, 'pct'], [0.01, 'points'], [-0.005, 'points'], [0, 'points'], [0.94, 'factor'], [0.756, 'years'], [NaN, 'pct']].map(function (x) { return engine.format(x[0], x[1]); }),
    ['$87.35', '-$4.24', '$0.00', '$39,745 million', '-$1,560 million', '455 million', '450.4 million', '8.5%', '20%', '10%', '0%', '+1 point', '-0.5 points', '0 points', '0.940', '0.76 years', 'no value']);
});
/* ---- 5. Interface --------------------------------------------------------------- */
function each(n, fn) { if (Array.isArray(n)) n.forEach(function (k) { each(k, fn); }); else if (n && typeof n === 'object') { fn(n); each(n.kids, fn); } }
function words(n) { return typeof n === 'string' ? n : Array.isArray(n) ? n.map(words).join(' ') : n ? n.kids.map(words).join(' ') : ''; }
function view(hash) { var s = ui.parse(data, hash); assert.ok(s, 'no view for ' + hash); return ui.render(data, s).nodes; }
var LINKS = [data.sources.filing.url, data.sources.release.url, data.sources.secdata.url];
test('every view renders, has one title and unique keys, and its links lead somewhere', function () {
  var todo = ['#number/', '#number/?tour=1', '#number/model?wacc=0.05&terminalGrowth=0.05', '#number/?wacc=0.05&terminalGrowth=0.05', '#number/report?wacc=0.05&terminalGrowth=0.05', '#number/review?try=0.013,0.19,0.075,0.03,250'], seen = {}, count = 0;
  ui.stations.forEach(function (v) { NAMES.forEach(function (s) { ['', '&wacc=0.08', '&growth=0.01&marginEnd=0.18&terminalGrowth=0.02&reserve=800'].forEach(function (c) { todo.push('#number/' + v + '?s=' + s + c); }); }); });
  NAMES.forEach(function (s) { Object.keys(engine.breakdown(data, s).nodes).forEach(function (id) { if (id !== 'per-share') todo.push('#number/part/' + id + '?s=' + s); }); });
  while (todo.length) {
    var hash = todo.pop(), s = ui.parse(data, hash);
    assert.ok(s, 'no view for ' + hash);
    var key = ui.hrefOf(data, s);
    assert.strictEqual(ui.hrefOf(data, ui.parse(data, key)), key, 'one address per view: ' + hash);
    if (seen[key]) continue;
    seen[key] = true; count++;
    var nodes = ui.render(data, s).nodes, titles = 0, keys = {}, ids = {};
    each(nodes, function (n) {
      var p = n.props;
      if (p.id === 'fn-title') titles++;
      if (p.id) { assert.ok(!ids[p.id], key + ': repeated id ' + p.id); ids[p.id] = true; }
      if (p['data-key']) { assert.ok(!keys[p['data-key']], key + ': repeated key ' + p['data-key']); keys[p['data-key']] = true; }
      Object.keys(p).forEach(function (k) { assert.ok(!/^on/i.test(k)); assert.ok(!/undefined|NaN|Infinity|\[object/.test(String(p[k])), key + ': ' + k + '=' + p[k]); });
      if (n.tag === 'button') assert.ok((p['aria-label'] || words(n)).trim() && p.type === 'button', key);
      if (n.tag !== 'a') return;
      if (p.href[0] === '#') { if (count < 1500 && s.path.length < 4) todo.push(p.href); else assert.ok(ui.parse(data, p.href), p.href); }
      else assert.ok(LINKS.indexOf(p.href) !== -1 && p.rel === 'noopener', p.href);
    });
    assert.strictEqual(titles, 1, key + ': one title');
    assert.ok(!/undefined|NaN|Infinity|\[object|\u2014/.test(words(nodes)), key + ': broken text');
  }
  console.log('      ' + count + ' addresses checked');
});
test('the disclaimer is fixed on every view, in the report and in the summary', function () {
  var js = read('assets/js/follow-number.js'), html = read('ai-demo.html');
  assert.ok(js.indexOf("'" + data.disclaimer.short + "'") !== -1 && js.indexOf("'" + data.disclaimer.long + "'") !== -1, 'the toolbar holds the same words as the data, also before the data arrive');
  ['#number/report', '#number/report?s=high&wacc=0.08'].forEach(function (h) { var t = words(view(h)); assert.ok(t.split(data.disclaimer.short).length === 3 && t.indexOf(data.disclaimer.long) !== -1, h); });
  assert.ok(words(ui.staticHome(data)[0]).indexOf(data.disclaimer.short) === 0);
  assert.ok(/demo-panel__lead">[^\n]*Demo only\. Not financial advice\./.test(html));
});
test('no advice word or private detail is in the interface or its text', function () {
  var all = read('assets/js/follow-number.js') + words(['#number/'].concat(ui.stations.map(function (v) { return '#number/' + v; })).map(view)) + words(ui.staticHome(data));
  [/fair value/i, /undervalued|overvalued/i, /\bupside\b|\bdownside\b/i, /price target|target price|market price/i, /\brating\b/i, /broker/i, /\btrad(e|ing)\b/i, /drive\.google|docs\.google/i, /\b\d{1,3}(\.\d{1,3}){3}\b/, /\/home\/|\/tmp\//, /proven wrong/i].concat(PRIVATE)
    .forEach(function (bad) { assert.ok(!bad.test(all), String(bad)); });
  assert.strictEqual(words(['#number/'].concat(ui.stations.map(function (v) { return '#number/' + v; })).map(view)).split(data.left_out).length, 2, 'the note on left-out values is shown once');
  assert.ok(words(view('#number/review')).indexOf(data.match.label) !== -1 && words(view('#number/tools')).indexOf(data.tools.label) !== -1);
});
test('a changed valuation is always called a what-if, and the saved one is still there', function () {
  var saved = words(view('#number/report')), mine = words(view('#number/report?wacc=0.08'));
  assert.ok(/Value per share in this model/.test(saved) && !/what-if/i.test(saved));
  assert.ok(/What-if by a visitor, not the saved valuation/.test(mine) && /\$87\.35/.test(mine) && /Not saved/.test(mine));
  ['#number/?wacc=0.08', '#number/model?wacc=0.08', '#number/inputs?wacc=0.08', '#number/part/wacc?wacc=0.08'].forEach(function (h) { var t = words(view(h)); assert.ok(/Your what-if/.test(t) && /Reset/.test(t), h); });
  assert.deepStrictEqual(ui.parse(data, '#number/model?wacc=0.085').changes, {}, 'the saved value is no change');
  var none = '?wacc=0.05&terminalGrowth=0.045', model = view('#number/model' + none), report = words(view('#number/report' + none));
  assert.ok(/No answer/.test(words(model)) && !/After year ten/.test(words(model)), 'no saved numbers under No answer');
  assert.ok(/The checks did not run/.test(report) && !/Passed/.test(report), 'no answer, no passed checks');
  assert.ok(/as High/.test(words(view('#number/report?s=high&wacc=0.08'))));
});
test('the story starts from the saved Base and always names the number on the page', function () {
  var start;
  each(view('#number/?s=high&growth=0.01'), function (n) { if (n.props['data-act'] === 'tour') start = n.props.href; });
  assert.strictEqual(start, '#number/?tour=1');
  assert.ok(/This is \$143\.31\. Not the stock price/.test(words(view('#number/?s=high&tour=1'))));
  each(view('#number/model?tour=1&wacc=0.095'), function (n) { if (n.props['data-key'] === 'tour-next') assert.strictEqual(n.props.href, '#number/review?tour=1'); });
  assert.ok(/moved from \$87\.35 to \$74\.14/.test(words(view('#number/model?tour=1&wacc=0.095'))));
});
test('a value moved to its limit is reported, and seven requests wait behind a button', function () {
  assert.ok(/moved to its limit, 5%/.test(words(view('#number/model?wacc=-5')).replace(/\s+/g, ' ')));
  function asks(hash) { var n = 0; each(view(hash), function (x) { if (/^ask-(?!all)/.test(x.props['data-key'] || '')) n++; }); return n; }
  assert.deepStrictEqual([asks('#number/tools'), asks('#number/tools?all=1'), asks('#number/tools?ask=fred-ok')], [5, 12, 12]);
});
test('damaged and foreign links are refused', function () {
  ['#number', '#number/nope', '#number/part', '#number/part/nope', '#number/part/toString', '#number/part/equity/wacc', '#number/part/per-share', '#number/model/x', '#number/?s=best', '#number/?s=low&s=high', '#number/?wacc=abc', '#number/?wacc=1e9', '#number/?tour=2', '#number/tools?ask=x', '#number/review?story=x', '#number/review?try=1,2', '#number/?s=%E0%A4%A', '#race/', '#/', '', '#main']
    .forEach(function (h) { assert.strictEqual(ui.parse(data, h), null, h); });
  assert.strictEqual(ui.parse(data, '#number/model?wacc=9&utm_source=x').changes.wacc, 0.12, 'moved to the limit of the slider');
  assert.ok(ui.problems({}).length && ui.problems(Object.assign({}, data, { scenarios: [] })).length && !ui.problems(data).length);
  var broken = clone(data); broken.sources.filing.url = 'javascript:1';
  assert.throws(function () { ui.toHtml(ui.render(broken, ui.parse(broken, '#number/sources')).nodes[0]); }, /Link not allowed/);
});
test('the page holds the demo and its current summary', function () {
  var html = read('ai-demo.html');
  assert.ok(html.indexOf(ui.staticHome(data).map(ui.toHtml).join('\n')) !== -1, 'run node tools/prerender.js');
  assert.ok(/id="demo-follow-number"[^>]*data-hash="#number\/"[^>]*data-app="FollowNumber"/.test(html));
  assert.ok(html.indexOf('follow-number-engine.js') < html.indexOf('js/follow-number.js'));
  assert.ok(!/innerHTML|insertAdjacentHTML|document\.write|\beval\(/.test(read('assets/js/follow-number.js')), 'text must be set as text');
  assert.ok(JSON.parse(read('data/site.json')).demos.some(function (x) { return x.url === 'ai-demo.html#number/' && /Not financial advice/.test(x.note) && /Cognizant; no relation is implied/.test(x.note); }));
});
test('a what-if difference matches the two amounts beside it', function () {
  assert.ok(/\$95\.78/.test(words(view('#number/model?wacc=0.08'))) && /\+\$8\.43/.test(words(view('#number/model?wacc=0.08'))));
});
test('the page says that AI agents wrote the valuation, and names no human analyst', function () {
  assert.ok(/AI agents wrote this valuation/.test(words(view('#number/'))));
  assert.ok(words(view('#number/artifacts')).indexOf(data.authors) !== -1);
  assert.ok(/AI agents wrote this valuation under Dr\. Alaie/.test(words(view('#number/report'))));
  ['', 'sources', 'tools', 'inputs', 'model', 'review', 'artifacts', 'report', 'part/wacc'].forEach(function (v) { assert.ok(!/analyst/i.test(words(view('#number/' + v))), v); });
});
test('nothing above changed the saved data', function () { assert.strictEqual(JSON.stringify(data), before); });

console.log(passed + ' checks passed' + (process.exitCode ? ', some failed' : ''));
