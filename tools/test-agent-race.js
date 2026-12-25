#!/usr/bin/env node
/* ==========================================================================
   Optional check of the Agent Race (no dependencies). From the repository root:

       node tools/test-agent-race.js

   1. data/agent-race.json: complete, and its numbers agree with each other.
   2. The tools and the code check give what the Python originals give.
   3. Every rebuilt run ends in its recorded answer; none is made up.
   4. "Break it yourself": the outcome of every slip in every mode, and the vote.
   5. Every address of the interface renders, its links lead somewhere, and the
      static summary in ai-demo.html is current.
   ========================================================================== */
'use strict';
var fs = require('fs'), path = require('path'), assert = require('assert');
var ROOT = path.join(__dirname, '..');
function read(f) { return fs.readFileSync(path.join(ROOT, f), 'utf8'); }
var engine = require(path.join(ROOT, 'assets/js/agent-race-engine.js'));
var ui = require(path.join(ROOT, 'assets/js/agent-race.js'));
var data = JSON.parse(read('data/agent-race.json')), before = JSON.stringify(data);
var MODES = Object.keys(engine.MODES), box = engine.tools(data), passed = 0;
function test(name, fn) {
  try { fn(); passed++; console.log('ok    ' + name); }
  catch (e) { process.exitCode = 1; console.error('FAIL  ' + name + '\n      ' + e.message); }
}
function question(id) { return data.questions.filter(function (q) { return q.id === id; })[0]; }
function each(fn) { data.questions.forEach(function (q) { MODES.forEach(function (m) { fn(q, m); }); }); }
function sum(list) { return list.reduce(function (a, b) { return a + b; }, 0); }

/* ---- 1. Data ---------------------------------------------------------------- */
test('the file names its source, and holds three questions with five runs per mode', function () {
  assert.strictEqual(data.schema, 'agent-race/1');
  assert.ok(/^[0-9a-f]{40}$/.test(data.source.commit) && /^https:\/\/github\.com\//.test(data.source.repo));
  assert.deepStrictEqual(data.questions.map(function (q) { return q.id; }), ['weight-3', 'weight-1', 'weight-2']);
  each(function (q, m) { assert.deepStrictEqual(q.runs[m].map(function (r) { return r.run; }), [1, 2, 3, 4, 5], q.id + ' ' + m); });
  data.questions.forEach(function (q) { assert.strictEqual(q.votes.length, q.id === 'weight-2' ? 5 : 0); });
});
test('right means the right answer, and the runs agree with the table by question', function () {
  each(function (q, m) {
    q.runs[m].forEach(function (r) { assert.strictEqual(r.right, r.answer === q.right, q.id + ' ' + m + ' ' + r.run); });
    var score = data.scores.modes.filter(function (s) { return s.id === m; })[0];
    assert.strictEqual(q.runs[m].filter(function (r) { return r.right; }).length, score.by_question[q.id], q.id + ' ' + m);
  });
});
test('the scores of the whole set add up', function () {
  data.scores.modes.forEach(function (s) {
    var each = Object.keys(s.by_question).map(function (k) { return s.by_question[k]; });
    assert.strictEqual(each.length, data.scores.questions);
    assert.strictEqual(sum(each), s.right);
    assert.strictEqual(s.right + s.wrong_returned + s.failed_openly, s.runs);
    assert.ok(s.match_unfinished + s.match_one_list + s.right_value_wrong_form <= s.wrong_returned);
  });
  var right = {};
  data.scores.modes.forEach(function (s) { right[s.id] = s.right; });
  data.scores.compared.forEach(function (c) { assert.strictEqual(c.points, right[c.one] - right[c.other]); });
});
/* As printed by bench/results/report.py at the commit in the file. After a new export, compare with its report. */
test('the scores are those of the report', function () {
  assert.deepStrictEqual(data.scores.modes.map(function (s) { return [s.id, s.right, s.wrong_returned, s.failed_openly, s.tokens, s.tool_calls, s.seconds].concat(s.interval); }), [
    ['single', 68, 32, 0, 96672, 34.5, 85, 58, 76], ['pro', 73, 27, 0, 82904, 40.1, 198, 64, 81], ['ultra', 95, 4, 1, 50814, 38.5, 165, 89, 98]
  ]);
  assert.deepStrictEqual(data.scores.modes.map(function (s) { return [s.match_unfinished, s.match_one_list]; }), [[25, 2], [19, 2], [1, 0]]);
  assert.deepStrictEqual(data.scores.compared.map(function (c) { return [c.points, c.p]; }), [[27, 0.0005], [22, 0.0032], [5, 0.6092]]);
});

/* ---- 2. Tools and code check --------------------------------------------------- */
test('the tools page like the originals', function () {
  assert.deepStrictEqual(box.call('list_assets', { site_id: 'S-45' }), { assets: [{ asset_id: 'A-990', kind: 'lift' }, { asset_id: 'A-285', kind: 'pump' }, { asset_id: 'A-624', kind: 'lift' }], next_page: 2 });
  assert.strictEqual(box.call('list_assets', { site_id: 'S-45', page: 2 }).next_page, null);
  assert.deepStrictEqual(box.call('list_work_orders', { asset_id: 'A-990' }), { work_order_ids: ['W-6133', 'W-8279'], cursor: 'after:W-8279' });
  assert.deepStrictEqual(box.call('list_work_orders', { asset_id: 'A-990', cursor: 'after:W-8279' }), { work_order_ids: ['W-8259'], cursor: null });
  assert.deepStrictEqual(box.call('list_work_orders', { asset_id: 'A-990', cursor: 'after:W-1' }), { error: 'unknown cursor after:W-1' });
  assert.deepStrictEqual(box.call('list_credits', { site_id: 'S-45', offset: 3 }), { credits: [{ work_order_id: 'W-6133', usd: '90.00' }, { work_order_id: 'W-5195', usd: '25.00' }], total: 5 });
  assert.strictEqual(box.call('find_sites', { name: 'mill lane' }).length, 2);
  assert.ok(box.call('list_assets', { site_id: 'S-52' }).error, 'a site that is not in the file must not look empty');
  assert.deepStrictEqual(box.names, data.tools.map(function (t) { return t.name; }));
});
test('calculate is exact and keeps the decimals', function () {
  [['4 * 0.35 + 3 * 1.20', '5.00'], ['0.1 + 0.2', '0.3'], ['(2 - 5) * 1.10', '-3.30'], ['-(1 + 2)', '-3'], ['1 +', 'error: use only numbers, + - * / and parentheses'], ['alert(1)', 'error: use only numbers, + - * / and parentheses']]
    .forEach(function (c) { assert.strictEqual(box.call('calculate', { expression: c[0] }), c[1], c[0]); });
});
test('only the machine list declares more pages', function () {
  assert.deepStrictEqual(data.tools.filter(function (t) { return t.more; }).map(function (t) { return [t.name, t.more.field, t.more.argument]; }), [['list_assets', 'next_page', 'page']]);
});
/* The expected texts were printed by gaps() of plan_cover_verify.py for the same calls. */
test('the code check gives the texts of the Python original', function () {
  var tools = [{ name: 'a', effects: 'read', more: { field: 'next', argument: 'page' } }, { name: 'b', effects: 'read', more: null }];
  function call(tool, args, turn, content, outcome) { return { tool: tool, args: args, args_text: JSON.stringify(args), turn: turn, outcome: outcome || 'success', content: content, text: JSON.stringify(content) }; }
  function gaps(plan, calls) { return engine.gaps(plan.map(function (t) { return { tool: t, purpose: 'look' }; }), tools, calls); }
  var open = { C1: 'list not finished: a({"q":"s"}) returned next=2; call a again with the next page=2' };
  assert.deepStrictEqual(gaps(['a'], [call('a', { q: 's' }, 1, { next: 2 })]), open);
  assert.deepStrictEqual(gaps(['a'], [call('a', { q: 's' }, 1, { next: 2 }), call('a', { q: 's', page: '2' }, 2, { next: null })]), {});
  assert.deepStrictEqual(gaps(['a'], [call('a', { q: 's' }, 1, { next: 2 }), call('a', { q: 't', page: 2 }, 2, { next: null })]), open, 'page 2 of another list');
  assert.deepStrictEqual(gaps(['a', 'a'], [call('a', { q: 's' }, 1, { next: 2 }), call('a', { q: 's', page: 2 }, 2, { next: null })]), { P2: 'planned lookup not made: a, to look' }, 'pages of one list count once');
  assert.deepStrictEqual(gaps([], [call('a', { q: 's' }, 1, { next: 'k7' }), call('a', { page: 'k7' }, 2, { next: null })]), {}, 'a cursor names the list by itself');
  assert.deepStrictEqual(gaps([], [call('b', { q: 's' }, 1, 'no', 'failed')]), { C1: 'failed and was not made again: b({"q":"s"}) -> "no"' });
  assert.deepStrictEqual(gaps([], [call('b', { q: 's' }, 1, { next: 2 })]), {}, 'b declares nothing');
});

/* ---- 3. Recorded runs ------------------------------------------------------------ */
test('reading everything gives the right answer in every mode', function () {
  each(function (q, m) {
    var r = engine.race(data, q.id, m);
    assert.strictEqual(r.answer, q.right);
    assert.strictEqual(r.outcome, 'right');
    var tiles = engine.stateAt(r, r.steps.length - 1).tiles, orders = engine.machines(data, q.id).reduce(function (n, x) { return n + x.orders.length; }, 0);
    assert.strictEqual(Object.keys(tiles).length, orders, 'every work order was opened');
    assert.strictEqual(orders, q.orders.length);
  });
});
test('every rebuilt run ends in its recorded answer, and weak or missing hints give no path', function () {
  var unknown = [], count = 0;
  each(function (q, m) {
    q.runs[m].forEach(function (r) {
      var made = engine.replay(data, q.id, m, r.run);
      if (!made.race) { unknown.push([q.id, m, r.run, r.answer]); return; }
      count++;
      assert.strictEqual(made.race.answer, r.answer, q.id + ' ' + m + ' ' + r.run);
      assert.strictEqual(made.race.right, r.right);
      /* What a reviewer said was not saved, and nothing is claimed to have been caught. */
      made.race.steps.forEach(function (s) { assert.ok(s.kind !== 'review' || s.verdict === 'unknown'); assert.ok(s.kind !== 'check' || s.passed); });
    });
  });
  assert.deepStrictEqual(unknown, [['weight-3', 'pro', 3, '70.50'], ['weight-2', 'ultra', 2, '54.85']]);
  assert.strictEqual(count, 43);
});
test('every saved answer behind a vote is rebuilt, and the vote returns the recorded answer', function () {
  question('weight-2').votes.forEach(function (v) {
    var made = engine.replayVote(data, 'weight-2', v.run), seen = v.inner.map(function (x) { return x.answer; });
    made.races.forEach(function (r, i) { if (r) assert.strictEqual(r.answer, seen[i]); else assert.ok(seen[i] === null || seen[i] === '54.85'); });
    if (seen.indexOf(null) === -1) assert.strictEqual(seen.filter(function (a) { return a === v.answer; }).length, 2);
  });
});

/* ---- 4. Break it yourself ----------------------------------------------------------- */
var ALONE = { /* the answer when nothing corrects the slip */
  'weight-3': { machines: '41.05', orders: '60.70', sum: '78.05' },
  'weight-1': { machines: '61.80', orders: '26.95', replaced: '86.95', sum: '78.60' },
  'weight-2': { machines: '33.45', orders: '37.35', replaced: '57.05', sum: '55.20' }
};
test('only slips that change the total are offered', function () {
  data.questions.forEach(function (q) {
    var made = {};
    engine.slipsFor(data, q.id).forEach(function (s) { made[s.id] = s.answer; });
    assert.deepStrictEqual(made, ALONE[q.id]);
  });
});
test('each slip ends as the rules of each mode say', function () {
  Object.keys(ALONE).forEach(function (id) {
    var right = question(id).right;
    Object.keys(ALONE[id]).forEach(function (slip) {
      var wrong = ALONE[id][slip];
      function ends(mode, options, answer) {
        var r = engine.race(data, id, mode, Object.assign({ slips: [slip] }, options));
        assert.strictEqual(r.answer, answer, [id, slip, mode, JSON.stringify(options)].join(' '));
        assert.ok(r.why);
        return r;
      }
      ends('single', {}, wrong);
      ends('pro', { reviewer: 'misses' }, wrong);
      ends('pro', { reviewer: 'notices' }, right);
      var r = ends('ultra', {}, slip === 'machines' ? right : wrong);
      assert.strictEqual(r.steps.some(function (s) { return s.role === 'reviewer'; }), slip === 'machines', 'a reviewer runs only after a flag');
      ends('ultra', { ordersSayMore: true }, slip === 'machines' || slip === 'orders' ? right : wrong);
      ends('ultra', { vote: { again: true } }, slip === 'machines' ? right : wrong);
      ends('ultra', { vote: { again: false } }, right);
      ends('ultra', { vote: { again: false, third: 'slip' } }, slip === 'machines' ? right : wrong);
    });
  });
});
test('two slips together: the check fixes one and cannot see the other', function () {
  var r = engine.race(data, 'weight-2', 'ultra', { slips: ['machines', 'orders'] });
  assert.strictEqual(r.answer, '37.35');
  assert.deepStrictEqual(r.steps.filter(function (s) { return s.kind === 'check'; }).map(function (s) { return s.gaps; }),
    [{ C2: 'list not finished: list_assets({"site_id":"S-38"}) returned next_page=2; call list_assets again with the next page=2' }, {}]);
  assert.strictEqual(engine.race(data, 'weight-2', 'ultra', { slips: ['machines', 'orders'], ordersSayMore: true }).answer, '53.65');
});
test('Ultra returns no answer when its tries run out', function () {
  var r = engine.race(data, 'weight-3', 'ultra', { slips: ['machines', 'orders', 'sum'], ordersSayMore: true, reviewer: 'notices' });
  assert.deepStrictEqual([r.outcome, r.answer, r.right], ['failed', null, false]);
});
test('steps are complete, totals follow the tiles, and every sum is the result of its call', function () {
  var slips = ['machines', 'orders', 'replaced', 'sum'];
  each(function (q, m) {
    for (var bits = 0; bits < 16; bits++) ['misses', 'notices'].forEach(function (reviewer) {
      var r = engine.race(data, q.id, m, { slips: slips.filter(function (s, i) { return bits >> i & 1; }), reviewer: reviewer, ordersSayMore: bits % 3 === 0 });
      assert.strictEqual(r.steps[r.steps.length - 1].kind, 'answer');
      r.steps.forEach(function (s, i) {
        assert.strictEqual(s.index, i);
        assert.ok(engine.ROLES[s.role] && s.title && /^\d+\.\d\d$/.test(s.total) && !/undefined|NaN|—/.test(s.title + s.detail));
        if (s.kind !== 'sum') return;
        assert.strictEqual(s.total, s.result);
        var tiles = engine.stateAt(r, i).tiles, ids = Object.keys(tiles).filter(function (id) { return tiles[id].state === 'counted'; }).concat(s.twice || []);
        assert.strictEqual(sum(ids.map(function (id) { return Math.round(tiles[id].kg * 100); })), Math.round(s.total * 100));
      });
    });
  });
});
test('what the card says is missing or too much adds up to the right answer', function () {
  function n(x) { return Math.round(x * 100); }
  each(function (q, m) {
    for (var bits = 1; bits < 16; bits++) {
      var r = engine.race(data, q.id, m, { slips: ['machines', 'orders', 'replaced', 'sum'].filter(function (s, i) { return bits >> i & 1; }) }), at = n(r.answer);
      engine.misses(data, r).forEach(function (x) { at += x.kind === 'unopened' ? n(x.kg) : -n(x.kg); });
      assert.strictEqual(at, n(q.right), [q.id, m, bits].join(' '));
      assert.strictEqual(r.right, engine.missText(data, r) === '');
    }
  });
  assert.strictEqual(engine.missText(data, engine.race(data, 'weight-3', 'single', { slips: ['orders'] })), 'Never opened 6 work orders, so 16.10 kg is missing.');
});
test('the explanation tells a failed run from a wrong one', function () {
  var o = { slips: ['machines', 'orders', 'sum'], ordersSayMore: true, reviewer: 'notices' };
  var r = engine.race(data, 'weight-3', 'ultra', Object.assign({ vote: { again: false } }, o));
  assert.ok(r.right && r.runs[0].answer === null && /^The first run gave no answer/.test(r.why));
  assert.ok(r.steps.some(function (s) { return /^No two answers agree yet/.test(s.title); }));
  assert.ok(/^No run gave an answer/.test(engine.race(data, 'weight-3', 'ultra', Object.assign({ vote: { again: true } }, o)).why));
  assert.ok(/replaced work order.* or a wrong sum/.test(engine.race(data, 'weight-2', 'ultra', { slips: ['orders', 'replaced', 'sum'] }).why));
});
test('wrong names are refused, and running a race changes nothing in the data', function () {
  assert.throws(function () { engine.race(data, 'weight-9', 'single'); });
  assert.throws(function () { engine.race(data, 'weight-3', 'toString'); });
  assert.throws(function () { engine.race(data, 'weight-3', 'single', { slips: ['nonsense'] }); });
  assert.throws(function () { engine.race(data, 'weight-3', 'pro', { vote: { again: true } }); });
  assert.strictEqual(JSON.stringify(data), before);
});

/* ---- 5. Interface ------------------------------------------------------------------- */
function walk(n, fn) { if (Array.isArray(n)) n.forEach(function (k) { walk(k, fn); }); else if (n && typeof n === 'object') { fn(n); walk(n.kids, fn); } }
function textOf(n) { return typeof n === 'string' ? n : Array.isArray(n) ? n.map(textOf).join(' ') : n ? n.kids.map(textOf).join('') : ''; }
function addresses() {
  var out = ['#race/', '#race/break', '#race/scores'];
  data.questions.forEach(function (q) {
    [1, 2, 3, 4, 5].forEach(function (n) { out.push('#race/?q=' + q.id + '&runs=' + [n, n, n].join('-')); });
    var ids = engine.slipsFor(data, q.id).map(function (x) { return x.id; });
    /* each slip alone, none, and all together, with the rules that matter */
    ids.map(function (x, i) { return 1 << i; }).concat(0, (1 << ids.length) - 1).forEach(function (bits) {
      ['', '&reviewer=notices&more=1', '&vote=again', '&vote=clean'].forEach(function (rules) {
        out.push('#race/break?q=' + q.id + '&slips=' + (ids.filter(function (x, i) { return bits >> i & 1; }).join() || 'none') + rules);
      });
    });
  });
  return out;
}
test('every view renders at every step, and its links lead somewhere', function () {
  var todo = addresses(), seen = {}, count = 0, drawn = 0;
  while (todo.length) {
    var hash = todo.pop(), s = ui.parse(data, hash);
    assert.ok(s, 'no view for ' + hash);
    var key = ui.hrefOf(data, s);
    assert.strictEqual(ui.hrefOf(data, ui.parse(data, key)), key, 'one address per view: ' + hash);
    if (seen[key]) continue;
    seen[key] = true; count++;
    var last = s.view === 'race' || s.view === 'break' ? ui.longest(ui.lanes(data, s)) : 0;
    for (var t = 0; t <= last; t += s.view === 'race' ? 1 : Math.max(1, last)) {
      var v = ui.render(data, s, { t: t, lane: 'ultra' }), titles = 0, keys = {};
      drawn++;
      walk(v.nodes, function (n) {
        var p = n.props;
        if (p.id === 'ar-title') titles++;
        if (p['data-key']) { assert.ok(!keys[p['data-key']], key + ': repeated key ' + p['data-key']); keys[p['data-key']] = true; }
        Object.keys(p).forEach(function (k) { assert.ok(!/^on/i.test(k)); assert.ok(!/undefined|NaN|\[object/.test(String(p[k])), key + ': ' + k + '=' + p[k]); });
        if (n.tag === 'button') assert.ok((p['aria-label'] || textOf(n)).trim() && p.type === 'button', key);
        if (n.tag !== 'a') return;
        if (p.href[0] === '#') todo.push(p.href);
        else assert.ok(/^https:\/\/github\.com\/seyeala\//.test(p.href) && p.rel === 'noopener', p.href);
      });
      assert.strictEqual(titles, 1, key + ': one title');
      assert.ok(!/undefined|NaN|\[object|\u2014/.test(textOf(v.nodes)), key + ': broken text');
    }
  }
  console.log('      ' + count + ' addresses, ' + drawn + ' views checked');
});
test('a recorded race says that its steps are rebuilt, and never what a reviewer or the check did in the real run', function () {
  data.questions.forEach(function (q) { [1, 2, 3, 4, 5].forEach(function (n) {
    var text = textOf(ui.render(data, ui.parse(data, '#race/?q=' + q.id + '&runs=' + [n, n, n].join('-')), { t: 99 }).nodes);
    assert.ok(/reconstructed/.test(text) && /Reconstructed steps/.test(text) && !/rebuilt/i.test(text));
    assert.ok(!/reviewer (approved|noticed|did not notice)|Approves the draft|The code check found/i.test(text), q.id + ' ' + n);
    data.scores.modes.forEach(function (m) { var r = q.runs[m.id][n - 1]; assert.ok(text.indexOf(r.answer) !== -1 && text.indexOf(r.tool_calls + ' tool calls') !== -1); });
  }); });
  var unknown = textOf(ui.render(data, ui.parse(data, '#race/?q=weight-2&runs=1-1-2'), {}).nodes);
  assert.ok(/54\.85/.test(unknown) && /cause is not known/.test(unknown));
  var weak = textOf(ui.render(data, ui.parse(data, '#race/?runs=1-3-1'), {}).nodes);
  assert.ok(/70\.50/.test(weak) && /just one machine, A-990\. That is a weak hint/.test(weak));
  var plan = textOf(ui.render(data, ui.parse(data, '#race/step/pro/1'), {}).nodes);
  assert.ok(/What the planner wrote was not saved/.test(plan) && !/find_sites/.test(plan));
  assert.strictEqual(ui.parse(data, '#race/step/ultra/1?q=weight-2&runs=1-1-2'), null, 'no steps for a run without a path');
});
test('which recorded runs were right is not shown before a race is over', function () {
  function chips(ui_) { var out = []; walk(ui.render(data, ui.parse(data, '#race/'), ui_).nodes, function (n) { if (n.props['data-act'] === 'run') out.push(/is-(right|wrong)/.test(n.props['class']) || /right|wrong/.test(n.props['aria-label'])); }); return out.filter(Boolean).length; }
  assert.deepStrictEqual([chips({ t: 0 }), chips({ t: 10 }), chips({ t: 99 }), chips({ t: 0, seen: { 'weight-3:pro': true } })], [0, 5, 15, 5]);
});
test('sentences written in the script match the data', function () {
  var by = {};
  data.scores.modes.forEach(function (m) { by[m.id] = m; });
  var share = by.single.seconds / by.ultra.seconds;
  assert.ok(share > 0.45 && share < 0.55, 'Single takes about half the time');
  assert.ok(by.ultra.right > by.pro.right && by.pro.right > by.single.right);
  assert.ok(data.scores.compared[0].p < 0.05 && data.scores.compared[2].p > 0.05);
  var same = question('weight-2').votes.filter(function (v) { return !v.right; });
  assert.strictEqual(same.length, 1);
  assert.strictEqual(same[0].inner.filter(function (x) { return x.answer === same[0].answer; }).length, 2, 'the same wrong answer won');
  data.questions.forEach(function (q) { engine.machines(data, q.id).forEach(function (m) { assert.ok(m.orders.every(function (o) { return o.page < 3; }), 'the map has room for two pages'); }); });
});
test('damaged and foreign links are refused', function () {
  ['#race/nope', '#race/break/x', '#race/step/ultra', '#race/step/ultra/0', '#race/step/ultra/99', '#race/step/toString/1', '#race/?q=weight-9', '#race/?q=constructor', '#race/?runs=9-9-9', '#race/?runs=1-1-1&runs=2-2-2', '#race/break?slips=replaced', '#race/break?slips=machines,machines', '#race/break?vote=maybe', '#race/?q=%E0%A4%A', '#/', '#/card/fidelity', '#race', '', '#main']
    .forEach(function (h) { assert.strictEqual(ui.parse(data, h), null, h); });
  assert.deepStrictEqual(ui.parse(data, '#race/break?slips=machines%2Corders&utm_source=x').slips, ['machines', 'orders'], 'what a mail program does to a link');
  assert.throws(function () { ui.toHtml(ui.render(Object.assign({}, data, { source: { repo: 'javascript:1', commit: '1', model: '' } }), ui.parse(data, '#race/scores'), {}).nodes); }, /Link not allowed/);
  assert.ok(ui.problems({}).length && ui.problems(Object.assign({}, data, { questions: [] })).length && !ui.problems(data).length);
});
test('the page holds the demo and its current summary', function () {
  var html = read('ai-demo.html'), js = read('assets/js/agent-race.js') + read('assets/js/agent-race-engine.js');
  assert.ok(html.indexOf(ui.staticHome(data).map(ui.toHtml).join('\n')) !== -1, 'run node tools/prerender.js');
  assert.ok(/id="demo-agent-race"[^>]*data-hash="#race\/"[^>]*data-app="AgentRace"/.test(html));
  assert.ok(html.indexOf('agent-race-engine.js') < html.indexOf('js/agent-race.js'));
  assert.ok(!/innerHTML|insertAdjacentHTML|document\.write|\beval\(/.test(js), 'text must be set as text');
  assert.ok(JSON.parse(read('data/site.json')).demos.some(function (x) { return x.url === 'ai-demo.html#race/'; }));
});

console.log(passed + ' checks passed' + (process.exitCode ? ', some failed' : ''));
