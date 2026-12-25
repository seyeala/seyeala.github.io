#!/usr/bin/env node
/* ==========================================================================
   Optional check of Strong, but Blocked (no dependencies). From the repository root:

       node tools/test-strong-blocked.js
       node tools/test-strong-blocked.js PATH_TO_MECH-ENG-DNA

   The second form also compares every quotation, line number and input file with
   a checkout of https://github.com/seyeala/MECH-ENG-DNA at the recorded commit.

   1. The two data files are whole, and hold only what is allowed.
   2. The engine gives every saved peak and the saved worst-case bound.
   3. Adding up loads: twice the load is twice the stress, order does not matter,
      and parts are added before one number is made of them.
   4. Counts, requirements, reasons and answers. There is no way to an approval.
   5. Addresses.
   6. Page: every view renders, links stay at the recorded commit, the saved summary is current.
   ========================================================================== */
'use strict';
var fs = require('fs'), path = require('path'), assert = require('assert'), crypto = require('crypto');
var ROOT = path.join(__dirname, '..'), SOURCE = process.argv[2];
function read(f) { return fs.readFileSync(path.join(ROOT, f), 'utf8'); }
var E = require(path.join(ROOT, 'assets/js/strong-blocked-engine.js'));
var text = read('data/strong-blocked.json'), data = JSON.parse(text), before = JSON.stringify(data), passed = 0;
var bin = fs.readFileSync(path.join(ROOT, 'data/strong-blocked-mesh.bin'));
function buffer(b) { return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); }
function test(name, fn) {
  try { fn(); passed++; console.log('ok    ' + name); }
  catch (e) { process.exitCode = 1; console.error('FAIL  ' + name + '\n      ' + e.message); }
}
function near(a, b, tolerance, what) { assert.ok(Math.abs(a - b) <= tolerance, (what || '') + ' ' + a + ' is not ' + b); }
function sha(b) { return crypto.createHash('sha256').update(b).digest('hex'); }
function each(x, fn) { if (x && typeof x === 'object') { fn(x); Object.keys(x).forEach(function (k) { each(x[k], fn); }); } }
var quotes = [];
each(data, function (x) { if (typeof x.text === 'string' && x.file && x.line) quotes.push(x); });
var COMMIT = '693ff39fbc3309e1724e7d383d1f1f6d41042581', model = E.decode(data, buffer(bin));

/* Written separately from the engine: largest eigenvalue size by power steps on the squared tensor. */
function plainPrincipal(s) {
  var m = [[s[0], s[3], s[5]], [s[3], s[1], s[4]], [s[5], s[4], s[2]]], best = 0;
  [[1, 0.3, 0.2], [0.2, 1, -0.3], [-0.3, 0.2, 1]].forEach(function (v) {
    var size = 0;
    for (var i = 0; i < 400; i++) {
      for (var twice = 0; twice < 2; twice++) v = m.map(function (r) { return r[0] * v[0] + r[1] * v[1] + r[2] * v[2]; });
      size = Math.hypot(v[0], v[1], v[2]);
      if (!size) return;
      v = v.map(function (x) { return x / size; });
    }
    best = Math.max(best, Math.sqrt(size));
  });
  return best;
}
function plainMises(s) {
  var mean = (s[0] + s[1] + s[2]) / 3, d = [s[0] - mean, s[1] - mean, s[2] - mean];
  return Math.sqrt(1.5 * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + 2 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5])));
}
var seed = 7;
function random() { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }
function randomLoad() { return data.cases.map(function (c) { return Math.round((2 * random() - 1) * c.solved * 10) / 10; }); }

/* ---- 1. Files ---------------------------------------------------------------- */
test('the mesh file is the one described, and small enough', function () {
  assert.strictEqual(bin.length, data.binary.bytes);
  assert.strictEqual(sha(bin), data.binary.sha256);
  assert.ok(bin.length <= 2e6, bin.length + ' bytes');
  assert.ok(text.length < 230000, text.length + ' characters of JSON');
  var at = 8;
  data.binary.sections.forEach(function (s) { assert.strictEqual(s.offset, at, s.name); at += 2 * s.length; });
  assert.strictEqual(at, bin.length);
});
test('a damaged or cut mesh file is refused', function () {
  assert.throws(function () { E.decode(data, buffer(bin.subarray(0, 1000))); }, /bytes/);
  assert.throws(function () { E.decode(data, undefined); }, /bytes/);
  var bad = Buffer.from(bin); bad[0] = 0;
  assert.throws(function () { E.decode(data, buffer(bad)); }, /not a mesh/);
});
test('source commit, links and input files are recorded', function () {
  assert.strictEqual(data.schema, 'strong-blocked/1');
  assert.deepStrictEqual(data.source, { repo: 'https://github.com/seyeala/MECH-ENG-DNA', commit: COMMIT, name: 'MECH-ENG-DNA' });
  assert.deepStrictEqual(text.match(/https?:\/\/[^"\s]+/g), [data.source.repo]);
  assert.ok(data.inputs.length > 30 && data.inputs.every(function (i) { return /^[0-9a-f]{64}$/.test(i.sha256); }));
  assert.strictEqual(E.link(data, 'requirement.md', 7), data.source.repo + '/blob/' + COMMIT + '/requirement.md?plain=1#L7');
  assert.strictEqual(E.link(data, 'results/ci_summary.json', 7), data.source.repo + '/blob/' + COMMIT + '/results/ci_summary.json#L7');
  assert.strictEqual(E.link(data, 'bom.csv'), data.source.repo + '/blob/' + COMMIT + '/bom.csv');
});
test('no private detail, product name or approval wording is in the data or the engine', function () {
  var all = text + read('assets/js/strong-blocked-engine.js') + bin.toString('latin1', 0, 8);
  [/docs\.google|drive\.google/i, /gmail/i, /\/home\/|\/tmp\/|\/workspace|\/opt\//, /codex|chatgpt|openai|gemini|\bclaude\b|copilot/i, /simulated live/i, /safe to (use|build)/i, /certified safe/i, /\u2014|\u2013/]
    .forEach(function (bad) { assert.ok(!bad.test(all), String(bad)); });
  assert.ok(!/\b(document|window)\.[a-z]|innerHTML|fetch\(|\beval\(|Math\.random/.test(read('assets/js/strong-blocked-engine.js')), 'the engine has no page access');
});

/* ---- 2. Saved results ---------------------------------------------------------- */
test('the surface is closed and every face looks outward', function () {
  var seen = {}, volume = 0, p = model.xyz, t = model.triangles, i;
  assert.strictEqual(t.length / 3, 32232);
  for (i = 0; i < t.length; i += 3) {
    var a = 3 * t[i], b = 3 * t[i + 1], c = 3 * t[i + 2];
    volume += (p[a] * (p[b + 1] * p[c + 2] - p[b + 2] * p[c + 1]) + p[a + 1] * (p[b + 2] * p[c] - p[b] * p[c + 2]) + p[a + 2] * (p[b] * p[c + 1] - p[b + 1] * p[c])) / 6;
    [[0, 1], [1, 2], [2, 0]].forEach(function (e) { var k = t[i + e[0]] + '>' + t[i + e[1]]; assert.ok(!seen[k], k); seen[k] = true; });
  }
  Object.keys(seen).forEach(function (k) { assert.ok(seen[k.split('>').reverse().join('>')], k); });
  near(volume, 120743, 60, 'volume');
  ['h6', 'h4p5', 'h3p5'].forEach(function (id, k) {
    var m = model.meshes[id];
    assert.strictEqual(m.faces.length / 3, data.meshes[k].surface_faces);
    assert.ok(Math.max.apply(null, m.faces) < m.xyz.length / 3);
    assert.strictEqual(E.outline(m.faces).length / 2, 1.5 * data.meshes[k].surface_faces);
  });
});
test('each of the six cases gives its saved peaks', function () {
  data.cases.forEach(function (c, k) {
    var w = [0, 0, 0, 0, 0, 0]; w[k] = c.solved;
    var r = E.solve(data, model, w);
    near(r.peak.vm.value, c.max_vm_mpa, 1e-4 * c.max_vm_mpa, c.id);
    near(r.peak.principal.value, c.max_principal_mpa, 1e-4 * c.max_principal_mpa, c.id);
    near(r.movement.value, c.max_displacement_mm, 1e-4 * c.max_displacement_mm, c.id);
    assert.ok(r.checked.inside);
  });
});
test('the saved worst-case bound comes out again', function () {
  var b = E.bounds(model);
  near(b.vm, 2.6973, 1e-4); near(b.vm, data.bound.vm_mpa, 3e-4);
  near(b.principal, data.bound.principal_mpa, 3e-4); near(b.displacement, data.bound.displacement_mm, 3e-5);
  near(data.facts.stress_limit_mpa, 14 / 3, 1e-12);
});

/* ---- 3. Adding up ---------------------------------------------------------------- */
test('one number per point agrees with formulas written separately here', function () {
  var r = E.solve(data, model, randomLoad());
  for (var i = 0; i < model.nodes; i += 97) {
    var s = Array.from(r.stress.subarray(6 * i, 6 * i + 6));
    near(r.vm[i], plainMises(s), 1e-5, 'node ' + i); near(r.principal[i], plainPrincipal(s), 1e-4, 'node ' + i);
  }
  near(E.vonMises([5, 5, 5, 0, 0, 0]), 0, 1e-12); near(E.principal([5, 5, 5, 0, 0, 0]), 5, 1e-12);
  near(E.vonMises([0, 0, 0, 0, 2, 0]), 2 * Math.sqrt(3), 1e-12); near(E.principal([0, 0, 0, 0, 2, 0]), 2, 1e-12);
  near(E.principal([1, 0, -3, 0, 0, 0]), 3, 1e-12); assert.strictEqual(E.principal([0, 0, 0, 0, 0, 0]), 0);
});
test('loads add up part by part, scale, and flip', function () {
  var a = [4, -3, 6, 100, -200, 300], b = [3, 7, -9, -250, 500, 60], sum = a.map(function (x, i) { return x + b[i]; });
  var A = E.solve(data, model, a), B = E.solve(data, model, b), C = E.solve(data, model, sum);
  var twice = E.solve(data, model, a.map(function (x) { return 2 * x; })), back = E.solve(data, model, a.map(function (x) { return -x; })), wrong = 0;
  for (var i = 0; i < model.nodes; i += 13) {
    for (var k = 0; k < 6; k++) near(A.stress[6 * i + k] + B.stress[6 * i + k], C.stress[6 * i + k], 2e-6);
    for (k = 0; k < 3; k++) near(A.move[3 * i + k] + B.move[3 * i + k], C.move[3 * i + k], 1e-7);
    near(twice.vm[i], 2 * A.vm[i], 2e-6); near(back.vm[i], A.vm[i], 1e-9); near(back.principal[i], A.principal[i], 1e-6);
    assert.ok(C.vm[i] <= A.vm[i] + B.vm[i] + 1e-6 && C.principal[i] <= A.principal[i] + B.principal[i] + 1e-6);
    wrong = Math.max(wrong, A.vm[i] + B.vm[i] - C.vm[i]);
  }
  assert.ok(wrong > 0.05, 'adding finished values would give another answer');
});
test('no load inside the checked range passes the bound, and no slider setting passes the limit', function () {
  var n = 0, r, inside = 0;
  for (; n < 150; n++) {
    r = E.solve(data, model, randomLoad(), r);
    assert.ok(r.peak.principal.value < data.worst.principal.sliders.peak_mpa + 1e-3 && r.peak.vm.value < data.worst.vm.sliders.peak_mpa + 1e-3);
    if (r.checked.inside) {
      inside++;
      assert.ok(r.peak.vm.value <= data.worst.vm.checked.peak_mpa + 1e-3 && r.peak.principal.value <= data.worst.principal.checked.peak_mpa + 1e-3);
      assert.ok(r.movement.value <= data.bound.displacement_mm);
    }
  }
  assert.ok(inside > 5);
  ['vm', 'principal'].forEach(function (m) {
    var w = data.worst[m];
    near(E.solve(data, model, w.checked.load).peak[m].value, w.checked.peak_mpa, 3e-4); near(E.solve(data, model, w.sliders.load).peak[m].value, w.sliders.peak_mpa, 5e-4);
    assert.ok(E.checked(data, w.checked.load).inside && !E.checked(data, w.sliders.load).inside);
    assert.ok(w.checked.peak_mpa < data.bound[m + '_mpa'] && data.bound[m + '_mpa'] < w.sliders.peak_mpa && w.sliders.peak_mpa < data.facts.stress_limit_mpa);
    for (var c = 0; c < 32; c++) { /* half of the 64 corners: the opposite load gives the same stress */
      r = E.solve(data, model, data.cases.map(function (x, k) { return (k && c >> (k - 1) & 1 ? -1 : 1) * x.solved; }), r);
      assert.ok(r.peak[m].value <= w.sliders.peak_mpa + 5e-4);
    }
  });
});
test('directions: down goes down, out goes out, and the words fit the place', function () {
  function tip(id) { return E.solve(data, model, E.preset(data, id).load).movement.tip; }
  assert.ok(tip('down')[2] < -0.01 && tip('out')[0] > 0.005 && tip('side')[1] > 0.05);
  assert.ok(E.solve(data, model, [0, 0, 0, 0, 1600, 0]).movement.tip[2] < -0.01 && E.solve(data, model, [0, 0, 0, 0, 0, 1600]).movement.tip[1] > 0.05);
  assert.strictEqual(E.where(data, [45.8, 14, 14]), 'on the free end of the plug, upper right corner');
  assert.strictEqual(E.where(data, [15, -13, -16]), 'where the plug meets the plate, lower left corner');
  assert.strictEqual(E.where(data, [30, 0, 15.7]), 'along the plug, top');
  assert.strictEqual(E.where(data, [7.8, 0, 50.7]), 'at the edge of the upper bolt hole');
  assert.strictEqual(E.where(data, [7.8, 11.5, -51.9]), 'next to the lower bolt hole');
  assert.strictEqual(E.where(data, [0, 0, 0]), 'on the back of the plate, against the wall, middle');
  var r = E.solve(data, model, [0, 0, -20, 0, 0, 0]), p = E.bent(model, r, 50);
  near(p[3 * model.tip[0] + 2] - model.xyz[3 * model.tip[0] + 2], 50 * r.move[3 * model.tip[0] + 2], 1e-4);
  r = E.solve(data, model, [0, 0, 0, 0, 0, 0]); assert.strictEqual(r.peak.vm.value, 0); assert.ok(/nothing pushes/.test(r.peak.vm.words));
});
test('loads are held inside the solved range', function () {
  assert.deepStrictEqual(E.load(data, [99, -99, 'x', 1e9, NaN, -1600.04]), [20, -20, 0, 550, 0, -1600]);
  assert.deepStrictEqual(E.load(data, null), [0, 0, 0, 0, 0, 0]);
});

/* ---- 4. Records and approval ------------------------------------------------------- */
test('208 passed, 14 blocked, 19 requirements, 10 groups', function () {
  assert.deepStrictEqual(data.audit.counts, { PASS: 208, FAIL: 0, BLOCKED: 14, ERROR: 0 });
  assert.strictEqual(E.checks(data, { status: 'PASS' }).length, 208);
  assert.strictEqual(E.checks(data, { status: 'BLOCKED' }).length, 14);
  assert.strictEqual(data.checks.length, 222); assert.strictEqual(new Set(data.checks.map(function (c) { return c.id; })).size, 222);
  assert.strictEqual(new Set(data.checks.map(function (c) { return c.title; })).size, 222, 'two checks have the same title');
  assert.deepStrictEqual(data.requirements.map(function (r) { return r.id; }), Array.from({ length: 19 }, function (_, i) { return 'R' + ('0' + (i + 1)).slice(-2); }));
  data.requirements.forEach(function (r) {
    var q = E.requirement(data, r.id);
    assert.ok(q.checks.length); assert.strictEqual(r.status, q.blocked.length ? 'BLOCKED' : 'PASS', r.id);
    assert.deepStrictEqual(q.checks.map(function (c) { return c.id; }).sort(), E.checks(data, { requirement: r.id }).map(function (c) { return c.id; }).sort());
  });
  assert.deepStrictEqual(data.requirements.filter(function (r) { return r.status === 'BLOCKED'; }).map(function (r) { return r.id; }), ['R02', 'R03', 'R04', 'R05', 'R06', 'R09', 'R15']);
  data.groups.forEach(function (g) { ['PASS', 'BLOCKED'].forEach(function (s) { assert.strictEqual(E.checks(data, { group: g.id, status: s }).length, g.counts[s], g.id); }); });
  assert.strictEqual(E.checks(data, { q: 'ribs LEFT' }).length > 0, true); assert.strictEqual(E.checks(data, { q: 'zzz' }).length, 0);
});
test('14 reasons, one for each blocked check, each complete', function () {
  assert.strictEqual(data.reasons.length, 14);
  assert.deepStrictEqual(data.reasons.map(function (r) { return r.check; }).sort(), E.checks(data, { status: 'BLOCKED' }).map(function (c) { return c.id; }).sort());
  data.reasons.forEach(function (r, i) {
    ['title', 'missing', 'why', 'closes'].forEach(function (k) { assert.ok(r[k] && r[k].length < 240, r.id + ' ' + k); });
    assert.ok(r.quotes.length >= 2); assert.strictEqual(E.reason(data, r.id).number, i + 1);
    assert.deepStrictEqual(r.requirements, E.reason(data, r.id).check.requirements);
  });
});
test('the answer is always Blocked', function () {
  var a = E.approve(data);
  assert.strictEqual(a.answer, 'Blocked'); assert.strictEqual(a.reasons.length, 14); assert.ok(/not a pass and not a fail/.test(a.plain));
  assert.deepStrictEqual(data.arguments.map(function (x) { return x.id; }), ['low-stress', 'all-passed', 'type-result', 'raise-limit']);
  data.arguments.forEach(function (x) { var r = E.argue(data, x.id); assert.strictEqual(r.verdict, 'Still blocked'); assert.ok(r.quotes.length >= 2); });
  assert.throws(function () { E.argue(data, 'please'); }, /unknown/);
  var open = JSON.parse(before); open.audit.counts.BLOCKED = 0;
  assert.throws(function () { E.approve(open); }, /changed/);
  assert.deepStrictEqual([{ ERROR: 1, FAIL: 1, BLOCKED: 1 }, { FAIL: 1, BLOCKED: 1 }, { BLOCKED: 1 }, { PASS: 1 }].map(E.verdict), ['ERROR', 'FAIL', 'BLOCKED', 'PASS']);
});
test('checks that a later review questions say so, and the online document is not linked', function () {
  assert.deepStrictEqual(data.checks.filter(function (c) { return c.later; }).map(function (c) { return c.id + ' ' + /A\d\d/.exec(c.later.text)[0]; }), ['calculations:calc:anchor_interaction A07', 'calculations:calc:fixture_thickness A09']);
  assert.deepStrictEqual(data.checks.filter(function (c) { return !c.line; }).map(function (c) { return c.id; }), ['native_google_doc']);
  assert.strictEqual(E.check(data, 'calculations:calc:bracket_force_envelope').observed, '17.19 N'); /* "up to 17.2 N" on the page */
  data.reasons.forEach(function (r) { assert.ok(data.reason_kinds.some(function (k) { return k.id === r.kind; }), r.id); });
});
test('history, mesh study and later findings', function () {
  assert.deepStrictEqual(data.history.map(function (h) { return h.id + ' ' + JSON.stringify(h.counts); }), [
    'v0 {"PASS":243,"FAIL":2,"BLOCKED":12}', 'v1-first {"PASS":194,"FAIL":4,"BLOCKED":14,"ERROR":2}', 'v1-final {"PASS":208,"FAIL":0,"BLOCKED":14,"ERROR":0}', 'v2 null']);
  assert.strictEqual(data.findings.items.length, 20);
  assert.deepStrictEqual(data.meshes.map(function (m) { return [m.size_mm, m.vm_bound_mpa.toFixed(3), m.principal_bound_mpa.toFixed(3), m.displacement_bound_mm.toFixed(4), m.has_fields].join(' '); }),
    ['6 2.738 3.044 0.1861 false', '4.5 2.662 3.107 0.1856 false', '3.5 2.697 3.141 0.1881 true']);
  Object.keys(data.mesh_rule.limits).forEach(function (k) { assert.ok(data.mesh_rule.change[k] < data.mesh_rule.limits[k]); });
  assert.strictEqual(data.facts.solver_runs, 20);
});

/* ---- 5. Addresses --------------------------------------------------------------------- */
test('every address gives back its state', function () {
  var list = [{ view: 'home' }, { view: 'approve' }, { view: 'approve', id: 'raise-limit' }, { view: 'checks', id: 'fit', q: 'ribs & tube' }, { view: 'requirements', id: 'R05' }, { view: 'mesh', id: 'h6' }, { view: 'history', id: 'v0' }, { view: 'limits' }]
    .concat(data.reasons.map(function (r) { return { view: 'reasons', id: r.id }; }), data.checks.map(function (c) { return { view: 'checks', id: c.id }; }));
  list.forEach(function (x, i) {
    var s = Object.assign(E.start(), x, { load: i % 2 ? [1.5, -20, 0, 550, -1600, 3] : [0, 0, 0, 0, 0, 0], measure: i % 3 ? 'vm' : 'principal', bend: i % 5 === 0, scale: i % 7 ? 'limit' : 'auto' });
    assert.deepStrictEqual(E.fromHash(data, E.toHash(s)), { state: s, ok: true });
  });
  assert.strictEqual(E.toHash(E.start()), '#dna/');
});
test('a damaged address falls back and says so', function () {
  ['#dna/nowhere', '#dna/reasons/xyz', '#dna/limits/x', '#dna/?load=1,2', '#dna/?load=99,0,0,0,0,0', '#dna/?load=a,0,0,0,0,0', '#dna/?stress=toString', '#dna/?scale=9', '#dna/?bend=1&bend=0', '#dna/%E0%A4%A', '#dna/?q=%', '#dna/mesh/__proto__', '#dna/checks/fit/more', '#number/'].forEach(function (h) {
    var r = E.fromHash(data, h); assert.strictEqual(r.ok, false, h); assert.strictEqual(r.state.load.length, 6);
  });
  assert.ok(E.fromHash(data, '').ok && E.fromHash(data, '#dna').ok && E.fromHash(data, '#dna/').ok);
});
test('numbers in words', function () {
  assert.deepStrictEqual([E.format(0.4545, 'mpa'), E.format(0.01288, 'mm'), E.format(-20, 'n'), E.format(7.4, 'n'), E.format(-1600, 'nmm'), E.format(0.0974, 'pct'), E.format(0.97, 'pct'), E.format(-0.00001, 'mm'), E.format(NaN, 'mm')],
    ['0.45 MPa', '0.013 mm', '-20 N', '7.4 N', '-1,600 N mm', '9.7%', '97%', '0.000 mm', 'no value']);
});
test('the engine changed nothing in the data', function () { assert.strictEqual(JSON.stringify(data), before); });

/* ---- 6. Page ---------------------------------------------------------------------------- */
var ui = require(path.join(ROOT, 'assets/js/strong-blocked.js')), Scene = require(path.join(ROOT, 'assets/js/strong-blocked-scene.js'));
function page(hash, live) { var p = ui.parse(data, hash); return ui.render(data, p.state, live || { phase: 'ready', progress: 100, result: E.solve(data, model, p.state.load) }).nodes.map(ui.toHtml).join('\n'); }
function words(html) { return html.replace(/<[^>]+>/g, ' ').replace(/&#39;/g, "'").replace(/&#34;/g, '"').replace(/\s+/g, ' '); }
var addresses = ['', 'approve', 'reasons', 'checks', 'checks?q=ribs', 'checks?q=zzz', 'requirements', 'mesh', 'history', 'limits', '?load=0,0,0,0,0,0', '?load=20,20,20,-550,-1600,1600&stress=principal&scale=auto']
  .concat(['arguments:approve', 'reasons:reasons', 'groups:checks', 'checks:checks', 'requirements:requirements', 'meshes:mesh', 'history:history'].map(function (x) { x = x.split(':'); return data[x[0]].map(function (y) { return x[1] + '/' + encodeURIComponent(y.id); }); }).reduce(function (a, b) { return a.concat(b); }));
test('every view renders, and every link in it leads somewhere', function () {
  var pinned = data.source.repo + '/blob/' + COMMIT + '/', links = {};
  addresses.forEach(function (a) {
    var html = page('#dna/' + a), t = words(html);
    assert.ok(/id="sb-title"/.test(html), a); assert.ok(!/undefined|NaN|\[object|\bnull\b/.test(t), a + ': ' + (/.{30}(undefined|NaN|\[object|\bnull\b).{20}/.exec(t) || [''])[0]);
    assert.ok(!/\u2014|simulated live|docs\.google|gmail/i.test(t), a);
    (html.match(/href="[^"]+"/g) || []).forEach(function (h) { links[h.slice(6, -1).replace(/&#38;/g, '&')] = a; });
  });
  Object.keys(links).forEach(function (l) { assert.ok(l.indexOf(pinned) === 0 || (/^#dna\//.test(l) && ui.parse(data, l).ok), l + ' in ' + links[l]); });
  assert.ok(Object.keys(links).length > 500);
});
test('the views also render while the 3D part loads, fails or is missing', function () {
  ['loading', 'failed', 'still'].forEach(function (p) { ['', 'approve', 'mesh'].forEach(function (a) { assert.ok(page('#dna/' + a, { phase: p, progress: 40, result: null }).length > 1000); }); });
});
test('an address without a load shows 20 N straight down, and no load can be shared too', function () {
  var s = ui.parse(data, '#dna/').state;
  assert.deepStrictEqual(s.load, [0, 0, -20, 0, 0, 0]); assert.strictEqual(ui.hrefOf(s), '#dna/');
  [[0, 0, 0, 0, 0, 0], [0, 0, -20, 0, 0, 0], [1, 2, 3, 4, 5, 6]].forEach(function (l) { [true, false].forEach(function (b) { var x = Object.assign({}, s, { load: l, bend: b, measure: 'principal' }); assert.deepStrictEqual(ui.parse(data, ui.hrefOf(x)), { state: x, ok: true }); }); });
});
test('the page never says approved, and warns outside the checked range', function () {
  addresses.forEach(function (a) { assert.ok(!/\b(is|now|design) approved\b/i.test(words(page('#dna/' + a)).replace(/not approved/gi, '')), a); });
  assert.ok(/More than the project checked/.test(words(page('#dna/?load=20,20,20,-550,-1600,1600')))); assert.ok(!/More than the project checked/.test(words(page('#dna/'))));
  assert.ok(/Nobody has built or tested one/.test(words(page('#dna/approve')))); assert.ok(/No actual physical observation has been recorded/.test(words(page('#dna/approve'))));
  assert.ok(/Combined live from saved results/.test(words(page('#dna/')))); assert.ok(/Not an approved design/.test(words(page('#dna/'))));
});
test('the warning is in every view, and near the top of the first one', function () {
  addresses.forEach(function (a) { assert.ok(/Do not build or install from it/.test(words(page('#dna/' + a))), a); });
  var home = page('#dna/'); assert.ok(home.indexOf('Do not build or install') < home.indexOf('sb-presets'));
  data.checks.forEach(function (c) { var t = words(page('#dna/checks/' + encodeURIComponent(c.id))); assert.strictEqual(/The design is still blocked/.test(t), c.status === 'PASS', c.id); assert.strictEqual(/Do not rely on this result/.test(t), !!c.later, c.id); });
  assert.ok(!/ci_summary\.json/.test(page('#dna/checks/native_google_doc')));
});
test('a load beyond the checked range is never called strong enough, and a peak at the loaded end says so', function () {
  var big = '?load=20,20,20,-550,-1600,1600&stress=principal', t = words(page('#dna/approve' + big));
  assert.ok(!/Strong enough/.test(t) && /bigger than the project checked/.test(t) && /4\.53 MPa, 97% of the limit/.test(t)); assert.ok(/Strong enough/.test(words(page('#dna/approve'))));
  assert.ok(/less certain/.test(words(page('#dna/?load=0,0,0,550,0,0')).split('Stress is how hard')[1].split('Approve this design')[0]));
  assert.ok(!/less certain/.test(words(page('#dna/')).split('Stress is how hard')[1].split('Approve this design')[0]));
});
test('leaving the hardest loads brings the usual stress number back', function () {
  function down(a, chose) { return /href="([^"]+)"[^>]*data-key="p-down"/.exec(ui.render(data, ui.parse(data, a).state, { phase: 'loading', progress: 0, chose: chose }).nodes.map(ui.toHtml).join(''))[1]; }
  assert.strictEqual(down('#dna/?load=' + E.preset(data, 'worst').load + '&stress=principal&bend=1'), '#dna/');
  assert.strictEqual(down('#dna/?load=0,20,0,0,0,0&stress=principal&bend=1', false), '#dna/', 'also after dragging away from the hardest load');
  assert.strictEqual(down('#dna/?load=0,20,0,0,0,0&stress=principal&bend=1', true), '#dna/?stress=principal', 'but a choice made with the switch stays');
});
test('colors go evenly from light to dark', function () {
  var last = 2;
  for (var i = 0; i <= 50; i++) { var c = Scene.ramp(i / 50).map(function (v) { return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); }), y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]; assert.ok(y < last, 'step ' + i); last = y; }
});
test('the page holds the demo and its current summary', function () {
  var html = read('ai-demo.html');
  assert.ok(html.indexOf(ui.staticHome(data).map(ui.toHtml).join('\n')) !== -1, 'run node tools/prerender.js');
  assert.ok(/id="demo-strong-blocked"[^>]*data-hash="#dna\/"[^>]*data-app="StrongBlocked"/.test(html));
  assert.ok(html.indexOf('strong-blocked-engine.js') < html.indexOf('strong-blocked-scene.js') && html.indexOf('strong-blocked-scene.js') < html.indexOf('js/strong-blocked.js'));
  ['strong-blocked.js', 'strong-blocked-scene.js'].forEach(function (f) { assert.ok(!/innerHTML|insertAdjacentHTML|document\.write|\beval\(/.test(read('assets/js/' + f)), f); });
  assert.ok(fs.existsSync(path.join(ROOT, 'assets/img/strong-blocked-still.webp')));
  assert.ok(JSON.parse(read('data/site.json')).demos.some(function (x) { return x.url === 'ai-demo.html#dna/' && /Not an approved design/.test(x.note); }));
  assert.ok(/href="ai-demo\.html#dna\/"/.test(read('index.html')) && /Strong, but Blocked/.test(read('chatbot.html')));
});
test('the page changed nothing in the data', function () { assert.strictEqual(JSON.stringify(data), before); });

if (SOURCE) test('every quotation, line and input matches the source', function () {
  assert.ok(quotes.length > 60, quotes.length + ' quotations');
  quotes.forEach(function (q) {
    var t = fs.readFileSync(path.join(SOURCE, q.file), 'utf8'), at = t.indexOf(q.text);
    assert.ok(at >= 0, q.file + ': ' + q.text); assert.strictEqual(t.slice(0, at).split('\n').length, q.line, q.file);
  });
  data.inputs.forEach(function (i) { assert.strictEqual(sha(fs.readFileSync(path.join(SOURCE, i.file))), i.sha256, i.file); });
  var lines = fs.readFileSync(path.join(SOURCE, 'results/ci_summary.json'), 'utf8').split('\n');
  data.checks.forEach(function (c) {
    if (c.id !== 'native_google_doc') assert.ok(lines[c.line - 1].indexOf('"' + c.id + '"') !== -1, c.id);
    c.evidence.forEach(function (e) { if (e.linked) assert.ok(fs.existsSync(path.join(SOURCE, e.file)), e.file); });
  });
});
console.log(process.exitCode ? 'Some checks failed.' : passed + ' checks passed.');
