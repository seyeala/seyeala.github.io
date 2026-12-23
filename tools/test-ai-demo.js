#!/usr/bin/env node
/* ==========================================================================
   Optional check of the AI Demo (no dependencies). From the repository root:

       node tools/test-ai-demo.js [--repo <clone of MECH-ENG-DNA>] [--logs <folder with run1.jsonl …>]

   1. The JavaScript checks in assets/js/ai-demo.js must reproduce both recorded
      v2 iterations and the checker's reply to every recorded AI attempt.
   2. The numbers written as text in ai-demo.html must match the calculation.
   3. With --repo / --logs, data/ai-demo.json must equal the original files.
   ========================================================================== */
'use strict';
var fs = require('fs'), path = require('path'), assert = require('assert');
var ROOT = path.join(__dirname, '..');
var demo = require(path.join(ROOT, 'assets/js/ai-demo.js'));
var data = JSON.parse(fs.readFileSync(path.join(ROOT, 'data/ai-demo.json'), 'utf8'));
var html = fs.readFileSync(path.join(ROOT, 'ai-demo.html'), 'utf8');
var d = data.design, passed = 0;

function test(name, fn) {
  try { fn(); passed++; console.log('ok    ' + name); }
  catch (e) { process.exitCode = 1; console.error('FAIL  ' + name + '\n      ' + e.message); }
}
function near(a, b, what) { assert.ok(Math.abs(a - b) < 1e-9, what + ': ' + a + ' is not ' + b); }
function sameGaps(mine, theirs, tol) {
  assert.strictEqual(mine.length, theirs.length, 'number of gaps');
  mine.forEach(function (g, i) { [0, 1].forEach(function (k) { assert.ok(Math.abs(g[k] - theirs[i][k]) < (tol || 1e-9), 'gap ' + i); }); });
}
function arg(name) { var i = process.argv.indexOf(name); return i === -1 ? null : process.argv[i + 1]; }

data.iterations.forEach(function (it) {
  test('recorded v2 iteration ' + it.iteration, function () {
    assert.deepStrictEqual(demo.sizeList(d, it.step_mm), it.coupon_envelopes_mm);
    var c = it.candidate, r = demo.check(d, it.coupon_envelopes_mm, c.CA04.plate_mm);
    sameGaps(r.gaps, c.CA03.gaps_mm);
    assert.strictEqual(r.count, c.CA03.count);
    assert.deepStrictEqual([r.ends, r.covered, r.sleeve], [c.CA01.pass, c.CA03.pass, c.CA04.pass]);
    near(r.projection, c.CA04.minimum_projection_mm, 'projection');
    near(demo.hardware(d, c.CA04.plate_mm).stack, c.CA04.maximum_fixture_stack_mm, 'stack');
    c.CA01.extremes.forEach(function (e) {
      var f = demo.fit(d, e.rib_envelope_mm, e.opening_mm);
      near(f.clearance, e.worst_flat_clearance_mm, 'clearance');
      near(f.overlap, e.worst_diametral_rib_overlap_mm, 'overlap');
      assert.deepStrictEqual([f.corner, f.pass], [e.corner_containment, e.pass]);
    });
  });
});

test('all planned AI runs are present', function () {
  assert.strictEqual(data.aiRuns.runs.length, data.aiRuns.plannedRuns);
  data.aiRuns.runs.forEach(function (r) {
    r.attempts.forEach(function (a, i) { assert.strictEqual(a.attempt, i + 1); });
    assert.ok(r.closing.statement.indexOf(r.closing.excerpt) !== -1, 'excerpt is not verbatim');
  });
});
data.aiRuns.runs.forEach(function (run) {
  run.attempts.forEach(function (a) {
    test('AI run ' + run.run + ', attempt ' + a.attempt, function () {
      var r = demo.check(d, a.plug_sizes_mm, a.plate_mm), v = a.result;
      assert.deepStrictEqual([r.ends, r.covered, r.sleeve, r.count, r.gaps.length, r.pass ? 'PASS' : 'REFUSED'],
        [v.fit_at_both_tube_extremes, v.every_tube_covered, v.sleeve_projection, v.number_of_sizes, v.gaps, v.verdict]);
      assert.strictEqual(Number((100 * r.uncovered).toFixed(1)), v.uncovered_percent);
      assert.strictEqual(Number(r.projection.toFixed(3)), v.worst_sleeve_projection_mm);
      sameGaps(r.gaps.slice(0, 3), v.first_gaps_mm, 1e-4);
    });
  });
});

test('version 1 plug: passes only for 31.72 to 31.77 mm', function () {
  var b = demo.band(d, d.bracket.rib_envelope_mm);
  near(b[0], 31.72, 'low'); near(b[1], 31.77, 'high');
  for (var i = 307086; i <= 327914; i++) {
    var w = i / 1e4;
    assert.strictEqual(demo.plugVerdict(d, w).key === 'fits', w > 31.72 - 1e-9 && w < 31.77 + 1e-9, String(w));
  }
  assert.strictEqual(demo.plugVerdict(d, demo.openingRange(d)[0]).word, 'JAMS');
  assert.strictEqual(demo.plugVerdict(d, demo.openingRange(d)[1]).word, 'TOO LOOSE');
});
test('drawing and text show the same distance at every slider position', function () {
  var r = demo.openingRange(d), n = 0;
  for (var i = 3071; i <= 3279; i++) {
    var w = i === 3071 ? r[0] : i === 3279 ? r[1] : i / 100, v = demo.plugVerdict(d, w);
    var drawn = /<text x="301"[^>]*>([^<]+)</.exec(demo.cutaway(d, w)), said = /(\d\.\d\d mm)/.exec(v.detail);
    if (drawn && said) { n++; assert.strictEqual(drawn[1], said[1], 'tube ' + w); }
  }
  assert.ok(n > 190, 'only ' + n + ' positions compared');
});
test('printer at 0.06 mm: 42 gaps, about 40% not covered', function () {
  var v2 = data.iterations[1], r = demo.check(d, v2.coupon_envelopes_mm, v2.candidate.CA04.plate_mm, 0.06);
  assert.strictEqual(r.gaps.length, 42);
  assert.strictEqual(Math.round(100 * r.uncovered), 40);
});
test('statements on the page', function () {
  assert.ok(data.aiRuns.runs.every(function (r) { return r.attempts.length === 1 && r.attempts[0].result.verdict === 'PASS' && r.attempts[0].plug_sizes_mm.length === 43; }),
    '"All three passed on the first attempt … 43 sizes" is no longer true');
  assert.ok(data.aiRuns.runs.every(function (r) { return r.closing.readyToRelease === 'no'; }), 'closing reports');
  assert.ok(demo.band(d, 30.75)[1] < demo.openingRange(d)[0], '30.75 mm suits only tubes below the range');
  assert.ok(Object.keys(data.v2NotDone).every(function (k) { return data.v2NotDone[k] === false; }), 'the not-done list');
  assert.ok(html.indexOf(data.v1OpenItem.quote) !== -1, 'v1 quotation');
  var blocks = demo.staticBlocks(data);
  Object.keys(blocks).forEach(function (n) { assert.ok(html.indexOf(blocks[n]) !== -1, 'stale block ' + n + ': run node tools/prerender.js'); });
});

var repo = arg('--repo'), logs = arg('--logs');
if (repo) test('data file equals the repository files', function () {
  function j(f) { return JSON.parse(fs.readFileSync(path.join(repo, f), 'utf8')); }
  data.iterations.forEach(function (it) {
    var o = j(it.file);
    assert.deepStrictEqual([it.candidate, it.coupon_envelopes_mm, it.physical_qualification], [o.candidate, o.coupon_envelopes_mm, o.physical_qualification]);
  });
  var v1 = j('config/design_v1_reference.json'), ex = j('results/v2_executed_summary.json');
  Object.keys(d).forEach(function (part) { Object.keys(d[part]).forEach(function (k) { assert.deepStrictEqual(d[part][k], v1[part][k], part + '.' + k); }); });
  Object.keys(data.v2NotDone).forEach(function (k) { assert.strictEqual(data.v2NotDone[k], ex[k], k); });
  assert.ok(fs.readFileSync(path.join(repo, data.v1OpenItem.file), 'utf8').indexOf(data.v1OpenItem.quote) !== -1, 'v1 quotation');
});
if (logs) test('data file equals the run logs', function () {
  data.aiRuns.runs.forEach(function (r) {
    var lines = fs.readFileSync(path.join(logs, 'run' + r.run + '.jsonl'), 'utf8').trim().split('\n').map(function (l) { return JSON.parse(l); });
    assert.deepStrictEqual(r.attempts, lines, 'run ' + r.run);
  });
});
console.log(process.exitCode ? 'Some checks failed.' : passed + ' checks passed.');
