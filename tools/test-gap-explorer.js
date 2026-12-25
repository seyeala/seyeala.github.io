#!/usr/bin/env node
/* ==========================================================================
   Optional check of the Gap Explorer (no dependencies). From the repository root:

       node tools/test-gap-explorer.js

   1. data/gap-explorer.json holds only the fields listed here (an allowlist:
      anything new must be added on purpose), with the expected types.
   2. Every reference inside the file resolves, and the numbers agree.
   3. Every view renders, every link inside a view leads to a view, and all
      outside links use https.
   4. The page is linked and its static summary is up to date.
   ========================================================================== */
'use strict';
var fs = require('fs'), path = require('path'), assert = require('assert');
var ROOT = path.join(__dirname, '..');
function read(f) { return fs.readFileSync(path.join(ROOT, f), 'utf8'); }
var gx = require(path.join(ROOT, 'assets/js/gap-explorer.js'));
var data = JSON.parse(read('data/gap-explorer.json')), x = gx.index(data);
var passed = 0;
function test(name, fn) {
  try { fn(); passed++; console.log('ok    ' + name); }
  catch (e) { process.exitCode = 1; console.error('FAIL  ' + name + '\n      ' + e.message); }
}

/* ---- 1. Allowlist. 's' text, 'n' number, 'b' true/false, '?' may be missing, '~' may be null ---- */
var ID = /^[a-z0-9]+(-[a-z0-9]+)*$/;
function rec() { return [{ 'title?': 's', text: 's', edited: 'b', 'correctedBy?': ['id'] }]; }
var CHECKS = [{ item: 'id', state: 'id', note: 's', 'cycle1State?': 'id' }];
var SCHEMA = {
  schema: 's',
  project: {
    title: 's', question: 's', intro: 's', status: 's', statusLabel: 's', recordedNotice: 's', howItWorks: 's',
    dates: { recorded: 's', note: 's' }, cycles: [{ id: 'id', label: 's', plain: 's', stages: ['id'] }],
    counts: [{ id: 'id', label: 's', value: 'n', 'byCycle?': ['n'], plain: 's' }], limits: [{ id: 'id', text: 's' }],
    wording: { plain: 's', recorded: 's', brackets: 's', cuts: 's', fails: 's', corrected: 's' }
  },
  labels: {
    paperKinds: { 'in-class': 's', 'abstract-only': 's', 'near-neighbour': 's', review: 's', theory: 's', unread: 's' },
    checkStates: { met: 's', 'not-met': 's', 'probably-met': 's', undecided: 's', 'not-stated': 's' },
    severities: { failure: { label: 's', plain: 's' }, warning: { label: 's', plain: 's' }, note: { label: 's', plain: 's' } },
    findingStatus: { open: 's', resolved: 's' }
  },
  glossary: [{ id: 'id', term: 's', plain: 's' }],
  rubric: { intro: 's', note: 's', criteria: [{ id: 'id', label: 's', question: 's', max: 'n', 'parts?': ['id'], 'partOf?': 'id' }] },
  cards: [{
    id: 'id', label: 's', title: 's', shortTitle: 's', question: 's', status: 'id', statusText: 's', plain: 's', claim: { plain: 's', recorded: rec() }, classItems: ['s'],
    checklist: [{ id: 'id', name: 's', label: 's', plain: 's', 'threshold~': 's', thresholdIsOurs: 'b' }], refutedBy: 's',
    problem: [{ cycle: 'id', by: 'id', plain: 's', recorded: rec(), 'correctedBy?': 'id' }],
    grades: [{ cycle: 'id', legitimacy: 'n', importance: 'n', axes: { 'state-of-evidence': 'n', 'design-choices': 'n', 'work-that-waits': 'n', reach: 'n', 'raised-by-others': 'n' } }],
    change: { scores: [{ criterion: 'id', from: 'n', to: 'n' }], plain: 's' }, thresholdTest: 's',
    nearest: [{ paper: 'id', role: 's', plain: 's', episodes: ['id'] }], findings: ['id'], openQuestions: ['id']
  }],
  scores: [{ id: 'id', card: 'id', cycle: 'id', criterion: 'id', value: 'n', max: 'n', plain: 's', recorded: rec(), 'whyNotHigher?': rec(), 'sum?': 's', 'parts?': ['id'], evidence: ['id'] }],
  agents: [{ id: 'id', name: 's', job: 's', checks: 's', stages: [{ id: 'id', cycle: 'id', did: 's', decisions: ['s'], recorded: rec(), 'next~': { by: 'id', plain: 's', findings: ['id'] }, findings: ['id'], scores: ['id'] }] }],
  episodes: [{ id: 'id', title: 's', plain: 's', cards: ['id'], 'finding~': 'id', steps: [{ by: 'id', plain: 's', 'values?': ['s'], recorded: rec() }], after: 's', 'stage?': 'id' }],
  findings: [{ id: 'id', cycle: 'id', by: 'id', severity: 'id', title: 's', plain: 's', recorded: rec(), cards: ['id'], papers: ['id'], status: 'id', 'graderAgreed~': 'b', 'resolution?': { by: 'id', recorded: rec() } }],
  evidence: [{ id: 'id', paper: 'id', quote: 's', 'quoteNote?': 's', plain: 's', supports: [{ card: 'id', cycles: ['id'] }], usedInScores: ['id'] }],
  papers: [{
    id: 'id', name: 's', title: 's', 'authors~': 's', year: 'n', 'venue~': 's', links: [{ label: 's', url: 's' }], kind: 'id', read: 's', firstCycle: 'id', use: 's', 'outsideBecause?': 's',
    'checks?': { fidelity: CHECKS, advantage: CHECKS }, evidence: ['id'], findings: ['id'], nearestFor: ['id']
  }],
  openQuestions: [{ id: 'id', question: 's', plain: 's', cards: ['id'], papers: ['id'], 'recorded?': 's', 'finding?': 'id' }]
};
function check(v, s, at) {
  if (Array.isArray(s)) { assert.ok(Array.isArray(v), at + ' is not a list'); v.forEach(function (i, n) { check(i, s[0], at + '[' + n + ']'); }); return; }
  if (typeof s === 'object') {
    assert.ok(v && typeof v === 'object' && !Array.isArray(v), at + ' is not an object');
    var known = {};
    Object.keys(s).forEach(function (k) {
      var name = k.replace(/[?~]$/, ''), mark = k.slice(name.length);
      known[name] = true;
      if (!(name in v)) { assert.ok(mark, at + '.' + name + ' is missing'); return; }
      if (v[name] === null) { assert.ok(mark, at + '.' + name + ' is null'); return; }
      check(v[name], s[k], at + '.' + name);
    });
    Object.keys(v).forEach(function (k) { assert.ok(known[k], at + '.' + k + ' is not on the allowlist'); });
    return;
  }
  if (s === 'n') assert.ok(typeof v === 'number' && isFinite(v), at + ' is not a number');
  else if (s === 'b') assert.strictEqual(typeof v, 'boolean', at);
  else { assert.strictEqual(typeof v, 'string', at); if (s === 'id') assert.ok(ID.test(v), at + ' is not an id: ' + v); }
}
test('only the listed fields are present', function () { check(data, SCHEMA, 'data'); });
test('light validation used in the browser accepts it, and rejects damaged data', function () {
  assert.deepStrictEqual(gx.problems(data), []);
  [null, [], {}, { schema: 'gap-explorer/1' }].concat(gx.LISTS.map(function (k) { var c = Object.assign({}, data); c[k] = null; return c; }))
    .forEach(function (d) { assert.ok(gx.problems(d).length); });
});

/* ---- 2. References and numbers ---- */
function all(ids, map, at) { ids.forEach(function (i) { assert.ok(map[i], at + ' -> ' + i); }); }
test('ids are unique', function () {
  gx.LISTS.forEach(function (k) { assert.strictEqual(new Set(data[k].map(function (i) { return i.id; })).size, data[k].length, k); });
});
test('all references resolve', function () {
  var cycles = {}, by = Object.assign({ 'automatic-check': true }, x.stages);
  data.project.cycles.forEach(function (c) { cycles[c.id] = true; all(c.stages, x.stages, c.id); });
  data.rubric.criteria.forEach(function (c) { all(c.parts || [], x.criteria, c.id); all(c.partOf ? [c.partOf] : [], x.criteria, c.id); });
  data.cards.forEach(function (c) {
    all(c.findings, x.findings, c.id); all(c.openQuestions, x.openQuestions, c.id); all(c.grades.map(function (g) { return g.cycle; }), cycles, c.id);
    c.nearest.forEach(function (n) { all([n.paper], x.papers, c.id); all(n.episodes, x.episodes, c.id); });
    c.problem.forEach(function (p) { all([p.by], x.stages, c.id); all(p.correctedBy ? [p.correctedBy] : [], x.findings, c.id); });
  });
  data.scores.forEach(function (s) {
    assert.strictEqual(s.id, s.card + '-' + s.cycle + '-' + s.criterion);
    all([s.card], x.cards, s.id); all([s.cycle], cycles, s.id); all([s.criterion], x.criteria, s.id); all(s.evidence, x.evidence, s.id); all(s.parts || [], x.scores, s.id);
  });
  data.agents.forEach(function (a) { a.stages.forEach(function (s) { all([s.cycle], cycles, s.id); all(s.findings, x.findings, s.id); all(s.scores, x.scores, s.id); s.recorded.forEach(function (t) { all(t.correctedBy || [], x.findings, s.id); }); if (s.next) { all([s.next.by], x.stages, s.id); all(s.next.findings, x.findings, s.id); } }); });
  data.episodes.forEach(function (e) { all(e.cards, x.cards, e.id); all(e.finding ? [e.finding] : [], x.findings, e.id); all(e.stage ? [e.stage] : [], x.stages, e.id); all(e.steps.map(function (s) { return s.by; }), x.stages, e.id); });
  data.findings.forEach(function (f) { all([f.by].concat(f.resolution ? f.resolution.by : []), by, f.id); all([f.cycle], cycles, f.id); all([f.severity], data.labels.severities, f.id); all([f.status], data.labels.findingStatus, f.id); all(f.cards, x.cards, f.id); all(f.papers, x.papers, f.id); });
  data.evidence.forEach(function (e) { all([e.paper], x.papers, e.id); all(e.usedInScores, x.scores, e.id); e.supports.forEach(function (s) { all([s.card], x.cards, e.id); all(s.cycles, cycles, e.id); }); });
  data.papers.forEach(function (p) {
    all([p.kind], data.labels.paperKinds, p.id); all([p.firstCycle], cycles, p.id); all(p.evidence, x.evidence, p.id); all(p.findings, x.findings, p.id); all(p.nearestFor, x.cards, p.id);
    if (p.checks) data.cards.forEach(function (c) {
      assert.deepStrictEqual(p.checks[c.id].map(function (k) { return k.item; }), c.checklist.map(function (k) { return k.id; }), p.id);
      p.checks[c.id].forEach(function (k) { all([k.state].concat(k.cycle1State || []), data.labels.checkStates, p.id); });
    });
  });
  data.openQuestions.forEach(function (q) { all(q.cards, x.cards, q.id); all(q.papers, x.papers, q.id); all(q.finding ? [q.finding] : [], x.findings, q.id); });
});
test('grades, sums and counts agree', function () {
  data.cards.forEach(function (c) { c.grades.forEach(function (g) {
    var get = function (k) { return x.scores[c.id + '-' + g.cycle + '-' + k].value; }, sum = 0;
    assert.strictEqual(get('legitimacy'), g.legitimacy); assert.strictEqual(get('importance'), g.importance);
    Object.keys(g.axes).forEach(function (k) { assert.strictEqual(get(k), g.axes[k]); sum += g.axes[k]; });
    assert.strictEqual(sum, g.importance);
  }); });
  data.scores.forEach(function (s) { assert.ok(s.value >= 0 && s.value <= s.max && s.max === x.criteria[s.criterion].max, s.id); });
  data.project.counts.forEach(function (c) { if (c.byCycle && c.id !== 'citation-leads') assert.strictEqual(c.byCycle[0] + c.byCycle[1], c.value, c.id); });
  assert.strictEqual(data.papers.filter(function (p) { return p.kind === 'in-class'; }).length, x.counts['in-class-studies'].value);
  data.papers.forEach(function (p) { if (p.checks) data.cards.forEach(function (c) { assert.ok(p.checks[c.id].some(function (k) { return k.state !== 'met'; }), p.id + ' meets a whole checklist'); }); });
});
test('facts written in the script match the data', function () {
  assert.strictEqual(gx.PLANNED, 10);
  x.agents.planner.stages.forEach(function (s) { assert.ok(/\bten (new )?searches\b/.test(s.did), s.id); });
  assert.ok(gx.TOUR[0][1].indexOf('None of the ' + x.counts['in-class-studies'].value + ' studies') !== -1);
  assert.deepStrictEqual(x.cards.advantage.grades.map(function (g) { return g.legitimacy; }), [1, 2]);
  assert.deepStrictEqual(x.cards.advantage.grades.map(function (g) { return g.importance; }), [6, 7]);
});

/* ---- 3. Views ---- */
function walk(n, fn) { if (Array.isArray(n)) n.forEach(function (k) { walk(k, fn); }); else if (n && typeof n === 'object') { fn(n); walk(n.kids, fn); } }
function safeLink(url, at) { var u = new URL(url); assert.ok(u.protocol === 'https:' && !u.username && !u.port, at + ': ' + url); }
test('outside links use https', function () { data.papers.forEach(function (p) { assert.ok(p.links.length, p.id); p.links.forEach(function (l) { safeLink(l.url, p.id); }); }); });
test('every view renders and its links lead somewhere', function () {
  var todo = gx.allPaths(data).map(function (p) { return '#/' + p; }), seen = {}, n = 0;
  while (todo.length) {
    var hash = todo.pop(), key = hash.replace(/\?from=.*/, function (f) { return '?' + f.split('~').length; });
    if (seen[key]) continue;
    seen[key] = true; n++;
    var r = gx.parse(x, hash);
    assert.ok(r, 'no view for ' + hash);
    var v = gx.render(x, r), headings = 0;
    assert.ok(v.title && v.crumbs.length && v.crumbs[0].href === '#/', hash);
    v.crumbs.forEach(function (c) { todo.push(c.href); });
    walk([v.main, v.side || []], function (e) {
      if (e.props.id === 'gx-title') headings++;
      Object.keys(e.props).forEach(function (k) { assert.ok(!/^on/i.test(k), 'inline handler in ' + hash); });
      if (e.tag !== 'a') return;
      if (e.props.href[0] === '#') todo.push(e.props.href);
      else { safeLink(e.props.href, hash); assert.strictEqual(e.props.rel, 'noopener', hash); }
    });
    assert.strictEqual(headings, 1, hash + ': one view title');
    walk([v.main, v.side || []], function (e) { e.kids.forEach(function (k) { if (typeof k === 'string') assert.ok(!/^\s*(undefined|null|NaN)\s*$|\[object /.test(k), hash + ': broken text'); }); });
  }
  gx.TOUR.forEach(function (t) { assert.ok(gx.parse(x, '#/' + t[0]), 'tour: ' + t[0]); });
  console.log('      ' + n + ' addresses checked');
});
test('unknown or damaged links are refused', function () {
  ['#/nope', '#/card/x', '#/card/fidelity/rubric/cycle-9', '#/score/constructor', '#/paper/__proto__', '#/%E0%A4%', '#it-jams', '#/papers/toString', '#/card'].forEach(function (h) { assert.strictEqual(gx.parse(x, h), null, h); });
  assert.deepStrictEqual(gx.parse(x, '#/paper/hoj-2021?from=nope/x~javascript:1').trail, []);
});
test('text is escaped in the static copy', function () { assert.strictEqual(gx.toHtml({ tag: 'p', props: { title: '"<' }, kids: ['<img onerror=1>&'] }), '<p title="&#34;&#60;">&#60;img onerror=1&#62;&#38;</p>'); });

/* ---- 4. Page ---- */
test('the page is linked, its icons have panels and its static summary is current', function () {
  var html = read('ai-demo.html');
  assert.ok(html.indexOf('noindex') === -1);
  assert.ok(html.indexOf(gx.staticHome(data).map(gx.toHtml).join('\n')) !== -1, 'run node tools/prerender.js');
  var icons = html.match(/data-demo="[^"]+"/g);
  assert.ok(icons.length);
  icons.forEach(function (i) { assert.ok(html.indexOf(' id="' + i.slice(11, -1) + '"') !== -1, i); });
  fs.readdirSync(ROOT).filter(function (f) { return /\.html$/.test(f) && /class="noscript-nav"/.test(read(f)); })
    .concat(['sitemap.xml', 'assets/js/site.js', 'data/site.json']).forEach(function (f) { assert.ok(/ai-demo\.html/.test(read(f)), f + ' does not link to the page'); });
  /* the home page shows one card per demo, and the CV is not on the site */
  var home = read('index.html'), cards = home.match(/<li class="card card--link card--accent demo-card">[\s\S]*?<\/li>/g) || [];
  assert.strictEqual(cards.length, icons.length);
  ['#/', '#race/', '#number/', '#dna/'].forEach(function (h, n) { assert.ok(cards[n].indexOf('href="ai-demo.html' + h + '"') !== -1, h); });
  assert.ok(/Demo only\. Not financial advice\./.test(cards[2]));
  ['index.html', 'lab.html', 'join.html', 'assets/js/site.js', 'assets/js/chat-core.js', 'data/site.json'].forEach(function (f) { assert.ok(!/CV\.pdf/.test(read(f)), f); });
  assert.ok(!/innerHTML|insertAdjacentHTML|document\.write|\beval\(/.test(read('assets/js/gap-explorer.js')), 'data must be inserted as text');
});
console.log(passed + ' checks passed');
