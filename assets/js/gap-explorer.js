/* ==========================================================================
   Gap Explorer (ai-demo.html)
   Shows a recorded snapshot, data/gap-explorer.json. No AI runs here.

   1. Small node builder: h() makes plain objects; toDom() turns them into
      elements (text is always set as text, never as HTML) and toHtml() into
      escaped markup for tools/prerender.js and tools/test-gap-explorer.js.
   2. Data index, light validation and the hash router.
   3. Views: one function per route, each returns { title, main, side }.
   4. Browser shell: title bar, Back and Home, trail, tour, error states.
   ========================================================================== */
(function (root, factory) {
  'use strict';
  var api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else { root.GapExplorer = api; api.start(); }
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  /* ---- 1. Nodes ----------------------------------------------------------- */
  var SVG_TAGS = { svg: 1, path: 1, circle: 1, rect: 1 };
  var VOID = { br: 1 };
  /* h('p.gx-note', { id: 'x' }, 'text', [more]) ; null and false children are skipped */
  function h(sel, props) {
    var parts = sel.split('.'), node = { tag: parts[0], props: {}, kids: [] }, i = 1;
    if (props && typeof props === 'object' && !Array.isArray(props) && !props.tag) { node.props = Object.assign({}, props); i = 2; }
    var cls = parts.slice(1).concat(node.props['class'] || []).join(' ');
    if (cls) node.props['class'] = cls;
    (function add(list) {
      list.forEach(function (k) {
        if (k === null || k === undefined || k === false || k === '') return;
        if (Array.isArray(k)) add(k); else node.kids.push(typeof k === 'object' ? k : String(k));
      });
    }(Array.prototype.slice.call(arguments, i)));
    if (node.props.href !== undefined && !/^(#\/|https:\/\/)/.test(node.props.href)) throw new Error('Link not allowed');
    return node;
  }
  function esc(s) { return String(s).replace(/[&<>"']/g, function (c) { return '&#' + c.charCodeAt(0) + ';'; }); }
  function toHtml(n) {
    if (Array.isArray(n)) return n.map(toHtml).join('');
    if (typeof n === 'string') return esc(n);
    var a = Object.keys(n.props).map(function (k) {
      var v = n.props[k]; return v === false || v === null || v === undefined ? '' : ' ' + k + (v === true ? '' : '="' + esc(v) + '"');
    }).join('');
    return '<' + n.tag + a + '>' + (VOID[n.tag] ? '' : n.kids.map(toHtml).join('') + '</' + n.tag + '>');
  }
  function toDom(n) {
    if (typeof n === 'string') return document.createTextNode(n);
    var el = SVG_TAGS[n.tag] ? document.createElementNS('http://www.w3.org/2000/svg', n.tag) : document.createElement(n.tag);
    Object.keys(n.props).forEach(function (k) {
      var v = n.props[k]; if (v !== false && v !== null && v !== undefined) el.setAttribute(k, v === true ? '' : v);
    });
    n.kids.forEach(function (k) { el.appendChild(toDom(k)); });
    return el;
  }

  var ICON = {
    home: 'M3 11 12 4l9 7M5 10v10h5v-6h4v6h5V10', back: 'M15 5l-7 7 7 7', next: 'M9 5l7 7-7 7', menu: 'M4 7h16M4 12h16M4 17h16',
    link: 'M10 14a4 4 0 0 0 6 .4l3-3a4 4 0 0 0-5.700-5.700l-1.500 1.500M14 10a4 4 0 0 0-6-.4l-3 3a4 4 0 0 0 5.700 5.700l1.500-1.500',
    play: 'M8 5v14l11-7z', external: 'M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5',
    fidelity: 'M3 12h3l2-6 4 12 3-9 2 3h4', advantage: 'M4 20h16M7 16V9M12 16V4M17 16v-4', agents: 'M5 5h5v5H5zM14 14h5v5h-5zM10 7.500h4a2.500 2.500 0 0 1 2.500 2.500v4',
    papers: 'M6 3h8l5 5v13H6zM14 3v5h5M9 13h7M9 17h5', findings: 'M11 4a7 7 0 1 1 0 14 7 7 0 0 1 0-14M16 16l5 5M8.500 11l2 2 3.500-4',
    questions: 'M9 9a3 3 0 1 1 4.500 2.600c-1 .6-1.500 1.200-1.500 2.400M12 17.500v.1M12 3a9 9 0 1 1 0 18 9 9 0 0 1 0-18', guide: 'M12 7c-2-2-5-2.500-9-2v13c4-.5 7 0 9 2 2-2 5-2.500 9-2V5c-4-.5-7 0-9 2zM12 7v13',
    planner: 'M4 6h2M4 12h2M4 18h2M10 6h10M10 12h10M10 18h6', researcher: 'M10.500 4a6.500 6.500 0 1 1 0 13 6.500 6.500 0 0 1 0-13M15.500 15.500 21 21',
    auditor: 'M12 3l8 3v6c0 5-3.500 8-8 9-4.500-1-8-4-8-9V6zM8.500 12l2.500 2.500 4.500-5', grader: 'M4 20V10h4v10M10 20V4h4v16M16 20v-7h4v7M3 20h18',
    warning: 'M12 4 2.500 20h19zM12 10v4M12 17v.1', note: 'M5 4h14v12l-4 4H5zM15 20v-4h4', failure: 'M12 3a9 9 0 1 1 0 18 9 9 0 0 1 0-18M9 9l6 6M15 9l-6 6',
    automatic: 'M12 8a4 4 0 1 1 0 8 4 4 0 0 1 0-8M12 3v2M12 19v2M3 12h2M19 12h2M5.600 5.600 7 7M17 17l1.400 1.400M5.600 18.400 7 17M17 7l1.400-1.400', check: 'M5 12.500l4.500 4.500L19 7', close: 'M6 6l12 12M18 6 6 18'
  };
  function icon(name) {
    return h('svg.gx-i', { viewBox: '0 0 24 24', width: '20', height: '20', 'aria-hidden': 'true', focusable: 'false' }, h('path', { d: ICON[name] || ICON.note }));
  }
  function hid(t) { return h('span.visually-hidden', t); }

  /* ---- 2. Data, routes ----------------------------------------------------- */
  var LISTS = ['glossary', 'cards', 'scores', 'agents', 'episodes', 'findings', 'evidence', 'papers', 'openQuestions'];
  function problems(d) {
    var out = [];
    if (!d || typeof d !== 'object' || d.schema !== 'gap-explorer/1') return ['unknown format'];
    if (!d.project || !Array.isArray(d.project.counts) || !Array.isArray(d.project.cycles) || !d.project.wording || !Array.isArray(d.project.limits)) out.push('project');
    if (!d.labels || !d.labels.checkStates) out.push('labels');
    if (!d.rubric || !Array.isArray(d.rubric.criteria)) out.push('rubric');
    LISTS.forEach(function (k) {
      if (!Array.isArray(d[k]) || !d[k].length || d[k].some(function (x) { return !x || typeof x.id !== 'string'; })) out.push(k);
    });
    return out;
  }
  function byId(list) { var m = Object.create(null); list.forEach(function (x) { m[x.id] = x; }); return m; }
  function index(d) {
    var x = { d: d, stages: Object.create(null) };
    LISTS.forEach(function (k) { x[k] = byId(d[k]); });
    x.criteria = byId(d.rubric.criteria); x.counts = byId(d.project.counts);
    d.agents.forEach(function (a) { a.stages.forEach(function (s) { x.stages[s.id] = { agent: a, stage: s }; }); });
    return x;
  }

  var CYCLES = { 'cycle-1': 'Cycle 1', 'cycle-2': 'Cycle 2' };
  var LATEST = 'cycle-2';
  var TABS = { overview: 'Overview', rubric: 'Rubric', studies: 'Nearest studies', audit: 'Audit' };
  function cardPath(id, tab, cycle) { return 'card/' + id + (tab && tab !== 'overview' ? '/' + tab : '') + (cycle && cycle !== LATEST ? '/' + cycle : ''); }
  function has(o, k) { return Object.prototype.hasOwnProperty.call(o, k) || (Object.getPrototypeOf(o) === null && k in o); }

  /* path without '#/' -> { type, id, tab, cycle, path } or null */
  function match(x, path) {
    var s = path.split('/'), t = s[0], id = s[1], n = s.length, r = { type: t, id: id, path: path };
    if (path === '') return { type: 'home', path: '' };
    if (n === 1) return ['agents', 'findings', 'questions', 'guide', 'papers'].indexOf(t) !== -1 ? r : null;
    if (t === 'papers') return n === 2 && has(x.d.labels.paperKinds, id) ? r : null;
    if (t === 'card') {
      if (!x.cards[id]) return null;
      var rest = s.slice(2);
      r.tab = rest.length && has(TABS, rest[0]) && rest[0] !== 'overview' ? rest.shift() : 'overview';
      r.cycle = rest.length && has(CYCLES, rest[0]) ? rest.shift() : LATEST;
      r.path = cardPath(id, r.tab, r.cycle);
      return rest.length ? null : r;
    }
    var maps = { score: 'scores', agent: 'agents', stage: 'stages', finding: 'findings', moment: 'episodes', quote: 'evidence', paper: 'papers', question: 'openQuestions' };
    return n === 2 && has(maps, t) && x[maps[t]][id] ? r : null;
  }
  /* '#/quote/quote-x?from=score/y~paper/z' */
  function parse(x, hash) {
    var m = /^#\/([^?]*)(?:\?from=(.*))?$/.exec(hash || '#/'), path, from = [];
    if (!m) return null;
    try { path = decodeURIComponent(m[1]).replace(/\/+$/, ''); from = m[2] ? decodeURIComponent(m[2]).split('~') : []; } catch (e) { return null; }
    var r = match(x, path);
    if (r) r.trail = (JOINABLE[r.type] ? from : []).filter(function (p) { return p && match(x, p); }).slice(0, 4);
    return r;
  }
  /* These items are reached from many places, so their link can carry the way there. */
  var JOINABLE = { quote: 1, paper: 1, finding: 1, moment: 1, question: 1 };
  function href(path, trail) { return '#/' + path + (trail && trail.length ? '?from=' + trail.join('~') : ''); }

  function nameOf(x, r) {
    switch (r.type) {
      case 'home': return 'Home';
      case 'card': return r.tab === 'overview' ? x.cards[r.id].shortTitle : TABS[r.tab];
      case 'score': return x.criteria[x.scores[r.id].criterion].label;
      case 'agents': return 'Agents'; case 'findings': return 'Audit findings'; case 'questions': return 'Open questions';
      case 'papers': return r.id ? KINDS[r.id] : 'Papers'; case 'guide': return 'How to read this';
      case 'agent': return x.agents[r.id].name;
      case 'stage': return CYCLES[x.stages[r.id].stage.cycle];
      case 'finding': return x.findings[r.id].title;
      case 'moment': return x.episodes[r.id].title;
      case 'quote': return 'Quote';
      case 'paper': return x.papers[r.id].name;
      case 'question': return 'Question';
    }
  }
  function parentPath(x, r) {
    switch (r.type) {
      case 'home': return null;
      case 'card': return r.tab === 'overview' ? '' : cardPath(r.id, 'overview', r.cycle);
      case 'score':
        var s = x.scores[r.id], c = x.criteria[s.criterion];
        return c.partOf ? 'score/' + s.card + '-' + s.cycle + '-' + c.partOf : cardPath(s.card, 'rubric', s.cycle);
      case 'agent': return 'agents'; case 'stage': return 'agent/' + x.stages[r.id].agent.id;
      case 'finding': return 'findings'; case 'paper': return 'papers'; case 'question': return 'questions';
      case 'quote': return 'paper/' + x.evidence[r.id].paper;
      case 'papers': return r.id ? 'papers' : '';
      default: return '';
    }
  }
  function canonical(x, r) {
    var out = [], p = r.path;
    while (p !== null) { var q = match(x, p); out.unshift(q); p = parentPath(x, q); }
    return out;
  }
  function crumbs(x, r) {
    var list = r.trail && r.trail.length ? canonical(x, match(x, r.trail[0])).map(function (q) { return { r: q, trail: [] }; }) : null;
    if (!list) return canonical(x, r).map(function (q) { return { name: nameOf(x, q), href: href(q.path) }; });
    r.trail.slice(1).forEach(function (p, i) { list.push({ r: match(x, p), trail: r.trail.slice(0, i + 1) }); });
    list.push({ r: r, trail: r.trail });
    return list.map(function (c) { return { name: nameOf(x, c.r), href: href(c.r.path, c.trail) }; });
  }
  /* Link from the current view; keeps the way back for items that can be reached from many places. */
  function linker(x, r) {
    return function (path) {
      var q = match(x, path);
      if (!q) throw new Error('Unknown target ' + path);
      if (!JOINABLE[q.type] || r.type === 'home' || canonical(x, q).some(function (c) { return c.path === r.path; })) return href(path);
      var trail = (r.trail || []).concat(r.path), at = trail.indexOf(path);
      if (at !== -1) trail = trail.slice(0, at);
      return href(path, trail.slice(-4));
    };
  }
  function allPaths(d) {
    var out = ['', 'agents', 'findings', 'questions', 'guide', 'papers'];
    Object.keys(d.labels.paperKinds).forEach(function (k) { out.push('papers/' + k); });
    d.cards.forEach(function (c) { Object.keys(TABS).forEach(function (t) { Object.keys(CYCLES).forEach(function (y) { out.push(cardPath(c.id, t, y)); }); }); });
    [['score', d.scores], ['agent', d.agents], ['finding', d.findings], ['moment', d.episodes], ['quote', d.evidence], ['paper', d.papers], ['question', d.openQuestions]]
      .forEach(function (p) { p[1].forEach(function (i) { out.push(p[0] + '/' + i.id); }); });
    d.agents.forEach(function (a) { a.stages.forEach(function (s) { out.push('stage/' + s.id); }); });
    return out;
  }

  /* ---- 3a. Parts used by several views -------------------------------------- */
  var KINDS = { 'in-class': 'In class', 'near-neighbour': 'Close neighbours', 'abstract-only': 'Abstract only', review: 'Reviews', theory: 'Theory', unread: 'Not read' };
  var KIND1 = { 'in-class': 'In class', 'near-neighbour': 'Close neighbour', 'abstract-only': 'Abstract only', review: 'Review', theory: 'Theory', unread: 'Not read' };
  /* how many searches each Planner stage fixed; the stage text says the same (tested) */
  var PLANNED = 10;
  function num(n) { return String(n).replace(/\B(?=(\d{3})+$)/g, ','); }
  function plural(n, one, many) { return num(n) + ' ' + (n === 1 ? one : many || one + 's'); }

  function meter(value, max, label) {
    var cells = [];
    for (var i = 1; i <= max; i++) cells.push(h('span', { 'class': i <= value ? 'is-on' : '' }));
    return h('span.gx-meter', { role: 'img', 'aria-label': (label ? label + ': ' : '') + value + ' of ' + max, 'data-max': max }, cells);
  }
  function score(value, max) { return h('span.gx-score', h('b', value), h('span', { 'aria-hidden': 'true' }, '/' + max), hid(' of ' + max)); }
  function delta(from, to) {
    var n = to - from;
    return h('span.gx-delta', { 'class': n ? 'is-changed' : '' }, n ? (n > 0 ? '+' : '−') + Math.abs(n) + ' since cycle 1' : 'Same as cycle 1');
  }
  function plain(text, cls) { return h('div.gx-plain', { 'class': cls || '' }, h('p.gx-label', 'Plain summary'), h('p', text)); }
  function who(x, by) {
    var s = x.stages[by];
    return s ? { name: s.agent.name, icon: s.agent.id, cycle: CYCLES[s.stage.cycle], path: 'stage/' + by } : { name: 'Automatic check', icon: 'automatic', cycle: '', path: null };
  }
  function byline(x, by, go, cycle) {
    var w = who(x, by), inner = [icon(w.icon), h('b', w.name), h('span', cycle || w.cycle)];
    return w.path && go ? h('a.gx-by', { href: go(w.path) }, inner) : h('span.gx-by', inner);
  }
  /* Recorded words, shown unchanged. Editor's marks are only styled. */
  function marked(text) {
    return String(text).split(/(\[[^\]]*\])/).map(function (t) { return !t ? null : t[0] === '[' ? h('span.gx-edit', t) : t; });
  }
  function record(list, head, label, fix) {
    if (!list || !list.length) return null;
    var edited = list.some(function (r) { return r.edited; });
    return h('figure.gx-record', h('figcaption', h('span.gx-label', label || 'Reasoning on record'), head),
      list.map(function (r) {
        return [r.title ? h('p.gx-record__title', r.title) : null, h('blockquote', String(r.text).split('\n').map(function (p) { return h('p', marked(p)); })), fix && r.correctedBy ? fix(r.correctedBy) : null];
      }),
      edited ? h('p.gx-record__note', h('a', { href: '#/guide' }, 'What the square brackets mean')) : null);
  }
  function more(title, content, open) { return h('details.gx-more', { open: !!open }, h('summary', h('span', title)), h('div.gx-more__body', content)); }
  function section(title, content, note) { return h('section.gx-sec', h('h3', title), note ? h('p.gx-sec__note', note) : null, content); }
  function row(hrefTo, lead, title, sub, end) {
    return h('li', h('a.gx-row', { href: hrefTo }, lead ? h('span.gx-row__lead', lead) : null,
      h('span.gx-row__text', h('span.gx-row__title', title), sub ? h('span.gx-row__sub', sub) : null), end ? h('span.gx-row__end', end) : null, icon('next')));
  }
  function rows(items) { return h('ul.gx-rows', items); }
  function chip(text, ic, cls) { return h('span.gx-chip', { 'class': cls || '' }, ic ? icon(ic) : null, text); }
  function external(l, primary) {
    if (!/^https:\/\//.test(l.url)) return null;
    return h('a.gx-btn', { 'class': primary ? 'gx-btn--main' : '', href: l.url, target: '_blank', rel: 'noopener' }, l.label === 'DOI' ? 'Open the paper (DOI)' : l.label === 'Patent' ? 'Open the patent' : 'Open on ' + l.label, icon('external'), hid(' (opens in a new tab)'));
  }
  function cycleSwitch(current, make) {
    return h('div.gx-switch', { role: 'group', 'aria-label': 'Cycle' }, Object.keys(CYCLES).map(function (c) {
      return h('a', { href: make(c), 'data-key': 'switch-' + c, 'aria-current': c === current ? 'true' : null }, CYCLES[c]);
    }));
  }
  function head(eyebrow, title, extra, sub) {
    return h('header.gx-head', h('div.gx-head__text', eyebrow ? h('p.gx-eyebrow', eyebrow) : null, h('h2', { id: 'gx-title', tabindex: '-1' }, title), sub ? h('p.gx-head__sub', sub) : null), extra || null);
  }
  function sideBox(title, content) { return h('section.gx-box', h('h3', title), content); }
  function facts(list) { return h('dl.gx-facts', list.filter(Boolean).map(function (f) { return h('div', h('dt', f[0]), h('dd', f[1])); })); }
  function terms(x, ids) {
    return sideBox('Words used here', h('dl.gx-terms', ids.map(function (i) { return [h('dt', x.glossary[i].term), h('dd', x.glossary[i].plain)]; })));
  }
  function findingRow(x, id, go, showCycle) {
    var f = x.findings[id], sev = x.d.labels.severities[f.severity];
    return row(go('finding/' + id), icon(f.severity), f.title, sev.label + (showCycle ? ' · ' + who(x, f.by).name + ', ' + CYCLES[f.cycle].toLowerCase() : '') + (f.status === 'resolved' ? ' · closed in cycle 2' : ' · open'));
  }
  function paperRow(x, id, go, sub) { var p = x.papers[id]; return row(go('paper/' + id), icon('papers'), p.name, sub || p.title, h('span.gx-chip', KIND1[p.kind])); }
  function quoteRow(x, id, go) {
    var e = x.evidence[id];
    return row(go('quote/' + id), h('span.gx-qmark', { 'aria-hidden': 'true' }, '“'), h('q', e.quote), x.papers[e.paper].name);
  }

  /* short names and technical words that occur in the recorded passages of a view */
  var WORDS = { conjunct: /conjunct/, chase: /\bchase/, tier: /\btier/, 'finite-element': /COMSOL|finite element/i, retained: /retained stud/, 'nearest-miss': /nearest( in-class)? miss/ };
  function wordKey(x, recs, cards) {
    var text = [].concat.apply([], recs.filter(Boolean)).map(function (r) { return (r.title || '') + ' ' + r.text; }).join(' '), out = [];
    (cards || x.d.cards.map(function (c) { return c.id; })).forEach(function (id) {
      x.cards[id].checklist.forEach(function (i) { if (new RegExp('\\b' + i.name + '\\b').test(text)) out.push([h('dt', '“' + i.name + '” = ' + i.label), h('dd', i.plain)]); });
    });
    Object.keys(WORDS).forEach(function (w) { if (WORDS[w].test(text) && x.glossary[w]) out.push([h('dt', x.glossary[w].term), h('dd', x.glossary[w].plain)]); });
    return out.length ? sideBox('Words used in this record', h('dl.gx-terms', out)) : null;
  }

  /* cycle by cycle, agent by agent */
  function pipeline(x, go, active) {
    var nodes = [];
    x.d.agents.forEach(function (a, i) {
      nodes.push(h('a.gx-pipe__agent', { 'class': 'gx-a' + (i + 1), href: go('agent/' + a.id) }, h('span.gx-pipe__icon', icon(a.id)), h('span', h('b', a.name), h('small', ROLE[a.id]))));
      a.stages.forEach(function (s) {
        var c = +s.cycle.slice(-1);
        nodes.push(h('a.gx-pipe__node', { 'class': 'gx-a' + (i + 1) + ' gx-c' + c, href: go('stage/' + s.id), 'aria-current': active === s.id ? 'true' : null },
          hid(a.name + ', ' + CYCLES[s.cycle] + ': '), h('b', stageNumber(x, a.id, s.cycle)), h('span', STAGE_UNIT[a.id])));
      });
    });
    return h('div.gx-pipebox', h('div.gx-pipe', { role: 'group', 'aria-label': 'The four agents in both cycles' },
      h('span.gx-pipe__cycle.gx-c1', 'Cycle 1'), h('span.gx-pipe__cycle.gx-c2', 'Cycle 2'), nodes));
  }
  var ROLE = { planner: 'Sets the rules', researcher: 'Reads papers', auditor: 'Checks the work', grader: 'Gives the grades' };
  var STAGE_UNIT = { planner: 'searches planned', researcher: 'results screened', auditor: 'findings', grader: 'legitimacy (card 1, card 2)' };
  function stageNumber(x, agent, cycle) {
    var c = +cycle.slice(-1) - 1;
    if (agent === 'planner') return String(PLANNED);
    if (agent === 'researcher') return num(x.counts['results-screened'].byCycle[c]);
    if (agent === 'auditor') return num(x.counts['audit-findings'].byCycle[c]);
    return x.d.cards.map(function (k) { return grade(k, cycle).legitimacy + '/' + x.criteria.legitimacy.max; }).join('  ');
  }
  function grade(card, cycle) { return card.grades.filter(function (g) { return g.cycle === cycle; })[0]; }

  function gradeTable(x, card) {
    return h('table.gx-grades', h('caption.visually-hidden', 'Grades of ' + card.shortTitle + ' in both cycles'),
      h('thead', h('tr', h('th', { scope: 'col' }, hid('Grade')), h('th', { scope: 'col' }, 'Cycle 1'), h('th', { scope: 'col' }, 'Cycle 2'))),
      h('tbody', ['legitimacy', 'importance'].map(function (k) {
        var c = x.criteria[k];
        return h('tr', h('th', { scope: 'row' }, c.label), Object.keys(CYCLES).map(function (y) {
          var v = grade(card, y)[k];
          return h('td', score(v, c.max), h('span.gx-bar', { 'aria-hidden': 'true' }, h('span', { style: 'width:' + 100 * v / c.max + '%' })));
        }));
      })));
  }

  /* ---- the matrix: nearest studies against the closing checklist ---- */
  var SHORT = { met: 'Met', 'not-met': 'Not met', 'probably-met': 'Probably', undecided: 'Undecided', 'not-stated': 'Not stated', unknown: 'Not known' };
  function stateMark(s) { return h('span.gx-mark.gx-mark--' + s, { 'aria-hidden': 'true' }, s === 'undecided' ? '?' : s === 'unknown' ? '·' : ''); }
  function stateOf(check, cycle) { return cycle === 'cycle-1' && check.cycle1State ? check.cycle1State : check.state; }
  function stateNote(check, cycle) { return cycle === 'cycle-1' && check.cycle1State ? 'as recorded in cycle 1; changed in cycle 2' : check.note; }
  function matrix(x, card, ids, cycle, go, caption) {
    return h('div.gx-matrix', { 'data-matrix': true }, h('table', { 'data-cols': card.checklist.length }, h('caption.visually-hidden', caption),
      h('thead', h('tr', h('th', { scope: 'col' }, 'Study'), card.checklist.map(function (c) { return h('th', { scope: 'col' }, c.label, c.threshold ? h('small', c.threshold) : null); }))),
      h('tbody', ids.map(function (id, i) {
        var p = x.papers[id], checks = p.checks ? byItem(p.checks[card.id]) : null;
        var met = checks ? card.checklist.filter(function (c) { return stateOf(checks[c.id], cycle) === 'met'; }).length : null;
        return h('tr', { 'class': checks ? '' : 'is-unknown' },
          h('th', { scope: 'row' }, h('a', { href: go('paper/' + id) }, p.name), h('small', checks ? met + ' of ' + card.checklist.length + ' met' : KIND1[p.kind])),
          card.checklist.map(function (c, j) {
            var s = checks ? stateOf(checks[c.id], cycle) : 'unknown', note = checks ? stateNote(checks[c.id], cycle) : 'The full text has not been read, so nothing can be said here.';
            return h('td', h('button.gx-cell', { type: 'button', tabindex: !i && !j ? '0' : '-1', 'data-cell': true, 'data-title': p.name + ' · ' + c.label, 'data-state': s, 'data-note': note || '', 'aria-label': p.name + ', ' + c.label + ': ' + SHORT[s] },
              stateMark(s), h('span.gx-cell__text', SHORT[s])));
          }));
      }))));
  }
  function byItem(list) { var m = {}; list.forEach(function (c) { m[c.item] = c; }); return m; }
  function legend(x) {
    return h('ul.gx-legend', { 'aria-label': 'Key' }, Object.keys(x.d.labels.checkStates).map(function (s) { return h('li', stateMark(s), x.d.labels.checkStates[s]); }),
      h('li', stateMark('unknown'), 'Not known: full text not read'));
  }

  /* ---- 3b. Views ------------------------------------------------------------- */
  var VIEWS = {};

  VIEWS.home = function (x, r, go) {
    var d = x.d, p = d.project, n = function (k) { return x.counts[k].value; };
    return {
      nav: 'home', title: 'Home', wide: true,
      main: [
        h('header.gx-hero',
          h('div', h('p.gx-eyebrow', 'The research question'), h('h2', { id: 'gx-title', tabindex: '-1' }, p.question), h('p', p.intro), h('p.gx-hero__status', p.status),
            h('div.gx-actions', h('button.gx-btn.gx-btn--main', { type: 'button', 'data-act': 'tour' }, icon('play'), '60-second tour'), h('a.gx-btn', { href: '#/guide' }, 'How to read this'))),
          h('a.gx-zero', { href: '#/card/fidelity/studies' }, h('b', n('studies-that-answer')), h('span', 'of ' + n('in-class-studies') + ' studies of this kind read so far answers either gap')))
        , section('Two gaps, graded twice', h('div.gx-two', d.cards.map(function (c) { return gapCard(x, c, go); })), gradeNote(x)),
        section('Four AI agents, one after another', pipeline(x, go), 'Separate AI roles, each checking the one before. Not independent human review. Select any step.'),
        section('How the search narrowed', funnel(x)),
        section('Moments worth opening', rows(momentLinks(x, go))),
        h('ul.gx-limits', p.limits.slice(0, 3).map(function (l) { return h('li', l.text); }), h('li', h('a', { href: '#/guide' }, 'All limits of this record')))
      ]
    };
  };
  function gradeNote(x) {
    return ['legitimacy', 'importance'].map(function (k, i) { var c = x.criteria[k]; return [i ? h('br') : null, h('b', c.label + ': '), c.question.charAt(0).toLowerCase() + c.question.slice(1)]; });
  }
  function gapCard(x, c, go) {
    return h('article.gx-card', h('p.gx-eyebrow', icon(c.id), c.label + ' · ' + c.shortTitle), h('h4', h('a', { href: go(cardPath(c.id)) }, c.title)),
      gradeTable(x, c), h('p.gx-card__foot', h('span', 'Open and provisional'), h('span.gx-card__go', { 'aria-hidden': 'true' }, 'Open card', icon('next'))));
  }
  function funnel(x) {
    var steps = [['results-screened', 'search results screened'], ['papers-registered', 'papers registered'], ['in-class-studies', 'in-class studies read'], ['studies-that-answer', 'answer either gap']];
    return h('ol.gx-funnel', steps.map(function (s) { return h('li', h('b', num(x.counts[s[0]].value)), h('span', s[1])); }));
  }
  function momentLinks(x, go) {
    return x.d.episodes.map(function (e) { return row(go('moment/' + e.id), icon(e.stage ? 'automatic' : 'auditor'), e.title, MOMENT[e.id]); })
      .concat(row(go('finding/missed-algorithm-designed-mems'), icon('warning'), 'The paper no search had found', 'A 2005 study on the same question, spotted by the Auditor'));
  }
  var MOMENT = { 'retained-share': '0.92 and 0.44 became 0.88 and 0.35', 'failed-first-check': 'Completed, and passed the second time', 'fidelity-nearest-study': 'Three agents, one figure, a corrected record' };

  VIEWS.card = function (x, r, go) {
    var c = x.cards[r.id], y = r.cycle;
    var tabs = h('nav.gx-tabs', { 'aria-label': c.shortTitle + ' card' }, Object.keys(TABS).map(function (t) {
      return h('a', { href: href(cardPath(c.id, t, y)), 'data-key': 'tab-' + t, 'aria-current': t === r.tab ? 'page' : null }, TABS[t]);
    }));
    var top = head([icon(c.id), c.label + ' · ' + c.shortTitle], c.title, r.tab === 'audit' ? null : cycleSwitch(y, function (cy) { return href(cardPath(c.id, r.tab, cy)); }));
    var v = CARD[r.tab](x, c, y, go);
    return { nav: 'card/' + c.id, title: c.shortTitle + ' · ' + TABS[r.tab] + (r.tab === 'audit' ? '' : ' · ' + CYCLES[y]), main: [top, tabs, v.main], side: v.side };
  };
  var CARD = {
    overview: function (x, c, y, go) {
      var g = grade(c, y), pr = c.problem.filter(function (p) { return p.cycle === y; })[0], best = c.nearest[0];
      var nearest = c.nearest.filter(function (n) { return x.papers[n.paper].checks && (y === LATEST || x.papers[n.paper].firstCycle === 'cycle-1'); });
      return {
        main: [
          h('p.gx-question', c.question), plain(c.plain),
          h('div.gx-two', ['legitimacy', 'importance'].map(function (k) {
            var cr = x.criteria[k];
            return h('a.gx-stat', { href: go('score/' + c.id + '-' + y + '-' + k) }, h('span.gx-stat__label', cr.label), score(g[k], cr.max), meter(g[k], cr.max, cr.label),
              y === 'cycle-2' ? delta(grade(c, 'cycle-1')[k], g[k]) : h('span.gx-delta', 'First grading'));
          })),
          section('What changed between the cycles', plain(c.change.plain)),
          section('What would close this gap', h('ol.gx-check', c.checklist.map(function (i) {
            return h('li', h('b', i.label), i.threshold ? h('span.gx-chip', i.threshold) : null, h('span', i.plain));
          })), 'One study has to meet all ' + c.checklist.length + ' items. ' + (c.checklist.some(function (i) { return i.thresholdIsOurs; }) ? 'The numbers are this project’s own proposals.' : '')),
          rows([row(go(cardPath(c.id, 'studies', y)), icon('papers'), 'See the nearest studies against this checklist', nearest.length + ' nearest studies read, starting with ' + x.papers[best.paper].name)]),
          more('The claim, word for word', [plain(c.claim.plain), record(c.claim.recorded, h('span.gx-by', 'Gap card, both cycles'), 'Wording on record')]),
          more('Why the question came up (' + CYCLES[y].toLowerCase() + ')', [plain(pr.plain), record(pr.recorded, byline(x, pr.by, go)), pr.correctedBy ? h('p.gx-corrected', icon('auditor'), h('span', 'The Auditor later corrected numbers in this passage. ', h('a', { href: go('finding/' + pr.correctedBy) }, 'See the correction'))) : null]),
          more('Do the thresholds create the gap?', plain(c.thresholdTest))
        ],
        side: [sideBox('Status', [h('p', c.statusText), facts([['Shown', CYCLES[y] + ' of 2'], ['Graded by', byline(x, 'grader-' + y, go)]])]),
          sideBox('What would refute it', h('p', c.refutedBy)), sideBox('Which studies count', h('ul.gx-list', c.classItems.map(function (t) { return h('li', t); })))]
      };
    },
    rubric: function (x, c, y, go) {
      var g = grade(c, y), one = grade(c, 'cycle-1'), axes = x.criteria.importance.parts, id = function (k) { return 'score/' + c.id + '-' + y + '-' + k; };
      var big = function (k) {
        var cr = x.criteria[k];
        return h('a.gx-stat.gx-stat--big', { href: go(id(k)) }, h('span.gx-stat__label', cr.label), h('span.gx-stat__q', cr.question), score(g[k], cr.max), meter(g[k], cr.max, cr.label),
          y === 'cycle-2' ? delta(one[k], g[k]) : null);
      };
      return {
        main: [h('div.gx-two', big('legitimacy'), big('importance')),
          section('Importance is the sum of five scores', h('ul.gx-axes', axes.map(function (k) {
            var cr = x.criteria[k], v = g.axes[k];
            return h('li', h('a', { href: go(id(k)) }, h('span.gx-axes__text', h('b', cr.label), h('span', cr.question)), meter(v, cr.max, cr.label), score(v, cr.max),
              h('span.gx-axes__delta', y === 'cycle-2' ? delta(one.axes[k], v) : null), icon('next')));
          })), x.scores[c.id + '-' + y + '-importance'].sum)],
        side: [sideBox('Given by', [byline(x, 'grader-' + y, go), h('p', 'An AI agent, working from the audited record. A grade is not scientific acceptance.')]),
          sideBox('What the grades mean', [h('p', x.d.rubric.intro), h('p.gx-fine', x.d.rubric.note)])]
      };
    },
    studies: function (x, c, y, go) {
      var then = function (id) { return y === LATEST || x.papers[id].firstCycle === 'cycle-1'; };
      var near = c.nearest.map(function (n) { return n.paper; }).filter(then);
      var rest = function (kind) { return x.d.papers.filter(function (p) { return p.kind === kind && p.checks && near.indexOf(p.id) === -1 && then(p.id); }).map(function (p) { return p.id; }); };
      var other = rest('in-class'), neighbours = rest('near-neighbour');
      return {
        main: [
          h('p.gx-question', 'No study read so far fills a whole row.'),
          h('div.gx-detail', { id: 'gx-detail', 'aria-live': 'polite' }, h('p', 'Select a mark to see the reason. Arrow keys move between marks.')),
          section('Nearest to the checklist', matrix(x, c, near, y, go, 'Nearest studies against the closing checklist'), y === LATEST ? null : 'Papers registered in cycle 2 are left out here.'),
          legend(x),
          other.length ? more('Other in-class studies (' + other.length + ')', matrix(x, c, other, y, go, 'Other in-class studies against the checklist')) : null,
          neighbours.length ? more('Close neighbours (' + neighbours.length + '): used for comparison, cannot answer the card', matrix(x, c, neighbours, y, go, 'Close neighbours against the checklist')) : null,
          section('Why these are the nearest', rows(c.nearest.filter(function (n) { return then(n.paper); }).map(function (n) {
            return row(go('paper/' + n.paper), icon('papers'), x.papers[n.paper].name + ': ' + (y === LATEST ? n.role : KIND1[x.papers[n.paper].kind].toLowerCase()), y === LATEST ? n.plain : x.papers[n.paper].title);
          })))
        ],
        side: [sideBox('Reading this table', h('p', 'The checklist is this project’s own. A paper that does not meet an item had other aims; this says nothing about its quality.')),
          sideBox('Filled in by', [byline(x, 'researcher-' + y, go), h('p', 'then checked by'), byline(x, 'auditor-' + y, go)]),
          sideBox('The items', h('dl.gx-terms', c.checklist.map(function (i) { return [h('dt', i.label), h('dd', i.plain)]; })))]
      };
    },
    audit: function (x, c, y, go) {
      return {
        main: Object.keys(CYCLES).map(function (cy) {
          var list = c.findings.filter(function (f) { return x.findings[f].cycle === cy && x.stages[x.findings[f].by]; });
          return section(CYCLES[cy] + ': ' + plural(list.length, 'finding'), rows(list.map(function (f) { return findingRow(x, f, go); })));
        }).concat(section('Raised automatically', rows(c.findings.filter(function (f) { return !x.stages[x.findings[f].by]; }).map(function (f) { return findingRow(x, f, go); }))), section('Still open', rows(c.openQuestions.map(function (q) { return row(go('question/' + q), icon('questions'), x.openQuestions[q].question); })))),
        side: [sideBox('What the Auditor does', h('p', x.agents.auditor.job)), severityBox(x)]
      };
    }
  };
  function severityBox(x) {
    return sideBox('Levels', h('dl.gx-terms', Object.keys(x.d.labels.severities).map(function (k) { var s = x.d.labels.severities[k]; return [h('dt', s.label), h('dd', s.plain)]; })));
  }

  VIEWS.score = function (x, r, go) {
    var s = x.scores[r.id], cr = x.criteria[s.criterion], c = x.cards[s.card], by = 'grader-' + s.cycle;
    var other = s.cycle === 'cycle-1' ? 'cycle-2' : 'cycle-1', o = x.scores[s.card + '-' + other + '-' + s.criterion];
    var order = x.d.rubric.criteria.map(function (k) { return k.id; }), at = order.indexOf(s.criterion);
    var pager = function (i, label, ic) { return order[i] ? h('a.gx-btn', { href: go('score/' + s.card + '-' + s.cycle + '-' + order[i]), 'class': 'gx-pager--' + ic }, ic === 'back' ? icon(ic) : null, h('span', h('small', label), x.criteria[order[i]].label), ic === 'next' ? icon(ic) : null) : null; };
    return {
      nav: 'card/' + c.id, title: cr.label + ', ' + c.shortTitle + ', ' + CYCLES[s.cycle],
      main: [head([icon(c.id), c.shortTitle + ' · Rubric'], cr.label, cycleSwitch(s.cycle, function (cy) { return href('score/' + s.card + '-' + cy + '-' + s.criterion); }), cr.question),
        h('div.gx-big', score(s.value, s.max), h('div', meter(s.value, s.max, cr.label),
          h('p', s.value === o.value ? 'The same in both cycles.' : 'Cycle 1: ' + (s.cycle === 'cycle-1' ? s : o).value + '. Cycle 2: ' + (s.cycle === 'cycle-1' ? o : s).value + '.', s.sum ? ' ' + s.sum : ''))),
        plain(s.plain),
        s.parts ? section('The five parts', h('ul.gx-axes', s.parts.map(function (p) {
          var q = x.scores[p], k = x.criteria[q.criterion];
          return h('li', h('a', { href: go('score/' + p) }, h('span.gx-axes__text', h('b', k.label), h('span', q.plain)), meter(q.value, q.max, k.label), score(q.value, q.max), icon('next')));
        }))) : null,
        record(s.recorded, byline(x, by, go)),
        record(s.whyNotHigher, byline(x, by, go), 'Why not higher, on record'),
        s.evidence.length ? section('Evidence behind it (' + s.evidence.length + ')', rows(s.evidence.map(function (e) { return quoteRow(x, e, go); })))
          : s.parts ? null : h('p.gx-fine', 'No quote was used for this score.'),
        h('nav.gx-pager', { 'aria-label': 'Other scores' }, pager(at - 1, 'Previous score', 'back'), pager(at + 1, 'Next score', 'next'))],
      side: [sideBox('Given by', [byline(x, by, go), h('p', 'An AI agent. A low score means that little has been shown so far, not that the question is unimportant.')]),
        sideBox('All scores, ' + CYCLES[s.cycle].toLowerCase(), h('ul.gx-mini', order.map(function (k) {
          var q = x.scores[s.card + '-' + s.cycle + '-' + k];
          return h('li', h('a', { href: go('score/' + q.id), 'aria-current': k === s.criterion ? 'true' : null }, h('span', x.criteria[k].label), h('span', q.value + '/' + q.max)));
        }))), wordKey(x, [s.recorded, s.whyNotHigher], [s.card])]
    };
  };

  VIEWS.quote = function (x, r, go) {
    var e = x.evidence[r.id], p = x.papers[e.paper];
    var usedIn = function (cy) {
      return e.usedInScores.filter(function (id) { return x.scores[id].cycle === cy; }).map(function (id) {
        var s = x.scores[id]; return row(go('score/' + id), score(s.value, s.max), x.criteria[s.criterion].label, x.cards[s.card].shortTitle + ' · ' + CYCLES[cy]);
      });
    };
    return {
      nav: 'papers', title: 'Quote from ' + p.name,
      main: [head([icon('papers'), 'Evidence'], 'What the paper says'),
        h('figure.gx-quote', h('blockquote', e.quote), h('figcaption', h('a', { href: go('paper/' + p.id) }, p.name), ' · exact words of the paper'), e.quoteNote ? h('p.gx-fine', e.quoteNote) : null),
        plain(e.plain), h('div.gx-actions', p.links.map(function (l, i) { return external(l, !i); }), h('a.gx-btn', { href: go('paper/' + p.id) }, 'About this paper', icon('next'))),
        usedIn('cycle-2').length ? section('Used in these scores', rows(usedIn('cycle-2'))) : null,
        usedIn('cycle-1').length ? more('Used in ' + plural(usedIn('cycle-1').length, 'score') + ' of cycle 1', rows(usedIn('cycle-1'))) : null],
      side: [paperBox(x, p), e.supports.length ? sideBox('Used on', facts(e.supports.map(function (s) { return [x.cards[s.card].shortTitle, s.cycles.map(function (c) { return CYCLES[c]; }).join(' and ')]; }))) : null]
    };
  };
  function paperBox(x, p, own) {
    return sideBox('The paper', facts([own ? null : ['Title', p.title], p.authors ? ['Authors', p.authors] : null, ['Published', p.venue || String(p.year)], ['How it was read', p.read], [p.kind === 'unread' ? 'Named in the record' : 'Registered as a source', CYCLES[p.firstCycle]]]));
  }

  VIEWS.paper = function (x, r, go) {
    var p = x.papers[r.id], near = x.d.cards.reduce(function (o, c) { return o.concat(c.nearest.filter(function (n) { return n.paper === p.id; }).map(function (n) { return { card: c, n: n }; })); }, []);
    var qs = x.d.openQuestions.filter(function (q) { return q.papers.indexOf(p.id) !== -1; });
    return {
      nav: 'papers', title: p.name,
      main: [head([icon('papers'), KIND1[p.kind]], p.name, null, p.title),
        h('div.gx-actions', p.links.map(function (l, i) { return external(l, !i); })),
        plain(p.use),
        p.evidence.length ? section('Quote on record', rows(p.evidence.map(function (e) { return quoteRow(x, e, go); }))) : null,
        near.map(function (o) { return h('div.gx-note', h('p', h('b', o.card.shortTitle + ': ' + o.n.role + '.'), ' ' + o.n.plain), o.n.episodes.map(function (e) { return h('p', h('a', { href: go('moment/' + e) }, x.episodes[e].title)); })); }),
        section('Against the two checklists', p.checks ? h('div.gx-two', x.d.cards.map(function (c) {
          var m = byItem(p.checks[c.id]);
          return h('div.gx-panel', h('h4', h('a', { href: go(cardPath(c.id, 'studies')) }, c.shortTitle)), h('ul.gx-states', c.checklist.map(function (i) {
            var k = m[i.id];
            return h('li', stateMark(k.state), h('span', h('b', i.label), h('span', SHORT[k.state] + (k.note ? ': ' + k.note : '')), k.cycle1State ? h('small', 'Cycle 1 said: ' + SHORT[k.cycle1State].toLowerCase()) : null));
          })));
        })) : h('p.gx-fine', 'No checklist states are recorded for this paper.'), 'The checklist is this project’s own, not a measure of the paper’s quality.'),
        p.findings.length ? section('Audit findings that mention it', rows(p.findings.map(function (f) { return findingRow(x, f, go, true); }))) : null,
        qs.length ? section('Open questions about it', rows(qs.map(function (q) { return row(go('question/' + q.id), icon('questions'), q.question); }))) : null],
      side: [paperBox(x, p, true), sideBox(KIND1[p.kind], [h('p', x.d.labels.paperKinds[p.kind] + '.'), p.outsideBecause ? h('p', p.outsideBecause) : null])]
    };
  };

  VIEWS.papers = function (x, r, go) {
    var list = x.d.papers.filter(function (p) { return !r.id || p.kind === r.id; });
    var tab = function (id, label, n) { return h('a', { href: href(id ? 'papers/' + id : 'papers'), 'data-key': 'kind-' + (id || 'all'), 'aria-current': (r.id || '') === id ? 'page' : null }, label, h('small', n)); };
    return {
      nav: 'papers', title: r.id ? 'Papers: ' + KINDS[r.id] : 'Papers',
      main: [head([icon('papers'), 'Sources'], plural(x.d.papers.length, 'paper'), null, x.counts['papers-registered'].value + ' registered, and ' + x.d.papers.filter(function (p) { return p.kind === 'unread'; }).length + ' that are known but not read.'),
        h('nav.gx-filter', { 'aria-label': 'Kind of paper' }, tab('', 'All', x.d.papers.length), Object.keys(KINDS).map(function (k) { return tab(k, KINDS[k], x.d.papers.filter(function (p) { return p.kind === k; }).length); })),
        r.id ? h('p.gx-sec__note', x.d.labels.paperKinds[r.id] + '.') : null,
        rows(list.map(function (p) { return paperRow(x, p.id, go); }))],
      side: [sideBox('Not seen', [h('p.gx-num', x.counts['wanted-unread'].value), h('p', x.counts['wanted-unread'].plain)]), terms(x, ['in-class', 'nearest-miss'])]
    };
  };

  VIEWS.agents = function (x, r, go) {
    return {
      nav: 'agents', title: 'Agents',
      main: [head([icon('agents'), 'How the work was done'], 'Four agents, two cycles', null, 'Each works separately and checks what came before.'), pipeline(x, go),
        x.d.project.cycles.map(function (c) { return section(c.label, plain(c.plain)); }),
        section('The agents', rows(x.d.agents.map(function (a) { return row(go('agent/' + a.id), icon(a.id), a.name, a.job); })))],
      side: [sideBox('AI, not people', h('p', x.d.project.limits[0].text)), sideBox('About GAP-LRD', h('p', x.d.project.howItWorks))]
    };
  };
  VIEWS.agent = function (x, r, go) {
    var a = x.agents[r.id];
    return {
      nav: 'agents', title: a.name,
      main: [head([icon(a.id), 'Agent'], a.name, null, a.job), section('What it checks', h('p', a.checks)),
        section('Its two turns', h('div.gx-two', a.stages.map(function (s) {
          return h('a.gx-turn', { href: go('stage/' + s.id) }, h('span.gx-eyebrow', CYCLES[s.cycle]), h('b.gx-num', stageNumber(x, a.id, s.cycle)), h('span.gx-turn__unit', STAGE_UNIT[a.id]), h('span', s.did), h('span.gx-card__go', 'Open', icon('next')));
        })))],
      side: [sideBox('Where it sits', h('ol.gx-mini', x.d.agents.map(function (b) { return h('li', h('a', { href: go('agent/' + b.id), 'aria-current': a.id === b.id ? 'true' : null }, h('span', b.name), h('span', ROLE[b.id]))); }))), sideBox('AI, not people', h('p', x.d.project.limits[0].text))]
    };
  };
  VIEWS.stage = function (x, r, go) {
    var a = x.stages[r.id].agent, s = x.stages[r.id].stage, ep = x.d.episodes.filter(function (e) { return e.stage === s.id || e.steps.some(function (t) { return t.by === s.id; }); });
    return {
      nav: 'agents', title: a.name + ', ' + CYCLES[s.cycle],
      main: [head([icon(a.id), 'Agent turn'], a.name + ', ' + CYCLES[s.cycle].toLowerCase(), cycleSwitch(s.cycle, function (cy) { return href('stage/' + a.id + '-' + cy); })),
        h('div.gx-big.gx-big--turn', h('span.gx-score', h('b', stageNumber(x, a.id, s.cycle))), h('div', h('p', h('b', STAGE_UNIT[a.id])), h('p', s.did))),
        section('Decisions it made', h('ul.gx-decisions', s.decisions.map(function (t) { return h('li', icon('check'), h('span', t)); })), 'Plain summary'),
        s.findings.length ? section('Its findings', rows(s.findings.map(function (f) { return findingRow(x, f, go); }))) : null,
        s.scores.length ? section('Its scores', h('div.gx-two', x.d.cards.map(function (c) {
          return h('div.gx-panel', h('h4', c.shortTitle), h('ul.gx-mini', s.scores.filter(function (i) { return x.scores[i].card === c.id; }).map(function (i) {
            var q = x.scores[i]; return h('li', h('a', { href: go('score/' + i) }, h('span', x.criteria[q.criterion].label), h('span', q.value + '/' + q.max)));
          })));
        }))) : null,
        record(s.recorded, byline(x, s.id), null, function (ids) {
          return h('p.gx-corrected', icon('auditor'), h('span', 'The Auditor later questioned part of this passage: ', ids.map(function (f, i) { return [i ? '; ' : '', h('a', { href: go('finding/' + f) }, x.findings[f].title)]; }), '.'));
        }),
        s.next ? section('What the next agent corrected', [h('p', byline(x, s.next.by, go)), plain(s.next.plain), s.next.findings.length ? rows(s.next.findings.map(function (f) { return findingRow(x, f, go); })) : null]) : null,
        ep.length ? section('Part of', rows(ep.map(function (e) { return row(go('moment/' + e.id), icon('auditor'), e.title, MOMENT[e.id]); }))) : null],
      side: [sideBox('The whole run', h('ol.gx-mini', x.d.project.cycles.reduce(function (o, c) { return o.concat(c.stages); }, []).map(function (i) {
        return h('li', h('a', { href: go('stage/' + i), 'aria-current': i === s.id ? 'true' : null }, h('span', x.stages[i].agent.name), h('span', CYCLES[x.stages[i].stage.cycle])));
      }))), sideBox('What this agent does', [h('p', a.job), h('p', a.checks)]), wordKey(x, [s.recorded])]
    };
  };

  VIEWS.findings = function (x, r, go) {
    var n = x.counts['audit-findings'], auto = x.d.findings.filter(function (f) { return !x.stages[f.by]; });
    return {
      nav: 'findings', title: 'Audit findings',
      main: [head([icon('findings'), 'Quality control'], plural(n.value, 'audit finding'), null, n.plain),
        Object.keys(CYCLES).map(function (cy) {
          var l = x.d.findings.filter(function (f) { return f.cycle === cy && x.stages[f.by]; });
          return section(CYCLES[cy], rows(l.map(function (f) { return findingRow(x, f.id, go); })));
        }), section('Raised automatically', rows(auto.map(function (f) { return findingRow(x, f.id, go); })))],
      side: [severityBox(x), sideBox('Closed or open', h('p', 'Findings of cycle 1 could be closed by the Auditor in cycle 2. Findings of cycle 2 were still open when this snapshot was taken.'))]
    };
  };
  VIEWS.finding = function (x, r, go) {
    var f = x.findings[r.id], sev = x.d.labels.severities[f.severity], auto = !x.stages[f.by], eps = x.d.episodes.filter(function (e) { return e.finding === f.id; });
    /* the passage kept for the automatic warning is the Researcher's account of the event */
    var speaker = auto ? 'researcher-' + f.cycle : f.by;
    return {
      nav: 'findings', title: f.title,
      main: [head([icon(f.severity), sev.label + ' · ' + CYCLES[f.cycle]], f.title),
        h('ul.gx-chips', h('li', byline(x, f.by, go, CYCLES[f.cycle])), h('li', chip(x.d.labels.findingStatus[f.status], f.status === 'resolved' ? 'check' : 'questions')), f.graderAgreed ? h('li', chip('The Grader agreed', 'grader')) : null),
        plain(f.plain), record(f.recorded, byline(x, speaker, go)),
        f.resolution ? record(f.resolution.recorded, byline(x, f.resolution.by, go), 'How it was closed, on record') : null,
        eps.length ? section('Follow it step by step', rows(eps.map(function (e) { return row(go('moment/' + e.id), icon('auditor'), e.title, MOMENT[e.id]); }))) : null,
        f.papers.length ? section('Papers involved', rows(f.papers.map(function (p) { return paperRow(x, p, go); }))) : null],
      side: [sideBox('Concerns', h('ul.gx-mini', f.cards.map(function (c) { return h('li', h('a', { href: go(cardPath(c, 'audit')) }, h('span', x.cards[c].shortTitle), h('span', x.cards[c].label))); }))), sideBox(sev.label, h('p', sev.plain)), wordKey(x, [f.recorded, f.resolution && f.resolution.recorded], f.cards)]
    };
  };

  VIEWS.moment = function (x, r, go) {
    var e = x.episodes[r.id];
    return {
      nav: 'agents', title: e.title,
      main: [head([icon('auditor'), 'A moment from the record'], e.title, null, MOMENT[e.id]),
        e.steps.some(function (s) { return s.values; }) ? h('div.gx-panel', h('p.gx-label', 'Share of the predicted change that survived'), h('ol.gx-share', e.steps.filter(function (s) { return s.values; }).map(function (s) {
          return h('li', h('span.gx-share__who', who(x, s.by).name), h('span.gx-share__bars', s.values.map(function (v, i) {
            return h('span.gx-share__bar', h('span.gx-share__track', { 'aria-hidden': 'true' }, h('span', { style: 'width:' + 100 * v + '%' })), h('b', v), h('small', i ? 'another beam' : 'one beam'));
          })));
        }))) : null,
        plain(e.plain),
        e.steps.length ? h('ol.gx-steps', e.steps.map(function (s) { return h('li', h('span.gx-steps__dot', icon(who(x, s.by).icon)), h('div', h('p.gx-steps__head', byline(x, s.by, go), h('b', s.plain)), record(s.recorded))); })) : null,
        h('div.gx-note', h('p', e.after)),
        rows([e.finding ? findingRow(x, e.finding, go, true) : null, e.stage ? row(go('stage/' + e.stage), icon(x.stages[e.stage].agent.id), x.stages[e.stage].agent.name + ', ' + CYCLES[x.stages[e.stage].stage.cycle].toLowerCase(), 'The turn in which it happened') : null].filter(Boolean))],
      side: [e.cards.length ? sideBox('Concerns', h('ul.gx-mini', e.cards.map(function (c) { return h('li', h('a', { href: go(cardPath(c)) }, h('span', x.cards[c].shortTitle), h('span', x.cards[c].label))); }))) : null, wordKey(x, e.steps.map(function (s) { return s.recorded; }), e.cards),
        sideBox('Other moments', h('ul.gx-mini', x.d.episodes.filter(function (o) { return o !== e; }).map(function (o) { return h('li', h('a', { href: href('moment/' + o.id) }, h('span', o.title))); })))]
    };
  };

  VIEWS.questions = function (x, r, go) {
    return {
      nav: 'questions', title: 'Open questions',
      main: [head([icon('questions'), 'Not settled'], plural(x.d.openQuestions.length, 'open question'), null, 'What the record could not answer when the snapshot was taken.'),
        rows(x.d.openQuestions.map(function (q) { return row(go('question/' + q.id), icon('questions'), q.question, q.cards.map(function (c) { return x.cards[c].shortTitle; }).join(' and ')); }))],
      side: [sideBox('Not seen', [h('p.gx-num', x.counts['wanted-unread'].value), h('p', x.counts['wanted-unread'].plain)])]
    };
  };
  VIEWS.question = function (x, r, go) {
    var q = x.openQuestions[r.id];
    return {
      nav: 'questions', title: q.question,
      main: [head([icon('questions'), 'Open question'], q.question), plain(q.plain), q.recorded ? record([{ text: q.recorded }], byline(x, 'researcher-cycle-2', go), 'Question on record') : null,
        q.finding ? section('Raised in', rows([findingRow(x, q.finding, go, true)])) : null, section('Papers involved', rows(q.papers.map(function (p) { return paperRow(x, p, go); })))],
      side: [sideBox('Concerns', h('ul.gx-mini', q.cards.map(function (c) { return h('li', h('a', { href: go(cardPath(c)) }, h('span', x.cards[c].shortTitle), h('span', x.cards[c].label))); })))]
    };
  };

  VIEWS.guide = function (x) {
    var p = x.d.project, w = p.wording;
    return {
      nav: 'guide', title: 'How to read this',
      main: [head([icon('guide'), 'Guide'], 'How to read this', null, p.recordedNotice),
        section('Two voices', h('div.gx-two', h('div', plain(w.plain)), record([{ text: 'Agent text. [Høj et al. 2021] [...]' }], h('span.gx-by', 'Example')))),
        h('ul.gx-list', [w.recorded, w.brackets, w.cuts, w.fails, w.corrected].map(function (t) { return h('li', t); })),
        section('Limits of this record', h('ul.gx-list', p.limits.map(function (l) { return h('li', l.text); }))),
        section('The two grades', [h('p', x.d.rubric.intro), h('dl.gx-terms', x.d.rubric.criteria.map(function (c) { return [h('dt', c.label + ' (0 to ' + c.max + ')'), h('dd', c.question)]; })), h('p.gx-fine', x.d.rubric.note)]),
        section('Counts', h('dl.gx-terms', p.counts.map(function (c) { return [h('dt', num(c.value) + ' · ' + c.label), h('dd', c.plain)]; }))),
        section('Words', h('dl.gx-terms', x.d.glossary.map(function (g) { return [h('dt', g.term), h('dd', g.plain)]; })))],
      side: [sideBox('About GAP-LRD', h('p', p.howItWorks)), sideBox('Recorded', [h('p', p.dates.recorded), h('p', p.dates.note)])]
    };
  };

  function render(x, r) {
    var v = VIEWS[r.type](x, r, linker(x, r));
    v.crumbs = crumbs(x, r);
    return v;
  }

  /* Summary for visitors without JavaScript, and behind the error screen. No in-app links. */
  function staticHome(d) {
    var x = index(d), p = d.project;
    return [h('p.gx-eyebrow', 'The research question'), h('h2', p.question), h('p', p.intro), h('p.gx-hero__status', p.status), h('p.gx-sec__note', gradeNote(x)),
      h('div.gx-two', d.cards.map(function (c) { return h('article.gx-card', h('p.gx-eyebrow', c.label + ' · ' + c.shortTitle), h('h3', c.title), gradeTable(x, c), h('p', c.claim.plain)); })),
      h('h3', 'How the search narrowed'), funnel(x),
      h('h3', 'Four AI agents, one after another'), h('ol.gx-list', d.agents.map(function (a) { return h('li', h('b', a.name + '. '), a.job); })),
      h('h3', 'Nearest studies read'), h('ul.gx-list', d.cards[0].nearest.concat(d.cards[1].nearest).filter(function (n, i, l) { return x.papers[n.paper].checks && l.findIndex(function (m) { return m.paper === n.paper; }) === i; }).map(function (n) {
        var q = x.papers[n.paper]; return h('li', h('a', { href: q.links[0].url, rel: 'noopener' }, q.name), ': ' + q.title);
      })),
      h('h3', 'Limits of this record'), h('ul.gx-list', h('li', p.recordedNotice), p.limits.map(function (l) { return h('li', l.text); }))];
  }

  var NAV = [['home', '', 'Home', 'home'], ['card/fidelity', 'card/fidelity', 'Fidelity', 'fidelity'], ['card/advantage', 'card/advantage', 'Advantage', 'advantage'], ['agents', 'agents', 'Agents', 'agents'],
    ['papers', 'papers', 'Papers', 'papers'], ['findings', 'findings', 'Findings', 'findings'], ['questions', 'questions', 'Questions', 'questions'], ['guide', 'guide', 'Guide', 'guide']];

  var TOUR = [
    ['', 'Can AI-designed resonators be trusted after fabrication? None of the 14 studies of this kind read so far settles it.'],
    ['moment/fidelity-nearest-study', 'The nearest study says little in words, but its figure shows more. The Auditor noticed, the Grader checked, and the record was corrected.'],
    ['moment/retained-share', 'Here the Auditor corrected two numbers. The Researcher’s original sentence stays visible.'],
    ['finding/missed-algorithm-designed-mems', 'No search returned a 2005 paper on this very question. The Auditor found it. It is still unread, and the search is still incomplete.'],
    ['card/advantage/rubric', 'The result: on this card legitimacy moved from 1 to 2 and importance from 6 to 7. Comparisons that are known but unread still hold legitimacy back. Select any score to see why.']
  ];

  /* ---- 4. Browser shell -------------------------------------------------------- */
  function start() {
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
  }
  function boot() {
    var app = document.getElementById('gap-explorer');
    if (!app) return;
    /* inside a closed demo panel: wait until its icon is used (assets/js/demos.js) */
    var panel = app.closest('.demo-panel');
    if (panel && !panel.classList.contains('is-open')) { panel.addEventListener('demo-open', boot, { once: true }); return; }
    var fallback = document.getElementById('gx-static'), source = app.getAttribute('data-src');
    var x = null, failure = null, current = null, idx = 0, scrolls = {}, pressed = null, tour = -1, copyTimer;
    var $ = {};
    function set(el, nodes) { el.textContent = ''; [].concat(nodes).forEach(function add(n) { if (Array.isArray(n)) n.forEach(add); else if (n) el.appendChild(toDom(n)); }); }
    function part(name, node) { $[name] = toDom(node); return $[name]; }

    /* frame */
    var bar = part('bar', h('div.gx-bar', h('span.gx-bar__logo', { 'aria-hidden': 'true' }, icon('findings')), h('span.gx-bar__name', 'Gap Explorer'), h('span.gx-bar__badge', 'Recorded snapshot, not live AI')));
    var tools = toDom(h('div.gx-tools'));
    tools.appendChild(part('menu', h('button.gx-tool.gx-tool--menu', { type: 'button', 'aria-expanded': 'false', 'aria-controls': 'gx-nav', 'data-act': 'menu' }, icon('menu'), hid('Sections'))));
    tools.appendChild(part('back', h('button.gx-tool', { type: 'button', 'data-act': 'back' }, icon('back'), h('span', 'Back'))));
    tools.appendChild(part('home', h('a.gx-tool', { href: '#/' }, icon('home'), h('span', 'Home'))));
    tools.appendChild(part('crumbs', h('nav.gx-crumbs', { 'aria-label': 'Breadcrumb' })));
    tools.appendChild(part('copy', h('button.gx-tool.gx-tool--copy', { type: 'button', 'data-act': 'copy' }, icon('link'), h('span', 'Copy link'))));
    var body = toDom(h('div.gx-body')), scroll = part('scroll', h('div.gx-scroll'));
    body.appendChild(part('nav', h('nav.gx-nav', { id: 'gx-nav', 'aria-label': 'Gap Explorer sections' })));
    scroll.appendChild(part('view', h('div.gx-view', { role: 'region', 'aria-labelledby': 'gx-title' })));
    scroll.appendChild(part('side', h('aside.gx-side', { 'aria-label': 'Context' })));
    body.appendChild(scroll);
    var tourBar = part('tour', h('div.gx-tour', { role: 'region', 'aria-label': 'Guided tour', hidden: true }, h('p.gx-tour__text', { 'aria-live': 'polite' }), h('div.gx-tour__ctl', h('button.gx-btn', { type: 'button', 'data-act': 'tour-prev' }, 'Previous'), h('button.gx-btn.gx-btn--main', { type: 'button', 'data-act': 'tour-next' }, 'Next'), h('button.gx-btn', { type: 'button', 'data-act': 'tour-end' }, 'End tour'))));
    [bar, tools, body, tourBar, part('live', h('p.visually-hidden', { 'aria-live': 'polite' }))].forEach(function (n) { app.insertBefore(n, fallback); });
    app.classList.add('is-ready');

    function inner() { return getComputedStyle(scroll).overflowY === 'auto'; }
    function frameTop() { return app.getBoundingClientRect().top + window.pageYOffset - document.querySelector('.site-header').offsetHeight - 8; }
    function readScroll() { return inner() ? scroll.scrollTop : window.pageYOffset; }
    /* no value: top of the view. The tour also brings the whole pane, and so its bar, into the window. */
    function toScroll(v, whole) {
      if (v === undefined) { scroll.scrollTop = 0; if (whole || window.pageYOffset > frameTop()) window.scrollTo(0, frameTop()); }
      else if (inner()) scroll.scrollTop = v; else window.scrollTo(0, v);
    }
    function announce(t) { $.live.textContent = ''; setTimeout(function () { $.live.textContent = t; }, 60); }
    function drawNav(active) {
      set($.nav, h('ul', NAV.map(function (n) { return h('li', h('a', { href: href(n[1]), 'aria-current': n[0] === active ? 'page' : null }, icon(n[3]), h('span', n[2]))); })));
    }
    function drawCrumbs(list) {
      set($.crumbs, h('ol', list.map(function (c, i) { return h('li', i === list.length - 1 ? h('span', { 'aria-current': 'page' }, c.name) : h('a', { href: c.href }, c.name)); })));
      $.back.dataset.up = list.length > 1 ? list[list.length - 2].href : '';
      if (idx > 0 || list.length > 1) $.back.removeAttribute('aria-disabled'); else $.back.setAttribute('aria-disabled', 'true');
    }
    function openMenu(on) { app.classList.toggle('is-menu', on); $.menu.setAttribute('aria-expanded', String(on)); }

    var ERR = {
      load: ['The record could not be loaded', 'The connection may have dropped. Try again. The summary saved with this page is below.'],
      data: ['The record could not be read', 'The data file arrived, but it is not in the form this page expects. The summary saved with this page is below.'],
      missing: ['This link does not lead anywhere', 'The item may have been renamed, or the link belongs to an earlier version of this page. Everything can be reached from Home.'],
      view: ['This view could not be shown', 'Something in it did not work. The rest of the explorer is still available.']
    };
    function showError(kind) {
      var e = ERR[kind], noData = kind === 'load' || kind === 'data';
      drawNav(''); drawCrumbs([{ name: 'Home', href: '#/' }].concat(noData ? [] : { name: 'Not shown', href: '#/' }));
      set($.view, h('div.gx-error', { role: 'alert' }, h('span.gx-error__icon', icon('warning')), h('h2', { id: 'gx-title', tabindex: '-1' }, e[0]), h('p', e[1]),
        h('div.gx-actions', h('a.gx-btn.gx-btn--main', { href: '#/', 'data-act': 'home' }, icon('home'), 'Home'), h('button.gx-btn', { type: 'button', 'data-act': 'retry' }, 'Try again'))));
      set($.side, []);
      app.classList.add('is-single'); app.classList.toggle('is-fallback', noData);
      if (noData) $.view.appendChild(fallback); 
      document.title = e[0] + ' — Gap Explorer';
    }

    function show(how) {
      var same = null, v;
      openMenu(false);
      if (!x) { if (failure) showError(failure); return; }
      app.classList.remove('is-fallback');
      if (fallback.parentNode !== app) app.appendChild(fallback);
      try {
        var hash = location.hash, r = hash === '' || hash === '#' || hash === '#main' ? parse(x, '#/') : parse(x, hash);
        if (!r) { current = null; showError('missing'); }
        else {
          v = render(x, r);
          var main = v.main, side = v.side || [];
          set($.view, main); set($.side, side); /* build first, then label */
          drawNav(v.nav); drawCrumbs(v.crumbs);
          app.classList.toggle('is-single', !$.side.childNodes.length);
          document.title = (r.type === 'home' ? '' : v.title + ' — ') + 'GAP-LRD — AI Demo — Seyedhamidreza Alaie';
          current = r;
        }
      } catch (err) { if (window.console) console.error(err); current = null; showError('view'); }
      if (pressed) same = app.querySelector('[data-key="' + pressed + '"]');
      if (same && how !== 'back') { same.focus({ preventScroll: true }); announce(v ? v.title : ''); }
      else if (how !== 'first') {
        toScroll(how === 'back' ? scrolls[idx] : undefined, how === 'tour');
        if (how !== 'tour') { var t = document.getElementById('gx-title'); if (t) t.focus({ preventScroll: true }); }
      }
      pressed = null;
      drawTour();
    }

    /* history: every entry of this page carries its position, so Back can tell what is behind it */
    function stamp(n, url) { try { history.replaceState({ gx: n }, '', url || location.href); } catch (e) { /* e.g. sandboxed */ } idx = n; }
    window.addEventListener('hashchange', function () {
      if (panel && !panel.classList.contains('is-open')) { closed = true; return; }
      var st = history.state, how = 'new';
      if (location.hash === '#main') { if (!st) stamp(idx + 1); return; }
      if (st && typeof st.gx === 'number') { how = st.gx !== idx ? 'back' : 'new'; idx = st.gx; }
      else { stamp(closed ? 0 : idx + 1); if (moving) how = 'tour'; }
      moving = closed = false;
      show(how);
    });
    var moving = false, closed = false;
    function goBack() {
      if ($.back.getAttribute('aria-disabled') === 'true') return;
      if (idx > 0) history.back();
      else if ($.back.dataset.up) { stamp(0, location.pathname + location.search + $.back.dataset.up); show('new'); }
    }
    function remember() { if (current) scrolls[idx] = readScroll(); }
    scroll.addEventListener('scroll', remember, { passive: true });
    window.addEventListener('scroll', function () { if (!inner()) remember(); }, { passive: true });

    /* scroll positions survive a reload */
    window.addEventListener('pagehide', function () { try { sessionStorage.setItem('gap-explorer-scroll', JSON.stringify(scrolls)); } catch (e) { /* storage off */ } });
    try { if (history.state) scrolls = JSON.parse(sessionStorage.getItem('gap-explorer-scroll')) || {}; } catch (e) { scrolls = {}; }

    /* tour */
    function drawTour() {
      tourBar.hidden = tour < 0; app.classList.toggle('is-tour', tour >= 0);
      if (tour < 0) return;
      var step = TOUR[tour], here = location.hash.replace(/^#\/?/, '') === step[0], b = tourBar.querySelectorAll('button');
      var text = 'Step ' + (tour + 1) + ' of ' + TOUR.length + '. ' + step[1];
      if ($.tour.firstChild.textContent !== text) $.tour.firstChild.textContent = text;
      b[0].disabled = tour === 0;
      b[1].textContent = !here ? 'Return to step ' + (tour + 1) : tour === TOUR.length - 1 ? 'Finish' : 'Next';
    }
    function tourTo(n) {
      tour = n;
      var target = '#/' + TOUR[n][0];
      if ((location.hash || '#/') === target) { toScroll(undefined, true); drawTour(); } else { moving = true; location.hash = target; }
      drawTour(); tourBar.querySelectorAll('button')[1].focus({ preventScroll: true });
    }
    function tourEnd() { tour = -1; drawTour(); var t = document.getElementById('gx-title'); if (t) t.focus({ preventScroll: true }); }

    function copy() {
      var url = location.origin + location.pathname + (current ? href(current.path) : '#/'), label = $.copy.lastChild;
      var done = function (ok) { label.textContent = ok ? 'Copied' : 'Copy failed'; announce(ok ? 'Link copied' : 'The link could not be copied. It is in the address bar.'); clearTimeout(copyTimer); copyTimer = setTimeout(function () { label.textContent = 'Copy link'; }, 2000); };
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(url).then(function () { done(true); }, function () { done(false); }); else done(false);
    }

    function cellDetail(b) {
      var box = document.getElementById('gx-detail'), old = app.querySelector('.gx-cell[aria-pressed="true"]');
      if (old) old.setAttribute('aria-pressed', 'false');
      b.setAttribute('aria-pressed', 'true');
      var s = b.dataset.state;
      set(box, h('p', stateMark(s), h('span', h('b', b.dataset.title), h('br'), s === 'unknown' ? b.dataset.note : (x.d.labels.checkStates[s] + (b.dataset.note ? ': ' + b.dataset.note : '')))));
    }
    app.addEventListener('click', function (ev) {
      var t = ev.target.closest('a, button');
      if (!t || !app.contains(t)) return;
      pressed = t.dataset.key || null;
      if (t.dataset.cell !== undefined) { focusCell(t); cellDetail(t); return; }
      switch (t.dataset.act) {
        case 'back': goBack(); break;
        case 'menu': openMenu(!app.classList.contains('is-menu')); break;
        case 'copy': copy(); break;
        case 'tour': tourTo(0); break;
        case 'tour-prev': tourTo(Math.max(0, tour - 1)); break;
        case 'tour-next':
          if (t.textContent.indexOf('Return') === 0) tourTo(tour); else if (tour === TOUR.length - 1) tourEnd(); else tourTo(tour + 1); break;
        case 'tour-end': tourEnd(); break;
        case 'retry': if (x) show('new'); else load(true); break;
      }
      /* a link to the view already shown fires no event: go to its top instead */
      if (t.tagName === 'A' && t.getAttribute('href') === (location.hash || '#/') && !ev.ctrlKey && !ev.metaKey && !ev.shiftKey) { ev.preventDefault(); show('new'); }
    });
    function focusCell(b) {
      b.closest('.gx-matrix').querySelectorAll('.gx-cell[tabindex="0"]').forEach(function (c) { c.tabIndex = -1; });
      b.tabIndex = 0; b.focus();
    }
    app.addEventListener('keydown', function (ev) {
      if (ev.key === 'Escape') { if (app.classList.contains('is-menu')) { openMenu(false); $.menu.focus(); } else if (tour >= 0) tourEnd(); return; }
      var b = ev.target, step = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] }[ev.key];
      if (!step || !b.classList || !b.classList.contains('gx-cell') || ev.altKey || ev.ctrlKey || ev.metaKey) return;
      ev.preventDefault();
      var col = b.parentNode.cellIndex + step[1], all = Array.prototype.filter.call(app.querySelectorAll('.gx-matrix tbody tr'), function (r) { return r.getClientRects().length; });
      var tr = all[all.indexOf(b.closest('tr')) + step[0]], cell = tr && tr.cells[col] && tr.cells[col].querySelector('.gx-cell');
      if (cell) { focusCell(cell); cell.scrollIntoView({ block: 'nearest' }); }
    });

    function load(again) {
      failure = null;
      set($.view, h('div.gx-loading', { role: 'status' }, h('span', { 'aria-hidden': 'true' }), h('p', { id: 'gx-title' }, 'Loading the record')));
      set($.side, []); app.classList.add('is-single'); app.classList.remove('is-fallback');
      if (fallback.parentNode !== app) app.appendChild(fallback);
      drawNav(''); drawCrumbs([{ name: 'Home', href: '#/' }]);
      var ctl = window.AbortController ? new AbortController() : null, timer = setTimeout(function () { if (ctl) ctl.abort(); }, 15000);
      fetch(source, { signal: ctl ? ctl.signal : undefined, cache: again ? 'reload' : 'default' }).then(function (res) {
        if (!res.ok) throw new Error('HTTP ' + res.status);
        return res.text();
      }).then(function (text) {
        clearTimeout(timer);
        try { var d = JSON.parse(text), bad = problems(d); if (bad.length) throw new Error('Unexpected data: ' + bad.join(', ')); x = index(d); }
        catch (e) { failure = 'data'; if (window.console) console.error(e); }
      }, function () { clearTimeout(timer); failure = 'load'; }).then(function () { var kept = scrolls[idx]; show(again ? 'new' : 'first'); if (!again && kept) toScroll(kept); });
    }

    if ('scrollRestoration' in history) history.scrollRestoration = 'manual';
    var known = history.state && typeof history.state.gx === 'number' ? history.state.gx : 0;
    stamp(known);
    load(false);
  }

  return { start: start, problems: problems, index: index, parse: parse, match: match, render: render, allPaths: allPaths, staticHome: staticHome, toHtml: toHtml, crumbs: crumbs, TOUR: TOUR, PLANNED: PLANNED, LISTS: LISTS };
}));
