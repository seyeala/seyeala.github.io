/* ==========================================================================
   Follow the Number (ai-demo.html): one value per share, traced back to its
   sources. Demo only. Not financial advice.
   assets/js/follow-number-engine.js does every calculation; this file shows it.

   1. Node builder: h() makes plain objects; patch() brings the page in line
      with them, so a slider keeps its focus and its drag. Text is always set
      as text. toHtml() serves tools/prerender.js.
   2. Addresses: #number/, #number/part/<id>[/<id>...], #number/<station>,
      each with its settings after "?".
   3. Views: plain functions of the data and the address.
   4. Browser shell: Back and Home, history, sliders, print, error states.
   ========================================================================== */
(function (root, factory) {
  'use strict';
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./follow-number-engine.js'));
  else if (root.FollowNumberEngine) { root.FollowNumber = factory(root.FollowNumberEngine); root.FollowNumber.start(); }
}(typeof self !== 'undefined' ? self : this, function (E) {
  'use strict';
  var STATIONS = [['sources', 'Sources'], ['tools', 'Tools'], ['inputs', 'Inputs'], ['model', 'Model'], ['review', 'Review'], ['artifacts', 'Artifacts'], ['report', 'Report']];
  var VIEW_IDS = STATIONS.map(function (x) { return x[0]; }), LINKS = [];

  /* ---- 1. Nodes ------------------------------------------------------------ */
  var SVG_TAGS = { svg: 1, path: 1 };
  function flat(list, out) {
    out = out || [];
    [].concat(list).forEach(function (k) {
      if (k === null || k === undefined || k === false || k === '') return;
      if (Array.isArray(k)) flat(k, out); else out.push(typeof k === 'object' ? k : String(k));
    });
    return out;
  }
  /* h('p.gx-note', { id: 'x' }, 'text', [more]); null and false children are skipped */
  function h(sel, props) {
    var parts = sel.split('.'), node = { tag: parts[0], props: {} }, i = 1;
    if (props && typeof props === 'object' && !Array.isArray(props) && !props.tag) { node.props = Object.assign({}, props); i = 2; }
    var cls = flat([parts.slice(1), node.props['class'] || []]).join(' ');
    if (cls) node.props['class'] = cls;
    node.kids = flat(Array.prototype.slice.call(arguments, i));
    if (node.props.href !== undefined && !/^#number\//.test(node.props.href) && LINKS.indexOf(node.props.href) === -1) throw new Error('Link not allowed');
    return node;
  }
  function empty(v) { return v === false || v === null || v === undefined; }
  function esc(s) { return String(s).replace(/[&<>"']/g, function (c) { return '&#' + c.charCodeAt(0) + ';'; }); }
  function toHtml(n) {
    if (typeof n === 'string') return esc(n);
    return '<' + n.tag + Object.keys(n.props).map(function (k) { var v = n.props[k]; return empty(v) ? '' : ' ' + k + (v === true ? '' : '="' + esc(v) + '"'); }).join('') + '>' + n.kids.map(toHtml).join('') + '</' + n.tag + '>';
  }
  function setProps(el, props) {
    Array.prototype.slice.call(el.attributes).forEach(function (a) { if (empty(props[a.name]) && !(a.name === 'open' && el.tagName === 'DETAILS')) el.removeAttribute(a.name); });
    Object.keys(props).forEach(function (k) {
      if (empty(props[k])) return;
      var v = props[k] === true ? '' : String(props[k]);
      if (el.getAttribute(k) !== v) el.setAttribute(k, v);
    });
    if (el.type === 'range' && Number(el.value) !== Number(props.value)) el.value = props.value;
  }
  function toDom(n) {
    if (typeof n === 'string') return document.createTextNode(n);
    var el = SVG_TAGS[n.tag] ? document.createElementNS('http://www.w3.org/2000/svg', n.tag) : document.createElement(n.tag);
    setProps(el, n.props);
    n.kids.forEach(function (k) { el.appendChild(toDom(k)); });
    return el;
  }
  /* Change only what differs; a different tag or data-key makes a new element. */
  function patch(parent, list) {
    list = flat(list);
    list.forEach(function (n, i) {
      var cur = parent.childNodes[i];
      if (!cur) parent.appendChild(toDom(n));
      else if (typeof n === 'string') { if (cur.nodeType !== 3) parent.replaceChild(toDom(n), cur); else if (cur.data !== n) cur.data = n; }
      else if (cur.nodeType !== 1 || cur.tagName.toLowerCase() !== n.tag || (cur.getAttribute('data-key') || '') !== String(n.props['data-key'] || '')) parent.replaceChild(toDom(n), cur);
      else { setProps(cur, n.props); patch(cur, n.kids); }
    });
    while (parent.childNodes.length > list.length) parent.removeChild(parent.lastChild);
  }

  var ICON = {
    home: 'M3 11 12 4l9 7M5 10v10h5v-6h4v6h5V10', back: 'M15 5l-7 7 7 7', next: 'M9 5l7 7-7 7', down: 'M5 9l7 7 7-7', close: 'M6 6l12 12M18 6 6 18', reset: 'M5 5v5h5M5.500 10a7.500 7.500 0 1 1-.8 5',
    link: 'M10 14a4 4 0 0 0 6 .4l3-3a4 4 0 0 0-5.700-5.700l-1.500 1.500M14 10a4 4 0 0 0-6-.4l-3 3a4 4 0 0 0 5.700 5.700l1.500-1.500',
    external: 'M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5', warn: 'M12 4 2.500 20h19zM12 10v4M12 17v.1', yes: 'M5 12.500l4.500 4.500L19 7', no: 'M6 6l12 12M18 6 6 18', blocked: 'M5 12h14',
    number: 'M8 4 6 20M17 4l-2 16M4 9h16M3.500 15h16', filing: 'M6 3h9l4 4v14H6zM14 3v5h5M9 12h7M9 16h7', guidance: 'M4 18l5-6 4 3 7-9M15 6h5v5', judgment: 'M12 12a4 4 0 1 0 0-8 4 4 0 0 0 0 8M4.500 21c0-4 3.500-6 7.500-6s7.500 2 7.500 6',
    computed: 'M5 3h14v18H5zM8.500 7h7M8.500 12h.1M12 12h.1M15.500 12h.1M8.500 16.500h.1M12 16.500h.1M15.500 16.500h.1', whatif: 'M4 7h9M17 7h3M4 17h3M11 17h9M15 4.500v5M9 14.500v5',
    sources: 'M4 5c3-1.500 6-1 8 1 2-2 5-2.500 8-1v14c-3-1.500-6-1-8 1-2-2-5-2.500-8-1zM12 6v14', tools: 'M4 5h16v6H4zM4 13h16v6H4zM7.500 8h.1M7.500 16h.1M12 8h5M12 16h5', inputs: 'M4 6h16M4 12h16M4 18h16M9 6v12', model: 'M4 20V9M10 20V4M16 20v-8M21 20H3', review: 'M12 3l8 3v6c0 5-3.500 8-8 9-4.500-1-8-4-8-9V6zM8.500 12l2.500 2.500 4.500-5',
    artifacts: 'M3 6h7l2 2h9v11H3z', report: 'M6 3h12v18H6zM9 8h6M9 12h6M9 16h3', print: 'M7 9V3h10v6M7 17H4V9h16v8h-3M7 14h10v7H7z', play: 'M8 5v14l11-7z', target: 'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8', lock: 'M6 11h12v9H6zM8.500 11V7.500a3.500 3.500 0 0 1 7 0V11'
  };
  function icon(name) { return h('svg.gx-i' + (name === 'play' ? '.is-solid' : ''), { viewBox: '0 0 24 24', width: '20', height: '20', 'aria-hidden': 'true', focusable: 'false' }, h('path', { d: ICON[name] })); }
  function hid(t) { return h('span.visually-hidden', t); }
  function commas(n) { return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ','); }
  function out(url, text) { return h('a.fn-out', { href: url, rel: 'noopener' }, text, icon('external')); }
  function by(list, id) { return list.filter(function (x) { return x.id === id; })[0]; }
  function money(x) { return E.format(x, 'usd_share'); }
  function signed(x) { return (x > 0.005 ? '+' : '') + money(x); }
  function percent(x) { return (x * 100).toFixed(1) + '%'; }
  var MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
  function longDate(iso) { var p = iso.split('-'); return MONTHS[p[1] - 1] + ' ' + Number(p[2]) + ', ' + p[0]; }
  /* '$39,745 million' as a big number with a small unit */
  function amount(text) { var m = /^(\S+) (.+)$/.exec(text); return m ? [m[1], h('small', ' ' + m[2])] : text; }
  function lower(s) { return s.charAt(0).toLowerCase() + s.slice(1); }

  /* ---- 2. Data and addresses -------------------------------------------------- */
  function problems(d) {
    if (!d || d.schema !== 'follow-number/1') return ['unknown format'];
    var bad = ['disclaimer', 'tags', 'sources', 'facts', 'inputs', 'scenarios', 'knobs', 'versions', 'tools', 'match', 'limits'].filter(function (k) { return !d[k] || (Array.isArray(d[k]) && !d[k].length); });
    if (!bad.length) try { d.scenarios.forEach(function (s) { E.run(d, s.id); }); if (E.audit(d, last(d).id).failed) bad.push('checks'); } catch (e) { bad.push('values'); }
    return bad;
  }
  function last(d) { return d.versions[d.versions.length - 1]; }
  function use(d) { LINKS = Object.keys(d.sources).map(function (k) { return d.sources[k].url; }).filter(function (u) { return /^https:\/\//.test(u || ''); }); }

  /* Work that depends only on its arguments, kept for the next drawing. */
  var kept = { data: null, trees: {}, matches: null, audits: {} };
  function memo(d) { if (kept.data !== d) { kept = { data: d, trees: {}, matches: null, audits: {} }; use(d); } return kept; }
  function treeOf(d, scenario, changes) {
    var k = memo(d), key = scenario + JSON.stringify(changes || {});
    if (!k.trees[key]) { if (Object.keys(k.trees).length > 40) k.trees = {}; k.trees[key] = E.breakdown(d, scenario, changes); }
    return k.trees[key];
  }
  function matches(d) { var k = memo(d); return k.matches || (k.matches = E.findMatches(d)); }
  function auditOf(d, id) { var k = memo(d); return k.audits[id] || (k.audits[id] = E.audit(d, id)); }
  function saves(d, scenario) { return treeOf(d, scenario).result; }

  function start0() { return { view: 'home', path: [], s: 'base', changes: {}, tour: false, ask: 'get-late', all: false, story: 'growth', game: {}, notes: [] }; }
  function tidy(x) { return Number(x.toFixed(7)); }
  function own(o, k) { return Object.prototype.hasOwnProperty.call(o, k); }

  /* The way from the top to a part. One id: its shortest way. More: every step must be a part of the one before. */
  function wayTo(tree, ids) {
    if (!ids.length) return [];
    var node = tree.root, way = [], ok = true;
    if (ids.length === 1) { var t = tree.trail(ids[0]); return t && t.length > 1 ? t.slice(1).map(function (n) { return n.id; }) : null; }
    ids.forEach(function (id) {
      var next = ok && node.children.filter(function (c) { return c.id === id; })[0];
      if (next) { node = next; way.push(id); } else ok = false;
    });
    return ok ? way : null;
  }
  /* '#number/model?s=high&wacc=0.08' -> settings, or null for a link that leads nowhere. */
  function parse(d, hash) {
    var m = /^#number\/([^?]*)(?:\?(.*))?$/.exec(hash || ''), s = start0(), seen = {}, ok = true, knobs = d.knobs.map(function (k) { return k.id; });
    if (!m) return null;
    memo(d);
    var path = m[1].replace(/\/+$/, '').split('/'), changes = {}, tries = {};
    (m[2] ? m[2].split('&') : []).forEach(function (pair) {
      var k = pair.split('=')[0], v = pair.slice(k.length + 1), number;
      if (['s', 'tour', 'ask', 'all', 'story', 'try'].concat(knobs).indexOf(k) === -1) return; /* e.g. added by a mail program */
      if (own(seen, k)) { ok = false; return; }
      try { v = decodeURIComponent(v); } catch (e) { ok = false; return; }
      seen[k] = true;
      number = /^-?\d{1,6}(\.\d{1,8})?$/;
      if (k === 's') { s.s = v; ok = ok && !!by(d.scenarios, v); }
      else if (k === 'tour') { s.tour = true; ok = ok && v === '1'; }
      else if (k === 'ask') { s.ask = v; ok = ok && !!by(d.tools.requests, v); }
      else if (k === 'all') { s.all = true; ok = ok && v === '1'; }
      else if (k === 'story') { s.story = v; ok = ok && !!by(d.match.stories, v); }
      else if (k === 'try') { v = v.split(','); if (v.length !== knobs.length || !v.every(function (x) { return number.test(x); })) ok = false; else knobs.forEach(function (id, i) { tries[id] = Number(v[i]); }); }
      else if (number.test(v)) changes[k] = Number(v); else ok = false;
    });
    if (!ok) return null;
    var asked = E.whatIf(d, s.s, changes);
    s.changes = asked.changes; s.notes = asked.notes;
    s.game = E.whatIf(d, 'base', tries).changes;
    if (path[0] === 'part') {
      s.path = path.length > 1 && path.length < 40 ? wayTo(treeOf(d, s.s), path.slice(1)) : null;
      if (!s.path) return null;
    } else if (VIEW_IDS.indexOf(path[0]) !== -1 && path.length === 1) s.view = path[0];
    else if (path[0] !== '' || path.length > 1) return null;
    return s;
  }
  function hrefOf(d, s) {
    var q = [], p = s.view === 'home' ? '' : s.view, end = s.path[s.path.length - 1];
    if (s.view === 'home' && end) { var short = wayTo(treeOf(d, s.s), [end]); p = 'part/' + (short && short.join() === s.path.join() ? end : s.path.join('/')); }
    if (s.s !== 'base') q.push('s=' + s.s);
    d.knobs.forEach(function (k) { if (own(s.changes, k.id)) q.push(k.id + '=' + tidy(s.changes[k.id])); });
    if (s.view === 'tools' && s.ask !== start0().ask) q.push('ask=' + s.ask);
    if (s.view === 'tools' && s.all && by(d.tools.requests, s.ask).first) q.push('all=1');
    if (s.view === 'review') {
      if (s.story !== start0().story) q.push('story=' + s.story);
      if (Object.keys(s.game).length) q.push('try=' + E.knobsOf(d, 'base').map(function (k) { return tidy(own(s.game, k.id) ? s.game[k.id] : k.saved); }).join(','));
    }
    if (s.tour) q.push('tour=1');
    return '#number/' + p + (q.length ? '?' + q.join('&') : '');
  }
  function but(s, change) { return Object.assign({}, s, change); }
  function go(d, s, view, change) { return hrefOf(d, but(s, Object.assign({ view: view, path: [] }, change))); }
  function part(d, s, id, change) { return hrefOf(d, but(s, Object.assign({ view: 'home', tour: false }, change, { path: wayTo(treeOf(d, change && change.s || s.s), [id]) || [] }))); }
  /* The same place in another scenario, or the nearest place above it that exists there. */
  function inScenario(d, s, id) {
    var p = s.path.slice(), tree = treeOf(d, id);
    while (p.length && !walk(tree, p)) p.pop();
    return but(s, { s: id, path: p, changes: E.whatIf(d, id, s.changes).changes });
  }
  function walk(tree, ids) { var n = tree.root; return ids.every(function (id) { n = n.children.filter(function (c) { return c.id === id; })[0]; return !!n; }) ? n : null; }
  function parent(s) { return but(s, s.view === 'home' ? { path: s.path.slice(0, -1) } : { view: 'home', path: [] }); }

  /* ---- 3. Views -------------------------------------------------------------- */
  function chip(d, tag) { return h('span.fn-tag.is-' + tag, icon(tag), d.tags[tag].label); }
  function filed(src) { return h('span.fn-nowrap', 'Filing number ' + src.accession + '.'); }
  function title(text) { return h('h2', { id: 'fn-title', tabindex: '-1' }, text); }
  function head(eyebrow, text, sub, side) { return h('header.fn-head', h('div', h('p.gx-eyebrow', eyebrow), title(text), sub ? h('p', sub) : null), side || null); }
  function scenarios(d, s) {
    return h('div.fn-scenarios', { role: 'group', 'aria-label': 'Three saved sets of assumptions' }, h('p', { 'aria-hidden': 'true' }, 'Three saved sets of assumptions'), h('div.gx-switch', d.scenarios.map(function (x) {
      return h('a', { href: hrefOf(d, inScenario(d, s, x.id)), 'data-act': 'stay', 'data-key': 's-' + x.id, 'data-say': x.name, 'aria-current': x.id === s.s ? 'true' : null }, h('span', x.name + ' '), h('b', money(saves(d, x.id).perShare)));
    })));
  }
  function name(d, s) { return by(d.scenarios, s.s).name; }
  /* What the visitor changed, with a way back. Nothing when nothing was changed. */
  function changed(d, s) {
    var w = E.run(d, s.s, s.changes);
    if (!w.isWhatIf) return noted(s);
    return h('div.fn-changed', { role: 'group', 'aria-label': 'Your what-if' }, chip(d, 'whatif'), h('p', name(d, s) + ' with ', E.knobsOf(d, s.s).filter(function (k) { return own(s.changes, k.id); }).map(function (k, i) {
      return [i ? ', ' : '', lower(k.label) + ' ', h('b', E.format(s.changes[k.id], k.unit)), k.kind === 'shift' ? '' : ' (saved ' + E.format(k.saved, k.unit) + ')'];
    }), '. The saved ' + money(w.saved.perShare) + ' is not touched.', s.notes.map(function (t) { return ' ' + t; })), h('button.gx-btn', { type: 'button', 'data-act': 'reset', 'data-key': 'reset' }, icon('reset'), 'Reset'));
  }
  /* A link asked for more than a slider allows. */
  function noted(s) { return s.notes.length ? h('p.fn-noted', { role: 'note' }, icon('warn'), h('span', s.notes.join(' '))) : null; }
  function stuck(d, s, w) {
    return h('div.gx-corrected.fn-stuck', icon('warn'), h('div', h('p', h('b', 'No answer. '), w.problem.text), s.view === 'model' ? null : h('p', h('a', { href: go(d, s, 'model') }, 'Change it in the Model'))));
  }

  /* --- Home: the breakdown --- */
  /* What stands before and after each part, in the order of children. */
  var SIGNS = {
    divide: [[''], ['÷']], equity: [[''], ['+'], ['−'], ['−']], sum: [[''], ['+']], times: [[''], ['×']], minus: [[''], ['−']], grow: [[''], ['× (1 +', ')']], line: [['from'], ['to']],
    profit: [[''], ['×'], ['× (1 −', ')']], reinvest: [[''], ['×'], ['÷']], discount: [['1 ÷ (1 +', ')'], ['to the power of']], forever: [[''], ['÷ (', ''], ['−', ')']], average: [['the middle of'], ['and']], same: [['']]
  };
  function tile(d, s, path, node, openId) {
    return h('a.fn-tile.is-' + node.tag + (node.id === openId ? '.is-open' : ''), { href: hrefOf(d, but(s, { path: path.concat(node.id) })), 'data-key': 'part-' + path.length + '-' + node.id, 'aria-current': node.id === openId ? 'step' : null },
      h('span.fn-tile__label', node.label), h('b', amount(node.text)),
      node.savedText ? h('span.fn-tile__was', 'saved: ' + node.savedText) : null,
      node.tag === 'computed' ? null : h('span.fn-tile__tag', chip(d, node.tag)), h('span.fn-tile__go', node.id === openId ? 'Opened' : node.tag === 'computed' ? 'Open' : node.tag === 'filing' || node.tag === 'guidance' ? 'See source' : 'See more'), h('span.fn-tile__mark', icon(node.id === openId ? 'down' : 'next')));
  }
  function parts(d, s, path, node, openId) {
    if (node.id === 'flows-pv') return columns(d, s, treeOf(d, s.s, s.changes).result, { path: path, open: openId });
    var signs = SIGNS[node.op];
    return h('div.fn-parts', { 'data-count': node.children.length }, node.children.map(function (c, i) {
      var g = signs[i] || signs[signs.length - 1];
      return h('div.fn-part', h('span.fn-sign' + (g[0].length > 3 ? '.is-word' : ''), g[0]), tile(d, s, path, c, openId), g[1] ? h('span.fn-sign.is-after', g[1]) : null);
    }));
  }
  /* Ten years: what arrives (pale) and what it is worth today (solid). */
  function columns(d, s, r, o) {
    var most = Math.max.apply(null, r.rows.map(function (x) { return x.fcf; })), step = most > 6000 ? 2000 : most > 2500 ? 1000 : 500, top = Math.ceil(most / step) * step, lines = [];
    for (var v = 0; v <= top; v += step) lines.push(v);
    return h('div.fn-years', h('ul.fn-key', { 'aria-hidden': 'true' }, h('li.is-later', 'Cash in that year'), h('li.is-today', 'Worth today')),
      h('div.fn-cols', h('div.fn-cols__grid', { 'aria-hidden': 'true' }, lines.map(function (v) { return h('span', { style: 'bottom:' + (100 * v / top).toFixed(2) + '%' }, h('small', '$' + commas(v))); })),
        h('div.fn-cols__bars', r.rows.map(function (x) {
          var id = 'pv-' + x.n, href = o && o.path ? hrefOf(d, but(s, { path: o.path.concat(id) })) : part(d, s, id);
          return h('a' + (o && o.open === id ? '.is-open' : ''), { href: href, 'data-key': (o && o.path ? 'part-' + o.path.length + '-' : 'col-') + id, 'aria-current': o && o.open === id ? 'step' : null, 'aria-label': x.year + ': ' + E.format(x.fcf, 'usd_m') + ' in that year, worth ' + E.format(x.pv, 'usd_m') + ' today' },
            h('span.fn-cols__bar', { style: 'height:' + (100 * x.fcf / top).toFixed(2) + '%' }, h('span', { style: 'height:' + (100 * x.pv / x.fcf).toFixed(2) + '%' })), h('small', h('i', String(x.year).slice(0, 2)), String(x.year).slice(2)),
            h('span.fn-tip', h('b', String(x.year)), h('span', 'Cash in that year ', h('b', E.format(x.fcf, 'usd_m'))), h('span', 'Worth today ', h('b', E.format(x.pv, 'usd_m')))));
        }))),
      h('p.gx-fine', 'USD millions. Select a year to open it. The later a dollar arrives, the less that dollar is worth today.'));
  }
  function origin(d, s, node) {
    var src = node.source && d.sources[node.source], was = node.savedTag;
    return h('div.fn-origin', h('p.fn-origin__end', 'The trail ends here'), h('p', chip(d, node.tag), node.plain === d.tags[node.tag].plain ? null : [' ', d.tags[node.tag].plain]),
      was ? h('p', 'Saved: ', h('b', node.savedText), ' ', chip(d, was)) : null,
      src ? h('div.fn-doc', icon(node.source === 'analyst' ? 'judgment' : 'filing'), h('div', h('b', src.title), h('p.gx-fine', src.by + ', ' + longDate(src.date) + (src.accession ? '. ' : '.'), src.accession ? filed(src) : null), src.url ? out(src.url, node.source === 'filing' ? 'Open the filing at sec.gov' : 'Open the document (PDF)') : h('p.gx-fine', 'A saved assumption. There is no public document behind it.'))) : null,
      node.tag === 'filing' ? h('p.gx-fine', 'Checked again on ' + longDate(d.rechecked) + ' against the SEC’s public data for the same filing.') : null,
      node.compare ? h('p', 'For comparison, the filing reports ', h('b', node.compare.text), ' shares. ', chip(d, 'filing')) : null);
  }
  function statusOf(v) { return v.recorded ? 'Status in the saved record: “' + lower(v.status) + '”.' : v.status; }
  var VIEWS = {
    home: function (d, s) {
      var w = E.run(d, s.s, s.changes), top = !s.path.length, side = top && !w.problem ? null : scenarios(d, s), old = money(E.target(d));
      var intro = [h('p.gx-eyebrow', 'Example company: ' + d.subject.name), top || w.problem ? title('Where does this number come from?') : h('h2', 'Where does this number come from?'),
        h('p', 'AI agents wrote this valuation. Their earlier version said ' + old + ', but nobody could check it. This one can be checked. ', h('b', 'Open any part to see what is under it.'))];
      if (w.problem) return { title: 'Breakdown', nodes: [h('header.fn-head', h('div', intro), side), changed(d, s), stuck(d, s, w)] };
      var tree = treeOf(d, s.s, s.changes), nodes = [tree.root], n = tree.root;
      s.path.forEach(function (id) { n = n.children.filter(function (c) { return c.id === id; })[0]; nodes.push(n); });
      return { title: top ? 'Breakdown' : n.label, nodes: [h('header.fn-head' + (top ? '' : '.is-past'), h('div', intro), side), changed(d, s),
        h('ol.fn-trail', nodes.map(function (node, i) {
          var now = i === nodes.length - 1, path = s.path.slice(0, i), open = now ? null : nodes[i + 1].id, sum = [h('span.fn-level__label', node.label), h('b.fn-level__value', amount(node.text))];
          return h('li.fn-level' + (now ? '.is-now' : '') + (i ? '' : '.is-top'), { 'data-key': 'level-' + i + '-' + node.id },
            h('div.fn-level__head', now && i ? h('h2', { id: 'fn-title', tabindex: '-1' }, sum) : now ? h('p.fn-level__sum', sum) : h('a.fn-level__sum', { href: hrefOf(d, but(s, { path: path })), 'data-key': 'up-' + i }, sum),
              now && !i ? scenarios(d, s) : null,
              now ? h('p.fn-level__plain', node.plain) : null,
              node.savedText && node.children.length ? h('p.gx-fine', 'Saved: ' + node.savedText) : null,
              w.isWhatIf && !i ? h('p.gx-fine', h('b', 'Your what-if. '), 'Saved: ' + money(w.saved.perShare)) : null,
              now && i ? h('a.gx-btn', { href: hrefOf(d, parent(s)), 'data-act': 'up', 'data-key': 'up' }, icon('back'), 'One step up') : null,
              now && !i ? h('div.gx-actions', s.tour ? null : h('a.gx-btn.gx-btn--main', { href: hrefOf(d, but(start0(), { tour: true })), 'data-act': 'tour', 'data-key': 'tour' }, icon('play'), 'The one-minute story'), h('a.gx-btn', { href: go(d, s, 'model') }, icon('whatif'), 'Change it')) : null),
            node.children.length ? h('span.fn-equals', { 'aria-hidden': 'true' }, '=') : h('span.fn-equals.is-end', { 'aria-hidden': 'true' }, icon('target')),
            node.children.length ? h('div.fn-level__parts', { role: 'group', 'aria-label': node.label + ', made of' }, parts(d, s, path, node, open), now && i && node.formula ? h('p.fn-formula', chip(d, node.tag === 'computed' ? 'computed' : node.tag), h('span', node.label + ' = ' + node.formula.replace(/ x /g, ' × '))) : null) : origin(d, s, node));
        })), top ? h('ul.fn-legend', { 'aria-label': 'Every part says where it comes from' }, ['filing', 'guidance', 'judgment'].map(function (t) { return h('li', chip(d, t), h('span', d.tags[t].plain)); })) : null] };
    },

    sources: function (d, s) {
      function doc(id) {
        var src = d.sources[id], facts = d.facts.filter(function (f) { return f.source === id; }), tag = id === 'filing' ? 'filing' : 'guidance';
        function row(f) {
          var node = f.used && ['low', 'base', 'high'].filter(function (x) { return treeOf(d, x).nodes[f.id]; }), at = node && (node.indexOf(s.s) !== -1 ? s.s : node[0]);
          return h('tr', h('th', { scope: 'row' }, f.label), h('td', f.used ? h('a', { href: part(d, s, f.id, { s: at, changes: {} }), 'data-key': 'fact-' + f.id, title: 'See where it goes' }, E.format(f.value, f.unit)) : E.format(f.value, f.unit)));
        }
        return h('article.fn-card.fn-paper', h('header', h('span.fn-paper__icon', icon(id === 'filing' ? 'filing' : 'guidance')), h('div', h('h3', src.title), h('p.gx-fine', src.by + '. ' + longDate(src.date) + '. ', src.accession ? filed(src) : null))),
          h('p', chip(d, tag), ' ', d.tags[tag].plain),
          h('table.fn-facts', h('caption.visually-hidden', 'Figures from this document'), h('tbody', h('tr.fn-facts__part', h('th', { scope: 'colgroup', colspan: '2' }, 'Used in the calculation')), facts.filter(function (f) { return f.used; }).map(row),
            h('tr.fn-facts__part', h('th', { scope: 'colgroup', colspan: '2' }, 'Read for context, not an input')), facts.filter(function (f) { return !f.used; }).map(row))),
          h('p', out(src.url, id === 'filing' ? 'Open the filing at sec.gov' : 'Open the release (PDF)')));
      }
      return { title: 'Sources', nodes: [head('Station 1 · Sources', 'Two public documents. Anyone can open them.', 'Every figure below was copied from one of them. Select a linked figure to see where it goes.'),
        h('div.gx-two', doc('filing'), h('div.fn-side', doc('release'), h('div.fn-strip', h('span.fn-strip__icon', icon('yes')), h('div', h('b', 'Checked again on ' + longDate(d.rechecked)), h('p', 'All ' + d.facts.filter(function (f) { return f.source === 'filing'; }).length + ' filing figures were compared with the SEC’s public data for the same filing. They match.')), out(d.sources.secdata.url, 'SEC data (a large file)'))))] };
    },

    tools: function (d, s) {
      var t = d.tools, ask = by(t.requests, s.ask), r = E.simulate(d, ask), all = s.all || !ask.first, rest = t.requests.filter(function (q) { return !q.first; }).length;
      var main = t.list.filter(function (x) { return x.kind !== 'check'; }), small = t.list.filter(function (x) { return x.kind === 'check'; });
      /* The answer stands right under its request; on a wide screen the style sheet puts it beside the list. */
      function answer() {
        return h('div.fn-answer.is-' + (r.accepted ? 'yes' : 'no'), { 'data-key': 'answer-' + s.ask }, h('p.fn-answer__stamp', icon(r.accepted ? 'yes' : 'no'), r.accepted ? 'Accepted' : 'Refused'), h('p.fn-answer__why', r.reason), h('p.gx-fine', 'Simulated request to ', h('code', r.tool)),
          h('ul.fn-rules', r.checks.map(function (c) { return h('li.is-' + (c.ok ? 'yes' : 'no'), icon(c.ok ? 'yes' : 'no'), hid(c.ok ? 'Met: ' : 'Not met: '), c.text); })));
      }
      function card(x) {
        return h('article', h('p.gx-fine', x.group), h('h4', h('code', x.id)), h('p', x.purpose), x.limits.length ? h('ul', x.limits.map(function (l) { return h('li', l); })) : null, x.rules.series ? h('details', h('summary', 'The approved series'), h('p.fn-series', x.rules.series.map(function (q) { return [h('code', q), ' ']; }))) : null, h('p.fn-used', h('b', 'Used here? '), t.used[x.used]));
      }
      return { title: 'Tools', nodes: [head('Station 2 · Tools', 'Tools with limits, not free access', 'AI agents may use these tools to fetch public data, but only inside fixed rules. The record does not say that they fetched the data for this number.'),
        h('ol.fn-map', { 'aria-label': 'How the pieces fit together' }, h('li', icon('sources'), h('h3', 'Public sources'), h('p', 'Company filings at the SEC, and US economic series from the St. Louis Fed (FRED).')),
          h('li.is-main', icon('tools'), h('h3', 'Private workspace'), h('p', t.workspace), h('p.fn-map__rule', icon('lock'), t.rule)), h('li', icon('artifacts'), h('h3', 'Saved files'), h('p', 'One sheet and one note for each version of the valuation.'), h('a', { href: go(d, s, 'artifacts') }, 'See the files'))),
        h('section.fn-sim', { 'aria-labelledby': 'fn-sim' }, h('div.fn-sim__top', h('div', h('h3', { id: 'fn-sim' }, 'Try the rules'), h('p.gx-fine', t.label + ' ' + t.requests_note))),
          h('div.fn-sim__body', h('div.fn-asks', { role: 'group', 'aria-label': 'Requests' }, t.requests.filter(function (q) { return q.first || all; }).map(function (q) {
            return h('div.fn-ask', { 'data-key': 'q-' + q.id, 'data-tour': q === ask ? 'list' : null }, h('a', { href: hrefOf(d, but(s, { ask: q.id, all: all })), 'data-act': 'stay', 'data-key': 'ask-' + q.id, 'aria-current': q.id === s.ask ? 'true' : null }, q.label), q === ask ? answer() : null);
          }), h('div.fn-ask', { 'data-key': 'q-more' }, h('a.is-more', { href: hrefOf(d, but(s, { all: !all, ask: ask.first ? s.ask : start0().ask })), 'data-act': 'stay', 'data-key': 'ask-all' }, all ? 'Show fewer requests' : rest + ' more requests'))))),
        h('section', h('h3', 'What is in the registry'), h('div.fn-tools', main.map(card)),
          h('details.gx-more', { 'data-key': 'small-tools' }, h('summary', 'Health checks: ' + small.length + ' small tools'), h('div.gx-more__body', h('ul.fn-small', small.map(function (x) { return h('li', h('code', x.id), ' ', x.purpose, x.limits.length ? ' ' + x.limits.join('. ') + '.' : null, h('small', 'Used here? ' + t.used[x.used])); })))))] };
    },

    inputs: function (d, s) {
      var count = {}, w = E.run(d, s.s, s.changes);
      d.inputs.forEach(function (i) { count[i.tag] = (count[i.tag] || 0) + 1; });
      return { title: 'Inputs', nodes: [head('Station 3 · Inputs', count.judgment + ' of ' + d.inputs.length + ' inputs are somebody’s judgment', 'That is normal. It is also why every one of them must be saved. Select a value to see where it goes.'),
        h('div.fn-share', { 'aria-hidden': 'true', 'data-tour': '' }, ['filing', 'guidance', 'judgment'].map(function (t) { return h('div.is-' + t, { style: 'flex-grow:' + count[t] }, h('span', d.inputs.filter(function (i) { return i.tag === t; }).map(function () { return h('i', icon(t)); }))); })),
        changed(d, s),
        h('div.fn-inputs', ['filing', 'guidance', 'judgment'].map(function (t) {
          return h('section', { 'data-key': t }, h('header', h('h3', chip(d, t), h('span', count[t] + ' of ' + d.inputs.length)), h('p', d.tags[t].plain)), h('table', h('caption.visually-hidden', d.tags[t].label), h('thead', h('tr', h('th', { scope: 'col' }, 'Input'), d.scenarios.map(function (x) { return h('th', { scope: 'col' }, x.name); }))),
            h('tbody', d.inputs.filter(function (i) { return i.tag === t; }).map(function (i) {
              return h('tr', h('th', { scope: 'row' }, i.label, h('small', i.plain)), d.scenarios.map(function (x) {
                var hot = own(w.changes, i.id) && x.id === s.s;
                return h('td', cell(d, s, i, x), hot ? h('small.fn-yours', 'Your what-if: ' + (i.id === 'growth' ? E.format(s.changes.growth, 'points') : E.format(s.changes[i.id], i.unit))) : null);
              }));
            }))));
        })),
        h('p.gx-fine', 'Money in USD millions, shares in millions.'),
        h('details.gx-more', h('summary', 'Growth for each of the ten years'), h('div.gx-more__body', h('div.table-wrap', h('table.table.fn-table', h('thead', h('tr', h('th', { scope: 'col' }, 'Year'), d.scenarios.map(function (x) { return h('th', { scope: 'col' }, x.name); }))), h('tbody', saves(d, 'base').rows.map(function (r, n) {
          return h('tr', h('th', { scope: 'row' }, String(r.year)), d.scenarios.map(function (x) { return h('td', E.format(x.inputs.growth[n], 'pct')); }));
        }))))))] };
    },

    model: function (d, s) {
      var w = E.run(d, s.s, s.changes), r = w.result || w.saved, bad = !!w.problem;
      return { title: 'Model', nodes: [head('Station 4 · Model', 'Move an assumption. Watch the answer move.', 'The whole calculation runs in your browser. The saved valuation is never overwritten.'),
        scenarios(d, s), noted(s),
        h('div.fn-model', h('div.fn-controls', { 'data-tour': '' }, h('div.fn-live' + (bad ? '.is-bad' : '') + (w.isWhatIf ? '.is-whatif' : ''), h('p', d.disclaimer.result_name), h('b.fn-live__num', bad ? 'No answer' : money(r.perShare)), h('p.fn-live__sub', w.isWhatIf ? [chip(d, 'whatif'), bad ? 'Saved: ' + money(w.saved.perShare) : h('span', 'Saved: ' + money(w.saved.perShare) + ' (' + signed((Math.round(r.perShare * 100) - Math.round(w.saved.perShare * 100)) / 100) + ')')] : h('span', 'The saved ' + name(d, s) + ' result')),
            h('button.gx-btn', { type: 'button', 'data-act': 'reset', 'data-key': 'reset', disabled: !w.isWhatIf }, icon('reset'), 'Reset')),
          h('div.fn-sliders', E.knobsOf(d, s.s).map(function (k) { return slider(d, k, own(s.changes, k.id) ? s.changes[k.id] : k.saved, 'knob'); })), h('p.gx-fine', 'The other inputs stay at the saved ' + name(d, s) + ' values. ', h('a', { href: go(d, s, 'inputs') }, 'See all inputs'))),
          h('div.fn-show', bad ? stuck(d, s, w) : [
            h('section', h('h3', 'Cash in each of the ten years'), h('p.gx-fine', 'Free cash flow: cash left after running the business and paying for growth.'), columns(d, s, r)),
            h('section', h('h3', 'From the business to one share'), bridge(d, s, r)),
            h('section', h('h3', percent(r.terminalShare) + ' of the business value comes after year ten'), h('p.gx-fine', 'Terminal value: all the years after year ten, in one number. Nobody can check those years today.'),
              h('div.fn-split', { 'aria-hidden': 'true' }, h('span', { style: 'width:' + (100 - 100 * r.terminalShare).toFixed(2) + '%' }, h('b', percent(1 - r.terminalShare)), ' ten years'), h('span', { style: 'width:' + (100 * r.terminalShare).toFixed(2) + '%' }, h('b', percent(r.terminalShare)), ' after'))),
            h('details.gx-more', h('summary', 'The same numbers as a table'), h('div.gx-more__body', h('div.table-wrap', h('table.table.fn-table', h('thead', h('tr', ['Year', 'Revenue', 'Free cash flow', 'Worth today'].map(function (t) { return h('th', { scope: 'col' }, t); }))), h('tbody', r.rows.map(function (x) { return h('tr', h('th', { scope: 'row' }, String(x.year)), [x.revenue, x.fcf, x.pv].map(function (v) { return h('td', commas(Math.round(v))); })); }),
              h('tr', h('th', { scope: 'row' }, 'After year ten'), h('td', ''), h('td', commas(Math.round(r.terminal.value))), h('td', commas(Math.round(r.terminal.pv))))))), h('p.gx-fine', 'USD millions.')))]))] };
    },

    review: function (d, s) {
      var m = matches(d), g = E.game(d, 'base', s.game), old = d.versions[0], mid = d.versions[1], now = last(d), goal = money(m.target);
      var a = auditOf(d, old.id), b = auditOf(d, now.id);
      function rows(from, to) {
        return h('tbody', b.checks.slice(from, to).map(function (c, i) { var o = a.checks[from + i]; return h('tr', h('th', { scope: 'row' }, h('details', { 'data-key': 'check-' + c.id }, h('summary', c.label), h('div', h('p', c.plain), h('p', h('b', old.id + ': '), o.detail), h('p', h('b', now.id + ': '), c.detail)))), [o, c].map(function (x) { return h('td', verdict(x.state)); })); }));
      }
      function top(plain) { return h('thead', h('tr', h('th', { scope: 'col' }, 'Check'), [[old, a], [now, b]].map(function (x) { return h('th', { scope: 'col' }, h('span', x[0].id), plain ? null : h('b', x[1].passed + ' of ' + x[1].checks.length)); }))); }
      return { title: 'Review', nodes: [head('Station 5 · Review', 'Hitting the number proves nothing', 'An earlier version said ' + goal + '. Its final values were saved, but its assumptions were not. So could somebody just try inputs until they give ' + goal + '? Yes, far too easily.'),
        h('ol.fn-versions', d.versions.map(function (v) { return h('li' + (v === now ? '.is-now' : ''), h('span', v.short), v.values ? h('b', money(v.values.base)) : null, h('p', v.story), h('small', v.id + '. ', statusOf(v), v.status_plain ? ' ' + v.status_plain : null)); })),
        stories(d, s, m, g),
        h('blockquote.fn-quote', h('p', mid.quotes[1]), h('footer', h('b', 'In plain words: do not pick inputs just to get the old answer.'), ' From the audit, version ' + mid.id + '. WACC is the discount rate. Terminal means after year ten.')),
        h('section', h('h3', 'What makes an answer checkable'), h('p', 'These checks run now, in your browser. A check that needs a missing input cannot run.'),
          h('table.fn-audit', h('caption.visually-hidden', 'Checks on two versions'), top(false), rows(0, 3)),
          h('details.gx-more', { 'data-key': 'more-checks' }, h('summary', 'The other ' + (b.checks.length - 3) + ' checks'), h('table.fn-audit', h('caption.visually-hidden', 'The other checks on two versions'), top(true), rows(3))),
          h('p.fn-quote__small', '“' + mid.quotes[0] + '” ', h('span', 'From the same audit. The old numbers were not shown to be wrong. They could not be reproduced.')))] };
    },

    artifacts: function (d, s) {
      return { title: 'Artifacts', nodes: [head('Station 6 · Artifacts', 'Three versions. Nothing overwritten.', 'Each version is one sheet and one note, saved on ' + longDate(d.versions[0].date) + '. ' + d.authors + ' The files are private, so this page only describes them.'),
        h('ol.fn-files', d.versions.map(function (v, i) {
          return h('li' + (v === last(d) ? '.is-now' : ''), h('article.fn-card', h('header', h('div.fn-files__pair', { 'aria-hidden': 'true' }, icon('inputs'), icon('report')), h('div', h('span', v.id), h('h3', v.name))), h('p.fn-status', icon(['blocked', 'warn', 'yes'][i]), h('span', statusOf(v))), v.status_plain ? h('p.gx-fine', v.status_plain) : null,
            v.values ? h('dl.fn-three', d.scenarios.map(function (x) { return h('div', h('dt', x.name), h('dd', money(v.values[x.id]))); })) : h('p.fn-three.is-none', 'No valuation. This step only checked.'),
            h('h4', 'Holds'), h('ul.fn-has', v.holds.map(function (t) { return h('li', icon('yes'), t); })), h('h4', 'Lacks'), h('ul.fn-has.is-lack', v.lacks.map(function (t) { return h('li', icon('blocked'), t); })),
            v.repair ? h('details', h('summary', 'What the audit asked for'), h('ol', v.repair.map(function (t) { return h('li', t); }))) : null), h('p.fn-files__next', icon('next'), v.next));
        })),
        h('p.fn-changes', h('b', 'From ' + d.versions[0].id + ' to ' + last(d).id + ': '), E.compareVersions(d).map(function (x, i) { return (i ? ', ' : '') + x.name + ' ' + signed(x.change) + ' (' + percent(x.share) + ')'; }), '. The causes are not known. The old inputs are missing, so the change cannot be split.'),
        h('p.gx-note', d.left_out), h('div.gx-actions', h('a.gx-btn', { href: go(d, s, 'review') }, icon('review'), 'See the checks'), h('a.gx-btn', { href: go(d, s, 'report') }, icon('report'), 'See the report'))] };
    },

    report: function (d, s) {
      var w = E.run(d, s.s, s.changes), mine = w.isWhatIf, checks = E.check(d, s.s, s.changes), full = auditOf(d, last(d).id), base = mine ? w : null, shown = d.scenarios;
      function value(x) { return h('a', { href: go(d, s, 'home', { s: x.id, changes: {}, tour: false }), 'data-key': 'r-' + x.id }, money(saves(d, x.id).perShare)); }
      var low = saves(d, 'low').perShare, high = saves(d, 'high').perShare, mid = saves(d, 'base').perShare, from = Math.min(low, base && w.result ? w.result.perShare : low), to = Math.max(high, base && w.result ? w.result.perShare : high);
      function yours(i) { return i.id === 'growth' ? E.format(s.changes.growth, 'points') : E.format(s.changes[i.id], i.unit).replace(' million', ''); }
      function later(x) { return h('a', { href: part(d, s, 'terminal-pv', { s: x.id, changes: {} }), 'data-key': 'later-' + x.id }, percent(saves(d, x.id).terminalShare)); }
      function at(x) { return (100 * (x - from) / (to - from)).toFixed(2) + '%'; }
      return { title: mine ? 'What-if report' : 'Report', nodes: [
        h('div.fn-reportbar', h('p', mine ? [chip(d, 'whatif'), ' This page shows your changes.'] : 'Put together on this page from the saved inputs. Every result and input leads back to its origin.'), h('div.gx-actions', mine ? h('button.gx-btn', { type: 'button', 'data-act': 'reset', 'data-key': 'reset' }, icon('reset'), 'Reset') : null, h('button.gx-btn.gx-btn--main', { type: 'button', 'data-act': 'print', 'data-key': 'print' }, icon('print'), 'Print'))),
        h('article.fn-report' + (mine ? '.is-whatif' : ''),
          h('p.fn-report__warn', h('b', d.disclaimer.short)),
          h('header', h('div', h('p', d.subject.name + ' (' + d.subject.ticker + '), as of ' + longDate(d.subject.as_of)), title(mine ? 'What-if by a visitor, not the saved valuation' : 'Value per share in this model')), h('p.fn-report__version', mine ? 'Not saved' : ['Version ' + last(d).id.slice(1), h('small', statusOf(last(d)) + ' ' + last(d).status_plain)])),
          h('div.fn-report__result',
            mine ? h('p.fn-report__mine', h('b', w.problem ? 'No answer' : h('a', { href: hrefOf(d, but(s, { view: 'home', path: [], tour: false })), 'data-key': 'r-mine' }, money(w.result.perShare))), h('span', w.problem ? w.problem.text : 'Your what-if, from ' + name(d, s) + '. ' + E.knobsOf(d, s.s).filter(function (k) { return own(s.changes, k.id); }).map(function (k) { return k.label + ': ' + E.format(s.changes[k.id], k.unit); }).join('. ') + '.')) : null,
            h('div.fn-range', { 'aria-label': 'Saved results', role: 'group' }, h('div.fn-range__line', { 'aria-hidden': 'true' }, h('i', { style: 'left:' + at(low) + ';right:' + (100 - parseFloat(at(high))).toFixed(2) + '%' }), [low, mid, high].map(function (x) { return h('span', { style: 'left:' + at(x) }); }), mine && w.result ? h('span.is-mine', { style: 'left:' + at(w.result.perShare) }) : null), h('dl', shown.map(function (x) { return h('div.is-' + x.id, { style: x.id === 'base' ? 'left:' + Math.max(38, Math.min(62, parseFloat(at(mid)))) + '%' : null }, h('dt', (mine ? 'Saved ' : '') + x.name), h('dd', value(x))); })))),
          h('div.fn-report__cols', h('section.fn-report__inputs', h('h3', 'Inputs'), h('table', h('thead', h('tr', h('th', { scope: 'col' }, 'Input'), h('th', { scope: 'col' }, 'Where from'), shown.map(function (x) { return h('th', { scope: 'col' }, (mine ? 'Saved ' : '') + x.name); }), mine ? h('th', { scope: 'col' }, 'Your what-if') : null)), h('tbody', d.inputs.map(function (i) {
            var hot = own(w.changes, i.id);
            return h('tr', h('th', { scope: 'row' }, i.label), h('td', chip(d, i.tag)), shown.map(function (x) { return h('td', cell(d, s, i, x)); }), mine ? h('td' + (hot ? '.is-hot' : ''), hot && !w.problem ? h('a', { href: part(d, s, i.id === 'growth' ? 'growth-1' : i.id), 'data-key': 'mine-' + i.id }, yours(i)) : hot ? yours(i) : 'as ' + name(d, s)) : null);
          }))), h('p.gx-fine', 'Money in USD millions, shares in millions. Growth runs from year one to year ten.')),
          h('div', h('section', h('h3', 'Method'), h('p', 'Free cash flow is profit after tax minus the money put back for growth. Each of ten years is marked down by the discount rate. All later years are put into one number, which is marked down in the same way. Then cash is added, and debt and the acquisition reserve are taken off. The rest is divided by the number of shares.'), h('p', mine && w.result ? ['In this what-if, ', h('a', { href: part(d, s, 'terminal-pv'), 'data-key': 'later-mine' }, percent(w.result.terminalShare)), ' of the business value comes after year ten.'] : ['Share of the ' + (mine ? 'saved ' : '') + 'business value that comes after year ten: ', shown.map(function (x, i) { return [i ? ', ' : '', later(x), ' ' + x.name]; }), '.'])),
            h('section', h('h3', 'Checks'), w.problem ? h('p', 'The checks did not run, because there is no answer.') : [h('ul.fn-ticks', (mine ? checks : full.checks).map(function (c) { return h('li.is-' + c.state, icon(c.state === 'pass' ? 'yes' : 'no'), hid(c.state === 'pass' ? 'Passed: ' : 'Not passed: '), c.label); })), h('p.gx-fine', 'Run live when this page was drawn. ', h('a', { href: go(d, s, 'review') }, 'See each check'))]),
            h('section', h('h3', 'Limits'), h('ul', d.limits.map(function (t) { return h('li', t); }))))),
          h('footer', h('section', h('h3', 'Sources'), h('ol', ['filing', 'release', 'secdata'].map(function (k) { var x = d.sources[k]; return h('li', h('a', { href: x.url, rel: 'noopener' }, x.title), '. ' + x.by + ', ' + longDate(x.date) + '. ', x.accession ? filed(x) : null, k === 'secdata' ? 'Used to check the filing figures again.' : null); }))),
            h('p.fn-report__long', h('b', d.disclaimer.short + ' '), d.disclaimer.long)))] };
    }
  };

  /* --- Parts of views --- */
  function cell(d, s, i, x) {
    var v = x.inputs[i.id], to = function (id) { return { href: part(d, s, id, { s: x.id, changes: {} }) }; };
    if (i.id === 'growth') return h('span.fn-fromto', h('a', to('growth-1'), E.format(v[0], 'pct')), ' to ', h('a', to('growth-10'), E.format(v[9], 'pct')));
    return h('a', to(i.id), E.format(v, i.unit).replace(' million', ''));
  }
  function verdict(state) { return h('span.fn-verdict.is-' + state, icon({ pass: 'yes', fail: 'no', blocked: 'blocked' }[state]), h('span', { pass: 'Passed', fail: 'Failed', blocked: 'Cannot run' }[state])); }
  function pos(x, a, b) { return (100 * Math.max(0, Math.min(1, (x - a) / (b - a)))).toFixed(2); }
  function slider(d, k, x, act) {
    var hot = Math.abs(x - k.saved) > 1e-9, id = 'fn-' + act + '-' + k.id;
    return h('div.fn-slider' + (hot ? '.is-hot' : ''), { 'data-key': id }, h('div.fn-slider__top', h('label', { 'for': id }, k.label), h('b', E.format(x, k.unit))),
      h('div.fn-slider__line', { style: '--at:' + pos(x, k.min, k.max) / 100 + ';--was:' + pos(k.saved, k.min, k.max) / 100 }, h('input', { type: 'range', id: id, 'data-act': act, 'data-v': k.id, min: k.min, max: k.max, step: k.step, value: tidy(x), 'aria-valuetext': E.format(x, k.unit), 'aria-describedby': id + '-p' }), h('i', { 'aria-hidden': 'true' })),
      h('p', { id: id + '-p' }, k.plain, hot ? h('span', ' Saved: ' + E.format(k.saved, k.unit) + '.') : null));
  }
  function bridge(d, s, r) {
    var rows = E.bridge(r), run = 0, most = 0;
    rows.forEach(function (x) { if (x.total) { x.a = 0; x.b = run; return; } x.a = Math.min(run, run + x.perShare); run += x.perShare; x.b = x.a + Math.abs(x.perShare); most = Math.max(most, x.b); });
    return h('div.fn-bridge', rows.map(function (x) {
      return h('a' + (x.total ? '.is-total' : x.perShare < 0 ? '.is-minus' : ''), { href: x.total ? go(d, s, 'home') : part(d, s, x.id), 'data-key': 'b-' + x.id }, h('span', x.total ? 'Left for the owners, per share' : x.label), h('span.fn-bridge__line', { 'aria-hidden': 'true' }, h('i', { style: 'left:' + (100 * x.a / most).toFixed(2) + '%;width:' + (100 * (x.b - x.a) / most).toFixed(2) + '%' })), h('b', x.total ? money(x.perShare) : signed(x.perShare)));
    }), h('p.gx-fine', 'US dollars per share. Select a row to open it.'));
  }

  /* "Same answer, different stories": five lines that start apart and end at one number, and the visitor's own line. */
  function track(d, m) { return E.knobsOf(d, 'base').map(function (k) { var a = m.ranges[k.id]; return Object.assign({}, k, { min: a[0], max: a[a.length - 1] }); }); }
  var SPAN = 40; /* the bottom line runs this many dollars to each side of the target */
  function stories(d, s, m, g) {
    var knobs = track(d, m), rows = knobs.length + 1, goal = money(m.target), pick = by(m.stories, s.story);
    function shape(changes, end) {
      var p = knobs.map(function (k) { return Number(pos(own(changes, k.id) ? changes[k.id] : k.saved, k.min, k.max)); }).concat(end);
      return p.map(function (x, i) { var y = i * 10 + 5.5; return i ? 'C' + [p[i - 1], y - 5, x, y - 5, x, y].join(' ') : 'M' + x + ' ' + y; }).join(' ');
    }
    function dots(changes) { return knobs.map(function (k, i) { return 'M' + pos(own(changes, k.id) ? changes[k.id] : k.saved, k.min, k.max) + ' ' + (i * 10 + 5.5) + 'h.01'; }).join(''); }
    var end = g.perShare === null ? 50 : Math.max(0, Math.min(100, 50 + 50 * (g.perShare - m.target) / SPAN)), moved = Object.keys(s.game).length > 0;
    return h('section.fn-stories', { 'aria-labelledby': 'fn-stories' }, h('div.fn-stories__head', h('h3', { id: 'fn-stories' }, 'Same answer, different stories'), h('p', 'Five different futures for the company. Each slider stays between the saved Low and High. For growth, that means the ten-year average. ', h('b', 'All five end at ' + goal + '.')), h('p.fn-illus', icon('warn'), m.label)),
      h('div.fn-stories__body', h('div.fn-picks', { role: 'group', 'aria-label': 'Stories' }, m.stories.map(function (x) {
        var on = x.id === s.story;
        return h('a', { href: hrefOf(d, but(s, { story: x.id })), 'data-act': 'stay', 'data-key': 'story-' + x.id, 'aria-current': on ? 'true' : null }, h('span', h('b', x.name), h('small', x.plain)), h('strong', x.text));
      }), h('p.fn-picks__more', 'Each story also moves the other sliders a little. The lines show all five.'), h('button.gx-btn', { type: 'button', 'data-act': 'copystory', 'data-key': 'copystory' }, 'Copy the selected story to your line'), h('p.fn-picks__more', 'The page tried ', h('b', commas(m.tried)), ' combinations. ', h('b', commas(m.found)), ' of them show ' + goal + ' to the cent.')),
      h('div.fn-try', h('div.fn-game' + (g.hit ? '.is-hit' : ''), h('p', h('b', 'Now you: '), g.hit ? 'you made ' + goal + ' too.' : 'drag the open circles until your dashed line ends at ' + goal + ', give or take ' + Math.round(g.within * 100) + ' cents.'),
        h('p.fn-game__now', h('b', g.problem ? 'No answer' : money(g.perShare)), h('span', g.problem ? g.problem.text : g.hit ? 'Did you find the lost assumptions? Nobody can tell. That is the problem.' : money(Math.abs(g.off)) + (g.off < 0 ? ' too low' : ' too high'))),
        h('div.gx-actions', h('button.gx-btn', { type: 'button', 'data-act': 'solve', 'data-key': 'solve', disabled: g.hit || !!g.problem }, icon('target'), 'Finish it for me'), h('button.gx-btn', { type: 'button', 'data-act': 'regame', 'data-key': 'regame', disabled: !moved }, icon('reset'), 'Reset'))),
      h('div.fn-weave', { 'data-tour': '' }, h('ul.fn-lines', h('li.is-pick', pick.name), h('li.is-you', 'You: ' + (g.problem ? 'no answer' : money(g.perShare))), h('li.is-other', 'The other four')), h('div.fn-weave__plot', h('svg', { viewBox: '0 0 100 ' + rows * 10, preserveAspectRatio: 'none', 'aria-hidden': 'true', focusable: 'false' }, m.stories.filter(function (x) { return x !== pick; }).map(function (x) { return h('path.is-other', { d: shape(x.changes, 50) }); }),
          h('path.is-you', { d: shape(s.game, end) }), h('path.is-pick', { d: shape(pick.changes, 50) }), h('path.is-dot', { d: dots(pick.changes) })),
        knobs.map(function (k) {
          var x = own(s.game, k.id) ? s.game[k.id] : k.saved, id = 'fn-try-' + k.id, avg = E.inputsOf(d, 'base').growth.reduce(function (a, b) { return a + b; }, 0) / 10, show = function (v) { return k.kind === 'shift' ? E.format(avg + v, 'pct') : E.format(v, k.unit); }, label = k.kind === 'shift' ? 'Growth, ten-year average' : k.label;
          return h('div.fn-weave__row', { 'data-key': id }, h('div', h('label', { 'for': id }, label), h('span', h('em', show(pick.changes[k.id])), h('b', hid('You: '), show(x)))),
            h('input', { type: 'range', id: id, 'data-act': 'try', 'data-v': k.id, min: k.min, max: k.max, step: k.step, value: tidy(x), 'aria-valuetext': show(x) }), h('p', { 'aria-hidden': 'true' }, h('small', show(k.min)), h('small', show(k.max))));
        }),
        h('div.fn-weave__row.fn-weave__end' + (g.hit ? '.is-hit' : ''), h('div', h('span', d.disclaimer.result_name)), h('div.fn-weave__line', { 'aria-hidden': 'true' }, h('i.is-goal', { style: 'left:50%' }), h('i.is-you', { style: 'left:' + end.toFixed(2) + '%' }), h('strong', goal))))),
      h('p.gx-fine', chip(d, 'whatif'), ' Your line starts at the saved Base inputs, which give ' + money(saves(d, 'base').perShare) + '. The other inputs stay at Base. This game changes nothing else on the site.'))));
  }

  /* The story in about a minute. */
  function tale(d, s) {
    var c = d.inputs.reduce(function (o, i) { o[i.tag] = (o[i.tag] || 0) + 1; return o; }, {}), old = money(E.target(d)), w = E.run(d, s.s, s.changes);
    return {
      home: (w.problem ? 'The saved number is ' + money(w.saved.perShare) : 'This is ' + money(w.result.perShare)) + '. ' + d.disclaimer.meaning + ' Where did it come from?',
      sources: 'It starts with two public documents: a quarterly report and an earnings release. Anyone can open them.',
      tools: 'The tools sit in a private workspace. AI agents may use them only within limits. Ask for too much, and a rule says no.',
      inputs: d.inputs.length + ' kinds of input go in: ' + c.filing + ' from the filing, ' + c.guidance + ' from a company forecast and ' + c.judgment + ' from judgment. Somebody has to choose, and write the choice down.',
      model: w.result && w.isWhatIf ? 'The answer moved from ' + money(w.saved.perShare) + ' to ' + money(w.result.perShare) + '. The result is only as good as its assumptions.' : 'Move one slider and the answer moves. The result is only as good as its assumptions.',
      review: 'An earlier version said ' + old + '. Its assumptions were not saved, so nobody could check it. Guessing them proves nothing: many different stories give ' + old + '.',
      artifacts: 'So the work was built again, with every assumption saved. The old version stays as history.',
      report: 'The result is one page. Every result and input on it leads back to its origin. An answer whose assumptions were not saved cannot be checked.'
    }[s.view];
  }
  function step(d, s) {
    var order = ['home'].concat(VIEW_IDS), i = order.indexOf(s.view), names = ['Home'].concat(STATIONS.map(function (x) { return x[1]; })), next = order[i + 1];
    if (!s.tour) return next ? h('div.fn-next', h('a', { href: go(d, s, next), 'data-key': 'next' }, h('span', h('small', 'Next station'), h('b', names[i + 1])), icon('next'))) : h('div.fn-next', h('a', { href: go(d, s, 'home'), 'data-key': 'next' }, h('span', h('small', 'Back to the start'), h('b', 'The breakdown')), icon('home')));
    /* In the story, the Model step has one change ready to try. The next step goes on with the saved result. */
    var up = tidy(E.inputsOf(d, s.s).wacc + 0.01), tried = own(s.changes, 'wacc') && Math.abs(s.changes.wacc - up) < 1e-9, on = s.view === 'model' ? { changes: {} } : {};
    var attempt = s.view !== 'model' ? null : h('a.gx-btn', { href: hrefOf(d, but(s, { changes: tried ? {} : { wacc: up } })), 'data-act': 'stay', 'data-key': 'tour-try' }, icon(tried ? 'reset' : 'whatif'), tried ? 'Put it back' : 'Try a ' + E.format(up, 'pct') + ' discount rate');
    return h('div.gx-tour.fn-tour', { role: 'group', 'aria-label': 'The one-minute story' }, h('p.gx-tour__text', { tabindex: '-1' }, h('small', (i + 1) + ' of ' + order.length + ' · ' + names[i]), tale(d, s)), h('div.gx-tour__ctl', attempt, h('a.gx-btn', { href: hrefOf(d, but(s, { tour: false })), 'data-act': 'stay', 'data-key': 'tour-end' }, next ? 'End' : 'Close'),
      next ? h('a.gx-btn.gx-btn--main', { href: go(d, s, next, on), 'data-key': 'tour-next' }, h('span', h('span.fn-wide', 'Next station: '), names[i + 1]), icon('next')) : h('a.gx-btn.gx-btn--main', { href: hrefOf(d, but(start0(), {})), 'data-key': 'tour-next' }, icon('home'), 'Home')));
  }
  function line(d, s) {
    return h('ul', STATIONS.map(function (x) { return h('li', h('a', { href: go(d, s, x[0]), 'aria-current': s.view === x[0] ? 'page' : null, 'data-key': 'nav-' + x[0] }, h('i', icon(x[0])), h('span', x[1]))); }));
  }
  function render(d, s) { memo(d); var v = VIEWS[s.view](d, s); return { title: v.title, nodes: v.nodes.concat(step(d, s)) }; }

  /* The saved summary for readers without scripts and for search engines. */
  function staticHome(d) {
    memo(d);
    var v = last(d), old = d.versions[0];
    return [h('p.gx-note', h('b', d.disclaimer.short + ' '), d.disclaimer.long), h('h2', 'Follow one number from public filings to a checked report'),
      h('p', 'The number is ' + money(saves(d, 'base').perShare) + ': the value per share of ' + d.subject.name + ' in one small model, as of ' + longDate(d.subject.as_of) + '. An answer whose assumptions were not saved cannot be checked. Here every assumption is saved.'),
      h('h3', 'Results and inputs'), h('div.table-wrap', h('table.table', h('thead', h('tr', ['', 'Where from'].concat(d.scenarios.map(function (x) { return x.name; })).map(function (t) { return h('th', { scope: 'col' }, t || 'Item'); }))), h('tbody', h('tr', h('th', { scope: 'row' }, d.disclaimer.result_name), h('td', d.tags.computed.label), d.scenarios.map(function (x) { return h('td', money(saves(d, x.id).perShare)); })),
        d.inputs.map(function (i) { return h('tr', h('th', { scope: 'row' }, i.label), h('td', d.tags[i.tag].label), d.scenarios.map(function (x) { var y = x.inputs[i.id]; return h('td', i.id === 'growth' ? E.format(y[0], 'pct') + ' to ' + E.format(y[9], 'pct') : E.format(y, i.unit)); })); })))),
      h('h3', 'How the ' + d.scenarios[1].name + ' number is built, per share'), h('ul.gx-list', E.bridge(saves(d, 'base')).map(function (x) { return h('li', x.label + ': ' + money(x.perShare)); })),
      h('h3', 'Why the assumptions matter'), h('p', 'An earlier version said ' + money(old.values.base) + '. Its assumptions were not saved, so it could not be reproduced. Many different sets of assumptions give the same number, so matching it would prove nothing. Version ' + v.id.slice(1) + ' was built again with every assumption saved. The old version is kept as history.'),
      h('h3', 'Limits'), h('ul.gx-list', d.limits.map(function (t) { return h('li', t); })),
      h('h3', 'Sources'), h('ul.gx-list', ['filing', 'release', 'secdata'].map(function (k) { return h('li', h('a', { href: d.sources[k].url, rel: 'noopener' }, d.sources[k].title), ', ' + longDate(d.sources[k].date)); }))];
  }

  /* ---- 4. Browser shell --------------------------------------------------------- */
  function start() { if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot(); }
  function boot() {
    var app = document.getElementById('follow-number');
    if (!app) return;
    var panel = app.closest('.demo-panel');
    if (panel && !panel.classList.contains('is-open')) { panel.addEventListener('demo-open', boot, { once: true }); return; } /* assets/js/demos.js */
    var fallback = document.getElementById('fn-static'), data = null, failure = null, now = null, $ = {};
    var idx = 0, scrolls = {}, closed = false, came = null, copyTimer, saveTimer;
    function piece(name, node) { $[name] = toDom(node); return $[name]; }
    function tool(act, name, text, more) { return piece(act, h('button.gx-tool' + (more || ''), { type: 'button', 'data-act': act }, icon(name), h('span', text))); }

    var bar = toDom(h('div.gx-bar', h('span.gx-bar__logo', icon('number')), h('span.gx-bar__name', 'Follow the Number'), h('span.gx-bar__badge', 'As of September 27, 2026')));
    var tools = toDom(h('div.gx-tools.fn-toolbar'));
    tools.appendChild(tool('back', 'back', 'Back'));
    tools.appendChild(piece('home', h('a.gx-tool', { href: '#number/' }, icon('home'), h('span', 'Home'))));
    tools.appendChild(piece('why', h('button.fn-warn', { type: 'button', 'data-act': 'why', 'aria-expanded': 'false', 'aria-controls': 'fn-why' }, icon('warn'), h('span', h('b', 'Demo only. Not financial advice.'), h('span', 'More')))));
    tools.appendChild(tool('copy', 'link', 'Copy link', '.gx-tool--copy'));
    var why = piece('long', h('p.fn-why', { id: 'fn-why', hidden: true }, 'The number is not the stock price, and not a prediction. It is what one share works out to if this model’s assumptions hold. This is a research demonstration, as of September 27, 2026, and it is not updated. It is not a recommendation to buy, sell or hold anything. No relation to Cognizant is implied. It is not a statement by New Mexico State University, and no endorsement by the university, the SEC, the Federal Reserve Bank of St. Louis or Amazon is implied.'));
    tools.appendChild(why);
    function closeWhy() { why.hidden = true; $.why.setAttribute('aria-expanded', 'false'); }
    function outside(ev) { if (!why.hidden && !why.contains(ev.target) && !$.why.contains(ev.target)) closeWhy(); }
    document.addEventListener('click', outside);
    document.addEventListener('focusin', outside);
    document.addEventListener('keydown', function (ev) { if (ev.key === 'Escape' && !why.hidden) { closeWhy(); $.why.focus(); } });
    /* on paper this line heads every page of every view but the report, which has its own */
    var printed = toDom(h('p.fn-printed', { 'aria-hidden': 'true' }, 'Demo only. Not financial advice.'));
    [printed, bar, tools, piece('nav', h('nav.fn-line', { 'aria-label': 'Stations' })), piece('view', h('div.gx-view.fn-view', { role: 'region', 'aria-labelledby': 'fn-title' })), piece('live', h('p.visually-hidden', { 'aria-live': 'polite' }))].forEach(function (n) { app.insertBefore(n, fallback); });
    app.classList.add('is-ready');

    function isOpen() { return !panel || panel.classList.contains('is-open'); }
    function announce(t) { $.live.textContent = ''; setTimeout(function () { $.live.textContent = t; }, 60); }
    /* what a printout holds, see the css */
    function paper(on) { var c = document.documentElement.classList; c.toggle('fn-paper-on', !!on); c.toggle('fn-pages-on', !on && isOpen()); }
    function drawNav() {
      patch($.nav, data ? line(data, now || start0()) : []);
      $.home.setAttribute('href', now ? hrefOf(data, but(now, { view: 'home', path: [], tour: false })) : '#number/');
      if (idx > 0 || (now && (now.view !== 'home' || now.path.length))) $.back.removeAttribute('aria-disabled'); else $.back.setAttribute('aria-disabled', 'true');
    }
    function draw() {
      var v = render(data, now);
      patch($.view, h('div', { 'data-key': now.view }, v.nodes));
      drawNav(); paper(now.view === 'report');
      app.classList.toggle('is-tour', now.tour);
      document.title = (now.view === 'home' && !now.path.length ? '' : v.title + ' — ') + 'Follow the Number — AI Demo — Seyedhamidreza Alaie';
    }

    var ERR = {
      load: ['The numbers could not be loaded', 'The connection may have dropped. Try again. The summary saved with this page is below.'],
      data: ['The numbers could not be read', 'The file arrived, but it is not in the form this page expects. The summary saved with this page is below.'],
      missing: ['This link does not lead anywhere', 'It may belong to an earlier version of this page. Everything can be reached from Home.'],
      view: ['This view could not be shown', 'Something in it did not work. The other views are still available.']
    };
    function showError(kind) {
      var e = ERR[kind];
      now = null; drawNav(); paper(false); app.classList.remove('is-tour');
      patch($.view, h('div.gx-error', { role: 'alert', 'data-key': 'error' }, h('span.gx-error__icon', icon('warn')), h('h2', { id: 'fn-title', tabindex: '-1' }, e[0]), h('p', e[1]),
        h('div.gx-actions', h('a.gx-btn.gx-btn--main', { href: '#number/' }, icon('home'), 'Home'), h('button.gx-btn', { type: 'button', 'data-act': 'retry' }, 'Try again'))));
      app.classList.toggle('is-fallback', kind === 'load' || kind === 'data');
      document.title = e[0] + ' — Follow the Number';
    }

    function readScroll() { return window.pageYOffset; }
    function above() { return document.querySelector('.site-header').offsetHeight + (getComputedStyle(tools).position === 'sticky' ? tools.offsetHeight : 0); }
    function calm() { return window.matchMedia('(prefers-reduced-motion: reduce)').matches; }
    function toPane() { window.scrollTo({ top: app.getBoundingClientRect().top + readScroll() - document.querySelector('.site-header').offsetHeight - 8, behavior: 'auto' }); }
    function toTop() { if (app.getBoundingClientRect().top < document.querySelector('.site-header').offsetHeight + 8) toPane(); }
    /* In the breakdown the page stays where it is, unless the opened level is out of sight. */
    function toLevel() {
      var el = app.querySelector('.fn-level.is-now'), r = el && el.getBoundingClientRect(), tour = app.querySelector('.fn-tour'), top = above(), end = window.innerHeight - (tour ? tour.offsetHeight : 0) - 16, by = 0;
      if (!r) return;
      by = r.bottom - end;
      /* as much of the way down as fits, and never a row cut in half */
      var tops = Array.prototype.map.call(app.querySelectorAll('.fn-level'), function (x) { return x.getBoundingClientRect().top - top; });
      if (tops[0] < -1 || by > 1) by = tops.filter(function (y) { return y >= r.bottom - end - 1; })[0]; else by = 0;
      if (by === undefined) by = r.top - top;
      if (Math.abs(by) > 1) window.scrollTo({ top: readScroll() + by, behavior: calm() ? 'auto' : 'smooth' });
    }
    /* A step of the story brings into view what it talks about. */
    function toStep() {
      var el = app.querySelector('[data-tour]');
      if (!el) { toTop(); return; }
      if (!el.getClientRects().length) el = el.getAttribute('data-tour') === 'list' ? el.parentNode : el.firstElementChild; /* some have no box of their own at this width */
      window.scrollTo({ top: readScroll() + el.getBoundingClientRect().top - above() - 12, behavior: 'auto' });
    }
    function focusTitle() { var t = (now && now.tour && app.querySelector('.fn-tour .gx-tour__text')) || document.getElementById('fn-title'); if (t) t.focus({ preventScroll: true }); }

    /* how: first, new (a link), back (history), same (a setting on the page) */
    function show(how) {
      if (!data) { if (failure) { showError(failure); if (how !== 'first') focusTitle(); } return; }
      app.classList.remove('is-fallback');
      var old = now;
      try {
        var s = parse(data, location.hash === '#main' ? '#number/' : location.hash);
        if (!s) { showError('missing'); if (how !== 'first') focusTitle(); return; }
        now = s;
        draw();
        if (now.notes.length) stamp(idx, hrefOf(data, now)); /* the address says what the page shows */
      } catch (err) { if (window.console) console.error(err); showError('view'); }
      if (how === 'same') return;
      closeWhy(); $.live.textContent = '';
      var inside = now && now.view === 'home' && now.path.length;
      if (how === 'first') { if (inside) toLevel(); else if (now && now.tour) toStep(); return; }
      if (how === 'back' && scrolls[idx] !== undefined) window.scrollTo(0, scrolls[idx]); else if (now && now.tour) toStep(); else if (inside || (old && now && old.view === 'home' && now.view === 'home' && old.path.length)) toLevel(); else toTop();
      var from = came && how === 'back' ? app.querySelector('[data-key="' + came + '"]') : null;
      if (from && from.getClientRects().length) from.focus({ preventScroll: true }); else focusTitle();
      if (how === 'back') came = null;
    }

    /* history: every entry carries its place in the row */
    function stamp(n, url) { try { history.replaceState({ fn: n }, '', url || location.href); } catch (e) { /* too many changes, or sandboxed */ } idx = n; }
    window.addEventListener('hashchange', function () {
      flush();
      if (now && isOpen() && !closed) keepScroll();
      if (!isOpen()) { closed = true; paper(false); return; }
      var st = history.state, how = 'new';
      if (location.hash === '#main') { if (!st) stamp(idx + 1); return; }
      if (st && typeof st.fn === 'number') { how = 'back'; idx = st.fn; } else stamp(closed ? 0 : idx + 1);
      var opened = closed && how === 'new';
      closed = false;
      show(how);
      if (opened && now && !now.path.length) toPane();
    });
    function goBack() {
      if ($.back.getAttribute('aria-disabled') === 'true') return;
      if (idx > 0) history.back(); else if (now) { stamp(0, hrefOf(data, parent(now))); show('new'); }
    }
    function keepScroll() { scrolls[idx] = readScroll(); }
    /* A setting changes the address of the view, without a new history entry. A slider writes it once it rests. */
    function flush() { if (saveTimer) { clearTimeout(saveTimer); saveTimer = null; if (now && isOpen() && /^#number\//.test(location.hash) && history.state && history.state.fn === idx) stamp(idx, hrefOf(data, now)); } }
    function set(change, later) {
      now = but(but(now, { notes: [] }), change);
      draw();
      clearTimeout(saveTimer); saveTimer = setTimeout(flush, later ? 250 : 0);
    }
    window.addEventListener('scroll', function () { if (now && isOpen()) scrolls[idx] = readScroll(); }, { passive: true });
    window.addEventListener('pagehide', function () { flush(); if (now && isOpen()) keepScroll(); try { sessionStorage.setItem('follow-number-scroll', JSON.stringify(scrolls)); } catch (e) { /* storage off */ } });
    try { if (history.state) scrolls = JSON.parse(sessionStorage.getItem('follow-number-scroll')) || {}; } catch (e) { scrolls = {}; }

    function copy() {
      flush();
      var label = $.copy.lastChild, done = function (ok) { label.textContent = ok ? 'Copied' : 'Copy failed'; announce(ok ? 'Link copied' : 'The link could not be copied. It is in the address bar.'); clearTimeout(copyTimer); copyTimer = setTimeout(function () { label.textContent = 'Copy link'; }, 2000); };
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(location.href).then(function () { done(true); }, function () { done(false); }); else done(false);
    }
    function said() { var w = E.run(data, now.s, now.changes); return w.problem ? 'No answer. ' + w.problem.text : (w.isWhatIf ? 'Your what-if: ' : 'Saved ' + name(data, now) + ': ') + money(w.result.perShare) + '.'; }
    function played() { var g = E.game(data, 'base', now.game); return g.problem ? 'No answer. ' + g.problem.text : 'Your line ends at ' + money(g.perShare) + (g.hit ? '. You reached the target.' : ', ' + money(Math.abs(g.off)) + (g.off < 0 ? ' too low.' : ' too high.')); }
    /* A button that switches itself off must not take the focus with it. */
    function keepFocus(near) { if (document.activeElement && document.activeElement !== document.body && !document.activeElement.disabled) return; var t = near && app.querySelector(near); if (t) t.focus({ preventScroll: true }); else focusTitle(); }

    /* On a phone the answer opens under the request: keep the request in place and show the answer. */
    function settle(t, at) {
      var a = now && now.view === 'tools' && document.contains(t) && app.querySelector('.fn-answer'), low, r;
      if (!a) return;
      window.scrollBy({ top: t.getBoundingClientRect().top - at, behavior: 'auto' });
      r = a.getBoundingClientRect(); low = window.innerHeight - (app.querySelector('.fn-tour') ? app.querySelector('.fn-tour').offsetHeight : 0) - 12;
      if (a.parentNode.contains(t) && r.bottom > low) window.scrollBy({ top: Math.min(r.bottom - low, Math.min(r.top, t.getBoundingClientRect().top) - above() - 12), behavior: calm() ? 'auto' : 'smooth' });
    }
    app.addEventListener('click', function (ev) {
      var t = ev.target.closest('a, button');
      if (!t || !app.contains(t)) return;
      var plain = !ev.ctrlKey && !ev.metaKey && !ev.shiftKey && !ev.altKey;
      switch (t.getAttribute('data-act')) {
        case 'back': goBack(); return;
        case 'copy': copy(); return;
        case 'why': if (why.hidden) { why.hidden = false; t.setAttribute('aria-expanded', 'true'); } else closeWhy(); return;
        case 'retry': if (data) show('new'); else load(true); return;
        case 'print': flush(); window.print(); return;
        case 'reset': set({ changes: {} }); announce('Reset. ' + said()); keepFocus(now.view === 'model' ? '.fn-sliders input' : null); return;
        case 'regame': set({ game: {} }); announce('Reset. ' + played()); keepFocus('.fn-weave input'); return;
        case 'copystory': set({ game: by(matches(data).stories, now.story).changes }); announce(played()); return;
        case 'solve':
          var found = track(data, matches(data)).map(function (k) { return { id: k.id, k: k, x: E.solve(data, 'base', now.game, k.id) }; }).filter(function (o) { return o.x !== null && o.x >= o.k.min && o.x <= o.k.max; })[0];
          if (found) { var g = Object.assign({}, now.game); g[found.id] = tidy(found.x); set({ game: E.whatIf(data, 'base', g).changes }); announce(found.k.label + ' moved. ' + played()); }
          else { set({ game: matches(data).stories[0].changes }); announce('One slider was not enough, so several were moved. ' + played()); }
          keepFocus('[data-act="regame"]'); return;
        case 'stay': if (plain) { ev.preventDefault(); clearTimeout(saveTimer); saveTimer = null; var say = t.getAttribute('data-say') || t.textContent, at = t.getBoundingClientRect().top; stamp(idx, t.getAttribute('href')); show('same'); settle(t, at); announce(say + (now && (now.view === 'model' || now.view === 'home') ? '. ' + said() : now && now.view === 'tools' && /^ask-(?!all)/.test(t.getAttribute('data-key')) ? ': ' + app.querySelector('.fn-answer__stamp').textContent + '. ' + app.querySelector('.fn-answer__why').textContent : '')); if (!document.contains(t)) focusTitle(); } return;
      }
      if (t.tagName !== 'A' || !plain) return;
      flush();
      came = t.getAttribute('data-key');
      /* a link to the view already shown fires no event */
      if (t.getAttribute('href') === location.hash) { ev.preventDefault(); if (data) show('new'); else load(true); }
    });
    app.addEventListener('input', function (ev) {
      var act = ev.target.getAttribute('data-act'), id = ev.target.getAttribute('data-v'), c;
      if (!now || (act !== 'knob' && act !== 'try')) return;
      c = Object.assign({}, act === 'knob' ? now.changes : now.game);
      c[id] = Number(ev.target.value);
      set(act === 'knob' ? { changes: E.whatIf(data, now.s, c).changes } : { game: E.whatIf(data, 'base', c).changes }, true);
    });
    app.addEventListener('change', function (ev) { var act = ev.target.getAttribute('data-act'); if (now && act === 'knob') announce(said()); if (now && act === 'try') announce(played()); });

    function load(again) {
      failure = null;
      patch($.view, h('div.gx-loading', { role: 'status', 'data-key': 'load' }, h('span', { 'aria-hidden': 'true' }), h('p', { id: 'fn-title' }, 'Loading the numbers')));
      app.classList.remove('is-fallback'); drawNav();
      var ctl = window.AbortController ? new AbortController() : null, wait = setTimeout(function () { if (ctl) ctl.abort(); }, 15000);
      fetch(app.getAttribute('data-src'), { signal: ctl ? ctl.signal : undefined, cache: again ? 'reload' : 'default' }).then(function (res) {
        if (!res.ok) throw new Error('HTTP ' + res.status);
        return res.text();
      }).then(function (text) {
        clearTimeout(wait);
        try { var d = JSON.parse(text), bad = problems(d); if (bad.length) throw new Error('Unexpected data: ' + bad.join(', ')); data = d; }
        catch (e) { failure = 'data'; if (window.console) console.error(e); }
      }, function () { clearTimeout(wait); failure = 'load'; }).then(function () {
        if (!isOpen()) return;
        var y = scrolls[idx];
        if (!again && !known && data) toPane();
        show(again ? 'new' : 'first');
        if (!again && known && y) window.scrollTo(0, y);
      });
    }
    if ('scrollRestoration' in history) history.scrollRestoration = 'manual';
    var known = !!history.state && typeof history.state.fn === 'number';
    stamp(known ? history.state.fn : 0);
    load(false);
  }

  return { start: start, problems: problems, parse: parse, hrefOf: hrefOf, render: render, staticHome: staticHome, toHtml: toHtml, stations: VIEW_IDS };
}));
