/* ==========================================================================
   Agent Race (ai-demo.html): three ways of working on one question.
   No AI runs here. assets/js/agent-race-engine.js makes the steps; this file
   shows them.

   1. Node builder: h() makes plain objects; patch() brings the page in line
      with them, so buttons keep their focus while a race runs. Text is always
      set as text. toHtml() serves tools/prerender.js.
   2. Addresses: #race/, #race/break, #race/scores, #race/step/<mode>/<n>,
      each with its settings after "?".
   3. Views: plain functions of the data and the address.
   4. Browser shell: tabs, Back and Home, player, error states.
   ========================================================================== */
(function (root, factory) {
  'use strict';
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./agent-race-engine.js'));
  else if (root.AgentRaceEngine) { root.AgentRace = factory(root.AgentRaceEngine); root.AgentRace.start(); }
}(typeof self !== 'undefined' ? self : this, function (engine) {
  'use strict';
  var MODES = Object.keys(engine.MODES), RUNS = [1, 2, 3, 4, 5];
  var REPO = 'https://github.com/seyeala/Registered_OS_NVDA_Tools';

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
    if (node.props.href !== undefined && !/^(#race\/|https:\/\/)/.test(node.props.href)) throw new Error('Link not allowed');
    return node;
  }
  function empty(v) { return v === false || v === null || v === undefined; }
  function esc(s) { return String(s).replace(/[&<>"']/g, function (c) { return '&#' + c.charCodeAt(0) + ';'; }); }
  function toHtml(n) {
    if (typeof n === 'string') return esc(n);
    return '<' + n.tag + Object.keys(n.props).map(function (k) { var v = n.props[k]; return empty(v) ? '' : ' ' + k + (v === true ? '' : '="' + esc(v) + '"'); }).join('') + '>' + n.kids.map(toHtml).join('') + '</' + n.tag + '>';
  }
  function setProps(el, props) {
    Array.prototype.slice.call(el.attributes).forEach(function (a) { if (empty(props[a.name])) el.removeAttribute(a.name); });
    Object.keys(props).forEach(function (k) {
      if (empty(props[k])) return;
      var v = props[k] === true ? '' : String(props[k]);
      if (el.getAttribute(k) !== v) el.setAttribute(k, v);
    });
    if (el.type === 'checkbox') el.checked = !empty(props.checked);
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
    home: 'M3 11 12 4l9 7M5 10v10h5v-6h4v6h5V10', back: 'M15 5l-7 7 7 7', next: 'M9 5l7 7-7 7', flag: 'M5 21V4M5 4h13l-3 4.500 3 4.500H5',
    link: 'M10 14a4 4 0 0 0 6 .4l3-3a4 4 0 0 0-5.700-5.700l-1.500 1.500M14 10a4 4 0 0 0-6-.4l-3 3a4 4 0 0 0 5.700 5.700l1.500-1.500',
    play: 'M8 5v14l11-7z', pause: 'M8 5v14M16 5v14', step: 'M5 5v14l9-7zM18 5v14', restart: 'M5 5v5h5M5.500 10a7.500 7.500 0 1 1-.8 5', external: 'M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5',
    planner: 'M4 6h2M4 12h2M4 18h2M10 6h10M10 12h10M10 18h6', agent: 'M6 9h12v10H6zM12 9V5M12 5v-.1M9.500 13v1.500M14.500 13v1.500M3 13v3M21 13v3',
    check: 'M12 3l8 3v6c0 5-3.500 8-8 9-4.500-1-8-4-8-9V6zM8.500 12l2.500 2.500 4.500-5', reviewer: 'M2.500 12S6 5.500 12 5.500 21.500 12 21.500 12 18 18.500 12 18.500 2.500 12 2.500 12zM12 9.500a2.500 2.500 0 1 1 0 5 2.500 2.500 0 0 1 0-5',
    vote: 'M5 13h14v7H5zM8 13V4h8v9M10 8.500l1.500 1.500 2.500-3', right: 'M5 12.500l4.500 4.500L19 7', wrong: 'M6 6l12 12M18 6 6 18', scores: 'M4 20h16M7 16V9M12 16V4M17 16v-4',
    slip: 'M12 4 2.500 20h19zM12 10v4M12 17v.1', unknown: 'M9 9a3 3 0 1 1 4.500 2.600c-1 .6-1.500 1.200-1.500 2.400M12 17.500v.1'
  };
  function icon(name) { return h('svg.gx-i' + (name === 'play' ? '.is-solid' : ''), { viewBox: '0 0 24 24', width: '20', height: '20', 'aria-hidden': 'true', focusable: 'false' }, h('path', { d: ICON[name] })); }
  function hid(t) { return h('span.visually-hidden', t); }
  function num(n) { return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ','); }
  function out(url, text) { return h('a', { href: url, rel: 'noopener' }, text); }
  function outcome(right) { return right ? 'right' : 'wrong'; }

  /* ---- 2. Data and addresses -------------------------------------------------- */
  function problems(d) {
    if (!d || d.schema !== 'agent-race/1') return ['unknown format'];
    return ['source', 'settings', 'tools', 'sites', 'parts', 'questions', 'scores'].filter(function (k) { return !d[k] || (Array.isArray(d[k]) && !d[k].length); })
      .concat((d.questions || []).some(function (q) { return !q.runs || !MODES.every(function (m) { return Array.isArray(q.runs[m]) && q.runs[m].length === RUNS.length; }); }) ? ['runs'] : []);
  }
  var known = { data: null };
  function slipsOf(d, id) { /* the same for one data file, so worked out once */
    if (known.data !== d) known = { data: d };
    return known[id] || (known[id] = engine.slipsFor(d, id));
  }
  function question(d, id) { return d.questions.filter(function (q) { return q.id === id; })[0]; }
  function start0(d) { return { view: 'race', base: 'race', q: d.questions[0].id, runs: { single: 1, pro: 1, ultra: 1 }, slips: ['machines'], reviewer: 'misses', more: false, vote: 'off', mode: null, n: 0 }; }

  /* '#race/step/ultra/9?q=weight-2&slips=orders' -> settings, or null for a link that leads nowhere.
     A step belongs to the race of recorded runs unless its settings name slips. */
  function parse(d, hash) {
    var m = /^#race\/([^?]*)(?:\?(.*))?$/.exec(hash || ''), s = start0(d), seen = {}, ok = true;
    if (!m) return null;
    var path = m[1].replace(/\/+$/, '').split('/');
    if (path[0] === 'break' || path[0] === 'scores') { if (path.length > 1) return null; s.view = path[0]; s.base = path[0] === 'break' ? 'break' : 'race'; }
    else if (path[0] === 'step') {
      if (path.length !== 3 || MODES.indexOf(path[1]) === -1 || !/^[1-9]\d?$/.test(path[2])) return null;
      s.view = 'step'; s.mode = path[1]; s.n = Number(path[2]);
    } else if (path[0] !== '' || path.length > 1) return null;
    (m[2] ? m[2].split('&') : []).forEach(function (pair) {
      var k = pair.split('=')[0], v = pair.slice(k.length + 1);
      if (['q', 'runs', 'slips', 'reviewer', 'more', 'vote'].indexOf(k) === -1) return; /* e.g. added by a mail program */
      if (Object.prototype.hasOwnProperty.call(seen, k)) { ok = false; return; }
      try { v = decodeURIComponent(v); } catch (e) { ok = false; return; }
      seen[k] = true;
      if (k === 'q') { s.q = v; ok = ok && !!question(d, v); }
      else if (k === 'runs') { ok = ok && /^[1-5]-[1-5]-[1-5]$/.test(v); MODES.forEach(function (x, i) { s.runs[x] = Number(v.split('-')[i]); }); }
      else if (k === 'slips') { s.slips = v === 'none' ? [] : v.split(','); if (s.view === 'step') s.base = 'break'; }
      else if (k === 'reviewer') { s.reviewer = v; ok = ok && v === 'notices'; }
      else if (k === 'more') { s.more = true; ok = ok && v === '1'; }
      else if (k === 'vote') { s.vote = v; ok = ok && (v === 'again' || v === 'clean'); }
    });
    if (!ok) return null;
    var offered = slipsOf(d, s.q).map(function (x) { return x.id; });
    if (s.slips.some(function (x, i) { return offered.indexOf(x) === -1 || s.slips.indexOf(x) !== i; })) return null;
    s.slips = offered.filter(function (x) { return s.slips.indexOf(x) !== -1; });
    if (s.view === 'step') { var r = lane(d, s, s.mode).race; if (!r || s.n > r.steps.length) return null; }
    return s;
  }
  function hrefOf(d, s) {
    var o = start0(d), q = [], runs = MODES.map(function (m) { return s.runs[m]; }).join('-');
    if (s.q !== o.q) q.push('q=' + s.q);
    if (s.view === 'break' || (s.view === 'step' && s.base === 'break')) {
      if (s.view === 'step' || s.slips.join() !== 'machines') q.push('slips=' + (s.slips.join() || 'none'));
      if (s.reviewer === 'notices') q.push('reviewer=notices');
      if (s.more) q.push('more=1');
      if (s.vote !== 'off') q.push('vote=' + s.vote);
    } else if (s.view !== 'scores' && runs !== '1-1-1') q.push('runs=' + runs);
    return '#race/' + (s.view === 'race' ? '' : s.view === 'step' ? 'step/' + s.mode + '/' + s.n : s.view) + (q.length ? '?' + q.join('&') : '');
  }
  function but(s, change) { return Object.assign({}, s, change); }
  function parent(s) { return but(s, { view: s.view === 'step' ? s.base : 'race', mode: null, n: 0 }); }

  /* What one lane shows: a recorded run (its race is null when no path explains it) or a broken one. */
  function lane(d, s, mode) {
    if (s.base !== 'break') return engine.replay(d, s.q, mode, s.runs[mode]);
    return { recorded: null, race: engine.race(d, s.q, mode, { slips: s.slips, reviewer: s.reviewer, ordersSayMore: s.more, vote: mode === 'ultra' && s.vote !== 'off' ? { again: s.vote === 'again' } : null }) };
  }
  function lanes(d, s) { var all = {}; MODES.forEach(function (m) { all[m] = lane(d, s, m); }); return all; }
  function longest(all) { return Math.max.apply(null, MODES.map(function (m) { return all[m].race ? all[m].race.steps.length : 0; })); }

  /* ---- 3. Views -------------------------------------------------------------- */
  function mark(kind, text) { return h('span.ar-mark.is-' + kind, icon(kind), text); }

  /* Whether a lane may show which recorded runs were right: not before its race is over. */
  function told(s, ui, mode, over) { return over || !!(ui.seen || {})[s.q + ':' + mode]; }

  function picker(d, s, ui) {
    return h('div.ar-picker', { role: 'group', 'aria-label': 'Choose a question' }, d.questions.map(function (q) {
      return h('button', { type: 'button', 'data-act': 'question', 'data-v': q.id, 'data-key': 'q-' + q.id, 'aria-pressed': String(q.id === s.q) }, h('b', q.place),
        s.base === 'break' || !MODES.every(function (m) { return told({ q: q.id }, ui, m, false); }) ? null : h('small', MODES.map(function (m) { return engine.MODES[m].name + ' ' + q.runs[m].filter(function (r) { return r.right; }).length + '/5'; }).join(' · ')));
    }));
  }

  /* Everything that exists in the database for this question, lit up as far as the agent has read. */
  function map(d, s, race, index) {
    var now = race.steps[index], state = engine.stateAt(race, index), over = !!now && (now.kind === 'answer' || now.kind === 'vote');
    var fresh = now ? now.effect.tiles.map(function (t) { return t.id; }).concat(now.effect.machines) : [], twice = null, page = 0, rows = [];
    var cut = {}; /* lists the agent has left unfinished: 'machines' or a machine's id */
    race.steps.slice(0, index + 1).forEach(function (x) {
      if (x.run !== state.run) return;
      if (x.kind === 'sum') twice = x.twice;
      if (x.stopped) cut[x.stopped.asset || 'machines'] = true;
    });
    function tile(o, asset) {
      var t = state.tiles[o.id], isNew = fresh.indexOf(o.id) !== -1 ? '.is-new' : '';
      if (!t && over) return h('span.ar-tile.is-dark.is-missed', 'never opened');
      if (!t) return cut[asset] || (cut.machines && state.machines.indexOf(asset) === -1) ? h('span.ar-tile.is-dark.is-missed', 'skipped') : h('span.ar-tile.is-dark', '?', hid(' not opened yet'));
      if (t.state === 'counted') return h('span.ar-tile.is-counted' + (t.wrongly || twice === t.id ? '.is-bad' : '') + isNew, h('b', t.id), h('small', twice === t.id ? '2 × ' : t.wrongly ? '! ' : '', t.kg, hid(t.wrongly ? ' kg, counted by mistake: ' + t.why : twice === t.id ? ' kg, added twice by mistake' : ' kg, counted')));
      return h('span.ar-tile.is-out' + isNew, { title: t.why }, h('b', t.id), h('small', t.why.replace(/^still /, '').replace(/ by .*/, ''), hid(', not counted')));
    }
    engine.machines(d, s.q).forEach(function (m) {
      var found = state.machines.indexOf(m.id) !== -1, gone = found ? '' : over ? ': never opened' : cut.machines ? ': skipped' : '';
      if (m.page !== page) { page = m.page; rows.push(h('p.ar-map__page' + (gone ? '.is-missed' : ''), h('span', 'Machine list, page ' + page + gone))); }
      rows.push(h('div.ar-row', h('span.ar-row__name' + (found ? '' : '.is-dark') + (fresh.indexOf(m.id) !== -1 ? '.is-new' : ''), found ? [h('small', m.kind), h('b', m.id)] : ['?', hid(' machine not found')]),
        [1, 2].map(function (p) { return h('span.ar-row__page', m.orders.filter(function (o) { return o.page === p; }).map(function (o) { return tile(o, m.id); })); })));
    });
    return h('div.ar-map', { role: 'group', 'aria-label': 'What the agent has read' }, h('p.ar-map__head', { 'aria-hidden': 'true' }, h('span', 'Machine'), h('span', 'Work orders, page 1'), h('span', 'page 2')), rows);
  }
  function legend() {
    return h('ul.ar-legend', { 'aria-label': 'Key to the map' }, [['is-counted', 'W-1', 'Work order, counted'], ['is-out', 'W-2', 'Read, rightly left out'], ['is-dark', '?', 'Not opened'], ['is-counted.is-bad', '!', 'Counted by mistake']].map(function (k) {
      return h('li', h('span.ar-tile.' + k[0], { 'aria-hidden': 'true' }, h('b', k[1])), k[2]);
    }));
  }
  /* The finish line is the right answer. */
  function track(q, race, total, done) {
    var width = Math.min(100, 80 * Number(total) / Number(q.right));
    var state = done ? '.is-' + outcome(race ? race.right : false) : '';
    return h('div.ar-track' + state, h('p', h('b', total), ' ' + q.unit, h('span', done ? 'final' : 'total so far'), hid(', the right answer is ' + q.right)),
      h('div.ar-track__line', { 'aria-hidden': 'true' }, h('span.ar-track__fill', { style: 'width:' + width.toFixed(1) + '%' }), h('span.ar-track__goal', icon('flag'), h('small', q.right))));
  }
  function roles(mode, it, index) {
    var race = it.race, end = !!race && index === race.steps.length - 1, now = race && race.steps[index], list = engine.MODES[mode].roles.concat(race && race.options.vote ? 'vote' : []);
    var been = race ? race.steps.slice(0, index + 1).filter(function (x) { return !now || x.run === now.run; }).map(function (x) { return x.role; }) : [];
    return h('ol.ar-roles', { 'aria-label': 'Who works in ' + engine.MODES[mode].name }, list.map(function (r) {
      var on = !end && now && now.role === r, ran = been.indexOf(r) !== -1, maybe = mode === 'ultra' && r === 'reviewer';
      var sent = ran && race.steps.slice(0, index + 1).some(function (x) { return x.run === now.run && x.role === r && ((x.gaps && !x.passed) || x.verdict === 'revise'); });
      return h('li' + (on ? '.is-on' : ran ? '.is-done' : '') + (sent ? '.is-sent' : '') + (maybe ? '.is-maybe' : ''), { 'aria-current': on ? 'step' : null }, h('span', icon(r), ran && !on ? h('i', icon(sent ? 'slip' : 'right')) : null), h('b', engine.ROLES[r]),
        sent ? h('small', 'sent it back') : maybe && !ran ? h('small', end && !it.recorded ? 'did not run' : 'if flagged') : null, ran && !on && !sent ? hid(', done') : null);
    }));
  }
  /* The messages of the code check in plain words. */
  function gapPlain(x) {
    var texts = Object.keys(x.gaps).map(function (k) { return x.gaps[k]; }), page = null, assets = [];
    texts.forEach(function (t) {
      var m = /^list not finished: list_assets\(.* returned next_page=(\d+)/.exec(t), o = /^list not finished: list_work_orders\({"asset_id":"([^"]+)"/.exec(t);
      if (m) page = m[1]; else if (o) assets.push(o[1]);
    });
    return [page ? 'The machine list has a page ' + page + '. Open it.' : null, assets.length ? 'There are more work orders for ' + assets.join(', ') + '. Open them.' : null].filter(Boolean).join(' ');
  }
  function gapText(steps) {
    var list = steps.reduce(function (all, x) { return all.concat(x.gaps ? Object.keys(x.gaps).map(function (k) { return x.gaps[k]; }) : []); }, []);
    return list.length ? h('div.ar-said', h('p', 'The code check’s exact message:'), list.map(function (t) { return h('code', t); })) : null;
  }
  function slipped(x) { return !!(x.stopped || x.twice || x.effect.tiles.some(function (t) { return t.wrongly; }) || (x.gaps && !x.passed)); }
  function steps(d, s, mode, race, index) {
    return h('ol.ar-rail', { 'aria-label': 'Steps of ' + engine.MODES[mode].name + '. Open one to look inside.' }, race.steps.map(function (x, i) {
      var first = race.voted && x.kind !== 'vote' && (!i || race.steps[i - 1].run !== x.run);
      return [first && i ? h('li.ar-rail__break', { 'aria-hidden': 'true' }) : null, h('li', first ? h('span.ar-rail__run', 'Run ' + x.run) : null, h('a', {
        href: hrefOf(d, but(s, { view: 'step', mode: mode, n: i + 1 })), 'data-key': mode + '-' + (i + 1), title: x.title,
        'class': (i === index ? 'is-now' : i < index ? 'is-past' : '') + (slipped(x) && i <= index ? ' is-slip' : ''),
        'aria-label': 'Step ' + (i + 1) + ', ' + engine.ROLES[x.role] + ': ' + x.title
      }, x.role === 'agent' ? (x.kind === 'answer' ? icon('flag') : String(i + 1)) : icon(x.role)))];
    }));
  }

  /* The text box of a lane: what happens now or, at the end, how it went. */
  function card(d, s, mode, it, index) {
    var q = question(d, s.q), rec = it.recorded, race = it.race, x = race && race.steps[index], n = race ? race.steps.length : 0;
    var numbers = rec ? h('p.ar-card__fine', h('b', 'Recorded: '), num(rec.tokens) + ' tokens, ' + rec.tool_calls + ' tool calls, ' + Math.round(rec.seconds) + ' s.', race && rec.tool_calls > 1.25 * race.toolCalls ? ' The real run made many more calls, so it did not follow exactly these steps.' : null) : null;
    var one = rec && !race && rec.slips ? rec.slips[0].slice(7) : null;
    if (!race) return h('div.ar-card.is-over', mark(outcome(rec.right), 'Wrong: ' + rec.answer + ' ' + q.unit), h('p', one ? 'It equals the total without the later work orders of just one machine, ' + one + '. That is a weak hint, so the cause is not known and no steps are shown.' : 'No list left unfinished explains this number. The cause is not known, so no steps are shown.'), numbers);
    if (index < 0) return h('div.ar-card.is-ready', h('p.ar-card__who', 'How it works'), h('p', engine.MODES[mode].plain), h('p.ar-card__fine', n + ' steps to the answer. Press Play.'));
    if (index === n - 1) {
      var miss = race.right ? '' : engine.missText(d, race);
      if (rec && miss) miss = 'On this path: ' + miss.charAt(0).toLowerCase() + miss.slice(1);
      var told = [miss, race.why].filter(Boolean).join(' ');
      if (rec) {
        if (rec.right) told += mode === 'ultra' ? ' Whether the check had to step in during the real run was not saved.' : mode === 'pro' ? ' What the reviewer said was not saved.' : '';
      }
      return h('div.ar-card.is-over', h('p.ar-card__end', mark(race.outcome === 'failed' ? 'unknown' : outcome(race.right), race.answer === null ? 'No answer, and it says so' : (race.right ? 'Right: ' : 'Wrong: ') + race.answer + ' ' + q.unit), rec ? h('small', 'Reconstructed steps') : null),
        race.voted ? h('p.ar-votes', race.runs.map(function (r, i) { return h('span', 'Run ' + (i + 1) + ': ', h('b', r.answer || 'none')); })) : null,
        h('p', told), numbers);
    }
    return h('div.ar-card', h('p.ar-card__who', icon(x.role), engine.ROLES[x.role], h('span', (it.recorded ? 'Reconstructed step ' : 'Step ') + (index + 1) + ' of ' + n)), h('p.ar-card__title' + (x.stopped ? '.ar-stop' : ''), x.stopped ? icon('slip') : null, x.title),
      h('p', x.gaps && !x.passed ? h('b', gapPlain(x) + ' ') : null, x.gaps && !x.passed && gapPlain(x) ? null : x.detail));
  }
  function chips(d, s, mode, open) {
    var runs = question(d, s.q).runs[mode], good = runs.filter(function (r) { return r.right; }).length;
    return h('div.ar-runs', h('div', { role: 'group', 'aria-label': 'Recorded runs of ' + engine.MODES[mode].name }, runs.map(function (r) {
      return h('button' + (open ? '.is-' + outcome(r.right) : ''), { type: 'button', 'data-act': 'run', 'data-v': mode + ':' + r.run, 'data-key': mode + '-run-' + r.run, 'aria-pressed': String(s.runs[mode] === r.run), 'aria-label': 'Run ' + r.run + (open ? ': answered ' + r.answer + ', ' + outcome(r.right) : ''), title: open ? 'Run ' + r.run + ': ' + r.answer + ' ' + question(d, s.q).unit : null }, String(r.run), open ? icon(outcome(r.right)) : null);
    })), h('small', open ? good + ' of 5 recorded runs right' : 'Recorded runs. Pick any.'));
  }
  function laneNode(d, s, mode, it, ui) {
    var race = it.race, q = question(d, s.q), index = race ? Math.min(ui.t, race.steps.length) - 1 : 0, done = !race || index === race.steps.length - 1;
    var total = !race ? it.recorded.answer : done ? race.answer || race.steps[index].total : index < 0 ? '0.00' : race.steps[index].total;
    return h('section.ar-lane' + (ui.lane === mode ? '.is-shown' : '') + (done ? '.is-done' : ''), { 'aria-labelledby': 'ar-' + mode },
      h('header.ar-lane__head', h('h3', { id: 'ar-' + mode }, engine.MODES[mode].name), s.base === 'break' ? h('p.ar-lane__plain', engine.MODES[mode].plain) : chips(d, s, mode, told(s, ui, mode, done))),
      roles(mode, it, index), track(q, race || it.recorded, total, done), card(d, s, mode, it, index),
      race ? map(d, s, race, index) : h('div.ar-map.ar-map--none', icon('unknown'), h('p', 'What this run read is not known.')),
      race ? h('div.ar-last', h('p.ar-card__fine', { 'aria-hidden': 'true' }, 'Steps. Open one to look inside.', race.steps.some(slipped) ? ' Orange ring: a slip.' : null), steps(d, s, mode, race, index), it.recorded ? null : gapText(race.steps.slice(0, index + 1))) : h('div'));
  }
  /* How each mode ends, next to the settings. */
  function strip(d, s, all) {
    return h('div.ar-strip', { role: 'group', 'aria-label': 'Results. Choose one to see its race.' }, MODES.map(function (m) {
      var r = all[m].race, kind = r.answer === null ? 'unknown' : outcome(r.right);
      return h('button.is-' + kind, { type: 'button', 'data-act': 'see', 'data-v': m, 'data-key': 'see-' + m }, h('b', engine.MODES[m].name), h('span', icon(kind), r.answer || 'none', hid(r.answer === null ? 'no answer' : ', ' + outcome(r.right))));
    }));
  }
  function laneSet(d, s, all, ui) {
    var t = ui.t, shown = ui.lane, tabs = h('div.ar-tabs', { role: 'group', 'aria-label': 'Lane to show' }, MODES.map(function (m) {
      var race = all[m].race, end = race ? race.steps.length : 0, over = t >= end, res = race || all[m].recorded, at = race && race.steps[Math.min(t, end) - 1];
      return h('button', { type: 'button', 'data-act': 'lane', 'data-v': m, 'data-key': 'lane-' + m, 'aria-pressed': String(shown === m) }, h('b', engine.MODES[m].name),
        h('small' + (over ? '.is-' + (res.answer === null ? 'unknown' : outcome(res.right)) : ''), over ? icon(res.answer === null ? 'unknown' : outcome(res.right)) : null, over ? res.answer || 'none' : at ? at.total : '0.00', over ? hid(res.answer === null ? 'no answer' : outcome(res.right)) : null));
    }));
    return h('div.ar-stage', h('div.ar-above', h('p.ar-truth', s.base === 'break' ? 'You choose the mistakes. Scripts play the agents. ' : 'Real answers from recorded runs. The steps are reconstructed. ', h('button', { type: 'button', 'data-act': 'real' }, 'What is real here?')), legend()),
      tabs, h('div.ar-lanes', MODES.map(function (m) { return laneNode(d, s, m, all[m], ui); })));
  }

  /* A tool call in plain words. */
  function meaning(c, q) {
    var a = c.args;
    return {
      find_sites: 'Find the sites called “' + a.name + '”.', list_assets: 'List the machines at ' + q.place + (a.page ? ', page ' + a.page : '') + '.',
      list_work_orders: 'List the ' + (a.cursor ? 'next ' : '') + 'work orders of machine ' + a.asset_id + '.', get_work_order: 'Read work order ' + a.work_order_id + '.',
      get_part: 'Look up part ' + a.part_no + '.', calculate: 'Add up quantity times weight.'
    }[c.tool];
  }

  var VIEWS = {
    race: function (d, s, ui) {
      var q = question(d, s.q);
      return { title: 'Agent Race', nodes: [
        h('div.ar-intro', h('div', h('p.gx-eyebrow', 'One question, three ways to work'), h('h2', { id: 'ar-title', tabindex: '-1' }, q.plain),
          h('p', 'An AI agent is a chatbot that can look things up. Here it searches a made-up repair database, one short page at a time. A work order is one repair job. ', h('b', 'Miss a page and the total can be wrong.'))), picker(d, s, ui)),
        laneSet(d, s, lanes(d, s), ui),
        h('p.ar-honest', { id: 'ar-real', tabindex: '-1' }, h('b', 'What is real here? '), 'The answers come from real recorded runs of one AI model. The runs saved answers, not steps. The steps shown are reconstructed: the simplest path that gives each answer. Agents often stop reading too early, but what these runs read was not saved. The database and Ultra’s code check really run on this page. All lanes move at one pace, not at real speed.'),
        h('section.ar-next', h('div', h('h3', 'What does Ultra do differently?'), h('p', 'Ultra has a check made of plain code, not of AI. If the machine list has another page and nobody opened it, the check sends the agent back. It has a blind spot too. Which part of Ultra brings the gain was not tested, but you can try the check yourself.')),
          h('div.gx-actions', h('a.gx-btn.gx-btn--main', { href: hrefOf(d, but(start0(d), { view: 'break', base: 'break', q: s.q })) }, icon('slip'), 'Break it yourself'), h('a.gx-btn', { href: hrefOf(d, but(s, { view: 'scores' })) }, icon('scores'), 'See all 20 questions')))
      ] };
    },
    'break': function (d, s, ui) {
      var q = question(d, s.q), offered = slipsOf(d, s.q);
      function flip(act, v, on, title, text, off) {
        return h('label.ar-switch' + (off ? '.is-off' : ''), h('input', { type: 'checkbox', role: 'switch', 'data-act': act, 'data-v': v, 'data-key': act + v, checked: on, disabled: !!off }), h('span.ar-switch__knob', { 'aria-hidden': 'true' }), h('span', h('b', title), h('small', text)));
      }
      var none = { reviewer: 'misses', more: false, vote: 'off' };
      var tries = [['Skip some machines', { slips: ['machines'] }], ['Skip some work orders', { slips: ['orders'] }], ['Skip work orders, better tool', { slips: ['orders'], more: true }], ['Vote, same slip twice', { slips: ['orders'], vote: 'again' }]].map(function (x) { return [x[0], hrefOf(d, but(s, Object.assign({}, none, x[1])))]; });
      var here = hrefOf(d, s), all = lanes(d, s), wrong = engine.missText(d, all.ultra.race);
      var open = ui.setup === undefined ? !tries.some(function (x) { return x[1] === here; }) : ui.setup;
      return { title: 'Break it yourself', nodes: [
        h('div.ar-intro', h('div', h('p.gx-eyebrow', 'Break it yourself'), h('h2', { id: 'ar-title', tabindex: '-1' }, 'Make the agent slip. See who notices.'),
          h('p', q.plain, ' The right answer is ', h('b', q.right + ' ' + q.unit), '.')), picker(d, s, ui)),
        h('div.ar-lab', h('div.ar-tries', h('span', 'Try:'), tries.map(function (x) { return h('a', { href: x[1], 'data-act': 'try', 'data-key': 'try-' + x[0], 'aria-current': x[1] === here ? 'true' : null }, x[0]); })),
          strip(d, s, all), h('p.ar-lab__why', h('b', 'Ultra: '), [wrong, all.ultra.race.why].filter(Boolean).join(' ')),
          h('details.ar-choose', { open: open }, h('summary', { 'data-key': 'setup' }, 'Change the mistake and the rules'), h('div.ar-setup',
          h('fieldset', h('legend', '1. The agent’s mistake'), h('div.ar-slips', offered.map(function (x) {
            return h('label.ar-slip', h('input', { type: 'checkbox', 'data-act': 'slip', 'data-v': x.id, 'data-key': 'slip-' + x.id, checked: s.slips.indexOf(x.id) !== -1 }), h('span', h('b', x.label), h('small', 'Alone it gives ' + x.answer + ' ' + q.unit)));
          })), offered.length < 4 ? h('p.gx-fine', 'Counting replaced work orders does not change this total, so it is not offered here.') : null),
          h('fieldset', h('legend', '2. The rules'), h('div.ar-switches',
            flip('reviewer', '', s.reviewer === 'notices', 'The reviewer notices', 'It is an AI model, so it may or may not.'),
            flip('more', '', s.more, 'Also warn about unfinished work-order lists', 'Off in the real test, on purpose: Ultra should not owe its result to such warnings alone.'),
            flip('vote', '', s.vote !== 'off', 'Ultra votes', 'It starts again until two runs agree, three runs at most.'),
            flip('again', '', s.vote === 'again', 'The second run slips too', s.vote === 'off' ? 'Turn on the vote first.' : 'If not, the later runs are clean.', s.vote === 'off')))))),
        laneSet(d, s, all, ui),
        h('p.ar-honest', { id: 'ar-real', tabindex: '-1' }, h('b', 'What is real here? '), 'You choose the mistakes, and scripts play the agents. The database, the code check and the vote count really run on this page.')
      ] };
    },
    scores: function (d, s) {
      var sc = d.scores, by = {}, form = sc.modes.filter(function (m) { return m.right_value_wrong_form; }), votes = d.questions.filter(function (q) { return q.votes.length; })[0];
      sc.modes.forEach(function (m) { by[m.id] = m; });
      function versus(a, b) { return sc.compared.filter(function (c) { return c.one === a && c.other === b; })[0]; }
      function parts(m) {
        var match = m.match_unfinished, open = m.failed_openly;
        return [['right', m.right, 'right'], ['match', match, 'wrong, matches a list left unfinished'], ['other', m.wrong_returned - match, 'wrong in another way'], ['open', open, 'gave no answer, and said so']].filter(function (p) { return p[1]; });
      }
      function row(name, fn, note) { return h('tr', h('th', { scope: 'row' }, name, note ? h('small', note) : null), sc.modes.map(function (m) { return h('td', fn(m)); })); }
      function tasks(id) { return id.replace(/-/g, ' '); }
      var us = versus('ultra', 'single'), ps = versus('pro', 'single'), total = by.single.runs;
      return { title: 'Scores', nodes: [
        h('div.ar-intro', h('div', h('p.gx-eyebrow', 'Recorded results'), h('h2', { id: 'ar-title', tabindex: '-1' }, 'Ultra got ' + by.ultra.right + ' of ' + total + ' right. Single got ' + by.single.right + ', Pro ' + by.pro.right + '.'),
          h('p', sc.questions + ' questions of this kind, five runs each, the same model and tools for every mode. One square is one run.'))),
        h('div.ar-scores', sc.modes.map(function (m) {
          return h('section.ar-score', h('h3', m.name), h('p.ar-score__num', h('b', m.right), ' of ' + m.runs + ' right'),
            h('div.ar-waffle', { 'aria-hidden': 'true' }, parts(m).map(function (p) { return new Array(p[1]).fill(0).map(function () { return h('i.is-' + p[0], { title: p[2] }); }); })),
            h('ul.ar-key', parts(m).map(function (p) { return h('li', h('i.is-' + p[0], { 'aria-hidden': 'true' }), h('b', p[1]), ' ' + p[2]); })));
        })),
        h('p.gx-fine.ar-narrow', 'An answer that equals an unfinished-list total is a strong hint that pages were left unread, not proof. Here “unfinished” means that all lists of one or more kinds (machines, work orders, credits) stopped after their first page. ' + by.single.match_one_list + ' more in Single and ' + by.pro.match_one_list + ' more in Pro fit just one machine’s list cut short. ' +
          (form.length ? 'Under “wrong in another way”, ' + form.map(function (m) { return m.right_value_wrong_form + ' in ' + m.name; }).join(' and ') + ' had the right value, but not in the required form.' : '')),
        h('section.ar-two', h('div', h('h3', 'Cost and time'), h('div.table-wrap', h('table.table.ar-table', h('thead', h('tr', h('th', { scope: 'col' }, 'Average per run'), sc.modes.map(function (m) { return h('th', { scope: 'col' }, m.name); }))), h('tbody',
          row('Tokens', function (m) { return num(m.tokens); }, 'text the model reads and writes'), row('Time', function (m) { return m.seconds + ' s'; }, 'approximate'), row('Tool calls', function (m) { return m.tool_calls.toFixed(1); }, 'lookups and sums'),
          row('Likely range of right answers', function (m) { return m.interval[0] + ' to ' + m.interval[1] + '%'; }, '95% interval'))))),
          h('div', h('h3', 'What this does not show'), h('ul.gx-list',
            h('li', 'It is one model (' + d.source.model + '), one kind of task and made-up data. It says nothing about general tasks.'),
            h('li', 'Ultra is ahead of Single by ' + us.points + ' points, more than chance would explain. Pro is ' + ps.points + ' points ahead of Single, which may be chance.'),
            h('li', 'Which part of Ultra brings the gain was not tested.'), h('li', 'Ultra is not the fastest: Single takes about half the time.'),
            h('li', 'A fourth mode, Ultra-twice, was still being tested on these questions on ' + d.source.twice_running + ', so it has no score here. ', out(REPO + '/blob/main/README.md', 'See the repository')),
            h('li', 'Statistics: Ultra against Single p = ' + us.p + ', Pro against Single p = ' + ps.p.toFixed(2) + ' (sign-flip test by question).')))),
        h('details.ar-more', h('summary', 'All ' + sc.questions + ' questions'), h('div.table-wrap', h('table.table.ar-table', h('thead', h('tr', h('th', { scope: 'col' }, 'Right of 5 runs'), sc.modes.map(function (m) { return h('th', { scope: 'col' }, m.name); }))), h('tbody', Object.keys(by.single.by_question).map(function (id) {
          return row(tasks(id), function (m) { var n = m.by_question[id]; return h('span.ar-five', String(n), h('span', { 'aria-hidden': 'true' }, RUNS.map(function (i) { return h('i' + (i <= n ? '.is-right' : '')); }))); });
        }))))),
        votes ? h('details.ar-more', h('summary', 'Does it help to run Ultra again and vote?'), h('p', 'On ' + votes.place + ' (right answer ' + votes.right + '), Ultra was tried ' + votes.votes.length + ' more times with a vote. ' + votes.votes.filter(function (v) { return v.right; }).length + ' tries were right. In one, the same wrong answer came twice and won. Too few tries to prove that voting helps.'),
          h('div.table-wrap', h('table.table.ar-table', h('thead', h('tr', ['Try', 'Answer of each run', 'Returned'].map(function (t) { return h('th', { scope: 'col' }, t); }))), h('tbody', votes.votes.map(function (v) {
            return h('tr', h('th', { scope: 'row' }, v.run), h('td', v.inner.map(function (x) { return x.answer || 'not saved'; }).join(', ')), h('td', mark(outcome(v.right), v.answer)));
          })))), h('p', h('a', { href: hrefOf(d, but(start0(d), { view: 'break', base: 'break', q: votes.id, slips: ['orders'], vote: 'again' })) }, 'Try a vote yourself'))) : null,
        h('section', h('h3', 'Sources'), h('ul.ar-links', h('li', out(REPO + '/blob/main/bench/results/README.md', 'Benchmark report')), h('li', out(REPO + '/blob/main/docs/adr/0012-ultra-mode.md', 'Design note on Ultra')), h('li', out(d.source.repo + '/tree/' + d.source.commit, 'The exact version used here (' + d.source.commit.slice(0, 7) + ')'))),
          h('p.gx-fine', 'Runs made on ' + d.source.ran + ', votes on ' + d.source.vote_ran + '.'))
      ] };
    },
    step: function (d, s) {
      var race = lane(d, s, s.mode).race, i = s.n - 1, x = race.steps[i], q = question(d, s.q), before = i ? race.steps[i - 1] : null, about = {};
      d.tools.forEach(function (t) { about[t.name] = t; });
      var was = before && before.run === x.run ? before.total : '0.00', tiles = x.effect.tiles, found = x.effect.machines;
      function result(c) {
        var v = c.content, more = c.tool === 'list_assets' ? 'next_page' : c.tool === 'list_work_orders' ? 'cursor' : null;
        var lines = typeof v === 'string' ? [[null, v]] : Array.isArray(v) ? v.map(function (y) { return [null, JSON.stringify(y)]; }) : Object.keys(v).map(function (k) { return [k, JSON.stringify(v[k])]; });
        return h('div.ar-code', { tabindex: '0', role: 'group', 'aria-label': 'Result' }, lines.map(function (l) { var hot = l[0] === more && more && v[more] !== null; return h('code' + (hot ? '.is-hot' : ''), l[0] ? h('span', l[0] + ': ') : null, l[1], hot ? h('em', 'there is more') : null); }));
      }
      function pair(asked, back) { return h('li.ar-pair', h('div', h('h4', 'Asked'), asked), h('div', h('h4', 'Came back'), back)); }
      var talk = x.calls.length ? x.calls.map(function (c) { return pair([h('p', meaning(c, q)), h('div.ar-code', { tabindex: '0', role: 'group', 'aria-label': 'Tool call', title: about[c.tool].about }, h('code', c.shown))], result(c)); })
        : x.kind === 'plan' ? pair(h('p', q.asked), [s.base === 'race' ? h('p.gx-fine', 'What the planner wrote was not saved. This is an example plan.') : null, h('ol.ar-plan', x.plan.map(function (p) { return h('li', s.mode === 'ultra' ? [h('code', p.tool), ' to ' + p.purpose] : p.purpose.charAt(0).toUpperCase() + p.purpose.slice(1)); }))])
          : x.kind === 'check' ? pair(h('p', 'Was each planned tool called often enough? Was every list read to the end, if it tells the check that there is more?'), x.passed ? h('p', 'The check found nothing missing.') : [h('p', h('b', gapPlain(x))), gapText([x])])
            : x.kind === 'review' ? pair(h('p', 'Is the draft right? The reviewer sees the draft and the tool calls.'), h('p', x.detail))
              : x.kind === 'vote' ? pair(h('p', 'Do two runs agree?'), h('p', x.answers.map(function (a, k) { return 'Run ' + (k + 1) + ': ' + (a || 'no answer'); }).join('. ') + '.'))
                : x.kind === 'answer' ? pair(h('p', q.asked), x.answer === null ? h('div.ar-said', race.runs[x.run - 1].failed.split('\n').map(function (l) { return h('code', l); })) : h('p.gx-num', x.answer + ' ' + q.unit)) : null;
      var changed = [found.length ? 'Machines found: ' + found.join(', ') + '.' : null, tiles.length ? 'Work orders read: ' + tiles.map(function (t) { return t.id; }).join(', ') + '.' : null, !found.length && !tiles.length && was === x.total ? 'Nothing in the data map.' : null];
      function go(n, name) { return n < 1 || n > race.steps.length ? h('span') : h('a.gx-btn', { href: hrefOf(d, but(s, { n: n })), 'data-act': 'turn', 'data-key': 'turn-' + name }, name === 'prev' ? icon('back') : null, 'Step ' + n, name === 'next' ? icon('next') : null); }
      return { title: engine.MODES[s.mode].name + ', step ' + s.n, nodes: [
        h('div.ar-stephead', h('div', h('p.gx-eyebrow', icon(x.role), engine.MODES[s.mode].name + ' · ' + engine.ROLES[x.role] + ' · step ' + s.n + ' of ' + race.steps.length + (race.voted ? ' · run ' + x.run : '')), h('h2', { id: 'ar-title', tabindex: '-1' }, x.title),
          x.detail ? h('p', x.detail) : null, x.stopped ? h('p.ar-stop', icon('slip'), 'Stops too early: ' + (x.stopped.list === 'machines' ? 'page ' + x.stopped.next + ' of the machine list is never asked for.' : 'the later work orders of ' + x.stopped.asset + ' are never asked for.')) : null),
          h('nav.ar-turn', { 'aria-label': 'Steps' }, h('a.gx-btn', { href: hrefOf(d, parent(s)), 'data-key': 'turn-up' }, icon('flag'), 'Back to the race'), go(s.n - 1, 'prev'), go(s.n + 1, 'next'))),
        h('div.ar-step', h('section', h('h3', x.kind === 'sum' ? 'One sum' : x.calls.length === 1 ? 'One lookup' : x.calls.length ? x.calls.length + ' lookups' : 'What happened'), h('ol.ar-pairs', talk || h('li', 'No tool call.')),
          h('p.gx-fine', x.calls.length ? 'The agent’s move is scripted. The result is the real answer of the database on this page.' : x.kind === 'check' ? 'This check really ran on this page.' : 'Scripted. No AI runs here.', s.base === 'race' ? ' This step is reconstructed: the recorded run saved its answer, not its steps.' : '')),
        h('section', h('h3', 'What it changed'), h('p.ar-delta', was === x.total ? h('span', 'Total still') : [h('span', was), icon('next')], h('b', x.total + ' ' + q.unit)), h('p', changed.filter(Boolean).join(' ')), map(d, s, race, i), legend()))
      ] };
    }
  };
  function render(d, s, ui) { return VIEWS[s.view](d, s, Object.assign({ t: 0, lane: 'single' }, ui)); }

  /* Without JavaScript, and behind the error screen. */
  function staticHome(d) {
    var by = {}, heads = [''].concat(MODES.map(function (m) { return engine.MODES[m].name; }));
    d.scores.modes.forEach(function (m) { by[m.id] = m; });
    return [h('h2', 'Three ways for AI agents to answer one question'),
      h('p', 'The agents must add up numbers from a database whose lists come in pages. Agents often stop reading too early, and then the total can be wrong. Here is how three modes deal with that.'),
      h('ul.gx-list', MODES.map(function (m) { return h('li', h('b', engine.MODES[m].name + '. '), engine.MODES[m].plain); })),
      h('h3', 'Right answers'), h('div.table-wrap', h('table.table', h('thead', h('tr', heads.map(function (t) { return h('th', { scope: 'col' }, t || 'Question'); }))), h('tbody',
        d.questions.map(function (q) { return h('tr', h('th', { scope: 'row' }, q.place + ': total weight of parts'), MODES.map(function (m) { return h('td', q.runs[m].filter(function (r) { return r.right; }).length + ' of 5'); })); }),
        h('tr', h('th', { scope: 'row' }, 'All ' + d.scores.questions + ' questions'), MODES.map(function (m) { return h('td', by[m].right + ' of ' + by[m].runs); })),
        h('tr', h('th', { scope: 'row' }, 'Tokens per run, average'), MODES.map(function (m) { return h('td', num(by[m].tokens)); })),
        h('tr', h('th', { scope: 'row' }, 'Time per run, average (approximate)'), MODES.map(function (m) { return h('td', by[m].seconds + ' s'); }))))),
      h('p', by.single.match_unfinished + ' of the ' + by.single.wrong_returned + ' wrong answers of Single, and ' + by.pro.match_unfinished + ' of the ' + by.pro.wrong_returned + ' of Pro, equal the total of a list that was not read to the end. That is a strong hint, not proof.'),
      h('h3', 'Limits'), h('ul.gx-list', h('li', 'One model (' + d.source.model + '), one kind of task, made-up data.'), h('li', 'Pro was not shown to be better than Single.'), h('li', 'Which part of Ultra brings the gain was not tested.')),
      h('p', out(REPO + '/blob/main/bench/results/README.md', 'Benchmark report'), ' · ', out(REPO + '/blob/main/docs/adr/0012-ultra-mode.md', 'Design note on Ultra'))];
  }

  /* ---- 4. Browser shell --------------------------------------------------------- */
  function start() {
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
  }
  function boot() {
    var app = document.getElementById('agent-race');
    if (!app) return;
    var panel = app.closest('.demo-panel');
    if (panel && !panel.classList.contains('is-open')) { panel.addEventListener('demo-open', boot, { once: true }); return; } /* assets/js/demos.js */
    var fallback = document.getElementById('ar-static'), data = null, failure = null, now = null, ui = { t: 0, lane: 'single', seen: {}, setup: undefined }, max = 0;
    var idx = 0, scrolls = {}, kept = {}, timer = null, fast = false, closed = false, came = null, copyTimer, $ = {};
    function part(name, node) { $[name] = toDom(node); return $[name]; }
    function tool(act, name, text, more) { return part(act, h('button.gx-tool' + (more || ''), { type: 'button', 'data-act': act }, icon(name), h('span', text))); }

    var bar = toDom(h('div.gx-bar', h('span.gx-bar__logo', { 'aria-hidden': 'true' }, icon('flag')), h('span.gx-bar__name', 'Agent Race'), h('span.gx-bar__badge', 'Replay, not live AI')));
    var tools = toDom(h('div.gx-tools.ar-tools'));
    tools.appendChild(tool('back', 'back', 'Back'));
    tools.appendChild(part('home', h('a.gx-tool', { href: '#race/' }, icon('home'), h('span', 'Home'))));
    tools.appendChild(part('nav', h('nav.ar-nav', { 'aria-label': 'Agent Race views' })));
    tools.appendChild(tool('copy', 'link', 'Copy link', '.gx-tool--copy'));
    var player = part('player', h('div.ar-player', { role: 'group', 'aria-label': 'Player', hidden: true },
      h('button.gx-btn', { type: 'button', 'data-act': 'restart' }, icon('restart'), h('span', 'Restart')), h('button.gx-btn.ar-play', { type: 'button', 'data-act': 'play' }), h('button.gx-btn', { type: 'button', 'data-act': 'step' }, icon('step'), h('span', 'Step')),
      h('a.gx-btn.gx-btn--main.ar-slipnext', { href: '#race/break', 'data-key': 'slipnext', hidden: true }, icon('slip'), h('span', h('span.ar-wide', 'Now you: '), 'make an agent slip')),
      h('input', { type: 'range', min: '0', max: '1', step: '1', 'aria-label': 'Position in the race' }), h('span.ar-player__at', { 'aria-hidden': 'true' }), h('button.gx-btn.ar-fast', { type: 'button', 'data-act': 'fast', 'aria-pressed': 'false' }, 'Faster')));
    var range = player.querySelector('input'), playBtn = player.querySelector('.ar-play'), stepBtn = player.querySelector('[data-act="step"]'), restartBtn = player.querySelector('[data-act="restart"]'), slipBtn = player.querySelector('.ar-slipnext');
    [bar, tools, part('view', h('div.gx-view.ar-view', { role: 'region', 'aria-labelledby': 'ar-title' })), player, part('live', h('p.visually-hidden', { 'aria-live': 'polite' }))].forEach(function (n) { app.insertBefore(n, fallback); });
    app.classList.add('is-ready');

    function announce(t) { $.live.textContent = ''; setTimeout(function () { $.live.textContent = t; }, 60); }
    function raceKey(s) { return hrefOf(data, but(s, { view: s.base, mode: null, n: 0 })); }
    function drawNav() {
      var s = now || start0(data || { questions: [{ id: '' }] }), at = now ? now.view === 'step' ? now.base : now.view : '';
      patch($.nav, data ? h('ul', [['race', 'flag', 'Race'], ['break', 'slip', 'Break it yourself'], ['scores', 'scores', 'Scores']].map(function (n) {
        var to = n[0] === s.base ? parent(but(s, { view: 'step' })) : but(start0(data), { view: n[0], base: n[0] === 'break' ? 'break' : 'race', q: s.q });
        if (n[0] === 'scores') to = but(s, { view: 'scores' });
        return h('li', h('a', { href: hrefOf(data, to), 'aria-current': n[0] === at ? 'page' : null }, icon(n[1]), h('span', n[2])));
      })) : []);
      if (idx > 0 || (now && now.view !== 'race')) $.back.removeAttribute('aria-disabled'); else $.back.setAttribute('aria-disabled', 'true');
    }
    function drawPlayer() {
      var on = !!now && (now.view === 'race' || now.view === 'break'), over = ui.t >= max;
      player.hidden = !on;
      if (!on) return;
      range.max = max; range.value = ui.t; range.style.setProperty('--at', (max ? 100 * ui.t / max : 0) + '%');
      range.setAttribute('aria-valuetext', 'Step ' + ui.t + ' of ' + max);
      player.querySelector('.ar-player__at').textContent = ui.t + ' / ' + max;
      patch(playBtn, [icon(timer ? 'pause' : over ? 'restart' : 'play'), h('span', timer ? 'Pause' : over ? 'Replay' : 'Play')]);
      /* at the end of a race, Step and Restart make room for the way on */
      var end = over && now.view === 'race';
      if (over && (document.activeElement === stepBtn || (end && document.activeElement === restartBtn))) playBtn.focus({ preventScroll: true });
      stepBtn.disabled = over; stepBtn.hidden = restartBtn.hidden = end;
      slipBtn.hidden = !end;
      slipBtn.setAttribute('href', hrefOf(data, but(start0(data), { view: 'break', base: 'break', q: now.q })));
      playBtn.classList.toggle('gx-btn--main', !end);
      player.classList.toggle('is-end', end);
    }
    function draw() {
      if (now.view === 'race') { var all = lanes(data, now); MODES.forEach(function (m) { if (!all[m].race || ui.t >= all[m].race.steps.length) ui.seen[now.q + ':' + m] = true; }); }
      var v = render(data, now, ui);
      patch($.view, h('div', { 'data-key': now.view }, v.nodes));
      drawNav(); drawPlayer();
      document.title = (now.view === 'race' ? '' : v.title + ' — ') + 'Agent Race — AI Demo — Seyedhamidreza Alaie';
      return v;
    }
    function result() {
      var all = lanes(data, now);
      return 'Finished. ' + MODES.map(function (m) { var r = all[m].race || all[m].recorded; return engine.MODES[m].name + ': ' + (r.answer === null ? 'no answer' : r.answer + ', ' + outcome(r.right)); }).join('. ') + '.';
    }
    /* After another question or run was chosen. */
    function standing(v) {
      if (ui.t >= max) return result();
      return (v ? engine.MODES[v.split(':')[0]].name + ', run ' + v.split(':')[1] : question(data, now.q).place) + '. ' + (ui.t ? 'Step ' + ui.t + ' of ' + max + '.' : 'Ready.');
    }
    /* Position in the race. Stored with the history entry, so a reload keeps it. */
    function moveTo(t, say) {
      ui.t = Math.max(0, Math.min(max, t));
      kept[raceKey(now)] = ui.t;
      if (ui.t >= max) stop();
      draw();
      if (ui.t >= max) announce(result());
      else if (say) { var all = lanes(data, now); announce('Step ' + ui.t + '. ' + MODES.map(function (m) { var x = all[m].race && all[m].race.steps[ui.t - 1]; return x ? engine.MODES[m].name + ': ' + x.title : null; }).filter(Boolean).join('. ')); }
      if (!timer) stamp(idx);
    }
    /* Pressing Play or Step brings the lanes into view when they are mostly below the window. */
    function toLanes() {
      var el = app.querySelector('.ar-tabs'), top;
      el = el && el.getClientRects().length ? el : app.querySelector('.ar-lanes');
      top = el.getBoundingClientRect().top;
      if (top > window.innerHeight * 0.3) window.scrollTo({ top: top + readScroll() - document.querySelector('.site-header').offsetHeight - (getComputedStyle(tools).position === 'sticky' ? tools.offsetHeight : 8), behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
    }
    function stop() { clearTimeout(timer); timer = null; }
    /* Setting up goes by faster, and the first slip of a lane stays longer. */
    function pace() {
      var all = lanes(data, now), at = MODES.map(function (m) { return all[m].race && all[m].race.steps[ui.t - 1]; }).filter(Boolean);
      var ms = MODES.some(function (m) { return all[m].race && all[m].race.steps.findIndex(slipped) === ui.t - 1; }) || at.some(function (x) { return x.gaps && !x.passed; }) ? 2600 : at.every(function (x) { return ['plan', 'find', 'machines'].indexOf(x.kind) !== -1; }) ? 750 : 1300;
      return fast ? ms / 2.4 : ms;
    }
    function wait() { clearTimeout(timer); timer = setTimeout(run, pace()); }
    function run() { timer = timer || true; moveTo(ui.t + 1); if (timer) wait(); }
    function pause() { if (!timer) return; stop(); drawPlayer(); stamp(idx); }

    var ERR = {
      load: ['The race could not be loaded', 'The connection may have dropped. Try again. The summary saved with this page is below.'],
      data: ['The race data could not be read', 'The file arrived, but it is not in the form this page expects. The summary saved with this page is below.'],
      missing: ['This link does not lead anywhere', 'It may belong to an earlier version of this page. Everything can be reached from Home.'],
      view: ['This view could not be shown', 'Something in it did not work. The other views are still available.']
    };
    function showError(kind) {
      var e = ERR[kind], noData = kind === 'load' || kind === 'data';
      stop(); now = null; drawNav(); drawPlayer();
      patch($.view, h('div.gx-error', { role: 'alert', 'data-key': 'error' }, h('span.gx-error__icon', icon('slip')), h('h2', { id: 'ar-title', tabindex: '-1' }, e[0]), h('p', e[1]),
        h('div.gx-actions', h('a.gx-btn.gx-btn--main', { href: '#race/' }, icon('home'), 'Home'), h('button.gx-btn', { type: 'button', 'data-act': 'retry' }, 'Try again'))));
      app.classList.toggle('is-fallback', noData);
      document.title = e[0] + ' — Agent Race';
    }

    function readScroll() { return window.pageYOffset; }
    function toTop() { var y = app.getBoundingClientRect().top + readScroll() - document.querySelector('.site-header').offsetHeight - 8; if (readScroll() > y) window.scrollTo(0, y); }
    /* A demo that has just been opened starts right under the site header, so that the race is in view. */
    function toPane() { window.scrollTo({ top: app.getBoundingClientRect().top + readScroll() - document.querySelector('.site-header').offsetHeight - 8, behavior: 'auto' }); }
    /* how: first, new (a link), back (history), same (a setting on the page) */
    function show(how, t) {
      stop();
      if (!data) { if (failure) { showError(failure); if (how !== 'first') focusTitle(); } return; }
      app.classList.remove('is-fallback');
      try {
        var s = parse(data, location.hash === '#main' ? '#race/' : location.hash), old = now;
        if (!s) { showError('missing'); if (how !== 'first') focusTitle(); return; }
        now = s;
        if (s.view === 'race' || s.view === 'break') {
          max = longest(lanes(data, s));
          var key = raceKey(s), known = t !== undefined ? t : kept[key];
          ui.t = Math.min(max, known !== undefined ? known : s.view === 'break' ? max : 0);
          if (old && old.view === 'step' && old.base === s.base) { if (known === undefined) ui.t = Math.min(max, old.n); ui.lane = old.mode; }
          kept[key] = ui.t;
        } else if (s.view === 'step') ui.lane = s.mode;
        if (s.view === 'break' && (!old || old.base !== 'break')) ui.lane = 'ultra'; /* one lane at a time: start with the one that has the check */
        draw();
      } catch (err) { if (window.console) console.error(err); showError('view'); }
      if (how === 'same' || how === 'first') return;
      if (how === 'back') window.scrollTo(0, scrolls[idx] || 0); else toTop();
      var from = came && how === 'back' ? app.querySelector('[data-key="' + came + '"]') : null;
      if (from && from.getClientRects().length) from.focus({ preventScroll: true }); else focusTitle();
      if (how === 'back') came = null;
    }
    function focusTitle() { var t = document.getElementById('ar-title'); if (t) t.focus({ preventScroll: true }); }

    /* history: every entry carries its place in the row and the position of the race */
    function stamp(n, url) { try { history.replaceState({ ar: n, t: ui.t }, '', url || location.href); } catch (e) { /* e.g. sandboxed */ } idx = n; }
    window.addEventListener('hashchange', function () {
      if (panel && !panel.classList.contains('is-open')) { closed = true; pause(); return; }
      var st = history.state, how = 'new', t;
      if (location.hash === '#main') { if (!st) stamp(idx + 1); return; }
      if (st && typeof st.ar === 'number') { how = 'back'; idx = st.ar; t = st.t; } else stamp(closed ? 0 : idx + 1);
      var opened = closed && how === 'new';
      closed = false;
      show(how, t);
      if (opened && now) toPane();
      if (data) stamp(idx);
    });
    function goBack() {
      if ($.back.getAttribute('aria-disabled') === 'true') return;
      if (idx > 0) history.back(); else if (now) { stamp(0, hrefOf(data, parent(now))); show('new'); stamp(0); }
    }
    /* A setting changes the address of the view, without a new history entry. */
    function set(change, t) { var s = but(now, change); stamp(idx, hrefOf(data, s)); show('same', t); stamp(idx); }
    window.addEventListener('scroll', function () { if (now && !(panel && !panel.classList.contains('is-open'))) scrolls[idx] = readScroll(); }, { passive: true });
    window.addEventListener('pagehide', function () { try { sessionStorage.setItem('agent-race-scroll', JSON.stringify(scrolls)); } catch (e) { /* storage off */ } });
    try { if (history.state) scrolls = JSON.parse(sessionStorage.getItem('agent-race-scroll')) || {}; } catch (e) { scrolls = {}; }
    document.addEventListener('visibilitychange', function () { if (document.hidden) pause(); });

    function copy() {
      var label = $.copy.lastChild, done = function (ok) { label.textContent = ok ? 'Copied' : 'Copy failed'; announce(ok ? 'Link copied' : 'The link could not be copied. It is in the address bar.'); clearTimeout(copyTimer); copyTimer = setTimeout(function () { label.textContent = 'Copy link'; }, 2000); };
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(location.href).then(function () { done(true); }, function () { done(false); }); else done(false);
    }

    app.addEventListener('click', function (ev) {
      var t = ev.target.closest('a, button'), v;
      if (!t || !app.contains(t)) return;
      var plain = !ev.ctrlKey && !ev.metaKey && !ev.shiftKey && !ev.altKey;
      v = t.getAttribute('data-v');
      switch (t.getAttribute('data-act')) {
        case 'back': goBack(); return;
        case 'copy': copy(); return;
        case 'retry': if (data) show('new'); else load(true); return;
        case 'play': if (timer) { pause(); announce('Paused'); } else { if (ui.t >= max) ui.t = 0; run(); toLanes(); announce('Playing'); } return;
        case 'step': pause(); moveTo(ui.t + 1, true); toLanes(); return;
        case 'restart': stop(); moveTo(0); announce('Back at the start'); return;
        case 'fast': fast = !fast; t.setAttribute('aria-pressed', String(fast)); if (timer) wait(); return;
        case 'lane': ui.lane = v; draw(); return;
        case 'see': ui.lane = v; draw(); toLanes(); return;
        case 'real': var real = document.getElementById('ar-real'); real.scrollIntoView({ block: 'center' }); real.focus({ preventScroll: true }); return;
        case 'question':
          var offered = slipsOf(data, v).map(function (x) { return x.id; });
          set({ q: v, slips: now.slips.filter(function (x) { return offered.indexOf(x) !== -1; }) }); announce(standing()); return;
        case 'run': var runs = Object.assign({}, now.runs), was = ui.t; runs[v.split(':')[0]] = Number(v.split(':')[1]); ui.seen[now.q + ':' + v.split(':')[0]] = true; set({ runs: runs }, was >= max ? Infinity : was); announce(standing(v)); return;
        case 'try': case 'turn': if (plain) { ev.preventDefault(); stamp(idx, t.getAttribute('href')); show('same', t.getAttribute('data-act') === 'try' ? Infinity : undefined); stamp(idx); announce(t.getAttribute('data-act') === 'try' ? result() : document.getElementById('ar-title').textContent); if (!document.contains(t)) focusTitle(); } return;
      }
      if (t.tagName !== 'A' || !plain) return;
      if (timer) pause();
      came = t.getAttribute('data-key');
      /* a link to the view already shown fires no event */
      if (t.getAttribute('href') === location.hash) { ev.preventDefault(); if (data) show('new'); else load(true); }
    });
    app.addEventListener('change', function (ev) {
      var act = ev.target.getAttribute('data-act'), on = ev.target.checked, v = ev.target.getAttribute('data-v'), change = {};
      if (!act || !now) return;
      if (act === 'slip') change.slips = slipsOf(data, now.q).map(function (x) { return x.id; }).filter(function (x) { return x === v ? on : now.slips.indexOf(x) !== -1; });
      if (act === 'reviewer') change.reviewer = on ? 'notices' : 'misses';
      if (act === 'more') change.more = on;
      if (act === 'vote') change.vote = on ? 'again' : 'off';
      if (act === 'again') change.vote = on ? 'again' : 'clean';
      set(change, Infinity);
      announce(result());
    });
    app.addEventListener('toggle', function (ev) { if (ev.target.classList.contains('ar-choose')) ui.setup = ev.target.open; }, true);
    range.addEventListener('input', function () { stop(); moveTo(Number(range.value)); });

    function load(again) {
      failure = null;
      patch($.view, h('div.gx-loading', { role: 'status', 'data-key': 'load' }, h('span', { 'aria-hidden': 'true' }), h('p', { id: 'ar-title' }, 'Loading the race')));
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
        if (panel && !panel.classList.contains('is-open')) return;
        var y = scrolls[idx];
        show(again ? 'new' : 'first', savedAt);
        savedAt = undefined;
        if (data) stamp(idx);
        if (!again && known && y) window.scrollTo(0, y); else if (!again && !known && data && readScroll() < app.getBoundingClientRect().top + readScroll()) toPane();
      });
    }
    if ('scrollRestoration' in history) history.scrollRestoration = 'manual';
    var known = !!history.state && typeof history.state.ar === 'number', savedAt = known ? history.state.t : undefined; /* read before stamp() writes it */
    stamp(known ? history.state.ar : 0);
    load(false);
  }

  return { start: start, problems: problems, parse: parse, hrefOf: hrefOf, lanes: lanes, longest: longest, render: render, staticHome: staticHome, toHtml: toHtml };
}));
