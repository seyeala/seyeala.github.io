/* ==========================================================================
   Strong, but Blocked (ai-demo.html): a part that is strong enough in the
   computer model, and an approval that is refused because nobody has built or
   tested one. assets/js/strong-blocked-engine.js holds the numbers and the
   rules, assets/js/strong-blocked-scene.js draws the 3D part.

   1. Node builder: as in follow-number.js. Text is always set as text.
      toHtml() serves tools/prerender.js.
   2. Data and addresses: #dna/, #dna/approve[/argument], #dna/reasons[/id],
      #dna/checks[/group or check], #dna/requirements[/R05], #dna/mesh[/h6],
      #dna/history[/v0], #dna/limits, each with the load after "?".
   3. Views: plain functions of the data, the address and what is loaded.
   4. Browser shell: loading, the live 3D part, history, sliders, error states.
   ========================================================================== */
(function (root, factory) {
  'use strict';
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./strong-blocked-engine.js'), require('./strong-blocked-scene.js'));
  else if (root.StrongBlockedEngine && root.StrongBlockedScene) { root.StrongBlocked = factory(root.StrongBlockedEngine, root.StrongBlockedScene); root.StrongBlocked.start(); }
}(typeof self !== 'undefined' ? self : this, function (E, Scene) {
  'use strict';
  var NAV = [['home', '3D part', 'part'], ['approve', 'Approve', 'stamp'], ['reasons', 'Reasons', 'blocked'], ['checks', 'Checks', 'list'], ['mesh', 'Mesh', 'mesh'], ['history', 'History', 'clock'], ['limits', 'Limits', 'warn']];
  var FACTOR = 100, FIRST = [0, 0, -20, 0, 0, 0], PINNED = ''; /* FACTOR: how much larger the movement is drawn */
  var SAID = ['Combined live from saved results.', 'This page adds up stress results that were calculated and saved earlier. It does not run a new stress calculation.'];

  /* ---- 1. Nodes ------------------------------------------------------------ */
  var SVG_TAGS = { svg: 1, path: 1, text: 1, rect: 1, g: 1 };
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
    if (node.props.href !== undefined && !/^#dna\//.test(node.props.href) && !(PINNED && String(node.props.href).indexOf(PINNED) === 0)) throw new Error('Link not allowed');
    return node;
  }
  function empty(v) { return v === false || v === null || v === undefined; }
  function esc(s) { return String(s).replace(/[&<>"']/g, function (c) { return '&#' + c.charCodeAt(0) + ';'; }); }
  function toHtml(n) {
    if (typeof n === 'string') return esc(n);
    return '<' + n.tag + Object.keys(n.props).map(function (k) { var v = n.props[k]; return empty(v) ? '' : ' ' + k + (v === true ? '' : '="' + esc(v) + '"'); }).join('') + '>' + (n.tag === 'img' || n.tag === 'input' ? '' : n.kids.map(toHtml).join('') + '</' + n.tag + '>');
  }
  function setProps(el, props) {
    Array.prototype.slice.call(el.attributes).forEach(function (a) { if (empty(props[a.name]) && !(a.name === 'open' && el.tagName === 'DETAILS')) el.removeAttribute(a.name); });
    Object.keys(props).forEach(function (k) {
      if (empty(props[k])) return;
      var v = props[k] === true ? '' : String(props[k]);
      if (el.getAttribute(k) !== v) el.setAttribute(k, v);
    });
    if (el.type === 'range' && Number(el.value) !== Number(props.value)) el.value = props.value;
    if ((el.type === 'number' || el.type === 'search') && el !== document.activeElement && el.value !== String(props.value)) el.value = props.value;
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
      else { setProps(cur, n.props); if (!n.props['data-slot']) patch(cur, n.kids); } /* the 3D part lives in the slot */
    });
    while (parent.childNodes.length > list.length) parent.removeChild(parent.lastChild);
  }

  var ICON = {
    home: 'M3 11 12 4l9 7M5 10v10h5v-6h4v6h5V10', back: 'M15 5l-7 7 7 7', next: 'M9 5l7 7-7 7', reset: 'M5 5v5h5M5.500 10a7.500 7.500 0 1 1-.8 5',
    link: 'M10 14a4 4 0 0 0 6 .4l3-3a4 4 0 0 0-5.700-5.700l-1.500 1.500M14 10a4 4 0 0 0-6-.4l-3 3a4 4 0 0 0 5.700 5.700l1.500-1.500',
    external: 'M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5', warn: 'M12 4 2.500 20h19zM12 10v4M12 17v.1', yes: 'M5 12.500l4.500 4.500L19 7', no: 'M6 6l12 12M18 6 6 18',
    blocked: 'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18M8 12h8', part: 'M5 3h4v18H5zM9 8h11v8H9z', stamp: 'M4 21h16M5 17h14v-3h-5c0-3 2-4 2-7a4 4 0 0 0-8 0c0 3 2 4 2 7H5z', list: 'M10 6h10M10 12h10M10 18h10M4 6l1 1 2-2M4 12l1 1 2-2M4 18l1 1 2-2',
    mesh: 'M12 3 3 19h18zM7.500 11h9M12 19l-4.500-8M12 19l4.500-8', clock: 'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18M12 7v5l3.500 2', plus: 'M12 5v14M5 12h14', minus: 'M5 12h14', search: 'M10.500 4a6.500 6.500 0 1 0 0 13 6.500 6.500 0 0 0 0-13M15.500 15.500 20 20', chat: 'M4 5h16v11H10l-5 4v-4H4z',
    down: 'M12 4v15M6 13l6 6 6-6', side: 'M4 12h15M13 6l6 6-6 6', out: 'M5 4v16M9 12h11M15 7l5 5-5 5', twist: 'M19 12a7 7 0 1 1-2.500-5.400M17 2v5h-5', worst: 'M12 3v5M12 16v5M3 12h5M16 12h5M6 6l3 3M18 18l-3-3M18 6l-3 3M6 18l3-3', none: 'M12 4a8 8 0 1 0 0 16 8 8 0 0 0 0-16', corner: 'M4 7h16M4 12h16M4 17h16M18 5v4M18 10v4M18 15v4'
  };
  function icon(name) { return h('svg.gx-i', { viewBox: '0 0 24 24', width: '20', height: '20', 'aria-hidden': 'true', focusable: 'false' }, h('path', { d: ICON[name] })); }
  function hid(t) { return h('span.visually-hidden', t); }
  function out(url, text) { return h('a.sb-out', { href: url, rel: 'noopener' }, text, icon('external')); }
  function by(list, id) { return list.filter(function (x) { return x.id === id; })[0]; }
  function but(s, change) { return Object.assign({}, s, change); }
  function plural(n, word) { return n + ' ' + word + (n === 1 ? '' : 's'); }
  function pct(x, digits) { return (x * 100).toFixed(digits === undefined ? 1 : digits) + '%'; }
  function fine(x) { return x.toFixed(2) + ' MPa'; }
  var MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
  function longDate(iso) { var p = iso.split('-'); return MONTHS[p[1] - 1] + ' ' + Number(p[2]) + ', ' + p[0]; }

  /* ---- 2. Data and addresses -------------------------------------------------- */
  function problems(d) {
    if (!d || d.schema !== 'strong-blocked/1') return ['unknown format'];
    var bad = ['source', 'facts', 'geometry', 'cases', 'presets', 'bound', 'rule', 'meshes', 'audit', 'groups', 'checks', 'requirements', 'reasons', 'arguments', 'history', 'findings', 'limits', 'binary'].filter(function (k) { return !d[k] || (Array.isArray(d[k]) && !d[k].length); });
    if (!bad.length) try { E.approve(d); } catch (e) { bad.push('audit'); }
    return bad;
  }
  function use(d) { PINNED = d.source.repo + '/blob/' + d.source.commit + '/'; }
  function same(a, b) { return a.every(function (x, i) { return x === b[i]; }); }
  var LESS_CERTAIN = 'This is where the model puts the load on, so the value here is less certain.';
  function idle(load) { return !load.some(Boolean); }
  function start0() { return but(E.start(), { load: FIRST.slice(), bend: true }); }
  /* An address without a load shows the first picture: 20 N straight down, movement drawn larger. */
  function parse(d, hash) {
    var r = E.fromHash(d, hash), s = r.state, given = (hash.split('?')[1] || '').split('&').map(function (p) { return p.split('=')[0]; });
    if (given.indexOf('load') === -1) { s.load = FIRST.slice(); if (given.indexOf('bend') === -1) s.bend = true; }
    return { state: s, ok: r.ok };
  }
  function hrefOf(s) {
    var first = same(s.load, FIRST) && s.bend, u = E.toHash(first ? but(s, { load: [0, 0, 0, 0, 0, 0], bend: false }) : s);
    return first || !idle(s.load) ? u : u.replace(/\?|$/, function (m) { return '?load=0,0,0,0,0,0' + (m ? '&' : ''); });
  }
  function go(s, view, id) { return hrefOf(but(s, { view: view, id: id || null, q: '' })); }
  function parent(s) { return but(s, s.id ? { id: null, q: '' } : s.q ? { q: '' } : { view: 'home' }); }

  /* ---- 3. Views -----------------------------------------------------------------
     live: { result, phase, progress, all }. phase: 'loading', 'ready', 'still' (no 3D here, numbers work) or 'failed'. */
  function heading(title, text, more) { return h('div.sb-head', h('div', h('h2', { id: 'sb-title', tabindex: '-1' }, title), text && h('p', text)), more); }
  function state(status, word) { return h('span.sb-state.is-' + status.toLowerCase(), icon({ PASS: 'yes', BLOCKED: 'blocked', FAIL: 'no', ERROR: 'warn' }[status]), word || { PASS: 'Passed', BLOCKED: 'Blocked', FAIL: 'Failed', ERROR: 'Error' }[status]); }
  function quotes(d, list, title, open) {
    return h('details.gx-more', { open: open || null, 'data-key': 'quotes' }, h('summary', title), h('div.gx-more__body', list.map(function (q) {
      return h('figure.gx-record', h('blockquote', h('p', bare(q.text))), h('figcaption.sb-from', out(E.link(d, q.file, q.line), q.file + ', line ' + q.line)));
    })));
  }
  /* a quotation without the marks of the table or bold text it stands in */
  function bare(t) { return t.replace(/^\*\*|\*\*$/g, '').replace(/^\| (A\d+) \| /, '$1: ').replace(/ \|$/, ''); }
  function row(href, key, lead, title, sub, end) { return h('li', h('a.gx-row', { href: href, 'data-key': key }, lead && h('span.gx-row__lead', lead), h('span.gx-row__text', h('span.gx-row__title', title), sub && h('span.gx-row__sub', sub)), end, icon('next'))); }
  function measureName(s) { return E.MEASURES[s.measure].name; }

  /* the whole thing: two walls, one tube, two brackets */
  function overview() {
    return h('figure.sb-over', h('svg', { viewBox: '0 0 240 74', role: 'img', 'aria-label': 'Drawing: a tube between two walls, held at each end by a bracket. The 3D picture shows the left bracket.' },
      h('path.sb-over__wall', { d: 'M4 6h16v62H4zM220 6h16v62h-16z' }), h('path.sb-over__tube', { d: 'M27 29h186v16H27z' }), h('path.sb-over__part', { d: 'M20 14h5v46h-5zM25 31h13v12H25zM215 14h5v46h-5zM202 31h13v12h-13z' }), h('path.sb-over__eye', { d: 'M13 8h34v58H13z' }), h('text', { x: '120', y: '24', 'text-anchor': 'middle' }, 'tube, 400 mm'), h('text', { x: '53', y: '62' }, 'you are here')));
  }

  function filled(d, v) { return h('div.sb-meter__bar', h('i', { style: 'width:' + (Math.min(1, v / d.facts.stress_limit_mpa) * 100).toFixed(1) + '%' })); }
  function meter(d, v) {
    return h('div.sb-meter', { 'aria-hidden': 'true' }, filled(d, v), h('div.sb-meter__ends', h('span', '0'), h('span', 'limit ' + fine(d.facts.stress_limit_mpa))));
  }
  /* on a phone the number stands in the picture, because the full reading is further down */
  function quick(d, s, live) {
    var p = live.result && live.result.peak[s.measure];
    return p && live.phase === 'ready' && h('div.sb-quick', { 'aria-hidden': 'true', 'data-key': 'quick' }, h('p', h('b', fine(p.value)), ' ' + E.format(p.share, 'pct') + ' of the limit'), filled(d, p.value));
  }
  function measures(s) {
    return h('div.gx-switch.sb-switch', { role: 'group', 'aria-label': 'Which stress number' }, [['vm', 'von Mises'], ['principal', 'Principal']].map(function (m) { return h('a', { href: hrefOf(but(s, { measure: m[0] })), 'data-act': 'stay', 'aria-current': s.measure === m[0] ? 'true' : null, 'data-key': 'm-' + m[0] }, m[1]); }));
  }
  function reading(d, s, live) {
    var r = live.result;
    if (!r) return h('div.sb-read', { 'data-key': 'read' }, h('p.sb-read__label', 'Highest stress'), h('p.sb-read__big', h('b', live.phase === 'failed' ? 'Not loaded' : 'Loading')), h('p.gx-fine', 'The project’s saved worst case is ' + fine(d.bound.vm_mpa) + ' (von Mises), below the limit of ' + fine(d.facts.stress_limit_mpa) + '.'));
    var p = r.peak[s.measure], m = r.movement;
    return h('div.sb-read', { 'data-key': 'read' }, h('div.sb-read__top', h('p.sb-read__label', 'Highest stress'), h('p.sb-read__kind', s.measure === 'vm' ? 'von Mises' : 'largest principal')), h('p.gx-fine', 'Stress is how hard the plastic is being pulled or squeezed.'),
      h('p.sb-read__big', h('b', p.value.toFixed(2)), h('span', 'MPa'), h('em', E.format(p.share, 'pct') + ' of the limit')), meter(d, p.value),
      h('dl.sb-facts', h('div', h('dt', 'Where'), h('dd', p.words)), p.end && h('p.sb-facts__note', { 'data-key': 'end' }, LESS_CERTAIN), h('div', h('dt', 'Largest movement'), h('dd', h('span', E.format(m.value, 'mm') + ','), ' ', h('span', 'limit 1 mm'))), h('div', h('dt', 'Movement of the free end'), h('dd', h('span', E.format(m.tipSize, 'mm'))))),
      r.checked.inside ? h('p.sb-verdict', { 'data-key': 'ok' }, h('span', idle(r.load) ? 'Nothing pushes on it yet.' : 'Below both limits in the computer model. That is not an approval.')) : h('p.sb-verdict.is-out', { 'data-key': 'out' }, icon('warn'), h('span', r.checked.words + ' It is still below both limits in the model. That is not an approval.')));
  }
  /* The two hardest loads are judged by principal stress. Leaving them brings the usual measure back. */
  function hard(d, load) { return ['worst', 'corner'].map(function (id) { return E.preset(d, id); }).filter(function (p) { return same(p.load, load); })[0]; }
  /* chose: the visitor picked principal stress with the switch, so ordinary pushes keep it */
  function push(d, s, id, chose) {
    var p = E.preset(d, id), change = { load: p.load.slice() };
    if (p.measure) change.measure = p.measure; else if (!chose) change.measure = 'vm';
    return hrefOf(but(s, change));
  }
  function presets(d, s, live) {
    var ic = { none: 'none', down: 'down', out: 'out', side: 'side', twist: 'twist', worst: 'worst', corner: 'corner' };
    return h('ul.sb-presets', { 'aria-label': 'Ready-made pushes' }, ['down', 'side', 'out', 'twist', 'worst', 'none'].map(function (id) {
      var p = E.preset(d, id);
      return h('li', h('a', { href: push(d, s, id, live.chose), 'data-act': 'stay', 'data-key': 'p-' + id, title: p.plain, 'aria-current': same(p.load, s.load) ? 'true' : null }, icon(ic[id]), p.name));
    }));
  }
  function legend(d, s, live) {
    var auto = s.scale === 'auto' && live.result && live.result.peak[s.measure].value > 0, top = auto ? live.result.peak[s.measure].value : d.facts.stress_limit_mpa;
    return h('div.sb-legend', h('p', h('b', measureName(s)), auto ? ' Colors stretched to this load’s peak' : ' Colors run up to the limit'), h('i', { style: 'background:' + Scene.gradient('90deg'), 'aria-hidden': 'true' }), h('p.sb-legend__ends', h('span', '0'), h('span', fine(top / 2)), h('span', fine(top) + (auto ? '' : ', limit'))));
  }
  function toggle(s, on, change, text, key) { return h('a.sb-toggle', { href: hrefOf(but(s, change)), 'data-act': 'stay', role: 'switch', 'aria-checked': on ? 'true' : 'false', 'data-key': key }, h('i', { 'aria-hidden': 'true' }), text); }
  function frame(d, s, live, mesh) {
    var tools = h('div.sb-viewer__tools', { role: 'group', 'aria-label': 'Look at the part' },
      !mesh && [['start', '3D'], ['front', 'Front'], ['side', 'Side']].map(function (v) { return h('button', { type: 'button', 'data-act': 'look', 'data-v': v[0], 'data-key': 'v-' + v[0] }, v[1]); }),
      h('button', { type: 'button', 'data-act': 'zoom', 'data-v': '0.8', 'aria-label': 'Zoom in', 'data-key': 'z-in' }, icon('plus')), h('button', { type: 'button', 'data-act': 'zoom', 'data-v': '1.25', 'aria-label': 'Zoom out', 'data-key': 'z-out' }, icon('minus')), mesh && h('button', { type: 'button', 'data-act': 'look', 'data-v': 'start', 'aria-label': 'Back to the first view', 'data-key': 'v-start' }, icon('reset')));
    var inner = live.phase === 'ready' ? [h('div.sb-slot', { 'data-slot': '1', 'data-key': 'slot' }), tools]
      : live.phase === 'loading' ? h('div.sb-wait', { 'data-key': 'wait' }, h('p', { role: 'status' }, 'Loading the 3D part'), h('progress', { max: '100', value: String(live.progress), 'aria-label': 'Loading the 3D part' }), h('p.gx-fine', live.progress + '% of ' + (d.binary.bytes / 1e6).toFixed(1) + ' MB'))
      : [still(), h('p.sb-viewer__note', { 'data-key': 'note', tabindex: '-1' }, live.phase === 'still' ? 'Still picture of the worst checked load, movement drawn 100 times larger. This browser cannot show the 3D view now. ' + (mesh ? 'The numbers below are complete.' : 'The numbers and sliders still work.') : 'Still picture of the worst checked load, movement drawn 100 times larger. The 3D data did not arrive.', live.phase === 'failed' && h('button.gx-btn', { type: 'button', 'data-act': 'remesh' }, 'Try again'))];
    return h('div.sb-viewer' + (mesh ? '.is-mesh' : ''), { 'data-key': 'viewer' }, inner);
  }
  function still() { return h('img.sb-still', { src: 'assets/img/strong-blocked-still.webp', width: '1200', height: '750', loading: 'lazy', 'data-key': 'still', alt: 'The bracket on the wall, colored by stress for the worst checked load. The largest principal stress, 3.09 MPa, is where the plug meets the plate. That is 66% of the limit. The movement is drawn 100 times larger.' }); }

  function sliders(d, s, live) {
    return h('details.gx-more.sb-set', { 'data-key': 'exact', open: live.exact || null }, h('summary', 'Set exact forces'), h('div.gx-more__body', h('div.sb-set__head', h('div', h('p', 'Which stress number'), measures(s)), h('div.gx-actions', h('a.gx-btn', { href: push(d, s, 'corner'), 'data-act': 'stay', 'data-key': 'p-corner', title: E.preset(d, 'corner').plain }, icon('corner'), E.preset(d, 'corner').name), h('a.gx-btn', { href: push(d, s, 'none'), 'data-act': 'stay', 'data-key': 'p-zero' }, icon('reset'), 'Back to zero'))),
      h('p.gx-fine', 'N (newton) is a force: 10 N is about the weight of 1 kg. N mm (newton millimeter) is a turning force. The six ranges are the six stress runs that were saved.'), why20(d, s, 'why20'),
      h('div.sb-sliders', d.cases.map(function (c, k) {
        return h('div.sb-slider', { role: 'group', 'aria-label': c.name }, h('label', { 'for': 'sb-r' + k }, c.name), h('span.sb-slider__num', h('input', { type: 'number', 'data-act': 'num', 'data-k': k, min: -c.solved, max: c.solved, step: 'any', value: s.load[k], inputmode: 'decimal', 'aria-label': c.name + ' in ' + c.unit }), c.unit),
          h('input', { type: 'range', id: 'sb-r' + k, 'data-act': 'load', 'data-k': k, min: -c.solved, max: c.solved, step: c.step, value: s.load[k], 'aria-describedby': 'sb-p' + k, 'aria-valuetext': s.load[k] + ' ' + c.unit, style: '--at:' + ((s.load[k] / c.solved + 1) * 50).toFixed(1) + '%' }), h('p', { id: 'sb-p' + k }, c.plain));
      }))));
  }
  function why20(d, s, key) { return h('p.gx-fine', 'Why 20 N? The requirement is ' + d.facts.service_force_n + ' N on the tube. With the weight of the tube and bracket, one bracket could see up to 17.2 N, so the project used 20 N. ', h('a', { href: go(s, 'checks', 'calculations:calc:bracket_force_envelope'), 'data-key': key }, 'See that check')); }
  function spoken(d, s, live) {
    var r = live.result; if (!r) return '';
    var parts = d.cases.map(function (c, k) { return r.load[k] ? c.name + ' ' + r.load[k] + ' ' + c.unit : ''; }).filter(Boolean), p = r.peak[s.measure];
    return 'Load: ' + (parts.join(', ') || 'none') + '. ' + (parts.length ? 'Highest stress, ' + E.MEASURES[s.measure].name + ': ' + E.format(p.value, 'mpa') + ', ' + E.format(p.share, 'pct') + ' of the limit, ' + p.words + '. ' + (p.end ? LESS_CERTAIN + ' ' : '') + 'Largest movement: ' + E.format(r.movement.value, 'mm') + '. ' + (r.checked.inside ? '' : r.checked.words) : 'No stress.');
  }

  function warning(d, s) { return h('p.sb-line', { 'data-key': 'warning' }, icon('warn'), h('span', h('b', d.limits.short), ' ', h('a', { href: go(s, 'limits'), 'data-key': 'limits' }, 'What this does not show'))); }
  function viewHome(d, s, live) {
    var flat3d = live.phase === 'still' || live.phase === 'failed'; /* a still picture: no arrow to drag */
    return { title: '3D part', nodes: [
      h('div.sb-hero', h('div', h('h2', { id: 'sb-title', tabindex: '-1' }, 'Strong enough on the computer. Still not approved.'),
        h('p', 'AI helped design this wall bracket. The computer says it is strong enough. The system still refuses to approve it, because ', h('b', 'nobody has built or tested one'), '.'), warning(d, s)), overview()),
      h('div.sb-home', h('div.sb-work', h('p.sb-tip', h('b', flat3d ? 'Pick a push.' : 'Drag the blue arrow.'), ' Then try to approve the part.'), presets(d, s, live),
        h('div.sb-pic', frame(d, s, live), live.phase === 'ready' && toggle(s, s.scale === 'auto', { scale: s.scale === 'auto' ? 'limit' : 'auto' }, 'Show where the stress is', 't-scale'), quick(d, s, live)),
        h('div.sb-under', legend(d, s, live), !flat3d && h('div.sb-hints', toggle(s, s.bend, { bend: !s.bend }, 'Show movement ' + FACTOR + ' times larger', 't-bend'), h('p.gx-fine', 'Drag beside the arrow to turn the part. Point at a spot to read its stress.')), hard(d, s.load) && h('p.sb-found-load', { 'data-key': 'hard' }, h('b', hard(d, s.load).name + '. '), hard(d, s.load).plain))),
        h('div.sb-panel', reading(d, s, live), h('div.sb-ask', h('p', 'Strong enough? Then approve it.'), h('a.sb-approve', { href: go(s, 'approve'), 'data-key': 'approve' }, icon('stamp'), 'Approve this design')), h('p.gx-fine', h('b', SAID[0]), ' ' + SAID[1]))),
      h('p.visually-hidden', { id: 'sb-said' }, spoken(d, s, live)), h('p.visually-hidden', { id: 'sb-keys' }, 'Arrow keys turn the part. Plus and minus zoom. Zero goes back to the first view. The next control is the end of the force arrow.'),
      h('div.sb-notes', sliders(d, s, live), h('details.gx-more', { 'data-key': 'what' }, h('summary', 'What am I looking at?'), h('div.gx-more__body', h('p', 'A square aluminum tube, 400 mm long, sits between two walls. At each end a bracket is bolted to the wall, and its plug presses into the tube. The brackets are meant to be 3D-printed from PETG, a common printing plastic. Together they must carry 10 N, about the weight of 1 kg, in any direction, plus the tube itself.'), why20(d, s, 'why20b'),
        h('p', 'The colors show stress: how hard the material is pushed or pulled inside. They come from a finite element calculation (FEM). It cuts the part into 36,388 small pieces and works out each one. The picture shows the real calculated surface.'))),
        h('details.gx-more', { 'data-key': 'words' }, h('summary', 'What do von Mises and principal stress mean?'), h('div.gx-more__body', h('p', h('b', 'Von Mises stress. '), E.MEASURES.vm.plain), h('p', h('b', 'Largest principal stress. '), E.MEASURES.principal.plain), h('p', 'The project judges both, and the largest movement. The stress limit is ' + fine(d.facts.stress_limit_mpa) + ': 14 MPa divided by 3 for safety. 14 MPa is the low end of a typical test of how well printed PETG layers stick together (18 ± 4 MPa). It is not a certified strength.'), h('p', 'MPa (megapascal) is force per area. 1 MPa is 1 N on each square millimeter.'))))
    ] };
  }

  /* One square for each of the 222 checks; the open ones lead to their reason. */
  function wall(d) {
    return h('div.sb-wall', h('p', h('b.is-pass', String(d.audit.counts.PASS)), ' passed'), h('p', h('b', String(d.audit.counts.FAIL)), ' failed'), h('p', h('b.is-open', String(d.audit.counts.BLOCKED)), ' blocked'),
      h('div.sb-wall__dots', { role: 'img', 'aria-label': '222 squares: 208 filled for passed checks, 14 empty for blocked ones' }, d.checks.slice().sort(function (a, b) { return (a.status === 'BLOCKED') - (b.status === 'BLOCKED'); }).map(function (c) { return h('i' + (c.status === 'BLOCKED' ? '.is-open' : '')); })));
  }
  function viewApprove(d, s, live) {
    var a = E.approve(d), said = s.id ? E.argue(d, s.id) : null, seen = E.check(d, d.reasons[0].check), r = live.result, p = r && r.peak[s.measure], reached = p && E.format(p.value, 'mpa') + ', ' + E.format(p.share, 'pct') + ' of the limit (' + E.MEASURES[s.measure].name.toLowerCase().replace('von mises', 'von Mises') + '). ', bound = fine(s.measure === 'vm' ? d.bound.vm_mpa : d.bound.principal_mpa);
    return { title: 'Approve', nodes: [
      h('div.sb-no', h('div.sb-no__tape', { 'aria-hidden': 'true' }), h('div.sb-no__body', h('div', h('p.sb-no__ask', 'You asked: approve this design?'), h('h2', { id: 'sb-title', tabindex: '-1' }, icon('blocked'), a.answer), h('p.sb-no__lead', a.lead), h('p', a.plain)), wall(d))),
      h('div.sb-two', p && !r.checked.inside ? h('section.is-beyond', { 'data-key': 'beyond' }, h('h3', icon('warn'), 'On the computer'), h('p.sb-two__big', 'More than was checked'), h('p', 'Your push is bigger than the project checked. It reached ' + reached + 'For the loads the project did check, the stress is at most ' + bound + '.'))
        : h('section', { 'data-key': 'within' }, h('h3', icon('yes'), 'On the computer'), h('p.sb-two__big', 'Strong enough'), h('p', p && !idle(r.load) ? 'Your push reached ' + reached : '', 'The project’s own worst case is ' + bound + '. The limit is ' + fine(d.facts.stress_limit_mpa) + '.')),
        h('section.is-open', h('h3', icon('blocked'), 'In the real world'), h('p.sb-two__big', 'Nobody knows yet'), h('p', 'The audit found no real part, measurement or test on record. In its words: ', h('q', seen.source_text), ' ', out(E.link(d, d.audit.file, seen.line), 'See the record')))),
      h('section.sb-talk', { 'aria-labelledby': 'sb-talk' }, h('h3', { id: 'sb-talk' }, 'Try to change its mind'), h('p.gx-fine', 'Pick an argument. The answers are fixed text, written from the project’s rules. No AI is running here.'),
        h('ul.sb-says', d.arguments.map(function (x) { return h('li', h('a', { href: go(s, 'approve', x.id), 'data-act': 'stay', 'data-say': 'Still blocked. ' + x.answer, 'aria-current': s.id === x.id ? 'true' : null, 'data-key': 'say-' + x.id }, icon('chat'), x.say)); })),
        said && h('div.sb-reply', { 'data-key': 'reply-' + s.id }, h('p.sb-reply__no', icon('blocked'), said.verdict), h('p', said.answer), quotes(d, said.quotes, 'Read the exact rule'))),
      h('section', h('h3', 'Why it is blocked'), h('p.gx-fine', 'Three of the 14 reasons. Open one to see what would close it.'), h('ul.sb-short', ['assembly-30N-proof-test', 'catalogue-tolerance-qualification', 'printed-process-and-material'].map(function (id) { return E.reason(d, id).reason; }).map(function (x) { return h('li', h('a', { href: go(s, 'reasons', x.id), 'data-key': 'r-' + x.id }, icon('blocked'), x.title)); })), h('a.gx-btn', { href: go(s, 'reasons'), 'data-key': 'all-reasons' }, 'See all 14 reasons', icon('next'))),
      h('p.gx-fine', 'Audit of ' + longDate(d.facts.audit_date) + '. ', out(E.link(d, 'results/next_iteration.md'), 'The audit’s own list of open items'))
    ] };
  }

  function tags(s, list) { return h('ul.sb-tags', list.map(function (r) { return h('li', h('a', { href: go(s, 'requirements', r), 'data-key': 'req-' + r }, r)); })); }
  function viewReasons(d, s) {
    if (!s.id) return { title: '14 reasons', nodes: [heading('14 reasons it is blocked', 'Blocked means there is no result yet. It is not a pass and not a fail. Most need a measurement or a test of a real part.'),
      d.reason_kinds.map(function (k) { return h('section', h('h3', k.title), h('ul.sb-cards', d.reasons.map(function (r, i) { return r.kind === k.id && h('li', h('a.sb-card', { href: go(s, 'reasons', r.id), 'data-key': 'r-' + r.id }, h('small', String(i + 1)), h('b', r.title), h('span', h('i', 'Missing: '), r.missing))); }))); })] };
    var x = E.reason(d, s.id), r = x.reason, before = d.reasons[x.number - 2], after = d.reasons[x.number];
    return { title: r.title, nodes: [h('div.sb-head', h('div', h('p.gx-eyebrow', 'Reason ' + x.number + ' of ' + x.of), h('h2', { id: 'sb-title', tabindex: '-1' }, r.title)), state('BLOCKED')),
      h('div.sb-three', h('section', h('h3', 'What is missing'), h('p', r.missing)), h('section', h('h3', 'Why it matters'), h('p', r.why)), h('section.is-close', h('h3', 'What would close it'), h('p', r.closes))),
      r.id === 'catalogue-tolerance-qualification' && fit(d),
      quotes(d, r.quotes, 'Read the project’s exact words'),
      h('div.sb-rel', h('p', 'Keeps ' + (r.requirements.length === 1 ? 'this requirement' : 'these requirements') + ' blocked'), tags(s, r.requirements), h('a', { href: go(s, 'checks', r.check), 'data-key': 'check' }, 'See the check itself')),
      h('nav.gx-pager', { 'aria-label': 'Other reasons' }, before && h('a.gx-btn', { href: go(s, 'reasons', before.id), 'data-key': 'before' }, icon('back'), h('span', h('small', 'Before'), before.title)), after && h('a.gx-btn.gx-pager--next', { href: go(s, 'reasons', after.id), 'data-key': 'after' }, h('span', h('small', 'Next'), after.title), icon('next')))] };
  }
  /* Two widths at the same scale, seen from the end of the tube. */
  function fit(d) {
    var f = d.facts;
    return h('figure.sb-fit', h('div', [['Plug, as drawn', f.plug_mm, ''], ['Smallest opening the tube maker allows', f.smallest_opening_mm, '.is-open']].map(function (x) { return h('p' + x[2], h('span', x[0]), h('i', { 'aria-hidden': 'true', style: 'width:' + (x[1] / f.plug_mm * 100).toFixed(2) + '%' }), h('b', x[1] + ' mm')); })), h('figcaption.gx-fine', 'The plug would be ' + (f.plug_mm - f.smallest_opening_mm).toFixed(2) + ' mm too wide for that tube.'));
  }

  function chooser(d, s) { return h('div.gx-switch', { role: 'group', 'aria-label': 'Sort the checks' }, [['checks', 'By topic'], ['requirements', 'By requirement']].map(function (x) { return h('a', { href: go(s, x[0]), 'aria-current': s.view === x[0] ? 'true' : null, 'data-key': 'by-' + x[0] }, x[1]); })); }
  function checkRows(s, list, live, key) {
    var most = 12, all = live.all === key || list.length <= most + 3;
    return [h('ul.gx-rows', (all ? list : list.slice(0, most)).map(function (c) { return row(go(s, 'checks', c.id), 'c-' + c.id, icon(c.status === 'PASS' ? 'yes' : 'blocked'), c.title, brief(c)); })),
      !all && h('button.gx-btn', { type: 'button', 'data-act': 'all', 'data-v': key, 'data-key': 'all' }, 'Show all ' + list.length)];
  }
  /* long records stay on the page of the check */
  function brief(c) { var t = values(c); return c.later ? (t ? t + '. ' : '') + 'Questioned by a later review' : t; }
  function values(c) {
    if (c.status === 'BLOCKED') return 'Blocked: no result yet';
    var both = c.observed + (/^(at |more |less |between )/.test(c.criterion) ? ', needs ' + c.criterion : '');
    return c.observed === 'present' ? 'The file is there' : /;|:/.test(both) || both.length > 80 ? (c.observed && c.observed.length < 60 && !/;/.test(c.observed) ? c.observed : '') : both;
  }
  function split(list) { return { open: list.filter(function (c) { return c.status === 'BLOCKED'; }), done: list.filter(function (c) { return c.status === 'PASS'; }) }; }
  function twoLists(s, list, live, key) {
    var x = split(list);
    return [x.open.length > 0 && h('section.sb-openlist', h('h3', icon('blocked'), x.open.length + ' blocked'), checkRows(s, x.open, live, key + '-open')), x.done.length > 0 && h('section', h('h3', icon('yes'), x.done.length + ' passed'), checkRows(s, x.done, live, key + '-done'))];
  }
  function finder(s) { return h('form.sb-find', { role: 'search', 'data-act': 'find' }, icon('search'), h('input', { type: 'search', 'data-act': 'q', value: s.q, maxlength: '80', placeholder: 'Search 222 checks, for example: ribs', 'aria-label': 'Search the checks', autocomplete: 'off', 'data-key': 'q' })); }
  function counts(c) { return h('span.sb-counts', c.PASS > 0 && h('span', icon('yes'), c.PASS + ' passed'), c.BLOCKED > 0 && h('span.is-open', icon('blocked'), c.BLOCKED + ' blocked')); }
  function viewChecks(d, s, live) {
    var c = s.id && by(d.checks, s.id);
    if (c) {
      var g = by(d.groups, c.group), why = d.reasons.filter(function (r) { return r.check === c.id; })[0];
      return { title: c.title, nodes: [h('div.sb-head', h('div', h('p.gx-eyebrow', g.title), h('h2', { id: 'sb-title', tabindex: '-1' }, c.title)), state(c.status)),
        h('dl.sb-result', h('div', h('dt', 'What was found'), h('dd', c.status === 'BLOCKED' ? 'No result yet' : c.observed || 'Recorded as passed')), h('div', h('dt', 'What was needed'), h('dd', c.criterion || 'Not stated'))),
        c.status === 'PASS' && h('p', 'Passed on the computer only. The design is still blocked.'),
        c.later && h('div.sb-later', h('p', icon('warn'), h('span', 'A later review has an open finding on this subject. Do not rely on this result for a real wall. ', h('a', { href: go(s, 'history', 'v2'), 'data-key': 'later' }, 'See that review'))), quotes(d, [c.later], 'Read the finding')),
        why && h('p', h('a.gx-btn', { href: go(s, 'reasons', why.id), 'data-key': 'why' }, icon('blocked'), 'Why this is blocked')),
        h('div.sb-rel', h('p', 'Belongs to'), tags(s, c.requirements)),
        h('section', h('h3', 'Evidence'), h('ul.sb-files', h('li', c.line ? out(E.link(d, d.audit.file, c.line), 'This check in the audit record') : h('span', 'This check in the audit record (not linked here)')), c.evidence.map(function (e) { return h('li', e.linked ? out(E.link(d, e.file), e.file) : h('span', e.file + ' (not linked here)')); })), h('p.gx-fine', 'Values are shortened. The record holds them in full. Name in the record: ', h('code', c.id)))] };
    }
    if (s.id) { var group = by(d.groups, s.id); return { title: group.title, nodes: [h('div.sb-head', h('div', h('p.gx-eyebrow', 'Checks'), h('h2', { id: 'sb-title', tabindex: '-1' }, group.title), h('p', group.plain)), counts(group.counts)), twoLists(s, E.checks(d, { group: s.id }), live, s.id)] }; }
    var found = s.q ? E.checks(d, { q: s.q }) : null;
    return { title: 'Checks', nodes: [heading('222 checks, 14 without a result', 'A program looked at the design, the calculations and the files. It passed 208 checks and failed none.', chooser(d, s)), finder(s),
      h('div', { 'data-key': found ? 'found' : 'groups' }, found ? [h('p.sb-found', { role: 'status' }, found.length ? plural(found.length, 'check') + ' found' : 'No check contains these words. Try a shorter word.'), found.length > 0 && twoLists(s, found, live, 'q' + s.q)]
        : h('ul.sb-cards.is-groups', d.groups.map(function (g) { return h('li', h('a.sb-card', { href: go(s, 'checks', g.id), 'data-key': 'g-' + g.id }, h('b', g.title), h('span', g.plain), counts(g.counts))); })))] };
  }
  function viewRequirements(d, s, live) {
    if (!s.id) return { title: 'Requirements', nodes: [heading('19 requirements, 7 still blocked', 'What the design must do. One open check is enough to block a requirement.', chooser(d, s)),
      h('ul.gx-rows', d.requirements.map(function (r) { var q = E.requirement(d, r.id); return row(go(s, 'requirements', r.id), 'req-' + r.id, h('b', r.id), r.plain, q.passed.length + ' passed' + (q.blocked.length ? ', ' + q.blocked.length + ' blocked' : ''), state(r.status)); }))] };
    var x = E.requirement(d, s.id), r = x.requirement;
    return { title: r.id, nodes: [h('div.sb-head', h('div', h('p.gx-eyebrow', 'Requirement ' + r.id), h('h2', { id: 'sb-title', tabindex: '-1' }, r.plain)), state(r.status)), twoLists(s, x.checks, live, r.id), quotes(d, [r.quote, r.acceptance], 'Read the requirement in the project’s words')] };
  }

  function viewMesh(d, s, live) {
    var one = s.id && by(d.meshes, s.id), last = d.meshes[2], rows = [['vm_bound_mpa', 'von Mises stress, MPa', 2], ['principal_bound_mpa', 'Principal stress, MPa', 2], ['displacement_bound_mm', 'Movement, mm', 3]];
    return { title: 'Mesh', nodes: [heading('Smaller pieces, almost the same answer', 'The computer cuts the part into small pieces. This is called a mesh. If smaller pieces changed the answer a lot, the answer could not be trusted.', h('div.gx-switch.sb-meshes', { role: 'group', 'aria-label': 'Which mesh' }, h('a.sb-wide', { href: go(s, 'mesh'), 'aria-current': !one ? 'true' : null, 'data-act': 'stay', 'data-key': 'mesh-all' }, 'All three'), d.meshes.map(function (m) { return h('a', { href: go(s, 'mesh', m.id), 'data-act': 'stay', 'aria-current': one === m ? 'true' : null, 'class': !one && m === last ? 'is-first' : null, 'data-key': 'mesh-' + m.id }, m.size_mm + ' mm'); }))),
      h('div.sb-meshbox' + (one ? '' : '.is-all'), { 'data-key': 'meshbox' }, frame(d, s, live, true), h('ul.sb-meshcap', (one ? [one] : d.meshes).map(function (m) { return h('li' + (m === last ? '.is-last' : ''), h('b', m.size_mm + ' mm pieces'), h('span', m.elements.toLocaleString('en-US') + ' pieces, ' + m.nodes.toLocaleString('en-US') + ' points')); }))),
      h('p.gx-fine', 'These are the real meshes. They have no colors because the full stress results were kept only for the 3.5 mm mesh.'),
      h('p.visually-hidden', { id: 'sb-said' }, 'Picture of ' + (one ? 'the bracket cut into pieces of about ' + one.size_mm + ' mm, ' + one.elements + ' pieces.' : 'the bracket cut three ways: 16214, 24447 and 36388 pieces.')), h('p.visually-hidden', { id: 'sb-keys' }, 'Arrow keys turn the part. Plus and minus zoom. Zero goes back to the first view.'),
      h('div.table-wrap', { tabindex: '0', role: 'region', 'aria-label': 'Results of the three meshes' }, h('table.table.sb-table', h('thead', h('tr', h('th', { scope: 'col' }, 'Worst case'), d.meshes.map(function (m) { return h('th', { scope: 'col' }, m.size_mm + ' mm'); }), h('th', { scope: 'col' }, 'Change'), h('th', { scope: 'col' }, 'Limit'))), h('tbody', rows.map(function (r) { return h('tr', h('th', { scope: 'row' }, r[1]), d.meshes.map(function (m) { return h('td', m[r[0]].toFixed(r[2])); }), h('td', h('b', pct(d.mesh_rule.change[r[0]]))), h('td', pct(d.mesh_rule.limits[r[0]], 0))); })))),
      h('p', h('b', 'The rule: '), 'going from the second mesh to the finest one, stress may change by at most 10% and movement by at most 5%. All three stay well inside. This says the calculation has settled. It does not say that the real part behaves the same way.'),
      h('details.gx-more', { 'data-key': 'bound' }, h('summary', 'Why is this worst case not the number on the 3D page?'), h('div.gx-more__body', h('p', d.bound.plain), h('p', 'On the 3D page you choose one load, and the page adds up the results for that load. The project’s worst case covers every direction at once, up to 20 N of force, 550 N mm of twist and 1,600 N mm of bend.'))),
      quotes(d, d.rule.quotes, 'Read the project’s exact rule')] };
  }

  function bar(c) {
    var total = ['PASS', 'FAIL', 'BLOCKED', 'ERROR'].reduce(function (n, k) { return n + (c[k] || 0); }, 0);
    return [h('div.sb-bar', { 'aria-hidden': 'true' }, ['PASS', 'BLOCKED', 'FAIL', 'ERROR'].map(function (k) { return c[k] ? h('i.is-' + k.toLowerCase(), { style: 'flex:' + c[k] }) : null; })), h('ul.sb-barkey', { 'aria-label': 'Of ' + total + ' checks' }, [['PASS', 'passed'], ['BLOCKED', 'blocked'], ['FAIL', 'failed'], ['ERROR', 'errors']].map(function (k) { return c[k[0]] ? h('li.is-' + k[0].toLowerCase(), h('b', String(c[k[0]])), ' ' + k[1]) : null; }))];
  }
  function viewHistory(d, s) {
    return { title: 'History', nodes: [heading('It took several tries, and it is not finished', 'The checks stopped the project more than once. It kept the records.'),
      h('ol.sb-time', d.history.map(function (x) {
        var on = s.id === x.id;
        return h('li' + (on ? '.is-on' : ''), { id: 'sb-h-' + x.id }, h('p.sb-time__when', x.date ? longDate(x.date) : 'Not finished'), h('div', h('h3', h('a', { href: go(s, 'history', x.id), 'data-act': 'stay', 'data-key': 'h-' + x.id, 'aria-current': on ? 'true' : null }, x.name)), h('p.sb-time__result', x.result), x.counts && bar(x.counts), h('p', x.plain), quotes(d, x.quotes, 'Read the records', on),
          x.id === 'v2' && h('details.gx-more', { 'data-key': 'findings' }, h('summary', 'All ' + d.findings.items.length + ' findings, in the project’s words'), h('div.gx-more__body', h('dl.sb-findings', d.findings.items.map(function (f) { return h('div', h('dt', f.id), h('dd', f.text)); })), h('p', out(E.link(d, d.findings.file), d.findings.file))))));
      }))] };
  }
  function viewLimits(d) {
    return { title: 'Limits', nodes: [heading('What this does not show', d.limits.short),
      h('ol.sb-limits', d.limits.items.map(function (x) { return h('li', h('p', x.text), x.quote && quotes(d, [x.quote], 'Read the project’s words')); })),
      h('section', h('h3', 'Where the numbers come from'), h('p', 'Everything here was read from the public project ' + d.source.name + ' at one fixed version. The numbers for your own push are calculated on this page from the project’s saved stress results.'), h('p', out(E.link(d, 'README.md'), 'Open the project at that version')))] };
  }

  var VIEWS = { home: viewHome, approve: viewApprove, reasons: viewReasons, checks: viewChecks, requirements: viewRequirements, mesh: viewMesh, history: viewHistory, limits: viewLimits };
  function nav(s) { return h('ul', NAV.map(function (x) { var on = s.view === x[0] || (x[0] === 'checks' && s.view === 'requirements'); return h('li', h('a', { href: go(s, x[0]), 'aria-current': on ? 'page' : null, 'data-key': 'nav-' + x[0] }, icon(x[2]), h('span', x[1]))); })); }
  function render(d, s, live) { use(d); var v = VIEWS[s.view](d, s, live || { phase: 'loading', progress: 0 }); return { title: v.title, nodes: flat([v.nodes, s.view !== 'home' && s.view !== 'limits' && warning(d, s)]) }; }

  /* The saved summary for readers without scripts and for search engines. */
  function staticHome(d) {
    use(d);
    var a = E.approve(d), f = d.facts;
    return [h('h2', 'Strong enough on the computer. Still not approved.'),
      h('p', 'AI helped design this wall bracket for a 400 mm aluminum tube. The computer says it is strong enough. The system still refuses to approve it, because nobody has built or tested one.'),
      h('p', h('b', d.limits.short)), still(),
      h('h3', 'What the computer says'), h('p', 'The part was calculated with a finite element model (FEM), which cuts it into small pieces. The project’s worst case stays below the limits.'),
      h('div.table-wrap', h('table.table', h('thead', h('tr', ['Saved result', 'Worst case', 'Limit'].map(function (t) { return h('th', { scope: 'col' }, t); }))), h('tbody', [['Von Mises stress', fine(d.bound.vm_mpa), fine(f.stress_limit_mpa)], ['Largest principal stress', fine(d.bound.principal_mpa), fine(f.stress_limit_mpa)], ['Largest movement', E.format(d.bound.displacement_mm, 'mm'), '1 mm']].map(function (r) { return h('tr', h('th', { scope: 'row' }, r[0]), h('td', r[1]), h('td', r[2])); })))),
      h('h3', 'What the audit says: ' + a.answer), h('p', a.plain), h('h3', 'The 14 reasons'), h('ol.gx-list', d.reasons.map(function (r) { return h('li', h('b', r.title + '. '), 'Missing: ' + r.missing); })),
      h('h3', 'What this does not show'), h('ul.gx-list', d.limits.items.map(function (x) { return h('li', x.text); })),
      h('p', h('a', { href: E.link(d, 'README.md'), rel: 'noopener' }, 'The public project, at the version used here'))];
  }

  /* ---- 4. Browser shell --------------------------------------------------------- */
  function start() { if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot(); }
  function boot() {
    var app = document.getElementById('strong-blocked');
    if (!app) return;
    var panel = app.closest('.demo-panel');
    if (panel && !panel.classList.contains('is-open')) { panel.addEventListener('demo-open', boot, { once: true }); return; } /* assets/js/demos.js */
    var fallback = document.getElementById('sb-static'), data = null, failure = null, now = null, notice = false, $ = {};
    var model = null, stage = null, live = { phase: 'loading', progress: 0, result: null, all: null, exact: false, chose: false }, picture = null, tween = 0;
    var idx = 0, scrolls = {}, closed = false, came = null, copyTimer, saveTimer, sayTimer, findTimer;
    function piece(name, node) { $[name] = toDom(node); return $[name]; }
    function tool(act, name, text, more) { return piece(act, h('button.gx-tool' + (more || ''), { type: 'button', 'data-act': act }, icon(name), h('span', text))); }

    var bar = toDom(h('div.gx-bar', h('span.gx-bar__logo', icon('part')), h('span.gx-bar__name', 'Strong, but Blocked'), h('span.gx-bar__badge', h('span', 'Teaching demo. '), 'Not approved')));
    var tools = toDom(h('div.gx-tools.sb-toolbar'));
    tools.appendChild(tool('back', 'back', 'Back'));
    tools.appendChild(piece('home', h('a.gx-tool', { href: '#dna/' }, icon('home'), h('span', 'Home'))));
    tools.appendChild(tool('copy', 'link', 'Copy link', '.gx-tool--copy'));
    [bar, tools, piece('nav', h('nav.sb-nav', { 'aria-label': 'Parts of this demo' })), piece('view', h('div.gx-view.sb-view', { role: 'region', 'aria-labelledby': 'sb-title' })), piece('live', h('p.visually-hidden', { 'aria-live': 'polite' }))].forEach(function (n) { app.insertBefore(n, fallback); });
    /* on a wide screen the parts of the demo share one row with Back and Home */
    var broad = window.matchMedia('(min-width: 68rem)');
    function seat() { if (broad.matches) tools.insertBefore($.nav, $.copy); else app.insertBefore($.nav, $.view); }
    seat(); broad.addEventListener('change', seat);
    app.classList.add('is-ready');

    function isOpen() { return !panel || panel.classList.contains('is-open'); }
    function announce(t) { clearTimeout(sayTimer); $.live.textContent = ''; sayTimer = setTimeout(function () { $.live.textContent = t; }, 60); }
    /* the load is read out once it rests */
    function sayLoad() { clearTimeout(sayTimer); sayTimer = setTimeout(function () { if (now && live.result) $.live.textContent = spoken(data, now, live); }, 700); }
    function calm() { return window.matchMedia('(prefers-reduced-motion: reduce)').matches; }

    /* ---- the 3D part ---- */
    function solveNow() { if (model && now && (!live.result || !same(live.result.load, now.load))) live.result = E.solve(data, model, now.load, live.result); }
    function wanted() {
      var top = live.result.peak[now.measure].value;
      return { load: now.load.slice(), factor: now.bend ? FACTOR : 0, max: now.scale === 'auto' && top > 0 ? top : data.facts.stress_limit_mpa };
    }
    /* what the picture shows on the way from one load to the next; the numbers beside it are always the new ones */
    function paintPart(p) {
      picture = p;
      shown = E.solve(data, model, p.load, shown);
      stage.show({ mode: 'stress', result: shown, measure: now.measure, max: p.max, factor: p.factor, note: [now.bend && 'Movement drawn ' + FACTOR + ' times larger. Computed: ' + E.format(live.result.movement.value, 'mm') + '.', now.scale === 'auto' && live.result.peak[now.measure].value > 0 && 'Colors stretched: darkest is only ' + E.format(live.result.peak[now.measure].value, 'mpa') + '.'].filter(Boolean), label: '3D picture of the bracket, colored by stress', grip: 'End of the force arrow. Left and right arrow keys push sideways, up and down keys push up and down, Page Up and Page Down pull out and push in. One newton each.' });
    }
    var shown = null;
    function place(how) {
      if (live.phase !== 'ready' || !stage) return;
      var slot = app.querySelector('.sb-slot');
      if (!slot) { cancelAnimationFrame(tween); stage.release(); return; }
      if (stage.el.parentNode !== slot) slot.appendChild(stage.el);
      cancelAnimationFrame(tween);
      if (now.view === 'mesh') { stage.show({ mode: 'mesh', ids: now.id ? [now.id] : wide() ? ['h6', 'h4p5', 'h3p5'] : ['h3p5'], label: '3D picture of the mesh' }); return; }
      var to = wanted(), from = picture;
      if (how === 'glide' && from && !calm()) {
        var t0 = performance.now();
        (function step(t) {
          var k = Math.max(0, Math.min(1, (t - t0) / 380)), e = 1 - Math.pow(1 - k, 3), m = function (a, b) { return a + (b - a) * e; };
          if (!now || now.view !== 'home' || live.phase !== 'ready') return;
          paintPart({ load: k === 1 ? to.load : to.load.map(function (v, i) { return m(from.load[i], v); }), factor: m(from.factor, to.factor), max: m(from.max, to.max) });
          if (k < 1) tween = requestAnimationFrame(step);
        }(t0));
      } else paintPart(to);
    }
    function wide() { return window.matchMedia('(min-width: 56rem)').matches; }
    window.matchMedia('(min-width: 56rem)').addEventListener('change', function () { if (now && now.view === 'mesh' && isOpen()) place(); });

    function setPhase(p) { live.phase = p; if (now && isOpen() && (now.view === 'home' || now.view === 'mesh' || now.view === 'approve')) draw(); }
    function loadMesh(again) {
      live.phase = 'loading'; live.progress = 0;
      var ctl = window.AbortController ? new AbortController() : null, total = data.binary.bytes, wait, shownAt = 0;
      function alive() { clearTimeout(wait); wait = setTimeout(function () { if (ctl) ctl.abort(); }, 20000); }
      alive();
      fetch(app.getAttribute('data-mesh'), { signal: ctl ? ctl.signal : undefined, cache: again ? 'reload' : 'default' }).then(function (res) {
        if (!res.ok) throw new Error('HTTP ' + res.status);
        if (!res.body || !res.body.getReader) return res.arrayBuffer();
        var reader = res.body.getReader(), all = new Uint8Array(total), at = 0;
        return (function more() {
          return reader.read().then(function (x) {
            if (x.done) return all.buffer.slice(0, at);
            if (at + x.value.length > total) throw new Error('mesh file is too long');
            alive(); all.set(x.value, at); at += x.value.length;
            live.progress = Math.round(100 * at / total);
            if (performance.now() - shownAt > 80) { shownAt = performance.now(); if (now && isOpen() && (now.view === 'home' || now.view === 'mesh')) draw(); }
            return more();
          });
        }());
      }).then(function (buffer) {
        clearTimeout(wait);
        model = E.decode(data, buffer); live.result = null; solveNow();
        try {
          stage = Scene.stage(E, {
            force: function (f, done) { set({ load: E.load(data, f.concat(now.load.slice(3))) }, 'drag', !done); sayLoad(); },
            lost: function () {
              var had = stage.el.contains(document.activeElement);
              stage.release(); live.exact = true; setPhase('still');
              var note = had && app.querySelector('.sb-viewer__note'); if (note) note.focus({ preventScroll: true });
            }, back: function () { setPhase('ready'); }
          });
          if (stage) stage.model(data, model);
        } catch (e) { stage = null; if (window.console) console.error(e); }
        if (!stage) live.exact = true;
        setPhase(stage ? 'ready' : 'still');
      }).catch(function (e) { clearTimeout(wait); if (window.console) console.error(e); setPhase('failed'); });
    }

    /* ---- drawing ---- */
    function drawNav() {
      patch($.nav, data ? nav(now || start0()) : []);
      var row = $.nav.firstChild, on = row && row.querySelector('[aria-current]'); if (on && row.scrollWidth > row.clientWidth) row.scrollLeft = on.offsetLeft - row.offsetLeft - 60;
      $.home.setAttribute('href', now ? go(now, 'home') : '#dna/');
      if (idx > 0 || (now && now.view !== 'home')) $.back.removeAttribute('aria-disabled'); else $.back.setAttribute('aria-disabled', 'true');
    }
    function draw(how) {
      solveNow();
      var v = render(data, now, live);
      patch($.view, h('div', { 'data-key': now.view + (now.view === 'approve' || now.view === 'mesh' || now.view === 'history' ? '' : '/' + (now.id || '')) },
        notice && h('p.sb-notice', { role: 'status', 'data-key': 'notice' }, icon('warn'), 'Part of this link was not understood. This is the closest page.'), v.nodes));
      drawNav(); place(how);
      document.title = (now.view === 'home' ? '' : v.title + ' — ') + 'Strong, but Blocked — AI Demo — Seyedhamidreza Alaie';
    }
    var ERR = {
      load: ['The records could not be loaded', 'The connection may have dropped. Try again. The summary saved with this page is below.'],
      data: ['The records could not be read', 'The file arrived, but it is not in the form this page expects. The summary saved with this page is below.'],
      view: ['This view could not be shown', 'Something in it did not work. The other views are still available.']
    };
    function showError(kind) {
      var e = ERR[kind];
      now = null; drawNav();
      patch($.view, h('div.gx-error', { role: 'alert', 'data-key': 'error' }, h('span.gx-error__icon', icon('warn')), h('h2', { id: 'sb-title', tabindex: '-1' }, e[0]), h('p', e[1]),
        h('div.gx-actions', h('a.gx-btn.gx-btn--main', { href: '#dna/' }, icon('home'), 'Home'), h('button.gx-btn', { type: 'button', 'data-act': 'retry' }, 'Try again'))));
      app.classList.toggle('is-fallback', kind === 'load' || kind === 'data');
      document.title = e[0] + ' — Strong, but Blocked';
    }

    function readScroll() { return window.pageYOffset; }
    function headerSize() { return document.querySelector('.site-header').offsetHeight; }
    function toPane() { window.scrollTo({ top: app.getBoundingClientRect().top + readScroll() - headerSize() - 8, behavior: 'auto' }); }
    function toTop() { if (app.getBoundingClientRect().top < headerSize() + 8) toPane(); }
    function focusTitle() { var t = document.getElementById('sb-title'); if (t) t.focus({ preventScroll: true }); }
    /* bring something that just opened into view, but never push its top out of view */
    function reveal(sel) { var el = app.querySelector(sel); if (!el) return; var r = el.getBoundingClientRect(), top = headerSize() + tools.offsetHeight + 12, by = r.bottom - window.innerHeight + 16; if (r.top < top) by = r.top - top; else if (by > 0) by = Math.min(by, r.top - top); else return; window.scrollBy({ top: by, behavior: calm() ? 'auto' : 'smooth' }); }

    /* how: first, new (a link), back (history), same (a setting on the page) */
    function show(how) {
      if (!data) { if (failure) { showError(failure); if (how !== 'first') focusTitle(); } return; }
      app.classList.remove('is-fallback');
      try {
        var r = parse(data, location.hash === '#main' ? '#dna/' : location.hash), was = now;
        now = r.state; notice = !r.ok; if (!was || was.view !== now.view || was.id !== now.id) live.all = null;
        if (how === 'first' && !hard(data, now.load) && !data.presets.some(function (p) { return same(p.load, now.load); })) live.exact = true; /* a link with its own load */
        if (how === 'first') live.chose = now.measure === 'principal' && !hard(data, now.load);
        draw(how === 'same' ? 'glide' : undefined);
        if (notice) stamp(idx, hrefOf(now)); /* the address says what the page shows */
      } catch (err) { if (window.console) console.error(err); showError('view'); }
      if (how === 'same') return;
      $.live.textContent = '';
      if (how === 'first') return;
      if (how === 'back' && scrolls[idx] !== undefined) window.scrollTo(0, scrolls[idx]); else toTop();
      var from = came && how === 'back' ? app.querySelector('[data-key="' + came + '"]') : null;
      if (from && from.getClientRects().length) from.focus({ preventScroll: true }); else focusTitle();
      if (how === 'back') came = null;
    }

    /* history: every entry carries its place in the row */
    function stamp(n, url) { try { history.replaceState({ sb: n }, '', url || location.href); } catch (e) { /* too many changes, or sandboxed */ } idx = n; }
    window.addEventListener('hashchange', function () {
      flush();
      if (now && isOpen() && !closed) keepScroll();
      if (!isOpen()) { closed = true; cancelAnimationFrame(tween); return; }
      var st = history.state, how = 'new';
      if (location.hash === '#main') { if (!st) stamp(idx + 1); return; }
      if (st && typeof st.sb === 'number') { how = 'back'; idx = st.sb; } else stamp(closed ? 0 : idx + 1);
      var opened = closed && how === 'new';
      closed = false;
      show(how);
      if (opened && now) toPane();
    });
    function goBack() {
      if ($.back.getAttribute('aria-disabled') === 'true') return;
      if (idx > 0) history.back(); else if (now) { stamp(0, hrefOf(parent(now))); show('new'); }
    }
    function keepScroll() { scrolls[idx] = readScroll(); }
    /* A setting changes the address of the view, without a new history entry. A slider or a drag writes it once it rests. */
    function flush() { if (saveTimer) { clearTimeout(saveTimer); saveTimer = null; if (now && isOpen() && /^#dna\//.test(location.hash) && history.state && history.state.sb === idx) stamp(idx, hrefOf(now)); } }
    function set(change, how, later) { now = but(now, change); notice = false; draw(how); clearTimeout(saveTimer); saveTimer = setTimeout(flush, later ? 300 : 0); }
    window.addEventListener('scroll', function () { if (now && isOpen()) scrolls[idx] = readScroll(); }, { passive: true });
    window.addEventListener('pagehide', function () { flush(); if (now && isOpen()) keepScroll(); try { sessionStorage.setItem('strong-blocked-scroll', JSON.stringify(scrolls)); } catch (e) { /* storage off */ } });
    try { if (history.state) scrolls = JSON.parse(sessionStorage.getItem('strong-blocked-scroll')) || {}; } catch (e) { scrolls = {}; }

    function copy() {
      flush();
      var label = $.copy.lastChild, done = function (ok) { label.textContent = ok ? 'Copied' : 'Copy failed'; announce(ok ? 'Link copied. It keeps your load.' : 'The link could not be copied. It is in the address bar.'); clearTimeout(copyTimer); copyTimer = setTimeout(function () { label.textContent = 'Copy link'; }, 2000); };
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(location.href).then(function () { done(true); }, function () { done(false); }); else done(false);
    }

    app.addEventListener('click', function (ev) {
      var t = ev.target.closest('a, button');
      if (!t || !app.contains(t)) return;
      var plain = !ev.ctrlKey && !ev.metaKey && !ev.shiftKey && !ev.altKey, v = t.getAttribute('data-v');
      if (/^m-/.test(t.getAttribute('data-key') || '')) live.chose = t.getAttribute('data-key') === 'm-principal';
      switch (t.getAttribute('data-act')) {
        case 'back': goBack(); return;
        case 'copy': copy(); return;
        case 'retry': if (data) show('new'); else load(true); return;
        case 'remesh': loadMesh(true); draw(); focusTitle(); return;
        case 'look': stage.view(v); return;
        case 'zoom': stage.zoom(Number(v)); return;
        case 'all': live.all = v; var at = app.querySelectorAll('.gx-rows').length && t.previousElementSibling.children.length; var list = t.previousElementSibling; draw(); if (list.children[at]) list.children[at].firstElementChild.focus({ preventScroll: true }); return;
        case 'stay':
          if (!plain) return;
          ev.preventDefault(); clearTimeout(saveTimer); saveTimer = null;
          stamp(idx, t.getAttribute('href')); show('same');
          if (now.view === 'home') sayLoad(); else if (now.view === 'approve') { announce(t.getAttribute('data-say')); reveal('.sb-reply'); } else announce(t.textContent + ' shown.');
          return;
      }
      if (t.tagName !== 'A' || !plain) return;
      flush();
      came = t.getAttribute('data-key');
      /* a link to the view already shown fires no event */
      if (t.getAttribute('href') === location.hash) { ev.preventDefault(); if (data) show('new'); else load(true); }
    });
    app.addEventListener('keydown', function (ev) { if (ev.key === ' ' && ev.target.getAttribute('role') === 'switch') { ev.preventDefault(); ev.target.click(); } });
    app.addEventListener('toggle', function (ev) { if (ev.target.getAttribute('data-key') === 'exact') live.exact = ev.target.open; }, true);
    window.addEventListener('beforeprint', function () { if (stage && live.phase === 'ready') stage.print(); });
    app.addEventListener('submit', function (ev) { ev.preventDefault(); });
    app.addEventListener('input', function (ev) {
      var act = ev.target.getAttribute('data-act'), k = Number(ev.target.getAttribute('data-k')), w;
      if (!now) return;
      if (act === 'q') { clearTimeout(findTimer); findTimer = setTimeout(function () { if (now && now.view === 'checks' && !now.id) { live.all = null; set({ q: ev.target.value.trim() }, undefined, true); } }, 120); return; }
      if ((act !== 'load' && act !== 'num') || ev.target.value === '' || !isFinite(Number(ev.target.value))) return;
      w = now.load.slice(); w[k] = Number(ev.target.value);
      set({ load: E.load(data, w) }, 'drag', true); sayLoad();
    });
    /* a typed number is tidied when the field is left */
    app.addEventListener('focusout', function (ev) { if (now && ev.target.getAttribute('data-act') === 'num') ev.target.value = now.load[Number(ev.target.getAttribute('data-k'))]; });

    function load(again) {
      failure = null;
      patch($.view, h('div.gx-loading', { role: 'status', 'data-key': 'load' }, h('span', { 'aria-hidden': 'true' }), h('p', { id: 'sb-title' }, 'Loading the records')));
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
        if (data) loadMesh(again);
        if (!isOpen()) return;
        var y = scrolls[idx];
        if (!again && !known && data) toPane();
        show(again ? 'new' : 'first');
        if (!again && known && y) window.scrollTo(0, y);
      });
    }
    if ('scrollRestoration' in history) history.scrollRestoration = 'manual';
    var known = !!history.state && typeof history.state.sb === 'number';
    stamp(known ? history.state.sb : 0);
    load(false);
  }

  return { start: start, problems: problems, parse: parse, hrefOf: hrefOf, render: render, staticHome: staticHome, toHtml: toHtml, spoken: spoken };
}));
