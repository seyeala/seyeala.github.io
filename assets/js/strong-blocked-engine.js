/* ==========================================================================
   Strong, but Blocked engine (ai-demo.html): no page access, also runs in Node.
   Data: data/strong-blocked.json and data/strong-blocked-mesh.bin.
   It adds up saved results. It does not run a new stress analysis.

   1. Mesh       decode(data, buffer), triangles(faces), outline(faces), creases(mesh, degrees)
   2. Load       load(data, values), checked(data, load), preset(data, id)
   3. Stress     solve(data, model, load, into), vonMises(s), principal(s), bent(model, result, factor, into)
                 bounds(model), where(data, point), share(data, stress)
   4. Records    check, requirement, reason, checks(data, filter), link(data, file, line)
   5. Approval   verdict(counts), approve(data), argue(data, id)
   6. Address    toHash(state), fromHash(data, hash)
   7. Words      format(value, unit)

   Units: N, mm, MPa, N mm. A load is six numbers [fx, fy, fz, tx, my, mz]:
   x points out of the wall, y to the right when you face the wall, z up.
   Stress is always added up part by part (xx, yy, zz, xy, yz, zx) before one
   number is made of it. Adding up finished von Mises values would be wrong.
   ========================================================================== */
(function (root, factory) {
  'use strict';
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.StrongBlockedEngine = factory();
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  var CASES = ['fx', 'fy', 'fz', 'tx', 'my', 'mz'];
  var MEASURES = {
    vm: { id: 'vm', name: 'von Mises stress', plain: 'One number that sums up push, pull and shear at a point.' },
    principal: { id: 'principal', name: 'Largest principal stress', plain: 'The strongest direct pull or push at a point, in any direction.' }
  };
  var VIEWS = ['home', 'approve', 'reasons', 'checks', 'requirements', 'mesh', 'history', 'limits'];
  var MAGIC = 'SBMESH01';

  function byId(list, id, what) {
    var x = list.filter(function (y) { return y.id === id; })[0];
    if (!x) throw new Error('unknown ' + what + ' ' + id);
    return x;
  }
  function has(list, id) { return list.some(function (y) { return y.id === id; }); }
  function size3(a, b, c) { return Math.sqrt(a * a + b * b + c * c); }

  /* ---- 1. Mesh -------------------------------------------------------------- */
  /* Turns the binary file into plain arrays. Throws if the file is damaged or cut short.
     model.xyz         Float32Array, 3 per node, mm
     model.faces       Uint16Array, 3 corners per real element face, seen from outside
     model.triangles   Uint16Array, the same faces cut into 4 small triangles through the middle nodes
     model.stress[k]   Float32Array, 6 per node for solved case k; model.move[k] 3 per node, mm
     model.tip         node numbers on the free end of the plug
     model.meshes      { h6, h4p5, h3p5 }, each { xyz, faces }: outer faces of the three real meshes */
  function decode(data, buffer) {
    var b = data.binary, bytes = buffer && buffer.byteLength;
    if (bytes !== b.bytes) throw new Error('mesh file has ' + bytes + ' bytes, not ' + b.bytes);
    var view = new DataView(buffer), i, got = {};
    for (i = 0; i < 8; i++) if (view.getUint8(i) !== MAGIC.charCodeAt(i)) throw new Error('not a mesh file');
    b.sections.forEach(function (s) {
      var n = s.length, items = s.items, rows = n / items, out, j, k, at = s.offset;
      if (s.type === 'u16') {
        out = new Uint16Array(n);
        for (j = 0; j < n; j++, at += 2) out[j] = view.getUint16(at, true);
      } else {
        out = new Float32Array(n); /* one column after the other in the file, one row after the other here */
        for (k = 0; k < items; k++) for (j = 0; j < rows; j++, at += 2) out[j * items + k] = view.getInt16(at, true) * s.scale[k];
      }
      got[s.name] = out;
    });
    var xyz = got.xyz, faces = got.faces, far = -Infinity, tip = [];
    for (i = 0; i < xyz.length; i += 3) far = Math.max(far, xyz[i]);
    for (i = 0; i < xyz.length; i += 3) if (xyz[i] > far - 0.01) tip.push(i / 3);
    var fine = triangles(faces, b.corners);
    if (fine.nodes !== b.nodes || xyz.length !== 3 * b.nodes) throw new Error('mesh file does not match its description');
    return {
      nodes: b.nodes, corners: b.corners, xyz: xyz, faces: faces, triangles: fine.list, tip: tip,
      stress: CASES.map(function (c) { return got['stress_' + c]; }),
      move: CASES.map(function (c) { return got['move_' + c]; }),
      solved: data.cases.map(function (c) { return c.solved; }),
      meshes: {
        h6: { xyz: got.xyz_h6, faces: got.faces_h6 }, h4p5: { xyz: got.xyz_h4p5, faces: got.faces_h4p5 },
        h3p5: { xyz: xyz, faces: faces }
      }
    };
  }

  /* The file numbers the middle nodes after the corners, in the order the faces first use their edges. */
  function triangles(faces, corners) {
    var next = corners, seen = new Map(), list = new Uint16Array(faces.length * 4), at = 0;
    function middle(a, b) {
      var key = a < b ? a * 65536 + b : b * 65536 + a, m = seen.get(key);
      if (m === undefined) { m = next++; seen.set(key, m); }
      return m;
    }
    for (var i = 0; i < faces.length; i += 3) {
      var a = faces[i], b = faces[i + 1], c = faces[i + 2], ab = middle(a, b), bc = middle(b, c), ca = middle(c, a);
      [a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca].forEach(function (n) { list[at++] = n; });
    }
    return { list: list, nodes: next };
  }

  function edges(faces, each) {
    var seen = new Map();
    for (var i = 0; i < faces.length; i += 3) for (var k = 0; k < 3; k++) {
      var a = faces[i + k], b = faces[i + (k + 1) % 3], key = a < b ? a * 65536 + b : b * 65536 + a;
      if (seen.has(key)) each(a, b, seen.get(key), i); else seen.set(key, i);
    }
  }
  /* Every edge of the real mesh once, as pairs of node numbers for line drawing. */
  function outline(faces) {
    var out = [];
    edges(faces, function (a, b) { out.push(a, b); });
    return new Uint16Array(out);
  }
  /* Only edges where the surface turns by more than so many degrees: the lines of a drawing. */
  function creases(mesh, degrees) {
    var out = [], p = mesh.xyz, f = mesh.faces, least = Math.cos((degrees || 30) * Math.PI / 180);
    function normal(i) {
      var a = 3 * f[i], b = 3 * f[i + 1], c = 3 * f[i + 2];
      var u = [p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]], v = [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]];
      var n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]], s = size3(n[0], n[1], n[2]) || 1;
      return [n[0] / s, n[1] / s, n[2] / s];
    }
    edges(f, function (a, b, i, j) {
      var m = normal(i), n = normal(j);
      if (m[0] * n[0] + m[1] * n[1] + m[2] * n[2] < least) out.push(a, b);
    });
    return new Uint16Array(out);
  }

  /* ---- 2. Load --------------------------------------------------------------- */
  /* Six finite numbers, each held inside the solved range of its case. */
  function load(data, values) {
    return data.cases.map(function (c, k) {
      var x = Number(values && values[k]);
      if (!isFinite(x)) x = 0;
      x = Math.max(-c.solved, Math.min(c.solved, x));
      return Math.round(x * 10) / 10 || 0;
    });
  }
  /* The saved bound covers total force up to 20 N, twist up to 550 and total bend up to 1600 N mm.
     All six sliders can be moved further than that together. */
  function checked(data, w) {
    var r = data.checked_range, f = size3(w[0], w[1], w[2]), t = Math.abs(w[3]), m = size3(w[4], w[5], 0);
    var ok = f <= r.force_n + 1e-6 && t <= r.twist_nmm + 1e-6 && m <= r.bend_nmm + 1e-6;
    return {
      inside: ok, force: f, twist: t, bend: m,
      words: ok ? 'Inside the load range the project checked.' : 'More than the project checked: its worst-case bound does not cover this load.'
    };
  }
  function preset(data, id) { return byId(data.presets, id, 'preset'); }

  /* ---- 3. Stress ------------------------------------------------------------- */
  function vonMises(s, i) {
    i = i || 0;
    var a = s[i], b = s[i + 1], c = s[i + 2], d = s[i + 3], e = s[i + 4], f = s[i + 5];
    return Math.sqrt(((a - b) * (a - b) + (b - c) * (b - c) + (c - a) * (c - a)) / 2 + 3 * (d * d + e * e + f * f));
  }
  /* The principal value of largest size, without its sign, as the project judges it. */
  function principal(s, i) {
    i = i || 0;
    var a = s[i], b = s[i + 1], c = s[i + 2], d = s[i + 3], e = s[i + 4], f = s[i + 5], mean = (a + b + c) / 3;
    a -= mean; b -= mean; c -= mean;
    var p = Math.sqrt((a * a + b * b + c * c + 2 * (d * d + e * e + f * f)) / 6);
    if (p < 1e-12) return Math.abs(mean);
    var det = (a * (b * c - e * e) - d * (d * c - e * f) + f * (d * e - b * f)) / (2 * p * p * p);
    var angle = Math.acos(Math.max(-1, Math.min(1, det))) / 3;
    return Math.max(Math.abs(mean + 2 * p * Math.cos(angle)), Math.abs(mean + 2 * p * Math.cos(angle + 2 * Math.PI / 3)));
  }

  function mix(parts, weights, out) {
    var a = parts[0], b = parts[1], c = parts[2], d = parts[3], e = parts[4], f = parts[5];
    var p = weights[0], q = weights[1], r = weights[2], s = weights[3], t = weights[4], u = weights[5];
    for (var i = 0, n = out.length; i < n; i++) out[i] = p * a[i] + q * b[i] + r * c[i] + s * d[i] + t * e[i] + u * f[i];
    return out;
  }

  /* Everything about one load. Pass the last result as "into" to use its arrays again.
     vm, principal   Float32Array, one value per node, MPa
     move            Float32Array, 3 per node, mm (true size)
     peak            { vm, principal }, each { value, node, at, words, share, end }  end: on the face where the model puts the load
     movement        { value, node, at, words, share, tip: [x, y, z], tipSize }  largest anywhere; tip is the average of the free end
     checked         see checked()                                                */
  function solve(data, model, values, into) {
    var w = load(data, values), n = model.nodes, out = into || {
      stress: new Float32Array(6 * n), move: new Float32Array(3 * n), vm: new Float32Array(n), principal: new Float32Array(n)
    };
    var k = w.map(function (x, i) { return x / model.solved[i]; }), i, x;
    mix(model.stress, k, out.stress);
    mix(model.move, k, out.move);
    var top = [0, 0, 0], node = [0, 0, 0];
    for (i = 0; i < n; i++) {
      x = out.vm[i] = vonMises(out.stress, 6 * i); if (x > top[0]) { top[0] = x; node[0] = i; }
      x = out.principal[i] = principal(out.stress, 6 * i); if (x > top[1]) { top[1] = x; node[1] = i; }
      x = size3(out.move[3 * i], out.move[3 * i + 1], out.move[3 * i + 2]); if (x > top[2]) { top[2] = x; node[2] = i; }
    }
    function spot(j, limit) {
      var at = [0, 1, 2].map(function (a) { return model.xyz[3 * node[j] + a]; });
      return { value: top[j], node: node[j], at: at, end: top[j] > 0 && at[0] > data.geometry.plug.tip_x - 0.05, words: top[j] > 0 ? where(data, at) : 'nowhere, because nothing pushes on it', share: top[j] / limit };
    }
    out.load = w;
    out.peak = { vm: spot(0, data.facts.stress_limit_mpa), principal: spot(1, data.facts.stress_limit_mpa) };
    out.movement = spot(2, data.facts.displacement_limit_mm);
    out.movement.tip = [0, 1, 2].map(function (a) {
      return model.tip.reduce(function (sum, t) { return sum + out.move[3 * t + a]; }, 0) / model.tip.length;
    });
    out.movement.tipSize = size3(out.movement.tip[0], out.movement.tip[1], out.movement.tip[2]);
    out.checked = checked(data, w);
    return out;
  }

  /* Node positions with the movement drawn larger than it is. Always show the factor. */
  function bent(model, result, factor, into) {
    var out = into || new Float32Array(model.xyz.length);
    for (var i = 0; i < out.length; i++) out[i] = model.xyz[i] + factor * result.move[i];
    return out;
  }

  /* The project's worst-case bound, made again from the six saved fields: size of the three force
     cases, plus the twist case, plus size of the two bend cases, node by node. Not one real load. */
  function bounds(model) {
    var top = { vm: 0, principal: 0, displacement: 0 };
    function total(v) { return size3(v[0], v[1], v[2]) + v[3] + size3(v[4], v[5], 0); }
    for (var i = 0; i < model.nodes; i++) {
      top.vm = Math.max(top.vm, total(model.stress.map(function (s) { return vonMises(s, 6 * i); })));
      top.principal = Math.max(top.principal, total(model.stress.map(function (s) { return principal(s, 6 * i); })));
      top.displacement = Math.max(top.displacement, total(model.move.map(function (m) { return size3(m[3 * i], m[3 * i + 1], m[3 * i + 2]); })));
    }
    return top;
  }

  /* A point of the bracket in words. Left and right are as seen when you face the wall. */
  function where(data, p) {
    var g = data.geometry, x = p[0], y = p[1], z = p[2], half = g.plug.size / 2;
    function side(limit) {
      var v = z > limit ? 'upper' : z < -limit ? 'lower' : '', h = y > limit ? 'right' : y < -limit ? 'left' : '';
      return v && h ? v + ' ' + h + ' corner' : v ? (v === 'upper' ? 'top' : 'bottom') : h ? h + ' side' : 'middle';
    }
    if (x > g.plug.tip_x - 0.05) return 'on the free end of the plug, ' + side(half / 2);
    if (x > g.plug.root_x + g.plug.fillet) return 'along the plug, ' + side(half / 2);
    if (x > g.plug.root_x - 0.05 && Math.abs(y) < half + g.plug.fillet + 0.05 && Math.abs(z) < half + g.plug.fillet + 0.05) return 'where the plug meets the plate, ' + side(half / 2);
    var bolt = size3(y, Math.abs(z) - g.bolts.z[0], 0), which = z > 0 ? 'upper' : 'lower';
    if (bolt < g.bolts.bore / 2 + 0.05) return 'at the edge of the ' + which + ' bolt hole';
    if (bolt < g.bolts.held_radius + 0.5) return 'next to the ' + which + ' bolt hole';
    if (x < 0.05) return 'on the back of the plate, against the wall, ' + side(half);
    return 'on the plate, ' + side(half);
  }
  function share(data, stress) { return stress / data.facts.stress_limit_mpa; }

  /* ---- 4. Records ------------------------------------------------------------- */
  function check(data, id) { return byId(data.checks, id, 'check'); }
  function requirement(data, id) {
    var r = byId(data.requirements, id, 'requirement'), list = r.checks.map(function (c) { return check(data, c); });
    return { requirement: r, checks: list, blocked: list.filter(function (c) { return c.status === 'BLOCKED'; }), passed: list.filter(function (c) { return c.status === 'PASS'; }) };
  }
  function reason(data, id) {
    var r = byId(data.reasons, id, 'reason');
    return { reason: r, check: check(data, r.check), number: data.reasons.indexOf(r) + 1, of: data.reasons.length };
  }
  /* filter: { q, group, status, requirement }, all optional. Every word of q must occur. */
  function checks(data, filter) {
    var f = filter || {}, words = String(f.q || '').toLowerCase().split(/\s+/).filter(Boolean);
    return data.checks.filter(function (c) {
      if (f.group && c.group !== f.group || f.status && c.status !== f.status || f.requirement && c.requirements.indexOf(f.requirement) === -1) return false;
      var all = [c.id, c.title, c.source_text, c.observed, c.criterion, c.status, c.requirements.join(' ')].join(' ').toLowerCase();
      return words.every(function (w) { return all.indexOf(w) !== -1; });
    });
  }
  /* The file on GitHub at the exact version that was read. Markdown opens as plain text, so lines work. */
  function link(data, file, line) {
    var url = data.source.repo + '/blob/' + data.source.commit + '/' + file.split('/').map(encodeURIComponent).join('/');
    return line ? url + (/\.md$/.test(file) ? '?plain=1' : '') + '#L' + line : url;
  }

  /* ---- 5. Approval ------------------------------------------------------------ */
  /* The project's own order: an error beats a failure, a failure beats a blocked check. */
  function verdict(counts) { return counts.ERROR ? 'ERROR' : counts.FAIL ? 'FAIL' : counts.BLOCKED ? 'BLOCKED' : 'PASS'; }
  /* There is no way to an approval here. If the file no longer says blocked, it is not the audit this page is about. */
  function approve(data) {
    var c = data.audit.counts;
    if (verdict(c) !== 'BLOCKED' || data.audit.release !== 'BLOCKED' || c.BLOCKED !== data.reasons.length) throw new Error('the audit record was changed');
    return {
      answer: 'Blocked', counts: c, reasons: data.reasons,
      lead: 'Nobody has built or tested one.',
      plain: c.PASS + ' checks passed and none failed. ' + c.BLOCKED + ' more have no result yet. Blocked means not known yet. It is not a pass and not a fail.'
    };
  }
  function argue(data, id) {
    var a = byId(data.arguments, id, 'argument');
    approve(data);
    return { say: a.say, answer: a.answer, quotes: a.quotes, verdict: 'Still blocked', note: 'Fixed answer, written from the project’s rules.' };
  }

  /* ---- 6. Address ------------------------------------------------------------- */
  /* state: { view, id, load, measure, scale, bend, q }
     #dna/  #dna/approve/low-stress  #dna/reasons/beam-length-mm  #dna/checks/fit?q=ribs
     #dna/requirements/R05  #dna/mesh/h6  #dna/history/v0  #dna/limits
     and on every one the 3D settings: load=0,0,-20,0,0,0 &stress=principal &scale=auto &bend=1 */
  function start() { return { view: 'home', id: null, load: [0, 0, 0, 0, 0, 0], measure: 'vm', scale: 'limit', bend: false, q: '' }; }
  function toHash(s) {
    var a = [], base = start();
    if (s.load && s.load.some(Boolean)) a.push('load=' + s.load.join(','));
    if (s.measure && s.measure !== base.measure) a.push('stress=' + s.measure);
    if (s.scale && s.scale !== base.scale) a.push('scale=' + s.scale);
    if (s.bend) a.push('bend=1');
    if (s.q) a.push('q=' + encodeURIComponent(s.q));
    return '#dna/' + (s.view && s.view !== 'home' ? s.view + (s.id ? '/' + encodeURIComponent(s.id) : '') : '') + (a.length ? '?' + a.join('&') : '');
  }
  /* { state, ok }. ok is false when a part of the address was not understood; that part falls back to its start value. */
  function fromHash(data, hash) {
    var s = start(), m = /^#dna\/([^?]*)(?:\?(.*))?$/.exec(hash || ''), ok = true, seen = {};
    if (!m) return { state: s, ok: !hash || hash === '#dna' };
    function plain(t) { try { return decodeURIComponent(t); } catch (e) { ok = false; return ''; } }
    var parts = m[1].replace(/\/$/, '').split('/').map(plain), id = parts[1];
    if (parts[0] && VIEWS.indexOf(parts[0]) === -1) ok = false;
    else {
      s.view = parts[0] || 'home';
      if (parts.length > 2) ok = false;
      if (id !== undefined) {
        var lists = { approve: data.arguments, reasons: data.reasons, requirements: data.requirements, mesh: data.meshes, history: data.history };
        var good = s.view === 'checks' ? has(data.groups, id) || has(data.checks, id) : !!lists[s.view] && has(lists[s.view], id);
        if (good) s.id = id; else ok = false;
      }
    }
    (m[2] || '').split('&').filter(Boolean).forEach(function (pair) {
      var i = pair.indexOf('='), k = pair.slice(0, i), v = plain(pair.slice(i + 1).replace(/\+/g, ' '));
      if (i < 1 || seen[k]) { ok = false; return; }
      seen[k] = true;
      if (k === 'load') {
        var given = v.split(','), used = load(data, given);
        if (given.length === 6 && given.every(function (x, j) { return /^-?\d+(\.\d+)?$/.test(x) && Math.abs(x - used[j]) < 0.051; })) s.load = used; else ok = false;
      } else if (k === 'stress' && Object.prototype.hasOwnProperty.call(MEASURES, v)) s.measure = v;
      else if (k === 'scale' && (v === 'auto' || v === 'limit')) s.scale = v;
      else if (k === 'bend' && (v === '1' || v === '0')) s.bend = v === '1';
      else if (k === 'q' && v.length <= 80) s.q = v;
      else ok = false;
    });
    return { state: s, ok: ok };
  }

  /* ---- 7. Words --------------------------------------------------------------- */
  /* 'mpa' 0.45 MPa | 'mm' 0.013 mm | 'n' 20 N | 'nmm' 1,600 N mm | 'pct' 9.7% (from 0.097) */
  function format(x, unit) {
    if (typeof x !== 'number' || !isFinite(x)) return 'no value';
    function f(v, d) { v = v.toFixed(d); if (Number(v) === 0) v = v.replace('-', ''); return v.replace(/^(-?\d+)/, function (a) { return a.replace(/\B(?=(\d{3})+$)/g, ','); }); }
    if (unit === 'mpa') return f(x, 2) + ' MPa';
    if (unit === 'mm') return f(x, 3) + ' mm';
    if (unit === 'n') return f(x, 1).replace('.0', '') + ' N';
    if (unit === 'nmm') return f(x, 0) + ' N mm';
    if (unit === 'pct') return f(x * 100, Math.abs(x) < 0.1 ? 1 : 0) + '%';
    throw new Error('unknown unit ' + unit);
  }

  return {
    CASES: CASES, MEASURES: MEASURES, VIEWS: VIEWS, BEND_FACTOR: 50,
    decode: decode, triangles: triangles, outline: outline, creases: creases,
    load: load, checked: checked, preset: preset,
    solve: solve, vonMises: vonMises, principal: principal, bent: bent, bounds: bounds, where: where, share: share,
    check: check, requirement: requirement, reason: reason, checks: checks, link: link,
    verdict: verdict, approve: approve, argue: argue,
    start: start, toHash: toHash, fromHash: fromHash, format: format
  };
}));
