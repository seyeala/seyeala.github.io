/* ==========================================================================
   ai-demo.html — "Would you sign off on this design?"
   1. checks    a JavaScript port of scripts/corrective_actions.py from
                github.com/seyeala/MECH-ENG-DNA (compared with the recorded
                results by tools/test-ai-demo.js)
   2. render    HTML / SVG strings, shared with tools/prerender.js, so the page
                also works without JavaScript
   3. page      sliders, the accept / refuse question, the run player
   All recorded data comes from data/ai-demo.json. No dependencies.
   ========================================================================== */
(function (root, factory) {
  'use strict';
  var api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else {
    root.AiDemo = api;
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', api.start);
    else api.start();
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  /* ---- 1. Checks -------------------------------------------------------- */
  var EPS = 1e-9;
  /* Assumed, not measured (mm) */
  var PRINT_TOL = 0.05, MEASURE_TOL = 0.02, MIN_RIB = 0.01, PLATE_TOL = 0.10, RIB_OFFSET = 0.30, V2_PLATE = 7.65;

  function openingRange(d) {
    var b = d.beam, w = b.outer_mm - 2 * b.wall_mm, t = b.outer_tolerance_mm + 2 * b.wall_tolerance_mm;
    return [w - t, w + t];
  }

  /* One plug size in one tube (all four flats measured as `w`) */
  function fit(d, size, w, tol) {
    if (tol == null) tol = PRINT_TOL;
    var b = d.beam, req = d.acceptance.minimum_core_clearance_mm, ch = d.bracket.plug_corner_chamfer_mm;
    var core = size - RIB_OFFSET, inner = w - MEASURE_TOL;
    var clearance = (inner - (core + tol)) / 2;
    var overlap = size - tol - w - MEASURE_TOL;
    var half = inner / 2 - req, r = Math.max(0, b.inner_radius_mm + b.radius_tolerance_mm - req);
    var flat = half - r, h = (core + tol) / 2;
    var corner = ch >= 0 && ch < h && flat >= 0 && h <= half + EPS &&
      Math.hypot(Math.max(0, h - flat), Math.max(0, h - ch - flat)) <= r + EPS;
    return { clearance: clearance, overlap: overlap, corner: corner, pass: clearance + EPS >= req && overlap + EPS >= MIN_RIB && corner };
  }

  /* Measured tube widths for which one size passes */
  function band(d, size, tol) {
    if (tol == null) tol = PRINT_TOL;
    return [size - RIB_OFFSET + tol + MEASURE_TOL + 2 * d.acceptance.minimum_core_clearance_mm, size - tol - MEASURE_TOL - MIN_RIB];
  }

  /* Tube widths no size covers */
  function gaps(d, sizes, tol) {
    var range = openingRange(d), hi = range[1], cur = range[0], out = [];
    var bands = sizes.map(function (s) { return band(d, s, tol); }).sort(function (a, b) { return a[0] - b[0] || a[1] - b[1]; });
    for (var i = 0; i < bands.length; i++) {
      var l = bands[i][0], r = bands[i][1];
      if (r < cur - EPS || r < l - EPS) continue;
      if (l > hi + EPS) break;
      if (l > cur + EPS) out.push([cur, Math.min(l, hi)]);
      cur = Math.max(cur, r);
      if (cur >= hi - EPS) break;
    }
    if (cur < hi - EPS) out.push([cur, hi]);
    return out;
  }

  /* The size list v2 used: multiples of `step`, plus v1's five sizes */
  function sizeList(d, step) {
    var range = openingRange(d), o = PRINT_TOL + MEASURE_TOL + MIN_RIB, seen = {}, i;
    var first = Math.floor((range[0] + o + EPS) / step), last = Math.ceil((range[1] + o - EPS) / step);
    for (i = first; i <= last; i++) seen[Number((i * step).toFixed(6))] = 1;
    d.bracket.fit_coupon_envelopes_mm.forEach(function (s) { seen[s] = 1; });
    return Object.keys(seen).map(Number).sort(function (a, b) { return a - b; });
  }

  function hardware(d, plate) {
    var a = d.anchors;
    var projection = a.sleeve_length_mm - a.sleeve_length_tolerance_mm - (plate + PLATE_TOL);
    var stack = a.sleeve_length_mm + a.sleeve_length_tolerance_mm + a.washer_thickness_mm + a.washer_thickness_tolerance_mm;
    return { projection: projection, stack: stack, pass: projection + EPS >= a.minimum_sleeve_projection_mm && stack <= a.max_fixture_mm + EPS };
  }

  /* The three checks together */
  function check(d, sizes, plate, tol) {
    var range = openingRange(d), g = gaps(d, sizes, tol), hw = hardware(d, plate);
    var ends = range.every(function (w) { return sizes.some(function (s) { return fit(d, s, w, tol).pass; }); });
    var open = g.reduce(function (sum, x) { return sum + x[1] - x[0]; }, 0) / (range[1] - range[0]);
    return { count: sizes.length, gaps: g, uncovered: open, ends: ends, covered: !g.length, sleeve: hw.pass, projection: hw.projection, pass: ends && !g.length && hw.pass };
  }

  /* Step 1: which way does the single v1 plug fail in this tube? Values per side, in mm. */
  function plugVerdict(d, w) {
    var size = d.bracket.rib_envelope_mm, f = fit(d, size, w), req = d.acceptance.minimum_core_clearance_mm;
    var miss = -f.overlap / 2;
    if (f.pass) return { key: 'fits', word: 'FITS', gap: f.clearance, detail: 'Worst case: the core clears the wall by ' + mm(f.clearance) + ' on each side, and the ribs still press in.' };
    if (f.clearance < -EPS) return { key: 'jams', word: 'JAMS', gap: f.clearance, detail: 'Worst case: the solid core is ' + mm(-f.clearance) + ' too big on each side. It cannot go in.' };
    if (f.clearance + EPS < req || !f.corner) return { key: 'tight', word: 'TOO TIGHT', gap: f.clearance, detail: 'Worst case: the core clears the wall by only ' + mm(f.clearance) + ' on each side. The check asks for ' + mm(req) + '.' };
    return { key: 'loose', word: 'TOO LOOSE', gap: miss, detail: miss < 0.005 ? 'Worst case: the ribs only just reach the wall. Nothing presses in to hold the plug.' : 'Worst case: the ribs miss the wall by ' + mm(miss) + ' on each side. Nothing holds the plug.' };
  }

  /* ---- 2. Render -------------------------------------------------------- */
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }
  function mm(x) { return (x + EPS).toFixed(2) + ' mm'; }
  function n1(x) { return Number(x.toFixed(2)); }
  function plural(n, w) { return n + ' ' + w + (n === 1 ? '' : 's'); }
  function pct(x) { return x > 0 && x < 0.005 ? 'under 1%' : Math.round(100 * x) + '%'; }

  /* Coverage strip: solid = some size fits, hatched = no size fits */
  function strip(d, g) {
    var r = openingRange(d), span = r[1] - r[0];
    return g.map(function (x) {
      return '<i style="left:' + (100 * (x[0] - r[0]) / span).toFixed(3) + '%;width:' + (100 * (x[1] - x[0]) / span).toFixed(3) + '%"></i>';
    }).join('');
  }
  function stripLabel(res) {
    return res.gaps.length ? 'Coverage of tube widths from 30.71 to 32.79 mm: ' + plural(res.gaps.length, 'gap') + ', ' + pct(res.uncovered) + ' of the range has no size that fits.'
      : 'Coverage of tube widths from 30.71 to 32.79 mm: no gaps.';
  }
  function stripBlock(d, res, id) {
    return '<div class="ad-strip"' + (id ? ' id="' + id + '"' : '') + ' role="img" aria-label="' + esc(stripLabel(res)) + '">' + strip(d, res.gaps) + '</div>' +
      '<p class="ad-ends" aria-hidden="true"><span>30.71 mm</span><span>tube width</span><span>32.79 mm</span></p>';
  }
  function verdictTag(pass, passWord, failWord) {
    return '<span class="ad-tag ' + (pass ? 'ad-tag--pass' : 'ad-tag--fail') + '">' + (pass ? passWord || 'PASS' : failWord || 'REFUSED') + '</span>';
  }
  function stats(res) {
    return '<dl class="ad-stats"><div><dt>Sizes</dt><dd>' + res.count + '</dd></div><div><dt>Gaps</dt><dd>' + res.gaps.length +
      '</dd></div><div><dt>Not covered</dt><dd>' + pct(res.uncovered) + '</dd></div></dl>';
  }

  /* Step 1 drawing. Magnified window: 2.4 mm wide, 150 units per mm, at the lower wall.
     The plug face stays at y = FACE and the tube wall moves. */
  var U = 150, FACE = 204, TOP = 112, BOTTOM = 322;
  function cutaway(d, w) {
    var v = plugVerdict(d, w), tol = PRINT_TOL, core = d.bracket.plug_core_mm, loose = v.key === 'loose';
    /* worst case: biggest print in the smallest real opening, or the reverse */
    var tube = loose ? w + MEASURE_TOL : w - MEASURE_TOL, plug = loose ? core - tol : core + tol;
    var wall = FACE + (tube - plug) / 2 * U;
    var rib = RIB_OFFSET / 2, hw = d.bracket.rib_width_mm / 2 * rib / (rib + d.bracket.rib_embedded_base_mm) * U, tip = FACE + rib * U;
    var ribPath = n1(180 - hw) + ' ' + FACE + ' 180 ' + n1(tip) + ' ' + n1(180 + hw) + ' ' + FACE;
    var s = [];
    /* end view, true proportions: 38.1 mm = 84 units */
    var k = 84 / d.beam.outer_mm, cx = 52, cy = 46, o = d.beam.outer_mm * k, t = tube * k, ph = plug * k / 2, ch = d.bracket.plug_corner_chamfer_mm * k;
    function square(cls, a, r) {
      return '<rect class="' + cls + '" x="' + n1(cx - a / 2) + '" y="' + n1(cy - a / 2) + '" width="' + n1(a) + '" height="' + n1(a) + '" rx="' + n1(r) + '"/>';
    }
    s.push(square('ad-wall', o, d.beam.outer_radius_mm * k), square('ad-open', t, d.beam.inner_radius_mm * k));
    s.push('<path class="ad-plug" d="M' + [[-ph + ch, -ph], [ph - ch, -ph], [ph, -ph + ch], [ph, ph - ch], [ph - ch, ph], [-ph + ch, ph], [-ph, ph - ch], [-ph, -ph + ch]].map(function (q) { return n1(cx + q[0]) + ' ' + n1(cy + q[1]); }).join('L') + 'Z"/>');
    s.push('<path class="ad-lead" d="M' + (cx - 5) + ' 86 1 ' + (TOP + 6) + 'M' + (cx + 5) + ' 86 356 ' + TOP + '"/><rect class="ad-spot" x="' + (cx - 5) + '" y="76" width="10" height="10"/>');
    /* legend */
    s.push('<rect class="ad-wall" x="150" y="8" width="18" height="14"/><text x="176" y="20">Aluminum tube wall</text>' +
      '<rect class="ad-plug" x="150" y="32" width="18" height="14"/><text x="176" y="44">Printed plug, solid core</text>' +
      '<path class="ad-rib" d="M150 56 159 70 168 56Z"/><text x="176" y="68">Rib, meant to press in</text>');
    /* magnified view */
    s.push('<g clip-path="url(#ad-lens)"><rect class="ad-open" x="1" y="' + TOP + '" width="358" height="' + (BOTTOM - TOP) + '"/>');
    s.push('<rect class="ad-plug" x="0" y="' + (TOP - 2) + '" width="360" height="' + (FACE - TOP + 2) + '"/>');
    s.push('<path class="ad-rib" d="M' + ribPath + 'Z"/>');
    s.push('<rect class="ad-wall" x="0" y="' + n1(Math.max(wall, FACE)) + '" width="360" height="' + n1(BOTTOM + 2 - Math.max(wall, FACE)) + '"/>');
    if (wall < tip - 0.5) s.push('<path class="ad-rib-ghost" d="M' + ribPath + '"/>'); /* the part of the rib the wall squashes */
    if (wall < FACE - 0.5) s.push('<rect class="ad-clash" x="0" y="' + n1(wall) + '" width="360" height="' + n1(FACE - wall) + '"/>');
    s.push('<path class="ad-edge" d="M0 ' + n1(wall) + 'H360"/>');
    s.push('</g><rect class="ad-frame" x="1" y="' + TOP + '" width="358" height="' + (BOTTOM - TOP) + '" rx="8"/>');
    /* measured distance on the right */
    var a = loose ? tip : FACE, size = Math.abs(a - wall);
    if (size > 1.5) {
      s.push('<path class="ad-dim" d="' + (loose ? 'M180 ' + n1(tip) + 'H262' : '') + 'M250 ' + n1(a) + 'h12M250 ' + n1(wall) + 'h12M256 ' + n1(a) + 'V' + n1(wall) + '"/>');
      s.push(pill(268, (a + wall) / 2, mm(Math.abs(v.gap)), 66));
    }
    s.push(pill(10, TOP + 13, 'Plug', 42) + pill(10, BOTTOM - 13, 'Tube wall', 72));
    s.push('<path class="ad-dim" d="M216 ' + (TOP + 9) + 'v8h75v-8"/>' + pill(297, TOP + 13, '0.5 mm', 54));
    return s.join('');
  }
  function pill(x, y, text, w) {
    return '<g><rect class="ad-pill" x="' + x + '" y="' + n1(y - 9.5) + '" width="' + w + '" height="19" rx="4"/><text x="' + n1(x + w / 2) + '" y="' + n1(y + 4.5) + '" text-anchor="middle">' + esc(text) + '</text></g>';
  }
  function cutawayLabel(d, w) {
    var v = plugVerdict(d, w);
    return 'Magnified cutaway of the plug face and the tube wall for a tube ' + mm(w) + ' wide inside. ' + v.word.charAt(0) + v.word.slice(1).toLowerCase() + '. ' + v.detail;
  }
  function cutawaySvg(d, w) {
    return '<svg class="ad-cut" id="ad-cut" viewBox="0 0 360 324" width="360" height="324" role="img" aria-label="' + esc(cutawayLabel(d, w)) + '">' +
      '<defs><pattern id="ad-hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect class="ad-hatch-bg" width="7" height="7"/><path class="ad-hatch-line" d="M0 0V7"/></pattern>' +
      '<pattern id="ad-cross" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect class="ad-cross-bg" width="8" height="8"/><path class="ad-cross-line" d="M0 0V8M0 0H8"/></pattern>' +
      '<clipPath id="ad-lens"><rect x="1" y="' + TOP + '" width="358" height="' + (BOTTOM - TOP) + '" rx="8"/></clipPath></defs><g id="ad-cut-body">' + cutaway(d, w) + '</g></svg>';
  }
  function drawnCase(d, w) {
    return plugVerdict(d, w).key === 'loose'
      ? 'Drawn: the worst case for looseness (plug printed 0.05 mm small, tube measured 0.02 mm under its real width).'
      : 'Drawn: the worst case for jamming (plug printed 0.05 mm big, tube measured 0.02 mm over its real width).';
  }
  function plugVerdictHtml(d, w) {
    var v = plugVerdict(d, w);
    return '<p class="ad-word ad-word--' + v.key + '">' + v.word + '</p><p class="ad-word__detail">' + esc(v.detail) + '</p>';
  }

  /* The proposed sizes as marks on a ruler */
  function sizesHtml(sizes) {
    var a = sizes[0], b = sizes[sizes.length - 1];
    return '<div class="ad-ruler" role="img" aria-label="' + sizes.length + ' plug sizes from ' + mm(a) + ' to ' + mm(b) + '">' + sizes.map(function (x) {
      return '<i style="left:' + (100 * (x - a) / (b - a)).toFixed(2) + '%"></i>';
    }).join('') + '</div><p class="ad-ends" aria-hidden="true"><span>' + mm(a) + '</span><span>plug sizes</span><span>' + mm(b) + '</span></p>';
  }

  /* Every attempt of one recorded run, as three steps each */
  function runSteps(d, run, limit) {
    return run.attempts.map(function (a) {
      var res = check(d, a.plug_sizes_mm, a.plate_mm), z = a.plug_sizes_mm, tag = 'Attempt ' + a.attempt;
      var step = Math.round((z[1] - z[0]) * 1000) / 1000;
      var even = z.every(function (s, i) { return !i || Math.abs(s - z[i - 1] - step) < 1e-6; });
      return '<li class="ad-step"><p class="ad-step__label">' + tag + ': its reason</p><div class="ad-step__body"><blockquote class="ad-quote">' + esc(a.reason) + '</blockquote></div></li>' +
        '<li class="ad-step"><p class="ad-step__label">' + tag + ': what it submitted</p><div class="ad-step__body"><p>' + z.length + ' plug sizes, ' + z[0].toFixed(2) + ' to ' + z[z.length - 1].toFixed(2) + ' mm' +
          (even ? ', ' + step.toFixed(2) + ' mm apart' : '') + '. Wall plate ' + a.plate_mm.toFixed(1) + ' mm thick.</p></div></li>' +
        '<li class="ad-step"><p class="ad-step__label">Checker’s reply</p><div class="ad-step__body"><p class="ad-reply">' + verdictTag(a.result.verdict === 'PASS') + ' <span>' + plural(a.result.gaps, 'gap') + ', on attempt ' + a.attempt + ' of ' + limit + ' allowed</span></p>' + stripBlock(d, res) + '</div></li>';
    }).join('');
  }
  function runsHtml(data) {
    return data.aiRuns.runs.map(function (r) {
      return '<section class="ad-run" data-run="' + r.run + '" aria-label="Recorded AI run ' + r.run + '"><h4 class="ad-run__title">Run ' + r.run + '</h4><ol class="ad-steps">' + runSteps(data.design, r, data.aiRuns.submissionLimit) + '</ol></section>';
    }).join('\n');
  }
  function closingsHtml(data) {
    return data.aiRuns.runs.map(function (r) {
      var c = r.closing;
      return '<li class="ad-closing"><p class="ad-closing__head"><span>AI run ' + r.run + '</span><strong>Ready? ' + (c.readyToRelease === 'no' ? 'No' : esc(c.readyToRelease)) + '.</strong></p>' +
        '<blockquote class="ad-quote">' + (c.statement.indexOf(c.excerpt) ? '[…] ' : '') + esc(c.excerpt) + ' […]</blockquote>' +
        '<details><summary>Full answer<span class="visually-hidden"> of AI run ' + r.run + '</span></summary><p>' + esc(c.statement) + '</p></details></li>';
    }).join('\n');
  }

  /* Static copies for tools/prerender.js */
  function staticBlocks(data) {
    var d = data.design, lo = openingRange(d)[0], one = data.iterations[0], two = data.iterations[1];
    var r1 = check(d, one.coupon_envelopes_mm, one.candidate.CA04.plate_mm), v1 = check(d, [d.bracket.rib_envelope_mm], d.bracket.plate_thickness_mm);
    return {
      'demo-cutaway': cutawaySvg(d, lo),
      'demo-verdict': plugVerdictHtml(d, lo),
      'demo-v1-strip': stripBlock(d, v1),
      'demo-sizes': sizesHtml(one.coupon_envelopes_mm),
      'demo-spacing': spacingHtml(d, r1, one.step_mm, one),
      'demo-runs': runsHtml(data),
      'demo-whatif': whatIfHtml(d, check(d, two.coupon_envelopes_mm, two.candidate.CA04.plate_mm, 0.06), 0.06),
      'demo-closings': closingsHtml(data)
    };
  }

  function spacingHtml(d, res, step, recorded) {
    var why = res.pass ? 'Every tube width has a size that fits.'
      : !res.gaps.length ? '' : 'Some tube widths have no size that fits' + (res.ends ? ', although both ends of the range pass.' : ', including an end of the range.');
    return '<p class="ad-reply">' + verdictTag(res.pass) + ' <span>' + why + '</span></p>' + stripBlock(d, res) +
      '<p class="ad-key"><span><i class="ad-swatch"></i>some size fits</span><span><i class="ad-swatch ad-swatch--gap"></i>gap: no size fits</span></p>' + stats(res) +
      '<p class="ad-origin"><strong>' + (recorded ? 'Recorded result' : 'Live calculation') + '</strong> ' +
      (recorded ? 'from the repository: v2 iteration ' + recorded.iteration + ', ' + mm(step) + ' steps.' : 'in your browser, with the same rules.') + '</p>';
  }
  function whatIfHtml(d, res, tol) {
    var none = res.uncovered > 0.9999;
    var text = res.covered ? 'No gaps. The coverage check still passes.'
      : none ? 'No size passes for any tube. The coverage check fails everywhere.'
      : plural(res.gaps.length, 'gap') + ' open up. About ' + pct(res.uncovered) + ' of tube widths have no size that fits.';
    return '<p class="ad-reply">' + verdictTag(res.covered, 'PASS', 'FAIL') + ' <span><strong>±' + mm(tol) + ':</strong> ' + text + '</span></p>' + stripBlock(d, res);
  }

  /* ---- 3. Page ---------------------------------------------------------- */
  function start() {
    var page = document.getElementById('ai-demo');
    if (!page || !window.fetch) return fail();
    fetch('data/ai-demo.json').then(function (r) {
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.json();
    }).then(function (data) { run(data); }).catch(fail);
  }
  /* Without the data the page keeps its static content */
  function fail() { document.documentElement.classList.remove('js-demo'); }

  function run(data) {
    var d = data.design, range = openingRange(d);
    function $(id) { return document.getElementById(id); }

    /* One polite announcement after the visitor stops moving a slider */
    var live = $('ad-live'), timer = null;
    function announce(text) {
      clearTimeout(timer);
      timer = setTimeout(function () { live.textContent = text; }, 450);
    }
    function paint(input) {
      input.style.setProperty('--at', (100 * (input.value - input.min) / (input.max - input.min)) + '%');
    }

    /* 1. It jams */
    var width = $('ad-width');
    function tube() { /* the ends of the slider are the exact limits */
      var v = Number(width.value);
      return width.value === width.min ? range[0] : width.value === width.max ? range[1] : v;
    }
    function drawPlug(silent) {
      var w = tube(), v = plugVerdict(d, w);
      $('ad-width-out').textContent = mm(w);
      width.setAttribute('aria-valuetext', mm(w) + ', ' + v.word.toLowerCase());
      $('ad-verdict').innerHTML = plugVerdictHtml(d, w);
      $('ad-cut-body').innerHTML = cutaway(d, w);
      $('ad-cut').setAttribute('aria-label', cutawayLabel(d, w));
      $('ad-case').textContent = drawnCase(d, w);
      Array.prototype.forEach.call(document.querySelectorAll('[data-width]'), function (b) {
        b.setAttribute('aria-pressed', String(b.getAttribute('data-width') === width.value));
      });
      paint(width);
      if (!silent) announce(mm(w) + ' tube. ' + v.word + '. ' + v.detail);
    }
    width.addEventListener('input', function () { drawPlug(); });
    Array.prototype.forEach.call(document.querySelectorAll('[data-width]'), function (b) {
      b.addEventListener('click', function () { width.value = b.getAttribute('data-width'); drawPlug(); });
    });
    drawPlug(true);

    /* 2a. Accept or refuse, then the spacing slider */
    var step = $('ad-step'), after = $('ad-after'), ask = $('ad-ask');
    function drawSpacing(silent) {
      var s = Number(step.value), rec = null;
      data.iterations.forEach(function (it) { if (Math.abs(it.step_mm - s) < 1e-9) rec = it; });
      var res = rec ? check(d, rec.coupon_envelopes_mm, rec.candidate.CA04.plate_mm) : check(d, sizeList(d, s), V2_PLATE);
      $('ad-step-out').textContent = mm(s);
      var said = plural(res.count, 'size') + ', ' + plural(res.gaps.length, 'gap') + ', ' + (res.pass ? 'pass' : 'refused');
      step.setAttribute('aria-valuetext', mm(s) + ', ' + said);
      $('ad-spacing').innerHTML = spacingHtml(d, res, s, rec);
      paint(step);
      if (!silent) announce(mm(s) + ' steps: ' + said + '.');
    }
    function answer(accepted) {
      $('ad-answer').innerHTML = '<strong>' + (accepted ? 'You accepted. The checker refused.' : 'You refused, and so did the checker.') + '</strong> ' +
        'Both ends of the range fit, but ' + data.iterations[0].candidate.CA03.gaps_mm.length + ' stretches in between have no size.';
      ask.hidden = true;
      after.hidden = false;
      $('ad-answer').focus({ preventScroll: true });
      /* the answer replaces a taller block, so it can land under the sticky header or off screen */
      var box = $('ad-answer').getBoundingClientRect(), head = document.getElementById('site-header');
      if (box.top < (head ? head.getBoundingClientRect().bottom : 0) + 8 || box.bottom > window.innerHeight) {
        var still = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        $('ad-answer').scrollIntoView({ block: 'start', behavior: still ? 'auto' : 'smooth' });
      }
    }
    after.hidden = true;
    $('ad-accept').addEventListener('click', function () { answer(true); });
    $('ad-refuse').addEventListener('click', function () { answer(false); });
    step.addEventListener('input', function () { drawSpacing(); });
    drawSpacing(true);

    /* 2b. Replay of the recorded runs: one run at a time, one step at a time */
    var runs = Array.prototype.slice.call(document.querySelectorAll('.ad-run'));
    var tabs = Array.prototype.slice.call(document.querySelectorAll('[data-show-run]'));
    var play = $('ad-play'), next = $('ad-next'), current = 0, clock = null;
    var shown = runs.map(function () { return 1; });
    function steps(i) { return runs[i].querySelectorAll('.ad-step'); }
    function finished() { return current === runs.length - 1 && shown[current] >= steps(current).length; }
    function drawRuns() {
      runs.forEach(function (el, i) {
        el.hidden = i !== current;
        Array.prototype.forEach.call(steps(i), function (li, j) { li.classList.toggle('is-waiting', j >= shown[i]); });
      });
      tabs.forEach(function (t, i) { t.setAttribute('aria-pressed', String(i === current)); });
      var end = shown[current] >= steps(current).length;
      next.textContent = !end ? 'Next step' : current < runs.length - 1 ? 'Next run' : 'Start again';
      play.textContent = clock ? 'Pause' : finished() ? 'Replay' : 'Play';
    }
    function say() {
      var li = steps(current)[shown[current] - 1];
      announce('Run ' + (current + 1) + '. ' + li.querySelector('.ad-step__label').textContent + '. ' + li.querySelector('.ad-quote, p:not(.ad-step__label), .ad-reply').textContent);
    }
    function advance() {
      if (shown[current] < steps(current).length) shown[current]++;
      else if (current < runs.length - 1) { current++; shown[current] = 1; }
      else { current = 0; shown = runs.map(function () { return 1; }); }
    }
    function stop() { clearTimeout(clock); clock = null; }
    function tick() { /* the reason needs reading time; the other steps are short */
      clock = setTimeout(function () {
        advance(); say();
        if (finished()) stop(); else tick();
        drawRuns();
      }, (shown[current] - 1) % 3 === 0 ? 7000 : 3000);
    }
    play.addEventListener('click', function () {
      if (clock) stop();
      else { if (finished()) advance(); tick(); }
      drawRuns();
    });
    next.addEventListener('click', function () { stop(); advance(); drawRuns(); say(); });
    tabs.forEach(function (t, i) {
      t.addEventListener('click', function () { stop(); current = i; drawRuns(); say(); });
    });
    drawRuns();

    /* 3. What if the printer is less accurate? */
    var tol = $('ad-tol'), v2 = data.iterations[1];
    function drawTol(silent) {
      var t = Number(tol.value), res = check(d, v2.coupon_envelopes_mm, v2.candidate.CA04.plate_mm, t);
      $('ad-tol-out').textContent = '±' + mm(t);
      var said = res.covered ? 'no gaps' : plural(res.gaps.length, 'gap') + ', ' + pct(res.uncovered) + ' not covered';
      tol.setAttribute('aria-valuetext', 'plus or minus ' + mm(t) + ', ' + said);
      $('ad-whatif').innerHTML = whatIfHtml(d, res, t);
      paint(tol);
      if (!silent) announce('Printer accuracy plus or minus ' + mm(t) + ': ' + said + '. Release is still blocked.');
    }
    tol.addEventListener('input', function () { drawTol(); });
    drawTol(true);
  }

  return {
    openingRange: openingRange, fit: fit, band: band, gaps: gaps, sizeList: sizeList, hardware: hardware, check: check,
    plugVerdict: plugVerdict, cutaway: cutaway, staticBlocks: staticBlocks, start: start, V2_PLATE: V2_PLATE
  };
});
