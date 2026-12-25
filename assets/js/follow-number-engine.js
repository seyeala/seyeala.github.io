/* ==========================================================================
   Follow the Number engine (ai-demo.html): no page access, also runs in Node.
   Data: data/follow-number.json. Demo only. Not financial advice.

   1. Inputs     inputsOf(data, scenario), whatIf(data, scenario, changes)
   2. Valuation  value(inputs, dates), valueAgain(inputs, dates), bridge(result)
   3. Breakdown  breakdown(data, scenario, changes) -> { root, nodes, trail(id) }
   4. Matching   findMatches(data, options), solve(data, scenario, changes, knob, target)
   5. Checks     audit(data, version), check(data, scenario, changes)
   6. Tools      simulate(data, { tool, args })
   7. Words      format(value, unit)

   Percentages are fractions (0.085 is 8.5%). Money is in USD millions.
   ========================================================================== */
(function (root, factory) {
  'use strict';
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.FollowNumberEngine = factory();
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  var EPS = 1e-9;
  function byId(list, id) { return list.filter(function (x) { return x.id === id; })[0]; }
  function need(list, id, what) {
    var x = byId(list, id);
    if (!x) throw new Error('unknown ' + what + ' ' + id);
    return x;
  }
  function own(o, k) { return Object.prototype.hasOwnProperty.call(o, k); }
  function copy(x) { return JSON.parse(JSON.stringify(x)); }
  function same(a, b) { return Math.abs(a - b) < EPS; }
  function sum(list) { return list.reduce(function (a, b) { return a + b; }, 0); }
  function tidy(x) { return Number(x.toFixed(10)); }

  /* Whole days since 1970. NaN for anything that is not a real date. */
  function day(text) {
    var m = /^(\d{4})-(\d\d)-(\d\d)$/.exec(String(text));
    if (!m) return NaN;
    var d = Date.UTC(+m[1], m[2] - 1, +m[3]);
    return new Date(d).toISOString().slice(0, 10) === m[0] ? d / 864e5 : NaN;
  }

  /* ---- 7. Words ------------------------------------------------------------ */
  function commas(text) { return text.replace(/\B(?=(\d{3})+(?!\d))/g, ','); }
  function fixed(x, places) {
    var parts = Math.abs(x).toFixed(places).split('.');
    return commas(parts[0]) + (parts[1] ? '.' + parts[1] : '');
  }
  /* 'usd_share' $87.35 | 'usd_m' $39,745 million | 'shares_m' 455 million | 'pct' 8.5% |
     'points' +0.5 points | 'factor' 0.940 | 'years' 0.76 years */
  function format(x, unit) {
    if (typeof x !== 'number' || !isFinite(x)) return 'no value';
    var sign = x < 0 ? '-' : '';
    if (unit === 'usd_share') return (Math.abs(x) < 0.005 ? '' : sign) + '$' + fixed(x, 2);
    if (unit === 'usd_m') return (Math.abs(x) < 0.5 ? '' : sign) + '$' + fixed(x, 0) + ' million';
    if (unit === 'shares_m') return sign + fixed(x, 1).replace(/\.0$/, '') + ' million';
    if (unit === 'pct') return sign + trim(fixed(x * 100, 2)) + '%';
    if (unit === 'points') return (x > EPS ? '+' : x < -EPS ? '-' : '') + trim(fixed(x * 100, 2)) + (same(Math.abs(x), 0.01) ? ' point' : ' points');
    if (unit === 'factor') return sign + fixed(x, 3);
    if (unit === 'years') return sign + fixed(x, 2) + ' years';
    throw new Error('unknown unit ' + unit);
  }
  function trim(text) { return text.replace(/(\.\d*?)0+$/, '$1').replace(/\.$/, ''); }

  /* ---- 1. Inputs ----------------------------------------------------------- */
  function inputsOf(data, scenario) { return copy(need(data.scenarios, scenario, 'scenario').inputs); }

  /* What a slider shows for the saved scenario. The growth slider is a shift, so it starts at 0. */
  function knobsOf(data, scenario) {
    var saved = inputsOf(data, scenario);
    return data.knobs.map(function (k) {
      return { id: k.id, label: k.label, plain: k.plain, unit: k.unit, kind: k.kind, min: k.min, max: k.max, step: k.step, saved: k.kind === 'shift' ? 0 : saved[k.id] };
    });
  }

  /* changes: { growth: shift, marginEnd, wacc, terminalGrowth, reserve }. Out of range is moved to the limit
     and reported in notes. A value equal to the saved one is no change. The saved data are never touched. */
  function whatIf(data, scenario, changes) {
    var inputs = inputsOf(data, scenario), knobs = knobsOf(data, scenario), kept = {}, notes = [];
    changes = changes || {};
    Object.keys(changes).forEach(function (id) {
      var k = need(knobs, id, 'slider'), x = changes[id];
      if (typeof x !== 'number' || !isFinite(x)) throw new Error('not a number: ' + id);
      var v = Math.min(k.max, Math.max(k.min, x));
      if (!same(v, x)) notes.push(k.label + ' was moved to its limit, ' + format(v, k.unit) + '.');
      if (same(v, k.saved)) return;
      kept[id] = v;
      if (k.kind === 'shift') inputs[id] = inputs[id].map(function (g) { return tidy(g + v); });
      else inputs[id] = v;
    });
    return { scenario: scenario, inputs: inputs, changes: kept, changed: Object.keys(kept), isWhatIf: Object.keys(kept).length > 0, notes: notes, problem: problemWith(inputs, data.min_gap) };
  }

  /* null, or why these inputs have no meaningful answer. minGap is this demo's own safety distance. */
  function problemWith(i, minGap) {
    if (!(i.wacc > i.terminalGrowth + EPS)) return { id: 'gap', text: 'The discount rate must be higher than long-run growth. Otherwise the value after year ten would have no end, and there is no answer.' };
    if (minGap && i.wacc - i.terminalGrowth < minGap - EPS) return { id: 'close', text: 'The discount rate and long-run growth are too close. The answer would jump at the smallest change. This demo keeps them at least ' + format(minGap, 'points').slice(1) + ' apart.' };
    if (!(i.roic > 0 && i.terminalRoic > 0 && i.shares > 0)) return { id: 'positive', text: 'The returns and the number of shares must be above zero.' };
    return null;
  }

  /* ---- 2. Valuation -------------------------------------------------------- */
  /* The payments are dated in the middle of each year. The value after year ten is dated at the end of year ten. */
  function timeline(dates) {
    var start = day(dates.valuation), first = +dates.first_payment.slice(0, 4), rows = [];
    for (var n = 1; n <= dates.years; n++) {
      var date = (first + n - 1) + dates.first_payment.slice(4);
      rows.push({ n: n, year: first + n - 1, date: date, years: (day(date) - start) / dates.days_per_year });
    }
    return { rows: rows, end: { date: dates.terminal, years: (day(dates.terminal) - start) / dates.days_per_year } };
  }

  function value(i, dates) {
    var problem = problemWith(i);
    if (problem) throw new Error(problem.text);
    var time = timeline(dates), revenue = i.revenue, count = time.rows.length;
    if (i.growth.length !== count) throw new Error('need ' + count + ' growth rates');
    var rows = time.rows.map(function (t, k) {
      var r = { n: t.n, year: t.year, date: t.date, years: t.years, growth: i.growth[k] };
      r.revenue = revenue = revenue * (1 + r.growth);
      r.margin = i.marginStart + (i.marginEnd - i.marginStart) * t.n / count;
      r.nopat = r.revenue * r.margin * (1 - i.tax);
      r.reinvest = r.nopat * r.growth / i.roic;
      r.fcf = r.nopat - r.reinvest;
      r.factor = 1 / Math.pow(1 + i.wacc, r.years);
      r.pv = r.fcf * r.factor;
      return r;
    });
    var end = { date: time.end.date, years: time.end.years };
    end.nopat = rows[count - 1].nopat * (1 + i.terminalGrowth);
    end.reinvest = end.nopat * i.terminalGrowth / i.terminalRoic;
    end.fcf = end.nopat - end.reinvest;
    end.value = end.fcf / (i.wacc - i.terminalGrowth);
    end.factor = 1 / Math.pow(1 + i.wacc, end.years);
    end.pv = end.value * end.factor;
    var flows = sum(rows.map(function (r) { return r.pv; })), operating = flows + end.pv;
    var equity = operating + i.cash - i.debt - i.reserve;
    return { rows: rows, terminal: end, flowsPv: flows, operating: operating, cash: i.cash, debt: i.debt, reserve: i.reserve, equity: equity, shares: i.shares, perShare: equity / i.shares, terminalShare: end.pv / operating };
  }

  /* The same answer by another route: start from the last date and walk back to today. */
  function valueAgain(i, dates) {
    var count = dates.years, first = +dates.first_payment.slice(0, 4);
    var keep = (1 - i.tax) * i.revenue, step = (i.marginEnd - i.marginStart) / count;
    function profit(n) { return i.growth.slice(0, n).reduce(function (a, g) { return a * (1 + g); }, keep) * (i.marginStart + step * n); }
    function back(worth, from, to) { return worth * Math.exp(-Math.log(1 + i.wacc) * (from - to) / dates.days_per_year); }
    var at = day(dates.terminal);
    var worth = profit(count) * (1 + i.terminalGrowth) * (1 - i.terminalGrowth / i.terminalRoic) / (i.wacc - i.terminalGrowth);
    for (var n = count; n >= 1; n--) {
      var paid = day((first + n - 1) + dates.first_payment.slice(4));
      worth = back(worth, at, paid) + profit(n) * (1 - i.growth[n - 1] / i.roic);
      at = paid;
    }
    return (back(worth, at, day(dates.valuation)) - (i.debt - i.cash) - i.reserve) / i.shares;
  }

  /* The steps from cash flows to one share. amount is signed; the parts add up to the total. */
  function bridge(r) {
    return [
      { id: 'flows-pv', label: 'Cash of the ten years, today', amount: r.flowsPv },
      { id: 'terminal-pv', label: 'Value after year ten, today', amount: r.terminal.pv },
      { id: 'cash', label: 'Plus cash', amount: r.cash },
      { id: 'debt', label: 'Minus debt', amount: -r.debt },
      { id: 'reserve', label: 'Minus acquisition reserve', amount: -r.reserve },
      { id: 'equity', label: 'Left for the owners', amount: r.equity, total: true }
    ].map(function (x) { x.perShare = x.amount / r.shares; x.total = !!x.total; return x; });
  }

  /* One call for a page: the state, its result (null when there is a problem) and the saved result beside it. */
  function run(data, scenario, changes) {
    var state = whatIf(data, scenario, changes);
    state.result = state.problem ? null : value(state.inputs, data.dates);
    state.saved = value(inputsOf(data, scenario), data.dates);
    state.difference = state.result ? state.result.perShare - state.saved.perShare : null;
    return state;
  }

  /* ---- 3. Breakdown -------------------------------------------------------- */
  /* Node: { id, label, value, unit, text, formula, plain, op, children, tag, source, saved?, compare?, year? }.
     formula is null and op is null on a leaf. Parts used twice are the same object, so nodes[id] is unique. */
  function breakdown(data, scenario, changes) {
    var state = whatIf(data, scenario, changes);
    if (state.problem) throw new Error(state.problem.text);
    var i = state.inputs, was = inputsOf(data, scenario), r = value(i, data.dates), nodes = {};
    function add(id, label, x, unit, op, formula, plain, children) {
      return (nodes[id] = { id: id, label: label, value: x, unit: unit, text: format(x, unit), formula: formula, plain: plain, op: op, children: children, tag: op ? 'computed' : null, source: null });
    }
    function factNode(id) {
      if (nodes[id]) return nodes[id];
      var f = need(data.facts, id, 'fact'), node = add(id, f.label, f.value, f.unit, null, null, f.source === 'filing' ? data.tags.filing.plain : data.tags.guidance.plain, []);
      node.tag = f.source === 'filing' ? 'filing' : 'guidance';
      node.source = f.source;
      return node;
    }
    /* An input. It keeps its tag even when it is a sum of two reported numbers. */
    function input(id, n) {
      var key = n ? id + '-' + n : id;
      if (nodes[key]) return nodes[key];
      var d = need(data.inputs, id, 'input'), x = n ? i[id][n - 1] : i[id], before = n ? was[id][n - 1] : was[id];
      var facts = d.facts ? d.facts[scenario].map(factNode) : [], many = facts.length > 1;
      var words = !many ? null : d.combine === 'average' ? 'the middle of the two ends' : facts.map(function (f) { return f.label.toLowerCase(); }).join(' plus ');
      var node = add(key, n ? 'Growth in year ' + n : d.label, x, d.unit, facts.length ? (many ? d.combine : 'same') : null, words || (facts.length ? 'taken as it is' : null), d.plain, facts);
      node.tag = d.tag;
      node.source = d.source;
      if (!same(x, before)) { node.tag = 'whatif'; node.source = null; node.saved = before; node.savedText = format(before, d.unit); node.savedTag = d.tag; }
      if (d.compare) { var c = need(data.facts, d.compare, 'fact'); node.compare = { id: c.id, label: c.label, value: c.value, text: format(c.value, c.unit), tag: 'filing', source: c.source }; }
      return node;
    }
    function wait(id, label, years, date) {
      var node = add(id, label, years, 'years', null, null, 'Time from ' + data.dates.valuation + ' to ' + date + '. Each year is treated as if its cash arrives in the middle of the year; the value after year ten is dated at the end of year ten.', []);
      node.tag = 'judgment'; node.source = 'analyst'; node.date = date;
      return node;
    }
    var FACTOR = 'What one dollar received then is worth today.';
    var pvs = r.rows.map(function (x) {
      var n = x.n, y = ' in ' + x.year;
      var revenue = add('revenue-' + n, 'Revenue' + y, x.revenue, 'usd_m', 'grow', (n === 1 ? 'starting revenue' : 'revenue of the year before') + ' x (1 + growth)', 'Sales of that year.', [n === 1 ? input('revenue') : nodes['revenue-' + (n - 1)], input('growth', n)]);
      var margin = add('margin-' + n, 'Operating margin' + y, x.margin, 'pct', 'line', 'a straight line from the starting to the final margin, step ' + n + ' of ' + r.rows.length, 'The part of each sales dollar left after running costs, before tax.', [input('marginStart'), input('marginEnd')]);
      margin.step = n / r.rows.length;
      var nopat = add('nopat-' + n, 'Profit after tax' + y, x.nopat, 'usd_m', 'profit', 'revenue x margin x (1 - tax rate)', 'What the business earns after tax, before any interest.', [revenue, margin, input('tax')]);
      var reinvest = add('reinvest-' + n, 'Put back into the business' + y, x.reinvest, 'usd_m', 'reinvest', 'profit after tax x growth / return on new investment', 'Growth is not free. This is what it costs that year.', [nopat, input('growth', n), input('roic')]);
      var fcf = add('fcf-' + n, 'Free cash flow' + y, x.fcf, 'usd_m', 'minus', 'profit after tax - money put back into the business', 'Free cash flow: cash left after running the business and paying for growth.', [nopat, reinvest]);
      var factor = add('factor-' + n, 'Worth today of one dollar' + y, x.factor, 'factor', 'discount', '1 / (1 + discount rate) ^ years of waiting', FACTOR, [input('wacc'), wait('years-' + n, 'Years of waiting to mid-' + x.year, x.years, x.date)]);
      var pv = add('pv-' + n, 'Cash of ' + x.year + ', today', x.pv, 'usd_m', 'times', 'free cash flow x worth today of one dollar', 'Present value: the same cash, marked down for the wait.', [fcf, factor]);
      [revenue, margin, nopat, reinvest, fcf, factor, pv].forEach(function (z) { z.year = x.year; });
      return pv;
    });
    var t = r.terminal, last = r.rows.length;
    var flows = add('flows-pv', 'Cash of the ten years, today', r.flowsPv, 'usd_m', 'sum', 'the ten yearly amounts added up', 'What the cash of the next ten years is worth today.', pvs);
    var tNopat = add('terminal-nopat', 'Profit after tax in the year after', t.nopat, 'usd_m', 'grow', 'profit after tax of year ten x (1 + long-run growth)', 'The first year after the ten.', [nodes['nopat-' + last], input('terminalGrowth')]);
    var tReinvest = add('terminal-reinvest', 'Put back into the business in the year after', t.reinvest, 'usd_m', 'reinvest', 'profit after tax x long-run growth / long-run return', 'What steady growth costs.', [tNopat, input('terminalGrowth'), input('terminalRoic')]);
    var tFcf = add('terminal-fcf', 'Free cash flow in the year after', t.fcf, 'usd_m', 'minus', 'profit after tax - money put back into the business', 'Cash left in the first year after the ten.', [tNopat, tReinvest]);
    var tValue = add('terminal', 'Value after year ten', t.value, 'usd_m', 'forever', 'free cash flow / (discount rate - long-run growth)', 'Terminal value: all the years after year ten, in one number, seen from the end of year ten.', [tFcf, input('wacc'), input('terminalGrowth')]);
    var tFactor = add('factor-end', 'Worth today of one dollar at the end of year ten', t.factor, 'factor', 'discount', '1 / (1 + discount rate) ^ years of waiting', FACTOR, [input('wacc'), wait('years-end', 'Years of waiting to the end of year ten', t.years, t.date)]);
    var tPv = add('terminal-pv', 'Value after year ten, today', t.pv, 'usd_m', 'times', 'value after year ten x worth today of one dollar', 'The same value, marked down for the wait.', [tValue, tFactor]);
    var operating = add('operating', 'Value of the business', r.operating, 'usd_m', 'sum', 'cash of the ten years, today + value after year ten, today', 'What the running business is worth today in this model.', [flows, tPv]);
    var equity = add('equity', 'Value left for the owners', r.equity, 'usd_m', 'equity', 'value of the business + cash - debt - acquisition reserve', 'Equity: what is left for the shareholders.', [operating, input('cash'), input('debt'), input('reserve')]);
    var top = add('per-share', data.disclaimer.result_name, r.perShare, 'usd_share', 'divide', 'value left for the owners / number of shares', data.disclaimer.meaning, [equity, input('shares')]);
    return {
      root: top, nodes: nodes, scenario: scenario, changed: state.changed, isWhatIf: state.isWhatIf, result: r,
      /* Nodes from the top to this one by the shortest way; null for an unknown id. */
      trail: function (id) {
        if (!own(nodes, id)) return null;
        var queue = [[top]], seen = {};
        while (queue.length) {
          var way = queue.shift(), node = way[way.length - 1];
          if (node.id === id) return way;
          node.children.forEach(function (c) { if (!seen[c.id]) { seen[c.id] = true; queue.push(way.concat(c)); } });
        }
        return null;
      }
    };
  }

  /* ---- 4. Matching --------------------------------------------------------- */
  function average(list) { return sum(list) / list.length; }
  function grid(from, to, step) {
    var out = [];
    for (var k = Math.ceil(from / step - 1e-6); k * step <= to + step * 1e-6; k++) out.push(tidy(k * step));
    return out;
  }
  function target(data) { return Math.round(need(data.versions, 'v0.3.0', 'version').values.base * 100) / 100; }

  /* Every slider value on its step, from the Low to the High scenario (growth: the ten-year average
     stays between them), and never past the slider's own limits. */
  function ranges(data) {
    var low = inputsOf(data, 'low'), base = inputsOf(data, 'base'), high = inputsOf(data, 'high'), out = {};
    data.knobs.forEach(function (k) {
      var a = low[k.id], b = high[k.id], step = k.id === 'reserve' ? data.match.reserve_step : k.step;
      if (k.kind === 'shift') { a = average(a) - average(base[k.id]); b = average(b) - average(base[k.id]); }
      out[k.id] = grid(Math.max(k.min, Math.min(a, b)), Math.min(k.max, Math.max(a, b)), step);
    });
    return out;
  }

  /* Tries every combination on the grid with the other Base inputs unchanged, and counts those that show the
     target to the cent. Then picks one per story. Same data, same answer: no chance is involved. */
  function findMatches(data, options) {
    var goal = options && options.target !== undefined ? options.target : target(data), at = ranges(data), base = inputsOf(data, 'base'), time = timeline(data.dates);
    if (typeof goal !== 'number' || !isFinite(goal)) throw new Error('not a number: target');
    var count = time.rows.length, tried = 0, hits = [], reserveStep = data.match.reserve_step;
    var factors = at.wacc.map(function (w) { return { flows: time.rows.map(function (t) { return Math.pow(1 + w, -t.years); }), end: Math.pow(1 + w, -time.end.years) }; });
    var rMin = at.reserve[0], rMax = at.reserve[at.reserve.length - 1];
    at.growth.forEach(function (shift) {
      var growth = base.growth.map(function (g) { return g + shift; }), revenue = [], x = base.revenue;
      growth.forEach(function (g) { revenue.push(x *= 1 + g); });
      at.marginEnd.forEach(function (margin) {
        var profit = 0, flows = growth.map(function (g, k) {
          profit = revenue[k] * (base.marginStart + (margin - base.marginStart) * (k + 1) / count) * (1 - base.tax);
          return profit * (1 - g / base.roic);
        });
        at.wacc.forEach(function (w, wi) {
          var f = factors[wi], pv = 0;
          for (var k = 0; k < count; k++) pv += flows[k] * f.flows[k];
          at.terminalGrowth.forEach(function (g) {
            tried += at.reserve.length;
            if (w - g < data.min_gap - EPS) return;
            var before = pv + profit * (1 + g) * (1 - g / base.terminalRoic) / (w - g) * f.end + base.cash - base.debt;
            var reserve = Math.round((before - goal * base.shares) / reserveStep) * reserveStep;
            if (reserve < rMin || reserve > rMax) return;
            if (Math.abs((before - reserve) / base.shares - goal) < 0.005 - 1e-7) hits.push({ growth: shift, marginEnd: margin, wacc: w, terminalGrowth: g, reserve: reserve });
          });
        });
      });
    });
    var used = [];
    /* -1 at the Low-to-High range's lower end, +1 at its upper end, 0 at Base. */
    function place(id, x) {
      var list = at[id], from = id === 'growth' ? 0 : base[id], end = x < from ? list[0] : list[list.length - 1];
      return same(x, from) ? 0 : Math.abs(x - from) / Math.abs(end - from) * (x < from ? -1 : 1);
    }
    var stories = data.match.stories.map(function (s) {
      var best = null, top = -Infinity;
      hits.forEach(function (h) {
        var score = 0, lean = Object.keys(s.lean).length > 0;
        if (used.indexOf(h) !== -1) return;
        data.knobs.forEach(function (k) {
          var z = place(k.id, h[k.id]);
          score += own(s.lean, k.id) ? Math.min(0.8, s.lean[k.id] * z) : -(lean ? 0.3 : 1) * z * z;
        });
        if (score > top + 1e-12) { top = score; best = h; }
      });
      if (!best) return null;
      used.push(best);
      var state = whatIf(data, 'base', best), result = value(state.inputs, data.dates);
      return { id: s.id, name: s.name, plain: s.plain, changes: copy(best), inputs: state.inputs, averageGrowth: average(state.inputs.growth), result: result, perShare: result.perShare, text: format(result.perShare, 'usd_share') };
    }).filter(Boolean);
    return { label: data.match.label, target: goal, tried: tried, found: hits.length, ranges: at, stories: stories };
  }

  /* The value of one slider that gives the target while the others stay, or null if its range holds none.
     If there is more than one, the one nearest to where the slider is now. */
  function solve(data, scenario, changes, knob, goal) {
    var k = need(knobsOf(data, scenario), knob, 'slider'), now = changes && own(changes, knob) ? changes[knob] : k.saved, found = null;
    if (goal === undefined) goal = target(data);
    if (typeof goal !== 'number' || !isFinite(goal)) throw new Error('not a number: target');
    function miss(x) {
      var c = copy(changes || {});
      c[knob] = x;
      var state = whatIf(data, scenario, c);
      return state.problem ? NaN : value(state.inputs, data.dates).perShare - goal;
    }
    function offer(x) { if (found === null || Math.abs(x - now) < Math.abs(found - now)) found = x; }
    var parts = 200, a = k.min, fa = miss(a);
    if (Math.abs(fa) < 1e-9) offer(a);
    for (var n = 1; n <= parts; n++) {
      var b = k.min + (k.max - k.min) * n / parts, fb = miss(b);
      if (Math.abs(fb) < 1e-9) offer(b);
      else if (fa * fb < 0) {
        var lo = a, hi = b, side = fa;
        for (var j = 0; j < 80; j++) { var mid = (lo + hi) / 2, fm = miss(mid); if (fm * side > 0) lo = mid; else hi = mid; }
        offer((lo + hi) / 2);
      }
      a = b; fa = fb;
    }
    return found;
  }

  /* The game: did these sliders reach the target? */
  function game(data, scenario, changes) {
    var state = run(data, scenario, changes), goal = target(data);
    var off = state.result ? state.result.perShare - goal : null;
    return { target: goal, within: data.match.within, perShare: state.result ? state.result.perShare : null, off: off, hit: off !== null && Math.abs(off) <= data.match.within + EPS, problem: state.problem };
  }

  /* ---- 5. Checks ----------------------------------------------------------- */
  /* Checks on one set of inputs. Each really recomputes; none is a stored tick. */
  function checksOn(data, i, saved) {
    var r = null, dates = data.dates, gap = i.wacc > i.terminalGrowth + EPS;
    if (gap) r = value(i, dates);
    function changed(key, by) { var c = copy(i); c[key] += by; return value(c, dates); }
    function flowsSame(a) { return a.rows.every(function (x, k) { return x.fcf === r.rows[k].fcf; }) && a.terminal.fcf === r.terminal.fcf && a.operating === r.operating; }
    function result(id, ok, detail) { return { id: id, ok: !!ok, detail: detail }; }
    var out = [];
    if (r) {
      var again = valueAgain(i, dates), matches = saved === undefined || Math.abs(r.perShare - saved) < 1e-6;
      out.push(result('recalculate', Math.abs(again - r.perShare) < 1e-6 && matches, 'Second path: ' + format(again, 'usd_share') + '. Main path: ' + format(r.perShare, 'usd_share') + '.' + (saved === undefined ? '' : ' Saved: ' + format(saved, 'usd_share') + '.')));
    } else out.push(result('recalculate', false, 'There is no answer to compare.'));
    out.push(result('gap', gap, format(i.wacc, 'pct') + ' against ' + format(i.terminalGrowth, 'pct') + '.'));
    var spent = r ? r.rows.map(function (x) { return x.reinvest; }).concat(r.terminal.reinvest) : [];
    out.push(result('reinvestment', r && spent.every(function (x) { return x >= 0; }), r ? 'Smallest of ' + spent.length + ' amounts: ' + format(Math.min.apply(null, spent), 'usd_m') + '.' : 'There is no answer to check.'));
    var more = r && changed('reserve', 100);
    out.push(result('reserve', r && Math.abs(r.equity - more.equity - 100) < 1e-6 && flowsSame(more), r ? 'Raising the reserve by $100 million lowers the owners\' value by ' + format(r.equity - more.equity, 'usd_m') + ', once.' : 'There is no answer to check.'));
    var a = r && changed('cash', 100), b = r && changed('debt', 100);
    out.push(result('net-debt', r && flowsSame(a) && flowsSame(b) && Math.abs(a.equity - r.equity - 100) < 1e-6 && Math.abs(r.equity - b.equity - 100) < 1e-6, r ? 'Changing cash or debt by $100 million leaves every yearly cash flow as it was.' : 'There is no answer to check.'));
    return out;
  }
  var CHECKS = [
    { id: 'saved', label: 'Every assumption is saved', plain: 'Without them nobody can run the calculation again.' },
    { id: 'recalculate', label: 'A second calculation gives the same answer', plain: 'A separate route: it starts at the end and walks back to today.' },
    { id: 'order', label: 'Low is below Base, and Base is below High', plain: 'If not, the scenarios would make no sense.' },
    { id: 'gap', label: 'The discount rate is higher than long-run growth', plain: 'Otherwise the value after year ten has no end.' },
    { id: 'reinvestment', label: 'Money put back into the business is never below zero', plain: 'Growth must cost something.' },
    { id: 'reserve', label: 'The acquisition reserve is charged once', plain: 'Not zero times and not twice.' },
    { id: 'net-debt', label: 'Cash and debt stay outside the yearly cash flows', plain: 'They are counted once, at the end.' },
    { id: 'half-year', label: 'Half a year is not treated as a full year', plain: 'No input uses the first-half figures from the filing.' }
  ];

  /* A whole version. state: 'pass', 'fail' or 'blocked' (the inputs it needs were not saved). */
  function audit(data, versionId) {
    var version = need(data.versions, versionId, 'version'), names = data.scenarios.map(function (s) { return s.id; });
    if (!version.values) throw new Error('no valuation in ' + versionId);
    var gone = version.missing_inputs || [], total = data.inputs.length;
    var lacking = names.map(function (s) {
      var i = inputsOf(data, s);
      return data.inputs.filter(function (d) { return gone.indexOf(d.id) !== -1 || i[d.id] === undefined || i[d.id] === null; }).length;
    });
    var complete = lacking.every(function (n) { return n === 0; });
    var each = complete ? names.map(function (s) { return checksOn(data, inputsOf(data, s), version.values[s]); }) : null;
    var checks = CHECKS.map(function (c) {
      var out = { id: c.id, label: c.label, plain: c.plain, state: 'blocked', detail: 'Cannot run. The inputs were not saved.', scenarios: [] };
      function settle(ok, detail) { out.state = ok ? 'pass' : 'fail'; out.detail = detail; }
      if (c.id === 'saved') settle(complete, complete ? 'All ' + total + ' kinds of input are present in each of the three scenarios.' : 'Not saved: ' + version.lacks.join(', ').toLowerCase() + '.');
      else if (c.id === 'order') {
        var v = names.map(function (s) {
          var i = complete && inputsOf(data, s);
          return !i ? version.values[s] : problemWith(i) ? NaN : value(i, data.dates).perShare;
        });
        settle(v[0] < v[1] && v[1] < v[2], v.map(function (x) { return format(x, 'usd_share'); }).join(' < ') + (complete ? '.' : '. Only the final values are needed here.'));
      } else if (!complete) { if (c.id === 'half-year') out.detail = 'Cannot run. The calculation was not saved in full.'; return out; }
      else if (c.id === 'half-year') {
        var used = [];
        data.inputs.forEach(function (d) { if (d.facts) names.forEach(function (s) { used = used.concat(d.facts[s]); }); });
        var half = used.filter(function (id) { return need(data.facts, id, 'fact').period === 'half'; });
        settle(half.length === 0, half.length ? 'A first-half figure is used as an input.' : 'The starting revenue is for a full year. None of the first-half figures is an input.');
      } else {
        out.scenarios = each.map(function (list, k) { var x = byId(list, c.id); return { scenario: names[k], ok: x.ok, detail: x.detail }; });
        settle(out.scenarios.every(function (x) { return x.ok; }), out.scenarios.map(function (x) { return need(data.scenarios, x.scenario, 'scenario').name + ': ' + x.detail; }).join(' '));
      }
      return out;
    });
    function count(state) { return checks.filter(function (c) { return c.state === state; }).length; }
    return { version: versionId, checks: checks, passed: count('pass'), failed: count('fail'), blocked: count('blocked'), reproducible: checks.every(function (c) { return c.state === 'pass'; }) };
  }

  /* The checks that make sense for one scenario, also after a visitor changed it. */
  function check(data, scenario, changes) {
    var state = whatIf(data, scenario, changes), version = data.versions[data.versions.length - 1];
    return checksOn(data, state.inputs, state.isWhatIf ? undefined : version.values[scenario]).map(function (x) {
      var c = byId(CHECKS, x.id);
      return { id: x.id, label: c.label, plain: c.plain, state: x.ok ? 'pass' : 'fail', detail: x.detail };
    });
  }

  /* v0.4.1 against v0.3.0. The causes of the change are not known. */
  function compareVersions(data) {
    var a = need(data.versions, 'v0.3.0', 'version').values, b = need(data.versions, 'v0.4.1', 'version').values;
    return data.scenarios.map(function (s) { return { scenario: s.id, name: s.name, before: a[s.id], after: b[s.id], change: b[s.id] - a[s.id], share: b[s.id] / a[s.id] - 1 }; });
  }

  /* ---- 6. Tools ------------------------------------------------------------ */
  /* Every rule is tried in order, and the first that fails refuses. A missing or odd argument also refuses. */
  function simulate(data, request) {
    var args = request.args || {}, tool = byId(data.tools.list, request.tool), checks = [];
    function rule(id, ok, yes, no) { checks.push({ id: id, ok: !!ok, text: ok ? yes : no }); }
    function whole(x) { return typeof x === 'number' && isFinite(x) && x >= 1 && Math.floor(x) === x; }
    rule('registered', tool, 'The tool is in the registry.', 'There is no such tool in the registry.');
    if (tool) {
      rule('no-key', !args.show_key, 'No key or password is asked for.', 'No tool ever shows a key or password.');
      var r = tool.rules, chosen = Array.isArray(args.filings) ? args.filings : null, count = chosen ? chosen.length : args.filings;
      if (r.company) rule('company', /^\d{1,10}$/.test(String(args.company)) && Number(args.company) > 0, 'The company number is valid in form.', 'A company number has 1 to 10 digits. A name is not accepted.');
      if (r.max_filings) rule('filings', whole(count) && count <= r.max_filings && (!r.forms || chosen), 'Filings asked for: ' + count + ', at most ' + r.max_filings + '.', whole(count) && count > r.max_filings ? count + ' filings are too many. The limit is ' + r.max_filings + '.' : 'Choose at least one filing.');
      if (r.forms) {
        var forms = (chosen || []).map(function (f) { return f && f.form; }), odd = forms.filter(function (f) { return r.forms.indexOf(f) === -1; });
        rule('form', forms.length && !odd.length, 'The form is allowed.', 'Only these forms are allowed: ' + r.forms.join(', ') + '.');
      }
      if (r.max_years) {
        var from = day(args.from), to = day(args.to), limit = isNaN(from) ? NaN : Date.UTC(+args.from.slice(0, 4) + r.max_years, args.from.slice(5, 7) - 1, +args.from.slice(8)) / 864e5;
        rule('window', from <= to && to <= limit, 'The date window is at most ' + r.max_years + ' years.', from <= to ? 'The date window is longer than ' + r.max_years + ' years.' : 'The date window is not valid.');
      }
      if (r.cutoff) {
        var cut = day(args.cutoff), filed = (chosen || []).map(function (f) { return day(f && f.filed); });
        rule('cutoff', !isNaN(cut) && filed.length && filed.every(function (d) { return d <= cut; }), 'Every filing is from the cutoff date or before.', isNaN(cut) ? 'A cutoff date is needed.' : 'A filing is later than the cutoff date, ' + args.cutoff + '. It cannot slip in.');
        rule('in-window', filed.length && filed.every(function (d) { return d >= day(args.from) && d <= day(args.to); }), 'Every filing is inside the date window.', 'A filing is outside the date window.');
      }
      if (r.min_wait) rule('wait', args.wait === undefined || args.wait >= r.min_wait, 'Enough time since the last request.', 'Too soon. Wait at least ' + r.min_wait + ' second between requests.');
      if (r.max_mb) rule('size', args.mb === undefined || args.mb <= r.max_mb, 'The answer may be at most ' + r.max_mb + ' MB.', 'The answer is larger than ' + r.max_mb + ' MB.');
      if (r.max_seconds) rule('time', args.seconds === undefined || args.seconds <= r.max_seconds, 'The request may take at most ' + r.max_seconds + ' seconds.', 'The request took longer than ' + r.max_seconds + ' seconds.');
      if (r.series) rule('series', r.series.indexOf(args.series) !== -1, 'The series is on the approved list.', 'This series is not one of the ' + r.series.length + ' approved ones.');
      if (r.max_values) rule('values', whole(args.values) && args.values <= r.max_values, 'Values asked for: ' + commas(String(args.values)) + ', at most ' + commas(String(r.max_values)) + '.', whole(args.values) ? commas(String(args.values)) + ' values are too many. The limit is ' + commas(String(r.max_values)) + '.' : 'Ask for at least one value.');
    }
    var stop = checks.filter(function (c) { return !c.ok; })[0];
    return { simulated: true, label: data.tools.label, tool: request.tool, accepted: !stop, rule: stop ? stop.id : null, reason: stop ? stop.text : 'Accepted. Every rule is met.', checks: checks };
  }

  return {
    CHECKS: CHECKS, format: format, day: day,
    inputsOf: inputsOf, knobsOf: knobsOf, whatIf: whatIf, problemWith: problemWith,
    value: value, valueAgain: valueAgain, bridge: bridge, run: run,
    breakdown: breakdown,
    target: target, ranges: ranges, findMatches: findMatches, solve: solve, game: game,
    audit: audit, check: check, compareVersions: compareVersions,
    simulate: simulate
  };
}));
