/* ==========================================================================
   Agent Race engine (ai-demo.html): no page access, also runs in Node.

   Really computed here: the database tools (same results and paging as
   bench/hard/service_tools.py), the code check gaps() (a port of
   plan_cover_verify.py), the totals and the vote. Scripted: every move of an
   agent, planner or reviewer. No AI runs. Data: data/agent-race.json.

   1. Tools     tools(data).call(name, args)
   2. Check     gaps(plan, tools, calls)
   3. Race      race(data, questionId, mode, options) -> { steps, answer, ... }
   4. Records   replay(data, questionId, mode, run), replayVote(data, questionId, run)
   5. Drawing   machines(data, questionId), stateAt(race, step)
   ========================================================================== */
(function (root, factory) {
  'use strict';
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.AgentRaceEngine = factory();
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  var MODES = {
    single: { name: 'Single', roles: ['agent'], plain: 'One agent does everything and returns its answer.' },
    pro: { name: 'Pro', roles: ['planner', 'agent', 'reviewer'], plain: 'A planner writes a plan, the agent works, and a reviewer may send the work back once.' },
    ultra: { name: 'Ultra', roles: ['planner', 'agent', 'check', 'reviewer'], plain: 'A planner lists the lookups, the agent works, and code checks for unfinished ones. A reviewer runs only if something was flagged.' }
  };
  var ROLES = { planner: 'Planner', agent: 'Agent', check: 'Code check', reviewer: 'Reviewer', vote: 'Vote' };
  var SLIPS = {
    machines: 'Never opens page 2 of the machine list',
    orders: 'Never opens the later work orders of any machine',
    replaced: 'Counts work orders that were replaced',
    sum: 'Adds one work order twice'
  };

  function has(list, x) { return list.indexOf(x) !== -1; }
  function byId(list, key, id) { return list.filter(function (x) { return x[key] === id; })[0]; }
  function questionOf(data, id) {
    var q = byId(data.questions, 'id', id);
    if (!q) throw new Error('unknown question ' + id);
    return q;
  }
  function plural(n, one, many) { return n + ' ' + (n === 1 ? one : many || one + 's'); }
  function sentenceList(list) { return list.length < 2 ? list.join('') : list.slice(0, -1).join(', ') + ' and ' + list[list.length - 1]; }

  /* Weights have two decimals, so totals are kept as whole hundredths. */
  function cents(text) { return Math.round(Number(text) * 100); }
  function money(n) { return (n < 0 ? '-' : '') + Math.floor(Math.abs(n) / 100) + '.' + ('0' + Math.abs(n) % 100).slice(-2); }

  /* ---- 1. Tools ----------------------------------------------------------- */
  /* + - * and parentheses, exactly, with the digits Python's Decimal prints. This demo needs no division. */
  function calculate(expression) {
    var bad = 'error: use only numbers, + - * / and parentheses';
    var marks = String(expression).match(/\d+(?:\.\d+)?|[^\s\d]/g) || [], at = 0;
    function scaled(x, places) { return x.n * BigInt('1' + new Array(places - x.places + 1).join('0')); }
    function atom() {
      var m = marks[at++], v;
      if (m === '-') { v = atom(); return { n: -v.n, places: v.places }; }
      if (m === '(') { v = sum(); if (marks[at++] !== ')') throw new Error(bad); return v; }
      if (!/^\d/.test(m || '')) throw new Error(bad);
      return { n: BigInt(m.replace('.', '')), places: (m.split('.')[1] || '').length };
    }
    function product() {
      var v = atom(), w;
      while (marks[at] === '*') { at++; w = atom(); v = { n: v.n * w.n, places: v.places + w.places }; }
      if (marks[at] === '/') throw new Error('error: this demo has no division');
      return v;
    }
    function sum() {
      var v = product(), w, op, places;
      while (marks[at] === '+' || marks[at] === '-') {
        op = marks[at++]; w = product(); places = Math.max(v.places, w.places);
        v = { n: op === '+' ? scaled(v, places) + scaled(w, places) : scaled(v, places) - scaled(w, places), places: places };
      }
      return v;
    }
    try {
      var r = sum(), minus = r.n < BigInt(0), digits;
      if (at < marks.length) throw new Error(bad);
      digits = String(minus ? -r.n : r.n);
      while (digits.length <= r.places) digits = '0' + digits;
      return (minus ? '-' : '') + (r.places ? digits.slice(0, -r.places) + '.' + digits.slice(-r.places) : digits);
    } catch (e) { return /^error: /.test(e.message) ? e.message : bad; }
  }

  function tools(data) {
    var held = data.questions.map(function (q) { return q.site_id; }), set = data.settings;
    function gather(key) { return data.questions.reduce(function (all, q) { return all.concat(q[key].map(function (x) { return Object.assign({ site_id: q.site_id }, x); })); }, []); }
    var assets = gather('assets'), orders = gather('orders'), credits = gather('credits');
    function pick(x, keys) { var o = {}; keys.forEach(function (k) { o[k] = x[k]; }); return o; }
    function missing(site) { return byId(data.sites, 'site_id', site) && !has(held, site) ? { error: 'this demo holds no data for ' + site } : null; }
    var fns = {
      find_sites: function (a) {
        var wanted = a.name.trim().toLowerCase();
        return data.sites.filter(function (s) { return s.name.toLowerCase().indexOf(wanted) !== -1; });
      },
      list_assets: function (a) {
        var rows = assets.filter(function (x) { return x.site_id === a.site_id; }), page = Math.max(a.page === undefined ? 1 : a.page, 1), start = (page - 1) * set.assets_per_page;
        return missing(a.site_id) || {
          assets: rows.slice(start, start + set.assets_per_page).map(function (x) { return pick(x, ['asset_id', 'kind']); }),
          next_page: start + set.assets_per_page < rows.length ? page + 1 : null
        };
      },
      list_work_orders: function (a) {
        var ids = orders.filter(function (o) { return o.asset_id === a.asset_id; }).map(function (o) { return o.work_order_id; }), start = 0, rows;
        if (a.cursor) {
          start = ids.indexOf(a.cursor.replace(/^after:/, '')) + 1;
          if (!start) return { error: 'unknown cursor ' + a.cursor };
        }
        rows = ids.slice(start, start + set.orders_per_page);
        return { work_order_ids: rows, cursor: start + set.orders_per_page < ids.length ? 'after:' + rows[rows.length - 1] : null };
      },
      get_work_order: function (a) {
        var o = byId(orders, 'work_order_id', a.work_order_id);
        return o ? pick(o, ['work_order_id', 'asset_id', 'opened', 'status', 'superseded_by', 'labour', 'parts']) : { error: 'no work order ' + a.work_order_id };
      },
      list_credits: function (a) {
        var rows = credits.filter(function (c) { return c.site_id === a.site_id; }), start = Math.max(a.offset || 0, 0);
        return missing(a.site_id) || { credits: rows.slice(start, start + set.credits_per_call).map(function (c) { return pick(c, ['work_order_id', 'usd']); }), total: rows.length };
      },
      get_part: function (a) { return byId(data.parts, 'part_no', a.part_no) || { error: 'no part ' + a.part_no }; },
      labour_rate: function (a) {
        var rate = data.labour[a.grade.trim().toLowerCase()];
        return rate ? { usd_per_hour: rate } : { error: 'no grade ' + a.grade };
      },
      usd_rate: function (a) {
        var c = a.currency.toUpperCase(), found = data.rates.filter(function (r) { return r.currency === c && r.month === a.month; })[0], rate = c === 'USD' ? '1' : found && found.usd_per_unit;
        return rate ? { usd_per_unit: rate } : { error: 'no rate for ' + a.currency + ' ' + a.month };
      },
      calculate: function (a) { return calculate(a.expression); }
    };
    return {
      names: Object.keys(fns),
      call: function (name, args) {
        if (!Object.prototype.hasOwnProperty.call(fns, name)) throw new Error('unknown tool ' + name);
        return JSON.parse(JSON.stringify(fns[name](args))); /* a copy, so that nobody can change the data */
      }
    };
  }

  /* ---- 2. Ultra's code check ------------------------------------------------ */
  /* A port of gaps() and its helpers in src/agent_runtime/patterns/plan_cover_verify.py.
     plan: [{tool, purpose}]; tools: [{name, effects, more: null | {field, argument}}];
     calls: [{tool, args, args_text, turn, outcome, content, text}]. Returns {id: text}: P<n> for
     lookup n of the plan, C<n> for call n. Two differences, neither met here: a number such as 2.0
     reads "2", and an object as page value is printed without spaces. */
  var GIVE_UP_TURNS = 3;
  function gaps(plan, toolList, calls) {
    var known = {}, found = {}, seen = {}, checked = {};
    toolList.forEach(function (t) { known[t.name] = t; });
    function settled(c) { return c.outcome === 'success' || c.outcome === 'denied'; }
    function isKnown(c) { return Object.prototype.hasOwnProperty.call(known, c.tool); }
    var made = calls.filter(function (c) { return isKnown(c) && settled(c); }), broken = outOfOrder(calls);
    var tried = made.concat(calls.filter(function (c) {
      return isKnown(c) && ((known[c.tool].effects !== 'read' && c.outcome !== 'success') || (has(broken, c.tool) && !settled(c)));
    }));
    var lists = {};
    tried.forEach(function (c) {
      var more = known[c.tool].more;
      (lists[c.tool] = lists[c.tool] || {})[keyOf(c.args, more ? more.argument : null)] = true;
    });
    plan.forEach(function (lookup, i) {
      seen[lookup.tool] = (seen[lookup.tool] || 0) + 1;
      if (seen[lookup.tool] > Object.keys(lists[lookup.tool] || {}).length) found['P' + (i + 1)] = 'planned lookup not made: ' + lookup.tool + ', to ' + lookup.purpose;
    });
    calls.forEach(function (call, i) {
      if (!isKnown(call)) return;
      var shown = call.tool + '(' + call.args_text + ')', id = 'C' + (i + 1), key = call.tool + ' ' + keyOf(call.args), more = known[call.tool].more, value, printed;
      if (!settled(call)) {
        var again = made.some(function (c) { return c.tool === call.tool && (keyOf(c.args) === keyOf(call.args) || c.turn > call.turn); });
        if (known[call.tool].effects === 'read' && !again && !has(broken, call.tool)) found[id] = 'failed and was not made again: ' + shown + ' -> ' + String(call.text || '').slice(0, 300);
        return;
      }
      if (call.outcome === 'denied' || !more || checked[key]) return;
      checked[key] = true;
      value = fieldOf(call.content, more.field);
      if (value === null || value === undefined || value === false || value === '') return;
      if (made.some(function (c) { return continues(c, call, more.argument, value); })) return;
      printed = JSON.stringify(value);
      found[id] = 'list not finished: ' + shown + ' returned ' + more.field + '=' + printed + '; call ' + call.tool + ' again with the next ' + more.argument + (value === true ? '' : '=' + printed);
    });
    return found;
  }
  function outOfOrder(calls) {
    var turns = {};
    calls.forEach(function (c) {
      if (c.outcome === 'success' || c.outcome === 'denied') delete turns[c.tool];
      else (turns[c.tool] = turns[c.tool] || {})[c.turn] = true;
    });
    return Object.keys(turns).filter(function (t) { return Object.keys(turns[t]).length >= GIVE_UP_TURNS; });
  }
  function pyText(v) { return v === true ? 'True' : v === false ? 'False' : String(v); }
  function sorted(v) {
    if (Array.isArray(v)) return v.map(sorted);
    if (!v || typeof v !== 'object') return v;
    var out = {};
    Object.keys(v).sort().forEach(function (k) { out[k] = sorted(v[k]); });
    return out;
  }
  function keyOf(args, without) {
    return JSON.stringify(Object.keys(args).sort().filter(function (k) { return args[k] !== null && args[k] !== undefined && k !== without; })
      .map(function (k) { return [k, typeof args[k] === 'object' ? sorted(args[k]) : pyText(args[k])]; }));
  }
  function fieldOf(content, path) {
    if (typeof content === 'string') { try { content = JSON.parse(content); } catch (e) { return null; } }
    return path.split('.').reduce(function (c, k) { return c && typeof c === 'object' && !Array.isArray(c) && c[k] !== undefined ? c[k] : null; }, content);
  }
  function continues(later, call, argument, value) {
    if (later.tool !== call.tool || !(argument in later.args)) return false;
    var page = later.args[argument] === null ? 'None' : pyText(later.args[argument]), before = call.args[argument];
    var same = keyOf(later.args, argument) === keyOf(call.args, argument);
    if (value === true) return same && later.turn >= call.turn && page !== (before === null || before === undefined ? 'None' : pyText(before));
    return page === pyText(value) && (same || (typeof value === 'string' && !/^\d+$/.test(value)));
  }

  /* ---- 3. One race ----------------------------------------------------------- */
  /* The scripted plan. It keeps to the rules in _plan_prompt: a call made for each item of a list is
     listed once, and so are the pages of one list. */
  function planFor(q) {
    return [
      { tool: 'find_sites', purpose: 'find the site ' + q.place },
      { tool: 'list_assets', purpose: 'list every machine of the site' },
      { tool: 'list_work_orders', purpose: 'list the work orders of each machine' },
      { tool: 'get_work_order', purpose: 'read each work order' },
      { tool: 'get_part', purpose: 'get the weight of each part used' },
      { tool: 'calculate', purpose: 'add up the weights' }
    ];
  }

  /* The agent at work: its calls, what it has read, and the steps shown for it. */
  function Worker(data, q, slips, add) {
    var run = this, box = tools(data), turn = 0, weights = {}, tally = {}, order = [];
    this.calls = [];
    this.slips = slips.slice();
    this.total = 0;
    var assets = [], pending = []; /* pending: the lists that say there is more */

    function call(tool, args) {
      var content = box.call(tool, args);
      var c = { n: run.calls.length + 1, turn: turn, tool: tool, args: args, args_text: JSON.stringify(args), outcome: 'success', content: content, text: typeof content === 'string' ? content : JSON.stringify(content) };
      c.shown = tool + '(' + Object.keys(args).map(function (k) { return k + '=' + JSON.stringify(args[k]); }).join(', ') + ')';
      run.calls.push(c);
      return c;
    }
    function skips(asset) { return has(run.slips, 'orders') || has(run.slips, 'orders:' + asset); }
    function label(asset) { return byId(q.assets, 'asset_id', asset).kind + ' ' + asset; }
    function step(kind, title, detail, calls, more) {
      add(Object.assign({ role: 'agent', kind: kind, title: title, detail: detail, calls: calls, total: money(run.total) }, more));
    }

    this.find = function () {
      turn++;
      var c = call('find_sites', { name: q.place.split(', ')[0] }), region = q.place.split(', ')[1];
      step('find', 'Finds the site ' + q.place, plural(c.content.length, 'site has', 'sites have') + ' this name. The region tells them apart: ' + region + ' is ' + q.site_id + '.', [c]);
    };
    this.machines = function (page) {
      turn++;
      var c = call('list_assets', page > 1 ? { site_id: q.site_id, page: page } : { site_id: q.site_id }), found = c.content.assets.map(function (a) { return a.asset_id; }), next = c.content.next_page;
      var left = next !== null, stop = left && has(run.slips, 'machines');
      assets = assets.concat(found);
      pending = pending.filter(function (p) { return p.list !== 'machines'; });
      if (left) pending.push({ list: 'machines', page: next });
      step('machines', 'Reads page ' + page + ' of the machine list' + (stop ? ', then stops' : ''),
        'Finds ' + plural(found.length, 'machine') + '. ' + (left ? 'The result says there is a page ' + next + '.' + (stop ? ' The agent does not open it.' : '') : 'This is the end of the list.'), [c],
        { effect: { machines: found, tiles: [] }, stopped: stop ? { list: 'machines', next: next } : null });
      return next;
    };
    this.orders = function (asset, cursor) {
      turn++;
      var first = call('list_work_orders', cursor ? { asset_id: asset, cursor: cursor } : { asset_id: asset }), next = first.content.cursor, all = [first], tiles = [], parts = [];
      turn++;
      var read = first.content.work_order_ids.map(function (id) { var c = call('get_work_order', { work_order_id: id }); all.push(c); return c.content; });
      read.forEach(function (o) {
        var why = o.superseded_by ? 'replaced by ' + o.superseded_by : o.status === 'closed' ? '' : o.status === 'open' ? 'still open' : o.status;
        var wrongly = o.status === 'closed' && !!o.superseded_by && has(run.slips, 'replaced');
        tiles.push({ id: o.work_order_id, asset: asset, state: !why || wrongly ? 'counted' : 'not-counted', why: why, wrongly: wrongly, parts: o.parts });
        if (!why || wrongly) o.parts.forEach(function (p) { if (!(p.part_no in weights) && !has(parts, p.part_no)) parts.push(p.part_no); });
      });
      if (parts.length) turn++;
      parts.forEach(function (no) { var c = call('get_part', { part_no: no }); all.push(c); weights[no] = c.content.weight_kg; });
      tiles.forEach(function (t) {
        t.kg = null; /* the weight is looked up only for what is counted */
        if (t.state === 'counted') {
          t.kg = money(t.parts.reduce(function (n, p) { return n + p.quantity * cents(weights[p.part_no]); }, 0));
          tally[t.id] = { parts: t.parts, kg: cents(t.kg), wrongly: t.wrongly, asset: asset };
          order.push(t.id);
          run.total += tally[t.id].kg;
        }
        delete t.parts;
      });
      var stop = !!next && skips(asset), counted = tiles.filter(function (t) { return t.state === 'counted'; }), rest = tiles.filter(function (t) { return t.state !== 'counted'; });
      pending = pending.filter(function (p) { return p.asset !== asset; });
      if (next) pending.push({ list: 'orders', asset: asset, cursor: next });
      step('orders', 'Reads ' + (cursor ? 'the later' : next ? 'the first' : 'the') + ' work orders of ' + label(asset) + (stop ? ', then stops' : ''),
        (counted.length ? 'Counts ' + sentenceList(counted.map(function (t) { return t.id + ' (' + t.kg + ' kg' + (t.wrongly ? ', although ' + t.why : '') + ')'; })) + '. ' : 'Nothing to count here. ') +
        (rest.length ? 'Leaves out ' + sentenceList(rest.map(function (t) { return t.id + ' (' + t.why + ')'; })) + '. ' : '') +
        (next ? 'The result says there are more.' + (stop ? ' The agent does not open them.' : '') : 'This is the end of the list.'),
        all, { effect: { machines: [], tiles: tiles }, stopped: stop ? { list: 'orders', asset: asset, next: next } : null });
      return next;
    };
    this.ordersOf = function (list) {
      list.forEach(function (asset) { var next = run.orders(asset, null); while (next && !skips(asset)) next = run.orders(asset, next); });
    };
    this.add = function () {
      turn++;
      var twice = has(run.slips, 'sum') && order.length ? order[order.length - 1] : null, ids = twice ? order.concat(twice) : order;
      var c = call('calculate', { expression: ids.map(function (id) { return tally[id].parts.map(function (p) { return p.quantity + ' * ' + weights[p.part_no]; }).join(' + '); }).join(' + ') || '0.00' });
      run.total = cents(c.content);
      run.answer = c.content;
      step('sum', 'Adds up ' + plural(order.length, 'work order') + ': ' + c.content + ' kg', twice ? 'By mistake, ' + twice + ' (' + money(tally[twice].kg) + ' kg) is in the sum twice.' : 'Quantity times weight, for every part of every counted work order.', [c], { twice: twice });
    };
    this.work = function () {
      var next;
      run.find();
      next = run.machines(1);
      while (next && !has(run.slips, 'machines')) next = run.machines(next);
      run.ordersOf(assets.slice());
      run.add();
    };
    /* Follow the check: each C<n> names the call whose next page is missing. */
    this.fill = function (open) {
      var fresh = [];
      Object.keys(open).forEach(function (id) {
        var c = run.calls[Number(id.slice(1)) - 1], before;
        if (id[0] !== 'C') throw new Error('no script for ' + id);
        if (c.tool === 'list_assets') { before = assets.length; run.machines(c.content.next_page); fresh = fresh.concat(assets.slice(before)); }
        else run.orders(c.args.asset_id, c.content.cursor);
      });
      run.ordersOf(fresh);
      run.add();
    };
    /* What is still wrong with the work, as a careful reader of the calls could see it. */
    this.flaws = function () {
      var out = pending.map(function (p) { return p.list === 'machines' ? 'page ' + p.page + ' of the machine list was never opened' : 'later work orders of ' + p.asset + ' were never opened'; });
      order.forEach(function (id) { if (tally[id].wrongly) out.push(id + ' was replaced and must not be counted'); });
      if (has(run.slips, 'sum')) out.push('one work order was added twice');
      return out;
    };
    this.correct = function () {
      var wrong = order.filter(function (id) { return tally[id].wrongly; }), todo = pending.slice(), fresh = [];
      run.slips = [];
      if (wrong.length) {
        order = order.filter(function (id) { return !tally[id].wrongly; });
        run.total = order.reduce(function (n, id) { return n + tally[id].kg; }, 0);
        step('correct', 'Takes out the replaced work orders', sentenceList(wrong) + (wrong.length > 1 ? ' are' : ' is') + ' no longer counted.', [], {
          effect: { machines: [], tiles: wrong.map(function (id) { return { id: id, asset: tally[id].asset, state: 'not-counted', why: 'replaced by ' + byId(q.orders, 'work_order_id', id).superseded_by, wrongly: false, kg: null }; }) }
        });
      }
      todo.forEach(function (p) {
        var next = p.page || p.cursor, before = assets.length;
        while (next) next = p.list === 'machines' ? run.machines(next) : run.orders(p.asset, next);
        fresh = fresh.concat(assets.slice(before));
      });
      run.ordersOf(fresh);
      run.add();
    };
  }

  /* One run of a mode. Returns { answer, calls, caught, remaining, reviewed, failed }. */
  function attempt(data, q, mode, slips, o, add) {
    var worker = new Worker(data, q, slips, add), result = { caught: [], reviewed: false, failed: null };
    function other(role, kind, title, detail, more) { add(Object.assign({ role: role, kind: kind, title: title, detail: detail, calls: [], total: money(worker.total) }, more)); }
    function review() {
      var flaws = worker.flaws(), verdict = o.reviewer === 'unknown' ? 'unknown' : flaws.length && o.reviewer === 'notices' ? 'revise' : 'approve';
      result.reviewed = true;
      other('reviewer', 'review', verdict === 'unknown' ? 'Reads the draft and the tool calls' : verdict === 'revise' ? 'Sends the work back' : 'Approves the draft',
        verdict === 'unknown' ? 'What the reviewer said was not saved. Pro returns its last draft either way.'
          : verdict === 'revise' ? 'It noticed: ' + flaws.join('; ') + '.'
            : flaws.length ? 'It did not notice that something is wrong.' : 'It found nothing to change.', { verdict: verdict });
      return verdict;
    }
    function done() {
      result.answer = result.failed ? null : worker.answer;
      result.calls = worker.calls;
      result.remaining = worker.flaws();
      if (result.failed) other('agent', 'answer', 'Returns no answer', 'The task fails openly, with the reasons.', { answer: null, right: false });
      else other('agent', 'answer', 'Answers ' + worker.answer + ' ' + q.unit, '', { answer: worker.answer, right: worker.answer === q.right });
      return result;
    }

    if (mode === 'single') { worker.work(); return done(); }
    var plan = planFor(q);
    other('planner', 'plan', 'Plans the work', mode === 'ultra' ? 'A list of the lookups the task needs. The code check counts them later.' : 'A short plan in words for the agent.',
      { plan: plan.map(function (p, i) { return { id: 'P' + (i + 1), tool: p.tool, purpose: p.purpose }; }) });
    worker.work();
    if (mode === 'pro') {
      for (var round = 0; review() === 'revise' && round < data.settings.review_rounds; round++) worker.correct();
      return done();
    }
    /* Ultra, as in _attempt() of plan_cover_verify.py: no waivers, no failed or denied calls here. */
    var declared = data.tools.map(function (t) { return t.name === 'list_work_orders' && o.ordersSayMore ? Object.assign({}, t, { more: { field: 'cursor', argument: 'cursor' } }) : t; });
    for (var left = data.settings.max_fills, flagged = false, reasons; left >= 0; left--) {
      var found = gaps(plan, declared, worker.calls), ids = Object.keys(found);
      flagged = flagged || ids.length > 0;
      other('check', 'check', ids.length ? 'Finds ' + plural(ids.length, 'unfinished list') : 'Finds nothing missing',
        ids.length ? (left ? 'The agent must open what is missing.' : 'No more tries are left.') : 'Every page of the machine list was opened. ' + (flagged ? 'Something was flagged before, so the reviewer looks too.' : 'Nothing was flagged, so no reviewer runs.'), { gaps: found, passed: !ids.length });
      if (ids.length) {
        ids.forEach(function (id) { var list = worker.calls[Number(id.slice(1)) - 1].tool === 'list_assets' ? 'machines' : 'orders'; if (!has(result.caught, list)) result.caught.push(list); });
        reasons = ids.map(function (id) { return '- ' + found[id]; });
        if (left) worker.fill(found);
        continue;
      }
      if (!flagged || review() !== 'revise') return done();
      reasons = ['- the reviewer rejected the result: ' + worker.flaws().join('; ')];
      if (left) worker.correct();
    }
    result.failed = 'result not verified after ' + data.settings.max_fills + ' more attempts:\n' + reasons.join('\n');
    return done();
  }

  /* options: slips [ids of SLIPS, or 'orders:<machine>'], reviewer 'misses' (default) | 'notices',
     ordersSayMore false | true, vote null | { again: bool, third: 'clean' | 'slip' } (Ultra only). */
  function race(data, questionId, mode, options) {
    var q = questionOf(data, questionId), o = Object.assign({ slips: [], reviewer: 'misses', ordersSayMore: false, vote: null }, options), steps = [], runs = [], run = 1;
    if (!Object.prototype.hasOwnProperty.call(MODES, mode)) throw new Error('unknown mode ' + mode);
    if (!has(['misses', 'notices', 'unknown'], o.reviewer)) throw new Error('unknown reviewer setting ' + o.reviewer);
    o.slips.forEach(function (s) {
      if (!Object.prototype.hasOwnProperty.call(SLIPS, s) && !(/^orders:/.test(s) && byId(q.assets, 'asset_id', s.slice(7)))) throw new Error('unknown slip ' + s);
    });
    if (o.vote && mode !== 'ultra') throw new Error('only Ultra votes');
    function add(s) {
      var first = s.calls[0];
      steps.push(Object.assign({ index: steps.length, run: run, call: first ? first.shown : null, result: first ? first.content : null, effect: { machines: [], tiles: [] }, stopped: null }, s));
    }
    function go(slips) { var r = attempt(data, q, mode, slips, o, add); r.slips = slips; runs.push(r); return r; }
    var last = go(o.slips), answer = last.answer, voted = false;
    /* As in plan_cover_verify(): vote "auto" asks again only after a run with enough calls. */
    if (o.vote && last.calls.length >= data.settings.vote_min_calls) {
      voted = true;
      var plans = [null, o.vote.again ? o.slips : [], o.vote.third === 'slip' ? o.slips : []], winner = null;
      for (var i = 1; i < 3 && winner === null; i++) {
        run = i + 1;
        last = go(plans[i]);
        winner = agreed(runs);
        var over = winner === null && (i === 2 || !canAgree(runs));
        add({
          role: 'vote', kind: 'vote', calls: [], total: last.answer || money(0), answers: runs.map(function (r) { return r.answer; }), winner: winner,
          title: winner !== null ? 'Two runs agree on ' + winner + ' ' + q.unit : over ? 'No two runs agree' : runs.some(function (r) { return r.answer === null; }) ? 'No two answers agree yet, so a third run decides' : 'The answers differ, so a third run decides',
          detail: winner !== null ? 'The answer that two runs share is returned.' : over ? 'The task fails openly as not sure.' : 'Each run starts again from nothing.'
        });
        if (over) break;
      }
      answer = winner;
    }
    var out = {
      question: q.id, mode: mode, options: o, steps: steps, runs: runs, voted: voted, answer: answer, right: answer === q.right,
      outcome: answer === null ? 'failed' : answer === q.right ? 'right' : 'wrong',
      toolCalls: runs.reduce(function (n, r) { return n + r.calls.length; }, 0)
    };
    out.why = why(out);
    return out;
  }
  function ballot(answer) { return answer === null ? null : String(cents(answer)); }
  function count(runs, answer) { return runs.filter(function (r) { return r.answer !== null && ballot(r.answer) === ballot(answer); }).length; }
  function agreed(runs) { var two = runs.filter(function (r) { return r.answer !== null && count(runs, r.answer) > 1; })[0]; return two ? two.answer : null; }
  function canAgree(runs) { return Math.max.apply(null, runs.map(function (r) { return r.answer === null ? 0 : count(runs, r.answer); })) + 3 - runs.length >= 2; }

  /* One plain explanation of how a race ended. */
  function why(r) {
    var first = r.runs[0], o = r.options, clean = 'Nothing was left out, so the total is right.', same = 'The slip did not change this total.';
    var noticed = r.steps.some(function (s) { return s.verdict === 'revise'; });
    if (r.voted) {
      if (r.runs.every(function (x) { return x.answer === null; })) return 'No run gave an answer, so Ultra returns none.';
      if (r.outcome === 'failed') return 'No two runs gave the same answer, so Ultra says it is not sure.';
      if (r.outcome === 'wrong') return 'The same mistake was made twice. Two equal wrong answers win the vote.';
      if (first.answer === null) return 'The first run gave no answer, but the other two agreed on the right one.';
      if (first.answer !== r.answer) return 'The first run was wrong, but the other two agreed on the right answer.';
      return r.runs.length > 2 ? 'One run was wrong, but the other two agreed on the right answer.' : 'Both runs gave the right answer, so they agree.';
    }
    if (r.outcome === 'failed') return 'The work was still not in order after every allowed try. Ultra says so and returns no answer.';
    if (!o.slips.length) return clean;
    if (r.mode === 'single') return r.right ? same : 'One agent works alone. Nothing checks its work.';
    if (r.mode === 'pro') {
      if (o.reviewer === 'unknown') return r.right ? same : 'Pro returns its last draft either way. What the reviewer said was not saved.';
      if (r.right) return noticed ? 'The reviewer noticed the slip, and the agent put it right.' : same;
      return 'The reviewer is an AI model too. It did not notice the slip.';
    }
    var caught = first.caught.map(function (c) { return c === 'machines' ? 'the unopened page of machines' : 'the unopened work orders'; });
    if (r.right) {
      if (!caught.length) return same;
      return 'The code check found ' + sentenceList(caught) + (noticed ? ', and the reviewer it called noticed the rest.' : ' and sent the agent back.');
    }
    return (caught.length ? 'The code check found ' + sentenceList(caught) + ', but missed something else. ' : '') + blind(o).join(' ') +
      (first.reviewed ? ' The reviewer did not notice either.' : o.reviewer === 'unknown' ? ' What the check and the reviewer did in the real run was not saved.' : ' With nothing flagged, no reviewer ran.');
  }
  /* What the code check cannot see, given the slips. */
  function blind(o) {
    var out = [];
    if (!o.ordersSayMore && o.slips.some(function (s) { return /^orders/.test(s); })) out.push('The check was never told that work-order lists can go on, so it could not see that some were left unfinished.');
    var other = [has(o.slips, 'replaced') ? 'a replaced work order that was counted' : null, has(o.slips, 'sum') ? 'a wrong sum' : null].filter(Boolean);
    if (other.length) out.push('The check only looks for missing lookups. It cannot see ' + other.join(' or ') + '.');
    return out;
  }

  /* What is wrong with a returned answer, read off the work of the last run: [{ kind, kg, ... }].
     The weights of unopened work orders come from a run that reads everything. */
  function misses(data, r) {
    if (r.answer === null || r.right) return [];
    var end = stateAt(r, r.steps.length - 1), all = race(data, r.question, 'single'), full = stateAt(all, all.steps.length - 1).tiles, out = [];
    var twice = r.steps.filter(function (s) { return s.run === end.run && s.kind === 'sum'; }).pop().twice;
    var lost = machines(data, r.question).filter(function (m) { return !has(end.machines, m.id); }), open = [], kg = 0, wrongly = Object.keys(end.tiles).filter(function (id) { return end.tiles[id].wrongly; });
    machines(data, r.question).forEach(function (m) { m.orders.forEach(function (o) {
      if (end.tiles[o.id]) return;
      if (has(end.machines, m.id)) open.push(o.id);
      if (full[o.id].state === 'counted') kg += cents(full[o.id].kg);
    }); });
    if (lost.length || open.length) out.push({ kind: 'unopened', machines: lost.map(function (m) { return m.id; }), orders: open, kg: money(kg) });
    if (wrongly.length) out.push({ kind: 'replaced', orders: wrongly, kg: money(wrongly.reduce(function (n, id) { return n + cents(end.tiles[id].kg); }, 0)) });
    if (twice) out.push({ kind: 'twice', orders: [twice], kg: end.tiles[twice].kg });
    return out;
  }
  function missText(data, r) {
    return misses(data, r).map(function (x) {
      if (x.kind === 'unopened') return 'Never opened ' + [x.machines.length ? 'page 2 of the machine list (' + plural(x.machines.length, 'machine') + ')' : null, x.orders.length ? plural(x.orders.length, (x.machines.length ? 'other ' : '') + 'work order') : null].filter(Boolean).join(' and ') + ', so ' + x.kg + ' kg is missing.';
      return x.kind === 'replaced' ? 'Counted ' + plural(x.orders.length, 'replaced work order') + ': ' + x.kg + ' kg too much.' : 'Added ' + x.orders[0] + ' twice: ' + x.kg + ' kg too much.';
    }).join(' ');
  }

  /* The slips a visitor can pick for a question: only those that change its total. */
  function slipsFor(data, questionId) {
    return Object.keys(SLIPS).map(function (id) {
      var r = race(data, questionId, 'single', { slips: [id] });
      return { id: id, label: SLIPS[id], answer: r.answer, changes: !r.right };
    }).filter(function (s) { return s.changes; });
  }

  /* ---- 4. Recorded runs ------------------------------------------------------- */
  /* The steps were not saved. race is the simplest path that gives the recorded answer, or null
     when no unfinished list explains it. One machine's list cut short is too weak a hint: with
     several lists to choose from, one of them may fit by chance. */
  function replay(data, questionId, mode, run) {
    var recorded = byId(questionOf(data, questionId).runs[mode] || [], 'run', run);
    if (!recorded) throw new Error('no run ' + run + ' of ' + mode);
    return { recorded: recorded, race: recorded.slips && !recorded.slips.some(function (x) { return /^orders:/.test(x); }) ? race(data, questionId, mode, { slips: recorded.slips, reviewer: 'unknown' }) : null };
  }
  function replayVote(data, questionId, run) {
    var recorded = byId(questionOf(data, questionId).votes, 'run', run);
    if (!recorded) throw new Error('no vote ' + run);
    return { recorded: recorded, races: recorded.inner.map(function (x) { return x.slips ? race(data, questionId, 'ultra', { slips: x.slips, reviewer: 'unknown' }) : null; }) };
  }

  /* ---- 5. For drawing ----------------------------------------------------------- */
  /* Every machine of the site with the page it is on, and its work orders with theirs. */
  function machines(data, questionId) {
    var q = questionOf(data, questionId), set = data.settings;
    return q.assets.map(function (a, i) {
      return {
        id: a.asset_id, kind: a.kind, page: Math.floor(i / set.assets_per_page) + 1,
        orders: q.orders.filter(function (o) { return o.asset_id === a.asset_id; }).map(function (o, j) { return { id: o.work_order_id, page: Math.floor(j / set.orders_per_page) + 1 }; })
      };
    });
  }
  /* What is known after a step (index; -1 is before the start), in the run that step belongs to.
     A work order that is not in tiles has not been opened. */
  function stateAt(r, index) {
    var state = { run: 1, machines: [], tiles: {}, total: '0.00' }, at = r.steps[index];
    if (!at) return state;
    state.run = at.run;
    r.steps.slice(0, index + 1).forEach(function (s) {
      if (s.run !== at.run) return;
      state.machines = state.machines.concat(s.effect.machines);
      s.effect.tiles.forEach(function (t) { state.tiles[t.id] = t; });
      state.total = s.total;
    });
    return state;
  }

  return {
    MODES: MODES, ROLES: ROLES, SLIPS: SLIPS,
    tools: tools, calculate: calculate, gaps: gaps, planFor: planFor,
    race: race, slipsFor: slipsFor, replay: replay, replayVote: replayVote, machines: machines, stateAt: stateAt, misses: misses, missText: missText
  };
}));
