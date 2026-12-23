/* ==========================================================================
   Publications page — renders data/publications.json (vanilla JS, no build).
   - Search (title / author / venue), topic chips, type filter
   - Grouped by year (default) or by topic; "Selected" section for featured papers
   - Per item: DOI / PubMed / Code links, abstract toggle, Cite panel
     (plain-text citation + BibTeX, generated here from the JSON)
   - Deep links: publications.html?topic=<slug>&q=<text>&type=<type>&view=topic
   The page ships the complete list as static HTML; this script replaces it.
   The pure rendering helpers are also exported for Node so that the static
   list can be regenerated from the same code (see the comment in publications.html).
   ========================================================================== */
(function (root) {
  'use strict';

  var DATA_URL = 'data/publications.json';
  var REPOS_URL = 'data/repos.json';

  var TYPE_LABELS = {
    journal: ['Journal article', 'Journal articles'],
    conference: ['Conference paper', 'Conference papers & abstracts'],
    preprint: ['Preprint', 'Preprints'],
    'book-chapter': ['Book chapter', 'Book chapters'],
    thesis: ['Dissertation', 'Dissertations']
  };
  var TYPE_ORDER = ['journal', 'conference', 'preprint', 'book-chapter', 'thesis'];
  var BIBTEX_TYPES = {
    journal: 'article',
    conference: 'inproceedings',
    preprint: 'misc',
    'book-chapter': 'incollection',
    thesis: 'phdthesis'
  };

  /* ---- Small helpers ---------------------------------------------------- */
  function esc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  function fold(s) {
    s = String(s == null ? '' : s).toLowerCase();
    if (s.normalize) s = s.normalize('NFD').replace(/[\u0300-\u036f]/g, '');
    /* apostrophes are dropped on both sides, so "alaref" and "al'aref" both find "Al'Aref"
       (assets/js/chat-core.js builds its "?q=" links with the same folding) */
    return s.replace(/[\u2010-\u2015]/g, '-').replace(/[\u2018\u2019']/g, '');
  }

  function titleCaseType(t) {
    t = String(t || 'publication').replace(/[-_]+/g, ' ');
    return t.charAt(0).toUpperCase() + t.slice(1);
  }

  function typeLabel(p, plural) {
    if (!plural && p.type === 'conference' && /^meeting abstract/i.test(p.note || '')) return 'Meeting abstract';
    var l = TYPE_LABELS[p.type];
    if (l) return l[plural ? 1 : 0];
    return titleCaseType(p.type) + (plural ? 's' : '');
  }

  function typeLabelFor(type, plural) { return typeLabel({ type: type }, plural); }

  function isPI(name) { return /\bAlaie\b/i.test(name); }

  function joinAuthors(names) {
    if (names.length <= 1) return names.join('');
    if (names.length === 2) return names[0] + ' and ' + names[1];
    return names.slice(0, -1).join(', ') + ', and ' + names[names.length - 1];
  }

  function authorsHtml(p) {
    return joinAuthors((p.authors || []).map(function (a) {
      return isPI(a) ? '<strong>' + esc(a) + '</strong>' : esc(a);
    }));
  }

  /* Volume / issue / pages, e.g. "10(43), pp. 37679–37684" */
  function locator(p) {
    var parts = [];
    if (p.volume) parts.push(p.volume + (p.issue ? '(' + p.issue + ')' : ''));
    else if (p.issue) parts.push('no. ' + p.issue);
    if (p.pages && String(p.venue || '').indexOf(p.pages) === -1) {
      var m = /^(\d+)\s*[-\u2013]+\s*(\d+)$/.exec(p.pages);
      parts.push(m ? 'pp. ' + m[1] + '\u2013' + m[2] : p.pages);
    }
    return parts.join(', ');
  }

  function venueHtml(p) {
    var loc = locator(p);
    return '<em>' + esc(p.venue) + '</em>' + (loc ? ', ' + esc(loc) : '') + ' (' + esc(p.year) + ')';
  }

  function doiUrl(p) { return p.doi ? 'https://doi.org/' + p.doi : ''; }

  /* Notes that only explain how the old site listed a paper are not shown. */
  function publicNote(p) {
    return p.note && !/original site/i.test(p.note) ? p.note : '';
  }

  function citationText(p) {
    var loc = locator(p);
    var s = joinAuthors(p.authors || []) + '. ' + p.title + (/[.?!]$/.test(p.title) ? ' ' : '. ') +
      p.venue + (loc ? ', ' + loc : '') + ' (' + p.year + ').';
    var link = doiUrl(p) || p.url;
    return link ? s + ' ' + link : s;
  }

  function bibEscape(s) {
    return String(s == null ? '' : s).replace(/\\/g, '\\textbackslash{}').replace(/([&%$#_])/g, '\\$1');
  }

  function bibKey(p) {
    var bits = String(p.id || '').split('-');
    var yearAt = -1;
    for (var i = 0; i < bits.length; i++) { if (/^\d{4}$/.test(bits[i])) { yearAt = i; break; } }
    if (yearAt < 1) return String(p.id || 'publication').replace(/[^A-Za-z0-9]/g, '');
    return bits.slice(0, yearAt).join('') + bits[yearAt] + (bits[yearAt + 1] || '');
  }

  function bibtex(p) {
    var kind = BIBTEX_TYPES[p.type] || 'misc';
    var f = [];
    f.push(['author', (p.authors || []).map(bibEscape).join(' and ')]);
    f.push(['title', '{' + bibEscape(p.title) + '}']);
    if (kind === 'article') f.push(['journal', bibEscape(p.venue)]);
    else if (kind === 'inproceedings' || kind === 'incollection') f.push(['booktitle', bibEscape(p.venue)]);
    else if (kind === 'phdthesis') f.push(['school', bibEscape(String(p.venue).replace(/^Ph\.?\s?D\.? (dissertation|thesis),\s*/i, ''))]);
    else f.push(['howpublished', bibEscape(p.venue)]);
    f.push(['year', String(p.year)]);
    if (p.volume) f.push(['volume', bibEscape(p.volume)]);
    if (p.issue) f.push(['number', bibEscape(p.issue)]);
    if (p.pages) f.push(['pages', bibEscape(String(p.pages).replace(/\s*[-\u2013]+\s*/g, '--'))]);
    if (p.doi) f.push(['doi', bibEscape(p.doi)]);
    if (p.url) f.push(['url', p.url]);
    return '@' + kind + '{' + bibKey(p) + ',\n' + f.map(function (kv) {
      return '  ' + kv[0] + ' = {' + kv[1] + '}';
    }).join(',\n') + '\n}';
  }

  /* ---- Item / group markup (pure string builders, shared with Node) ----- */
  /* ctx: { topics: {slug: label}, code: {lowercased doi: url}, interactive: bool } */
  function itemHtml(p, ctx, uid) {
    var topics = ctx.topics || {};
    var code = p.code || (p.doi && ctx.code ? ctx.code[String(p.doi).toLowerCase()] : '');
    var note = publicNote(p);
    var h = [];
    var badges = [];
    if (p.featured) badges.push('<span class="badge badge--accent pub__badge pub__badge--selected"><span class="icon" data-icon="star"></span>Selected</span>');
    if (p.type !== 'journal') badges.push('<span class="badge pub__badge">' + esc(typeLabel(p)) + '</span>');

    h.push('<article class="pub" data-id="' + esc(p.id) + '" data-year="' + esc(p.year) + '" data-type="' + esc(p.type) +
      '" data-topics="' + esc((p.topics || []).join(' ')) + '">');
    h.push('<div class="pub__year">' + esc(p.year) + '</div>');
    h.push('<div class="pub__body">');
    if (badges.length) h.push('<p class="pub__badges">' + badges.join(' ') + '</p>');
    h.push('<h3 class="pub__title">' + (p.url ? '<a href="' + esc(p.url) + '" rel="noopener">' + esc(p.title) + '</a>' : esc(p.title)) + '</h3>');
    h.push('<p class="pub__authors">' + authorsHtml(p) + '</p>');
    h.push('<p class="pub__venue">' + venueHtml(p) + (note ? ' <span class="pub__note">' + esc(note) + '</span>' : '') + '</p>');

    h.push('<ul class="pub__links">');
    if (p.doi) h.push('<li><a href="' + esc(doiUrl(p)) + '" rel="noopener" aria-label="DOI ' + esc(p.doi) + '">DOI <span class="icon" data-icon="external"></span></a></li>');
    else if (p.url) h.push('<li><a href="' + esc(p.url) + '" rel="noopener">Publisher <span class="icon" data-icon="external"></span></a></li>');
    if (p.pmid) h.push('<li><a href="https://pubmed.ncbi.nlm.nih.gov/' + esc(p.pmid) + '/" rel="noopener" aria-label="PubMed record ' + esc(p.pmid) + '">PubMed <span class="icon" data-icon="external"></span></a></li>');
    if (code) h.push('<li><a href="' + esc(code) + '" rel="noopener">Code <span class="icon" data-icon="code"></span></a></li>');
    if (ctx.interactive) {
      if (p.abstract) h.push('<li><button type="button" class="pub__action" data-action="abstract" aria-expanded="false" aria-controls="' + uid + '-abs">Abstract <span class="pub__chevron" aria-hidden="true"></span></button></li>');
      h.push('<li><button type="button" class="pub__action" data-action="cite" aria-expanded="false" aria-controls="' + uid + '-cite">Cite <span class="pub__chevron" aria-hidden="true"></span></button></li>');
    }
    (p.topics || []).forEach(function (slug) {
      h.push('<li><a class="tag" data-topic="' + esc(slug) + '" href="publications.html?topic=' + encodeURIComponent(slug) + '">' + esc(topics[slug] || slug) + '</a></li>');
    });
    h.push('</ul>');

    var more = p.url ? ' <a href="' + esc(p.url) + '" rel="noopener">Read more at the publisher</a>' : '';
    if (ctx.interactive) {
      if (p.abstract) h.push('<div class="pub__panel" id="' + uid + '-abs" hidden><p class="pub__abstract">' + esc(p.abstract) + more + '</p></div>');
      h.push('<div class="pub__panel pub-cite" id="' + uid + '-cite" hidden></div>');
    } else if (p.abstract) {
      h.push('<details class="pub__details"><summary>Abstract</summary><p class="pub__abstract">' + esc(p.abstract) + more + '</p></details>');
    }
    h.push('</div></article>');
    return h.join('');
  }

  /* Compact row: the ONE format used wherever a publication is listed outside this
     page (home, research, software). Same author style, venue pattern and link
     labels as itemHtml, without the abstract / cite controls.
     ctx: { topics, code, excludeTopics: [slug] } */
  function compactHtml(p, ctx) {
    ctx = ctx || {};
    var topics = ctx.topics || {};
    var code = p.code || (p.doi && ctx.code ? ctx.code[String(p.doi).toLowerCase()] : '');
    var skip = ctx.excludeTopics || [];
    var h = [];
    h.push('<article class="pub" data-id="' + esc(p.id) + '">');
    h.push('<div class="pub__year">' + esc(p.year) + '</div>');
    h.push('<div class="pub__body">');
    if (p.type !== 'journal') h.push('<p class="pub__badges"><span class="badge pub__badge">' + esc(typeLabel(p)) + '</span></p>');
    h.push('<h3 class="pub__title">' + (p.url ? '<a href="' + esc(p.url) + '" rel="noopener">' + esc(p.title) + '</a>' : esc(p.title)) + '</h3>');
    h.push('<p class="pub__authors">' + authorsHtml(p) + '</p>');
    h.push('<p class="pub__venue">' + venueHtml(p) + '</p>');
    h.push('<ul class="pub__links">');
    if (p.doi) h.push('<li><a href="' + esc(doiUrl(p)) + '" rel="noopener" aria-label="DOI ' + esc(p.doi) + '">DOI <span class="icon" data-icon="external"></span></a></li>');
    else if (p.url) h.push('<li><a href="' + esc(p.url) + '" rel="noopener">Publisher <span class="icon" data-icon="external"></span></a></li>');
    if (p.pmid) h.push('<li><a href="https://pubmed.ncbi.nlm.nih.gov/' + esc(p.pmid) + '/" rel="noopener" aria-label="PubMed record ' + esc(p.pmid) + '">PubMed <span class="icon" data-icon="external"></span></a></li>');
    if (code) h.push('<li><a href="' + esc(code) + '" rel="noopener">Code <span class="icon" data-icon="code"></span></a></li>');
    (p.topics || []).forEach(function (slug) {
      if (skip.indexOf(slug) !== -1) return;
      h.push('<li><a class="tag" href="publications.html?topic=' + encodeURIComponent(slug) + '">' + esc(topics[slug] || slug) + '</a></li>');
    });
    h.push('</ul></div></article>');
    return h.join('');
  }

  function citePanelHtml(p) {
    return '<div class="pub-cite__block">' +
        '<div class="pub-cite__head"><span class="pub-cite__label">Citation</span>' +
        '<button type="button" class="btn btn--secondary btn--sm" data-action="copy" data-copy="text">Copy citation</button></div>' +
        '<p class="pub-cite__text">' + esc(citationText(p)) + '</p>' +
      '</div>' +
      '<div class="pub-cite__block">' +
        '<div class="pub-cite__head"><span class="pub-cite__label">BibTeX</span>' +
        '<button type="button" class="btn btn--secondary btn--sm" data-action="copy" data-copy="bibtex">Copy BibTeX</button></div>' +
        '<pre class="pub-cite__code" tabindex="0"><code>' + esc(bibtex(p)) + '</code></pre>' +
      '</div>';
  }

  var uidCounter = 0;
  function listHtml(items, ctx) {
    return '<ol class="pub-list">' + items.map(function (p) {
      uidCounter += 1;
      return '<li>' + itemHtml(p, ctx, 'pub' + uidCounter) + '</li>';
    }).join('') + '</ol>';
  }

  function countLabel(n) { return n + (n === 1 ? ' publication' : ' publications'); }

  /* kind: 'year' | 'topic' | 'selected' */
  function groupHtml(kind, key, title, items, ctx) {
    var id = 'group-' + kind + '-' + String(key).replace(/[^a-z0-9]+/gi, '-').toLowerCase();
    return '<section class="pub-group pub-group--' + kind + '" aria-labelledby="' + id + '">' +
      '<header class="pub-group__head"><h2 class="pub-group__title" id="' + id + '">' + esc(title) + '</h2>' +
      (kind === 'selected' ? '' : '<p class="pub-group__count">' + (kind === 'year' ? items.length + (items.length === 1 ? ' item' : ' items') : countLabel(items.length)) + '</p>') +
      '</header>' + listHtml(items, ctx) + '</section>';
  }

  function topicMap(data) {
    var m = {};
    (data.topics || []).forEach(function (t) { m[t.slug] = t.label; });
    return m;
  }

  function byYearDesc(items) {
    /* stable: keeps the hand-curated order inside a year */
    return items.map(function (p, i) { return [p, i]; }).sort(function (a, b) {
      return (b[0].year - a[0].year) || (a[1] - b[1]);
    }).map(function (x) { return x[0]; });
  }

  function groupsHtml(data, items, view, ctx, onlyTopic) {
    var out = [];
    items = byYearDesc(items);
    if (view === 'topic') {
      var slugs = (data.topics || []).map(function (t) { return t.slug; });
      if (onlyTopic) slugs = slugs.filter(function (s) { return s === onlyTopic; });
      slugs.forEach(function (slug) {
        var g = items.filter(function (p) { return (p.topics || []).indexOf(slug) !== -1; });
        if (g.length) out.push(groupHtml('topic', slug, ctx.topics[slug] || slug, g, ctx));
      });
      if (!onlyTopic) {
        var rest = items.filter(function (p) {
          return !(p.topics || []).some(function (s) { return ctx.topics[s]; });
        });
        if (rest.length) out.push(groupHtml('topic', 'other', 'Other topics', rest, ctx));
      }
    } else {
      var years = [];
      var map = {};
      items.forEach(function (p) {
        if (!map[p.year]) { map[p.year] = []; years.push(p.year); }
        map[p.year].push(p);
      });
      years.forEach(function (y) { out.push(groupHtml('year', y, String(y), map[y], ctx)); });
    }
    return out.join('');
  }

  function selectedHtml(data, ctx) {
    var items = byYearDesc((data.publications || []).filter(function (p) { return p.featured; }));
    return items.length ? groupHtml('selected', 'featured', 'Selected publications', items, ctx) : '';
  }

  /* Static (no-JS) version of the whole list: used to generate the HTML shipped in the page. */
  function staticHtml(data, codeMap) {
    var ctx = { topics: topicMap(data), code: codeMap || {}, interactive: false };
    return selectedHtml(data, ctx) + groupsHtml(data, data.publications || [], 'year', ctx, '');
  }

  /* Code link of a paper: only from the repository marked "isPaperCode" in repos.json */
  function codeMapFromRepos(repos) {
    var m = {};
    ((repos && repos.repos) || []).forEach(function (r) {
      if (r && r.isPaperCode && r.relatedPublication && r.url) m[String(r.relatedPublication).toLowerCase()] = r.url;
    });
    return m;
  }

  /* Filter-bar contents (pure; also pre-rendered into publications.html) */
  function chipsHtml(data, pressed) {
    var pubs = data.publications || [];
    var on = pressed === undefined ? null : pressed;
    function chip(slug, label, n) {
      return '<button type="button" class="chip" aria-pressed="' + (on === slug ? 'true' : 'false') + '" data-topic="' + esc(slug) + '">' +
        esc(label) + ' <span class="chip__count">' + n + '</span></button>';
    }
    var chips = [chip('', 'All', pubs.length)];
    (data.topics || []).forEach(function (t) {
      var n = pubs.filter(function (p) { return (p.topics || []).indexOf(t.slug) !== -1; }).length;
      if (n) chips.push(chip(t.slug, t.label, n));
    });
    return chips.join('');
  }

  function typeOptionsHtml(data) {
    var pubs = data.publications || [];
    var counts = {};
    var types = [];
    pubs.forEach(function (p) { if (!counts[p.type]) { counts[p.type] = 0; types.push(p.type); } counts[p.type] += 1; });
    types.sort(function (a, b) {
      var ia = TYPE_ORDER.indexOf(a), ib = TYPE_ORDER.indexOf(b);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });
    return '<option value="">All types (' + pubs.length + ')</option>' + types.map(function (t) {
      return '<option value="' + esc(t) + '">' + esc(typeLabelFor(t, true)) + ' (' + counts[t] + ')</option>';
    }).join('');
  }

  var api = {
    chipsHtml: chipsHtml, typeOptionsHtml: typeOptionsHtml,
    staticHtml: staticHtml, compactHtml: compactHtml, topicMap: topicMap, byYearDesc: byYearDesc,
    codeMapFromRepos: codeMapFromRepos, citationText: citationText, bibtex: bibtex,
    venueHtml: venueHtml, typeLabel: typeLabel, typeLabelFor: typeLabelFor, locator: locator, TYPE_ORDER: TYPE_ORDER, esc: esc
  };
  if (typeof module !== 'undefined' && module.exports) { module.exports = api; return; }
  if (!root || !root.document) return;

  /* ======================================================================
     Browser part
     ====================================================================== */
  var doc = root.document;
  var els = {};
  var data = null;
  var ctx = { topics: {}, code: {}, interactive: true };
  /* year / from / to have no control in the filter bar: they come from deep links
     (e.g. the site assistant) and are shown in the count line until cleared */
  var state = { q: '', topic: '', type: '', view: 'year', year: 0, from: 0, to: 0 };

  function yearParam(v) { var n = parseInt(v, 10); return n >= 1900 && n <= 2100 ? n : 0; }
  function yearText() {
    if (state.year) return 'in ' + state.year;
    if (state.from && state.to) return state.from + '\u2013' + state.to;
    if (state.from) return 'since ' + state.from;
    if (state.to) return 'up to ' + state.to;
    return '';
  }
  var byId = {};

  function $(id) { return doc.getElementById(id); }

  function readUrl() {
    var params;
    try { params = new URLSearchParams(root.location.search); } catch (e) { return; }
    state.q = (params.get('q') || '').trim();
    state.topic = params.get('topic') || '';
    state.type = params.get('type') || '';
    state.view = params.get('view') === 'topic' ? 'topic' : 'year';
    state.year = yearParam(params.get('year'));
    state.from = state.year ? 0 : yearParam(params.get('from'));
    state.to = state.year ? 0 : yearParam(params.get('to'));
  }

  function writeUrl() {
    if (!root.history || !root.history.replaceState) return;
    var parts = [];
    if (state.topic) parts.push('topic=' + encodeURIComponent(state.topic));
    if (state.type) parts.push('type=' + encodeURIComponent(state.type));
    if (state.year) parts.push('year=' + state.year);
    if (state.from) parts.push('from=' + state.from);
    if (state.to) parts.push('to=' + state.to);
    if (state.q) parts.push('q=' + encodeURIComponent(state.q));
    if (state.view === 'topic') parts.push('view=topic');
    try {
      root.history.replaceState(null, '', root.location.pathname + (parts.length ? '?' + parts.join('&') : '') + root.location.hash);
    } catch (e) { /* file:// or sandboxed: ignore */ }
  }

  function haystack(p) {
    return fold([p.title, (p.authors || []).join(' '), p.venue, p.venueShort, p.year, typeLabel(p),
      (p.topics || []).map(function (s) { return ctx.topics[s] || s; }).join(' '), p.doi || ''].join(' \n '));
  }

  function matches(p) {
    if (state.topic && (p.topics || []).indexOf(state.topic) === -1) return false;
    if (state.type && p.type !== state.type) return false;
    if (state.year && p.year !== state.year) return false;
    if (state.from && p.year < state.from) return false;
    if (state.to && p.year > state.to) return false;
    if (state.q) {
      var hay = p._hay || (p._hay = haystack(p));
      var words = fold(state.q).split(/\s+/).filter(Boolean);
      for (var i = 0; i < words.length; i++) if (hay.indexOf(words[i]) === -1) return false;
    }
    return true;
  }

  function buildControls() {
    var pubs = data.publications;
    /* The same markup ships in publications.html (so nothing moves when this runs) */
    els.chips.innerHTML = chipsHtml(data);
    els.type.innerHTML = typeOptionsHtml(data);
    var counts = {};
    pubs.forEach(function (p) { counts[p.type] = (counts[p.type] || 0) + 1; });

    /* Ignore deep-link values that do not exist in the data. */
    if (state.topic && !ctx.topics[state.topic]) state.topic = '';
    if (state.type && !counts[state.type]) state.type = '';
  }

  function syncControls() {
    if (els.search.value !== state.q) els.search.value = state.q;
    els.type.value = state.type;
    Array.prototype.forEach.call(els.chips.querySelectorAll('.chip'), function (c) {
      c.setAttribute('aria-pressed', String((c.getAttribute('data-topic') || '') === state.topic));
    });
    Array.prototype.forEach.call(els.view.querySelectorAll('[data-view]'), function (b) {
      b.setAttribute('aria-pressed', String(b.getAttribute('data-view') === state.view));
    });
  }

  function render() {
    var pubs = data.publications;
    var filtered = pubs.filter(matches);
    var years = yearText();
    var filtering = !!(state.q || state.topic || state.type || years);
    var html = '';
    if (!filtering) html += selectedHtml(data, ctx);
    html += groupsHtml(data, filtered, state.view, ctx, state.topic);
    els.results.innerHTML = html;
    if (root.Site && root.Site.hydrateIcons) root.Site.hydrateIcons(els.results);

    els.count.textContent = filtering
      ? 'Showing ' + filtered.length + ' of ' + countLabel(pubs.length) + (years ? ' \u00b7 ' + years : '')
      : countLabel(pubs.length);
    els.clear.hidden = !filtering;
    els.empty.hidden = filtered.length > 0;
    syncControls();
    writeUrl();
  }

  function setState(patch) {
    for (var k in patch) if (Object.prototype.hasOwnProperty.call(patch, k)) state[k] = patch[k];
    render();
  }

  function copyText(text) {
    if (root.navigator && root.navigator.clipboard && root.navigator.clipboard.writeText) {
      return root.navigator.clipboard.writeText(text).catch(function () { return legacyCopy(text); });
    }
    return legacyCopy(text);
  }

  function legacyCopy(text) {
    return new Promise(function (resolve, reject) {
      var ta = doc.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.top = '0';
      ta.style.opacity = '0';
      doc.body.appendChild(ta);
      ta.select();
      var ok = false;
      try { ok = doc.execCommand('copy'); } catch (e) { ok = false; }
      doc.body.removeChild(ta);
      if (ok) resolve(); else reject(new Error('copy failed'));
    });
  }

  function closest(el, sel) {
    while (el && el !== doc) {
      if (el.matches && el.matches(sel)) return el;
      el = el.parentNode;
    }
    return null;
  }

  function onResultsClick(e) {
    var tag = closest(e.target, 'a.tag[data-topic]');
    if (tag && !(e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button)) {
      e.preventDefault();
      setState({ topic: tag.getAttribute('data-topic') });
      els.bar.scrollIntoView({ block: 'start' });
      return;
    }
    var btn = closest(e.target, 'button[data-action]');
    if (!btn) return;
    var article = closest(btn, '.pub');
    var p = article && byId[article.getAttribute('data-id')];
    if (!p) return;
    var action = btn.getAttribute('data-action');

    if (action === 'abstract' || action === 'cite') {
      var panel = $(btn.getAttribute('aria-controls'));
      if (!panel) return;
      var open = btn.getAttribute('aria-expanded') !== 'true';
      if (open && action === 'cite' && !panel.firstChild) panel.innerHTML = citePanelHtml(p);
      btn.setAttribute('aria-expanded', String(open));
      panel.hidden = !open;
    } else if (action === 'copy') {
      var what = btn.getAttribute('data-copy');
      var label = btn.getAttribute('data-label') || btn.textContent;
      btn.setAttribute('data-label', label);
      copyText(what === 'bibtex' ? bibtex(p) : citationText(p)).then(function () {
        btn.textContent = 'Copied';
        els.status.textContent = (what === 'bibtex' ? 'BibTeX entry' : 'Citation') + ' copied to the clipboard.';
      }, function () {
        btn.textContent = 'Select and copy manually';
        els.status.textContent = 'Copying is not available in this browser. Select the text and copy it manually.';
      }).then(function () {
        root.setTimeout(function () { btn.textContent = label; }, 2200);
      });
    }
  }

  function bind() {
    var timer = null;
    els.search.addEventListener('input', function () {
      root.clearTimeout(timer);
      timer = root.setTimeout(function () { setState({ q: els.search.value.trim() }); }, 120);
    });
    els.chips.addEventListener('click', function (e) {
      var chip = closest(e.target, '.chip');
      if (chip) setState({ topic: chip.getAttribute('data-topic') || '' });
    });
    els.type.addEventListener('change', function () { setState({ type: els.type.value }); });
    els.view.addEventListener('click', function (e) {
      var b = closest(e.target, '[data-view]');
      if (b) setState({ view: b.getAttribute('data-view') });
    });
    function clear() {
      els.search.value = '';
      setState({ q: '', topic: '', type: '', year: 0, from: 0, to: 0 });
    }
    els.clear.addEventListener('click', clear);
    els.emptyClear.addEventListener('click', clear);
    els.results.addEventListener('click', onResultsClick);
  }

  function fetchJson(url) {
    return root.fetch(url, { cache: 'no-cache' }).then(function (r) {
      if (!r.ok) throw new Error(url + ': HTTP ' + r.status);
      return r.json();
    });
  }

  function fail() {
    /* The static list that ships in the page stays visible; the filter bar cannot work. */
    if (els.error) els.error.hidden = false;
    if (els.bar) els.bar.hidden = true;
  }

  function init() {
    els = {
      bar: $('pub-filter'), search: $('pub-search'), chips: $('pub-topics'), type: $('pub-type'), view: $('pub-view'),
      count: $('pub-count'), clear: $('pub-clear'), results: $('pub-results'), empty: $('pub-empty'),
      emptyClear: $('pub-empty-clear'), error: $('pub-error'), status: $('pub-status')
    };
    if (!els.results || !els.bar) return;
    if (!root.fetch) { fail(); return; }
    readUrl();

    var repos = fetchJson(REPOS_URL).catch(function () { return null; }); /* optional: only adds "Code" links */
    fetchJson(DATA_URL).then(function (d) {
      if (!d || !Array.isArray(d.publications) || !d.publications.length) throw new Error('No publications in data file');
      return repos.then(function (r) {
        data = d;
        ctx.topics = topicMap(d);
        ctx.code = codeMapFromRepos(r);
        d.publications.forEach(function (p) { byId[p.id] = p; });
        buildControls();
        bind();
        els.bar.hidden = false;
        els.bar.removeAttribute('aria-busy');
        Array.prototype.forEach.call(els.bar.querySelectorAll('[disabled]'), function (el) { el.disabled = false; });
        render();
      });
    }).catch(function (err) {
      if (root.console && root.console.warn) root.console.warn('Publications: using the static list.', err);
      fail();
    });
  }

  if (doc.readyState === 'loading') doc.addEventListener('DOMContentLoaded', init);
  else init();
})(typeof window !== 'undefined' ? window : null);
