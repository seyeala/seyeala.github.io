/* ==========================================================================
   Site assistant — core engine (vanilla JS, runs fully in the browser)

   What this file does
   - Declares a TOOL REGISTRY over the site's own data files
     (data/publications.json, data/repos.json, data/projects.json,
     data/site.json). Each tool has
     a name, a description, JSON-schema parameters and a run() function, the
     same shape LLM function-calling APIs use, so a future backend model can
     call the very same tools.
   - Contains a lightweight intent ROUTER (keywords / regular expressions, no
     model) that maps a visitor's message to one or more tool calls.
   - Contains FORMATTERS that turn tool results into HTML answers, and a
     mount() helper that configures the vendored Deep Chat web component
     (assets/vendor/deep-chat) for both chatbot.html and the floating widget.

   Rules this file follows
   - It never states a fact that is not in the data files.
   - Everything placed into HTML is escaped; URLs are checked against an
     allow-list of schemes.
   - No API key or secret belongs in this file or anywhere in the static site.

   Backend: see docs/CHATBOT.md. With SITE_CHAT_CONFIG.backendUrl === null the
   local router answers every message.
   ========================================================================== */
(function () {
  'use strict';

  /* ---- 1. Configuration -------------------------------------------------
     Override any value by defining window.SITE_CHAT_CONFIG before this file
     loads, e.g. <script>window.SITE_CHAT_CONFIG = { backendUrl: '…' }</script> */
  var CONFIG = window.SITE_CHAT_CONFIG = Object.assign({
    backendUrl: null,              // null = answer locally with the router below
    backendHeaders: {},            // extra request headers (never an API key)
    backendCredentials: 'omit',    // fetch() credentials mode for the backend
    maxToolRounds: 4,              // tool-call round trips allowed per question
    dataBase: 'data/',             // where the JSON data files live
    vendorUrl: 'assets/vendor/deep-chat/deepChat.bundle.js',
    vendorTimeoutMs: 8000,         // give up on the chat component after this long
    storageKey: 'site-chat-history-v1',   // sessionStorage key (shared by widget + page)
    maxStoredMessages: 60,
    maxResults: 5,                 // items shown per tool result
    characterLimit: 400,
    answerDelayMs: 220,            // brief pause so the typing bubble is visible
    fullPageUrl: 'chatbot.html',
    /* Used only when the data files cannot be loaded */
    fallbackEmail: 'alaie@nmsu.edu',
    fallbackScholar: 'https://scholar.google.com/citations?user=QzISygIAAAAJ&hl=en',
    fallbackGithub: 'https://github.com/seyeala',
    examples: [
      'Show publications on phononic crystals',
      'What ML code is on GitHub?',
      'What equipment does the lab have?',
      'How do I join the lab?',
      'Latest news'
    ]
  }, window.SITE_CHAT_CONFIG || {});

  var PAGES = {
    publications: 'publications.html',
    software: 'software.html',
    demo: 'ai-demo.html',
    projects: 'software.html#projects',
    lab: 'lab.html',
    team: 'lab.html#team',
    facilities: 'lab.html#facilities',
    research: 'research.html',
    funding: 'research.html#sponsored-research',
    resources: 'research.html#open-resources',
    news: 'updates.html',
    join: 'join.html',
    opportunities: 'join.html#opportunities'
  };
  /* research.html has one section per original research area */
  var RESEARCH_PAGE_AREAS = ['medical-devices', 'machine-learning', 'phononic-crystals', 'advanced-manufacturing', 'mems-nems'];

  /* ---- 2. Text helpers -------------------------------------------------- */
  function esc(value) {
    return String(value == null ? '' : value)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }

  /* Only http(s), mailto, tel and site-relative links are ever rendered. */
  function safeUrl(url) {
    var u = String(url == null ? '' : url).trim();
    if (/^(https?:\/\/|mailto:|tel:)/i.test(u)) return u;
    if (/^[a-z0-9][a-z0-9._\-\/]*(\?[^\s<>"']*)?(#[\w\-\/]*)?$/i.test(u) && u.indexOf('//') === -1) return u;
    return '#';
  }

  function link(url, label, cls) {
    var u = safeUrl(url);
    var ext = /^https?:/i.test(u);
    return '<a' + (cls ? ' class="' + cls + '"' : '') + ' href="' + esc(u) + '"' +
      (ext ? ' target="_blank" rel="noopener"' : '') + '>' + esc(label) + '</a>';
  }

  function normalise(text) {
    var s = String(text == null ? '' : text).toLowerCase();
    if (s.normalize) s = s.normalize('NFKD').replace(/[\u0300-\u036f]/g, '');
    /* "c++" and "c#" would otherwise lose their only distinctive characters */
    s = s.replace(/\bc\+\+/g, 'cpp').replace(/\bc#/g, 'csharp');
    return s.replace(/[\u2018\u2019']/g, '').replace(/[^a-z0-9]+/g, ' ').trim();
  }

  function tokenise(text) {
    var n = normalise(text);
    return n ? n.split(' ') : [];
  }

  function stem(t) {
    if (t.length > 4 && /ies$/.test(t)) return t.slice(0, -3) + 'y';
    if (t.length > 3 && /s$/.test(t) && !/ss$/.test(t)) return t.slice(0, -1);
    return t;
  }

  /* 0..1 similarity between a query token and a word from the data */
  function tokenMatch(q, w) {
    if (q === w) return 1;
    var a = stem(q), b = stem(w);
    if (a === b) return 1;
    if (a.length < 3 || b.length < 3) return 0;
    if (a.length >= 4 && b.indexOf(a) === 0) return 0.7;
    if (b.length >= 5 && b.length / a.length >= 0.6 && a.indexOf(b) === 0) return 0.6;
    var n = 0, max = Math.min(a.length, b.length);
    while (n < max && a.charCodeAt(n) === b.charCodeAt(n)) n++;
    if (n >= 5 && n / max >= 0.7) return 0.5;
    return 0;
  }

  function bestMatch(q, words) {
    var best = 0;
    for (var i = 0; i < words.length && best < 1; i++) {
      var m = tokenMatch(q, words[i]);
      if (m > best) best = m;
    }
    return best;
  }

  /* Damerau-Levenshtein distance with an early exit above `limit` */
  function editDistance(a, b, limit) {
    if (Math.abs(a.length - b.length) > limit) return limit + 1;
    var prev2 = null, prev = [], cur, i, j;
    for (j = 0; j <= b.length; j++) prev[j] = j;
    for (i = 1; i <= a.length; i++) {
      cur = [i];
      var rowMin = i;
      for (j = 1; j <= b.length; j++) {
        var cost = a.charCodeAt(i - 1) === b.charCodeAt(j - 1) ? 0 : 1;
        var v = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost);
        if (prev2 && i > 1 && j > 1 && a.charCodeAt(i - 1) === b.charCodeAt(j - 2) && a.charCodeAt(i - 2) === b.charCodeAt(j - 1)) {
          v = Math.min(v, prev2[j - 2] + 1);
        }
        cur[j] = v;
        if (v < rowMin) rowMin = v;
      }
      if (rowMin > limit) return limit + 1;
      prev2 = prev; prev = cur;
    }
    return prev[b.length];
  }

  /* Same folding as assets/js/publications.js, so that a "?q=" link built here
     finds exactly what the Publications page will find. */
  function pageFold(text) {
    var s = String(text == null ? '' : text).toLowerCase();
    if (s.normalize) s = s.normalize('NFD').replace(/[\u0300-\u036f]/g, '');
    return s.replace(/[\u2010-\u2015]/g, '-').replace(/[\u2018\u2019']/g, '');
  }

  function plural(n, one, many) { return n + ' ' + (n === 1 ? one : (many || one + 's')); }

  /* ---- 3. Data (fetched once, cached) ----------------------------------- */
  var dataPromise = null;

  function fetchJson(name) {
    return fetch(CONFIG.dataBase + name, { credentials: 'same-origin' }).then(function (r) {
      if (!r.ok) throw new Error(name + ': HTTP ' + r.status);
      return r.json();
    });
  }

  function loadData() {
    if (!dataPromise) {
      dataPromise = Promise.all([fetchJson('publications.json'), fetchJson('repos.json'), fetchJson('site.json'),
        fetchJson('projects.json').catch(function () { return { projects: [] }; })])   /* optional: the rest works without it */
        .then(function (parts) {
          var data = { publications: parts[0], repos: parts[1], site: parts[2], projects: parts[3].projects || [] };
          /* repository name -> featured project (with its position on the Software & ML page) */
          data.projectByRepo = {};
          data.projects.forEach(function (p, i) {
            (p.repos || []).forEach(function (r, j) { data.projectByRepo[r.name] = { project: p, order: i + j / 100 }; });
          });
          /* paper DOI -> its code: only the repository marked "isPaperCode" */
          data.codeByDoi = {};
          (data.repos.repos || []).forEach(function (r) {
            if (r.isPaperCode && r.relatedPublication) data.codeByDoi[String(r.relatedPublication).toLowerCase()] = r.url;
          });
          data.topicLabels = {};
          (data.publications.topics || []).forEach(function (t) { data.topicLabels[t.slug] = t.label; });
          data.categoryLabels = {};
          (data.repos.categories || []).forEach(function (c) { data.categoryLabels[c.slug] = c.label; });
          data.vocabulary = buildVocabulary(data);
          return data;
        })
        .catch(function (err) { dataPromise = null; throw err; });
    }
    return dataPromise;
  }

  /* Distinctive words from the data, used to repair typos in a question */
  function buildVocabulary(data) {
    var vocab = Object.create(null);
    function add(text, weight) {
      tokenise(text).forEach(function (t) {
        if (t.length >= 4 && !/^\d+$/.test(t)) vocab[t] = (vocab[t] || 0) + (weight || 1);
      });
    }
    (data.publications.publications || []).forEach(function (p) {
      add(p.title); add((p.authors || []).join(' ')); add(p.venue); add(p.venueShort);
    });
    (data.publications.topics || []).forEach(function (t) { add(t.label, 5); });
    (data.repos.repos || []).forEach(function (r) { add(r.title); add((r.topics || []).join(' ')); add(r.language); });
    (data.projects || []).forEach(function (p) { add(p.title); add((p.keywords || []).join(' ')); });
    (data.repos.categories || []).forEach(function (c) { add(c.label, 3); });
    var site = data.site || {};
    ((site.lab || {}).groups || []).forEach(function (g) { add(g.name, 3); add((g.items || []).join(' ')); });
    var team = site.team || {};
    [team.pi || {}].concat(team.members || []).forEach(function (m) { add(m.name, 3); add(m.role); });
    ((site.research || {}).funding || []).forEach(function (f) { add(f.title); add(f.agency); add(f.mechanism); });
    add(INTENT_WORDS, 5);
    return vocab;
  }

  /* ---- 4. Tool registry --------------------------------------------------
     Every tool returns plain JSON (safe to send to a model). Rendering lives
     in the FORMATTERS section, so the same tools serve a future backend. */
  var TYPE_LABELS = {
    journal: ['journal article', 'journal articles'],
    conference: ['conference paper or abstract', 'conference papers and abstracts'],
    preprint: ['preprint', 'preprints'],
    thesis: ['thesis', 'theses'],
    'book-chapter': ['book chapter', 'book chapters']
  };

  function pubView(p, data) {
    return {
      id: p.id, title: p.title, authors: p.authors || [], venue: p.venue, venueShort: p.venueShort,
      year: p.year, type: p.type, url: p.url, doi: p.doi || null,
      code: p.code || (p.doi && data.codeByDoi[String(p.doi).toLowerCase()]) || null, topics: p.topics || [],
      featured: !!p.featured, note: p.note || null
    };
  }

  var PUB_FIELDS = [
    ['title', 6], ['topicText', 5], ['authorText', 4], ['venueText', 3], ['abstract', 1.5], ['note', 1]
  ];

  function scoreRecord(queryTokens, fields) {
    /* fields: [[arrayOfWords, weight], …] -> { score, matched, strong } */
    var score = 0, matched = 0, strong = 0;
    var perField = fields.map(function () { return 0; });
    queryTokens.forEach(function (q) {
      var best = 0, strongHit = false;
      fields.forEach(function (f, i) {
        var raw = bestMatch(q, f[0]);
        var m = raw * f[1];
        if (raw > 0) perField[i]++;
        if (raw > 0 && f[1] >= 3) strongHit = true;
        if (m > best) best = m;
      });
      if (best > 0) { matched++; score += best; if (strongHit) strong++; }
    });
    /* phrase bonus: every word of a multi-word query found in one field
       (e.g. a journal name) outranks the same words scattered over fields */
    if (queryTokens.length > 1) {
      var bonus = 0;
      fields.forEach(function (f, i) {
        if (perField[i] === queryTokens.length) bonus = Math.max(bonus, f[1] * queryTokens.length);
      });
      score += bonus;
    }
    return { score: score, matched: matched, strong: strong };
  }

  /* opts.strongOnly: keep only records in which EVERY query word matches a
     prominent field (weight >= 3: title, name, topic, author, venue). */
  function rank(items, queryTokens, toFields, opts) {
    var out = [];
    items.forEach(function (item, index) {
      var s = scoreRecord(queryTokens, toFields(item));
      if (!s.matched) return;
      if (opts && opts.strongOnly && s.strong < queryTokens.length) return;
      out.push({ item: item, index: index, score: s.score, matched: s.matched, strong: s.strong });
    });
    var top = out.reduce(function (m, r) { return Math.max(m, r.matched); }, 0);
    /* keep the records that cover the most query words */
    out = out.filter(function (r) { return r.matched === top; });
    /* fewer than half of the words found anywhere: treat as no match */
    if (queryTokens.length && top / queryTokens.length < 0.5) out = [];
    out.sort(function (a, b) { return b.score - a.score || a.index - b.index; });
    return { ranked: out, coverage: queryTokens.length ? top / queryTokens.length : 0 };
  }

  function queryTokens(query) {
    return tokenise(query).filter(function (t) { return !STOP[t] && (t.length > 1 || /\d/.test(t)) ; });
  }

  function clampLimit(value, fallback) {
    var n = parseInt(value, 10);
    if (!isFinite(n) || n < 1) return fallback;
    return Math.min(n, 25);
  }

  var TOOLS = [
    {
      name: 'search_publications',
      description: 'Search Dr. Alaie\'s publication list (journal articles, conference papers, preprints, thesis, book chapter). Returns ranked matches with authors, venue, year and a DOI link. With no query the newest entries are returned.',
      parameters: {
        type: 'object',
        properties: {
          query: { type: 'string', description: 'Free-text search over title, authors, venue, topics and abstract.' },
          topic: { type: 'string', description: 'Topic slug to filter by.', enum: ['medical-devices', 'machine-learning', 'phononic-crystals', 'advanced-manufacturing', 'mems-nems', 'thermal-transport', 'soft-robotics'] },
          type: { type: 'string', description: 'Publication type to filter by.', enum: ['journal', 'conference', 'preprint', 'thesis', 'book-chapter'] },
          year: { type: 'integer', description: 'Publication year to filter by, e.g. 2018.' },
          yearFrom: { type: 'integer', description: 'Earliest publication year (inclusive), for ranges.' },
          yearTo: { type: 'integer', description: 'Latest publication year (inclusive), for ranges.' },
          featured: { type: 'boolean', description: 'Only the selected (featured) publications.' },
          sort: { type: 'string', description: 'Order of the results when there is no query: newest first (default) or oldest first.', enum: ['newest', 'oldest'] },
          limit: { type: 'integer', description: 'Maximum number of results (default 5, at most 25).' }
        },
        additionalProperties: false
      },
      run: function (args, data, opts) {
        var all = data.publications.publications || [];
        var pool = all.slice();
        function int(v) { var n = v != null && v !== '' ? parseInt(v, 10) : NaN; return isFinite(n) ? n : null; }
        var year = int(args.year), yearFrom = int(args.yearFrom), yearTo = int(args.yearTo);
        if (year) { yearFrom = null; yearTo = null; }
        if (yearFrom && yearTo && yearFrom > yearTo) { var swap = yearFrom; yearFrom = yearTo; yearTo = swap; }
        if (args.topic) pool = pool.filter(function (p) { return (p.topics || []).indexOf(args.topic) !== -1; });
        if (args.type) pool = pool.filter(function (p) { return p.type === args.type; });
        if (year) pool = pool.filter(function (p) { return p.year === year; });
        if (yearFrom) pool = pool.filter(function (p) { return p.year >= yearFrom; });
        if (yearTo) pool = pool.filter(function (p) { return p.year <= yearTo; });
        var pageSet = pool;                      /* what the Publications page can filter by itself */
        if (args.featured) pool = pool.filter(function (p) { return p.featured; });
        var tokens = queryTokens(args.query);
        var coverage = 1;
        var sort = args.sort === 'oldest' ? 'oldest' : 'newest';
        if (tokens.length) {
          var r = rank(pool, tokens, function (p) {
            return PUB_FIELDS.map(function (f) {
              var text;
              if (f[0] === 'topicText') text = (p.topics || []).map(function (s) { return data.topicLabels[s] || s; }).join(' ');
              else if (f[0] === 'authorText') text = (p.authors || []).join(' ');
              else if (f[0] === 'venueText') text = (p.venue || '') + ' ' + (p.venueShort || '') + ' ' + p.year;
              else text = p[f[0]] || '';
              return [tokenise(text), f[1]];
            });
          }, opts);
          pool = r.ranked.map(function (x) { return x.item; });
          coverage = r.coverage;
        } else {
          /* no query: by year (stable, so the curated order inside a year is kept) */
          pool = pool.map(function (p, i) { return [p, i]; }).sort(function (a, b) {
            return (sort === 'oldest' ? a[0].year - b[0].year : b[0].year - a[0].year) || (a[1] - b[1]);
          }).map(function (x) { return x[0]; });
        }
        /* A filtered link to the Publications page is offered only when that page,
           which matches whole words as substrings of title/authors/venue/topics,
           would show exactly the same set. */
        var pageQuery = null;
        var linkable = !args.featured;
        if (linkable && tokens.length) {
          var onPage = pageSet.filter(function (p) {
            var hay = pageFold([p.title, (p.authors || []).join(' '), p.venue, p.venueShort, p.year,
              (p.topics || []).map(function (s) { return data.topicLabels[s] || s; }).join(' '), p.doi || ''].join(' \n '));
            return tokens.every(function (t) { return hay.indexOf(t) !== -1; });
          }).length;
          linkable = coverage === 1 && onPage === pool.length;
          if (linkable) pageQuery = tokens.join(' ');
        }
        var byType = {};
        pool.forEach(function (p) { byType[p.type] = (byType[p.type] || 0) + 1; });
        var limit = clampLimit(args.limit, CONFIG.maxResults);
        return {
          total: pool.length,
          totalInList: all.length,
          coverage: coverage,
          byType: byType,
          query: tokens.join(' '),
          topic: args.topic || null,
          topicLabel: args.topic ? (data.topicLabels[args.topic] || args.topic) : null,
          type: args.type || null,
          year: year,
          yearFrom: yearFrom,
          yearTo: yearTo,
          featured: !!args.featured,
          sort: tokens.length ? 'relevance' : sort,
          pageLinkFiltered: linkable,
          pageQuery: pageQuery,
          results: pool.slice(0, limit).map(function (p) { return pubView(p, data); }),
          scholarUrl: data.publications.scholarUrl || null
        };
      }
    },
    {
      name: 'list_repositories',
      description: 'List public GitHub repositories of the seyeala account that are catalogued on the site, optionally filtered by free text or by category. With featured: true, only the repositories of the featured projects.',
      parameters: {
        type: 'object',
        properties: {
          query: { type: 'string', description: 'Free-text search over repository name, title, description, topics and language.' },
          category: { type: 'string', description: 'Category slug.', enum: ['research', 'ml-methods', 'llm', 'teaching', 'other'] },
          featured: { type: 'boolean', description: 'Only repositories of the featured projects, in the order of the Software & ML page.' },
          limit: { type: 'integer', description: 'Maximum number of results (default 5; all featured ones when featured is set).' }
        },
        additionalProperties: false
      },
      run: function (args, data, opts) {
        /* Document-only stubs are hidden, exactly as on the Software & ML page */
        var all = (data.repos.repos || []).filter(function (repo) { return repo.quality !== 'stub'; });
        var tokens = queryTokens(args.query);
        function projectOf(repo) { return data.projectByRepo[repo.name] || null; }
        function isFeatured(repo) { return !!projectOf(repo) || (!data.projects.length && repo.featured); }
        function order(repo) { var p = projectOf(repo); return p ? p.order : 0; }
        var pool = all.slice();
        if (args.featured) pool = pool.filter(isFeatured);
        if (args.category) pool = pool.filter(function (r) { return r.category === args.category; });
        var pubByDoi = {};
        (data.publications.publications || []).forEach(function (p) { if (p.doi) pubByDoi[String(p.doi).toLowerCase()] = p; });
        var coverage = 1;
        if (tokens.length) {
          var r = rank(pool, tokens, function (repo) {
            var pub = repo.relatedPublication ? pubByDoi[String(repo.relatedPublication).toLowerCase()] : null;
            return [
              [tokenise(repo.name + ' ' + repo.title), 6],
              [tokenise((repo.topics || []).join(' ') + ' ' + (repo.language || '')), 5],
              [tokenise(projectOf(repo) ? projectOf(repo).project.title + ' ' + (projectOf(repo).project.keywords || []).join(' ') : ''), 5],
              [tokenise(data.categoryLabels[repo.category] || ''), 3],
              /* the paper a repository belongs to ("the HardwareX repo") */
              [tokenise(pub ? pub.venue + ' ' + (pub.venueShort || '') + ' ' + pub.title : ''), 3],
              [tokenise(repo.description), 1.5]
            ];
          }, opts);
          pool = r.ranked.map(function (x) { return x.item; });
          coverage = r.coverage;
        } else if (!args.category) {
          /* no filter at all: the featured repositories */
          pool = pool.filter(isFeatured).sort(function (a, b) { return order(a) - order(b); });
        }
        var limit = clampLimit(args.limit, args.featured ? pool.length || 1 : CONFIG.maxResults);
        return {
          total: pool.length,
          totalInList: all.length,
          coverage: coverage,
          query: tokens.join(' '),
          category: args.category || null,
          categoryLabel: args.category ? (data.categoryLabels[args.category] || args.category) : null,
          featuredOnly: !tokens.length && !args.category,
          featured: !!args.featured,
          results: pool.slice(0, limit).map(function (repo) {
            var fp = projectOf(repo);
            return {
              name: repo.name, title: repo.title, url: repo.url, description: repo.description,
              category: repo.category, categoryLabel: data.categoryLabels[repo.category] || repo.category,
              language: repo.language, topics: repo.topics || [], updated: repo.updated,
              relatedPublication: repo.relatedPublication || null, isPaperCode: !!repo.isPaperCode,
              project: fp ? { title: fp.project.title, status: fp.project.status || null, url: PAGES.software + '#project-' + fp.project.id } : null
            };
          }),
          profileUrl: data.repos.profileUrl || null
        };
      }
    },
    {
      name: 'lab_equipment',
      description: 'List the laboratory\'s equipment and software, grouped as on the site (photolithography, soft lithography, nitinol shape setting, 3D printing, software, computers). An optional query narrows the list.',
      parameters: {
        type: 'object',
        properties: {
          query: { type: 'string', description: 'Free-text filter, e.g. "3D printer" or "furnace".' }
        },
        additionalProperties: false
      },
      run: function (args, data) {
        var groups = ((data.site.lab || {}).groups || []);
        var tokens = queryTokens(args.query);
        var out = [];
        var coverage = 1;
        var unmatched = [];
        var fallback = false;
        function everything() {
          return groups.map(function (g) { return { name: g.name, items: (g.items || []).slice(), matchedBy: 'all' }; });
        }
        if (!tokens.length) {
          out = everything();
        } else {
          /* every group or item that matches ANY of the words, so a question
             about two things ("a spin coater and a furnace") returns both */
          var found = {};
          groups.forEach(function (g) {
            var nameTokens = tokenise(g.name);
            var byName = tokens.filter(function (t) { return bestMatch(t, nameTokens) > 0; });
            var items = (g.items || []).filter(function (it) {
              var words = tokenise(it);
              var hit = tokens.filter(function (t) { return bestMatch(t, words) > 0; });
              hit.forEach(function (t) { found[t] = 1; });
              return hit.length > 0;
            });
            byName.forEach(function (t) { found[t] = 1; });
            if (!byName.length && !items.length) return;
            out.push(items.length ? { name: g.name, items: items, matchedBy: 'items' }
              : { name: g.name, items: (g.items || []).slice(), matchedBy: 'group' });
          });
          unmatched = tokens.filter(function (t) { return !found[t]; });
          coverage = (tokens.length - unmatched.length) / tokens.length;
          if (!out.length) { out = everything(); fallback = true; }
        }
        return {
          query: tokens.join(' '), coverage: coverage, unmatched: unmatched, fallback: fallback,
          totalGroups: groups.length, groups: out
        };
      }
    },
    {
      name: 'people',
      description: 'The principal investigator and the lab\'s team members (current and alumni) with their roles and short biographies.',
      parameters: {
        type: 'object',
        properties: {
          query: { type: 'string', description: 'Name or role to look for.' },
          status: { type: 'string', description: 'Filter by status: the principal investigator, current members or alumni.', enum: ['pi', 'current', 'alumni'] },
          contact: { type: 'boolean', description: 'Set when the visitor asks how to contact the person; the answer then says which contact details the site does and does not list.' }
        },
        additionalProperties: false
      },
      run: function (args, data, opts) {
        var team = data.site.team || {};
        var profile = data.site.profile || {};
        var pi = team.pi || {};
        var people = [{
          name: pi.name || profile.name, role: [profile.title, profile.department, profile.university].filter(Boolean).join(', '),
          status: 'pi', bio: profile.bio && profile.bio.length ? profile.bio.slice() : (pi.bio ? [pi.bio] : []),
          joined: null, email: profile.email || pi.email || null, phone: profile.phone || pi.phone || null,
          links: [
            ['Google Scholar', (profile.links || {}).scholar], ['ResearchGate', (profile.links || {}).researchgate],
            ['LinkedIn', (profile.links || {}).linkedin]
          ].filter(function (l) { return l[1]; }).map(function (l) { return { label: l[0], url: l[1] }; }),
          aliases: [profile.shortName, profile.honorific, 'PI principal investigator professor'].join(' ')
        }].concat((team.members || []).map(function (m) {
          var links = [];
          if (m.links && m.links.linkedin) links.push({ label: 'LinkedIn', url: m.links.linkedin });
          if (m.links && m.links.employer && m.links.employer.url) links.push({ label: m.links.employer.label || 'Employer', url: m.links.employer.url });
          return {
            name: m.name, role: m.role, status: m.status, bio: m.bio ? [m.bio] : [], joined: m.joined || null,
            email: null, phone: null, links: links, aliases: ''
          };
        }));
        var total = people.length;
        if (args.status) people = people.filter(function (p) { return p.status === args.status; });
        var tokens = queryTokens(args.query);
        var coverage = 1;
        if (tokens.length) {
          var r = rank(people, tokens, function (p) {
            return [[tokenise(p.name + ' ' + p.aliases), 6], [tokenise(p.role), 3], [tokenise(p.bio.join(' ')), 1]];
          }, opts);
          /* a name match outranks a mere mention in someone else's biography */
          var bestScore = r.ranked.length ? r.ranked[0].score : 0;
          people = r.ranked.filter(function (x) { return x.score >= bestScore * 0.5; }).map(function (x) { return x.item; });
          coverage = r.coverage;
        }
        return {
          query: tokens.join(' '), status: args.status || null, coverage: coverage, total: people.length, totalPeople: total,
          contactAsked: !!args.contact, labEmail: profile.email || null,
          people: people.map(function (p) {
            return { name: p.name, role: p.role, status: p.status, bio: p.bio, joined: p.joined, email: p.email, phone: p.phone, links: p.links };
          })
        };
      }
    },
    {
      name: 'research_overview',
      description: 'Overview of the research programme: research areas, stated interests, sponsored research (funding) and open resources. Pass an area slug to focus on one area.',
      parameters: {
        type: 'object',
        properties: {
          area: { type: 'string', description: 'Research-area slug.', enum: ['medical-devices', 'machine-learning', 'phononic-crystals', 'advanced-manufacturing', 'mems-nems', 'thermal-transport', 'soft-robotics'] },
          section: { type: 'string', description: 'Return only one part of the overview.', enum: ['overview', 'funding', 'resources'] }
        },
        additionalProperties: false
      },
      run: function (args, data) {
        var research = data.site.research || {};
        var pubs = data.publications.publications || [];
        function count(slug) { return pubs.filter(function (p) { return (p.topics || []).indexOf(slug) !== -1; }).length; }
        var areas = (data.publications.topics || []).map(function (t) {
          return { slug: t.slug, label: t.label, publications: count(t.slug), onResearchPage: RESEARCH_PAGE_AREAS.indexOf(t.slug) !== -1 };
        });
        var section = args.section || 'overview';
        var out = { section: section, area: null };
        if (args.area) {
          out.area = areas.filter(function (a) { return a.slug === args.area; })[0] || null;
        }
        if (section === 'overview') {
          out.overview = research.overview || null;
          out.interests = ((data.site.profile || {}).interests || []).slice();
          out.areas = areas;
        }
        if (section === 'overview' || section === 'funding') {
          out.funding = (research.funding || []).map(function (f) {
            return { agency: f.agency, mechanism: f.mechanism, role: f.role, period: f.period, title: f.title };
          });
        }
        if (section === 'overview' || section === 'resources') {
          out.resources = (research.resources || []).map(function (r) { return { label: r.label, url: r.url }; });
        }
        return out;
      }
    },
    {
      name: 'contact_and_opportunities',
      description: 'How to contact Dr. Alaie (email, phone, department), current openings for students, and his profile links (Google Scholar, GitHub, LinkedIn, ResearchGate).',
      parameters: { type: 'object', properties: {}, additionalProperties: false },
      run: function (args, data) {
        var profile = data.site.profile || {};
        var links = profile.links || {};
        return {
          name: profile.name, title: profile.title, department: profile.department, university: profile.university,
          email: profile.email || null, phone: profile.phone || null,
          opportunities: ((data.site.opportunities || {}).text || []).slice(),
          links: [
            ['Google Scholar', links.scholar], ['GitHub', links.github], ['LinkedIn', links.linkedin],
            ['ResearchGate', links.researchgate], ['NIH bibliography', links.nihBibliography]
          ].filter(function (l) { return l[1]; }).map(function (l) { return { label: l[0], url: l[1] }; })
        };
      }
    },
    {
      name: 'news',
      description: 'Lab news items from the site, newest first.',
      parameters: {
        type: 'object',
        properties: { limit: { type: 'integer', description: 'Maximum number of items (default 5).' } },
        additionalProperties: false
      },
      run: function (args, data) {
        var items = data.site.news || [];
        var limit = clampLimit(args.limit, CONFIG.maxResults);
        return {
          total: items.length,
          items: items.slice(0, limit).map(function (n) { return { date: n.date, displayDate: n.displayDate, text: n.text }; })
        };
      }
    },

    {
      name: 'demos',
      description: 'Interactive demonstrations on this site, on the AI Demo page: GAP-LRD (research gap finder), Agent Race (three ways for AI agents to work), Follow the Number (one valuation result traced to its sources; demo only, not financial advice) and Strong, but Blocked (a 3D bracket that is strong enough on the computer but not approved; teaching demo, not an approved design).',
      parameters: { type: 'object', properties: { topic: { type: 'string', description: 'A word from the question; demos that mention it come first.' } }, additionalProperties: false },
      run: function (args, data) {
        var topic = String(args.topic || '').toLowerCase(), all = data.site.demos || [];
        function about(x) { return !!topic && (x.title + ' ' + x.text + ' ' + x.note).toLowerCase().indexOf(topic) !== -1; }
        var items = all.filter(about).concat(all.filter(function (x) { return !about(x); }));
        return { total: items.length, demos: items };
      }
    }
  ];

  var TOOL_INDEX = {};
  TOOLS.forEach(function (t) { TOOL_INDEX[t.name] = t; });

  /* Tool definitions in the shape used by LLM function-calling APIs */
  function getToolDefinitions() {
    return TOOLS.map(function (t) {
      return { type: 'function', function: { name: t.name, description: t.description, parameters: t.parameters } };
    });
  }

  /* Keep only declared parameters of the declared type (models can send junk) */
  function cleanArgs(tool, args) {
    var out = {};
    var props = (tool.parameters && tool.parameters.properties) || {};
    if (typeof args === 'string') { try { args = JSON.parse(args); } catch (e) { args = {}; } }
    args = args && typeof args === 'object' ? args : {};
    Object.keys(props).forEach(function (key) {
      var v = args[key], spec = props[key];
      if (v == null || v === '') return;
      if (spec.type === 'string') {
        v = String(v).slice(0, 200);
        if (spec.enum && spec.enum.indexOf(v) === -1) return;
      } else if (spec.type === 'integer') {
        v = parseInt(v, 10);
        if (!isFinite(v)) return;
      } else if (spec.type === 'boolean') {
        v = v === true || v === 'true';
        if (!v) return;
      }
      out[key] = v;
    });
    return out;
  }

  /* opts is internal (never sent by a model): { strongOnly: true } */
  function runTool(name, args, opts) {
    var tool = TOOL_INDEX[name];
    if (!tool) return Promise.reject(new Error('Unknown tool: ' + name));
    var cleaned = cleanArgs(tool, args);
    return loadData().then(function (data) {
      return { name: name, args: cleaned, result: tool.run(cleaned, data, opts) };
    });
  }

  /* ---- 5. Intent router (keywords / regex — no model) ------------------- */
  var STOP = {};
  ('a an the of on in at for to with by from and or but if as is are was were be been being am do does did done ' +
   'can could would should will shall may might must i me my we our us you your he him his she her they them their it its ' +
   'this that these those there here what which who whom whose where when why how any some all each every more most much many ' +
   'show list find tell give get see know need want like please about regarding related also just only so than then into over ' +
   'dr doctor prof professor alaie alaies hamid seyedhamidreza have has had not no yes ok s t ' +
   'use uses used using lab labs laboratory group work works working worked').split(' ').forEach(function (w) { STOP[w] = 1; });

  /* Words that signal an intent; they are stripped from the search query.
     route() merges the lists of EVERY intent that fired, so in a question
     with two intents ("papers and code on …") one intent's trigger words are
     never searched as content by the other. */
  var NOISE = {
    publications: 'publication publications paper papers article articles journal journals published publish publishes wrote written authored author authors preprint preprints proceedings doi latest recent newest new selected featured highlight highlights highlighted key notable representative top best year topic topics research count number total',
    repositories: 'github repo repos repository repositories code codes software open source package packages project projects public available written',
    equipment: 'equipment facility facilities instrument instruments tool tools machine machines capability capabilities setup available use uses used using own owns kind layout floor plan',
    people: 'team member members people person student students staff bio biography background who whos alumni alumnus former current currently present past',
    contact: 'contact email e mail phone telephone call reach touch join joining apply applying application opening openings position positions opportunity opportunities hiring prospective admission cv resume linkedin scholar google researchgate orcid profile profiles address number',
    funding: 'funding funded fund funds grant grants sponsor sponsored sponsors award awards awarded',
    news: 'news announcement announcements update updates happening happened',
    research: 'research area areas interest interests focus overview discipline disciplines',
    types: 'conference conferences proceedings abstract abstracts meeting thesis theses dissertation dissertations book chapter chapters journal article articles preprint preprints peer reviewed',
    ranges: 'before after since between until prior onwards onward through earlier later than oldest earliest first last',
    citations: 'cited citation citations h index impact factor most highly',
    none: ''
  };
  var INTENT_WORDS = 'publications papers articles journal repositories github software equipment facilities instruments team members students alumni research funding grant contact email phone opportunities openings positions news updates latest recent education biography background conference thesis dissertation';

  var TOPIC_PATTERNS = [
    ['medical-devices', /\b(medical devices?|medical implants?|biomedical devices?)\b/],
    ['machine-learning', /\b(machine learning|ml|deep learning|neural networks?|artificial intelligence|ai)\b/],
    ['phononic-crystals', /\b(phononic crystals?|phononics?|phonon crystals?)\b/],
    ['advanced-manufacturing', /\b(advanced manufacturing|additive manufacturing)\b/],
    ['mems-nems', /\b(mems nems|mems|nems|microelectromechanical)\b/],
    ['thermal-transport', /\b(thermal transport|heat transport|thermal conductivity)\b/],
    ['soft-robotics', /\b(soft robotics?|soft robots?)\b/]
  ];

  /* Publication types a visitor can ask for */
  var TYPE_PATTERNS = [
    ['thesis', /\b(thesis|theses|dissertations?)\b/],
    ['book-chapter', /\b(book chapters?|chapters?)\b/],
    ['preprint', /\bpreprints?\b/],
    ['conference', /\b(conference (papers?|abstracts?|proceedings|publications?|articles?|presentations?)|proceedings|meeting abstracts?)\b/],
    ['journal', /\b(journal (articles?|papers?|publications?)|peer reviewed)\b/]
  ];

  var YEAR = '((?:19[89]|20[0-4])\\d)';
  var RE = {
    greeting: /^(hi|hello|hey|howdy|good (morning|afternoon|evening)|greetings)( there)?$/,
    thanks: /^((ok|okay|great|many|perfect|awesome|cool|nice|got it) )*(thanks|thank you|thx|cheers)( (so much|very much|a lot|a bunch|a ton|again))?$/,
    help: /^(help|what can you do|what can i ask|what do you do|what are you|who are you|how does this work|what can you help( me)? with|examples?)$/,
    demo: /\b(demos?|demonstrations?|gap lrd|gap explorer|gap finder|research gaps?|agents? race|(single|pro) (or|and|vs|versus) (pro|ultra)|ultra mode|follow the number|valuations?|cognizant|strong but blocked|3d stress|mech eng dna|brackets?)\b/,
    pubs: /\b(publications?|papers?|articles?|journals?|published|publish(es)?|wrote|written|authored|preprints?|thesis|theses|dissertations?|proceedings|book chapters?|doi)\b/,
    repos: /\b(github|repos?|repositor(y|ies)|codes?|software|open source|source code|notebooks?)\b/,
    reposStrong: /\b(github|repos?|repositor(y|ies)|codes?|open source|source code|notebooks?)\b/,
    equipment: /\b(equipment|facilit(y|ies)|instruments?|printers?|printing|furnace|desiccator|spin coater|lithography|photolithography|ansys|laptops?|computers?|lab layout|capabilit(y|ies))\b/,
    equipmentStrong: /\b(equipment|facilit(y|ies)|instruments?|lab layout|lab|laboratory)\b/,
    labHas: /\b(lab|laboratory)\b.*\b(have|has|own|owns|use|uses|using|used|tools?|machines?|software)\b|\b(have|has|use|uses|using|used|tools?|machines?|software)\b.*\bin (the|his) (lab|laboratory)\b|\b(lab|laboratory) software\b|\bsoftware\b.*\b(lab|laboratory)\b/,
    projects: /\bprojects?\b/,
    people: /\bwho (is|are|works?|else is) (\w+ )?(in|at|part of) (the |your |his |this |dr |alaies )*(lab|laboratory|team|group)\b|\b(team|members?|students?|alumni|alumnus|people|staff|works? (in|with|at)|whos in)\b/,
    aboutPi: /\b(biography|bio|background|education|degrees?|phd from|his phd|postdoc|who is (he|dr|prof|professor|hamid|seyedhamidreza|alaie|the pi)|about (dr|prof|professor|hamid|him)|where did (he|dr|hamid))\b/,
    contact: /\b(contact|email|e mail|mail|phone|telephone|call|reach|get in touch|join|joining|apply|applying|application|openings?|positions?|opportunit(y|ies)|hiring|recruit\w*|prospective|admission|cv|resume|linkedin|vacanc(y|ies)|(accept|accepting|taking|admitting|seeking|recruiting|looking for|have room for) (on )?((any|new|more|a|ph|d|phd|doctoral|graduate|grad|masters?|undergraduate) )*(students?|applicants?|applications?|candidates?)|google scholar|scholar|researchgate|orcid|profiles?)\b/,
    contactDetail: /\b(contact|email|e mail|mail|phone|telephone|call|reach|get in touch|linkedin)\b/,
    joining: /\b(join|joining|apply|applying|application|openings?|positions?|opportunit(y|ies)|hiring|recruit\w*|prospective|admission|vacanc(y|ies)|(accept|accepting|taking|admitting|seeking|recruiting|looking for|have room for) (on )?((any|new|more|a|ph|d|phd|doctoral|graduate|grad|masters?|undergraduate) )*(students?|applicants?|applications?|candidates?))\b/,
    news: /\b(news|announcements?|updates?|whats new|happening|happened)\b/,
    latest: /\b(latest|recent|recently|newest|most recent)\b/,
    research: /\b(research|areas?|interests?|focus|focuses|overview|disciplines?|work on|working on|works on|stud(y|ies))\b/,
    researchStrong: /\b(research (areas?|interests?|overview|focus)|areas?|interests?|overview|disciplines?)\b/,
    funding: /\b(funding|funded|funds?|grants?|nih|nibib|r21|trailblazer|sponsor\w*|awards?|awarded)\b/,
    resources: /\b(osf|open hardware|open source hardware|open resources?|resources)\b/,
    citations: /\b(cited|citations?|h index|impact factors?|impact)\b/,
    featured: /\b(selected|featured|highlights?|highlighted|key|notable|representative)\b/,
    year: /\b(19[89]\d|20[0-4]\d)\b/,
    yearBetween: new RegExp('\\b(?:between|from) ' + YEAR + ' (?:and|to|through|until|till) ' + YEAR + '\\b|\\b' + YEAR + ' (?:to|through|until|till) ' + YEAR + '\\b'),
    yearBefore: new RegExp('\\b(before|prior to|earlier than|until|till|up to|through) ' + YEAR + '\\b'),
    yearAfter: new RegExp('\\b(after|later than|since) ' + YEAR + '\\b|\\b(from) ' + YEAR + ' (?:on|onwards?|to now|to present|to today|until now)\\b'),
    oldest: /\b(oldest|earliest|first)\b/,
    count: /\b(?:top|first|last|latest|newest|oldest|earliest|show|list|give me|give) (\d{1,2})\b|\b(\d{1,2}) (?:most recent|latest|newest|recent|oldest|earliest|publications?|papers?|articles?|repos?|repositor(?:y|ies)|news|items?|results?)\b/,
    alumni: /\b(alumni|alumnus|former|graduated|past members?)\b/,
    current: /\b(current|currently|present)\b/,
    piOnly: /^((who is|about|tell me about) )?((dr|doctor|prof|professor|the pi|pi|principal investigator|seyedhamidreza|hamid|alaie|alaies|s) ?)+$/
  };

  var CATEGORY_PATTERNS = [
    ['teaching', /\b(teaching|teach|teaches|taught|course|courses|class|classes|homework|assignment|lecture|lectures)\b/],
    ['llm', /\b(llm|llms|language models?|lora|qlora|fine tuning|finetuning|agent|agents)\b/],
    ['research', /\b(research code|experiment code|lab code)\b/]
  ];

  /* Replace a misspelt word with the closest distinctive word from the data */
  function correctTokens(tokens, vocab) {
    var changed = false;
    var out = tokens.map(function (t) {
      if (t.length < 5 || STOP[t] || vocab[t] || /\d/.test(t)) return t;
      /* a plural / prefix form of a known word is not a typo */
      if (vocab[stem(t)]) return t;
      /* nor is a different ending of one ("irradiation" / "irradiated") */
      for (var known in vocab) { if (known.indexOf(t) === 0 || tokenMatch(t, known) > 0) return t; }
      var limit = t.length >= 8 ? 2 : 1;
      var best = null, bestD = limit + 1, bestW = 0;
      for (var w in vocab) {
        if (Math.abs(w.length - t.length) > limit) continue;
        if (w.charCodeAt(0) !== t.charCodeAt(0) && limit === 1) continue;
        var d = editDistance(t, w, limit);
        if (d < bestD || (d === bestD && d <= limit && vocab[w] > bestW)) { best = w; bestD = d; bestW = vocab[w]; }
      }
      if (best && bestD <= limit) { changed = true; return best; }
      return t;
    });
    return { tokens: out, changed: changed };
  }

  function residual(tokens, noiseKeys, extraDrop) {
    var drop = {};
    noiseKeys.forEach(function (k) { (NOISE[k] || '').split(' ').forEach(function (w) { if (w) drop[w] = 1; }); });
    (extraDrop || []).forEach(function (w) { drop[w] = 1; });
    return tokens.filter(function (t) { return !STOP[t] && !drop[t] && !RE.year.test(t); }).join(' ');
  }

  function memberNameTokens(data) {
    var names = {};
    ((data.site.team || {}).members || []).forEach(function (m) {
      tokenise(m.name).forEach(function (t) { if (t.length >= 4) names[t] = 1; });
    });
    return names;
  }

  /* route(text, data) -> { kind, calls: [{name, args}], corrected: string|null } */
  function route(text, data) {
    var raw = tokenise(text);
    if (!raw.length) return { kind: 'empty', calls: [], corrected: null };
    var plain = raw.join(' ');
    if (RE.greeting.test(plain)) return { kind: 'greeting', calls: [], corrected: null };
    if (RE.thanks.test(plain)) return { kind: 'thanks', calls: [], corrected: null };
    if (RE.help.test(plain)) return { kind: 'help', calls: [], corrected: null };
    /* before spelling correction: "demo" is a page of this site */
    if (RE.demo.test(plain) && !RE.pubs.test(plain) && !RE.reposStrong.test(plain) && (data.site.demos || []).length) {
      var topic = /\b(cognizant|valuation|follow the number|bracket|strong but blocked|3d stress|mech eng dna)/.exec(plain);
      return { kind: 'tools', calls: [{ name: 'demos', args: topic ? { topic: /^(strong|3d|mech)/.test(topic[1]) ? 'bracket' : topic[1] } : {} }], corrected: null };
    }

    var fixed = correctTokens(raw, data.vocabulary);
    var tokens = fixed.tokens;
    var n = tokens.join(' ');
    var corrected = fixed.changed ? n : null;
    var calls = [];
    function call(name, args) {
      var clean = {};
      Object.keys(args || {}).forEach(function (k) { if (args[k] != null && args[k] !== '' && args[k] !== false) clean[k] = args[k]; });
      calls.push({ name: name, args: clean });
    }

    /* topic, publication type, years, counts */
    var topic = null, topicWords = [];
    TOPIC_PATTERNS.forEach(function (tp) {
      var m = n.match(tp[1]);
      if (m && !topic) { topic = tp[0]; topicWords = m[0].split(' '); }
    });
    var pubType = null;
    TYPE_PATTERNS.forEach(function (tp) { if (!pubType && tp[1].test(n)) pubType = tp[0]; });

    var year = null, yearFrom = null, yearTo = null, m;
    if ((m = n.match(RE.yearBetween))) {
      yearFrom = parseInt(m[1] || m[3], 10); yearTo = parseInt(m[2] || m[4], 10);
    } else if ((m = n.match(RE.yearBefore))) {
      yearTo = parseInt(m[2], 10) - (/^(before|prior to|earlier than)$/.test(m[1]) ? 1 : 0);
    } else if ((m = n.match(RE.yearAfter))) {
      yearFrom = parseInt(m[2] || m[4], 10) + (/^(after|later than)$/.test(m[1] || '') ? 1 : 0);
    } else if ((m = n.match(RE.year))) {
      year = parseInt(m[0], 10);
    }
    var hasYear = !!(year || yearFrom || yearTo);
    var limit = null, limitWord = [];
    if ((m = n.match(RE.count))) {
      var asked = parseInt(m[1] || m[2], 10);
      if (asked >= 1) { limit = Math.min(asked, 25); limitWord = [m[1] || m[2]]; }
    }
    var oldest = RE.oldest.test(n) && !/\bfirst (author|name)\b/.test(n);

    var names = memberNameTokens(data);
    /* "Hemanta's" arrives here as "hemantas" */
    function nameOf(t) { return names[t] ? t : (names[stem(t)] ? stem(t) : null); }
    var namedMember = tokens.some(nameOf);

    var is = {
      pubs: RE.pubs.test(n) || !!pubType,
      repos: RE.repos.test(n),
      equipment: RE.equipment.test(n) || RE.labHas.test(n),
      people: RE.people.test(n),
      aboutPi: RE.aboutPi.test(n),
      contact: RE.contact.test(n),
      joining: RE.joining.test(n),
      news: RE.news.test(n),
      latest: RE.latest.test(n),
      research: RE.research.test(n),
      funding: RE.funding.test(n),
      resources: RE.resources.test(n),
      citations: RE.citations.test(n)
    };

    /* resolve overlaps between intents */
    if (is.equipment && !RE.reposStrong.test(n)) is.repos = false;          // "what software does the lab use"
    if (RE.reposStrong.test(n) && !RE.labHas.test(n) && !/\b(equipment|facilit|instrument|furnace|printer)/.test(n)) is.equipment = false;
    if (is.pubs && !RE.equipmentStrong.test(n) && !RE.labHas.test(n)) is.equipment = false;   // "papers on 3D printing"
    if (is.joining) { is.people = false; is.equipment = false; }             // "how can students join the lab"
    if (is.pubs) { is.research = false; is.news = false; }                   // "research papers", "latest papers"
    if (is.repos) { is.research = is.research && !topic && /\bresearch (areas?|interests?|overview)\b/.test(n); is.news = false; }
    if (is.funding && !RE.researchStrong.test(n)) is.research = false;       // "research areas and funding" keeps both
    if (/\b(osf|hardware)\b/.test(n) && is.resources) is.repos = false;        // "open source hardware" is on OSF
    if (is.aboutPi) { is.research = false; }
    if (is.contact && !is.joining && is.aboutPi && !/\b(contact|email|e mail|phone|call|reach|cv|resume)\b/.test(n)) is.contact = false;
    /* "What is Hemanta's email?" is about that member, not about Dr. Alaie */
    var memberContact = namedMember && is.contact && !is.joining && RE.contactDetail.test(n);
    if (memberContact) is.contact = false;

    /* one drop list for every tool call of this question */
    var noiseKeys = ['ranges'];
    if (is.pubs || pubType) noiseKeys.push('publications', 'types');
    if (is.repos) noiseKeys.push('repositories');
    if (is.equipment) noiseKeys.push('equipment');
    if (is.people || is.aboutPi || namedMember) noiseKeys.push('people');
    if (is.contact || memberContact) noiseKeys.push('contact');
    if (is.funding) noiseKeys.push('funding');
    if (is.news) noiseKeys.push('news');
    if (is.research) noiseKeys.push('research');
    if (is.citations) noiseKeys.push('citations');
    var baseDrop = limitWord.slice();
    function rest(extra) { return residual(tokens, noiseKeys, baseDrop.concat(extra || [])); }

    if (is.news) call('news', { limit: limit });
    if (is.contact) call('contact_and_opportunities', {});
    if (is.equipment) call('lab_equipment', { query: rest(topicWords) });
    if (is.aboutPi) {
      call('people', { status: 'pi' });
    } else if (is.people || memberContact || (namedMember && !is.pubs && !is.repos)) {
      var who = tokens.map(nameOf).filter(Boolean).join(' ');
      var wantAlumni = RE.alumni.test(n), wantCurrent = RE.current.test(n);
      call('people', {
        query: who,
        status: who || wantAlumni === wantCurrent ? null : (wantAlumni ? 'alumni' : 'current'),
        contact: memberContact
      });
    }
    if (is.research) call('research_overview', { area: topic });           // the overview includes funding
    else if (is.funding) call('research_overview', { section: 'funding' });
    else if (is.resources && !is.repos) call('research_overview', { section: 'resources' });

    if (is.repos) {
      var category = null, catWords = [];
      CATEGORY_PATTERNS.forEach(function (cp) {
        var cm = n.match(cp[1]);
        if (cm && !category) { category = cp[0]; catWords = cm[0].split(' '); }
      });
      var repoQuery = rest(topicWords.concat(catWords));
      if (!category && topic === 'machine-learning' && !repoQuery) {
        /* "ML code": both machine-learning categories of the catalogue */
        call('list_repositories', { category: 'ml-methods', limit: limit });
        call('list_repositories', { category: 'llm', limit: limit });
      } else {
        call('list_repositories', { query: repoQuery || (topic && !category ? topicWords.join(' ') : ''), category: category, limit: limit });
      }
    }

    /* "featured projects", "nitinol project", "agent project": only when nothing else was asked */
    if (!calls.length && !is.pubs && !is.citations && !hasYear && RE.projects.test(n) && (!topic || topic === 'machine-learning')) {
      noiseKeys.push('repositories');
      var projectQuery = rest(['featured', 'selected', 'highlighted', 'highlights', 'main', 'key', 'latest', 'recent', 'current', 'new', 'research']);
      if (projectQuery && !(data.projects || []).some(function (p) {
        var words = tokenise([p.title, (p.keywords || []).join(' '), (p.tools || []).join(' '), (p.repos || []).map(function (r) { return r.name; }).join(' ')].join(' '));
        return tokenise(projectQuery).every(function (t) { return bestMatch(t, words) > 0; });
      })) call('list_repositories', { query: projectQuery, limit: limit });
      else call('list_repositories', { query: projectQuery, featured: true, limit: limit });
    }

    var wantPubs = is.pubs || (!calls.length && (topic || hasYear)) || (is.research && topic);
    var pubQuery = wantPubs ? rest(topicWords) : '';
    /* A citation question with nothing else to look up is answered by the note alone */
    if (is.citations && (!calls.length || (calls.length === 1 && calls[0].name === 'contact_and_opportunities' && /\bscholar\b/.test(n))) &&
        !pubQuery && !topic && !hasYear && !pubType) {
      return { kind: 'citations', calls: [], corrected: corrected };
    }
    if (wantPubs) {
      call('search_publications', {
        query: pubQuery,
        topic: topic,
        type: pubType,
        year: year,
        yearFrom: yearFrom,
        yearTo: yearTo,
        featured: RE.featured.test(n),
        sort: oldest ? 'oldest' : null,
        limit: limit
      });
    }

    if (!calls.length && is.latest) call('news', { limit: limit });
    if (calls.length) return { kind: 'tools', calls: calls, corrected: corrected };

    /* "What courses does he teach?": the site has no teaching page, only course repositories */
    if (CATEGORY_PATTERNS[0][1].test(n)) {
      return { kind: 'tools', calls: [{ name: 'list_repositories', args: { category: 'teaching' } }], corrected: corrected };
    }
    /* Only Dr. Alaie's name: show his profile */
    if (RE.piOnly.test(n)) return { kind: 'tools', calls: [{ name: 'people', args: { status: 'pi' } }], corrected: corrected };
    if (is.citations) return { kind: 'citations', calls: [], corrected: corrected };

    /* No intent recognised: try the remaining words as a search of the site.
       Bare numbers ("2+2") are not searched. */
    var q = residual(tokens.filter(function (t) { return !/^\d+$/.test(t); }), ['none']);
    if (q) return { kind: 'search', calls: [], query: q, corrected: corrected };
    return { kind: 'unknown', calls: [], corrected: corrected };
  }

  /* ---- 6. Formatters (tool result -> HTML) ------------------------------ */
  function authorsHtml(authors) {
    var list = authors.slice(0, 4).map(function (a) {
      return /\bAlaie\b/.test(a) ? '<strong>' + esc(a) + '</strong>' : esc(a);
    });
    var hidden = authors.slice(4);
    if (hidden.length) {
      /* never hide the PI behind "et al." */
      var pi = hidden.filter(function (a) { return /\bAlaie\b/.test(a); })[0];
      if (pi) list.push('<strong>' + esc(pi) + '</strong>');
      list.push('et al.');
    }
    return list.join(', ');
  }

  function typeCounts(byType) {
    return Object.keys(byType).map(function (type) {
      var label = TYPE_LABELS[type] || [type, type];
      return byType[type] + ' ' + (byType[type] === 1 ? label[0] : label[1]);
    }).join(', ');
  }

  function pubLink(r) {
    var p = [];
    if (r.topic) p.push('topic=' + encodeURIComponent(r.topic));
    if (r.type) p.push('type=' + encodeURIComponent(r.type));
    if (r.year) p.push('year=' + encodeURIComponent(r.year));
    if (r.yearFrom) p.push('from=' + encodeURIComponent(r.yearFrom));
    if (r.yearTo) p.push('to=' + encodeURIComponent(r.yearTo));
    if (r.pageQuery) p.push('q=' + encodeURIComponent(r.pageQuery));
    return PAGES.publications + (p.length ? '?' + p.join('&') : '');
  }

  var FORMATTERS = {
    demos: function (r) {
      if (!r.demos.length) return '<p>There is no demo on the site yet.</p>';
      return '<p>' + (r.demos.length === 1 ? 'There is an interactive AI demo' : 'There are ' + r.demos.length + ' interactive AI demos') + ' on this site:</p><ul class="sc-list">' + r.demos.map(function (x) {
        return '<li class="sc-item">' + link(x.url, x.title, 'sc-item__title') + '<span class="sc-item__text">' + esc(x.text) + '</span>' +
          '<span class="sc-item__meta">' + esc(x.note) + '</span></li>';
      }).join('') + '</ul><p>' + link(PAGES.demo, 'Open the AI Demo', 'sc-more') + '</p>';
    },

    search_publications: function (r) {
      var filters = [];
      if (r.query) filters.push('matching <strong>' + esc(r.query) + '</strong>');
      if (r.topicLabel) filters.push('tagged <strong>' + esc(r.topicLabel) + '</strong>');
      if (r.year) filters.push('from <strong>' + esc(r.year) + '</strong>');
      else if (r.yearFrom && r.yearTo) filters.push('from <strong>' + esc(r.yearFrom) + '</strong> to <strong>' + esc(r.yearTo) + '</strong>');
      else if (r.yearFrom) filters.push('from <strong>' + esc(r.yearFrom) + '</strong> onwards');
      else if (r.yearTo) filters.push('up to <strong>' + esc(r.yearTo) + '</strong>');
      var label = r.type && TYPE_LABELS[r.type] ? TYPE_LABELS[r.type] : ['publication', 'publications'];
      var one = (r.featured ? 'selected ' : '') + label[0], many = (r.featured ? 'selected ' : '') + label[1];
      var filtered = filters.length || r.featured || r.type;
      if (!r.total) {
        return '<p>I found no ' + many + ' ' + (filters.join(' ') || 'for that') + ' in the list on this site (' + esc(r.totalInList) + ' entries). ' +
          'You can browse the full list on the ' + link(PAGES.publications, 'Publications page') +
          (r.scholarUrl ? ' or on ' + link(r.scholarUrl, 'Google Scholar') : '') + '.</p>';
      }
      var shown = r.results.length;
      var order = r.sort === 'relevance' ? 'Top ' + shown + ':' : 'The ' + shown + (r.sort === 'oldest' ? ' oldest:' : ' most recent:');
      var lead;
      if (!filtered) {
        lead = 'The publication list on this site has <strong>' + r.total + ' entries</strong> (' + esc(typeCounts(r.byType)) + '). ' +
          (r.total > shown ? order : (r.sort === 'oldest' ? 'Oldest first:' : ''));
      } else {
        lead = 'I found <strong>' + plural(r.total, one, many) + '</strong>' + (filters.length ? ' ' + filters.join(' ') : '') + '.' +
          (r.total > shown ? ' ' + order : (r.sort === 'oldest' && r.total > 1 ? ' Oldest first:' : ''));
        if (r.query && r.coverage < 1) lead += ' <span class="sc-muted">(These match only some of the words you used.)</span>';
      }
      var items = r.results.map(function (p) {
        return '<li class="sc-item">' + link(p.url, p.title, 'sc-item__title') +
          '<span class="sc-item__meta">' + authorsHtml(p.authors) + '</span>' +
          '<span class="sc-item__meta"><em>' + esc(p.venue) + '</em>, ' + esc(p.year) +
          (p.featured ? ' <span class="sc-badge">Selected</span>' : '') + '</span>' +
          (p.code ? '<span class="sc-item__meta">' + link(p.code, 'Code on GitHub') + '</span>' : '') + '</li>';
      }).join('');
      /* A filtered link is only offered when the Publications page shows the same set */
      var pageFilter = r.pageLinkFiltered && (r.topic || r.type || r.year || r.yearFrom || r.yearTo || r.pageQuery);
      var more = pageFilter
        ? link(pubLink(r), r.total > shown ? 'See all ' + r.total + ' on the Publications page' : 'Open on the Publications page', 'sc-more')
        : link(PAGES.publications, r.featured && !filters.length && !r.type ? 'Selected publications on the Publications page' : 'Browse the Publications page', 'sc-more');
      return '<p>' + lead + '</p><ol class="sc-list">' + items + '</ol><p>' + more + '</p>';
    },

    list_repositories: function (r) {
      var filters = [];
      if (r.query) filters.push('matching <strong>' + esc(r.query) + '</strong>');
      if (r.categoryLabel) filters.push('in <strong>' + esc(r.categoryLabel) + '</strong>');
      if (!r.total) {
        return '<p>I found no repository ' + (filters.join(' ') || 'for that') + ' among the ' + esc(r.totalInList) + ' catalogued on this site. ' +
          'See the ' + link(PAGES.software, 'Software & ML page') +
          (r.profileUrl ? ' or the ' + link(r.profileUrl, 'GitHub profile') : '') + '.</p>';
      }
      var lead = r.featuredOnly
        ? 'This site catalogues <strong>' + esc(r.totalInList) + ' public repositories</strong>. ' + (r.total > r.results.length ? r.results.length + ' of the ' + r.total + ' featured ones:' : 'The featured ones:')
        : 'I found <strong>' + plural(r.total, 'repository', 'repositories') + '</strong> ' + filters.join(' ') + '.' +
          (r.total > r.results.length ? ' Top ' + r.results.length + ':' : '') +
          (r.query && r.coverage < 1 ? ' <span class="sc-muted">(These match only some of the words you used.)</span>' : '');
      var items = r.results.map(function (repo) {
        var meta = [esc(repo.categoryLabel)];
        if (repo.language && repo.language !== 'PDF' && repo.language !== 'Markdown') meta.push(esc(repo.language));
        if (repo.updated) meta.push('updated ' + esc(repo.updated));
        return '<li class="sc-item">' + link(repo.url, repo.title, 'sc-item__title') +
          '<span class="sc-item__meta">' + meta.join(' · ') + '</span>' +
          '<span class="sc-item__text">' + esc(repo.description) + '</span>' +
          (repo.project ? '<span class="sc-item__meta">Featured project: ' + link(repo.project.url, repo.project.title) + (repo.project.status ? ' <span class="sc-badge">' + esc(repo.project.status) + '</span>' : '') + '</span>' : '') +
          (repo.relatedPublication ? '<span class="sc-item__meta">' + (repo.isPaperCode ? 'Code for paper: ' : 'Related paper: ') + link('https://doi.org/' + repo.relatedPublication, 'doi:' + repo.relatedPublication) + '</span>' : '') +
          '</li>';
      }).join('');
      return '<p>' + lead + '</p><ol class="sc-list">' + items + '</ol><p>' +
        (r.featured || r.featuredOnly ? link(PAGES.projects, 'Featured projects, with schematics', 'sc-more') : link(PAGES.software, 'All software on the Software & ML page', 'sc-more')) + '</p>';
    },

    lab_equipment: function (r) {
      if (!r.groups.length) {
        return '<p>The lab description on this site lists no equipment. See the ' + link(PAGES.facilities, 'Lab & Team page') + '.</p>';
      }
      var lead;
      if (r.fallback) {
        lead = 'I found nothing matching <strong>' + esc(r.query) + '</strong> in the lab description on this site. The full equipment list has <strong>' + r.groups.length + ' groups</strong>:';
      } else if (r.query) {
        var hit = r.query.split(' ').filter(function (t) { return (r.unmatched || []).indexOf(t) === -1; }).join(' ');
        lead = 'Lab equipment matching <strong>' + esc(hit) + '</strong>:';
        if (r.unmatched && r.unmatched.length) {
          lead += ' <span class="sc-muted">(Nothing in the lab description matches “' + esc(r.unmatched.join(' ')) + '”.)</span>';
        }
      } else {
        lead = 'The lab page lists equipment in <strong>' + r.groups.length + ' groups</strong>:';
      }
      var groups = r.groups.map(function (g) {
        return '<li class="sc-item"><span class="sc-item__title">' + esc(g.name) + '</span>' +
          '<ul class="sc-bullets">' + g.items.map(function (it) { return '<li>' + esc(it) + '</li>'; }).join('') + '</ul></li>';
      }).join('');
      return '<p>' + lead + '</p><ul class="sc-list">' + groups + '</ul><p>' +
        link(PAGES.facilities, 'Facilities and lab layout on the Lab & Team page', 'sc-more') + '</p>';
    },

    people: function (r) {
      if (!r.people.length) {
        return '<p>I found nobody matching that on the team page of this site. See the ' + link(PAGES.team, 'Lab & Team page') + '.</p>';
      }
      var statusLabel = { pi: 'Principal investigator', current: 'Current member', alumni: 'Alumni' };
      var lead = r.query || r.status
        ? (r.people.length === 1 ? 'Here is what the site says:' : 'I found ' + plural(r.people.length, 'person', 'people') + ':')
        : 'The team page lists the principal investigator and ' + plural(r.totalPeople - 1, 'team member') + ':';
      var single = r.people.length === 1;
      var items = r.people.map(function (p) {
        var bio = single ? p.bio : p.bio.slice(0, 1);
        var contact = [];
        if (p.email) contact.push(link('mailto:' + p.email, p.email));
        if (p.phone) contact.push(esc(p.phone));
        p.links.forEach(function (l) { contact.push(link(l.url, l.label)); });
        return '<li class="sc-item"><span class="sc-item__title">' + esc(p.name) + '</span>' +
          '<span class="sc-item__meta">' + esc(p.role) + ' <span class="sc-badge">' + esc(statusLabel[p.status] || p.status) + '</span></span>' +
          bio.map(function (b) { return '<span class="sc-item__text">' + esc(b) + '</span>'; }).join('') +
          (contact.length ? '<span class="sc-item__meta">' + contact.join(' · ') + '</span>' : '') +
          (r.contactAsked && p.status !== 'pi' && !p.email
            ? '<span class="sc-item__text">This site lists no email address or phone number for ' + esc(p.name) + '.' +
              (r.labEmail ? ' The lab can be reached through Dr. Alaie at ' + link('mailto:' + r.labEmail, r.labEmail) + '.' : '') + '</span>'
            : '') + '</li>';
      }).join('');
      return '<p>' + lead + '</p><ul class="sc-list">' + items + '</ul><p>' + link(PAGES.team, 'Team on the Lab & Team page', 'sc-more') + '</p>';
    },

    research_overview: function (r) {
      var h = [];
      if (r.area) {
        h.push('<p><strong>' + esc(r.area.label) + '</strong> is one of the research areas on this site, with ' +
          plural(r.area.publications, 'publication') + ' tagged in the publication list. ' +
          (r.area.onResearchPage ? link(PAGES.research + '#' + r.area.slug, 'Read about this area', 'sc-more') : '') + '</p>');
      }
      if (r.section === 'overview' && !r.area) {
        if (r.overview) h.push('<p>' + esc(r.overview) + '</p>');
        if (r.areas && r.areas.length) {
          h.push('<p class="sc-label">Research areas</p><ul class="sc-tags">' + r.areas.map(function (a) {
            return '<li>' + link(a.onResearchPage ? PAGES.research + '#' + a.slug : PAGES.publications + '?topic=' + a.slug,
              a.label + ' (' + a.publications + ')', 'sc-tag') + '</li>';
          }).join('') + '</ul><p class="sc-muted">Numbers are publications tagged with each area.</p>');
        }
        if (r.interests && r.interests.length) {
          h.push('<p class="sc-label">Current interests</p><ul class="sc-bullets">' +
            r.interests.map(function (i) { return '<li>' + esc(i) + '</li>'; }).join('') + '</ul>');
        }
      }
      if (r.funding && (r.section === 'funding' || !r.area)) {
        if (r.funding.length) {
          h.push('<p class="sc-label">Sponsored research</p><ul class="sc-list">' + r.funding.map(function (f) {
            return '<li class="sc-item"><span class="sc-item__title">' + esc(f.title) + '</span>' +
              '<span class="sc-item__meta">' + [f.agency, f.mechanism, f.role ? 'Role: ' + f.role : '', f.period].filter(Boolean).map(esc).join(' · ') + '</span></li>';
          }).join('') + '</ul>');
        } else if (r.section === 'funding') {
          h.push('<p>The site lists no sponsored research.</p>');
        }
      }
      if (r.resources && r.resources.length && (r.section === 'resources' || !r.area)) {
        h.push('<p class="sc-label">Open resources</p><ul class="sc-bullets">' +
          r.resources.map(function (x) { return '<li>' + link(x.url, x.label) + '</li>'; }).join('') + '</ul>');
      }
      var page = r.section === 'funding' ? PAGES.funding : (r.section === 'resources' ? PAGES.resources : PAGES.research);
      if (!r.area) h.push('<p>' + link(page, 'More on the Research page', 'sc-more') + '</p>');
      return h.join('');
    },

    contact_and_opportunities: function (r) {
      var h = [];
      if (r.opportunities.length) {
        h.push('<p class="sc-label">Openings</p>' + r.opportunities.map(function (t) { return '<p>' + esc(t) + '</p>'; }).join(''));
      }
      var rows = [];
      if (r.email) rows.push('<li>Email: ' + link('mailto:' + r.email, r.email) + '</li>');
      if (r.phone) rows.push('<li>Phone: ' + esc(r.phone) + '</li>');
      var where = [r.department, r.university].filter(Boolean).join(', ');
      if (r.title) rows.push('<li>' + esc(r.name) + ', ' + esc(r.title) + '</li>');
      if (where) rows.push('<li>Affiliation: ' + esc(where) + '</li>');
      h.push('<p class="sc-label">Contact</p><ul class="sc-bullets">' + rows.join('') + '</ul>');
      if (r.links.length) {
        h.push('<ul class="sc-tags">' + r.links.map(function (l) { return '<li>' + link(l.url, l.label, 'sc-tag') + '</li>'; }).join('') + '</ul>');
      }
      h.push('<p>' + link(PAGES.join, 'Join & Contact page', 'sc-more') + '</p>');
      return h.join('');
    },

    news: function (r) {
      if (!r.items.length) return '<p>There are no news items on the site yet. See the ' + link(PAGES.news, 'News page') + '.</p>';
      var lead = 'The News page has ' + plural(r.total, 'item') + '. ' + (r.total > r.items.length ? 'The ' + r.items.length + ' newest:' : 'Newest first:');
      return '<p>' + lead + '</p><ul class="sc-list">' + r.items.map(function (n) {
        return '<li class="sc-item"><span class="sc-item__date">' + esc(n.displayDate || n.date) + '</span>' +
          '<span class="sc-item__text">' + esc(n.text) + '</span></li>';
      }).join('') + '</ul><p>' + link(PAGES.news, 'All news', 'sc-more') + '</p>';
    }
  };

  function argSummary(args) {
    var keys = Object.keys(args || {});
    if (!keys.length) return '';
    return keys.map(function (k) { return k + ': ' + args[k]; }).join(', ');
  }

  function resultSummary(name, result) {
    if (!result) return '';
    if (typeof result.total === 'number') return plural(result.total, 'match', 'matches');
    if (result.groups) return plural(result.groups.length, 'group');
    if (result.people) return plural(result.people.length, 'person', 'people');
    if (name === 'research_overview') return 'section: ' + result.section;
    if (name === 'contact_and_opportunities') return 'contact details';
    return '';
  }

  /* The visible, collapsible "tool used" chip */
  function toolChip(callResult) {
    var summary = argSummary(callResult.args);
    var tool = TOOL_INDEX[callResult.name];
    return '<details class="sc-tool"><summary><span class="sc-tool__icon" aria-hidden="true"></span>' +
      '<span class="sc-tool__name">' + esc(callResult.name) + '</span>' +
      (summary ? '<span class="sc-tool__args"> · ' + esc(summary) + '</span>' : '') + '</summary>' +
      '<div class="sc-tool__body">' +
      (tool ? '<p>' + esc(tool.description) + '</p>' : '') +
      '<p><span class="sc-tool__k">Arguments</span> <code>' + esc(JSON.stringify(callResult.args)) + '</code></p>' +
      (callResult.error ? '<p><span class="sc-tool__k">Error</span> ' + esc(callResult.error) + '</p>'
        : '<p><span class="sc-tool__k">Returned</span> ' + esc(resultSummary(callResult.name, callResult.result)) + '</p>') +
      '<p class="sc-muted">Source: this website\'s data files.</p></div></details>';
  }

  function suggestionButtons(list) {
    return '<div class="sc-suggest">' + list.map(function (q) {
      return '<button type="button" class="sc-chip">' + esc(q) + '</button>';
    }).join('') + '</div>';
  }

  function wrap(inner) { return '<div class="sc-answer">' + inner + '</div>'; }

  function introHtml() {
    return wrap('<p><strong>Ask about Dr. Alaie\'s research.</strong> I look things up in this website\'s own content: publications, GitHub repositories, lab equipment, team, funding, news and contact details.</p>' +
      '<p class="sc-muted">Preview: no AI model is connected yet, so I can only answer from what is on this site.</p>' +
      suggestionButtons(CONFIG.examples));
  }

  function fallbackHtml(email, note) {
    return wrap((note || '') +
      '<p>I can\'t answer that. This is a preview assistant with no AI model behind it: it can only look things up in this website\'s content (publications, repositories, lab equipment, team, funding, news and contact details).</p>' +
      '<p>You could try one of these:</p>' + suggestionButtons(CONFIG.examples) +
      '<p>For anything else, please email ' + link('mailto:' + email, email) + '.</p>');
  }

  function dataErrorHtml() {
    return wrap('<p>Sorry, I could not load this website\'s data files just now, so I cannot look anything up.</p>' +
      '<p>Meanwhile you can find the publications on ' + link(CONFIG.fallbackScholar, 'Google Scholar') + ', the code on ' +
      link(CONFIG.fallbackGithub, 'GitHub') + ', or email ' + link('mailto:' + CONFIG.fallbackEmail, CONFIG.fallbackEmail) + '.</p>');
  }

  function correctionNote(original, corrected) {
    if (!corrected || corrected === normalise(original)) return '';
    return '<p class="sc-muted">Reading your question as “' + esc(corrected) + '”.</p>';
  }

  /* ---- 7. Local answer: route -> run tools -> format -------------------- */
  function hasHits(name, result) {
    if (name === 'lab_equipment') return result.groups.length > 0 && !result.fallback;
    if (name === 'people') return result.people.length > 0;
    return result.total > 0;
  }

  /* Used when no intent was recognised: search every searchable collection
     and keep only confident matches (all words found). */
  function siteSearch(query) {
    var names = ['search_publications', 'list_repositories', 'lab_equipment', 'people'];
    /* strongOnly: every word must match a title, name, topic, author or venue.
       A generic word that only occurs in an abstract or a description is not a hit. */
    return Promise.all(names.map(function (name) { return runTool(name, { query: query }, { strongOnly: true }); })).then(function (all) {
      return all.filter(function (c) { return hasHits(c.name, c.result) && c.result.coverage === 1; });
    });
  }

  /* answerLocally(text) -> Promise<{ html, calls: [{name, args, result}], kind }> */
  function answerLocally(text) {
    return loadData().then(function (data) {
      var email = (data.site.profile || {}).email || CONFIG.fallbackEmail;
      var routed = route(text, data);
      var note = correctionNote(text, routed.corrected);
      var scholar = data.publications.scholarUrl;
      if (routed.kind === 'citations') {
        return {
          kind: 'citations', calls: [],
          html: wrap(note + '<p>This site\'s data has no citation counts, h-index or journal impact factors, so I cannot answer that.' +
            (scholar ? ' ' + link(scholar, 'Google Scholar') + ' has Dr. Alaie\'s citation metrics.' : '') + '</p>' +
            '<p>' + link(PAGES.publications, 'Browse the Publications page', 'sc-more') + '</p>')
        };
      }
      if (RE.citations.test(normalise(text))) {
        note += '<p class="sc-muted">Note: this site\'s data has no citation counts or impact metrics, so I cannot rank anything by citations' +
          (scholar ? ' (' + link(scholar, 'Google Scholar') + ' has those)' : '') + '.</p>';
      }

      if (routed.kind === 'empty') {
        return { kind: 'empty', calls: [], html: wrap('<p>Please type a question, for example:</p>' + suggestionButtons(CONFIG.examples)) };
      }
      if (routed.kind === 'greeting' || routed.kind === 'help') {
        return {
          kind: routed.kind, calls: [],
          html: wrap('<p>Hello. I am a preview assistant for this website. I can look up Dr. Alaie\'s publications, GitHub repositories, lab equipment, team, research areas and funding, news, and contact details. Try one of these:</p>' +
            suggestionButtons(CONFIG.examples))
        };
      }
      if (routed.kind === 'thanks') {
        return { kind: 'thanks', calls: [], html: wrap('<p>You\'re welcome. Ask another question any time.</p>') };
      }

      var pending = routed.kind === 'search'
        ? siteSearch(routed.query)
        : Promise.all(routed.calls.map(function (c) { return runTool(c.name, c.args); }));

      return pending.then(function (results) {
        if (!results.length) return { kind: 'unknown', calls: [], html: fallbackHtml(email, note) };
        var intro = routed.kind === 'search'
          ? '<p class="sc-muted">I was not sure what you meant, so I searched the site for “' + esc(routed.query) + '”.</p>' : '';
        var blocks = results.map(function (c) {
          return '<section class="sc-block">' + FORMATTERS[c.name](c.result, c.args) + toolChip(c) + '</section>';
        }).join('');
        return { kind: routed.kind, calls: results, html: wrap(note + intro + blocks) };
      });
    }).catch(function () {
      return { kind: 'error', calls: [], html: dataErrorHtml() };
    });
  }

  /* ---- 8. Optional backend (off while CONFIG.backendUrl is null) ---------
     Protocol (documented in docs/CHATBOT.md):
       POST backendUrl  { messages: [...], tools: getToolDefinitions() }
       -> { text: "…" }                              final answer, or
       -> { tool_calls: [{ id, name, arguments }] }  run here, then POST again
     The model's text is shown as text (never as HTML). */
  function answerWithBackend(transcript) {
    var messages = transcript.slice();
    var used = [];
    function round(n) {
      return fetch(CONFIG.backendUrl, {
        method: 'POST',
        credentials: CONFIG.backendCredentials,
        headers: Object.assign({ 'Content-Type': 'application/json' }, CONFIG.backendHeaders || {}),
        body: JSON.stringify({ messages: messages, tools: getToolDefinitions() })
      }).then(function (res) {
        if (!res.ok) throw new Error('Backend HTTP ' + res.status);
        return res.json();
      }).then(function (reply) {
        var toolCalls = Array.isArray(reply.tool_calls) ? reply.tool_calls : [];
        if (!toolCalls.length || n >= CONFIG.maxToolRounds) {
          return { text: String(reply.text == null ? '' : reply.text), calls: used };
        }
        messages.push({ role: 'assistant', content: reply.text || '', tool_calls: toolCalls });
        return Promise.all(toolCalls.map(function (tc) {
          return runTool(tc.name, tc.arguments).catch(function (err) {
            return { name: tc.name, args: {}, result: null, error: String(err && err.message || err) };
          }).then(function (done) {
            used.push(done);
            messages.push({
              role: 'tool', tool_call_id: tc.id, name: tc.name,
              content: JSON.stringify(done.error ? { error: done.error } : done.result)
            });
          });
        })).then(function () { return round(n + 1); });
      });
    }
    return round(0);
  }

  function htmlToText(html) {
    var doc = new DOMParser().parseFromString('<div>' + html + '</div>', 'text/html');
    Array.prototype.forEach.call(doc.querySelectorAll('details, button'), function (el) { el.remove(); });
    Array.prototype.forEach.call(doc.querySelectorAll('li, p, span.sc-item__meta, span.sc-item__text'), function (el) {
      el.appendChild(doc.createTextNode('\n'));
    });
    return (doc.body.textContent || '').replace(/[ \t]+/g, ' ').replace(/\n\s*\n+/g, '\n').trim();
  }

  /* ---- 9. Conversation storage (sessionStorage: this browser tab only) -- */
  function readHistory() {
    try {
      var raw = window.sessionStorage.getItem(CONFIG.storageKey);
      var list = raw ? JSON.parse(raw) : [];
      if (!Array.isArray(list)) return [];
      return list.filter(function (m) {
        return m && (m.role === 'user' || m.role === 'ai') && (typeof m.text === 'string' || typeof m.html === 'string');
      });
    } catch (e) { return []; }
  }

  function writeHistory(list) {
    try {
      window.sessionStorage.setItem(CONFIG.storageKey, JSON.stringify(list.slice(-CONFIG.maxStoredMessages)));
    } catch (e) { /* storage unavailable: the chat still works */ }
  }

  function clearHistory() {
    try { window.sessionStorage.removeItem(CONFIG.storageKey); } catch (e) { /* ignore */ }
  }

  /* ---- 10. Deep Chat integration ---------------------------------------- */
  var vendorPromise = null;

  function loadDeepChat() {
    if (window.customElements && window.customElements.get('deep-chat')) return Promise.resolve();
    if (!vendorPromise) {
      vendorPromise = new Promise(function (resolve, reject) {
        if (!window.customElements) { reject(new Error('Custom elements are not supported')); return; }
        var settled = false;
        var timer = null;
        function fail(message) {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          vendorPromise = null;          /* a later attempt may retry */
          reject(new Error(message));
        }
        var s = document.createElement('script');
        s.type = 'module';
        s.src = CONFIG.vendorUrl;
        s.onerror = function () { fail('Could not load the chat component'); };
        /* the file arrived but did not define the element (runtime error, truncated file) */
        s.onload = function () {
          setTimeout(function () {
            if (!window.customElements.get('deep-chat')) fail('The chat component did not start');
          }, 0);
        };
        timer = setTimeout(function () { fail('The chat component took too long to load'); }, CONFIG.vendorTimeoutMs);
        document.head.appendChild(s);
        window.customElements.whenDefined('deep-chat').then(function () {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          resolve();
        });
      });
    }
    return vendorPromise;
  }

  /* Styles for the answers; they live inside Deep Chat's shadow root and use
     the site's CSS custom properties, so both themes work without re-rendering. */
  var SHADOW_CSS = [
    ':host{color-scheme:inherit}',
    '#container,#chat-view{background:transparent}',
    '#messages{scrollbar-width:thin;scrollbar-color:var(--border-strong) transparent;padding:4px 2px 8px}',
    '.outer-message-container{font-size:0.9375rem;line-height:1.55}',
    '.message-bubble a{color:inherit}',
    '.ai-message-text a{color:var(--accent)}',
    '.user-message-text{overflow-wrap:anywhere}',
    '.sc-answer{display:block;color:var(--text);overflow-wrap:anywhere;text-align:left}',
    '.sc-answer p{margin:0 0 0.55em}',
    '.sc-answer p:last-child{margin-bottom:0}',
    '.sc-answer a{color:var(--accent);text-decoration:underline;text-decoration-thickness:1px;text-underline-offset:2px}',
    '.sc-answer a:hover{color:var(--accent-hover)}',
    '.sc-answer a:focus-visible,.sc-answer button:focus-visible,.sc-answer summary:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:4px}',
    '.sc-block+.sc-block{margin-top:0.9em;padding-top:0.9em;border-top:1px solid var(--border)}',
    '.sc-muted{color:var(--text-muted);font-size:0.8125rem}',
    '.sc-label{font-size:0.75rem;font-weight:650;letter-spacing:0.06em;text-transform:uppercase;color:var(--text-muted);margin:0.8em 0 0.35em!important}',
    '.sc-block>.sc-label:first-child{margin-top:0!important}',
    '.sc-list{list-style:none;margin:0.5em 0 0.7em;padding:0;display:grid;gap:0.5em}',
    '.sc-item{display:block;padding:0.6em 0.75em;border:1px solid var(--border);border-radius:8px;background:var(--surface)}',
    '.sc-item>*{display:block}',
    '.sc-item__title{font-weight:600;line-height:1.35;color:var(--text)}',
    'a.sc-item__title{text-decoration:none!important;color:var(--text)!important}',
    'a.sc-item__title:hover{color:var(--accent)!important;text-decoration:underline!important}',
    '.sc-item__meta{color:var(--text-muted);font-size:0.8125rem;margin-top:0.2em}',
    '.sc-item__meta strong{color:var(--text);font-weight:600}',
    '.sc-item__text{font-size:0.875rem;margin-top:0.3em}',
    '.sc-item__date{font-size:0.75rem;font-weight:650;letter-spacing:0.05em;text-transform:uppercase;color:var(--accent)}',
    '.sc-badge{display:inline-block;font-size:0.6875rem;font-weight:600;line-height:1;padding:0.25em 0.5em;border-radius:999px;background:var(--accent-soft);color:var(--accent);border:1px solid var(--accent-border);vertical-align:middle;white-space:nowrap}',
    '.sc-bullets{margin:0.3em 0 0.6em;padding-left:1.15em}',
    '.sc-bullets li{margin:0.15em 0;font-size:0.875rem}',
    '.sc-item .sc-bullets{margin-bottom:0}',
    '.sc-tags{list-style:none;display:flex;flex-wrap:wrap;gap:0.4em;margin:0.4em 0 0.6em;padding:0}',
    '.sc-tag{display:inline-block;font-size:0.8125rem;padding:0.25em 0.65em;border:1px solid var(--border-strong);border-radius:999px;text-decoration:none!important;color:var(--text)!important;background:var(--surface)}',
    '.sc-tag:hover{border-color:var(--accent);color:var(--accent)!important}',
    '.sc-more{font-weight:600;font-size:0.875rem;text-decoration:none!important}',
    '.sc-more::after{content:" \\2192"}',
    '.sc-more:hover{text-decoration:underline!important}',
    '.sc-suggest{display:flex;flex-wrap:wrap;gap:0.4em;margin:0.6em 0}',
    '.sc-chip{font:inherit;font-size:0.8125rem;line-height:1.3;text-align:left;padding:0.4em 0.75em;border-radius:999px;border:1px solid var(--border-strong);background:var(--surface);color:var(--text);cursor:pointer}',
    '.sc-chip:hover{border-color:var(--accent);color:var(--accent);background:var(--accent-soft)}',
    '.sc-tool{margin-top:0.6em;font-size:0.75rem;color:var(--text-muted)}',
    '.sc-tool summary{display:inline-flex;align-items:center;gap:0.4em;max-width:100%;cursor:pointer;list-style:none;padding:0.25em 0.65em;border:1px dashed var(--border-strong);border-radius:999px;font-family:var(--font-mono);font-size:0.71875rem;line-height:1.4}',
    '.sc-tool summary::-webkit-details-marker{display:none}',
    '.sc-tool summary:hover{color:var(--text);border-color:var(--text-muted)}',
    '.sc-tool__icon{flex:none;width:0.5em;height:0.5em;border-radius:50%;background:var(--accent)}',
    '.sc-tool__name{color:var(--text);font-weight:600}',
    '.sc-tool__args{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}',
    '.sc-tool[open] summary{border-style:solid}',
    '.sc-tool__body{margin-top:0.45em;padding:0.6em 0.75em;border:1px solid var(--border);border-radius:8px;background:var(--surface)}',
    '.sc-tool__body p{margin:0 0 0.35em}',
    '.sc-tool__body code{font-family:var(--font-mono);font-size:0.71875rem;overflow-wrap:anywhere}',
    '.sc-tool__k{font-weight:600;color:var(--text)}',
    '@media (prefers-reduced-motion:reduce){*{scroll-behavior:auto!important}}'
  ].join('\n');

  /* Send button: a filled accent circle with a white icon once there is text */
  var SUBMIT_BOX = {
    width: '2rem', height: '2rem', borderRadius: '50%', marginBottom: '0.2em', marginRight: '0.45em',
    display: 'flex', alignItems: 'center', justifyContent: 'center', padding: '0', boxSizing: 'border-box'
  };
  var SUBMIT_ICON_ON = { filter: 'brightness(0) invert(1)', opacity: '1', width: '1.05rem', height: '1.05rem' };
  var SUBMIT_ICON_OFF = { filter: 'brightness(0) invert(0.55)', opacity: '1', width: '1.05rem', height: '1.05rem' };

  function chatProperties(options) {
    var compact = !!options.compact;
    return {
      chatStyle: {
        width: '100%', height: '100%', border: 'none', borderRadius: '0', backgroundColor: 'transparent',
        fontFamily: 'var(--font-sans)', fontSize: '0.9375rem', display: 'block'
      },
      auxiliaryStyle: SHADOW_CSS,
      messageStyles: {
        default: {
          shared: {
            outerContainer: { backgroundColor: 'transparent' },
            innerContainer: { width: compact ? '94%' : '92%' },
            bubble: { maxWidth: '88%', borderRadius: '14px', padding: '0.55em 0.85em', marginTop: '10px', lineHeight: '1.5' }
          },
          user: { bubble: { backgroundColor: 'var(--accent-solid)', color: 'var(--on-accent)', borderBottomRightRadius: '4px' } },
          ai: { bubble: { backgroundColor: 'var(--bg-subtle)', color: 'var(--text)', border: '1px solid var(--border)', borderBottomLeftRadius: '4px' } }
        },
        html: {
          shared: {
            bubble: {
              backgroundColor: 'var(--bg-subtle)', color: 'var(--text)', border: '1px solid var(--border)',
              borderRadius: '14px', borderBottomLeftRadius: '4px', padding: '0.8em 0.9em', maxWidth: '100%',
              width: compact ? '100%' : 'auto', boxSizing: 'border-box'
            }
          }
        },
        intro: {
          bubble: {
            backgroundColor: 'var(--bg-subtle)', color: 'var(--text)', border: '1px solid var(--border)',
            borderRadius: '14px', padding: '0.8em 0.9em', maxWidth: '100%'
          }
        },
        error: {
          bubble: { backgroundColor: 'var(--accent-soft)', color: 'var(--text)', border: '1px solid var(--accent-border)', fontSize: '0.875rem' }
        },
        loading: {
          message: { styles: { bubble: { backgroundColor: 'var(--bg-subtle)', color: 'var(--text)', border: '1px solid var(--border)', padding: '0.7em 1.4em 0.7em 1.6em' } } }
        }
      },
      inputAreaStyle: { backgroundColor: 'transparent', borderTop: '1px solid var(--border)', padding: '6px 0 2px' },
      textInput: {
        characterLimit: CONFIG.characterLimit,
        placeholder: { text: options.placeholder || (window.innerWidth < 480 ? 'Ask a question…' : 'Ask about publications, code, the lab…'), style: { color: 'var(--text-muted)' } },
        styles: {
          container: {
            width: 'calc(100% - 20px)', maxWidth: 'none', margin: '8px 10px', borderRadius: '12px',
            border: '1px solid var(--border-strong)', backgroundColor: 'var(--surface)', color: 'var(--text)',
            boxShadow: 'none', fontSize: '0.9375rem'
          },
          text: { padding: '0.7em 3.1em 0.7em 0.9em', color: 'var(--text)' },
          focus: { border: '1px solid var(--accent)', boxShadow: '0 0 0 3px var(--accent-soft)' }
        }
      },
      submitButtonStyles: {
        /* Deep Chat keeps inline styles when the state changes, so every state
           sets the same properties explicitly (the dim look is for "disabled" only). */
        submit: {
          container: {
            default: Object.assign({}, SUBMIT_BOX, { backgroundColor: 'var(--accent-solid)', opacity: '1', cursor: 'pointer' }),
            hover: { backgroundColor: 'var(--accent-solid-hover)' },
            click: { backgroundColor: 'var(--accent-solid-hover)' }
          },
          svg: { styles: { default: SUBMIT_ICON_ON } }
        },
        loading: { container: { default: Object.assign({}, SUBMIT_BOX, { backgroundColor: 'transparent', opacity: '1' }) } },
        stop: { container: { default: Object.assign({}, SUBMIT_BOX, { backgroundColor: 'transparent', opacity: '1' }) } },
        disabled: {
          container: { default: Object.assign({}, SUBMIT_BOX, { backgroundColor: 'var(--bg-subtle)', opacity: '1', cursor: 'default' }) },
          svg: { styles: { default: SUBMIT_ICON_OFF } }
        }
      },
      errorMessages: {
        overrides: { default: 'Sorry, something went wrong. Please try again, or email ' + CONFIG.fallbackEmail + '.' }
      },
      introMessage: { html: introHtml() }
    };
  }

  /* mount(container, options) -> Promise<{ element, ask(text), clear(), focus() }>
     options: { compact: boolean, placeholder: string } */
  function mount(container, options) {
    options = options || {};
    return loadDeepChat().then(function () {
      var chat = document.createElement('deep-chat');
      var props = chatProperties(options);
      Object.keys(props).forEach(function (key) { chat[key] = props[key]; });

      var history = readHistory();
      /* plain-text transcript, only used when a backend is configured */
      var transcript = history.map(function (m) {
        return { role: m.role === 'user' ? 'user' : 'assistant', content: m.text != null ? m.text : htmlToText(m.html) };
      }).filter(function (m) {
        /* tool-chip-only entries have no text; chat APIs reject empty assistant turns */
        return String(m.content == null ? '' : m.content).trim() !== '';
      });
      chat.history = history.map(function (m) {
        return m.html != null ? { role: m.role, html: m.html } : { role: m.role, text: m.text };
      });

      function remember(message) {
        history.push(message);
        if (history.length > CONFIG.maxStoredMessages) history.splice(0, history.length - CONFIG.maxStoredMessages);
        writeHistory(history);
      }

      /* Deep Chat ignores a message submitted while an answer is pending, so
         questions asked through ask() / suggestion chips are queued instead. */
      var busy = false;
      var handlerStarted = true;
      var queue = [];
      function submit(text) {
        text = String(text == null ? '' : text).trim();
        if (!text) return;
        if (busy) { if (queue.length < 5) queue.push(text); return; }
        busy = true;
        handlerStarted = false;
        chat.submitUserMessage({ text: text });
        /* if the component dropped the message, do not stay "busy" for ever */
        setTimeout(function () { if (!handlerStarted) settle(); }, 1500);
      }
      function settle() {
        busy = false;
        if (queue.length) setTimeout(function () { if (!busy && queue.length) submit(queue.shift()); }, 80);
      }

      chat.connect = {
        handler: function (body, signals) {
          busy = true;
          handlerStarted = true;
          var messages = (body && body.messages) || [];
          var last = messages[messages.length - 1] || {};
          var text = String(last.text == null ? '' : last.text).slice(0, CONFIG.characterLimit);
          remember({ role: 'user', text: text });
          transcript.push({ role: 'user', content: text });

          var work = CONFIG.backendUrl
            ? answerWithBackend(transcript).then(function (reply) {
              var chips = reply.calls.map(toolChip).join('');
              transcript.push({ role: 'assistant', content: reply.text });
              return { text: reply.text || 'The assistant returned an empty answer.', html: chips ? wrap(chips) : null };
            })
            : answerLocally(text).then(function (answer) {
              transcript.push({ role: 'assistant', content: htmlToText(answer.html) });
              return { text: null, html: answer.html };
            });

          var pause = new Promise(function (resolve) { setTimeout(resolve, CONFIG.answerDelayMs); });
          Promise.all([work, pause]).then(function (done) {
            var reply = done[0];
            if (reply.text != null) {
              remember({ role: 'ai', text: reply.text });
              if (reply.html) remember({ role: 'ai', html: reply.html });
              signals.onResponse(reply.html ? [{ text: reply.text }, { html: reply.html }] : { text: reply.text });
            } else {
              remember({ role: 'ai', html: reply.html });
              signals.onResponse({ html: reply.html });
            }
          }).catch(function () {
            transcript.pop();
            signals.onResponse({ error: 'Sorry, the assistant could not answer just now. Please try again, or email ' + CONFIG.fallbackEmail + '.' });
          }).then(settle);
        }
      };

      /* suggestion chips inside answers send their own text as a question */
      chat.htmlClassUtilities = {
        'sc-chip': {
          events: {
            click: function (event) {
              var target = event.currentTarget || event.target;
              var label = target && target.textContent ? target.textContent.trim() : '';
              if (label) submit(label);
            }
          }
        }
      };

      var observer = null;
      chat.onComponentRender = function () {
        var root = chat.shadowRoot;
        if (!root) return;
        /* Deep Chat renders typed text as Markdown, which can produce links.
           Drop every link whose scheme is not on the allow-list. */
        if (!observer && window.MutationObserver) {
          observer = new MutationObserver(function () { scrubLinks(root); });
          observer.observe(root, { childList: true, subtree: true });
        }
        scrubLinks(root);
        /* accessibility touches the component does not set itself */
        var input = root.getElementById('text-input');
        if (input) {
          input.setAttribute('role', 'textbox');
          input.setAttribute('aria-multiline', 'true');
          input.setAttribute('aria-label', 'Your question');
        }
        var log = root.getElementById('messages');
        if (log) { log.setAttribute('role', 'log'); log.setAttribute('aria-live', 'polite'); log.setAttribute('aria-label', 'Conversation'); }
        var submit = root.querySelector('.input-button');
        if (submit && !submit.getAttribute('aria-label')) submit.setAttribute('aria-label', 'Send');
      };

      container.textContent = '';
      container.appendChild(chat);
      loadData().catch(function () { /* reported when a question is asked */ });

      return {
        element: chat,
        ask: submit,
        clear: function () {
          history.length = 0; transcript.length = 0; queue.length = 0;
          clearHistory();
          chat.clearMessages(true);
        },
        focus: function () { try { chat.focusInput(); } catch (e) { /* not rendered yet */ } }
      };
    });
  }

  function scrubLinks(root) {
    var links = root.querySelectorAll('a[href]');
    for (var i = 0; i < links.length; i++) {
      var a = links[i];
      if (safeUrl(a.getAttribute('href')) === '#' && a.getAttribute('href') !== '#') {
        a.removeAttribute('href');
        a.removeAttribute('target');
      } else if (a.target === '_blank' && !/noopener/.test(a.rel)) {
        a.rel = 'noopener';
      }
    }
  }

  /* Shown in place of the chat when the component itself cannot load */
  function unavailableHtml() {
    return '<div class="chat-unavailable"><p><strong>The chat could not be loaded.</strong></p>' +
      '<p>You can still find everything on the site: ' +
      '<a href="' + PAGES.publications + '">Publications</a>, <a href="' + PAGES.software + '">Software &amp; ML</a>, ' +
      '<a href="' + PAGES.lab + '">Lab &amp; Team</a>, <a href="' + PAGES.join + '">Join &amp; Contact</a>. ' +
      'Or see <a href="' + esc(CONFIG.fallbackScholar) + '" rel="noopener">Google Scholar</a>, ' +
      '<a href="' + esc(CONFIG.fallbackGithub) + '" rel="noopener">GitHub</a>, or email ' +
      '<a href="mailto:' + esc(CONFIG.fallbackEmail) + '">' + esc(CONFIG.fallbackEmail) + '</a>.</p></div>';
  }

  /* ---- 11. Public API ---------------------------------------------------- */
  window.SiteChat = {
    config: CONFIG,
    tools: TOOLS,
    getToolDefinitions: getToolDefinitions,
    runTool: runTool,
    route: function (text) { return loadData().then(function (data) { return route(text, data); }); },
    answer: answerLocally,
    loadData: loadData,
    loadDeepChat: loadDeepChat,
    mount: mount,
    readHistory: readHistory,
    clearHistory: clearHistory,
    unavailableHtml: unavailableHtml,
    escapeHtml: esc
  };
})();
