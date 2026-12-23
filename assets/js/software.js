/* ==========================================================================
   software.html — Software & Machine Learning
   - Renders machine-learning publications (data/publications.json) and the
     curated repository cards (data/repos.json); the same markup is shipped as
     static HTML in software.html, so the page works when the data cannot load.
   - Category chips + search over the repository cards.
   - Progressive enhancement: refreshes star counts / last-pushed dates from the
     GitHub API for repositories that are ALREADY in data/repos.json. Nothing
     is ever added from the API. Failures are silent.
   The pure render functions are also exported for Node (static pre-rendering).
   ========================================================================== */
(function () {
  'use strict';

  var MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  var HIDDEN_LANGUAGES = { 'PDF': true, 'Markdown': true };
  var COLLAPSED_CATEGORY = 'other';
  var TYPE_LABELS = { journal: 'Journal article', conference: 'Conference paper', preprint: 'Preprint', thesis: 'Dissertation', 'book-chapter': 'Book chapter' };

  function esc(s) {
    return String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  function formatDate(iso) {
    var m = /^(\d{4})-(\d{2})/.exec(iso || '');
    if (!m) return '';
    return MONTHS[parseInt(m[2], 10) - 1] + ' ' + m[1];
  }

  function langSlug(language) {
    return String(language || '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
  }

  /* ---- Publications ------------------------------------------------------ */
  function mlPublications(pubData) {
    return ((pubData && pubData.publications) || []).filter(function (p) {
      return (p.topics || []).indexOf('machine-learning') !== -1;
    });
  }

  /* DOI (lower case) -> repo for the "Code" link. Only the repository marked
     "isPaperCode" counts; "relatedPublication" alone just shows the paper on the card. */
  function codeByDoi(repoData) {
    var map = {};
    ((repoData && repoData.repos) || []).forEach(function (r) {
      if (r.isPaperCode && r.relatedPublication && r.quality !== 'stub') map[String(r.relatedPublication).toLowerCase()] = r;
    });
    return map;
  }

  function authorsHtml(authors) {
    var list = (authors || []).map(function (a) {
      return /\bAlaie\b/i.test(a) ? '<strong>' + esc(a) + '</strong>' : esc(a);
    });
    if (list.length <= 1) return list.join('');
    if (list.length === 2) return list.join(' and ');
    return list.slice(0, -1).join(', ') + ', and ' + list[list.length - 1];
  }

  /* Same row format as compactHtml() in assets/js/publications.js (one format site-wide) */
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

  function typeLabel(p) {
    if (p.type === 'conference' && /^meeting abstract/i.test(p.note || '')) return 'Meeting abstract';
    return TYPE_LABELS[p.type] || '';
  }

  function renderPub(p, topicLabels, codeMap) {
    var repo = p.doi ? codeMap[String(p.doi).toLowerCase()] : null;
    var codeUrl = p.code || (repo && repo.url);
    var links = '';
    if (p.doi) links += '<li><a href="https://doi.org/' + esc(p.doi) + '" rel="noopener" aria-label="DOI ' + esc(p.doi) + '">DOI <span class="icon" data-icon="external"></span></a></li>';
    else if (p.url) links += '<li><a href="' + esc(p.url) + '" rel="noopener">Publisher <span class="icon" data-icon="external"></span></a></li>';
    if (p.pmid) links += '<li><a href="https://pubmed.ncbi.nlm.nih.gov/' + esc(p.pmid) + '/" rel="noopener" aria-label="PubMed record ' + esc(p.pmid) + '">PubMed <span class="icon" data-icon="external"></span></a></li>';
    if (codeUrl) links += '<li><a href="' + esc(codeUrl) + '" rel="noopener">Code <span class="icon" data-icon="code"></span></a></li>';
    (p.topics || []).forEach(function (slug) {
      links += '<li><a class="tag" href="publications.html?topic=' + encodeURIComponent(slug) + '">' + esc(topicLabels[slug] || slug) + '</a></li>';
    });
    var badge = p.type !== 'journal' && typeLabel(p) ? '<p class="pub__badges"><span class="badge pub__badge">' + esc(typeLabel(p)) + '</span></p>' : '';
    return '<li><article class="pub" data-id="' + esc(p.id) + '">' +
      '<div class="pub__year">' + esc(p.year) + '</div>' +
      '<div class="pub__body">' + badge +
      '<h3 class="pub__title">' + (p.url ? '<a href="' + esc(p.url) + '" rel="noopener">' + esc(p.title) + '</a>' : esc(p.title)) + '</h3>' +
      '<p class="pub__authors">' + authorsHtml(p.authors) + '</p>' +
      '<p class="pub__venue">' + venueHtml(p) + '</p>' +
      '<ul class="pub__links">' + links + '</ul>' +
      '</div></article></li>';
  }

  function renderPubs(pubData, repoData) {
    var labels = {};
    ((pubData && pubData.topics) || []).forEach(function (t) { labels[t.slug] = t.label; });
    var codeMap = codeByDoi(repoData);
    return mlPublications(pubData).map(function (p) { return renderPub(p, labels, codeMap); }).join('\n');
  }

  /* ---- Repositories ------------------------------------------------------ */
  function visibleRepos(repoData) {
    return ((repoData && repoData.repos) || []).filter(function (r) { return r.quality !== 'stub'; });
  }

  function pubsByDoi(pubData) {
    var map = {};
    ((pubData && pubData.publications) || []).forEach(function (p) {
      if (p.doi) map[String(p.doi).toLowerCase()] = p;
    });
    return map;
  }

  /* long repository names may only break after "_" or "-", never mid-word */
  function slugHtml(name) { return esc(name).replace(/([_\-]+)(?=[^_\-])/g, '$1<wbr>'); }

  function renderRepo(r, account, pubMap) {
    var showLang = r.language && !HIDDEN_LANGUAGES[r.language];
    var search = [r.title, r.name, r.description, r.language].concat(r.topics || []).join(' ').toLowerCase();
    var top = '';
    if (showLang) top += '<span class="repo__lang" data-lang="' + esc(langSlug(r.language)) + '"><span class="icon" data-icon="code"></span>' + esc(r.language) + '</span>';
    if (r.featured) top += '<span class="badge badge--accent">Featured</span>';
    var tags = (r.topics || []).map(function (t) { return '<li><span class="tag">' + esc(t) + '</span></li>'; }).join('');
    var footer = '<a class="repo__action" href="' + esc(r.url) + '" rel="noopener"><span class="icon" data-icon="github"></span>View on GitHub</a>';
    if (r.relatedPublication) {
      var pub = pubMap[String(r.relatedPublication).toLowerCase()];
      var label = (r.isPaperCode ? 'Code for paper' : 'Related paper') + (pub ? ': ' + esc(pub.venueShort || pub.venue) + ' ' + esc(pub.year) : '');
      footer += '<a class="repo__action" href="https://doi.org/' + esc(r.relatedPublication) + '" rel="noopener"' + (pub ? ' title="' + esc(pub.title) + '"' : '') + '><span class="icon" data-icon="file"></span>' + label + '</a>';
    }
    return '<li class="repo-grid__item" data-repo="' + esc(r.name) + '" data-category="' + esc(r.category) + '" data-search="' + esc(search) + '">' +
      '<article class="card card--link repo">' +
      (top ? '<p class="repo__top">' + top + '</p>' : '') +
      '<h4 class="card__title"><a class="card__link" href="' + esc(r.url) + '" rel="noopener">' + esc(r.title) + '</a></h4>' +
      '<p class="repo__name">' + esc(account) + '/<wbr>' + slugHtml(r.name) + '</p>' +
      '<p class="card__text">' + esc(r.description) + '</p>' +
      (tags ? '<ul class="tag-list repo__tags">' + tags + '</ul>' : '') +
      '<p class="card__footer repo__footer">' + footer +
      '<span class="repo__meta"><span class="repo__stars" data-stars hidden></span>' +
      '<span class="repo__updated">Updated <time data-updated datetime="' + esc(r.updated) + '">' + esc(formatDate(r.updated)) + '</time></span></span>' +
      '</p></article></li>';
  }

  function renderGroups(repoData, pubData) {
    var repos = visibleRepos(repoData);
    var account = (repoData && repoData.account) || 'seyeala';
    var pubMap = pubsByDoi(pubData);
    var known = {};
    var cats = ((repoData && repoData.categories) || []).slice();
    cats.forEach(function (c) { known[c.slug] = true; });
    /* guard: a repo with an unknown category still gets shown */
    repos.forEach(function (r) {
      if (!known[r.category]) { known[r.category] = true; cats.push({ slug: r.category, label: r.category, blurb: '' }); }
    });
    /* the collapsed category always goes last */
    cats.sort(function (a, b) { return (a.slug === COLLAPSED_CATEGORY) - (b.slug === COLLAPSED_CATEGORY); });

    return cats.map(function (c) {
      var list = repos.filter(function (r) { return r.category === c.slug; });
      if (!list.length) return '';
      /* featured first, otherwise keep the curated order */
      list = list.filter(function (r) { return r.featured; }).concat(list.filter(function (r) { return !r.featured; }));
      var cards = '<ul class="repo-grid">' + list.map(function (r) { return renderRepo(r, account, pubMap); }).join('\n') + '</ul>';
      var id = 'repos-' + c.slug;
      if (c.slug === COLLAPSED_CATEGORY) {
        return '<details class="repo-group repo-group--other" id="' + esc(id) + '" data-group="' + esc(c.slug) + '">' +
          '<summary class="repo-group__summary"><span class="repo-group__summary-text">' +
          '<span class="repo-group__summary-title" role="heading" aria-level="3">' + esc(c.label) + ' <span class="repo-group__count">' + list.length + '</span></span>' +
          (c.blurb ? '<span class="repo-group__blurb">' + esc(c.blurb) + '</span>' : '') +
          '</span></summary>' + cards + '</details>';
      }
      return '<section class="repo-group" id="' + esc(id) + '" data-group="' + esc(c.slug) + '" aria-labelledby="' + esc(id) + '-title">' +
        '<div class="repo-group__head"><h3 class="repo-group__title" id="' + esc(id) + '-title">' + esc(c.label) + ' <span class="repo-group__count">' + list.length + '</span></h3>' +
        (c.blurb ? '<p class="repo-group__blurb">' + esc(c.blurb) + '</p>' : '') + '</div>' + cards + '</section>';
    }).join('\n');
  }

  var api = { renderPubs: renderPubs, renderGroups: renderGroups, formatDate: formatDate };
  if (typeof module !== 'undefined' && module.exports) { module.exports = api; return; }
  if (typeof document === 'undefined') return;

  /* ======================================================================
     Browser
     ====================================================================== */
  var GH_API = 'https://api.github.com/users/seyeala/repos?per_page=100&sort=pushed';
  var GH_CACHE_KEY = 'software:github-repos:v1';

  function hydrate(el) { if (window.Site && window.Site.hydrateIcons) window.Site.hydrateIcons(el); }

  function getJSON(url) {
    return fetch(url, { cache: 'no-cache' }).then(function (res) {
      if (!res.ok) throw new Error(url + ' ' + res.status);
      return res.json();
    });
  }

  /* ---- Filtering (works on whatever cards are in the DOM) ---------------- */
  function initFilters(repoData) {
    var bar = document.getElementById('repo-filter');
    var groupsEl = document.getElementById('repo-groups');
    if (!bar || !groupsEl) return;
    var input = bar.querySelector('input[type="search"]');
    var chipsEl = bar.querySelector('.filter-bar__chips');
    var countEl = bar.querySelector('.filter-bar__count');
    var emptyEl = document.getElementById('repo-empty');
    var resetBtn = document.getElementById('repo-reset');
    var items = Array.prototype.slice.call(groupsEl.querySelectorAll('.repo-grid__item'));
    var groups = Array.prototype.slice.call(groupsEl.querySelectorAll('[data-group]'));
    var state = { category: '', q: '' };

    /* chips, in the order the groups appear */
    var labels = {};
    ((repoData && repoData.categories) || []).forEach(function (c) { labels[c.slug] = c.label; });
    var html = '<button type="button" class="chip" aria-pressed="true" data-category="">All <span class="chip__count">' + items.length + '</span></button>';
    groups.forEach(function (g) {
      var slug = g.getAttribute('data-group');
      var title = g.querySelector('.repo-group__title, .repo-group__summary-title');
      var label = labels[slug] || (title ? title.firstChild.textContent.trim() : slug);
      var n = g.querySelectorAll('.repo-grid__item').length;
      html += '<button type="button" class="chip" aria-pressed="false" data-category="' + esc(slug) + '">' + esc(label) + ' <span class="chip__count">' + n + '</span></button>';
    });
    chipsEl.innerHTML = html;
    var chips = Array.prototype.slice.call(chipsEl.querySelectorAll('.chip'));

    function apply(fromUser) {
      var terms = state.q.toLowerCase().split(/\s+/).filter(Boolean);
      var shown = 0;
      items.forEach(function (li) {
        var hay = li.getAttribute('data-search') || '';
        var ok = !state.category || li.getAttribute('data-category') === state.category;
        for (var i = 0; ok && i < terms.length; i++) { if (hay.indexOf(terms[i]) === -1) ok = false; }
        li.hidden = !ok;
        if (ok) shown++;
      });
      groups.forEach(function (g) {
        var n = g.querySelectorAll('.repo-grid__item:not([hidden])').length;
        g.hidden = n === 0;
        var c = g.querySelector('.repo-group__count');
        if (c) c.textContent = n;
        if (g.tagName === 'DETAILS' && fromUser) {
          /* open the collapsed group when the user is explicitly looking into it */
          g.open = n > 0 && (state.category === g.getAttribute('data-group') || terms.length > 0);
        }
      });
      chips.forEach(function (chip) {
        chip.setAttribute('aria-pressed', String(chip.getAttribute('data-category') === state.category));
      });
      countEl.textContent = shown + (shown === 1 ? ' repository' : ' repositories');
      if (emptyEl) emptyEl.hidden = shown !== 0;
      if (fromUser && window.history && history.replaceState) {
        var params = [];
        if (state.category) params.push('category=' + encodeURIComponent(state.category));
        if (state.q) params.push('q=' + encodeURIComponent(state.q));
        try { history.replaceState(null, '', window.location.pathname + (params.length ? '?' + params.join('&') : '') + window.location.hash); } catch (e) { /* file:// */ }
      }
    }

    chipsEl.addEventListener('click', function (e) {
      var chip = e.target.closest ? e.target.closest('.chip') : null;
      if (!chip) return;
      state.category = chip.getAttribute('data-category') || '';
      apply(true);
    });
    input.addEventListener('input', function () { state.q = input.value.trim(); apply(true); });
    if (resetBtn) resetBtn.addEventListener('click', function () {
      state.category = ''; state.q = ''; input.value = ''; apply(true); input.focus();
    });

    /* initial state from the URL: software.html?category=llm&q=tensorflow */
    try {
      var sp = new URLSearchParams(window.location.search);
      var cat = sp.get('category') || '';
      if (cat && groups.some(function (g) { return g.getAttribute('data-group') === cat; })) state.category = cat;
      state.q = (sp.get('q') || '').trim();
      input.value = state.q;
    } catch (e) { /* ignore */ }
    /* a link straight to the collapsed group opens it */
    if (window.location.hash) {
      var target = document.getElementById(window.location.hash.slice(1));
      if (target && target.tagName === 'DETAILS') target.open = true;
    }

    bar.hidden = false;
    apply(Boolean(state.category || state.q));
  }

  /* ---- GitHub API refresh (curated repositories only) -------------------- */
  function applyGitHub(list) {
    if (!Array.isArray(list)) return;
    var byName = {};
    list.forEach(function (g) { if (g && g.name) byName[String(g.name).toLowerCase()] = g; });
    var items = document.querySelectorAll('.repo-grid__item[data-repo]');
    for (var i = 0; i < items.length; i++) {
      var g = byName[String(items[i].getAttribute('data-repo')).toLowerCase()];
      if (!g) continue;
      var starEl = items[i].querySelector('[data-stars]');
      var stars = Number(g.stars);
      if (starEl && stars > 0) {
        starEl.innerHTML = '<span class="icon" data-icon="star"></span>' + stars + '<span class="visually-hidden"> ' + (stars === 1 ? 'star' : 'stars') + ' on GitHub</span>';
        starEl.hidden = false;
        hydrate(starEl);
      }
      var timeEl = items[i].querySelector('[data-updated]');
      var pushed = typeof g.pushed === 'string' ? g.pushed.slice(0, 10) : '';
      if (timeEl && /^\d{4}-\d{2}-\d{2}$/.test(pushed) && pushed > (timeEl.getAttribute('datetime') || '')) {
        timeEl.setAttribute('datetime', pushed);
        timeEl.textContent = formatDate(pushed);
      }
    }
  }

  function refreshFromGitHub() {
    var cached = null;
    try { cached = JSON.parse(sessionStorage.getItem(GH_CACHE_KEY) || 'null'); } catch (e) { cached = null; }
    if (cached) {                       /* one request per browser session, success or failure */
      if (cached.ok) applyGitHub(cached.repos);
      return;
    }
    if (!window.fetch) return;
    function remember(value) { try { sessionStorage.setItem(GH_CACHE_KEY, JSON.stringify(value)); } catch (e) { /* storage unavailable */ } }
    fetch(GH_API, { headers: { Accept: 'application/vnd.github+json' } })
      .then(function (res) {
        if (!res.ok) throw new Error('GitHub API ' + res.status);
        return res.json();
      })
      .then(function (data) {
        if (!Array.isArray(data)) throw new Error('Unexpected GitHub API response');
        /* keep only the fields we use, and only for repositories shown on the page */
        var wanted = {};
        var items = document.querySelectorAll('.repo-grid__item[data-repo]');
        for (var i = 0; i < items.length; i++) wanted[String(items[i].getAttribute('data-repo')).toLowerCase()] = true;
        var slim = data.filter(function (g) {
          return g && g.name && wanted[String(g.name).toLowerCase()] && !g.private;
        }).map(function (g) {
          return { name: g.name, stars: g.stargazers_count, pushed: g.pushed_at };
        });
        remember({ ok: true, repos: slim });
        applyGitHub(slim);
      })
      .catch(function () { remember({ ok: false }); /* rate-limited or offline: keep the static data */ });
  }

  /* ---- Boot -------------------------------------------------------------- */
  function init() {
    var pubsEl = document.getElementById('ml-pubs');
    var groupsEl = document.getElementById('repo-groups');
    var noteEl = document.getElementById('data-note');
    if (!groupsEl) return;

    var done = function (repoData) {
      initFilters(repoData);
      refreshFromGitHub();
    };

    if (!window.fetch || !window.Promise) { done(null); return; }

    Promise.all([getJSON('data/repos.json'), getJSON('data/publications.json')])
      .then(function (res) {
        var repoData = res[0], pubData = res[1];
        var groupsHtml = renderGroups(repoData, pubData);
        var pubsHtml = renderPubs(pubData, repoData);
        if (groupsHtml) { groupsEl.innerHTML = groupsHtml; hydrate(groupsEl); }
        if (pubsEl && pubsHtml) { pubsEl.innerHTML = pubsHtml; hydrate(pubsEl); }
        done(repoData);
      })
      .catch(function () {
        /* keep the static copy that ships in the HTML and say so */
        if (noteEl) noteEl.hidden = false;
        done(null);
      });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
