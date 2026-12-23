/* ==========================================================================
   Seyedhamidreza Alaie — shared site behaviour (vanilla JS, no dependencies)
   - Injects the header/navigation and footer (navigation lives ONLY here)
   - Marks the current page, handles the mobile menu and the theme toggle
   - Replaces <span class="icon" data-icon="name"> placeholders with inline SVG
   - Loads the floating chat launcher unless <body data-no-chat>
   Public helpers: window.Site.icon(name), window.Site.hydrateIcons(root),
                   window.Site.setTheme('light' | 'dark'), window.Site.profiles
   ========================================================================== */
(function () {
  'use strict';

  var NAV = [
    { href: 'index.html', label: 'Home' },
    { href: 'research.html', label: 'Research' },
    { href: 'publications.html', label: 'Publications' },
    { href: 'software.html', label: 'Software & ML' },
    { href: 'ai-demo.html', label: 'AI Demo' },
    { href: 'lab.html', label: 'Lab & Team' },
    { href: 'updates.html', label: 'News' },
    { href: 'join.html', label: 'Join & Contact' }
  ];
  var ASK = { href: 'chatbot.html', label: 'Ask' };

  var PROFILES = [
    { icon: 'scholar', label: 'Google Scholar', href: 'https://scholar.google.com/citations?user=QzISygIAAAAJ&hl=en' },
    { icon: 'github', label: 'GitHub', href: 'https://github.com/seyeala' },
    { icon: 'linkedin', label: 'LinkedIn', href: 'https://www.linkedin.com/in/seyedhamidreza-alaie-%E2%80%9Chamid%E2%80%9D-82693960' },
    { icon: 'researchgate', label: 'ResearchGate', href: 'https://www.researchgate.net/profile/Seyedhamidreza_Alaie' },
    { icon: 'book', label: 'NIH bibliography', href: 'https://www.ncbi.nlm.nih.gov/sites/myncbi/1jUDgZhrz5eA9/bibliography/53461937/public/?sortby=pubDate&sdirection=descending' }
  ];

  var EMAIL = 'alaie@nmsu.edu';
  var LAST_UPDATED = 'December 2026';
  var THEME_COLORS = { light: '#ffffff', dark: '#121114' };

  /* Old file names -> the nav entry that replaced them */
  var ALIASES = {
    '': 'index.html',
    'about.html': 'index.html',
    'laboratory.html': 'lab.html',
    'team.html': 'lab.html',
    'ml.html': 'software.html',
    'news.html': 'updates.html',
    'opportunities.html': 'join.html'
  };

  /* ---- Icons (24x24, stroke = currentColor) ---------------------------- */
  var S = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">';
  var F = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" focusable="false">';
  var ICONS = {
    scholar: S + '<path d="M22 10 12 5 2 10l10 5 10-5z"/><path d="M6 12v5c3 2.5 9 2.5 12 0v-5"/><path d="M22 10v6"/></svg>',
    github: S + '<path d="M9 19c-5 1.5-5-2.5-7-3m14 6v-3.87a3.37 3.37 0 0 0-.94-2.61c3.14-.35 6.44-1.54 6.44-7A5.44 5.44 0 0 0 20 4.77 5.07 5.07 0 0 0 19.91 1S18.73.65 16 2.48a13.38 13.38 0 0 0-7 0C6.27.65 5.09 1 5.09 1A5.07 5.07 0 0 0 5 4.77a5.44 5.44 0 0 0-1.5 3.78c0 5.42 3.3 6.61 6.44 7A3.37 3.37 0 0 0 9 18.13V22"/></svg>',
    linkedin: S + '<path d="M16 8a6 6 0 0 1 6 6v7h-4v-7a2 2 0 0 0-4 0v7h-4v-7a6 6 0 0 1 6-6z"/><rect x="2" y="9" width="4" height="12"/><circle cx="4" cy="4" r="2"/></svg>',
    /* "RG" drawn as paths (not <text>), so no visible text conflicts with the link's accessible name */
    researchgate: S + '<rect x="2.5" y="2.5" width="19" height="19" rx="4"/><path d="M7 16V8h2.4a2.3 2.3 0 0 1 0 4.6H7m2.4 0 2.1 3.4"/><path d="M17.6 9.6A2.6 2.6 0 0 0 15.4 8c-1.5 0-2.5 1.6-2.5 4s1 4 2.5 4a2.4 2.4 0 0 0 2.4-2.6v-.9h-2"/></svg>',
    book: S + '<path d="M2 4h6a4 4 0 0 1 4 4v13a3 3 0 0 0-3-3H2z"/><path d="M22 4h-6a4 4 0 0 0-4 4v13a3 3 0 0 1 3-3h7z"/></svg>',
    file: S + '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M8 13h8M8 17h6"/></svg>',
    download: S + '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5"/><path d="M12 15V3"/></svg>',
    mail: S + '<rect x="2" y="4" width="20" height="16" rx="2"/><path d="m22 7-10 6L2 7"/></svg>',
    phone: S + '<path d="M22 16.92v3a2 2 0 0 1-2.18 2 19.8 19.8 0 0 1-8.63-3.07 19.5 19.5 0 0 1-6-6A19.8 19.8 0 0 1 2.12 4.18 2 2 0 0 1 4.11 2h3a2 2 0 0 1 2 1.72c.13.96.36 1.9.7 2.81a2 2 0 0 1-.45 2.11L8.09 9.91a16 16 0 0 0 6 6l1.27-1.27a2 2 0 0 1 2.11-.45c.91.34 1.85.57 2.81.7A2 2 0 0 1 22 16.92z"/></svg>',
    pin: S + '<path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"/><circle cx="12" cy="10" r="3"/></svg>',
    external: S + '<path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><path d="M15 3h6v6"/><path d="M10 14 21 3"/></svg>',
    link: S + '<path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg>',
    arrow: S + '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/></svg>',
    search: S + '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/></svg>',
    menu: S + '<path d="M3 6h18M3 12h18M3 18h18"/></svg>',
    close: S + '<path d="M18 6 6 18M6 6l12 12"/></svg>',
    sun: S + '<circle cx="12" cy="12" r="4.5"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/></svg>',
    moon: S + '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>',
    chat: S + '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
    sparkle: S + '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/><path d="M19 15l.8 2.2L22 18l-2.2.800L19 21l-.800-2.2L16 18l2.2-.800z"/></svg>',
    code: S + '<path d="m16 18 6-6-6-6"/><path d="m8 6-6 6 6 6"/></svg>',
    cpu: S + '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>',
    network: S + '<circle cx="5" cy="6" r="2"/><circle cx="5" cy="18" r="2"/><circle cx="12" cy="12" r="2"/><circle cx="19" cy="6" r="2"/><circle cx="19" cy="18" r="2"/><path d="m6.7 7.2 3.6 3.5M6.7 16.8l3.6-3.5M13.7 10.7l3.6-3.5M13.7 13.3l3.6 3.5"/></svg>',
    heart: S + '<path d="M20.840 4.610a5.5 5.5 0 0 0-7.780 0L12 5.670l-1.060-1.060a5.5 5.5 0 0 0-7.780 7.780l1.060 1.060L12 21.230l7.780-7.780 1.060-1.060a5.5 5.5 0 0 0 0-7.780z"/><path d="M3.5 12h4l1.5-3 3 6 1.5-3h3"/></svg>',
    grid: S + '<circle cx="6" cy="6" r="2"/><circle cx="12" cy="6" r="2"/><circle cx="18" cy="6" r="2"/><circle cx="6" cy="12" r="2"/><circle cx="12" cy="12" r="2"/><circle cx="18" cy="12" r="2"/><circle cx="6" cy="18" r="2"/><circle cx="12" cy="18" r="2"/><circle cx="18" cy="18" r="2"/></svg>',
    layers: S + '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 12 10 5 10-5"/><path d="m2 17 10 5 10-5"/></svg>',
    flask: S + '<path d="M9 2h6"/><path d="M10 2v6.5L4.6 18a2 2 0 0 0 1.7 3h11.4a2 2 0 0 0 1.7-3L14 8.5V2"/><path d="M7.5 14h9"/></svg>',
    users: S + '<path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.870"/><path d="M16 3.130a4 4 0 0 1 0 7.750"/></svg>',
    calendar: S + '<rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/></svg>',
    award: S + '<circle cx="12" cy="8" r="6"/><path d="M8.2 13.9 7 22l5-3 5 3-1.2-8.1"/></svg>',
    database: S + '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.660-4 3-9 3s-9-1.340-9-3"/><path d="M3 5v14c0 1.660 4 3 9 3s9-1.340 9-3V5"/></svg>',
    star: S + '<path d="m12 2 3.090 6.260L22 9.270l-5 4.870 1.180 6.880L12 17.770l-6.180 3.250L7 14.140 2 9.270l6.910-1.010z"/></svg>',
    fork: S + '<circle cx="6" cy="5" r="2.5"/><circle cx="18" cy="5" r="2.5"/><circle cx="12" cy="19" r="2.5"/><path d="M6 7.5v2a3 3 0 0 0 3 3h6a3 3 0 0 0 3-3v-2M12 12.5v4"/></svg>',
    info: S + '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.010"/></svg>'
  };

  function icon(name) { return ICONS[name] || ''; }

  function hydrateIcons(root) {
    var nodes = (root || document).querySelectorAll('[data-icon]');
    for (var i = 0; i < nodes.length; i++) {
      var el = nodes[i];
      if (el.firstElementChild) continue;
      var svg = icon(el.getAttribute('data-icon'));
      if (svg) {
        el.classList.add('icon');
        el.setAttribute('aria-hidden', 'true');
        el.innerHTML = svg;
      }
    }
  }

  function esc(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  /* ---- Theme ------------------------------------------------------------ */
  var root = document.documentElement;

  function currentTheme() {
    var t = root.getAttribute('data-theme');
    if (t === 'light' || t === 'dark') return t;
    return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  }

  function applyTheme(theme, persist) {
    root.setAttribute('data-theme', theme);
    if (persist) { try { localStorage.setItem('theme', theme); } catch (e) { /* private mode */ } }
    var meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute('content', THEME_COLORS[theme]);
    var btn = document.querySelector('.theme-toggle');
    if (btn) {
      var next = theme === 'dark' ? 'light' : 'dark';
      btn.setAttribute('aria-label', 'Switch to ' + next + ' theme');
      btn.setAttribute('title', 'Switch to ' + next + ' theme');
      btn.innerHTML = '<span class="icon">' + icon(theme === 'dark' ? 'sun' : 'moon') + '</span>';
    }
    document.dispatchEvent(new CustomEvent('themechange', { detail: { theme: theme } }));
  }

  /* ---- Header ----------------------------------------------------------- */
  function currentFile() {
    var override = document.body.getAttribute('data-page');
    var file = (override || window.location.pathname.split('/').pop() || '').toLowerCase();
    if (Object.prototype.hasOwnProperty.call(ALIASES, file)) file = ALIASES[file];
    return file;
  }

  function mount(id, tag, className, atEnd) {
    var el = document.getElementById(id);
    if (!el) {
      el = document.createElement(tag);
      el.id = id;
      if (atEnd) document.body.appendChild(el);
      else document.body.insertBefore(el, document.body.firstChild);
    }
    el.classList.add(className);
    return el;
  }

  function renderHeader() {
    var here = currentFile();
    var header = mount('site-header', 'header', 'site-header', false);
    var items = NAV.map(function (item) {
      var cur = item.href === here ? ' aria-current="page"' : '';
      return '<li><a class="site-nav__link" href="' + item.href + '"' + cur + '>' + esc(item.label) + '</a></li>';
    }).join('');
    var askCur = ASK.href === here ? ' aria-current="page"' : '';

    header.innerHTML =
      '<div class="container site-header__inner">' +
        '<a class="brand" href="index.html">' +
          '<span class="brand__mark" aria-hidden="true">SA</span>' +
          '<span class="brand__name">Seyedhamidreza Alaie</span>' +
          '<span class="visually-hidden"> — home</span>' +
        '</a>' +
        '<nav class="site-nav" id="site-nav" aria-label="Primary">' +
          '<ul class="site-nav__list">' + items +
            '<li><a class="site-nav__ask" href="' + ASK.href + '"' + askCur + '>' +
              '<span class="icon">' + icon('sparkle') + '</span>' + esc(ASK.label) + '</a></li>' +
          '</ul>' +
        '</nav>' +
        '<button type="button" class="icon-btn theme-toggle"></button>' +
        '<button type="button" class="icon-btn nav-toggle" aria-controls="site-nav" aria-expanded="false" aria-label="Open menu">' +
          '<span class="icon">' + icon('menu') + '</span>' +
        '</button>' +
      '</div>';

    var toggle = header.querySelector('.nav-toggle');
    function setOpen(open, moveFocus) {
      header.classList.toggle('is-open', open);
      /* lets other components (the chat launcher) step aside while the menu is open */
      root.classList.toggle('nav-open', open);
      toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
      toggle.setAttribute('aria-label', open ? 'Close menu' : 'Open menu');
      toggle.innerHTML = '<span class="icon">' + icon(open ? 'close' : 'menu') + '</span>';
      /* The menu precedes its button in the DOM, so Tab from the button would skip it:
         move focus to the first link. Tab then runs links -> theme -> close button. */
      if (open && moveFocus) {
        var first = header.querySelector('.site-nav a');
        if (first) first.focus();
      }
    }
    toggle.addEventListener('click', function () { setOpen(!header.classList.contains('is-open'), true); });
    /* keyboard focus leaving the header closes the menu, so it never covers the focused content */
    header.addEventListener('focusout', function (e) {
      if (header.classList.contains('is-open') && e.relatedTarget && !header.contains(e.relatedTarget)) setOpen(false);
    });
    header.querySelector('.site-nav').addEventListener('click', function (e) {
      if (e.target.closest('a')) setOpen(false);
    });
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && header.classList.contains('is-open')) { setOpen(false); toggle.focus(); }
    });
    document.addEventListener('click', function (e) {
      if (header.classList.contains('is-open') && e.target.isConnected && !header.contains(e.target)) setOpen(false);
    });
    if (window.matchMedia) {
      var mq = window.matchMedia('(min-width: 75rem)');
      var onChange = function (e) { if (e.matches) setOpen(false); };
      if (mq.addEventListener) mq.addEventListener('change', onChange);
      else if (mq.addListener) mq.addListener(onChange);
    }

    header.querySelector('.theme-toggle').addEventListener('click', function () {
      applyTheme(currentTheme() === 'dark' ? 'light' : 'dark', true);
    });
  }

  /* ---- Footer ----------------------------------------------------------- */
  function renderFooter() {
    var footer = mount('site-footer', 'footer', 'site-footer', true);
    var siteLinks = NAV.concat([{ href: ASK.href, label: 'Ask about my research' }]).map(function (item) {
      return '<li><a href="' + item.href + '">' + esc(item.label) + '</a></li>';
    }).join('');
    var social = PROFILES.map(function (p) {
      return '<a href="' + esc(p.href) + '" rel="me noopener" aria-label="' + esc(p.label) + '" title="' + esc(p.label) + '">' +
        '<span class="icon">' + icon(p.icon) + '</span></a>';
    }).join('');

    footer.innerHTML =
      '<div class="container">' +
        '<div class="site-footer__grid">' +
          '<div>' +
            '<p class="site-footer__name">Seyedhamidreza Alaie</p>' +
            '<p>Assistant Professor<br>Mechanical &amp; Aerospace Engineering<br>New Mexico State University</p>' +
            '<p><a href="mailto:' + EMAIL + '">' + EMAIL + '</a></p>' +
            '<div class="site-footer__social">' + social +
              '<a href="mailto:' + EMAIL + '" aria-label="Email" title="Email"><span class="icon">' + icon('mail') + '</span></a>' +
            '</div>' +
          '</div>' +
          '<nav aria-label="Footer">' +
            '<p class="site-footer__heading">Site</p>' +
            '<ul class="site-footer__links">' + siteLinks + '</ul>' +
          '</nav>' +
          '<div>' +
            '<p class="site-footer__heading">University</p>' +
            '<ul class="site-footer__links">' +
              '<li><a href="https://www.nmsu.edu/" rel="noopener">New Mexico State University</a></li>' +
              '<li><a href="https://mae.nmsu.edu" rel="noopener">Mechanical &amp; Aerospace Engineering</a></li>' +
              '<li><a href="CV.pdf">Curriculum vitae (PDF)</a></li>' +
            '</ul>' +
          '</div>' +
        '</div>' +
        '<div class="site-footer__bottom">' +
          '<p>&copy; 2026 Seyedhamidreza Alaie. All rights reserved.</p>' +
          '<p>Last updated: ' + LAST_UPDATED + '</p>' +
        '</div>' +
      '</div>';
  }

  /* ---- Chat launcher (built separately in assets/js/chat-widget.js) ---- */
  function loadChat() {
    if (document.body.hasAttribute('data-no-chat')) return;
    if (document.querySelector('script[data-chat-widget-loader]')) return;
    var s = document.createElement('script');
    s.src = 'assets/js/chat-widget.js';
    s.defer = true;
    s.setAttribute('data-chat-widget-loader', '');
    document.body.appendChild(s);
  }

  /* ---- Boot ------------------------------------------------------------- */
  function init() {
    renderHeader();
    renderFooter();
    applyTheme(currentTheme(), false);
    hydrateIcons(document);
    loadChat();
  }

  window.Site = {
    icon: icon,
    hydrateIcons: hydrateIcons,
    setTheme: function (t) { if (t === 'light' || t === 'dark') applyTheme(t, true); },
    getTheme: currentTheme,
    nav: NAV,
    profiles: PROFILES
  };

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
