/* ==========================================================================
   Floating chat launcher (appended by assets/js/site.js on every page that
   does not carry <body data-no-chat>; never shown on chatbot.html).

   - Self-contained: loads assets/css/pages/chat.css itself.
   - Lazy: the vendored Deep Chat bundle and assets/js/chat-core.js are only
     fetched when the launcher is opened for the first time.
   - Accessible: real <button> with aria-expanded / aria-controls, Escape
     closes, focus moves into the panel and returns to the button on close.
     On phones the panel is a full-screen sheet and the page behind is inert.
   - The conversation is kept in sessionStorage by chat-core.js, so it is the
     same conversation on chatbot.html ("Open full page").
   ========================================================================== */
(function () {
  'use strict';

  var CSS_URL = 'assets/css/pages/chat.css';
  var CORE_URL = 'assets/js/chat-core.js';
  var FULL_PAGE = 'chatbot.html';
  var PANEL_ID = 'chat-launcher-panel';

  if (!document.body || document.body.hasAttribute('data-no-chat')) return;
  if (/(^|\/)chatbot\.html$/i.test(window.location.pathname)) return;
  if (document.querySelector('[data-chat-widget]')) return;

  var ICONS = {
    chat: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
    close: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M18 6 6 18M6 6l12 12"/></svg>',
    sparkle: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/></svg>',
    expand: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M15 3h6v6"/><path d="M21 3l-7 7"/><path d="M9 21H3v-6"/><path d="M3 21l7-7"/></svg>'
  };
  function icon(name) {
    var fromSite = window.Site && window.Site.icon ? window.Site.icon(name) : '';
    return '<span class="icon">' + (fromSite || ICONS[name] || '') + '</span>';
  }

  var root, button, panel, mountPoint, closeButton;
  var controller = null;      // { element, ask, clear, focus } from SiteChat.mount
  var loading = null;
  var isOpen = false;
  var phone = window.matchMedia ? window.matchMedia('(max-width: 40rem)') : { matches: false };

  function loadStyles() {
    return new Promise(function (resolve) {
      var existing = document.querySelector('link[href$="' + CSS_URL + '"]');
      if (existing) { resolve(); return; }
      var link = document.createElement('link');
      link.rel = 'stylesheet';
      link.href = CSS_URL;
      link.onload = resolve;
      link.onerror = resolve;   // the launcher still works unstyled
      document.head.appendChild(link);
    });
  }

  function loadScript(src) {
    return new Promise(function (resolve, reject) {
      var s = document.createElement('script');
      s.src = src;
      s.onload = resolve;
      s.onerror = function () { reject(new Error('Could not load ' + src)); };
      document.head.appendChild(s);
    });
  }

  function fallbackHtml() {
    if (window.SiteChat && window.SiteChat.unavailableHtml) return window.SiteChat.unavailableHtml();
    return '<div class="chat-unavailable"><p><strong>The chat could not be loaded.</strong></p>' +
      '<p>Please try the <a href="' + FULL_PAGE + '">full page</a>, or email <a href="mailto:alaie@nmsu.edu">alaie@nmsu.edu</a>.</p></div>';
  }

  function ensureChat() {
    if (controller) return Promise.resolve(controller);
    if (!loading) {
      loading = (window.SiteChat ? Promise.resolve() : loadScript(CORE_URL))
        .then(function () { return window.SiteChat.mount(mountPoint, { compact: true }); })
        .then(function (c) { controller = c; return c; })
        .catch(function () {
          loading = null;
          mountPoint.innerHTML = fallbackHtml();
          return null;
        });
    }
    return loading;
  }

  /* While the full-screen sheet is open on a phone, the page behind it is inert */
  function setPageInert(on) {
    Array.prototype.forEach.call(document.body.children, function (el) {
      if (el === root || el.tagName === 'SCRIPT') return;
      if (on) {
        if (!el.hasAttribute('inert')) { el.setAttribute('inert', ''); el.setAttribute('data-chat-inert', ''); }
      } else if (el.hasAttribute('data-chat-inert')) {
        el.removeAttribute('inert'); el.removeAttribute('data-chat-inert');
      }
    });
    document.documentElement.classList.toggle('chat-sheet-open', on);
  }

  function syncSheet() {
    var sheet = isOpen && phone.matches;
    setPageInert(sheet);
    panel.setAttribute('aria-modal', sheet ? 'true' : 'false');
  }

  function open() {
    if (isOpen) return;
    isOpen = true;
    panel.hidden = false;
    root.classList.add('is-open');
    button.setAttribute('aria-expanded', 'true');
    button.setAttribute('aria-label', 'Close the site assistant');
    button.innerHTML = icon('close');
    syncSheet();
    closeButton.focus();                       // focus is inside the panel straight away
    ensureChat().then(function (c) {
      if (!c || !isOpen) return;
      /* then on to the question box, unless the visitor has already moved on */
      if (document.activeElement === closeButton || document.activeElement === document.body) {
        setTimeout(function () { if (isOpen) c.focus(); }, 60);
      }
    });
  }

  function close(returnFocus) {
    if (!isOpen) return;
    isOpen = false;
    panel.hidden = true;
    root.classList.remove('is-open');
    button.setAttribute('aria-expanded', 'false');
    button.setAttribute('aria-label', 'Ask about Dr. Alaie\'s research (opens the site assistant)');
    button.innerHTML = icon('chat') + '<span class="chat-launcher__label">Ask</span>';
    syncSheet();
    if (returnFocus !== false) button.focus();
  }

  function build() {
    root = document.createElement('div');
    root.className = 'chat-launcher no-print';
    root.setAttribute('data-chat-widget', '');

    panel = document.createElement('section');
    panel.id = PANEL_ID;
    panel.className = 'chat-launcher__panel chat-shell';
    panel.setAttribute('role', 'dialog');
    panel.setAttribute('aria-modal', 'false');
    panel.setAttribute('aria-labelledby', PANEL_ID + '-title');
    panel.hidden = true;
    panel.innerHTML =
      '<div class="chat-shell__bar">' +
        '<span class="chat-shell__mark" aria-hidden="true">' + icon('sparkle') + '</span>' +
        '<h2 class="chat-shell__title" id="' + PANEL_ID + '-title">Site assistant</h2>' +
        '<button type="button" class="chat-shell__text-btn" data-chat-clear>Clear</button>' +
        '<a class="chat-shell__text-btn" href="' + FULL_PAGE + '" aria-label="Open the assistant as a full page">' + icon('expand') + '<span>Full page</span></a>' +
        '<button type="button" class="icon-btn" data-chat-close aria-label="Close the site assistant">' + icon('close') + '</button>' +
      '</div>' +
      '<div class="chat-shell__body" data-chat-mount><div class="chat-loading" role="status">Loading the assistant…</div></div>' +
      '<p class="chat-shell__foot">Preview: no AI model is connected yet. Answers are looked up in this website\'s content.</p>';

    button = document.createElement('button');
    button.type = 'button';
    button.className = 'chat-launcher__btn';
    button.setAttribute('aria-controls', PANEL_ID);
    button.setAttribute('aria-expanded', 'false');
    button.setAttribute('aria-haspopup', 'dialog');
    button.setAttribute('aria-label', 'Ask about Dr. Alaie\'s research (opens the site assistant)');
    button.innerHTML = icon('chat') + '<span class="chat-launcher__label">Ask</span>';

    root.appendChild(panel);
    root.appendChild(button);
    document.body.appendChild(root);
    document.documentElement.classList.add('has-chat-launcher');

    mountPoint = panel.querySelector('[data-chat-mount]');
    closeButton = panel.querySelector('[data-chat-close]');

    button.addEventListener('click', function () { if (isOpen) close(); else open(); });
    closeButton.addEventListener('click', function () { close(); });
    panel.querySelector('[data-chat-clear]').addEventListener('click', function () {
      if (controller) { controller.clear(); controller.focus(); }
    });
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && isOpen) { e.preventDefault(); close(); }
    });
    /* desktop: a click elsewhere on the page closes the popover */
    document.addEventListener('pointerdown', function (e) {
      if (!isOpen || phone.matches) return;
      if (e.target && e.target.isConnected && !root.contains(e.target)) close(false);
    });
    var onViewport = function () { if (isOpen) syncSheet(); };
    if (phone.addEventListener) phone.addEventListener('change', onViewport);
    else if (phone.addListener) phone.addListener(onViewport);
  }

  loadStyles().then(build);
})();
