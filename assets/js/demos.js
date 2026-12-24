/* ==========================================================================
   AI Demo page: a row of icons; each opens its demo in a panel below.
   A demo is open while the address starts with its data-hash ("#/"), so the
   browser's Back button closes it, a reload keeps it and links can point into
   it. A panel gets the class is-open and, when it opens, a "demo-open" event;
   a demo's own script can wait for that before it loads anything.
   ========================================================================== */
(function () {
  'use strict';
  window.Demos = true;
  function boot() {
    var icons = Array.prototype.slice.call(document.querySelectorAll('.demo-icon')), title = document.title;
    if (!icons.length) return;
    function panelOf(b) { return document.getElementById(b.getAttribute('data-demo')); }
    function sync() {
      if (location.hash === '#main') return; /* the skip link changes nothing here */
      var any = false;
      icons.forEach(function (b) {
        var p = panelOf(b), on = location.hash.indexOf(p.getAttribute('data-hash')) === 0, was = p.classList.contains('is-open');
        any = any || on;
        if (on === was) return;
        if (!on && p.contains(document.activeElement)) b.focus();
        p.classList.toggle('is-open', on);
        b.setAttribute('aria-expanded', String(on));
        if (on) p.dispatchEvent(new CustomEvent('demo-open'));
      });
      document.documentElement.classList.toggle('demo-is-open', any);
      if (!any) document.title = title;
    }
    icons.forEach(function (b) {
      b.addEventListener('click', function () {
        if (b.getAttribute('aria-expanded') === 'true') {
          history.pushState(null, '', location.pathname + location.search);
          window.dispatchEvent(new Event('hashchange')); /* pushState is silent */
        } else location.hash = panelOf(b).getAttribute('data-hash');
      });
    });
    window.addEventListener('hashchange', sync);
    sync();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
}());
