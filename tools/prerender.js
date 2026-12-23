#!/usr/bin/env node
/* ==========================================================================
   Optional maintenance script (NOT a build step: the site runs without it).

   The pages ship a static copy of everything the JavaScript renders from
   data/*.json, so the site works without JavaScript and for search engines.
   After editing data/publications.json, data/repos.json or data/site.json run

       node tools/prerender.js

   from the repository root. It rewrites, in place, only the blocks between
   <!-- STATIC:name --> and <!-- /STATIC:name --> markers:

     publications.html  topic chips, type options, the full list, JSON-LD
     index.html         "Selected publications" (featured: true) and latest news
     research.html      every representative-publication row (looked up by DOI)
     software.html      machine-learning publications and repository cards
     updates.html       news grouped by year

   It uses the same render functions as the browser (assets/js/publications.js
   and assets/js/software.js), so static and live markup cannot drift.
   No dependencies; needs only Node.js.
   ========================================================================== */
'use strict';
var fs = require('fs');
var path = require('path');
var ROOT = path.join(__dirname, '..');
var pubsJs = require(path.join(ROOT, 'assets/js/publications.js'));
var softwareJs = require(path.join(ROOT, 'assets/js/software.js'));

function read(file) { return fs.readFileSync(path.join(ROOT, file), 'utf8'); }
function json(file) { return JSON.parse(read(file)); }
var esc = pubsJs.esc;

var pubData = json('data/publications.json');
var repoData = json('data/repos.json');
var site = json('data/site.json');
var ctx = { topics: pubsJs.topicMap(pubData), code: pubsJs.codeMapFromRepos(repoData) };
var changed = [];

function block(html, name, content, file) {
  var open = '<!-- STATIC:' + name + ' -->', close = '<!-- /STATIC:' + name + ' -->';
  var a = html.indexOf(open), b = html.indexOf(close);
  if (a === -1 || b === -1 || b < a) throw new Error(file + ': marker STATIC:' + name + ' not found');
  return html.slice(0, a + open.length) + '\n' + content + '\n' + html.slice(b);
}

function update(file, fn) {
  var before = read(file);
  var after = fn(before);
  if (after !== before) { fs.writeFileSync(path.join(ROOT, file), after); changed.push(file); }
}

function lines(html) { return html.replace(/<\/li>(?=<li>)/g, '</li>\n').replace(/<\/section>(?=<section)/g, '</section>\n'); }

var MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
function newsDate(n) {
  var m = /^(\d{4})-(\d{2})/.exec(n.date || '');
  return n.displayDate || (m ? MONTHS[parseInt(m[2], 10) - 1] + ' ' + m[1] : n.date);
}
function newsItem(n, indent) {
  return indent + '<li class="timeline__item">\n' +
    indent + '  <time class="timeline__date" datetime="' + esc(n.date) + '">' + esc(newsDate(n)) + '</time>\n' +
    indent + '  <p class="timeline__text">' + esc(n.text) + '</p>\n' +
    indent + '</li>';
}

/* ---- publications.html --------------------------------------------------- */
function jsonLd() {
  var graph = pubData.publications.filter(function (p) { return p.featured; }).map(function (p) {
    var url = p.doi ? 'https://doi.org/' + p.doi : p.url;
    var o = {
      '@type': 'ScholarlyArticle', '@id': url, headline: p.title, name: p.title,
      author: (p.authors || []).map(function (a) { return { '@type': 'Person', name: a }; }),
      datePublished: String(p.year), isPartOf: { '@type': 'Periodical', name: p.venue }, url: url
    };
    if (p.pages) o.pagination = p.pages;
    if (p.doi) { o.identifier = { '@type': 'PropertyValue', propertyID: 'DOI', value: p.doi }; o.sameAs = url; }
    return o;
  });
  return '  <script type="application/ld+json">\n' +
    JSON.stringify({ '@context': 'https://schema.org', '@graph': graph }, null, 2).replace(/</g, '\\u003c').replace(/^/gm, '  ') +
    '\n  </script>';
}

update('publications.html', function (html) {
  html = block(html, 'pub-jsonld', jsonLd(), 'publications.html');
  html = block(html, 'pub-types', pubsJs.typeOptionsHtml(pubData), 'publications.html');
  html = block(html, 'pub-chips', pubsJs.chipsHtml(pubData, ''), 'publications.html');
  html = html.replace(/(<p class="filter-bar__count" id="pub-count"[^>]*>)[^<]*(<\/p>)/, '$1' + pubData.publications.length + ' publications$2');
  return block(html, 'pub-list', lines(pubsJs.staticHtml(pubData, ctx.code)), 'publications.html');
});

/* ---- index.html ---------------------------------------------------------- */
update('index.html', function (html) {
  var featured = pubsJs.byYearDesc(pubData.publications.filter(function (p) { return p.featured; }));
  html = block(html, 'selected-pubs', featured.map(function (p) {
    return '          <li>' + pubsJs.compactHtml(p, ctx) + '</li>';
  }).join('\n'), 'index.html');
  return block(html, 'news', (site.news || []).slice(0, 3).map(function (n) { return newsItem(n, '            '); }).join('\n'), 'index.html');
});

/* ---- updates.html -------------------------------------------------------- */
update('updates.html', function (html) {
  var years = [], byYear = {};
  (site.news || []).forEach(function (n) {
    var y = String(n.date || '').slice(0, 4);
    if (!byYear[y]) { byYear[y] = []; years.push(y); }
    byYear[y].push(n);
  });
  years.sort(function (a, b) { return b - a; });
  return block(html, 'news', years.map(function (y) {
    return '          <section class="news-year" id="y' + esc(y) + '" aria-labelledby="y' + esc(y) + '-title">\n' +
      '            <h2 class="news-year__title" id="y' + esc(y) + '-title">' + esc(y) + '</h2>\n' +
      '            <ol class="timeline">\n' + byYear[y].map(function (n) { return newsItem(n, '              '); }).join('\n') + '\n' +
      '            </ol>\n          </section>';
  }).join('\n'), 'updates.html');
});

/* ---- research.html: rows are chosen by hand (by DOI); only their markup is refreshed */
update('research.html', function (html) {
  var byDoi = {};
  pubData.publications.forEach(function (p) { if (p.doi) byDoi[p.doi.toLowerCase()] = p; });
  return html.replace(/<section class="section[^"]*\barea\b[^"]*" id="([a-z-]+)"[\s\S]*?<\/section>/g, function (section, slug) {
    return section.replace(/<article class="pub"[\s\S]*?<\/article>/g, function (article) {
      var m = /href="https:\/\/doi\.org\/([^"]+)"/.exec(article);
      var p = m && byDoi[decodeURIComponent(m[1]).toLowerCase()];
      if (!p) { console.warn('research.html: no publication record for', m ? m[1] : article.slice(0, 80)); return article; }
      return pubsJs.compactHtml(p, { topics: ctx.topics, code: ctx.code, excludeTopics: [slug] });
    });
  });
});

/* ---- software.html ------------------------------------------------------- */
update('software.html', function (html) {
  html = block(html, 'pubs', softwareJs.renderPubs(pubData, repoData), 'software.html');
  return block(html, 'repos', softwareJs.renderGroups(repoData, pubData), 'software.html');
});

console.log(changed.length ? 'Updated: ' + changed.join(', ') : 'Everything is up to date.');
