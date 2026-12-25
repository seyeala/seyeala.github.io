#!/usr/bin/env node
/* ==========================================================================
   Optional maintenance script (NOT a build step: the site runs without it).

   The pages ship a static copy of everything the JavaScript renders from
   data/*.json, so the site works without JavaScript and for search engines.
   After editing data/publications.json, data/repos.json, data/projects.json,
   data/gap-explorer.json, data/agent-race.json, data/follow-number.json,
   data/strong-blocked.json, a drawing in
   assets/img/projects/ or data/site.json run

       node tools/prerender.js

   from the repository root. It rewrites, in place, only the blocks between
   <!-- STATIC:name --> and <!-- /STATIC:name --> markers:

     publications.html  topic chips, type options, the full list, JSON-LD
     index.html         "Selected publications" (featured: true) and latest news
     research.html      every representative-publication row (looked up by DOI)
     software.html      featured projects (data/projects.json + SVG drawings),
                        machine-learning publications and repository cards
     updates.html       news grouped by year
     ai-demo.html       summaries of the Gap Explorer (data/gap-explorer.json), the Agent Race
                        (data/agent-race.json), Follow the Number (data/follow-number.json)
                        and Strong, but Blocked (data/strong-blocked.json)

   It uses the same render functions as the browser (assets/js/publications.js,
   assets/js/software.js, assets/js/gap-explorer.js, assets/js/agent-race.js,
   assets/js/follow-number.js and assets/js/strong-blocked.js), so static and live markup cannot drift. The featured projects exist only as static HTML: they are rendered here.
   No dependencies; needs only Node.js.
   ========================================================================== */
'use strict';
var fs = require('fs');
var path = require('path');
var ROOT = path.join(__dirname, '..');
var pubsJs = require(path.join(ROOT, 'assets/js/publications.js'));
var softwareJs = require(path.join(ROOT, 'assets/js/software.js'));
var gapJs = require(path.join(ROOT, 'assets/js/gap-explorer.js'));
var raceJs = require(path.join(ROOT, 'assets/js/agent-race.js'));
var numberJs = require(path.join(ROOT, 'assets/js/follow-number.js'));
var blockedJs = require(path.join(ROOT, 'assets/js/strong-blocked.js'));

function read(file) { return fs.readFileSync(path.join(ROOT, file), 'utf8'); }
function json(file) { return JSON.parse(read(file)); }
var esc = pubsJs.esc;

var pubData = json('data/publications.json');
var repoData = json('data/repos.json');
var projectData = json('data/projects.json');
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
/* data/projects.json must agree with data/repos.json; stop instead of publishing a mismatch */
function checkProjects() {
  var repos = {}, chosen = {}, ids = {};
  repoData.repos.forEach(function (r) { repos[r.name] = r; });
  projectData.projects.forEach(function (p) {
    if (!/^[a-z0-9-]+$/.test(p.id) || ids[p.id]) throw new Error('projects.json: bad or repeated id "' + p.id + '"');
    ids[p.id] = true;
    if (p.tier !== 'main' && p.tier !== 'learning') throw new Error('projects.json: ' + p.id + ': tier must be "main" or "learning"');
    p.repos.forEach(function (r) {
      if (!repos[r.name] || repos[r.name].url !== r.url) throw new Error('projects.json: ' + p.id + ': ' + r.name + ' is not in repos.json with the same URL');
      chosen[r.name] = true;
    });
  });
  repoData.repos.forEach(function (r) {
    if (!!r.featured !== !!chosen[r.name]) throw new Error('repos.json: set "featured": ' + !!chosen[r.name] + ' for ' + r.name + ' (it must match projects.json)');
  });
}

/* The SVG source, ready to inline: no XML prolog; title and description come from the data */
function schematicSvg(p) {
  var svg = read(p.schematic).replace(/^[\s\S]*?(?=<svg)/, '').trim();
  var seen = {}, prefix = 'sx-' + p.id + '-';
  (svg.match(/\sid="[^"]*"/g) || []).forEach(function (m) {
    var id = m.slice(5, -1);
    if (id.indexOf(prefix) !== 0 || seen[id]) throw new Error(p.schematic + ': id "' + id + '" must be unique and start with ' + prefix);
    seen[id] = true;
  });
  if (!seen[prefix + 'title'] || !seen[prefix + 'desc']) throw new Error(p.schematic + ': needs <title id="' + prefix + 'title"> and <desc id="' + prefix + 'desc">');
  return svg.replace(/<!--[\s\S]*?-->\s*/g, '')
    .replace(/(<title[^>]*>)[\s\S]*?(<\/title>)/, function (m, a, b) { return a + esc('Schematic: ' + p.title) + b; })
    .replace(/(<desc[^>]*>)[\s\S]*?(<\/desc>)/, function (m, a, b) { return a + esc(p.alt) + b; })
    .replace(/>\s*\n\s*</g, '><');
}

function projectCard(p, level) {
  var h = 'h' + level;
  function out(url, icon, label, cls) {
    return '<a class="' + cls + '" href="' + esc(url) + '" rel="noopener"><span class="icon" data-icon="' + esc(icon) + '"></span>' + esc(label) +
      '<span class="visually-hidden"> (' + esc(p.title) + ')</span></a>';
  }
  return '<li class="project-grid__item"><article class="card project" id="project-' + esc(p.id) + '" aria-labelledby="project-' + esc(p.id) + '-title">\n' +
    '<div class="project__media">' + schematicSvg(p) + '</div>\n' +
    '<div class="project__head"><' + h + ' class="card__title" id="project-' + esc(p.id) + '-title">' + esc(p.title) + '</' + h + '>' +
    (p.status ? '<span class="badge badge--accent">' + esc(p.status) + '</span>' : '') + '</div>\n' +
    '<p class="card__text">' + esc(p.explanation) + '</p>\n' +
    (p.highlights.length ? '<ul class="project__points">' + p.highlights.map(function (t) { return '<li>' + esc(t) + '</li>'; }).join('') + '</ul>\n' : '') +
    '<ul class="tag-list project__tools" aria-label="Tools">' + p.tools.map(function (t) { return '<li><span class="tag">' + esc(t) + '</span></li>'; }).join('') + '</ul>\n' +
    '<div class="project__links">' + p.repos.map(function (r) { return out(r.url, 'github', r.label, 'btn btn--secondary btn--sm'); }).join('') +
    (p.related || []).map(function (l) { return out(l.url, l.icon || 'external', l.label, 'repo__action'); }).join('') + '</div>\n' +
    '</article></li>';
}

function projectsHtml(tier, level) {
  return projectData.projects.filter(function (p) { return p.tier === tier; }).map(function (p) { return projectCard(p, level); }).join('\n');
}

checkProjects();
update('software.html', function (html) {
  html = block(html, 'projects', projectsHtml('main', 3), 'software.html');
  html = block(html, 'projects-learning', projectsHtml('learning', 4), 'software.html');
  html = block(html, 'pubs', softwareJs.renderPubs(pubData, repoData), 'software.html');
  return block(html, 'repos', softwareJs.renderGroups(repoData, pubData), 'software.html');
});

/* ---- ai-demo.html -------------------------------------------------------- */
update('ai-demo.html', function (html) {
  html = block(html, 'blocked-home', blockedJs.staticHome(json('data/strong-blocked.json')).map(blockedJs.toHtml).join('\n'), 'ai-demo.html');
  html = block(html, 'number-home', numberJs.staticHome(json('data/follow-number.json')).map(numberJs.toHtml).join('\n'), 'ai-demo.html');
  html = block(html, 'race-home', raceJs.staticHome(json('data/agent-race.json')).map(raceJs.toHtml).join('\n'), 'ai-demo.html');
  return block(html, 'explorer-home', gapJs.staticHome(json('data/gap-explorer.json')).map(gapJs.toHtml).join('\n'), 'ai-demo.html');
});

console.log(changed.length ? 'Updated: ' + changed.join(', ') : 'Everything is up to date.');
