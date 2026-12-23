# Page template and component catalogue

Every page of the site is plain HTML that loads two shared files:

- `assets/css/site.css` — design tokens and all components (light + dark).
- `assets/js/site.js` — injects the header/navigation and footer, marks the current page, runs the mobile menu and theme toggle, fills icon placeholders, and loads the chat launcher.

Rules for page builders:

- Do NOT write navigation or footer markup in a page (only the `<noscript>` fallback shown below). Navigation lives in `assets/js/site.js` (`NAV` array).
- Do NOT edit `site.css` / `site.js`. If a page needs extra styles, put them in a `<style>` block in that page's `<head>` (after the `site.css` link) or in `assets/css/<page>.css`, and use the tokens (`var(--accent)`, `var(--border)`, …) so both themes work. Never hard-code colours.
- All internal links are relative (`research.html`, `assets/img/…`). All pages live in the repo root.
- One `<h1>` per page (inside `.page-hero`). Sections use `<h2>`, cards and list items `<h3>`.
- Page file names: `index.html`, `research.html`, `publications.html`, `software.html`, `ai-demo.html`, `lab.html`, `updates.html`, `join.html`, `chatbot.html`, plus `404.html` (the only page with `<base href="/">`, because GitHub Pages serves it at any path).
- Publication rows are never written by hand: they are generated from `data/publications.json` in one shared format (`compactHtml()` in `assets/js/publications.js`). Blocks between `<!-- STATIC:name -->` markers are rewritten by `node tools/prerender.js`; see `README.md`.
- `chatbot.html` uses a compact title block (`.chat-head`) instead of `.page-hero`, so the chat panel fits in the first viewport.
- Topic slugs (used in `publications.html?topic=<slug>` and as section ids `research.html#<slug>`): `medical-devices`, `machine-learning`, `phononic-crystals`, `advanced-manufacturing`, `mems-nems`. The homepage also links to `research.html#sponsored-research`.
- Contact email is `alaie@nmsu.edu` only.

## 1. Page skeleton (copy exactly, replace the UPPERCASE placeholders)

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>PAGE TITLE — Seyedhamidreza Alaie</title>
  <meta name="description" content="ONE-SENTENCE DESCRIPTION OF THIS PAGE.">
  <link rel="canonical" href="https://seyeala.github.io/FILE.html">
  <meta property="og:type" content="website">
  <meta property="og:site_name" content="Seyedhamidreza Alaie">
  <meta property="og:title" content="PAGE TITLE — Seyedhamidreza Alaie">
  <meta property="og:description" content="ONE-SENTENCE DESCRIPTION OF THIS PAGE.">
  <meta property="og:url" content="https://seyeala.github.io/FILE.html">
  <meta property="og:image" content="https://seyeala.github.io/assets/img/og.png">
  <meta property="og:image:width" content="1200">
  <meta property="og:image:height" content="630">
  <meta property="og:image:alt" content="Seyedhamidreza Alaie, Assistant Professor, Mechanical &amp; Aerospace Engineering, New Mexico State University">
  <meta name="twitter:card" content="summary_large_image">
  <meta name="twitter:title" content="PAGE TITLE — Seyedhamidreza Alaie">
  <meta name="twitter:description" content="ONE-SENTENCE DESCRIPTION OF THIS PAGE.">
  <meta name="twitter:image" content="https://seyeala.github.io/assets/img/og.png">
  <link rel="icon" href="assets/img/favicon.svg" type="image/svg+xml">
  <meta name="theme-color" content="#ffffff">
  <script>
    (function(){try{var t=localStorage.getItem('theme');if(t!=='light'&&t!=='dark'){t=window.matchMedia&&window.matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light';}document.documentElement.setAttribute('data-theme',t);var m=document.querySelector('meta[name="theme-color"]');if(m){m.setAttribute('content',t==='dark'?'#121114':'#ffffff');}}catch(e){}})();
  </script>
  <link rel="stylesheet" href="assets/css/site.css">
  <script src="assets/js/site.js" defer></script>
</head>
<body>
  <a class="skip-link" href="#main">Skip to content</a>

  <header id="site-header" class="site-header">
    <noscript>
      <nav class="noscript-nav" aria-label="Primary">
        <a href="index.html">Home</a>
        <a href="research.html">Research</a>
        <a href="publications.html">Publications</a>
        <a href="software.html">Software &amp; ML</a>
        <a href="ai-demo.html">AI Demo</a>
        <a href="lab.html">Lab &amp; Team</a>
        <a href="updates.html">News</a>
        <a href="join.html">Join &amp; Contact</a>
        <a href="chatbot.html">Ask</a>
      </nav>
    </noscript>
  </header>

  <main id="main">

    <section class="page-hero">
      <div class="container">
        <p class="eyebrow">SHORT LABEL</p>
        <h1>PAGE TITLE</h1>
        <p class="lead">ONE OR TWO INTRODUCTORY SENTENCES.</p>
      </div>
    </section>

    <section class="section" id="SECTION-ID" aria-labelledby="SECTION-ID-title">
      <div class="container">
        <div class="section-head">
          <div class="section-head__text">
            <h2 id="SECTION-ID-title">SECTION TITLE</h2>
          </div>
        </div>
        <!-- components -->
      </div>
    </section>

  </main>

  <footer id="site-footer" class="site-footer">
    <noscript>
      <div class="container site-footer__bottom">
        <p>Seyedhamidreza Alaie · Mechanical &amp; Aerospace Engineering · <a href="https://www.nmsu.edu/">New Mexico State University</a> · <a href="mailto:alaie@nmsu.edu">alaie@nmsu.edu</a></p>
      </div>
    </noscript>
  </footer>

  <!-- page-specific scripts go here, e.g. <script src="assets/js/publications.js" defer></script> -->
</body>
</html>
```

Notes on the skeleton:

- The inline theme script must stay in `<head>` before the stylesheet (prevents a flash of the wrong theme). The theme is stored in `localStorage` under the key `theme` (`"light"` / `"dark"`) and applied as `<html data-theme="…">`.
- `site.js` is loaded with `defer` in `<head>`. It fills `#site-header` and `#site-footer` (replacing the `<noscript>` content), so both elements must exist with those ids and classes.
- The current navigation entry is detected from the file name. To force it, set `<body data-page="research.html">`.
- The floating chat launcher (`assets/js/chat-widget.js`) is appended automatically on every page. To opt out (as on `chatbot.html`, and on `ai-demo.html`, where the button would cover the sliders on a phone), use `<body data-no-chat>`.
- The homepage (`index.html`) uses canonical `https://seyeala.github.io/` and additionally carries the JSON-LD `Person` block; other pages do not need JSON-LD.
- Page-specific scripts that need the header/footer or icons can rely on `DOMContentLoaded`; `site.js` (deferred, listed first) has run by then.

### JavaScript helpers exposed by site.js

```js
Site.icon('github')            // -> SVG markup string for an icon
Site.hydrateIcons(rootElement) // fill <span data-icon="…"> placeholders inside dynamically rendered HTML
Site.getTheme()                // 'light' | 'dark'
Site.setTheme('dark')          // set + persist
Site.profiles                  // [{icon,label,href}] Scholar, GitHub, LinkedIn, ResearchGate, NIH bibliography
document.addEventListener('themechange', function (e) { /* e.detail.theme */ });
```

If you render HTML with JavaScript (publication lists, repo cards), call `Site.hydrateIcons(container)` afterwards.

## 2. Design tokens (CSS custom properties)

| Token | Purpose |
|---|---|
| `--bg`, `--bg-subtle` | page background, tinted band background |
| `--surface`, `--surface-raised` | card / input background |
| `--text`, `--text-muted` | body text, secondary text |
| `--border`, `--border-strong` | hairlines, input/chip borders |
| `--accent`, `--accent-hover` | NMSU crimson for links, eyebrows, active states (text-safe in both themes) |
| `--accent-solid`, `--accent-solid-hover`, `--on-accent` | filled buttons / active chips and their text colour |
| `--accent-soft`, `--accent-border` | tinted accent background and its border |
| `--shadow-sm`, `--shadow-md` | card shadow, hover shadow |
| `--font-sans`, `--font-mono` | system font stacks (no web fonts are loaded) |
| `--fs-xs` … `--fs-3xl` | type scale (13px … fluid 54px) |
| `--space-1` … `--space-8` | spacing scale (4, 8, 12, 16, 24, 32, 48, 64px) |
| `--section-y`, `--gutter` | fluid vertical section padding, horizontal page gutter |
| `--container`, `--container-narrow` | 72rem and 46rem content widths |
| `--radius-sm`, `--radius`, `--radius-lg` | 6, 10, 16px |
| `--header-h` | sticky header height (4rem) |

Breakpoints used: 30rem, 40rem, 48rem, 56rem, 62rem, 75rem (below 75rem the navigation collapses into the menu button).

## 3. Layout

```html
<div class="container">…</div>                    <!-- 72rem max width + gutters -->
<div class="container container--narrow">…</div>  <!-- 46rem, for text-only pages -->

<section class="section">…</section>               <!-- standard vertical padding -->
<section class="section section--alt">…</section>  <!-- tinted band with hairline borders -->
<section class="section section--tight">…</section><!-- 60% padding -->
```

Two plain `.section`s in a row automatically share one gap. Alternate `.section` and `.section--alt` to create rhythm.

Grids (1 column on phones, 2 from 40rem, 3/4 from 62rem):

```html
<div class="grid grid--2">…</div>
<div class="grid grid--3">…</div>
<div class="grid grid--4">…</div>
<div class="grid grid--auto">…</div>  <!-- as many 17rem+ columns as fit -->
```

Main column + sidebar (stacks below 56rem):

```html
<div class="container split">            <!-- 1.6fr / 1fr -->
  <div>MAIN</div>
  <aside>SIDEBAR</aside>
</div>
<div class="split split--even split--center">…</div>  <!-- 1fr / 1fr, vertically centred -->
```

Vertical stack with consistent gaps (children's own margins are reset):

```html
<div class="stack">…</div>
<div class="stack stack--lg">…</div>
```

Long-form text (limits line length to 44rem, comfortable paragraph size):

```html
<div class="prose">
  <h2>Heading</h2>
  <p>Text with a <a href="#">link</a>.</p>
</div>
```

Utilities: `.lead` (intro paragraph), `.eyebrow` (small uppercase accent label), `.text-muted`, `.text-sm`, `.mt-0`, `.mb-0`, `.nowrap`, `.visually-hidden`, `.no-print`, and the `hidden` attribute (always wins).

## 4. Components

### Page hero (inner pages)

```html
<section class="page-hero">
  <div class="container">
    <p class="eyebrow">Research</p>
    <h1>Page title</h1>
    <p class="lead">Introductory sentence.</p>
  </div>
</section>
```

### Home hero (index.html only)

```html
<section class="hero" aria-labelledby="hero-title">
  <div class="container hero__inner">
    <div class="hero__text">
      <p class="eyebrow">New Mexico State University</p>
      <h1 class="hero__title" id="hero-title">Seyedhamidreza Alaie</h1>
      <p class="hero__role">Assistant Professor <span>Mechanical &amp; Aerospace Engineering, New Mexico State University</span></p>
      <p class="hero__statement">Research statement.</p>
      <div class="hero__actions">
        <a class="btn btn--primary" href="research.html">Explore research</a>
        <a class="btn btn--secondary" href="publications.html">Publications</a>
      </div>
      <ul class="icon-links">…</ul>
    </div>
    <div class="hero__media">
      <picture>…<img class="hero__photo" …></picture>
    </div>
  </div>
</section>
```

### Section heading

```html
<div class="section-head">
  <div class="section-head__text">
    <p class="eyebrow">Optional eyebrow</p>
    <h2 id="x-title">Section title</h2>
    <p>Optional one-sentence introduction.</p>
  </div>
  <a class="link-arrow section-head__action" href="publications.html">Optional action</a>
</div>
```

### Card

```html
<article class="card">
  <span class="card__icon"><span class="icon" data-icon="layers"></span></span>  <!-- optional -->
  <p class="card__eyebrow">Optional eyebrow</p>
  <h3 class="card__title">Card title</h3>
  <p class="card__text">Card text.</p>
  <p class="card__footer">
    <a class="link-arrow" href="#">Action</a>
    <span class="tag">Tag</span>
  </p>
</article>
```

Variants:

- `card card--link` — the whole card is clickable. Put `class="card__link"` on the `<a>` inside `.card__title`. Other links in `.card__footer` / `.card__text` stay independently clickable.
- `card card--accent` — crimson-tinted card for one highlighted item per group.
- `card card--flat` — no background or shadow.
- Image on top:

```html
<article class="card card--link">
  <div class="card__media"><img src="assets/img/lab-layout-800.webp" width="800" height="450" alt="" loading="lazy"></div>
  <h3 class="card__title"><a class="card__link" href="lab.html">Title</a></h3>
  <p class="card__text">Text.</p>
</article>
```

Put cards in a `.grid`; they stretch to equal height and `.card__footer` sticks to the bottom.

### Buttons and links

```html
<div class="btn-row">
  <a class="btn btn--primary" href="#">Primary</a>
  <a class="btn btn--secondary" href="#"><span class="icon" data-icon="download"></span>Secondary</a>
  <a class="btn btn--ghost" href="#">Ghost</a>
  <a class="btn btn--secondary btn--sm" href="#">Small</a>
  <button type="button" class="btn btn--primary">Button element</button>
</div>

<a class="link-arrow" href="publications.html">All publications</a>  <!-- arrow is added by CSS -->

<button type="button" class="icon-btn" aria-label="Describe the action"><span class="icon" data-icon="close"></span></button>
```

Use at most one `btn--primary` per group.

### Icons

`<span class="icon" data-icon="NAME"></span>` — site.js replaces the placeholder with an inline SVG that inherits the text colour and size. Icons are decorative; always keep a visible text label next to them or an `aria-label` on the link/button.

Available names: `scholar`, `github`, `linkedin`, `researchgate`, `book` (NIH bibliography), `file` (CV / PDF), `download`, `mail`, `phone`, `pin`, `external`, `link`, `arrow`, `search`, `menu`, `close`, `sun`, `moon`, `chat`, `sparkle`, `code`, `cpu`, `network`, `heart`, `grid`, `layers`, `flask`, `users`, `calendar`, `award`, `database`, `star`, `fork`, `info`.

Topic icons used on the homepage: medical-devices `heart`, machine-learning `network`, phononic-crystals `grid`, advanced-manufacturing `layers`, mems-nems `cpu`.

### Icon links (profile / resource pills)

```html
<ul class="icon-links">
  <li><a class="icon-link" href="https://scholar.google.com/citations?user=QzISygIAAAAJ&amp;hl=en" rel="me noopener"><span class="icon" data-icon="scholar"></span>Google Scholar</a></li>
  <li><a class="icon-link" href="https://github.com/seyeala" rel="me noopener"><span class="icon" data-icon="github"></span>GitHub</a></li>
  <li><a class="icon-link" href="https://www.linkedin.com/in/seyedhamidreza-alaie-%E2%80%9Chamid%E2%80%9D-82693960" rel="me noopener"><span class="icon" data-icon="linkedin"></span>LinkedIn</a></li>
  <li><a class="icon-link" href="https://www.researchgate.net/profile/Seyedhamidreza_Alaie" rel="me noopener"><span class="icon" data-icon="researchgate"></span>ResearchGate</a></li>
  <li><a class="icon-link" href="https://www.ncbi.nlm.nih.gov/sites/myncbi/1jUDgZhrz5eA9/bibliography/53461937/public/?sortby=pubDate&amp;sdirection=descending" rel="noopener"><span class="icon" data-icon="book"></span>NIH bibliography</a></li>
  <li><a class="icon-link" href="CV.pdf"><span class="icon" data-icon="file"></span>CV</a></li>
  <li><a class="icon-link" href="mailto:alaie@nmsu.edu"><span class="icon" data-icon="mail"></span>alaie@nmsu.edu</a></li>
</ul>
```

### Tags, badges, chips

```html
<ul class="tag-list">
  <li><span class="tag">TensorFlow</span></li>                                   <!-- static label -->
  <li><a class="tag" href="publications.html?topic=mems-nems">MEMS &amp; NEMS</a></li> <!-- linked label -->
  <li><span class="badge">2021–2025</span></li>                                  <!-- small status marker -->
  <li><span class="badge badge--accent">PI</span></li>
</ul>

<!-- chip = toggle button for filters; active state is aria-pressed="true" (or class is-active on links) -->
<button type="button" class="chip" aria-pressed="true">All <span class="chip__count">24</span></button>
<button type="button" class="chip" aria-pressed="false" data-topic="medical-devices">Medical devices</button>
```

### Filter bar (search + chips + result count)

```html
<div class="filter-bar" role="search">
  <label class="filter-bar__search">
    <span class="visually-hidden">Search publications</span>
    <span class="icon" data-icon="search"></span>
    <input class="input" type="search" placeholder="Search title, author, venue…">
  </label>
  <p class="filter-bar__count" aria-live="polite">24 publications</p>
  <div class="filter-bar__chips" role="group" aria-label="Filter by topic">
    <button type="button" class="chip" aria-pressed="true" data-topic="">All</button>
    <button type="button" class="chip" aria-pressed="false" data-topic="medical-devices">Medical devices</button>
    <button type="button" class="chip" aria-pressed="false" data-topic="machine-learning">Machine learning</button>
    <button type="button" class="chip" aria-pressed="false" data-topic="phononic-crystals">Phononic crystals</button>
    <button type="button" class="chip" aria-pressed="false" data-topic="advanced-manufacturing">Advanced manufacturing</button>
    <button type="button" class="chip" aria-pressed="false" data-topic="mems-nems">MEMS &amp; NEMS</button>
  </div>
</div>

<p class="empty-state" hidden>No publications match your search.</p>
```

The CSS only styles the bar; the page's own script does the filtering (toggle `aria-pressed`, set the `hidden` attribute on non-matching items, update the count). `.input` can be used for any text field.

### Publication list

```html
<ol class="pub-list">
  <li>
    <article class="pub" data-topics="phononic-crystals" data-year="2015">
      <div class="pub__year">2015</div>
      <div class="pub__body">
        <h3 class="pub__title"><a href="https://www.nature.com/articles/ncomms8228">Paper title</a></h3>
        <p class="pub__authors"><strong>S. Alaie</strong>, A. Coauthor, and B. Coauthor</p>
        <p class="pub__venue"><em>Journal Name</em>, 2015, 6: p. 7228</p>
        <ul class="pub__links">
          <li><a href="https://…">Article <span class="icon" data-icon="external"></span></a></li>
          <li><a href="https://…">Code <span class="icon" data-icon="code"></span></a></li>
          <li><a class="tag" href="publications.html?topic=phononic-crystals">Phononic crystals</a></li>
        </ul>
      </div>
    </article>
  </li>
</ol>
```

Wrap Dr. Alaie's name in `<strong>` inside `.pub__authors`. `.pub__year` sits in a left column from 40rem up and above the title on phones. `.pub__links` is optional. To hide a filtered-out entry, set `hidden` on the `<li>`.

### Person card

```html
<!-- with a photo -->
<article class="card person">
  <img class="avatar avatar--lg" src="assets/img/team-dsc01028-square-400.jpg" width="400" height="400" alt="Portrait of FULL NAME" loading="lazy">
  <div class="person__body">
    <h3 class="person__name">Full Name</h3>
    <p class="person__role">Role · years</p>
    <p class="person__bio">Short biography from the original team page.</p>
    <ul class="person__links">
      <li><a href="https://www.linkedin.com/in/…" rel="noopener"><span class="icon" data-icon="linkedin"></span>LinkedIn</a></li>
    </ul>
  </div>
</article>

<!-- without a photo: initials avatar (never hotlink LinkedIn images) -->
<article class="card person">
  <span class="avatar avatar--lg" aria-hidden="true">FN</span>
  <div class="person__body">
    <h3 class="person__name">Full Name</h3>
    <p class="person__role">Role</p>
    <p class="person__bio">Short biography.</p>
  </div>
</article>
```

Avatar sizes: `avatar avatar--sm` (48px), `avatar` (72px), `avatar avatar--lg` (104px). `.person` also works without `.card` (compact lists). In a card the avatar sits beside the text from 30rem up and above it on phones; add `person--stacked` to always stack. Put person cards in `<div class="grid grid--2">`.

### Timeline / news list

```html
<ol class="timeline">
  <li class="timeline__item">
    <time class="timeline__date" datetime="2023-12">December 2023</time>
    <h3 class="timeline__title">Optional headline</h3>
    <p class="timeline__text">News text.</p>
  </li>
  <li class="timeline__item">
    <time class="timeline__date" datetime="2023-05">May 2023</time>
    <p class="timeline__text">News text without a headline.</p>
  </li>
</ol>
```

Newest first.

### Definition list (equipment, facts) and table

```html
<dl class="spec-list">
  <div><dt>Equipment name</dt><dd>Description or specification.</dd></div>
  <div><dt>Second item</dt><dd>Description.</dd></div>
</dl>

<!-- compact, always stacked: for sidebars and inside cards -->
<dl class="spec-list spec-list--compact">
  <div><dt>Position</dt><dd>Assistant Professor</dd></div>
</dl>

<div class="table-wrap">
  <table class="table">
    <caption>Optional caption.</caption>
    <thead><tr><th scope="col">Instrument</th><th scope="col">Use</th></tr></thead>
    <tbody>
      <tr><th scope="row">Name</th><td>What it is used for</td></tr>
    </tbody>
  </table>
</div>
```

Each `dt`/`dd` pair must be wrapped in a `<div>`. `.table-wrap` gives the border, radius and horizontal scrolling on phones — always wrap tables in it.

### Callout

```html
<div class="callout">
  <h3 class="callout__title">Note</h3>
  <p>Neutral side note.</p>
</div>
<div class="callout callout--accent">
  <h3 class="callout__title">Ph.D. student opening</h3>
  <p>The one thing a reader must not miss.</p>
</div>
```

### Figure with caption

```html
<figure class="figure figure--paper">
  <picture>
    <source type="image/webp" srcset="assets/img/research-overview-800.webp 800w, assets/img/research-overview-1600.webp 1600w" sizes="(min-width: 72rem) 72rem, 100vw">
    <img src="assets/img/research-overview-1600.jpg" width="1600" height="900" alt="DESCRIBE THE FIGURE" loading="lazy">
  </picture>
  <figcaption>Caption.</figcaption>
</figure>
```

- `figure` — rounded image with a hairline border.
- `figure figure--paper` — adds a white mat; use for diagrams drawn on a white background (research overview, lab layout) so they read correctly in dark mode.
- `figure figure--plain` — no border or radius.
- Always set `width`/`height` on `<img>` and write a real `alt`.

### Call-to-action band (last section of a page)

```html
<section class="section cta" aria-labelledby="cta-title">
  <div class="container cta__inner">
    <div class="cta__text">
      <p class="eyebrow">Join the lab</p>
      <h2 id="cta-title">Ph.D. student opening</h2>
      <p>Supporting sentence.</p>
    </div>
    <div class="btn-row">
      <a class="btn btn--primary" href="join.html">Join &amp; contact</a>
      <a class="btn btn--secondary" href="mailto:alaie@nmsu.edu"><span class="icon" data-icon="mail"></span>alaie@nmsu.edu</a>
    </div>
  </div>
</section>
```

### Header, footer, skip link

Rendered by `site.js`; only the mounts from the skeleton are needed. Classes involved (do not reuse for other purposes): `site-header`, `site-header__inner`, `brand`, `site-nav`, `site-nav__list`, `site-nav__link`, `site-nav__ask`, `nav-toggle`, `theme-toggle`, `icon-btn`, `noscript-nav`, `site-footer`, `site-footer__*`, `skip-link`. The header is sticky (4rem); in-page anchors are offset automatically via `scroll-padding-top`.

The chat widget should use a class of `chat-launcher` or a `data-chat-widget` attribute on its root so print styles hide it, and a `z-index` above 100 (header) and below 300 (skip link).

## 5. Images in assets/img

| File | Size | Use |
|---|---|---|
| `profile-400.webp` / `profile-400.jpg` | 400×400 | profile photo |
| `profile-800.webp` / `profile-800.jpg` | 800×800 | profile photo 2x (source photo is only 504px wide, so this is upscaled) |
| `research-overview-800.webp`, `research-overview-1600.webp`, `research-overview-1600.jpg` | 16:9 (1600×900) | research overview diagram (original `V03.jpg`) |
| `lab-layout-800.webp`, `lab-layout-1600.webp`, `lab-layout-1600.jpg` | 16:9 (1600×900) | lab layout (original `Lab_Layout_V02.jpg`) |
| `team-dsc01028-800.webp`, `team-dsc01028-1600.webp`, `team-dsc01028-1600.jpg` | 3:2 (1600×1067) | team member photo (original `DSC01028.jpg`, used on the original team page for Nicklaus) |
| `team-dsc01028-square-400.webp`, `team-dsc01028-square-800.webp`, `team-dsc01028-square-400.jpg` | square | the same photo cropped to the face, for `.avatar` |
| `favicon.svg` | — | favicon |
| `og.png` | 1200×630 | Open Graph / Twitter share image |

Profile photo markup:

```html
<picture>
  <source type="image/webp" srcset="assets/img/profile-400.webp 400w, assets/img/profile-800.webp 800w" sizes="160px">
  <img class="avatar avatar--lg" src="assets/img/profile-400.jpg" width="400" height="400" alt="Portrait of Seyedhamidreza Alaie" loading="lazy">
</picture>
```

Square avatar from the team photo:

```html
<picture>
  <source type="image/webp" srcset="assets/img/team-dsc01028-square-400.webp 400w, assets/img/team-dsc01028-square-800.webp 800w" sizes="104px">
  <img class="avatar avatar--lg" src="assets/img/team-dsc01028-square-400.jpg" width="400" height="400" alt="Portrait of FULL NAME" loading="lazy">
</picture>
```

## 6. Accessibility and quality checklist

- Landmarks: one `<header>`, one `<main id="main">`, one `<footer>`; sections labelled with `aria-labelledby`.
- Heading order without gaps (h1 → h2 → h3).
- Every image has `alt`, `width` and `height`; below-the-fold images use `loading="lazy"`.
- Interactive controls are real `<a>` / `<button>` elements with visible focus (provided by site.css).
- Text and background colours come from tokens only, so contrast holds in both themes (AA).
- No horizontal scrolling at 360px: wrap tables in `.table-wrap`, never set fixed pixel widths.
- External links: plain `<a href>`; add `rel="noopener"` (and `rel="me noopener"` for Dr. Alaie's own profiles).
