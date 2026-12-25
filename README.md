# Seyedhamidreza Alaie — academic website

Source of <https://seyeala.github.io/>, the website of Dr. Seyedhamidreza (Hamid) Alaie, Assistant Professor, Mechanical & Aerospace Engineering, New Mexico State University.

It is a static site served by GitHub Pages straight from the repository root: plain HTML, CSS and vanilla JavaScript. There is no build step, no framework and no package to install.

## Backup of the previous site

The site as it was before the December 2026 redesign is kept in the branch **`backup/main-pre-redesign-2026-12-23`**. To look at an old file: `git show backup/main-pre-redesign-2026-12-23:about.html`. To restore everything: reset or merge `main` to that branch.

The older TensorFlow.js webcam demo (`script.js`, `style.css`, `package.json`, `tfjs_model/`) was removed from `main` in the redesign. It is still in that backup branch and in the Git history. (The previous README also named an archival branch `archive/pre-housekeeping-2026-09-26`; it is not among the branches of this clone, so check on GitHub whether it still exists.)

## Site map

| Page | File | Content |
|---|---|---|
| Home | `index.html` | Biography, research areas, selected publications, software, latest news, opening |
| Research | `research.html` | Overview figure, five research areas with representative papers, sponsored research, open resources |
| Publications | `publications.html` | Full list with search, topic / type filters, abstracts, citations and BibTeX |
| Software & ML | `software.html` | Featured projects with schematics, machine-learning publications and the curated GitHub repositories |
| AI Demo | `ai-demo.html` | A row of demo icons; each opens its demo below. GAP-LRD: the Gap Explorer, a clickable, recorded snapshot of two finished cycles of a GAP-LRD project (two research gaps, their grades, the reasoning on record, quotes and papers). Agent Race: a scripted replay of three ways for AI agents to work (Single, Pro, Ultra), with recorded answers and scores. Follow the Number: one value per share taken apart back to its sources, with a live model, checks and a one-page report. Demo only, not financial advice. Strong, but Blocked: a wall bracket in 3D with its saved stress results. A visitor can push on it and ask for approval; the answer is always Blocked, with the 14 reasons on record. Teaching demo, not an approved design. |
| Lab & Team | `lab.html` | Principal investigator, members, alumni, facilities and equipment |
| News | `updates.html` | News by year |
| Join & Contact | `join.html` | Opening, contact details, service, outreach |
| Ask | `chatbot.html` | Site assistant (chat front end, see below) |
| Not found | `404.html` | Shown by GitHub Pages for any missing URL |

Old addresses still work. These files only redirect: `about.html` → `index.html`; `laboratory.html` and `team.html` → `lab.html`; `ml.html` → `software.html`; `News.html` → `updates.html`; `opportunities.html`, `service.html`, `outreach.html` and `calendar.html` → `join.html`.

Other files: `sitemap.xml`, `robots.txt`, `.nojekyll` (tells GitHub Pages to serve the folders as they are), and the original full-size images `profile.png`, `V03.jpg`, `Lab_Layout_V02.jpg`, `DSC01028.jpg` (the pages use the optimised copies in `assets/img/`).

```
assets/css/site.css          design tokens and all shared components (light + dark)
assets/css/pages/*.css       page-specific styles
assets/js/site.js            header, navigation, footer, theme toggle, icons; loads the chat launcher
assets/js/publications.js    publications page (also the shared publication-row format)
assets/js/software.js        software page
assets/js/demos.js           AI Demo: the icons that open and close a demo
assets/js/gap-explorer.js    AI Demo: views, links and error states of the Gap Explorer
assets/js/agent-race-engine.js AI Demo: the Agent Race without the page: tools, code check, steps
assets/js/agent-race.js      AI Demo: views, links, player and error states of the Agent Race
assets/js/follow-number-engine.js AI Demo: Follow the Number without the page: valuation, breakdown, checks, tool rules
assets/js/follow-number.js   AI Demo: views, links, sliders, report and error states of Follow the Number
assets/js/strong-blocked-engine.js AI Demo: Strong, but Blocked without the page: mesh, adding up saved stress, rules, addresses
assets/js/strong-blocked-scene.js AI Demo: its 3D picture (WebGL 2, no library), arrow, mouse, touch and keys
assets/js/strong-blocked.js  AI Demo: its views, links, sliders and error states
assets/js/chat-core.js       site assistant: tools, router, formatters
assets/js/chat-widget.js     floating "Ask" launcher
assets/vendor/deep-chat/     vendored chat web component (MIT)
assets/img/                  optimised images, favicon, share image
assets/img/projects/*.svg    schematics of the featured projects
data/                        the site's content as JSON (see below)
docs/                        PAGE_TEMPLATE.md (components), CHATBOT.md (assistant and backend)
tools/prerender.js           optional helper that refreshes the static HTML from data/
tools/test-gap-explorer.js   optional check of the Gap Explorer and its data
tools/export-agent-race.py   makes data/agent-race.json from a copy of the agents' repository
tools/test-agent-race.js     optional check of the Agent Race and its data
tools/test-follow-number.js  optional check of Follow the Number and its data
tools/export-strong-blocked.py makes data/strong-blocked.json and data/strong-blocked-mesh.bin from a copy of MECH-ENG-DNA
tools/test-strong-blocked.js optional check of Strong, but Blocked and its data
```

## Preview locally

```
python3 -m http.server 8000
```

then open <http://localhost:8000/>. A web server is needed (opening the files directly does not work, because the pages load `data/*.json`).

## Data files and how to update the site

Most content lives in four JSON files (four more, `data/gap-explorer.json`, `data/agent-race.json`, `data/follow-number.json` and `data/strong-blocked.json`, belong to the AI Demo, and so does `data/strong-blocked-mesh.bin`). The pages read them in the browser, and each page also carries a static copy of the same content so it works without JavaScript and for search engines. After changing a data file, refresh those static copies with

```
node tools/prerender.js
```

(needs only Node.js, no packages). It rewrites just the blocks between `<!-- STATIC:… -->` markers. If you skip it the live pages still show the new data; only the no-JavaScript copy is stale. The exception is the featured projects: they exist only as static HTML, so the script must be run after changing them.

### Add a publication — `data/publications.json`

Add an object to `publications`:

```json
{
  "id": "firstauthor-2027-short-title",
  "title": "Title exactly as published",
  "authors": ["First Author", "Seyedhamidreza Alaie"],
  "venue": "Journal Name",
  "venueShort": "J. Name",
  "year": 2027,
  "volume": "12", "issue": "3", "pages": "100-110",
  "type": "journal",
  "doi": "10.xxxx/xxxxx",
  "url": "https://doi.org/10.xxxx/xxxxx",
  "pmid": "12345678",
  "topics": ["medical-devices"],
  "featured": false,
  "abstract": "Optional. The first sentences of the published abstract."
}
```

- `type`: `journal`, `conference`, `preprint`, `thesis` or `book-chapter`.
- `topics`: slugs from the `topics` list at the top of the file.
- `featured: true` puts the paper under "Selected publications" on the home and publications pages.
- `id` must be unique; leave out fields that do not apply.

Then run `node tools/prerender.js`. The representative papers on `research.html` are chosen by hand: copy an existing `<li><article class="pub">…</article></li>` in the right section, change its DOI link, and run the script, which fills in the rest.

### Add a repository — `data/repos.json`

Add an object to `repos` with `name` (exact GitHub name), `url`, `title`, `description`, `category` (`research`, `ml-methods`, `llm`, `teaching`, `other`), `language`, `topics`, `updated` (`YYYY-MM-DD`), `featured`, and optionally `relatedPublication` (a DOI from `publications.json`; this adds a "Related paper" link to the card). Add `"isPaperCode": true` as well only for the one repository that is the code of that paper: it alone supplies the paper's "Code" link on every page and in the assistant. `featured` must be `true` exactly for the repositories used in `data/projects.json`; the script stops with a message if the two files disagree. `quality: "stub"` hides a repository from the page and from the assistant. Run `node tools/prerender.js`.

### Add a featured project — `data/projects.json`

The "Featured projects" section of `software.html` is generated from this file, in file order.

1. Make sure each repository is in `data/repos.json`, and set `"featured": true` there.
2. Add an object to `projects`: `id` (lower case and hyphens; the card's address becomes `software.html#project-<id>`), `tier` (`main`, or `learning` for the smaller "Learning and teaching" row), `title`, `explanation` (at most about 60 words), `highlights` (two short points), `tools`, `status` (a label such as `"In development"`, or `null`), `repos` (`name`, `url`, `label` for each), `related` (other links: `label`, `url`, `icon`), `keywords` (extra words the assistant should recognise), `schematic` (path of the SVG) and `alt` (a description of the drawing for screen readers).
3. Draw the schematic as `assets/img/projects/<id>.svg`. Copy an existing one: `viewBox="0 0 360 300"` (240 high for the learning row), text at the shared 13-unit size so it stays readable on phones, the `sx-…` classes from `assets/css/pages/software.css` instead of colours so it follows both themes, and every `id` starting with `sx-<id>-`. Opening the file through the local server shows it with the site's styles.
4. Run `node tools/prerender.js`. It checks the data, puts the title and `alt` text into the drawing and writes the cards.

To remove a project, delete its object and set `"featured": false` on its repositories.

### Add a news item — `data/site.json`

Add an object at the top of `news` (newest first):

```json
{ "date": "2027-01", "displayDate": "January 2027", "text": "One or two sentences." }
```

Run `node tools/prerender.js`; the home page shows the first three items and `updates.html` groups all of them by year.

### Add a team member

1. Add the person to `team.members` in `data/site.json` (`name`, `role`, `status`: `current` or `alumni`, `bio`, `joined`, `links`). The assistant answers from this.
2. Copy an `<article class="card person">` block in `lab.html` into the Members or Alumni grid and edit it. For a photo, put a square image in `assets/img/` and use the `<picture>` markup shown in `docs/PAGE_TEMPLATE.md`; without a photo use the initials avatar (`<span class="avatar avatar--lg">AB</span>`). Do not hotlink LinkedIn images; those links expire.

### The AI Demo — `data/gap-explorer.json`, `data/agent-race.json`, `data/follow-number.json` and `data/strong-blocked.json`

`ai-demo.html` holds four demos. The first is the Gap Explorer. It shows a recorded snapshot of two finished cycles; no AI runs on the page and nothing is computed. The data file is produced and checked outside this repository, so **do not edit it by hand**: recorded passages and quotes must stay word for word. Replace the whole file with a new checked export, then run

```
node tools/prerender.js
node tools/test-gap-explorer.js
```

The first command refreshes the summary shown without JavaScript and behind the error screen. The second checks that the file has only the expected fields, that all references resolve, that every view renders, and that links use https.

Every view has its own address, for example `ai-demo.html#/card/fidelity/rubric`, `#/score/advantage-cycle-2-legitimacy` or `#/paper/hoj-2021`. A `?from=` part only keeps the trail; "Copy link" leaves it out. Text from the data file is always inserted as text, never as HTML. The steps of the guided tour are in `TOUR` in `assets/js/gap-explorer.js`.

The second demo is the Agent Race (addresses start with `#race/`). Its answers, tokens, times and scores are recorded results from [Registered_OS_NVDA_Tools](https://github.com/seyeala/Registered_OS_NVDA_Tools). The runs saved answers, not steps, so the steps on the page are reconstructed and labelled so. The database tools and Ultra's code check really run in the browser; no AI does. To refresh the data (Python 3.12 or later with PyYAML), then the static summary, then check:

```
python3 tools/export-agent-race.py PATH_TO_A_CHECKOUT_OF_THAT_REPOSITORY
node tools/prerender.js
node tools/test-agent-race.js
```

**Do not edit `data/agent-race.json` by hand.** The test compares the scores with the published report, so after new runs its expected numbers need an update too. Views: `#race/` (the race), `#race/break` (choose a mistake and the rules), `#race/scores` and `#race/step/ultra/5` (one step). Settings follow a `?`, for example `#race/break?q=weight-2&slips=orders&more=1` or `#race/?runs=2-4-1` (the recorded run shown for Single, Pro and Ultra).

The third demo is Follow the Number (addresses start with `#number/`). It takes one saved valuation (Cognizant, as of September 27, 2026) apart. It is a demo only, not financial advice, and that sentence must stay visible on every view and on the printed report. The model really runs in the browser and must give the saved values to the cent. After changing `data/follow-number.json` run

```
node tools/prerender.js
node tools/test-follow-number.js
```

Every input in the data file has a tag (`filing`, `guidance` or `judgment`) and a source; the test holds the allowed tags, links and words, and refuses any per-share value beyond the saved Low, Base and High. If the environment variable `FOLLOW_NUMBER_PRIVATE` names a file outside this repository with one pattern per line, the test also makes sure that none of them occurs. Views: `#number/` (the breakdown), `#number/part/cash-only` (one part of it), `#number/sources`, `tools`, `inputs`, `model`, `review`, `artifacts` and `report`. Settings follow a `?`, for example `#number/model?s=high&wacc=0.08` (a visitor's what-if; it never changes the saved valuation), `#number/tools?ask=list-11` or `#number/?tour=1` (the one-minute story).

The fourth demo is Strong, but Blocked (addresses start with `#dna/`). Its facts, checks, quotations and stress fields come from [MECH-ENG-DNA](https://github.com/seyeala/MECH-ENG-DNA) at one fixed commit. The page adds up six saved stress results for the load a visitor chooses; it does not run a new analysis. "Teaching demo. Not an approved design." must stay visible, blocked must never look like passed or failed, and there is no way to an approval. To make the data again (Python 3.12 or later, no packages), then the static summary, then check:

```
python3 -I tools/export-strong-blocked.py PATH_TO_MECH-ENG-DNA
node tools/prerender.js
node tools/test-strong-blocked.js
```

**Do not edit `data/strong-blocked.json` or `data/strong-blocked-mesh.bin` by hand.** With the path of the checkout as an argument, the test also compares every quotation with its file. Views: `#dna/` (the 3D part), `#dna/approve/raise-limit`, `#dna/reasons/beam-length-mm`, `#dna/checks/fit`, `#dna/requirements/R05`, `#dna/mesh/h6`, `#dna/history/v0` and `#dna/limits`. Settings follow a `?`, for example `#dna/?load=0,20,0,0,0,0&stress=principal&scale=auto&bend=1`: the load is push or pull, sideways, up or down (N), twist and two bends (N mm). Without `load` the page shows 20 N straight down. `assets/img/strong-blocked-still.webp` is a picture of the worst checked load, taken from the 3D view, for browsers without WebGL 2 or scripts; take it again if the look changes.

To add a demo, copy one `<li>` in `.demo-icons` and one `<section class="demo-panel">` in `ai-demo.html`. Give the panel its own `id` and its own `data-hash` (for example `#second/`): the demo is open while the address starts with it. Put the name of the global that its script defines in `data-app`: if that script does not arrive, the panel shows its saved summary. The script should wait for the `demo-open` event on the panel. The home page banner is in `index.html`; the assistant reads `demos` in `data/site.json`.

### Other content

Biography, research-area text, equipment, service, contact details and the opening are written directly in the HTML pages. The same facts are mirrored in `data/site.json` for the assistant, so change both. Navigation, footer and "Last updated" are in `assets/js/site.js` (`NAV`, `PROFILES`, `LAST_UPDATED`). `sitemap.xml` lists the nine pages; update it if a page is added.

Events calendar and peer-review service are intentionally not shown yet; `join.html` has comments marking where they go.

## Design system

`docs/PAGE_TEMPLATE.md` is the reference: the page skeleton to copy for a new page, and every component (buttons, cards, tags, publication rows, timeline, figures, call-to-action band) with its markup.

- Colours, type scale, spacing and radii are CSS custom properties at the top of `assets/css/site.css`. Light and dark themes are two sets of the same tokens; pages never hard-code colours.
- The header, navigation and footer are injected by `assets/js/site.js`, so a navigation change is made in one place.
- Publications are shown in one format everywhere (authors as published, *Journal*, volume(issue), pages (year), then DOI / PubMed / Code links and topic tags). It comes from `assets/js/publications.js`; do not write publication rows by hand.
- All internal links are relative, so the site also works from a sub-folder or a local server.
- Checked at 320 px, 390 px, 768 px and 1440 px in both themes: no horizontal scrolling, keyboard-reachable navigation, visible focus, AA contrast.

## The assistant (chatbot)

`chatbot.html` and the floating "Ask" button on every page are a chat **front end only**. No AI model and no server are connected. A visitor's question is matched by keyword rules in `assets/js/chat-core.js` to one or more "tools" (search publications, list repositories, lab equipment, people, research overview, contact, news) that read the data files, and the answer is built from those results. It never states anything that is not in `data/`, and it says so when it cannot answer. The conversation stays in the visitor's browser tab.

### Connecting a backend later

The tools are declared in the same shape that language-model APIs use for function calling, so a model can be added without changing the pages:

1. Run a small server you control (for example a serverless function) that holds the model API key, accepts `POST { messages, tools }` and returns either `{ "text": "…" }` or `{ "tool_calls": [ … ] }`.
2. Set `backendUrl` in the configuration at the top of `assets/js/chat-core.js` to that server's address. The browser then sends questions there, runs any tool calls the model asks for against the same data files, and posts the results back.

**Never put an API key in this repository**: everything GitHub Pages serves, including JavaScript and its history, is public. The full protocol, an alternative set-up and the safety notes are in `docs/CHATBOT.md`.
