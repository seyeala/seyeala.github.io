# Site assistant (chatbot front end)

The site has a chat assistant on `chatbot.html` and as a floating launcher on every other page. It is a **front end only**: no AI model and no server are connected. Every answer is looked up in the site's own data files by code that runs in the visitor's browser.

## Files

| File | Purpose |
|---|---|
| `chatbot.html` | Full "Ask about my research" page. |
| `assets/js/chat-core.js` | Configuration, tool registry, intent router, answer formatters, Deep Chat set-up, optional backend loop. Exposes `window.SiteChat`. |
| `assets/js/chat-widget.js` | Floating launcher. `assets/js/site.js` appends it on every page without `<body data-no-chat>`. It loads `chat.css` with the page; `chat-core.js`, the Deep Chat bundle and the three data files are fetched only when the launcher is first opened. |
| `assets/css/pages/chat.css` | Styles for the page and the launcher (tokens from `site.css`). |
| `assets/vendor/deep-chat/` | The open-source [Deep Chat](https://deepchat.dev) web component (MIT), vendored so the site has no third-party runtime dependency. `VERSION` records the exact version and how to update it. |
| `data/publications.json`, `data/repos.json`, `data/projects.json`, `data/site.json` | The only source of facts. Edit these to change what the assistant says. |

## How an answer is produced (no backend)

1. Deep Chat calls the `connect.handler` function set in `SiteChat.mount()` with the visitor's message.
2. `route()` normalises the text, repairs obvious typos against words that occur in the data, and matches keywords / regular expressions to decide which tools to call. No model is involved.
3. Each tool's `run()` returns plain JSON from the data files.
4. A formatter turns that JSON into HTML (escaped; links limited to `http(s)`, `mailto`, `tel` and site-relative URLs) and adds a collapsible "tool used" chip.
5. If nothing matches, the assistant says it is a preview that can only look things up on this site, suggests example questions and gives the contact email. It never produces text that is not in the data files.

The conversation is stored in `sessionStorage` under `site-chat-history-v1`, so the launcher and the full page show the same conversation within one browser tab. Nothing is sent anywhere.

## Tools

Tools are declared in one registry (`TOOLS` in `chat-core.js`), each with `name`, `description`, JSON-schema `parameters` and `run(args, data)`.

| Tool | Parameters | Returns |
|---|---|---|
| `search_publications` | `query`, `topic`, `type` (`journal`, `conference`, `preprint`, `thesis`, `book-chapter`), `year`, `yearFrom`, `yearTo`, `featured`, `sort` (`newest`, `oldest`), `limit` (max 25) | ranked publications, totals by type, and whether the Publications page can show the same set (`pageLinkFiltered`, `pageQuery`) |
| `list_repositories` | `query`, `category`, `featured`, `limit` | repositories from `repos.json`, with their featured project from `projects.json` (entries with `quality: "stub"` are hidden, as on the Software page) |
| `lab_equipment` | `query` | every equipment group or item matching any word of the query; the full list (flagged `fallback`) when nothing matches |
| `people` | `query`, `status` (`pi`, `current`, `alumni`), `contact` | PI and team members; with `contact` the answer says which contact details the site does not list |
| `research_overview` | `area`, `section` (`overview`, `funding`, `resources`) | areas with publication counts, interests, funding, resources |
| `contact_and_opportunities` | none | email, phone, openings, profile links |
| `news` | `limit` | news items, newest first |
| `demos` | none | interactive pages listed under `demos` in `site.json` (the demos on the AI Demo page) |

`SiteChat.getToolDefinitions()` returns them in the function-calling shape used by LLM APIs:

```json
{ "type": "function", "function": { "name": "news", "description": "…", "parameters": { "type": "object", "properties": { "limit": { "type": "integer" } } } } }
```

Questions sent through `controller.ask()` or the suggestion chips while an answer is pending are queued (Deep Chat itself would drop them). If the Deep Chat bundle fails to load or does not define the element within `vendorTimeoutMs` (8 s), the "chat could not be loaded" fallback with plain links is shown.

`SiteChat.runTool(name, args)` validates the arguments against the schema (unknown keys and wrong types are dropped) and resolves to `{ name, args, result }`.

### What the local router understands, and its limits

- **Several intents in one question** ("papers and code on machine learning", "his email and papers on stents"): every recognised intent gets its own tool call, and the trigger words of all of them are removed from every search query.
- **Publication type**: conference papers / proceedings / meeting abstracts, thesis / dissertation, book chapter, journal articles, preprints.
- **Years**: a single year, `before` / `until` / `after` / `since` a year, and `between A and B` / `from A to B`.
- **Counts and order**: "top 10 papers", "show 20 publications" (at most 25), "oldest" / "earliest" / "first".
- **Links to the Publications page** carry `topic`, `type`, `year`, `from`, `to` and `q`. A `q` is only added when the page (which matches words as substrings of title, authors, venue and topics) would show exactly the set the assistant found; otherwise the link is the plain "Browse the Publications page".
- **Site-wide search** (no intent recognised) only reports an item when every word matches a title, name, topic, author or venue. A word that occurs only in an abstract or a description is not a hit, so private or out-of-scope questions get the honest "I can't answer that".
- **Not supported**: citation counts, h-index and impact factors (the assistant says so and points to Google Scholar); questions that need reasoning over several records ("which paper has the most co-authors"); anything not in the data files. It is keyword matching, not language understanding, so unusual phrasings can still be misread.

To add a tool: add an entry to `TOOLS`, add a formatter with the same name to `FORMATTERS`, and add its trigger words to `route()`. The tool panel on `chatbot.html` is rendered from the registry.

## Configuration

Define `window.SITE_CHAT_CONFIG` before `chat-core.js` loads to override defaults (the defaults are at the top of `chat-core.js`):

```html
<script>window.SITE_CHAT_CONFIG = { backendUrl: null, maxResults: 5 };</script>
```

Because the launcher loads `chat-core.js` on its own, a site-wide override belongs in a script that every page loads; the simplest place is the default object at the top of `chat-core.js` itself.

## Connecting a backend later

**Never put an API key in this repository or in any file the site serves.** Everything on GitHub Pages is public, including JavaScript and its history. The key must live on a server you control (for example a small serverless function); the browser talks to that server, and the server talks to the model provider. The server should also restrict the allowed origin to `https://seyeala.github.io`, limit request rate and message length, and keep the system prompt on the server.

There are two ways to connect.

### Option A: tool calls run in the browser (already implemented)

Set `backendUrl` and nothing else:

```js
window.SITE_CHAT_CONFIG = { backendUrl: 'https://your-endpoint.example/chat' };
```

`chat-core.js` then sends each question to that URL instead of using the local router.

Request (`POST`, `Content-Type: application/json`):

```json
{
  "messages": [
    { "role": "user", "content": "Any papers on nitinol?" }
  ],
  "tools": [ { "type": "function", "function": { "name": "search_publications", "description": "…", "parameters": { } } } ]
}
```

`messages` holds the conversation so far as plain text (`user` / `assistant`; entries with no text, such as stored tool chips, are left out), and `tools` is `SiteChat.getToolDefinitions()`. The server forwards both to the model.

Response, one of:

```json
{ "text": "Final answer as plain text or Markdown." }
```

```json
{ "tool_calls": [ { "id": "call_1", "name": "search_publications", "arguments": { "query": "nitinol" } } ] }
```

When the response contains `tool_calls`, the browser runs each one with `SiteChat.runTool`, appends

```json
{ "role": "assistant", "content": "", "tool_calls": [ … ] }
{ "role": "tool", "tool_call_id": "call_1", "name": "search_publications", "content": "{…result JSON…}" }
```

to `messages`, and posts again. This repeats until the server returns `text` or `maxToolRounds` (default 4) is reached. The model's text is shown through Deep Chat's Markdown renderer with HTML escaped, never as raw HTML, and the tool chips are shown beneath it. Because the tools run on the same data files, the model can only cite what the site contains; instruct it on the server to answer only from tool results.

Other settings: `backendHeaders` (extra headers, not secrets) and `backendCredentials` (`fetch` credentials mode, default `omit`).

### Option B: Deep Chat's own `connect` (server does everything)

If the server runs the tools itself, replace the `chat.connect = { handler: … }` assignment in `SiteChat.mount()` with Deep Chat's URL connection:

```js
chat.connect = { url: 'https://your-endpoint.example/chat', method: 'POST', headers: { 'Content-Type': 'application/json' } };
chat.requestBodyLimits = { maxMessages: -1 };   // send the whole conversation, not only the last message
```

Deep Chat then posts `{ "messages": [ { "role": "user", "text": "…" }, { "role": "ai", "text": "…" } ] }` and expects `{ "text": "…" }` (or `{ "error": "…" }`). For streamed answers add `stream: true` to `connect` and reply with server-sent events whose data is `{ "text": "…" }`. `chat.requestInterceptor` / `chat.responseInterceptor` can reshape either side if the server uses a different format. Do not return `html` from a model: only the local formatters produce HTML.

## Safety notes

- Visitor text is shown by Deep Chat with HTML escaped. Markdown links with a scheme outside the allow-list (for example `javascript:`) have their `href` removed by `scrubLinks()`.
- All data values are escaped before they are placed in an answer.
- The launcher sets `inert` on the page behind the full-screen sheet on phones, closes on Escape and returns focus to its button.

## Testing

Serve the repository root (`python3 -m http.server`) and open `chatbot.html`. Useful checks: each example chip, a misspelt query ("phononc cristals"), an unrelated question, and `<img src=x onerror=alert(1)>`, which must appear as text. In the console, `SiteChat.answer('latest news').then(console.log)` shows the routed tool calls and the HTML.
