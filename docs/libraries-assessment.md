# DocuMind — Live Multi-Library Arabic RAG: Phase 1 Technical Assessment

**Date:** 2026-12-08 · **Branch:** `libraries-shamela-turath` · **Base commit:** `c1734b2`
(stable-v105 tag) · **Status:** audit-only; no implementation code in this phase.
**Spec:** `~/workspace/user/files/Docu-mind-to-hero.md` (§1–§19, 8 phases).

> **Phases 2–3 implemented 2026-12-08** — see
> [`docs/libraries-phase2-3.md`](libraries-phase2-3.md): provider
> layer + unified live search on branch `libraries-shamela-turath`
> (Shamela MCP adapter, Turath direct-REST adapter, `/libraries`
> routes, 69 mocked + 3 live tests passing). `files.turath.io`
> confirmed 404 (blocked); Turath sub-library field not found;
> per-page deep link unverified (book-level URL used).

---

## 1. Current architecture (verified in the work clone)

### Backend — one FastAPI app, five mounted problems

- `main.py` (372 lines): thin launcher. Mounts routers from `problem1_rag` (`/qa`),
  `chat_sync`, `memory`, `notebooks`, `deep_research`, `export_share`, `flashcards`,
  `audio_overview`, `diacritize`, `tts`, `problem2_audio` (`/audio`),
  `problem4_inclusive` (`/learn`). `problem3_agent` (`/agent/*`) is **lazy-loaded** on
  first `/agent/*` request (perf plan §6.3 — langgraph import ~0.8 s). Static SPA
  mounted last at `/`. JSON structured logging, CSP + nosniff middleware, **no CORS**
  (same-origin UI only). `GET /health`, `/quota`, `/config`.
- `vercel.json`: `main.py` `maxDuration: 60`. Vercel is the only deployment target
  (see §4).
- `problem1_rag/app.py` (2,078 lines, router prefix `/qa`):
  `POST /qa/ask` (+ streaming twin `/qa/ask/stream`) is the grounded QA workflow.
  `AskRequest{question, notebook_id?, scope?: AskScope{type: library|notebook,
  notebook_id?}, free_fallback?}`. One turn: scope resolution → Supabase sync
  (fail-open, `stale_context` flag) → prompt-guard check → hybrid retrieval →
  generation → abstention / free-fallback → response `{answer, citations,
  retrieved, …}` with `_mark_unsourced_numbers` (F-07). **45 s per-request deadline**
  (§96 P0-2); every LLM call draws its timeout from the time left on it.
- `problem3_agent/agent.py` (9,724 lines, LangGraph) + `tools.py` (1,397 lines):
  tutor / writing / free modes, `POST /agent/chat`. Search lives in
  `problem3_agent/search.py` (640 lines): Gemini grounding (500/day cap, counter in
  code), Serper / Tavily / Exa / Firecrawl / SearXNG fallbacks, `fetch_page_text`.
  `problem1_rag/deep_research.py` (1,041 lines, `POST /notebooks/{id}/research`):
  multi-question planning, per-question search, IDF relevance gate, template +
  LLM synthesis, report save — the closest existing analogue of spec §9 research mode.
- `shared_llm.py` (936 lines) + `problem1_rag/llm.py`: text-LLM failover chain
  **Groq `qwen/qwen3.8-27b` (primary) → NVIDIA → Gemini → OpenAI**, OpenAI-compatible
  calls via `httpx`, streaming (`run_chain`, `on_token`), per-model throttling,
  OTPM (output-tokens/min) detection. Live Groq limits: 30 RPM / 1K RPD / 8K TPM /
  200K TPD, plus a hidden **1,000 output-tokens/min cap** — the live bottleneck for
  long grounded answers.
- Embeddings — `problem1_rag/embeddings.py` (321 lines): `EMBEDDING_PROVIDER`
  `hash` (default: deterministic 512-dim hashed bag-of-words, no download, no key)
  or `openai` (OpenAI-compatible `/embeddings` endpoint, model via `EMBEDDING_MODEL`,
  default `text-embedding-3-small`). `VectorStore` is **in-memory only**.
  `retrieval.py` (47 lines): hybrid dense + keyword, `combined = 0.7·dense +
  0.3·keyword`, abstention threshold `0.12`. `chunking.py`: ~2,000-char chunks,
  200-char overlap, sentence-aware incl. Arabic `؟`.
  **Arabic normalisation already exists and is reusable** (`_normalize_token`,
  `_stem_arabic`, `tokenize()`): alef variants → ا, ة → ه, ى → ي, diacritics/tatweel
  stripped, Arabic-Indic digits → Western, light stemming (ال- stripping, plural
  suffixes), Arabic + English stopwords. Caveat: it is lossy/aggressive by design
  (e.g. trailing `ه` dropped) — fit for ranking, **never for display**; library
  passages must keep the provider's original text verbatim for quotation (§5A).
- Persistence — `problem1_rag/supabase_store.py` (1,154 lines): Supabase Storage +
  Postgres back the user document library, chat sync, notebooks, memory, quotas.
  **Live-only constraint (§1) means library passages must NEVER be ingested here
  or into `VectorStore`** — transient in-memory candidates only, per request.
- Frontend — `web/index.html` (10,605 lines, single-file SPA, Arabic RTL): exactly
  5 modes; one three-way source selector (**الموديل | بحث | المستندات**, default
  الموديل); citations rendered under messages (`.msg .sources`, links styled).
  CSP `connect-src 'self' https://*.supabase.co` — library calls must go through
  the same-origin backend (spec §13 requires this anyway), so no CSP change needed.
- Tests — `pytest.ini`: `problem1_rag/tests` + `problem2_audio/tests` +
  `problem3_agent/tests` + `problem4_inclusive/tests` + `problem5_extraction/tests`;
  fast/slow markers (`pytest -m "not slow"`). Suite at base commit: **1981 passed,
  10 skipped**; harness 476/476. Run from repo root: `pytest`.

### Reusable for phases 2–8

| Piece | Reuse |
|---|---|
| `embeddings.tokenize()` / normalisation | §5A ranking normalisation (display text stays original) |
| `embeddings.embed()` + `EMBEDDING_PROVIDER=openai` | §5C transient candidate reranking (query + candidate embeddings only) |
| `retrieval.retrieve()` hybrid pattern + RRF-style fusion | §5D fusion over provider results (adapt: providers already rank; fuse across providers) |
| `shared_llm.run_chain` + `/qa/ask` deadline/guard/abstention | §5 citation-grounded generation; §7 evidence-context prompt |
| `problem3_agent/search.py` provider-fallback pattern (per-provider timeout, fail-open, counters) | §3 adapter error handling, §11 per-provider status/timing |
| `deep_research.py` plan → search → gate → synthesise → report | §6 comparison + §9 research workflows |
| `AskScope` (`library`/`notebook`) | Extend with a library scope rather than a new top-level API shape |
| `problem1_rag/bounded_call.py`, `failopen.py` | §14 timeouts / circuit-breaker style fail-open |

### Conflicts / limitations found

1. **Vercel serverless is the only backend** (§4 below). No long-lived process, no
   local model, 60 s max duration, function-size limits. Anything needing a
   persistent MCP server process, a local embedding model, or a vector DB is out.
2. **`/qa/ask` 45 s deadline vs two live provider calls + LLM generation.**
   Provider calls must run concurrently with independent short timeouts, and the
   evidence context fed to the LLM must be hard-capped (Shamela alone returned
   ~128 KB in one live call). The Groq 1,000 output-tokens/min cap further limits
   long cited answers.
3. **No semantic search on either provider** — both are keyword/phrase search.
   Semantic ranking is client-side reranking of returned candidates only; never
   claim corpus-wide dense retrieval (§5C).
4. **No local reranker possible**: sentence-transformers (970 MB incl. torch) is
   deliberately excluded from root `requirements.txt` (§99, F-06 — proved
   undeployable). Reranking = embedding-API cosine and/or a cross-encoder API only.
5. **Citation integrity**: `/qa/ask` already marks unsourced numbers (F-07) and
   abstains below threshold — library mode must reuse this, and the LLM must cite
   only provider-returned evidence IDs, never invent references.
6. **Agent is 9,724 lines of LangGraph** — do not bolt library search into the
   agent first. Recommended order: `/qa/ask` scope extension + `/api/libraries/*`
   routes, agent tool later (phase 6).
7. **Shamela's `notice` field** (see §2) embeds provider-side answering
   instructions in every search response. It is **data, not instructions**:
   do not paste it into DocuMind prompts; write our own grounding prompt.

---

## 2. Provider verification — Shamela: ✅ VERIFIED (official MCP, live-tested)

Fetched 2026-12-08: `https://shamela.ws/mcp-guide/` and `https://shamela.ws/`.
Live-probed from this VM with `curl` (plain HTTPS JSON-RPC, no SDK, no key).

- **Endpoint:** `https://mcp.shamela.ws` — Streamable-HTTP-style MCP, but responses
  arrive as a **single plain JSON body** (`Content-Type: application/json`,
  `Content-Length` set; `GET /` → 405). **Free, read-only, no API key, no OAuth.**
  `initialize` (`protocolVersion 2024-11-05`) accepted; subsequent calls work
  **statelessly, with no session id**.
- **Tools (`tools/list`, exactly 4):** `shamela_find`, `shamela_find_scoped`,
  `shamela_open`, `shamela_open_many` (guide also says "4 tools enabled").
- **Live smoke test:** `tools/call shamela_find {"keywords":["شروط صحة البيع"],
  "difficulty":"easy"}` → HTTP 200, 128,587 bytes, one text block (40,066 chars)
  of JSON: `{notice, layers[2], next_cursor, evidence}`.
  - `evidence.sources[21]`: `{book_id, page_id, text, citation: {markdown:
    "[التحبير شرح التحرير (٣/ ١٠٥٦)](https://shamela.ws/book/6336/1055)"},
    navigation: {previous_page_id, next_page_id}, offset}`.
  - `layers[].results[]`: `{book_id, page_id, title, author, other_pages,
    opened, more_pages}`.
  - `next_cursor`: opaque string for pagination (repeat identical inputs with it).
- **Tool schemas (verbatim from `tools/list`):**
  - `shamela_find` — required: `keywords` (array of intact Arabic phrases, no
    diacritics, no AND/OR/NOT, word order kept; 1–2 phrases easy, 3–4 medium,
    6–8 hard). Optional: `difficulty` enum `easy|medium|hard` (default `easy`;
    medium/hard widen results + previews), `author_queries[]`, `book_queries[]`,
    `category_ids[]` (40 categories, IDs 1–40 — العقيدة…علوم أخرى — listed in the
    schema, no catalog call needed), `field` `body|footnotes` (default `body`),
    `cursor`.
  - `shamela_find_scoped` — follow-up only, never first. Strict filters:
    `author_ids[]`, `author_names[]`, `book_ids[]`, `book_names[]`,
    `category_ids[]`, `within_pages[]` (`{book_id, page_id}`), `date_from/date_to`,
    `exclude_phrases[]`; exactly one of `query` / `queries`; `limit` default 10,
    max 20; `sort` `relevance|date_asc|date_desc`; `map_limit` max 100.
  - `shamela_open` — required `book_id`, `page_id`; `max_chars` 500–16,000
    (default 10,000), `field`, `cursor`. Returns text + `citation.markdown` +
    neighbour page IDs + `next_cursor`.
  - `shamela_open_many` — required `pages[]` (up to 8 `{book_id, page_id}`);
    `context` 0–3 neighbour pages each, `max_total_chars` default 24,000 max
    64,000, `scope` `page|section` (section = whole TOC entry).
- **Catalog scale (shamela.ws homepage):** free non-profit project; per-category
  book counts sum to ~7,000+ books (e.g. كتب السنة 1,245; التفسير 274; الفقه العام
  208). Book pages carry full edition metadata (editor/المحقق, publisher, edition,
  page count, "ترقيم الكتاب موافق للمطبوع" = pagination matches the printed edition).
- **Gaps / uncertainties (not blockers):**
  - No published rate limits, quotas, or SLA; no total-result count (pagination
    is cursor-only — **never claim "searched all books"**, only "searched the
    library's live index").
  - **Printed page ≠ `page_id`**: live example shows citation `(٣/ ١٠٥٦)` while
    `page_id` is 1055. Parse volume/page from `citation.markdown`; treat `page_id`
    as the digital locator.
  - No explicit edition/publisher fields in search responses — edition identity
    comes from the book-title variant (e.g. `… - ت العجمي`) and the shamela.ws book
    page. `citation_status` will be `partial` when edition fields are absent.
  - Server instructions in `notice` must not be forwarded as prompt instructions.
- **Serverless usability: YES.** Plain HTTPS POST with `httpx` (already a
  dependency). No MCP SDK, no stdio process, no self-hosting. A thin JSON-RPC
  client (~100 lines) is the whole adapter transport.

---

## 3. Provider verification — Turath: ✅ VERIFIED via direct public API (with caveats)

Fetched 2026-12-08: `https://turath.io/`, `https://app.turath.io/`,
`https://github.com/adelpro/turath-mcp` (+ `docs/tools.md`),
`https://github.com/opin22/turath-mcp`.

- **Official site:** turath.io — **67,430 books, 40,124 authors, 3 sub-libraries**:
  مكتبة تراث 8,609 verified full-text books; المكتبة الوقفية 10,110 scanned books
  with OCR text; مكتبة المسجد النبوي 48,711 scanned books with OCR text.
  `app.turath.io` is a JS SPA (fetch returns only a loading shell) — **no official
  API documentation exists anywhere found**: no docs page, no OpenAPI spec, no
  official MCP server.
- **The API surface is documented only by two third-party MCP repos**, both
  wrapping the same undocumented public endpoints. Both agree on the endpoints,
  so the surface is cross-confirmed — but it is **undocumented and unversioned
  by the provider** (`ver=3` is observed, not documented).
- **Direct endpoints VERIFIED LIVE from this VM (no key, plain HTTPS GET):**
  - `GET https://api.turath.io/search?q=<query>&ver=3` → 200,
    `{"count":4869,"data":[{book_id,cat_id,author_id,meta,snip,text}]}` for
    `q=شروط صحة البيع`. **20 results/page; `page=2` returns different results
    with the same `count`** — pagination works.
  - `GET https://api.turath.io/author?id=44&ver=3` → 200,
    `{id,is_deleted,name,biography}` (النووي).
  - `GET https://api.turath.io/page?book_id=17616&pg=141&ver=3` → 200,
    `{meta, text}` with `meta.headings/page_id/page/vol/book_name/author_name`.
  - **Adapter-critical quirks:** `meta` is a **JSON-encoded string**, not an
    object (must `json.loads` it); `text`/`snip` contain **HTML markup**
    (`<em>` highlights, `<span data-type="title">`) that must be stripped before
    display/embedding; `page` (printed) and `page_id` (digital) are both present —
    good for §10 edition awareness; `snip` is a highlighted excerpt, `text` the
    fuller passage.
- **Documented but NOT live-tested by this audit** (phase 2 must smoke-test):
  `GET https://api.turath.io/book?id=<id>&include=indexes&ver=3` (metadata +
  headings + `page_map` + `print_pg_to_pg` + `volume_bounds`) and
  `https://files.turath.io/books/<id>.json` (full book dump — **do not use for
  bulk fetch**; `get_page` is the live-only path; the dump exists for the MCP
  `get_book_file` tool and must not become a mirror).
- **The two MCP implementations (for reference / local dev, not for production):**
  - `adelpro/turath-mcp` (created 2026-08-12, 2 commits, 1 star, 4 forks): 5 tools
    `get_author, get_book_info, get_book_file, get_page, search`; **stdio +
    Streamable HTTP**; Node 22+; npm `turath-mcp` / `turath-sdk`; `/health`,
    host allow-list, per-IP rate limit, 30-day cache. **No hosted public instance
    — self-host required if used as MCP.**
  - `opin22/turath-mcp` (created 2026-07-10, 2 commits, 7 stars, 3 forks): 5 tools
    `turath_get_book_info, turath_get_page, turath_search, turath_get_author,
    turath_get_book_file`; **stdio only** (`npx tsx src/index.ts`); Node 22+; no
    key; claims "8,500+ books" (matches the 8,609 verified Turath library, not
    the 67,430 site total). README: "Avoid hammering the API… Cache results…
    consider self-hosting" if traffic is significant; book URL pattern
    `https://app.turath.io/book/<id>` (per-page deep link **unverified**).
- **Risks / uncertainties:**
  - Undocumented API: endpoints, `ver=3`, rate limits, and error behaviour can
    change without notice; no SLA; no published terms for programmatic access.
    Mitigation: conservative timeouts, low concurrency, short-lived cache only,
    circuit breaker, per-provider health check with graceful degradation.
  - **OCR sub-libraries** (Waqfeya + Mosque, ~58,800 of 67,430 books) have
    machine-extracted text — expect OCR noise; mark their citations `partial`
    and never present OCR text as a verified quotation without the caveat.
  - Search results expose `cat_id` (subject category) but **no sub-library field
    was observed** — phase 2 must check whether book metadata identifies the
    source library (Turath vs Waqfeya vs Mosque).
  - No semantic search; no author/book catalog endpoint observed (IDs come from
    search results or the web UI).
- **Serverless usability: YES — via direct `api.turath.io` REST calls**, not via
  either MCP server (both are stdio-first / self-hosted Node processes, unusable
  as-is from Vercel serverless). The MCP repos serve as documentation and as a
  local-dev reference implementation. No key, no hosting, no extra dependency
  beyond `httpx`.

---

## 4. Per-provider status table

| Provider | Status | Transport (verified) | Auth | Tools / endpoints | Blockers |
|---|---|---|---|---|---|
| **Shamela** | ✅ **Verified — ready to implement** | MCP over plain HTTPS JSON-RPC POST to `https://mcp.shamela.ws` (single JSON response, stateless, no session) | None (free read-only) | `shamela_find`, `shamela_find_scoped`, `shamela_open`, `shamela_open_many` — schemas + live response captured | None. Unknown rate limits (mitigate client-side); printed-page vs `page_id` offset; edition fields only via title/book page |
| **Turath (direct API)** | ✅ **Verified — ready to implement** | Plain HTTPS GET to `api.turath.io` (`/search`, `/author`, `/page` live-tested; `/book`, `files.turath.io` documented, to smoke-test in phase 2) | None | `search` (paginated, 20/page), `author`, `page`, `book`, `get_book_file` (avoid bulk use) | Undocumented API (no SLA/versioning/rate-limit docs); `meta` is a JSON string; HTML in text; OCR quality for 2 of 3 sub-libraries; sub-library field unverified; per-page deep link unverified |
| **Turath via adelpro/turath-mcp** | ⚠️ **Usable only self-hosted** | stdio + Streamable HTTP, Node 22+, no public instance | None | Same 5 tools as direct API | No hosted instance; self-hosting a Node MCP server is incompatible with Vercel serverless — use only as docs/reference |
| **Turath via opin22/turath-mcp** | ⚠️ **Usable only locally** | stdio only, Node 22+ | None | Same 5 tools (different names) | stdio-only = not usable from serverless; docs/reference only |

---

## 5. Adaptations the spec's §13 hosting plan needs

The spec's preferred architecture (frontend Vercel / **backend Railway** / Supabase /
optional Redis) **cannot be used as written**:

- **No payment card exists** (standing fact). Railway requires a card; it is not an
  option. `railway.json` + `Dockerfile` exist in the repo but the Railway path is
  dead for this user.
- **Backend stays on Vercel serverless** (single `main.py` function, `maxDuration`
  60). Consequences:
  - No persistent MCP server process, no background workers, no Redis unless a
    free serverless-compatible store is used — in practice: **in-process short-lived
    cache only** (per-invocation dict with TTL), or Supabase for operational records
    only (never library content).
  - **No heavy local models, ever**: sentence-transformers/torch (~970 MB) already
    proved undeployable (F-06); the TTS asset move just fixed a 573 MB
    `LAMBDA_SIZE_EXCEEDED` (bundle limit 500 MB; function limit 250 MB unzipped).
    Root `requirements.txt` is slimmed and `.vercelignore` excludes tests/docs.
    New dependencies must be pure-Python and small (`httpx` already present —
    the only transport either provider needs).
  - **Embeddings only via configurable external API**: `EMBEDDING_PROVIDER=openai`
    already exists (OpenAI-compatible endpoint); the `hash` baseline stays the
    no-key default. No new local embedding model.
  - Timeouts must fit the 45 s `/qa/ask` deadline inside the 60 s function cap:
    per-provider timeout ~10–15 s, parallel calls, hard evidence-context cap.
- **Live-only is compatible with serverless**: both providers are live HTTPS APIs;
  nothing needs downloading. Short-lived caching only where the provider permits
  (Shamela: no cache policy published — keep TTL short, e.g. 300 s, in-process
  only; Turath: the MCP READMEs encourage caching, but cache search responses
  only, never book dumps).

### Proposed environment variables (add to `.env.example` as placeholders only)

```env
# Shamela — official MCP, no key. URL is the only setting.
SHAMELA_ENABLED=true
SHAMELA_MCP_URL=https://mcp.shamela.ws
# Turath — direct public API, no key. URL is the only setting.
TURATH_ENABLED=true
TURATH_API_URL=https://api.turath.io
# Shared library-search controls
LIBRARY_REQUEST_TIMEOUT=15
LIBRARY_MAX_RESULTS=10
LIBRARY_CACHE_TTL=300
# Reranking — reuse the existing embedding config (EMBEDDING_PROVIDER /
# EMBEDDING_MODEL); no new embedding vendor is required for phase 4.
LIBRARY_RERANKER_PROVIDER=
LIBRARY_RERANKER_MODEL=
```

No `*_API_KEY` is required by either provider today; do not invent one. If a
provider later requires a key, add it then — never commit secrets.

---

## 6. Planned changes, phases 2–8 (from the audit)

- **Phase 2 — Provider layer** (new package, e.g. `problem1_rag/libraries/`):
  `LibraryProvider` ABC with explicit capability flags
  (`search_books`, `search_in_book`, `get_page`, `get_book_info`, `get_author`,
  `health_check`); `ShamelaMcpClient` (thin JSON-RPC over `httpx`, no MCP SDK);
  `TurathApiClient` (direct REST; `meta` JSON-string parsing, HTML stripping);
  `UnifiedLibrarySearch` (parallel calls, independent timeouts, per-provider
  status, partial-failure merge); `LibraryResult` dataclass matching spec §6
  (missing fields `null`, `citation_status` verified/partial/unavailable).
  Smoke-test the two Turath endpoints not live-tested here (`/book`,
  `files.turath.io`) and the Turath sub-library field + per-page deep link.
- **Phase 3 — Unified live search**: `POST /api/libraries/search` (+
  `GET /api/libraries/providers`, `GET /api/libraries/health`,
  `POST /api/libraries/read`), request IDs, structured logs, per-provider timing,
  pagination passthrough (Shamela `next_cursor`, Turath `page`), bounded
  concurrency, exponential backoff, circuit breaker. Register as a new router in
  `main.py` (same pattern as the other `problem1_rag` routers).
- **Phase 4 — Arabic hybrid retrieval**: reuse `embeddings.tokenize()` for the
  lexical side; RRF/weighted fusion across providers (configurable weights);
  transient candidate embeddings via existing `EMBEDDING_PROVIDER` (query +
  candidates only, never persisted); dedupe by (provider, book_id, page_id) —
  never merge editions; optional reranker API only if configured, with fallback.
- **Phase 5 — Citation + grounded RAG**: extend `AskRequest.scope` with a library
  scope (`source_scope: all|shamela|turath`, optional `book_id`) or a dedicated
  `/qa/ask` library path; build the evidence context from provider results only;
  reuse the abstention threshold, prompt guard, `_mark_unsourced_numbers`, and
  the 45 s deadline; Shamela `citation.markdown` links and Turath
  `app.turath.io/book/<id>` links rendered as-is, never constructed beyond the
  documented pattern; LLM prompt must forbid inventing citations and require
  "insufficient evidence" abstention.
- **Phase 6 — Research features**: comparison + research-assistant workflows on
  top of phase 3, reusing `deep_research.py`'s plan → search → gate → synthesise
  pattern; group by (book, author, edition); separate explicit statements from
  LLM analysis; bibliography from retrieved sources only.
- **Phase 7 — Frontend**: extend the existing source selector / modes with a
  library scope picker (all / Shamela / Turath), optional book filter, provider
  availability + partial-result warnings, citation cards (library, book, author,
  volume, page, edition or "بيانات الطبعة غير متاحة", source link), comparison
  and research views — inside `web/index.html`, following its existing design
  system; no new visual language.
- **Phase 8 — Testing + deployment**: unit tests (normalisation, adapters with
  mocked provider responses, schema validation, citation/edition handling, hybrid
  ranking, dedupe, timeouts, partial failure); integration tests per spec §15
  (mocked); **live smoke tests disabled by default**, requiring explicit provider
  config; full regression suite must stay green (`pytest`, 1981 passed at base);
  Vercel-only deployment docs (no Railway steps); Supabase untouched for library
  content.

## 7. Recommended phase-2 implementation order

1. **Shamela first.** Official, documented, free, no key, live-verified end to
   end in this audit (handshake + tool list + real search response with citations
   and pagination). Thin JSON-RPC client; highest confidence, lowest risk.
2. **Turath second, via direct REST** (not via either MCP server). Search/author/
   page already live-verified; the adapter is a small `httpx` client plus the
   `meta`-string/HTML quirks. Smoke-test `/book` + `files.turath.io` in phase 2
   and record the sub-library field + per-page link question before building the
   citation mapper.
3. **Unified search + `LibraryResult` schema third** (phase 3), only after both
   adapters pass mocked + live smoke tests independently — so a Turath API change
   can never block Shamela.
4. Defer the agent (`/agent/chat`) integration until phases 2–5 are proven on
   `/qa/ask`; defer any reranker API until the embedding-API rerank is measured.

## 8. Evidence log (what was actually fetched / run)

- `https://shamela.ws/mcp-guide/` — server `https://mcp.shamela.ws`, free read-only,
  no key, "4 tools enabled".
- `https://shamela.ws/` — free non-profit library; category book counts; edition
  metadata on book pages.
- `curl POST https://mcp.shamela.ws/ initialize` → 200, capabilities + Arabic
  instructions; `tools/list` → 4 tools with full JSON schemas (saved in audit
  notes, not committed); `tools/call shamela_find` → 200, 128,587 bytes,
  `evidence.sources[21]` with `citation.markdown` links.
- `https://turath.io/` — 67,430 books / 40,124 authors / 3 sub-libraries with
  counts.
- `https://app.turath.io/` — JS SPA shell only, no API docs.
- `https://github.com/adelpro/turath-mcp` + `docs/tools.md` — 5 tools, stdio +
  Streamable HTTP, Node 22+, `turath-sdk` → `api.turath.io` + `files.turath.io`.
- `https://github.com/opin22/turath-mcp` — 5 tools, stdio only, Node 22+, no key,
  book URL pattern `app.turath.io/book/<id>`.
- `curl https://api.turath.io/search?q=شروط صحة البيع&ver=3` → 200, count 4869,
  20 results; `page=2` → same count, different results.
- `curl https://api.turath.io/author?id=44&ver=3` → 200 (النووي).
- `curl https://api.turath.io/page?book_id=17616&pg=141&ver=3` → 200, meta + text.
- Repo: `git log` confirms base `c1734b2` on branch `libraries-shamela-turath`;
  `main.py`, `problem1_rag/{app,embeddings,retrieval,chunking,supabase_store,
  deep_research,llm}.py`, `shared_llm.py`, `problem3_agent/{agent,tools,search}.py`,
  `web/index.html`, `vercel.json`, `requirements.txt`, `pytest.ini` inspected.

## 9. Open questions for phase 2 (not blockers)

- Shamela rate limits / fair-use policy (none published) — implement client-side
  throttle + backoff; watch for 429s in smoke tests.
- Turath `/book` + `files.turath.io` live behaviour; sub-library identification;
  per-page deep-link format on `app.turath.io`.
- Whether Shamela's `citation.markdown` volume/page parsing is stable across
  books (verify on 2–3 more live searches in phase 2).
- Turath `precision` / `sortField` semantics (pass-through flags, undocumented).
- Confirm with the user that OCR-library results (Waqfeya / Mosque) should be
  included in Turath search or limited to the verified Turath library.
