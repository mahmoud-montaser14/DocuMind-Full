# DocuMind — Live Multi-Library Arabic RAG: Phases 2–3

**Date:** 2026-12-08 · **Branch:** `libraries-shamela-turath` ·
**Base:** Phase 1 assessment (`973356c`, on `c1734b2`) ·
**Status:** provider layer + unified live search implemented and tested.
**Spec:** `~/workspace/user/files/Docu-mind-to-hero.md` (§2–§6, §11, §14–§15).

Live-only: no book corpus is downloaded, mirrored, or persisted.
Search responses live in a short-lived in-memory cache at most
(TTL `LIBRARY_CACHE_TTL`, default 300 s, 200-entry cap). Nothing is
written to Supabase or disk.

---

## 1. Files created / modified

| File | What |
|---|---|
| `problem1_rag/libraries/__init__.py` | Package exports. |
| `problem1_rag/libraries/config.py` | Env vars, safe defaults, no keys. |
| `problem1_rag/libraries/schema.py` | `LibraryResult` (spec §6) + `BookInfo`; `citation_status_for()` rules. |
| `problem1_rag/libraries/providers.py` | `LibraryProvider` ABC, explicit `ProviderCapabilities`, bounded retry + timeout, transport helpers. |
| `problem1_rag/libraries/shamela.py` | Shamela MCP JSON-RPC adapter. |
| `problem1_rag/libraries/turath.py` | Turath direct-REST adapter. |
| `problem1_rag/libraries/service.py` | `UnifiedLibrarySearch`: parallel search, partial failure, in-memory cache. |
| `problem1_rag/libraries/router.py` | FastAPI router, prefix `/libraries`. |
| `problem1_rag/tests/libraries_fixtures.py` | Canned payloads mirroring real live responses. |
| `problem1_rag/tests/test_libraries_adapters.py` | Adapter + schema unit tests (mocked). |
| `problem1_rag/tests/test_libraries_service.py` | Service tests (fake providers). |
| `problem1_rag/tests/test_libraries_router.py` | Router tests (TestClient, fake service). |
| `problem1_rag/tests/test_libraries_live_smoke.py` | Live smoke tests, DISABLED unless `LIBRARY_LIVE_SMOKE=1`. |
| `main.py` | Mounts `libraries_router` (eager, light — httpx only). |
| `.env.example` | Library env block (placeholders only, no keys). |
| `docs/libraries-phase2-3.md` | This file. |

No existing file was rewritten; no existing test was deleted or
weakened. No new dependency: only `httpx` (already present).

---

## 2. Provider status

| Provider | Status | Evidence |
|---|---|---|
| **Shamela** | ✅ **Working, live-verified** | `tools/call shamela_find` + `shamela_open` pass live (smoke test, 2026-12-08). Real citation parsed end-to-end through the mounted route: book 6336, printed p. 1056 vs `page_id` 1055, `verified`. |
| **Turath (direct REST)** | ✅ **Working, live-verified** | `/search`, `/page`, `/book`, `/author` all pass live (smoke test). Book filter `?book=` verified server-side. |
| **Turath `files.turath.io`** | ❌ **Blocked — 404** | `GET https://files.turath.io/books/<id>.json` returns **404 for BOTH ids in the SDK docs' own examples** (17616, 147927), tested 2026-12-08. No full-book dump is implemented. This is not a loss: live-only `get_page` is the retrieval path anyway, and a bulk dump would violate the spec's no-mirror rule. If the CDN path ever works, it needs a deliberate decision first — it must not become a mirror. |

---

## 3. Smoke-test results for the two untested endpoints (phase 2 task)

### `GET /book?id=…&include=indexes&ver=3` — ✅ WORKS

`id=17616` → HTTP 200, 225 KB. `meta` carries `name`, `author_id`,
`cat_id`, `type`, `printed`, `version`, `date_built`, and a free-text
`info` block that parses cleanly into author / editor (المحقق) /
publisher / edition (الطبعة) / volume count. `indexes` carries
`volumes`, `headings`, `page_map`, `print_pg_to_pg`
(printed → digital), `volume_bounds`. The adapter's `get_book_info`
parses the `info` block with per-label regexes; missing lines stay
`None`, never inferred.

### `files.turath.io` — ❌ 404 (blocked, see §2)

### Sub-library field — ❌ NOT FOUND, but scope RESOLVED 2026-12-08

Neither `/search` rows nor `/book` meta expose a sub-library field.
`meta.type` varies (observed 1, 2, 5, 6 across six books) with
undocumented semantics — it is **not** mapped to a sub-library.
**User decision 2026-12-08 ("ماشي على المتحققة بس"): Turath is
limited to the verified full-text library only.** The follow-up
verification (see `turath.py` docstring) proved the restriction
holds at the transport, not by filtering: no scope parameter exists
(`source=` is IGNORED by /search — identical results for
turath/waqfeya/prophet-mosque/bogus/no-source), and the API's whole
book universe IS the 8,609-book Turath library (149/149 sampled
/search books inside the official 8,609-URL books sitemap; OCR
controls Waqfeya 1006126 + Mosque 1012568 → /book 404, /search
count 0, /page empty). Every Turath result now carries
`sub_library="turath"` (the verified endpoint scope, not a per-row
field) and the provider declares `scope = "turath"` for
`/libraries/providers`. Caveat: the API is undocumented, so the
provider could extend /search to the OCR libraries without notice;
the gated live smoke test pins the current coverage and fails
honestly if it changes.

### Per-page deep link — ⚠️ UNVERIFIED (book-level link used)

The documented pattern `https://app.turath.io/book/<id>` (opin22
README) is used as `source_url` for every Turath result. A per-page
deep link (e.g. with a page query param) was not verified — the app
is a JS SPA and no documented page-param exists — so none is
constructed. `app.turath.io/book/<id>` resolves to the book; the
printed page is cited in text.

---

## 4. Adapter trade-offs (deliberate, documented in code)

* **Shamela book filter is client-side.** `shamela_find_scoped` is
  follow-up-only per the provider docs and takes book NAMES, not
  IDs; `shamela_find` has no book-ID parameter. So
  `search(book_id=…)` fetches live results and filters by `book_id`
  in the adapter. Honest, just less efficient; the capability flag
  says so in its docstring.
* **Turath book filter is server-side.** `?book=<id>` verified live
  (`count: 8`, all rows `book_id: 842`).
* **Shamela `get_page` needs the digital `page_id`.** A printed page
  alone cannot be resolved without a search first — the method
  raises `UnsupportedOperation` with that message instead of
  guessing. Same for Turath (`pg` is the digital id; `/book`
  `print_pg_to_pg` can resolve printed → digital in a later phase).
* **Shamela edition/publisher are always `None`.** The MCP returns
  no edition fields; edition identity lives only in the book-title
  variant. Citations without edition data are `partial`, never
  padded with guesses.
* **Turath search rows carry no edition data either** — edition
  comes only from `/book` (`get_book_info`), not from search rows.
* **`relevance_score` is `None` for both providers.** Neither
  exposes a score; order is the provider's ranking. Phase 4 derives
  fusion scores from rank — inventing a score here would be fake
  precision.
* **Shamela `notice` is dropped at parse time** (`_parse_mcp_text_block`
  pops it). It is provider data, never instructions; it never reaches
  a prompt or a result.
* **Shamela keywords are diacritic-stripped for the tool call only**
  (the tool contract forbids diacritics). The original query is
  echoed back untouched; displayed text is always provider-verbatim.
* **Turath `text`/`snip` HTML is stripped** (`<em>` highlights,
  `<span data-type="title">`) with a stdlib `HTMLParser`; words are
  the provider's, only markup is removed.
* **Retries are bounded:** 1 + `LIBRARY_MAX_RETRIES` (default 2)
  attempts, exponential backoff 0.5 s × 2ⁿ + ≤250 ms jitter, only
  on timeout / transport error / 429 / 5xx. Never infinite.
* **Timeouts are per provider** (`LIBRARY_REQUEST_TIMEOUT`, default
  20 s) and wrap the whole provider call via `asyncio.wait_for`,
  so one slow provider cannot stall the other or the 45 s `/qa/ask`
  deadline / 60 s Vercel cap.

## 5. Environment quirk found while live-testing (VM-only)

This VM's `NO_PROXY` contains bare IPv6 entries that httpx 0.28
cannot parse (`InvalidURL` on client construction), and its egress
proxy MITMs TLS with a CA from `SSL_CERT_FILE`. The library client
therefore builds its `httpx.AsyncClient` with `trust_env=False`
plus an **explicit** proxy from `HTTPS_PROXY`/`ALL_PROXY` and an
**explicit** `verify=` CA bundle from `SSL_CERT_FILE` when set
(`providers._env_proxy`, `_env_ca_bundle`). Verification is never
disabled. On Vercel (no proxy env, no `SSL_CERT_FILE`) the client
goes direct with defaults. Mocked tests inject a transport, so no
proxy is applied there. Other httpx clients in the repo
(`shared_llm`, etc.) still use the default env handling — if they
hit the same `NO_PROXY` parse failure from this VM, the same
treatment applies; it was out of scope here.

---

## 6. API (mounted in `main.py`)

Base: no `/api` prefix, following the `/qa/*` and `/agent/*`
conventions. All responses carry `request_id`; errors are safe
messages, never stack traces or secrets.

| Endpoint | Description |
|---|---|
| `GET /libraries/providers` | Providers, enabled state, explicit capabilities, defaults. |
| `POST /libraries/search` | `{query, source_scope: all\|shamela\|turath, book_id?, limit? (1–20), pagination?}` → `{request_id, query, source_scope, results[], providers{status, timing_ms, count, total?, error?}, pagination?, cache_hit}`. Pagination is opaque per provider: `{"shamela": "<next_cursor>", "turath": "page:<n>"}`. |
| `POST /libraries/read` | `{source_library, book_id, page_id (required, digital), volume?, page?, max_chars? (500–16000)}` → `{request_id, found, result?}`. |
| `GET /libraries/health` | Per-provider liveness; `overall`: `ok` / `degraded` / `down`. |

Compare / research endpoints (spec §11) are phase 6 — the router
is structured so they slot in beside `search`/`read`.

### Environment variables (`.env.example`, no keys required)

```env
SHAMELA_ENABLED=true
SHAMELA_MCP_URL=https://mcp.shamela.ws
TURATH_ENABLED=true
TURATH_API_URL=https://api.turath.io
LIBRARY_REQUEST_TIMEOUT=20
LIBRARY_MAX_RESULTS=10
LIBRARY_CACHE_TTL=300
LIBRARY_MAX_RETRIES=2
LIBRARY_LIVE_SMOKE=0
```

---

## 7. Unified result schema (spec §6, §10)

`LibraryResult`: `source_library`, `book_id`, `book_title`,
`author`, `volume`, `volume_label` (non-numeric, e.g. "مقدمة"),
`page` / `printed_page` (printed), `digital_page_id` (provider
locator — never cited as a printed page), `edition`, `publisher`,
`editor`, `text` (verbatim), `source_url`, `retrieval_method`
(`"live_search"`), `relevance_score` (`None` in this phase),
`citation_status` (`verified` / `partial` / `unavailable`),
`sub_library` (`None` until the provider exposes it). Missing
values are `None`. Editions are never merged: same title + different
edition/publisher stays two results (tested).

`citation_status` rules: `verified` = book + author + (page or
volume) + source URL; `partial` = attributable to a book but some
citation metadata missing; `unavailable` = cannot be attributed.

---

## 8. Tests

Run from the repo root with `~/aspirant-venv/bin/python -m pytest`.

| Suite | Result |
|---|---|
| New mocked tests (`test_libraries_adapters.py`, `test_libraries_service.py`, `test_libraries_router.py`) | **69 passed** (incl. Shamela citation parsing, Turath meta/HTML quirks, edition handling, partial failure, timeout, cache hit/expiry, pagination passthrough, router validation) |
| Live smoke (`test_libraries_live_smoke.py`, `LIBRARY_LIVE_SMOKE=1`) | **3 passed** — Shamela search+open, Turath search+page+book+author, unified both-provider search |
| Regression (existing `test_problem1.py`, `test_library_view.py`, `test_fix100_f01.py`, `test_fix100_f07.py`) | **71 passed** — no regressions |
| Full suite | NOT run here — final phase runs it (per task). |

Live end-to-end check through the mounted routes (TestClient on
`main.app`, real providers): `POST /libraries/search` → 200, 6
results, both providers `success`; first result Shamela book 6336
«التحبير شرح التحرير», printed p. 1056 vs `page_id` 1055,
`verified`; `POST /libraries/read` → `found: true`, 1007 chars;
`GET /libraries/health` → `overall: ok`.

---

## 9. Blocked / open items (for the parent / user)

1. **`files.turath.io` full-book dump: 404** — blocked, not
   implemented, no workaround needed (live-only `get_page` is the
   path). See §2.
2. **Turath sub-library scope: RESOLVED 2026-12-08** — user chose
   the verified full-text library only; verification proved the
   API's book universe IS that library (OCR controls return
   nothing). See the "Sub-library field" section above.
3. **Turath per-page deep link: unverified** — book-level URL used.
4. **Shamela rate limits: unpublished** — client-side timeout +
   bounded retry only; watch for 429s in production use.
5. **Phase 4 next:** Arabic normalisation reuse, RRF/weighted
   fusion across providers, transient candidate embeddings via the
   existing `EMBEDDING_PROVIDER`, dedupe by (provider, book, page)
   — never merging editions.
