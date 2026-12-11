# DocuMind — Live Multi-Library Arabic RAG: Final Report (Phase 8)

Branch: `libraries-shamela-turath` · Base: `c1734b2` (live production commit, `?v=105`)
· Phase 8 date: 2026-12-08 · Status: **branch complete, preview-verified, NOT merged to main**

This is the Phase 8 final report for the Live Multi-Library Arabic RAG
integration (spec: `workspace/user/files/Docu-mind-to-hero.md`, 19 sections,
8 phases). It covers the repository audit findings, what was built, provider
integration status per library, features completed / partial / blocked, tests
executed with actual results, environment variables, deployment steps
(Vercel serverless only), remaining risks and limitations, and open questions.
Per spec §17 the documentation deliverables are: architecture overview,
provider integration details, provider capability matrix, environment
variables, local development setup, Vercel deployment, Supabase
configuration, API endpoint documentation, example Arabic queries, citation
format, provider limitations and rate limits, testing instructions, and a
troubleshooting guide. Railway deployment (§13/§17 of the spec) is explicitly
**not** documented as a path: the project has no payment card, Railway
requires one, and the existing DocuMind backend already runs as a Vercel
serverless function — so this branch deploys exactly the way production
already does, on Vercel only.

---

## 1. Repository audit findings (Phase 1)

The Phase 1 audit (`docs/libraries-assessment.md`, 418 lines) inspected the
work clone before any code was written and found:

- **Backend is one FastAPI app with five mounted problems** (`main.py` mounts
  `problem1_rag` … `problem5_extraction`); the libraries feature therefore
  lives as a new sub-package under `problem1_rag/libraries/` mounted on the
  same app — no new service, no duplicate API.
- **Arabic normalisation already existed and was reusable**
  (`_normalize_token`, `_stem_arabic`, `tokenize()` in
  `problem1_rag/embeddings.py`): alef variants → ا, ة → ه, ى → ي,
  diacritics/tatweel stripped. Phase 4 reused it for ranking normalisation;
  display text always stays in the original form.
- **A grounded-answer pattern already existed** (deep-research gate,
  `F-01` grounded RAG with citations, the `verify-drop` rule): libraries
  answers follow the same rule — no citation, no claim; a provider that
  returns nothing produces an honest no-results admission, never an invented
  answer.
- **A provider-failover pattern already existed** (Groq → NVIDIA → Gemini →
  OpenAI text chain; search chain Gemini grounding + Serper/Tavily/Exa/
  Firecrawl): the libraries layer mirrors it with per-provider status,
  timeouts, retries and partial-failure handling instead of inventing a new
  one.
- **Preservation requirements honoured throughout**: no change to the
  submitted Aspirant repo, no change to production until proven, live-only
  retrieval (no download / scrape / mirror / permanent index of either
  library), no secrets committed, no live SQL, no deletion of real data.
  All work happened on branch `libraries-shamela-turath` only; the main
  working tree and the main mirror were never touched.

---

## 2. Files created (branch vs `c1734b2`)

| File | Purpose |
|---|---|
| `problem1_rag/libraries/__init__.py` | Package exports |
| `problem1_rag/libraries/config.py` | Env-driven config (all `LIBRARY_*` / `SHAMELA_*` / `TURATH_*` vars, defaults) |
| `problem1_rag/libraries/schema.py` | Shared result schema: passage, citation, provider report |
| `problem1_rag/libraries/normalize.py` | Arabic normalisation for retrieval (reuses `embeddings.tokenize` rules) |
| `problem1_rag/libraries/shamela.py` | Shamela MCP adapter (`shamela_find` + `shamela_open`, citation parsing) |
| `problem1_rag/libraries/turath.py` | Turath direct-REST adapter (`/search`, `/page`, `/book`, `/author`) |
| `problem1_rag/libraries/providers.py` | Provider registry, per-provider timeout / retry / timing / status |
| `problem1_rag/libraries/service.py` | Unified live search: parallel fan-out, cache (in-memory, TTL), partial failure |
| `problem1_rag/libraries/ranking.py` | Arabic hybrid ranking: lexical (IDF-weighted token overlap) + semantic (embeddings), weighted or RRF |
| `problem1_rag/libraries/rag.py` | Citation-grounded RAG on `/qa/ask` (evidence cap, grounding gate, no-citation-no-claim) |
| `problem1_rag/libraries/citations.py` | Citation rendering + `citation_status` (`verified` / `partial` / `unavailable`), edition awareness |
| `problem1_rag/libraries/router.py` | FastAPI routes: `GET /libraries/providers`, `POST /libraries/search`, `POST /libraries/read`, `GET /libraries/health`, `POST /libraries/compare`, `POST /libraries/research` |
| `problem1_rag/libraries/research.py` | Research assistant: topic expansion (LLM, token-overlap gate), multi-search, synthesis, bibliography, coverage note |
| `problem1_rag/tests/libraries_fixtures.py` | Shared mocked fixtures for all libraries tests |
| `problem1_rag/tests/test_libraries_*.py` (12 files) | 165 collected (160 test functions + parametrization; adapters 34, service 20, ranking 16, normalize 14, citations 12, rag 12, research 12, compare 11, router 10, phase6-router 8, qa_scope 8, live-smoke 3) |
| `test-libraries-ui.js` | Branch-local jsdom UI harness, 41 checks |
| `docs/libraries-assessment.md` | Phase 1 audit |
| `docs/libraries-phase2-3.md` | Phases 2–3: provider layer + unified live search |
| `docs/libraries-phase4-5.md` | Phases 4–5: hybrid retrieval + citation-grounded RAG |
| `docs/libraries-phase6.md` | Phase 6: cross-book comparison + research assistant |
| `docs/libraries-phase7.md` | Phase 7: frontend |
| `docs/libraries-final-report.md` | This file (Phase 8) |

## 3. Files modified (branch vs `c1734b2`)

| File | Change |
|---|---|
| `main.py` | Mounts the libraries router (`+2` lines) |
| `problem1_rag/app.py` | `/qa/ask` gains the libraries scope: when Libraries is on, the answer is grounded in live library passages instead of the normal mode routing |
| `problem1_rag/notebooks.py` | Small compatibility touch for the libraries scope (6 lines) |
| `web/index.html` | Libraries toggle pill (`#pill-libraries`), libraries bar (scope selector: all / Shamela / Turath), provider indicators, citation / compare / research rendering, honest partial-failure and error states |
| `problem2_audio/tests/test_problem2.py` | Phase 8 test-isolation fix only (no product code): `_clean_voices` now wipes both voiceprint stores (repo-local + `/tmp/documind-voiceprints`), and the two tests asserting exact `SPEAKER_xx` labels (diarization, separated-overlap) now use it — see §8 Run 2 |
| `.env.example` | Documents the new `SHAMELA_*` / `TURATH_*` / `LIBRARY_*` variables — placeholders and names only, no values, no secrets |

Total diff vs `c1734b2`: **39 files, +10,397 / −20** (including this report
and the Phase 8 test-isolation fix below).

---

## 4. Architecture implemented

```
User (web/index.html — Libraries pill + scope bar)
  │  POST /qa/ask  (libraries scope) · POST /libraries/search|compare|research
  │  GET  /libraries/providers|health · POST /libraries/read
  ▼
FastAPI app (main.py) ── libraries router (problem1_rag/libraries/router.py)
  │
  ├─ service.py — unified live search
  │    ├─ parallel fan-out to both providers, per-provider timeout/retry,
  │    │  timing + status in every response, partial failure is a warning
  │    │  (never a fake success), short-lived in-memory cache only (TTL)
  │    └─ providers.py — registry + transport (httpx)
  │         ├─ shamela.py — Shamela MCP (https://mcp.shamela.ws)
  │         └─ turath.py  — Turath direct REST (https://api.turath.io)
  │
  ├─ ranking.py — Arabic hybrid retrieval
  │    ├─ normalize.py (alef/hamza/diacritic/digit rules, stemmed tokens)
  │    ├─ lexical: IDF-weighted token overlap
  │    ├─ semantic: existing embeddings (tokenize/embed), cache bypassed
  │    │  on purpose for fresh passages
  │    └─ weighted (default 0.5/0.5, configurable) or RRF (k=60)
  │
  ├─ rag.py + citations.py — citation-grounded RAG
  │    ├─ evidence cap (default 5 passages / 12,000 chars)
  │    ├─ grounding gate: no citation → no claim; no results → honest
  │    │  admission, never an invented answer
  │    └─ citation format «book — author, part, page, edition, source URL»,
  │       only verified fields shown; missing edition → «بيانات الطبعة غير
  │       متاحة»; missing page/URL omitted, never inferred or constructed;
  │       every citation carries citation_status (verified/partial/unavailable)
  │
  ├─ research.py — research assistant (topic expansion with a token-overlap
  │  gate so expansion cannot drift off-topic, multi-search, synthesis,
  │  bibliography, coverage note)
  │
  └─ config.py — every behaviour is env-driven; both providers are keyless
       by default; no Supabase persistence of passages (live-only rule)
```

Hard constraints honoured (spec §2, §14): **live retrieval only** — no
download, scrape, mirror, or permanent index of either library; no book
corpus bulk-imported; passages live only in a short-lived in-memory cache
(default TTL 300 s); citations preserve source identity and edition
differences; citation metadata is never fabricated; all provider requests
originate from the backend, never from the browser; no stack traces or
secrets reach the frontend; provider failure degrades honestly.

---

## 5. Provider integration status

| Provider | Status | Evidence |
|---|---|---|
| **Shamela (Al-Maktaba Al-Shamela)** | ✅ **Working, live-verified** | MCP `tools/call shamela_find` + `shamela_open` pass live (smoke test, 2026-12-08). Real citation parsed end-to-end through the mounted route: book 6336, printed p. 1056 vs `page_id` 1055, `verified`. |
| **Turath (direct REST, `api.turath.io`)** | ✅ **Working, live-verified** | `/search`, `/page`, `/book`, `/author` all pass live (smoke test, 2026-12-08). Book filter `?book=` verified server-side. |
| **Turath `files.turath.io`** | ❌ **Blocked — 404** | `GET https://files.turath.io/books/<id>.json` returns **404 for BOTH ids in the SDK docs' own examples** (17616, 147927), tested 2026-12-08. No full-book dump is implemented. This is not a loss: live-only `get_page` is the retrieval path anyway, and a bulk dump would violate the spec's no-mirror rule. If the CDN path ever works, it needs a deliberate decision first — it must not become a mirror. |

### Provider capability matrix

| Capability | Shamela | Turath (REST) | Turath files CDN |
|---|---|---|---|
| Live search | ✅ MCP `shamela_find` | ✅ `/search` | — |
| Read a page / passage | ✅ MCP `shamela_open` | ✅ `/page` | — |
| Book metadata | ✅ via search/open | ✅ `/book` | — |
| Author metadata | — | ✅ `/author` | — |
| Server-side book filter | — | ✅ `?book=<id>` | — |
| Full-book dump | — | — | ❌ 404 (blocked) |
| Per-page deep link | unverified (book-level URL used) | unverified (book-level URL used) | — |
| API key required | No (keyless) | No (keyless) | — |
| Sub-library scoping | n/a | Verified full-text library only (`scope="turath"`, 8,609 books); OCR sub-libraries unreachable via the API (404 / count 0) — see §12 | — |

---

## 6. Features: completed / partially completed / blocked

### Completed

- Live search across both libraries or either one independently
  (`source_scope: all | shamela | turath`), parallel fan-out, per-provider
  status + timing + counts in every response, request IDs, pagination
  passthrough (opaque per provider: Shamela cursor, Turath `page:<n>`).
- Shared result schema + source attribution; edition awareness preserved
  (edition differences are never collapsed; missing edition is labelled,
  not guessed).
- Arabic hybrid retrieval: normalisation, IDF-weighted lexical overlap,
  embedding-based semantic ranking, weighted or RRF, configurable weights.
- Citation-grounded RAG on `/qa/ask` (libraries scope): evidence-capped,
  grounding-gated, honest no-results admission.
- Cross-book comparison (`POST /libraries/compare`): separately attributed
  evidence per book, LLM comparison over that evidence only.
- Research assistant (`POST /libraries/research`): topic expansion with a
  token-overlap gate, bounded multi-search, synthesis, bibliography,
  coverage note, hard caps (10 searches / 50 candidates / 4000 tokens).
- Frontend: Libraries pill + scope bar, provider indicators (live status,
  honest error on check failure, never fake dots), citation / compare /
  research rendering, partial-failure warnings naming the unavailable
  library, empty and error states, no fake URLs anywhere (every link is a
  returned source URL). The three-way source selector still works with
  Libraries off; normal send with Libraries off still goes to
  `/agent/chat`.
- Reliability: per-provider timeouts, bounded retries (default 2, never
  indefinite), short-lived cache, input validation, safe error messages,
  structured logs without secrets.

### Partially completed

- **Embedding-based reranking**: the semantic leg of hybrid ranking works
  with the existing embeddings; the *optional reranker hook*
  (`LIBRARY_RERANKER_PROVIDER` / `LIBRARY_RERANKER_MODEL`) is a hook only —
  no vendor is implemented in this branch. Ranking weights are
  **uncalibrated** (defaults 0.5/0.5 are a starting point, not a measured
  optimum).
- **`/libraries/read`**: the endpoint exists and is tested, but no UI calls
  it — citations link out to the provider instead. A "read full passage"
  action on a citation card is a follow-up.
- **`/libraries/search` raw-results view**: the endpoint exists; the UI
  only exposes the grounded question / compare / research flows. A bare
  passage browser (no LLM answer) was not built.
- **Streaming for libraries turns**: `/qa/ask` libraries answers ride in
  the `done` payload only (no token-by-token streaming), like the existing
  file+question fallback path. No streaming regression — but also no
  token-by-token display. A streaming libraries turn is a follow-up.
- **Inline `[L<n>]` markers** render as plain text (same as the existing
  `[doc#…]` markers); they are not clickable to scroll to the citation
  card. The structured list below the answer maps each ID to its card.

### Blocked (by provider, not by code)

- **Turath `files.turath.io` full-book dump**: 404 for both example IDs —
  blocked, documented above, and not needed (live-only rule).
- **Turath per-page deep link**: unverified; book-level URL is used for
  every Turath citation. The UI renders exactly the URL the server returns,
  so a future per-page link needs no UI change.
- **Shamela rate limits**: no published limit was found; no throttling
  beyond the request timeout / retry budget is implemented. If Shamela
  starts rate-limiting, the provider status will surface it honestly and
  the retry budget keeps it bounded.

### Acceptance criteria (§18) — self-check

| Criterion | State |
|---|---|
| Existing DocuMind functionality still works | ✅ Full suite + shared UI harness (see §8); branch introduces zero regressions vs its base |
| Both adapters implemented against verified interfaces, or unavailable provider documented as blocked | ✅ Shamela + Turath REST verified live; `files.turath.io` documented blocked |
| Search targets both libraries or either one independently | ✅ `source_scope` |
| Results normalized into a shared schema | ✅ `schema.py` |
| Arabic keyword retrieval works | ✅ lexical leg, tested |
| Arabic embedding-based reranking works when configured | ⚠️ Partial — semantic leg works; external reranker hook only, no vendor |
| No permanent full-library vector index | ✅ live-only, in-memory cache only |
| No book corpus downloaded or bulk-imported | ✅ |
| Citations preserve source identity | ✅ |
| Citation metadata never fabricated | ✅ (missing fields labelled/omitted, never inferred) |
| Edition differences preserved | ✅ |
| Cross-book comparison uses separately attributed evidence | ✅ |
| Research mode provides traceable sources | ✅ bibliography + coverage note |
| Partial provider failure handled gracefully | ✅ warning names the unavailable library |
| Frontend controls functional | ✅ 41/41 branch harness |
| Backend secrets not exposed | ✅ secret scan clean (see §8) |
| Automated tests pass | ✅ see §8 (full suite numbers below) |
| Deployment instructions complete | ✅ §10 below (Vercel only) |

---

## 7. API endpoint documentation

Base: the same FastAPI app as the rest of DocuMind (mounted in `main.py`).
All responses include `request_id` and per-provider `status` / `timing_ms` /
`count`. Errors are safe messages only — no stack traces, no secrets.

| Method & path | Purpose | Request (key fields) | Response (key fields) |
|---|---|---|---|
| `GET /libraries/providers` | Provider list + capabilities | — | providers with enabled flag + capabilities |
| `GET /libraries/health` | Per-provider liveness | — | `{ok, providers: {shamela: {ok, latency_ms?, error?}, turath: {...}}}` |
| `POST /libraries/search` | Unified live search | `{query, source_scope: all\|shamela\|turath, book_id?, limit? (1–20), pagination?}` | `{request_id, query, source_scope, results[], providers{status, timing_ms, count, total?, error?}, pagination?, cache_hit}` |
| `POST /libraries/read` | Read one retrieved page/passage | `{provider, book_id, page_id}` | passage + citation |
| `POST /libraries/compare` | Cross-book comparison | `{query, books: [{provider, book_id}…], max_evidence?}` | per-book evidence + comparison + citations |
| `POST /libraries/research` | Research assistant | `{topic, max_searches? (≤10), max_candidates? (≤50), max_tokens? (≤4000)}` | synthesis, themes, bibliography, coverage note |
| `POST /qa/ask` (libraries scope) | Grounded Q&A over the libraries | existing `/qa/ask` body + libraries scope | grounded answer with `[L<n>]` markers + structured citation cards |

Pagination is opaque per provider: `{"shamela": "<next_cursor>", "turath": "page:<n>"}`.

### Example Arabic queries

- «ما حكم صلاة الجماعة عند المالكية؟» — grounded answer with citations
  from both libraries (scope `all`).
- «قارن بين رأي ابن تيمية والغزالي في مسألة القياس» — compare flow, one
  evidence set per book.
- «ابحث في موضوع الإجماع عند الأصوليين» — research flow: themes +
  bibliography + coverage note.
- Scope narrowing: the same question with scope `shamela` or `turath`
  searches only that library; `book_id` restricts Turath server-side.

### Citation format

«اسم الكتاب — المؤلف، الجزء، الصفحة، الطبعة، رابط المصدر» — only verified
fields are displayed. Missing edition renders «بيانات الطبعة غير متاحة»;
a missing page is omitted, never inferred from the text; a missing URL is
omitted, never constructed. Every citation carries its `citation_status`
(`verified` / `partial` / `unavailable`) so the client can visibly
distinguish complete from incomplete citations.

---

## 8. Tests executed (actual results, Phase 8)

### Full Python suite (branch clone)

Command (from the clone root):
`HF_HUB_OFFLINE=1 ~/aspirant-venv/bin/python -m pytest problem1_rag/tests problem2_audio/tests problem3_agent/tests problem4_inclusive/tests problem5_extraction/tests -q`

Base at `c1734b2`: **1981 passed / 10 skipped / 0 failed**.

- **Run 1 (2026-12-08 ~05:21–05:56, killed by a runtime restart at ~28 min,
  no result recorded; re-run below):** n/a — the run was killed before
  finishing and its log was empty, so it was discarded and re-run from
  scratch.
- **Run 2 (2026-12-08, 33 min 43 s): 2142 passed, 13 skipped, 1 failed.**
  The 1 failure was
  `problem2_audio/tests/test_problem2.py::test_dialogue_diarization_two_speakers_7_of_7`
  — speakers came back `['Omar', 'Sara']` instead of
  `['SPEAKER_01', 'SPEAKER_02']`. Root cause (verified, not guessed): the
  `_clean_voices` fixture wiped only the repo-local voiceprint dir, while
  `enroll()` also writes the shared `/tmp/documind-voiceprints` fallback
  and `load_voiceprints()` reads both — and the diarization test did not
  use the fixture at all, so voiceprints left behind by the killed Run 1
  (which died mid-enrollment-test, before the fixture's post-yield wipe)
  renamed the speakers. The branch diff touches zero lines in
  `problem2_audio/`; the test passes in isolation on both the base and the
  branch. **Fix applied in this branch** (`problem2_audio/tests/
  test_problem2.py`): the fixture now wipes both voiceprint stores, and
  the diarization test plus the separated-overlap test (both assert exact
  `SPEAKER_xx` labels) now use it. The fix was verified by planting real
  Sara/Omar voiceprints in both stores and re-running both tests — both
  pass and both stores are clean afterwards. No test was deleted,
  weakened, or skipped.
- **Run 3 (2026-12-08, 27 min 17 s): 2142 passed, 13 skipped, 1 failed.**
  The diarization failure is gone (fix confirmed). The 1 failure is
  `problem3_agent/tests/test_fix100_n13.py::test_run_chain_deadline_bounds_hung_providers`:
  only provider `p0` was attempted (`seen == [2.0]`) instead of all four.
  Root cause: the test sleeps 2.0 s per provider inside an 8.0 s overall
  deadline, so it needs the process to stay on schedule; during Run 3 a
  second full suite was running concurrently on the same 1.5-CPU cell
  (load average > 5), stalling this process ~6 s so the deadline check
  broke the walk after `p0`. The branch diff touches zero lines in
  `problem3_agent/` or `shared_llm.py`; the test passes in isolation
  (8.12 s) and the whole N-13 file passes on the branch (8 passed).
  This is a load-sensitive timing flake, not a branch defect. A clean
  re-run with no concurrent suite is owed — see Run 4 below.

- **Run 4 — clean re-run (2026-12-08, 20 min 14 s, no concurrent suite):
  2143 passed, 13 skipped, 0 failed. GREEN.** Both earlier failures are
  gone: the diarization test passes with the fixture fix, and the N-13
  deadline test passes with the machine unloaded. This is the final
  Phase 8 result.

### New libraries tests (standalone run, Phase 8)

**162 passed, 3 skipped, 0 failed** (165 collected, 2.28 s). The 3 skipped
are the live smoke tests (`test_libraries_live_smoke.py`), which only run
with `LIBRARY_LIVE_SMOKE=1` and real network access — they passed live on
2026-12-08 during Phases 2–3 (Shamela search+open, Turath
search+page+book+author, unified both-provider search). All other libraries
tests are mocked and hermetic.

### Branch-local UI harness (`node test-libraries-ui.js`)

**41 passed, 0 failed** (2026-12-08, branch clone). Covers: libraries bar
open/close, scope selector, provider indicators, grounded-answer rendering
with citations, compare cards, research themes/bibliography/coverage note,
empty and error states, partial-failure warning naming the unavailable
library, no fake URLs anywhere, provider-check failure showing an honest
error, and the three-way source selector still working with Libraries off.

### Shared main UI harness (`~/workspace/test-notebooks-ui.js`, read-only)

Run against the branch `web/index.html` (harness unmodified):

- Run 1: **476 passed, 7 failed**
- Run 2: **475 passed, 8 failed**
- Run 3 (full output saved): **476 passed, 7 failed** — failing checks:
  `28b`, `482`, `484`, `485`, `486`, `487`, `488`
- Same harness against the **main working tree** (read-only, for
  comparison): **482 passed, 1 failed** — only `28b`.

Failure analysis (none is a libraries regression):

- **28b** ("notebook abstention stays, no free-chat fallback") — fails on
  main too (the only failure in the main run) and is flaky across runs
  (475–476 passed). Pre-existing, unrelated to the libraries change.
- **482 / 484** — §106 SSE checks (token-by-token bubble painting,
  stream-500 console warning). The branch base `c1734b2` predates §106, so
  the streaming code they check does not exist on this branch. Base
  divergence, not a libraries regression.
- **485–488** — §106 history-quota checks. Phase 7 recorded them failing
  on main too; the main tree has since moved on (the §106 fix round landed
  there — main now passes them, 482/1). On this branch they fail because
  the branch base predates §106. They will be resolved by merging/rebasing
  the branch onto a post-§106 base, not by any libraries change. This is
  the one known merge-time item: the branch is **behind main by the §106
  fixes** (streaming + history-quota behaviour).

Net: the libraries change introduces **zero regressions** against its own
base (Phase 7 verified the identical 477/6 with the change stashed; the
Phase 8 runs reproduce the same failing set plus the flaky pre-existing
28b).

### Live smoke tests (mocked-off by default)

`problem1_rag/tests/test_libraries_live_smoke.py` (3 tests) runs only with
`LIBRARY_LIVE_SMOKE=1` and real network access; it passed live on
2026-12-08 during Phases 2–3 (Shamela search+open, Turath
search+page+book+author, unified both-provider search). It is **not** part
of the default suite run (deliberately — the suite must stay green offline
with `HF_HUB_OFFLINE=1`).

### Secret scan (Phase 8)

`git diff c1734b2...HEAD` grepped for API keys / tokens / passwords /
secrets / `sk-` / `ghp_` / `AKIA` / PEM blocks, plus a high-entropy-string
pass. **Clean**: every hit is a placeholder (`.env.example` values are
`<redacted>` or commented-out names), an env-var name, the word "token" in
"token-overlap"/"max_tokens", or documentation prose. No real credential
exists anywhere in the branch diff. The scan was re-run on the final diff
(including this report and the Phase 8 test fix) before the Phase 8 commit
— clean.

---

## 9. Environment variables required

No new secret is required: **both providers are verified keyless**. Set
these in the Vercel dashboard (Project → Settings → Environment Variables),
never in a committed file. All have safe defaults; only the switches and
URLs are normally touched.

| Variable | Default | Notes |
|---|---|---|
| `SHAMELA_ENABLED` | `true` | Kill-switch for Shamela |
| `SHAMELA_MCP_URL` | `https://mcp.shamela.ws` | Shamela MCP endpoint |
| `TURATH_ENABLED` | `true` | Kill-switch for Turath |
| `TURATH_API_URL` | `https://api.turath.io` | Turath REST base |
| `LIBRARY_REQUEST_TIMEOUT` | `20` (s) | Per-provider request timeout |
| `LIBRARY_MAX_RESULTS` | `10` | Search result cap |
| `LIBRARY_CACHE_TTL` | `300` (s) | Short-lived in-memory cache only |
| `LIBRARY_MAX_RETRIES` | `2` | Bounded; never indefinite |
| `LIBRARY_LIVE_SMOKE` | `0` | `1` enables the live smoke tests |
| `LIBRARY_RANK_MODE` | `weighted` | `weighted` \| `rrf` |
| `LIBRARY_RANK_LEXICAL_WEIGHT` | `0.5` | Weighted mode only |
| `LIBRARY_RANK_SEMANTIC_WEIGHT` | `0.5` | Weighted mode only |
| `LIBRARY_RANK_RRF_K` | `60` | RRF mode only |
| `LIBRARY_RANK_TOP_K` | `10` | Final ranked results |
| `LIBRARY_MAX_EVIDENCE` | `5` | Passages fed to the RAG answer |
| `LIBRARY_MAX_EVIDENCE_CHARS` | `12000` | Evidence character cap |
| `LIBRARY_ENRICH_PAGES` | `false` | Opt-in `get_page` for top evidence |
| `LIBRARY_RERANKER_PROVIDER` | (empty) | Hook only — no vendor implemented |
| `LIBRARY_RERANKER_MODEL` | (empty) | Hook only |
| `LIBRARY_COMPARE_MAX_EVIDENCE` | `8` | Compare flow evidence cap |
| `LIBRARY_COMPARE_MAX_EVIDENCE_CHARS` | `16000` | Compare flow char cap |
| `LIBRARY_RESEARCH_MAX_SEARCHES` | `5` | Research default (hard cap 10) |
| `LIBRARY_RESEARCH_MAX_CANDIDATES` | `20` | Research default (hard cap 50) |
| `LIBRARY_RESEARCH_MAX_EVIDENCE` | `10` | Research evidence cap |
| `LIBRARY_RESEARCH_MAX_EVIDENCE_CHARS` | `16000` | Research char cap |
| `LIBRARY_RESEARCH_MAX_TOKENS` | `2000` | Research synthesis budget (hard cap 4000) |

Existing DocuMind variables (Groq/NVIDIA/Gemini keys, Supabase keys, etc.)
are unchanged and still live only in Vercel env vars / the secure vault —
never in the repo. No Supabase configuration is required for the libraries
feature: **no library passages are persisted to Supabase or disk**
(live-only rule); Supabase continues to hold only the existing user/chat/
library-document data, unchanged.

---

## 10. Deployment (Vercel serverless only)

There is **no Railway deployment** for this project: Railway requires a
payment card, no card exists, and the DocuMind backend already runs as a
Vercel serverless function. The libraries feature adds no new service, no
new dependency that changes the function size materially (no new heavy
packages — `httpx` was already a dependency; the ranking reuses the existing
embeddings), and no background worker. Deployment is the normal Vercel flow.

### Preview (branch) flow — what Phase 8 did

1. Work only in the clone `~/workspace/libraries-work/DocuMind-Full/` on
   branch `libraries-shamela-turath`. Never touch `main`, never merge to
   `main`, never push to `main`.
2. Commit with author `mahmoud-montaser14 <m.m.montaser14@gmail.com>`.
3. `git push origin libraries-shamela-turath` (branch only).
4. Vercel auto-creates a **preview deployment** for the branch. Find it via
   the commit status / deployments API (`gh api`) — do not guess the URL.
5. Wait for status Ready/success, then verify the preview serves the branch
   build: the served `index.html` must contain the libraries markers
   (`pill-libraries`, `libraries-bar`), and
   `GET <preview>/libraries/health` must return `ok`.
6. If the preview deployment fails, read the exact failure reason from the
   deployment logs and report it — do not work around it by pushing to main.

### Production flow (when approved — NOT done in this branch)

1. Review this report + the preview verification; fix anything the preview
   exposes.
2. Merge `libraries-shamela-turath` into `main` **only on explicit approval**
   (merge decision is owed; the branch is currently behind main by the §106
   fixes — see §8 — so merge will need a rebase/merge that carries §106).
3. Push `main` → Vercel production deployment → wait for Ready → live-verify
   with `?v=<next>` cache-busting on `/index.html` and a live
   `/libraries/health` check.
4. Rollback, if ever needed: redeploy the previous production deployment
   from the Vercel dashboard, or `git revert` the merge — production is
   untouched until the merge happens.

### Local development setup

```bash
git clone https://github.com/mahmoud-montaser14/DocuMind-Full.git
cd DocuMind-Full
git checkout libraries-shamela-turath
python -m venv ~/aspirant-venv   # or reuse the existing venv
~/aspirant-venv/bin/pip install -r requirements.txt
cp .env.example .env             # fill in your own keys; never commit .env
~/aspirant-venv/bin/python -m pytest problem1_rag/tests -q
node test-libraries-ui.js
```

Run the app the usual way (same entrypoint as production: `main.py` via
uvicorn); the libraries routes mount automatically. No extra service to
start.

---

## 11. Remaining risks and limitations

1. **Branch is behind main by the §106 fixes.** The base `c1734b2`
   predates §106 (streaming token-by-token painting, stream-500 warning,
   history-quota behaviour). Shared-harness checks 482/484/485–488 fail on
   this branch for that reason alone. Merge needs a rebase/merge onto a
   post-§106 base and a re-run of the shared harness — do not merge the
   branch as-is without that step.
2. **Shamela rate limits are unknown.** No published limit was found.
   Heavy use could hit an undocumented limit; the failure mode is honest
   (provider status surfaces it, retries stay bounded), but there is no
   proactive throttling yet.
3. **Ranking weights are uncalibrated.** The 0.5/0.5 weighted default is a
   starting point. No relevance evaluation (e.g. nDCG on judged Arabic
   queries) has been run; §15 of the spec calls for RAG evaluation and it
   has not been done for the libraries scope.
4. **First-load latency is unmeasured.** Libraries answers fan out to two
   live providers plus an LLM call; no time-to-first-token / total-latency
   measurement exists for libraries turns, and there is no token streaming
   for them (see §6 partial items).
5. **Turath OCR scope — RESOLVED 2026-12-08 (user decision).**
   Turath is limited to the verified full-text library (8,609
   books): the API's whole book universe is that library, proven
   live (149/149 sampled /search books inside the official 8,609-URL
   sitemap; OCR controls Waqfeya 1006126 + Mosque 1012568 return
   404 / count 0 / empty page). Every Turath result carries
   `sub_library="turath"` and `/libraries/providers` declares the
   scope. Residual risk: the undocumented API could extend /search
   to the OCR libraries without notice — the gated live smoke test
   pins the current coverage and fails honestly if it changes.
6. **Turath per-page deep links are unverified.** Citations use book-level
   URLs; a reader cannot jump to the exact page from the link.
7. **Live-provider dependence.** If Shamela MCP or Turath REST changes its
   interface or blocks Vercel IPs, libraries search degrades to an honest
   partial failure — the rest of DocuMind keeps working, but libraries
   answers stop until the adapter is updated. There is no contract test
   running on a schedule to catch a silent provider change early.
8. **Vercel function limits apply.** Libraries turns make multiple outbound
   calls inside one serverless invocation; the 60 s Vercel cap bounds the
   worst case (timeouts + retry budget keep it inside), but a slow provider
   + slow LLM on the same turn can still eat most of the budget.
9. **No scheduled provider health monitoring.** `GET /libraries/health`
   exists but nothing polls it; a provider going down mid-session only
   surfaces on the next answer's warning.

---

## 12. Open questions (owed — not decided here)

1. **Turath sub-library scope — RESOLVED 2026-12-08** (user:
   "ماشي على المتحققة بس"): Turath is limited to the verified
   full-text library only. Verification proved the restriction holds
   at the transport (no scope parameter exists; the API's book
   universe is the 8,609-book Turath library; OCR controls return
   nothing). Evidence in `turath.py` docstring and the phase 2–3
   doc; pinned by mocked tests + the gated live smoke test.
2. **Turath per-page deep link**: is a per-page URL pattern available from
   the provider, or does book-level remain the only link?
3. **Shamela rate limits**: what are the real limits, and should the
   service add proactive throttling / a circuit breaker?
4. **Uncalibrated ranking weights**: who judges relevance, and on which
   query set, before the 0.5/0.5 defaults are tuned (or RRF adopted)?
5. **`/qa/ask` libraries scope + DeepThink**: DeepThink is hidden while
   Libraries is on (the endpoints take no deepthink flag). If the backend
   later accepts a reasoning flag for libraries turns, the pill hiding in
   `applyModeUI` is the one line to revisit.
6. **Libraries + tutor/writing modes**: the toggle is a routing override in
   every mode (including tutor). Whether a libraries answer inside a tutor
   thread should carry tutor constraints is a product decision, not taken
   here.
7. **Merge timing**: merge to main now or after the
   deferred follow-ups (§6 partial items)? The branch is preview-verified
   but the merge-to-main decision is owed. (Branch integration is DONE:
   2026-12-08, merge commit `68d61df` merged Vercel's §106 auto-merge
   `cf948fb` into the Turath-scope branch by MERGE, not rebase, per the
   parent's decision — preserving `3d0d183` as-is; full suite 2212 passed /
   14 skipped, branch harness 41/41 on the merged tree.)

---

## 13. Troubleshooting guide

| Symptom | Likely cause | Fix |
|---|---|---|
| Libraries pill missing in the UI | Preview/production serving a stale or non-branch build | Hard-refresh; check `?v=` cache-busting; confirm the deployment commit hash matches the branch HEAD |
| `GET /libraries/health` returns `ok: false` for a provider | Provider down / blocked / interface changed | Check the per-provider `error` field; toggle that provider off (`SHAMELA_ENABLED=false` / `TURATH_ENABLED=false`) in Vercel env vars — the other library keeps working |
| "Both libraries are unavailable" warning | Both providers unreachable from Vercel | Verify provider status from the Vercel deployment logs; confirm no new auth requirement appeared on the provider side |
| Answer has no citations | Grounding gate working as designed (no passages retrieved) | Check the search returned results (`POST /libraries/search` directly); if the providers return nothing, the honest no-results admission is correct behaviour — do not force an answer |
| Citation shows «بيانات الطبعة غير متاحة» | Provider did not return edition data | Expected honest rendering, not a bug |
| `files.turath.io` 404 | Provider CDN path does not serve book JSON (verified 2026-12-08) | Do not implement a workaround that downloads books — live-only `get_page` is the retrieval path |
| Suite fails on a libraries test after a rebase | Base drift (e.g. §106 changes) | Read the failing test's assertion first — fix the real cause in branch code; never delete or weaken a test to make the suite pass |
| Vercel deploy fails with `LAMBDA_SIZE_EXCEEDED` | Function bundle grew past 500 MB | This branch adds no heavy dependency; if it ever happens, the fix is the same as the §105 hybrid asset move (host large assets outside the bundle), never a push to main to "try it" |
| Bar buttons do nothing on a phone, including fully-visible ones | Not reproduced in jsdom — see §14; check the served build first | Hard-refresh the preview; confirm the deployment commit matches the branch HEAD; tap again and check whether the mode actually changes on send (state may change while the highlight is missed) |

---

## 14. §107 — libraries bar: dead taps + collapsible details (2026-12-08)

### The bug (reported by Mahmoud from his phone on the preview)

- ~12:22 EET: after the bar worked at first, tapping scope/mode options stopped selecting anything; the screenshot showed Turath and Research cut off at the right edge of a narrow phone screen.
- ~12:29 EET (second screenshot): **none** of the bar buttons work — including the fully-visible Al-Maktaba Al-Shamela and General question. Typing in the composer input still works. So the report is two symptoms, not one: (a) clipped options, (b) dead taps on visible options.

### Root cause — what the evidence actually shows

**Symptom (a), clipping: PROVEN, root cause in CSS.** The two lib selectors are `inline-flex` with `overflow: hidden` (`web/index.html` ~line 379) and `flex-shrink: 0` (shared rule ~line 369, written for the one-row pills row). As flex items of `.lib-row` (which wraps) they keep their max-content width instead of shrinking, so they overflow the row. Measured width budget at a 360px viewport (section padding 20px/side → 320px; composer inline padding 12/8 → 300px; bar margin + padding → 272px row; label 74px + gap 8px), with real font metrics (DejaVu Sans Bold 13px ≈ the 600-weight 12.8px mobile size; Noto Sans Arabic SemiBold for Arabic):

| Selector | Content width | Row width | Overflow |
|---|---|---|---|
| Scope, English | 360px (All 102 + Shamela 189 + Turath 65) | 272px | **88px — Turath entirely off-screen** (first two segments alone are 294px) |
| Mode, English | 338px (General question 144 + Comparison 105 + Research 86) | 272px | **66px — Research shows ~20px of 86px** |
| Scope, Arabic | 236px | 272px | fits on its own wrapped line |
| Mode, Arabic | 203px | 272px | fits on its own wrapped line |

That matches the first screenshot exactly (English UI, Turath + Research cut off). No headless Chromium exists on the dev machine, so the numbers are CSS facts + font-metric arithmetic, not a real layout measurement.

**Symptom (b), dead taps on visible buttons: NOT reproduced — no in-code mechanism found.** A jsdom reproduction (`/tmp/repro-lib-bar.js`, throwaway) tapped every scope/mode option before any libraries answer rendered, after an answer rendered, and after toggling Libraries off/on: **24/24 passed, zero `window.onerror` / unhandled-rejection events in the whole flow.** Static checks ruled out every interception path:

- No document-level click handler calls `stopPropagation`/`preventDefault` (only `.code-copy` copy, effort-picker and mic-menu outside-click closes, `disarmLibDelete`); no `touchstart`/`pointerdown` handler anywhere except the sidebar recent-item long-press; no `touch-action`, `pointer-events`, or `user-select` rule on the bar or its buttons.
- No overlay covers the bar: every fixed/absolute overlay (`voice-view`, `account-sheet`, `auth-modal`, `nb-recorder`, `nb-sheet`, sidebar + backdrop, effort picker, mic menu) has a working `[hidden] { display: none }` rule, the mic menu and effort picker are hidden, and typing in the composer works — a full-screen overlay would block that too.
- Listeners cannot be detached by rendering: the only `innerHTML = ""` writes are on `#chat-log` and `#voice-transcript`; `#libraries-bar` is a direct child of `.composer-main`, not a descendant of the log, and no code rewrites the composer or the bar.
- Listener attachment cannot half-fail: the scope/mode listeners attach in the same synchronous top-level block as the working Libraries-pill listener, and the bar HTML + listeners landed in the **same commit** (`465e451`, Phase 7) and never changed since — so no branch build ever had a bar without listeners, and the single inline script rules out HTML/JS version skew.
- No `disabled` state is ever set on these buttons; no duplicate IDs; `refreshLibrariesBar()` sets `aria-checked` **before** the async provider refresh, and that refresh is `try/catch`-guarded, so a provider failure cannot block the visual update.
- No service worker, no `cloneNode`, no `onclick` attributes.

**Verdict:** the dead-taps symptom is real on his phone but unreproduced and unexplained by the branch code — the remaining candidates are a stale/cached preview copy on his phone or a real-mobile event-delivery quirk that only a live phone test can show. **Live verification on the phone is still required** (coordinator); the fix below makes the bar robust anyway rather than papering over the unknown cause.

### The fix

1. **Overflow (root cause of symptom a).** Scoped to the two lib selectors only — `#lib-scope-selector, #lib-mode-selector { flex: 0 1 auto; min-width: 0; flex-wrap: wrap; }`. The selector now shrinks to the row and wraps its segments onto further lines, so every option is visible and tappable at 360px in English and Arabic. The main three-way `#source-selector` is untouched (still `flex-shrink: 0`, `nowrap` — pinned by harness check 43).
2. **Collapsible details (Mahmoud's design requirement, approved "تمام" ~12:27 EET).** A slim header row inside `#libraries-bar` — a real `<button type="button" id="lib-details-toggle" aria-expanded>` with a one-line summary (`#lib-details-summary`, composed from the existing scope/mode label i18n keys joined with " · ", ellipsis if too long) plus a chevron SVG that rotates 180° when expanded. Tapping it expands/collapses `#lib-details`, which holds the existing three rows (scope, search mode + book filter, providers). **Default: COLLAPSED** — the bar is one slim row tall. The collapsed/expanded pick persists in a new localStorage key `documind-lib-details` (`open`/`closed`), like the other lib picks. The summary updates in `refreshLibrariesBar()`, so it follows scope/mode changes and language switches (`applyLang` → `applyModeUI` → `refreshLibrariesBar`). One new i18n key, en + ar: `lib_details_toggle` ("Library details" / "تفاصيل المكتبة"); no existing key changed. The Libraries pill behavior is unchanged — it still toggles the whole libraries mode on/off.
3. **Robustness for symptom (b).** The per-button click listeners are replaced by **one delegated click handler on `#libraries-bar`** (scope segment / mode segment / details toggle resolved via `closest()`), so taps keep working even if a segment node is ever re-created, and taps on a segment's inner `<span>` still resolve. Keyboard radiogroup navigation (`libRadiogroupKeys`) is unchanged.

### Verification

- Branch harness `test-libraries-ui.js`: **51/51 passed** (was 41/41; checks 13/15 now expand the details first, as a real user must). New checks: 41 details collapsed by default with the correct summary; 42 expand flips `aria-expanded` + shows details; 43 lib selectors wrap while the main source selector stays non-shrinking; 44 summary updates on scope/mode change; 45 collapse hides + persists `closed`; 46 every scope/mode option selectable (aria-checked flips + localStorage) **before** any answer renders; 47 the same **after** an answer renders; 48 expanded state persists across a simulated reload (fresh JSDOM seeded from localStorage); 49 collapsed by default on a fresh load; 50 the Libraries pill toggle is unchanged and preserves the stored details state.
- Full pytest suite: **2212 passed, 14 skipped, 0 failed** (single run, alone on the 1.5-CPU cell, ~20m20s — identical to the merged-tree baseline 2212/14, so no regression).
- **Not verified:** real-phone tap behaviour (needs the coordinator's live preview check — the one symptom jsdom could not reproduce), and real-layout measurement (no headless Chromium on the dev machine; width numbers are font-metric arithmetic).

---

---

## 15. §108 — quality round: composer, typing, all three modes, bar, actions (2026-12-08)

One round, one push, eight items — all approved by Mahmoud the same day (textarea "رقم ١" ~13:18 EET; double-typing "تمام صلحة" ~13:19; General "اه" ~13:22; Comparison "اه" ~13:26; Research "اه" ~13:27; scroll button ~13:29; expanded-bar clipping ~13:30; message actions ~14:16). His bar for the round: "عايزك تعمل نسخة قوية جدا جدا بعد التعديل" — a very strong version, not a patch: full suite + harness green, Vercel live, and full live re-verification on the fresh preview (same question in all three modes defect-by-defect, plus unlisted questions, plus a regression pass). The live re-verification is owed after this push (see Verification).

### 15.1 Composer textarea (his choice, option 1)

**Bug:** long text hid in the single-line `<input type="text" id="chat-input">` — he could not see what he wrote.

**Fix (`web/index.html`):** `<textarea id="chat-input" rows="1">`, same id/placeholder/i18n so dictation, attach, send and every `input.value` read keeps working. Auto-grow via `fitChatInput()` (height = `min(scrollHeight, 150px)`, ~5 lines, then internal scroll; a guard keeps jsdom, where scrollHeight is 0, from collapsing the field). Enter sends (Shift+Enter inserts a newline); height resets after send/clear/dictation fill. `.composer-row` aligns to `flex-end` so buttons sit at the bottom as the field grows. Harness checks 51–56.

### 15.2 Double "Typing..." (one indicator per send)

**Bug:** sending in Libraries mode showed two typing indicators — `sendChat()` added one, then `routeText()` → `sendLibraries()` added a second.

**Fix:** per-thread refcount inside `addChatTyping()` (`_chatTypingRecs` Map + `releaseChatTypingRec`). A nested call shares the already-showing bubble; it detaches only when the last handle releases. Handles close over their own record (a stale handle can never detach a newer bubble); direct log clears tolerated via an `el.isConnected` check; double-remove guarded. `sendLibraries`' own indicator was deliberately NOT deleted — resumed sends calling `routeText()` without a caller indicator would otherwise show none. Harness checks 57–58.

### 15.3–15.5 General / Comparison / Research quality (backend)

**The question:** "ما هي أركان الصلاة حسب كل مذهب", All libraries, all three modes.

**Diagnosis first — L1's actual text (live, via `/libraries/search` + `/libraries/read`). The model did NOT invent the defects; the source itself contains them.** L1 = Shamela «فتاوى الشبكة الإسلامية», vol 11, p. 7440 (1,499 chars, the full page). Its Shafi'i list, exactly as printed: «١- النية المقترنة بتكبيرة الإحرام. ٢- القيام مع القدرة… ٣- تكبيرة الإحرام. ٤- قراءة الفاتحة. ٥- الركوع… ١٣- ترتيب هذه الأركان حسب ورودها.» — no الطمأنينة, القيام before تكبيرة الإحرام, niyyah+takbir double-listed, item 13 garbled exactly as in the screenshot. Its Hanafi list: «١- القيام. ٢- الركوع. ٣- السجود. ٤- القراءة. ٥- القعدة الأخيرة… ٦- ترتيب الأركان. ٧- إتمام الصلاة. ٨- الانتقال من ركن إلى ركن.» — no «الخروج من الصلاة بصنعه», القراءة 4th after السجود. The source then adds «والنية عندهم شرط وليست بركن، وكذلك التحريمة» (the correct note the answer preserved). **No code can make the grounded lists "authoritatively correct"** — the fix makes the answer present them *as the source's lists* (verbatim order/items, per-item citations, counts as the source states them) and admit incomplete coverage, instead of presenting them as definitive. Correcting the fiqh itself needs a different source or his ruling (open question, §15.9).

**Retrieval root cause (measured):** lexical score was 1.0 for all 10 candidates — the query stems to 4 tokens (ارك، صلا، حسب، مذهب), all ubiquitous in fiqh text, so binary token presence saturated. Densities separate them sharply: L1 0.110 vs off-topic 0.003–0.073. **Research collapse cause:** expansion was `[topic, its diacritic-stripped duplicate]` — two searches of the *same* query, not expansion; and the fatwa ranked L3 in Research vs L1 in General because IDs are per-request rank positions (§15.9).

**Marking root cause (reproduced in code):** two bugs in the shared `_mark_unsourced_numbers` (server) — (1) `_number_sourced` never folds Arabic-Indic digits, so evidence stating ١٣ does not source an answer writing "13" → `13 (غير موثّق)`; (2) the ordinal guard covers line-start `1.`/`1)` but **not `1-`**, so Arabic-style lists render `1 (غير موثّق)- النية…`. Also, "الجزء 11 – الصفحة 7440" marks came from marking against passage text only, while 11/7440 live in the citation lines, not the passage. **The client re-marks at render** (`markUnsourcedNumbers`, ~line 10006) and had the same two bugs *plus* its split regex didn't skip `[L<n>]` — so live display could still stamp `[L1 (غير موثّق)]` and `13 (غير موثّق)` with a clean server answer. All three were mirrored in JS (§15.8).

**What changed (backend, `problem1_rag/`):**
- `libraries/ranking.py` — new `focus_score` (query-token density, saturates at 1-in-20 tokens); fusion now `0.70·base + 0.15·focus + 0.05·phrase + 0.04·title + 0.03·author + 0.03·metadata`. Binary lexical untouched, so all pinned ranking expectations hold. Live effect on the real question: fusion spread **0.694 → 0.148** (was 0.656 → 0.454); L1 stays #1; long off-topic passages demoted to 0.15–0.18. A genuinely relevant Maliki passage (روضة المستبين, "أركان الصلاة… فتسعة") now surfaces at #4.
- `libraries/citations.py` — new `renumber_lists(text)`: every list restarts at 1 (blank lines don't break a list; any other line ends it), preserving the numeral system (Western/Arabic-Indic) and separator; mid-line numbers (e.g. الفتوى رقم ٦١٨٨) untouched.
- `libraries/rag.py` (General) — grounding prompt rules: copy lists verbatim (order/items, no add/drop/reorder), per-item `[L<n>]` after *every* list item, counts as the source states them, absence-from-a-list ≠ negation, explicit per-madhhab coverage when the question asks for all madhhabs. New shared helpers: `asks_all_madhhabs` (universality cue كل/جميع + مذهب/المذاهب — intent-based, no topic hardcoded), `covered_madhhabs`, `madhhab_coverage_note` (wording is "تذكر" — mentions — not "covers", because detection is mention-based, §15.9), `facet_search_query`. **One bounded supplementary live search** for the missing schools when the top evidence names only some (deadline-guarded, >25 s remaining, failure keeps base results). Marking context now includes citation lines (so الجزء 11 / الصفحة 7440 count as sourced); answer renumbered before marking; provider note recomputed after expansion (a provider failing base but answering the facet search no longer stays "unavailable").
- `libraries/research.py` (Comparison + Research) — Compare prompt rules: each قول section must cite a *different* source group (single position → one قول section + explicit "لا يوجد قول ثانٍ موثق"); difference bullets need both sides cited; absence ≠ difference; agreement bullets must not blur distinct rulings (e.g. الفاتحة vs أي قراءة); «الخلاف الحقيقي: نعم» only with its substance stated; edition section is one line for a single source (never "المصدران"). Deterministic guards: **single-source pre-check** — <2 distinct groups → no LLM call, honest `COMPARE_SINGLE_SOURCE_AR` text naming the sole book, `single_source: True`, `disagreement_found: None`; **post-checks** — opinions citing one group only, or a «نعم» verdict whose opinions+difference cite <2 groups → warning note appended + verdict downgraded to `None`. Facet expansion + coverage note (same helpers as General). Research: prompt rules (numbering restarts per theme, distinct theme titles, themes summarise not re-list, same list/absence/count rules); **two-phase facet expansion** (base expansion was a duplicate query — now a real facet search runs when schools are missing, bounded by `max_searches` + deadline); deterministic `_dedupe_repeated_lists` (drops exact-duplicate list lines across themes, number-insensitive) + renumber + unified marking (same helper + citation-line context as General/Comparison); coverage note extended with the per-madhhab admission.
- `libraries/router.py` — `CompareResponse.single_source: bool = False`, passed through.
- `notebooks.py` — `_number_sourced` folds Arabic-Indic + Extended Arabic-Indic digits to Western before matching; `_mark_unsourced_numbers` treats line-start `N-`/`N–`/`N—` as ordinals.
- New `problem1_rag/tests/test_libraries_quality_fix.py` (20 tests) — mocked, all on **unlisted** questions (wudu conditions, zakat conditions, fasting pillars — never the prayer-pillars question).

**Live verification of the backend (branch code, real providers, no LLM locally):** ranking re-run on the original question — L1 #1 (0.694), spread 0.694→0.148. `answer_from_libraries` live: facet search ran (Shamela count 10→20) and pulled a Maliki source into the top-5 evidence; coverage note appended. Turath timed out twice at its 20 s limit during the runs (transient slowness — partial-failure path handled it; worth watching live). **Live LLM behaviour untested locally** (no LLM keys in this environment): prompt rules (per-item citations, list fidelity, absence≠negation, disagreement substance, theme titles) are prompt-level; the deterministic guards (renumber, dedupe, single-source pre/post-checks, coverage note, marking) hold regardless, but whether the live model follows the prompts on the real question is for the live verification below.

### 15.6 Scroll-to-bottom button centered (his screenshot, ~13:29 EET)

**Bug:** the ↓ button sat at the right edge, overlapping the composer area.

**Fix:** `align-self: flex-end` → `align-self: center` on the sticky button (the flex-column equivalent of left:50% + translateX(-50%)). Vertical position (`bottom: 120px`), show/hide and click behaviour unchanged; the notebook button shares the class so it centers too. Harness check 59.

### 15.7 Expanded-bar clipping at 360px (his screenshot, ~13:30 EET)

**Bug:** in the EXPANDED libraries bar on his phone, the last option in each selector row was cut off at the left edge — "بحث علمي" partially hidden, "تراث" likewise. The wrap fix (§107) held for the collapsed bar but the expanded details still clipped — the 360px check owed from §107.

**Diagnosis — real layout measurement, not CSS arithmetic.** Playwright Chromium was installed on the dev machine for this (`~/workspace/.playwright-browsers/`, kept out of the repo) and the branch file was measured at 360px driving the real user path (Libraries pill → details toggle), in Arabic (RTL) and English:
- **Before (e9e6a8b code): the clipping did NOT reproduce.** AR 360px: scope selector 230px, mode 203px — all 6 options fully inside the viewport (تراث x=87–132, بحث علمي x=114–191), `docScrollWidth = 360`. EN 360px: both selectors 276px, buttons wrap to 2 lines (Turath, Research on line 2) — all fully visible. AR 320px and AR 360px @ 1.25× root font: all fully visible. The §107 wrap rule works in a correct browser.
- **Most plausible cause: the build on his phone.** The screenshot's symptom (last option cut at the left edge in RTL) is *exactly* the pre-e9e6a8b layout, which has no wrap rule. The old pinned URL (`qcofxr8j4`) serves that pre-fix deployment forever. The deployed build could not be confirmed from here: fetching the fresh preview URL returns Vercel's Deployment Protection login page, not the app HTML. **Confirm which URL he is opening** — and the live re-verification must run on the fresh deployment URL.

**Hardening applied anyway** (`web/index.html`, inside the existing `@media (max-width: 400px)` block): `#lib-scope-selector, #lib-mode-selector { flex: 1 1 100%; }` — at phone widths each selector takes the full row width on its own line, so its buttons always have the whole row to wrap within and the layout no longer depends on font metrics (AR vs EN labels, system font scale). Desktop and the collapsed bar are untouched. **After (measured, same Chromium):** AR 360px selectors now 276px (was 230/203px), EN 360px 276px, AR 320px 236px (full row), AR 360px @ 1.25× font 276px — every option fully inside the viewport in all four runs, `docScrollWidth` = viewport everywhere; an element screenshot of the expanded Arabic bar confirms it visually. Harness checks 60–61 (jsdom cannot evaluate media queries, so check 60 asserts the rule text inside the 400px block; check 61 pins the desktop base rule unchanged).

### 15.8 Client marking mirror + message actions (frontend)

**Marking mirror (`web/index.html`, §15.3's §E handoff):** `numberSourcedInText` now folds Arabic-Indic + Extended Arabic-Indic digits (new `foldArabicDigits` helper, mirroring the Python `maketrans`); `markUnsourcedNumbers` treats line-start `N-`/`N–`/`N—` as ordinals and its skip-span split regex now includes `\[L\d+\]`. Note: the JS number regex stays ASCII-only (Python's `\d` matches Unicode digits) — the divergence is in the safe direction: an Arabic-Indic number in an answer is never tokenized, so it can never be falsely marked. Harness checks 62–64 (Western 13 sourced by ١٣; `1-`/`1)` ordinals never marked; `[L1]`/`[L2]` never marked; a truly unsourced 99 still is).

**Message actions (new feature, his two reference screenshots ~14:16 EET; the code had NO message action buttons at all — `buildMessageNode` rendered text/badges/citations/sources only).** Built from the message record in `buildMessageNode`, so a re-render (or reload) restores them with their state.
- *User bubbles:* retry/resend (↻) — deletes the following bot reply if one exists, then re-runs the same text through the normal send path (no second user bubble); edit (✎) — inline editor (textarea + Save/Cancel); saving replaces the text in the chat record, deletes the following bot reply, and resends the edited text; cancelling (or saving an empty/unchanged text) leaves everything unchanged. The first screenshot's left icon was blurry and was read as retry/resend — if he meant copy, that correction is owed after his feedback.
- *Bot replies:* copy (⧉) — the reply's readable plain text (`plainTextFromMarkdown`: markdown markers stripped, list structure kept) to the clipboard via the existing clipboard + `fallbackCopy` path, with a brief ✓ "copied" state (harness hook `window.__lastCopiedText`, mirroring `copyCodeText`'s `window.__lastCopiedCode`); regenerate (↻) — deletes this reply and re-runs the preceding user message (hidden when no user message precedes it, e.g. a greeting); like (👍) / dislike (👎) — a `vote` field on the stored message record, mutually exclusive, tapping the selected one again clears it; persisted by the existing `saveCurrentChat()` path (local only — **no new server endpoint**), painted in place without a re-render so streaming and the typing indicator are never disturbed; read aloud (🔊) — the existing `speakReply(text, lang)` (server /tts first, browser voice fallback, honest failure handling); share (↗) — `navigator.share` where available (user-cancel is silent), otherwise copies the reply text. There is no existing chat-message share link (the share endpoint in the file is notebook-only), so no share URL is invented and no new server endpoint is added.
- *Shared resend path:* new `resendChatMessage(text, opts)` (modelled on `resumePendingSend`): per-thread `busyThreads` guard, pending-send record saved so a reload mid-flight recovers it, `addChatTyping` (refcounted — one indicator), `routeText` with the message's stamped mode + thread, error bot message on failure. Works in all five modes and in Libraries mode (`routeText` follows the live `libActive` override, so a regenerate in Libraries mode re-runs the libraries route).
- *Layout:* `.msg-actions` bar (28px icon buttons, `width: max-content; max-width: 100%`, wraps if the bubble is narrower); visible on hover/focus on desktop, always visible on touch (`@media (hover: none)`) and while a vote is set (`.always`). New i18n keys en + ar: `msg_copy/msg_copied/msg_regenerate/msg_retry/msg_edit/msg_save/msg_cancel/msg_like/msg_dislike/msg_read_aloud/msg_share/msg_edit_ph` (reused `code_copy`/`code_copied` patterns; no existing key changed). Harness checks 65–74 (bars render; copy + ✓ state; like/dislike toggle, exclusivity and stored-record persistence; read-aloud calls `speakReply`; share via `navigator.share` and via copy fallback; retry without a duplicate bubble; regenerate; edit save + resend; edit cancel unchanged; 360px-safe styles).

### Verification

- Full pytest suite: **2232 passed, 14 skipped, 0 failed** (single run, alone on the 1.5-CPU cell, ~21m07s — baseline was 2212/14; +20 is the new `test_libraries_quality_fix.py`). Targeted backend run before that: 339 passed, 0 failed.
- Branch harness `test-libraries-ui.js`: **75/75 passed** (was 51/51 at §107; +8 textarea/typing, +1 scroll button, +2 bar hardening, +3 marking mirror, +10 message actions).
- Real 360px layout measured in headless Chromium for the expanded bar (§15.7); message-action bars measured style-safe at 360px in the harness (check 74).
- **Not verified (owed — the "very strong version" bar):** full live re-verification on the fresh preview deployment — same question in all three modes defect-by-defect, unlisted questions in all three modes, regression pass (bar, textarea, typing, sign-in, health, real search). Live LLM behaviour of the new prompt rules is untested locally (no LLM keys here). The expanded-bar clipping on his phone needs the fresh-URL check (§15.7). The retry glyph reading needs his confirmation (§15.8).

### 15.9 Open questions / limitations carried from this round

- The source's own lists are defective (§15.3): grounded answers can only present them faithfully + admit incompleteness. Making them authoritatively correct needs a better source (the facet search now surfaces «الفقه على المذاهب الأربعة» live — a candidate) or his ruling.
- Coverage detection is mention-based: it can miss a school whose passage never names it (e.g. روضة المستبين is a Maliki book whose snippet doesn't say "المالكية") and count a passing mention. The note wording was deliberately weakened to "تذكر" to avoid overclaiming.
- Citation IDs are per-request rank positions by design — the same fatwa is L1 in General and L2/L3 in Comparison/Research. No code change can stabilise IDs across modes without changing the ranking contract; identity is carried by book/author/volume/page in the citation cards. If he expects the same number everywhere, that's a product decision (stable per-book IDs), not a bug fix.
- Turath is flaky/slow live (2× 20 s timeouts during the backend runs) — handled honestly via partial failure, but it eats the facet-expansion deadline budget; worth watching in live verification.
- JS marking regex stays ASCII-only (§15.8) — safe direction (never a false mark), but an Arabic-Indic number in an answer is never marked even when genuinely unsourced, where the server would mark it.

## 16. Fix round — SVG action icons, share removed, edit-resend delete bug, scroll button in-flow, responsive audit (2026-12-08)

Five items, one branch push. His feedback, all from phone screenshots of the §108 preview:

### 16.1 Action icons restyled to SVG (his words: "شكلهم بدائي جدا")

- The §108 action row used plain text/emoji glyphs (⧉ ↻ 👍 👎 🔊 ↗ ✎). Every glyph is now a polished inline SVG from a `MSG_ICONS` map (`web/index.html`, before `buildMessageActions`): feather-style outline icons, uniform `stroke-width="1.8"`, `19×19`, `currentColor`, even spacing, subtle hover background. Copy = copy icon, regenerate/retry = rotate-cw, edit = edit-2, like/dislike = thumbs-up/down, read-aloud = volume-2, copied state = check polyline. Selected like/dislike = subtle accent fill (`.msg-action.active svg { fill: currentColor; }`), never emoji. The only remaining ✎ in the file is the notebook rename button (line 6388) — intentionally untouched. Every action's behaviour is unchanged.
- Harness check 75 asserts every `.msg-action` has exactly one `svg` child and empty textContent, on both rows; check 74 asserts the row is 360px-safe.

### 16.2 Share button removed entirely (his instruction: "تلغي خاصية مشاركة الرسالة")

- The share button (↗), its handler, and the `msg_share` i18n keys (en + ar) are gone from bot replies. Bot replies now: copy, regenerate, like, dislike, read aloud. User bubbles: retry, edit. Notebook sharing (`nb_share*`, `nb-share-btn`) and chat share links elsewhere are untouched. Harness check 65 asserts the five bot actions; check 69 asserts the share button is absent.

### 16.3 Edit-resend: the old reply was not deleted (his report, corrected ~14:38 EET: "هو رجع الإجابة تحت الاولي")

- What he saw: he edited the question to "ما هي نواقض الايمان" and the new answer (different, hadith-based, [L3]/[L5]) appeared UNDER the old one (Rajhi fatwa, [L1]). The edit DID resend with the new text; the DELETE step did not stick.
- **Root cause — the server's newer-wins guard, not the local delete.** The local edit handler deletes correctly in memory and saves, but `saveCurrentChat()` → `syncChatToServer()` (debounced ~1 s) PUTs `/chat/sessions/{id}` with `{messages, version}` and **never sent `updated_at`**. Server `SessionUpsert` (`problem1_rag/chat_sync.py:119`) treats a missing timestamp as "no timestamp", so `_is_stale_upsert` (§96) falls back to the length rule alone: the edit's PUT `[greeting, Q2]` (2 msgs) vs the server's `[greeting, Q1, A1]` (3 msgs) was **always rejected with `kept_server`**, and the server kept `[Q1, A1]` forever; a later pull/reopen resurrected the old reply under the new answer. `_is_stale_version` (equal version = stale) is a second guard on the same path.
- **Fix (`web/index.html`):** all three session PUT sites (`syncChatToServer`, the unsynced-upload tasks in `pullChatsFromServer`, `syncThreadToServer`) now send `updated_at` as an ISO string from the saved copy's timestamp. A shorter array WITH a newer timestamp is a legitimate trim and is accepted. In `syncChatToServer()` the stamp rides in the fired body only, never in the dedup payload (it changes on every save and would defeat the skip-when-unchanged check).
- **Never-silent rule:** `resendChatMessage` returns false silently when the thread is busy or the text is empty, and handlers previously ignored it after already deleting the old reply. All three handlers (retry, edit-save, regenerate) now pre-check busy and show the honest `msg_resend_busy` message ("Still sending the previous message — please wait a moment, then try again." / "ما زالت الرسالة السابقة قيد الإرسال — انتظر لحظة ثم أعد المحاولة."), deleting nothing; on a failed resend they restore the deleted reply (and for edit, the original question text), save, re-render, and show the error.
- **Harness proof (checks 76–77, fake server enforcing the real guards):** check 76 edits a libraries question to a different one and asserts exactly one new `/qa/ask` call carrying the NEW text, zero `kept_server` rejections, the server copy after the edit PUT is `[greeting, Q2]`, exactly one stored non-greeting bot reply (the new echo answer), and the same after a pull + reopen. Check 77 asserts a retry while busy shows the honest error, deletes nothing, and sends nothing.
- **Secondary observation — resolved, no change:** the new answer's note "هذه الإجابة لم تُرفق بإشارات إلى الأدلة المسترجعة" alongside inline [L3]/[L5] is correct by design. The note fires only when the answer prose cites nothing (`verify_citations`, `problem1_rag/libraries/citations.py:164`, extracts `[L<n>]` from the prose only); the [L3]/[L5] in his screenshot are the sources-section chips rendered below the answer (`libCitationHtml`), not inline citations. The answer prose cited nothing, so the note telling the reader to check the passages below is accurate. Pinned by `test_uncited_answer_is_flagged_not_silently_accepted`.

### 16.4 Scroll-to-bottom button — in-flow, directly above the writing row (his request: "عايز دائما زر النزول لاخر المحادثه يكون فوق مكان الكتابة")

- The §108 fix centered the button with a fixed `bottom: 120px` offset, but it still floated over message text mid-screen — and with the libraries bar expanded the composer card is ~500px tall, so the absolute button sat ~240px down an 800px viewport, over the log (measured in Chromium at 320/360px, EN + AR, screenshots in `/tmp/responsive-audit/`).
- **Fix:** the button is now an IN-FLOW child of the composer, immediately before the writing row (main chat) / input row (notebook), horizontally centered (`align-self: center`), 8px margin below it (14px total to the row with the composer's 6px gap). It rides inside the composer card and the log can never slide under it; when hidden it collapses to zero height. The notebook composer was restructured to a column with a `.composer-row` wrapper (same pattern as the main composer) so its button sits above the input row too. Show/hide and click behaviour unchanged.
- Harness check 59 asserts the in-flow placement (parent + `position: static` + `align-self: center` + 8px margin + immediately before `.composer-row`) for both buttons; the Chromium audit measures it visually (see §16.5).

### 16.5 Responsive audit — measured, phone-first (his request: "عايزك تحسن ال responsive")

- **Method:** real Chromium (headless, CDP over `--remote-debugging-pipe`, one fresh target per width — `document.write` re-runs the app script in the same global scope, so a second write dies on `let` redeclaration and messages accumulate; a fresh target boots clean). Widths 320 / 360 / 480 / 768 / 1024, EN + AR, plus 360px at 1.25x DPR. Seeded state per run: long user question + long bot reply + libraries reply with 2 citation cards, libraries bar open with details expanded, composer textarea grown to 5 lines, scroll button shown, page scrolled 120px. Measured: page overflow, every element's rect vs the viewport, tap targets, scroll-button geometry, mode-slider scrollability, open drawer fit, dialogs. Driver + report: `/tmp/responsive-audit/audit.js`, `analyze.js`, `report.json`, screenshots `{en,ar}-{320,360,480,768,1024}.png` (+ `ar-360-dpr125.png`).
- **Before/after (measured):**

| Width / lang | Before | After |
|---|---|---|
| All widths, EN + AR | No page-level horizontal overflow (`scrollWidth == viewport` at phones; 753/1009 at 768/1024 = viewport minus scrollbar) — held before and after | Same, still 0 issues |
| 320/360/480, EN + AR | Scroll ↓ button floated over message text (absolute, above the ~500px composer card) — visible in screenshots, on the user bubble | Button in-flow inside the composer card, 14px above the writing row, centered on it, zero overlap with any visible message at every width |
| 320/360/480, EN + AR | Bot "D" avatar peeked out in the 16px strip below the sticky composer (the page scrolls, the log does not scroll internally, so log content slides through that strip) — measured: avatar at y≈785, below the card's bottom edge (784) | Composer background skirt (`.composer::after`, page background, exactly the 16px strip) — strip confirmed covered by the composer at every width/language; the avatar is gone from the strip (pixel check: only 4 gray edge pixels remain below y=784) |
| 320/360/480 | Mode pills 4–5 extend past the viewport edge | By design, not a defect: the pills live in a horizontally scrollable track (`overflow-x: auto`, hidden scrollbar); measured scrollable at phones (EN scrollW 483 vs clientW 280–440; AR 441 vs 280–320), fits exactly at 768/1024 (713/713, 705/705), active pill always in view (auto `scrollIntoView` on mode switch) |
| ≤820px | History drawer rect off-canvas when closed | By design (off-canvas drawer, `translateX(±105%)`); measured OPEN it fits the viewport at every width (harness check 80 pins the transform rules) |
| All widths | Empty scope badge 0×0 flagged as a small tap target | Not a target: the badge is `hidden` when empty |

- **Fixes shipped from the audit:** the in-flow scroll button (§16.4) and the composer background skirt (`.composer::after { content: ""; position: absolute; top: 100%; left: 0; right: 0; height: 16px; background: var(--bg); }` — keep its height in sync with the composer's `bottom: 16px`). Harness checks 78–81 pin the responsive rules (mode slider scrolls, pill row stays one row and scrolls, drawer off-canvas by transform, skirt rule present); the Chromium audit is the measured proof.
- **Known limitation (measured, accepted):** a message avatar can still show through the composer's ROUNDED bottom corner cutouts — the 28px radius leaves the extreme corners transparent, and log content behind them shows through. Pixel-measured in the audit: 14×11px of a bot avatar at the bottom-right corner (x 290–303, y 773–783), only when a message lands exactly there at a given scroll position. Fixing it needs an opaque backing layer behind the composer (a stacking-context change) — judged too risky for 14px; noted here if he wants it. The strip below the composer is fully fixed by the skirt.

### Verification

- Full pytest suite: **2232 passed, 14 skipped, 0 failed** (~25m11s, single run, alone on the cell — Python unchanged since §108, so this is the §108 result standing for this round).
- Branch harness `test-libraries-ui.js`: **82/82 passed** (was 75/75 at §108; +1 scroll button (59 rewritten), +2 edit-resend (76–77), +3 responsive (78–80), +1 skirt (81); checks 65–66, 69 updated for the SVG icons / share removal).
- Real Chromium audit: **0 issues across all 11 runs** (EN + AR × 320/360/480/768/1024 + AR 360 @1.25x) after the fixes — no page overflow, no clipped element, no small tap target, no dialog overflow, scroll button centred 14px above the writing row inside the card, strip covered, mode track scrollable, drawer fits open.
- **Not verified (owed):** live phone check on the fresh preview — SVG icons at 360px, share gone, edit a libraries question and confirm exactly one reply, scroll button position with the bar expanded, and the responsive feel on his device. The §108 live verification (browser task, `lf0v9tzcm` deployment) is a separate, still-running task against the older deployment and is unaffected by this push (deployments are immutable).

## 17. Fix round — scroll button back OUTSIDE, composer compact (2026-12-08)

Mahmoud's feedback on the `ee09ebc` build (two phone screenshots, Documents mode): "عايزه يبقا برا" (the ↓ button should be outside) and "حجم دي كبير جدا" (the composer area is very big).

### 17.1 Scroll button — out of the composer card again

The §16 round put the button in-flow inside the composer card. That made the composer ~48px taller, and Mahmoud wants it back outside. New design: a `.composer-wrap` div (the sticky element, `bottom: 16px`) holds the composer card + the button; the button is a child of the wrapper — NOT of `.composer` — absolutely positioned `bottom: calc(100% + 8px); left: 50%; transform: translateX(-50%)`, so it floats in the gap directly above the card, horizontally centered, and rides up and down exactly with the composer as it grows (textarea to ~5 lines, libraries bar expands/collapses). The composer itself is `position: relative` now (its `::after` skirt and the DeepThink effort picker stay anchored to it). Main chat and notebook composers both. Show/hide and click behaviour unchanged. Measured in real Chromium (EN + AR × 320/360, free + Documents, default / grown / libraries-expanded — 18 runs): gap above the card exactly 8px, centered, outside the card, in every run.

- **Residual, inherent to floating:** log text can pass UNDER the button while scrolling (the button sits in the gap above the sticky card, as with any floating button — ChatGPT behaves the same). The button face is solid, so text never shows through it. The in-flow version avoided this but cost ~48px of composer height — the tradeoff Mahmoud chose by asking for it outside.

### 17.2 Composer compact — root cause was the global textarea rule

The composer was 163–217px tall with an EMPTY input. Root cause: the global rule `textarea { min-height: 110px; }` applied to `#chat-input` — the `.composer #chat-input` rule never overrode `min-height`. Fix: `min-height: 0` on `.composer #chat-input` only (other textareas keep the 110px). After the fix the composer is **92.2px** tall at 360px with an empty input (textarea 39.2px, one line), **185px** with the textarea grown to 5 lines, and **355–433px** with the libraries bar expanded (was 425–557px) — EN + AR, 320/360px. The send button is fully inside the viewport at 320/360 in every measured run with no page horizontal overflow; the "half-clipped send button" in his screenshot did NOT reproduce in Chromium (it sits at the card's left edge in RTL, fully visible — the green annotation circle likely made it look cut). Harness checks 83–85 pin the rules (textarea min-height 0, button anchoring stable as the composer grows, row controls fixed-size so only the textarea flexes).

### 17.3 Verification

- Full pytest suite: **2231 passed, 14 skipped, 1 failed** (~28m22s, single run, alone on the cell at start). The single failure is the KNOWN load-sensitive wall-clock flake `test_race_both_legs_run_concurrently` (`assert elapsed < 0.8`, measured 0.912s on this 1.5-CPU cell; the reply is correct, only the timing assertion fails) — documented as a flake in §106 (fails isolated on base too, passes warm). It failed 5 consecutive re-runs while the cell load averaged 1.0–1.4. This round changes ZERO Python files (only `web/index.html`, `test-libraries-ui.js`, docs), so the failure cannot be caused by it.
- Branch harness `test-libraries-ui.js`: **85/85 passed** (was 82/82; check 59 rewritten for the outside placement, +3 new: 83 textarea min-height 0, 84 button anchoring stable as the composer grows, 85 row cannot push the send button off-screen).
- Real Chromium probe (`/tmp/composer-probe/report-both.json`, EN + AR × 320/360, free + Documents, default / grown / libraries-expanded): composer 92.2px empty / 185px grown; scroll button 8px above the card, centered, outside the card in all 18 runs; send button fully inside the viewport, no page overflow in all 18 runs.
- **Not verified (owed):** live phone check on the fresh preview — button outside the composer as asked, composer compactness on his device, send button fully visible. The ee09ebc live verification (browser task, `520lv2dzk` deployment) is superseded by this push; verification moves to the new deployment (deployments are immutable).

## 18. Fix round — drawer: notebooks 2 rows, long-press selection, overlap fix (2026-12-08)

Mahmoud's feedback on the `e87551d` build (three phone screenshots of the sidebar drawer, ~15:42–15:43 EET): "دفاتر الملاحظات واخده مساحة كبيرة جدا ،اعرض منها اتنين بس والباقي يظهر لما تقلب فيها لتحت" (notebooks eat the drawer — show only two, the rest on inner scroll); "شيل استعادة المحادثه وتحديد — خلي التحديد يتم لما ادوس دوسة مطولة علي المحادثه بس" (remove Restore and Select — selection only by long-pressing a chat); "في كلام فوق بعضه هنا" (text lines overlap in recent chats).

### 18.1 Notebooks — exactly two rows (his words: "اعرض منها اتنين بس")

Measured in real Chromium first: one `.notebook-row` is exactly **44px** tall (32px mini-button + 12px padding), list gap 2px — so exactly two rows is **90px** (2×44 + 1×2). The phone rule capped the list at 132px (2 full rows + 40px of row 3) and the desktop rule at 220px (4 rows + a sliver). Fix: base `.notebook-list { max-height: 90px; overflow-y: auto; }` (desktop too) and the 132px phone override deleted. "+ دفتر جديد" is a sibling below the list, outside it, so it never scrolls away. Verified in Chromium (AR + EN × 360/320): list 90px / scrollHeight 136px, 2 rows fully visible, row 3 appears after scrolling the list, button visible and topmost in every state.

### 18.2 Long-press selection; Restore + Select buttons removed

Both header buttons are gone from the recent-chats header (HTML, CSS, listeners, and the `recent_restore` i18n keys removed; `recent_select` kept — still used by the checkbox `aria-label`). Selection is entered ONLY by a ~500ms long-press on a row (`pointerdown` timer, touch and mouse; `pointermove` > 10px cancels it so scroll gestures never select; `pointerup`/`pointercancel`/`pointerleave` clear the timer). The long-pressed chat becomes selected and the existing selection bar appears (select-all / delete / cancel unchanged). A normal tap still opens the chat; a long-press never opens it. Right-click delete (`contextmenu`) stays; touch long-press no longer opens the delete dialog.

- **Implementation note — the release click:** entering selection re-renders the list, replacing the row under the finger, so the click that follows the release lands on the NEW row and would toggle the just-selected chat straight off again. It is swallowed by a module-level **flag** (`recentLongPressSuppressClick`, set by the timer, consumed by the next click, cleared by the next `pointerdown`) — deliberately NOT a timestamp guard: a hold longer than any time window would let the release click through. The flag check sits first in the click handler, before the selection-toggle branch.
- **Flagged, not fixed:** removing the Restore button makes the soft-delete restore dialog unreachable from the drawer. The dialog code is untouched and still callable via `window.openRestoreDialog()` (branch harness check 86 pins this). **Keyboard users can no longer enter selection mode** (no button; long-press has no keyboard equivalent) — this follows his explicit "long-press only" instruction.

### 18.3 Overlapping text — root cause was a flex-shrink spill, not fixed heights

Measured in real Chromium (AR 360, H=800) before the fix: `.recent-count` spilled **60.92px** below `.recent-chats` and **50.92px** past the foot's top — count∩health **7.48px**, count∩quota **11.58px**, list∩health 12.86px, and the third recent item's top 20px showed under the health line. At H≈760 the count also hit the avatar (21.75px overlap). Root cause: `.sidebar` is a `100dvh` flex column; its fixed chrome leaves ~205px for `.recent-chats`, whose content floor is ~265px (head + filter + list min-height 140 + count). `.recent-chats` was the only shrinkable child (`flex: 1 1 0%`, `min-height: 0`), so it absorbed the whole ~61px deficit — and since it had `overflow: visible`, the excess spilled out of its bottom and painted over `.sidebar-foot`. The foot's own lines never collided with each other (8px gap); the spill did it. Fix: `min-height: 0` removed from `.recent-chats` (its automatic minimum is now its content floor, so the sidebar scrolls instead of spilling) and `flex-shrink: 0` on `.recent-count`.

- **The first fix regressed, and the probe caught it before push.** Verification pass 1 (real Chromium): overlap PASS (spill 0px, all intersections 0px, sidebar scrolling 10px at H=800) — but the squeeze had moved, not ended: `.recent-chats`' floor ballooned to **420.63px** because `.recent-list { flex: 1 }` (0% basis) falls back to the list's full content height when the parent's height is indefinite, and `.notebooks` (`min-height: 0`, the §89 "yields first" design) collapsed to **11px** with a **0px** list — 0 notebook rows visible, "+ دفتر جديد" covered by the recent filter, and the two section headers printed on top of each other (−2.56px). Two companion fixes: `.recent-list { flex: 1 1 140px; }` (a definite basis equal to its min-height, so the floor is the intended ~265px; grow still takes free space) and `min-height: 0` removed from `.notebooks` (it keeps its ~174px floor: header + 90px list + button). Verification pass 2: **all green** — notebooks section 174.56px, list 90px/136px, 2 rows visible, headers +161px apart, `.recent-chats` 247.27px, every overlap 0px, sidebar scroll **0px at H=800** (fits exactly, foot bottom 788 inside the viewport), 35px at H=760, 75px at H=720, foot reachable by scrolling in both.

### 18.4 Shared harness updates (same round)

The shared `~/workspace/test-notebooks-ui.js` harness was rewritten for long-press entry (new `longPressRecentItem` helper: `pointerdown`, 600ms, `pointerup`, then the release click on the re-rendered row): checks 149–152, 187/188, 230/231, 303/304, 373(c), 456/457/459/460, 458, 462 (the last two deselect the preselected chat before select-all, else the toggle/count assertions fail — the long-press preselects one chat, unlike the old button entry). Check 305 now enters the restore dialog via `window.openRestoreDialog()` (its button is gone). Check 385 updated to the current scroll-button placement (floating above the composer via `.composer-wrap`, was the stale §97 `sticky; bottom: 120px` rule). Two pre-existing stalenesses against the branch file, fixed in passing: check 416's `syncChatToServer` slice widened 2000 → 2600 chars (the `}, 1000)` timer sits at offset 2170 since the restyle round's `updated_at` additions — the debounce itself is intact, all three markers present); check 234 accepts either notebook cap (132px on main, 90px on this branch — the exact 90px is pinned by branch check 89).

### 18.5 Verification

- Full pytest suite: **2231 passed, 14 skipped, 1 failed** (~26m32s). The single failure is the KNOWN load-sensitive wall-clock flake `test_race_both_legs_run_concurrently` (same as round 2) — this round changes ZERO Python files (only `web/index.html`, `test-libraries-ui.js`, docs), so the failure cannot be caused by it. (Suite run before the two CSS companion fixes of §18.3; they touch only CSS rules, no Python, no behaviour the suite exercises.)
- Branch harness `test-libraries-ui.js`: **91/91 passed** (was 85/85; +86–88 item 2: no header buttons, long-press enters selection with the right chat, tap opens / long-press does not; +89 item 1: 90px cap, inner scroll, button outside the list; +90–91 item 3: content floor, count never shrinks, list basis 140px, notebooks floor).
- Shared harness `~/workspace/test-notebooks-ui.js` against the branch file: **483/483 passed** (was 481/2 on the first full run — 416 and 457, both fixed as described in §18.4).
- Real Chromium probes (`/tmp/drawer-measure/`, pass 1 `*-fixed-*`, pass 2 `*-fixed2-*`): measurement (rows 44px, spill 60.92px, intersections above), pass-1 regression caught and fixed, pass-2 all green (AR + EN × 360/320, H 800/760/720) — see §18.1/§18.3 for the numbers.
- **Not verified (owed):** live phone check on the fresh preview — two notebook rows + inner scroll, long-press selection, no overlapping lines, on his device. Live verification runs once on the final build after this round.

## 19. Fix round — settings sheet clipped, libraries replies echo user typos (2026-12-08)

Mahmoud's feedback on the `c3d4cb4` build (two phone screenshots, ~16:25–16:29 EET): \"القائمة دي معظمها مش ظاهر محتاجه شغل منك\" (most of the settings menu isn't visible); \"انا كتبت النواقد والغريبة هو مصححهاش في الرد\" (he typed \"النواقد\" and the reply didn't correct it).

### 19.1 Settings sheet — root cause was a flex-shrink squeeze, same class as §18.3

Measured in real Chromium (AR 360, H=800) before the fix: every `.account-group` was clipped — Account **20px**, Appearance **18px**, General **7px**, Memory **23px** (scrollHeight − clientHeight) — and the card itself could NOT scroll at all (`scrollHeight == clientHeight == 800`, `scrollTop` stayed 0 after setting it to `scrollHeight`). In his screenshot the Workspace row is sliced mid-glyph, the Plan row is missing, the Theme row is missing entirely, and the About row is sliced mid-glyph. Root cause: `.account-sheet-card` is a column flex container exactly one viewport tall, and its content is taller than the viewport — so the card MUST overflow and scroll. But the `.account-group` cards carry `overflow: hidden`, which zeroes their automatic flex minimum size, so the column SHRANK them below their content instead of overflowing: the rows were clipped by the groups' own `overflow: hidden`, and the shrink absorbed the overflow so `overflow-y: auto` never had anything to scroll. Fix: `flex-shrink: 0` on the card's direct children (`.account-group`, `.account-group-label`, `.account-sheet-head`) — every section now holds its content height, the card overflows honestly and scrolls. Verified in Chromium after the fix (AR + EN × 360/320, H 800, plus AR 360 × H 700): **0px clipped in every group, card scrolls (scrollHeight 868–899 vs clientHeight 800/700), sign-out reachable by scrolling in every run, 0 overlaps, every row inside the viewport horizontally** — and the previously missing Theme row (Light/Dark toggle) is visible. Branch harness check 92 pins the rules (jsdom); the measured proof is the probe in `/tmp/settings-measure/` (`probe.js`, `{ar,en}{360,320}-h{800,700}.json/.png`).

### 19.2 Libraries replies echo user typos — deterministic strip + prompt rule, no word list

The reply header is model-generated, not a template (no server or client header prepends the question): the model opens its answer by restating the question as a title — \"بحثٌ شاملٌ (مقتصرٌ على الأدلة المرفقة) عن نواقد الإسلام/الأقوال في المسألة والشروحات والكتب\" — and copies the misspelling into its own headings (\"1. منهجية توثيق النواقد والمسائل\"). Two layers, both general:

- **Deterministic strip** — new `strip_question_restatement(answer, question)` in `problem1_rag/libraries/citations.py`, wired into all three answer paths (General in `rag.py`, Compare and Research in `research.py`, right after `renumber_lists`, before F-07 marking). A first line is a restatement when most of ITS tokens come from the question (stemmed, stopwords removed — the same tokenisation ranking uses): the reported title shares **8/11** tokens with its question, a genuine opening sentence shares **1/9**. Threshold **0.6** line-side ratio, minimum **4** line tokens (a short topic lead-in like \"نواقض الإسلام عشرة\" is content, never stripped), first non-empty line only, and a bare separator line under the title (`---`) goes with it. If stripping would leave the answer empty, the original is kept. Mandated section headings are exempt — Compare opens with \"موضوع المسألة\" and research themes with \"الموضوع: \<name\>\", both parsed by exact heading match downstream — so a first line that IS one of them stays even with the topic appended.
- **Prompt rule** — added to all three libraries system prompts (General, Compare, Research): \"إذا اختلف إملاء مصطلح في السؤال عن إملائه في الأدلة، فاستخدم إملاء الأدلة فهي المرجع؛ لا تنسخ أخطاء السؤال الإملائية في العناوين أو في المتن. ولا تعيد صياغة السؤال حرفيًا في بداية الإجابة — ابدأ بالإجابة نفسها.\" The evidence, not the question, is the spelling authority — the strip kills the echoing title, the rule is what keeps the model's own headings and body from copying the typo. The strip is token-based, never a word list: ANY question restated this way is stripped, whatever its topic.

Tests: 7 new unit tests in `test_libraries_citations.py` (the exact reported \"النواقد\" case, genuine-opening and short-lead controls, later-echo untouched, empty/degenerate, mandated-heading exemption, prompt-rule presence in all three prompts) + 1 integration test in `test_libraries_rag.py` (fake chat returns an echoing title; the returned payload has no title and keeps the cited body, and the system prompt sent to the chat carries the rule). No live LLM calls were run for this round — the LLM-side behaviour (the model following the prompt rule) is for live verification.

### 19.3 Verification

- Full pytest suite: **2239 passed, 14 skipped, 0 failed** (~25m00s) — 8 more passed than the drawer round, exactly the 8 new tests; the known `test_race_both_legs_run_concurrently` flake passed this run.
- Branch harness `test-libraries-ui.js`: **92/92 passed** (was 91/91; +92 item 1: sheet sections never shrink, card scrolls).
- Shared harness `~/workspace/test-notebooks-ui.js` against the branch file: **483/483 passed** on a clean re-run (the first run under full-suite CPU load showed 482/1 — a load flake, not a code failure: no shared check touches the changed CSS, and the clean re-run is green).
- Real Chromium probes (`/tmp/settings-measure/`): before-fix measurement (clips 7–23px, card never scrolls) and after-fix all green (0px clipped, scrolls, sign-out reachable, 0 overlaps, AR + EN × 360/320, H 800/700) — see §19.1 for the numbers.
- **Not verified (owed):** live phone check on the fresh preview — settings sheet fully visible and scrolling, and a deliberately misspelled libraries question (e.g. \"النواقد\") answered with the correct spelling everywhere. Live verification runs once on the final build after this round.

## 20. Libraries as a separate mode — sixth mode in the slider (2026-12-08)

His request (~17:25 EET): "عايز المكتبات يكون وضع منفصل زي المدرس والمحادثة الحرة" — Libraries becomes a 6th mode in the mode slider, not a routing override; and his confirmation (~17:27 EET): "طبعا خيارات المكتبات مش هيكونوا ظاهرين غير وضع المكتبات" — the libraries options are visible ONLY in Libraries mode. This also settles the two old open questions: Libraries is separate now, not inside tutor/writing modes, and DeepThink is available in libraries mode.

### 20.1 What changed

- **Server registry** (`problem3_agent/modes.py`): `libraries` added to `MODES` — group `"search"`, icon `"book"`, pills `["deepthink", "search", "documents"]` (DeepThink enabled, same as tutor/free chat), placeholder "اسأل في المكتبات…"/"Ask the libraries…", 3 suggestions (pillars of prayer per school, compare views on a valid sale, research the nullifiers of Islam). `PILL_MODES` auto-includes it. The "5 listed modes" comments/docstrings became 6 listed + 9 legacy. `problem3_agent/app.py`: comments only — `get_mode` already resolves it, and `/agent/chat` never receives a libraries turn (the client diverts in `routeText`).
- **Client** (`web/index.html`): the "المكتبات" chip renders LAST in the slider (order free, documents, tutor, deep_research, writing, libraries). Entering libraries mode shows the libraries bar as that mode's composer controls (scope/mode/book selectors, details toggle); leaving hides the bar. The old composer toggle `#pill-libraries` and `libSetActive` are deleted entirely — the mode IS the toggle — and the `libActive` variable is deleted: it drifted out of sync with `currentMode` (openChat, startNewChat, notebook opens, and the server-echo sync all assign `currentMode` directly), so every read now uses `currentMode === "libraries"` and `routeText` branches on the per-message mode, so a resumed libraries send stays on the libraries path even if the user switched modes mid-flight. The three-way source selector stays hidden in libraries mode (`effectiveSourceFor("libraries")` returns `"model"`, same precedent as Documents/deep_research). DeepThink is available in libraries mode (`pillsAllowed`/`searchAllowed` include `"libraries"`). Libraries chats carry the libraries mode badge/filter: `sendChat` stamps user messages with `mode: currentMode`, `sendLibraries` stamps replies with `threadMode`, `chatModeOf` derives the thread badge from the first message's mode, and the history filter builds its options from `allModes()` automatically. One-time migration: a stored `documind-libraries: "on"` restores into libraries mode and writes `documind-last-mode: "libraries"`, then removes the old key (mirrors the old Documents-pill migration pattern). The live-voice loop is unaffected — it calls `askAgentChat` with mode `"voice"` directly, never `routeText`. `askTutorChat` has no callers, so the mode parameter is moot there. Retrieval/grounding behaviour is unchanged — mode plumbing only.
- **Honest limitation:** the libraries endpoints take no deepthink flag (`deepthink` appears nowhere in `problem1_rag`), so the DeepThink pill showing in libraries mode does not change the libraries answer — server-side reasoning for libraries turns was not built in this round; it is a feature, not plumbing.
- **Tests:** `test_modes.py`, `test_fix92_server.py`, `test_documents_pill.py` updated from 5 to 6 listed modes (KEPT_IDS += `"libraries"`, len 5→6, pill sets += `"libraries"`). Branch harness `test-libraries-ui.js`: fake `/agent/modes` now returns the full 6-mode server shape; all `pill-libraries` clicks replaced with mode-chip clicks (`enterLibraries()`/`enterFree()` helpers); check 1 (chip renders, 6 in order), 4–5 (chip active/aria-current), 6 (source selector hidden), 10 REVERSED (DeepThink VISIBLE in libraries mode), 36/50 (mode switch off/on, details state survives), 40/48/49 (seed `documind-last-mode: libraries`), 57–58, 65–75, 76–77, 84, 78 comment; new checks 93–99: bar visible ONLY in libraries mode (hidden in tutor/writing/documents/free), picks survive leaving and re-entering, pill gates (`pillEnabled("libraries","deepthink"/"search")` true, `getModes()` 6), a libraries send stamps thread mode `"libraries"` (badge + filter), old-toggle migration restores libraries mode and removes the old key, source selector hides but DeepThink stays visible in libraries mode. Shared harness `~/workspace/test-notebooks-ui.js`: fake modes + libraries entry, checks 106 (exactly 6 in order), 108 (6 placeholders differ), 333 (filter all + 6 modes), 437 (exactly 6 unique chips), 447 (`pillEnabled("libraries","deepthink")` true, fallback entry pinned).

### 20.2 Verification

- Full pytest suite: **2240 passed, 14 skipped, 0 failed** (~22m25s) — 1 more passed than the settings + typo round (2239), exactly the one new parametrized mode case from the 6-mode registry; the known `test_race_both_legs_run_concurrently` flake passed this run.
- Targeted server-mode tests (`test_modes.py`, `test_fix92_server.py`, `test_documents_pill.py`): **88 passed** in 2:43.
- Branch harness `test-libraries-ui.js`: **98/98 passed** (was 92/92; +93–99). One check failed on first run and was fixed in the CHECK, not the code: check 96 sent a libraries message into a free thread seeded by the drawer checks — the badge correctly stayed "free" (§96: badge = mode the thread was created in). The check now starts a fresh thread first.
- Shared harness `~/workspace/test-notebooks-ui.js` against the branch file: **483/483 passed**.
- Real Chromium probes (`/tmp/libmode-measure/`, `libmode-probe.js`, `{ar,en}{360,320}-libmode-h800.json/.png`): **all 4 runs green** — 6 chips in order, libraries last, free active initially; initial: bar hidden, source selector visible, DeepThink visible, no horizontal overflow (scrollWidth == viewport); libraries mode: bar visible, source selector hidden, DeepThink visible, placeholder "اسأل في المكتبات…", every bar option inside the viewport (expanded details included); bar hidden in tutor/writing/documents/free; history filter offers all + 6 modes incl. libraries; a libraries send renders the fake answer with `[L1]` citation + sources card and stamps thread mode `"libraries"` (user message mode `"libraries"`).
- **Not verified (owed):** live phone check on the fresh preview — 6-chip slider, bar only in libraries mode, DeepThink visible there, libraries history filter. Live verification runs once on the final build.

## 21. DeepThink in libraries mode — reasoning over retrieved evidence (2026-12-08)

His approval (~18:49 EET): "ماشي اعمله". This resolves the §20.1 honest limitation — the DeepThink pill showing in libraries mode no longer half-keeps its promise: the flag now rides on libraries turns and changes the answer path (reasoning model over the retrieved evidence), with the thinking trace rendered and honest failure notes when reasoning does not answer.

### 21.1 What changed

- **Server — new `problem1_rag/libraries/reasoning.py` (702 lines):** the libraries-side reasoning helper, built on `shared_llm` + `problem1_rag.llm.resolve_llm_chain()`; imports NOTHING from `problem3_agent` (the agent pulls in langgraph and main.py lazy-loads it — a top-level import here would defeat that lazy load). Single-call-through-reasoning: the generation call itself goes through the reasoning model, its thinking is split out, and the cleaned answer flows through the existing §108 guards unchanged — no separate reasoning pre-pass (would cost a second LLM call inside the 45 s turn budget and risk the model re-stating uncited reasoning as cited fact). Ported helpers from the agent (`_split_thinking`, `_strip_reasoning_overlap`, `_sanitize_thinking`, token normalisation), adapted to free-text Arabic answers. Effort: `low` = off, `medium` = reasoning call + concise instruction, `high` = full reasoning call (default), `ultra` = same call as `high` in v1 (the free path's ultra-only rewrite/verification passes are out of scope). Budget: reasoning `max_tokens = 4096`; `timeout_s = min(20.0, max(2.0, remaining - 15.0))` against the turn deadline, reserving 15 s for generation + guards; `remaining <= 17 s` → reasoning skipped, plain generation runs, status `reasoning_failed`. The reasoning model gets `_ANSWER_DIRECTLY_INSTRUCTION` appended to the system message (plus `_MEDIUM_CONCISE_INSTRUCTION` for medium) — the live-proven fix-round-7 pattern; the fallback chain gets only `_THINK_INSTRUCTION`. Attempt 1: the NVIDIA reasoning entry via `shared_llm.call_provider(..., capture_reasoning=True)`; attempt 2 (any failure, or no NVIDIA key): the default p1 chain with the think instruction, so the trace can still fill from `<think>` tags. Raises only when both fail.
- **Server — wired into all three paths:** General (`problem1_rag/libraries/rag.py`), Compare + Research (`problem1_rag/libraries/research.py`) — each takes `deepthink` / `deepthink_effort` / `reasoning_chat` (injected seam) and returns `thinking` / `deepthink_status` / `deepthink_effort`. The honesty note (`append_deepthink_note`) goes LAST, after every guard and note, so it is never mistaken for answer content and never passes through citation verification or F-07 marking; research parses themes BEFORE the note so it cannot land inside the last theme's text. Abstention never calls reasoning (the LLM is never asked to guess); Compare single-source never calls reasoning; research query expansion stays plain chat (reasoning runs once, for the synthesis only); the citation-repair retry stays plain chat.
- **Server — request/response contract:** `problem1_rag/libraries/router.py` — `CompareRequest`/`ResearchRequest` gain `deepthink: bool = false`, `deepthink_effort: str | None = None`; `CompareResponse`/`ResearchResponse` gain `thinking: str | None`, `deepthink_status: str | None`, `deepthink_effort: str | None`; unknown effort → 400 (never a silent default). `problem1_rag/app.py` — `AskRequest` gains the same two fields; the libraries branch validates the effort (400 on unknown) and returns the three fields top-level; the fields are ignored for every other scope. Contract: request `deepthink: bool = false`, `deepthink_effort: "low"|"medium"|"high"|"ultra"` (absent → `high`; `low` = off); response top-level `thinking: string | null`, `deepthink_status: "ok"|"no_thinking"|"reasoning_failed"|null`, `deepthink_effort: string | null`. `deepthink_effort` is echoed when used, null when not requested / `low` / early-return, but IS set on generation-failed returns when reasoning was attempted. `ask_stream` libraries-scope allowlist untouched (out of scope).
- **Client (`web/index.html`, `sendLibraries` only):** computes `deepthinkSent = pillDeepthink && pillEnabled(threadMode, "deepthink")` (the resumed-send mode, `threadMode`, gates it — not the mode the user happens to be looking at now), adds `body.deepthink = true; body.deepthink_effort = pillEffort` to all three bodies when on, and passes top-level `thinking` / `deepthinkEffort` / `deepthinkNote` to `addChatMsg`. Compare also gates the note on `!d.single_source`; General gates it on `!d.abstained && !d.insufficient_evidence` (abstention is not a DeepThink failure). When the server reports a status but no note, the client adds no generic note — the server's own note is already appended to the answer text. The old "pill shows but does nothing" comment in `applyModeUI` is rewritten.
- **Tests:** new `problem1_rag/tests/test_libraries_reasoning.py` (23 tests); extensions in `test_libraries_rag.py` (+6, unlisted topic: fasting while travelling), `test_libraries_compare.py` (+3), `test_libraries_research.py` (+3, unlisted topic: zakat on gold), `test_libraries_phase6_router.py` (+5), `test_libraries_qa_scope.py` (+4). Branch harness `test-libraries-ui.js`: mocks echo the fields, new checks 99–104 (ON → fields sent on all three bodies; OFF → absent; thinking renders `<details class="thinking">` with effort label; `reasoning_failed` → server note exactly once; abstained + DeepThink ON → no note; no-status → generic backstop once).

### 21.2 Verification

- Full pytest suite: **2284 passed, 14 skipped, 0 failed** (23m57s) — 44 more passed than the libraries-as-mode round (2240), exactly the 44 new/extension tests (23 + 21). The known `test_race_both_legs_run_concurrently` flake did not occur this run.
- Targeted libraries tests (14 non-live files): **241 passed**. Note: the server agent reported "249 across all 15 non-live files" — that count does not reproduce (241 collected and run across the 14 non-live files; the 15th file is the live smoke file with 4 tests, skipped without keys). Everything passes; the discrepancy is in the agent's count, not the code.
- Branch harness `test-libraries-ui.js`: **104/104 passed** (was 98/98; +99–104).
- Shared harness `~/workspace/test-notebooks-ui.js` against the branch file: **483/483 passed**. (First two runs of this round scored 460/483 — both ran WITHOUT the path argument, so they tested the main working tree, which predates the drawer/select-all/scroll-button/§101 features; re-run with the branch path is green. No code or test was changed for this.)
- Secret scan of the full diff (tracked + untracked): clean — only `max_tokens` false positives and `"api_key": "fake-key"` in a test fixture.
- Latency, measured with instrumented fakes (no network, no LLM keys; `/tmp/dt_latency.py`): reasoning plumbing overhead with a fast fake reasoning call is **~2.3 ms median at turn level** (plain 1.3 ms vs fast-reasoning 3.6 ms, 5 runs each) and **0.32 ms per call** at the `generate_with_reasoning` seam (100 iterations). Skip rule: deadline +10 s → reasoning fake never called (0 calls), status `reasoning_failed`, honest note present, turn completes immediately. Budget: reasoning call sleeping the full 20 s cap against a 45 s deadline → turn total **20.00 s, inside the 45 s budget**, status `ok`, thinking present. Fallback (reasoning model down → plain chain): **1.6 ms**, status `reasoning_failed`, note present, thinking None. Timeout table: 45 s remaining → 20 s reasoning timeout; 30 s → 15 s; 20 s → 5 s; ≤17 s → skip; no deadline → 20 s cap.
- **Not verified (owed):** real-world NVIDIA reasoning-model round-trip latency cannot be measured here (no LLM keys in this environment) — the 20 s cap bounds it, but the actual added seconds per libraries turn on the live model are owed to live verification. The default reasoning path (real p1 chain) is likewise untested live — router/QA tests monkeypatch `problem1_rag.libraries.reasoning.generate_with_reasoning`. Live phone check on the fresh preview still owed (DeepThink ON in libraries mode: fields sent, thinking renders, failure note renders once).

### 21.3 Observations (not blockers)

- On a generation EXCEPTION with DeepThink requested, the turn returns `deepthink_status: "reasoning_failed"` and the effort, but the fallback answer text carries no appended DeepThink note (the note is only appended on the success path). The client shows no note either (status present → `deepthinkNote: null`). The answer shown is the honest generation-failed fallback, so nothing is misrepresented — the DeepThink-specific note is just absent in that corner.
- The real server never returns a `deepthink_note` field (the note lives appended to the answer/comparison/summary text); the client reads `d.deepthink_note` only as a forward-compatible hook, and the harness mock supplies it. Consistent, no duplication.

## 22. Combined round — coding mode (7th mode) + libraries retrieval fix (2026-12-08)

His instruction (~19:01 EET): "ابني كله في نفس الجولة" — both items in one round, one build, one push. His pick for coding (~19:00 EET): option 1, the in-app chat mode ("حاليا اول وضع"); the local agent that edits files on his PC is later, not this round. His model instruction (~19:02 EET): "تمام لو groq عنده مولدز قوية في ال code خليها لوضع الكود".

### 22.1 Coding mode — what changed

- **Server — registry (`problem3_agent/modes.py`):** `coding` is the seventh listed mode (free, documents, tutor, deep_research, writing, libraries, coding), group `create`, icon `code`, placeholder "اسأل عن الكود…"/"Ask about code…", three suggestions (explain a function, debug an error, review code), full pills (deepthink/search/documents). `PILL_MODES` includes it automatically.
- **Server — prompt (`problem3_agent/agent.py`, `_MODE_SYSTEM_PROMPTS["coding"]`):** explain / write / generate / debug (pasted error + code) / review / refactor / convert between languages; answer in the question's language; every code sample in a fenced block tagged with its language, complete and runnable unless a snippet was asked for; use the real function/file names from the provided library code; say what is missing when an error arrives without its code; never claim to have run the code or edited a file. The turn runs through `_node_free` like writing — no new route, no new endpoint.
- **Server — code files as sources:** the upload allowlist is now `.pdf` + `.txt` + 31 source-code extensions (`problem1_rag/pdf_loader.py`: `CODE_EXTENSIONS` — .py/.js/.jsx/.ts/.tsx/.java/.c/.h/.cpp/.cc/.cxx/.hpp/.go/.rs/.cs/.php/.rb/.swift/.kt/.kts/.scala/.sh/.sql/.html/.css/.scss/.json/.yaml/.yml/.toml — one set, defined once in the loader; `problem1_rag/app.py` imports it for `ALLOWED_UPLOAD_EXTENSIONS`). Non-PDF uploads decode as UTF-8 text exactly like .txt, so a binary renamed to .py fails with a clear message instead of indexing garbage. `doc_id` IS the filename, so the code filter is exact.
- **Server — long context WITHOUT dumping files (`_code_context_for` in `agent.py`):** a coding turn retrieves only the relevant chunks of the user's CODE files (hybrid dense + keyword via the existing `retrieval.retrieve`, relevance-gated at 0.12, top 5), fenced per file with its language, capped at 12,000 chars total. Pasted code rides in the message itself — the user's own selection. Fail-open by design: anonymous turns, no code files, nothing relevant, or any lookup error all return None and the turn answers from the pasted code alone — a code answer never becomes a 500 because the context lookup failed. The context is appended to the system prompt like document context, with a trace step naming the files.
- **Server — model routing (Groq code models, verified live):** no new model names are hardcoded — the chain already starts with Groq's verified code flagship `qwen/qwen3.8-27b` (Preview, 131K context, max output 16,384, LiveCodeBench v6 90.3%) and fails over to `openai/gpt-oss-120b` (Production, 131K context, max output 65,536, SWE-Bench Verified 62.4%), then NVIDIA → Gemini → OpenAI. Verified live twice on the Groq docs (2026-12-08 ~19:02 and ~19:37 EET, crawled 17:35–17:36 UTC): both models still available, no deprecation or shutdown since the first check, no newer free-tier code model (MiniMax M2.7/M2.5, Qwen3-VL-32B, Muse Spark are Enterprise-only; Kimi K2 shut down 2026-04-15). The binding constraint is Groq's free-tier **8K tokens/min** cap — identical per model, so failing over from Qwen to GPT-OSS does NOT escape it, and the 131K context window is not the constraint. Hence the routing rule (`_coding_prefers_gemini`, threshold 4,000 estimated prompt tokens ≈ chars/4): a coding prompt past the budget excludes both Groq providers for that call (`exclude` unions with the §98 stickiness exclusion) and generates on Gemini (1M context) instead; the language retry inherits the same routing. DeepThink in coding mode already works through the existing reasoning path (NVIDIA reasoning model — untouched by the Groq exclusion).
- **Client (`web/index.html`):** `MODE_FALLBACK` gains the coding entry (same placeholder/suggestions); `#chat-file` accept list gains the code extensions; `pillsAllowed`/`searchAllowed` hardcoded 6-mode lists gain `coding` — the harness caught this live: without it the DeepThink and Search pills hid in coding mode even though the server allows them. **Highlighting:** highlight.js 11.11.1 common bundle vendored same-origin at `web/highlight.min.js` (127,496 B — Python/JS/TS/Java/C/C++/Go/Rust all present, verified; served inside the CSP `script-src 'self'`, no CDN, no new hosts). `codeBlockHtml` highlights when hljs knows the fence's language and falls back to the old plain escaped text otherwise (unknown languages never auto-detect — a wrong guess is worse than plain text); the copy button still carries the RAW code, never highlighted markup. Theme-aware token colours are defined in the app's own CSS (one palette, dark overrides under `html[data-theme="dark"]`) — no vendored theme file. Pasted code in user bubbles renders through new `renderUserText`: fences become the same code blocks, everything else is byte-identical to the old `esc(text)`.
- **Tests:** new `problem3_agent/tests/test_coding_mode.py` (26 tests: registry; 6 unlisted coding tasks across Python/JS/Go/Rust/Java/C++ — explain/debug/review/generate/convert/refactor — each asserting the coding system prompt and the mode badge; code-context selection/gate/cap/fail-open; token estimate + threshold boundary; short turn stays on the Groq chain vs long pasted file excludes both Groq providers; signed-in turn sees its library file in the system prompt) and new `problem1_rag/tests/test_code_upload.py` (8 tests: extension coverage, UTF-8 decode, binary-renamed-to-.py rejected, .exe still rejected with nothing saved, three code files upload + index, an uploaded file answers from itself, long code file chunks). Existing 6→7 updates: `test_modes.py` (KEPT_IDS, PILL_MODES, pill gates, 7-listed), `test_fix92_server.py`, `test_documents_pill.py`, `test_problem1.py` (new rejection message). Branch harness `test-libraries-ui.js`: check 1 rewritten to 7 modes (coding last), check 95's `getModes().length` 6→7, `/agent/modes` mock gains coding, `/agent/chat` mock answers coding turns with a fenced reply, highlight.js evaluated into the jsdom window (jsdom never loads external `<script src>`), new checks 105–112 (chip last, placeholder + DeepThink visible, send carries `mode=coding`, thread stamped coding + filter offers it, bot fence highlighted with copy button copying RAW code, user pasted fence renders as a block, unknown-language fence stays plain). Shared harness `~/workspace/test-notebooks-ui.js` checks 106/108/333/437 now accept either 6 (main) or 7 (branch) modes with the order pinned (the check-234 dual-value precedent) — the file lives outside the repo, so this change is not in the branch commit.

### 22.2 Libraries retrieval fix — what changed

- **Root cause (diagnosed 2026-12-08 ~18:53 EET, reproduced):** nothing extracted the topic — the raw sentence "قارن بين أقوال العلماء في شروط صحة البيع" went verbatim to both providers, the instruction words became search terms, and on-topic passages fell below the provider top 10 and were truncated. General failed identically (same 5 off-topic items); the abstention guard firing was correct, the retrieval was the failure.
- **New `problem1_rag/libraries/topic.py` — `extract_search_topic(question)`:** the libraries-side equivalent of §102's `_resolve_topic`, with one deliberate difference (documented in the module): `_resolve_topic` returns the full message when it names its own subject, because tutor prompts work on full questions — libraries cannot, because providers do keyword search. Structural scaffolding-pattern stripping, not a word list: leading frames anchored `^`, applied once in sequence (compare frame with optional scholar phrase, `ما…` question frames, imperatives, `هل`, English compare/what/explain frames), one conditional leading-preposition cleanup (only when a frame stripped — a bare topic starting with في keeps it), trailing request modifiers + punctuation, then a substantiveness test (stemmed content tokens minus a scaffold set built the §102 way). Returns the topic in normalised spelling; the fallback is the normalised full question — extraction failure degrades to exactly today's behaviour, never worse; `""` only for empty input. The original question is kept for prompts, coverage notes and payloads; only search + ranking + facet queries use the topic.
- **Wired into all three paths:** General (`rag.py` — base search, rank, reranker, facet, re-rank), Compare (`research.py` — base search, rank, facet, re-rank), Research (`research.py` — the expansion seed, rank, facet, re-rank). `_phrase_score` needed NO body change: it already scores its `query` argument verbatim, and threading the topic through as `query` fixes phrase, lexical, semantic, title/author and focus together; `rank_candidates` now documents that `query` must be the search topic. Observability: `"search_topic"` rides in all three `_base()` payloads, `CompareResponse`/`ResearchResponse`, and the `/qa/ask` libraries `libraries` block.
- **Compare limit 10 → 20** (`compare_from_libraries` only, `limit is None` → 20; an explicit caller limit is respected; General stays at 10 by design; `rank_top_k` stays 10 — the wider pool only widens what the ranker chooses from).
- **The optional topicality gate was NOT built** (design-worker verdict, adopted): as specified it is provably useless — the reported failure's top passage contains 2 of the 3 topic tokens, so the gate would have passed the exact failure it is meant to catch; the all-tokens and phrase variants are uncalibrated and risk false abstentions. Deferred design: ship the fix + `search_topic` observability, measure top-1 topic-token coverage over real traffic, then calibrate a gate with the false-abstention rate measured, not guessed.
- **Tests:** new `problem1_rag/tests/test_libraries_topic.py` (35 tests: the reported case + 12 unlisted imperative/English phrasings + bare topics + degenerate fallbacks + risk pins — `شرح البخاري` unchanged, relative `ما` survives, two-topic compares, negation — + the pinned madhhab-clause limitation); mode-level tests in `test_libraries_compare.py` (+3: reported question searches the topic at limit 20 with on-topic evidence, explicit limit=5 respected, bare topic unchanged), `test_libraries_rag.py` (+2: topic searched at limit 10, no widening regression), `test_libraries_research.py` (+2: `queries_used[0]` is the topic), `test_libraries_ranking.py` (+1: same candidates score phrase 0.5 on the topic and 0.0 on the full question). Two existing tests were updated to the intended behaviour change, not weakened: `test_research_returns_spec_shape` now expects the normalised seed in `queries_used[0]` (and asserts `search_topic`); `test_research_facet_expansion_runs_and_coverage_note_names_missing` now expects ≥2 searches (base expansion dedupes from 2 identical queries to 1, plus the facet search) — the facet itself still runs and the coverage note still names the missing schools.

### 22.3 Verification

- Full pytest suite: **2348 passed, 14 skipped, 0 failed** (22m59s) — 64 more passed than the DeepThink round (2284), exactly the new/extension tests in this round. (First full run scored 2346/14 with 2 failures — both were the research tests updated in §22.2, not code bugs; re-run green. The known `test_race_both_legs_run_concurrently` flake did not occur. Note: a plain `exec` full-suite run was SIGTERM-killed at ~18 min with no output — twice — so both full runs in this round used the detached `setsid nohup … > /tmp/fullsuite*.log` pattern with a wait loop; the log holds the counts.)
- Targeted sets, all green: the 9 directly affected files **197 passed**; all libraries tests **170 passed**; branch-adjacent mode/upload/topic sets re-run after the fixes.
- Branch harness `test-libraries-ui.js`: **112/112 passed** (was 104/104; check 1 rewritten + 105–112 new). Two real catches during the run: the client `pillsAllowed`/`searchAllowed` lists missing `coding` (DeepThink/Search pills hid in coding mode — fixed in the client, not the test) and the harness's own copy-button assertion picking the user's fence instead of the bot reply's (fixed in the test).
- Shared harness `~/workspace/test-notebooks-ui.js` against the branch file: **483/483 passed**.
- Secret scan of the full diff (tracked + untracked): clean — no key/secret/token material; the vendored `highlight.min.js` is a public library with no credentials.
- Groq models verified live (2026-12-08 ~19:37 EET, docs crawled 17:35–17:36 UTC): `qwen/qwen3.8-27b` still available in Preview (131K context, thinking + instruct, LiveCodeBench v6 90.3%, 30 RPM / 1,000 RPD / 8K TPM / 200K TPD), `openai/gpt-oss-120b` still available in Production (131K context, max output 65,536, SWE-Bench Verified 62.4%), `openai/gpt-oss-20b` also Production (second fallback); no deprecation/shutdown since the ~19:02 EET check; no newer free-tier code model (MiniMax/Qwen3-VL/Muse Spark are Enterprise-only). One docs inconsistency flagged: the models page shows 250K TPM / 1K RPM under "Developer Plan" while the rate-limits page shows 30 RPM / 8K TPM / 200K TPD — the latter matches the previously live-read free-tier limits and is treated as the free tier.
- **Not verified (owed):** live LLM behaviour of the coding system prompt and the Gemini-preference routing (no LLM keys in this environment — the routing is proven by fakes, the model choice by the live docs); live libraries retrieval on the reported question against the real providers (fakes prove the query formulation; the providers' live ranking is owed to live verification); real time-to-first-token / turn latency for coding turns. Live phone check on the fresh preview still owed (coding chip + highlighting + copy, code-file upload, the reported compare question answering on-topic).

## 23. Stage A fix round — libraries Python (items 1–3, 2026-12-09)

Fix worker for the live-verification failures on `f79524a` (2026-12-08 ~23:59 EET). Python only — no client, no push (coordinator pushes after all stages + full suite). Item 1's diagnosis (verified live by the diagnosis worker, `~/workspace/fixdiag/item1-retrieval.md`) proved the topic-extraction fix itself works: the live failure's source set is the pre-fix full-phrasing fingerprint in 14/14 live runs, so the verifier almost certainly tested a stale preview/tab; the real code bug found was the frontend pinning `limit: 10`, which silently defeated the "Compare limit 10 → 20" change.

### 23.1 Item 1 — Compare retrieval (P0)

- **Real bug:** `compare_from_libraries` raised the pool to 20 only when `limit is None`, but the frontend always sends an explicit `limit: 10` — the widening was dead code on real traffic. **Fix (`problem1_rag/libraries/research.py`):** `limit = 20` forced inside the function, the single source of truth no caller can regress; `CompareRequest.limit` is still accepted for API compatibility and documented as ignored in `router.py`. The frontend `limit: 10` removal is Stage C's job.
- **`search_topic` verified present and correct:** already in the `_base()` payload and in `CompareResponse`/`ResearchResponse`; new test asserts the providers receive exactly `"شروط صحه البيع"` and the payload carries it.
- **Tests:** new `test_libraries_fix_stage_a.py` — query-capture test with providers keyed on the exact query string (topic → on-topic set تلقيح الأفهام / شرح زاد المستقنع; full phrasing → the live failure's off-topic set موسوعة الإجماع / مناهج التحصيل / الحاوي الكبير / آداب طالب العلم), asserting the topic is what both providers receive, the retrieved set is the on-topic set, `groups ≥ 2`, `single_source` False; plus a forced-limit test with the exact UI shape (`limit=10` in → 20 at both providers). One existing test updated to the genuinely changed behaviour: `test_compare_explicit_limit_is_respected_not_forced_to_20` → `test_compare_explicit_limit_is_forced_to_20`.

### 23.2 Item 2 — Compare single-source

- **(a) Cross-provider dedupe (`ranking.py::_dedupe`, `schema.py`):** the same fatwa on Shamela and Turath formed two groups because the grouping key includes the library. Identical normalised text from a different provider now collapses to one result — but only with same-book evidence (same normalised title OR same page locator) and a distinctive passage (40+ chars): the first cut collapsed genuinely distinct sources (the agreement test's two books stating the same short sentence, and two books sharing the snippet "نص عام عن الفقه"), which the targeted run caught and the tightened rule fixes. The collapsed copy's citation is recorded on the survivor (`LibraryResult.merged_copies`), surfaced as `source_libraries` on the group and `merged_copies` on the passage (`router.py`: `SourceGroupOut`/`GroupPassageOut` gain the fields). Same-provider copies never collapse on text alone (different editions stay separate); the survivor is a `model_copy`, never a mutation of the caller's objects.
- **(b) Facet coverage by sourced positions (`rag.py::covered_madhhabs_by_position`, used in General/Compare/Research facet blocks):** a school counts as covered only when a passage attributes a position to it («عند الشافعية»، «قال الشافعي»، «مذهب الأحناف»، chained «قال الشافعية والأحناف») — a bare collective mention («من الشافعية والأحناف والمالكية والحنابلة») counts for none. The coverage NOTE still uses name-mention (`covered_madhhabs`): it reports what the evidence "mentions", and a mention is a mention.
- **(c) Guard rewrites the verdict (`research.py::_rewrite_single_source_verdict`):** when the post-generation guards fire, the comparison text itself is rewritten — marker «الخلاف الحقيقي: نعم» → «لا», «خلاف واضح» → «لا يوجد خلاف موثق» — and sections are re-parsed so the payload matches the text the reader sees. Previously only `disagreement_found` was downgraded to None while the reader still saw the verdict.
- **Tests:** same-fatwa collapse (ranking + end-to-end Compare → one group, `single_source=True`, no LLM call, `source_libraries` = both), short-sentence non-collapse, guard rewrite for both the single-source and the ungrounded-«نعم» branches, attribution-coverage unit tests, General facet firing on a collective mention.

### 23.3 Item 3 — Research numbering + coverage

- **(a) Renumbering (`citations.py`):** `_LIST_ITEM_RE` now matches the live formats — `1 - item` (spaces round the separator), `N:`, `N.item` (no space), `(N)`, `• N.` — while line-start dates (`2026-12-09`), times (`3:30`) and decimals (`12.5%`) are still never renumbered (the text after the separator must start with whitespace or a non-digit). Numbering restarts at 1 per theme (theme heading resets explicitly, on top of the generic any-non-list-line rule). The list-item shape is now shared: `research.py::_dedupe_repeated_lists` uses `citations.is_numbered_list_item` / `strip_list_number_prefix` instead of its own regexes.
- **(b) Facet without the universality cue + evidence extension (`research.py`):** the research facet now fires on partial school structure in the evidence itself (≥1 school sourced by position, ≥1 missing) — no «كل مذهب» cue required. Zero schools covered means no school structure, so no facet query is spent there; instead `_extend_evidence_for_missing_schools` pulls the best-ranked school-mentioning passages from below the evidence cut into the evidence set (max +4) — the all-schools fatwa ranked 13th now reaches the LLM.
- **(c) Count-vs-list reconciliation (`citations.py::_reconcile_counts`, wired into research post-processing after dedupe + renumber, before marking):** the count claim in the prose line (or theme heading) directly above a list is rewritten to the shown count when it states more — digits stay digits (same numeral system), words stay words, noun form follows the number (dual / plural 3–10 / singular accusative 11+). A claim the list supports is never touched.
- **(d) No duplicated payload (`research.py::_split_lead_and_themes`):** `summary` now carries only the lead prose (before the first «الموضوع:» line) plus the notes (stripped/uncited/partial-failure/DeepThink); theme bodies live ONLY in `themes`. Notes no longer land inside the last theme's text either. No-theme-heading summaries become one untitled theme with the summary holding only the notes (possibly "").
- **Tests:** renumbering in all live formats + per-theme restart (the mocked Hanafi 8–11 / Maliki 12–18 repro) + date/time protection; bare-topic facet firing and no-fire without school structure; below-cut fatwa pulled into evidence; count reconciliation (digits, words, «عدد …» form, supported claims untouched) end-to-end; no-duplication (no theme body is a substring of summary; lead prose preserved).
- **Existing tests updated to genuinely changed behaviour (not weakened):** `test_grouping_and_bibliography_traceability` and `test_no_comprehensive_coverage_claim` (generated text now read from themes), `test_research_theme_numbering_restarts_and_no_relist` (assertions moved to joined theme bodies / second theme text).

### 23.4 Verification (targeted only — full suite is the coordinator's)

- New file `problem1_rag/tests/test_libraries_fix_stage_a.py`: **22 tests, all passing**.
- All libraries tests (`test_libraries_*.py` + `test_library_view.py`): **309 passed, 4 skipped** (live smoke, gated).
- Deliberately left out: the frontend `limit: 10` removal (Stage C); the client render-both fix for research (Stage C — the payload is now non-duplicative, the client still needs to render themes when `summary` is empty); applying count reconciliation to Compare (same helper, one line each — left for a follow-up round to keep this stage's blast radius on research, where the failure was reported); a per-school facet for General without the cue (General keeps its universality gate — only its coverage computation changed to sourced positions); live verification of any of this (no keys / no live browser in this stage — owed to the coordinator's live verification on the fresh preview, which must capture `search_topic` from the `/libraries/compare` response to settle the stale-build question from item 1).

## 24. Stage B fix round — DeepThink (items 1–5, 2026-12-09)

Fix worker for the live-verification DeepThink failures on `f79524a` (2026-12-08 ~23:59 EET): intermittent in coding mode ("Thinking deeply…" but no thinking block, "DeepThink was on, but the server returned no reasoning trace" / "التفكير العميق لم يعمل هذه المرة — نموذج الاستدلال لم يرد"), and the grounding rule leaking into the visible libraries thinking block. Python only — no client, no push (coordinator pushes after all stages + full suite). No rebase/reset; Stage A's files untouched. The coding route was NOT restructured — no coding-specific break exists in the plumbing (client sends deepthink for coding, server gates it on, `_node_free` runs the identical reasoning branch as writing, thinking survives in every happy-path repro); only the five mechanisms below were fixed. §106 budget rules kept (reasoning cap 4096, timeout `min(20, remaining−15)`, skip when `remaining ≤ 17 s`); grounding/abstention behaviour unchanged.

### 24.1 Item 1 — silent trace loss in the streaming parser (PRIMARY)

- **Root cause:** `shared_llm.parse_sse_line` checked `content` first and returned `("delta", content)`, silently discarding `reasoning_content` when one streaming delta carried BOTH. The turn then reported `no_thinking` with a real answer even though the reasoning model had reasoned. The bug exists ONLY on the streaming path — and the client always streams `/agent/chat` first, while libraries uses non-streaming `call_provider` (which reads both fields). That exactly matches the live pattern: libraries DeepThink works, agent coding DeepThink fails intermittently.
- **Fix (`shared_llm.py`):** `parse_sse_line` now returns a 3-tuple `(kind, content, reasoning)` — a delta carrying both keeps both (`("delta", content, reasoning)`); `stream_provider` accumulates reasoning from every delta that carries it, content or not. `run_chain`'s stream path needed no change (it never captures reasoning — fallback answers surface thinking via `<think>` tags, handled by `_split_thinking`).
- **Tests:** `test_parse_sse_line_delta_done_and_noise` / `test_parse_sse_line_reasoning_capture` updated to the new 3-tuple (intended behaviour genuinely changed — the old "content wins" assertion WAS the bug); new `test_stream_provider_combined_deltas_keep_reasoning`; new end-to-end `test_coding_deepthink_stream_combined_deltas_yields_ok` in `problem3_agent/tests/test_fix_stage_b_deepthink.py` — a coding DeepThink turn over `/agent/chat/stream` whose reasoning arrives ONLY in combined deltas must yield `deepthink_status == "ok"` with non-empty thinking. Both key tests verified red pre-fix (parser restored to old behaviour: both fail) and green post-fix.

### 24.2 Item 2 — transient reasoning failure: one bounded retry + no re-try of the failed provider

- **Fix (`problem3_agent/llm.py::chat_with_reasoning`, `problem1_rag/libraries/reasoning.py::chat_with_reasoning`):** one bounded retry of the reasoning attempt for transient failures only (429 / 5xx / timeout — new `shared_llm.is_transient_llm_error`, which works on the raw httpx error AND on `call_provider`'s `RuntimeError` wrapper). Deterministic failures (400 / auth / empty reply) and OTPM 429s are never retried (the 60 s window cannot clear inside the request — §88 fails those over at once). On the streaming path a retry is allowed only while nothing was emitted yet (a retry after emitted deltas would re-emit the prefix — the `run_chain` stream rule). The retry's timeout is bounded by the deadline when one is set (libraries: skipped entirely when ≤ 2 s remain), and it never re-pays the throttle wait. When the attempt ultimately fails, the just-failed provider is excluded from the fallback walk (agent: merged into the caller's `exclude`; libraries: new `exclude` parameter threaded through p1 `llm.chat` into `run_chain`, which already supported it — no positional callers exist, all `per_model_throttle` uses are keyword). The failure cause is recorded: agent `llm.last_reasoning_failure` (same module-global pattern as `_last_provider`), read into the `_node_free` trace step (`deepthink_fallback` now names the cause; the last-resort branch traces BOTH the reasoning cause and the fallback failure); libraries logs the cause + retry in `logger.info`.
- **Tests:** new agent tests — retry-then-succeed, twice-fails-then-fallback-excludes-NVIDIA, deterministic-not-retried, OTPM-not-retried, stream-retry-before-emit, stream-no-retry-after-emit, classifier unit tests; new libraries tests — same four cases plus retry-skipped-when-no-time and the p1 `chat(exclude=…)` threading test. **Two existing tests updated to genuinely changed behaviour (not weakened):** `test_chat_with_reasoning_fallback_honours_exclude` (fallback walk now goes straight to gemini — the old `tried == ["nvidia", "gemini"]` was the exact double-call removed) and `test_chat_with_reasoning_fallback_walk_bounded_by_reasoning_timeout` (walk now covers 3 providers at ~8/3 s each instead of 4 at 2 s; total still ~8 s).

### 24.3 Item 3 — early returns carry the deepthink trio

- **Fix (`problem3_agent/agent.py`):** new helper `_deepthink_not_attempted_fields(state)` returns the trio — status `"not_attempted"` when DeepThink was requested for the mode (never a fake `"ok"`), `None` when not requested; effort as requested (else `None`); `verified` False. The DeepThink gating in `_node_free` moved up before the first early return so all of them can use it. Trio added to: the three `needs_documents` reroutes (documents mode, `check_documents`, Documents pill — the live coding-mode case), the no-LLM return, the search-forced-failed return, the grounded return, the turn-timeout return, and the sibling helpers `_library_meta_reply` and `_free_learn_path_reply` (both answer a turn without attempting reasoning). The generic-exception return carries `"reasoning_failed"` when DeepThink was requested (the turn's LLM call failed, so DeepThink did not deliver), `None` otherwise. The client shows no generic note for a truthy status (`web/index.html:10821`), so a reroute the client continues elsewhere (`/qa/ask`) never wears one. `_mode_marker_reply` and `_node_simplify` deliberately left alone: their pills are `deepthink: False`, so DeepThink can never reach them.
- **Decision on `deepthink_note`: LEFT UNSENT — Stage C should remove the dead client read.** The server already appends the identical honest note into the reply text on every path where a message is displayed (agent §91 block, libraries `append_deepthink_note`), and the client renders `deepthinkNote` as a SEPARATE div below the message (`web/index.html:9840-9844`) — sending the field as well would show the note twice (the client's own comment at :10817-10820 says the note is already in the reply text). The reroute returns display no message at all, so the field would be unread there too.
- **Tests:** new — Documents-pill reroute, documents-mode reroute, `check_documents` reroute (all `not_attempted` + effort), and reroute-without-DeepThink (`None`/`None`/`False`).

### 24.4 Item 4 — grounding-rule leak in libraries thinking

- **Fix (`problem1_rag/libraries/reasoning.py`):** concept-level drop — `_thinking_unit_is_grounding_rule` drops a thinking sentence that restates the grounding/task rules as concepts: it names the evidence or the abstention (an anchor) and ≥ 70% of its content tokens are rule vocabulary (`_GROUNDING_RULE_CONCEPTS` — the rules as the prompts actually state them, in the verb forms the model restates with, e.g. أجب / أجيب / سأجيب). Token-set containment, not strings, so paraphrases and morphological variants are caught while genuine topic reasoning — which names the question's own words — stays well below the bar (the borderline coverage-abstention sentence scores 0.67 and survives). Plus a prompt line in `_ANSWER_DIRECTLY_INSTRUCTION` aiming the silent reasoning at the question and the evidence, never at the task rules (rides on every libraries reasoning call).
- **Tests:** new — English paraphrase dropped, Arabic near-verbatim with different morphology dropped, genuine-reasoning control survives untouched (exact equality), unit checks incl. the coverage-abstention borderline, prompt-line assertion (in the constant AND on the actual reasoning call). Both variant tests verified red with the concept check disabled and green with it.

### 24.5 Item 5 — narrowed echo reference on the free path

- **Fix (`problem3_agent/agent.py`):** `_sanitize_thinking`'s contract now matches its own docstring — an explicit `echo_ref` IS the whole reference; the system messages are no longer added on top of it (no `echo_ref` keeps the old all-messages behaviour). `_node_free._generate` now passes the DeepThink instruction only (answer-directly, plus medium-concise when it rode along) instead of the whole system message — the mode instruction / code rules no longer eat task reasoning ("explain the code") as an echo. The question, history, search results and document/code context stay out of the reference too (they are data, not instructions).
- **Tests:** new — task reasoning survives with the narrowed ref, an instruction echo is still dropped to `None`, and the no-`echo_ref` old behaviour is pinned.

### 24.6 Verification (targeted only — full suite is the coordinator's)

- New files: `problem3_agent/tests/test_fix_stage_b_deepthink.py` — **15 tests, all passing**; `problem1_rag/tests/test_libraries_fix_stage_b.py` — **11 tests, all passing**.
- Updated existing tests: `test_perf_streaming.py` (parse 3-tuple + 1 new combined-delta test, **17 passed**), `test_fix100_n13.py` (2 tests updated to the genuinely changed fallback behaviour, **8 passed**).
- Regression sets, all green: libraries reasoning/rag/compare/research + p1 config/guard/modes/platform (**55 + 106 passed**); agent streaming/perf/deepthink/tutor/documents/coding/free-router/server sets (**17 + 39 + 81 + 155 + 91 passed**).
- Deliberately left out: sending `deepthink_note` (see §24.3 — would duplicate the note; Stage C removes the dead read); `deepthink_note` on libraries responses (same duplication — the answer text already carries the note); the `_mode_marker_reply` / `_node_simplify` returns (DeepThink can never reach them); a retry sleep/backoff (the retry is immediate — the DeepThink budget is tight and the fallback walk is the real safety net); live verification of any of this (no keys / no live browser in this stage — owed to the coordinator's live verification on the fresh preview, which must re-run the exact live cases: coding DeepThink with the pill on, Documents pill + DeepThink on coding, and libraries DeepThink thinking-block inspection).

## 25. Stage C fix round — client (`web/index.html`, items 1–5, 2026-12-09)

Fix worker for the live-verification failures on `f79524a` (2026-12-08 ~23:59 EET). Client only — no server behaviour changed, no push (coordinator pushes after all stages + full suite). No rebase/reset; Stages A/B files untouched. Line numbers below are post-edit.

### 25.1 Item 1 — Compare limit pin removed

- **Fix (`sendLibraries`, compare branch):** the request body is now `{ question, source_scope }` — the `limit: 10` is gone, so Stage A's server-side force to 20 is no longer defeated. General (`/qa/ask`) carries no limit; Research carries only `max_searches`/`max_candidates` (server-capped, not the same defect) — both left alone.
- **Test:** harness 113 — the compare body carries no `limit` field.

### 25.2 Item 2 — Compare badge language + single-source admission

- **Badge follows the answer's language:** new `tLang(key, lang)` helper (next to `t()`); `libMessageHtml(lib, answerText)` now takes the answer text, detects its language with the existing `isArabicText`, and renders the disagreement badge in that language — an Arabic answer with the default English UI no longer wears the English "Whether the scholars disagree..." line. New `lib_single_source` strings (EN + AR).
- **Single-source wired:** `sendLibraries` passes `single_source: !!d.single_source` into `lib` (groups already carry Stage A's `source_libraries` / `merged_copies`); when it is true the badge is replaced by the single-source admission, never an "unknown" line.
- **Tests:** harness 21 updated to the intended behaviour (Arabic badge on the Arabic answer, English line absent); new 114 — single-source compare (mock group with `source_libraries: ["shamela", "turath"]`, `disagreement_found: null`) renders the Arabic admission and no English/Arabic "unknown" line.

### 25.3 Item 3 — Research/Compare render-both duplication

- **Fix:** new `libStripStructured(text, parts)` — removes each section/theme heading line and its verbatim body lines (blank-line tolerant) from the flat text, plus the orphaned `الخلاف الحقيقي: نعم/لا` marker line (the badge carries it). `sendLibraries` renders only the lead prose as the message text; sections/themes render below from `lib.sections`/`lib.themes`. An empty lead with structured parts renders no flat text (never the misleading `lib_empty` — the sections ARE the answer). With the Stage A research payload (summary already lead-only) the strip is a no-op; it is the real fix for Compare, whose `comparison` text still carries every section body, and the guard for a stale duplicative research payload.
- **Tests:** new mocks — `compareMode="dup"` / `researchMode="dup"` (flat text carrying every section/theme body); new 115/116 — each section/theme body appears exactly once in the log, lead prose kept.

### 25.4 Item 4 — DeepThink client bits

- **(a) Dead `deepthink_note` read removed:** the agent path (`askAgentChat`) no longer reads `d.deepthink_note` / `d.thinking_note` (nested included); the three libraries branches no longer read `d.deepthink_note`. The renderer div at `buildMessageNode` stays — it now only ever shows the generic backstop note.
- **(b) `not_attempted` suppresses the generic note:** all four sites now use "generic note only when the server reports NO `deepthink_status` at all" (`!dtStatus`, with the nested `free_chat` fallback on the agent path). Any truthy status — `ok`, `reasoning_failed`/`no_thinking` (note already in the reply text), `not_attempted` (reasoning never attempted on that reroute) — suppresses it. Note: the old code already suppressed the note for a truthy status on the agent path, so (b) is a preserved behaviour pinned by test, not a behaviour change; the substantive change in this item is (a).
- **Tests:** mocks updated to the real contract — the "failed" DeepThink note is appended INTO the answer/comparison/summary text while the `deepthink_note` field is still sent (proving the client ignores it); check 102 still asserts the note renders once with no generic note. New agent-path mocks (`agentDtMode`): 121 — `not_attempted` in coding mode renders no generic note; 122 — `reasoning_failed` renders the in-text note once, no separate note div. Check 104 (no status at all → generic note once) unchanged.

### 25.5 Item 5 — Edit-reload + Attach

- **(a) REQUIRED — resume modes:** `PENDING_RESUME_MODES` gains `"coding"` and `"writing"` — both are stateless single `askAgentChat` calls (routeText's generic prompt-mode branch), the same shape as free. `tutor`/`libraries` stay excluded (stateful). The `/tmp/fixdiag/repro.js` jsdom repro was gone (wiped during diagnosis); the fix was re-derived from the code (`routeText` branches, `resendChatMessage`/`resumePendingSend`).
- **(b) RECOMMENDED — streamed partial persisted:** new `persistStreamPartial(acc, threadId)` (wired into the shared `sseChatToken`, all three stream sites carry `acc.threadId`/`acc.mode`) writes the accumulated text throttled (≤1 write/s) as a bot message flagged `partial: true` — local-only, no server PUT; updated in place, never appended twice. New `dropStreamPartial(threadId)` removes trailing partials when superseded: inside `hideStreamBubble` (one place, every stream path — a delivery always follows a hide), in `resumePendingSend` before the resumed generation, and in `resendChatMessage` before a retry/edit-resend. `resumePendingSend`'s answered-check now ignores partials (`!m.partial`), so a persisted partial no longer blocks the resume. Rendered with a `partial` class + `chat_partial` note (EN + AR), never as a finished reply.
- **(c) LATENT — version counter persisted:** `_chatVersions` is restored at boot from `documind-chat-versions:<userId>` (capped at 200 entries) and saved on every `nextChatVersion`/`noteChatVersion`, so the first PUT after a reload resumes the count instead of restarting at 1 and being spuriously rejected (`kept_server`). `updated_at` sync behaviour untouched.
- **(d) ATTACH / .py upload:** new `CHAT_CODE_EXTS` — an exact copy of the server's `CODE_EXTENSIONS` from `problem1_rag/pdf_loader.py` (verified set-equal by script; the server set has 30 extensions, not 31 as the task stated) — plus `isCodeFile`, wired into the `#chat-file` change handler and into the send branch (`isDocFile(file) || isCodeFile(file)` → `/qa/upload`, which the gate alone would not have achieved: an accepted `.py` previously fell through to plain `routeText` with the file silently ignored). `chat_err_filetype` (EN + AR) now names code files.
- **Tests:** new 117 — resume modes include coding/writing, exclude tutor/libraries; 118a/b/c — `.py`/`.js` accepted at the attach gate, `.exe` rejected with the filetype error; 119 — version counter continues (1 → 2) across a rebuilt DOM seeded with the persisted key; 120 — partial persists marked-partial and renders with the partial note after a reload (rebuilt DOM from the stored thread keys), 120b — drop removes it from the stored thread.

### 25.6 Verification (targeted only — full suite is the coordinator's)

- `node --check` on the extracted inline script: clean.
- Branch harness `node test-libraries-ui.js`: **125 passed, 0 failed** (112 pre-existing + 13 new: 113, 114, 115, 116, 117, 118a/b/c, 119, 120/120b, 121, 122). The shared `~/workspace/test-notebooks-ui.js` was NOT run — it targets main, not this branch.
- Deliberately left out: a live-browser check (no live browser in this stage — owed to the coordinator's live verification on the fresh preview, which must re-run the exact live cases: Compare "قارن بين أقوال العلماء في شروط صحة البيع" with `search_topic` captured, single-source Compare badge, Research numbering/Hanbali/count, coding DeepThink, edit→reload, and a real `.py` upload + question about its code); a harness check driving a real `.py` file send end-to-end (the gate is covered; the upload path needs a `/qa/upload` mock the harness lacks); persisting partials for notebook-scoped streams beyond the shared token handler (covered by the same handler, untested in the harness).

## 26. Madhhab facet fix round — cue punctuation, thin coverage, «عند» facet query, Hanbali variant (2026-12-09, on main)

Reported failure (his live test on production): General answer to «ما هي أركان الصلاة حسب كل مذهب؟» gave Shafi'i (13) + Hanafi (8) lists from L2, but Maliki/Hanbali only «لم يرد في الأدلة المرفقة قائمة مفصلة». Live diagnosis proved the libraries DO hold complete lists (الزحيلي p.813 for Maliki, الزركشي p.3 and دليل الطالب pp.293–320 for Hanbali) — but NOT in the two passages first cited as proof: the p.92 Maliki/Hanbali fatwa lists DIFFERENCES in non-pillar rulings, not complete lists, and the p.7375 four-madhhab fatwa explicitly DECLINES to enumerate («سرد أركانها وواجباتها يحتاج إلى بحث لا يتسع مجال الفتوى... فليرجع إلى كتب الفقه»). (CORRECTED 2026-12-09 in the radical redesign: the original text claimed p.92/p.7375 held the content. The موسوعة p.246 passage cited here is a 16-item GENERAL enumeration with per-school notes spanning pp.246–249, not a Maliki list either.) The failure was in our code, in three places, and the fix needed two refinements before the acceptance test passed.

### 26.1 Bug 1 — cue detection breaks on attached punctuation

`asks_all_madhhabs` used `normalize_arabic(...).split()`; `normalize_arabic` turns trailing ؟ into ? but keeps it attached, so the token was "مذهب?" and the universality cue never fired — the facet expansion (and the deterministic coverage note) never ran for his exact question. Fix: new `normalize_words()` in `normalize.py` (punctuation-free word tokens; the docstring forbids `normalize_arabic(...).split()` for cue matching); `asks_all_madhhabs` uses it. Audit: every other word-set site uses `normalize_tokens` (regex findall — punctuation-safe by construction), so rag.py was the only vulnerable site.

### 26.2 Bug 2 — facet results never grounded the answer

Merged + re-ranked facet results stayed below the top-`max_evidence` window. Fix: one shared injection rule, `inject_missing_school_evidence(ranked, facet_results, *, max_evidence)` in `rag.py` — for each school needing evidence, the best-ranked facet passage attributing a position to it swaps into the window for the lowest-ranked window item that is not the sole carrier of another school's position (window never grows; top never moves; matched by normalised text, dedupe-proof). Applied in General and in Compare (same merge+re-rank flaw). Research keeps `_extend_evidence_for_missing_schools` (append form) with the same selection criterion.

### 26.3 Bug 2b — Hanbali plural variant misspelled

`_VARIANT_TO_MADHHAB` had «حنبله» (no alef) while the normalised form of «الحنابلة» is «حنابله» — `covered_madhhabs_by_position` NEVER saw a Hanbali position from an «عند الحنابلة» passage. Fix: «حنابله» added («حنبله» kept — it matches the rare «حنبلة» form). All other variants verified correct.

### 26.4 Two refinements the live evidence forced

The prescribed fix alone did NOT pass the acceptance test. (1) **Thin coverage trigger** — with Bug 2b fixed, the base top-5 already «covered» all four schools by position (a Maliki position in one imam-following fatwa, a Hanbali position in one concessions passage), so the facet never fired and the evidence was unchanged. New `schools_needing_evidence(items, *, min_passages=2)`: fewer than two attributing passages is thin, not coverage; used by the facet trigger and the injection decision in all three paths (Research's gate stays «≥1 school sourced»). (2) **Facet query form** — the old «full topic + bare school names» returned only passing mentions; the «عند» form (`facet_search_query` now builds topic-core minus scaffolding words + «عند» + missing schools, one query) surfaces the list-bearing passages live: «اركان الصلاه عند المالكيه الحنابله» → موسوعة p.246, p.92 (both providers), الزحيلي p.771 in the top 4. Known limitation: a school attributed by ≥2 passing mentions still reads as covered (the thin rule counts passages, not list-bearing).

### 26.5 Verification

- New `problem1_rag/tests/test_libraries_fix_stage_c.py`, **13 tests** (Bug 1 punctuation table incl. unlisted forms; Bug 2b Hanbali plural + chain; injection unit incl. sole-carrier protection + bare-mention noop; facet-query form + needing-count unit; General + Compare integration with mocked providers; Research extension verification for this question's shape + bare-mention discrimination). Discrimination proven in-process: without injection the facet passages stay out of the top-5; with the old cue the facet never runs; with the old variant map «عند الحنابلة» matches nothing.
- **Live end-to-end (fixed code, live providers, stub chat, 2 runs, stable):** the exact question now fires the facet (provider counts 20/20 = base 10 + facet 10) and the **p.92 Maliki/Hanbali fatwa lands in the evidence at L5**; evidence covers all four schools by position; no coverage note.
- Gates: full suite **2410 passed, 14 skipped, 0 failed** (22:52); branch harness **125/125**; shared harness **483/483** (clean re-run; an earlier concurrent run showed 482/1 — a load flake from running it beside the full suite, no client code changed in this round).
- Still owed: the live check of the exact question ON PRODUCTION (needs his Google sign-in — the app-level answer, with the real LLM, must now list Maliki + Hanbali pillars from L5/p.92); Vercel usage check first (75% of free Fluid Active CPU).

## 27. Stage D — radical rebuild: per-facet decomposition, list-aware coverage, evidence 15 (2026-12-09) — STAGE-3 VERDICT: ACCEPTANCE NOT MET, push HELD

Commit `8ef10ff` (21 files, +4557/−828), local main 1 ahead of origin/main `ce5816f`. **Nothing pushed, nothing deployed — held by his 13:09 EET gate ("قبل ما تبوش قولي").** New `problem1_rag/libraries/lists.py` (enumeration detection, attribution tiers, `list_score`) and `facets.py` (decomposition, per-facet search, `collect_facet_evidence`, reserved-slot assembly, continuation merge, scoped fallback). Fusion `0.60·base + 0.15·focus + 0.05·phrase + 0.04·title + 0.03·author + 0.03·metadata + 0.10·list`. Settings in all three paths: `max_evidence` 15, `max_evidence_chars` 24,000, `rank_top_k` 20, `list_boost_weight` 0.10, `facet_deadline_reserve_s` 25.0. The false p.7375 claim in §26 above is corrected (p.7375 DECLINES to enumerate; p.92 lists differences).

### 27.1 Gates (stage-3 re-run)

Full suite **2440 passed, 14 skipped, 0 failed in 23:43**; new `test_libraries_lists_facets.py` **30/30**; all `problem1_rag/tests` **1201 passed**; branch harness **125/125**; shared harness **483/483**. The code is green — the failure is in live behaviour, not in the test suite.

### 27.2 Live E2E (live providers, stub chat, `NO_PROXY=localhost,127.0.0.1`)

Ground truth below is from reading the full retrieved texts by hand, NOT from the payload's `list_status` — which is the defect. All paths ran 2.8–17.2 s, inside the 45 s deadline.

- **General, exact prayer question (14.4 s, 15 items, 23,018/24,000 chars, dropped 3, 5 searches):** payload claims all four schools complete. Real: Shafi'i 13 ✓ + Hanafi 8 ✓ (فتاوى الشبكة الإسلامية p.7440 L1, genuine); Maliki 14 ✓ **in evidence** (الزحيلي p.813 L8 — but the status cites L2, not L8); Hanbali ✗ — no genuine complete enumeration (no الزركشي p.3, no دليل الطالب); موسوعة p.246 alone, cut at item 6, not merged pp.246–249.
- **Research, same question (17.2 s, 15 items, dropped 2, 5 searches):** same picture. موسوعة p.251 merged 251–253 — the واجبات/أبعاض section, not the أركان list. `evidence_chars` reports 0 in the stub path (bug, §27.4).
- **Compare, Maliki vs Hanbali (10.6 s, 15 items, 22,715 chars, dropped 0, 4 searches):** payload claims Maliki complete (L1, 6) + Hanbali complete (L2, 6) + a third facet "اركان" complete (L4, 10). Real: none is a prayer-pillars list — L1 (الأساس p.573, 'awra) is prose fragments, L2 (tayammum fatwa p.11303) is a hadith narration split on commas, L4 (الزحيلي p.366) is a **wudu** list. Decomposition bug: "أركان" captured as a facet name.
- **Hajj unlisted (13.1 s):** Shafi'i ✓, Maliki ✓, Hanbali ✓ in substance (المسبوك p.227 holds the genuine 4-item list; status says 16, provisional — count/attribution wrong), Hanafi ✗ (L4's 12-item enum is about التحلل الأصغر/الأكبر).
- **بيع (2.9 s, 1 search, no facets) and non-list regression "ما حكم صلاة الجماعة؟" (2.8 s, 1 search, no facets): PASS** — both collapse to base behaviour correctly.
- **Wudu unlisted (8.0 s / 8.6 s re-run): run-to-run unstable** — first run Maliki `mentioned_only` despite genuine Maliki wudu lists in the evidence; re-run Maliki `complete` provisional. Shafi'i/Hanbali "complete, 5 items" both cite the 4-item consensus list (الموسوعة الفقهية الكويتية p.332), not school-specific complete lists.

### 27.3 Root cause (measured in `lists.py`)

L4 colon lists fire on any colon whose 150-char head shares one topic token followed by ≥3 comma-separated ≤8-word fragments; `_completeness` calls any ≥3-item split with no declared count "complete"; the topic gate passes on a single shared token; A1 "confirmed" fires on any "عند <school>" within 300 chars before the list head — so ONE bogus enum (الزحيلي p.206's 18-item "list", a hadith narration chopped at every comma) "confirms" both Maliki and Hanbali. The false "complete" then suppresses the rescue paths: `facets_needing_lists` sees the schools covered, so the scoped fallback never fires; `ends_mid_list` misses the p.246 cut (last item ends at char 1232 of 1348 — 116 chars of footnote tail, over the 20-char threshold), so the continuation merge never fetches pp.247–249. Budget side-effect: bogus enums trigger `keep_whole`, so two off-topic ~5.2k-char passages consume ~10.4k of the 24k budget and 3–4 items drop from the LLM context. The D2 measurement that "validated" list weight 0.10 was measured against this same detector.

### 27.4 Smaller bugs found live

Research `evidence_chars` is 0 in the no-LLM/stub path (assigned only after the `chat_available` check); Compare decomposition captures "أركان" as a facet; the موسوعة p.251 merge proves the continuation machinery works — it merged the wrong section because p.246's cut was never detected. **D4 flag (still needs his confirmation):** provisional attribution (A3) satisfies coverage — moot until detection is fixed, since the observed provisional attributions were mostly attached to false enums.

### 27.5 What remains

A design decision on enumeration detection (structural, not a tweak — e.g. "complete" only for ordinal/numbered runs or declared-count lists; topic gate on the most-specific head token; A1 window restricted to the list's own head; counts validated against the source's declared number), then a fresh live E2E. Then Mahmoud's review + go-ahead for the push of `8ef10ff`; live real-LLM check on production after deploy (needs his Google sign-in); Vercel usage check before any deploy (account at 75% Fluid Active CPU — not checked by this agent, no Vercel access).

## 28. Stage E — enumeration-detector fix round (2026-12-09) — detector fixed and green; acceptance PARTIALLY met (Maliki grounded everywhere, Hanbali only loosely via the general list; push HELD)

### 28.1 What changed (per rule)

1. **"complete" only for ordinal/numbered runs or declared-count lists** (exact match to the declared number); a bare comma-split (L4) is at most "partial". 2. **Topic gate on the most-specific head token**, plus the F7 rewrite: the head must also name the topic's enumeration noun, and the old item-token fallback is removed. 3. **A1 window = the list's own head** (the 300-char lookback is gone). 4. **Counts validated against the declared number** (exact equality). 5. **`ends_mid_list` is footnote-aware** — the موسوعة p.246 cut is now detected. 6. **Research `evidence_chars`** is computed from the evidence regardless of the stub path (same defect fixed in Compare's insufficient path); **Compare no longer captures "أركان"** (or any count noun) as a facet name. 7. **D4 kept:** provisional attribution satisfies coverage only when the enum itself is genuine.

Live hardening F1–F8: a ≥3-item floor in every branch (known cost: the genuine Hanafi 2 hajj pillars read partial); declaration patterns require the noun and attach to the NEAREST declaration; footnote markers are not list markers; span-stripping and terminator-splitting in `_split_items`; the over-count trim (a split overshooting the declared number is cut to the first `declared` items); feminine teens in `_NUMBER_WORDS`. Fresh-pass gate fixes: footnote-block rejection ("هامش" in the head), last-sentence enum-noun check, the subtype guard ("صلاة الجنازة" is not "الصلاة" — now also scanned over the passage's opening 200 chars, matched on the bare stem so "فصلاة الجنازة" is caught), the sentence-bound most-specific fallback, pronoun-suffixed count nouns ("أركانها"), prose-opener and relative-pronoun rejection, the section-number phantom ("٨ -" is not a declared count), the duplicate rule refined to single-word repeats only (the Shafi'i 18 and Hanbali 14 genuinely repeat "الطمأنينة فيه"), the `_refine_items` length guard ("تفتح واوه وتضم" no longer manufactures phantom items), and particle exclusions in the subtype guard ("لا"/"لم"/"لن"/"ما"/"ليس"/"إن"/"قد"/"سوف" are never governed nouns).

### 28.2 False positives now rejected

الزحيلي p.206 hadith narration (cited as complete Maliki AND Hanbali); tayammum fatwa p.11303 (complete Hanbali prayer list); الزحيلي p.366 wudu list (complete Maliki prayer list); the tayammum 4 at الموسوعة الكويتية p.112; the p.402 footnote bibliography (complete Hanafi); the funeral-prayer 6 at فتاوى p.12447 (complete Hanbali); the seven-bones discussion at شرح مختصر الخرقي p.15 (complete Hanbali); the hajj prose-6 back-reference (complete Shafi'i); the ابن تيمية p.333/p.602 opinions (complete Hanafi 3); the واجبات الحج 6 at الزحيلي p.2244 (complete Hanbali); the جواهر الدرر p.271 discussion (complete Hanafi 7); the "٨ -" section-number phantom (complete 8, confirmed Hanbali).

### 28.3 Verification

Full pytest suite **2497 passed, 14 skipped, 0 failed in 26:05** (log `~/workspace/stageE3_full_suite.log`); the four libraries test files **122 passed**; wider libraries tests **467 passed, 4 skipped**; branch harness **125 passed, 0 failed**; shared harness **483 passed, 0 failed**. New regression tests: 16, in `problem1_rag/tests/test_libraries_detector_fix.py` (57 tests total in the file).

### 28.4 Live E2E, third pass (2026-12-09 ~19:00–19:20 EET, live providers, stub chat; outputs `~/workspace/stageE_live3/*.json`)

Ground truth from reading the full retrieved texts by hand, NOT from the payload's `list_status`.

| Question | Path | Searches | Retrieved | Chars | Facet outcomes (payload) | Genuine? (by hand) |
|---|---|---|---|---|---|---|
| ما هي أركان الصلاة حسب كل مذهب؟ | General | 7 | 15 | 22,943 | Shafi'i complete, Hanafi partial, Maliki complete, Hanbali partial | Shafi'i 13 ✓ (فتاوى p.7440, retrieved twice); Maliki 14 ✓ (الزحيلي p.813); Hanafi 8 ✓ in evidence but in the Shafi'i pool (pool-routing artifact); Hanbali: scoped fallback ran, pool holds no genuine list — partial is honest |
| أركان الصلاة حسب كل مذهب | Research | 7 | 15 | 18,379 | Shafi'i complete, Hanafi partial, Maliki complete, Hanbali partial | Same as General; the p.402 bibliography correctly rejected; the genuine Hanbali 14 (المسبوك p.36) is in the Shafi'i pool |
| أركان الصلاة (bare) | Research | 1 | 15 | 21,484 | facets {} | Never decomposes — path-level gap, unchanged |
| قارن بين أركان الصلاة عند المالكية والحنابلة | Compare | 3 | 15 | 23,876 | both complete | Maliki via the genuine agreed-6 (الزحيلي p.815); Hanbali via the genuine general 9 (موسوعة p.246) — loosely, not Hanbali-specific; the funeral L6 is gone |
| ما هي أركان الحج عند المذاهب الأربعة؟ | General | 6 | 15 | 21,635 | Shafi'i complete, Hanafi partial, Maliki complete, Hanbali complete | Shafi'i 5 ✓ (المسبوك p.227) + jumhur 4 ✓ (p.181); Maliki 4 ✓ (p.13, p.2177, p.113); Hanbali 4 ✓ (p.2177); Hanafi 2 in evidence ×4 but <3 → partial by the F1 floor; NEW false positive: p.49 L2/3 (paragraph numbers ٤٧-٤٩ read as a list) |
| ما هي فرائض الوضوء عند المذاهب الأربعة؟ | General ×2 | 6 | 15 | 17,371 | Shafi'i complete, Hanafi partial, Maliki complete, Hanbali complete | Identical runs — stable. Consensus 4 ✓ (p.366) + agreed-4 ✓ (p.51); Maliki/Hanbali rest on the genuine general lists; Hanafi pool holds no enumeration (its 7 is only discussed, never enumerated) |
| ما هي شروط صحة البيع؟ | General | 1 | 15 | 17,690 | facets {} | Passes — collapses to base behaviour |
| ما حكم صلاة الجماعة؟ | General | 1 | 15 | 17,065 | facets {} | Regression passes — 1 search, no facets |

### 28.5 What is still NOT fixed

- **New false positive (this pass):** الموسوعة الكويتية p.49 L2/3 — paragraph numbers ٤٧-٤٩ mistaken for list markers; the genuine jumhur 4 + Hanafi 2 + Shafi'i 6 in the same passage are period-separated and never comma-split, so the detector certified the paragraph-number run instead.
- **Pool-routing artifact:** a genuine list retrieved by one facet's query is invisible to the other facets (Hanafi 8 + Hanbali 14 in the Shafi'i pool; the Hanafi 2 hajj list in the Maliki pool).
- **Tawaf-types L1** (p.589, "النوع الأول/الثاني/الثالث") still certifies as a complete Hanafi hajj list — the ordinal's governing noun "النوع" is not checked.
- Structural/contents numbering still scores in the global pool (ranking-only, facet None). Genuine bare lists read partial by rule 1. The F1 ≥3 floor blocks the genuine Hanafi 2 hajj pillars from ever certifying (measured live, four times). Research bare topic never decomposes. Facet-query "عند عند" doubling persists in Hajj/Wudu; Compare queries are redundant. The p.7440 passage is retrieved twice in General (L1 + L13).

## 29. Stage F — pool-routing fix round (2026-12-09) — ACCEPTANCE MET in General + Research (all four schools complete, confirmed, school-specific); push HELD

### 29.1 What changed (per fix)

1. **Cross-pool attribution** (`facets.py`, `_enum_info`): all enums in a passage are evaluated; the facet gets the best enum ATTRIBUTED TO IT (complete first, then most items) instead of the single first complete. The Hanbali 14 (second enum in p.36) and the Hanafi 8 (second enum in p.7440) are now surfaced.
2. **Passage-context topic gate** (`lists.py`): two-pass gating — strict first, then relaxed when a strict-passing enum in the same passage already established the topic (no chaining); identity by declared count only (the marker-only path was removed after the funeral Hanbali 6 counterexample); parent-subject guard over the last sentence AND the items (an L3's introducing clause sits past the head's colon).
3. **Structural numbering** (`lists.py`): numbered runs whose first marker exceeds 20 are dropped (`_MAX_LIST_NUMBER = 20`, tied to the detector's count vocabulary). p.49 now yields only the genuine jumhur-4.
4. **Citation preference** (`facets.py`, `facet_list_status`): a confirmed complete outranks a provisional complete as the facet's citation. Research Maliki now cites the confirmed p.813 14 instead of the provisional general 9.

### 29.2 False positives now rejected

الموسوعة الكويتية p.49 paragraph numbers ٤٧–٤٩ (the Stage E false positive — the passage now yields exactly one enum, the genuine jumhur-4 L3, complete, declared 4, items exactly ['الاحرام', 'الوقوف بعرفه', 'الطواف وهو طواف الزياره', 'السعي']); all Stage E false positives still rejected (see §28.2).

### 29.3 Verification

Full pytest suite **2506 passed, 14 skipped, 1 failed in 27:22** (log `~/workspace/stageF_full_suite2.log`) — the single failure is the known pre-existing wall-clock flake `test_race_both_legs_run_concurrently` (problem3_agent tutor-search race, 0.809s vs 0.8s; passed in run 1; problem3_agent untouched in this round; threshold NOT loosened). Run 1 (pre-citation-fix): **2505 passed, 14 skipped, 0 failed in 30:54** (log `~/workspace/stageF_full_suite.log`). The three libraries test files **95 passed**; wider libraries files **151 passed**; branch harness **125 passed, 0 failed**; shared harness **483 passed, 0 failed**. New regression tests: 10, in `problem1_rag/tests/test_libraries_routing_fix.py`.

### 29.4 Live E2E, final pass (2026-12-09 ~21:00 EET, live providers, stub chat; outputs `~/workspace/stageF_live/*.json`)

Ground truth from reading the full retrieved texts by hand, NOT from the payload's `list_status`.

| Question | Path | Searches | Retrieved | Chars | Facet outcomes (payload) | Genuine? (by hand) |
|---|---|---|---|---|---|---|
| ما هي أركان الصلاة حسب كل مذهب؟ | General | 5 | 15 | 23,766 | all four complete, confirmed (13/8/14/14) | All four school-specific ✓: Shafi'i 13 + Hanafi 8 (فتاوى p.7440 L1); Maliki 14 (الزحيلي p.813 L6); Hanbali 14 (المسبوك p.36 L9) — ACCEPTANCE MET |
| أركان الصلاة حسب كل مذهب | Research | 5 | 15 | 20,843 | all four complete, confirmed (13/8/14/14) | Same four lists ✓ (Maliki L7, Hanbali L9; texts identical to General's) — ACCEPTANCE MET; the citation fix moved Maliki from the provisional general 9 (L2) to the confirmed 14 |
| قارن بين أركان الصلاة عند المالكية والحنابلة | Compare | 3 | 15 | 22,883 | both complete, provisional (6/9) | Maliki via the genuine agreed-6 (الزحيلي p.815 L1); Hanbali via the genuine general 9 (موسوعة p.246 L4) — both genuine, neither school-specific; no school-specific list retrieved by Compare's 3 searches |
| ما هي أركان الحج عند المذاهب الأربعة؟ | General | 6 | 15 | 20,504 | Shafi'i complete confirmed 5; Hanafi partial confirmed 7; Maliki complete confirmed 4; Hanbali complete confirmed 4 | Shafi'i 5 ✓ (المسبوك p.227); Maliki 4 ✓ (حطيبة p.13); Hanbali 4 ✓ (الزحيلي p.2177); Hanafi 2 in evidence but <3 → partial (F1 floor); p.49 at L3, cited by no facet |
| ما هي فرائض الوضوء عند المذاهب الأربعة؟ | General ×2 | 6 | 15 | 15,552 | Shafi'i/Maliki/Hanbali complete provisional 4; Hanafi partial provisional 7 | Identical runs — stable. Consensus 4 ✓ (p.366); the completes rest on it, not on school-specific lists; Hanafi 7 only discussed (p.80), never enumerated |
| ما هي شروط صحة البيع؟ | General | 1 | 15 | 17,690 | facets {} | Passes — collapses to base behaviour |
| ما حكم صلاة الجماعة؟ | General | 1 | 15 | 17,065 | facets {} | Regression passes — 1 search, no facets |

### 29.5 What is still NOT fixed

- F1 ≥3 floor (genuine Hanafi 2 hajj pillars can never certify). Tawaf-types L1 still certifies as a complete Hanafi hajj list. Genuine bare lists read partial by rule 1. Facet-query "عند عند" doubling persists in Hajj/Wudu; Compare queries are redundant. The p.7440 passage is retrieved twice in General. Research bare topic never decomposes. Structural/contents numbering still scores in the global pool (ranking-only). The junk L3 in p.36 still detects and attributes provisionally to the retrieving facet. The wudu L4 partial passes the strict gate via head-window reach-back (pre-existing). Paragraph numbers starting at 1–20 in a fresh article could still certify.

## Appendix — Phase history

| Phase | Commit | What landed |
|---|---|---|
| 1 — Audit | `973356c` | Repository assessment, preservation rules, reusable pieces |
| 2–3 — Provider layer + unified search | `d6ece7d` | Shamela MCP + Turath REST adapters, unified `/libraries/search`, health, providers |
| 4–5 — Hybrid retrieval + grounded RAG | `3d5a502` | Arabic hybrid ranking, citation-grounded `/qa/ask`, edition awareness |
| 6 — Comparison + research | `c3df720` | `/libraries/compare`, `/libraries/research` |
| 7 — Frontend | `465e451` | Libraries pill/bar, provider indicators, citation/compare/research rendering |
| 8 — Testing + deployment (this report) | _(Phase 8 commit — see §8)_ | Full suite, harnesses, secret scan, this report, branch push, preview verification |
| Post-§106 merge | `68d61df` | Merged origin/libraries-shamela-turath (cf948fb, Vercel auto-merge of §106 main 7ce8edb) by merge, not rebase; Turath scope (3d0d183) preserved; full suite 2212 passed / 14 skipped, branch harness 41/41 |
| §107 — bar fix | _(this commit)_ | Libraries bar: lib selectors wrap at 360px (EN scope overflowed 88px, Turath fully off-screen); collapsible details (default collapsed, summary + chevron, persisted `documind-lib-details`); delegated click handling on `#libraries-bar`; dead-taps-on-visible-buttons NOT reproduced in jsdom (24/24, zero window errors) — live phone verification still owed; branch harness 51/51 |
| §108 — quality round | _(this commit)_ | Composer auto-growing textarea; one typing indicator per send (refcount); General/Comparison/Research quality — focus-score ranking, verbatim grounding, per-item citations, unified marking (server + JS mirror), single-source compare degradation, research facet expansion, per-section renumbering, theme dedupe, madhhab coverage notes; scroll button centered; expanded bar full-width selectors at ≤400px (real Chromium 360px measurement — clipping not reproduced, most likely a stale build on the phone); message actions (retry/edit on user bubbles; copy/regenerate/like/dislike/read-aloud/share on bot replies, votes local-only); full suite 2232 passed / 14 skipped, branch harness 75/75; live re-verification on the fresh preview still owed |
| Fix round (this commit) | _(this commit)_ | SVG action icons (uniform 1.8 stroke, 19px) + share button removed entirely; edit-resend delete bug fixed at the root — session PUTs now send `updated_at` (server `kept_server` guard was rejecting the trim) + never-silent resend rule with honest busy error and restore; scroll button in-flow inside the composer, directly above the writing row (chat + notebook); responsive audit in real Chromium (EN + AR, 320/360/480/768/1024, 1.25x) — 0 issues after fixes, incl. composer background skirt over the 16px strip below it; full suite 2232 passed / 14 skipped, branch harness 82/82; live phone check on the fresh preview still owed |
| Fix round 2 — button outside + compact composer (this commit) | _(this commit)_ | Scroll button moved back OUT of the composer card (child of new sticky `.composer-wrap`, absolute 8px above the card, centered, rides with the composer as it grows); composer compact at the root — `.composer #chat-input` overrides the global `textarea { min-height: 110px }` to 0, composer 217px → 92.2px empty at 360px (185px grown, 355–433px bar expanded); send button fully inside the viewport at 320/360, no page overflow (the half-clipped send button in his screenshot did not reproduce); branch harness 85/85 (59 rewritten, +83–85); full suite 2231 passed / 14 skipped / 1 failed (known wall-clock flake `test_race_both_legs_run_concurrently`, 0.91s vs 0.8s, zero Python changed in this round); live phone check on the fresh preview still owed |
| Drawer round — notebooks 2 rows, long-press selection, overlap fix (this commit) | _(this commit)_ | Notebooks list capped at 90px = exactly 2 rows (44px each + 2px gap), inner scroll, "+ دفتر جديد" stays below the list; Restore + Select buttons removed, selection only by ~500ms long-press (release click swallowed by a module-level flag, not a timestamp guard); overlap root cause found by measurement — flex-shrink spill of `.recent-chats` over the footer (count spilled 60.92px) — fixed by removing its `min-height: 0` + `flex-shrink: 0` on the count, with two companion fixes after the probe caught a regression (`.recent-list` definite `1 1 140px` basis; `.notebooks` keeps its content floor); pass-2 Chromium probe all green (AR + EN × 360/320, H 800/760/720: 2 rows visible, headers +161px, all overlaps 0px, sidebar 0px scroll at H=800); branch harness 91/91 (+86–91), shared harness 483/483 (long-press rewrites + 385/416/234 staleness fixes), full suite 2231 passed / 14 skipped / 1 failed (known flake, zero Python changed); restore dialog code intact but unreachable from the drawer (via `window.openRestoreDialog()` only); keyboard selection entry gone (follows his "long-press only"); live phone check on the fresh preview still owed |
| Settings + typo round — sheet clipped, libraries echo user typos (this commit) | _(this commit)_ | Settings sheet: same flex-shrink class as the drawer spill — `.account-group` cards (overflow:hidden → zero flex minimum) were squeezed 7–23px each and the card never scrolled; `flex-shrink: 0` on the sheet's direct children, card now overflows and scrolls (Chromium AR+EN × 360/320, H 800/700: 0px clipped, sign-out reachable, 0 overlaps); libraries typo echo: deterministic `strip_question_restatement` (token-overlap ≥0.6, ≥4 tokens, first line only, mandated compare/research headings exempt) wired into General/Compare/Research + spelling rule in all three prompts (the evidence, not the question, is the spelling authority); 8 new tests; branch harness 92/92 (+92), shared harness 483/483, full suite 2239 passed / 14 skipped / 0 failed; live phone check on the fresh preview still owed |
| Libraries as a separate mode — sixth mode in the slider (this commit) | _(this commit)_ | Libraries is a 6th mode in the slider (free, documents, tutor, deep_research, writing, libraries): server registry `problem3_agent/modes.py` (group search, icon book, pills deepthink/search/documents, placeholder "اسأل في المكتبات…"), client mode chip last in the slider, bar visible ONLY in libraries mode, old composer pill `libSetActive` + drifting `libActive` variable deleted (mode IS the toggle now; `routeText` branches on the per-message mode), source selector hidden in libraries mode (effective source "model"), DeepThink available in libraries mode, libraries history badge/filter via `chatModeOf` + `allModes()`, old-toggle migration (`documind-libraries: on` → libraries mode, old key removed); retrieval/grounding unchanged; DeepThink pill shows but does not change libraries answers (endpoints take no deepthink flag — a feature, not plumbing); branch harness 98/98 (+93–99), shared harness 483/483, full suite 2240 passed / 14 skipped / 0 failed; real Chromium AR+EN × 360/320 all green (6 chips in order, bar only in libraries mode, DeepThink visible, no overflow, libraries send stamps thread mode "libraries"); live phone check on the fresh preview still owed |
| DeepThink in libraries mode — reasoning over retrieved evidence (this commit) | _(this commit)_ | New `problem1_rag/libraries/reasoning.py` (shared_llm + p1 chain, zero problem3_agent imports): single-call-through-reasoning for General/Compare/Research — reasoning model (NVIDIA entry, `capture_reasoning=True`) with answer-directly instruction, default-chain fallback with think instruction only; 4096-token cap, timeout `min(20, remaining-15)`, skip when `remaining <= 17 s`; contract `deepthink`/`deepthink_effort` in / `thinking`/`deepthink_status`/`deepthink_effort` out on /qa/ask libraries branch + /libraries/compare + /libraries/research (bad effort → 400); honesty note appended last, after all guards; abstention/single-source never call reasoning; research expansion stays plain chat; client `sendLibraries` sends the flag on all three bodies (gated on the resumed-send mode) and renders thinking / the note; 44 new/extension tests (23 in new test_libraries_reasoning.py); branch harness 104/104 (+99–104), shared harness 483/483, full suite 2284 passed / 14 skipped / 0 failed; measured with fakes — plumbing overhead ~2.3 ms/turn, skip rule fires with 0 reasoning calls, 20 s reasoning cap keeps the turn inside the 45 s budget; real NVIDIA round-trip latency + live default-path behaviour unmeasured (no keys here) and owed to live verification |
| Combined round — coding mode (7th mode) + libraries retrieval fix (this commit) | _(this commit)_ | Coding mode (his pick: in-app chat, option 1; local agent later): 7th slider mode (registry + MODE_FALLBACK + history badge/filter), coding system prompt through `_node_free`, code files upload as library sources (31 extensions, one `CODE_EXTENSIONS` set in the loader, UTF-8 decode, binary-renamed rejected), relevance-selected code context (top-5 chunks, 12,000-char cap, fail-open), long-prompt Gemini routing past 4,000 estimated tokens (Groq 8K TPM is the binding cap, not the 131K window; both Groq providers excluded, union with §98 stickiness) on the verified chain Qwen qwen3.8-27b (Preview) → gpt-oss-120b (Production) → NVIDIA → Gemini → OpenAI, vendored highlight.js 11.11.1 (127 KB, same-origin, theme-aware CSS, unknown languages stay plain, copy keeps RAW code, user pasted fences render too); libraries retrieval fix: new `problem1_rag/libraries/topic.py` extracts the search topic (structural frame stripping, normalised spelling, full-question fallback) wired into General/Compare/Research search + ranking + facet queries, Compare limit 10 → 20 (General stays 10), `search_topic` observability in payloads + responses, topicality gate deliberately NOT built (provably useless as specified — top passage held 2/3 topic tokens — deferred to measurement); 64 new/extension tests (26 coding-mode, 8 code-upload, 35 topic, +3 compare, +2 rag, +2 research, +1 ranking, 2 research tests updated to the intended normalised-seed behaviour); branch harness 112/112 (check 1 rewritten, +105–112; caught the client pill-gate lists missing coding), shared harness 483/483 (checks 106/108/333/437 dual-value 6-or-7), full suite 2348 passed / 14 skipped / 0 failed; live LLM behaviour, live provider ranking on the reported question, and coding turn latency unmeasured (no keys here) and owed to live verification |
| Stage D — radical rebuild (this commit, HELD — not pushed) | `8ef10ff` | Per-facet decomposition + list-aware coverage + evidence 15 in all three paths (`lists.py` + `facets.py`, fusion +0.10 list weight, max_evidence 15 / 24,000 chars); **stage-3 verdict: ACCEPTANCE NOT MET** — the enumeration detector over-fires on prose (L4 colon lists, single-token topic gate, A1 "confirmed" on any nearby "عند <school>"), so `list_status: complete` is untrustworthy: General/Research claim Maliki+Hanbali complete via a bogus 18-item hadith-narration enum (الزحيلي p.206) while the genuine Maliki list (الزحيلي p.813) sits in evidence uncited and no Hanbali list was retrieved anywhere; Compare's Maliki/Hanbali/"اركان" statuses are all false and "أركان" is a decomposition bug; موسوعة p.246 never merged pp.247–249 (`ends_mid_list` misses the cut: 116 chars of footnote tail); Hajj genuinely grounds 3 of 4 facets; بيع + non-list regression pass; Wudu unstable run-to-run; gates green (full suite 2440/14/0, branch 125/125, shared 483/483) — the failure is live behaviour, not tests; push held per his 13:09 gate, needs a detection-design decision + fresh E2E + his go-ahead |
