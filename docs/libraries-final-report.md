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
