# DocuMind — Live Multi-Library Arabic RAG: Phase 6

**Date:** 2026-12-08 · **Branch:** `libraries-shamela-turath` ·
**Base:** Phases 4–5 (`3d5a502`, on `d6ece7d` → `973356c` → `c1734b2`) ·
**Status:** cross-book comparison + research assistant implemented
and tested; wired into `/libraries/compare` + `/libraries/research`.
**Spec:** `~/workspace/user/files/Docu-mind-to-hero.md` (§8–§11, §15).

Live-only, as before: both workflows run over the candidate set
the providers just returned for THIS request. No corpus-wide
retrieval, no permanent index, no persistence. Library evidence
is NEVER mixed with document-library evidence (different
modules, different evidence ID spaces — the deep-research
plan→search→synthesis pattern is reused, not its corpus).

---

## 1. Files created / modified

| File | What |
|---|---|
| `problem1_rag/libraries/research.py` | **New.** Compare + research workflows (§8–§10). |
| `problem1_rag/libraries/router.py` | `POST /libraries/compare`, `POST /libraries/research` (§11). |
| `problem1_rag/libraries/config.py` | Phase 6 settings (compare/research caps). |
| `problem1_rag/libraries/__init__.py` | Exports for the new module. |
| `.env.example` | Phase 6 env block (placeholders only, no keys). |
| `problem1_rag/tests/test_libraries_compare.py` | **New.** 11 comparison tests. |
| `problem1_rag/tests/test_libraries_research.py` | **New.** 12 research tests. |
| `problem1_rag/tests/test_libraries_phase6_router.py` | **New.** 8 router tests. |
| `docs/libraries-phase6.md` | This file. |

No existing test was deleted or weakened. No new dependency.
No live SQL, no secrets, no deletions of real data. Main branch
untouched; no push (per task).

---

## 2. Cross-book comparison (spec §8)

`POST /libraries/compare` — `compare_from_libraries()` in
`research.py`.

**Workflow:** live search (both libraries or the requested
`source_scope`) → hybrid ranking (phase 4) → group passages by
book AND author (grouping key = `(source_library, book_id,
edition, author)` — edition is part of the key, so different
editions are NEVER merged) → grouped evidence context (each
group headed by its book / author / edition, each passage with
its own `[L<n>]`) → LLM structured Arabic comparison →
citation verification (phase 5 pattern: one repair retry, then
strip unknown IDs).

**Response structure (spec §8):** the LLM is instructed to use
the eight headings verbatim, in order — موضوع المسألة؛ القول
الأول ومصدره؛ القول الثاني ومصدره؛ أوجه الاتفاق؛ أوجه
الاختلاف؛ ملاحظات على اختلاف الطبعات أو النقل؛ خلاصة مقارنة؛
المصادر الأصلية — plus a third/fourth/fifth قول when more than
two positions exist. The response carries both the full
`comparison` text and the parsed `sections` dict (a heading the
LLM never emitted is absent, never invented).

**Per-scholar attribution:** each scholar's position keeps its
own group, its own evidence IDs, and its own citation; two
scholars' positions are never merged into one unattributed
statement. Explicit statements live in the «القول … ومصدره»
sections; the LLM's analysis lives in «خلاصة مقارنة».

**No invented disagreement:** the prompt requires the exact
sentence «لا يوجد خلاف حقيقي موثق في المصادر المسترجعة» in
«أوجه الاختلاف» when the sources establish no genuine
disagreement, and a machine-readable marker as the last line —
`الخلاف الحقيقي: نعم|لا` — parsed into `disagreement_found`
(`true` / `false` / `null`). An absent marker surfaces as
`null` (unknown), never silently as agreement. Tests pin all
three states.

**Edition awareness (spec §10):** missing edition renders
«بيانات الطبعة غير متاحة» (`edition_note` per group); one
edition's page is never cited for another; the grouped context
states the edition per group. Opt-in page enrichment
(`LIBRARY_ENRICH_PAGES`, phase 5's `_enrich_pages`) is reused
for the top evidence when time remains.

**Fail-open honesty:** no results → «لم يعثر البحث الحي…»;
insufficient evidence (top candidate below the phase-4
answerability bar) → explicit abstention and the LLM is never
called; no LLM → grouped evidence + citations with an honest
note; a dead provider → partial results + a note naming the
unavailable library (`partial_failure: true`).

---

## 3. Research assistant (spec §9)

`POST /libraries/research` — `research_from_libraries()` in
`research.py`.

**Workflow:** bounded query expansion → parallel searches (one
per expanded query, concurrently, via `asyncio.gather` — the
deep-research pattern) → merged hybrid ranking over the one
live candidate set → grouping by book/author → thematic
classification → evidence-based summaries → bibliography of
retrieved sources only.

**Bounded expansion (`expand_queries`):** always starts from
the topic itself plus its diacritic-stripped form. When an LLM
is available, ONE bounded call proposes alternative expressions
(JSON `{"queries": [...]}`); every proposal passes a
token-overlap gate — it must share at least one normalised
(stemmed) token with the topic, or it is dropped and logged.
Expansion can therefore never wander into unrelated searches.
Any failure (no LLM, bad JSON, empty proposals) degrades to
the topic only. A test pins the gate: «أحكام الصلاة» is dropped
for the topic «شروط صحة البيع», «شروط البيع عند الفقهاء» runs.

**Thematic classification:** the synthesis prompt requires
each theme to start with a `الموضوع: <name>` line; themes are
parsed into `{title, text, evidence_ids}` (the IDs the theme
actually cites). No theme lines → one untitled theme holding
the whole summary. Without an LLM, themes fall back to
per-book groupings with empty text (no generated summary).

**Bibliography traceability:** the bibliography is built BY
CODE from retrieved evidence only — the LLM never supplies a
source, so no entry can be invented. Every `[L<n>]` in the
summary is verified against it (one repair retry, then strip);
`citations_verified` flags the result. Tests assert every
cited ID is in the bibliography and every bibliography entry
traces to a retrieved book.

**No comprehensive-coverage claim:** the response always
carries `coverage_note` stating how many searches ran and how
many passages were retrieved, and that the summary is limited
to what the providers returned in THIS request — «ليس تغطية
شاملة للموضوع». The synthesis prompt forbids claiming
comprehensive coverage.

**Configurable counts (spec §9):** request fields
`max_searches` (1–10), `max_candidates` (1–50), `max_tokens`
(256–4000) override env defaults (`LIBRARY_RESEARCH_MAX_*`),
and are hard-capped in the workflow (10 / 50 / 4000) so one
request cannot multiply provider usage or LLM cost.
`max_tokens` is passed as `max_tokens` to the synthesis chat
call (the token budget).

---

## 4. Endpoint contracts (spec §11)

Both responses follow the spec §11 pattern: `request_id`,
`providers{status, timing_ms, count, total?, error?}`,
`partial_failure`, plus per-feature payloads. Safe messages
only — no stack traces, no secrets. A dead provider never
fails the whole request.

### `POST /libraries/compare`

Request: `{question (1–500), source_scope: all|shamela|turath,
book_id?, limit? (1–20)}`.

Response: `{request_id, question, source_scope,
comparison: str|null, sections: {heading: text},
disagreement_found: true|false|null,
groups: [{source_library, book_id, book_title, author, edition,
publisher, editor, edition_note, evidence_ids,
passages: [{evidence_id, text, volume, volume_label, page,
printed_page, source_url, citation_status}]}],
citations: [{evidence_id, citation, book_title, author, volume,
volume_label, page, printed_page, edition, publisher,
source_url, source_library, citation_status}],
retrieved: [LibraryResult + relevance_score + rank_scores],
providers, partial_failure, insufficient_evidence,
generation_failed, citations_verified}`.

### `POST /libraries/research`

Request: `{topic (1–500), source_scope, book_id?,
max_searches? (1–10), max_candidates? (1–50),
max_tokens? (256–4000)}`.

Response: `{request_id, topic, source_scope,
queries_used: [str], searches_run: int, summary: str|null,
themes: [{title, text, evidence_ids}],
bibliography: [citations — retrieved evidence only],
groups, citations, retrieved, providers, partial_failure,
insufficient_evidence, generation_failed, citations_verified,
coverage_note: str}`.

---

## 5. Environment variables (additions)

```env
LIBRARY_COMPARE_MAX_EVIDENCE=8
LIBRARY_COMPARE_MAX_EVIDENCE_CHARS=16000
LIBRARY_RESEARCH_MAX_SEARCHES=5
LIBRARY_RESEARCH_MAX_CANDIDATES=20
LIBRARY_RESEARCH_MAX_EVIDENCE=10
LIBRARY_RESEARCH_MAX_EVIDENCE_CHARS=16000
LIBRARY_RESEARCH_MAX_TOKENS=2000
```

No keys. All in `.env.example` as placeholders.

---

## 6. Tests

Run from the repo root:
`pytest problem1_rag/tests/test_libraries_compare.py
problem1_rag/tests/test_libraries_research.py
problem1_rag/tests/test_libraries_phase6_router.py`.

| Suite | Result |
|---|---|
| New phase 6 tests (compare 11, research 12, router 8) | **31 passed** |
| Related existing suites (adapters, service, router, normalize, ranking, citations, rag, qa_scope, test_problem1, test_library_view, test_fix100_f01, test_fix100_f07, test_deep_research) | **231 passed**, 0 failed |

Full suite NOT run here — the final phase runs it (per task).
Live smoke tests were not extended in this phase (both new
endpoints need an LLM key for generation; mocked coverage
stands in).

Notable test-caught issue (fixed during this phase, not after):
- `_EXPANSION_SYSTEM_PROMPT` carries JSON braces
  (`{"queries": [...]}`), so `.format()` raised and expansion
  silently degraded to the topic only — the same trap
  `deep_research._plan_questions` documents. Fixed with
  `.replace("{max_queries}", ...)`; the boundedness tests then
  passed and pin the gate.

---

## 7. Deferred items (NOT decided here)

* **Frontend** — no UI changes in this phase (phase 7). The
  contracts in §4 are the API the frontend will drive
  (comparison sections, per-scholar source cards with
  `edition_note`, research themes + bibliography, coverage
  note, partial-failure warnings).
* **`/qa/ask` integration** — compare/research are standalone
  endpoints; they are not wired into `/qa/ask` or `/agent/chat`
  in this phase. A later phase can route "compare" / "research"
  intents to them.
* **LLM-driven thematic labels vs keyword themes** — themes
  currently come from the synthesis LLM's `الموضوع:` lines
  (with a per-book fallback). A deterministic keyword-clustering
  fallback for themes was not built; the per-book fallback is
  the honest no-LLM behaviour.
* **Page enrichment by default** — reused opt-in only
  (`LIBRARY_ENRICH_PAGES=false`), same as phase 5.

---

## 8. Open questions (owed — not decided here)

1. **Turath sub-library question** (from phases 2–3, still
   open): should Turath search be limited to the verified
   Turath library, or keep all three sub-libraries (incl. the
   OCR Waqfeya / Mosque libraries)? No API field identifies
   the sub-library, so OCR results still cannot be flagged.
   **Current behaviour kept:** all three are searched.
2. **Shamela rate limits** (unpublished) — client-side timeout
   + bounded retry only; watch for 429s in production use.
3. **Turath per-page deep link** — unverified; book-level URL
   still used for every Turath citation.
4. **Ranking weights** (0.5/0.5, fusion blend) are reasoned
   defaults, not measured — a small Arabic evaluation set
   (spec §15 RAG evaluation) should calibrate them.
5. **Research expansion via LLM vs terminology map** — the
   expansion currently uses one bounded LLM call + the
   token-overlap gate. If the LLM is unavailable, expansion is
   the topic + its normalised form only; a curated Arabic
   scholarly-term synonym map was not added (it would be a
   hardcoded list — the user's stated preference is against
   hardcoded pattern lists).
