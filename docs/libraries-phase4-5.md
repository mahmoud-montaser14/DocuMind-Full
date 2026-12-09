# DocuMind — Live Multi-Library Arabic RAG: Phases 4–5

**Date:** 2026-12-08 · **Branch:** `libraries-shamela-turath` ·
**Base:** Phases 2–3 (`d6ece7d`, on `973356c` → `c1734b2`) ·
**Status:** Arabic hybrid retrieval + citation-grounded RAG implemented
and tested; wired into `/qa/ask` only.
**Spec:** `~/workspace/user/files/Docu-mind-to-hero.md` (§5–§7, §15).

Live-only, as before: ranking runs over the candidate set the
providers just returned for THIS request. No corpus-wide dense
retrieval, no permanent index, no persistence — candidate
embeddings are computed in-memory inside one call and dropped
with it (never Supabase, never disk).

---

## 1. Files created / modified

| File | What |
|---|---|
| `problem1_rag/libraries/normalize.py` | **New.** Arabic ranking normalisation (§5A). |
| `problem1_rag/libraries/ranking.py` | **New.** Hybrid fusion, dedupe, reranker hook (§5B–§5E). |
| `problem1_rag/libraries/citations.py` | **New.** Citation rendering, evidence context, verification (§6). |
| `problem1_rag/libraries/rag.py` | **New.** Grounded RAG orchestration (§7). |
| `problem1_rag/libraries/config.py` | Phase 4–5 settings (ranking weights/mode, evidence caps, enrich flag, reranker). |
| `problem1_rag/libraries/__init__.py` | Exports for the new modules. |
| `problem1_rag/app.py` | `AskScope` gains `libraries` (+ `source_scope`, `book_id`); `/qa/ask` libraries branch. |
| `problem1_rag/notebooks.py` | One-line F-07 fix: `[L<n>]` markers are never number-marked (see §6). |
| `.env.example` | Phase 4–5 env block (placeholders only, no keys). |
| `problem1_rag/tests/test_libraries_normalize.py` | **New.** 15 normalisation tests. |
| `problem1_rag/tests/test_libraries_ranking.py` | **New.** 16 ranking tests. |
| `problem1_rag/tests/test_libraries_citations.py` | **New.** 13 citation tests. |
| `problem1_rag/tests/test_libraries_rag.py` | **New.** 12 RAG orchestration tests. |
| `problem1_rag/tests/test_libraries_qa_scope.py` | **New.** 8 `/qa/ask` scope tests. |
| `docs/libraries-phase4-5.md` | This file. |

No existing test was deleted or weakened. No new dependency.
No live SQL, no secrets, no deletions of real data.

---

## 2. Phase 4 — Arabic hybrid retrieval

### 2.1 Normalisation (`normalize.py`, spec §5A)

Reuses `problem1_rag/embeddings.py` (`tokenize` for stemmed
tokens; its alef/hamza/diacritic/digit rules for the string
form). Two representations, always: the provider's **original
verbatim text** for display/quotation, a **normalised copy** for
search/ranking. Normalisation never mutates its input and is
never presented as an exact quotation.

Classical-only additions (each documented in the module):

1. **NFKC folding** — presentation forms + ligatures (ﷲ → الله).
2. **Farsi letters** — ی → ي, ک → ك (typed/OCR text mixes them).
3. **Qur'anic marks** U+06D6–U+06DE, U+06DF–U+06E8, U+06EA–U+06ED
   stripped (incl. ۞ U+06DE — the first version missed it; a test
   caught it).
4. **Ta marbuta is configurable** — `ta_marbuta="ha"` (default,
   matches embeddings.py) or `"preserve"`.
5. **Punctuation unified** — ؟ ، ؛ → `? , ;`, «» “” → quotes.

Deliberately NOT done: no stemming on the string form (stemming
would destroy exact-phrase matching), standalone hamza ء kept,
no broken-plural mapping.

### 2.2 Lexical ranking — IDF over the live set (§5B)

IDF-weighted token overlap, using the deep-research gate's
formula (`ln((N+1)/(df+0.5)) + 1`, N = live candidates, df =
candidates containing the token). Re-implemented in `ranking.py`
rather than imported — importing `deep_research` would be
circular (it imports `app`). Exact names, terminology, book
titles, classical expressions, and quoted phrases are
prioritised via the phrase/title components below.

### 2.3 Embeddings — existing abstraction only (§5C)

Query + candidate embeddings go through `EMBEDDING_PROVIDER`
(`hash` default, `openai` when configured) in
`problem1_rag/embeddings.py`. No new vendor, no local model
(sentence-transformers is 970 MB — the F-06 lesson). The global
`embed()` cache is bypassed on purpose (`_hash_embed` /
`_openai_embed` called directly) so candidate embeddings live
only in the ranking call's scope. Any embedding failure degrades
to semantic = 0 (fail-open; lexical still ranks).

### 2.4 Hybrid ranking — weighted default, RRF option (§5D)

Final score (all components 0..1):

```
fusion = 0.85 * base + 0.05 * phrase + 0.04 * title
         + 0.03 * author + 0.03 * metadata
```

Components: **lexical** (IDF overlap), **semantic** (cosine),
**phrase** (1.0 quoted phrase verbatim in the passage, 0.5 whole
query as a phrase), **title** / **author** (query-token overlap
with the book title / author), **metadata** (fraction of citation
fields present), **completeness** (passage length / 400 chars —
recorded in the score breakdown, not in the fusion sum).

**Why the default is `weighted`, not RRF.** RRF is rank-only:
in a small live candidate set it cannot see that one passage
matches every query token and another matches none, so its
normalised scores saturate near 1.0 for everything. Verified
while building this: the first RRF normalisation (divide by max
RRF) scored an off-topic passage **0.853** in a 2-candidate set;
min–max over the theoretical range still gave it **0.44**, and
an input-order tie-break outranked a title match. A threshold
or a displayed relevance score must reflect magnitude, not just
order — so the default base is the calibrated weighted blend
(`LIBRARY_RANK_LEXICAL_WEIGHT` / `LIBRARY_RANK_SEMANTIC_WEIGHT`,
defaults 0.5/0.5, renormalised to sum 1). `LIBRARY_RANK_MODE=rrf`
remains available as a purely ordinal alternative (min–max over
the theoretical range `2/(k+N)` … `2/(k+1)`, `k` =
`LIBRARY_RANK_RRF_K` = 60; ties share their average rank, never
an input-order split). A single candidate's RRF base is its
absolute relevance (mean of lexical + semantic) — RRF is
degenerate at N=1.

**`relevance_score` is derived from rank.** Phases 2–3 left it
`None` because neither provider exposes one; phase 4 sets it to
the fusion score (rounded to 4 dp). Nothing here pretends to be
a provider score.

**Dedupe** drops only genuine duplicates — key `(source_library,
book_id, digital_page_id or page, edition)` + identical
normalised text. Different books, authors, editions, or pages
are never merged (same title + different edition stays two
results — tested).

**Answerability bar** (`ranking.is_answerable`, used by the RAG
layer): the top candidate must clear fusion ≥ 0.10 AND carry
real signal (lexical > 0 or semantic ≥ 0.15). Metadata boosts
alone never trigger generation.

### 2.5 Reranker — hook only (§5E)

`LibraryReranker` protocol + `NoOpReranker` default.
`resolve_reranker()` returns the no-op; a non-empty
`LIBRARY_RERANKER_PROVIDER` with no implemented vendor logs a
warning and keeps the no-op. The system works fully without a
reranker. No vendor is added in this phase — a measured-later
option (see §7).

---

## 3. Phase 5 — Citation + grounded RAG

### 3.1 `/qa/ask` libraries-scope contract

**Request** — the existing `AskRequest`, with the scope extended
(no other shape changes; `library` / `notebook` untouched):

```json
{
  "question": "ما هي أقوال العلماء في شروط صحة البيع؟",
  "scope": {
    "type": "libraries",
    "source_scope": "all",
    "book_id": null
  }
}
```

- `scope.type`: `"libraries"` (new; `"library"` / `"notebook"`
  unchanged). Unknown type → 400, as before.
- `scope.source_scope`: `"all"` (default) | `"shamela"` |
  `"turath"`. Anything else → 400.
- `scope.book_id`: optional; passed to the providers (Shamela
  filters client-side, Turath server-side — phase 2–3 behaviour).

**Response** — the standard `/qa/ask` shape, plus libraries
fields. `mode` is `"libraries"`; `free_fallback` is always
`false` (this scope never falls back to general knowledge):

```json
{
  "trace_id": "…", "answer": "… [L1] …", "abstained": false,
  "free_fallback": false, "best_score": 0.87,
  "citations": [{"evidence_id": "L1", "citation": "«…» — المؤلف: …، الجزء 3، الصفحة 1056، بيانات الطبعة غير متاحة، https://…",
                 "book_title": "…", "author": "…", "volume": 3, "page": 1056,
                 "printed_page": 1056, "edition": null, "publisher": null,
                 "source_url": "https://…", "source_library": "shamela",
                 "citation_status": "verified"}],
  "mode": "libraries", "notebook_id": null,
  "scope": {"type": "libraries", "source_scope": "all", "book_id": null},
  "question": "…", "retrieved": [{LibraryResult + "relevance_score" + "rank_scores"}],
  "rewritten_question": null, "translated_question": null,
  "stale_context": false,
  "libraries": {"providers": {"shamela": {"status": "success", "timing_ms": 0, "count": 1, "total": null, "error": null},
                              "turath": {"status": "success", "timing_ms": 0, "count": 1, "total": null, "error": null}},
                "partial_failure": false, "source_scope": "all", "book_id": null},
  "insufficient_evidence": false, "generation_failed": false,
  "citations_verified": true
}
```

**Flow in `_ask_impl`** (after scope validation + the prompt
guard, before the document-library paths, so none of those can
pre-empt it): live search → hybrid ranking → reranker hook
(no-op) → evidence context (top `LIBRARY_MAX_EVIDENCE` = 5,
`LIBRARY_MAX_EVIDENCE_CHARS` = 12,000) → `llm.chat` (the
existing `shared_llm.run_chain` failover) → citation
verification → F-07 marking → return. The 45 s deadline bounds
the whole turn (search uses the providers' own timeouts;
generation is capped at 25 s of the time left). `/ask/stream`
runs the same `_ask_impl`, so a libraries turn streams no
tokens — the answer rides in the `done` payload, exactly like
the free-fallback path. Libraries turns are NOT appended to the
document-library follow-up history (a libraries turn must never
rewrite a later documents question).

### 3.2 Grounding enforcement (spec §7)

Enforced in the prompt **and** verified after generation (the
prompt alone is not a guarantee):

* System prompt (Arabic, `rag.LIBRARY_GROUNDING_SYSTEM_PROMPT`):
  answer only from the attached evidence; every factual claim
  cites `[L<n>]`; quotes vs summaries distinguished; never
  invent references/pages/authors/editions/URLs; say explicitly
  when evidence is insufficient; scholar disagreement vs
  wording/edition differences kept apart; snippets are excerpts,
  not full verified passages; religious material = documented
  opinions with sources, never a manufactured fatwa or a
  declared ruling. Evidence is wrapped in `<library-evidence>`
  DATA delimiters (never instructions).
* **Verification** (`citations.verify_citations`): every `[L<n>]`
  in the answer must map to retrieved evidence. Unknown IDs get
  one repair retry ("use only these IDs"); if the retry still
  cites unknown IDs, they are stripped and a note is appended.
  An answer citing nothing is kept (its claims are checkable
  against `retrieved`) but flagged (`citations_verified: false`)
  with a note telling the reader to check.
* **F-07 reuse:** numbers the evidence never states verbatim
  carry «غير موثّق» (`notebooks._mark_unsourced_numbers`). This
  required a one-line fix in the shared helper: its skip pattern
  knew `[doc#...]` but not `[L<n>]`, so the first end-to-end run
  came back as `[L1 (غير موثّق)]` — the digit inside an evidence
  ID is an ID, never a value to source-check. Existing F-07
  tests still pass.
* **Insufficient evidence → explicit abstention**, in Arabic,
  with the retrieved passages still attached for transparency;
  the LLM is never asked to guess. No results → "لم يعثر البحث
  الحي…". Spent deadline → timeout note, never a 500.
* **Fail-open honesty:** a dead provider yields the working
  provider's results + a clear note naming the unavailable
  library (in the answer and in `libraries.partial_failure`);
  no LLM configured (or generation failed) yields the retrieved
  evidence + citations with an honest note, never a fabricated
  answer.
* **Opt-in page enrichment** (`LIBRARY_ENRICH_PAGES`, default
  off): fetches the fuller page via `get_page` for the top
  evidence (parallel, 5 s each, only when > 20 s remain on the
  deadline); a failure keeps the snippet. Default off because
  it costs extra provider calls inside the 45 s deadline —
  measure before enabling.

### 3.3 Citation format (spec §6, §10)

«اسم الكتاب — المؤلف، الجزء، الصفحة، الطبعة، رابط المصدر» —
only verified fields are displayed. Missing edition renders
«بيانات الطبعة غير متاحة»; a missing page is omitted, never
inferred from the text; a missing URL is omitted, never
constructed. Every citation carries its `citation_status`
(`verified` / `partial` / `unavailable`) so the client can
visibly distinguish complete from incomplete citations.
Editions are never merged; each evidence ID cites one edition.

---

## 4. Environment variables (additions to §5 of phase 2–3)

```env
LIBRARY_RANK_MODE=weighted        # weighted (default) | rrf
LIBRARY_RANK_LEXICAL_WEIGHT=0.5   # weighted mode only
LIBRARY_RANK_SEMANTIC_WEIGHT=0.5  # weighted mode only
LIBRARY_RANK_RRF_K=60             # rrf mode only
LIBRARY_RANK_TOP_K=10             # candidates kept after fusion
LIBRARY_MAX_EVIDENCE=5            # passages fed to the LLM
LIBRARY_MAX_EVIDENCE_CHARS=12000  # evidence-context cap
LIBRARY_ENRICH_PAGES=false        # opt-in get_page enrichment
LIBRARY_RERANKER_PROVIDER=        # hook only — no vendor implemented
LIBRARY_RERANKER_MODEL=
```

No keys. All in `.env.example` as placeholders.

---

## 5. Tests

Run from the repo root: `pytest problem1_rag/tests/test_libraries_*.py`.

| Suite | Result |
|---|---|
| New phase 4–5 tests (normalize 14, ranking 16, citations 12, rag 12, qa_scope 8) | **62 passed** |
| Existing libraries tests (adapters, service, router) | pass (in the 263 below) |
| Related existing suites (`test_problem1`, `test_fix100_f01`, `test_fix100_f07`, `test_library_view`, `test_deep_research`, `test_notebooks`, `test_fix98_rag`, `test_fix99_coord`, `test_modes_p1`, `test_documents_pill`) | **334 passed total** across the two runs (263 + 71), 0 failed |

Full suite NOT run here — the final phase runs it (per task).
Live smoke tests were not extended in this phase (the RAG path
needs an LLM key; mocked coverage stands in).

Notable test-caught issues (fixed during this phase, not after):
- RRF score saturation (0.853 for an off-topic passage) →
  weighted default + average-rank ties.
- `[L1 (غير موثّق)]` → F-07 skip pattern extended.
- Qur'anic mark ۞ (U+06DE) outside the strip range → range fixed.
- A title boost correctly outranking an identical-text passage
  (pinned in the qa-scope test, not "fixed" away).

---

## 6. Deferred items (NOT decided here)

* **`/agent/chat` integration** — deliberately deferred (per
  task). The agent is 9,724 lines of LangGraph; library search
  belongs there as a tool in a later phase, after `/qa/ask` is
  proven. Nothing in this phase touches `problem3_agent/`.
* **Reranker vendor** — hook only, no-op default (see §2.5).
  A cross-encoder API or embedding-API rerank is a measured-later
  option; it must be added behind `LIBRARY_RERANKER_PROVIDER`
  with the no-op as fallback.
* **Frontend** — no UI changes in this phase. The scope contract
  (§3.1) is the API the frontend will drive in phase 7 (library
  scope picker, provider indicators, partial-result warnings,
  citation cards with `citation_status`).
* **`/libraries/compare` + `/libraries/research`** (spec §8–§9,
  §11) — phase 6, on top of this ranking + citation layer.
* **Page enrichment by default** — opt-in only until measured
  against the 45 s deadline (see §3.2).

---

## 7. Open questions (owed — not decided here)

1. **Turath sub-library question (from phase 2–3, still open):**
   should Turath search be limited to the verified Turath
   library, or keep all three sub-libraries (incl. the OCR
   Waqfeya / Mosque libraries, ~58,800 of 67,430 books)? No API
   field identifies the sub-library, so OCR results still cannot
   be flagged. **Current behaviour kept:** all three
   sub-libraries are searched; nothing is filtered. The user
   must decide.
2. **Shamela rate limits** (unpublished) — client-side timeout +
   bounded retry only; watch for 429s in production use.
3. **Turath per-page deep link** — unverified; book-level URL
   still used for every Turath citation.
4. **Ranking weights** (0.5/0.5, fusion blend 0.85/0.05/0.04/
   0.03/0.03) are reasoned defaults, not measured — a small
   Arabic evaluation set (spec §15 RAG evaluation) should
   calibrate them, and the reranker decision with it.
5. **`/qa/ask` streaming for libraries turns** — currently the
   answer rides in `done` only (no token streaming). Streaming
   the generation call is a phase-7 follow-up if the frontend
   needs it.
