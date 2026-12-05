# Decision 69 — design: persistent document library on Supabase

Status: BUILT (2026-12-05). Implemented per this design; P1 suite
65 passed (55 pre-existing + 10 new). Full suite + live verification
pending (parent runs the full suite as the push gate). Not pushed.

## 0. What is true today (verified from the code, not assumed)

### 0.1 Scoring — there is NO neural embedding model

`problem1_rag/embeddings.py` is a **deterministic hashed
bag-of-words** scorer, and that fact is what makes this design safe:

- `_hash_embed(text)`: 512-dim vector, one count per token at index
  `md5(token) % 512`, L2-normalised. Pure function of the chunk text.
- `tokenize()` is shared by embeddings and retrieval: English
  `[a-z0-9]` + Arabic letters/digits, alef/ة/ى normalisation,
  diacritics stripped, Arabic light stemming (ال prefixes, ون/ين/ات
  plurals, irregular plurals), English + Arabic stopwords removed.
- `problem1_rag/retrieval.py`: `retrieve()` takes dense top-10
  (`top_k * 2`), adds a keyword score `|query ∩ chunk| / |query|`,
  then `combined_score = 0.7 * dense + 0.3 * keyword`, sorts, returns
  top-5. `is_answerable` = top `combined_score >= 0.12`
  (`RELEVANCE_THRESHOLD`).
- `embed()` is cached by MD5 of the text; `EMBEDDING_PROVIDER=openai`
  exists as an opt-in (needs a key) but is NOT set on Vercel — the
  default `hash` provider is what production runs.

**Consequence: scoring is reproducible from chunk TEXT alone.**
There is nothing to store but the text. No vectors, no features, no
pgvector — and no embedding API is needed at load time, because
`store.add(chunk_id, doc_id, text)` recomputes the exact same
embedding from the same text. Scoring is byte-identical by
construction, not by hope.

### 0.2 Chunking and identity

`problem1_rag/chunking.py`: `chunk_text(text, doc_id)` splits on
paragraph then sentence boundaries, ~2000 chars per chunk, 200 chars
overlap, chunk id `f"{doc_id}#c{i}"`. Chunking is deterministic from
(text, doc_id), so the same file always produces the same chunk ids.

**Identity quirk, stated plainly:** today the doc_id is the
ORIGINAL filename on upload (`chunk_text(text, doc_id=name)` in
`app.py:upload`) but the SAVED filename on startup reload
(`chunk_text(text, doc_id=path.name)` in `load_saved_uploads`).
The same file therefore has two different doc_ids depending on how
it entered the index. Decision 62's delete already handles both
forms. Decision 69 fixes this: the Postgres row stores both, and
the doc_id is the original filename in BOTH paths (see §5.4).

### 0.3 Upload / reload / delete today (`problem1_rag/app.py`)

- Module-level `store = VectorStore()` (line 35); `_history` is a
  module-level list holding the last Q/A pair (per-instance, stays).
- `POST /qa/upload` (multipart field `files`): three phases —
  (1) validate every file (extension `.pdf`/`.txt`, then bounded
  1 MB-chunk read, 10 MB cap; one rejected file rejects the whole
  request), (2) `extract_text` content validation, (3) save +
  index. History is cleared only in phase 3. `_save_upload_unique`
  writes `<8-digit-random>_<original>` with `"xb"` (never
  overwrite), first to repo `uploads/`, then to `/tmp/documind-uploads`
  on read-only filesystems (Vercel). On Vercel the file and the
  index live only in that function instance and vanish on cold start.
- `load_saved_uploads()`: startup ONLY, called from the FastAPI
  lifespan in `main.py:47-51` (and `problem1_rag/run.py:44,68`).
  Idempotent (clears the store first). Scans sorted filenames,
  `.pdf`/`.txt` only, skips bad files with reasons, never crashes
  startup. Picks `uploads/` if it exists, else `/tmp` — never both.
- `GET /qa/documents`: `store.documents()` → `[{doc_id, chunks}]`
  sorted by doc_id, plus totals.
- `DELETE /qa/documents/{doc_id}` (decision 62):
  `store.remove_document(doc_id)` + unlink matching files in both
  dirs (exact name or `*_doc_id` suffix); 400 on traversal
  (`/`, `\`, `..`); 404 when nothing was removed.
- `POST /qa/ask`: follow-up rewrite first, then `retrieve(store,
  question, top_k=5)`. Abstention returns
  `{answer, abstained: true, best_score, citations: [],
  mode: "abstention", retrieved: [{doc_id, chunk_id, score,
  text}], rewritten_question}` — the `retrieved` top-5 chunks (with
  text) are what the free chat's fallback reads (decision 40). A
  grounded answer returns `{answer, abstained: false, best_score,
  citations: [{chunk_id, doc_id, score}], mode, question,
  rewritten_question}`.
- Other touch points: `web/index.html` calls `/qa/upload`,
  `/qa/documents`, `DELETE /qa/documents/{id}`, `/qa/ask`. Audio
  transcripts (decision 54, `meeting.mp3.txt`) go through the SAME
  `/qa/upload` path, so they are covered automatically. The P3
  tutor's chunked PDF upload (`/agent/upload_chunk`) is a separate
  store and is OUT of scope here.

### 0.4 Baseline test state (verified 2026-12-05, this tree)

Targeted P1 run before designing: `pytest
problem1_rag/tests/test_problem1.py -k "retriev or score or
abstain or threshold or documents_lists or load_saved"` →
**7 passed**. Tests pin behaviour through `TestClient` and by
monkeypatching `problem1_rag.app.UPLOADS_DIR` to a tmp dir; the
lifespan is NOT entered by `TestClient`, so `load_saved_uploads`
is only ever called explicitly in tests.

## 1. Design principles (hard constraints)

1. **Scoring MUST NOT change.** The only persisted per-chunk datum
   is the text. Vectors are recomputed at load by the existing
   `embed()`. No new scorer, no new threshold, no re-ranking.
2. **The in-memory `VectorStore` stays as the cache.** Every read
   path (`/qa/ask`, `/qa/documents`, the free-chat `retrieved`
   payload) keeps reading from it. Supabase is a durable backing
   store, not a query engine.
3. **Documents and chunks survive cold starts and are shared
   across function instances.** That is the whole point: one
   library, every instance sees it.
4. **Free-tier Supabase only, no new paid service, no new
   dependency.** Transport is raw REST over `httpx==0.28.1`,
   already in `requirements.txt` (the same pattern `llm.py` and
   `problem3_agent/search.py` already use). `supabase-py` is
   deliberately NOT added: it would grow the Vercel bundle (419 MB
   of a 500 MB limit) for nothing PostgREST + Storage REST cannot
   do in ~150 lines.
5. **When Supabase is not configured, behaviour is EXACTLY
   today's.** All existing tests pass unchanged, local runs without
   env vars are untouched, and the disk path stays as the fallback
   for the unconfigured case.
6. **Fail loudly, never silently half-persist.** When Supabase IS
   configured, an upload that cannot be persisted is rejected
   (HTTP 502) instead of being indexed in memory only: a
   memory-only upload on Vercel is invisible to every other
   instance and lost on cold start, i.e. silently broken. Reads
   fail OPEN the other way: if a sync check fails, `/qa/ask`
   still answers from the in-memory cache (possibly stale) instead
   of erroring.

## 2. Schema (run once, Supabase SQL editor)

```sql
-- Decision 69: persistent RAG library. Free tier: 500 MB DB,
-- 1 GB Storage. Chunk text is ~2 KB per row; a 10 MB PDF is
-- ~50 chunks ≈ 100 KB of rows, so the DB cap needs ~5,000 such
-- documents to matter. No vector column on purpose: the scorer
-- is deterministic from text (§0.1).
create table if not exists public.documents (
  doc_id        text primary key,          -- index key: ORIGINAL filename (see §5.4)
  saved_name    text not null unique,      -- Storage object key: <8-digit>_<original>
  original_name text not null,
  mime          text not null default 'text/plain',
  size_bytes    integer not null default 0,
  chunk_count   integer not null default 0,
  created_at    timestamptz not null default now(),
  updated_at    timestamptz not null default now(),
  deleted_at    timestamptz               -- soft delete: other instances learn via sync
);
create table if not exists public.chunks (
  chunk_id    text primary key,            -- f"{doc_id}#c{i}", identical to chunk_text()
  doc_id      text not null references public.documents(doc_id) on delete cascade,
  chunk_index integer not null,
  text        text not null,
  unique (doc_id, chunk_index)
);
create index if not exists chunks_doc_idx
  on public.chunks (doc_id, chunk_index);
create index if not exists documents_updated_idx
  on public.documents (updated_at);
create index if not exists documents_live_idx
  on public.documents (updated_at) where deleted_at is null;

-- RLS ON, no policies: anon/authenticated get nothing; the
-- service_role key bypasses RLS by design, so the server (which
-- is the only caller) needs no policy. Decision 70 (auth) adds
-- a user_id column + auth.uid() policies; until then the anon
-- key cannot read or write anything.
alter table public.documents enable row level security;
alter table public.chunks enable row level security;

-- updated_at is server-side (Postgres now()), never a client clock.
create or replace function public.touch_updated_at()
returns trigger as $$ begin new.updated_at = now(); return new; end; $$
language plpgsql;
drop trigger if exists documents_touch on public.documents;
create trigger documents_touch before update on public.documents
  for each row execute function public.touch_updated_at();

-- Atomic ingest: replace a document's chunks and upsert its row in
-- one transaction. Called via PostgREST /rpc/ingest_document.
-- p_chunks is [{"i": 0, "t": "..."}, ...]; chunk_id is rebuilt
-- exactly as chunk_text() builds it.
create or replace function public.ingest_document(
  p_doc_id text, p_saved_name text, p_original_name text,
  p_mime text, p_size_bytes integer, p_chunks jsonb
) returns void as $$
begin
  delete from public.chunks where doc_id = p_doc_id;
  insert into public.documents
    (doc_id, saved_name, original_name, mime, size_bytes, chunk_count, deleted_at)
  values
    (p_doc_id, p_saved_name, p_original_name, p_mime, p_size_bytes,
     jsonb_array_length(p_chunks), null)
  on conflict (doc_id) do update set
    saved_name = excluded.saved_name,
    original_name = excluded.original_name,
    mime = excluded.mime, size_bytes = excluded.size_bytes,
    chunk_count = excluded.chunk_count, deleted_at = null;
  insert into public.chunks (chunk_id, doc_id, chunk_index, text)
    select p_doc_id || '#c' || (v.i)::text, p_doc_id, v.i, v.t
    from jsonb_to_recordset(p_chunks) as v(i int, t text);
end; $$ language plpgsql;

-- Storage bucket (private). Create in the dashboard, or:
insert into storage.buckets (id, name, public)
values ('documind-uploads', 'documind-uploads', false)
on conflict (id) do nothing;
-- No Storage policies: only service_role can read/write objects.
-- (Storage enforces RLS; with no policies anon gets nothing.)

-- Maintenance, NOT part of the build — run by hand when wanted:
-- delete from public.documents
--  where deleted_at < now() - interval '30 days';  -- chunks CASCADE
```

Tables: **`documents`**, **`chunks`**; Storage bucket
**`documind-uploads`**; RPC function **`ingest_document`**.

## 3. Python module sketch

New file `problem1_rag/supabase_store.py` — self-contained, in the
per-problem style (decision 33). No import-time side effects; every
function is a no-op or raises a typed error when unconfigured.

```python
"""Supabase backing store for Problem 1 (decision 69).

Durable library behind the in-memory VectorStore: Storage holds the
file bytes, Postgres holds chunk text. Scoring is untouched — the
store rebuilds embeddings from chunk text with the existing
deterministic embed(), so a Supabase-loaded index scores
byte-identically to a memory-only one.

Transport is raw REST over httpx (already a dependency); no
supabase-py. Enabled only when SUPABASE_URL and
SUPABASE_SERVICE_ROLE_KEY are both set to non-placeholder values.
"""
from __future__ import annotations

import os
from datetime import datetime

import httpx

BUCKET = "documind-uploads"
_PAGE = 500  # PostgREST default cap is 1000 rows; page below it

class SupabaseError(RuntimeError):
    """Supabase unreachable or rejected the request (mapped to 502)."""

class SupabaseStore:
    def __init__(self, url=None, service_key=None, client=None):
        # client injectable for tests (httpx.MockTransport / fake).
        ...
    def enabled(self) -> bool: ...
    # --- writes (raise SupabaseError; app maps to 502) ---
    def put_object(self, name: str, data: bytes, mime: str) -> None: ...
    def delete_object(self, name: str) -> None: ...   # missing object is OK
    def ingest(self, doc_id, saved_name, original_name, mime,
               size_bytes, chunks: list[dict]) -> None: ...  # RPC
    def soft_delete(self, doc_id: str) -> None: ...    # PATCH deleted_at=now()
    # --- reads (raise SupabaseError; callers decide fail-open/closed) ---
    def max_updated_at(self) -> str | None: ...
    def changed_documents(self, since: str) -> list[dict]: ...
    def chunks_for(self, doc_ids: list[str]) -> list[dict]: ...  # paginated
    def live_documents(self) -> list[dict]: ...
    # --- sync (never raises; logs and returns counts) ---
    def sync(self, store, loaded_files: set[str]) -> dict: ...
    def load_all(self, store, loaded_files: set[str]) -> dict: ...

# Module-level singleton, mirroring `store = VectorStore()` in app.py.
supabase = SupabaseStore()
```

Key behaviours, pinned by tests (§6):

- **Watermark sync** (`sync`, called at the top of `/qa/ask` and
  `/qa/documents`, and after upload/delete): one tiny query,
  `GET /rest/v1/documents?select=updated_at&order=updated_at.desc&limit=1`.
  If `max <= _watermark`, return immediately — no further traffic.
  Else fetch `changed_documents(since=watermark)`, then
  `chunks_for` only for the changed doc_ids, paginated at 500
  rows, ordered by `(doc_id, chunk_index)`. Apply: a row with
  `deleted_at` set → `store.remove_document(doc_id)` +
  `_loaded_files.discard(saved_name)`; otherwise remove the doc's
  old chunks and `store.add` the fresh rows. Advance the watermark
  to the max `updated_at` seen. Any HTTP error → log, memory
  untouched, no raise (fail-open for reads).
- **Startup load** (`load_all`, from `load_saved_uploads` when
  enabled): `live_documents()` (deleted_at IS NULL, ordered by
  doc_id), then `chunks_for` in pages; `store.add` each chunk;
  watermark = max `updated_at`. Returns the same shape as today:
  `{files_loaded, files_skipped: [], chunks_indexed, total_chunks}`.
- **Upload** (`ingest` + `put_object`): Storage PUT first, then
  the `ingest_document` RPC, then memory. If the RPC fails after
  the PUT, best-effort `delete_object` the just-written object.
  An orphan object can still survive a crash between the two
  steps — bounded, tiny, and visible in Storage; no sweeper in
  this decision.
- **Timestamps**: compared as parsed `datetime` (`fromisoformat`),
  never as raw strings; `updated_at` always comes from Postgres
  `now()` via the trigger, so no client clock is involved.

## 4. Hook points in `app.py` (exact)

No other file changes. `main.py` lifespan is untouched — it still
calls `load_saved_uploads()`.

1. **Import** (top, next to the `embeddings` import):
   `from .supabase_store import supabase as _sb` — import must
   never fail when env vars are absent; the module reports
   `enabled() == False` and every method is inert or raises
   `SupabaseError` only when called while disabled (callers check
   first).
2. **`load_saved_uploads()`**: first branch —
   `if _sb.enabled(): return _sb.load_all(store, _loaded_files)`
   (after the existing `store.clear() / _history.clear() /
   _loaded_files.clear()`). The disk scan below is then reachable
   only when Supabase is unconfigured — today's behaviour,
   byte-for-byte, including the `uploads/`-else-`/tmp` choice and
   the skip reasons. If Supabase is enabled but unreachable at
   startup: log an error and return an EMPTY index
   (`files_loaded=0`); do NOT fall back to disk — disk files on
   Vercel are stale/ephemeral and could resurrect documents
   deleted remotely. The next request's sync heals the index.
3. **`upload()` phase 3**: replace the `_save_upload_unique` +
   `store.add` block with a branch. Enabled:
   `saved_name = <same 8-digit scheme as _save_upload_unique, but
   without touching disk>` → `_sb.put_object(saved_name, data,
   mime)` → `_sb.ingest(name, saved_name, name, mime, len(data),
   [{"i": i, "t": c.text} ...])` → `store.add` each chunk.
   On `SupabaseError` → HTTP 502, nothing indexed, nothing saved
   locally. Disabled: today's code, unchanged (this is the path
   every existing test exercises).
4. **`delete_document()`**: enabled — `_sb.soft_delete(doc_id)`
   then `_sb.delete_object(saved_name)` (look the saved_name up
   from the `documents` row first; if the row is absent, fall
   through to today's 404 path), then today's memory + disk
   cleanup. On `SupabaseError` → HTTP 502, memory untouched.
   Response shape unchanged.
5. **`ask()` and `list_documents()`**: first line —
   `_sb.sync(store, _loaded_files)` wrapped so it can never raise
   (the method itself never raises; the call is still guarded by
   try/except + log, because a sync failure must never turn an
   answerable question into a 500).
6. **`.env.example`**: add commented placeholders only (existing
   pattern — placeholders never count as keys):
   `# SUPABASE_URL=https://your-project.supabase.co`
   `# SUPABASE_ANON_KEY=your_anon_key_here  (reserved for decision
   70 client auth; the server does not use it)`
   `# SUPABASE_SERVICE_ROLE_KEY=your_service_role_key_here`
   Real values go in Vercel env vars (Production + Preview) only.

## 5. Decisions taken in this design (and what was rejected)

### 5.1 No pgvector, no embedding API — rejected with evidence

Free embedding sources exist (Gemini `text-embedding-004` via the
existing Gemini key; Cohere trial), but none is needed: the
scorer is a deterministic hash of the text, so a vector column
would be a second source of truth with zero retrieval benefit,
and switching scorers would change scores and force a
re-measurement of the golden set (currently 20/20). If a neural
embedding is ever wanted, it is a separate decision with its own
golden-set re-measurement — not smuggled in here.

### 5.2 Direct REST, no supabase-py — accepted

`httpx` is already a dependency; PostgREST and Storage are stable
HTTP APIs; the client is ~150 lines and fully fakeable in tests.
`supabase-py` would add gotrue/postgrest/storage3/realtime to the
Vercel bundle for no capability gain.

### 5.3 Soft delete, not hard delete — accepted

A hard-deleted row is invisible to the watermark sync, so other
instances would never learn the document is gone. `deleted_at`
makes deletes propagate exactly like updates. Hard purge after
30 days is a manual SQL one-liner (§2), not part of the build.

### 5.4 Stable doc identity — intended behaviour change, documented

After this decision, a document's doc_id is its ORIGINAL filename
in every path (upload, restart, sync). Today a restart re-indexes
it under its SAVED filename. The Supabase path therefore returns
`leave-policy.txt` from `GET /qa/documents` after a restart where
today's disk path returns `12345678_leave-policy.txt`. This is a
fix, not a regression: citations (`doc#c0`) and the decision-64
relevance gate both become stable across restarts, and decision
62's delete already accepts both forms. The disk path (Supabase
unconfigured) keeps today's behaviour so existing tests are
untouched; new Supabase tests pin the stable identity.

### 5.5 Two instances uploading the same original filename

Same doc_id, different saved_names. The RPC upsert makes last
write win; both instances converge on the next sync. Today's
memory behaviour is identical (second upload overwrites the
first's chunks). The losing file's Storage object is orphaned —
same bounded orphan class as §3.

### 5.6 Deliberately NOT changed

- Scoring: hash embed, keyword score, 0.7/0.3, threshold 0.12.
- Chunking: 2000/200, chunk ids, `chunk_text` untouched.
- Response shapes: `/qa/upload`, `/qa/documents`, `/qa/ask`
  (including the abstention `retrieved` + `best_score` payload
  the free chat reads), DELETE response.
- `web/index.html`, the P3 tutor uploads, `_history`, the
  `EMBEDDING_PROVIDER=openai` path (still works: vectors are
  recomputed from text at load through the same `embed()`).
- No auth (decision 70): RLS is on with no policies, so the anon
  key is locked out by default; the service role is the only
  caller. When decision 70 lands, add a `user_id uuid` column to
  `documents` (+ `auth.uid()` policies) and stop using the service
  role from request paths that carry a user token.
- No migration of local `uploads/` files (see §7).

## 6. Tests to add

New file `problem1_rag/tests/test_supabase_store.py`. All tests
use a fake Supabase (an in-memory object implementing the same
REST surface, injected as the `client` of `SupabaseStore`, or
`httpx.MockTransport`) — no network, no real project. Existing
tests are untouched; they exercise the disabled path.

1. **Config**: disabled when env vars are missing, partial, or
   placeholder (`your_..._here`); enabled only with URL +
   service key.
2. **Upload write-through**: Storage PUT + RPC called with the
   exact chunk rows (`chunk_id`, `chunk_index`, text); memory
   indexed; a golden question's `combined_score` is identical to
   the memory-only baseline.
3. **Scoring identity (the proof)**: same documents, same
   questions — a Supabase-loaded store returns the identical
   top-5 `chunk_id`s and `combined_score`s as a memory-only
   store. Pin at least one English and one Arabic question plus
   an abstaining question (`best_score` below 0.12, same
   `retrieved` list).
4. **Startup load**: `load_saved_uploads` with Supabase enabled
   rebuilds the index from Postgres rows only (disk files ignored);
   counts shape matches today's return dict.
5. **Cross-instance sync**: instance A uploads; instance B (fresh
   store) sees the document after one `/qa/ask` (watermark
   advanced, only the watermark query on the second sync —
   assert the fake saw no chunk fetch the second time).
6. **Delete propagates**: delete in A → B's next sync removes it
   from memory; a fresh load never resurrects it; Storage DELETE
   was called; `GET /qa/documents` no longer lists it.
7. **Supabase down**: upload → 502, nothing indexed, no rows
   written; `/qa/ask` still answers from memory (fail-open);
   delete → 502, memory untouched.
8. **Pagination**: a document with >1000 chunks loads fully
   (fake returns 500-row pages).
9. **Stable identity**: upload `leave-policy.txt`, restart-load
   from Supabase, `GET /qa/documents` still shows
   `leave-policy.txt` (not the saved name).
10. **No-leak**: no test, code, log line, or `.env.example`
    entry contains a real key; the module never logs the service
    key or an `Authorization` header (grep check, as in the
    pre-push secret scan).

Verification for the build (mirrors decisions 62–68): P1 suite
+ new file green; full suite green before push; then a live check
on Vercel — upload a doc, cold-start the function (or wait), ask
a question from a fresh instance and confirm the answer and the
`GET /qa/documents` listing survive.

## 7. Migration path for docs already in a live instance

**There is nothing to migrate: no document persists anywhere
today.** Every live Vercel instance holds its index only in
memory; on cold start it is gone, and the `/tmp` files go with
it. When decision 69 deploys, the Supabase library starts EMPTY
and users re-upload their documents — that is the expected
first-run state, not a data loss event (nothing durable existed
to lose). The repo's local `uploads/` files are stale test
fixtures (including `test_cv.txt`, uploaded by the assistant
during verifications) and are NOT auto-migrated; if Mahmoud ever
wants them moved, the manual path is a loop of `POST /qa/upload`
against the new deployment, one file at a time — a one-off
script for that is explicitly out of scope for this decision.

## 8. Risks

- **PostgREST 1000-row cap**: any un-paginated select silently
  truncates at 1000 rows. Every read in §3 pages at 500; test 8
  pins it.
- **Two-phase upload**: Storage PUT then RPC can orphan an
  object on crash/failure between the steps (best-effort cleanup
  covers the RPC-failure case, not a process crash). Bounded and
  tiny; no sweeper in this decision.
- **Sync latency**: one extra ~10–50 ms query per `/qa/ask` and
  `/qa/documents`; upload adds a PUT + RPC (~0.2–1 s). Both fit
  inside Vercel's 60 s function limit with orders of magnitude to
  spare.
- **Cold-start first load**: a large library costs one full
  paginated load per fresh instance (seconds for thousands of
  chunks). After that the watermark makes every later request a
  single cheap query.
- **Free-tier caps**: 500 MB DB / 1 GB Storage / 2 GB egress per
  month. Chunk text is small (§2); the realistic cap to watch is
  egress if the library grows and instances reload often — the
  watermark sync is what keeps reloads incremental.
- **Key handling**: the service role key bypasses RLS, so it must
  live only in Vercel env vars (Production + Preview), never in
  code, logs, or `.env.example` (placeholders only). The module
  must never log request headers.
- **Follow-up history stays per-instance**: `_history` (last Q/A
  pair, used by the Q4 rewrite) is still in-memory. A follow-up
  asked on a different instance than its original question loses
  context — pre-existing behaviour, out of scope.
- **Supabase outage = degraded library**: reads keep working
  from memory (possibly stale); uploads and deletes fail with
  502 until it returns. That is the honest trade for durability,
  and strictly better than today's silent loss on every cold start.

## 9. Draft decisions.md entry (for the build)

### 69. Persistent document library on Supabase (design 2026-12-05).

Problem: the RAG index lives only in a function instance's
memory (and its `/tmp` files), so every cold start wipes the
library and instances cannot see each other's documents. Fix:
Supabase Storage bucket `documind-uploads` for file bytes +
Postgres tables `documents` / `chunks` for chunk text, behind a
new self-contained `problem1_rag/supabase_store.py` (raw REST
over httpx, no supabase-py). The in-memory `VectorStore` stays
as a cache; upload writes through (Storage PUT, then the atomic
`ingest_document` RPC, then memory), startup loads from Postgres,
and a watermark sync (`max(updated_at)`, one cheap query per
`/qa/ask` / `/qa/documents`) pulls only new/changed docs, with
soft deletes (`deleted_at`) so deletions propagate. Scoring is
untouched and provably identical: the scorer is a deterministic
hash of chunk text, so only text is stored and vectors are
recomputed at load — no pgvector, no embedding API. RLS is on
with no policies (service role only; auth is decision 70).
Behaviour with Supabase unconfigured is byte-identical to today.
Migration: none exists — no document persists anywhere today, so
the library starts empty and users re-upload. Verification:
[new tests + full suite numbers at build time]; live check on
Vercel (upload, cold start, ask from a fresh instance).
