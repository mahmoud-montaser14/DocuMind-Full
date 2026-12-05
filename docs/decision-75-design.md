# Decision 75 design — Notebooks (2026-12-05)

Requested by Mahmoud as the next step after the delete-sync fix
("نخلص ال notebooks الاول", 2026-12-05 ~13:52 EET). Notebooks are
decision 75 of the approved feature program (75 Notebooks → 76
Audio Overview → 77 Deep Research → 78 Flashcards + Anki → 79
imports → 80 export/share). The original suggestion: group
documents into notebooks, notebook-scoped chat, one-click
summary / study plan / quiz. Arabic dialect/explanation folds
into the notebook prompts (answers follow the question/UI
language, decisions 67/68 rule).

## 0. Ground facts (read from the tree, 2026-12-05)

- Per-user library (decisions 69/70): `documents` (PK
  `(user_id, doc_id)`, doc_id = original filename) + `chunks`
  (PK `(user_id, chunk_id)`, unique `(user_id, doc_id,
  chunk_index)`); Storage objects under `<user_id>/<saved_name>`;
  in-memory per-user `VectorStore`; writes through SECURITY
  DEFINER RPCs (`ingest_document`, `delete_document`) with
  in-function `auth.uid()` checks (decision-70 delete lesson:
  never a raw PATCH for ownership).
- Ask (problem1_rag/app.py): `retrieve(store, q, top_k=5)` +
  `is_answerable` (threshold 0.12) + follow-up rewrite/history
  (per-user `_histories[user_id]`); citations `[doc#cN]`;
  abstention returns `retrieved` top-5. LLM via problem1 `llm`
  (decision-66 failover chain Groq → NVIDIA → Gemini → OpenAI).
- Chat sync (decision 73): `chat_sessions` (PK `(user_id,
  session_id)`, `messages` jsonb, ≤200 msgs) + RPCs
  `upsert_chat_session` / `delete_chat_session`; endpoints
  `problem1_rag/chat_sync.py` (`/chat/sessions` GET/PUT/DELETE);
  `require_account_user` (401 anonymous, 503 unconfigured).
- Client (web/index.html): `api()`/`fetchWithAuth()` attach the
  Bearer token to `/qa|chat|memory` paths; auth session in
  localStorage `documind-auth`; recent chats keyed
  `documind-chats:<user_id>` with a `synced` flag (fix-1/2);
  i18n EN+AR, `documind-lang` in localStorage.
- No new dependency, no new env var (Supabase over httpx).

## 1. Data model — `problem1_rag/supabase_schema_75.sql`

```sql
create table public.notebooks (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null,
  title text not null check (char_length(title) between 1 and 200),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create table public.notebook_documents (
  notebook_id uuid not null references public.notebooks(id)
    on delete cascade,
  user_id uuid not null,
  doc_id text not null,
  added_at timestamptz not null default now(),
  primary key (notebook_id, doc_id),
  foreign key (user_id, doc_id) references public.documents
    (user_id, doc_id) on delete cascade
);
```

- RLS enabled on both tables, no policies (service role only,
  decision-69 pattern); `authenticated` gets EXECUTE on the
  RPCs below + SELECT on both tables (reads use the caller's
  JWT; writes go through the RPCs). GRANTs in the file
  (decision-69 lesson: tables created by raw SQL carry NO
  grants; RPCs must be SECURITY DEFINER).
- `updated_at` trigger on notebooks (same `touch_updated_at`
  function as decision 69, if present, else a local one).
- RPCs (all SECURITY DEFINER, in-function `auth.uid()` check,
  `p_user_id` param default null; a signed-in caller passing
  no id is REJECTED — decision-70-delete pattern):
  - `create_notebook(p_title text, p_user_id uuid)` → the row.
  - `rename_notebook(p_id uuid, p_title text, p_user_id uuid)`
    → the row, or empty when not owned (→ 404).
  - `delete_notebook(p_id uuid, p_user_id uuid)` → the row
    (notebook_documents cascade), or empty (→ 404). Library
    documents are NOT deleted.
  - `add_notebook_document(p_notebook_id uuid, p_doc_id text,
    p_user_id uuid)` → the row; enforces the doc belongs to
    the caller (the FK does this) and a 50-doc cap per notebook
    (raise `raise exception 'notebook full'` when at cap).
  - `remove_notebook_document(p_notebook_id uuid, p_doc_id text,
    p_user_id uuid)` → the row, or empty (→ 404).
  - `list_notebooks(p_user_id uuid)` → id, title, doc_count,
    updated_at, newest first. (Read RPC, not a raw SELECT, so
    the client never needs a table grant beyond SELECT.)
  - `list_notebook_documents(p_notebook_id uuid, p_user_id uuid)`
    → doc_id list (empty when not owned — the endpoint then
    404s; the list call itself never leaks existence).
- Migration: none — no notebooks exist yet; library untouched.

## 2. Server — new module `problem1_rag/notebooks.py`

Router prefix `/notebooks`, mounted in main.py next to the
chat/memory routers. Auth: `require_account_user` on every
route (401 anonymous; 503 unconfigured — anonymous stays
library-less, same as chat sync).

- `GET /notebooks` → `{notebooks: [{id, title, doc_count,
  updated_at}]}` (via `list_notebooks`).
- `POST /notebooks {title}` → 201 the row (title trimmed,
  1–200 chars, else 400).
- `PATCH /notebooks/{id} {title}` → the row, or 404.
- `DELETE /notebooks/{id}` → `{id}`, or 404. (Docs stay.)
- `GET /notebooks/{id}/documents` → `{documents: [doc_id]}`
  (404 when not owned).
- `POST /notebooks/{id}/documents {doc_id}` → `{doc_id}`,
  404 unknown notebook/doc, 400 at the 50-doc cap, 409 when
  already in the notebook (idempotent PUT would hide errors;
  POST + 409 is honest).
- `DELETE /notebooks/{id}/documents/{doc_id}` → `{doc_id}`,
  or 404.
- Supabase failures → 502 (fail-open is wrong here: a
  notebook call that cannot reach the server must not pretend
  success — unlike ask, where the in-memory cache can answer).

### 2.1 Notebook-scoped ask

`POST /qa/ask` gains an optional `notebook_id: str | null`
(request body; the route stays one endpoint).

- When set: the notebook must exist and belong to the caller
  (else 404 — a notebook of another user reads exactly as
  absent); its doc list comes from `list_notebook_documents`
  (fresh from Supabase, not the in-memory cache — a doc added
  on another device counts immediately).
- Retrieval: `retrieve()` gains an optional `doc_ids:
  set[str] | None` parameter; when given, only chunks whose
  doc_id is in the set are scored. Everything else is
  unchanged: top_k=5, threshold 0.12, citations, abstention
  (a question about a doc OUTSIDE the notebook abstains —
  pinned by a test), follow-up rewrite.
- Follow-up history: `_histories` becomes keyed by
  `(user_id, notebook_id)` with `None` = whole library, so a
  follow-up inside a notebook resolves against that
  notebook's previous Q/A and never against the library chat.
  (`_history_for(p, notebook_id=None)`; the anonymous
  module-level `_history` is the `(anon, None)` entry.)
- The response carries `notebook_id` (echoed) so the client
  can show the scope. Empty notebook (0 docs) → 400 "This
  notebook has no documents yet." (distinct from "No documents
  uploaded yet." — the client shows the right hint).

### 2.2 One-click actions — `POST /notebooks/{id}/summary`,
### `/plan`, `/quiz`

One LLM call each, over the notebook's own chunks (all chunk
texts concatenated in chunk order, capped at 12,000 chars;
when the cap cuts a document mid-way, the prompt says the
input is a truncated excerpt — never pretend full coverage).
No LLM available → 503 "No language model is configured."
(not a fake summary). Notebook not owned → 404. Empty
notebook → 400.

- **Summary**: system prompt = "Summarize the documents
  below in {lang}. Lead with the 3–5 most important points
  as a short list, then a concise paragraph per document.
  Only use facts from the documents." Language = the
  request's `lang` ("ar"|"en", default the UI language the
  client sends; invalid → "en"). Returns `{kind: "summary",
  text}`.
- **Plan**: system prompt = "Build a study plan from the
  documents below in {lang}: ordered topics, what to learn
  in each, and one check (a question the student should be
  able to answer) per topic. Only use facts from the
  documents." Returns `{kind: "plan", text}`.
- **Quiz**: system prompt = "Write 5 quiz questions from the
  documents below in {lang}, each with 4 options (A–D) and
  the correct answer marked. Only use facts from the
  documents. Return the questions as a plain list, no extra
  commentary." Returns `{kind: "quiz", text}`. (A structured
  JSON quiz is a follow-up, not v1 — plain text keeps the
  client render trivial and the failure modes visible.)
- All three use problem1's `llm.chat` (failover chain
  included) with `max_tokens=1024`, temperature 0. One
  bounded retry on 429 is the llm.chat default; no extra
  retry loop here.
- The generated text is returned, NOT stored server-side:
  the client appends it as a bot message in the notebook's
  chat thread (see §3), so it persists through chat sync.

## 3. Client — web/index.html

- Sidebar: a "Notebooks" section (دفاتر الملاحظات / Notebooks)
  under the tools nav, above Recent chats: list (title +
  doc count), "+ New notebook" button (name via `prompt()`,
  i18n), per-notebook rename (prompt) + delete (confirm,
  i18n `notebook_delete_q`) — same two-step confirm pattern
  as the doc delete (decision 64): first tap arms, second
  deletes. A notebook's docs are managed inside its view.
- Notebook view (a section like the other tools, opened by
  clicking a notebook): header = title + doc count; doc
  picker = the user's library docs with Add/Remove per doc
  (buttons, i18n); chat area = the notebook's thread (see
  below); composer (same input row style); three action
  buttons above the composer: Summary / Study plan / Quiz
  (ملخص / خطة مذاكرة / اختبار) — disabled with a hint while
  the notebook has 0 docs; while one runs, the button shows
  a spinner state and the others disable (one generation at
  a time per notebook).
- Notebook chat thread: ONE thread per notebook, persisted
  through chat sync (decision 73): session id
  `nb:<notebook-id>`, PUT body carries `notebook_id`
  (new optional field — `chat_sync.py` accepts and stores
  it; `list_sessions` returns it). The thread is listed in
  Recent chats with a notebook marker (title = notebook
  title, i18n suffix or a leading "▤"-style marker — use a
  plain text marker, no emoji in UI chrome per widget rules;
  the list row gets class `notebook-chat`). Clicking it in
  Recent chats opens the notebook view with its messages
  (openChat: when the record carries `notebook_id`, open
  the notebook instead of the main chat log). Messages in
  the thread: user questions (asked with `notebook_id`) +
  bot answers (citations rendered as in the main chat) +
  generated summary/plan/quiz texts (rendered as bot
  messages with a kind label). The thread's `synced` flag
  and delete behaviour are the chat-sync ones (fix-1/2);
  deleting a notebook also deletes its thread (client
  DELETEs `/chat/sessions/nb:<id>` best-effort after the
  notebook DELETE succeeds).
- Asks from the notebook view POST to `/qa/ask` with
  `{question, notebook_id}`; the response's citations render
  as in the RAG tab. Abstention renders the honest
  abstention (never a free-chat fallback inside the notebook
  view — the scope is the point).
- i18n: all new strings in EN + AR (notebooks header, new,
  rename, delete + confirm, add/remove doc, empty-notebook
  hints, the three action labels + running states,
  notebook-chat marker). Language toggle stays in the
  account sheet (decision 71).
- The main Chat tab is untouched. The RAG tab is untouched
  (whole-library ask stays the default there).

## 4. supabase_store.py additions

- `list_notebooks(user_id, token)`, `create_notebook(title,
  user_id, token)`, `rename_notebook(id, title, user_id,
  token)`, `delete_notebook(id, user_id, token)`,
  `list_notebook_documents(notebook_id, user_id, token)`,
  `add_notebook_document(notebook_id, doc_id, user_id, token)`,
  `remove_notebook_document(notebook_id, doc_id, user_id, token)`
  — thin wrappers over the §1 RPCs (same call pattern as
  `list_chat_sessions` / `upsert_chat_session`: PostgREST
  `/rest/v1/rpc/<name>` with the caller's JWT, `SupabaseError`
  on failure; a 404-style empty return maps to None).
- `upsert_chat_session` gains an optional `notebook_id`
  argument (passed through to the RPC when present; the RPC
  signature gains `p_notebook_id text default null` and the
  column `notebook_id text` is added to `chat_sessions` by
  the §1 SQL file — `alter table … add column if not
  exists`). `list_chat_sessions` returns it.
- `FakeSupabase` (tests) gains the notebooks tables + all
  §1 RPC handlers with the same ownership rules (403 on
  mismatch, 404-style empty when not owned, cap enforcement,
  cascade on notebook delete).

## 5. Tests

- `problem1_rag/tests/test_notebooks.py` (new): CRUD +
  ownership (cross-user notebook → 404 everywhere; add a
  doc the caller does not own → 404; cap 50 → 400; delete
  notebook leaves library docs intact; deleting a library
  doc removes it from the notebook — FK cascade via the
  fake); notebook-scoped ask (answer cites only notebook
  docs; out-of-notebook question abstains; empty notebook →
  400; per-notebook follow-up history does not leak into the
  library history); the three actions (mocked llm.chat:
  summary/plan/quiz return shaped text; no-LLM → 503;
  truncation note present when the cap cuts).
- `retrieve()` doc-filter unit tests (in the existing
  retrieval tests or the new file): a question whose best
  chunk is outside the set abstains; inside the set answers.
- `test_chat_sync.py` extended: `notebook_id` round-trips
  through upsert/list; a session without it is unchanged.
- jsdom harness (new, `~/workspace/test-notebooks-ui.js` —
  kept in ~/workspace, /tmp is wiped): notebook list renders
  + create (prompt stubbed) + open view + add/remove doc
  buttons call the right endpoints + scoped ask posts
  `notebook_id` + the three action buttons POST and render
  the result as a bot message + notebook thread appears in
  Recent chats with the marker + clicking it opens the
  notebook view + delete notebook confirms and removes it.
  Control run on the pre-75 tree: the new checks fail.
- No P2/P3/P4/P5 changes. Full suite must stay green.

## 6. SQL run + push + live verification

- `supabase_schema_75.sql` runs live in the SQL editor
  (browser task; verify: both tables, all 7 RPCs SECURITY
  DEFINER, grants) — the app 502s notebook calls until it
  runs, so it runs BEFORE the push (decision-70 pattern).
- Full suite green → push (secret scan first) → wait ~90 s
  → live verify with the version gate (hard refresh):
  1. Create notebook "Physics" (A, Google), add 2 library
     docs, ask a question answerable from doc 1 → cites doc
     1 only; ask about a doc NOT in the notebook → abstains.
  2. Summary + plan + quiz generate (Arabic when the UI is
     Arabic) and appear in the thread; reload → thread
     persists (sync).
  3. Device 2 (fresh profile): the notebook + its thread
     appear; a question asked there shows in the thread on
     device 1 after reload.
  4. Cross-user: B's notebook list is empty; B asking with
     A's notebook id → 404; deleting A's notebook leaves
     A's library docs intact.
  5. Cleanup: delete the test notebook + its thread; both
     libraries empty; no card, nothing paid.

## 7. Honest limits (v1)

- Notebook chat is one thread per notebook (not one thread
  per question) — a long notebook thread is capped at 200
  messages like every chat (decision 73).
- The three actions generate plain text, not interactive
  flashcards/quizzes (Flashcards + Anki is decision 78) and
  not audio (decision 76).
- The 12,000-char context cap means a big notebook's
  summary/plan/quiz sees an excerpt, stated in the prompt;
  the scoped ASK has no such cap (retrieval is top-5 over
  all the notebook's chunks).
- The UI delete menu limitation stands (decision 73): the
  cloud browser cannot open long-press/right-click menus,
  so live verification of the notebook delete uses the
  two-step in-page confirm (decision 64 pattern), which the
  automation CAN click.
