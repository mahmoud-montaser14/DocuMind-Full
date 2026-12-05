# Decision 70 — design: user accounts on Supabase Auth

Status: BUILT 2026-12-05, PUSHED 146ab31; live verification
2026-12-05 found one real bug (HTTP 409 on same-filename
uploads across users — the decision-69 unique constraint was
never dropped) — fixed in the working tree (SQL + fake +
regression test + two UI nits), re-verification pending. Read
decision 69 (`docs/decision-69-design.md`, `docs/decisions.md`
entry 69, `problem1_rag/supabase_schema.sql`) first — this design
extends exactly that code and changes none of its guarantees.

## 0. What is true today (verified from the code, not assumed)

### 0.1 The library is shared and anonymous

- `problem1_rag/app.py`: module-level `store = VectorStore()`
  (one store for every visitor of the instance), module-level
  `_history` (one last-Q/A pair for every visitor), module-level
  `_loaded_files`. No token, no user concept anywhere.
- `problem1_rag/supabase_store.py`: every Supabase call uses the
  **service_role key** (`apikey` + `Authorization: Bearer
  <service key>`). RLS is on with NO policies, so only the
  service role can touch `documents` / `chunks` / the bucket.
- `main.py`: mounts the four routers + static `web/index.html`.
  No auth middleware, no config endpoint.
- `web/index.html` (1,853 lines): a single `api(path, options)`
  helper (line 801) does `fetch` with no auth headers; no login
  UI exists (grep for `auth|Auth|login` returns nothing).
  localStorage keys in use: `documind-lang`, `documind-chats`
  (recent chats, this browser/device only). `/qa/*` calls:
  `POST /qa/upload` (line 898), `GET /qa/documents` (924),
  `DELETE /qa/documents/<id>` (946), `POST /qa/ask` (974, and
  the chat's two abstention call sites ~1711/1780). The chat's
  doc step calls `/qa/ask` when docs exist and feeds the
  abstention `retrieved` chunks to the free chat (decision 40),
  gated by `docContextRelevant` (decision 64).
- `problem1_rag/tests/test_supabase_store.py`: `FakeSupabase`
  (in-memory documents/chunks/objects behind
  `httpx.MockTransport`); tests import `store` from
  `problem1_rag.app` directly (`test_problem1.py:14`), so the
  module-level name `store` must keep existing.
- `.env.example` already carries the placeholders
  `SUPABASE_URL`, `SUPABASE_ANON_KEY`,
  `SUPABASE_SERVICE_ROLE_KEY` (decision 69, §4.6 — the anon key
  was explicitly "reserved for decision 70 client auth").
- Baseline: targeted P1 run before designing (`-k
  "documents_lists or upload"`) → **10 passed**. Full suite on
  the decision-69 tree: **526 passed, 10 skipped**.
- The library is EMPTY (decision-69 test doc deleted live;
  verified 2026-12-05 ~02:13 EET). No user data exists to
  migrate — see §7 for the (trivial) backfill rule.

### 0.2 The cross-user leak that already exists

`_history` is global: today, if two people use one instance,
user B's follow-up rewrite prompt can contain user A's previous
question and answer (sent to the LLM). Harmless when the app has
one user; a real privacy bug the moment accounts exist. The
build partitions history per user (§3.4) — small, in the doc
path, in scope.

## 1. Decisions taken in this design

### 1.1 Sign-in methods: Google OAuth (primary) + email+password (fallback). No magic link.

- **Google OAuth first.** One click, no password to forget, no
  email round-trip, no rate limit on sign-ins. Mahmoud already
  signs in with Google everywhere (Supabase, Vercel, GitHub via
  Google this week), and social login is what users expect from
  a competitive product. Setup needs a Google Cloud OAuth client
  (free, no card) — §5.
- **Email + password as fallback** for users without Google.
  Supabase built-in, no extra setup. Email confirmation stays ON
  (the default): a new account confirms by email before its
  first sign-in. The built-in mailer is rate-limited on the free
  tier (tens of emails per hour — enough at this scale); if it
  ever bites, the escape hatch is a custom SMTP (Gmail app
  password, free) — NOT part of this decision.
- **Magic link NOT shipped.** It has the same email dependency
  as password sign-in, worse UX for a chat app (an email
  round-trip on every login), and adds nothing over password.
  It is one provider toggle to add later.

### 1.2 Trust model: server verifies the token AND the database enforces ownership (hybrid, defence in depth)

Two layers, each sufficient to stop a leak on its own:

1. **Server verifies the JWT.** `GET {SUPABASE_URL}/auth/v1/user`
   with `apikey: <anon key>` + `Authorization: Bearer <user
   token>` returns the user `{id, email}` or 401. This is
   GoTrue's authoritative check — signature + expiry validated
   by Supabase itself. The result is cached in memory keyed by
   SHA-256(token), 5-minute TTL, so a chat session's repeated
   calls cost one Auth round-trip per token per 5 minutes.
   **No PyJWT, no `cryptography`, no hand-rolled RS256
   verification** — neither is in `requirements.txt`, and JWT
   crypto is exactly the code that must not be written by hand.
   Fail-CLOSED: Auth 5xx / unreachable → HTTP 502 "could not
   verify session" (never fail-open into someone else's library).
2. **Every Supabase call carries the user's JWT, so RLS
   enforces.** PostgREST and Storage calls switch from the
   service_role key to `apikey: <anon key>` +
   `Authorization: Bearer <user token>`. RLS policies on
   `documents` / `chunks` / `storage.objects` compare
   `auth.uid()` to the row's `user_id` (§2). Even a server bug
   that forgot a `user_id` filter cannot return another user's
   rows — PostgREST would filter them out. The `ingest_document`
   RPC stays `SECURITY DEFINER` (it must write through RLS) but
   now takes `p_user_id` and raises unless
   `auth.uid() = p_user_id` (§2) — a SECURITY DEFINER function
   bypasses RLS, so the check inside it is mandatory, not
   decorative.

**Consequence, stated plainly:** after this decision the
service_role key is UNUSED at runtime on request paths (kept in
Vercel for future admin/maintenance only). `SupabaseStore`
methods REQUIRE a user token when configured; they must NOT
silently fall back to the service key — a call without a token
while configured is a 401 at the API layer, never a
service-role read.

Why not service-role + server-side filtering alone? One
forgotten filter is a leak, with nothing behind it. Why not
user-JWT-only without server verification? The server still
needs a TRUSTED user id for the in-memory store partition and
the Q4 history partition (§3.4) — a client-sent `user_id` is
never trusted. Both layers it is.

### 1.3 Auth is on exactly when Supabase is configured

- Supabase **unconfigured** (no URL / no service key, as in
  every existing test and local run): behaviour is byte-identical
  to today — anonymous `/qa/*`, disk path, no token, no Auth
  call. This is constraint (c) and the regression gate.
- Supabase **configured**: the durable library is per-user by
  construction, so `/qa/*` requires a valid token. Anonymous →
  HTTP 401 `{"detail": "Sign in to use your document library."}`.
  There is no separate "auth on/off" flag to forget — one
  condition, `supabase.enabled()`, already exists.

### 1.4 What gets auth, what stays open

| Endpoint | Auth when Supabase configured | Notes |
|---|---|---|
| `GET /health` | Open | Reveals only LLM availability. |
| `GET /config` (new, §3.5) | Open | Public values only (URL + anon key). |
| `POST /qa/upload` | **Required** | 401 without/invalid token. |
| `GET /qa/documents` | **Required** | Lists only the caller's docs. |
| `DELETE /qa/documents/{doc_id}` | **Required** | Another user's doc_id → 404, same as unknown (never reveal existence). |
| `POST /qa/ask` | **Required** | Asks only the caller's store. |
| `POST /agent/chat` (+ `free: true`) | Open | Tutor + free chat stay public. |
| `POST /agent/upload`, `/agent/upload_chunk`, `GET/DELETE /agent/doc` | Open | Tutor docs are per-session, in-memory, separate store. Out of scope. |
| `POST /audio/jobs`, `GET /audio/jobs/{id}` | Open | Audio notes are not in the library (their transcripts become library docs only via `/qa/upload`, which is authed). |
| `POST /learn/simplify` | Open | Stateless. |
| Static `web/index.html` | Open | The UI decides what to show from `/config` + session. |

The chat's doc step (§4.4) is the only crossing: it calls
`/qa/ask`, which is authed, so the UI simply does not make
that call when signed out — no 401 ever surfaces in the chat
flow. A 401 from any `/qa/*` call is treated by the UI as
"signed out" (clear session, fall through), never as an error
bubble.

## 2. Schema (run once, Supabase SQL editor — extends decision 69)

```sql
-- Decision 70: per-user ownership. The library is EMPTY, so the
-- backfill rule is a DELETE, not a migration (see §7): any row
-- with no owner is an orphan test row and is dropped.

-- 1. Owner column + composite identity on documents.
alter table public.documents add column if not exists user_id uuid;
delete from public.documents where user_id is null;  -- chunks CASCADE
alter table public.documents alter column user_id set not null;
alter table public.documents drop constraint if exists documents_pkey;
alter table public.documents add primary key (user_id, doc_id);

-- 2. Same on chunks (chunk_id alone is NOT unique across users:
-- two users uploading "notes.txt" build the same "notes.txt#c0").
alter table public.chunks add column if not exists user_id uuid;
-- chunks of deleted docs are already gone (CASCADE on the old FK);
-- any stragglers with no owner go the same way:
delete from public.chunks where user_id is null;
alter table public.chunks alter column user_id set not null;
alter table public.chunks drop constraint if exists chunks_pkey;
alter table public.chunks add primary key (user_id, chunk_id);
alter table public.chunks drop constraint if exists chunks_doc_id_fkey;
alter table public.chunks add constraint chunks_owner_fkey
  foreign key (user_id, doc_id)
  references public.documents (user_id, doc_id) on delete cascade;
drop index if exists chunks_doc_idx;
create index if not exists chunks_owner_idx
  on public.chunks (user_id, doc_id, chunk_index);
create index if not exists documents_owner_updated_idx
  on public.documents (user_id, updated_at) where deleted_at is null;

-- 3. RLS policies: the caller sees only their own rows.
-- (RLS is already ON from decision 69; there are still no
-- policies for anon, so anon gets nothing.)
create policy "users own their documents" on public.documents
  for all to authenticated
  using (auth.uid() = user_id) with check (auth.uid() = user_id);
create policy "users own their chunks" on public.chunks
  for all to authenticated
  using (auth.uid() = user_id) with check (auth.uid() = user_id);

-- 4. Grants (decision-69 lesson: raw-SQL tables carry NO
-- grants; without these, authenticated gets "permission denied"
-- even with a passing policy).
grant select, insert, update, delete
  on public.documents, public.chunks to authenticated;
grant execute on function
  public.ingest_document(text, text, text, text, integer, jsonb)
  to authenticated;

-- 5. Ingest RPC: take the owner, enforce it inside (SECURITY
-- DEFINER bypasses RLS, so this check is the enforcement).
create or replace function public.ingest_document(
  p_user_id uuid, p_doc_id text, p_saved_name text,
  p_original_name text, p_mime text, p_size_bytes integer,
  p_chunks jsonb
) returns void as $$
begin
  if auth.uid() is distinct from p_user_id then
    raise exception 'ingest_document: user mismatch';
  end if;
  delete from public.chunks
    where doc_id = p_doc_id and user_id = p_user_id;
  insert into public.documents
    (user_id, doc_id, saved_name, original_name, mime,
     size_bytes, chunk_count, deleted_at)
  values
    (p_user_id, p_doc_id, p_saved_name, p_original_name, p_mime,
     p_size_bytes, jsonb_array_length(p_chunks), null)
  on conflict (user_id, doc_id) do update set
    saved_name = excluded.saved_name,
    original_name = excluded.original_name,
    mime = excluded.mime, size_bytes = excluded.size_bytes,
    chunk_count = excluded.chunk_count, deleted_at = null;
  insert into public.chunks (user_id, chunk_id, doc_id, chunk_index, text)
    select p_user_id, p_doc_id || '#c' || (v.i)::text,
           p_doc_id, v.i, v.t
    from jsonb_to_recordset(p_chunks) as v(i int, t text);
end; $$ language plpgsql;
-- SECURITY DEFINER + grants stay as decision 69 set them; the
-- new signature needs its own execute grant (done in §4 above).
-- NOTE: changing the signature orphans the old 6-arg function;
-- drop it so no caller can ingest without an owner:
drop function if exists
  public.ingest_document(text, text, text, text, integer, jsonb);

-- 6. Storage policies: objects live under <user_id>/<saved_name>,
-- so the first path segment IS the owner. (storage.foldername
-- returns text[]; [1] is the first segment.)
create policy "users own their objects" on storage.objects
  for all to authenticated
  using (bucket_id = 'documind-uploads'
         and (storage.foldername(name))[1] = auth.uid()::text)
  with check (bucket_id = 'documind-uploads'
         and (storage.foldername(name))[1] = auth.uid()::text);
```

Tables: same `documents` / `chunks`; bucket same
`documind-uploads`; RPC `ingest_document` gains `p_user_id`.
No new table is needed: there is no server-side session or
profile table in this decision (GoTrue owns users).

## 3. Python module sketch

### 3.1 New module `problem1_rag/auth.py` (not an extension of `supabase_store.py`)

Justification: `supabase_store.py` is the *data* client
(PostgREST/Storage); verification is a different concern (GoTrue
+ request identity) with a different failure contract
(fail-closed vs fail-open). One module per concern, per the
per-problem self-contained style (decision 33).

```python
"""Supabase Auth verification for Problem 1 (decision 70).

The server never trusts a client-sent user_id. A request is
authenticated by asking GoTrue itself: GET {SUPABASE_URL}
/auth/v1/user with the anon key + the caller's Bearer token.
Result cached 5 min keyed by SHA-256(token). Unconfigured
Supabase -> anonymous principal, behaviour byte-identical.
"""
from __future__ import annotations

import hashlib, os, time
import httpx
from fastapi import HTTPException
from .logging_config import logger

_CACHE_TTL = 300.0  # seconds

class Principal:
    """Who the caller is: user_id/email/token, or anonymous."""
    def __init__(self, user_id=None, email=None, token=None):
        self.user_id = user_id; self.email = email; self.token = token
    @property
    def anonymous(self): return self.user_id is None

class AuthUnavailable(RuntimeError):  # GoTrue 5xx/unreachable -> 502

def auth_enabled() -> bool:
    """Same condition as SupabaseStore.enabled(): URL + service
    key configured (the service key proves the project exists;
    the anon key is what request paths actually send)."""
    ...

def verify_token(token: str, client=None) -> Principal:
    """GoTrue userinfo, cached. Raises AuthUnavailable on 5xx /
    network error; returns anonymous on 401 (bad token). Never
    logs the token (only its SHA-256 prefix)."""

def require_library_user(request) -> Principal:
    """FastAPI dependency for /qa/*. Unconfigured -> anonymous.
    Configured + missing/invalid token -> 401. Auth outage -> 502."""
```

### 3.2 `supabase_store.py` changes (user-scoped, token-carried)

- `SupabaseStore.__init__` gains the anon key (from env
  `SUPABASE_ANON_KEY`, already a placeholder in `.env.example`).
- `_headers(token)`: `{"apikey": anon_key, "Authorization":
  f"Bearer {token}"}`. **No service-key fallback on request
  paths** — a call without a token while configured is a caller
  bug, surfaced loudly, not silently upgraded.
- Watermark becomes per-user: `_watermarks: dict[str,
  tuple[str, datetime]]` keyed by `user_id`.
- Every method gains `(user_id, token)` and scopes its query:
  `max_updated_at(user_id, token)` adds `user_id=eq.<uuid>`;
  `live_documents` / `changed_documents` / `get_document`
  filter `user_id`; `chunks_for` filters `user_id` too
  (defence in depth — RLS would filter anyway);
  `put_object` / `delete_object` use the namespaced key
  `f"{user_id}/{saved_name}"`; `ingest` sends `p_user_id`;
  `soft_delete` adds the `user_id` filter so one user cannot
  soft-delete another's doc by name.
- `sync(store, loaded_files, user_id, token)` and
  `load_all(store, loaded_files, user_id, token)` keep their
  signatures' shape, extended. `sync` still never raises.
- `saved_name` stays the BARE `<8-digit>_<original>` (disk-path
  and `_loaded_files` semantics unchanged); the Storage object
  key is derived in code as `f"{user_id}/{saved_name}"` — no new
  column.

### 3.3 Hook points in `problem1_rag/app.py` (exact)

1. **Import**: `from .auth import Principal, require_library_user`
   next to the `supabase_store` import.
2. **Stores become per-user, names kept**: keep module-level
   `store = VectorStore()` (the anonymous store — existing tests
   import it) and add `stores: dict[str, VectorStore] = {}` plus
   `_histories: dict[str, list] = {}` and
   `_loaded_files_by_user: dict[str, set[str]] = {}`. Helper
   `_store_for(p: Principal)` returns `store` (+ the module
   `_history` / `_loaded_files`) when `p.anonymous`, else the
   per-user entries. Every current use of `store`, `_history`,
   `_loaded_files` goes through the helper — the *endpoints*
   change, the retrieval/generation code does not.
3. **`upload(files, user: Principal = Depends(require_library_user))`**:
   Supabase path uses `user.user_id` / `user.token` for
   `put_object` / `ingest`; memory indexing goes to
   `_store_for(user)`. Unconfigured path unchanged.
4. **`list_documents(user=...)`**: `_sb.sync(_store_for(user), ...,
   user.user_id, user.token)` then that store's `.documents()`.
5. **`delete_document(doc_id, user=...)`**: Supabase lookup
   scoped by user; a row belonging to someone else is treated
   exactly as absent → falls through to the 404 path.
6. **`ask(req, user=...)`**: sync + retrieve + history all on
   `_store_for(user)` / `_histories[user_id]`; the abstention
   `retrieved` payload is therefore that user's chunks only.
7. **Response shapes unchanged.** 401 body is FastAPI's
   `{"detail": "Sign in to use your document library."}`.

### 3.4 `main.py`: one new route

```python
@app.get("/config")
def config():
    # Public values only. The anon key is public by design (every
    # Supabase JS app ships it); the service key is never here.
    from problem1_rag.supabase_store import supabase as _sb
    if not _sb.enabled():
        return {"supabase_configured": False,
                "supabase_url": None, "supabase_anon_key": None}
    return {"supabase_configured": True,
            "supabase_url": _sb.url, "supabase_anon_key": _sb.anon_key}
```

The UI reads `/config` on load: `supabase_configured == False`
→ today's anonymous behaviour everywhere. `True` → the library
UI requires a session (§4).

## 4. UI sketch (`web/index.html`)

No supabase-js: raw `fetch` to GoTrue REST (same no-new-
dependency principle as decision 69). The browser gets the
URL + anon key from `GET /config`.

### 4.1 Session handling

- localStorage key **`documind-auth`**:
  `{access_token, refresh_token, user: {id, email}, expires_at}`.
- `api()` attaches `Authorization: Bearer <access_token>` to
  every `/qa/*` call when a session exists. On a 401 it
  refreshes once (`POST {url}/auth/v1/token?grant_type=
  refresh_token`, body `{refresh_token}`, header `apikey:
  <anon key>`) and retries once; a second 401 clears the
  session and the call is treated as signed-out (fall through,
  §4.4), never as an error bubble. Before a `/qa/*` call, if
  `expires_at` is < 60 s away, refresh first.
- Google sign-in: redirect to
  `{url}/auth/v1/authorize?provider=google&redirect_to=
  {origin}/`. On load, parse `location.hash`
  (`#access_token=...&refresh_token=...&expires_in=...&
  token_type=bearer&type=signup`) into the session, then
  `history.replaceState` to strip the hash — a token must never
  sit in a shareable URL.
- Email sign-up: `POST {url}/auth/v1/signup` `{email, password}`
  (apikey header) → with confirmation ON the response has no
  session; show "check your email". Email sign-in: `POST
  {url}/auth/v1/token?grant_type=password` → session.
  Sign-out: best-effort `POST {url}/auth/v1/logout` + clear
  localStorage. Minimum password 6 characters (Supabase
  default — the form says so).

### 4.2 Screens (ChatGPT-style, bilingual EN/AR like the rest)

- **Topbar**: signed out → a "Sign in" button; signed in →
  the user's initial in a circle + email in a tooltip + "Sign
  out". (`syncTopbar()` extended; no new layout.)
- **Auth modal** (one overlay, two tabs): "Sign in" /
  "Create account". Google button on top ("Continue with
  Google"), divider, email + password fields, submit, error
  line (wrong password / email already registered / check your
  inbox), close button. Reuses the existing modal/button CSS;
  no new page.
- **Unauthenticated visitor**: chat, tutor, audio and
  simplifier work exactly as today. The Document Q&A tab shows
  a sign-in prompt in place of the upload/ask controls (upload
  button disabled with a note). Recent chats (localStorage)
  still work — server-side chat history is NOT part of this
  decision (see §6).

### 4.3 i18n keys (EN + AR, same `I18N` dict)

`auth_sign_in`, `auth_sign_up`, `auth_sign_out`,
`auth_create_account`, `auth_have_account`,
`auth_no_account`, `auth_email`, `auth_password`,
`auth_password_min`, `auth_google`, `auth_or`,
`auth_signing_in`, `auth_check_email`,
`auth_invalid` (wrong email or password),
`auth_email_exists`, `auth_need_sign_in`
("Sign in to use your document library"),
`auth_session_expired`, `auth_welcome` ("Signed in as {email}"),
`auth_sign_out_done`. Arabic translations in the same words
the UI already uses for the RAG tab.

### 4.4 Decision-64 gate / free-chat doc context, per user

Logic unchanged, data per-user: the gate runs on the
abstention `retrieved` chunks of THAT user's `/qa/ask` — a
signed-in user's doc context can only ever be their own
documents, because the store it came from is theirs. A
signed-out user has no doc context at all: the chat skips the
`/qa/ask` step entirely and answers from search/knowledge,
with the same "Not verified" honesty. The tutor's
per-session doc is unaffected (separate store, open).

## 5. Setup steps that need a browser task

1. **Run the §2 SQL** in the Supabase SQL editor (one paste,
   in order) and confirm no errors. Verify afterwards:
   `select * from pg_policies where tablename in
   ('documents','chunks')` shows the two policies, and the
   Storage policy exists on `storage.objects`.
2. **Supabase Dashboard → Authentication → Providers →
   Google**: create the Google Cloud OAuth client first
   (console.cloud.google.com, free, no card: new project or an
   existing one → OAuth consent screen → Credentials → OAuth
   client ID, web application, authorised redirect URI
   `https://pjwyhlzimwurirqnooyd.supabase.co/auth/v1/callback`),
   then paste the client ID + secret into Supabase and enable
   the provider. Leave the Email provider on with Confirm email
   ON (default).
3. **Authentication → URL Configuration**: Site URL
   `https://docu-mind-full.vercel.app`; Redirect URLs add
   `https://docu-mind-full.vercel.app/**` (and
   `http://localhost:8000/**` for local dev).
4. **Vercel → docu-mind-full → Environment Variables**: add
   `SUPABASE_ANON_KEY` (Production + Preview). It is a public
   key; add it as a plain variable. No other new env var. No
   redeploy for the SQL; the app deploy comes with the push.
5. **Not now:** custom SMTP (only if the built-in mailer
   rate-limits), magic-link toggle, httpOnly-cookie sessions.

## 6. Tests to add

New file `problem1_rag/tests/test_auth.py`, plus extensions to
the `FakeSupabase` in `test_supabase_store.py` (it gains a
`users` concept: rows carry `user_id`, its handlers parse the
`Authorization: Bearer <fake-user-id>` token and enforce the
owner checks in Python — a test-double of the RLS policies —
and a fake `GET /auth/v1/user` endpoint returning
`{id, email}` or 401). No network, no real project. Existing
tests are untouched; they exercise the unconfigured path.

1. **Unconfigured byte-identical**: with Supabase disabled,
   all `/qa/*` endpoints accept no token, never call Auth, and
   the full P1 suite passes unchanged (the regression gate).
2. **Anonymous 401**: with Supabase configured (fake), each of
   upload / documents / ask / delete without a token → 401;
   with a garbage token → 401; with an expired token → 401
   (fake userinfo returns 401 for it).
3. **Isolation (the core test)**: user A and user B each upload
   `notes.txt` (same name, different content). Both succeed.
   Each `GET /qa/documents` lists only their own doc; each
   `/qa/ask` cites only their own chunks; A deletes
   `notes.txt` → B's doc is untouched and still listed; A
   asking after B's upload never sees B's text (assert on the
   abstention `retrieved` payloads).
4. **No cross-user delete/soft-delete**: A calling DELETE on a
   doc_id that exists only for B → 404; B's row and Storage
   object untouched (assert on the fake's tables/objects).
5. **Token verification**: userinfo called once per token per
   TTL (assert on the fake's call log — two `/qa/ask` calls,
   one userinfo call); after TTL expiry it is called again; a
   500 from userinfo → 502 on the endpoint; userinfo
   unreachable → 502; the token itself is never in any log
   (extend the decision-69 no-leak grep check to `Authorization`
   headers and the new module).
6. **RLS simulation**: the fake enforces owner checks in its
   handlers (GET with another user's token returns empty/404;
   RPC with `p_user_id` ≠ token user is rejected; Storage PUT
   under another user's prefix is rejected). PLUS a static
   test that `supabase_schema.sql` contains the policy names
   and the `auth.uid() = user_id` clauses (guards SQL drift).
   Honest limit, stated in the test file: true RLS enforcement
   can only be proven against the live project — the live
   checklist (§8) does that with two real users over curl.
7. **Per-user stores**: two users' uploads in one process land
   in separate `VectorStore`s (assert via the new accessor);
   the anonymous `store` is untouched by user uploads, and a
   user upload never appears in it.
8. **History partition**: user A's follow-up rewrite prompt
   contains only A's previous Q/A (stub the LLM rewrite and
   assert; B's question text absent).
9. **Namespaced Storage keys**: upload writes the object at
   `<user_id>/<8-digit>_<original>`; delete removes exactly
   that key.
10. **UI (jsdom, same harness style as decisions 62–65)**:
    sign-in modal renders EN + AR; `api()` attaches the token
    to `/qa/*` calls and to nothing else; a 401 clears the
    session and the chat falls through to the free chat with no
    error bubble; signed-out RAG tab shows the sign-in prompt.

Verification for the build (mirrors decisions 62–69): P1
suite + new file green; full suite green before push; then a
live check on Vercel (§8).

## 7. Migration path

**There is nothing to migrate.** The decision-69 library is
empty (verified live 2026-12-05 ~02:13 EET — the test doc was
deleted and no user document persists anywhere), and the
Storage bucket holds no objects. The §2 SQL therefore runs on
empty tables: `add column user_id` → `delete ... where
user_id is null` deletes zero rows → `set not null` and the
composite PKs apply cleanly. The DELETE is the backfill rule,
documented in the SQL itself: if a row ever existed with no
owner by the time the SQL runs, it is an orphan test row and
is dropped with its chunks (CASCADE) — it cannot belong to a
real user, because accounts do not exist yet. Users re-upload
after this deploys, exactly as they did for decision 69.

## 8. Risks

- **Tokens in localStorage.** A stored access token is
  readable by any script on the page — the standard
  Supabase-JS approach, and the app escapes user content
  (`esc()`) everywhere, but one future unescaped render would
  leak sessions. httpOnly-cookie sessions would need a server
  session layer; noted as future hardening, not this decision.
  Mitigation in this decision: tokens never appear in logs,
  URLs (hash stripped after OAuth), or error messages.
- **Google OAuth setup is fiddly.** A wrong redirect URI or an
  unpublished consent screen fails at login with a generic
  Google error. The live checklist must include a real Google
  sign-in, not just email+password.
- **Email confirmation rate limits.** The free-tier built-in
  mailer (tens of emails/hour) is enough for now; a sign-up
  burst would queue/fail confirmations. Custom SMTP (Gmail app
  password, free) is the documented escape hatch.
- **Auth outage = library outage (by design, fail-closed).**
  If GoTrue is down, `/qa/*` 502s even though PostgREST is
  fine. Strictly safer than failing open; stated honestly.
- **Per-user stores grow instance memory.** Each user who
  touches an instance loads their library into it (~1 GB
  Vercel limit). Fine at personal scale; no eviction in this
  decision — if it bites, a later decision adds LRU eviction.
- **Token expiry mid-session.** Access tokens live 1 h
  (Supabase default). The refresh-on-401 + pre-emptive
  refresh (§4.1) must work or users get random sign-outs
  mid-chat — the jsdom test (§6.10) pins the flow.
- **`/config` exposes the anon key.** Public by design (every
  Supabase JS app ships it); the service key is never there.
  Say it plainly so nobody "fixes" it later.
- **Two users, same filename.** Handled by the composite PK
  (§2) — but the UI's doc list shows bare filenames, so two
  users never see each other's anyway; within one user's
  library the old last-write-wins rule (decision 69, §5.5)
  still applies.

## 9. Deliberately NOT changed

- Scoring, chunking, response shapes, the decision-64
  relevance gate's logic, the decision-69 watermark sync's
  shape (now per-user), the disk path when unconfigured.
- Chat / tutor / audio / simplifier stay open (no accounts
  needed to talk to the app — only the library is private).
- Recent chats stay in localStorage (device-only); server-side
  chat history is a later decision, not this one.
- No supabase-js, no new dependency (PyJWT deliberately not
  added — verification goes through GoTrue userinfo, §1.2).
- No server-side user/profile table; no roles or admin users.
- The tutor's per-session doc store is untouched.
- The service_role key stays in Vercel (unused at runtime
  after this decision) for future admin/maintenance.

## 10. Draft decisions.md entry (for the build)

### 70. User accounts on Supabase Auth (design 2026-12-05).

Problem: the decision-69 library is one shared anonymous
index — every visitor sees every document. Fix: Google OAuth
(primary) + email+password (fallback) via Supabase Auth, raw
GoTrue REST (no supabase-js, no new dependency). Trust is two
layers: the server verifies each request's token against
GoTrue userinfo (cached 5 min by token hash, fail-closed with
502 on outage) AND every Supabase call carries the user's JWT
so RLS enforces ownership (`auth.uid() = user_id` policies on
`documents`/`chunks`, Storage objects under
`<user_id>/<saved_name>`; the `ingest_document` RPC takes
`p_user_id` and raises on mismatch). Tables gain `user_id`
with composite PKs `(user_id, doc_id)` / `(user_id,
chunk_id)`; the in-memory store and the Q4 history are
partitioned per user (the global history was a cross-user
leak). `/qa/*` requires a token when Supabase is configured
(401 anonymous); unconfigured behaviour is byte-identical.
Chat/tutor/audio/simplifier stay open; signed-out chat skips
the doc step. New `GET /config` serves the public Supabase
URL + anon key to the UI. Migration: none — the library is
empty, so the backfill rule is a DELETE of ownerless rows.
Verification: [new tests + full suite numbers at build time];
live check on Vercel (two real users: Google sign-in, each
uploads the same filename, each sees only their own doc,
anonymous gets 401).
