# DocuMind — Supabase migration ledger (single source of truth)

Created §98 (2026-12-07, audit findings F-24 / F-25 / F-28 / F-29 / F-32 / N-28).
Before this file there was no ledger: 15 hand-run SQL files, two of
which redefine the same function, and a live-run status that two
records contradict. **This file is the ledger. If a migration's
status here disagrees with `docs/decisions.md`, `DEPLOY.md` or
`MEMORY.md`, this file wins only after the live check in §2 is
re-run — until then the disagreement itself is the status.**

## How migrations are applied (read first)

- Vercel never runs SQL. Every file is pasted into the Supabase
  dashboard → SQL Editor and run **by hand, one file at a time,
  in the order in §1** — never from the build, never by the app.
- **The SQL editor does NOT roll back on error (F-29).** A file
  can fail halfway: the statements before the error applied, the
  ones after did not. After EVERY run, execute the verification
  queries in §5 for that file. A migration is not "done" until
  its verification queries pass — "Success" in the editor is not
  proof (an RPC's body errors surface only on its first CALL, so
  every new/changed RPC needs a real live call as a smoke test).
- `CREATE OR REPLACE` cannot change a function's return type
  (live 42P13, 2026-12-06 04:22 EET): **DROP the function first**,
  with its exact old signature, then CREATE it.
- Raw-SQL tables carry NO grants: a table created by raw SQL has
  no `service_role` grant until one is written — `service_role`
  bypasses RLS but still needs an explicit GRANT, or the call
  fails with "permission denied" (live, decision 69 and fix
  round 2). Every new table needs its grants in the same file.
- Never edit an existing migration file after it has run live.
  A fix is a NEW file (the `supabase_schema_fix_*` pattern).
  Never run a file twice without checking idempotency: `create
  table if not exists` / `add column if not exists` /
  `create index if not exists` are safe; bare `create function`
  without DROP is not.

## §1 — Run order and status ledger

Order is filename order (DEPLOY.md §5), with the dated fix files
in chronological order after the numbered ones, and the §98
files last. **Never run a file out of order.**

All files live in `migrations/` at the repo root (moved there by the
2026-12-09 restructure from `problem1_rag/`; contents untouched —
applied migrations are records, never edited).

| # | File | What it creates | Status (2026-12-07) | Evidence / note |
|---|---|---|---|---|
| 1 | `supabase_schema.sql` (§69) | `documents`, `chunks`, `ingest_document` RPC, bucket | **APPLIED** | Live library exists; decision 69. |
| 2 | `supabase_schema_70.sql` | Per-user ownership: `user_id` cols, owner RLS policies, `delete_document` RPC | **APPLIED** | Live per-user library; the 2026-12-05 cross-user delete incident happened against these RPCs. |
| 3 | `supabase_schema_73.sql` | `chat_sessions`, `upsert_chat_session` (4-arg), `delete_chat_session` (**hard** delete) | **APPLIED** | `docs/decisions.md` §73: "SQL ran live ~11:43" 2026-12-05. |
| 4 | `supabase_schema_74.sql` | `user_memories`, memory RPCs | **APPLIED** | Memories save/list live; fix rounds 2/3/5 reference the live tables. |
| 5 | `supabase_schema_74_memory_ui.sql` | Typed-memory columns (`memory_type`/`memory_key`/`memory_value`/`confidence`/`is_active`), `user_settings`, typed RPCs | **PARTIALLY APPLIED — columns UNVERIFIED** | F-28. The file's §4 (`set_memory_enabled` TABLE form) did NOT land as written — the live function returned boolean until fix round 2 replaced it (42P13 in the 03:02 run). Whether the five columns exist live was never verified. **Run `supabase_schema_fix_round5_2026-12-06.sql` + its verification queries (see §4).** |
| 6 | `supabase_schema_75.sql` | `notebooks`, `notebook_documents`, notebook RPCs; redefines `delete_document` (cascade out of notebooks) | **APPLIED** | `docs/decisions.md`: "SQL 75 ran live 2026-12-05 ~14:19 EET". |
| 7 | `supabase_schema_78_flashcards.sql` | `flashcards`, flashcard RPCs | **APPLIED** | Flashcards save/list live-verified (§90–§91). |
| 8 | `supabase_schema_80_share_links.sql` | `share_links`, share RPCs | **APPLIED** | Live share-link RPCs failed 400/403 in fix round 2 (2026-12-06) — they exist live. |
| 9 | `supabase_schema_84_unified_modes.sql` | `mode` column on `chat_sessions`; `upsert_chat_session` (6-arg, with `p_mode`) | **APPLIED** | Mode badges live-verified (§84–§97). |
| 10 | `supabase_schema_88_tutor_sessions.sql` | `tutor_sessions` (durable tutor/quiz state) | **APPLIED 2026-12-07 ~19:32 EET** | Verified live: table + service_role grants + 0 policies. |
| 11 | `supabase_schema_91_chat_soft_delete.sql` | `deleted_at` on `chat_sessions`; `upsert_chat_session` (6-arg, clears `deleted_at`); `delete_chat_session` (soft); `restore_chat_session` | **APPLIED** | F-25 settled 2026-12-07 ~19:32 EET: live check returned the `deleted_at` column + the `restore_chat_session` function — §91 ran live (run date/time unknown; the ~04:13 timestamp in DEPLOY.md/MEMORY.md remains unverified as a timestamp). |
| 12 | `supabase_schema_96_orpheus_budget.sql` | `orpheus_daily_usage`, `orpheus_consume` RPC | **APPLIED 2026-12-07 ~19:32 EET** | Verified live: table + function + smoke `orpheus_consume('smoke', 0)` returned allowed=true, used=0. (Function later redefined by #20.) |
| 13 | `supabase_schema_fix_2026-12-06.sql` (fix round 2) | `service_role` table grants (§1), share-RPC EXECUTE (§2), fixed `create_share_link` / `add_memory_typed` / `set_memory_enabled` (§3–§5) | **APPLIED** | First run failed 2026-12-06 04:22 EET at §5 (42P13); re-run with the DROPs succeeded — the live `set_memory_enabled` returns the TABLE form afterwards. |
| 14 | `supabase_schema_fix_round3_2026-12-06.sql` | `authenticated` grant on `user_settings` | **APPLIED** | The memory-save 403 it fixes was verified fixed live after the run. |
| 15 | `supabase_schema_fix_round5_2026-12-06.sql` | Re-applies the five typed-memory columns + `authenticated` grant on `user_memories` | **APPLIED 2026-12-07 ~19:45 EET** | Verified live: 5 columns + authenticated SELECT true. |
| 16 | `supabase_schema_98_audit_events.sql` (§98, N-36) | `audit_events` table + `log_audit_event` RPC | **APPLIED 2026-12-07 ~19:45 EET** | Verified live: 7 columns + function + anonymous smoke test, cleaned up. |
| 17 | `supabase_schema_98_chat_version.sql` (§98, F-31) | `version` column on `chat_sessions`; `upsert_chat_session` (7-arg, RPC-level compare-and-swap) | **APPLIED 2026-12-07 ~19:45 EET** | Verified live: version column + 7-arg function. CAS smoke test NOT run in editor (needs a user JWT — owed from the app after the push). |
| 18 | `supabase_schema_98_share_expiry.sql` (§98, N-19) | `expires_at` on `share_links`; the four §80 share RPCs redefined to return it | **APPLIED 2026-12-07 ~20:00 EET** | Verified live: expires_at default 30d, nullable; pre-existing link row NULL. |
| 19 | `supabase_schema_98_tutor_version.sql` (§98, F-05) | `version` column on `tutor_sessions`; `upsert_tutor_session` (RPC-level compare-and-swap, returns NULL when refused as stale) | **APPLIED 2026-12-07 ~20:00 EET** | Verified live: version column + CAS smoke 1→2→NULL→3, jsonb/column in sync, cleaned up. |
| 20 | `supabase_schema_99_orpheus_quota.sql` (§99, N-23) | `orpheus_quota_limits` (per-model daily per-user limit, dashboard-editable, default 20); `orpheus_user_daily_usage` (per-user per-day counter); `orpheus_consume` redefined (3-arg, returns `allowed, used, daily_limit`); service_role grants incl. the §96 table's missing grant | **APPLIED 2026-12-07 ~20:00 EET — BUGGY, see row 21** | New this round (§99 worker). **Run AFTER §96 (#12)** — it DROPs the §96 `orpheus_consume(text, integer)` first. Structure verified live (2 limit rows, 5 columns, exactly 1 overload) but the functional check FAILED with live error 23502: RETURN QUERY does not exit a PL/pgSQL function, so the anonymous path fell through into the per-user INSERT with NULL user_id, and the cap-failure paths return a second row. App works meanwhile via the in-memory fail-open fallback. Fix in row 21. The limit is changed by editing `orpheus_quota_limits` in the dashboard — no redeploy, no new migration. |
| 21 | `supabase_schema_fix_99_orpheus_return_2026-12-07.sql` (§99 fix, N-23) | `orpheus_consume` redefined (same 3-arg signature and return type) with a bare `RETURN;` after every early `RETURN QUERY` | **APPLIED 2026-12-07 ~20:09 EET** | Verified live: exactly 1 orpheus_consume overload; anonymous call exactly 1 row (allowed=true, daily_limit=80); smoke-user exactly 1 row (allowed=true, used=0, daily_limit=20); dashboard-control proof (limit 5 → 5, restored to 20); N-10 check allowed=true, used=1. |
| 22 | `supabase_schema_fix_100_memory_enabled_return_2026-12-07.sql` (§100, `set_memory_enabled` double-row) | `set_memory_enabled` redefined (same `(uuid, boolean)` signature and TABLE return type) with a bare `RETURN;` after the if-branch `RETURN QUERY` | **APPLIED 2026-12-07 ~22:25 EET — verified live, functional test PASSED ~22:37 EET** | §100 worker, 2026-12-07. Same RETURN QUERY fall-through class as row 21. Live run clean ("Success. No rows returned"); exactly 1 overload, `set_memory_enabled(uuid, boolean)`; `pg_get_functiondef` confirms the live body contains the bare `return;` after the if-branch UPDATE's `RETURN QUERY`. Functional smoke test via the owner's account (his instruction "اعمله الاول"): original `memory_enabled=true` (row existed); two calls in one execution ran clean (final value false as expected); restore call through the function returned exactly ONE row on the UPDATE path (was 2 before the fix); final verification `true` = original — account restored exactly. INSERT path not exercised (row already existed); the bug was in the UPDATE path. Note: the editor shows only the last statement's result grid, so Step 2's first-call and `count(*)` values were not individually visible — the restore call is the direct 1-row evidence. Smoke user `11111111-…` unusable (not in `auth.users`; FK `user_settings_user_id_fkey` REFERENCES `auth.users(id)` → 23503). |

"APPLIED" above means "the tree records a live run or live
behaviour that requires it". It is not a substitute for the §5
verification queries — run those after any future run, and
re-check any row marked APPLIED whose evidence is indirect.

### Order warnings — read before running anything (F-24)

Two pairs of files redefine the same function with the same
signature. The LAST one run wins, silently. Running them in
the wrong order wipes a contract with no error:

- **`upsert_chat_session` (6 args): §84 vs §91.** §84's body
  has no `deleted_at` handling. **§84 must NEVER run after
  §91** — it would restore the upsert without the
  restore-via-PUT contract, and a re-PUT of a deleted chat
  would stop bringing it back. (§91 drops the §84 overload
  first, so §91-after-§84 is the safe direction.)
- **`delete_chat_session` (2 args): §73 vs §91.** §73's body
  is a HARD `delete from public.chat_sessions`. **§73 must
  NEVER run after §91** — deletes would become un-undoable
  again, the exact 2026-12-07 incident.
- **`upsert_chat_session`: §91 (6-arg) vs §98 (7-arg).**
  §98 must run AFTER §91. If §91 runs after §98, two
  overloads (6-arg and 7-arg) both match a 6-key RPC call and
  PostgREST answers 300 "multiple choices" — every chat save
  502s until one overload is dropped.
- **`orpheus_consume`: §96 (2-arg) vs §99 (3-arg).** §99
  DROPs the §96 overload first, so §99-after-§96 is the safe
  direction. **§96 must NEVER run after §99** — it would
  recreate the 2-arg function alongside the 3-arg one, and
  every budget call would 300 "multiple choices" until one
  overload is dropped. (The app's call carries `p_user_id`,
  so it would also fail outright against the 2-arg function
  and fall back to the in-memory counter — fail-open, but
  the durable quota would be off until fixed.)
- Rule of thumb: **never re-run an older migration after a
  newer one that redefines the same function.** The ledger
  order in §1 is the only safe order.

## §2 — The §91 contradiction (F-25): the one live query that settles it

`docs/decisions.md` §91 (line ~6801) says the §91 file is
"FILE ONLY, NOT run live". `DEPLOY.md` §5 and `MEMORY.md` say
it "ran live clean 2026-12-07 ~04:13". Both cannot be true —
and the timestamp is suspicious on its own: `docs/decisions.md`
§94 records that the **code push 3efe5b0 (§90–§93) happened
~04:13 EET** the same morning, so the ~04:13 in `DEPLOY.md`
most likely dates the push, not the SQL run. Nothing in the
tree can settle this — one live query can. Run it verbatim in
the Supabase SQL editor (read-only; it changes nothing):

```sql
select column_name, data_type
  from information_schema.columns
 where table_schema = 'public'
   and table_name = 'chat_sessions'
   and column_name = 'deleted_at';
select proname, pg_get_function_arguments(oid)
  from pg_proc
 where proname = 'restore_chat_session'
   and pronamespace = 'public'::regnamespace;
```

- **Both queries return a row → §91 ran live.** Update this
  ledger (§1 row 11) to APPLIED, fix `docs/decisions.md` §91
  to record the run, and the contradiction is closed.
- **Either query returns nothing → §91 did NOT run live.**
  Then the live `delete_chat_session` is still §73's HARD
  delete, the restore endpoint 404s on every real restore,
  and the §91 file must be run (in order, §1) before the
  restore dialog can work against the server. Also fix
  `DEPLOY.md` §5 and `MEMORY.md`, which currently claim the
  run happened.
- **Needs-Mahmoud:** this query runs against the live
  project, so only he (or the parent with his go-ahead) runs
  it. It is the single most important pending live check in
  this file — the restore contract, the F-26 deleted-list
  endpoint and the §98 version migration all assume §91 is
  live, and none of them can be proven until this is known.

## §3 — Unified grants table (F-32)

The authenticated-vs-service_role confusion recurred live
three times (fix rounds 2, 3, 5). The rule that explains all
three: **service_role bypasses RLS but still needs an
explicit GRANT** (decision-69 lesson), and **a request sent
with a user token runs as `authenticated`, never as
`service_role`** — so a grant to the wrong role fixes
nothing. This table is the single reference; review it
before any new migration (table × role × call source).

| Table / function | `authenticated` | `service_role` | `anon` | Call source |
|---|---|---|---|---|
| `documents` | SELECT/INSERT/UPDATE/DELETE (§70) | ALL (§69) | — | User JWT via PostgREST; service key for anonymous single-user mode |
| `chunks` | SELECT/INSERT/UPDATE/DELETE (§70) | ALL (§69) | — | Same as `documents` |
| `storage.objects` (`documind-uploads`) | ALL, own prefix only (§70 policy) | (bucket: service key) | — | User JWT (Storage policy); service key for anonymous mode |
| `chat_sessions` | SELECT/INSERT/UPDATE/DELETE (§73) | SELECT/INSERT/UPDATE/DELETE (fix round 2 §1) | — | User JWT via PostgREST; service key for anonymous mode |
| `user_memories` | SELECT/INSERT/UPDATE/DELETE (§74; re-asserted fix round 5 §2) | SELECT/INSERT/UPDATE/DELETE (fix round 2 §1) | — | User JWT via PostgREST |
| `user_settings` | SELECT/INSERT/UPDATE/DELETE (§74-memory-UI §3; re-asserted fix round 3) | SELECT/INSERT/UPDATE/DELETE (fix round 2 §1) | — | User JWT via PostgREST |
| `notebooks` | SELECT (§75 §3) | SELECT/INSERT/UPDATE/DELETE (fix round 2 §1) | — | **Service role only in practice** — see §6 (no RLS policies) |
| `notebook_documents` | SELECT (§75 §3) | SELECT/INSERT/UPDATE/DELETE (fix round 2 §1) | — | **Service role only in practice** — see §6 |
| `flashcards` | SELECT/INSERT/UPDATE/DELETE (§78) | SELECT/INSERT/UPDATE/DELETE (fix round 2 §1) | — | User JWT via PostgREST (owner policy, §78) |
| `share_links` | SELECT (§80 §3) | SELECT/INSERT/UPDATE/DELETE (fix round 2 §1) | — | **Service role only in practice** — see §6 |
| `tutor_sessions` | — | SELECT/INSERT/UPDATE/DELETE (§88 §3) | — | Service role only (tutor_store.py) |
| `orpheus_daily_usage` | — | (table grant in §99 file: service_role; see file) | — | Service role only (durable counter, NOT RUN yet) |
| `orpheus_quota_limits` | — | SELECT/INSERT/UPDATE/DELETE (§99) | — | Service role only (dashboard-editable limits; the app never reads this table directly — only the `orpheus_consume` RPC does) |
| `orpheus_user_daily_usage` | — | SELECT/INSERT/UPDATE/DELETE (§99) | — | Service role only (durable per-user counter, NOT RUN yet) |
| `audit_events` | — (RPC only) | SELECT/INSERT (§98) | — | Service role only + `log_audit_event` RPC |
| All `*_document` / memory / chat / notebook / share RPCs | EXECUTE | EXECUTE | — | SECURITY DEFINER; each RPC checks `auth.uid() = p_user_id` inside |
| `orpheus_consume(text, integer, text)` | EXECUTE (§99) | EXECUTE (§99) | — | SECURITY DEFINER; the per-user limit is read from `orpheus_quota_limits` inside — the caller never passes a limit |
| `get_share_link(text)` | EXECUTE | EXECUTE | — | Public lookup: service key, no user token — the token IS the credential |
| `log_audit_event(...)` | EXECUTE | EXECUTE | — | SECURITY DEFINER; same `auth.uid()` check as the other RPCs |

RLS policies (all `auth.uid() = user_id`, `for all to
authenticated`): `documents`, `chunks`, `chat_sessions`,
`user_memories`, `user_settings`, `flashcards`. Tables with
RLS enabled and **no policies at all** — direct reads with a
user token silently return zero rows: `notebooks`,
`notebook_documents`, `share_links`, `tutor_sessions`,
`orpheus_daily_usage`, `audit_events` (see §6).

The live failure pattern to recognise: a 403 "permission
denied for table X" means a **missing GRANT for the role the
request actually runs as** — check this table first, then
check which role the caller is (user token → `authenticated`;
no token → `service_role`). Fix round 2 granted
`service_role` where the caller was `authenticated` (and fix
round 3 corrected it); fix round 3 granted `authenticated`
where the caller was `service_role` would be the mirror
image. Grant BOTH roles when a path is reachable both ways
(the RPCs do this throughout).

## §4 — The §74 memory columns: run fix round 5 (F-28)

`supabase_schema_fix_round5_2026-12-06.sql` re-applies the
five typed-memory columns (`memory_type`, `memory_key`,
`memory_value`, `confidence`, `is_active`) and re-grants the
`authenticated` SELECT. Run it verbatim (it is idempotent),
then run its verification queries verbatim (from the file
tail — also copied here so the checklist is in one place):

```sql
select column_name, data_type from information_schema.columns
  where table_schema = 'public' and table_name = 'user_memories'
  and column_name in ('memory_type', 'memory_key',
    'memory_value', 'confidence', 'is_active')
  order by column_name;
-- must return 5 rows, one per column
select has_table_privilege('authenticated',
  'public.user_memories', 'SELECT');  -- must be true
```

Why this is owed, not optional: the code works today only
through a legacy fallback (`supabase_store.list_memories`
retries with the old columns on a 42703). The fallback is
sound — it retries ONLY on a missing-column error (42703 /
PGRST204 / "column … does not exist"), synthesises the typed
fields to their legacy defaults (`memory_type='general'`,
`is_active=true`), and never masks a permissions failure —
and it is pinned by a regression test
(`tests/problem1_rag/test_fix98_data.py`). But typed writes
(extraction, profile saves via `add_memory_typed`) need the
real columns, and the fallback hides the problem from the
Memory screen. **Live run owed; record the result here when
it happens.**

## §5 — Mandatory post-run checklist (F-29)

After EVERY manual migration run — no exceptions — because
the editor does not roll back on error:

1. **Read the editor output to the end.** A "Success" banner
   with an error above it means the file partially applied.
   Note which statement failed (the error names it).
2. **Run the verification queries for that file** (below).
   A migration is done only when they pass.
3. **Smoke-test every new/changed RPC with a real live
   call** (an RPC's body errors surface only on its first
   CALL — a green editor run proves nothing about the body).
4. **Update §1** with the run date/time and the result.
5. If a statement failed: fix it in a NEW file (never edit
   the file that ran), re-run only the failed part, and
   re-verify — do not re-run the whole file blindly unless
   it is idempotent (check first).

Verification queries per file (verbatim where the file has
them; generic where it does not):

- **`supabase_schema.sql` (§69)** — generic: tables exist
  (`select table_name from information_schema.tables where
  table_schema='public' and table_name in ('documents',
  'chunks')`), function exists (`select proname from pg_proc
  where proname='ingest_document'`), bucket exists
  (`select id from storage.buckets where
  id='documind-uploads'`).
- **`supabase_schema_70.sql`** — generic: `user_id` columns
  exist on `documents`/`chunks`; policies exist (`select
  policyname from pg_policies where tablename in
  ('documents','chunks')`); `delete_document` exists.
- **`supabase_schema_73.sql`** — generic: `chat_sessions`
  exists; `upsert_chat_session` / `delete_chat_session`
  exist; policy "users own their chat sessions" exists.
- **`supabase_schema_74.sql`** — generic: `user_memories`
  exists; memory RPCs (`add_memory`, `delete_memory`)
  exist; policy "users own their memories" exists.
- **`supabase_schema_74_memory_ui.sql`** — the §4 queries
  (§4 above: five columns + `authenticated` SELECT).
- **`supabase_schema_75.sql`** — generic: `notebooks` /
  `notebook_documents` exist; the six notebook RPCs exist
  (`list_notebooks`, `create_notebook`, `rename_notebook`,
  `delete_notebook`, `list_notebook_documents`,
  `add_notebook_document`, `remove_notebook_document`).
- **`supabase_schema_78_flashcards.sql`** — generic:
  `flashcards` exists; `add_flashcards` /
  `delete_flashcard` exist; policy "users own their
  flashcards" exists.
- **`supabase_schema_80_share_links.sql`** — generic:
  `share_links` exists; the four share RPCs exist; the
  unique constraint on `notebook_id` exists.
- **`supabase_schema_84_unified_modes.sql`** — generic:
  `mode` column exists on `chat_sessions`; the 6-arg
  `upsert_chat_session` exists.
- **`supabase_schema_88_tutor_sessions.sql`** — generic:
  `tutor_sessions` exists; `service_role` has full grants;
  NO policies exist (`select policyname from pg_policies
  where tablename='tutor_sessions'` must return 0 rows).
- **`supabase_schema_91_chat_soft_delete.sql`** — the §2
  queries (`deleted_at` column + `restore_chat_session`
  function); plus a live smoke test: DELETE a test chat,
  confirm the row survives with `deleted_at` set, POST
  /restore it, confirm it lists again.
- **`supabase_schema_96_orpheus_budget.sql`** — generic:
  `orpheus_daily_usage` exists; `orpheus_consume` exists;
  smoke test `select * from orpheus_consume('smoke', 0)`
  (must return `allowed=true, used=0` without incrementing).
- **`supabase_schema_fix_2026-12-06.sql`** — generic:
  `service_role` grants on all seven tables (§1); the three
  fixed RPCs return TABLE rows (call `set_memory_enabled`
  once through the app toggle).
- **`supabase_schema_fix_round3_2026-12-06.sql`** — verbatim
  from the file tail:
  ```sql
  select has_table_privilege('authenticated',
    'public.user_settings', 'SELECT');  -- must be true
  ```
- **`supabase_schema_fix_round5_2026-12-06.sql`** — the §4
  queries (five columns + `authenticated` SELECT).
- **`supabase_schema_98_audit_events.sql`** — the tail
  queries in the file (7 columns + `log_audit_event`
  function + anonymous smoke insert + delete).
- **`supabase_schema_98_chat_version.sql`** — the tail
  queries in the file (`version` column + 7-arg function +
  CAS smoke test with a real user id).
- **`supabase_schema_98_share_expiry.sql`** (platform
  worker) — the tail queries in the file (`expires_at`
  column with a 30-day default; pre-existing rows NULL;
  `get_share_link` returns `expires_at`).
- **`supabase_schema_99_orpheus_quota.sql`** — the tail
  queries in the file (2 seeded limit rows, 20 each;
  `orpheus_user_daily_usage` 5 columns; exactly one
  `orpheus_consume` overload, 3-arg; the two smoke calls
  with `p_n = 0` — global returns `daily_limit=80`, a user
  returns `daily_limit=20` — plus the dashboard-control
  proof: UPDATE a limit to 5, re-call, see `daily_limit=5`,
  restore to 20).

Generic "verify functions + columns exist" checklist (use
when a file has no written queries): for every table the
file creates, `information_schema.columns`; for every
function, `pg_proc` by name; for every grant, one
`has_table_privilege` / `has_function_privilege` call per
role; for every RLS table, `pg_policies` (policies present
where the file promises them, absent where it promises
none). Then one real live call per new/changed RPC.

## §6 — Service-role-only tables (F-34)

Rule: **`notebooks`, `notebook_documents`, `share_links`,
`tutor_sessions`, `orpheus_daily_usage`,
`orpheus_quota_limits`, `orpheus_user_daily_usage` and
`audit_events`
have RLS enabled and NO policies.** A direct PostgREST read
with a user token returns zero rows — silently, with a 200.
That is by design (the tables are reachable only via the
service key or a SECURITY DEFINER RPC), and any code path
that reads them must use the service role explicitly.

Audit of the code paths in `src/problem1_rag/supabase_store.py`
(2026-12-07, §98): **no path reads these tables with a user
token expecting rows.**

- `get_notebook` / `notebook_document_ids` — called ONLY
  from `export_share.get_shared_notebook`, with an explicit
  `token=None` (service key) and the share row's `owner_id`
  scoping every read. The public share view is the one
  legitimate service-key read: the share token is the
  credential, and the owner id scopes it to that notebook's
  documents. Pinned by a regression test
  (`test_fix98_data.py`: the share path works token-less;
  a source scan asserts no caller passes a user token to
  these two methods).
- `list_notebooks` / `list_notebook_documents` and all
  notebook writes go through SECURITY DEFINER RPCs that
  check `auth.uid() = p_user_id` inside — never a direct
  table read.
- `tutor_sessions` is read/written only by
  `src/problem3_agent/tutor_store.py` with the service key
  (F-04: the §88 migration must run before that path is
  durable).
- If a future path needs to read one of these tables with a
  user token, add an owner-scoped RLS policy first — do not
  just pass the token and wonder why the list is empty.

## §7 — Token audit: every `token=None` call site (N-16)

`supabase_store._headers(token=None)` sends the service key
(`apikey` + `Bearer` = service key), which bypasses RLS.
Every method defaults `token=None`, so the audit question
is: which call sites actually reach user data without a
user token? (Audited 2026-12-07, §98, against the callers
in `src/problem1_rag/app.py`, `notebooks.py`, `memory.py`,
`export_share.py`, `flashcards.py`, `chat_sync.py`.)

| Call site | What it can reach | Verdict |
|---|---|---|
| `app.py` upload / ingest / delete (`put_object`, `ingest`, `delete_object`, `delete_document`) | The caller's own library objects/rows | **SAFE** — every request path passes `user.user_id, user.token` (the `require_library_user` 401 guarantees a token when Supabase is configured) |
| `app.py` `load_saved_uploads` → `_sb.load_all(store, _loaded_files)` (no token) | The whole anonymous library | **SAFE BY DESIGN** — reached only when `auth_enabled()` is False (single-user anonymous mode: no accounts exist, so there is no other user's data to leak). When auth is enabled the function returns early and per-user libraries load on demand through the per-request sync |
| `app.py` `_sync_supabase` → `_sb.sync(..., user.user_id, user.token)` | The caller's library | **SAFE** — token passed through; anonymous callers have `user_id=None` and no user filter, which is the single-user mode |
| `chat_sync.py` list/upsert/delete/restore | The caller's chat sessions | **SAFE** — `user.token` passed on every call; handlers 401 anonymous callers when configured |
| `memory.py` list/add/delete/toggle | The caller's memories/settings | **SAFE** — `(user_id, token)` threaded through from the request handlers |
| `notebooks.py` / `flashcards.py` | The caller's notebooks/cards | **SAFE** — `user.token` passed on every call |
| `export_share.py` `get_share_link(token)` (no user token) | Exactly the one row the token names | **SAFE BY DESIGN** — public lookup; the token IS the credential, the RPC checks nothing about the caller by design |
| `export_share.py` `get_notebook` / `notebook_document_ids` (explicit `token=None`, `owner_id` from the share row) | That owner's notebook + its doc ids | **SAFE BY DESIGN** — public share view; reads are scoped by the share row's owner id (see §6) |
| `src/problem3_agent/tutor_store.py` (service key, no user binding) | Any tutor session by `session_id` | **NEEDS DECISION (N-14)** — sessions are not bound to a user id; anyone who guesses a `session_id` can read it. Deferred by decision ("signed-out free chat is deliberate product behaviour"); cannot be made safe from code alone without the auth decision. Out of this file's scope — server worker owns `tutor_store.py` |
| `supabase_store.log_audit_event` (fail-open hook) | Appends one audit row | **SAFE** — the RPC checks `auth.uid() = p_user_id` inside; a service-key call may only log anonymous events |

No site in `supabase_store.py` was found reaching user data
without a user token in a way that needs a code fix: every
token-less path is either the anonymous single-user mode or
the public share view, both documented above. The rule for
new code: **a caller that has a token must pass it** (the
`_headers` docstring already says this — there is
deliberately no silent upgrade, so a token-less call while
configured is a caller bug, not a case to paper over).

## §8 — Cross-references

- Quotas and per-instance vs durable state:
  `docs/quotas.md` (Supabase free-tier limits, Groq/Orpheus/
  Gemini budgets, Vercel 60 s cap, F-37 inventory).
- Disaster recovery (single points of failure):
  `docs/disaster-recovery.md`.
- The §98 data-layer report (per-finding status, tests,
  needs-Mahmoud items):
  `hidden_files/section98-data.md`.
- Push procedure + workflow skill:
  `~/workspace/custom-skills/documind-workflow/SKILL.md`
  (the push procedure lives there, not here — this file is
  the SQL ledger only).
