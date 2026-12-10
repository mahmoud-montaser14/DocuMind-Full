-- §98 (F-05): tutor-state compare-and-swap — RPC-level follow-up.
--
-- The handler-side CAS lives in problem3_agent/tutor_store.py
-- (save_tutor_session(version=...)), which stores the monotonic
-- version inside the state's jsonb under the reserved
-- _tutor_version key and works with the §88 table as written —
-- this file is NOT required for the code fix to work. It adds
-- the defence in depth at the database level, mirroring
-- supabase_schema_98_chat_version.sql: a dedicated `version`
-- column plus an upsert RPC that refuses a stale write, so a
-- future caller that writes through the RPC (or a direct SQL
-- writer) cannot clobber a newer quiz either.
--
-- RUN ORDER: after supabase_schema_88_tutor_sessions.sql (§88).
-- The §88 file is still NOT run live; run this one only after
-- it. NOT RUN LIVE. Run in the Supabase SQL editor (or psql)
-- as the postgres role; the file is idempotent — every object
-- is created only if it does not already exist.
--
-- NOTE on the two version sources: the jsonb key and the column
-- are kept in sync by the RPC (it rewrites the jsonb key to the
-- new version on every write). The PostgREST path in
-- tutor_store.py writes the jsonb key only; the column is a
-- convenience for SQL readers (ORDER BY version) and for the
-- RPC path. If the two ever disagree, the jsonb key is the
-- authority — it is what the handler reads and enforces.

-- 1. A version column on the §88 table (default 1, so legacy
--    rows written before this file count as version 1).
alter table if exists public.tutor_sessions
    add column if not exists version integer not null default 1;

-- 2. Backfill: rows whose jsonb already carries _tutor_version
--    (written by the §98 handler) take that value; the rest
--    stay at 1.
update public.tutor_sessions
   set version = (state ->> '_tutor_version')::integer
 where (state ->> '_tutor_version') ~ '^[0-9]+$'
   and (state ->> '_tutor_version')::integer <> version;

-- 3. The CAS upsert. Returns the version that is now stored, or
--    NULL when the write was refused as stale. A caller that
--    passes no version gets the stored version + 1 (legacy
--    bump); a caller that passes an explicit version must beat
--    the stored one. The jsonb key is rewritten to the new
--    version on every accepted write, so the two sources never
--    diverge. SECURITY DEFINER + service_role-only grant:
--    tutor_store.py calls Supabase with the service key; the
--    anon/authenticated roles never call this RPC directly.
create or replace function public.upsert_tutor_session(
    p_session_id text,
    p_state jsonb,
    p_version integer default null
) returns integer
language sql
security definer
set search_path = public
as $$
    insert into public.tutor_sessions
        (session_id, state, version, updated_at)
    values (
        p_session_id,
        p_state || jsonb_build_object(
            '_tutor_version', coalesce(p_version, 1)),
        coalesce(p_version, 1),
        now()
    )
    on conflict (session_id) do update
        set state = excluded.state || jsonb_build_object(
                '_tutor_version',
                case when p_version is null
                     then public.tutor_sessions.version + 1
                     else p_version end),
            version = case when p_version is null
                           then public.tutor_sessions.version + 1
                           else p_version end,
            updated_at = now()
        where p_version is null
           or public.tutor_sessions.version < p_version
    returning version;
$$;

revoke all on function public.upsert_tutor_session(
    text, jsonb, integer) from public;
grant execute on function public.upsert_tutor_session(
    text, jsonb, integer) to service_role;

-- 4. Backfill the column for rows the RPC will meet later:
--    none needed beyond step 2 — the RPC's ON CONFLICT branch
--    reads the column, which step 2 already synced.

-- ------------------------------------------------------------------
-- Verification (run after the file, read-only except the smoke
-- test — run the smoke test on a throwaway session id only):
--
--   select column_name, data_type
--     from information_schema.columns
--    where table_name = 'tutor_sessions' and column_name = 'version';
--     -- expect one row: version | integer
--
--   select proname from pg_proc
--    where proname = 'upsert_tutor_session';
--     -- expect one row
--
--   -- Smoke test (throwaway id; delete it afterwards):
--   select public.upsert_tutor_session(
--       'smoke-f05', '{"current_quiz": null}'::jsonb);
--     -- expect 1
--   select public.upsert_tutor_session(
--       'smoke-f05', '{"current_quiz": null}'::jsonb, 2);
--     -- expect 2
--   select public.upsert_tutor_session(
--       'smoke-f05', '{"current_quiz": null}'::jsonb, 2);
--     -- expect NULL (stale: 2 <= stored 2, refused)
--   select public.upsert_tutor_session(
--       'smoke-f05', '{"current_quiz": null}'::jsonb);
--     -- expect 3 (legacy bump)
--   select state ->> '_tutor_version' as jsonb_version, version
--     from public.tutor_sessions
--    where session_id = 'smoke-f05';
--     -- expect jsonb_version = '3', version = 3 (in sync)
--   delete from public.tutor_sessions
--    where session_id = 'smoke-f05';
