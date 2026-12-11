-- §98: monotonic version counter for chat_sessions (F-31).
--
-- Paste this into the Supabase SQL editor and run it once,
-- AFTER supabase_schema_91_chat_soft_delete.sql. Do NOT run
-- it from the build — the setup runs it by hand against the
-- live project. NOT RUN LIVE by this round: the app works
-- with and without it (the handler falls back to the §96
-- timestamp/length rule when a row carries no version, and
-- the store only sends p_version when the client sends a
-- version).
--
-- Why: the newer-wins guard lives in the PUT handler only
-- (chat_sync.py, §96 P1-6) and the client merges with a
-- different rule (betterCopy) — two copies of "the truth"
-- that can disagree, and a PUT that follows a failed list
-- read can still clobber a newer server copy. A monotonic
-- version counter is the compare-and-swap: the client bumps
-- its counter on every save, the server applies a write only
-- when the incoming version is strictly newer, and a stale
-- PUT is kept-server instead of wiping the newer messages.
-- The same counter also fixes F-05 (tutor CAS) once the
-- tutor path adopts it — the mechanism is identical.
--
-- ORDER WARNING (F-24): this file REDEFINES
-- upsert_chat_session again — it must run AFTER §91, and
-- §84 / §73 must NEVER run after it:
--   * §84's upsert has no deleted_at handling: running it
--     after §91 silently wipes the restore contract.
--   * §73's delete_chat_session is a HARD delete: running it
--     after §91 silently wipes soft-delete.
--   * §91's upsert (6 args) run after THIS file would leave
--     two overloads (6-arg and 7-arg) that both match a
--     6-key RPC call — PostgREST answers 300 "multiple
--     choices" and every chat save 502s.
-- The mandated order is in WT/MIGRATIONS.md — run the files
-- in that order, one at a time, with the verification query
-- at the tail of this file after every run.
--
-- 1. The column: 1 on insert for legacy rows (the counter
-- starts at 1; a version below 1 can only be a client bug
-- and the handler 400s it before it reaches the RPC).
alter table public.chat_sessions
  add column if not exists version integer not null default 1;
create index if not exists chat_sessions_owner_version_idx
  on public.chat_sessions (user_id, version);

-- 2. The upsert RPC gains p_version (default null, so an
-- older client that never sends it keeps working) AND the
-- RPC-level compare-and-swap. The signature is the §91 one
-- plus one argument; the old 6-arg overload is dropped first
-- so no stale copy survives (the §91 pattern).
--
-- Semantics, both branches:
--   * INSERT (new session): version = p_version when given,
--     else 1. deleted_at is NULL (the §91 restore contract:
--     an upsert always clears deleted_at).
--   * ON CONFLICT: the update applies ONLY when p_version is
--     null (a legacy caller — its write is applied and the
--     stored version bumps by 1, so the counter stays
--     monotonic even for clients that never send it) or
--     p_version is strictly greater than the stored version.
--     A stale versioned write is a silent no-op at this
--     level — the HANDLER is the one that tells the client
--     (kept_server + the server version); the RPC guard is
--     defence in depth for direct RPC callers.
--   * The §91 contract is preserved verbatim: deleted_at is
--     set to NULL in both branches, and the ownership check
--     (auth.uid() = p_user_id) is unchanged.
drop function if exists
  public.upsert_chat_session(uuid, text, text, jsonb, text, text);
create or replace function public.upsert_chat_session(
  p_user_id uuid, p_session_id text, p_title text,
  p_messages jsonb, p_notebook_id text default null,
  p_mode text default null, p_version integer default null
) returns void
security definer
as $$
begin
  if auth.uid() is distinct from p_user_id then
    raise exception 'upsert_chat_session: user mismatch';
  end if;
  insert into public.chat_sessions
    (user_id, session_id, title, messages, notebook_id, mode,
     deleted_at, version)
  values (p_user_id, p_session_id, p_title, p_messages,
          p_notebook_id, p_mode, null,
          coalesce(p_version, 1))
  on conflict (user_id, session_id) do update set
    title = excluded.title,
    messages = excluded.messages,
    notebook_id = excluded.notebook_id,
    mode = excluded.mode,
    deleted_at = null,
    -- p_version is the parameter, NOT excluded.version: the
    -- INSERT stores coalesce(p_version, 1), so excluded is
    -- never NULL and cannot tell a legacy caller apart.
    version = case when p_version is null
                   then chat_sessions.version + 1
                   else p_version end,
    updated_at = now()
  where p_version is null
     or chat_sessions.version < p_version;
end; $$ language plpgsql;
grant execute on function
  public.upsert_chat_session(uuid, text, text, jsonb, text, text,
                             integer)
  to authenticated;
grant execute on function
  public.upsert_chat_session(uuid, text, text, jsonb, text, text,
                             integer)
  to service_role;

-- VERIFY after running (SQL editor). All three must return
-- rows; the third is the CAS smoke test — run it with a real
-- user id, then check the row's version did NOT move:
--   select column_name, data_type
--     from information_schema.columns
--    where table_schema = 'public'
--      and table_name = 'chat_sessions'
--      and column_name = 'version';
--   select proname, pg_get_function_arguments(oid)
--     from pg_proc
--    where proname = 'upsert_chat_session'
--      and pronamespace = 'public'::regnamespace;
--   -- with the user's JWT (authenticated), not the service key:
--   --   select * from upsert_chat_session(
--   --     '<user-uuid>', 'cas-smoke-test', 'smoke', '[]'::jsonb,
--   --     null, null, 1);
--   --   select * from upsert_chat_session(
--   --     '<user-uuid>', 'cas-smoke-test', 'smoke', '[]'::jsonb,
--   --     null, null, 1);   -- same version again: must NOT
--   --                        -- overwrite (still version 1)
--   --   select version, title from public.chat_sessions
--   --    where session_id = 'cas-smoke-test';  -- version = 1
--   --   delete from public.chat_sessions
--   --    where session_id = 'cas-smoke-test';
-- A live call through PUT /chat/sessions/{id} (version 1,
-- then version 1 again → kept_server) is the end-to-end
-- proof; the SQL above only proves the RPC shape.
