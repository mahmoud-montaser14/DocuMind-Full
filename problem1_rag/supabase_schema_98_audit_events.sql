-- §98: durable audit-event log (N-36).
--
-- Paste this into the Supabase SQL editor and run it once,
-- AFTER the decision-69/70 schemas (it references no other
-- table). Do NOT run it from the build — the setup runs it
-- by hand against the live project. NOT RUN LIVE by this
-- round: the app works with and without it (the
-- log_audit_event hook in supabase_store.py is fail-open
-- silent — when the RPC does not exist yet the event is
-- dropped with a log line and the user action still
-- succeeds).
--
-- Why: the §96 append-only logs + debounced sync improved
-- tracing, but there is no durable audit log — the closest
-- thing is the 30-day soft-delete window. When a chat, a
-- document, a share link or a setting changes, nobody can
-- answer afterwards "who did what, when". One row per user
-- action: delete / restore / share_create / share_revoke /
-- settings_change (the event_type is free text — new types
-- need no migration). The table is append-only by design:
-- no UPDATE/DELETE RPC exists, and the app never deletes
-- rows; prune by hand when it grows (see the tail comment).
--
-- 1. The table: one row per event. user_id is nullable —
-- an anonymous (service-key) action has no user; target_id
-- is text because targets are mixed (session ids, doc ids,
-- notebook ids, user ids). detail is free-form jsonb.
create table if not exists public.audit_events (
  id uuid primary key default gen_random_uuid(),
  user_id uuid,
  event_type text not null,
  target_type text,
  target_id text,
  detail jsonb,
  created_at timestamptz not null default now()
);
create index if not exists audit_events_user_created_idx
  on public.audit_events (user_id, created_at desc);
create index if not exists audit_events_type_created_idx
  on public.audit_events (event_type, created_at desc);

-- 2. RLS: enabled with NO policies — only the service role
-- touches this table directly (it bypasses RLS), and the
-- RPC below is the only write path. The tutor_sessions
-- table (supabase_schema_88_tutor_sessions.sql §2) uses the
-- same shape: no authenticated or anonymous caller can read
-- or write another user's events through PostgREST at all.
alter table public.audit_events enable row level security;

-- 3. Grants (decision-69 lesson: raw-SQL tables carry NO
-- grants; without these, even the service role gets
-- "permission denied"). The service role needs full access;
-- no grant is given to authenticated or anon on the TABLE —
-- authenticated callers reach it only through the RPC.
grant select, insert
  on public.audit_events to service_role;

-- 4. The write RPC: SECURITY DEFINER, ownership checked
-- inside like every other RPC in this project (the
-- decision-70 delete lesson) — when a user id is given, the
-- caller's JWT must match it; a service-key call (auth.uid()
-- NULL) may only log anonymous events. Returns the inserted
-- row (id, created_at) so the caller can tell the write
-- landed; the app hook ignores the return either way.
create or replace function public.log_audit_event(
  p_event_type text, p_user_id uuid default null,
  p_target_type text default null, p_target_id text default null,
  p_detail jsonb default null
) returns table(id uuid, created_at timestamptz)
security definer
as $$
declare
  v_id uuid;
  v_created timestamptz;
begin
  if p_user_id is null then
    if auth.uid() is not null then
      raise exception 'log_audit_event: user mismatch';
    end if;
  elsif auth.uid() is distinct from p_user_id then
    raise exception 'log_audit_event: user mismatch';
  end if;
  insert into public.audit_events
    (user_id, event_type, target_type, target_id, detail)
  values (p_user_id, p_event_type, p_target_type, p_target_id,
          p_detail)
  returning audit_events.id, audit_events.created_at
    into v_id, v_created;
  return query select v_id, v_created;
end; $$ language plpgsql;
grant execute on function
  public.log_audit_event(text, uuid, text, text, jsonb)
  to authenticated;
grant execute on function
  public.log_audit_event(text, uuid, text, text, jsonb)
  to service_role;

-- 5. Code hooks (already in the tree, fail-open silent):
--   * problem1_rag/chat_sync.py delete/restore endpoints
--     ("delete" / "restore", target chat_session).
--   * problem1_rag/supabase_store.py delete_document
--     ("delete", target document), delete_share_link
--     ("share_revoke", target share_link) and
--     set_memory_enabled ("settings_change", target
--     user_settings, detail {"memory_enabled": bool}).
-- NOT hooked yet (deliberate — each needs its own owner):
--   * PUT-restore of a deleted chat (the upsert clears
--     deleted_at, but the handler cannot tell a restore
--     from a plain save without an extra read).
--   * share_create (create_share_link is idempotent — it
--     returns the existing row when one exists, so logging
--     every call would over-log creates).
--   * tutor/quiz turns (problem3_agent; the session is not
--     user-bound yet — see N-14, deferred by decision).
--
-- Housekeeping (run by hand when the table grows; the app
-- never depends on it — events older than 90 days are
-- debugging history, not live state):
--   delete from public.audit_events
--     where created_at < now() - interval '90 days';

-- VERIFY after running (SQL editor):
--   select column_name, data_type
--     from information_schema.columns
--    where table_schema = 'public'
--      and table_name = 'audit_events'
--     order by ordinal_position;
--     -- must return 7 rows: id, user_id, event_type,
--     -- target_type, target_id, detail, created_at
--   select proname, pg_get_function_arguments(oid)
--     from pg_proc
--    where proname = 'log_audit_event'
--      and pronamespace = 'public'::regnamespace;
--     -- must return 1 row
--   -- Live smoke test (service key cannot be used from the
--   -- SQL editor — it runs as postgres, which bypasses the
--   -- auth.uid() check; an anonymous event is the honest
--   -- smoke test here):
--   --   select * from log_audit_event('smoke_test', null,
--   --     'smoke', 'smoke-1', '{"ok": true}'::jsonb);
--   --   select event_type, target_id from public.audit_events
--   --    where target_id = 'smoke-1';  -- 1 row
--   --   delete from public.audit_events where target_id =
--   --     'smoke-1';
-- The end-to-end proof is a real delete/restore in the app
-- followed by a SELECT on audit_events for that user.
