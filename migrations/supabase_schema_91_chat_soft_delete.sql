-- §91: soft-delete for chat_sessions (one-time setup).
-- Paste this into the Supabase SQL editor and run it once,
-- AFTER the decision-73, decision-75 and decision-84
-- schemas. Do NOT run it from the build — the setup runs it
-- by hand against the live project.
--
-- Why: the 2026-12-07 bulk-delete incident deleted the WRONG
-- chats (a shifted selection) and the delete was HARD — the
-- rows were gone from the server, surviving only in one
-- phone's localStorage. A delete must be undoable: DELETE now
-- stamps deleted_at instead of removing the row, the list
-- hides deleted rows, and a restore brings one back.
--
-- Restore paths (both user-scoped, both 404 otherwise):
--  * the client's restore-via-PUT: PUT /chat/sessions/{id}
--    upserts the session, and the upsert below CLEARS
--    deleted_at, so the re-saved row is live again;
--  * POST /chat/sessions/{id}/restore (new endpoint): the
--    restore_chat_session RPC un-deletes a row deleted within
--    30 days. Older deletions are gone for good — the client
--    must surface that (its local copy is the only copy left).
--
-- The §75-add lesson applies to every function here: a
-- RETURNS TABLE out-parameter (user_id, session_id) collides
-- with a bare column reference of the same name in the body
-- ("column reference user_id is ambiguous", live 502). Every
-- column reference below is qualified with the table name,
-- and every value on the right-hand side is a p_-prefixed
-- parameter — the upsert returns void, so it has no OUT
-- parameters at all.

-- 1. The column: NULL = live, a timestamp = deleted then.
alter table public.chat_sessions
  add column if not exists deleted_at timestamptz;
create index if not exists chat_sessions_owner_deleted_idx
  on public.chat_sessions (user_id, deleted_at);

-- 2. The upsert RPC gains the restore contract: an upsert
-- CLEARS deleted_at, in both the INSERT and the ON CONFLICT
-- branch — so a client that re-PUTs a deleted session (its
-- local copy) brings the row back to life. The signature is
-- unchanged from decision 84 (6 args); the old overload is
-- dropped first so no stale copy survives.
drop function if exists
  public.upsert_chat_session(uuid, text, text, jsonb, text, text);
create or replace function public.upsert_chat_session(
  p_user_id uuid, p_session_id text, p_title text,
  p_messages jsonb, p_notebook_id text default null,
  p_mode text default null
) returns void
security definer
as $$
begin
  if auth.uid() is distinct from p_user_id then
    raise exception 'upsert_chat_session: user mismatch';
  end if;
  insert into public.chat_sessions
    (user_id, session_id, title, messages, notebook_id, mode,
     deleted_at)
  values (p_user_id, p_session_id, p_title, p_messages,
          p_notebook_id, p_mode, null)
  on conflict (user_id, session_id) do update set
    title = excluded.title,
    messages = excluded.messages,
    notebook_id = excluded.notebook_id,
    mode = excluded.mode,
    deleted_at = null,
    updated_at = now();
end; $$ language plpgsql;
grant execute on function
  public.upsert_chat_session(uuid, text, text, jsonb, text, text)
  to authenticated;
grant execute on function
  public.upsert_chat_session(uuid, text, text, jsonb, text, text)
  to service_role;

-- 3. The delete RPC becomes a soft delete: it stamps
-- deleted_at (only when the row is live — a second delete of
-- the same row returns nothing, so the endpoint 404s) and
-- returns the row, user-scoped as before. No row is ever
-- removed by this function again.
create or replace function public.delete_chat_session(
  p_session_id text, p_user_id uuid default null
) returns table(user_id uuid, session_id text)
security definer
as $$
begin
  if p_user_id is null then
    if auth.uid() is not null then
      raise exception 'delete_chat_session: user mismatch';
    end if;
  elsif auth.uid() is distinct from p_user_id then
    raise exception 'delete_chat_session: user mismatch';
  end if;
  return query
    update public.chat_sessions
    set deleted_at = now()
    where chat_sessions.session_id = p_session_id
      and chat_sessions.deleted_at is null
      and (p_user_id is null
           or chat_sessions.user_id = p_user_id)
    returning chat_sessions.user_id, chat_sessions.session_id;
end; $$ language plpgsql;
grant execute on function
  public.delete_chat_session(text, uuid)
  to authenticated;
grant execute on function
  public.delete_chat_session(text, uuid)
  to service_role;

-- 4. The list hides deleted rows: the server's
-- list_chat_sessions reads through PostgREST with
-- deleted_at=is.null (plus a Python filter as defence in
-- depth). The RLS policy is unchanged — a deleted row is
-- still the owner's row, so the restore RPC below (SECURITY
-- DEFINER, ownership checked inside) can see it; the app
-- list simply never shows it. A direct table read would
-- still see deleted rows — the app must always list through
-- the server endpoint, never raw PostgREST.

-- 5. The restore RPC: un-deletes a row deleted within 30
-- days, user-scoped exactly like the delete (same ownership
-- check, same p_user_id default). Anything else — unknown
-- id, another user's row, a live row, or a row deleted more
-- than 30 days ago — returns no rows, so the endpoint 404s.
create or replace function public.restore_chat_session(
  p_session_id text, p_user_id uuid default null
) returns table(user_id uuid, session_id text)
security definer
as $$
begin
  if p_user_id is null then
    if auth.uid() is not null then
      raise exception 'restore_chat_session: user mismatch';
    end if;
  elsif auth.uid() is distinct from p_user_id then
    raise exception 'restore_chat_session: user mismatch';
  end if;
  return query
    update public.chat_sessions
    set deleted_at = null,
        updated_at = now()
    where chat_sessions.session_id = p_session_id
      and chat_sessions.deleted_at is not null
      and chat_sessions.deleted_at >= now() - interval '30 days'
      and (p_user_id is null
           or chat_sessions.user_id = p_user_id)
    returning chat_sessions.user_id, chat_sessions.session_id;
end; $$ language plpgsql;
grant execute on function
  public.restore_chat_session(text, uuid)
  to authenticated;
grant execute on function
  public.restore_chat_session(text, uuid)
  to service_role;
