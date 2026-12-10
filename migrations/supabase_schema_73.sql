-- Decision 73: cross-device chat history sync (one-time setup).
-- Paste this into the Supabase SQL editor and run it once,
-- AFTER the decision-69 and decision-70 schemas. Do NOT run
-- it from the build — the setup runs it by hand against the
-- live project.
--
-- Design (single table, not two): one row per chat session,
-- the whole message array in a jsonb column. A session holds
-- at most 200 short messages (the client already caps it), so
-- a whole-session rewrite per message is a few KB — cheaper
-- than a second messages table plus a join plus per-message
-- RPCs, and one upsert RPC saves a session in a single call.
-- The tutor's server-side LangGraph session is NOT synced
-- (24h expiry, per device) — only the message log is; the
-- decision entry records that honest limit.
--
-- Writes go through SECURITY DEFINER RPCs (the decision-69
-- lesson: raw-SQL tables carry NO grants for service_role,
-- and the decision-70 delete lesson: a raw PATCH must never
-- decide ownership — the RPC checks auth.uid() = p_user_id
-- inside). Reads go through PostgREST with the caller's JWT,
-- enforced by the RLS policy below.

-- 1. Table: one row per (user, session).
create table if not exists public.chat_sessions (
  user_id uuid not null,
  session_id text not null,
  title text not null default '',
  messages jsonb not null default '[]'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  primary key (user_id, session_id)
);
create index if not exists chat_sessions_owner_updated_idx
  on public.chat_sessions (user_id, updated_at desc);

-- 2. RLS: the caller sees only their own sessions.
alter table public.chat_sessions enable row level security;
create policy "users own their chat sessions" on public.chat_sessions
  for all to authenticated
  using (auth.uid() = user_id) with check (auth.uid() = user_id);

-- 3. Grants (decision-69 lesson: raw-SQL tables carry NO
-- grants; without these, authenticated gets "permission
-- denied" even with a passing policy).
grant select, insert, update, delete
  on public.chat_sessions to authenticated;

-- 4. Upsert RPC: save one session (whole message array).
-- SECURITY DEFINER, so the auth.uid() check inside is the
-- enforcement. An upsert for a session the caller does not
-- own is impossible by construction: the row key includes
-- p_user_id, and the check rejects any other id.
create or replace function public.upsert_chat_session(
  p_user_id uuid, p_session_id text, p_title text, p_messages jsonb
) returns void
security definer
as $$
begin
  if auth.uid() is distinct from p_user_id then
    raise exception 'upsert_chat_session: user mismatch';
  end if;
  insert into public.chat_sessions
    (user_id, session_id, title, messages)
  values (p_user_id, p_session_id, p_title, p_messages)
  on conflict (user_id, session_id) do update set
    title = excluded.title,
    messages = excluded.messages,
    updated_at = now();
end; $$ language plpgsql;
grant execute on function
  public.upsert_chat_session(uuid, text, text, jsonb)
  to authenticated;
grant execute on function
  public.upsert_chat_session(uuid, text, text, jsonb)
  to service_role;

-- 5. Delete RPC: mirror delete_document (§8 of
-- supabase_schema_70.sql) — the ownership check lives inside
-- the function and the DELETE touches only that user's row,
-- returning it (no row = the caller does not own the session
-- → 404). p_user_id defaults to null for the ownerless
-- (service-role) path only: a signed-in caller passing no id
-- is rejected, so no user token can ever take the unscoped
-- branch.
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
    delete from public.chat_sessions
    where chat_sessions.session_id = p_session_id
      and (p_user_id is null or chat_sessions.user_id = p_user_id)
    returning chat_sessions.user_id, chat_sessions.session_id;
end; $$ language plpgsql;
grant execute on function
  public.delete_chat_session(text, uuid)
  to authenticated;
grant execute on function
  public.delete_chat_session(text, uuid)
  to service_role;
