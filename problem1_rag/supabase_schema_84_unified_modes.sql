-- Decision 84: unified modes — chat_sessions gains a mode
-- column (one-time setup).
-- Paste this into the Supabase SQL editor and run it once,
-- AFTER the decision-69, decision-70, decision-73, decision-74
-- and decision-75 schemas. Do NOT run it from the build — the
-- setup runs it by hand against the live project.
--
-- Design: the unified chat has one screen with many modes
-- (free, documents, tutor, research, quiz, flashcards,
-- audio, voice, plan, writing, summarize, translate,
-- socratic). A thread belongs to one mode, so the mode is
-- stored on the session row next to notebook_id (decision
-- 75) and round-trips through chat sync — a thread reopened
-- on another device opens in the mode it was written in.
-- The mode is a free-form short label (the client owns the
-- vocabulary; the server only stores it, capped at 64 chars
-- by the app) so a future mode needs no new migration.
-- NULL = a thread from before modes existed.
--
-- Writes go through the SECURITY DEFINER upsert_chat_session
-- RPC (the decision-69 / decision-70 lesson: the RPC checks
-- auth.uid() = p_user_id inside). The 5-arg upsert from
-- decision 75 is replaced (drop + create — create or replace
-- with a new parameter would leave the old overload behind);
-- the 4-arg overload from decision 73 is dropped too, in
-- case a project never ran the 75 migration. Reads need no
-- change: the table already grants SELECT to authenticated
-- (decision 73 §3) and the RLS policy is unchanged.
--
-- The 75-fix-2 lesson: this function returns void, so it has
-- NO OUT parameters and no bare column reference in its body
-- can be ambiguous against one — the INSERT target list and
-- the SET targets name columns, which is legal, and every
-- value on the right-hand side is a p_-prefixed parameter.

-- 1. The column: NULL for pre-mode threads.
alter table public.chat_sessions
  add column if not exists mode text;

-- 2. The upsert RPC gains p_mode (default null, so an older
-- client that never sends it keeps working — its upserts
-- store NULL, exactly like a notebook_id-less upsert).
drop function if exists
  public.upsert_chat_session(uuid, text, text, jsonb);
drop function if exists
  public.upsert_chat_session(uuid, text, text, jsonb, text);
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
    (user_id, session_id, title, messages, notebook_id, mode)
  values (p_user_id, p_session_id, p_title, p_messages,
          p_notebook_id, p_mode)
  on conflict (user_id, session_id) do update set
    title = excluded.title,
    messages = excluded.messages,
    notebook_id = excluded.notebook_id,
    mode = excluded.mode,
    updated_at = now();
end; $$ language plpgsql;
grant execute on function
  public.upsert_chat_session(uuid, text, text, jsonb, text, text)
  to authenticated;
grant execute on function
  public.upsert_chat_session(uuid, text, text, jsonb, text, text)
  to service_role;
