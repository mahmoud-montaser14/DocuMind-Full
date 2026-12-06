-- §88: tutor/quiz session persistence (one-time setup).
-- Paste this into the Supabase SQL editor and run it once.
-- Do NOT run it from the build — the setup runs it by hand
-- against the live project. Written, NOT applied, by fix
-- round §88.
--
-- Why: the LangGraph SQLite checkpointer lives in /tmp on
-- Vercel, so it is per-container — a quiz started on one
-- instance is gone on the next, and a bare "a" answer comes
-- back "There is no active quiz right now". One row per
-- session_id holds the session's persistent fields (history,
-- current_plan, current_quiz, last_tool, last_topic,
-- pending_clarification, updated_at) as jsonb, so a turn
-- that lands on a fresh instance restores the quiz and grades
-- the answer. The session_id is a random client UUID, so it
-- is the capability token for its own row; only the server's
-- service-role key ever touches this table (problem3_agent/
-- tutor_store.py), and no user identity is attached.
--
-- 1. Table: one row per session.
create table if not exists public.tutor_sessions (
  session_id text not null primary key,
  state jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index if not exists tutor_sessions_updated_idx
  on public.tutor_sessions (updated_at desc);

-- 2. RLS: enabled with NO policies — only the service role
-- touches this table (it bypasses RLS), so no authenticated
-- or anonymous caller can read or write another session's
-- state through PostgREST at all.
alter table public.tutor_sessions enable row level security;

-- 3. Grants (decision-69 lesson: raw-SQL tables carry NO
-- grants; without these, even the service role gets
-- "permission denied"). The service role needs full access;
-- no grant is given to authenticated or anon.
grant select, insert, update, delete
  on public.tutor_sessions to service_role;

-- 4. Housekeeping: drop rows older than 7 days (sessions
-- expire after 24 h in the app; 7 days leaves margin for
-- clock skew and debugging). Run by hand or on a schedule —
-- the app never depends on it.
-- delete from public.tutor_sessions
--   where updated_at < now() - interval '7 days';
