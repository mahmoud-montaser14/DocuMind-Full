-- FIX ROUND 5 — live patch (one-time run, 2026-12-06).
-- Paste this into the Supabase SQL editor and run it once
-- against the live project. Do NOT run it from the build.
-- It is IDEMPOTENT: every statement is safe to re-run.
--
-- What it fixes (found by live re-verification of the
-- c97bc64 deployment): the Memory screen stayed empty even
-- though the chat save succeeded and the row existed in
-- user_memories. The list/summary endpoints SELECT the five
-- typed columns (memory_type, memory_key, memory_value,
-- confidence, is_active) added by the 74-memory-UI migration
-- §1 — and whether those columns exist live was NEVER
-- verified (the 03:02 verification checked tables +
-- functions only, and the same run's §4 failed with 42P13
-- "cannot change return type of existing function", which is
-- why the live set_memory_enabled stayed boolean until fix
-- round 2). If the columns are absent, PostgREST answers the
-- typed SELECT with 42703 "column ... does not exist", the
-- endpoints turn that into a 502, and the UI renders the
-- failure as "nothing saved yet" — while the chat save keeps
-- working, because the old add_memory RPC touches only
-- id/content/created_at, and the toggle keeps working,
-- because it reads a different table.
--
-- This file re-applies §1 (no-op when the columns already
-- exist) and re-grants the authenticated SELECT (no-op when
-- already granted). The app code now ALSO retries the list
-- with the legacy columns when the typed SELECT 42703s, so
-- the screen works either way — but the columns must exist
-- for typed writes (extraction, profile saves) to work, so
-- run this file regardless.
--
-- §1. Typed-memory columns + index (identical to
-- supabase_schema_74_memory_ui.sql §1).
alter table public.user_memories
  add column if not exists memory_type text,
  add column if not exists memory_key text,
  add column if not exists memory_value text,
  add column if not exists confidence double precision,
  add column if not exists is_active boolean not null default true;
create index if not exists user_memories_owner_key_active_idx
  on public.user_memories (user_id, memory_key, is_active);

-- §2. The authenticated SELECT grant (74 §3 — re-asserted;
-- a missing grant would 403 the same list read).
grant select, insert, update, delete
  on public.user_memories to authenticated;

-- VERIFY after running (must return 5 rows, one per column,
-- and true):
--   select column_name, data_type from information_schema.columns
--     where table_schema = 'public' and table_name = 'user_memories'
--     and column_name in ('memory_type', 'memory_key',
--       'memory_value', 'confidence', 'is_active')
--     order by column_name;
--   select has_table_privilege('authenticated',
--     'public.user_memories', 'SELECT');
