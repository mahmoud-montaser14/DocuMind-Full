-- FIX for §100 — set_memory_enabled RETURN QUERY fall-through.
--
-- Paste this into the Supabase SQL editor and run it once.
-- Do NOT run it from the build. It may run any time after
-- supabase_schema_fix_2026-12-06.sql (fix round 2) — it only
-- redefines set_memory_enabled, which that file created live.
--
-- BUG (found by the §99 guard test
-- problem1_rag/tests/test_fix99_coord.py, NOT by a live
-- failure — the caller reads rows[0], so the bug is latent):
-- In PL/pgSQL, RETURN QUERY appends rows to the result but
-- does NOT exit the function. When the caller's
-- user_settings row already exists, set_memory_enabled's
-- if-branch RETURN QUERY (the UPDATE) fell through past
-- `end if;` into the INSERT block, which raised
-- unique_violation on the existing row, and the exception
-- handler returned the row AGAIN — so the call returned
-- TWO identical rows. Same RETURN QUERY class as the §99
-- orpheus_consume bug (live error 23502), and the same
-- one-line fix.
-- FIX: a bare RETURN; after the if-branch RETURN QUERY, so
-- the function exits instead of falling through into the
-- INSERT. The signature and return type are UNCHANGED
-- (uuid, boolean) -> TABLE (user_id uuid,
-- memory_enabled boolean), so CREATE OR REPLACE works — no
-- DROP needed. The §74 and fix-round-2 files are NOT edited
-- (they already ran live); this is a NEW file, per
-- MIGRATIONS.md.
--
-- RULE for future migrations (same lesson as the §99 fix):
-- in a RETURNS TABLE function, every RETURN QUERY that is
-- not the last statement of the function MUST be followed
-- immediately by a bare RETURN; otherwise the function
-- keeps running and appends more rows (or hits a later
-- statement with the wrong state).

create or replace function public.set_memory_enabled(
  p_user_id uuid, p_enabled boolean
) returns table(user_id uuid, memory_enabled boolean)
security definer
as $$
begin
  if auth.uid() is distinct from p_user_id then
    raise exception 'set_memory_enabled: user mismatch';
  end if;
  -- No ON CONFLICT clause here (the 75-fix-2 lesson): the
  -- RETURNS TABLE out-parameter `user_id` IS the table's
  -- column, so a bare `on conflict (user_id)` fails at plan
  -- time with 'column reference "user_id" is ambiguous'
  -- (found by the fix-round-2 audit, 2026-12-06 — the toggle
  -- would have failed the moment it was used live).
  -- Existence-check first, then a plain INSERT or UPDATE;
  -- the primary key still guards the race, caught below.
  if exists (select 1 from public.user_settings
             where user_settings.user_id = p_user_id) then
    return query
      update public.user_settings
         set memory_enabled = p_enabled, updated_at = now()
       where user_settings.user_id = p_user_id
       returning user_settings.user_id,
                 user_settings.memory_enabled;
    -- §100: RETURN QUERY does not exit the function — without
    -- this bare RETURN the call falls through into the INSERT
    -- below, which raises unique_violation on the existing
    -- row, and the handler returns the row a second time.
    return;
  end if;
  begin
    return query
      insert into public.user_settings (user_id, memory_enabled)
      values (p_user_id, p_enabled)
      returning user_settings.user_id,
                user_settings.memory_enabled;
  exception when unique_violation then
    -- Lost a race with a concurrent insert: fall through to
    -- the update, which returns the row either way.
    return query
      update public.user_settings
         set memory_enabled = p_enabled, updated_at = now()
       where user_settings.user_id = p_user_id
       returning user_settings.user_id,
                 user_settings.memory_enabled;
  end;
end; $$ language plpgsql;

-- Grants persist across CREATE OR REPLACE, but re-issue them
-- so the fix never depends on that (same two grants as the
-- §74 file).
grant execute on function
  public.set_memory_enabled(uuid, boolean)
  to authenticated;
grant execute on function
  public.set_memory_enabled(uuid, boolean)
  to service_role;

-- VERIFY after running (SQL editor — function existence +
-- a regression check that a call returns exactly ONE row
-- when the settings row already exists):
--   select proname, pg_get_function_arguments(oid)
--     from pg_proc
--    where proname = 'set_memory_enabled'
--      and pronamespace = 'public'::regnamespace;
--     -- must return exactly 1 row:
--     -- set_memory_enabled(uuid, boolean)
--   -- The RPC checks auth.uid() = p_user_id inside, so the
--   -- editor (postgres, no JWT) cannot call it directly.
--   -- Fake the caller's JWT claims for this session only
--   -- (standard Supabase editor trick; nothing is
--   -- persisted), using a throwaway smoke user id — never
--   -- a real user's id, so no real settings row is touched:
--   select set_config('request.jwt.claims',
--     '{"sub":"11111111-1111-1111-1111-111111111111","role":"authenticated"}',
--     true);
--   select * from set_memory_enabled(
--     '11111111-1111-1111-1111-111111111111', true);
--     -- first call: INSERT path, must return exactly ONE
--     -- row (user_id, memory_enabled=true)
--   select count(*) from set_memory_enabled(
--     '11111111-1111-1111-1111-111111111111', false);
--     -- second call: the settings row already exists, so
--     -- this is the if-branch (UPDATE) path — must return
--     -- exactly 1. Before this fix it returned 2.
--   select memory_enabled from public.user_settings
--    where user_id = '11111111-1111-1111-1111-111111111111';
--     -- must be false (the second call's value)
--   delete from public.user_settings
--    where user_id = '11111111-1111-1111-1111-111111111111';
--     -- clean up the smoke row afterwards
