-- FIX for §99 (N-23) — orpheus_consume RETURN QUERY fall-through.
--
-- Paste this into the Supabase SQL editor and run it once,
-- AFTER supabase_schema_99_orpheus_quota.sql. Do NOT run it
-- from the build.
--
-- BUG (found by the live smoke test 2026-12-07 ~20:00 EET,
-- NOT by the §99 tests — those used fakes, and an RPC's body
-- errors surface only on its first real CALL):
-- In PL/pgSQL, RETURN QUERY appends rows to the result but
-- does NOT exit the function. The §99 orpheus_consume had
-- three early RETURN QUERYs that fell through:
--   * anonymous path (p_user_id null): after returning
--     (true, global_used, 80) it kept going into the
--     per-user INSERT with p_user_id = NULL -> live error
--     23502 "null value in column user_id violates
--     not-null constraint".
--   * global-cap failure: after returning (false, ...) it
--     kept going into the per-user section (and would have
--     returned a second row).
--   * per-user-cap failure: after returning (false, ...) it
--     fell through to the final RETURN QUERY and returned a
--     second (true, ...) row.
-- FIX: a bare RETURN; after every RETURN QUERY that is meant
-- to exit. The return type is UNCHANGED (allowed, used,
-- daily_limit), so CREATE OR REPLACE works — no DROP needed.
-- The §99 file itself is NOT edited (it already ran live);
-- this is a NEW file, per MIGRATIONS.md.
--
-- RULE for future migrations (same lesson as the 42P13 /
-- ambiguous-column lessons): in a RETURNS TABLE function,
-- every RETURN QUERY that is not the last statement of the
-- function MUST be followed immediately by a bare RETURN;
-- otherwise the function keeps running and appends more
-- rows (or hits a later statement with the wrong state).

create or replace function public.orpheus_consume(
    p_model text, p_n integer default 1,
    p_user_id text default null)
returns table (allowed boolean, used integer, daily_limit integer)
language plpgsql
security definer
as $$
declare
    v_limit integer;
    v_global_used integer;
    v_user_used integer;
begin
    -- The per-user limit for this model: the dashboard row,
    -- or the 20/day default when no row exists.
    select q.daily_limit into v_limit
    from public.orpheus_quota_limits as q
    where q.model = p_model;
    if v_limit is null then
        v_limit := 20;
    end if;

    -- Global compare-and-swap first (the §96 80-request
    -- safety margin under the 100/day cap).
    insert into public.orpheus_daily_usage (model, day, used)
    values (p_model, current_date, 0)
    on conflict (model, day) do nothing;

    update public.orpheus_daily_usage as u
    set used = u.used + p_n, updated_at = now()
    where u.model = p_model
      and u.day = current_date
      and u.used + p_n <= 80
    returning u.used into v_global_used;

    if v_global_used is null then
        select u.used into v_global_used
        from public.orpheus_daily_usage as u
        where u.model = p_model and u.day = current_date;
        return query select false, coalesce(v_global_used, 0),
            (case when p_user_id is null then 80 else v_limit end);
        return;
    end if;

    if p_user_id is null then
        -- Anonymous / global-only path: the §96 behaviour,
        -- plus the global limit in the third column.
        return query select true, v_global_used, 80;
        return;
    end if;

    -- Per-user compare-and-swap: increment only while under
    -- the dashboard limit. On failure, give the global unit
    -- back (used - p_n) so a refused user never spends the
    -- shared budget — the two counters stay exact.
    insert into public.orpheus_user_daily_usage
        (model, day, user_id, used)
    values (p_model, current_date, p_user_id, 0)
    on conflict (model, day, user_id) do nothing;

    update public.orpheus_user_daily_usage as u
    set used = u.used + p_n, updated_at = now()
    where u.model = p_model
      and u.day = current_date
      and u.user_id = p_user_id
      and u.used + p_n <= v_limit
    returning u.used into v_user_used;

    if v_user_used is null then
        update public.orpheus_daily_usage as u
        set used = u.used - p_n, updated_at = now()
        where u.model = p_model and u.day = current_date;
        select u.used into v_user_used
        from public.orpheus_user_daily_usage as u
        where u.model = p_model and u.day = current_date
          and u.user_id = p_user_id;
        return query select false, coalesce(v_user_used, 0), v_limit;
        return;
    end if;
    return query select true, v_user_used, v_limit;
end;
$$;

-- Grants persist across CREATE OR REPLACE, but re-issue them
-- so the fix never depends on that.
grant execute on function public.orpheus_consume(
    text, integer, text) to service_role, authenticated;

-- VERIFY after running (SQL editor — same checks as the §99
-- file tail, plus a regression check that the anonymous call
-- returns exactly ONE row):
--   select proname, pg_get_function_arguments(oid)
--     from pg_proc
--    where proname = 'orpheus_consume'
--      and pronamespace = 'public'::regnamespace;
--     -- must return exactly 1 row:
--     -- orpheus_consume(text, integer, text)
--   select * from orpheus_consume(
--       'canopylabs/orpheus-v1-english', 0);
--     -- must return exactly ONE row: allowed=true,
--     -- daily_limit=80, without incrementing
--   select * from orpheus_consume(
--       'canopylabs/orpheus-v1-english', 0, 'smoke-user');
--     -- must return exactly ONE row: allowed=true, used=0,
--     -- daily_limit=20
--   -- Dashboard-control proof (change a limit, re-read it):
--   update public.orpheus_quota_limits set daily_limit = 5,
--     updated_at = now()
--     where model = 'canopylabs/orpheus-v1-english';
--   select * from orpheus_consume(
--       'canopylabs/orpheus-v1-english', 0, 'smoke-user');
--     -- must return daily_limit=5 (no code change, no
--     -- redeploy — the new limit is live on the next call)
--   update public.orpheus_quota_limits set daily_limit = 20,
--     updated_at = now()
--     where model = 'canopylabs/orpheus-v1-english';
--     -- restore the default afterwards
--   delete from public.orpheus_user_daily_usage
--     where user_id = 'smoke-user';
--   -- N-10 final check:
--   select * from orpheus_consume(
--       'canopylabs/orpheus-v1-english', 1);
--     -- must return allowed=true (consumes 1 from today's
--     -- global budget; intended)
