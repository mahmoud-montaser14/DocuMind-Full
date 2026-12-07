-- §99 (N-23, Mahmoud's decision 5) — Supabase-backed
-- per-user Orpheus quota, easily controllable.
--
-- WRITTEN, NOT RUN: Supabase migrations are applied by hand
-- (see MIGRATIONS.md §1, row 20 — this file runs AFTER
-- supabase_schema_96_orpheus_budget.sql, never before it).
-- Do not apply this file as part of the §99 code change; the
-- in-memory per-user cap in problem1_rag/orpheus_budget.py
-- (env DOCUMIND_ORPHEUS_PER_USER_DAILY_LIMIT, default 20)
-- is the enforcement until this file lands, and the app must
-- keep working with or without it (fail-open: any RPC
-- failure falls back to the in-memory counter).
--
-- What it adds, over the §96 file:
--   * orpheus_quota_limits — one row per model: the daily
--     per-user limit. THIS IS THE CONTROL: changing a limit
--     is an UPDATE (or INSERT) on this table in the Supabase
--     dashboard (Table Editor → orpheus_quota_limits →
--     edit daily_limit) — no code change, no redeploy, no
--     new migration. The new orpheus_consume reads the row
--     on every call, so a change takes effect on the very
--     next voice request (the app caches the last-seen limit
--     for at most 5 minutes for its local pre-check — see
--     orpheus_budget.py — so the worst case is a 5-minute
--     lag on the pre-check only; the RPC itself is always
--     authoritative). No row for a model → the 20/day
--     default. daily_limit 0 blocks that model for every
--     user (an admin off-switch, not "unlimited").
--   * orpheus_user_daily_usage — one row per (model, UTC
--     day, user_id): the durable per-user counter, so the
--     cap survives cold starts and counts across instances.
--   * orpheus_consume(p_model, p_n, p_user_id) — the §96
--     function, redefined: same global 80-request safety
--     margin, plus the per-user compare-and-swap against the
--     limit above. Returns (allowed, used, daily_limit):
--     `used` is the caller's per-user count when a user id
--     is given (the global count otherwise), and
--     `daily_limit` is the limit that was applied (80 for
--     the anonymous/global path, the per-user limit when a
--     user id is given) — so the app can report the true
--     remainder without a second query. The return type
--     GAINS a column, so the old function is DROPPED first
--     (CREATE OR REPLACE cannot change a return type —
--     live 42P13, 2026-12-06).
--
-- Ordering warning: §96 must run before this file (the
-- global table orpheus_daily_usage is created there). Never
-- run §96 after this file — it would recreate the 2-arg
-- orpheus_consume alongside this 3-arg one, and PostgREST
-- would answer 300 "multiple choices" to every budget call
-- until one overload is dropped.

create table if not exists public.orpheus_quota_limits (
    model text primary key,
    daily_limit integer not null check (daily_limit >= 0),
    updated_at timestamptz not null default now()
);

create table if not exists public.orpheus_user_daily_usage (
    model text not null,
    day date not null,
    user_id text not null,
    used integer not null default 0,
    updated_at timestamptz not null default now(),
    primary key (model, day, user_id)
);

-- Service-role-only tables, like orpheus_daily_usage (§96):
-- RLS enabled with no permissive policy, so they are
-- reachable only via the service key / SECURITY DEFINER
-- function below. No per-user row is ever read through RLS.
alter table public.orpheus_quota_limits enable row level security;
alter table public.orpheus_user_daily_usage enable row level security;

-- Raw-SQL tables carry NO grants: service_role bypasses RLS
-- but still needs an explicit GRANT (live, decision 69 and
-- fix round 2). The §96 file never granted anything on
-- orpheus_daily_usage, so this file grants that too —
-- idempotent, safe to re-run.
grant select, insert, update, delete
    on public.orpheus_quota_limits to service_role;
grant select, insert, update, delete
    on public.orpheus_user_daily_usage to service_role;
grant select, insert, update, delete
    on public.orpheus_daily_usage to service_role;

-- The defaults, seeded so the dashboard shows them: the two
-- models the app actually calls (audio_overview.py), 20
-- requests per user per day each. on conflict do nothing —
-- a limit Mahmoud already changed is never overwritten by
-- a re-run. Any other model falls back to 20 in the
-- function below, so new models need no seed row.
insert into public.orpheus_quota_limits (model, daily_limit)
values ('canopylabs/orpheus-v1-english', 20),
       ('canopylabs/orpheus-arabic-saudi', 20)
on conflict (model) do nothing;

-- The return type gains a column (daily_limit), so DROP the
-- §96 function first — CREATE OR REPLACE cannot change a
-- return type (live 42P13, 2026-12-06 04:22 EET).
drop function if exists public.orpheus_consume(text, integer);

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
    -- safety margin under the 100/day cap): increment only
    -- while under it. On failure, report the current global
    -- count without touching anything.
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
    end if;

    if p_user_id is null then
        -- Anonymous / global-only path: the §96 behaviour,
        -- plus the global limit in the third column.
        return query select true, v_global_used, 80;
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
    end if;
    return query select true, v_user_used, v_limit;
end;
$$;

-- The app calls the RPC with the service key (PostgREST);
-- grant EXECUTE explicitly so the call never depends on
-- the default PUBLIC grant surviving a future hardening.
grant execute on function public.orpheus_consume(
    text, integer, text) to service_role, authenticated;

-- Stale days accumulate one row per model per day (and per
-- user); a weekly cleanup keeps both tables small (rows
-- older than 7 days are never read again — the budget is
-- per current UTC day). Run by hand, e.g.:
--   delete from public.orpheus_daily_usage
--   where day < current_date - interval '7 days';
--   delete from public.orpheus_user_daily_usage
--   where day < current_date - interval '7 days';

-- VERIFY after running (SQL editor — the §96 file must have
-- run first, and the N-10 query still works, now with the
-- third column):
--   select * from public.orpheus_quota_limits
--     order by model;
--     -- must return 2 rows (english + arabic-saudi, 20 each)
--   select column_name, data_type
--     from information_schema.columns
--    where table_schema = 'public'
--      and table_name = 'orpheus_user_daily_usage'
--     order by ordinal_position;
--     -- must return 5 rows: model, day, user_id, used,
--     -- updated_at
--   select proname, pg_get_function_arguments(oid)
--     from pg_proc
--    where proname = 'orpheus_consume'
--      and pronamespace = 'public'::regnamespace;
--     -- must return exactly 1 row:
--     -- orpheus_consume(text, integer, text)
--   -- Smoke test (no user → the §96 shape, plus the limit):
--   select * from orpheus_consume(
--       'canopylabs/orpheus-v1-english', 0);
--     -- must return allowed=true, used=<today's global>,
--     -- daily_limit=80, without incrementing
--   -- Smoke test (a user → the per-user limit applies):
--   select * from orpheus_consume(
--       'canopylabs/orpheus-v1-english', 0, 'smoke-user');
--     -- must return allowed=true, used=0, daily_limit=20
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
--   -- Cleanup of the smoke rows (the 0-consumes inserted
--   -- them at used=0 — harmless, but tidy):
--   delete from public.orpheus_user_daily_usage
--     where user_id = 'smoke-user';
