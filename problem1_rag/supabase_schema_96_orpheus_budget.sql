-- §96 (P1-9) — durable Orpheus per-day counter.
--
-- WRITTEN, NOT RUN: Supabase migrations are applied by hand
-- (see DEPLOY.md). Do not apply this file as part of the §96
-- code change; the in-memory counter in
-- problem1_rag/orpheus_budget.py is the enforcement until
-- this table lands, and the app must keep working with or
-- without it.
--
-- The Orpheus models allow 100 requests/day per model. The
-- in-memory counter is per-process, so a multi-instance
-- deployment counts per instance and a cold start resets the
-- count. This table makes the budget durable and shared:
-- one row per (model, UTC day), incremented with a
-- compare-and-swap so concurrent instances cannot overspend
-- the cap. The app should consume with:
--   select * from orpheus_consume(p_model, p_n);
-- which returns (allowed boolean, used int) and only
-- increments when used + p_n <= 80 (the safety margin under
-- the 100/day cap — the last 20 stay spare for in-flight
-- work and clock skew).

create table if not exists public.orpheus_daily_usage (
    model text not null,
    day date not null,
    used integer not null default 0,
    updated_at timestamptz not null default now(),
    primary key (model, day)
);

-- The counter is a global service budget, not per-user data:
-- the service role (used by the app server) owns it, and no
-- per-user row is ever read through RLS. Keep RLS enabled
-- with no permissive policy for anon/authenticated, so the
-- table is reachable only via the service key / SECURITY
-- DEFINER function below.
alter table public.orpheus_daily_usage enable row level security;

create or replace function public.orpheus_consume(
    p_model text, p_n integer default 1)
returns table (allowed boolean, used integer)
language plpgsql
security definer
as $$
declare
    v_used integer;
begin
    -- One atomic upsert: insert the row at 0 when the day is
    -- new, then increment only while under the 80-request
    -- safety margin. The UPDATE ... WHERE used + p_n <= 80
    -- is the compare-and-swap: two concurrent callers cannot
    -- both pass the cap.
    insert into public.orpheus_daily_usage (model, day, used)
    values (p_model, current_date, 0)
    on conflict (model, day) do nothing;

    update public.orpheus_daily_usage as u
    set used = u.used + p_n, updated_at = now()
    where u.model = p_model
      and u.day = current_date
      and u.used + p_n <= 80
    returning u.used into v_used;

    if v_used is null then
        -- Cap reached (or p_n alone exceeds it): report the
        -- current count without incrementing.
        select u.used into v_used
        from public.orpheus_daily_usage as u
        where u.model = p_model and u.day = current_date;
        return query select false, coalesce(v_used, 0);
    end if;
    return query select true, v_used;
end;
$$;

-- Stale days accumulate one row per model per day; a weekly
-- cleanup keeps the table small (rows older than 7 days are
-- never read again — the budget is per current UTC day).
-- Run by hand, e.g.:
--   delete from public.orpheus_daily_usage
--   where day < current_date - interval '7 days';
