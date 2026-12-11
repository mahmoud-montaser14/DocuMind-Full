-- §98 (N-19) — notebook share links expire.
--
-- WRITTEN, NOT RUN: Supabase migrations are applied by hand
-- (see DEPLOY.md). Do not apply this file as part of the §98
-- code change; the app must keep working with or without it
-- (export_share.py treats a missing expires_at as "no
-- expiry"). LIVE-RUN STEP (owed): paste this file into the
-- Supabase SQL editor, run it once, then run the verification
-- queries at the bottom and confirm: (1) the column exists,
-- (2) a freshly created link carries expires_at ~30 days out,
-- (3) pre-existing links still have expires_at NULL.
--
-- Why: share links (§80) use a strong token and have
-- revocation, but no expiry — a leaked token works forever.
-- New links now default to 30 days. EXISTING LINKS ARE
-- DELIBERATELY UNAFFECTED: the column is added with NO
-- default on existing rows, so every pre-existing link keeps
-- expires_at NULL, which the code reads as "never expires".
-- (A volatile DEFAULT on ADD COLUMN would backfill existing
-- rows with an expiry — that is why the default is set in a
-- separate ALTER COLUMN afterwards, applying to future
-- inserts only.)
--
-- The four §80 RPCs are redefined (DROP first: CREATE OR
-- REPLACE cannot change a return type) to return expires_at
-- as well, so the app can enforce expiry without a store
-- change — the store returns rows[0] verbatim, and the new
-- column rides along. create_share_link also accepts an
-- optional p_expires_at (default NULL -> now() + 30 days);
-- the store's current call (3 args) keeps working because
-- the 4th parameter has a default. Column references stay
-- qualified with the table name (the 75-fix-2 lesson: the
-- RETURNS TABLE out-parameters ARE the table's column names,
-- so a bare reference is ambiguous).
--
-- 1. Column: NULL for every existing row (no expiry), a
-- 30-day default for every future insert.
alter table public.share_links
  add column if not exists expires_at timestamptz;
alter table public.share_links
  alter column expires_at
  set default now() + interval '30 days';

-- 2. RPCs, redefined to carry expires_at. DROP first —
-- the return type gains a column.
drop function if exists public.create_share_link(
  text, uuid, uuid);
create or replace function public.create_share_link(
    p_token text, p_notebook_id uuid, p_user_id uuid,
    p_expires_at timestamptz default null)
  returns table (token text, user_id uuid,
                 notebook_id uuid, created_at timestamptz,
                 expires_at timestamptz)
  language plpgsql security definer as $$
begin
  if auth.uid() <> p_user_id then
    raise exception 'create_share_link: user mismatch';
  end if;
  if not exists (select 1 from public.notebooks
                 where notebooks.id = p_notebook_id
                   and notebooks.user_id = p_user_id) then
    raise exception 'create_share_link: unknown notebook';
  end if;
  -- One link per notebook (unique on notebook_id): create it
  -- only when there is none yet, then return the row either
  -- way. NO on-conflict clause here — the 75-fix-2 lesson:
  -- the RETURNS TABLE out-parameters ARE the table's column
  -- names (token / user_id / notebook_id / created_at /
  -- expires_at), so a bare `on conflict (notebook_id)`
  -- fails at plan time with 'column reference
  -- "notebook_id" is ambiguous' (live, 2026-12-06). The
  -- unique constraint still guards the race: a concurrent
  -- create raises unique_violation, which falls through to
  -- returning the existing row.
  if not exists (select 1 from public.share_links
                 where share_links.notebook_id = p_notebook_id) then
    begin
      insert into public.share_links
        (token, user_id, notebook_id, expires_at)
        values (p_token, p_user_id, p_notebook_id,
                coalesce(p_expires_at,
                         now() + interval '30 days'));
    exception when unique_violation then
      null;
    end;
  end if;
  return query
    select share_links.token, share_links.user_id,
           share_links.notebook_id, share_links.created_at,
           share_links.expires_at
      from public.share_links
     where share_links.notebook_id = p_notebook_id
       and share_links.user_id = p_user_id;
end;
$$;

drop function if exists public.get_share_link_by_notebook(
  uuid, uuid);
create or replace function public.get_share_link_by_notebook(
    p_notebook_id uuid, p_user_id uuid)
  returns table (token text, user_id uuid,
                 notebook_id uuid, created_at timestamptz,
                 expires_at timestamptz)
  language plpgsql security definer as $$
begin
  if auth.uid() <> p_user_id then
    raise exception 'get_share_link_by_notebook: user mismatch';
  end if;
  return query
    select share_links.token, share_links.user_id,
           share_links.notebook_id, share_links.created_at,
           share_links.expires_at
      from public.share_links
     where share_links.notebook_id = p_notebook_id
       and share_links.user_id = p_user_id;
end;
$$;

drop function if exists public.get_share_link(text);
create or replace function public.get_share_link(p_token text)
  returns table (token text, user_id uuid,
                 notebook_id uuid, created_at timestamptz,
                 expires_at timestamptz)
  language plpgsql security definer as $$
-- PUBLIC lookup: no auth.uid() check by design — the token is
-- the credential, and the caller learns nothing beyond the
-- single row it names (an unknown token returns no rows).
-- Expiry is enforced by the app (GET /share answers 410 for
-- an expired row), not by this function.
begin
  return query
    select share_links.token, share_links.user_id,
           share_links.notebook_id, share_links.created_at,
           share_links.expires_at
      from public.share_links
     where share_links.token = p_token;
end;
$$;

drop function if exists public.delete_share_link(
  uuid, uuid);
create or replace function public.delete_share_link(
    p_notebook_id uuid, p_user_id uuid)
  returns table (token text, user_id uuid,
                 notebook_id uuid, created_at timestamptz,
                 expires_at timestamptz)
  language plpgsql security definer as $$
declare
  v_row public.share_links%rowtype;
begin
  if auth.uid() <> p_user_id then
    raise exception 'delete_share_link: user mismatch';
  end if;
  delete from public.share_links
   where share_links.notebook_id = p_notebook_id
     and share_links.user_id = p_user_id
   returning * into v_row;
  if not found then
    return;
  end if;
  return query select v_row.token, v_row.user_id,
                      v_row.notebook_id, v_row.created_at,
                      v_row.expires_at;
end;
$$;

-- 3. Grants: EXECUTE on the RPCs for the roles that call them.
-- create_share_link's signature gains a 4th (defaulted)
-- parameter, so the grants name the new 4-arg signature; the
-- old 3-arg grants are dropped with the old functions.
grant execute on function public.create_share_link(
  text, uuid, uuid, timestamptz) to authenticated;
grant execute on function public.create_share_link(
  text, uuid, uuid, timestamptz) to service_role;
grant execute on function public.get_share_link_by_notebook(
  uuid, uuid) to authenticated;
grant execute on function public.get_share_link_by_notebook(
  uuid, uuid) to service_role;
grant execute on function public.get_share_link(text)
  to authenticated;
grant execute on function public.get_share_link(text)
  to service_role;
grant execute on function public.delete_share_link(
  uuid, uuid) to authenticated;
grant execute on function public.delete_share_link(
  uuid, uuid) to service_role;

-- 4. Verification (run by hand after applying, live):
--   select column_name, column_default, is_nullable
--     from information_schema.columns
--    where table_name = 'share_links' and column_name = 'expires_at';
--   -- expect: default "now() + '30 days'::interval", nullable YES
--   select token, expires_at from public.share_links;
--   -- expect: pre-existing rows NULL; rows created after this
--   -- migration ~30 days in the future.
--   select * from public.get_share_link('<a token>');
--   -- expect: the row, with expires_at populated.
