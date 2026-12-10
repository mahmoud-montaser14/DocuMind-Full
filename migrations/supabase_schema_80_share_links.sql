-- Decision 80: export PDF/Word + share link (one-time setup).
-- Paste this into the Supabase SQL editor and run it once,
-- AFTER the decision-69, decision-70, decision-73, decision-74
-- and decision-75 schemas. Do NOT run it from the build — the
-- setup runs it by hand against the live project.
--
-- Design: a notebook's owner can create ONE public share link
-- for it (a random token; anyone with the token reads that
-- notebook's documents, nothing else). The token IS the
-- credential — GET /share/{token} needs no account — so the
-- public lookup RPC checks nothing about the caller and returns
-- only the row the token names. Deleting a notebook cascades
-- to its share link (foreign key), and revoking deletes the row.
--
-- Writes go through SECURITY DEFINER RPCs (the decision-69
-- lesson: raw-SQL tables carry NO grants for service_role,
-- and the decision-70 delete lesson: a raw PATCH must never
-- decide ownership — the RPC checks auth.uid() = p_user_id
-- inside). RLS is enabled with no policies (decision-69
-- pattern: service role only); authenticated gets SELECT on
-- the table plus EXECUTE on the RPCs.
--
-- The 75-fix-2 lesson: the RPCs return OUT parameters named
-- token / user_id / notebook_id / created_at — which ARE the
-- table's column names — so a bare column reference inside a
-- body IS ambiguous against them (a bare `on conflict
-- (notebook_id)` failed live with 'column reference
-- "notebook_id" is ambiguous', 2026-12-06). Every column
-- reference in these bodies is therefore qualified with its
-- table name, and no body uses an ON CONFLICT clause naming
-- one of them: create_share_link checks existence first and
-- inserts plainly, and the unique constraint guards the
-- race (caught as unique_violation).

-- 1. Table.
create table if not exists public.share_links (
  token text primary key,
  user_id uuid not null,
  notebook_id uuid not null references public.notebooks(id)
    on delete cascade,
  created_at timestamptz not null default now(),
  unique (notebook_id)
);
create index if not exists share_links_notebook_idx
  on public.share_links (notebook_id);

-- 2. RLS: enabled, no policies (service role only).
alter table public.share_links enable row level security;

-- 3. Grants (decision-69 lesson: raw-SQL tables carry NO
-- grants; without these, authenticated gets "permission
-- denied" even where an RPC would otherwise allow it).
grant select on public.share_links to authenticated;

-- 4. RPCs.
create or replace function public.create_share_link(
    p_token text, p_notebook_id uuid, p_user_id uuid)
  returns table (token text, user_id uuid,
                 notebook_id uuid, created_at timestamptz)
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
  -- names (token / user_id / notebook_id / created_at), so a
  -- bare `on conflict (notebook_id)` fails at plan time with
  -- 'column reference "notebook_id" is ambiguous' (live,
  -- 2026-12-06). The unique constraint still guards the
  -- race: a concurrent create raises unique_violation, which
  -- falls through to returning the existing row.
  if not exists (select 1 from public.share_links
                 where share_links.notebook_id = p_notebook_id) then
    begin
      insert into public.share_links (token, user_id, notebook_id)
        values (p_token, p_user_id, p_notebook_id);
    exception when unique_violation then
      null;
    end;
  end if;
  return query
    select share_links.token, share_links.user_id,
           share_links.notebook_id, share_links.created_at
      from public.share_links
     where share_links.notebook_id = p_notebook_id
       and share_links.user_id = p_user_id;
end;
$$;

create or replace function public.get_share_link_by_notebook(
    p_notebook_id uuid, p_user_id uuid)
  returns table (token text, user_id uuid,
                 notebook_id uuid, created_at timestamptz)
  language plpgsql security definer as $$
begin
  if auth.uid() <> p_user_id then
    raise exception 'get_share_link_by_notebook: user mismatch';
  end if;
  return query
    select share_links.token, share_links.user_id,
           share_links.notebook_id, share_links.created_at
      from public.share_links
     where share_links.notebook_id = p_notebook_id
       and share_links.user_id = p_user_id;
end;
$$;

create or replace function public.get_share_link(p_token text)
  returns table (token text, user_id uuid,
                 notebook_id uuid, created_at timestamptz)
  language plpgsql security definer as $$
-- PUBLIC lookup: no auth.uid() check by design — the token is
-- the credential, and the caller learns nothing beyond the
-- single row it names (an unknown token returns no rows).
begin
  return query
    select share_links.token, share_links.user_id,
           share_links.notebook_id, share_links.created_at
      from public.share_links
     where share_links.token = p_token;
end;
$$;

create or replace function public.delete_share_link(
    p_notebook_id uuid, p_user_id uuid)
  returns table (token text, user_id uuid,
                 notebook_id uuid, created_at timestamptz)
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
                      v_row.notebook_id, v_row.created_at;
end;
$$;

-- 5. Grants: EXECUTE on the RPCs for the roles that call them.
-- The owner RPCs run under the caller's JWT (authenticated);
-- get_share_link is called by the server with the service key
-- (no user token — the token is the credential), so it needs
-- the service_role grant too. The other three get it as well:
-- the server must be able to call them on the service-key
-- path, and a missing EXECUTE grant fails as 403, not 400
-- (live, 2026-12-06: the user_settings read failed the same
-- way — service_role bypasses RLS but still needs the grant).
grant execute on function public.create_share_link(
  text, uuid, uuid) to authenticated;
grant execute on function public.create_share_link(
  text, uuid, uuid) to service_role;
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
