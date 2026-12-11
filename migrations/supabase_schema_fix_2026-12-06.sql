-- FIX ROUND 2 — live patch (one-time run, 2026-12-06).
-- Paste this into the Supabase SQL editor and run it once
-- against the live project. Do NOT run it from the build.
-- It is IDEMPOTENT: every statement is safe to re-run.
-- §3/§4/§5 each DROP the function first: the live
-- set_memory_enabled predates the migration and RETURNS boolean,
-- so CREATE OR REPLACE fails with 42P13 (first patch run,
-- 2026-12-06 04:22 EET); the DROPs make the patch work on any
-- prior shape.
--
-- What it fixes (all four found by live verification of the
-- bcd930a deployment):
--
-- 1. Memory save 403: GET /rest/v1/user_settings failed with
--    "permission denied for table user_settings" when the chat
--    tried to save a fact. The table was granted to
--    `authenticated` only, but the server reads it with the
--    service key — and service_role bypasses RLS but still
--    needs an explicit GRANT (the decision-69 lesson). §1
--    grants service_role on every table the server touches
--    with the service key; §2 grants it EXECUTE on the four
--    share-link RPCs (same missing-grant pattern: the server
--    calls get_share_link with the service key).
--
-- 2. Share-link create 400: POST /rest/v1/rpc/create_share_link
--    failed with 'column reference "notebook_id" is ambiguous'.
--    Its RETURNS TABLE out-parameters ARE the table's column
--    names, so the bare `on conflict (notebook_id)` collided
--    at plan time (decision-75 fix-2, again). §3 rewrites it
--    with an existence check + plain INSERT; the unique
--    constraint still guards the race.
--
-- 3. The same latent collision in the 74-memory-UI RPCs,
--    found by the fix-round-2 audit — both would have failed
--    the moment the 403 was fixed and a save/toggle finally
--    reached them: §4 add_memory_typed's UPDATE had bare
--    memory_type / memory_key / is_active (all
--    out-parameters); §5 set_memory_enabled used
--    `on conflict (user_id)`. Both rewritten the same way.
--
-- The same fixed bodies are in
-- supabase_schema_80_share_links.sql and
-- supabase_schema_74_memory_ui.sql — this file is only the
-- live catch-up for a database that already ran those files.

-- §1. service_role table grants (decision-69 lesson: raw-SQL
-- tables carry NO grants for service_role; without these the
-- service-key path gets "permission denied" even where an RPC
-- or RLS would otherwise allow it). documents/chunks already
-- have `grant all ... to service_role` (decision 69); the
-- tables below had `authenticated` only.
grant select, insert, update, delete
  on public.user_settings to service_role;
grant select, insert, update, delete
  on public.user_memories to service_role;
grant select, insert, update, delete
  on public.chat_sessions to service_role;
grant select, insert, update, delete
  on public.flashcards to service_role;
grant select, insert, update, delete
  on public.share_links to service_role;
grant select, insert, update, delete
  on public.notebooks to service_role;
grant select, insert, update, delete
  on public.notebook_documents to service_role;

-- §2. service_role EXECUTE on the four share-link RPCs.
grant execute on function public.create_share_link(
  text, uuid, uuid) to service_role;
grant execute on function public.get_share_link_by_notebook(
  uuid, uuid) to service_role;
grant execute on function public.get_share_link(text)
  to service_role;
grant execute on function public.delete_share_link(
  uuid, uuid) to service_role;

-- §3. Fixed create_share_link (CREATE OR REPLACE — same body
-- as supabase_schema_80_share_links.sql).
-- DROP first (robustness: CREATE OR REPLACE cannot change a
-- return type).
drop function if exists public.create_share_link(text, uuid, uuid);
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

-- §4. Fixed add_memory_typed (CREATE OR REPLACE — same body
-- as supabase_schema_74_memory_ui.sql §2). Only the UPDATE
-- changed: every column reference qualified.
-- DROP first (robustness: CREATE OR REPLACE cannot change a
-- return type).
drop function if exists public.add_memory_typed(uuid, text, text, text, text, double precision);
create or replace function public.add_memory_typed(
  p_user_id uuid, p_content text, p_memory_type text default null,
  p_memory_key text default null, p_memory_value text default null,
  p_confidence double precision default null
) returns table(id uuid, content text, created_at timestamptz,
                memory_type text, memory_key text,
                memory_value text, confidence double precision,
                is_active boolean)
security definer
as $$
declare
  v_count integer;
begin
  if auth.uid() is distinct from p_user_id then
    raise exception 'add_memory_typed: user mismatch';
  end if;
  select count(*) into v_count from public.user_memories
    where user_id = p_user_id;
  if v_count >= 100 then
    raise exception 'add_memory_typed: memory limit reached (100)';
  end if;
  if p_memory_type = 'profile' and p_memory_key is not null then
    -- Every column reference qualified (the 75-fix-2 lesson):
    -- memory_type / memory_key / is_active ARE the RETURNS
    -- TABLE out-parameters, so the bare refs used to fail at
    -- plan time with 'column reference ... is ambiguous'
    -- (found by the fix-round-2 audit, 2026-12-06 — this
    -- would have failed the moment the user_settings 403 was
    -- fixed and a save finally reached this RPC).
    update public.user_memories set is_active = false
      where user_memories.user_id = p_user_id
        and user_memories.memory_type = 'profile'
        and user_memories.memory_key = p_memory_key
        and user_memories.is_active;
  end if;
  return query
    insert into public.user_memories
      (user_id, content, memory_type, memory_key, memory_value,
       confidence, is_active)
    values (p_user_id, p_content, p_memory_type, p_memory_key,
            p_memory_value, p_confidence, true)
    returning user_memories.id, user_memories.content,
              user_memories.created_at, user_memories.memory_type,
              user_memories.memory_key, user_memories.memory_value,
              user_memories.confidence, user_memories.is_active;
end; $$ language plpgsql;

-- §5. Fixed set_memory_enabled (CREATE OR REPLACE — same body
-- as supabase_schema_74_memory_ui.sql §4). No ON CONFLICT
-- clause: the RETURNS TABLE out-parameter `user_id` IS the
-- table's column, so a bare `on conflict (user_id)` fails at
-- plan time with 'column reference "user_id" is ambiguous'.
-- DROP first (2026-12-06 04:22 EET: the first patch run failed
-- here with 42P13 "cannot change return type of existing
-- function"): the live set_memory_enabled predates the
-- migration and RETURNS boolean, so CREATE OR REPLACE cannot
-- change it to RETURNS TABLE. The TABLE form is the correct
-- target — the app expects a row (supabase_store.py returns
-- rows[0]).
drop function if exists public.set_memory_enabled(uuid, boolean);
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
