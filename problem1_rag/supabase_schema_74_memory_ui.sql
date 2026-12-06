-- Decision 74-memory-UI: typed memories + per-user memory settings
-- (one-time setup). Paste this into the Supabase SQL editor and
-- run it once, AFTER supabase_schema_74.sql. Do NOT run it from
-- the build — the setup runs it by hand against the live project.
--
-- §1 extends the decision-74 user_memories table with the
-- phase-2 columns from the 74-fix spec (screenshots 2-3/5):
-- memory_type (profile | episodic | semantic), memory_key (short
-- label, e.g. name, profession, preference, project),
-- memory_value (the raw value), confidence (0-1), is_active.
-- Existing rows keep NULL type/key/value (untyped legacy facts)
-- and is_active true. No source_message_id column: there is no
-- messages table in this app (chat history lives in
-- chat_sessions), so provenance is not stored yet.
--
-- §3 adds the per-user memory settings table (just the enable
-- toggle for now — the Memory screen's "تفعيل الذاكرة").

-- §1. Typed-memory columns + index (spec: (user_id, memory_key,
-- is_active)).
alter table public.user_memories
  add column if not exists memory_type text,
  add column if not exists memory_key text,
  add column if not exists memory_value text,
  add column if not exists confidence double precision,
  add column if not exists is_active boolean not null default true;
create index if not exists user_memories_owner_key_active_idx
  on public.user_memories (user_id, memory_key, is_active);

-- §2. Typed add RPC: like add_memory, plus the phase-2 fields.
-- For profile memories with a key, supersede: older active rows
-- with the same (user, type, key) are deactivated first, so one
-- key holds one current value (e.g. the user's job changes).
-- The 100-fact cap is enforced here as well as in the app.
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
grant execute on function
  public.add_memory_typed(uuid, text, text, text, text, double precision)
  to authenticated;
grant execute on function
  public.add_memory_typed(uuid, text, text, text, text, double precision)
  to service_role;

-- §3. Per-user memory settings: one row per user, just the
-- enable toggle for now. RLS: the caller sees/owns only their
-- own row.
create table if not exists public.user_settings (
  user_id uuid not null primary key,
  memory_enabled boolean not null default true,
  updated_at timestamptz not null default now()
);
alter table public.user_settings enable row level security;
create policy "users own their settings" on public.user_settings
  for all to authenticated
  using (auth.uid() = user_id) with check (auth.uid() = user_id);
grant select, insert, update, delete
  on public.user_settings to authenticated;

-- §4. Set-toggle RPC: upsert the caller's row (SECURITY DEFINER
-- so the auth.uid() check inside is the enforcement).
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
grant execute on function
  public.set_memory_enabled(uuid, boolean)
  to authenticated;
grant execute on function
  public.set_memory_enabled(uuid, boolean)
  to service_role;
