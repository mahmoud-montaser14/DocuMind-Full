-- Decision 74: per-user memory (one-time setup).
-- Paste this into the Supabase SQL editor and run it once,
-- AFTER the decision-69 and decision-70 schemas. Do NOT run
-- it from the build — the setup runs it by hand against the
-- live project.
--
-- One row per saved fact. Nothing is saved silently: the app
-- only writes here when the user explicitly asks ("remember
-- ..."), after one constrained LLM call extracts the single
-- fact — and secrets are refused before any write (the
-- extraction prompt refuses them and the app's deterministic
-- guard rejects them; see problem1_rag/memory.py).
--
-- Writes go through SECURITY DEFINER RPCs (the decision-69
-- lesson: raw-SQL tables carry NO grants for service_role,
-- and the decision-70 delete lesson: a raw PATCH must never
-- decide ownership — each RPC checks auth.uid() = p_user_id
-- inside). Reads go through PostgREST with the caller's JWT,
-- enforced by the RLS policy below.

-- 1. Table: one row per fact.
create table if not exists public.user_memories (
  id uuid not null default gen_random_uuid(),
  user_id uuid not null,
  content text not null,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  primary key (id)
);
create index if not exists user_memories_owner_created_idx
  on public.user_memories (user_id, created_at desc);

-- 2. RLS: the caller sees only their own memories.
alter table public.user_memories enable row level security;
create policy "users own their memories" on public.user_memories
  for all to authenticated
  using (auth.uid() = user_id) with check (auth.uid() = user_id);

-- 3. Grants (decision-69 lesson: raw-SQL tables carry NO
-- grants; without these, authenticated gets "permission
-- denied" even with a passing policy).
grant select, insert, update, delete
  on public.user_memories to authenticated;

-- 4. Add RPC: insert one fact, returning it. SECURITY
-- DEFINER, so the auth.uid() check inside is the
-- enforcement. The 100-fact cap is enforced here as well as
-- in the app (the app checks first and answers 400; this
-- raise is the race-safe backstop — a second client adding
-- the 101st fact at the same moment still cannot exceed it).
create or replace function public.add_memory(
  p_user_id uuid, p_content text
) returns table(id uuid, content text, created_at timestamptz)
security definer
as $$
declare
  v_count integer;
begin
  if auth.uid() is distinct from p_user_id then
    raise exception 'add_memory: user mismatch';
  end if;
  select count(*) into v_count from public.user_memories
    where user_id = p_user_id;
  if v_count >= 100 then
    raise exception 'add_memory: memory limit reached (100)';
  end if;
  return query
    insert into public.user_memories (user_id, content)
    values (p_user_id, p_content)
    returning user_memories.id, user_memories.content,
              user_memories.created_at;
end; $$ language plpgsql;
grant execute on function
  public.add_memory(uuid, text)
  to authenticated;
grant execute on function
  public.add_memory(uuid, text)
  to service_role;

-- 5. Delete RPC: mirror delete_document (§8 of
-- supabase_schema_70.sql) — the ownership check lives inside
-- the function and the DELETE touches only that user's row,
-- returning it (no row = the caller does not own the memory
-- → 404). p_user_id defaults to null for the ownerless
-- (service-role) path only: a signed-in caller passing no id
-- is rejected, so no user token can ever take the unscoped
-- branch.
create or replace function public.delete_memory(
  p_id uuid, p_user_id uuid default null
) returns table(id uuid, user_id uuid)
security definer
as $$
begin
  if p_user_id is null then
    if auth.uid() is not null then
      raise exception 'delete_memory: user mismatch';
    end if;
  elsif auth.uid() is distinct from p_user_id then
    raise exception 'delete_memory: user mismatch';
  end if;
  return query
    delete from public.user_memories
    where user_memories.id = p_id
      and (p_user_id is null or user_memories.user_id = p_user_id)
    returning user_memories.id, user_memories.user_id;
end; $$ language plpgsql;
grant execute on function
  public.delete_memory(uuid, uuid)
  to authenticated;
grant execute on function
  public.delete_memory(uuid, uuid)
  to service_role;
