-- Decision 78: flashcards + Anki export (one-time setup).
-- Paste this into the Supabase SQL editor and run it once,
-- AFTER the decision-69, decision-70 and decision-75 schemas
-- (flashcards reference notebooks). Do NOT run it from the
-- build — the setup runs it by hand against the live project.
--
-- Design: one row per generated flashcard, owned by the user
-- who generated it in that notebook. Generation is one LLM
-- call grounded only in the notebook's documents (see
-- problem1_rag/flashcards.py); the cards are saved here so
-- the notebook's Studio card can list them and export them
-- as a real .apkg (genanki, one deck named after the
-- notebook, one model: front=question, back=answer).
--
-- Writes go through SECURITY DEFINER RPCs (the decision-69
-- lesson: raw-SQL tables carry NO grants for service_role,
-- and the decision-70 delete lesson: a raw PATCH must never
-- decide ownership — each RPC checks auth.uid() = p_user_id
-- inside). Reads go through PostgREST with the caller's JWT,
-- enforced by the RLS policy below (the user_memories
-- pattern, decision 74).
--
-- Deleting a notebook cascades to its flashcards (the FK);
-- deleting a library document does NOT delete cards — a card
-- is generated content, not a document reference.

-- 1. Table: one row per card.
create table if not exists public.flashcards (
  id uuid not null default gen_random_uuid(),
  user_id uuid not null,
  notebook_id uuid not null references public.notebooks(id)
    on delete cascade,
  question text not null,
  answer text not null,
  created_at timestamptz not null default now(),
  primary key (id)
);
create index if not exists flashcards_owner_notebook_created_idx
  on public.flashcards (user_id, notebook_id, created_at desc);

-- 2. RLS: the caller sees only their own flashcards
-- (mirrors user_memories, decision 74).
alter table public.flashcards enable row level security;
create policy "users own their flashcards" on public.flashcards
  for all to authenticated
  using (auth.uid() = user_id) with check (auth.uid() = user_id);

-- 3. Grants (decision-69 lesson: raw-SQL tables carry NO
-- grants; without these, authenticated gets "permission
-- denied" even with a passing policy).
grant select, insert, update, delete
  on public.flashcards to authenticated;

-- 4. Add RPC: insert a batch of cards for one notebook,
-- returning the inserted rows (newest last in the returned
-- order — the list endpoint orders by created_at desc).
-- SECURITY DEFINER, so the auth.uid() check inside is the
-- enforcement; the notebook must belong to the caller, or
-- the call raises 'unknown notebook' (the endpoint has
-- already checked ownership — this is defence in depth).
-- Every column reference is qualified with its table (the
-- decision-75 fix-2 lesson: add_notebook_document failed
-- live with 'column reference "user_id" is ambiguous'
-- because its RETURNS TABLE out-parameters collide with
-- bare column refs — this function RETURNS TABLE (id,
-- notebook_id, question, answer, created_at), so no bare
-- id / notebook_id / question / answer / created_at may
-- appear in the body).
create or replace function public.add_flashcards(
  p_notebook_id uuid, p_cards jsonb, p_user_id uuid default null
) returns table(id uuid, notebook_id uuid, question text,
                answer text, created_at timestamptz)
security definer
as $$
begin
  if p_user_id is null then
    if auth.uid() is not null then
      raise exception 'add_flashcards: user mismatch';
    end if;
  elsif auth.uid() is distinct from p_user_id then
    raise exception 'add_flashcards: user mismatch';
  end if;
  if not exists (select 1 from public.notebooks
                 where notebooks.id = p_notebook_id
                   and (p_user_id is null
                        or notebooks.user_id = p_user_id)) then
    raise exception 'add_flashcards: unknown notebook';
  end if;
  return query
    insert into public.flashcards
      (user_id, notebook_id, question, answer)
    select p_user_id, p_notebook_id, c.question, c.answer
    from jsonb_to_recordset(p_cards) as c(question text, answer text)
    returning flashcards.id, flashcards.notebook_id,
              flashcards.question, flashcards.answer,
              flashcards.created_at;
end; $$ language plpgsql;
grant execute on function
  public.add_flashcards(uuid, jsonb, uuid)
  to authenticated;
grant execute on function
  public.add_flashcards(uuid, jsonb, uuid)
  to service_role;

-- 5. Delete RPC: mirror delete_memory (decision 74) — the
-- ownership check lives inside the function and the DELETE
-- touches only that user's row, returning it (no row = the
-- caller does not own the card → 404). p_user_id defaults
-- to null for the ownerless (service-role) path only: a
-- signed-in caller passing no id is rejected, so no user
-- token can ever take the unscoped branch.
create or replace function public.delete_flashcard(
  p_id uuid, p_user_id uuid default null
) returns table(id uuid, user_id uuid)
security definer
as $$
begin
  if p_user_id is null then
    if auth.uid() is not null then
      raise exception 'delete_flashcard: user mismatch';
    end if;
  elsif auth.uid() is distinct from p_user_id then
    raise exception 'delete_flashcard: user mismatch';
  end if;
  return query
    delete from public.flashcards
    where flashcards.id = p_id
      and (p_user_id is null or flashcards.user_id = p_user_id)
    returning flashcards.id, flashcards.user_id;
end; $$ language plpgsql;
grant execute on function
  public.delete_flashcard(uuid, uuid)
  to authenticated;
grant execute on function
  public.delete_flashcard(uuid, uuid)
  to service_role;
