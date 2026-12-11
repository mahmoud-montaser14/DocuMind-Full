-- Decision 70: per-user ownership (one-time setup).
-- Paste this into the Supabase SQL editor and run it once,
-- AFTER the decision-69 schema. Extends problem1_rag/
-- supabase_schema.sql; do NOT run it from the build — the
-- setup runs it by hand against the live project.
--
-- The library is EMPTY (verified live 2026-12-05), so the
-- backfill rule is a DELETE, not a migration: any row with no
-- owner is an orphan test row and is dropped with its chunks
-- (CASCADE). It cannot belong to a real user, because accounts
-- do not exist yet.
--
-- Two corrections vs the design's §2 SQL (see the decisions.md
-- entry 70): (1) the chunks FK must be dropped BEFORE the
-- documents PK — Postgres refuses to drop a PK a foreign key
-- still references; (2) the execute grant must name the NEW
-- 7-arg ingest_document signature — the design's §4 grant
-- named the old 6-arg function, which §5 drops, so without
-- this fix authenticated ingest would 403. The new function
-- is also declared SECURITY DEFINER (CREATE OR REPLACE does
-- not preserve that attribute from the old function).
--
-- Third correction (live failure 2026-12-05, decision-70 fix):
-- (3) the decision-69 unique (doc_id, chunk_index) constraint
-- was never dropped, so two users uploading the same filename
-- collided on it — user B's upload failed with HTTP 409
-- "duplicate key value violates unique constraint
-- chunks_doc_id_chunk_index_key" even though the PK is now
-- (user_id, chunk_id). The old constraint is dropped below
-- and replaced by a user-scoped one; without this, same-name
-- uploads across users can never succeed.

-- 1. Owner column on documents.
alter table public.documents add column if not exists user_id uuid;
delete from public.documents where user_id is null;  -- chunks CASCADE
alter table public.documents alter column user_id set not null;

-- 2. Same on chunks (chunk_id alone is NOT unique across users:
-- two users uploading "notes.txt" build the same "notes.txt#c0").
alter table public.chunks add column if not exists user_id uuid;
-- chunks of deleted docs are already gone (CASCADE on the old FK);
-- any stragglers with no owner go the same way:
delete from public.chunks where user_id is null;
alter table public.chunks alter column user_id set not null;

-- 3. Composite identity. ORDER MATTERS: drop the chunks FK
-- first (it references documents(doc_id)), then the documents
-- PK, then rebuild both PKs and the composite FK.
alter table public.chunks drop constraint if exists chunks_doc_id_fkey;
alter table public.documents drop constraint if exists documents_pkey;
alter table public.documents add primary key (user_id, doc_id);
alter table public.chunks drop constraint if exists chunks_pkey;
alter table public.chunks add primary key (user_id, chunk_id);
alter table public.chunks add constraint chunks_owner_fkey
  foreign key (user_id, doc_id)
  references public.documents (user_id, doc_id) on delete cascade;
drop index if exists chunks_doc_idx;
create index if not exists chunks_owner_idx
  on public.chunks (user_id, doc_id, chunk_index);
create index if not exists documents_owner_updated_idx
  on public.documents (user_id, updated_at) where deleted_at is null;

-- 3b. Drop the decision-69 unique constraint and replace it
-- with a user-scoped one (see the header note (3)): the old
-- unique (doc_id, chunk_index) has no owner in its key, so it
-- collides across users; the new one matches the PK's
-- ownership. The old constraint's Postgres name is
-- chunks_doc_id_chunk_index_key.
alter table public.chunks drop constraint if exists chunks_doc_id_chunk_index_key;
alter table public.chunks add constraint chunks_user_doc_chunk_idx unique (user_id, doc_id, chunk_index);

-- 4. RLS policies: the caller sees only their own rows.
-- (RLS is already ON from decision 69; there are still no
-- policies for anon, so anon gets nothing.)
create policy "users own their documents" on public.documents
  for all to authenticated
  using (auth.uid() = user_id) with check (auth.uid() = user_id);
create policy "users own their chunks" on public.chunks
  for all to authenticated
  using (auth.uid() = user_id) with check (auth.uid() = user_id);

-- 5. Grants (decision-69 lesson: raw-SQL tables carry NO
-- grants; without these, authenticated gets "permission denied"
-- even with a passing policy).
grant select, insert, update, delete
  on public.documents, public.chunks to authenticated;

-- 6. Ingest RPC: take the owner, enforce it inside (SECURITY
-- DEFINER bypasses RLS, so this check is the enforcement).
create or replace function public.ingest_document(
  p_user_id uuid, p_doc_id text, p_saved_name text,
  p_original_name text, p_mime text, p_size_bytes integer,
  p_chunks jsonb
) returns void
security definer
as $$
begin
  if auth.uid() is distinct from p_user_id then
    raise exception 'ingest_document: user mismatch';
  end if;
  delete from public.chunks
    where doc_id = p_doc_id and user_id = p_user_id;
  insert into public.documents
    (user_id, doc_id, saved_name, original_name, mime,
     size_bytes, chunk_count, deleted_at)
  values
    (p_user_id, p_doc_id, p_saved_name, p_original_name, p_mime,
     p_size_bytes, jsonb_array_length(p_chunks), null)
  on conflict (user_id, doc_id) do update set
    saved_name = excluded.saved_name,
    original_name = excluded.original_name,
    mime = excluded.mime, size_bytes = excluded.size_bytes,
    chunk_count = excluded.chunk_count, deleted_at = null;
  insert into public.chunks (user_id, chunk_id, doc_id, chunk_index, text)
    select p_user_id, p_doc_id || '#c' || (v.i)::text,
           p_doc_id, v.i, v.t
    from jsonb_to_recordset(p_chunks) as v(i int, t text);
end; $$ language plpgsql;
-- Execute grants for the NEW 7-arg signature (the old 6-arg
-- grant from decision 69 does not carry over, and the old
-- function is dropped below, so no caller can ingest without
-- an owner).
grant execute on function
  public.ingest_document(uuid, text, text, text, text, integer, jsonb)
  to authenticated;
grant execute on function
  public.ingest_document(uuid, text, text, text, text, integer, jsonb)
  to service_role;
drop function if exists
  public.ingest_document(text, text, text, text, integer, jsonb);

-- 7. Storage policies: objects live under <user_id>/<saved_name>,
-- so the first path segment IS the owner. (storage.foldername
-- returns text[]; [1] is the first segment.)
create policy "users own their objects" on storage.objects
  for all to authenticated
  using (bucket_id = 'documind-uploads'
         and (storage.foldername(name))[1] = auth.uid()::text)
  with check (bucket_id = 'documind-uploads'
         and (storage.foldername(name))[1] = auth.uid()::text);

-- 8. Delete RPC (live cross-user delete, 2026-12-05,
-- decision-70 follow-up — RUN THIS LIVE: the app now calls
-- it instead of PATCHing /rest/v1/documents).
-- The old delete PATCHed documents with doc_id + user_id eq
-- filters, and the app code, the fake and the request logs
-- all prove that PATCH was sent correctly scoped — yet live,
-- user B deleting notes.txt also deleted user A's notes.txt.
-- The leak is therefore in the PATCH-filter/RLS interaction
-- in the live project, which the app cannot observe. So the
-- delete moves to this SECURITY DEFINER function, exactly
-- like the ingest RPC: the ownership check lives INSIDE the
-- function (auth.uid() = p_user_id) and the UPDATE touches
-- only that user's row; it returns the affected row (or no
-- row when the caller does not own the doc). A caller that
-- does not own the doc gets nothing back — the handler
-- treats it as absent (404). p_user_id defaults to null for
-- the ownerless (service-role) path only: a signed-in caller
-- passing no id is rejected, so no user token can ever take
-- the unscoped branch. NOTE the parameter order: a defaulted
-- parameter must come last, so p_doc_id is first.
create or replace function public.delete_document(
  p_doc_id text, p_user_id uuid default null
) returns table(user_id uuid, doc_id text, saved_name text)
security definer
as $$
begin
  if p_user_id is null then
    if auth.uid() is not null then
      raise exception 'delete_document: user mismatch';
    end if;
  elsif auth.uid() is distinct from p_user_id then
    raise exception 'delete_document: user mismatch';
  end if;
  return query
    update public.documents set deleted_at = now()
    where documents.doc_id = p_doc_id
      and (p_user_id is null or documents.user_id = p_user_id)
    returning documents.user_id, documents.doc_id,
              documents.saved_name;
end; $$ language plpgsql;
grant execute on function
  public.delete_document(text, uuid)
  to authenticated;
grant execute on function
  public.delete_document(text, uuid)
  to service_role;
