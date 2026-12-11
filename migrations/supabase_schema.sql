-- Decision 69: persistent RAG library (one-time setup).
-- Paste this into the Supabase SQL editor and run it once.
-- Free tier: 500 MB DB, 1 GB Storage. Chunk text is ~2 KB per row;
-- a 10 MB PDF is ~50 chunks ≈ 100 KB of rows, so the DB cap needs
-- ~5,000 such documents to matter. No vector column on purpose:
-- the scorer is deterministic from text (§0.1 of the design), so
-- only text is stored and vectors are recomputed at load.
create table if not exists public.documents (
  doc_id        text primary key,          -- index key: ORIGINAL filename (see §5.4)
  saved_name    text not null unique,      -- Storage object key: <8-digit>_<original>
  original_name text not null,
  mime          text not null default 'text/plain',
  size_bytes    integer not null default 0,
  chunk_count   integer not null default 0,
  created_at    timestamptz not null default now(),
  updated_at    timestamptz not null default now(),
  deleted_at    timestamptz               -- soft delete: other instances learn via sync
);
create table if not exists public.chunks (
  chunk_id    text primary key,            -- f"{doc_id}#c{i}", identical to chunk_text()
  doc_id      text not null references public.documents(doc_id) on delete cascade,
  chunk_index integer not null,
  text        text not null,
  unique (doc_id, chunk_index)
);
create index if not exists chunks_doc_idx
  on public.chunks (doc_id, chunk_index);
create index if not exists documents_updated_idx
  on public.documents (updated_at);
create index if not exists documents_live_idx
  on public.documents (updated_at) where deleted_at is null;

-- RLS ON, no policies: anon/authenticated get nothing; the
-- service_role key bypasses RLS by design, so the server (which
-- is the only caller) needs no policy. Decision 70 (auth) adds
-- a user_id column + auth.uid() policies; until then the anon
-- key cannot read or write anything.
alter table public.documents enable row level security;
alter table public.chunks enable row level security;

-- updated_at is server-side (Postgres now()), never a client clock.
create or replace function public.touch_updated_at()
returns trigger as $$ begin new.updated_at = now(); return new; end; $$
language plpgsql;
drop trigger if exists documents_touch on public.documents;
create trigger documents_touch before update on public.documents
  for each row execute function public.touch_updated_at();

-- Atomic ingest: replace a document's chunks and upsert its row in
-- one transaction. Called via PostgREST /rpc/ingest_document.
-- p_chunks is [{"i": 0, "t": "..."}, ...]; chunk_id is rebuilt
-- exactly as chunk_text() builds it.
create or replace function public.ingest_document(
  p_doc_id text, p_saved_name text, p_original_name text,
  p_mime text, p_size_bytes integer, p_chunks jsonb
) returns void as $$
begin
  delete from public.chunks where doc_id = p_doc_id;
  insert into public.documents
    (doc_id, saved_name, original_name, mime, size_bytes, chunk_count, deleted_at)
  values
    (p_doc_id, p_saved_name, p_original_name, p_mime, p_size_bytes,
     jsonb_array_length(p_chunks), null)
  on conflict (doc_id) do update set
    saved_name = excluded.saved_name,
    original_name = excluded.original_name,
    mime = excluded.mime, size_bytes = excluded.size_bytes,
    chunk_count = excluded.chunk_count, deleted_at = null;
  insert into public.chunks (chunk_id, doc_id, chunk_index, text)
    select p_doc_id || '#c' || (v.i)::text, p_doc_id, v.i, v.t
    from jsonb_to_recordset(p_chunks) as v(i int, t text);
end; $$ language plpgsql;

-- Storage bucket (private). Create in the dashboard, or:
insert into storage.buckets (id, name, public)
values ('documind-uploads', 'documind-uploads', false)
on conflict (id) do nothing;
-- No Storage policies: only service_role can read/write objects.
-- (Storage enforces RLS; with no policies anon gets nothing.)

-- FIX (2026-12-05, found by live verification): tables created by
-- raw SQL carry NO grants for service_role, so the RPC failed with
-- "permission denied for table chunks" even though service_role
-- bypasses RLS. The grants below are mandatory, and the function
-- is SECURITY DEFINER so it runs as its owner (postgres) whatever
-- role calls it. Without these, uploads 502.
grant all on public.documents to service_role;
grant all on public.chunks to service_role;
grant execute on function public.ingest_document(text, text, text, text, integer, jsonb) to service_role;
alter function public.ingest_document(text, text, text, text, integer, jsonb) security definer;

-- Maintenance, NOT part of the build — run by hand when wanted:
-- delete from public.documents
--  where deleted_at < now() - interval '30 days';  -- chunks CASCADE
