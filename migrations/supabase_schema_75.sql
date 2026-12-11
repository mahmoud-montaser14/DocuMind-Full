-- Decision 75: notebooks (one-time setup).
-- Paste this into the Supabase SQL editor and run it once,
-- AFTER the decision-69, decision-70, decision-73 and
-- decision-74 schemas. Do NOT run it from the build — the
-- setup runs it by hand against the live project.
--
-- Design: a notebook groups a user's library documents; the
-- notebook's chat thread and one-click actions (summary /
-- study plan / quiz) are scoped to exactly those documents.
-- Library documents are never deleted by notebook operations
-- (deleting a notebook cascades only to notebook_documents;
-- deleting a library document cascades out of notebooks via
-- the foreign key).
--
-- Writes go through SECURITY DEFINER RPCs (the decision-69
-- lesson: raw-SQL tables carry NO grants for service_role,
-- and the decision-70 delete lesson: a raw PATCH must never
-- decide ownership — the RPC checks auth.uid() = p_user_id
-- inside). Reads go through the list_* RPCs, not raw SELECTs.
-- RLS is enabled with no policies (decision-69 pattern:
-- service role only); authenticated gets SELECT on both
-- tables plus EXECUTE on the RPCs.
--
-- Also in this file: the chat_sessions table gains a
-- notebook_id column (decision 75 §4) and the
-- upsert_chat_session RPC gains p_notebook_id, so a notebook
-- chat thread (session id "nb:<notebook-id>") carries its
-- notebook through chat sync.

-- 1. Tables.
create table if not exists public.notebooks (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null,
  title text not null check (char_length(title) between 1 and 200),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create table if not exists public.notebook_documents (
  notebook_id uuid not null references public.notebooks(id)
    on delete cascade,
  user_id uuid not null,
  doc_id text not null,
  added_at timestamptz not null default now(),
  primary key (notebook_id, doc_id),
  foreign key (user_id, doc_id) references public.documents
    (user_id, doc_id) on delete cascade
);
create index if not exists notebook_documents_notebook_idx
  on public.notebook_documents (notebook_id);

-- 2. RLS: enabled, no policies (service role only).
alter table public.notebooks enable row level security;
alter table public.notebook_documents enable row level security;

-- 3. Grants (decision-69 lesson: raw-SQL tables carry NO
-- grants; without these, authenticated gets "permission
-- denied" even where an RPC would otherwise allow it).
grant select on public.notebooks to authenticated;
grant select on public.notebook_documents to authenticated;

-- 4. updated_at trigger on notebooks: reuse the decision-69
-- touch_updated_at() when it exists, else a local one.
do $$
begin
  if exists (select 1 from pg_proc
             where proname = 'touch_updated_at'
               and pronamespace = 'public'::regnamespace) then
    create trigger notebooks_touch_updated_at
      before update on public.notebooks
      for each row execute function public.touch_updated_at();
  else
    create or replace function public.touch_notebook_updated_at()
    returns trigger as $f$
    begin new.updated_at = now(); return new; end;
    $f$ language plpgsql;
    create trigger notebooks_touch_updated_at
      before update on public.notebooks
      for each row execute function public.touch_notebook_updated_at();
  end if;
end $$;

-- 5. create_notebook RPC.
create or replace function public.create_notebook(
  p_title text, p_user_id uuid default null
) returns table(id uuid, title text,
                created_at timestamptz, updated_at timestamptz)
security definer
as $$
begin
  if p_user_id is null then
    if auth.uid() is not null then
      raise exception 'create_notebook: user mismatch';
    end if;
  elsif auth.uid() is distinct from p_user_id then
    raise exception 'create_notebook: user mismatch';
  end if;
  return query
    insert into public.notebooks (user_id, title)
    values (p_user_id, p_title)
    returning notebooks.id, notebooks.title,
              notebooks.created_at, notebooks.updated_at;
end; $$ language plpgsql;
grant execute on function
  public.create_notebook(text, uuid) to authenticated;
grant execute on function
  public.create_notebook(text, uuid) to service_role;

-- 6. rename_notebook RPC: the row, or empty when not owned.
create or replace function public.rename_notebook(
  p_id uuid, p_title text, p_user_id uuid default null
) returns table(id uuid, title text,
                created_at timestamptz, updated_at timestamptz)
security definer
as $$
begin
  if p_user_id is null then
    if auth.uid() is not null then
      raise exception 'rename_notebook: user mismatch';
    end if;
  elsif auth.uid() is distinct from p_user_id then
    raise exception 'rename_notebook: user mismatch';
  end if;
  return query
    update public.notebooks set title = p_title
    where notebooks.id = p_id
      and (p_user_id is null or notebooks.user_id = p_user_id)
    returning notebooks.id, notebooks.title,
              notebooks.created_at, notebooks.updated_at;
end; $$ language plpgsql;
grant execute on function
  public.rename_notebook(uuid, text, uuid) to authenticated;
grant execute on function
  public.rename_notebook(uuid, text, uuid) to service_role;

-- 7. delete_notebook RPC: the row (notebook_documents
-- cascade), or empty when not owned. Library documents are
-- NOT deleted.
create or replace function public.delete_notebook(
  p_id uuid, p_user_id uuid default null
) returns table(id uuid, title text)
security definer
as $$
begin
  if p_user_id is null then
    if auth.uid() is not null then
      raise exception 'delete_notebook: user mismatch';
    end if;
  elsif auth.uid() is distinct from p_user_id then
    raise exception 'delete_notebook: user mismatch';
  end if;
  return query
    delete from public.notebooks
    where notebooks.id = p_id
      and (p_user_id is null or notebooks.user_id = p_user_id)
    returning notebooks.id, notebooks.title;
end; $$ language plpgsql;
grant execute on function
  public.delete_notebook(uuid, uuid) to authenticated;
grant execute on function
  public.delete_notebook(uuid, uuid) to service_role;

-- 8. add_notebook_document RPC: the row; empty when the
-- notebook or the document is not the caller's (the endpoint
-- 404s); raises 'already in notebook' on a duplicate and
-- 'notebook full' at the 50-doc cap (the endpoint maps those
-- to 409 and 400).
create or replace function public.add_notebook_document(
  p_notebook_id uuid, p_doc_id text, p_user_id uuid default null
) returns table(notebook_id uuid, user_id uuid, doc_id text,
                added_at timestamptz)
security definer
as $$
declare
  v_count int;
begin
  if p_user_id is null then
    if auth.uid() is not null then
      raise exception 'add_notebook_document: user mismatch';
    end if;
  elsif auth.uid() is distinct from p_user_id then
    raise exception 'add_notebook_document: user mismatch';
  end if;
  if not exists (select 1 from public.notebooks
                 where id = p_notebook_id
                   and (p_user_id is null
                        or notebooks.user_id = p_user_id)) then
    return;
  end if;
  if not exists (select 1 from public.documents
                 where documents.doc_id = p_doc_id
                   and (p_user_id is null
                        or documents.user_id = p_user_id)) then
    return;
  end if;
  if exists (select 1 from public.notebook_documents
             where notebook_documents.notebook_id = p_notebook_id
               and notebook_documents.doc_id = p_doc_id) then
    raise exception 'add_notebook_document: already in notebook';
  end if;
  select count(*) into v_count
    from public.notebook_documents
    where notebook_documents.notebook_id = p_notebook_id;
  if v_count >= 50 then
    raise exception 'add_notebook_document: notebook full';
  end if;
  return query
    insert into public.notebook_documents
      (notebook_id, user_id, doc_id)
    values (p_notebook_id, p_user_id, p_doc_id)
    returning notebook_documents.notebook_id,
              notebook_documents.user_id,
              notebook_documents.doc_id,
              notebook_documents.added_at;
end; $$ language plpgsql;
grant execute on function
  public.add_notebook_document(uuid, text, uuid) to authenticated;
grant execute on function
  public.add_notebook_document(uuid, text, uuid) to service_role;

-- 9. remove_notebook_document RPC: the row, or empty when
-- not owned / not present (the endpoint 404s).
create or replace function public.remove_notebook_document(
  p_notebook_id uuid, p_doc_id text, p_user_id uuid default null
) returns table(notebook_id uuid, user_id uuid, doc_id text,
                added_at timestamptz)
security definer
as $$
begin
  if p_user_id is null then
    if auth.uid() is not null then
      raise exception 'remove_notebook_document: user mismatch';
    end if;
  elsif auth.uid() is distinct from p_user_id then
    raise exception 'remove_notebook_document: user mismatch';
  end if;
  return query
    delete from public.notebook_documents
    where notebook_documents.notebook_id = p_notebook_id
      and notebook_documents.doc_id = p_doc_id
      and (p_user_id is null
           or notebook_documents.user_id = p_user_id)
    returning notebook_documents.notebook_id,
              notebook_documents.user_id,
              notebook_documents.doc_id,
              notebook_documents.added_at;
end; $$ language plpgsql;
grant execute on function
  public.remove_notebook_document(uuid, text, uuid) to authenticated;
grant execute on function
  public.remove_notebook_document(uuid, text, uuid) to service_role;

-- 10. list_notebooks RPC (read RPC, not a raw SELECT): id,
-- title, doc_count, updated_at, newest first.
create or replace function public.list_notebooks(
  p_user_id uuid default null
) returns table(id uuid, title text, doc_count bigint,
                updated_at timestamptz)
security definer
as $$
begin
  if p_user_id is null then
    if auth.uid() is not null then
      raise exception 'list_notebooks: user mismatch';
    end if;
  elsif auth.uid() is distinct from p_user_id then
    raise exception 'list_notebooks: user mismatch';
  end if;
  return query
    select n.id, n.title,
           count(nd.doc_id) as doc_count, n.updated_at
    from public.notebooks n
    left join public.notebook_documents nd
      on nd.notebook_id = n.id
    where (p_user_id is null or n.user_id = p_user_id)
    group by n.id, n.title, n.updated_at
    order by n.updated_at desc;
end; $$ language plpgsql;
grant execute on function
  public.list_notebooks(uuid) to authenticated;
grant execute on function
  public.list_notebooks(uuid) to service_role;

-- 11. list_notebook_documents RPC: the doc_id list (empty
-- when not owned — the endpoint then 404s; the list call
-- itself never leaks existence).
create or replace function public.list_notebook_documents(
  p_notebook_id uuid, p_user_id uuid default null
) returns table(doc_id text)
security definer
as $$
begin
  if p_user_id is null then
    if auth.uid() is not null then
      raise exception 'list_notebook_documents: user mismatch';
    end if;
  elsif auth.uid() is distinct from p_user_id then
    raise exception 'list_notebook_documents: user mismatch';
  end if;
  return query
    select nd.doc_id
    from public.notebook_documents nd
    where nd.notebook_id = p_notebook_id
      and (p_user_id is null or nd.user_id = p_user_id)
    order by nd.added_at asc;
end; $$ language plpgsql;
grant execute on function
  public.list_notebook_documents(uuid, uuid) to authenticated;
grant execute on function
  public.list_notebook_documents(uuid, uuid) to service_role;

-- 12. chat_sessions gains notebook_id (decision 75 §4), and
-- the upsert_chat_session RPC gains p_notebook_id, so a
-- notebook chat thread ("nb:<notebook-id>") carries its
-- notebook through chat sync. The 4-arg upsert from
-- decision 73 is replaced (drop + create — create or replace
-- with a new parameter would leave the old overload behind).
alter table public.chat_sessions
  add column if not exists notebook_id text;
drop function if exists
  public.upsert_chat_session(uuid, text, text, jsonb);
create or replace function public.upsert_chat_session(
  p_user_id uuid, p_session_id text, p_title text,
  p_messages jsonb, p_notebook_id text default null
) returns void
security definer
as $$
begin
  if auth.uid() is distinct from p_user_id then
    raise exception 'upsert_chat_session: user mismatch';
  end if;
  insert into public.chat_sessions
    (user_id, session_id, title, messages, notebook_id)
  values (p_user_id, p_session_id, p_title, p_messages,
          p_notebook_id)
  on conflict (user_id, session_id) do update set
    title = excluded.title,
    messages = excluded.messages,
    notebook_id = excluded.notebook_id,
    updated_at = now();
end; $$ language plpgsql;
grant execute on function
  public.upsert_chat_session(uuid, text, text, jsonb, text)
  to authenticated;
grant execute on function
  public.upsert_chat_session(uuid, text, text, jsonb, text)
  to service_role;

-- §3 — delete_document extension (decision 75) --------------------
-- A library-doc delete must remove the doc from every notebook
-- that holds it (the design's test: "deleting a library doc
-- removes it from the notebook"). The delete_document RPC is a
-- SOFT delete (UPDATE documents SET deleted_at = now()), so the
-- ON DELETE CASCADE on notebook_documents never fires — an
-- UPDATE is not a DELETE — and without this the notebook would
-- keep answering from a deleted document. So the RPC now also
-- deletes the notebook membership rows for that (user, doc).
-- create or replace keeps the §8 grants (authenticated +
-- service_role) intact.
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
  delete from public.notebook_documents
    where notebook_documents.doc_id = p_doc_id
      and (p_user_id is null
           or notebook_documents.user_id = p_user_id);
  return query
    update public.documents set deleted_at = now()
    where documents.doc_id = p_doc_id
      and (p_user_id is null or documents.user_id = p_user_id)
    returning documents.user_id, documents.doc_id,
              documents.saved_name;
end; $$ language plpgsql;
