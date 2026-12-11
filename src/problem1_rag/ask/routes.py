"""Problem 1 — ask pipeline: HTTP routes.

Split out of ``app.py`` (Phase 4 refactor, 2026-12-10). The ``/qa`` router and every endpoint (upload, links, documents, deleted sessions, ask, ask/stream + the SSE framing). ``ask`` / ``ask_stream`` delegate to ``ask_pipeline._ask_impl``. Moved whole, no behavior change. ``_sb`` / ``_context_for`` / ``_sync_supabase`` /
``_fetch_link_content`` are read live through ``_LiveAppAttr``
(tests patch ``problem1_rag.app``).
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
from collections.abc import Iterator
import httpx
from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    UploadFile,
)
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from ..auth import (
    Principal,
    require_account_user,
    require_library_user,
)
from ..links import (
    _clean_link_url,
    _link_doc_id,
    _transcript_header,
)
from ..logging_config import (
    logger,
    new_trace_id,
)
from ..pdf_loader import (
    DocumentLoadError,
    extract_text,
)
from ..supabase_store import SupabaseError
from .. import chat_sync as _chat_sync
from .context import _LiveAppAttr

from .ask_pipeline import _ask_impl

from .context import AskRequest

from .ingest import (
    _delete_disk_files,
    _library_cap_reached,
    _read_upload_bounded,
    _safe_filename,
    _validate_extension,
    ingest_text_document,
)

_sb = _LiveAppAttr("_sb")

_context_for = _LiveAppAttr("_context_for")

_sync_supabase = _LiveAppAttr("_sync_supabase")

# Live patch bridge (see _LiveAppAttr): tests monkeypatch
# ``problem1_rag.app._fetch_link_content`` with a fake fetcher and
# post to /qa/links, so this route must read the entry module's
# binding at call time — a plain import would freeze the real
# fetcher. (Found by the full suite: 8 link tests failed until
# this was proxied; the other links helpers are never patched.)
_fetch_link_content = _LiveAppAttr("_fetch_link_content")




# §97: the library-meta detector + answer live in library_meta.py
# (shared by /qa/ask, the audio-overview pre-check and the
# agent's free node); the private names below are aliases so
# existing callers and tests keep working.

router = APIRouter(prefix="/qa", tags=["problem1-rag"])



@router.post("/upload")
async def upload(files: list[UploadFile] = File(...),
                 user: Principal = Depends(require_library_user)):
    # Direct calls (tests) pass no principal: the Depends object
    # is not a Principal — treat it as anonymous. FastAPI calls
    # always resolve the dependency to a real Principal first.
    if not isinstance(user, Principal):
        user = Principal()
    user_store, user_history, _user_loaded = _context_for(user)
    trace_id = new_trace_id()
    # Phase 1 — validate every file (type, then size) before touching
    # disk or the index, so one rejected file rejects the whole request.
    validated: list[tuple[str, bytes]] = []
    for f in files:
        name = _safe_filename(f.filename)
        _validate_extension(name)
        validated.append((name, await _read_upload_bounded(f)))
    # §98 (N-25): the soft per-user library cap, checked after
    # validation and before any save/index — a re-upload of an
    # existing document replaces it and adds none.
    existing_ids = {d["doc_id"] for d in user_store.documents()}
    new_docs = sum(1 for name, _ in validated
                   if name not in existing_ids)
    cap_detail = _library_cap_reached(user, extra_docs=new_docs)
    if cap_detail is not None:
        raise HTTPException(status_code=400, detail=cap_detail)
    # Phase 2 — content validation (empty / corrupted / no-text files).
    # Runs before saving, so a rejected file is never written to disk.
    texts: list[str] = []
    for name, data in validated:
        try:
            texts.append(extract_text(name, data))
        except DocumentLoadError as exc:
            raise HTTPException(status_code=400, detail=f"{name}: {exc}") from exc
    # Phase 3 — save every file, then index. History is cleared only
    # now, so a rejected upload does not wipe the previous conversation.
    # The per-file work is the shared ingest_text_document helper
    # (decision 75-add) — the link route ingests through it too.
    user_history.clear()
    indexed = 0
    docs = []
    saved_files: list[str] = []
    for (name, data), text in zip(validated, texts):
        mime = ("application/pdf" if name.lower().endswith(".pdf")
                else "text/plain")
        doc = ingest_text_document(user, name, text, mime)
        indexed += doc["chunks"]
        saved_files.append(doc["saved_as"])
        docs.append(doc)
    logger.info("trace=%s uploaded=%s chunks=%d", trace_id, docs, indexed)
    # Stage F10 (attachments as working material): the client
    # needs the EXTRACTED text to hand the file to the agent
    # as material for a generative task — /qa/ask only returns
    # retrieved chunks, and a writing task scores too low
    # against them to ever see the file. The first file's
    # text, capped: a CV fits, a whole book does not ride in
    # the response (its chunks stay searchable through /qa/ask
    # as before). Additive — existing callers ignore it.
    return {"trace_id": trace_id, "documents": docs, "chunks_indexed": indexed,
            "total_chunks": len(user_store), "saved_files": saved_files,
            "text": (texts[0][:12000] if texts else "")}



class LinkRequest(BaseModel):
    """{"url": ...} — same shape as the notebook link route."""
    url: str = ""



@router.post("/links")
def add_library_link(req: LinkRequest,
                     user: Principal = Depends(require_library_user)):
    """Add a web link to the library (decision 79-part): the
    same extraction as the notebook link route — a YouTube URL
    fetches the video transcript first (falling back to the
    video page), any other URL fetches the page via Jina
    Reader — saved as a normal .txt library document with the
    same deterministic doc_id. No notebook, and no doc cap
    (the upload path has none either). Re-adding the same URL
    re-fetches and replaces the document (refreshed: true).
    The library history is cleared like an upload (the
    searchable library changed). 400 bad URL, 502 fetch
    failure. Anonymous callers use the local library, like
    uploads."""
    if not isinstance(user, Principal):
        user = Principal()
    url = _clean_link_url(req.url)
    doc_id = _link_doc_id(url)
    user_store, user_history, _user_loaded = _context_for(user)
    _sync_supabase(user)
    refreshed = any(d["doc_id"] == doc_id
                    for d in user_store.documents())
    # §98 (N-25): the soft per-user library cap (a re-added
    # link replaces its document and adds none).
    cap_detail = _library_cap_reached(
        user, extra_docs=0 if refreshed else 1)
    if cap_detail is not None:
        raise HTTPException(status_code=400, detail=cap_detail)
    try:
        body, source, language, transcript_error = \
            _fetch_link_content(url)
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not fetch '{url}': {exc}") from exc
    if source == "transcript":
        stored = (f"Source: {url}\n"
                  f"{_transcript_header(language)}"
                  f"{body}")
    else:
        stored = f"Source: {url}\n{body}"
    user_history.clear()
    ingest_text_document(user, doc_id, stored)
    return {"doc_id": doc_id, "source": source,
            "language": language, "refreshed": refreshed,
            "transcript_error": transcript_error}



@router.get("/documents")
def list_documents(user: Principal = Depends(require_library_user),
                   limit: int | None = None, offset: int = 0):
    """What is currently indexed (doc_id + chunk count per document),
    including files auto-loaded from uploads/ on startup — so the
    reviewer can see what is searchable without asking a question.
    A signed-in user lists only their own documents (decision 70).

    Decision 87 (Library view): each row is enriched with `name`
    (the original filename) and `added_at` (YYYY-MM-DD, from the
    Supabase documents.created_at) when Supabase is enabled and
    the caller is signed in — the in-memory store only knows
    doc_id + chunk count. Enrichment is fail-open: any Supabase
    error returns the plain rows, never a 502, and a caller
    without a user_id is never enriched (the live_documents
    query is user-scoped; without a user_id it would see
    everyone). No migration: created_at / original_name already
    exist on the documents table (decision 69).

    §98 (C7/N-07): `limit`/`offset` paginate the list, like
    GET /chat/sessions — default 100, max 200. `total` is the
    full document count for the page; `total_documents` keeps
    its old meaning (the full count) so existing callers keep
    working.
    """
    if not isinstance(user, Principal):
        user = Principal()
    if limit is None:
        limit = 100
    if limit < 1 or limit > 200:
        raise HTTPException(
            status_code=400, detail="limit must be 1–200.")
    if offset < 0:
        raise HTTPException(
            status_code=400, detail="offset must be >= 0.")
    user_store, _h, _loaded = _context_for(user)
    _sync_supabase(user)
    all_docs = user_store.documents()
    docs = all_docs[offset:offset + limit]
    if _sb.enabled() and user.user_id:
        try:
            meta = {r["doc_id"]: r for r in
                    _sb.live_documents(user.user_id, user.token)}
        except SupabaseError:
            meta = {}
        for d in docs:
            row = meta.get(d["doc_id"])
            if row:
                d["name"] = row.get("original_name") or d["doc_id"]
                created = (row.get("created_at") or "")[:10]
                if created:
                    d["added_at"] = created
    return {"documents": docs, "total_documents": len(all_docs),
            "total": len(all_docs),
            "total_chunks": len(user_store)}



# §98 (C1): GET /chat/sessions/deleted — the caller's
# soft-deleted sessions (id, title, deleted_at) for the
# "استعادة المحادثات" restore dialog (F-26). Registered here,
# on the chat router, because chat_sync.py belongs to the data
# worker — this module only owns the route. The listing itself
# (chat_sync.list_deleted_sessions) is the data worker's;
# until it lands this route answers 501 instead of inventing
# rows. Auth mirrors GET /chat/sessions: require_account_user,
# anonymous sees an empty list.


@_chat_sync.router.get("/sessions/deleted")
def list_deleted_sessions(
        user: Principal = Depends(require_account_user)):
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        return {"sessions": []}
    fn = getattr(_chat_sync, "list_deleted_sessions", None)
    if fn is None:
        raise HTTPException(
            status_code=501,
            detail="list_deleted_sessions is not implemented yet.")
    rows = fn(user)
    return {"sessions": [
        {"id": r.get("id") or r.get("session_id"),
         "title": r.get("title", ""),
         "deleted_at": r.get("deleted_at")}
        for r in (rows or [])]}



@router.delete("/documents/{doc_id}")
def delete_document(doc_id: str,
                    user: Principal = Depends(require_library_user)):
    """Delete one indexed document (decision 62): remove its chunks
    from the store AND its file from disk, so a restart does not
    re-index it. The doc_id is the one GET /documents reports: the
    saved filename for auto-loaded files, the original filename
    for files uploaded in this process (their disk name is
    <8-digit>_<original>). Unknown doc_id -> 404. A doc_id with a
    path separator or ".." is rejected (400) — it is used as a
    filename below, so traversal must never reach the disk.

    Decision 69: when Supabase is configured, the document is
    soft-deleted in Postgres (so other instances learn it through
    the sync) and its Storage object is deleted first; a missing
    row falls through to today's 404 path, and a Supabase failure
    is a 502 with memory untouched.

    Decision 70: the lookup is scoped to the caller — a doc_id
    that exists only for another user is treated exactly as
    absent (404), and their row and Storage object are untouched.

    Decision-70 follow-up (live cross-user delete, 2026-12-05):
    the delete goes through the delete_document RPC, not a raw
    PATCH. The PATCH carried doc_id + user_id eq filters and the
    request logs prove it was sent correctly scoped — yet live,
    B deleting notes.txt also deleted A's notes.txt. The leak is
    therefore in the PATCH-filter/RLS interaction in the live
    project, which the app cannot observe. The RPC checks
    auth.uid() = p_user_id inside (SECURITY DEFINER, like the
    ingest RPC) and updates only that user's row, returning it;
    no row back means the caller does not own the doc, and the
    handler falls through to the 404 path without touching
    anything of the other user's.
    """
    if "/" in doc_id or "\\" in doc_id or ".." in doc_id:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid document id '{doc_id}'.")
    if not isinstance(user, Principal):
        user = Principal()
    user_store, _h, user_loaded = _context_for(user)
    if _sb.enabled():
        try:
            row = _sb.delete_document(doc_id, user.user_id, user.token)
        except SupabaseError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Supabase unavailable, '{doc_id}' was not deleted: {exc}",
            ) from exc
        if row is not None:
            try:
                _sb.delete_object(row["saved_name"], user.user_id, user.token)
            except SupabaseError as exc:
                raise HTTPException(
                    status_code=502,
                    detail=f"Supabase unavailable, '{doc_id}' was not deleted: {exc}",
                ) from exc
            removed = user_store.remove_document(doc_id)
            deleted_files = _delete_disk_files(doc_id)
            for name in deleted_files:
                user_loaded.discard(name)
            user_loaded.discard(row["saved_name"])
            user_loaded.discard(doc_id)
            return {"doc_id": doc_id, "chunks_removed": removed,
                    "files_deleted": deleted_files,
                    "total_chunks": len(user_store)}
    removed = user_store.remove_document(doc_id)
    deleted_files = _delete_disk_files(doc_id)
    for name in deleted_files:
        user_loaded.discard(name)
    user_loaded.discard(doc_id)
    if removed == 0 and not deleted_files:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown document '{doc_id}'.")
    return {"doc_id": doc_id, "chunks_removed": removed,
            "files_deleted": deleted_files, "total_chunks": len(user_store)}



@router.post("/ask")
async def ask(req: AskRequest,
              user: Principal = Depends(require_library_user)):
    """POST /qa/ask — the non-streaming endpoint, contract
    unchanged (this wrapper is the only change to it; the
    body lives in _ask_impl so /ask/stream can run the same
    turn with an on_token callback)."""
    return await _ask_impl(req, user)



def _sse_event(event: str, data: str) -> str:
    """One SSE frame: `event: <name>` + a single-line JSON
    `data:` + a blank line. json.dumps never emits a literal
    newline, so one frame is always exactly three lines."""
    return f"event: {event}\ndata: {data}\n\n"



@router.post("/ask/stream")
def ask_stream(req: AskRequest,
               user: Principal = Depends(require_library_user)):
    """Streaming twin of POST /qa/ask (§perf, streaming
    round): the same request body, the same turn — but the
    reply arrives as Server-Sent Events on
    `text/event-stream`, with the same event contract as
    POST /agent/chat/stream:

    - `token` — data {"text": "..."}: one incremental reply
      delta, in order, as the model generates it (the final
      generation call's deltas; a generation retry streams
      its own deltas after the first call's).
    - `done` — data = the FULL final JSON payload exactly as
      /qa/ask returns it (answer, citations, retrieved,
      abstained, mode, ...). The client renders
      badges/sources/citations from THIS, never from the
      token stream — the token text is progressive display
      only.
    - `error` — data {"message": "..."}: the turn failed
      (no `done` follows).

    /ask stays the untouched fallback (its body is shared
    via _ask_impl, not duplicated). The cheap pre-validation
    below mirrors /ask's own 400s (empty question, bad
    scope) so a malformed request is a real HTTP 400 before
    the stream starts; failures inside the turn (unknown
    notebook, Supabase outage, generation failure without
    free fallback) are error events. The turn runs in a
    worker thread (asyncio.run — _ask_impl awaits nothing)
    and pushes (kind, payload) into a queue the generator
    drains. The free-fallback answer (generation failed)
    streams no tokens; its text rides in `done`."""
    if not isinstance(user, Principal):
        user = Principal()
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty.")
    if req.scope is not None:
        scope_type = (req.scope.type or "").strip().lower()
        # Stage F10: "libraries" was missing here — a
        # libraries-scope stream 400d at this pre-validation
        # even though /ask itself answers it (the question
        # branch in sendLibraries only ever used the
        # non-stream call, so nothing ever hit it).
        if scope_type not in {"library", "notebook", "libraries"}:
            raise HTTPException(
                status_code=400,
                detail="scope.type must be 'library', 'notebook' "
                       "or 'libraries'.")
        if scope_type == "notebook":
            notebook_id = ((req.scope.notebook_id or req.notebook_id
                            or "").strip() or None)
            if notebook_id is None:
                raise HTTPException(
                    status_code=400,
                    detail="scope 'notebook' needs a notebook_id.")
        elif scope_type == "libraries":
            source_scope = (req.scope.source_scope or "all").strip().lower()
            if source_scope not in {"all", "shamela", "turath"}:
                raise HTTPException(
                    status_code=400,
                    detail="scope.source_scope must be 'all', "
                           "'shamela' or 'turath'.")
    events: queue.Queue = queue.Queue()

    def _run() -> None:
        try:
            payload = asyncio.run(_ask_impl(
                req, user,
                on_token=lambda text: events.put(("token", text))))
            events.put(("done", payload))
        except HTTPException as exc:
            events.put(("error", {"message": str(exc.detail)}))
        except Exception as exc:  # noqa: BLE001 - error event
            events.put(("error", {"message": str(exc)}))

    threading.Thread(target=_run, daemon=True).start()

    def _generate() -> Iterator[str]:
        while True:
            kind, payload = events.get()
            if kind == "token":
                yield _sse_event(
                    "token",
                    json.dumps({"text": payload}, ensure_ascii=False))
            elif kind == "done":
                yield _sse_event(
                    "done", json.dumps(payload, ensure_ascii=False))
                return
            else:  # error
                yield _sse_event(
                    "error", json.dumps(payload, ensure_ascii=False))
                return

    return StreamingResponse(
        _generate(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache",
                 "X-Accel-Buffering": "no"})
