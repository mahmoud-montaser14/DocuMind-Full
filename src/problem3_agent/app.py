"""Problem 3 — Agentic Study Assistant router: POST /agent/chat.

The tutor accepts one uploaded PDF per session (POST
/agent/upload): its text grounds explanations and quizzes in
this session, exactly like a source note. Session state is
in-memory only (see agent.py).
"""
from __future__ import annotations

import inspect
import json
import queue
import threading
from collections.abc import Iterator

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .agent import _DEEPTHINK_EFFORTS, handle_message
from problem1_rag.logging_config import Timer, logger, new_trace_id
from .modes import get_mode, list_modes, validate_scope
from .session_docs import (MAX_DOC_BYTES, assemble_doc_parts,
                           clear_session_doc, extract_pdf_text,
                           get_session_doc, store_doc_part,
                           store_session_doc)
from . import tutor_store

router = APIRouter(prefix="/agent", tags=["problem3-agent"])


class ChatRequest(BaseModel):
    session_id: str
    message: str
    free: bool = False
    # Optional document text the free chat answers from (the
    # unified chat's fallback after a RAG abstention on an
    # attached document), and its display source (a file name).
    context: str | None = None
    context_source: str | None = None
    # Decision 74: the caller's saved memories, pre-formatted by
    # the browser as "- fact" lines (fetched from /memory). The
    # free chat uses them; the tutor never sees them.
    memories: str | None = None
    # Decision 74-memory-UI, item B: per-request composer pills.
    # force_search adds a web search for this message (except for
    # memory intents, which are never searched); deepthink routes
    # this message through the reasoning model. Both default off;
    # the global defaults never change.
    force_search: bool = False
    deepthink: bool = False
    # §86: DeepThink effort for this message (low / medium /
    # high / ultra) — the reasoning depth of the DeepThink path
    # only. Validated below; an unknown value is a 400 like an
    # unknown mode. When absent the server defaults to high.
    deepthink_effort: str | None = None
    # §86 (Documents pill): per-message, like chat_mode — when
    # True, this message is answered documents-first: the free
    # chat returns needs_documents (unless it is a memory intent
    # — personal questions are still answered from the saved
    # memories only, decision 74-fix) and the caller runs the
    # library search with a free fallback instead of an
    # abstention. When False the library is never searched from
    # here (decision 81 intact); only check_documents can still
    # route a free message to the RAG path.
    use_documents: bool = False
    # Decision 81: check_documents asks the free-chat router
    # whether the message is about the user's documents. When
    # it is, /agent/chat answers with needs_documents (no
    # reply) and the caller runs the library search instead —
    # the main chat never searches the library unasked.
    check_documents: bool = False
    # Unified modes (server P3 build, §92): the chat mode for
    # this turn — one of the 6 listed ids in GET /agent/modes,
    # or one of the 9 legacy ids (socratic, quiz, flashcards,
    # audio_overview, voice, study_plan, summarize, translate,
    # simplify), which stay accepted with their existing
    # behaviour. `chat_mode` is the contract field name (the
    # client sends it on every message); `mode` is the legacy
    # alias from the 0f85ac9 build, kept so older clients keep
    # working. When both are present they carry the same value
    # and `chat_mode` wins.
    # The mode is a property of the MESSAGE, not of the
    # conversation: one session serves every mode, and the
    # response echoes the mode actually used for this message.
    # Without either, `free` decides as before (free chat vs
    # tutor). An unknown id is a 400 — the client codes
    # against the registry.
    mode: str | None = None
    chat_mode: str | None = None
    # Change 7: simplify mode's per-message level — the
    # client's level choice (very_simple / simple / medium,
    # default simple). Validated below; an unknown value is a
    # 400 like an unknown mode.
    simplify_level: str | None = None
    # Documents-mode scope: {"type": "library"} or {"type":
    # "notebook", "notebook_id": "<id>"}. The server echoes it
    # back in the response; the library search itself runs
    # through /qa/ask on the client.
    scope: dict | None = None


@router.get("/modes")
def modes():
    """The unified-modes registry the client renders its mode
    picker from: the 6 listed modes (§92 + libraries mode) with
    labels, groups, placeholders, suggestion chips and which
    pills each mode allows. The 9 legacy modes are never listed
    here — they stay accepted by POST /agent/chat, not shown in
    the picker."""
    from .modes import MODE_GROUPS
    return {"modes": list_modes(), "groups": MODE_GROUPS}


@router.post("/chat")
def chat(req: ChatRequest, request: Request):
    if not req.message or not req.message.strip():
        raise HTTPException(status_code=400,
                            detail="message must not be empty.")
    if not req.session_id or not req.session_id.strip():
        raise HTTPException(status_code=400,
                            detail="session_id must not be empty.")
    # §97 (3a): the signed-in library user for this turn — the
    # browser attaches its Supabase Bearer token to every api()
    # call, including /agent/chat. Verified against GoTrue
    # (problem1_rag.auth.verify_token); any failure — no token,
    # bad token, Supabase unconfigured or unreachable — is
    # anonymous, and the turn runs exactly as before (the
    # library-meta answer simply does not fire). The user id +
    # token ride into handle_message as plain strings (a
    # Principal object is not checkpoint-safe); they are never
    # persisted to the Supabase tutor row (only the persistent
    # tutor fields are saved there).
    library_user_id: str | None = None
    library_token: str | None = None
    auth_header = (request.headers.get("authorization") or "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            try:
                from problem1_rag.auth import (
                    auth_enabled, verify_token)
                if auth_enabled():
                    principal = verify_token(token)
                    if not principal.anonymous:
                        library_user_id = principal.user_id
                        library_token = token
            except Exception:  # noqa: BLE001 - fail-open, anonymous
                library_user_id = None
                library_token = None
    # §98 (N-14): a tutor/quiz session bound to another user
    # must not resume for this caller. The check runs only
    # when the turn carries a verified user id; anonymous
    # turns skip it entirely (signed-out free chat works
    # exactly as before), and any store error fails open into
    # the turn — a persistence outage must never break chat.
    # The owner is stamped at save time by tutor_store (see
    # the CROSS-WORKER note: agent.py must pass the turn's
    # library_user_id into _persist_tutor_state for the
    # binding to exist at all); until then every saved session
    # is unowned and this check allows everything.
    if library_user_id and tutor_store.enabled():
        try:
            if tutor_store.is_session_owned_by_other(
                    req.session_id.strip(), library_user_id):
                raise HTTPException(
                    status_code=403,
                    detail="This tutor session belongs to "
                           "another account.")
        except HTTPException:
            raise
        except Exception:  # noqa: BLE001 - fail-open, anonymous
            pass
    # `chat_mode` is the contract field; `mode` is the legacy
    # alias. When both arrive they agree (the client sends
    # both); chat_mode wins when they do not.
    mode = ((req.chat_mode or req.mode) or "").strip().lower() \
        or None
    # §92: get_mode covers the 9 legacy ids too, so they are
    # accepted here on purpose — only a genuinely unknown id
    # is a 400.
    if mode is not None and get_mode(mode) is None:
        raise HTTPException(
            status_code=400,
            detail=f"unknown mode {mode!r}; see GET /agent/modes.")
    # Change 7: the simplify level is validated the same way —
    # an unknown value is a 400, never a silent default.
    simplify_level = (req.simplify_level or "").strip().lower() \
        or None
    if simplify_level is not None and simplify_level not in (
            "very_simple", "simple", "medium"):
        raise HTTPException(
            status_code=400,
            detail=f"unknown simplify_level {simplify_level!r}; "
                   "use very_simple, simple or medium.")
    # §86: the DeepThink effort is validated the same way —
    # an unknown value is a 400, never a silent default.
    deepthink_effort = (req.deepthink_effort or "").strip().lower() \
        or None
    if deepthink_effort is not None and deepthink_effort not in \
            _DEEPTHINK_EFFORTS:
        raise HTTPException(
            status_code=400,
            detail=f"unknown deepthink_effort {deepthink_effort!r}; "
                   "use low, medium, high or ultra.")
    try:
        scope = validate_scope(req.scope)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    trace_id = new_trace_id()
    with Timer("chat", trace_id):
        return handle_message(req.session_id.strip(), req.message,
                              free=req.free, context=req.context,
                              context_source=req.context_source,
                              memories=req.memories,
                              force_search=req.force_search,
                              deepthink=req.deepthink,
                              deepthink_effort=deepthink_effort,
                              use_documents=req.use_documents,
                              check_documents=req.check_documents,
                              mode=mode, scope=scope,
                              simplify_level=simplify_level,
                              library_user_id=library_user_id,
                              library_token=library_token)


def _sse_event(event: str, data: str) -> str:
    """One SSE frame: `event: <name>` + a single-line JSON
    `data:` + a blank line. json.dumps never emits a literal
    newline, so one frame is always exactly three lines."""
    return f"event: {event}\ndata: {data}\n\n"


@router.post("/chat/stream")
def chat_stream(req: ChatRequest, request: Request):
    """Streaming twin of POST /chat (§perf, streaming round):
    the same request body, the same turn — but the reply
    arrives as Server-Sent Events on `text/event-stream`:

    - `token` — data {"text": "..."}: one incremental reply
      delta, in order, as the model generates it. Progressive
      display ONLY: a failover mid-stream appends the next
      provider's full reply after the deltas already emitted,
      so the concatenated tokens are not always the final
      text.
    - `progress` — data {"stage": "<key>"}: the turn entered a
      long silent phase; stage keys are `search` | `explain` |
      `quiz` | `plan` | `reason` | `grade`. Display only; a
      `progress` event never carries answer text and is
      superseded by the first `token` event.
    - `done` — data = the FULL final JSON payload exactly as
      /chat returns it (reply, badges, sources, citations,
      thinking, check question, chat_mode, ...). The client
      renders badges/sources/citations/thinking from THIS,
      never from the token stream — so DeepThink thinking
      surfacing (§102 sanitizer) and the §103 learn-path
      flows are byte-identical to /chat.
    - `error` — data {"message": "..."}: the turn failed
      (no `done` follows).

    /chat stays the untouched fallback. The validation below
    is mirrored from it (same 400s, same auth, same 403) so
    a malformed request is a real HTTP error before the
    stream starts, not an error event; failures inside the
    turn itself are error events. handle_message runs in a
    worker thread and pushes (kind, payload) into a queue
    the generator drains — the endpoint itself never blocks
    on generation.

    Streaming needs handle_message(..., on_token=...) — the
    tutor worker adds that parameter to agent.py. Until it
    lands, this endpoint still works: it returns the `done`
    payload with no `token` events (feature-detected here,
    so the endpoint never 500s on the missing parameter —
    remove the fallback once on_token is in the tree)."""
    if not req.message or not req.message.strip():
        raise HTTPException(status_code=400,
                            detail="message must not be empty.")
    if not req.session_id or not req.session_id.strip():
        raise HTTPException(status_code=400,
                            detail="session_id must not be empty.")
    # §97 (3a): same signed-in library user as /chat.
    library_user_id: str | None = None
    library_token: str | None = None
    auth_header = (request.headers.get("authorization") or "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            try:
                from problem1_rag.auth import (
                    auth_enabled, verify_token)
                if auth_enabled():
                    principal = verify_token(token)
                    if not principal.anonymous:
                        library_user_id = principal.user_id
                        library_token = token
            except Exception:  # noqa: BLE001 - fail-open, anonymous
                library_user_id = None
                library_token = None
    # §98 (N-14): same session-ownership check as /chat.
    if library_user_id and tutor_store.enabled():
        try:
            if tutor_store.is_session_owned_by_other(
                    req.session_id.strip(), library_user_id):
                raise HTTPException(
                    status_code=403,
                    detail="This tutor session belongs to "
                           "another account.")
        except HTTPException:
            raise
        except Exception:  # noqa: BLE001 - fail-open, anonymous
            pass
    mode = ((req.chat_mode or req.mode) or "").strip().lower() \
        or None
    if mode is not None and get_mode(mode) is None:
        raise HTTPException(
            status_code=400,
            detail=f"unknown mode {mode!r}; see GET /agent/modes.")
    simplify_level = (req.simplify_level or "").strip().lower() \
        or None
    if simplify_level is not None and simplify_level not in (
            "very_simple", "simple", "medium"):
        raise HTTPException(
            status_code=400,
            detail=f"unknown simplify_level {simplify_level!r}; "
                   "use very_simple, simple or medium.")
    deepthink_effort = (req.deepthink_effort or "").strip().lower() \
        or None
    if deepthink_effort is not None and deepthink_effort not in \
            _DEEPTHINK_EFFORTS:
        raise HTTPException(
            status_code=400,
            detail=f"unknown deepthink_effort {deepthink_effort!r}; "
                   "use low, medium, high or ultra.")
    try:
        scope = validate_scope(req.scope)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    trace_id = new_trace_id()
    events: queue.Queue = queue.Queue()
    kwargs: dict = {
        "free": req.free, "context": req.context,
        "context_source": req.context_source,
        "memories": req.memories,
        "force_search": req.force_search,
        "deepthink": req.deepthink,
        "deepthink_effort": deepthink_effort,
        "use_documents": req.use_documents,
        "check_documents": req.check_documents,
        "mode": mode, "scope": scope,
        "simplify_level": simplify_level,
        "library_user_id": library_user_id,
        "library_token": library_token,
    }
    if "on_token" in inspect.signature(handle_message).parameters:
        kwargs["on_token"] = (
            lambda text: events.put(("token", text)))
    if "on_progress" in inspect.signature(handle_message).parameters:
        kwargs["on_progress"] = (
            lambda stage: events.put(("progress", {"stage": stage})))
    else:
        logger.info("trace=%s /agent/chat/stream without "
                    "on_token: handle_message has no on_token "
                    "parameter yet (tutor worker pending); "
                    "returning done only", trace_id)

    def _run() -> None:
        try:
            result = handle_message(req.session_id.strip(),
                                    req.message, **kwargs)
            events.put(("done", result))
        except HTTPException as exc:
            events.put(("error", {"message": str(exc.detail)}))
        except Exception as exc:  # noqa: BLE001 - error event
            events.put(("error", {"message": str(exc)}))

    threading.Thread(target=_run, daemon=True).start()

    def _generate() -> Iterator[str]:
        with Timer("chat-stream", trace_id):
            while True:
                kind, payload = events.get()
                if kind == "token":
                    yield _sse_event(
                        "token",
                        json.dumps({"text": payload},
                                   ensure_ascii=False))
                elif kind == "progress":
                    yield _sse_event(
                        "progress",
                        json.dumps(payload, ensure_ascii=False))
                elif kind == "done":
                    yield _sse_event(
                        "done",
                        json.dumps(payload, ensure_ascii=False))
                    return
                else:  # error
                    yield _sse_event(
                        "error",
                        json.dumps(payload, ensure_ascii=False))
                    return

    return StreamingResponse(
        _generate(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache",
                 "X-Accel-Buffering": "no"})


@router.post("/upload")
async def upload_doc(session_id: str = Form(...),
                     file: UploadFile = File(...)):
    """Upload the session's study document (one PDF, max 10 MB):
    its text grounds this session's explanations and quizzes.
    Uploading again replaces it."""
    session_id = (session_id or "").strip()
    if not session_id:
        raise HTTPException(status_code=400,
                            detail="session_id must not be empty.")
    name = file.filename or ""
    if not name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400,
                            detail="only PDF files are accepted.")
    data = await file.read()
    if len(data) > MAX_DOC_BYTES:
        raise HTTPException(status_code=400,
                            detail="PDF is larger than 10 MB.")
    try:
        text, pages = extract_pdf_text(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    doc = store_session_doc(session_id, name, text, pages)
    return {"doc_id": doc["doc_id"], "title": doc["title"],
            "chars": doc["chars"], "pages": doc["pages"]}


@router.post("/upload_chunk")
async def upload_doc_chunk(session_id: str = Form(...),
                           filename: str = Form(...),
                           chunk_index: int = Form(...),
                           total_chunks: int = Form(...),
                           file: UploadFile = File(...)):
    """One chunk of a multi-part upload (each chunk <= 4 MB, whole
    file <= 50 MB): the live site rejects request bodies over
    4.5 MB, so a big PDF arrives in pieces. While pieces are
    missing the reply is {"complete": false, "received", "total"};
    when the last piece lands, the file is extracted and stored
    exactly like a single upload."""
    session_id = (session_id or "").strip()
    if not session_id:
        raise HTTPException(status_code=400,
                            detail="session_id must not be empty.")
    name = (filename or "").strip()
    if not name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400,
                            detail="only PDF files are accepted.")
    data = await file.read()
    try:
        status = store_doc_part(session_id, name, chunk_index,
                                total_chunks, data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not status["complete"]:
        return {"complete": False, "received": status["received"],
                "total": status["total"]}
    full = assemble_doc_parts(session_id)
    if full is None:
        raise HTTPException(status_code=400,
                            detail="upload is incomplete.")
    try:
        text, pages = extract_pdf_text(full)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    doc = store_session_doc(session_id, name, text, pages)
    return {"complete": True, "doc_id": doc["doc_id"],
            "title": doc["title"], "chars": doc["chars"],
            "pages": doc["pages"]}


@router.get("/doc")
def current_doc(session_id: str):
    """The session's uploaded document, or null when there is none."""
    doc = get_session_doc((session_id or "").strip())
    if doc is None:
        return {"doc": None}
    return {"doc": {"doc_id": doc["doc_id"], "title": doc["title"],
                    "chars": doc["chars"], "pages": doc["pages"]}}


@router.delete("/doc")
def remove_doc(session_id: str):
    """Drop the session's uploaded document."""
    removed = clear_session_doc((session_id or "").strip())
    return {"removed": removed}
