"""Cross-device chat history sync (decision 73).

GET /chat/sessions lists the caller's sessions — the server is
the source of truth; the browser keeps localStorage as an
offline cache and merges on sign-in (server wins per id;
local-only sessions are uploaded once, never overwriting
server data). PUT /chat/sessions/{id} upserts one session
(whole message array, capped at 200 messages); DELETE
soft-deletes one (§91: it sets deleted_at, the row stays,
and a restore within 30 days brings it back — the
2026-12-07 bulk-delete incident deleted the wrong chats and
a hard delete has no undo). POST
/chat/sessions/{id}/restore restores a soft-deleted session
explicitly; the PUT upsert restores it too, because the
upsert clears deleted_at. Writes go through SECURITY DEFINER
RPCs
(upsert_chat_session / delete_chat_session /
restore_chat_session), mirroring the
document library's ingest/delete RPCs — a raw PATCH must never
decide ownership (decision-70 delete lesson).

§98: two additions. (1) A monotonic version counter
(F-31): the client sends a strictly increasing `version`
per session and a stale PUT is kept-server instead of
clobbering — the handler-side guard for the §96
timestamp/length rule, with the RPC-level compare-and-swap
in supabase_schema_98_chat_version.sql as defence in depth.
(2) GET /chat/sessions/deleted (registered by the RAG
worker) lists soft-deleted sessions from the last 30 days
via list_deleted_sessions() below (F-26) — the restore
dialog used to list local copies only and never asked the
server. Delete/restore also write an audit event through
supabase_store.log_audit_event (N-36), fail-open silent.

Anonymous (Supabase unconfigured): GET returns an empty list
and writes are 503 — there is no server to sync to, and the
browser stays local-only (decision-72 behaviour).

Honest limit: sync covers the message log, NOT the tutor's
server-side LangGraph session (24h expiry, per device) —
reopening a synced chat on another device shows the history
but the tutor context restarts (a fresh session id is minted
on open).
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from .auth import Principal, require_account_user
from .supabase_store import SupabaseError, supabase as _sb

router = APIRouter(prefix="/chat", tags=["chat-sync"])

MAX_SESSION_MESSAGES = 200
MAX_MESSAGE_CHARS = 20000
MAX_TITLE_CHARS = 200
# §96 (P2-7): a message's metadata (everything except who/text)
# is capped at 4 KB serialized — arbitrary nested JSON can no
# longer bloat the jsonb column, and citations/sources must be
# lists of objects with the shape the client renders.
MAX_METADATA_BYTES = 4096
# §96 (P2-6): GET /chat/sessions pagination. Defaults keep the
# old unpaginated shape working (limit 100 covers every
# realistic library); a client that passes limit/offset gets a
# page plus the total.
DEFAULT_LIST_LIMIT = 100
MAX_LIST_LIMIT = 200
# Message keys the client stores (decision 72 shape); anything
# else in a stored message is dropped on save, so junk can
# never accumulate in the jsonb column. Decision 75 adds
# "kind": a notebook's generated summary/plan/quiz renders as
# a bot message with a kind label, and the label must survive
# the sync or the thread loses it on another device.
# Decision 84 adds "thinking" (a DeepThink reasoning block),
# "audio" (an audio-overview attachment) and "speak" (a
# voice-conversation turn): all three used to be dropped on
# save, so a synced thread lost them on the other device.
# Change 2 (per-message mode): "chat_mode" and "mode" ride
# along the same way — the mode is a property of the MESSAGE,
# so each stored message keeps the mode it was written in;
# without them a synced thread forgets which mode each turn
# used. `chat_mode` is the canonical key (the /agent/chat
# contract); `mode` is the key the client stamps on stored
# messages (the same value). Both are validated the same way
# below: they must be strings, and are stripped and capped
# like the session mode.
_MESSAGE_KEYS = ("source", "grounding", "citations", "sources",
                 "meta", "greeting", "kind", "thinking", "audio",
                 "speak", "chat_mode", "mode")


def _latest_message_mode(messages: list[dict]) -> str | None:
    """The mode of the latest message that carries one (the
    session's stored mode is DERIVED from its own messages,
    never taken from a bare `mode` field). A mode pick in
    another session — or a stale mode saved with this thread's
    unchanged messages — can never re-badge this thread: only
    a message sent WITHIN this session moves its badge. This
    is the server-side end of the live-verified badge shift
    (0f85ac9): picking a mode from the sheet rewrote the
    previous thread's badge, because the mode rode on the
    upsert instead of on the messages. `chat_mode` wins when
    a message carries both keys; `mode` is the fallback."""
    for m in reversed(messages):
        for key in ("chat_mode", "mode"):
            value = m.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()[:MAX_MODE_CHARS]
    return None

MAX_MODE_CHARS = 64


class SessionUpsert(BaseModel):
    title: str = ""
    messages: list = []
    # Decision 75: a notebook chat thread ("nb:<notebook-id>")
    # carries its notebook_id, so the client can open the
    # notebook view instead of the main chat log for it.
    notebook_id: str | None = None
    # Decision 84 (unified modes): which mode was used LATEST
    # in this thread ("free", "documents", "tutor", "research",
    # "quiz", "flashcards", "audio", "voice", "plan",
    # "writing", "summarize", "translate", "socratic", ...).
    # The mode is a property of the MESSAGE, not of the thread:
    # one thread holds many modes (each message carries its own
    # chat_mode / mode), and this field is only the latest one.
    # The server DERIVES it from the messages on save
    # (_latest_message_mode); the value sent here is only a
    # fallback for threads whose messages carry no mode yet —
    # so a mode pick elsewhere can never re-badge this thread.
    # None = a thread from before modes existed.
    mode: str | None = None
    # §96 (P1-6): the client's timestamp for this copy of the
    # thread (epoch seconds, or an ISO-8601 string) — the
    # newer-wins guard compares it with the server row. None
    # means "no timestamp": the guard then falls back to the
    # length rule alone (a strictly shorter array never
    # clobbers a longer server copy).
    updated_at: float | str | None = None
    # §98 (F-31): the client's monotonic version counter for
    # this session (1, 2, 3, ... — one counter per session,
    # bumped on every save the client makes). None means "no
    # counter": a legacy client that never sends one takes the
    # §96 timestamp/length rule instead. A version below 1 is
    # a 400 — counters start at 1, and 0/negative can only be
    # a client bug.
    version: int | None = None


def _validate_messages(messages) -> list[dict]:
    """The client's message shape, cleaned: who ('user'/'bot')
    + text are required; the known metadata keys ride along.
    Anything else is a 400 — a malformed payload must never
    reach the RPC."""
    if not isinstance(messages, list):
        raise HTTPException(status_code=400,
                            detail="messages must be a list.")
    if len(messages) > MAX_SESSION_MESSAGES:
        raise HTTPException(
            status_code=400,
            detail=f"a session holds at most {MAX_SESSION_MESSAGES} "
                   "messages.")
    cleaned: list[dict] = []
    for m in messages:
        if (not isinstance(m, dict)
                or m.get("who") not in {"user", "bot"}
                or not isinstance(m.get("text"), str)):
            raise HTTPException(
                status_code=400,
                detail="each message needs who ('user' or 'bot') "
                       "and a text string.")
        if len(m["text"]) > MAX_MESSAGE_CHARS:
            raise HTTPException(status_code=400,
                                detail="a message is too long.")
        kept = {"who": m["who"], "text": m["text"]}
        for key in _MESSAGE_KEYS:
            if key in ("chat_mode", "mode"):
                # Per-message mode (change 2): it must be a
                # string when present; it is stripped and
                # capped like the session mode, and dropped
                # when blank — a non-string is a 400, like any
                # other malformed message field.
                if key in m:
                    mode = m[key]
                    if not isinstance(mode, str):
                        raise HTTPException(
                            status_code=400,
                            detail=f"{key} must be a string.")
                    mode = mode.strip()
                    if mode:
                        kept[key] = mode[:MAX_MODE_CHARS]
                continue
            if key in m:
                kept[key] = m[key]
        # §96 (P2-7): validate the metadata that rides along.
        # citations/sources must be lists of objects (each with
        # string fields only — the shapes the client renders);
        # anything else is a 400. The whole metadata block is
        # capped at MAX_METADATA_BYTES serialized, so one
        # message cannot bloat the row.
        for key in ("citations", "sources"):
            value = kept.get(key)
            if value is None:
                continue
            if not isinstance(value, list) or any(
                    not isinstance(item, dict) for item in value):
                raise HTTPException(
                    status_code=400,
                    detail=f"{key} must be a list of objects.")
            for item in value:
                if any(not isinstance(v, (str, int, float, bool))
                       and v is not None
                       for v in item.values()):
                    raise HTTPException(
                        status_code=400,
                        detail=f"{key} entries must hold scalars only.")
        metadata = {k: v for k, v in kept.items()
                    if k not in ("who", "text")}
        # "thinking" and "audio" are excluded from the cap:
        # a DeepThink reasoning block and an audio-overview
        # attachment are legitimately large, and both are
        # bounded elsewhere (the DeepThink thinking-chars
        # budget; the overview script length). Everything else
        # — citations, sources, grounding, meta — is capped.
        capped = {k: v for k, v in metadata.items()
                  if k not in ("thinking", "audio")}
        if len(json.dumps(capped, default=str,
                          ensure_ascii=False).encode("utf-8")) \
                > MAX_METADATA_BYTES:
            raise HTTPException(
                status_code=400,
                detail="a message's metadata is too large "
                       f"(over {MAX_METADATA_BYTES} bytes).")
        cleaned.append(kept)
    return cleaned


def _parse_timestamp(value) -> float | None:
    """Epoch seconds for a timestamp value: a number already,
    or an ISO-8601 string (with Z, or with an offset). None
    when the value is absent or unparseable — the caller then
    treats the timestamp as unknown instead of guessing."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            parsed = datetime.fromisoformat(
                text[:-1] + "+00:00" if text.endswith("Z")
                else text)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    return None


def _is_stale_upsert(server_row: dict | None, messages: list,
                     client_updated_at) -> bool:
    """True when this PUT must not clobber the server copy
    (§96, P1-6 — the §95 tutor newer-wins rule, for chat
    sync): the server holds a row, the incoming array is
    strictly shorter, and the incoming copy is not newer than
    it (no client timestamp, an unparseable one, or one older
    than the server row's updated_at). A shorter array WITH a
    newer timestamp is a legitimate trim (the user deleted
    messages) and is allowed through."""
    if server_row is None:
        return False
    server_messages = server_row.get("messages") or []
    if len(messages) >= len(server_messages):
        return False
    client_ts = _parse_timestamp(client_updated_at)
    if client_ts is None:
        return True
    server_ts = _parse_timestamp(server_row.get("updated_at"))
    if server_ts is None:
        return True
    return client_ts <= server_ts


def _is_stale_version(server_version, client_version) -> bool:
    """True when a versioned PUT must not clobber the server
    copy (§98, F-31 — the monotonic-counter guard, on top of
    the §96 timestamp/length rule): both sides carry a
    version and the incoming one is not strictly newer.
    Equal is stale — a retry of the same version carries
    nothing new, and the same version with different content
    is a client bug the server must not resolve by guessing.
    Either side missing a version means "no counter to
    compare" (a legacy client, or a server row from before
    the §98 version migration ran) — the caller falls back
    to _is_stale_upsert."""
    if server_version is None or client_version is None:
        return False
    try:
        return int(client_version) <= int(server_version)
    except (TypeError, ValueError):
        return False


@router.get("/sessions")
def list_sessions(user: Principal = Depends(require_account_user),
                  limit: int | None = None,
                  offset: int = 0):
    """The caller's sessions, newest first, with their message
    arrays (the browser merges them into its local cache).
    §96 (P2-6): `limit`/`offset` paginate the list (max 200);
    the paginated response adds `total` so a client can page.
    Without the params the shape is the old one, unchanged."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        return {"sessions": []}
    # §96 (P2-6): `limit`/`offset` paginate the list; the
    # response then adds `total` so a client can page. With
    # neither param the shape is exactly the old one (a client
    # that never passes them sees no change).
    paginated = limit is not None or offset != 0
    if limit is None:
        limit = DEFAULT_LIST_LIMIT
    if limit < 1 or limit > MAX_LIST_LIMIT:
        raise HTTPException(
            status_code=400,
            detail=f"limit must be 1–{MAX_LIST_LIMIT}.")
    if offset < 0:
        raise HTTPException(
            status_code=400, detail="offset must be >= 0.")
    try:
        rows = _sb.list_chat_sessions(user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    page = rows[offset:offset + limit] if paginated else rows
    sessions = []
    for r in page:
        item = {"session_id": r["session_id"],
                "title": r.get("title", ""),
                "messages": r.get("messages") or [],
                "notebook_id": r.get("notebook_id"),
                "mode": r.get("mode"),
                "updated_at": r.get("updated_at")}
        # §98 (F-31): the version rides along only when the
        # row carries one — pre-version rows omit the key, so
        # older clients see exactly the old shape.
        if r.get("version") is not None:
            item["version"] = r["version"]
        sessions.append(item)
    out = {"sessions": sessions}
    if paginated:
        out["total"] = len(rows)
    return out


@router.get("/sessions/meta")
def list_sessions_meta(user: Principal = Depends(require_account_user),
                       limit: int | None = None,
                       offset: int = 0):
    """Metadata-only list (perf plan §3.1c/§3.9a): the caller's
    sessions newest first, WITHOUT message bodies — id, title,
    updated_at, mode, notebook_id only. The client loads this
    on start (~10 KB at 85 chats instead of ~400 KB of full
    bodies) and fetches a thread's messages lazily on open.
    Pagination mirrors list_sessions (limit/offset, max 200);
    the paginated response adds `total`. Anonymous returns an
    empty list, like list_sessions."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        return {"sessions": []}
    paginated = limit is not None or offset != 0
    if limit is None:
        limit = DEFAULT_LIST_LIMIT
    if limit < 1 or limit > MAX_LIST_LIMIT:
        raise HTTPException(
            status_code=400,
            detail=f"limit must be 1–{MAX_LIST_LIMIT}.")
    if offset < 0:
        raise HTTPException(
            status_code=400, detail="offset must be >= 0.")
    try:
        rows = _sb.list_chat_sessions(user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    page = rows[offset:offset + limit] if paginated else rows
    sessions = [{"session_id": r["session_id"],
                 "title": r.get("title", ""),
                 "updated_at": r.get("updated_at"),
                 "mode": r.get("mode"),
                 "notebook_id": r.get("notebook_id")}
                for r in page]
    out = {"sessions": sessions}
    if paginated:
        out["total"] = len(rows)
    return out


def list_deleted_sessions(user_id, limit=50, token=None) -> list[dict]:
    """Soft-deleted sessions from the last 30 days, newest
    first (§98, F-26) — the server side of the "restore
    chats" dialog, which used to list local copies only and
    never asked the server. Contract: a list of {"id",
    "title", "deleted_at"}; empty when nothing was deleted
    in the window — or when the §91 soft-delete migration
    has not run live, in which case nothing CAN be
    soft-deleted and the empty list is the honest answer.
    The RAG worker's GET /chat/sessions/deleted endpoint
    calls this; the client worker wires the dialog to it.
    `token` is the caller's JWT when the endpoint has one
    (RLS then applies); without it the store call runs under
    the service key but stays scoped by user_id, like every
    other store method. A Supabase failure other than a
    missing deleted_at column raises SupabaseError (the
    endpoint maps it to 502). For the endpoint's
    convenience, `user_id` may also be a Principal — its
    user_id and token are then used."""
    if isinstance(user_id, Principal):
        token = user_id.token if token is None else token
        user_id = user_id.user_id
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = 50
    limit = max(1, min(50, limit))
    rows = _sb.list_deleted_chat_sessions(user_id, token,
                                          limit=limit)
    return [{"id": r["session_id"], "title": r.get("title", ""),
             "deleted_at": r.get("deleted_at")} for r in rows]


@router.put("/sessions/{session_id}")
def save_session(session_id: str, req: SessionUpsert,
                 user: Principal = Depends(require_account_user)):
    """Upsert one session (whole message array)."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Chat sync is not configured.")
    if not session_id.strip():
        raise HTTPException(status_code=400,
                            detail="Invalid session id.")
    title = (req.title or "")[:MAX_TITLE_CHARS]
    messages = _validate_messages(req.messages)
    # §98 (F-31): a version below 1 is a 400 — counters start
    # at 1, and 0/negative can only be a client bug. (A
    # non-integer version never reaches here: pydantic
    # rejects it with a 422.)
    version = req.version
    if version is not None and version < 1:
        raise HTTPException(status_code=400,
                            detail="version must be >= 1.")
    # Decision 84: the mode rides along (trimmed, capped like
    # the title); None stays None — an upsert without a mode
    # stores NULL, exactly like a notebook_id-less upsert.
    # Change 2: the stored mode is DERIVED from the thread's
    # own messages (the latest message that carries one) — the
    # request's mode is only a fallback for threads whose
    # messages predate per-message modes. A mode the caller
    # sends WITHOUT a matching message in this thread (a mode
    # pick in another session, a stale save on switch) never
    # rewrites this thread's badge — that is the live-verified
    # 0f85ac9 badge shift, eliminated here on the server.
    mode = _latest_message_mode(messages)
    if mode is None:
        mode = (req.mode or "").strip() or None
        if mode is not None:
            mode = mode[:MAX_MODE_CHARS]
    # §96 (P1-6): newer-wins, mirroring the §95 tutor rule —
    # a stale client PUT must not clobber a newer server copy.
    # The server row is read first (best-effort: a read failure
    # never blocks the write); when the incoming array is
    # strictly shorter and not newer, the server copy is kept
    # and the response says so (kept_server) instead of
    # silently wiping the newer messages — the same class of
    # loss as the 2026-12-07 bulk-delete incident, via the
    # normal sync path. The client re-syncs from the server
    # copy it is told was kept.
    try:
        server_rows = _sb.list_chat_sessions(user.user_id,
                                             user.token)
        server_row = next((r for r in server_rows
                           if r.get("session_id") == session_id),
                          None)
    except SupabaseError:
        server_row = None
    # §98 (F-31): the version guard runs FIRST — a stale
    # counter rejects the PUT even when the timestamp/length
    # rule below would let it through (a shorter array with a
    # newer timestamp is a legitimate trim; a stale version
    # never is). The server copy is kept and the response says
    # so (kept_server + the server version, so the client can
    # re-sync its counter) instead of silently wiping the
    # newer messages.
    server_version = (server_row or {}).get("version")
    if _is_stale_version(server_version, version):
        logging.getLogger(__name__).info(
            "chat sync: stale PUT for session %s kept server copy "
            "(incoming version %s, server version %s)",
            session_id, version, server_version)
        kept = {"session_id": session_id,
                "title": server_row.get("title", ""),
                "messages": len(server_row.get("messages") or []),
                "mode": server_row.get("mode"),
                "kept_server": True}
        if server_version is not None:
            kept["version"] = server_version
        return kept
    if _is_stale_upsert(server_row, messages, req.updated_at):
        logging.getLogger(__name__).info(
            "chat sync: stale PUT for session %s kept server copy "
            "(incoming %d messages, server %d)",
            session_id, len(messages),
            len((server_row or {}).get("messages") or []))
        return {"session_id": session_id,
                "title": server_row.get("title", ""),
                "messages": len(server_row.get("messages") or []),
                "mode": server_row.get("mode"),
                "kept_server": True}
    try:
        _sb.upsert_chat_session(session_id, title, messages,
                                user.user_id, user.token,
                                notebook_id=req.notebook_id,
                                mode=mode, version=version)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    out = {"session_id": session_id, "title": title,
           "messages": len(messages), "mode": mode}
    # §98 (F-31): echo the accepted version back only when
    # the client sent one — legacy clients see exactly the
    # old response shape.
    if version is not None:
        out["version"] = version
    return out


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str,
                   user: Principal = Depends(require_account_user)):
    """Delete one session. A session the caller does not own
    is treated exactly as absent (404) — nothing of the other
    user's is touched."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Chat sync is not configured.")
    try:
        row = _sb.delete_chat_session(session_id, user.user_id,
                                      user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown chat session '{session_id}'.")
    # §98 (N-36): audit hook — best-effort, never raises, and
    # never changes this response.
    _sb.log_audit_event("delete", user.user_id, "chat_session",
                        session_id, token=user.token)
    return {"session_id": session_id}


@router.post("/sessions/{session_id}/restore")
def restore_session(session_id: str,
                    user: Principal = Depends(require_account_user)):
    """Restore a soft-deleted session (§91): it was hidden by
    DELETE, not removed, and comes back when it belongs to the
    caller, is still deleted, and was deleted within the last
    30 days. A session the caller does not own, one that was
    never deleted, one that is already active, or one whose
    window has passed is treated exactly as absent (404) —
    nothing of the other user's is touched. The client restores
    through the existing PUT upsert too (it clears deleted_at);
    this endpoint is the explicit restore for a row the client
    no longer holds a copy of."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Chat sync is not configured.")
    try:
        row = _sb.restore_chat_session(session_id, user.user_id,
                                       user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown chat session '{session_id}'.")
    # §98 (N-36): audit hook — best-effort, never raises, and
    # never changes this response.
    _sb.log_audit_event("restore", user.user_id, "chat_session",
                        session_id, token=user.token)
    return {"session_id": session_id}
