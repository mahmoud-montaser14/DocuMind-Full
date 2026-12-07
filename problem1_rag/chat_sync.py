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

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from .auth import Principal, require_account_user
from .supabase_store import SupabaseError, supabase as _sb

router = APIRouter(prefix="/chat", tags=["chat-sync"])

MAX_SESSION_MESSAGES = 200
MAX_MESSAGE_CHARS = 20000
MAX_TITLE_CHARS = 200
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
        cleaned.append(kept)
    return cleaned


@router.get("/sessions")
def list_sessions(user: Principal = Depends(require_account_user)):
    """The caller's sessions, newest first, with their message
    arrays (the browser merges them into its local cache)."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        return {"sessions": []}
    try:
        rows = _sb.list_chat_sessions(user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    return {"sessions": [
        {"session_id": r["session_id"], "title": r.get("title", ""),
         "messages": r.get("messages") or [],
         "notebook_id": r.get("notebook_id"),
         "mode": r.get("mode"),
         "updated_at": r.get("updated_at")} for r in rows]}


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
    try:
        _sb.upsert_chat_session(session_id, title, messages,
                                user.user_id, user.token,
                                notebook_id=req.notebook_id,
                                mode=mode)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    return {"session_id": session_id, "title": title,
            "messages": len(messages), "mode": mode}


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
    return {"session_id": session_id}
