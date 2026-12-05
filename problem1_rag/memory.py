"""Per-user memory, ChatGPT-style (decision 74).

GET /memory lists the caller's saved facts; POST /memory saves
one — only when the user explicitly asks ("remember ..."): one
constrained LLM call extracts the single fact, and nothing is
ever saved silently. DELETE /memory/{id} removes one. The
memory list renders in the account sheet; the free chat
(_node_free) is the ONLY consumer — the tutor stays strictly
document-grounded and never sees memories (that choice is
pinned by a test).

Secrets are never saved, in two layers: the extraction prompt
refuses them (and a secret never reaches the LLM at all — the
deterministic guard runs on the raw text first), and the same
guard rejects the extracted fact before any write. The guard
is a heuristic — a keyword list plus key-like shapes — not a
guarantee; the decision entry says so.

Anonymous (Supabase unconfigured): GET returns an empty list
and writes are 503 — memory needs an account, and the browser
says so instead of pretending to remember.
"""
from __future__ import annotations

import re

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from . import llm
from .auth import Principal, require_account_user
from .supabase_store import SupabaseError, supabase as _sb

router = APIRouter(prefix="/memory", tags=["memory"])

MAX_MEMORIES = 100
MAX_FACT_CHARS = 500
MAX_TEXT_CHARS = 2000

# Words that mark a secret (checked case-insensitively), known
# API-key prefixes, and the shape of a long unbroken token.
# Deliberately conservative: a false positive only means one
# fact is not saved (the user is told why); a false negative
# would store a secret.
_SECRET_WORDS = ("password", "pass word", "api key", "api_key",
                 "apikey", "secret", "access token", "auth token",
                 "private key", "otp", "verification code",
                 "كلمة المرور", "كلمة السر", "رمز التحقق",
                 "كلمة مرور")
_SECRET_PREFIXES = ("nvapi-", "gsk_", "AIza", "sk-", "ghp_", "gho_",
                    "xoxb-", "xoxp-", "xoxa-", "xoxr-", "xoxs-")
_TOKEN_LIKE_RE = re.compile(r"[A-Za-z0-9_\-]{40,}")


def _looks_like_secret(text: str) -> bool:
    """Heuristic secret check on the raw text or an extracted
    fact. True means "do not save, do not send to the LLM"."""
    if not text:
        return False
    lowered = text.lower()
    if any(w in lowered for w in _SECRET_WORDS):
        return True
    if any(p in text for p in _SECRET_PREFIXES):
        return True
    return bool(_TOKEN_LIKE_RE.search(text))


_EXTRACT_SYSTEM = (
    "Extract the single fact the user asked to remember, as one "
    "short sentence in the same language as the message. Reply "
    "with only that sentence, nothing else. If the message asks "
    "to remember a password, API key, code, token, or other "
    "secret, reply with exactly EMPTY. If there is no factual "
    "information to remember, reply with exactly EMPTY.")


def extract_fact(text: str) -> tuple[str | None, bool]:
    """One constrained LLM call: (fact, secret).

    (fact, False) — the fact to save. (None, False) — the model
    answered EMPTY: no fact in the message. (None, True) — the
    extracted fact tripped the secret guard (the model rephrased
    a secret instead of refusing it). Raises RuntimeError when
    no LLM is available — the caller maps it to 503.
    """
    if not llm.available():
        raise RuntimeError("No LLM API key is set.")
    reply = llm.chat(
        [{"role": "system", "content": _EXTRACT_SYSTEM},
         {"role": "user", "content": text}],
        temperature=0.0, max_tokens=128).strip()
    if reply.upper() == "EMPTY":
        return None, False
    if len(reply) > MAX_FACT_CHARS:
        reply = reply[:MAX_FACT_CHARS]
    if _looks_like_secret(reply):
        return None, True
    return reply, False


class MemoryRequest(BaseModel):
    text: str


@router.get("")
def list_memories(user: Principal = Depends(require_account_user)):
    """The caller's saved facts, newest first."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        return {"memories": []}
    try:
        rows = _sb.list_memories(user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    return {"memories": [
        {"id": r["id"], "content": r["content"],
         "created_at": r.get("created_at")} for r in rows]}


@router.post("")
def save_memory(req: MemoryRequest,
                user: Principal = Depends(require_account_user)):
    """Save one fact the user asked to remember.

    Returns {"saved": true, "id", "content"} on success, or
    {"saved": false, "reason"} with reason "secret" (the text
    — or the extracted fact — looks like a secret) or "nothing"
    (no factual information to remember). Both are 200s, not
    errors: the user asked, and the answer is "not saved, and
    why". A missing/empty text is a 400; no LLM is a 503; the
    100-fact cap is a 400."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Memory is not configured.")
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400,
                            detail="text must not be empty.")
    if len(text) > MAX_TEXT_CHARS:
        raise HTTPException(status_code=400,
                            detail="text is too long.")
    # Layer 1: a secret never reaches the LLM (or the store).
    if _looks_like_secret(text):
        return {"saved": False, "reason": "secret"}
    try:
        fact, secret = extract_fact(text)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    # Layer 2: the model rephrased a secret instead of refusing.
    if secret:
        return {"saved": False, "reason": "secret"}
    if fact is None:
        return {"saved": False, "reason": "nothing"}
    try:
        existing = _sb.list_memories(user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if len(existing) >= MAX_MEMORIES:
        raise HTTPException(
            status_code=400,
            detail=f"Memory is full ({MAX_MEMORIES} facts). "
                   "Delete one to save another.")
    try:
        row = _sb.add_memory(fact, user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    return {"saved": True, "id": row["id"], "content": row["content"]}


@router.delete("/{memory_id}")
def delete_memory(memory_id: str,
                  user: Principal = Depends(require_account_user)):
    """Delete one fact. A fact the caller does not own is
    treated exactly as absent (404) — nothing of the other
    user's is touched."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Memory is not configured.")
    try:
        row = _sb.delete_memory(memory_id, user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown memory '{memory_id}'.")
    return {"id": memory_id}
