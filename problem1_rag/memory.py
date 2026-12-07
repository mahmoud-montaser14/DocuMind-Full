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

import json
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

# Decision 74-memory-UI (phase 2): typed memories. profile =
# stable facts about who the user is (name, age, job,
# profession, city, preferences, likes/dislikes); episodic =
# things the user did or experienced (finished a quiz, started
# a project, visited a place); semantic = how the user works
# and learns (prefers Python, likes Arabic explanations, uses
# Kaggle). The extraction prompt defines the types — no
# hardcoded pattern lists anywhere in the code.
MEMORY_TYPES = ("profile", "episodic", "semantic")

# Section titles for the summary, per type (structural labels
# only — the sections and their prose come from the stored
# memories, never from these titles).
_TYPE_TITLES = {
    "profile": {"en": "Overview", "ar": "نظرة عامة"},
    "episodic": {"en": "Events & experiences", "ar": "أحداث وتجارب"},
    "semantic": {"en": "Knowledge & preferences",
                 "ar": "معرفة وتفضيلات"},
    "general": {"en": "Saved information", "ar": "معلومات محفوظة"},
}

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
    §86: the call runs on the Groq utility model first
    (allam-2-7b); any utility failure falls back to the default
    chain (Qwen first) inside chat_utility.
    """
    if not llm.available():
        raise RuntimeError("No LLM API key is set.")
    reply = llm.chat_utility(
        [{"role": "system", "content": _EXTRACT_SYSTEM},
         {"role": "user", "content": text}],
        temperature=0.0, max_tokens=128,
        timeout_s=15.0, max_attempts=1, min_interval=0.0).strip()
    if reply.upper() == "EMPTY":
        return None, False
    if len(reply) > MAX_FACT_CHARS:
        reply = reply[:MAX_FACT_CHARS]
    if _looks_like_secret(reply):
        return None, True
    return reply, False


def _is_arabic(text: str) -> bool:
    """True when the text carries Arabic letters (script
    detection — the same rule the retrieval layer uses)."""
    return any("\u0600" <= ch <= "\u06ff" for ch in (text or ""))


# Decision 74-memory-UI, phase 2: the Memory Extraction Engine.
# After a free-chat message, one constrained LLM call decides
# whether the message states saveable facts about the user and,
# when it does, types them (profile / episodic / semantic) with
# a key, a value, and a confidence. The LLM is the classifier —
# the code holds no question lists or keyword patterns. A
# greeting, a question, or general chat yields an empty list,
# and a secret yields one too (the guard runs before any LLM
# call, exactly like the explicit-remember flow).
_EXTRACT_MEMORIES_SYSTEM = (
    "You extract saveable facts about the user from one chat "
    "message. Reply with JSON only: {\"facts\": [{\"type\": ..., "
    "\"key\": ..., \"value\": ..., \"content\": ..., "
    "\"confidence\": ...}]}. Types: profile — stable facts about "
    "who the user is (name, age, job, profession, city, "
    "preferences, likes and dislikes); episodic — things the user "
    "did or experienced (finished a quiz, started a project, "
    "visited a place); semantic — how the user works and learns "
    "(prefers Python, likes Arabic explanations, uses Kaggle). "
    "Rules: extract only facts the user states about themselves; "
    "never extract passwords, API keys, codes, tokens, or other "
    "secrets — reply with an empty facts list for those; if the "
    "message has no saveable fact (a greeting, a question, "
    "general chat), reply with an empty facts list. The key is a "
    "short snake_case label (name, profession, preference, "
    "project, event). The content is one short sentence in the "
    "message's language stating the fact. Confidence is 0-1: 1.0 "
    "when the user states it plainly, lower when it is only "
    "implied. Example: \"أنا اسمي محمود وخريج حاسبات ومعلومات "
    "سنة 2025\" → {\"facts\": [{\"type\": \"profile\", \"key\": "
    "\"name\", \"value\": \"محمود\", \"content\": \"اسم المستخدم "
    "محمود.\", \"confidence\": 1.0}, {\"type\": \"profile\", \"key\": "
    "\"graduation_year\", \"value\": \"2025\", \"content\": \"تخرج من "
    "حاسبات ومعلومات سنة 2025.\", \"confidence\": 1.0}]}.")


def extract_memories(text: str) -> list[dict]:
    """Extract typed facts from one message (phase 2).

    Returns [{content, memory_type, memory_key, memory_value,
    confidence}] — [] when nothing is saveable, the text looks
    like a secret, no LLM is available, or the model reply is
    not usable JSON. Never raises: extraction must never fail
    the chat that triggered it. §86: the call runs on the Groq
    utility model first (allam-2-7b — all 3 facts extracted
    live); an unusable-JSON reply retries once on the default
    chain (Qwen first), the Qwen fallback for invalid JSON.
    """
    if not text or not text.strip():
        return []
    if _looks_like_secret(text):
        return []
    if not llm.available():
        return []
    try:
        reply = llm.chat_utility(
            [{"role": "system", "content": _EXTRACT_MEMORIES_SYSTEM},
             {"role": "user", "content": text}],
            temperature=0.0, max_tokens=512,
            timeout_s=15.0, max_attempts=1, min_interval=0.0).strip()
    except Exception:  # noqa: BLE001 - extraction never fails chat
        return []
    try:
        parsed = json.loads(reply)
    except (json.JSONDecodeError, ValueError):
        # Invalid JSON from the utility model: one retry on the
        # default chain (Qwen) before giving up — extraction
        # must never fail the chat, and Qwen is the fallback
        # for a utility call that returns invalid JSON.
        try:
            reply = llm.chat(
                [{"role": "system", "content": _EXTRACT_MEMORIES_SYSTEM},
                 {"role": "user", "content": text}],
                temperature=0.0, max_tokens=512,
                timeout_s=15.0, max_attempts=1,
                min_interval=0.0).strip()
            parsed = json.loads(reply)
        except Exception:  # noqa: BLE001 - extraction never fails chat
            return []
    facts = parsed.get("facts") if isinstance(parsed, dict) else None
    if not isinstance(facts, list):
        return []
    out = []
    for fact in facts:
        if not isinstance(fact, dict):
            continue
        ftype = (fact.get("type") or "").strip().lower()
        if ftype not in MEMORY_TYPES:
            continue
        key = (fact.get("key") or "").strip()
        value = (fact.get("value") or "").strip()
        content = (fact.get("content") or "").strip()
        if not key or not content:
            continue
        if len(content) > MAX_FACT_CHARS:
            content = content[:MAX_FACT_CHARS]
        if _looks_like_secret(content) or _looks_like_secret(value):
            continue
        try:
            conf = float(fact.get("confidence", 0.8))
        except (TypeError, ValueError):
            conf = 0.8
        conf = max(0.0, min(1.0, conf))
        out.append({"content": content, "memory_type": ftype,
                    "memory_key": key,
                    "memory_value": value or None,
                    "confidence": conf})
    return out


def _save_extracted(user_id: str, token: str,
                    facts: list[dict]) -> list[dict]:
    """Persist extracted facts (typed), skipping duplicates and
    respecting the 100-fact cap. A store failure skips that fact
    instead of failing the batch. Returns the saved rows."""
    try:
        existing = _sb.list_memories(user_id, token)
    except SupabaseError:
        return []
    seen = {(r.get("content") or "").strip().lower()
            for r in existing if r.get("is_active", True)}
    saved = []
    for fact in facts:
        if len(existing) + len(saved) >= MAX_MEMORIES:
            break
        if fact["content"].strip().lower() in seen:
            continue
        try:
            row = _sb.add_memory_typed(
                fact["content"], fact["memory_type"],
                fact["memory_key"], fact["memory_value"],
                fact["confidence"], user_id, token)
        except SupabaseError:
            continue
        saved.append(row)
        seen.add(fact["content"].strip().lower())
    return saved


class MemoryRequest(BaseModel):
    text: str


@router.get("")
def list_memories(user: Principal = Depends(require_account_user)):
    """The caller's ACTIVE saved facts, newest first.
    Superseded rows (is_active false) are history, not shown."""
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
         "created_at": r.get("created_at"),
         "memory_type": r.get("memory_type"),
         "memory_key": r.get("memory_key"),
         "memory_value": r.get("memory_value"),
         "confidence": r.get("confidence"),
         "is_active": r.get("is_active", True)}
        for r in rows if r.get("is_active", True)]}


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
    # Decision 74-memory-UI: when the toggle is off, nothing is
    # saved — the client does not offer it either, and this is
    # the server-side enforcement.
    try:
        if not _sb.get_memory_enabled(user.user_id, user.token):
            return {"saved": False, "reason": "disabled"}
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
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


# -- Decision 74-memory-UI: settings, profile, extraction, summary

class SettingsRequest(BaseModel):
    enabled: bool


@router.get("/settings")
def get_memory_settings(user: Principal = Depends(require_account_user)):
    """The caller's memory toggle. Anonymous callers get the
    default (on) — there is no memory without an account
    anyway, so nothing is enforced here."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        return {"enabled": True}
    try:
        return {"enabled": _sb.get_memory_enabled(user.user_id,
                                                   user.token)}
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc


@router.post("/settings")
def set_memory_settings(req: SettingsRequest,
                        user: Principal = Depends(require_account_user)):
    """Set the caller's memory toggle. When it is off, nothing
    is saved (server-enforced on every write path) and the
    browser does not send memories to the free chat."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Memory is not configured.")
    try:
        row = _sb.set_memory_enabled(req.enabled, user.user_id,
                                     user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    return {"enabled": bool(row.get("memory_enabled", req.enabled))}


class ExtractRequest(BaseModel):
    text: str


@router.post("/extract")
def extract_and_save(req: ExtractRequest,
                     user: Principal = Depends(require_account_user)):
    """Automatic extraction (phase 2): after a free-chat
    message, extract saveable facts and save them typed. The
    browser fires this after each free-chat send; it never
    blocks the reply. Returns {"extracted": n} (plus "saved"
    contents), or {"extracted": 0, "disabled": true} / reason
    "secret" when nothing was saved. Extraction problems never
    fail the caller — they return extracted 0."""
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
    try:
        if not _sb.get_memory_enabled(user.user_id, user.token):
            return {"extracted": 0, "disabled": True}
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if _looks_like_secret(text):
        return {"extracted": 0, "reason": "secret"}
    facts = extract_memories(text)
    if not facts:
        return {"extracted": 0}
    saved = _save_extracted(user.user_id, user.token, facts)
    return {"extracted": len(saved),
            "saved": [r["content"] for r in saved]}


# Profile fields (the Memory screen's "About you"): each maps
# to one profile memory key. The stored content is a short
# "Label: value" fact line (so free-chat injection reads it
# as-is); memory_value carries the raw field value for the
# form to read back.
_PROFILE_FIELDS = (
    ("preferred_name", "name", "Preferred name", "الاسم المفضل"),
    ("profession", "profession", "Profession", "المهنة"),
    ("about", "about", "About me", "عني"),
)


class ProfileRequest(BaseModel):
    preferred_name: str | None = None
    profession: str | None = None
    about: str | None = None


def _profile_sentence(label_en: str, label_ar: str,
                      value: str) -> str:
    """The stored fact line for a profile field, in the value's
    own language."""
    if _is_arabic(value):
        return f"{label_ar}: {value}"
    return f"{label_en}: {value}"


def _current_profile(user_id: str, token: str) -> dict:
    """The caller's current profile values, from the active
    profile memories (memory_value is the raw field value)."""
    try:
        rows = _sb.list_memories(user_id, token)
    except SupabaseError:
        return {"preferred_name": "", "profession": "", "about": ""}
    out = {"preferred_name": "", "profession": "", "about": ""}
    for field, key, _en, _ar in _PROFILE_FIELDS:
        row = next((r for r in rows
                    if r.get("memory_type") == "profile"
                    and r.get("memory_key") == key
                    and r.get("is_active", True)), None)
        if row is not None:
            out[field] = row.get("memory_value") or ""
    return out


@router.post("/profile")
def save_profile(req: ProfileRequest,
                 user: Principal = Depends(require_account_user)):
    """Save the Memory screen's profile fields. Only the fields
    present in the request change; an empty value clears that
    field (its memory is deleted). A profile save replaces the
    previous value for that key — it never grows the list. A
    secret value refuses the whole save, like the remember
    flow. Returns {"saved": true, "profile": {...}} or
    {"saved": false, "reason"} ("disabled" / "secret")."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Memory is not configured.")
    try:
        if not _sb.get_memory_enabled(user.user_id, user.token):
            return {"saved": False, "reason": "disabled"}
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    provided = {}
    for field, _key, _en, _ar in _PROFILE_FIELDS:
        if field in req.model_fields_set:
            provided[field] = getattr(req, field)
    for field, value in provided.items():
        if value and _looks_like_secret(value):
            return {"saved": False, "reason": "secret"}
    try:
        rows = _sb.list_memories(user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    for field, key, label_en, label_ar in _PROFILE_FIELDS:
        if field not in provided:
            continue
        value = (provided[field] or "").strip()
        old = [r for r in rows
               if r.get("memory_type") == "profile"
               and r.get("memory_key") == key
               and r.get("is_active", True)]
        if not value:
            for row in old:
                _sb.delete_memory(row["id"], user.user_id,
                                  user.token)
            continue
        if not old and len(rows) >= MAX_MEMORIES:
            raise HTTPException(
                status_code=400,
                detail=f"Memory is full ({MAX_MEMORIES} facts). "
                       "Delete one to save another.")
        for row in old:
            _sb.delete_memory(row["id"], user.user_id, user.token)
        try:
            _sb.add_memory_typed(
                _profile_sentence(label_en, label_ar, value),
                "profile", key, value, 1.0,
                user.user_id, user.token)
        except SupabaseError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Supabase unavailable: {exc}") from exc
    return {"saved": True,
            "profile": _current_profile(user.user_id, user.token)}


# -- Decision 74-memory-UI: the Memory summary ----------------------
# The "ملخص الذاكرة" view: the server composes sectioned prose
# from the caller's stored memories. One LLM call when a model
# is available (strictly grounded in the given facts — the
# prompt forbids inventing anything); a deterministic template
# fallback when no LLM is configured, so the screen still works
# offline. Sections and their prose come from the stored
# memories only: a type with no facts produces no section, and
# an empty memory returns an honest empty state.
_SUMMARY_SYSTEM = (
    "You write a memory summary from the user's saved facts "
    "below, grouped by type (profile, episodic, semantic). Write "
    "one section per group that has facts, with a short title and "
    "2-4 sentences of readable prose in {lang}. Use ONLY the "
    "given facts — invent nothing, add no facts, and omit any "
    "group with no facts. Reply with JSON only: {{\"sections\": "
    "[{{\"title\": ..., \"text\": ...}}]}}. If there are no facts, "
    "reply with {{\"sections\": []}}.")


def _compose_summary_llm(active: list[dict],
                         lang: str) -> list[dict] | None:
    """One LLM call composing the sectioned summary. None when
    the model is unavailable or its reply is unusable — the
    caller falls back to the template."""
    if not llm.available():
        return None
    lang_name = "Arabic" if lang == "ar" else "English"
    lines = []
    for row in active:
        ftype = row.get("memory_type") or "general"
        lines.append(f"- [{ftype}] {row.get('content') or ''}")
    try:
        reply = llm.chat(
            [{"role": "system",
              "content": _SUMMARY_SYSTEM.format(lang=lang_name)},
             {"role": "user",
              "content": "Saved facts:\n" + "\n".join(lines)}],
            temperature=0.0, max_tokens=1024,
            timeout_s=25.0, max_attempts=1, min_interval=0.0).strip()
    except Exception:  # noqa: BLE001 - fall back to the template
        return None
    try:
        parsed = json.loads(reply)
    except (json.JSONDecodeError, ValueError):
        return None
    sections = parsed.get("sections") if isinstance(parsed, dict) \
        else None
    if not isinstance(sections, list):
        return None
    out = []
    for section in sections:
        if not isinstance(section, dict):
            continue
        title = (section.get("title") or "").strip()
        text = (section.get("text") or "").strip()
        if title and text:
            out.append({"title": title, "text": text})
    return out


def _compose_summary_template(active: list[dict],
                              lang: str) -> list[dict]:
    """Deterministic summary: one section per memory type that
    has facts, titled by type, prose assembled from the fact
    sentences themselves. No LLM, no invented content."""
    grouped: dict[str, list[str]] = {}
    for row in active:
        ftype = row.get("memory_type") or "general"
        if ftype not in _TYPE_TITLES:
            ftype = "general"
        content = (row.get("content") or "").strip()
        if content:
            grouped.setdefault(ftype, []).append(content)
    order = ["profile", "episodic", "semantic", "general"]
    return [{"title": _TYPE_TITLES[ftype][lang],
             "text": " ".join(grouped[ftype])}
            for ftype in order if ftype in grouped]


@router.get("/summary")
def memory_summary(lang: str = "en",
                   user: Principal = Depends(require_account_user)):
    """The Memory screen's summary: sectioned prose built from
    the caller's stored memories. Empty memory returns an
    honest empty state, never invented content. `lang` picks
    the summary language ("ar" or anything else → "en")."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        return {"sections": [], "updated_at": None, "empty": True,
                "generated": "template"}
    try:
        rows = _sb.list_memories(user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    active = [r for r in rows if r.get("is_active", True)]
    if not active:
        return {"sections": [], "updated_at": None, "empty": True,
                "generated": "template"}
    updated_at = max((r.get("created_at") or "") for r in active)
    lang = "ar" if (lang or "").lower().startswith("ar") else "en"
    sections = _compose_summary_llm(active, lang)
    # Fix round 4 (live, 2026-12-06): an LLM that composes zero
    # sections for non-empty memory is a failure, not a result —
    # the old code returned the empty list as a success and the
    # screen rendered "nothing saved yet" over a saved memory.
    # The template always renders the stored facts, so it is the
    # fallback here exactly like for a bad reply.
    if sections:
        return {"sections": sections, "updated_at": updated_at,
                "empty": False, "generated": "llm"}
    return {"sections": _compose_summary_template(active, lang),
            "updated_at": updated_at, "empty": False,
            "generated": "template"}
