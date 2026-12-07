"""Tutor session persistence (§88) — the Supabase backing
store for the tutor/quiz state.

The LangGraph SQLite checkpointer (SqliteSaver) lives in
/tmp on Vercel, so it is per-container: a quiz started on one
instance is gone on the next, and a bare "a" answer comes back
"There is no active quiz right now". This module persists the
session's persistent fields (history, current_plan,
current_quiz, last_tool, last_topic, pending_clarification,
updated_at) in one `tutor_sessions` row per session_id, so a
turn that lands on a fresh instance restores the quiz and
grades the answer.

Self-contained (decision 33): raw REST over httpx, like
problem1_rag's SupabaseStore, but no import of it — no
problem imports another. The session_id is a random client
UUID, so it is the capability token for its own row; the
server uses the service-role key (RLS is bypassed), and no
user identity is ever attached. Enabled only when
SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are both set to
non-placeholder values. Every failure raises
TutorStoreError; callers fail OPEN (a persistence failure
must never break a turn). The migration that creates the
table is problem1_rag/supabase_schema_88_tutor_sessions.sql
— written, not applied, by this fix round.

§98 (N-14): a tutor/quiz session is bound to the user id
whenever the turn carries a verified token. The owner is
stored inside the state's jsonb under the reserved key
``_owner_user_id`` — no schema change, so the binding works
with the §88 table as written. The key is namespaced away
from the persistent fields agent.py reads, and only the
server ever writes it (save_tutor_session takes the user id
as an explicit argument; a caller-supplied key in `state`
is ignored). Readers that know the current user call
is_session_owned_by_other() before resuming: a stored owner
that differs from the caller blocks the resume (the
/app.py gate answers 403); no stored owner, no caller user
id, or any store error all allow the turn (fail-open —
anonymous free chat works exactly as before).
"""
from __future__ import annotations

import os

import httpx

_TIMEOUT = 5.0  # best-effort persistence: never stall a turn

# Reserved key inside the saved state's jsonb: the user id
# the session is bound to (§98, N-14). Namespaced so it can
# never collide with the persistent tutor fields.
_OWNER_KEY = "_owner_user_id"

# Reserved key inside the saved state's jsonb: the monotonic
# version counter for compare-and-swap (§98, F-05). Same
# no-schema-change pattern as the owner key — it works with
# the §88 table as written. The counter starts at 1 and is
# bumped on every accepted save; a stale writer is refused
# instead of clobbering a newer quiz.
_VERSION_KEY = "_tutor_version"

class TutorStoreError(RuntimeError):
    """Supabase unreachable or rejected the request."""


def _real_env(name: str) -> str | None:
    """Env value, or None when missing, blank, or a placeholder."""
    value = (os.environ.get(name) or "").strip()
    if not value or "your_" in value.lower() \
            or value.lower() in {"<redacted>", "xxx"}:
        return None
    return value


def _real_url(name: str) -> str | None:
    """Env URL, or None when missing, blank, a placeholder, or
    not http(s)."""
    value = _real_env(name)
    if value is None or not value.startswith(("http://", "https://")):
        return None
    if "your-" in value.lower():
        return None
    return value.rstrip("/")


def _config() -> tuple[str, str] | None:
    """(url, service_role_key), or None when unconfigured."""
    url = _real_url("SUPABASE_URL")
    key = _real_env("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        return None
    return url, key


def enabled() -> bool:
    """True when Supabase is configured for tutor persistence."""
    return _config() is not None


def _headers(key: str) -> dict:
    """Service-role headers (RLS bypassed — the server owns
    these rows; the session_id is the capability token)."""
    return {"apikey": key, "Authorization": f"Bearer {key}",
            "Content-Type": "application/json"}


def _error_detail(resp: httpx.Response) -> str:
    """Short PostgREST error message, if any (never a key)."""
    try:
        data = resp.json()
    except Exception:
        return ""
    if isinstance(data, dict) and data.get("message"):
        return str(data["message"])[:200]
    return ""


def get_tutor_session(session_id: str, client=None) -> dict | None:
    """The saved row for this session as {"state": {...},
    "updated_at": "..."}, or None when there is none. Raises
    TutorStoreError when Supabase is unconfigured or the
    request fails. `client` is injectable for tests (an
    httpx.Client backed by httpx.MockTransport)."""
    cfg = _config()
    if cfg is None:
        raise TutorStoreError("Supabase is not configured")
    url, key = cfg
    http = client or httpx
    try:
        resp = http.get(
            f"{url}/rest/v1/tutor_sessions",
            params={"session_id": f"eq.{session_id}",
                    "select": "state,updated_at"},
            headers=_headers(key), timeout=_TIMEOUT)
    except httpx.HTTPError as exc:
        raise TutorStoreError(
            f"tutor session read unreachable: {type(exc).__name__}"
        ) from exc
    if resp.status_code >= 400:
        detail = _error_detail(resp)
        raise TutorStoreError(
            f"tutor session read -> HTTP {resp.status_code}"
            + (f": {detail}" if detail else ""))
    rows = resp.json()
    if not rows:
        return None
    return {"state": rows[0].get("state") or {},
            "updated_at": rows[0].get("updated_at")}


def get_session_owner(session_id: str, client=None) -> str | None:
    """The user id the saved session is bound to (§98, N-14),
    or None when there is no saved session, no owner was
    recorded (anonymous session), or the store cannot be
    read. Never raises — callers treat None as "unowned /
    unknown" and fail open (see is_session_owned_by_other)."""
    try:
        row = get_tutor_session(session_id, client=client)
    except Exception:
        return None
    if row is None:
        return None
    owner = (row.get("state") or {}).get(_OWNER_KEY)
    return owner if isinstance(owner, str) and owner else None


def is_session_owned_by_other(session_id: str, user_id: str,
                              client=None) -> bool:
    """True when the saved session is bound to a DIFFERENT
    user than `user_id` — the caller must not resume it
    (§98, N-14). False when the session is unowned, belongs
    to this user, does not exist, or the store cannot be
    read (fail-open: a store error must never break a turn).
    `user_id` empty/None also returns False — anonymous
    turns are never blocked by this check."""
    if not user_id:
        return False
    owner = get_session_owner(session_id, client=client)
    if owner is None:
        return False
    return owner != user_id


def save_tutor_session(session_id: str, state: dict,
                       client=None, user_id: str | None = None,
                       version: int | None = None) -> None:
    """Upsert one session's persistent state. Raises
    TutorStoreError when Supabase is unconfigured or the
    request fails. `client` is injectable for tests.

    `user_id` (§98, N-14): when the turn carries a verified
    user id, it is recorded inside the state's jsonb under
    the reserved ``_owner_user_id`` key, binding the session
    to that user. A caller-supplied ``_owner_user_id`` inside
    `state` is ignored — only this explicit argument counts,
    so a client can never stamp its own owner. When
    `user_id` is None the state is saved exactly as given
    (anonymous session, unowned).

    `version` (§98, F-05): the monotonic compare-and-swap
    counter, stored inside the state's jsonb under the
    reserved ``_tutor_version`` key (no schema change). An
    explicit version must be strictly greater than the
    stored one or the write is REFUSED with TutorStoreError
    — callers fail open, so a refused stale save never
    breaks a turn, it just leaves the newer quiz in place.
    When `version` is None (a legacy caller) the stored
    version is read and bumped by 1, so the counter stays
    monotonic even for callers that never send it. A failed
    read proceeds with the write (fail-open: the turn's
    state is more valuable than the guard when the store
    cannot be read at all). A caller-supplied
    ``_tutor_version`` inside `state` is ignored — only
    this explicit argument (or the bump) counts.
    """
    cfg = _config()
    if cfg is None:
        raise TutorStoreError("Supabase is not configured")
    url, key = cfg
    http = client or httpx
    stored_version = 0
    try:
        current = get_tutor_session(session_id, client=client)
    except Exception:
        current = None
    if current is not None:
        try:
            stored_version = int(
                (current.get("state") or {}).get(_VERSION_KEY) or 0)
        except (TypeError, ValueError):
            stored_version = 0
    if version is None:
        incoming = stored_version + 1
    else:
        incoming = int(version)
        if incoming <= stored_version:
            raise TutorStoreError(
                f"stale tutor version {incoming} <= stored "
                f"{stored_version} for session {session_id}")
    headers = dict(_headers(key))
    headers["Prefer"] = "resolution=merge-duplicates"
    payload = dict(state)
    payload.pop(_OWNER_KEY, None)
    payload.pop(_VERSION_KEY, None)
    if user_id:
        payload[_OWNER_KEY] = user_id
    payload[_VERSION_KEY] = incoming
    try:
        resp = http.post(
            f"{url}/rest/v1/tutor_sessions?on_conflict=session_id",
            json={"session_id": session_id, "state": payload},
            headers=headers, timeout=_TIMEOUT)
    except httpx.HTTPError as exc:
        raise TutorStoreError(
            f"tutor session save unreachable: {type(exc).__name__}"
        ) from exc
    if resp.status_code >= 400:
        detail = _error_detail(resp)
        raise TutorStoreError(
            f"tutor session save -> HTTP {resp.status_code}"
            + (f": {detail}" if detail else ""))


def delete_tutor_session(session_id: str, client=None) -> None:
    """Delete one session's saved state (TTL expiry cleanup).
    A missing row is OK. Raises TutorStoreError on failure;
    callers fail open. `client` is injectable for tests."""
    cfg = _config()
    if cfg is None:
        raise TutorStoreError("Supabase is not configured")
    url, key = cfg
    http = client or httpx
    try:
        resp = http.delete(
            f"{url}/rest/v1/tutor_sessions",
            params={"session_id": f"eq.{session_id}"},
            headers=_headers(key), timeout=_TIMEOUT)
    except httpx.HTTPError as exc:
        raise TutorStoreError(
            f"tutor session delete unreachable: {type(exc).__name__}"
        ) from exc
    if resp.status_code >= 400 and resp.status_code != 404:
        detail = _error_detail(resp)
        raise TutorStoreError(
            f"tutor session delete -> HTTP {resp.status_code}"
            + (f": {detail}" if detail else ""))
