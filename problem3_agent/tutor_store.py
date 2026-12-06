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
"""
from __future__ import annotations

import os

import httpx

_TIMEOUT = 5.0  # best-effort persistence: never stall a turn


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


def save_tutor_session(session_id: str, state: dict,
                       client=None) -> None:
    """Upsert one session's persistent state. Raises
    TutorStoreError when Supabase is unconfigured or the
    request fails. `client` is injectable for tests."""
    cfg = _config()
    if cfg is None:
        raise TutorStoreError("Supabase is not configured")
    url, key = cfg
    http = client or httpx
    headers = dict(_headers(key))
    headers["Prefer"] = "resolution=merge-duplicates"
    try:
        resp = http.post(
            f"{url}/rest/v1/tutor_sessions?on_conflict=session_id",
            json={"session_id": session_id, "state": state},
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
