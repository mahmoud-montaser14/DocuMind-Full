"""Supabase Auth verification for Problem 1 (decision 70).

The server never trusts a client-sent user_id. A request is
authenticated by asking GoTrue itself: GET {SUPABASE_URL}
/auth/v1/user with the anon key + the caller's Bearer token.
The result is cached 60 seconds keyed by SHA-256(token) —
bounded at 1000 entries, LRU-evicted — the token itself is
never logged, only the first 8 hex of its hash.

Unconfigured Supabase -> anonymous principal, behaviour
byte-identical to today. Fail-closed: a GoTrue 5xx / network
error raises AuthUnavailable (the endpoint maps it to 502);
a 401 from GoTrue means "bad token" and yields an anonymous
principal, which the dependency then turns into a 401.

No PyJWT, no hand-rolled JWT verification: GoTrue is the
authoritative check (signature + expiry), and the anon key is
what request paths send (the service key is never used here).
"""
from __future__ import annotations

import hashlib
import time

import httpx
from fastapi import HTTPException, Request

from .logging_config import logger
from .supabase_store import _real_env, _real_url

_CACHE_TTL = 60.0  # seconds (§96, P2-5: was 300 — a revoked
# token stayed valid for 5 minutes; 60 s is the accepted
# window, and the GoTrue round-trip it saves is cheap)
_CACHE_MAX = 1000  # entries (§96, P2-5: was unbounded — the
# dict grew forever on a long-lived instance; oldest evicted)
_TIMEOUT = 10.0

# token-hash -> (Principal, expires_at_monotonic). Tests clear this.
# Insertion-ordered: the oldest entry is evicted first (LRU
# by last use — a hit re-inserts the key at the end).
_cache: dict[str, tuple["Principal", float]] = {}
# Injectable HTTP client (tests point it at the fake Supabase);
# otherwise one is created lazily against SUPABASE_URL.
_client: httpx.Client | None = None


class Principal:
    """Who the caller is: user_id/email/token, or anonymous."""

    def __init__(self, user_id=None, email=None, token=None):
        self.user_id = user_id
        self.email = email
        self.token = token

    @property
    def anonymous(self) -> bool:
        return self.user_id is None


class AuthUnavailable(RuntimeError):
    """GoTrue 5xx / unreachable -> the endpoint answers 502."""


def auth_enabled() -> bool:
    """Same condition as SupabaseStore.enabled(): the Supabase
    URL + service key are configured (the service key proves the
    project exists; the anon key is what request paths send)."""
    return bool(_real_url("SUPABASE_URL")
                and _real_env("SUPABASE_SERVICE_ROLE_KEY"))


def _http_client() -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client(base_url=_real_url("SUPABASE_URL"),
                               timeout=_TIMEOUT)
    return _client


def verify_token(token: str, client=None) -> Principal:
    """GoTrue userinfo, cached 60 s per token (bounded LRU).

    Raises AuthUnavailable on 5xx / network error / malformed
    response; returns an anonymous Principal on 401 (bad or
    expired token). Never logs the token — only its hash prefix.
    The 60 s window is accepted explicitly (§96, P2-5): a
    revoked token can work for up to a minute after logout,
    the same trade-off as before at 5 minutes, now shorter."""
    key = hashlib.sha256(token.encode()).hexdigest()
    cached = _cache.get(key)
    if cached is not None and cached[1] > time.monotonic():
        # LRU touch: a hit moves the entry to the end, so the
        # eviction below drops the least-recently-used key.
        _cache[key] = _cache.pop(key)
        return cached[0]
    if cached is not None:
        # Expired entry: drop it instead of letting it linger
        # until an eviction happens to pick it.
        del _cache[key]
    anon_key = _real_env("SUPABASE_ANON_KEY")
    http = client if client is not None else _http_client()
    try:
        resp = http.get("/auth/v1/user", headers={
            "apikey": anon_key,
            "Authorization": f"Bearer {token}"})
    except httpx.HTTPError as exc:
        logger.info("auth verify failed token=%s...: %s",
                    key[:8], type(exc).__name__,
                    extra={"event": "auth_failure",
                           "reason": "transport"})
        raise AuthUnavailable(
            "Could not verify your session. Please try again.") from exc
    if resp.status_code == 401:
        return Principal()
    if resp.status_code >= 400:
        logger.info("auth verify failed token=%s...: HTTP %d",
                    key[:8], resp.status_code,
                    extra={"event": "auth_failure",
                           "reason": "http",
                           "status": resp.status_code})
        raise AuthUnavailable(
            "Could not verify your session. Please try again.")
    try:
        data = resp.json()
        user_id = data["id"]
    except Exception as exc:
        logger.info("auth verify failed token=%s...: bad userinfo",
                    key[:8], extra={"event": "auth_failure",
                                    "reason": "bad_userinfo"})
        raise AuthUnavailable(
            "Could not verify your session. Please try again.") from exc
    principal = Principal(user_id=user_id,
                          email=data.get("email"), token=token)
    if len(_cache) >= _CACHE_MAX:
        _cache.pop(next(iter(_cache)))
    _cache[key] = (principal, time.monotonic() + _CACHE_TTL)
    return principal


def _require_user(request: Request, detail: str) -> Principal:
    """Shared verification for the authenticated dependencies
    below: unconfigured Supabase -> anonymous (the handler
    decides what that means); configured + missing/invalid
    token -> 401 with `detail`; auth outage -> 502
    (fail-closed: never fail open into someone else's data)."""
    if not auth_enabled():
        return Principal()
    header = request.headers.get("Authorization", "")
    token = (header[len("Bearer "):].strip()
             if header.startswith("Bearer ") else "")
    if not token:
        raise HTTPException(status_code=401, detail=detail)
    try:
        principal = verify_token(token)
    except AuthUnavailable as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    if principal.anonymous:
        raise HTTPException(status_code=401, detail=detail)
    return principal


def require_library_user(request: Request) -> Principal:
    """FastAPI dependency for /qa/*.

    Unconfigured Supabase -> anonymous (today's behaviour).
    Configured + missing/invalid token -> 401 "Sign in to use
    your document library." Auth outage -> 502 (fail-closed:
    never fail open into someone else's library).
    """
    return _require_user(request, "Sign in to use your document library.")


def require_account_user(request: Request) -> Principal:
    """FastAPI dependency for /chat/* and /memory/* (decisions
    73-74): the same verification as the library, but the 401
    names the account, not the library. Unconfigured Supabase
    -> anonymous (the handlers answer empty / not-configured
    instead of failing — there is no server to sync to, and the
    browser stays local-only)."""
    return _require_user(request, "Sign in to use your account.")
