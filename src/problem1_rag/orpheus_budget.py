"""Orpheus per-day request budget (§96, P1-9; §98: durable + per-user;
§99: Supabase-backed per-user quota).

The Orpheus models allow 100 requests/day per model (live-read
from the Groq console limits page 2026-12-06). Nothing enforced
that server-side: a handful of audio overviews (up to ~15
requests each) or a looped /tts caller could exhaust the day's
budget for every user, and later voice replies would fail with
an honest but avoidable error.

Enforcement has two layers:

1. Durable counter (§98, N-10; §99, N-23): when Supabase is
   configured, try_consume() calls the ``orpheus_consume`` RPC
   from supabase_schema_99_orpheus_quota.sql (runs AFTER the
   §96 file), which enforces BOTH caps atomically per (model,
   UTC day): the global 80-request safety margin under the
   100/day cap, and the per-user limit read from the
   ``orpheus_quota_limits`` table on every call — one row per
   model, editable in the Supabase dashboard, default 20 when
   no row exists. Changing a limit needs no code change and
   no redeploy. The RPC returns (allowed, used, daily_limit);
   the app caches the last-seen per-user limit per model for
   at most 5 minutes for its local pre-check only — the RPC
   itself is always authoritative, and a stale cached limit
   never refuses a call (the RPC is asked and refreshes it).
   The migrations are applied by hand and are NOT run live by
   this change; until they land, or whenever the RPC call
   itself fails, the in-memory counter below is the
   enforcement (fail-open, never silence voice).
2. In-memory counter: a per-model, per-UTC-day counter (cap 80),
   plus a per-user counter (§98, N-23): each user id gets at
   most DOCUMIND_ORPHEUS_PER_USER_DAILY_LIMIT requests per
   model per day (default 20 — one long audio overview is up
   to ~16 requests, so 20 leaves room for one overview plus a
   few voice replies). A caller with no user id falls back to
   the global budget only. Per-user state is in-memory
   (best effort).

Callers consume one unit per Orpheus request BEFORE sending it
(overview chunks as well as /tts calls); once the cap is
reached they refuse new Orpheus work with an honest "voice
budget used up today" note and fall back to gTTS. The counter
is fail-open: any error inside it means "allow" — a budget
bug must never silence voice.

Durability limit, stated honestly: the in-memory layer is
per-process, so a multi-instance deployment counts per
instance and a cold start resets the count (under-counting
is safe — it can only spend budget early, never refuse
early). The RPC layer removes that limit once its migration
is applied live.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime, timezone

import httpx

logger = logging.getLogger(__name__)

# Fail-open visibility (§98, C5 / N-34): every silent fallback is
# counted by the RAG worker's failopen module when it exists.
# Resolved LAZILY on each use (not at import time): the module
# lands with the RAG worker's §98 work, and a long-lived
# process must pick it up without a restart.
def _note_failopen(site: str) -> None:
    try:
        from .failopen import note_failopen as _nf
    except Exception:  # noqa: BLE001 - failopen is optional
        return
    try:
        _nf(site)
    except Exception:  # noqa: BLE001 - never break voice
        pass

# Safety margin under the 100/day per-model cap. Env-overridable
# for tests (0 disables the budget entirely).
ORPHEUS_DAILY_LIMIT = 100
ORPHEUS_DAILY_SAFETY_MARGIN = 20
# Per-user daily cap per model (§98, N-23). Env-overridable for
# tests; 0 (or negative) disables the per-user cap, leaving
# only the global budget.
ORPHEUS_PER_USER_DAILY_LIMIT = 20

_RPC_TIMEOUT_S = 5.0  # best-effort: never stall a voice turn


def _limit() -> int:
    raw = os.environ.get("DOCUMIND_ORPHEUS_DAILY_LIMIT", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return ORPHEUS_DAILY_LIMIT - ORPHEUS_DAILY_SAFETY_MARGIN


# §99 (N-23): the last per-user limit the RPC reported, per
# model — model -> (daily_limit, monotonic timestamp). The
# dashboard limit is read by the RPC on every call; this cache
# exists only so the local pre-check in try_consume() (and the
# in-memory fallback) refuses on the dashboard value instead
# of the env/default 20. TTL 5 minutes: a dashboard change
# takes effect on the RPC at once, and on the pre-check at
# most one TTL late — and a STALE entry never refuses (the
# caller lets the RPC decide and refresh it instead).
_RPC_LIMIT_CACHE_TTL_S = 300.0
_rpc_per_user_limits: dict[str, tuple[int, float]] = {}


def _cached_rpc_limit(
        model: str | None) -> tuple[int, bool] | None:
    """(limit, fresh) from the last RPC answer for `model`, or
    None when the RPC never reported a limit for it (no §99
    migration yet, or an old-shape §96 row)."""
    if not model:
        return None
    entry = _rpc_per_user_limits.get(model)
    if entry is None:
        return None
    limit, at = entry
    return limit, (time.monotonic() - at) <= _RPC_LIMIT_CACHE_TTL_S


def _note_rpc_limit(model: str, daily_limit: int | None) -> None:
    """Record the per-user limit an RPC answer carried. Only
    called for answers to a call WITH a user id — the
    anonymous answer's third column is the global 80, not a
    per-user limit."""
    if daily_limit is None:
        return
    try:
        _rpc_per_user_limits[model or ""] = (
            int(daily_limit), time.monotonic())
    except (TypeError, ValueError):
        return


def _per_user_limit(model: str | None = None) -> int:
    """The per-user daily cap for `model`: the last limit the
    RPC reported for it (fresh — see _cached_rpc_limit), else
    the env override, else the 20/day default. The RPC value
    wins when fresh because it is the dashboard value; the
    env/default is only the fallback for the memory-only path
    (and for an RPC that predates §99 and reports no limit)."""
    cached = _cached_rpc_limit(model) if model else None
    if cached is not None and cached[1]:
        return cached[0]
    raw = os.environ.get(
        "DOCUMIND_ORPHEUS_PER_USER_DAILY_LIMIT", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return ORPHEUS_PER_USER_DAILY_LIMIT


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


def _rpc_config() -> tuple[str, str] | None:
    """(url, service_role_key) for the orpheus_consume RPC, or
    None when Supabase is not configured (then only the
    in-memory counter applies)."""
    url = _real_url("SUPABASE_URL")
    key = _real_env("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        return None
    return url, key


def rpc_configured() -> bool:
    """True when the durable RPC counter can be reached."""
    return _rpc_config() is not None


# Injectable HTTP client (tests point it at a fake Supabase);
# otherwise one is created lazily per call site.
_client: httpx.Client | None = None


def _http_client() -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client(timeout=_RPC_TIMEOUT_S)
    return _client


def _rpc_consume(model: str, n: int,
                 user_id: str | None = None,
                 client=None) -> tuple[bool, int, int | None]:
    """Call the orpheus_consume RPC: (allowed, used-today,
    daily-limit-applied).

    The call always carries p_user_id (null when anonymous):
    the §99 function enforces the per-user cap from the
    orpheus_quota_limits table and returns the limit it
    applied as the third column. A pre-§99 (§96) function
    has no p_user_id parameter, so the call 404s there and
    the caller falls back to the in-memory counter instead
    of silently skipping the per-user cap. An old-shape §96
    answer has no daily_limit column — that reads as None
    and the caller falls back to the env/default limit.
    n=0 is the read form: it reports the current count
    without incrementing (the §96 smoke-test shape).

    Raises on any transport / HTTP / malformed-response
    problem — the caller falls back to the in-memory counter
    (fail-open) and records the fail-open site."""
    cfg = _rpc_config()
    if cfg is None:
        raise RuntimeError("Supabase is not configured")
    url, key = cfg
    http = client if client is not None else _http_client()
    resp = http.post(
        f"{url}/rest/v1/rpc/orpheus_consume",
        headers={"apikey": key, "Authorization": f"Bearer {key}",
                 "Content-Type": "application/json"},
        json={"p_model": model, "p_n": n, "p_user_id": user_id},
        timeout=_RPC_TIMEOUT_S)
    resp.raise_for_status()
    rows = resp.json()
    if not rows:
        raise RuntimeError("orpheus_consume returned no row")
    row = rows[0]
    raw_limit = row.get("daily_limit")
    daily_limit = None
    if raw_limit is not None:
        try:
            daily_limit = int(raw_limit)
        except (TypeError, ValueError):
            daily_limit = None
    return (bool(row.get("allowed")), int(row.get("used") or 0),
            daily_limit)


_lock = threading.Lock()
_counts: dict[tuple[str, str], int] = {}
_per_user_counts: dict[tuple[str, str, str], int] = {}


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _consume_memory(model: str, n: int = 1,
                    user_id: str | None = None) -> bool:
    """In-memory consume: global cap AND (when a user id is
    given) the per-user cap must both allow `n`. On success
    both counters move; on refusal nothing moves. Never
    raises — on any internal error it returns True."""
    try:
        limit = _limit()
        if limit <= 0:
            return True
        day = _today()
        with _lock:
            used = _counts.get((model or "", day), 0)
            if used + n > limit:
                return False
            if user_id:
                per_user = _per_user_limit(model)
                if per_user > 0:
                    used_user = _per_user_counts.get(
                        (model or "", day, user_id), 0)
                    if used_user + n > per_user:
                        return False
            _counts[(model or "", day)] = used + n
            if user_id:
                _per_user_counts[(model or "", day, user_id)] = (
                    _per_user_counts.get((model or "", day, user_id), 0)
                    + n)
            return True
    except Exception:  # noqa: BLE001 - budget must never break voice
        return True


def try_consume(model: str, n: int = 1,
                user_id: str | None = None) -> bool:
    """Consume `n` Orpheus requests for `model` today.

    True when the budget allows them (and they are now counted);
    False when the day's cap is reached (nothing counted). Never
    raises — on any internal error it returns True (fail-open).

    With a user id, the per-user cap is checked first (in
    memory, against the last limit the RPC reported — or the
    env/default 20 when the RPC never reported one): a single
    heavy user cannot starve the rest, and a user already at
    their cap is refused without spending an RPC call (§98).
    A STALE cached limit never refuses — the RPC is asked
    instead and refreshes it — so a dashboard change is at
    most one cache TTL (5 minutes) late on the pre-check.
    The durable RPC is then the authority when Supabase is
    configured; any RPC failure falls back to the in-memory
    counter, and the fallback is counted as a fail-open site
    (C5). Without Supabase, the in-memory counter is the only
    enforcement."""
    try:
        limit = _limit()
        if limit <= 0:
            return True
        # Per-user cap first (in-memory, best effort): refuse
        # here without spending an RPC call, and without
        # touching the global counter.
        if user_id:
            cached = _cached_rpc_limit(model)
            if cached is not None and not cached[1]:
                # Stale dashboard value: do not refuse on it —
                # let the RPC below decide and refresh it.
                per_user = None
            else:
                per_user = _per_user_limit(model)
            if per_user is not None and per_user > 0:
                with _lock:
                    used_user = _per_user_counts.get(
                        (model or "", _today(), user_id), 0)
                if used_user + n > per_user:
                    # The user id itself is never logged.
                    logger.info(
                        "orpheus budget: per-user cap reached "
                        "model=%s", model,
                        extra={"event": "budget_per_user_cap",
                               "model": model})
                    return False
        if _rpc_config() is not None:
            try:
                allowed, _used, daily_limit = _rpc_consume(
                    model, n, user_id)
            except Exception as exc:  # noqa: BLE001 - fail open
                logger.info("orpheus budget: RPC failed (%s); "
                            "falling back to in-memory counter",
                            type(exc).__name__,
                            extra={"event": "budget_rpc_fallback",
                                   "model": model})
                _note_failopen("orpheus_budget_rpc")
                return _consume_memory(model, n, user_id)
            if user_id:
                _note_rpc_limit(model, daily_limit)
            if not allowed:
                logger.info("orpheus budget: durable cap reached "
                            "model=%s", model,
                            extra={"event": "budget_cap_reached",
                                   "model": model})
                return False
            # RPC allowed: mirror the spend locally so
            # remaining() stays meaningful on this instance.
            # (The local mirror can only under-count the RPC —
            # a cold start resets it — so it never refuses
            # early.)
            _consume_memory(model, n, user_id)
            return True
        return _consume_memory(model, n, user_id)
    except Exception:  # noqa: BLE001 - budget must never break voice
        _note_failopen("orpheus_budget")
        return True


def remaining(model: str, user_id: str | None = None) -> int:
    """Requests left for `model` today (0 when the cap is hit).

    With a user id and the RPC configured, the durable count
    is read (an n=0 call — it reports without incrementing)
    and the remainder is the tighter of the per-user limit
    the RPC applied and the in-memory global remainder; the
    RPC answer also refreshes the cached limit. Any RPC
    failure falls back to the in-memory remainder (fail-open,
    a lower bound). Without a user id, or without the RPC,
    the in-memory counts only: when the durable RPC is
    authoritative this is a lower bound (the local mirror
    misses other instances' spend), never an over-count."""
    try:
        limit = _limit()
        if user_id and _rpc_config() is not None:
            try:
                _allowed, used, daily_limit = _rpc_consume(
                    model, 0, user_id)
            except Exception:  # noqa: BLE001 - fall back below
                pass
            else:
                if daily_limit is not None:
                    _note_rpc_limit(model, daily_limit)
                    with _lock:
                        global_left = max(
                            0, limit - _counts.get(
                                (model or "", _today()), 0))
                    return min(max(0, daily_limit - used),
                               global_left)
        with _lock:
            left = max(
                0, limit - _counts.get((model or "", _today()), 0))
            if user_id:
                per_user = _per_user_limit(model)
                if per_user > 0:
                    left_user = max(
                        0, per_user - _per_user_counts.get(
                            (model or "", _today(), user_id), 0))
                    left = min(left, left_user)
            return left
    except Exception:  # noqa: BLE001 - fail-open
        return _limit()


def budget_exhausted_note(lang: str = "en") -> str:
    """Honest note for a caller that cannot use Orpheus today."""
    if lang == "ar":
        return ("تم استهلاك ميزانية الصوت اليوم (100 طلب يومياً "
                "لكل نموذج) — جرّب غداً.")
    return ("The voice budget for today is used up (100 requests "
            "per day per model) — please try again tomorrow.")


def reset_for_tests() -> None:
    """Clear all counts (tests only)."""
    with _lock:
        _counts.clear()
        _per_user_counts.clear()
        _rpc_per_user_limits.clear()
