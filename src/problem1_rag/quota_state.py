"""Shared quota state (§98: N-01/N-02, N-12).

One in-memory home for the counters the audit found missing or
scattered, so the platform worker's GET /quota route (main.py)
and the client quota display read the same numbers the call
sites record:

- Groq daily token estimate (N-01/N-02): Groq reports no live
  TPD meter to the app, so call sites record a character-count
  estimate (≈ chars/4 — the same rule the tokenizer uses for
  budgeting) of the prompt + reply of every LLM call they make.
  It is an ESTIMATE, labelled as such everywhere it surfaces:
  it under-counts (no system-prompt accounting beyond what the
  caller passes, no tool overhead) and it is per-process (a
  cold start or a second instance resets it). It exists so the
  app can warn BEFORE the 429s start, not as a billing meter.
  The day rolls over on UTC date, like Groq's own limits.
- Orpheus remaining (N-02): a read-only view over
  orpheus_budget.remaining() — the durable counter lives there
  (platform worker owns that file); this module only surfaces
  it for the quota route.
- Groq stickiness (N-12): after N consecutive Groq failures
  within a window, prefer NVIDIA first for subsequent calls
  until a success. The STATE lives here; the provider order
  lives in llm.py (platform worker), which reads
  prefer_nvidia_first(), and agent.py's _llm_json passes
  exclude=groq_provider_names(chain) when it is set. A total
  llm.chat failure counts as one Groq failure (the chain starts
  with Groq, so a total failure includes Groq failing); a call
  answered by a Groq provider counts as a Groq success and
  clears the streak. The window keeps a stale streak from
  pinning NVIDIA forever: failures older than the window do
  not count.

All state is in-process memory, guarded by one lock. Tests
reset it with reset_for_tests().
"""
from __future__ import annotations

import os
import threading
import time
from datetime import datetime, timezone

# --- Groq daily token estimate (N-01/N-02) -----------------------
# Groq's published TPD limit for the live key (2026-12-06
# live-read): 200,000 tokens/day. The estimate is chars/4.
GROQ_TPD_LIMIT = 200_000
_CHARS_PER_TOKEN = 4.0

_lock = threading.Lock()
_groq_tokens_used: dict[str, float] = {}
_groq_tokens_day: str | None = None


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _rollover_locked() -> None:
    global _groq_tokens_day
    today = _today()
    if _groq_tokens_day != today:
        _groq_tokens_day = today
        _groq_tokens_used.clear()


def record_groq_tokens_estimate(n: float) -> None:
    """Add `n` ESTIMATED tokens to today's Groq TPD counter.

    Call sites pass chars/4 of the prompt + reply they just
    sent/received (see record_llm_tokens_estimate). Negative
    or zero values are ignored. Never raises — quota
    accounting must never break a chat turn."""
    try:
        if not n or n <= 0:
            return
        with _lock:
            _rollover_locked()
            _groq_tokens_used["used"] = \
                _groq_tokens_used.get("used", 0.0) + float(n)
    except Exception:  # noqa: BLE001 - accounting never breaks chat
        return


def record_llm_tokens_estimate(prompt_chars: int,
                               reply_chars: int) -> None:
    """The chars/4 estimate for one LLM call: (prompt + reply
    characters) / 4. Both sides count — Groq's TPD limit
    covers input AND output tokens, and the live exhaustion
    (199,769/200,000 on 2026-12-07) was a total, not output
    only."""
    try:
        total = (max(0, int(prompt_chars or 0))
                 + max(0, int(reply_chars or 0)))
        if total:
            record_groq_tokens_estimate(total / _CHARS_PER_TOKEN)
    except Exception:  # noqa: BLE001 - accounting never breaks chat
        return


def get_groq_tpd_used() -> float:
    """Estimated Groq tokens used today (chars/4 estimate)."""
    with _lock:
        _rollover_locked()
        return _groq_tokens_used.get("used", 0.0)


def get_groq_tpd_remaining() -> float:
    """Estimated Groq tokens left today (limit minus estimate,
    floored at 0)."""
    return max(0.0, GROQ_TPD_LIMIT - get_groq_tpd_used())


def get_groq_tpd_fraction() -> float:
    """Estimated fraction of the daily Groq budget used (0-1)."""
    return min(1.0, get_groq_tpd_used() / GROQ_TPD_LIMIT)


# --- Orpheus remaining (N-02: read-only view) --------------------
_ORPHEUS_MODEL_AR = "canopylabs/orpheus-arabic-saudi"
_ORPHEUS_MODEL_EN = "canopylabs/orpheus-v1-english"


def _orpheus_model(env_var: str, default: str) -> str:
    return (os.environ.get(env_var) or "").strip() or default


def get_orpheus_remaining() -> dict:
    """{"ar": n, "en": n} — Orpheus requests left today per
    language model, from orpheus_budget.remaining(). Imported
    lazily: orpheus_budget is a sibling module, and this import
    must never fail the quota read (fail-open: -1 = unknown)."""
    try:
        from .orpheus_budget import remaining as _remaining
        return {
            "ar": _remaining(_orpheus_model(
                "ORPHEUS_MODEL_AR", _ORPHEUS_MODEL_AR)),
            "en": _remaining(_orpheus_model(
                "ORPHEUS_MODEL_EN", _ORPHEUS_MODEL_EN)),
        }
    except Exception:  # noqa: BLE001 - quota read never raises
        return {"ar": -1, "en": -1}


# --- Groq stickiness (N-12) --------------------------------------
# After this many consecutive Groq failures within the window,
# prefer NVIDIA first until a Groq success clears the streak.
GROQ_STICKY_FAILURES = 3
GROQ_STICKY_WINDOW_S = 600.0

_groq_failures: list[float] = []  # monotonic timestamps
_groq_down_since: float | None = None


def note_groq_failure() -> None:
    """One Groq failure (a total llm.chat failure, or a call
    that failed on a Groq provider). Failures older than the
    window are dropped, so only a recent streak trips the
    switch. Never raises."""
    try:
        now = time.monotonic()
        with _lock:
            _groq_failures[:] = [
                t for t in _groq_failures
                if now - t <= GROQ_STICKY_WINDOW_S]
            _groq_failures.append(now)
            global _groq_down_since
            if (len(_groq_failures) >= GROQ_STICKY_FAILURES
                    and _groq_down_since is None):
                _groq_down_since = now
    except Exception:  # noqa: BLE001 - accounting never breaks chat
        return


def note_groq_success() -> None:
    """A call answered by a Groq provider: the streak clears
    and NVIDIA-first ends. Never raises."""
    try:
        with _lock:
            _groq_failures.clear()
            global _groq_down_since
            _groq_down_since = None
    except Exception:  # noqa: BLE001 - accounting never breaks chat
        return


def prefer_nvidia_first() -> bool:
    """True when Groq has failed GROQ_STICKY_FAILURES times
    in a row inside the window and no Groq success has cleared
    it since — the caller should try NVIDIA before Groq."""
    global _groq_down_since
    with _lock:
        if _groq_down_since is None:
            return False
        # A stale down-flag (older than the window, no fresh
        # failure) expires on its own: Groq gets another
        # chance instead of being pinned off forever.
        if (time.monotonic() - _groq_down_since
                > GROQ_STICKY_WINDOW_S):
            _groq_failures.clear()
            _groq_down_since = None
            return False
        return True


def groq_provider_names(chain: list[dict]) -> set[str]:
    """Names of the Groq entries in an llm provider chain
    (base_url on api.groq.com) — the set agent.py passes as
    exclude= when prefer_nvidia_first() is True. The primary
    is Groq only when its base_url says so, so a non-Groq
    primary is never excluded by mistake."""
    names = set()
    for entry in chain or []:
        url = (entry or {}).get("base_url") or ""
        if "groq.com" in url:
            name = (entry or {}).get("name")
            if name:
                names.add(name)
    return names


def reset_for_tests() -> None:
    """Clear all counters (tests only)."""
    global _groq_tokens_day, _groq_down_since
    with _lock:
        _groq_tokens_used.clear()
        _groq_tokens_day = None
        _groq_failures.clear()
        _groq_down_since = None
