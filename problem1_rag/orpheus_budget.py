"""Orpheus per-day request budget (§96, P1-9).

The Orpheus models allow 100 requests/day per model (live-read
from the Groq console limits page 2026-12-06). Nothing enforced
that server-side: a handful of audio overviews (up to ~15
requests each) or a looped /tts caller could exhaust the day's
budget for every user, and later voice replies would fail with
an honest but avoidable error.

This module is the in-memory enforcement: a per-model,
per-UTC-day counter with a safety margin (80 of 100 — the
last 20 stay spare for in-flight work and clock skew). Callers
consume one unit per Orpheus request BEFORE sending it
(overview chunks as well as /tts calls); once the cap is
reached they refuse new Orpheus work with an honest "voice
budget used up today" note and fall back to gTTS. The counter
is fail-open: any error inside it means "allow" — a budget
bug must never silence voice.

Durability limit, stated honestly: this is per-process
memory, so a multi-instance deployment counts per instance
and a cold start resets the count (under-counting is safe —
it can only spend budget early, never refuse early). The
durable follow-up is the Supabase counter table in
supabase_schema_96_orpheus_budget.sql (written, not run —
migrations are applied by hand); until it lands, this is
the enforcement that exists.
"""
from __future__ import annotations

import os
import threading
from datetime import datetime, timezone

# Safety margin under the 100/day per-model cap. Env-overridable
# for tests (0 disables the budget entirely).
ORPHEUS_DAILY_LIMIT = 100
ORPHEUS_DAILY_SAFETY_MARGIN = 20


def _limit() -> int:
    raw = os.environ.get("DOCUMIND_ORPHEUS_DAILY_LIMIT", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return ORPHEUS_DAILY_LIMIT - ORPHEUS_DAILY_SAFETY_MARGIN


_lock = threading.Lock()
_counts: dict[tuple[str, str], int] = {}


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def try_consume(model: str, n: int = 1) -> bool:
    """Consume `n` Orpheus requests for `model` today.

    True when the budget allows them (and they are now counted);
    False when the day's cap is reached (nothing counted). Never
    raises — on any internal error it returns True (fail-open)."""
    try:
        limit = _limit()
        if limit <= 0:
            return True
        key = (model or "", _today())
        with _lock:
            used = _counts.get(key, 0)
            if used + n > limit:
                return False
            _counts[key] = used + n
            return True
    except Exception:  # noqa: BLE001 - budget must never break voice
        return True


def remaining(model: str) -> int:
    """Requests left for `model` today (0 when the cap is hit)."""
    try:
        limit = _limit()
        with _lock:
            return max(0, limit - _counts.get((model or "", _today()), 0))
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
