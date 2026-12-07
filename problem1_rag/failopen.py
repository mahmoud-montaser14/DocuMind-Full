"""Fail-open visibility (§98: N-34).

The audit counted five fail-open sites that hide outages from
both the developer and the user: auth fail-open to anonymous,
"supabase sync failed (fail-open)", tutor restore/persist
fail-open, the Orpheus budget fail-open, and the notebook
overview failure. Each site keeps its fail-open behaviour —
a sync or auth failure must never turn an answerable question
into a 500 — but it now leaves a trace here: one counter per
site, plus a log line at the site itself.

The platform worker exposes the counts in GET /health (it
owns main.py); the client worker renders the user-facing
staleness note from the per-response `stale_context` flag
(app.py / agent.py), not from these counters.

Counts are in-process memory, guarded by one lock. Tests
reset them with reset_for_tests().
"""
from __future__ import annotations

import threading

_lock = threading.Lock()
_counts: dict[str, int] = {}

# The known fail-open sites. A site outside this list still
# counts (get_counts reports it) — the list only documents
# where the calls live, so a new site is found by grep, not
# by guessing.
KNOWN_SITES = (
    "supabase_sync",   # problem1_rag/app.py _sync_supabase
    "auth",            # problem3_agent/app.py /agent/chat token check
    "tutor_restore",   # problem3_agent/agent.py restore read
    "tutor_persist",   # problem3_agent/agent.py persist write
    "overview",        # problem1_rag/notebooks.py overview summary
    "orpheus_budget",  # problem1_rag/orpheus_budget.py (platform)
)


def note_failopen(site: str) -> None:
    """Record one fail-open event at `site`. Never raises —
    the counter must never break the fallback it observes."""
    try:
        with _lock:
            _counts[site] = _counts.get(site, 0) + 1
    except Exception:  # noqa: BLE001 - counting never breaks chat
        return


def get_counts() -> dict:
    """A copy of {site: count} for every site seen so far."""
    with _lock:
        return dict(_counts)


def reset_for_tests() -> None:
    """Clear all counters (tests only)."""
    with _lock:
        _counts.clear()
