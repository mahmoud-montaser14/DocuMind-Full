"""Shared low-level turn plumbing for the agent package.

Split out of agent.py in Phase 6 (2026-12-10) -- pure move,
no behavior change. See docs/refactor-20261209.md.
"""

from __future__ import annotations

import time
from .. import llm
import sys




def _live(name, default):
    """Live entry-module attribute if bound, else `default`.

    Tests patch names on the ENTRY module (``problem3_agent.agent``)
    -- ``agent._SAVER``, ``agent._CHECKPOINT_PATH`` -- and the
    helpers that run at import time (``_open_saver``,
    ``_build_graph``) cannot use a function-level ``from . import``
    (the entry attribute is not bound yet while it imports).
    ``_live`` reads the entry attribute when present and falls back
    to the module's own binding otherwise, so import-time calls use
    the default and later calls see the patch.
    """
    entry = sys.modules.get("problem3_agent.agent")
    if entry is not None:
        value = getattr(entry, name, _MISSING)
        if value is not _MISSING:
            return value
    return default


def _set_live(name, value):
    """Publish a rebuilt singleton back to the entry module, so
    ``agent._SAVER`` / ``agent._GRAPH`` stay true after
    ``clear_sessions`` rebuilds them."""
    entry = sys.modules.get("problem3_agent.agent")
    if entry is not None:
        setattr(entry, name, value)


_MISSING = object()

# §96 (P1-2): one total-turn deadline for the free node (~50 s
# from node entry): the search phase, the reasoning call, the
# rewrite/verification and the plain call all draw on it, so
# the SUM stays inside the ~60 s function timeout instead of
# each leg being bounded alone.
_FREE_TURN_BUDGET_S = 50.0

_FREE_TURN_MIN_TIMEOUT_S = 2.0



class _TurnTimeoutError(RuntimeError):
    """Raised when the turn's deadline is spent before an LLM
    call may start — the caller answers honestly ("the model
    did not answer in time") instead of letting the platform
    kill the request."""



def _chain_walk_timeout(cap: float,
                        deadline: float | None) -> float:
    """The per-provider timeout for one llm.chat chain walk
    that must fit inside an overall deadline (§98, N-13): the
    walk tries each provider in turn with the SAME timeout_s,
    so a flat cap multiplies by the chain length (a 15 s cap
    over 4 providers is a 60 s walk). Dividing the time left
    on the deadline by the chain length keeps the whole walk
    inside it. No deadline (or no configured chain — the test
    environment, where the chain is empty) keeps the plain
    cap. The floor is the 2 s minimum: a walk that cannot
    afford even that never starts (the caller checks the
    deadline first)."""
    if deadline is None:
        return cap
    try:
        n = max(1, len(llm.resolve_llm_chain()))
    except Exception:  # noqa: BLE001 - fall back to the plain cap
        n = 1
    remaining = deadline - time.monotonic()
    return max(_FREE_TURN_MIN_TIMEOUT_S,
               min(cap, remaining / n))
