"""One bounded LLM call (§98: N-30).

The deadline/timeout logic used to be re-implemented in every
generator (Studio, audio-overview, research, overview, the
RAG generation path): each with its own timeout_s / max_attempts
and its own idea of what the remaining budget was. This helper
is the single place that turns an overall budget into one LLM
call:

- exactly one attempt (max_attempts=1) and no throttle spacing
  (min_interval=0.0) — intra-request calls must not pay the 7 s
  per-call throttle;
- timeout_s is the time left on the caller's deadline, capped
  at `budget_s` and floored at 2 s; past the deadline the call
  never starts (BoundedCallTimeout) instead of the platform
  killing the request;
- the reply's chars/4 estimate is recorded in quota_state
  (N-01/N-02), and the outcome is recorded for Groq stickiness
  (N-12): a reply from a Groq provider clears the streak, a
  total failure counts one Groq failure. The provider is read
  from the llm module's last_provider_name() when it has one;
  a module without it simply does not record stickiness.

Callers pass their own llm module (problem1_rag.llm for the
RAG-side generators, problem3_agent.llm for the agent side)
so this helper stays free of import cycles: it imports
nothing from either problem at module level.

The three generators the audit named (Studio, audio-overview,
research) plus the notebook overview call through here, except
the audio-overview script (audio_overview.py is not owned by
this worker — see section98-rag.md); the RAG generation path
in app.py keeps its own deadline math (it predates this helper
and its retry logic is intertwined with the abstention
handling) — see N-30 in section98-rag.md.
"""
from __future__ import annotations

import time

from .quota_state import (note_groq_failure, note_groq_success,
                          record_llm_tokens_estimate)

_MIN_TIMEOUT_S = 2.0


class BoundedCallTimeout(RuntimeError):
    """The caller's deadline was already spent — the call never
    started. Callers answer honestly instead of letting the
    platform kill the request."""


def _prompt_chars(messages) -> int:
    total = 0
    for m in messages or []:
        try:
            total += len(m.get("content") or "")
        except Exception:  # noqa: BLE001 - estimate only
            continue
    return total


def _last_provider_is_groq(llm_module) -> bool | None:
    """True when the llm module's last successful provider was
    Groq, False when it was another provider, None when the
    module cannot say (no last_provider_name, or no call yet).
    Groq providers are the ones whose name starts with
    "primary" on a Groq base URL — the name alone is not
    enough (a non-Groq primary is also called "primary"), so
    the chain is consulted when available."""
    try:
        name = llm_module.last_provider_name()
    except Exception:  # noqa: BLE001 - estimate only
        return None
    if not name:
        return None
    if name == "groq-120b":
        return True
    if name == "primary":
        try:
            chain = llm_module.resolve_llm_chain()
            primary = next(
                (p for p in chain if p.get("name") == "primary"),
                None)
            if primary is not None:
                return "groq.com" in (primary.get("base_url") or "")
        except Exception:  # noqa: BLE001 - estimate only
            return None
        return None
    return False


def bounded_llm_call(llm_module, messages, budget_s: float,
                     deadline: float | None = None,
                     temperature: float = 0.0,
                     max_tokens: int | None = None,
                     **kwargs) -> str:
    """One bounded LLM call through `llm_module.chat`.

    `budget_s` is the cap for this call; `deadline` (monotonic)
    is the caller's overall deadline when there is one — the
    timeout is the time left on it, capped at `budget_s`,
    never below 2 s. Past the deadline raises
    BoundedCallTimeout without calling the model. Any other
    failure propagates (the caller decides the honest
    fallback). Extra kwargs pass through to llm.chat.
    """
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= _MIN_TIMEOUT_S:
            raise BoundedCallTimeout(
                "deadline spent before the LLM call")
        timeout_s = min(float(budget_s), remaining)
    else:
        timeout_s = float(budget_s)
    timeout_s = max(_MIN_TIMEOUT_S, timeout_s)
    prompt_chars = _prompt_chars(messages)
    call_kwargs = {"temperature": temperature,
                   "timeout_s": timeout_s, "max_attempts": 1,
                   "min_interval": 0.0}
    # §98: max_tokens=None means "no cap" (free reply length)
    # and is passed by OMISSION, not as an explicit None —
    # the notebook generators' contract is that the key is
    # absent, and a stub that records kwargs must see the same
    # shape the old direct calls sent.
    if max_tokens is not None:
        call_kwargs["max_tokens"] = max_tokens
    call_kwargs.update(kwargs)
    try:
        reply = llm_module.chat(messages, **call_kwargs)
    except Exception:
        # A total failure: the chain starts with Groq, so a
        # failure that exhausted it includes Groq failing.
        # (N-12: one streak entry per failed call.)
        note_groq_failure()
        raise
    record_llm_tokens_estimate(prompt_chars, len(reply or ""))
    groq = _last_provider_is_groq(llm_module)
    if groq is True:
        note_groq_success()
    return reply
