"""One shared LLM-JSON helper (Phase 1).

``agent._llm_json`` and ``free_router._llm_json`` were two
copies of the same shape — build the "JSON only" messages,
try twice, strip markdown fences, ``json.loads``, require a
dict, raise ``RuntimeError`` after one retry — and the free
router copy's docstring admitted the circular-import excuse
("agent.py imports this module, so importing the helper back
would be circular"). The helper lives here: this module
imports stdlib only — never ``agent`` / ``free_router`` /
``llm`` — so both callers import it with no cycle. Each
caller keeps its own thin ``_llm_json`` with its exact old
signature; the per-attempt call (which model, which timeout,
which throttle, which exclusions) stays in the caller,
passed in as ``attempt_fn``.
"""
from __future__ import annotations

import json
import re

_JSON_SYSTEM_PROMPT = ("Answer with valid JSON only. No markdown fences, "
                       "no extra text. Temperature 0.")


def llm_json_messages(prompt: str) -> list[dict]:
    """The "JSON only" messages both callers build."""
    return [
        {"role": "system", "content": _JSON_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]


def parse_llm_json(raw: str) -> dict:
    """Strip markdown fences and parse; requires a JSON object.
    Raises ValueError on invalid JSON or a non-object."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("LLM returned JSON that is not an object")
    return data


def run_llm_json(prompt: str, attempt_fn, *, on_failure=None,
                 fatal_exceptions=()) -> dict:
    """One LLM call returning parsed JSON; retry once on any
    failure or invalid JSON, then raise RuntimeError (the
    caller keeps its keyword result / falls back to the
    template). ``attempt_fn(attempt, messages)`` performs ONE
    attempt (attempt 1 or 2) and returns the raw reply string.
    Exceptions in ``fatal_exceptions`` (e.g. the agent's
    turn-deadline error) propagate at once — never retried,
    never wrapped. ``on_failure`` (if given) runs once before
    the final raise, so the caller can record the failure."""
    messages = llm_json_messages(prompt)
    last_exc: Exception | None = None
    for attempt in (1, 2):
        try:
            raw = attempt_fn(attempt, messages)
            return parse_llm_json(raw)
        except fatal_exceptions:
            raise
        except Exception as exc:  # noqa: BLE001 - retry once, then raise
            last_exc = exc
            if attempt == 1:
                continue
    if on_failure is not None:
        on_failure()
    raise RuntimeError(f"LLM JSON failed after 1 retry: {last_exc}")
