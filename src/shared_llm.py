"""Shared LLM client core (§98, N-27).

The five problem copies of llm.py (2,644 lines, all md5
different) duplicated this machinery: provider failover,
OTPM handling, per-provider retries/backoff, the prompt-size
guard and the 7 s throttle. This module is the ONE copy.
Each problem's llm.py keeps only what genuinely differs:

- its resolve_llm_config() (return type differs per copy:
  dict-or-None, dataclass-or-None, always-dict), and
- its per-copy constants (default model, base URLs with or
  without a trailing slash, placeholder sets), and
- p3-only extras (chat_with_reasoning, guard_score), which
  are built on the shared primitives here.

Import path: ``shared_llm`` lives at the repo root. Every
problem runner already puts the repo root on sys.path
(run.py does so explicitly); each llm.py also bootstraps
it (see the import block there), so the module resolves
from the repo root and from inside a problem folder. The
repo is one submission — the problems are not copied out
alone.

Behaviour contract (do not change): same providers, same
order, same fallbacks. The differences between the copies
are parameters, not code paths:

- otp_mode="failover" (p1, p3): an OTPM 429 fails over
  IMMEDIATELY to the next provider (§88); a plain 429 gets
  one short wait (Retry-After, capped at 10 s), then fails
  over. otp_mode="legacy" (p2, p4, p5): no OTPM detection;
  a 429 waits 10 s / 20 s across the two attempts.
- throttle_mode="first_gated" (p1): throttle on the first
  attempt only, and only when the caller asks; "first" (p3):
  throttle on the first attempt only; "every" (p2, p4, p5):
  throttle before every attempt (retries included).
- Per-copy throttle spacing (first provider only vs every
  provider after a failure) is decided by the caller's
  min_interval_for / call_kwargs_for hooks in run_chain —
  the shared loop never guesses.

State: the throttle clock and the last-provider name live
in each llm.py module's own globals (tests set
llm._last_call_at directly and patch llm._throttle); the
shared functions take the clock as an argument and the
throttle as a callable, so no state is shared between the
copies. The only shared mutable state is none.

Phase 1 (refactor): the per-copy adapter logic — chain
building per copy, the provider call with the per-copy
retry/throttle modes, the chain walk with the per-copy
hooks — lives in LLMClient below; each problem llm.py is a
thin adapter over it (its own resolve_llm_config, its own
constants, p3-only extras). The adapters keep module-level
functions with their exact old signatures; the dynamic
lookups (throttle_fn, call_fn, guard_fn) are resolved by
the ADAPTER at call time from its own module globals, so
tests that patch llm._throttle / llm._call_provider /
llm.chat keep working.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from collections.abc import Callable
from pathlib import Path

import httpx

# --- constants (one copy of each) ---------------------------------------
TIMEOUT_S = 30.0
MAX_RETRIES = 2
# Minimum seconds between LLM calls. The golden set + invoice run fire
# ~20 calls in a burst, and Gemini's free tier rate-limits that (429);
# retries only amplify the burst. 7 s spacing keeps the sustained rate
# under ~8 calls/minute.
MIN_INTERVAL_S = 7.0
# Prompt-size guard (decision 66-fix): 90,000 chars stays far under
# the 131k context, leaving room for an uncapped completion.
PROMPT_CHAR_BUDGET = 90_000
_TRUNCATION_MARKER = "[...truncated...]\n"

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GEMINI_DEFAULT_MODEL = "gemini-3.5-flash-lite"
OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_DEFAULT_MODEL = "gpt-4o-mini"
# Text-LLM failover chain (decision 66). NVIDIA's default model is
# the small Nemotron reasoning model: the larger Mistral Large 4
# reasons so long that a normal question exceeds the 30 s call
# timeout (measured live 2026-12-04: trivial prompt 21 s, realistic
# prompt >120 s with no reply), while Nemotron answers the same
# question in ~2 s. NVIDIA_MODEL overrides it.
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_DEFAULT_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
# Gemini chain entry: hardcoded — there is no GEMINI_TEXT_MODEL knob
# anywhere in the codebase. LLM_MODEL is NOT reused here: in
# production it names the Groq model, which Gemini would reject.
GEMINI_CHAIN_MODEL = "gemini-3.5-flash-lite"

# Groq multi-model split (§86). Env knobs override the model ids;
# an empty value disables that entry.
GROQ_UTILITY_MODEL_DEFAULT = "allam-2-7b"
GROQ_FAILOVER_MODEL_DEFAULT = "openai/gpt-oss-120b"
GROQ_GUARD_MODEL_DEFAULT = "meta-llama/llama-prompt-guard-2-86m"
GROQ_FAILOVER_NAME = "groq-120b"
# Hidden Qwen output-tokens-per-minute cap (measured 2026-12-06).
# §88: kept only as documentation of the measured cap — the
# engine no longer waits it out (see OTPMExhausted): waiting
# 60 s inside a request that must fit the function timeout is
# what turned an OTPM 429 into a 3-5 min reply.
OTPM_MIN_WAIT_S = 60.0
OTPM_MAX_WAIT_S = 65.0
# A plain (non-OTPM) 429 gets at most this one short wait before
# the provider is abandoned for the next one (§88).
MAX_429_WAIT_S = 10.0
# Minimum per-attempt timeout inside a deadline-bounded chain
# walk (§100, N-13): the same 2 s floor as
# problem3_agent.agent._chain_walk_timeout — a walk that cannot
# afford even that never starts (the caller checks the deadline
# first).
CHAIN_WALK_MIN_TIMEOUT_S = 2.0


class OTPMExhausted(RuntimeError):
    """An OTPM 429 from one provider: the per-minute output-token
    cap is hit, and the right move is immediate failover to the
    next provider — never a 60-65 s wait inside this request
    (§88). run_chain() catches it per provider and moves on."""


# --- env helpers ------------------------------------------------------------


def clean_env(name: str) -> str:
    """One env var, stripped; empty when unset or blank."""
    return (os.environ.get(name) or "").strip()


def clean_key(name: str, placeholders) -> str:
    """One API-key env var: stripped, and empty when unset, blank,
    or a placeholder from .env.example."""
    value = clean_env(name)
    if not value or value in placeholders:
        return ""
    return value


# --- throttle ---------------------------------------------------------------


def throttle(last_call_at: float,
             min_interval: float | None = None,
             sleep=None) -> float:
    """Space LLM calls by `min_interval` (default MIN_INTERVAL_S)
    after `last_call_at`; returns the new clock value. Pure:
    the caller owns the clock (each llm.py keeps its own
    module-global _last_call_at). `sleep` defaults to
    time.sleep resolved at CALL time (not bound at import),
    so tests that patch time.sleep still neutralise waits."""
    interval = MIN_INTERVAL_S if min_interval is None else min_interval
    wait = interval - (time.monotonic() - last_call_at)
    if wait > 0:
        (sleep if sleep is not None else time.sleep)(wait)
    return time.monotonic()


# Per-(provider, model) throttle clocks (§perf, streaming round):
# the same MIN_INTERVAL_S spacing as throttle(), but keyed by
# (provider name, model) instead of the process-global last
# call. Two different models never wait on each other; a
# same-model repeat still spaces. Tests clear this dict.
_per_model_last_call_at: dict[tuple[str, str], float] = {}


def throttle_per_model(provider_name: str, model: str,
                       min_interval: float | None = None,
                       sleep=None) -> float:
    """The per-model form of throttle(): wait out the spacing
    since the last call to THIS (provider, model) pair and
    record the new clock value for it. Other pairs are
    untouched — a tutor turn that just called Qwen does not
    delay a call to the utility model, and vice versa."""
    key = (provider_name or "", model or "")
    last = _per_model_last_call_at.get(key, 0.0)
    _per_model_last_call_at[key] = throttle(last, min_interval,
                                            sleep=sleep)
    return _per_model_last_call_at[key]


# --- Groq helpers -----------------------------------------------------------


def is_groq_url(base_url: str | None) -> bool:
    """True when the endpoint is Groq (its base_url contains
    groq.com). The test fake https://groq.example.com/v1 does
    NOT contain groq.com, so tests keep the old chain."""
    return "groq.com" in (base_url or "")


def groq_model(env_name: str, default: str) -> str:
    """One Groq model id, env-overridable. Unset means the
    default; set-but-empty DISABLES that entry (an empty
    GROQ_FAILOVER_MODEL removes the failover, it does not
    silently fall back to the default)."""
    raw = os.environ.get(env_name)
    if raw is None:
        return default
    return raw.strip()


def groq_failover_entry(primary: dict) -> dict | None:
    """The Groq-side failover entry (openai/gpt-oss-120b) for a
    Groq primary: same endpoint and key, second model — +1K
    req/day, tried after Qwen and before NVIDIA/Gemini. None
    when the primary is not Groq, the model id is disabled
    (empty GROQ_FAILOVER_MODEL), or the primary already IS the
    failover model. Added directly to the chain, not via _add:
    _add dedupes on (base_url, api_key), which the failover
    shares with the primary."""
    model = groq_model("GROQ_FAILOVER_MODEL",
                       GROQ_FAILOVER_MODEL_DEFAULT)
    if not model or not is_groq_url(primary.get("base_url")):
        return None
    if model == primary.get("model"):
        return None
    return {"name": GROQ_FAILOVER_NAME,
            "base_url": primary["base_url"].rstrip("/"),
            "model": model, "api_key": primary["api_key"]}


# --- chain ------------------------------------------------------------------


def build_chain(primary: dict | None, *,
                include_groq_failover: bool,
                placeholders) -> list[dict]:
    """Ordered text-LLM failover chain (decision 66).

    [0] is the primary (the caller's resolve_llm_config,
    normalised to a dict); then, for Groq primaries only, the
    Groq failover (gpt-oss-120b); then NVIDIA, Gemini, OpenAI
    — each only when its key is set and not a placeholder. An
    entry duplicating an earlier (base_url, api_key) pair is
    skipped, so a primary that already IS Gemini or OpenAI is
    not tried twice. Returns [] when no key is set at all.
    `primary` may carry api_key None (p3's always-dict
    resolver) — it is skipped, never dereferenced."""
    chain: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def _add(name: str, base_url: str, model: str, api_key: str) -> None:
        if not api_key:
            return
        key = (base_url.rstrip("/"), api_key)
        if key in seen:
            return
        seen.add(key)
        chain.append({"name": name, "base_url": base_url.rstrip("/"),
                      "model": model, "api_key": api_key})

    if primary is not None and primary.get("api_key"):
        _add("primary", primary["base_url"], primary["model"],
             primary["api_key"])
        if include_groq_failover:
            failover = groq_failover_entry(primary)
            if failover is not None:
                chain.append(failover)
    _add("nvidia", NVIDIA_BASE_URL,
         clean_env("NVIDIA_MODEL") or NVIDIA_DEFAULT_MODEL,
         clean_key("NVIDIA_API_KEY", placeholders))
    _add("gemini", GEMINI_BASE_URL, GEMINI_CHAIN_MODEL,
         clean_key("GEMINI_API_KEY", placeholders))
    _add("openai", OPENAI_BASE_URL, OPENAI_DEFAULT_MODEL,
         clean_key("OPENAI_API_KEY", placeholders))
    return chain


# --- prompt-size guard --------------------------------------------------------


def guard_prompt_size(messages: list[dict], logger) -> list[dict]:
    """Cap the total prompt at PROMPT_CHAR_BUDGET chars.

    Drops the oldest non-system, non-final messages first (stale
    history turns), then truncates the longest remaining message,
    keeping its tail so a question at the end survives. The
    returned list never exceeds the budget. The input list is not
    mutated. Logs a warning with before/after sizes when anything
    was cut.
    """
    def _size(msgs: list[dict]) -> int:
        return sum(len(str(m.get("content") or "")) for m in msgs)

    total = _size(messages)
    if total <= PROMPT_CHAR_BUDGET:
        return messages
    guarded = [dict(m) for m in messages]
    dropped = 0
    # Drop the oldest droppable messages — never the system message
    # and never the final message — until under budget or none left.
    while _size(guarded) > PROMPT_CHAR_BUDGET and len(guarded) > 2:
        idx = next((i for i, m in enumerate(guarded)
                    if m.get("role") != "system" and i < len(guarded) - 1),
                   None)
        if idx is None:
            break
        del guarded[idx]
        dropped += 1
    # Still over: truncate the longest message, keeping its tail.
    # Each pass strictly shrinks the total (or drops the message
    # when it is already shorter than the marker), so this ends.
    while _size(guarded) > PROMPT_CHAR_BUDGET and guarded:
        before = _size(guarded)
        longest = max(range(len(guarded)),
                      key=lambda i: len(str(guarded[i].get("content") or "")))
        content = str(guarded[longest].get("content") or "")
        excess = before - PROMPT_CHAR_BUDGET
        keep = max(0, len(content) - excess - len(_TRUNCATION_MARKER))
        guarded[longest] = dict(guarded[longest])
        guarded[longest]["content"] = (
            _TRUNCATION_MARKER + content[len(content) - keep:]
            if keep else _TRUNCATION_MARKER)
        if _size(guarded) >= before:
            if len(guarded) <= 1:
                break
            del guarded[longest]
    after = _size(guarded)
    logger.warning("Prompt exceeded %d chars (%d); dropped %d message(s), "
                   "truncated to %d chars",
                   PROMPT_CHAR_BUDGET, total, dropped, after)
    return guarded


# --- provider call ------------------------------------------------------------

_RETRY_AGAIN_RE = re.compile(r"try again in ([\d.]+)\s*s",
                              re.IGNORECASE)


def retry_after_seconds(exc: Exception) -> float | None:
    """Seconds the provider asked to wait, from the Retry-After
    header or a "try again in Xs" phrase in the response body /
    error text; None when the provider said nothing usable."""
    resp = getattr(exc, "response", None)
    if resp is not None:
        headers = getattr(resp, "headers", None) or {}
        raw = None
        try:
            raw = headers.get("retry-after")
        except Exception:  # noqa: BLE001 - header read is best-effort
            raw = None
        if raw:
            try:
                return float(str(raw).strip())
            except ValueError:
                pass
        try:
            body = resp.text or ""
        except Exception:  # noqa: BLE001 - body is best-effort only
            body = ""
        match = _RETRY_AGAIN_RE.search(body)
        if match:
            return float(match.group(1))
    match = _RETRY_AGAIN_RE.search(str(exc))
    return float(match.group(1)) if match else None


def is_otpm_error(exc: Exception) -> bool:
    """True when a 429 is the hidden output-tokens-per-minute
    cap (the body names OTPM / output tokens per minute)."""
    text = str(exc)
    resp = getattr(exc, "response", None)
    if resp is not None:
        try:
            text = (resp.text or "") + " " + text
        except Exception:  # noqa: BLE001 - body is best-effort only
            pass
    lowered = text.lower()
    return "otpm" in lowered or "output tokens per minute" in lowered


def payload(provider: dict, messages: list[dict],
            temperature: float, max_tokens: int | None) -> dict:
    """Chat-completions payload. max_tokens is included only when
    the caller passed one — None leaves the reply length to the
    provider (free reply length)."""
    body = {
        "model": provider["model"],
        "messages": messages,
        "temperature": temperature,
    }
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    return body


def is_transient_llm_error(exc: Exception) -> bool:
    """True when a provider failure is worth ONE bounded retry
    of the same provider: a 429 (rate limit), a 5xx, or a
    timeout. Deterministic failures (400 / 401 / 403 / 404,
    empty reply, bad JSON) are NOT transient — retrying them
    can only fail the same way. An OTPM 429 is NOT transient
    either: the per-minute output-token window is 60 s, so a
    retry inside this request cannot succeed — §88 fails it
    over at once instead (OTPMExhausted). The check works on
    the raw httpx error AND on call_provider's wrapper
    (RuntimeError("LLM call failed after N attempts: ...")),
    which is what the non-streaming reasoning attempt raises."""
    if isinstance(exc, OTPMExhausted) or is_otpm_error(exc):
        return False
    if isinstance(exc, httpx.TimeoutException):
        return True
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    if status in (429, 500, 502, 503, 504):
        return True
    text = str(exc).lower()
    if re.search(r"(?<!\d)(429|500|502|503|504)(?!\d)", text):
        return True
    return any(phrase in text for phrase in (
        "timed out", "timeout", "temporarily unavailable",
        "service unavailable", "bad gateway", "gateway timeout"))


def parse_sse_line(line: str) -> tuple[str | None, str | None,
                                       str | None]:
    """Parse one SSE text line from an OpenAI-compatible chat
    stream (Groq / NVIDIA / Gemini / OpenAI all speak this
    shape: `data: {json}` frames, `[DONE]` terminator).

    Returns (kind, content, reasoning): ("delta", content,
    reasoning-or-None) for a reply-text delta, ("reasoning",
    None, reasoning) for a reasoning_content / reasoning delta
    (a reasoning model's thinking — captured, never shown as
    reply text), ("done", None, None) for the [DONE]
    terminator, (None, None, None) for blank lines, non-data
    lines, usage-only final chunks (empty choices), content
    None, and malformed JSON. A bad line is skipped, never
    raises — one corrupt frame must not kill the stream.

    Stage B: a single delta may carry BOTH content and
    reasoning_content (a reasoning model interleaving its
    thinking with its answer). The old shape returned only
    the content and silently dropped the reasoning — the turn
    then reported `no_thinking` with a real answer even though
    the reasoning model had reasoned. Both fields are returned
    now; callers accumulate the reasoning alongside the
    content and never drop it."""
    if not isinstance(line, str):
        return None, None, None
    stripped = line.strip()
    if not stripped.startswith("data:"):
        return None, None, None
    data = stripped[len("data:"):].strip()
    if data == "[DONE]":
        return "done", None, None
    if not data:
        return None, None, None
    try:
        obj = json.loads(data)
    except Exception:  # noqa: BLE001 - malformed frame: skip it
        return None, None, None
    if not isinstance(obj, dict):
        return None, None, None
    choices = obj.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return None, None, None
    delta = choices[0].get("delta") or {}
    if not isinstance(delta, dict):
        return None, None, None
    content = delta.get("content")
    content = content if isinstance(content, str) and content else None
    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
    reasoning = (reasoning if isinstance(reasoning, str) and reasoning
                 else None)
    if content is not None:
        return "delta", content, reasoning
    if reasoning is not None:
        return "reasoning", None, reasoning
    return None, None, None


def stream_provider(provider: dict, messages: list[dict],
                    temperature: float, max_tokens: int | None,
                    *, timeout_s: float | None = None,
                    on_token: Callable[[str], None] | None = None,
                    capture_reasoning: bool = False,
                    logger=None):
    """Stream ONE provider's reply via httpx.stream
    (OpenAI-compatible SSE, `stream: true` in the payload).

    Each content delta is passed to `on_token` in arrival
    order as it arrives; the full text is accumulated and
    returned — or (content, reasoning-or-None) when
    capture_reasoning is True (reasoning deltas are captured
    like call_provider's reasoning_content, never emitted to
    on_token). Raises on HTTP error / empty reply, like
    call_provider (an OTPM 429 raises OTPMExhausted so the
    chain fails over at once); a caller that already emitted
    deltas must NOT retry this provider — the next provider
    streams its own full reply and the emitted deltas stay
    emitted (see run_chain). max_tokens=None sends no cap,
    so the reply length is the provider's default (free reply
    length — Mahmoud's standing rule: no output cap on
    free-text chat replies). `timeout_s` is the per-read
    timeout (a steady token flow never trips it); the default
    is TIMEOUT_S."""
    timeout = TIMEOUT_S if timeout_s is None else timeout_s
    body = payload(provider, messages, temperature, max_tokens)
    body["stream"] = True
    parts: list[str] = []
    reasoning_parts: list[str] = []
    try:
        with httpx.stream(
                "POST", f"{provider['base_url']}/chat/completions",
                headers={"Authorization":
                         f"Bearer {provider['api_key']}"},
                json=body, timeout=timeout) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                kind, text, reasoning = parse_sse_line(line)
                if kind == "done":
                    break
                # Stage B: a delta may carry reasoning alongside
                # its content — accumulate it whenever it is
                # present, on delta lines as well as reasoning
                # lines, and never let the content win silently.
                if reasoning:
                    reasoning_parts.append(reasoning)
                if kind == "delta" and text:
                    parts.append(text)
                    if on_token is not None:
                        on_token(text)
    except OTPMExhausted:
        raise
    except Exception as exc:
        if is_otpm_error(exc):
            raise OTPMExhausted(
                f"provider {provider['name']} hit its "
                f"output-tokens-per-minute cap: {exc}") from exc
        raise
    content = "".join(parts)
    if not content.strip():
        raise RuntimeError("LLM returned an empty reply")
    if capture_reasoning:
        reasoning = "".join(reasoning_parts).strip() or None
        return content, reasoning
    return content


def call_provider(provider: dict, messages: list[dict],
                  temperature: float, max_tokens: int | None,
                  *, timeout_s: float | None = None,
                  max_attempts: int | None = None,
                  throttle_fn=None, min_interval: float | None = None,
                  throttle: bool = True,
                  throttle_mode: str = "first_gated",
                  otp_mode: str = "failover",
                  capture_reasoning: bool = False,
                  per_model_throttle: bool = False,
                  max_429_wait_s: float | None = None,
                  logger=None, sleep=None):
    """One provider, with the existing bounded retries. Returns
    the reply content — or (content, reasoning_content-or-None)
    when capture_reasoning is True (reasoning models return
    their thinking in a separate `reasoning_content` /
    `reasoning` field; it is captured here instead of being
    dropped). Raises on failure. A None/blank reply counts as
    failure (the chain moves on) instead of returning None to
    a caller that expects a string. max_tokens=None sends no
    cap, so the reply length is the provider's default (free
    reply length); callers whose output must stay short pass a
    value. `timeout_s` overrides the per-attempt HTTP timeout
    and `max_attempts` the retry count (both default to the
    module constants): bounded callers pass a short timeout
    and a single attempt instead of the default 3 x 30 s.

    throttle_mode: "first_gated" (p1 — throttle on the first
    attempt only, when `throttle` is True), "first" (p3 —
    throttle on the first attempt only), "every" (p2/p4/p5 —
    throttle before every attempt, retries included).
    `throttle_fn` is the caller's _throttle (looked up in the
    caller's module, so tests that patch llm._throttle still
    neutralise the wait); `min_interval` overrides the 7 s
    spacing for this call (0.0 skips it).

    otp_mode="failover" (§88): an OTPM 429 raises
    OTPMExhausted at once — no sleep, no retry on this
    provider — so run_chain() moves to the next provider now.
    A plain 429 gets ONE short wait (Retry-After when the
    provider sends one, capped at MAX_429_WAIT_S, else 10 s);
    a second 429 on the same provider fails over immediately
    instead of waiting 20 s more. Anything else keeps the
    1 s / 2 s exponential backoff. otp_mode="legacy" (p2/p4/p5):
    no OTPM detection; a 429 waits 10 s / 20 s across the
    attempts, anything else 1 s / 2 s. `sleep` defaults to
    time.sleep resolved at CALL time (not bound at import),
    so tests that patch time.sleep still neutralise waits.

    per_model_throttle (§perf, streaming round — contract
    with the tutor worker): when True, the throttle wait is
    keyed by (provider name, model) via throttle_per_model()
    with the same MIN_INTERVAL_S spacing, INSTEAD of the
    process-global clock (throttle_fn is not called at all);
    when False (the default) the behaviour above is
    byte-identical — throttle_fn with the same attempt
    gating. A same-model repeat still waits; a different
    model never waits on this provider's clock.

    max_429_wait_s (F15, latency-critical callers): caps the
    plain-429 wait in otp_mode="failover". None (the default)
    keeps the §88 behaviour exactly (Retry-After capped at
    MAX_429_WAIT_S, else 10 s, then one same-provider retry).
    0 (or negative) means NEVER wait and never retry this
    provider on a plain 429 — break at once so run_chain
    fails over to the next provider immediately (the
    diacritize endpoint passes 0: a 10 s wait inside a voice
    turn is the delay the user hears). A positive value caps
    the wait at that many seconds, then the same-provider
    retry proceeds as today. The legacy otp_mode branch is
    untouched — its callers never pass this."""
    attempts = MAX_RETRIES + 1 if max_attempts is None else max_attempts
    timeout = TIMEOUT_S if timeout_s is None else timeout_s
    last_exc: Exception | None = None
    sleep_fn = sleep if sleep is not None else time.sleep
    for attempt in range(attempts):
        try:
            if throttle_mode == "every":
                _should_throttle = True
            elif attempt == 0 and (
                    throttle_mode == "first"
                    or (throttle_mode == "first_gated" and throttle)):
                _should_throttle = True
            else:
                _should_throttle = False
            if _should_throttle:
                if per_model_throttle:
                    throttle_per_model(provider["name"],
                                       provider["model"],
                                       min_interval,
                                       sleep=sleep_fn)
                elif throttle_fn is not None:
                    throttle_fn(min_interval)
            resp = httpx.post(
                f"{provider['base_url']}/chat/completions",
                headers={"Authorization": f"Bearer {provider['api_key']}"},
                json=payload(provider, messages, temperature, max_tokens),
                timeout=timeout,
            )
            resp.raise_for_status()
            if capture_reasoning:
                message = resp.json()["choices"][0]["message"]
                content = message.get("content")
                if content is None or not str(content).strip():
                    raise RuntimeError("LLM returned an empty reply")
                reasoning = (message.get("reasoning_content")
                             or message.get("reasoning"))
                reasoning = (reasoning.strip()
                             if isinstance(reasoning, str)
                             and reasoning.strip() else None)
                return content, reasoning
            content = resp.json()["choices"][0]["message"]["content"]
            if content is None or not str(content).strip():
                raise RuntimeError("LLM returned an empty reply")
            return content
        except Exception as exc:  # timeout / 5xx / rate limit
            last_exc = exc
            if otp_mode == "failover":
                if attempt >= attempts - 1:
                    break
                if is_otpm_error(exc):
                    # §88: fail over NOW — waiting out the 60 s
                    # per-minute window inside this request is what
                    # made replies take minutes, and the next
                    # provider has its own pool.
                    raise OTPMExhausted(
                        f"provider {provider['name']} hit its "
                        f"output-tokens-per-minute cap: {exc}") from exc
                status = getattr(exc, "response", None)
                is_429 = (status is not None
                          and getattr(status, "status_code", None) == 429) \
                    or "429" in str(exc)
                if is_429:
                    if attempt > 0:
                        # Second 429 on this provider: fail over
                        # now instead of waiting 20 s more.
                        break
                    if (max_429_wait_s is not None
                            and max_429_wait_s <= 0):
                        # F15 fail-fast: latency-critical caller
                        # — no wait, no same-provider retry; the
                        # next provider answers now.
                        break
                    retry_after = retry_after_seconds(exc)
                    wait = (min(retry_after, MAX_429_WAIT_S)
                            if retry_after is not None else 10.0)
                    if max_429_wait_s is not None:
                        wait = min(wait, max_429_wait_s)
                    sleep_fn(wait)
                else:
                    sleep_fn(2 ** attempt)
            else:  # legacy (p2/p4/p5): no OTPM handling
                if attempt < attempts - 1:
                    # Retry-After header, when the provider sends
                    # one; otherwise 10s/20s for a 429, 1s/2s for
                    # anything else.
                    wait = 2 ** attempt
                    status = getattr(exc, "response", None)
                    if status is not None and getattr(
                            status, "status_code", None) == 429:
                        wait = 10 * (attempt + 1)
                    elif "429" in str(exc):
                        wait = 10 * (attempt + 1)
                    sleep_fn(wait)
    # Decision 66-fix: when the provider answers with an HTTP
    # error, surface the first 500 chars of its response body —
    # the status line alone ("413 Payload Too Large") says nothing
    # about why, and the next failure needs to be diagnosable.
    body = ""
    resp = getattr(last_exc, "response", None)
    if resp is not None:
        try:
            body = (resp.text or "")[:500]
        except Exception:  # noqa: BLE001 - body is best-effort only
            body = ""
    suffix = f" | provider response body: {body}" if body else ""
    raise RuntimeError(
        f"LLM call failed after {attempts} attempts: {last_exc}{suffix}")


# --- chain walk ---------------------------------------------------------------


def chain_walk_timeout(cap: float, deadline: float | None,
                       providers_left: int, attempts: int = 1) -> float:
    """The per-attempt timeout for one provider inside a chain
    walk that must fit inside an overall deadline (§100, N-13):
    the time left on the deadline divided by the providers still
    to try (and by the attempts each gets), capped by `cap`,
    floored at CHAIN_WALK_MIN_TIMEOUT_S. No deadline keeps the
    plain cap. This is the shared form of
    problem3_agent.agent._chain_walk_timeout — with attempts=1
    (the bounded callers' value) the formula is exactly its
    own (remaining / chain length, floor 2 s); dividing by
    attempts as well keeps the deadline a true bound when a
    provider retries instead of failing over at once. `deadline`
    is an absolute time.monotonic() timestamp."""
    if deadline is None:
        return cap
    remaining = deadline - time.monotonic()
    divisor = max(1, providers_left) * max(1, attempts)
    return max(CHAIN_WALK_MIN_TIMEOUT_S,
               min(cap, remaining / divisor))


def run_chain(chain: list[dict], messages: list[dict], *,
              call_fn, guard_fn,
              temperature: float = 0.0, max_tokens: int | None = None,
              timeout_s: float | None = None,
              deadline: float | None = None,
              max_attempts: int | None = None,
              min_interval: float | None = None,
              min_interval_for=None, call_kwargs_for=None,
              exclude=None, groq_failover: bool = True,
              no_key_message: str = "No LLM API key is set.",
              on_token: Callable[[str], None] | None = None,
              per_model_throttle: bool = False,
              logger=None):
    """Walk the failover chain (decision 66): the primary first,
    then each next provider — each with its own bounded
    retries. A provider that returns a successful non-empty
    reply wins and the chain stops there; HTTP errors
    (including 429 after retries), timeouts, network errors
    and empty replies move on to the next provider. Returns
    (content, provider_name). Raises only when every
    configured provider failed (or no key is set at all, in
    which case callers use their labelled fallback).

    `call_fn` is the caller's provider call — protocol:
    call_fn(provider, messages, temperature, max_tokens,
    timeout_s=..., max_attempts=..., min_interval=...,
    **extra) — where **extra comes from call_kwargs_for.
    `min_interval_for(index, attempted)` decides the spacing
    for each provider (the per-copy throttle rule lives
    there); `call_kwargs_for(index, attempted)` adds
    per-provider kwargs (p1 passes throttle=(index == 0)).
    `exclude` skips named providers; `groq_failover=False`
    skips the Groq 120b chain entry (p3's DeepThink rewrite).
    Failover providers skip the 7 s throttle via the hooks,
    so a chain that has to walk does not pay 7 s per provider
    on top of the failure.

    max_tokens=None (the default) sends no cap, so the model
    is free in reply length; pass a value only for calls
    whose output must stay short (JSON, single-question
    rewrites, translations).

    `deadline` (§100, N-13) is an absolute time.monotonic()
    timestamp for the WHOLE walk: each provider's per-attempt
    timeout is recomputed from the time left divided by the
    providers still to try (see chain_walk_timeout — the same
    formula as agent._chain_walk_timeout, floor 2 s), capped
    by `timeout_s`, and a provider is never started past the
    deadline. Without it the walk reuses `timeout_s` per
    provider, so a hung chain of N providers can take N x
    `timeout_s` — past the caller's overall budget. None (the
    default) keeps that old per-provider behaviour exactly.

    `on_token` (§perf, streaming round): when set, the FINAL
    successful attempt streams — each provider is tried with
    stream_provider() and its content deltas are passed to
    on_token in arrival order, instead of the non-streaming
    call_fn. Retries/failover keep working, with one rule a
    caller must know: once a provider has emitted ANY delta,
    it is never retried — a retry would re-emit the prefix
    the user already saw. The next provider then streams its
    own FULL reply from scratch and the deltas already
    emitted STAY emitted (they are not retracted); the
    authoritative full text is whatever the winning provider
    returned, which the endpoint sends as its `done` payload
    — the streamed text is progressive display only. A
    provider that fails BEFORE emitting anything is retried
    like the non-stream path (up to max_attempts), since
    nothing was shown yet. An OTPM 429 fails over at once,
    streamed or not (§88).

    `per_model_throttle` (§perf — contract with the tutor
    worker): when True, the throttle wait before each
    provider attempt is keyed by (provider name, model) via
    throttle_per_model() with the same MIN_INTERVAL_S
    spacing, instead of the process-global clock — and the
    global throttle inside call_fn is skipped for that
    attempt (min_interval 0.0), so the wait is never paid
    twice. When False (the default) the walk is
    byte-identical to today: call_fn throttles exactly as
    before. On the streaming path (on_token set) call_fn is
    bypassed, so per_model_throttle=True is the way to get
    any spacing there; with False the stream path performs
    no throttle wait of its own (provider 429s still fail
    over as usual)."""
    log = logger or logging.getLogger(__name__)
    if not chain:
        raise RuntimeError(no_key_message)
    messages = guard_fn(messages)
    errors: list[str] = []
    attempted = 0
    # §100 (N-13): the providers this walk will actually try —
    # excluded names and the skipped Groq failover entry never
    # count towards the chain length the deadline is divided
    # by. The original chain index is kept for the hooks
    # (p1's call_kwargs_for throttles index 0 only).
    to_try = [(i, p) for i, p in enumerate(chain)
              if not (exclude and p["name"] in exclude)
              and not (p["name"] == GROQ_FAILOVER_NAME
                       and not groq_failover)]
    attempts = MAX_RETRIES + 1 if max_attempts is None else max_attempts
    cap = TIMEOUT_S if timeout_s is None else timeout_s
    for pos, (i, provider) in enumerate(to_try):
        if deadline is not None and time.monotonic() >= deadline:
            # A pass past the deadline never starts.
            errors.append(f"{provider['name']}: overall deadline "
                          "spent before attempt")
            break
        mi = (min_interval_for(i, attempted)
              if min_interval_for is not None else min_interval)
        extra = (call_kwargs_for(i, attempted)
                 if call_kwargs_for is not None else {})
        per_provider_timeout = chain_walk_timeout(
            cap, deadline, len(to_try) - pos, attempts)
        if on_token is not None:
            # Streaming path: stream_provider() instead of
            # call_fn (call_fn cannot stream — it is the
            # non-streaming httpx.post). The per-model wait
            # below is the only throttle on this path (see
            # the docstring); with per_model_throttle=False
            # there is no wait here.
            if per_model_throttle:
                throttle_per_model(provider["name"],
                                   provider["model"], mi)
            emitted: list[bool] = [False]

            def _emit(text: str, _emitted=emitted) -> None:
                _emitted[0] = True
                on_token(text)

            for attempt in range(attempts):
                try:
                    content = stream_provider(
                        provider, messages, temperature, max_tokens,
                        timeout_s=per_provider_timeout,
                        on_token=_emit)
                except OTPMExhausted as exc:
                    attempted += 1
                    errors.append(f"{provider['name']}: {exc}")
                    log.info("LLM provider %s hit its OTPM cap; "
                             "failing over immediately",
                             provider["name"],
                             extra={"event": "llm_otpm_429",
                                    "provider": provider["name"]})
                    break
                except Exception as exc:
                    attempted += 1
                    errors.append(f"{provider['name']}: {exc}")
                    if emitted[0]:
                        # Deltas already shown — a retry would
                        # re-emit the prefix, so fail over now.
                        log.info("LLM provider %s failed mid-stream "
                                 "(%s); failing over, emitted deltas "
                                 "stay emitted",
                                 provider["name"], exc,
                                 extra={"event": "llm_failover",
                                        "provider": provider["name"]})
                        break
                    if attempt >= attempts - 1:
                        log.info("LLM provider %s failed (%s); "
                                 "trying next provider",
                                 provider["name"], exc,
                                 extra={"event": "llm_failover",
                                        "provider": provider["name"]})
                        break
                    continue
                log.info("LLM answered via provider %s (model %s)",
                         provider["name"], provider["model"],
                         extra={"event": "llm_answered",
                                "provider": provider["name"]})
                return content, provider["name"]
            continue
        if per_model_throttle:
            # The per-model wait replaces the global one for
            # this attempt: call_fn gets min_interval 0.0 so
            # its own throttle_fn call is a no-op wait.
            throttle_per_model(provider["name"],
                               provider["model"], mi)
            mi = 0.0
        try:
            content = call_fn(provider, messages, temperature,
                              max_tokens,
                              timeout_s=per_provider_timeout,
                              max_attempts=max_attempts,
                              min_interval=mi, **extra)
        except OTPMExhausted as exc:
            attempted += 1
            errors.append(f"{provider['name']}: {exc}")
            log.info("LLM provider %s hit its OTPM cap; failing "
                     "over immediately", provider["name"],
                     extra={"event": "llm_otpm_429",
                            "provider": provider["name"]})
            continue
        except Exception as exc:
            attempted += 1
            errors.append(f"{provider['name']}: {exc}")
            log.info("LLM provider %s failed (%s); trying next provider",
                     provider["name"], exc,
                     extra={"event": "llm_failover",
                            "provider": provider["name"]})
            continue
        log.info("LLM answered via provider %s (model %s)",
                 provider["name"], provider["model"],
                 extra={"event": "llm_answered",
                        "provider": provider["name"]})
        return content, provider["name"]
    raise RuntimeError("LLM call failed on all configured providers: "
                       + "; ".join(errors))


# --- Groq utility model --------------------------------------------------------


def try_utility_model(chain: list[dict], messages: list[dict], *,
                      call_fn, guard_fn,
                      temperature: float = 0.0,
                      max_tokens: int | None = None,
                      timeout_s: float | None = None,
                      max_attempts: int | None = None,
                      min_interval: float | None = None,
                      exclude=None, logger=None):
    """One SMALL utility call on the Groq utility model
    (allam-2-7b, §86) — 6/6 passed live, 0.7-1.3 s/call (vs
    Qwen 4-5 s under load), on its own 7K req/day pool. Only
    when the primary IS Groq; otherwise returns None and the
    caller uses its full chain. Any failure of the utility
    model — transport, 429, empty reply — returns None (the
    caller falls back to the full chain, Qwen first), so a
    utility call never fails for want of the small model.
    Invalid JSON is the CALLER's problem: callers retry once
    on the default chain (llm.chat), which is the Qwen
    fallback the test report requires. Returns the content,
    or None when the utility model is not used / failed."""
    log = logger or logging.getLogger(__name__)
    primary = chain[0] if chain else None
    utility_model = groq_model("GROQ_UTILITY_MODEL",
                               GROQ_UTILITY_MODEL_DEFAULT)
    if (primary is not None and utility_model
            and is_groq_url(primary.get("base_url"))
            and primary["model"] != utility_model
            and not (exclude and "primary" in exclude)):
        provider = dict(primary, model=utility_model)
        try:
            content = call_fn(
                provider, guard_fn(messages), temperature,
                max_tokens, timeout_s=timeout_s,
                max_attempts=max_attempts, min_interval=min_interval)
        except Exception as exc:  # noqa: BLE001 - fall back
            log.info("Groq utility model %s failed (%s); using "
                     "default chain", utility_model, exc,
                     extra={"event": "llm_utility_fallback",
                            "provider": "groq-utility"})
            return None
        log.info("LLM answered via Groq utility model %s",
                 utility_model,
                 extra={"event": "llm_answered",
                        "provider": "groq-utility"})
        return content
    return None


# --- per-copy adapter (Phase 1) -------------------------------------------
# The five problem llm.py modules are thin adapters over this
# class: each keeps only its own config resolution
# (resolve_llm_config), its per-copy constants, and its p3-only
# extras (chat_with_reasoning, guard_score). Everything else —
# chain building, the provider call with the per-copy modes,
# the chain walk — lives here once, parameterised by the
# per-copy config below. Same providers, same order, same
# fallbacks; the engine is shared, the behaviour is not
# changed. Per-copy config (measured §88 / decision 66):
# - throttle_mode "first_gated" (p1) / "first" (p3) / "every"
#   (p2, p4, p5); otp_mode "failover" (p1, p3) / "legacy"
#   (p2, p4, p5); include_groq_failover True (p1, p3) /
#   False (p2, p4, p5).


def load_dotenv_for_file(path) -> None:
    """Load .env for one problem llm.py — the block all five
    copies shared. Searches the module's folder, its parent
    (src/) and the repo root, in that order; each file found
    is loaded with override=False, so real environment
    variables (and variables from an earlier file) always win.
    No-op when python-dotenv is missing."""
    try:
        from dotenv import load_dotenv as _load_dotenv
    except ImportError:  # pragma: no cover - dotenv not installed
        return
    here = Path(path).resolve()
    for _dir in (here.parent, here.parent.parent, here.parents[2]):
        _env_file = _dir / ".env"
        if _env_file.is_file():
            _load_dotenv(_env_file, override=False)


class LLMClient:
    """One problem copy's adapter over the shared engine.

    Constructed once per llm.py module with that copy's
    config; the module keeps thin functions with their exact
    old signatures that delegate here. `throttle_fn` /
    `call_fn` / `guard_fn` are passed in by the adapter at
    call time (resolved from the adapter's module globals),
    never captured at construction — so a test that patches
    llm._throttle or llm._call_provider is honoured. The
    adapter owns the per-copy mutable state (_last_provider,
    _last_call_at) in its own module globals; this class
    holds no per-copy state."""

    def __init__(self, *, placeholders, throttle_mode: str,
                 otp_mode: str, include_groq_failover: bool,
                 default_model: str, no_key_message: str):
        self.placeholders = set(placeholders)
        self.throttle_mode = throttle_mode
        self.otp_mode = otp_mode
        self.include_groq_failover = include_groq_failover
        self.default_model = default_model
        self.no_key_message = no_key_message

    @staticmethod
    def primary_dict(resolved) -> dict | None:
        """Normalise a resolve_llm_config() result to the dict
        build_chain() wants: a dict passes through; a dataclass
        / LLMConfig (attribute access: base_url / model /
        api_key) becomes a dict; None stays None. `api_key`
        may be None (p3's always-dict resolver) — build_chain
        skips it, never dereferences it."""
        if resolved is None:
            return None
        if isinstance(resolved, dict):
            return resolved
        return {"base_url": resolved.base_url,
                "model": resolved.model,
                "api_key": resolved.api_key}

    def resolve_chain(self, resolved) -> list[dict]:
        """The copy's ordered failover chain for one resolved
        primary (decision 66) — see build_chain."""
        return build_chain(
            self.primary_dict(resolved),
            include_groq_failover=self.include_groq_failover,
            placeholders=self.placeholders)

    def call_provider(self, provider: dict, messages: list[dict],
                      temperature: float, max_tokens: int | None,
                      *, timeout_s: float | None = None,
                      max_attempts: int | None = None,
                      throttle: bool = True,
                      min_interval: float | None = None,
                      per_model_throttle: bool = False,
                      capture_reasoning: bool = False,
                      max_429_wait_s: float | None = None,
                      throttle_fn=None, logger=None):
        """One provider, with this copy's retry/throttle modes
        (see call_provider). Returns the reply content — or
        (content, reasoning-or-None) when capture_reasoning is
        True (p3's _call_provider_full)."""
        return call_provider(
            provider, messages, temperature, max_tokens,
            timeout_s=timeout_s, max_attempts=max_attempts,
            throttle_fn=throttle_fn, min_interval=min_interval,
            throttle=throttle, throttle_mode=self.throttle_mode,
            otp_mode=self.otp_mode,
            capture_reasoning=capture_reasoning,
            per_model_throttle=per_model_throttle,
            max_429_wait_s=max_429_wait_s, logger=logger)

    def chat(self, messages: list[dict], *,
             call_fn, guard_fn, chain: list[dict],
             temperature: float = 0.0, max_tokens: int | None = None,
             timeout_s: float | None = None,
             max_attempts: int | None = None,
             min_interval: float | None = None,
             deadline: float | None = None,
             on_token: Callable[[str], None] | None = None,
             exclude=None, groq_failover: bool = True,
             per_model_throttle: bool = False,
             call_kwargs_for=None, min_interval_for=None,
             logger=None) -> tuple[str, str]:
        """Walk the copy's chain (see run_chain). Returns
        (content, provider_name) — the adapter records the
        name in its own _last_provider. `call_fn` /
        `guard_fn` are the adapter's module-level functions,
        resolved by the adapter at call time."""
        return run_chain(
            chain, messages, call_fn=call_fn, guard_fn=guard_fn,
            temperature=temperature, max_tokens=max_tokens,
            timeout_s=timeout_s, deadline=deadline,
            on_token=on_token, exclude=exclude,
            groq_failover=groq_failover,
            per_model_throttle=per_model_throttle,
            max_attempts=max_attempts, min_interval=min_interval,
            min_interval_for=min_interval_for,
            call_kwargs_for=call_kwargs_for,
            no_key_message=self.no_key_message, logger=logger)
