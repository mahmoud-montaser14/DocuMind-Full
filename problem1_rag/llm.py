"""LLM client: OpenAI-compatible chat completions, temperature 0.

- Timeouts on every call, bounded retries with backoff.
- Endpoint, model and key are resolved by llm_config.resolve_llm_config
  (custom LLM_BASE_URL, else OpenAI key, else Gemini defaults).
- If no key is set, `available()` is False and callers must use
  their labelled fallback (extractive answer / rule-based extraction)
  instead of inventing an answer.
- Text-LLM failover chain (decision 66): `chat()` tries the
  providers in `resolve_llm_chain()` order — primary first, then
  NVIDIA, then Gemini, then OpenAI — each only when its key is set.
  A provider that returns a successful non-empty reply wins; HTTP
  errors (including 429 after retries), timeouts, network errors
  and empty replies move on to the next provider. `available()` is
  True when the chain is non-empty; `last_provider_name()` reports
  which provider answered the most recent successful call.
- Groq multi-model split (§86, measured live 2026-12-06 — 25 API
  calls, see ~/workspace/groq-models-test-20261206.md): allam-2-7b
  (`chat_utility`) for small utility calls — memory extraction
  here (router JSON / simplification live in problem3_agent) —
  6/6 passed, 0.7-1.3 s/call, on its own 7K req/day pool, Qwen
  the fallback for invalid JSON; openai/gpt-oss-120b as the
  second Groq text model for main answers (failover after Qwen,
  before NVIDIA/Gemini, +1K req/day) — NEVER the DeepThink
  rewrite (problem3_agent). Effective text budget 9K req/day vs
  1K Qwen-only. Both are Groq models on the SAME endpoint/key
  as the primary, so they are only wired when the primary IS
  Groq. Hidden Qwen cap (NOT on the limits page): 1,000 output
  tokens per minute (OTPM) — a call 429'd twice on it and
  succeeded only after a 65 s wait, so OTPM 429s wait out the
  per-minute window instead of hammering (see _is_otpm_error).
  §88: that wait is what made first replies take 60-90 s and
  follow-ups 3-5 min then 504 — an OTPM 429 now fails over
  IMMEDIATELY to the next provider (its own pool can answer
  now) instead of waiting out the window inside one request;
  a plain 429 gets one short wait, then also fails over.
  See _OTPMExhausted and _call_provider.
"""
from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path

import httpx

from .llm_config import (
    GEMINI_BASE_URL,
    OPENAI_BASE_URL,
    OPENAI_DEFAULT_MODEL,
    resolve_llm_config,
)

# Load .env if python-dotenv is installed (it is in requirements.txt).
# Searches this file's folder and its parents, so a .env at the repo
# root works when running from a problem folder, and vice versa.
# override=False: real environment variables always win over .env.
# If python-dotenv is missing, this is a no-op and the app falls back
# to real environment variables only.
try:
    from dotenv import load_dotenv as _load_dotenv
except ImportError:  # pragma: no cover - dotenv not installed
    _load_dotenv = None

if _load_dotenv is not None:
    for _dir in (Path(__file__).resolve().parent,
                 Path(__file__).resolve().parent.parent):
        _env_file = _dir / ".env"
        if _env_file.is_file():
            _load_dotenv(_env_file, override=False)

# Kept for backwards compatibility: the default model when the
# resolver picks the OpenAI path (custom endpoint or OpenAI key).
DEFAULT_MODEL = "gpt-4o-mini"
# Placeholder values shipped in .env.example / .env do not count as a
# real key: with a placeholder the app must stay in fallback mode.
# (Mirrors llm_config._PLACEHOLDER_KEYS, plus the NVIDIA one.)
_CHAIN_PLACEHOLDER_KEYS = {"your_gemini_api_key_here", "your_api_key",
                           "your_api_key_here", "your_openai_api_key_here",
                           "your_nvidia_api_key_here", "<redacted>"}
# Text-LLM failover chain (decision 66). NVIDIA's default model is
# the small Nemotron reasoning model: the larger Mistral Large 4
# reasons so long that a normal question exceeds the 30 s call
# timeout (measured live 2026-12-04: trivial prompt 21 s, realistic
# prompt >120 s with no reply), while Nemotron answers the same
# question in ~2 s. NVIDIA_MODEL overrides it.
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_DEFAULT_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
# Gemini chain entry: hardcoded — there is no GEMINI_TEXT_MODEL knob
# anywhere in the codebase (gemini-3.5-flash-lite is also the
# grounding model in problem3_agent/search.py). LLM_MODEL is NOT
# reused here: in production it names the Groq model, which Gemini
# would reject.
GEMINI_CHAIN_MODEL = "gemini-3.5-flash-lite"

# Groq multi-model split (§86 — see the module docstring for the
# measured verdicts). Env knobs override the model ids; an empty
# value disables that entry.
GROQ_UTILITY_MODEL_DEFAULT = "allam-2-7b"
GROQ_FAILOVER_MODEL_DEFAULT = "openai/gpt-oss-120b"
GROQ_FAILOVER_NAME = "groq-120b"
# Hidden Qwen output-tokens-per-minute cap (measured 2026-12-06):
# an OTPM 429 waits at least this long, at most OTPM_MAX_WAIT_S.
# §88: these are kept only as documentation of the measured cap —
# _call_provider no longer waits them out (see _OTPMExhausted):
# waiting 60 s inside a request that must fit the function
# timeout is what turned an OTPM 429 into a 3-5 min reply.
OTPM_MIN_WAIT_S = 60.0
OTPM_MAX_WAIT_S = 65.0
# A plain (non-OTPM) 429 gets at most this one short wait before
# the provider is abandoned for the next one (§88). A provider
# Retry-After longer than this is NOT honoured — the next
# provider answers now, and the capped provider is retried on
# the next message, not this one.
MAX_429_WAIT_S = 10.0


class _OTPMExhausted(RuntimeError):
    """An OTPM 429 from one provider: the per-minute output-token
    cap is hit, and the right move is immediate failover to the
    next provider — never a 60-65 s wait inside this request
    (§88). chat() catches it per provider and moves on."""

logger = logging.getLogger(__name__)
# Name of the provider that answered the most recent successful
# chat() call ("primary", "nvidia", "gemini" or "openai"), or None
# before any call has succeeded.
_last_provider: str | None = None


def _clean_env(name: str) -> str:
    """One env var, stripped; empty when unset or blank."""
    return (os.environ.get(name) or "").strip()


def _clean_key(name: str) -> str:
    """One API-key env var: stripped, and empty when unset, blank,
    or a placeholder from .env.example."""
    value = _clean_env(name)
    if not value or value in _CHAIN_PLACEHOLDER_KEYS:
        return ""
    return value


def _is_groq_url(base_url: str | None) -> bool:
    """True when the endpoint is Groq (its base_url contains
    groq.com). The test fake https://groq.example.com/v1 does
    NOT contain groq.com, so tests keep the old chain."""
    return "groq.com" in (base_url or "")


def _groq_model(env_name: str, default: str) -> str:
    """One Groq model id, env-overridable. Unset means the
    default; set-but-empty DISABLES that entry (an empty
    GROQ_FAILOVER_MODEL removes the failover, it does not
    silently fall back to the default)."""
    raw = os.environ.get(env_name)
    if raw is None:
        return default
    return raw.strip()


def _groq_failover_entry(primary) -> dict | None:
    """The Groq-side failover entry (openai/gpt-oss-120b) for a
    Groq primary: same endpoint and key, second model — +1K
    req/day, tried after Qwen and before NVIDIA/Gemini. None
    when the primary is not Groq, the model id is disabled
    (empty GROQ_FAILOVER_MODEL), or the primary already IS the
    failover model. Added directly to the chain, not via _add:
    _add dedupes on (base_url, api_key), which the failover
    shares with the primary."""
    model = _groq_model("GROQ_FAILOVER_MODEL",
                        GROQ_FAILOVER_MODEL_DEFAULT)
    if not model or not _is_groq_url(primary.base_url):
        return None
    if model == primary.model:
        return None
    return {"name": GROQ_FAILOVER_NAME,
            "base_url": primary.base_url.rstrip("/"),
            "model": model, "api_key": primary.api_key}
TIMEOUT_S = 30.0
MAX_RETRIES = 2
# Minimum seconds between LLM calls. The golden set + invoice run fire
# ~20 calls in a burst, and Gemini's free tier rate-limits that (429);
# retries only amplify the burst. 7 s spacing keeps the sustained rate
# under ~8 calls/minute.
_MIN_INTERVAL_S = 7.0
_last_call_at = 0.0


def _throttle(min_interval: float | None = None) -> None:
    """Space LLM calls by `min_interval` (default _MIN_INTERVAL_S).
    §96: intra-request calls pass 0.0 — a request that chains
    several calls must not pay 7 s of throttle per call on top
    of model time, or the throttle alone eats the request
    deadline."""
    global _last_call_at
    interval = _MIN_INTERVAL_S if min_interval is None else min_interval
    wait = interval - (time.monotonic() - _last_call_at)
    if wait > 0:
        time.sleep(wait)
    _last_call_at = time.monotonic()


def resolve_llm_chain() -> list[dict]:
    """Ordered text-LLM failover chain (decision 66).

    [0] is the primary (the existing resolve_llm_config); then
    the Groq failover (gpt-oss-120b, Groq primaries only — see
    _groq_failover_entry), then NVIDIA, Gemini, OpenAI — each
    only when its key is set and not a placeholder. An entry
    duplicating an earlier (base_url, api_key) pair is skipped,
    so a primary that already IS Gemini or OpenAI is not tried
    twice. A future provider is one more _add() call here, not
    a new code path. Returns [] when no key is set at all.
    """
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

    primary = resolve_llm_config()
    if primary is not None:
        _add("primary", primary.base_url, primary.model, primary.api_key)
        failover = _groq_failover_entry(primary)
        if failover is not None:
            chain.append(failover)
    _add("nvidia", NVIDIA_BASE_URL,
         _clean_env("NVIDIA_MODEL") or NVIDIA_DEFAULT_MODEL,
         _clean_key("NVIDIA_API_KEY"))
    _add("gemini", GEMINI_BASE_URL, GEMINI_CHAIN_MODEL,
         _clean_key("GEMINI_API_KEY"))
    _add("openai", OPENAI_BASE_URL, OPENAI_DEFAULT_MODEL,
         _clean_key("OPENAI_API_KEY"))
    return chain


def available() -> bool:
    return bool(resolve_llm_chain())


def model_name() -> str:
    chain = resolve_llm_chain()
    return chain[0]["model"] if chain else DEFAULT_MODEL


def last_provider_name() -> str | None:
    """Name of the provider that answered the most recent successful
    chat() call in this process ("primary", "nvidia", "gemini" or
    "openai"), or None before any call has succeeded. Logged on
    every call; callers that carry trace metadata can read it."""
    return _last_provider


# Prompt-size guard (decision 66-fix): Groq rejected a call live
# with 413 Payload Too Large, but every prompt path traced in the
# app is bounded far under the model's 131,072-token context, so
# the exact trigger is not established. Rather than guess, this
# makes an oversized prompt impossible: anything over the budget
# is cut down deterministically before any provider is called.
# 90,000 chars stays far under the 131k context, leaving room
# for an uncapped completion (free reply length).
PROMPT_CHAR_BUDGET = 90_000
_TRUNCATION_MARKER = "[...truncated...]\n"


def _guard_prompt_size(messages: list[dict]) -> list[dict]:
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


_RETRY_AGAIN_RE = re.compile(r"try again in ([\d.]+)\s*s",
                              re.IGNORECASE)


def _retry_after_seconds(exc: Exception) -> float | None:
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


def _is_otpm_error(exc: Exception) -> bool:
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


def _payload(provider: dict, messages: list[dict],
             temperature: float, max_tokens: int | None) -> dict:
    """Chat-completions payload. max_tokens is included only when
    the caller passed one — None leaves the reply length to the
    provider (free reply length)."""
    payload = {
        "model": provider["model"],
        "messages": messages,
        "temperature": temperature,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    return payload


def _call_provider(provider: dict, messages: list[dict],
                   temperature: float, max_tokens: int | None,
                   timeout_s: float | None = None,
                   max_attempts: int | None = None,
                   throttle: bool = True,
                   min_interval: float | None = None) -> str:
    """One provider, with the existing bounded retries. Returns the
    reply content; raises on failure. A 429 (rate limit) gets a much
    longer backoff than other errors. A None/blank reply counts as
    failure (the chain moves on) instead of returning None to a
    caller that expects a string. max_tokens=None sends no cap,
    so the reply length is the provider's default (free reply
    length); callers whose output must stay short pass a value.
    `timeout_s` overrides the per-attempt HTTP timeout and
    `max_attempts` the retry count (both default to the module
    constants): bounded callers — e.g. the audio-overview script,
    which must fit inside the function timeout — pass a short
    timeout and a single attempt instead of the default 3 x 30 s.
    `throttle` False skips the 7 s spacing: chat() sets it for
    every provider after the first, so a failover does not pay
    7 s per provider on top of the failure that caused it; the
    first attempt of a chat() call still spaces the burst.

    §88 (fail over fast, never wait out a cap): an OTPM 429
    raises _OTPMExhausted at once — no sleep, no retry on this
    provider — so chat() moves to the next provider now. A
    plain 429 gets ONE short wait (Retry-After when the
    provider sends one, capped at MAX_429_WAIT_S, else 10 s);
    a second 429 on the same provider fails over immediately
    instead of waiting 20 s more. Anything else keeps the
    1 s / 2 s exponential backoff."""
    attempts = MAX_RETRIES + 1 if max_attempts is None else max_attempts
    timeout = TIMEOUT_S if timeout_s is None else timeout_s
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            if attempt == 0 and throttle:
                _throttle(min_interval)
            resp = httpx.post(
                f"{provider['base_url']}/chat/completions",
                headers={"Authorization": f"Bearer {provider['api_key']}"},
                json=_payload(provider, messages, temperature, max_tokens),
                timeout=timeout,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            if content is None or not str(content).strip():
                raise RuntimeError("LLM returned an empty reply")
            return content
        except Exception as exc:  # timeout / 5xx / rate limit
            last_exc = exc
            if attempt >= attempts - 1:
                break
            if _is_otpm_error(exc):
                # §88: fail over NOW — waiting out the 60 s
                # per-minute window inside this request is what
                # made replies take minutes, and the next
                # provider has its own pool.
                raise _OTPMExhausted(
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
                retry_after = _retry_after_seconds(exc)
                wait = (min(retry_after, MAX_429_WAIT_S)
                        if retry_after is not None else 10.0)
                time.sleep(wait)
            else:
                time.sleep(2 ** attempt)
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
    raise RuntimeError(f"LLM call failed after {attempts} attempts: {last_exc}{suffix}")


def chat_utility(messages: list[dict], temperature: float = 0.0,
                 max_tokens: int | None = None,
                 timeout_s: float | None = None,
                 max_attempts: int | None = None,
                 min_interval: float | None = None) -> str:
    """One SMALL utility call on the Groq utility model
    (allam-2-7b, §86): memory extraction here (router JSON /
    simplification live in problem3_agent) — 6/6 passed live,
    0.7-1.3 s/call (vs Qwen 4-5 s under load), on its own 7K
    req/day pool. Only when the primary IS Groq; otherwise this
    is just chat(). Any failure of the utility model —
    transport, 429, empty reply — falls back to the full chain
    (Qwen first), so a utility call never fails for want of the
    small model. Invalid JSON is the CALLER's problem: callers
    retry once on the default chain (llm.chat), which is the
    Qwen fallback the test report requires."""
    global _last_provider
    chain = resolve_llm_chain()
    primary = chain[0] if chain else None
    utility_model = _groq_model("GROQ_UTILITY_MODEL",
                                GROQ_UTILITY_MODEL_DEFAULT)
    if (primary is not None and utility_model
            and _is_groq_url(primary.get("base_url"))
            and primary["model"] != utility_model):
        provider = dict(primary, model=utility_model)
        try:
            content = _call_provider(
                provider, _guard_prompt_size(messages), temperature,
                max_tokens, timeout_s=timeout_s,
                max_attempts=max_attempts, min_interval=min_interval)
        except Exception as exc:  # noqa: BLE001 - fall back
            logger.info("Groq utility model %s failed (%s); using "
                        "default chain", utility_model, exc)
        else:
            _last_provider = "groq-utility"
            logger.info("LLM answered via Groq utility model %s",
                        utility_model)
            return content
    return chat(messages, temperature, max_tokens,
                timeout_s=timeout_s, max_attempts=max_attempts,
                min_interval=min_interval)


def chat(messages: list[dict], temperature: float = 0.0,
         max_tokens: int | None = None,
         timeout_s: float | None = None,
         max_attempts: int | None = None,
         min_interval: float | None = None) -> str:
    """Call the chat API, failing over the provider chain (decision
    66): the primary first, then NVIDIA, Gemini, OpenAI — each with
    the existing bounded retries. A provider that returns a
    successful non-empty reply wins and the chain stops there; HTTP
    errors (including 429 after retries), timeouts, network errors
    and empty replies move on to the next provider. Raises only
    when every configured provider failed (or no key is set at all,
    in which case callers use their labelled fallback).

    §88: an OTPM 429 fails over IMMEDIATELY (see
    _OTPMExhausted) — the next provider answers now instead of
    this request waiting out the 60 s per-minute window — and a
    plain 429 gets one short wait before failing over. Failover
    providers skip the 7 s throttle, so a chain that has to walk
    does not pay 7 s per provider on top of the failure.

    `timeout_s` / `max_attempts` bound a single call (defaults:
    30 s per attempt, 3 attempts per provider). Bounded callers
    such as the audio-overview script pass a short timeout and
    one attempt so the whole chain stays inside the function
    timeout; the defaults are unchanged for every other caller.

    max_tokens=None (the default) sends no cap, so the model is free
    in reply length; pass a value only for calls whose output must
    stay short (JSON, single-question rewrites, translations).
    `min_interval` overrides the 7 s throttle for this call —
    intra-request calls pass 0.0 (§96) so the throttle cannot
    eat the request deadline.
    """
    global _last_provider
    chain = resolve_llm_chain()
    if not chain:
        raise RuntimeError("No LLM API key is set (LLM_API_KEY or OPENAI_API_KEY).")
    # Decision 66-fix: cap the prompt before any provider sees
    # it (see _guard_prompt_size).
    messages = _guard_prompt_size(messages)
    errors: list[str] = []
    for i, provider in enumerate(chain):
        try:
            content = _call_provider(provider, messages, temperature,
                                     max_tokens,
                                     timeout_s=timeout_s,
                                     max_attempts=max_attempts,
                                     throttle=(i == 0),
                                     min_interval=min_interval)
        except _OTPMExhausted as exc:
            errors.append(f"{provider['name']}: {exc}")
            logger.info("LLM provider %s hit its OTPM cap; failing "
                        "over immediately", provider["name"])
            continue
        except Exception as exc:
            errors.append(f"{provider['name']}: {exc}")
            logger.info("LLM provider %s failed (%s); trying next provider",
                        provider["name"], exc)
            continue
        _last_provider = provider["name"]
        logger.info("LLM answered via provider %s (model %s)",
                    provider["name"], provider["model"])
        return content
    raise RuntimeError("LLM call failed on all configured providers: "
                       + "; ".join(errors))
