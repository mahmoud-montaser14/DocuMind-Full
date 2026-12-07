"""LLM client: OpenAI-compatible chat completions, temperature 0.

- Timeouts on every call, bounded retries with backoff.
- Which endpoint / model / key to use is resolved by
  `resolve_llm_config()` (see below), in this order:
  1. `LLM_BASE_URL` set: that OpenAI-compatible endpoint, key
     `LLM_API_KEY` or `OPENAI_API_KEY`, model `LLM_MODEL` (default
     gemini-3.5-flash-lite).
  2. `OPENAI_API_KEY` set: https://api.openai.com/v1, model
     `LLM_MODEL` (default gpt-4o-mini).
  3. Otherwise: Gemini defaults — endpoint
     https://generativelanguage.googleapis.com/v1beta/openai/ and
     model gemini-3.5-flash-lite, with `LLM_API_KEY`.
- If no key is set at all, `available()` is False and callers must
  use their labelled fallback (extractive answer / rule-based
  extraction) instead of inventing an answer.
- Text-LLM failover chain (decision 66): `chat()` tries the
  providers in `resolve_llm_chain()` order — primary first, then
  NVIDIA, then Gemini, then OpenAI — each only when its key is set.
  A provider that returns a successful non-empty reply wins; HTTP
  errors (including 429 after retries), timeouts, network errors
  and empty replies move on to the next provider. `available()` is
  True when the chain is non-empty; `last_provider_name()` reports
  which provider answered the most recent successful call.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import httpx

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

# Placeholder values shipped in .env.example / .env do not count as a
# real key: with a placeholder the app must stay in fallback mode.
_PLACEHOLDER_KEYS = {"your_gemini_api_key_here", "your_api_key",
                     "your_api_key_here", "your_openai_api_key_here",
                     "your_nvidia_api_key_here"}

DEFAULT_MODEL = "gemini-3.5-flash-lite"
GEMINI_DEFAULT_MODEL = "gemini-3.5-flash-lite"
OPENAI_DEFAULT_MODEL = "gpt-4o-mini"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
OPENAI_BASE_URL = "https://api.openai.com/v1"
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
    if not value or value in _PLACEHOLDER_KEYS:
        return ""
    return value
TIMEOUT_S = 30.0
MAX_RETRIES = 2
# Minimum seconds between LLM calls. The golden set + invoice run fire
# ~20 calls in a burst, and Gemini's free tier rate-limits that (429);
# retries only amplify the burst. 7 s spacing keeps the sustained rate
# under ~8 calls/minute.
_MIN_INTERVAL_S = 7.0
_last_call_at = 0.0


def _throttle(min_interval: float | None = None) -> None:
    global _last_call_at
    interval = _MIN_INTERVAL_S if min_interval is None else min_interval
    wait = interval - (time.monotonic() - _last_call_at)
    if wait > 0:
        time.sleep(wait)
    _last_call_at = time.monotonic()


def resolve_llm_config(env: dict | None = None) -> dict | None:
    """Resolve which LLM endpoint / model / key to use, in order:

    1. `LLM_BASE_URL` set: that OpenAI-compatible endpoint, with
       whichever key is set (`LLM_API_KEY`, else `OPENAI_API_KEY`)
       and model `LLM_MODEL` (default follows the key in use:
       gemini-3.5-flash-lite for a Gemini key, gpt-4o-mini for an
       OpenAI key).
    2. `OPENAI_API_KEY` set: the OpenAI default endpoint
       https://api.openai.com/v1, model `LLM_MODEL` (default
       gpt-4o-mini).
    3. Otherwise: the Gemini defaults — endpoint
       https://generativelanguage.googleapis.com/v1beta/openai/
       and model gemini-3.5-flash-lite, with `LLM_API_KEY`.

    Returns {"base_url", "model", "api_key"}, or None when no usable
    key is set at all (placeholder values do not count). `env`
    defaults to os.environ; passing a dict makes the resolution
    testable without touching the real environment. A set-but-empty
    value counts as unset.
    """
    if env is None:
        env = os.environ

    def _get(name: str) -> str:
        value = env.get(name, "")
        return value.strip() if isinstance(value, str) else ""

    def _usable(key: str) -> bool:
        return bool(key) and key not in _PLACEHOLDER_KEYS

    llm_key = _get("LLM_API_KEY")
    openai_key = _get("OPENAI_API_KEY")
    base_url = _get("LLM_BASE_URL")
    model = _get("LLM_MODEL")

    if base_url:
        key = llm_key if _usable(llm_key) else openai_key
        if not _usable(key):
            return None
        return {"base_url": base_url.rstrip("/"),
                "model": model or (GEMINI_DEFAULT_MODEL if _usable(llm_key)
                                  else OPENAI_DEFAULT_MODEL),
                "api_key": key}
    if _usable(openai_key):
        return {"base_url": OPENAI_BASE_URL,
                "model": model or OPENAI_DEFAULT_MODEL,
                "api_key": openai_key}
    if _usable(llm_key):
        return {"base_url": GEMINI_BASE_URL,
                "model": model or GEMINI_DEFAULT_MODEL,
                "api_key": llm_key}
    return None


def resolve_llm_chain() -> list[dict]:
    """Ordered text-LLM failover chain (decision 66).

    [0] is the primary (the existing resolve_llm_config); then
    NVIDIA, Gemini, OpenAI — each only when its key is set and not
    a placeholder. An entry duplicating an earlier (base_url,
    api_key) pair is skipped, so a primary that already IS Gemini
    or OpenAI is not tried twice. A future provider is one more
    _add() call here, not a new code path. Returns [] when no key
    is set at all.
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
        _add("primary", primary["base_url"], primary["model"],
             primary["api_key"])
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
                   min_interval: float | None = None) -> str:
    """One provider, with the existing bounded retries. Returns the
    reply content; raises on failure. A 429 (rate limit) gets a much
    longer backoff than other errors. A None/blank reply counts as
    failure (the chain moves on) instead of returning None to a
    caller that expects a string. max_tokens=None sends no cap,
    so the reply length is the provider's default (free reply
    length); callers whose output must stay short pass a value."""
    attempts = MAX_RETRIES + 1 if max_attempts is None else max_attempts
    timeout = TIMEOUT_S if timeout_s is None else timeout_s
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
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
            if attempt < attempts - 1:
                # Retry-After header, when the provider sends one;
                # otherwise 10s/20s for a 429, 1s/2s for anything else.
                wait = 2 ** attempt
                status = getattr(exc, "response", None)
                if status is not None and getattr(status, "status_code", None) == 429:
                    wait = 10 * (attempt + 1)
                elif "429" in str(exc):
                    wait = 10 * (attempt + 1)
                time.sleep(wait)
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

    A 429 (rate limit) gets a much longer backoff than other errors:
    the 10-query golden set plus 8 invoice extractions fire ~20 calls
    in under a minute, and Gemini's free tier rate-limits that burst.

    max_tokens=None (the default) sends no cap, so the model is free
    in reply length; pass a value only for calls whose output must
    stay short (JSON, single-question rewrites, translations).
    """
    global _last_provider
    chain = resolve_llm_chain()
    if not chain:
        raise RuntimeError(
            "No LLM API key is set (set LLM_API_KEY or OPENAI_API_KEY).")
    # Decision 66-fix: cap the prompt before any provider sees
    # it (see _guard_prompt_size).
    messages = _guard_prompt_size(messages)
    errors: list[str] = []
    for provider in chain:
        try:
            content = _call_provider(provider, messages, temperature,
                                     max_tokens, timeout_s=timeout_s,
                                     max_attempts=max_attempts,
                                     min_interval=min_interval)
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
