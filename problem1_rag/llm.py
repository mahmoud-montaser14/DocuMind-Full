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

§98 (N-27): the shared core (provider failover, OTPM
handling, retries, prompt-size guard, throttle) lives in
shared_llm.py at the repo root; this module keeps only its
own config resolution (via llm_config) and its per-copy
constants. Same providers, same order, same fallbacks — the
engine is shared, the behaviour is not changed.
"""
from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable
from pathlib import Path

import httpx

# Shared core (§98, N-27). The repo root is on sys.path in
# every real flow (run.py inserts it); bootstrap it here too
# so the module also resolves from inside this folder.
try:
    import shared_llm
except ImportError:  # pragma: no cover - bootstrap only
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import shared_llm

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
# Shared provider constants (single source of truth: shared_llm).
NVIDIA_BASE_URL = shared_llm.NVIDIA_BASE_URL
NVIDIA_DEFAULT_MODEL = shared_llm.NVIDIA_DEFAULT_MODEL
GEMINI_CHAIN_MODEL = shared_llm.GEMINI_CHAIN_MODEL
# Groq multi-model split (§86 — see the module docstring for the
# measured verdicts). Env knobs override the model ids; an empty
# value disables that entry.
GROQ_UTILITY_MODEL_DEFAULT = shared_llm.GROQ_UTILITY_MODEL_DEFAULT
GROQ_FAILOVER_MODEL_DEFAULT = shared_llm.GROQ_FAILOVER_MODEL_DEFAULT
GROQ_FAILOVER_NAME = shared_llm.GROQ_FAILOVER_NAME
# Hidden Qwen output-tokens-per-minute cap (measured 2026-12-06):
# an OTPM 429 waits at least this long, at most OTPM_MAX_WAIT_S.
# §88: these are kept only as documentation of the measured cap —
# _call_provider no longer waits them out (see _OTPMExhausted):
# waiting 60 s inside a request that must fit the function
# timeout is what turned an OTPM 429 into a 3-5 min reply.
OTPM_MIN_WAIT_S = shared_llm.OTPM_MIN_WAIT_S
OTPM_MAX_WAIT_S = shared_llm.OTPM_MAX_WAIT_S
# A plain (non-OTPM) 429 gets at most this one short wait before
# the provider is abandoned for the next one (§88). A provider
# Retry-After longer than this is NOT honoured — the next
# provider answers now, and the capped provider is retried on
# the next message, not this one.
MAX_429_WAIT_S = shared_llm.MAX_429_WAIT_S

# Shared constants (single source of truth: shared_llm).
TIMEOUT_S = shared_llm.TIMEOUT_S
MAX_RETRIES = shared_llm.MAX_RETRIES
_MIN_INTERVAL_S = shared_llm.MIN_INTERVAL_S
PROMPT_CHAR_BUDGET = shared_llm.PROMPT_CHAR_BUDGET


class _OTPMExhausted(shared_llm.OTPMExhausted):
    """An OTPM 429 from one provider: the per-minute output-token
    cap is hit, and the right move is immediate failover to the
    next provider — never a 60-65 s wait inside this request
    (§88). chat() catches it per provider and moves on."""


logger = logging.getLogger(__name__)
# Name of the provider that answered the most recent successful
# chat() call ("primary", "nvidia", "gemini" or "openai"), or None
# before any call has succeeded.
_last_provider: str | None = None
_last_call_at = 0.0


def _clean_env(name: str) -> str:
    """One env var, stripped; empty when unset or blank."""
    return shared_llm.clean_env(name)


def _clean_key(name: str) -> str:
    """One API-key env var: stripped, and empty when unset, blank,
    or a placeholder from .env.example."""
    return shared_llm.clean_key(name, _CHAIN_PLACEHOLDER_KEYS)


def _is_groq_url(base_url: str | None) -> bool:
    """True when the endpoint is Groq (its base_url contains
    groq.com). The test fake https://groq.example.com/v1 does
    NOT contain groq.com, so tests keep the old chain."""
    return shared_llm.is_groq_url(base_url)


def _groq_model(env_name: str, default: str) -> str:
    """One Groq model id, env-overridable. Unset means the
    default; set-but-empty DISABLES that entry (an empty
    GROQ_FAILOVER_MODEL removes the failover, it does not
    silently fall back to the default)."""
    return shared_llm.groq_model(env_name, default)


def _groq_failover_entry(primary) -> dict | None:
    """The Groq-side failover entry (openai/gpt-oss-120b) for a
    Groq primary: same endpoint and key, second model — +1K
    req/day, tried after Qwen and before NVIDIA/Gemini. None
    when the primary is not Groq, the model id is disabled
    (empty GROQ_FAILOVER_MODEL), or the primary already IS the
    failover model. Added directly to the chain, not via _add:
    _add dedupes on (base_url, api_key), which the failover
    shares with the primary."""
    if isinstance(primary, dict):
        primary_dict = primary
    else:  # llm_config.LLMConfig (attribute access)
        primary_dict = {"base_url": primary.base_url,
                        "model": primary.model,
                        "api_key": primary.api_key}
    return shared_llm.groq_failover_entry(primary_dict)


def _throttle(min_interval: float | None = None) -> None:
    """Space LLM calls by `min_interval` (default _MIN_INTERVAL_S).
    §96: intra-request calls pass 0.0 — a request that chains
    several calls must not pay 7 s of throttle per call on top
    of model time, or the throttle alone eats the request
    deadline."""
    global _last_call_at
    _last_call_at = shared_llm.throttle(_last_call_at, min_interval)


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
    primary = resolve_llm_config()
    primary_dict = ({"base_url": primary.base_url,
                     "model": primary.model,
                     "api_key": primary.api_key}
                    if primary is not None else None)
    return shared_llm.build_chain(
        primary_dict, include_groq_failover=True,
        placeholders=_CHAIN_PLACEHOLDER_KEYS)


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


def _guard_prompt_size(messages: list[dict]) -> list[dict]:
    """Cap the total prompt at PROMPT_CHAR_BUDGET chars (see
    shared_llm.guard_prompt_size)."""
    return shared_llm.guard_prompt_size(messages, logger)


_RETRY_AGAIN_RE = shared_llm._RETRY_AGAIN_RE


def _retry_after_seconds(exc: Exception) -> float | None:
    """Seconds the provider asked to wait, from the Retry-After
    header or a "try again in Xs" phrase in the response body /
    error text; None when the provider said nothing usable."""
    return shared_llm.retry_after_seconds(exc)


def _is_otpm_error(exc: Exception) -> bool:
    """True when a 429 is the hidden output-tokens-per-minute
    cap (the body names OTPM / output tokens per minute)."""
    return shared_llm.is_otpm_error(exc)


def _payload(provider: dict, messages: list[dict],
             temperature: float, max_tokens: int | None) -> dict:
    """Chat-completions payload. max_tokens is included only when
    the caller passed one — None leaves the reply length to the
    provider (free reply length)."""
    return shared_llm.payload(provider, messages, temperature,
                              max_tokens)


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
    return shared_llm.call_provider(
        provider, messages, temperature, max_tokens,
        timeout_s=timeout_s, max_attempts=max_attempts,
        throttle_fn=_throttle, min_interval=min_interval,
        throttle=throttle, throttle_mode="first_gated",
        otp_mode="failover", logger=logger)


def chat_utility(messages: list[dict], temperature: float = 0.0,
                 max_tokens: int | None = None,
                 timeout_s: float | None = None,
                 max_attempts: int | None = None,
                 min_interval: float | None = None,
                 per_model_throttle: bool = False) -> str:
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
    content = shared_llm.try_utility_model(
        chain, messages, call_fn=_call_provider,
        guard_fn=_guard_prompt_size, temperature=temperature,
        max_tokens=max_tokens, timeout_s=timeout_s,
        max_attempts=max_attempts, min_interval=min_interval,
        logger=logger)
    if content is not None:
        _last_provider = "groq-utility"
        return content
    return chat(messages, temperature, max_tokens,
                timeout_s=timeout_s, max_attempts=max_attempts,
                min_interval=min_interval,
                per_model_throttle=per_model_throttle)


def chat(messages: list[dict], temperature: float = 0.0,
         max_tokens: int | None = None,
         timeout_s: float | None = None,
         max_attempts: int | None = None,
         min_interval: float | None = None,
         deadline: float | None = None,
         on_token: Callable[[str], None] | None = None,
         exclude: set[str] | frozenset | None = None,
         per_model_throttle: bool = False) -> str:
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

    `deadline` (§100, N-13) is an absolute time.monotonic()
    timestamp for the whole walk — see shared_llm.run_chain:
    the time left is divided by the providers still to try
    (floor 2 s per attempt), so a hung chain fits inside the
    caller's budget instead of multiplying `timeout_s` per
    provider. None (the default) keeps the old behaviour.

    max_tokens=None (the default) sends no cap, so the model is free
    in reply length; pass a value only for calls whose output must
    stay short (JSON, single-question rewrites, translations).
    `min_interval` overrides the 7 s throttle for this call —
    intra-request calls pass 0.0 (§96) so the throttle cannot
    eat the request deadline.

    `on_token` (§perf, streaming): when set, the final reply is
    streamed token-by-token to the callback (see
    shared_llm.run_chain); None (the default) keeps the old
    non-streaming behaviour. `exclude` (Stage B): provider names
    the walk must skip — the libraries reasoning fallback passes
    the just-failed reasoning provider here, so a failed NVIDIA
    attempt is never re-tried by its own fallback. None (the
    default) keeps the old behaviour exactly.
    `per_model_throttle` (§perf): when
    True, the throttle wait is keyed per (provider, model)
    instead of the process-global last call.
    """
    global _last_provider
    chain = resolve_llm_chain()
    content, name = shared_llm.run_chain(
        chain, messages, call_fn=_call_provider,
        guard_fn=_guard_prompt_size, temperature=temperature,
        max_tokens=max_tokens, timeout_s=timeout_s,
        deadline=deadline, on_token=on_token,
        exclude=exclude,
        per_model_throttle=per_model_throttle,
        max_attempts=max_attempts, min_interval=min_interval,
        call_kwargs_for=lambda i, attempted: {"throttle": i == 0},
        no_key_message="No LLM API key is set "
                       "(LLM_API_KEY or OPENAI_API_KEY).",
        logger=logger)
    _last_provider = name
    return content
