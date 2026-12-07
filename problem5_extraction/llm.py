"""LLM client: OpenAI-compatible chat completions, temperature 0.

- Timeouts on every call, bounded retries with backoff.
- Endpoint / model / key are resolved by `resolve_llm_config()`:
    (a) LLM_BASE_URL set -> that endpoint, LLM_MODEL (default
        gpt-4o-mini), key LLM_API_KEY or OPENAI_API_KEY;
    (b) OPENAI_API_KEY set -> https://api.openai.com/v1, LLM_MODEL
        (default gpt-4o-mini);
    (c) LLM_API_KEY set -> Gemini defaults, endpoint
        https://generativelanguage.googleapis.com/v1beta/openai/
        and model gemini-3.5-flash-lite.
  So a bare LLM_API_KEY (the documented default) talks to Gemini.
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

§98 (N-27): the shared core (provider failover, retries,
prompt-size guard, throttle) lives in shared_llm.py at the
repo root; this module keeps only its own config resolution
and its per-copy constants. Same providers, same order,
same fallbacks — the engine is shared, the behaviour is not
changed.
"""
from __future__ import annotations

import logging
import os
import sys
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

# Defaults for the three configuration ways (see resolve_llm_config).
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_MODEL = "gemini-3.5-flash-lite"
OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_MODEL = OPENAI_MODEL
# Text-LLM failover chain (decision 66). NVIDIA's default model is
# the small Nemotron reasoning model: the larger Mistral Large 4
# reasons so long that a normal question exceeds the 30 s call
# timeout (measured live 2026-12-04: trivial prompt 21 s, realistic
# prompt >120 s with no reply), while Nemotron answers the same
# question in ~2 s. NVIDIA_MODEL overrides it.
# Shared provider constants (single source of truth: shared_llm).
NVIDIA_BASE_URL = shared_llm.NVIDIA_BASE_URL
NVIDIA_DEFAULT_MODEL = shared_llm.NVIDIA_DEFAULT_MODEL
# Gemini chain entry: hardcoded — there is no GEMINI_TEXT_MODEL knob
# anywhere in the codebase (gemini-3.5-flash-lite is also the
# grounding model in problem3_agent/search.py). LLM_MODEL is NOT
# reused here: in production it names the Groq model, which Gemini
# would reject.
GEMINI_CHAIN_MODEL = shared_llm.GEMINI_CHAIN_MODEL

# Shared constants (single source of truth: shared_llm).
TIMEOUT_S = shared_llm.TIMEOUT_S
MAX_RETRIES = shared_llm.MAX_RETRIES
_MIN_INTERVAL_S = shared_llm.MIN_INTERVAL_S
PROMPT_CHAR_BUDGET = shared_llm.PROMPT_CHAR_BUDGET

logger = logging.getLogger(__name__)
# Name of the provider that answered the most recent successful
# chat() call ("primary", "nvidia", "gemini" or "openai"), or None
# before any call has succeeded.
_last_provider: str | None = None
_last_call_at = 0.0


def _throttle(min_interval: float | None = None) -> None:
    """Space LLM calls by `min_interval` (default 7 s). The clock
    is this module's own global (tests set llm._last_call_at
    directly and patch llm._throttle)."""
    global _last_call_at
    _last_call_at = shared_llm.throttle(_last_call_at, min_interval)


def _real_key(name: str) -> str:
    """Value of env var `name`, or "" when unset, blank, or a
    placeholder from .env.example."""
    key = os.environ.get(name, "")
    return key if key and key not in _PLACEHOLDER_KEYS else ""


def _clean_env(name: str) -> str:
    """One env var, stripped; empty when unset or blank."""
    return shared_llm.clean_env(name)


def resolve_llm_config() -> dict | None:
    """Resolve the LLM endpoint / model / key from the environment.

    Resolution order (first match wins):
      (a) LLM_BASE_URL set -> that OpenAI-compatible endpoint, model
          LLM_MODEL (default follows the key in use:
          gemini-3.5-flash-lite for a Gemini key, gpt-4o-mini for an
          OpenAI key), key LLM_API_KEY if set, else OPENAI_API_KEY.
      (b) OPENAI_API_KEY set -> OpenAI default endpoint
          https://api.openai.com/v1, model LLM_MODEL (default
          gpt-4o-mini).
      (c) LLM_API_KEY set -> Gemini defaults: endpoint
          https://generativelanguage.googleapis.com/v1beta/openai/
          and model gemini-3.5-flash-lite (LLM_MODEL overrides the
          model).
    Returns None when no real key is set at all — the caller then
    stays in its labelled fallback mode.
    """
    llm_key = _real_key("LLM_API_KEY")
    openai_key = _real_key("OPENAI_API_KEY")
    base_url = os.environ.get("LLM_BASE_URL", "").strip()
    model = os.environ.get("LLM_MODEL", "").strip()
    if base_url:
        key = llm_key or openai_key
        if not key:
            return None
        return {"base_url": base_url.rstrip("/"),
                "model": model or (GEMINI_MODEL if llm_key else OPENAI_MODEL),
                "api_key": key}
    if openai_key:
        return {"base_url": OPENAI_BASE_URL,
                "model": model or OPENAI_MODEL, "api_key": openai_key}
    if llm_key:
        return {"base_url": GEMINI_BASE_URL,
                "model": model or GEMINI_MODEL, "api_key": llm_key}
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
    return shared_llm.build_chain(
        resolve_llm_config(), include_groq_failover=False,
        placeholders=_PLACEHOLDER_KEYS)


def available() -> bool:
    return bool(resolve_llm_chain())


def model_name() -> str:
    chain = resolve_llm_chain()
    return chain[0]["model"] if chain else GEMINI_MODEL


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
                   min_interval: float | None = None) -> str:
    """One provider, with the existing bounded retries. Returns the
    reply content; raises on failure. A 429 (rate limit) gets a much
    longer backoff than other errors. A None/blank reply counts as
    failure (the chain moves on) instead of returning None to a
    caller that expects a string. max_tokens=None sends no cap,
    so the reply length is the provider's default (free reply
    length); callers whose output must stay short pass a value.
    This copy throttles before EVERY attempt (retries included)
    and has no OTPM handling (legacy behaviour, unchanged)."""
    return shared_llm.call_provider(
        provider, messages, temperature, max_tokens,
        timeout_s=timeout_s, max_attempts=max_attempts,
        throttle_fn=_throttle, min_interval=min_interval,
        throttle_mode="every", otp_mode="legacy", logger=logger)


def chat(messages: list[dict], temperature: float = 0.0,
         max_tokens: int | None = None,
         timeout_s: float | None = None,
         max_attempts: int | None = None,
         min_interval: float | None = None,
         deadline: float | None = None) -> str:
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

    `deadline` (§100, N-13) is an absolute time.monotonic()
    timestamp for the whole walk — see shared_llm.run_chain:
    the time left is divided by the providers still to try
    (floor 2 s per attempt), so a hung chain fits inside the
    caller's budget instead of multiplying `timeout_s` per
    provider. None (the default) keeps the old behaviour.
    """
    global _last_provider
    chain = resolve_llm_chain()
    content, name = shared_llm.run_chain(
        chain, messages, call_fn=_call_provider,
        guard_fn=_guard_prompt_size, temperature=temperature,
        max_tokens=max_tokens, timeout_s=timeout_s,
        deadline=deadline,
        max_attempts=max_attempts, min_interval=min_interval,
        no_key_message="No LLM API key is set "
                       "(LLM_API_KEY or OPENAI_API_KEY).",
        logger=logger)
    _last_provider = name
    return content
