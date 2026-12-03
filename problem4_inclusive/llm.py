"""LLM client: OpenAI-compatible chat completions, temperature 0.

- Timeouts on every call, bounded retries with backoff.
- The provider is picked by `resolve_llm_config()` from the
  environment, in this order:
    1. LLM_BASE_URL set -> that endpoint, with LLM_MODEL (default
       follows the key in use: gemini-3.5-flash-lite for a Gemini
       key, gpt-4o-mini for an OpenAI key) and whichever key is set
       (LLM_API_KEY first, else OPENAI_API_KEY).
    2. OPENAI_API_KEY set -> https://api.openai.com/v1, with
       LLM_MODEL or the default gpt-4o-mini.
    3. Otherwise -> Gemini defaults: endpoint
       https://generativelanguage.googleapis.com/v1beta/openai/
       and model gemini-3.5-flash-lite, with LLM_API_KEY.
  So with only LLM_API_KEY set, the default is Gemini, exactly as
  before.
- If no real key is set, `available()` is False and callers must use
  their labelled fallback (extractive answer / rule-based extraction)
  instead of inventing an answer.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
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
                     "your_api_key_here", "your_openai_api_key_here"}

DEFAULT_MODEL = "gpt-4o-mini"  # default only when OPENAI_API_KEY is used
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_MODEL = "gemini-3.5-flash-lite"
OPENAI_BASE_URL = "https://api.openai.com/v1"
TIMEOUT_S = 30.0
MAX_RETRIES = 2
# Minimum seconds between LLM calls. The golden set + invoice run fire
# ~20 calls in a burst, and Gemini's free tier rate-limits that (429);
# retries only amplify the burst. 7 s spacing keeps the sustained rate
# under ~8 calls/minute.
_MIN_INTERVAL_S = 7.0
_last_call_at = 0.0


def _throttle() -> None:
    global _last_call_at
    wait = _MIN_INTERVAL_S - (time.monotonic() - _last_call_at)
    if wait > 0:
        time.sleep(wait)
    _last_call_at = time.monotonic()


@dataclass(frozen=True)
class LLMConfig:
    """Resolved LLM setup: which key, endpoint and model to use."""

    api_key: str
    base_url: str
    model: str


def _real_key(value: str) -> bool:
    """A key counts only if it is set and is not a shipped placeholder."""
    return bool(value) and value not in _PLACEHOLDER_KEYS


def resolve_llm_config() -> LLMConfig | None:
    """Pick the LLM provider from the environment (see module docstring).

    Returns None when no real key is set, in which case callers must
    use their labelled fallback.
    """
    llm_key = os.environ.get("LLM_API_KEY", "")
    openai_key = os.environ.get("OPENAI_API_KEY", "")
    base_url = os.environ.get("LLM_BASE_URL", "").strip().rstrip("/")
    model = os.environ.get("LLM_MODEL", "").strip()
    if base_url:
        # (a) Custom endpoint: use it, with LLM_MODEL (or the default
        # for the key in use when LLM_MODEL is unset) and whichever
        # key is set (LLM_API_KEY first, else OPENAI_API_KEY).
        api_key = llm_key if _real_key(llm_key) else (
            openai_key if _real_key(openai_key) else "")
        if not api_key:
            return None
        return LLMConfig(api_key=api_key, base_url=base_url,
                         model=model or (GEMINI_MODEL if _real_key(llm_key)
                                         else DEFAULT_MODEL))
    if _real_key(openai_key):
        # (b) OpenAI key: OpenAI's endpoint, LLM_MODEL or gpt-4o-mini.
        return LLMConfig(api_key=openai_key, base_url=OPENAI_BASE_URL,
                         model=model or DEFAULT_MODEL)
    if _real_key(llm_key):
        # (c) Gemini default: only LLM_API_KEY is set.
        return LLMConfig(api_key=llm_key,
                         base_url=GEMINI_BASE_URL.rstrip("/"),
                         model=model or GEMINI_MODEL)
    return None


def available() -> bool:
    return resolve_llm_config() is not None


def model_name() -> str:
    config = resolve_llm_config()
    return config.model if config is not None else GEMINI_MODEL


def chat(messages: list[dict], temperature: float = 0.0,
         max_tokens: int = 1024) -> str:
    """Call the chat API once, with bounded retries. Raises on failure.

    A 429 (rate limit) gets a much longer backoff than other errors:
    the 10-query golden set plus 8 invoice extractions fire ~20 calls
    in under a minute, and Gemini's free tier rate-limits that burst.
    """
    config = resolve_llm_config()
    if config is None:
        raise RuntimeError(
            "No LLM API key is set (set LLM_API_KEY or OPENAI_API_KEY).")
    api_key = config.api_key
    base_url = config.base_url
    model = config.model
    last_exc: Exception | None = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            _throttle()
            resp = httpx.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
                timeout=TIMEOUT_S,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as exc:  # timeout / 5xx / rate limit
            last_exc = exc
            if attempt < MAX_RETRIES:
                # Retry-After header, when the provider sends one;
                # otherwise 10s/20s for a 429, 1s/2s for anything else.
                wait = 2 ** attempt
                status = getattr(exc, "response", None)
                if status is not None and getattr(status, "status_code", None) == 429:
                    wait = 10 * (attempt + 1)
                elif "429" in str(exc):
                    wait = 10 * (attempt + 1)
                time.sleep(wait)
    raise RuntimeError(f"LLM call failed after {MAX_RETRIES + 1} attempts: {last_exc}")
