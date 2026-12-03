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
"""
from __future__ import annotations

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
                     "your_api_key_here", "your_openai_api_key_here"}

DEFAULT_MODEL = "gemini-3.5-flash-lite"
GEMINI_DEFAULT_MODEL = "gemini-3.5-flash-lite"
OPENAI_DEFAULT_MODEL = "gpt-4o-mini"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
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


def available() -> bool:
    return resolve_llm_config() is not None


def model_name() -> str:
    config = resolve_llm_config()
    return config["model"] if config is not None else DEFAULT_MODEL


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
    api_key = config["api_key"]
    base_url = config["base_url"]
    model = config["model"]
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
