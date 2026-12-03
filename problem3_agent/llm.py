"""LLM client: OpenAI-compatible chat completions, temperature 0.

- Timeouts on every call, bounded retries with backoff.
- If no key is set, `available()` is False and callers must use
  their labelled fallback (extractive answer / rule-based extraction)
  instead of inventing an answer.

Endpoint / model / key resolution (`resolve_llm_config`, in this
order — the same order the other problems use, duplicated here so
this problem stays self-contained):

(a) LLM_BASE_URL set: use it as the OpenAI-compatible endpoint,
    with LLM_MODEL (or a default for the key in use) and whichever
    key is set — LLM_API_KEY first, else OPENAI_API_KEY.
(b) Else OPENAI_API_KEY set: the OpenAI default endpoint
    https://api.openai.com/v1, model LLM_MODEL or gpt-4o-mini.
(c) Else LLM_API_KEY set: the Gemini defaults — endpoint
    https://generativelanguage.googleapis.com/v1beta/openai/
    and model gemini-3.5-flash-lite (LLM_MODEL overrides the model).

So setting only LLM_API_KEY keeps the previous default behaviour
(Gemini, gemini-3.5-flash-lite). If both keys are set and no custom
endpoint is given, the OpenAI key wins (rule (b) comes before (c)).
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
                     "your_api_key_here", "your_openai_api_key_here",
                     "<redacted>"}

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_DEFAULT_MODEL = "gemini-3.5-flash-lite"
OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_DEFAULT_MODEL = "gpt-4o-mini"
# Default model when only LLM_API_KEY is set (rule (c)).
DEFAULT_MODEL = GEMINI_DEFAULT_MODEL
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


def resolve_llm_config() -> dict:
    """Resolve the LLM endpoint, model and key from the environment.

    Returns {"base_url": str | None, "model": str, "api_key": str | None}.
    base_url / api_key are None when no usable key is set (the caller
    must then use its labelled fallback). The model is always a
    concrete name, even with no key, so /health can report it.
    Resolution order: (a) LLM_BASE_URL, (b) OPENAI_API_KEY,
    (c) LLM_API_KEY (Gemini defaults). See the module docstring.
    """
    llm_key = _clean_key("LLM_API_KEY")
    openai_key = _clean_key("OPENAI_API_KEY")
    custom_url = _clean_env("LLM_BASE_URL")
    model = _clean_env("LLM_MODEL")
    if custom_url:
        # (a) Custom OpenAI-compatible endpoint, whichever key is set.
        # The model default follows the key in use: a Gemini key
        # keeps the Gemini model, an OpenAI key the OpenAI model.
        default_model = (OPENAI_DEFAULT_MODEL
                         if openai_key and not llm_key
                         else GEMINI_DEFAULT_MODEL)
        return {"base_url": custom_url.rstrip("/"),
                "model": model or default_model,
                "api_key": llm_key or openai_key or None}
    if openai_key:
        # (b) OpenAI key, default endpoint, gpt-4o-mini by default.
        return {"base_url": OPENAI_BASE_URL,
                "model": model or OPENAI_DEFAULT_MODEL,
                "api_key": openai_key}
    if llm_key:
        # (c) Gemini key only: Gemini defaults.
        return {"base_url": GEMINI_BASE_URL,
                "model": model or GEMINI_DEFAULT_MODEL,
                "api_key": llm_key}
    return {"base_url": None,
            "model": model or GEMINI_DEFAULT_MODEL,
            "api_key": None}


def available() -> bool:
    return resolve_llm_config()["api_key"] is not None


def model_name() -> str:
    return resolve_llm_config()["model"]


def chat(messages: list[dict], temperature: float = 0.0,
         max_tokens: int = 1024, min_interval: float | None = None) -> str:
    """Call the chat API once, with bounded retries. Raises on failure.

    A 429 (rate limit) gets a much longer backoff than other errors:
    the 10-query golden set plus 8 invoice extractions fire ~20 calls
    in under a minute, and Gemini's free tier rate-limits that burst.
    min_interval overrides the default 7 s throttle for this call —
    the router passes 2 s (its calls are small and rare), and so do
    the two verification calls (same shape: one small JSON answer);
    content generation keeps 7 s.
    """
    config = resolve_llm_config()
    api_key = config["api_key"]
    if api_key is None:
        raise RuntimeError("LLM_API_KEY is not set.")
    base_url = config["base_url"]
    last_exc: Exception | None = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            _throttle(min_interval)
            resp = httpx.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": config["model"],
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
