"""LLM configuration resolver (Problem 1 only, self-contained).

One place decides which endpoint, model and key the LLM client
uses, from environment variables (.env is loaded by llm.py on
import; real environment variables always win over .env).

Resolution order:
  (a) LLM_BASE_URL is set -> use it as the OpenAI-compatible
      endpoint, with LLM_MODEL (default follows the key in use:
      gemini-3.5-flash-lite for a Gemini key, gpt-4o-mini for an
      OpenAI key) and whichever key is set (LLM_API_KEY first,
      else OPENAI_API_KEY).
  (b) Else OPENAI_API_KEY is set -> OpenAI default endpoint
      https://api.openai.com/v1, LLM_MODEL or gpt-4o-mini.
  (c) Else LLM_API_KEY is set -> Gemini defaults: endpoint
      https://generativelanguage.googleapis.com/v1beta/openai/
      and model gemini-3.5-flash-lite.
  If no key is set at all, resolve_llm_config() returns None and
  callers stay in their labelled fallback mode (no LLM).

Default behaviour is unchanged when only LLM_API_KEY is set:
Gemini endpoint + gemini-3.5-flash-lite.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_DEFAULT_MODEL = "gemini-3.5-flash-lite"
OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_DEFAULT_MODEL = "gpt-4o-mini"

# Placeholder values shipped in .env.example / .env do not count as a
# real key: with a placeholder the app must stay in fallback mode.
_PLACEHOLDER_KEYS = {"your_gemini_api_key_here", "your_api_key",
                     "your_api_key_here", "your_openai_api_key_here"}


@dataclass(frozen=True)
class LLMConfig:
    """Resolved LLM settings: endpoint, model and key to use."""
    base_url: str
    model: str
    api_key: str


def _real_key(name: str) -> str:
    """Value of an env var, or "" if unset, blank or a placeholder."""
    value = os.environ.get(name, "").strip()
    return "" if value in _PLACEHOLDER_KEYS else value


def resolve_llm_config() -> LLMConfig | None:
    """Resolve endpoint/model/key per the order above.

    Returns None when no real key is set (any path needs a key).
    """
    llm_key = _real_key("LLM_API_KEY")
    openai_key = _real_key("OPENAI_API_KEY")
    key = llm_key or openai_key
    if not key:
        return None

    base_url = os.environ.get("LLM_BASE_URL", "").strip()
    model = os.environ.get("LLM_MODEL", "").strip()
    if base_url:
        # (a) Custom endpoint: whichever key is set; explicit model,
        # or the default for the key in use.
        return LLMConfig(base_url=base_url.rstrip("/"),
                         model=model or (GEMINI_DEFAULT_MODEL if llm_key
                                         else OPENAI_DEFAULT_MODEL),
                         api_key=key)
    if openai_key:
        # (b) OpenAI key, no custom endpoint.
        return LLMConfig(base_url=OPENAI_BASE_URL,
                         model=model or OPENAI_DEFAULT_MODEL,
                         api_key=openai_key)
    # (c) Gemini defaults: only LLM_API_KEY is set.
    return LLMConfig(base_url=GEMINI_BASE_URL.rstrip("/"),
                     model=model or GEMINI_DEFAULT_MODEL,
                     api_key=llm_key)
