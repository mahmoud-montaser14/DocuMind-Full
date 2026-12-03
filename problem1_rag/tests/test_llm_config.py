"""LLM config resolution tests (Problem 1) — no real API calls.

Covers llm_config.resolve_llm_config() and the llm.py surface that
reads it (available() / model_name()): Gemini default, OpenAI key,
custom endpoint + custom model, and the no-key fallback.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag import llm
from problem1_rag.llm_config import (
    GEMINI_BASE_URL,
    GEMINI_DEFAULT_MODEL,
    OPENAI_BASE_URL,
    OPENAI_DEFAULT_MODEL,
    resolve_llm_config,
)

_VARS = ("LLM_API_KEY", "OPENAI_API_KEY", "LLM_BASE_URL", "LLM_MODEL")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Every test starts with none of the LLM variables set, so a
    stray .env / shell value can never leak into a case."""
    for name in _VARS:
        monkeypatch.delenv(name, raising=False)
    yield


def test_gemini_default_only_llm_api_key(monkeypatch):
    """Default behaviour, unchanged: only LLM_API_KEY set -> Gemini
    endpoint + gemini-3.5-flash-lite."""
    monkeypatch.setenv("LLM_API_KEY", "gemini-key")
    config = resolve_llm_config()
    assert config is not None
    assert config.base_url == GEMINI_BASE_URL.rstrip("/")
    assert config.model == GEMINI_DEFAULT_MODEL
    assert config.api_key == "gemini-key"
    assert llm.available()
    assert llm.model_name() == GEMINI_DEFAULT_MODEL


def test_gemini_default_with_explicit_model(monkeypatch):
    """LLM_API_KEY + LLM_MODEL -> Gemini endpoint, chosen model."""
    monkeypatch.setenv("LLM_API_KEY", "gemini-key")
    monkeypatch.setenv("LLM_MODEL", "gemini-2.5-flash")
    config = resolve_llm_config()
    assert config is not None
    assert config.base_url == GEMINI_BASE_URL.rstrip("/")
    assert config.model == "gemini-2.5-flash"
    assert llm.model_name() == "gemini-2.5-flash"


def test_openai_key(monkeypatch):
    """Only OPENAI_API_KEY set -> OpenAI default endpoint +
    gpt-4o-mini."""
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    config = resolve_llm_config()
    assert config is not None
    assert config.base_url == OPENAI_BASE_URL
    assert config.model == OPENAI_DEFAULT_MODEL
    assert config.api_key == "openai-key"
    assert llm.available()
    assert llm.model_name() == OPENAI_DEFAULT_MODEL


def test_openai_key_with_explicit_model(monkeypatch):
    """OPENAI_API_KEY + LLM_MODEL -> OpenAI endpoint, chosen model."""
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o")
    config = resolve_llm_config()
    assert config is not None
    assert config.base_url == OPENAI_BASE_URL
    assert config.model == "gpt-4o"


def test_custom_endpoint_with_llm_key(monkeypatch):
    """LLM_BASE_URL + LLM_API_KEY + LLM_MODEL -> custom endpoint,
    custom model, the LLM key."""
    monkeypatch.setenv("LLM_API_KEY", "custom-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example.com/v1/")
    monkeypatch.setenv("LLM_MODEL", "my-model")
    config = resolve_llm_config()
    assert config is not None
    assert config.base_url == "https://llm.example.com/v1"
    assert config.model == "my-model"
    assert config.api_key == "custom-key"


def test_custom_endpoint_with_openai_key(monkeypatch):
    """LLM_BASE_URL + OPENAI_API_KEY -> custom endpoint, the OpenAI
    key (LLM_API_KEY wins when both keys are set)."""
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://proxy.example.com/v1")
    monkeypatch.setenv("LLM_MODEL", "proxy-model")
    config = resolve_llm_config()
    assert config is not None
    assert config.base_url == "https://proxy.example.com/v1"
    assert config.model == "proxy-model"
    assert config.api_key == "openai-key"

    monkeypatch.setenv("LLM_API_KEY", "llm-key")
    assert resolve_llm_config().api_key == "llm-key"


def test_custom_endpoint_beats_openai_key(monkeypatch):
    """LLM_BASE_URL wins over the OpenAI default endpoint even when
    only OPENAI_API_KEY is set."""
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://proxy.example.com/v1")
    config = resolve_llm_config()
    assert config is not None
    assert config.base_url == "https://proxy.example.com/v1"
    assert config.model == OPENAI_DEFAULT_MODEL


def test_no_key_fallback(monkeypatch):
    """No key at all -> None, llm.available() False: the existing
    labelled fallback behaviour, unchanged."""
    assert resolve_llm_config() is None
    assert not llm.available()
    with pytest.raises(RuntimeError, match="No LLM API key"):
        llm.chat([{"role": "user", "content": "hi"}])


def test_no_key_with_base_url_and_model_still_fallback(monkeypatch):
    """A custom endpoint/model without any key is still fallback —
    a key is required on every path."""
    monkeypatch.setenv("LLM_BASE_URL", "https://proxy.example.com/v1")
    monkeypatch.setenv("LLM_MODEL", "proxy-model")
    assert resolve_llm_config() is None
    assert not llm.available()


def test_placeholder_keys_do_not_count(monkeypatch):
    """Placeholder values from .env.example never enable the LLM."""
    monkeypatch.setenv("LLM_API_KEY", "your_gemini_api_key_here")
    assert resolve_llm_config() is None
    assert not llm.available()

    monkeypatch.setenv("OPENAI_API_KEY", "your_openai_api_key_here")
    assert resolve_llm_config() is None
    assert not llm.available()


def test_custom_endpoint_default_model_follows_llm_key(monkeypatch):
    """Custom endpoint + LLM_API_KEY, no LLM_MODEL -> the Gemini
    model is the default for a Gemini key."""
    monkeypatch.setenv("LLM_API_KEY", "gemini-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://proxy.example.com/v1")
    config = resolve_llm_config()
    assert config is not None
    assert config.base_url == "https://proxy.example.com/v1"
    assert config.model == GEMINI_DEFAULT_MODEL
    assert config.api_key == "gemini-key"


def test_custom_endpoint_default_model_follows_openai_key(monkeypatch):
    """Custom endpoint + only OPENAI_API_KEY, no LLM_MODEL -> the
    OpenAI model is the default for an OpenAI key."""
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://proxy.example.com/v1")
    config = resolve_llm_config()
    assert config is not None
    assert config.base_url == "https://proxy.example.com/v1"
    assert config.model == OPENAI_DEFAULT_MODEL
    assert config.api_key == "openai-key"
