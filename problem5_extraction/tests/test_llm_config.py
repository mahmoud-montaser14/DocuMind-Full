"""LLM config-resolution tests — no real API calls.

Covers resolve_llm_config() in problem5_extraction.llm: Gemini
default, OpenAI key, custom endpoint + custom model, and the no-key
fallback. Every test clears the four config vars first, because a
.env at the repo root may set them when the suite runs locally.
Run: pytest -q tests/test_llm_config.py (from problem5_extraction/).
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem5_extraction import llm

_CONFIG_VARS = ("LLM_API_KEY", "OPENAI_API_KEY", "LLM_BASE_URL", "LLM_MODEL")

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
OPENAI_URL = "https://api.openai.com/v1"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in _CONFIG_VARS:
        monkeypatch.delenv(var, raising=False)


def test_gemini_default_only_llm_api_key(monkeypatch):
    """Bare LLM_API_KEY (the documented default) -> Gemini endpoint
    and gemini-3.5-flash-lite, unchanged default behaviour."""
    monkeypatch.setenv("LLM_API_KEY", "test-gemini-key")
    cfg = llm.resolve_llm_config()
    assert cfg == {"base_url": GEMINI_URL,
                   "model": "gemini-3.5-flash-lite",
                   "api_key": "test-gemini-key"}
    assert llm.available() is True
    assert llm.model_name() == "gemini-3.5-flash-lite"


def test_gemini_default_llm_model_overrides(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-gemini-key")
    monkeypatch.setenv("LLM_MODEL", "gemini-3-flash-preview")
    cfg = llm.resolve_llm_config()
    assert cfg["base_url"] == GEMINI_URL
    assert cfg["model"] == "gemini-3-flash-preview"


def test_openai_key(monkeypatch):
    """OPENAI_API_KEY alone -> OpenAI endpoint, gpt-4o-mini default."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    cfg = llm.resolve_llm_config()
    assert cfg == {"base_url": OPENAI_URL, "model": "gpt-4o-mini",
                   "api_key": "test-openai-key"}
    assert llm.available() is True
    assert llm.model_name() == "gpt-4o-mini"


def test_openai_key_with_custom_model(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o")
    assert llm.resolve_llm_config()["model"] == "gpt-4o"


def test_custom_endpoint_with_llm_key(monkeypatch):
    """LLM_BASE_URL set -> that endpoint, LLM_MODEL, LLM_API_KEY."""
    monkeypatch.setenv("LLM_BASE_URL", "https://custom.example.com/v1/")
    monkeypatch.setenv("LLM_MODEL", "my-model")
    monkeypatch.setenv("LLM_API_KEY", "test-custom-key")
    cfg = llm.resolve_llm_config()
    assert cfg == {"base_url": "https://custom.example.com/v1",
                   "model": "my-model", "api_key": "test-custom-key"}


def test_custom_endpoint_with_openai_key(monkeypatch):
    """LLM_BASE_URL set + only OPENAI_API_KEY -> custom endpoint
    with the OpenAI key."""
    monkeypatch.setenv("LLM_BASE_URL", "https://custom.example.com/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    cfg = llm.resolve_llm_config()
    assert cfg["base_url"] == "https://custom.example.com/v1"
    assert cfg["api_key"] == "test-openai-key"


def test_custom_endpoint_prefers_llm_key(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://custom.example.com/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-llm-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    assert llm.resolve_llm_config()["api_key"] == "test-llm-key"


def test_custom_endpoint_no_key_is_fallback(monkeypatch):
    """LLM_BASE_URL alone, no key anywhere -> no config, fallback."""
    monkeypatch.setenv("LLM_BASE_URL", "https://custom.example.com/v1")
    assert llm.resolve_llm_config() is None
    assert llm.available() is False


def test_no_key_fallback():
    """No key at all -> None / unavailable; callers stay in the
    rule-based fallback (English + Arabic regex, no LLM)."""
    assert llm.resolve_llm_config() is None
    assert llm.available() is False
    with pytest.raises(RuntimeError, match="No LLM API key"):
        llm.chat([{"role": "user", "content": "hi"}])


def test_placeholder_key_is_fallback(monkeypatch):
    """A placeholder from .env.example does not count as a key."""
    monkeypatch.setenv("LLM_API_KEY", "your_gemini_api_key_here")
    monkeypatch.setenv("OPENAI_API_KEY", "your_openai_api_key_here")
    assert llm.resolve_llm_config() is None
    assert llm.available() is False


def test_chat_uses_resolved_config(monkeypatch):
    """chat() posts to the resolved endpoint with the resolved model
    and key — verified with a stubbed httpx.post, no network."""
    monkeypatch.setenv("LLM_API_KEY", "test-gemini-key")
    monkeypatch.setattr(llm, "_MIN_INTERVAL_S", 0.0)

    seen = {}

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    def _fake_post(url, headers, json, timeout):
        seen.update(url=url, headers=headers, json=json, timeout=timeout)
        return _Resp()

    monkeypatch.setattr(llm.httpx, "post", _fake_post)
    assert llm.chat([{"role": "user", "content": "hi"}]) == "ok"
    assert seen["url"] == GEMINI_URL + "/chat/completions"
    assert seen["headers"] == {"Authorization": "Bearer test-gemini-key"}
    assert seen["json"]["model"] == "gemini-3.5-flash-lite"
    assert seen["json"]["temperature"] == 0.0


def test_custom_endpoint_default_model_follows_llm_key(monkeypatch):
    """Custom endpoint + LLM_API_KEY, no LLM_MODEL -> the Gemini
    model is the default for a Gemini key."""
    monkeypatch.setenv("LLM_BASE_URL", "https://custom.example.com/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-custom-key")
    cfg = llm.resolve_llm_config()
    assert cfg == {"base_url": "https://custom.example.com/v1",
                   "model": "gemini-3.5-flash-lite",
                   "api_key": "test-custom-key"}


def test_custom_endpoint_default_model_follows_openai_key(monkeypatch):
    """Custom endpoint + only OPENAI_API_KEY, no LLM_MODEL -> the
    OpenAI model is the default for an OpenAI key."""
    monkeypatch.setenv("LLM_BASE_URL", "https://custom.example.com/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    cfg = llm.resolve_llm_config()
    assert cfg == {"base_url": "https://custom.example.com/v1",
                   "model": "gpt-4o-mini",
                   "api_key": "test-openai-key"}
