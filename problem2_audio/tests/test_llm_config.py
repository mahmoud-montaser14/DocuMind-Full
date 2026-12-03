"""Config-resolution tests for problem2_audio.llm — no real API calls.

Covers the three ways to configure the LLM (Gemini default, OpenAI
key, custom endpoint) plus the no-key fallback, and checks that
chat() actually calls the resolved endpoint with the resolved model
and key. Environment is fully controlled per test: the repo root
.env (placeholder values) is loaded at import, so every test first
clears all four variables.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem2_audio import llm

_VARS = ("LLM_API_KEY", "OPENAI_API_KEY", "LLM_BASE_URL", "LLM_MODEL")
_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
_OPENAI_URL = "https://api.openai.com/v1"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in _VARS:
        monkeypatch.delenv(var, raising=False)


def _set(monkeypatch, **kwargs):
    for key, value in kwargs.items():
        monkeypatch.setenv(key, value)


# --- resolve_llm_config: the three ways + fallback ----------------

def test_gemini_default_only_llm_api_key(monkeypatch):
    """Only LLM_API_KEY set: Gemini defaults, unchanged behaviour."""
    _set(monkeypatch, LLM_API_KEY="real-gemini-key")
    config = llm.resolve_llm_config()
    assert config == {"base_url": _GEMINI_URL.rstrip("/"),
                      "model": "gemini-3.5-flash-lite",
                      "api_key": "real-gemini-key"}, config
    assert llm.available() is True
    assert llm.model_name() == "gemini-3.5-flash-lite"


def test_gemini_default_with_model_override(monkeypatch):
    """LLM_MODEL still overrides the Gemini default model."""
    _set(monkeypatch, LLM_API_KEY="real-gemini-key",
         LLM_MODEL="gemini-2.0-flash")
    config = llm.resolve_llm_config()
    assert config["base_url"] == _GEMINI_URL.rstrip("/")
    assert config["model"] == "gemini-2.0-flash"
    assert config["api_key"] == "real-gemini-key"


def test_openai_key_default_endpoint_and_model(monkeypatch):
    """OPENAI_API_KEY set, no LLM_API_KEY: OpenAI defaults."""
    _set(monkeypatch, OPENAI_API_KEY="real-openai-key")
    config = llm.resolve_llm_config()
    assert config == {"base_url": _OPENAI_URL,
                      "model": "gpt-4o-mini",
                      "api_key": "real-openai-key"}, config
    assert llm.available() is True
    assert llm.model_name() == "gpt-4o-mini"


def test_openai_key_with_model_override(monkeypatch):
    _set(monkeypatch, OPENAI_API_KEY="real-openai-key",
         LLM_MODEL="gpt-4o")
    config = llm.resolve_llm_config()
    assert config["base_url"] == _OPENAI_URL
    assert config["model"] == "gpt-4o"


def test_openai_key_wins_over_llm_key_for_default_endpoint(monkeypatch):
    """Both keys, no custom URL: the OpenAI key selects OpenAI."""
    _set(monkeypatch, LLM_API_KEY="real-gemini-key",
         OPENAI_API_KEY="real-openai-key")
    config = llm.resolve_llm_config()
    assert config["base_url"] == _OPENAI_URL
    assert config["api_key"] == "real-openai-key"


def test_custom_endpoint_with_custom_model_and_llm_key(monkeypatch):
    """LLM_BASE_URL + LLM_MODEL + LLM_API_KEY: custom endpoint wins."""
    _set(monkeypatch, LLM_API_KEY="real-gemini-key",
         LLM_BASE_URL="https://my-endpoint.example.com/v1/",
         LLM_MODEL="my-model")
    config = llm.resolve_llm_config()
    assert config == {"base_url": "https://my-endpoint.example.com/v1",
                      "model": "my-model",
                      "api_key": "real-gemini-key"}, config


def test_custom_endpoint_with_openai_key(monkeypatch):
    """Custom endpoint takes whichever key is set — OPENAI_API_KEY
    works there too; with no LLM_MODEL the model default follows
    the key in use (gpt-4o-mini for an OpenAI key)."""
    _set(monkeypatch, OPENAI_API_KEY="real-openai-key",
         LLM_BASE_URL="https://my-endpoint.example.com/v1")
    config = llm.resolve_llm_config()
    assert config["base_url"] == "https://my-endpoint.example.com/v1"
    assert config["api_key"] == "real-openai-key"
    assert config["model"] == "gpt-4o-mini"


def test_custom_endpoint_beats_openai_default(monkeypatch):
    """LLM_BASE_URL wins even when OPENAI_API_KEY is set."""
    _set(monkeypatch, LLM_API_KEY="real-gemini-key",
         OPENAI_API_KEY="real-openai-key",
         LLM_BASE_URL="https://my-endpoint.example.com/v1")
    config = llm.resolve_llm_config()
    assert config["base_url"] == "https://my-endpoint.example.com/v1"
    assert config["api_key"] == "real-gemini-key"


def test_no_key_fallback(monkeypatch):
    """No key at all: no config, unavailable, default model name,
    chat() raises — the labelled fallback path stays intact."""
    assert llm.resolve_llm_config() is None
    assert llm.available() is False
    assert llm.model_name() == "gemini-3.5-flash-lite"
    with pytest.raises(RuntimeError, match="No LLM API key is set"):
        llm.chat([{"role": "user", "content": "hi"}])


def test_custom_endpoint_without_key_is_still_fallback(monkeypatch):
    """A custom URL alone, with no key, does not enable the LLM."""
    _set(monkeypatch, LLM_BASE_URL="https://my-endpoint.example.com/v1")
    assert llm.resolve_llm_config() is None
    assert llm.available() is False


def test_placeholder_keys_do_not_count(monkeypatch):
    """Placeholder values (as shipped in .env.example) stay in
    fallback mode, for either key."""
    _set(monkeypatch, LLM_API_KEY="your_gemini_api_key_here")
    assert llm.resolve_llm_config() is None
    _set(monkeypatch, OPENAI_API_KEY="your_openai_api_key_here")
    assert llm.resolve_llm_config() is None


def test_empty_values_count_as_unset(monkeypatch):
    _set(monkeypatch, LLM_API_KEY="", OPENAI_API_KEY="",
         LLM_BASE_URL="", LLM_MODEL="")
    assert llm.resolve_llm_config() is None


def test_resolve_accepts_explicit_env_dict():
    """Passing a dict resolves without touching os.environ."""
    config = llm.resolve_llm_config(
        {"OPENAI_API_KEY": "real-openai-key"})
    assert config == {"base_url": _OPENAI_URL,
                      "model": "gpt-4o-mini",
                      "api_key": "real-openai-key"}
    assert llm.resolve_llm_config({}) is None


# --- chat() uses the resolved config (httpx stubbed, no network) ---

class _FakeResponse:
    def raise_for_status(self):
        return None

    def json(self):
        return {"choices": [{"message": {"content": "ok"}}]}


def test_chat_posts_to_resolved_endpoint(monkeypatch):
    """chat() posts to the resolved base_url with the resolved model
    and Bearer key — here the Gemini default."""
    _set(monkeypatch, LLM_API_KEY="real-gemini-key")
    seen = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        seen.update(url=url, headers=headers, json=json)
        return _FakeResponse()

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    monkeypatch.setattr(llm, "_throttle", lambda: None)
    assert llm.chat([{"role": "user", "content": "hi"}]) == "ok"
    assert seen["url"] == _GEMINI_URL.rstrip("/") + "/chat/completions"
    assert seen["headers"] == {"Authorization": "Bearer real-gemini-key"}
    assert seen["json"]["model"] == "gemini-3.5-flash-lite"
    assert seen["json"]["temperature"] == 0.0


def test_chat_posts_to_custom_endpoint(monkeypatch):
    """chat() honours a custom endpoint + custom model + OpenAI key."""
    _set(monkeypatch, OPENAI_API_KEY="real-openai-key",
         LLM_BASE_URL="https://my-endpoint.example.com/v1",
         LLM_MODEL="my-model")
    seen = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        seen.update(url=url, headers=headers, json=json)
        return _FakeResponse()

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    monkeypatch.setattr(llm, "_throttle", lambda: None)
    assert llm.chat([{"role": "user", "content": "hi"}]) == "ok"
    assert seen["url"] == ("https://my-endpoint.example.com/v1"
                           "/chat/completions")
    assert seen["headers"] == {"Authorization": "Bearer real-openai-key"}
    assert seen["json"]["model"] == "my-model"
