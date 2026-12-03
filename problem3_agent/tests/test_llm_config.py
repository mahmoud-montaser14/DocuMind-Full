"""LLM config resolution tests — no real API calls.

Pins `problem3_agent.llm.resolve_llm_config` and the `chat()` wiring
that uses it: Gemini default, OpenAI key, custom endpoint + custom
model, and the no-key fallback. Every test clears all four variables
first (the repo root .env and a live-test run may otherwise leak a
real key into the environment), then sets only what it means to.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem3_agent import llm

_CONFIG_VARS = ("LLM_API_KEY", "OPENAI_API_KEY", "LLM_BASE_URL", "LLM_MODEL")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in _CONFIG_VARS:
        monkeypatch.delenv(name, raising=False)
    yield


def _config(monkeypatch, **values):
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    return llm.resolve_llm_config()


def test_gemini_default_only_llm_key(monkeypatch):
    """Only LLM_API_KEY set: Gemini endpoint + gemini-3.5-flash-lite —
    the previous default behaviour, unchanged."""
    cfg = _config(monkeypatch, LLM_API_KEY="sk-test-gemini")
    assert cfg == {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
                   "model": "gemini-3.5-flash-lite",
                   "api_key": "sk-test-gemini"}
    assert llm.available() is True
    assert llm.model_name() == "gemini-3.5-flash-lite"


def test_gemini_explicit_model(monkeypatch):
    cfg = _config(monkeypatch, LLM_API_KEY="sk-test-gemini",
                  LLM_MODEL="gemini-2.0-flash")
    assert cfg["base_url"] == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert cfg["model"] == "gemini-2.0-flash"
    assert cfg["api_key"] == "sk-test-gemini"


def test_openai_key(monkeypatch):
    """Only OPENAI_API_KEY set: OpenAI endpoint + gpt-4o-mini."""
    cfg = _config(monkeypatch, OPENAI_API_KEY="sk-test-openai")
    assert cfg == {"base_url": "https://api.openai.com/v1",
                   "model": "gpt-4o-mini",
                   "api_key": "sk-test-openai"}
    assert llm.available() is True
    assert llm.model_name() == "gpt-4o-mini"


def test_openai_key_explicit_model(monkeypatch):
    cfg = _config(monkeypatch, OPENAI_API_KEY="sk-test-openai",
                  LLM_MODEL="gpt-4o")
    assert cfg["base_url"] == "https://api.openai.com/v1"
    assert cfg["model"] == "gpt-4o"


def test_both_keys_no_custom_url_openai_wins(monkeypatch):
    """Both keys, no custom endpoint: rule (b) comes before rule (c),
    so the OpenAI key wins."""
    cfg = _config(monkeypatch, LLM_API_KEY="sk-test-gemini",
                  OPENAI_API_KEY="sk-test-openai")
    assert cfg["base_url"] == "https://api.openai.com/v1"
    assert cfg["model"] == "gpt-4o-mini"
    assert cfg["api_key"] == "sk-test-openai"


def test_custom_endpoint_with_llm_key_and_model(monkeypatch):
    """Custom endpoint + custom model + Gemini key: the endpoint and
    model are used as given (trailing slash stripped)."""
    cfg = _config(monkeypatch,
                  LLM_BASE_URL="https://custom.example.com/v1/",
                  LLM_API_KEY="sk-test-custom",
                  LLM_MODEL="my-model")
    assert cfg == {"base_url": "https://custom.example.com/v1",
                   "model": "my-model",
                   "api_key": "sk-test-custom"}
    assert llm.available() is True


def test_custom_endpoint_with_openai_key(monkeypatch):
    """A custom endpoint may use either key — here the OpenAI one."""
    cfg = _config(monkeypatch,
                  LLM_BASE_URL="https://custom.example.com/v1",
                  OPENAI_API_KEY="sk-test-openai",
                  LLM_MODEL="my-model")
    assert cfg["base_url"] == "https://custom.example.com/v1"
    assert cfg["model"] == "my-model"
    assert cfg["api_key"] == "sk-test-openai"


def test_custom_endpoint_beats_openai_key(monkeypatch):
    """A custom endpoint wins over the OpenAI default endpoint."""
    cfg = _config(monkeypatch,
                  LLM_BASE_URL="https://custom.example.com/v1",
                  OPENAI_API_KEY="sk-test-openai")
    assert cfg["base_url"] == "https://custom.example.com/v1"
    assert cfg["api_key"] == "sk-test-openai"


def test_custom_endpoint_default_model_follows_key(monkeypatch):
    """Custom endpoint, no LLM_MODEL: the model default follows the
    key in use (Gemini model for a Gemini key, OpenAI model for an
    OpenAI key)."""
    gemini = _config(monkeypatch,
                     LLM_BASE_URL="https://custom.example.com/v1",
                     LLM_API_KEY="sk-test-gemini")
    assert gemini["model"] == "gemini-3.5-flash-lite"
    monkeypatch.delenv("LLM_API_KEY")
    openai = _config(monkeypatch,
                     LLM_BASE_URL="https://custom.example.com/v1",
                     OPENAI_API_KEY="sk-test-openai")
    assert openai["model"] == "gpt-4o-mini"


def test_no_key_fallback(monkeypatch):
    """No key at all: not available, no endpoint, chat() refuses
    before any HTTP call — the labelled fallback path."""
    cfg = _config(monkeypatch)
    assert cfg == {"base_url": None,
                   "model": "gemini-3.5-flash-lite",
                   "api_key": None}
    assert llm.available() is False
    assert llm.model_name() == "gemini-3.5-flash-lite"
    with pytest.raises(RuntimeError, match="LLM_API_KEY is not set"):
        llm.chat([{"role": "user", "content": "hi"}], min_interval=0.0)


def test_custom_url_without_key_is_not_available(monkeypatch):
    cfg = _config(monkeypatch,
                  LLM_BASE_URL="https://custom.example.com/v1",
                  LLM_MODEL="my-model")
    assert cfg["api_key"] is None
    assert llm.available() is False


def test_placeholder_keys_do_not_count(monkeypatch):
    """Placeholder values from .env.example are not real keys."""
    for name, value in (("LLM_API_KEY", "your_gemini_api_key_here"),
                        ("OPENAI_API_KEY", "your_openai_api_key_here"),
                        ("LLM_API_KEY", "your_api_key_here")):
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv(name, value)
        assert llm.available() is False, name


def test_chat_uses_resolved_config(monkeypatch):
    """chat() posts to the resolved endpoint with the resolved model
    and key — stubbed httpx, so no network call happens."""
    captured = {}

    class _FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "hello"}}]}

    def _fake_post(url, headers, json, timeout):
        captured.update(url=url, headers=headers, json=json,
                        timeout=timeout)
        return _FakeResponse()

    monkeypatch.setattr(llm.httpx, "post", _fake_post)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o")
    assert llm.chat([{"role": "user", "content": "hi"}],
                    min_interval=0.0) == "hello"
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["headers"] == {"Authorization": "Bearer sk-test-openai"}
    assert captured["json"]["model"] == "gpt-4o"
    assert captured["json"]["messages"] == [{"role": "user", "content": "hi"}]
