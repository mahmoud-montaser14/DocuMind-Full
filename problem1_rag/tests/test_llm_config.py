"""LLM config resolution tests (Problem 1) — no real API calls.

Covers llm_config.resolve_llm_config() and the llm.py surface that
reads it (available() / model_name()): Gemini default, OpenAI key,
custom endpoint + custom model, and the no-key fallback.
"""
import sys
import time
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

_VARS = ("LLM_API_KEY", "OPENAI_API_KEY", "LLM_BASE_URL", "LLM_MODEL",
         "NVIDIA_API_KEY", "NVIDIA_MODEL", "GEMINI_API_KEY")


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


# --- Decision 66: text-LLM failover chain -------------------------

_NVIDIA_URL = "https://integrate.api.nvidia.com/v1"
_NVIDIA_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
_PRIMARY_ENV = {"LLM_BASE_URL": "https://groq.example.com/v1",
                "LLM_API_KEY": "groq-test-key",
                "LLM_MODEL": "qwen-test-model"}


class _ChainFakeResponse:
    def __init__(self, content):
        self._content = content

    def raise_for_status(self):
        return None

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


def _routed_post(calls, plan):
    """Fake httpx.post routing by provider URL. plan maps
    "primary"/"nvidia"/"gemini"/"openai" to "ok:<text>", "empty"
    (None content), or an exception message to raise."""
    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(url)
        if "integrate.api.nvidia.com" in url:
            outcome = plan.get("nvidia", "fail")
        elif "generativelanguage.googleapis.com" in url:
            outcome = plan.get("gemini", "fail")
        elif "api.openai.com" in url:
            outcome = plan.get("openai", "fail")
        else:
            outcome = plan.get("primary", "fail")
        if outcome.startswith("ok:"):
            return _ChainFakeResponse(outcome[3:])
        if outcome == "empty":
            return _ChainFakeResponse(None)
        raise Exception(outcome)
    return fake_post


def _install_fake(monkeypatch, calls, plan):
    """Route httpx.post per plan and neutralise all waits (throttle
    and retry backoff are stubbed out)."""
    monkeypatch.setattr(llm.httpx, "post", _routed_post(calls, plan))
    monkeypatch.setattr(llm, "_throttle", lambda *a, **kw: None)
    monkeypatch.setattr(time, "sleep", lambda s: None)


def _set_chain_env(monkeypatch, **values):
    for name, value in values.items():
        monkeypatch.setenv(name, value)


def test_chain_order_all_keys(monkeypatch):
    """All keys set: primary, NVIDIA, Gemini, OpenAI — in that
    order, with the right endpoint and model on each entry."""
    _set_chain_env(monkeypatch, **_PRIMARY_ENV,
                    NVIDIA_API_KEY="nvapi-test-key-123",
                    GEMINI_API_KEY="gemini-test-key",
                    OPENAI_API_KEY="openai-test-key")
    names = [entry["name"] for entry in llm.resolve_llm_chain()]
    assert names == ["primary", "nvidia", "gemini", "openai"]
    chain = {entry["name"]: entry for entry in llm.resolve_llm_chain()}
    assert chain["primary"] == {"name": "primary",
                                "base_url": "https://groq.example.com/v1",
                                "model": "qwen-test-model",
                                "api_key": "groq-test-key"}
    assert chain["nvidia"] == {"name": "nvidia", "base_url": _NVIDIA_URL,
                               "model": _NVIDIA_MODEL,
                               "api_key": "nvapi-test-key-123"}
    assert chain["gemini"]["base_url"] == GEMINI_BASE_URL.rstrip("/")
    assert chain["gemini"]["model"] == "gemini-3.5-flash-lite"
    assert chain["openai"] == {"name": "openai",
                               "base_url": "https://api.openai.com/v1",
                               "model": "gpt-4o-mini",
                               "api_key": "openai-test-key"}


def test_chain_nvidia_model_override(monkeypatch):
    """NVIDIA_MODEL overrides the default NVIDIA model."""
    _set_chain_env(monkeypatch, **_PRIMARY_ENV,
                    NVIDIA_API_KEY="nvapi-test-key-123",
                    NVIDIA_MODEL="mistralai/mistral-large-4-1t-a52b")
    chain = {entry["name"]: entry for entry in llm.resolve_llm_chain()}
    assert chain["nvidia"]["model"] == "mistralai/mistral-large-4-1t-a52b"


def test_chain_skips_unconfigured_providers(monkeypatch):
    """Only the primary and NVIDIA keys set: the chain is just
    those two, in order."""
    _set_chain_env(monkeypatch, **_PRIMARY_ENV,
                    NVIDIA_API_KEY="nvapi-test-key-123")
    names = [entry["name"] for entry in llm.resolve_llm_chain()]
    assert names == ["primary", "nvidia"]


def test_chain_dedupes_same_gemini_key(monkeypatch):
    """Primary already IS Gemini with the same key as GEMINI_API_KEY:
    the Gemini entry is skipped, not tried twice."""
    _set_chain_env(monkeypatch, LLM_API_KEY="shared-gemini-key",
                    GEMINI_API_KEY="shared-gemini-key")
    names = [entry["name"] for entry in llm.resolve_llm_chain()]
    assert names == ["primary"]


def test_chain_placeholder_nvidia_key_does_not_count(monkeypatch):
    """A placeholder NVIDIA key (as in .env.example) is skipped."""
    _set_chain_env(monkeypatch, **_PRIMARY_ENV,
                    NVIDIA_API_KEY="your_nvidia_api_key_here")
    names = [entry["name"] for entry in llm.resolve_llm_chain()]
    assert names == ["primary"]


def test_chat_primary_success_no_fallback(monkeypatch):
    """Primary answers: no fallback call happens, provider recorded."""
    _set_chain_env(monkeypatch, **_PRIMARY_ENV,
                    NVIDIA_API_KEY="nvapi-test-key-123")
    calls = []
    _install_fake(monkeypatch, calls, {"primary": "ok:hello"})
    assert llm.chat([{"role": "user", "content": "hi"}]) == "hello"
    assert len(calls) == 1
    assert calls[0] == "https://groq.example.com/v1/chat/completions"
    assert llm.last_provider_name() == "primary"


def test_chat_falls_back_to_nvidia_on_primary_500(monkeypatch):
    """Primary 500s (after its retries): NVIDIA answers, in order."""
    _set_chain_env(monkeypatch, **_PRIMARY_ENV,
                    NVIDIA_API_KEY="nvapi-test-key-123")
    calls = []
    _install_fake(monkeypatch, calls,
                  {"primary": "500 Internal Server Error",
                   "nvidia": "ok:from-nvidia"})
    assert llm.chat([{"role": "user", "content": "hi"}]) == "from-nvidia"
    assert calls[0] == "https://groq.example.com/v1/chat/completions"
    assert calls[-1] == _NVIDIA_URL + "/chat/completions"
    assert calls.count("https://groq.example.com/v1/chat/completions") == 3
    assert llm.last_provider_name() == "nvidia"


def test_chat_falls_back_to_gemini_when_nvidia_fails(monkeypatch):
    """Primary 500s, NVIDIA times out: Gemini answers."""
    _set_chain_env(monkeypatch, **_PRIMARY_ENV,
                    NVIDIA_API_KEY="nvapi-test-key-123",
                    GEMINI_API_KEY="gemini-test-key")
    calls = []
    _install_fake(monkeypatch, calls,
                  {"primary": "500 Internal Server Error",
                   "nvidia": "connection timed out",
                   "gemini": "ok:from-gemini"})
    assert llm.chat([{"role": "user", "content": "hi"}]) == "from-gemini"
    assert any("integrate.api.nvidia.com" in url for url in calls)
    assert calls[-1] == GEMINI_BASE_URL.rstrip("/") + "/chat/completions"
    assert llm.last_provider_name() == "gemini"


def test_chat_empty_content_counts_as_failure(monkeypatch):
    """Primary returns a None content: treated as failure, the
    chain moves on to NVIDIA."""
    _set_chain_env(monkeypatch, **_PRIMARY_ENV,
                    NVIDIA_API_KEY="nvapi-test-key-123")
    calls = []
    _install_fake(monkeypatch, calls,
                  {"primary": "empty", "nvidia": "ok:from-nvidia"})
    assert llm.chat([{"role": "user", "content": "hi"}]) == "from-nvidia"
    assert llm.last_provider_name() == "nvidia"


def test_chat_429_after_retries_falls_back(monkeypatch):
    """Primary 429s on every retry: after the retries the chain
    moves on to NVIDIA (backoff sleeps are stubbed out)."""
    _set_chain_env(monkeypatch, **_PRIMARY_ENV,
                    NVIDIA_API_KEY="nvapi-test-key-123")
    calls = []
    _install_fake(monkeypatch, calls,
                  {"primary": "429 Too Many Requests",
                   "nvidia": "ok:from-nvidia"})
    assert llm.chat([{"role": "user", "content": "hi"}]) == "from-nvidia"
    assert llm.last_provider_name() == "nvidia"


def test_chat_all_providers_fail_raises(monkeypatch):
    """Every configured provider fails: chat() raises, naming the
    providers it tried."""
    _set_chain_env(monkeypatch, **_PRIMARY_ENV,
                    NVIDIA_API_KEY="nvapi-test-key-123",
                    GEMINI_API_KEY="gemini-test-key")
    calls = []
    _install_fake(monkeypatch, calls,
                  {"primary": "500 Internal Server Error",
                   "nvidia": "500 Internal Server Error",
                   "gemini": "500 Internal Server Error"})
    with pytest.raises(RuntimeError, match="all configured providers"):
        llm.chat([{"role": "user", "content": "hi"}])


def test_available_with_only_nvidia_key(monkeypatch):
    """Only NVIDIA_API_KEY set: the LLM is available, and the model
    reported is the NVIDIA default."""
    _set_chain_env(monkeypatch, NVIDIA_API_KEY="nvapi-test-key-123")
    assert llm.available() is True
    assert llm.model_name() == _NVIDIA_MODEL
