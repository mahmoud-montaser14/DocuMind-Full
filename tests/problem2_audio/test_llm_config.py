"""Config-resolution tests for problem2_audio.llm — no real API calls.

Covers the three ways to configure the LLM (Gemini default, OpenAI
key, custom endpoint) plus the no-key fallback, and checks that
chat() actually calls the resolved endpoint with the resolved model
and key. Environment is fully controlled per test: the repo root
.env (placeholder values) is loaded at import, so every test first
clears all four variables.
"""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem2_audio import llm

_VARS = ("LLM_API_KEY", "OPENAI_API_KEY", "LLM_BASE_URL", "LLM_MODEL",
         "NVIDIA_API_KEY", "NVIDIA_MODEL", "GEMINI_API_KEY")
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
    monkeypatch.setattr(llm, "_throttle", lambda *a, **kw: None)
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
    monkeypatch.setattr(llm, "_throttle", lambda *a, **kw: None)
    assert llm.chat([{"role": "user", "content": "hi"}]) == "ok"
    assert seen["url"] == ("https://my-endpoint.example.com/v1"
                           "/chat/completions")
    assert seen["headers"] == {"Authorization": "Bearer real-openai-key"}
    assert seen["json"]["model"] == "my-model"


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
    assert chain["gemini"]["base_url"] == _GEMINI_URL.rstrip("/")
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
    assert calls[-1] == _GEMINI_URL.rstrip("/") + "/chat/completions"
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
