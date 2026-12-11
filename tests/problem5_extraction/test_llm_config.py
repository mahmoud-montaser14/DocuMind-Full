"""LLM config-resolution tests — no real API calls.

Covers resolve_llm_config() in problem5_extraction.llm: Gemini
default, OpenAI key, custom endpoint + custom model, and the no-key
fallback. Every test clears the four config vars first, because a
.env at the repo root may set them when the suite runs locally.
Run: pytest -q tests/test_llm_config.py (from problem5_extraction/).
"""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem5_extraction import llm

_CONFIG_VARS = ("LLM_API_KEY", "OPENAI_API_KEY", "LLM_BASE_URL", "LLM_MODEL",
                "NVIDIA_API_KEY", "NVIDIA_MODEL", "GEMINI_API_KEY")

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
    # The chain stores base URLs without a trailing slash, so the
    # request URL has a single slash (the old code posted to
    # ".../openai//chat/completions" with a double slash).
    assert seen["url"] == GEMINI_URL.rstrip("/") + "/chat/completions"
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
    assert chain["gemini"]["base_url"] == GEMINI_URL.rstrip("/")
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
    assert calls[-1] == GEMINI_URL.rstrip("/") + "/chat/completions"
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
