"""LLM config resolution tests — no real API calls.

Pins `problem3_agent.llm.resolve_llm_config` and the `chat()` wiring
that uses it: Gemini default, OpenAI key, custom endpoint + custom
model, and the no-key fallback. Every test clears all four variables
first (the repo root .env and a live-test run may otherwise leak a
real key into the environment), then sets only what it means to.
"""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem3_agent import llm

_CONFIG_VARS = ("LLM_API_KEY", "OPENAI_API_KEY", "LLM_BASE_URL", "LLM_MODEL",
                "NVIDIA_API_KEY", "NVIDIA_MODEL", "GEMINI_API_KEY")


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


# --- Decision 66: text-LLM failover chain -------------------------

_NVIDIA_URL = "https://integrate.api.nvidia.com/v1"
_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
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
    via min_interval=0.0 at the call site, retry backoff here)."""
    monkeypatch.setattr(llm.httpx, "post", _routed_post(calls, plan))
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
    assert llm.chat([{"role": "user", "content": "hi"}],
                    min_interval=0.0) == "hello"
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
    assert llm.chat([{"role": "user", "content": "hi"}],
                    min_interval=0.0) == "from-nvidia"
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
    assert llm.chat([{"role": "user", "content": "hi"}],
                    min_interval=0.0) == "from-gemini"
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
    assert llm.chat([{"role": "user", "content": "hi"}],
                    min_interval=0.0) == "from-nvidia"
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
    assert llm.chat([{"role": "user", "content": "hi"}],
                    min_interval=0.0) == "from-nvidia"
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
        llm.chat([{"role": "user", "content": "hi"}], min_interval=0.0)


def test_available_with_only_nvidia_key(monkeypatch):
    """Only NVIDIA_API_KEY set: the LLM is available, and the model
    reported is the NVIDIA default."""
    _set_chain_env(monkeypatch, NVIDIA_API_KEY="nvapi-test-key-123")
    assert llm.available() is True
    assert llm.model_name() == _NVIDIA_MODEL


# --- §86 (FAIL 4): per-call bounds for chat() ----------------------

def test_chat_max_attempts_bounds_retries(monkeypatch):
    """max_attempts=1: a failing primary is tried exactly once,
    not the default 3 times — the chain still falls back to
    NVIDIA, which answers. (The simplify call uses this so a
    dead provider costs one short attempt, not 3 x 30 s.)"""
    _set_chain_env(monkeypatch, **_PRIMARY_ENV,
                    NVIDIA_API_KEY="nvapi-test-key-123")
    calls = []
    _install_fake(monkeypatch, calls,
                  {"primary": "500 Internal Server Error",
                   "nvidia": "ok:from-nvidia"})
    assert llm.chat([{"role": "user", "content": "hi"}],
                    min_interval=0.0, max_attempts=1) == "from-nvidia"
    assert calls.count("https://groq.example.com/v1/chat/completions") == 1
    assert calls.count(_NVIDIA_URL + "/chat/completions") == 1


def test_chat_timeout_s_is_used(monkeypatch):
    """timeout_s reaches httpx.post as the timeout (default
    stays TIMEOUT_S = 30 s when not passed)."""
    _set_chain_env(monkeypatch, **_PRIMARY_ENV)
    timeouts = []

    def _recording_post(url, headers=None, json=None, timeout=None):
        timeouts.append(timeout)
        return _ChainFakeResponse("hello")

    monkeypatch.setattr(llm.httpx, "post", _recording_post)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    assert llm.chat([{"role": "user", "content": "hi"}],
                    min_interval=0.0, timeout_s=15.0) == "hello"
    assert timeouts == [15.0], timeouts
    timeouts.clear()
    assert llm.chat([{"role": "user", "content": "hi"}],
                    min_interval=0.0) == "hello"
    assert timeouts == [llm.TIMEOUT_S], timeouts


def test_chat_default_attempts_unchanged(monkeypatch):
    """No max_attempts passed: the default is still 3 attempts
    per provider (failover behaviour for every other caller
    is unchanged by the §86 bounds)."""
    _set_chain_env(monkeypatch, **_PRIMARY_ENV,
                    NVIDIA_API_KEY="nvapi-test-key-123")
    calls = []
    _install_fake(monkeypatch, calls,
                  {"primary": "500 Internal Server Error",
                   "nvidia": "ok:from-nvidia"})
    assert llm.chat([{"role": "user", "content": "hi"}],
                    min_interval=0.0) == "from-nvidia"
    assert calls.count("https://groq.example.com/v1/chat/completions") == 3
