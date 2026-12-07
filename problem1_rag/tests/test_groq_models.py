"""Groq multi-model wiring, Problem 1 side (§86, 2026-12-06).

allam-2-7b gets memory extraction (first, Qwen on invalid
JSON), gpt-oss-120b is Groq-side failover after Qwen, and Qwen
OTPM 429s fail over immediately (§88) instead of waiting out
the per-minute window. Stubbed HTTP only — no real API calls.
Targeted tests only; the coordinator runs the full suite
separately.
"""
import sys
import time
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag import llm
from problem1_rag.memory import extract_fact, extract_memories

_GROQ_ENV = {"LLM_BASE_URL": "https://api.groq.com/openai/v1",
             "LLM_API_KEY": "groq-test-key",
             "LLM_MODEL": "qwen/qwen3.8-27b"}
_VARS = ("LLM_API_KEY", "OPENAI_API_KEY", "LLM_BASE_URL", "LLM_MODEL",
         "NVIDIA_API_KEY", "NVIDIA_MODEL", "GEMINI_API_KEY",
         "GROQ_UTILITY_MODEL", "GROQ_FAILOVER_MODEL")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in _VARS:
        monkeypatch.delenv(name, raising=False)
    llm._last_call_at = 0.0
    sleeps = []

    def _sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(time, "sleep", _sleep)
    yield sleeps


def _set_env(monkeypatch, **values):
    for name, value in values.items():
        monkeypatch.setenv(name, value)


class _FakeResp:
    """200 returns content; >=400 raises a genuine httpx error
    whose .response carries the body, like the real provider."""

    def __init__(self, status=200, content="ok"):
        self.status_code = status
        self._content = content

    def raise_for_status(self):
        if self.status_code >= 400:
            req = httpx.Request(
                "POST", "https://api.groq.com/openai/v1/chat/completions")
            resp = httpx.Response(self.status_code, text=self._content,
                                  request=req)
            resp.raise_for_status()

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


def _routed_post(monkeypatch, plan):
    """Fake httpx.post routing by the requested model. plan maps
    a model id to ("ok", text) or ("err", status, body).
    Returns the list of (url, model) calls seen."""
    seen = []

    def fake_post(url, headers=None, json=None, timeout=None):
        model = (json or {}).get("model")
        seen.append((url, model))
        outcome = plan.get(model, ("ok", "default"))
        if outcome[0] == "ok":
            return _FakeResp(200, outcome[1])
        return _FakeResp(outcome[1], outcome[2])

    monkeypatch.setattr(httpx, "post", fake_post)
    return seen


def test_chain_includes_groq_failover_after_primary(monkeypatch):
    """Groq primary: primary, groq-120b — same endpoint/key,
    second model, +1K req/day."""
    _set_env(monkeypatch, **_GROQ_ENV)
    names = [e["name"] for e in llm.resolve_llm_chain()]
    assert names == ["primary", "groq-120b"]
    chain = {e["name"]: e for e in llm.resolve_llm_chain()}
    assert chain["groq-120b"] == {
        "name": "groq-120b",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-120b", "api_key": "groq-test-key"}


def test_chain_skips_failover_when_primary_not_groq(monkeypatch):
    """A non-Groq primary gets no Groq entry."""
    monkeypatch.setenv("LLM_API_KEY", "gemini-test-key")
    names = [e["name"] for e in llm.resolve_llm_chain()]
    assert "groq-120b" not in names


def test_chat_utility_uses_allam_first(monkeypatch):
    """One utility call goes to allam-2-7b only — no Qwen call."""
    _set_env(monkeypatch, **_GROQ_ENV)
    seen = _routed_post(monkeypatch, {
        "allam-2-7b": ("ok", "from-allam")})
    out = llm.chat_utility([{"role": "user", "content": "hi"}])
    assert out == "from-allam"
    assert seen == [("https://api.groq.com/openai/v1/chat/completions",
                     "allam-2-7b")]


def test_chat_utility_falls_back_to_qwen_on_allam_failure(
        monkeypatch):
    """allam 429s: the utility call falls back to the default
    chain and Qwen answers."""
    _set_env(monkeypatch, **_GROQ_ENV)
    seen = _routed_post(monkeypatch, {
        "allam-2-7b": ("err", 429, "429 Too Many Requests"),
        "qwen/qwen3.8-27b": ("ok", "from-qwen")})
    out = llm.chat_utility([{"role": "user", "content": "hi"}])
    assert out == "from-qwen"
    models = [m for _, m in seen]
    assert "allam-2-7b" in models and "qwen/qwen3.8-27b" in models


def test_otpm_429_fails_over_immediately(monkeypatch, _clean_env):
    """§88: a Qwen OTPM 429 no longer waits out the per-minute
    window (60 s per retry — the live call only succeeded after
    a 65 s wait, which is what made replies take minutes).
    The provider is tried ONCE and the chain moves on at once:
    exactly 1 attempt, no 60 s sleep anywhere."""
    _set_env(monkeypatch, **_GROQ_ENV, GROQ_FAILOVER_MODEL="")
    sleeps = _clean_env
    posts = _routed_post(monkeypatch, {
        "qwen/qwen3.8-27b": ("err", 429,
                             "Rate limit reached for model "
                             "`qwen/qwen3.8-27b` on output tokens "
                             "per minute (OTPM): Limit 1000, "
                             "Used 992, Requested 75. Please try "
                             "again in 4.02s.")})
    with pytest.raises(RuntimeError):
        llm.chat([{"role": "user", "content": "hi"}])
    assert len(posts) == 1
    assert [s for s in sleeps if s >= 60] == []


def test_otpm_429_fails_over_to_next_provider(monkeypatch, _clean_env):
    """§88: with the Groq failover model in the chain, an OTPM
    429 on Qwen answers from the next provider at once — the
    user gets an answer instead of a 60 s wait, and the whole
    call sleeps less than a second in total."""
    _set_env(monkeypatch, **_GROQ_ENV)
    sleeps = _clean_env
    posts = _routed_post(monkeypatch, {
        "qwen/qwen3.8-27b": ("err", 429,
                             "Rate limit reached for model "
                             "`qwen/qwen3.8-27b` on output tokens "
                             "per minute (OTPM): Limit 1000, "
                             "Used 992, Requested 75. Please try "
                             "again in 4.02s."),
        "openai/gpt-oss-120b": ("ok", "from-120b")})
    out = llm.chat([{"role": "user", "content": "hi"}])
    assert out == "from-120b"
    assert [m for _, m in posts] == ["qwen/qwen3.8-27b",
                                     "openai/gpt-oss-120b"]
    assert sum(sleeps) < 1.0


def test_extract_fact_uses_utility_first(monkeypatch):
    """Explicit-remember extraction runs on allam first; the
    default chain is never touched on a good reply."""
    calls = {"utility": [], "chat": []}

    def _utility(messages, temperature=0.0, max_tokens=None, **kwargs):
        calls["utility"].append(messages)
        return "اسم المستخدم محمود."

    def _chat(*a, **k):
        calls["chat"].append((a, k))
        raise AssertionError("default chain must not run")

    monkeypatch.setattr("problem1_rag.memory.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem1_rag.memory.llm.chat_utility",
                        _utility)
    monkeypatch.setattr("problem1_rag.memory.llm.chat", _chat)
    fact, secret = extract_fact("افتكر إن اسمي محمود")
    assert fact == "اسم المستخدم محمود."
    assert secret is False
    assert len(calls["utility"]) == 1
    assert calls["chat"] == []


def test_extract_memories_invalid_json_falls_back_to_qwen(
        monkeypatch):
    """allam returns invalid JSON: one retry on the default
    chain (Qwen) extracts the facts — the 3-fact case from the
    live test report."""
    calls = {"chat": 0}

    def _utility(messages, temperature=0.0, max_tokens=None, **kwargs):
        return "this is not json {"

    def _chat(messages, temperature=0.0, max_tokens=None, **kwargs):
        calls["chat"] += 1
        return ('{"facts": [{"type": "profile", "key": "name", '
                '"value": "محمود", "content": "اسم المستخدم '
                'محمود.", "confidence": 1.0}, {"type": "profile", '
                '"key": "major", "value": "حاسبات ومعلومات", '
                '"content": "خريج حاسبات ومعلومات.", '
                '"confidence": 1.0}, {"type": "profile", "key": '
                '"graduation_year", "value": "2025", "content": '
                '"تخرج سنة 2025.", "confidence": 1.0}]}')

    monkeypatch.setattr("problem1_rag.memory.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem1_rag.memory.llm.chat_utility",
                        _utility)
    monkeypatch.setattr("problem1_rag.memory.llm.chat", _chat)
    facts = extract_memories("أنا اسمي محمود وخريج حاسبات "
                             "ومعلومات سنة 2025")
    assert [f["memory_key"] for f in facts] == [
        "name", "major", "graduation_year"]
    assert calls["chat"] == 1


def test_extract_memories_uses_utility_first(monkeypatch):
    """Valid allam JSON: the facts land with no default-chain
    call at all."""
    calls = {"chat": 0}

    def _utility(messages, temperature=0.0, max_tokens=None, **kwargs):
        return ('{"facts": [{"type": "profile", "key": "name", '
                '"value": "محمود", "content": "اسم المستخدم '
                'محمود.", "confidence": 1.0}]}')

    def _chat(*a, **k):
        calls["chat"] += 1
        raise AssertionError("default chain must not run")

    monkeypatch.setattr("problem1_rag.memory.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem1_rag.memory.llm.chat_utility",
                        _utility)
    monkeypatch.setattr("problem1_rag.memory.llm.chat", _chat)
    facts = extract_memories("أنا اسمي محمود")
    assert [f["memory_key"] for f in facts] == ["name"]
    assert calls["chat"] == 0
