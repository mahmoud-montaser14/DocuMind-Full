"""§88 — DeepThink effort must actually bound latency.

Live (2026-12-06, commit 1693580): Low took >2 min for "2+2"
and Ultra never answered in 4 min, with no thinking block.
The causes were all server-side latency, not the effort wiring:
the reasoning call retried 3 x 30 s, and the rewrite and the
Ultra verification each walked the unbounded chain (3 attempts
x 30 s per provider, plus OTPM waits) — so a turn could run
many minutes before the 504. The fix:
  * the reasoning call is ONE long attempt (45 s, max_attempts=1)
    — a failed attempt fails over fast instead of retrying the
    same slow model;
  * the turn has a ~50 s DeepThink budget, and the rewrite /
    verification are skipped outright past it — the draft is
    kept, never lost;
  * each rewrite / verification attempt is bounded (15 s, 1
    attempt per provider);
  * the plain free-chat path is bounded too (25 s, 1 attempt
    per provider) — it was the unbounded chain that let a single
    turn run 3-5 min before a 504.
Low needs none of this: it already takes the plain default-model
path (deepthink is False for low), and its live slowness was the
OTPM waits fixed in the LLM client — the first test proves Low
never touches the reasoning model at all.
"""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent.agent import (
    _rewrite_deepthink_answer,
    _verify_deepthink_answer,
    clear_sessions,
)
from problem3_agent.app import router as agent_router

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_sessions():
    clear_sessions()
    yield
    clear_sessions()


def _chat(session_id, message, free=True, deepthink=None, effort=None):
    body = {"session_id": session_id, "message": message, "free": free}
    if deepthink is not None:
        body["deepthink"] = deepthink
    if effort is not None:
        body["deepthink_effort"] = effort
    r = client.post("/agent/chat", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def _no_search(monkeypatch):
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kwargs: {"provider": None, "results": [],
                                   "failed": []})


_DRAFT = "The capital of France is Paris."
_THINKING = "Paris is the capital; the largest city is Paris."


def _reasoning_stub(draft, thinking):
    """chat_with_reasoning stub that records the call kwargs."""
    seen = {"kwargs": None, "n": 0}

    def _stub(messages, temperature=0.0, max_tokens=None,
              min_interval=None, **kwargs):
        seen["kwargs"] = dict(kwargs)
        seen["n"] += 1
        return (draft, thinking, True)

    _stub.seen = seen
    return _stub


def _clean_stub(clean_text):
    """llm.chat stub (the clean default model) recording kwargs."""
    seen = {"kwargs": None, "n": 0}

    def _stub(messages, temperature=0.0, max_tokens=None,
              min_interval=None, **kwargs):
        seen["kwargs"] = dict(kwargs)
        seen["n"] += 1
        return clean_text

    _stub.seen = seen
    return _stub


# --- Low never touches the reasoning model ---------------------------

def test_low_never_calls_reasoning(monkeypatch):
    _no_search(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat_with_reasoning",
        lambda *a, **k: pytest.fail(
            "Low must not call the reasoning model"))
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda *a, **k: "4.")
    body = _chat("dt88-low", "2+2", deepthink=True, effort="low")
    assert body["reply"] == "4.", body
    assert body.get("thinking") is None, body
    assert body.get("deepthink_effort") == "low", body


# --- the reasoning call is one bounded attempt ------------------------

def test_ultra_reasoning_call_is_single_bounded_attempt(monkeypatch):
    _no_search(monkeypatch)
    reasoning = _reasoning_stub(_DRAFT, _THINKING)
    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        reasoning)
    clean = _clean_stub("The capital of France is Paris, clean.")
    monkeypatch.setattr("problem3_agent.agent.llm.chat", clean)
    body = _chat("dt88-ultra-1", "what is the capital of France?",
                 deepthink=True, effort="ultra")
    assert reasoning.seen["n"] == 1, reasoning.seen
    assert reasoning.seen["kwargs"].get("timeout_s") == 45.0, \
        reasoning.seen
    assert reasoning.seen["kwargs"].get("max_attempts") == 1, \
        reasoning.seen
    assert body["reply"], body


# --- the plain free-chat path is bounded too --------------------------

def test_plain_free_call_is_bounded(monkeypatch):
    _no_search(monkeypatch)
    clean = _clean_stub("The capital of France is Paris.")
    monkeypatch.setattr("problem3_agent.agent.llm.chat", clean)
    body = _chat("dt88-plain", "what is the capital of France?")
    assert body["reply"] == "The capital of France is Paris.", body
    assert clean.seen["kwargs"].get("timeout_s") == 25.0, clean.seen
    assert clean.seen["kwargs"].get("max_attempts") == 1, clean.seen


# --- rewrite / verification are skipped past the deadline -------------

def test_rewrite_skipped_past_deadline(monkeypatch):
    """A rewrite must never start once the turn's DeepThink
    budget is spent — the caller keeps the draft."""
    stub = _clean_stub("rewritten")
    monkeypatch.setattr("problem3_agent.agent.llm.chat", stub)
    out = _rewrite_deepthink_answer(
        "what is the capital of France?", _DRAFT, _THINKING,
        deadline=time.monotonic() - 1.0)
    assert out is None
    assert stub.seen["n"] == 0, stub.seen


def test_verify_skipped_past_deadline(monkeypatch):
    stub = _clean_stub("verified")
    monkeypatch.setattr("problem3_agent.agent.llm.chat", stub)
    out = _verify_deepthink_answer(
        "what is the capital of France?", _DRAFT, _THINKING,
        deadline=time.monotonic() - 1.0)
    assert out is None
    assert stub.seen["n"] == 0, stub.seen


def test_rewrite_call_is_bounded(monkeypatch):
    """A rewrite attempt that does run is one short attempt
    per provider — never the unbounded 3 x 30 s chain."""
    stub = _clean_stub("rewritten answer")
    monkeypatch.setattr("problem3_agent.agent.llm.chat", stub)
    out = _rewrite_deepthink_answer(
        "what is the capital of France?", _DRAFT, _THINKING)
    assert out == "rewritten answer"
    assert stub.seen["kwargs"].get("timeout_s") == 15.0, stub.seen
    assert stub.seen["kwargs"].get("max_attempts") == 1, stub.seen


def test_ultra_keeps_draft_when_passes_skipped(monkeypatch):
    """End to end: with the DeepThink budget already spent
    (a negative budget, so the deadline is in the past before
    the turn starts), Ultra returns the reasoning draft with
    its thinking block — the rewrite and verification never
    start, and the answer is never lost."""
    _no_search(monkeypatch)
    monkeypatch.setattr("problem3_agent.agent._DEEPTHINK_BUDGET_S",
                        -1.0)
    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _reasoning_stub(_DRAFT, _THINKING))
    clean = _clean_stub("must never be used")
    monkeypatch.setattr("problem3_agent.agent.llm.chat", clean)
    body = _chat("dt88-ultra-2", "what is the capital of France?",
                 deepthink=True, effort="ultra")
    assert body["reply"] == _DRAFT, body
    assert body.get("thinking"), body
    assert clean.seen["n"] == 0, clean.seen


def test_thinking_block_present_when_reasoning_returns(monkeypatch):
    _no_search(monkeypatch)
    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _reasoning_stub(_DRAFT, _THINKING))
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _clean_stub("The capital of France is Paris, "
                                    "clean."))
    body = _chat("dt88-ultra-3", "what is the capital of France?",
                 deepthink=True, effort="ultra")
    assert body.get("thinking"), body
    assert "Paris is the capital" in body["thinking"], body
