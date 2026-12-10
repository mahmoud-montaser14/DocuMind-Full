"""§86 — DeepThink effort selector (Low / Medium / High / Ultra).

One check per level, proving the level reaches the right path:
  low:    no reasoning-model call (default model, concise).
  medium: reasoning model + clean rewrite, concise thinking
          instruction, 600-char thinking budget in the rewrite.
  high:   reasoning model + clean rewrite, 2000-char budget —
          the DeepThink ON behaviour before this change, and
          the default when no effort is sent.
  ultra:  reasoning model + clean rewrite + a verification pass
          (clean model only, 4000-char budget); a rejected
          verification keeps the rewrite.
Plus: unknown effort is a 400, and the response echoes the
effort actually used. No LLM key needed: the model is stubbed.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent.agent import (
    _normalize_deepthink_effort,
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
    """No search keys: the Gemini branch stays off and the
    fallback search returns nothing unless a test overrides it."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kwargs: {"provider": None, "results": [],
                                   "failed": []})


# --- fixtures ---------------------------------------------------------

_DRAFT_PARIS = ("The capital of France is Paris. It is the largest "
                "city in the country and the centre of its government.")
_CLEAN_PARIS = ("The capital of France is Paris, the country's "
                "largest city and the seat of its government.")
_VERIFIED_PARIS = ("The capital of France is Paris — the country's "
                   "largest city and the seat of its government.")


def _thinking_with_markers():
    """A ~5000-char reasoning trace with markers at known
    offsets: EARLY (~100), MID (~1700), LATE (~2700),
    FAR (~4400). The per-level budget decides which markers
    the rewrite / verification prompt may show."""
    return ("x" * 100 + "EARLY-MARKER" + "y" * 1500
            + "MID-MARKER" + "z" * 1000 + "LATE-MARKER"
            + "w" * 1600 + "FAR-MARKER" + "v" * 500)


def _reasoning_stub(draft, thinking):
    def _stub(messages, temperature=0.0, max_tokens=None,
              min_interval=None, **kwargs):
        seen = "\n".join(m["content"] for m in messages
                         if m["role"] == "system")
        _stub.seen_system = seen
        return (draft, thinking, True)

    _stub.seen_system = ""
    return _stub


def _rewrite_stub(clean_text):
    """A stub for llm.chat acting as the clean default model:
    returns the fixed clean text for any rewrite prompt, and
    records the prompt and the excluded providers."""
    seen = {"prompt": None, "exclude": None, "n": 0}

    def _stub(messages, temperature=0.0, max_tokens=None,
              min_interval=None, **kwargs):
        seen["prompt"] = "\n".join(
            str(m.get("content") or "") for m in messages)
        seen["exclude"] = kwargs.get("exclude")
        seen["n"] += 1
        return clean_text

    _stub.seen = seen
    return _stub


# --- normalisation ----------------------------------------------------


def test_normalize_deepthink_effort():
    assert _normalize_deepthink_effort(None) == "high"
    assert _normalize_deepthink_effort("") == "high"
    assert _normalize_deepthink_effort("bogus") == "high"
    assert _normalize_deepthink_effort("low") == "low"
    assert _normalize_deepthink_effort("ULTRA") == "ultra"
    assert _normalize_deepthink_effort(" Medium ") == "medium"


def test_unknown_effort_is_400():
    r = client.post("/agent/chat", json={
        "session_id": "eff-400", "message": "what is 2+2?",
        "free": True, "deepthink": True,
        "deepthink_effort": "extreme"})
    assert r.status_code == 400, r.text
    assert "deepthink_effort" in r.text


# --- rewrite thinking budget (unit) -----------------------------------


def test_rewrite_thinking_chars_cap(monkeypatch):
    """The thinking budget is a prompt budget: with 600 chars
    the rewrite prompt shows the early marker only — the late
    marker never reaches the model, and the draft is intact."""
    stub = _rewrite_stub(_CLEAN_PARIS)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", stub)
    out = _rewrite_deepthink_answer(
        "what is the capital of France?", _DRAFT_PARIS,
        _thinking_with_markers(), thinking_chars=600)
    assert out == _CLEAN_PARIS
    assert "EARLY-MARKER" in stub.seen["prompt"]
    assert "MID-MARKER" not in stub.seen["prompt"]
    assert "LATE-MARKER" not in stub.seen["prompt"]
    assert _DRAFT_PARIS in stub.seen["prompt"]
    assert stub.seen["exclude"] == {"nvidia"}


# --- low: effectively DeepThink off -----------------------------------


def test_effort_low_never_calls_reasoning_model(monkeypatch):
    """Low = fast answer, default model, minimal reasoning: the
    reasoning path is never touched, no thinking is surfaced,
    and the response echoes low."""
    _no_search(monkeypatch)

    def _must_not_run(*args, **kwargs):
        raise AssertionError("chat_with_reasoning must not run")

    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _must_not_run)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda messages, temperature=0.0, max_tokens=None,
        min_interval=None, **kwargs: "The capital is Paris.")
    body = _chat("eff-low", "what is the capital of France?",
                 deepthink=True, effort="low")
    assert body["reply"] == "The capital is Paris.", body
    assert body["thinking"] is None, body
    assert body["deepthink_effort"] == "low", body


# --- medium: reasoning + rewrite, concise, 600-char budget -----------


def test_effort_medium_reasoning_concise_and_rewrite(monkeypatch):
    """Medium = reasoning model + clean rewrite: the reasoning
    call carries the concise instruction (never the step-by-step
    text), and the rewrite prompt shows at most 600 chars of
    thinking."""
    _no_search(monkeypatch)
    reasoning = _reasoning_stub(_DRAFT_PARIS,
                                _thinking_with_markers())
    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        reasoning)
    stub = _rewrite_stub(_CLEAN_PARIS)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", stub)
    body = _chat("eff-med", "what is the capital of France?",
                 deepthink=True, effort="medium")
    assert body["reply"] == _CLEAN_PARIS, body
    assert body["thinking"] is not None, body
    assert body["deepthink_effort"] == "medium", body
    assert "Keep your reasoning brief" in reasoning.seen_system
    assert "Think step by step" not in reasoning.seen_system
    assert "EARLY-MARKER" in stub.seen["prompt"]
    assert "MID-MARKER" not in stub.seen["prompt"]
    assert stub.seen["exclude"] == {"nvidia"}


# --- high: the pre-§86 behaviour, and the default ----------------------


def test_effort_high_reasoning_rewrite_2000_budget(monkeypatch):
    """High = reasoning model, full thinking + clean rewrite.
    The 2000-char budget shows the mid marker but not the
    late one — the same cap as before §86."""
    _no_search(monkeypatch)
    reasoning = _reasoning_stub(_DRAFT_PARIS,
                                _thinking_with_markers())
    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        reasoning)
    stub = _rewrite_stub(_CLEAN_PARIS)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", stub)
    body = _chat("eff-high", "what is the capital of France?",
                 deepthink=True, effort="high")
    assert body["reply"] == _CLEAN_PARIS, body
    assert body["thinking"] is not None, body
    assert body["deepthink_effort"] == "high", body
    assert "Keep your reasoning brief" not in reasoning.seen_system
    assert "EARLY-MARKER" in stub.seen["prompt"]
    assert "MID-MARKER" in stub.seen["prompt"]
    assert "LATE-MARKER" not in stub.seen["prompt"]


def test_effort_absent_defaults_to_high(monkeypatch):
    """No effort sent: the server defaults to high — reasoning
    + rewrite, and the response echoes high."""
    _no_search(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat_with_reasoning",
        _reasoning_stub(_DRAFT_PARIS, "api reasoning: Paris"))
    stub = _rewrite_stub(_CLEAN_PARIS)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", stub)
    body = _chat("eff-def", "what is the capital of France?",
                 deepthink=True)
    assert body["reply"] == _CLEAN_PARIS, body
    assert body["thinking"] is not None, body
    assert body["deepthink_effort"] == "high", body


def test_effort_absent_when_deepthink_off(monkeypatch):
    """DeepThink off: no effort is echoed — the field is None,
    not a stale default."""
    _no_search(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda messages, temperature=0.0, max_tokens=None,
        min_interval=None, **kwargs: "The capital is Paris.")
    body = _chat("eff-off", "what is the capital of France?")
    assert body["deepthink_effort"] is None, body
    assert body["thinking"] is None, body


# --- ultra: reasoning + rewrite + verification ------------------------


_DRAFT_CODE = ("To print a greeting in Python, use the print "
               "function. For example:\n```python\nprint('hello')\n"
               "```\nThis shows the text on the screen.")
_REWRITE_CODE = ("In Python, print a greeting with the print "
                 "function:\n```python\nprint('hello')\n```\n"
                 "The text appears on the screen.")
_VERIFIED_CODE = ("In Python, use the print function to show a "
                  "greeting:\n```python\nprint('hello')\n```\n"
                  "The text appears on the screen.")


def _ultra_chat_stub(monkeypatch, verified_text):
    """llm.chat for Ultra: the rewrite prompt gets the rewrite
    text, the verification prompt gets the verified text; both
    calls are recorded."""
    calls = {"prompts": [], "excludes": []}

    def _stub(messages, temperature=0.0, max_tokens=None,
              min_interval=None, **kwargs):
        prompt = "\n".join(str(m.get("content") or "")
                           for m in messages)
        calls["prompts"].append(prompt)
        calls["excludes"].append(kwargs.get("exclude"))
        if "Verify the final answer below" in prompt:
            return verified_text
        return _REWRITE_CODE

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _stub)
    return calls


def test_effort_ultra_reasoning_rewrite_and_verification(monkeypatch):
    """Ultra = reasoning + rewrite + verification: the final
    reply is the verified text, both clean-model calls exclude
    the reasoning model, and the verification prompt shows the
    far marker's neighbour (4000-char budget)."""
    _no_search(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat_with_reasoning",
        _reasoning_stub(_DRAFT_CODE, _thinking_with_markers()))
    calls = _ultra_chat_stub(monkeypatch, _VERIFIED_CODE)
    body = _chat("eff-ultra",
                 "how do I print a greeting in Python?",
                 deepthink=True, effort="ultra")
    assert body["reply"] == _VERIFIED_CODE, body
    assert body["thinking"] is not None, body
    assert body["deepthink_effort"] == "ultra", body
    assert len(calls["prompts"]) == 2, calls["prompts"]
    rewrite_prompt, verify_prompt = calls["prompts"]
    assert "Rewrite the draft answer below" in rewrite_prompt
    assert "Verify the final answer below" in verify_prompt
    assert _REWRITE_CODE in verify_prompt
    assert "FAR-MARKER" not in verify_prompt
    assert "LATE-MARKER" in verify_prompt
    assert calls["excludes"] == [{"nvidia"}, {"nvidia"}]


def test_effort_ultra_verification_rejected_keeps_rewrite(monkeypatch):
    """A verification that drops a code block is rejected and
    the rewrite is kept — the answer is never lost."""
    _no_search(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat_with_reasoning",
        _reasoning_stub(_DRAFT_CODE, "api reasoning: print"))
    dropped_code = ("In Python, use the print function to show a "
                    "greeting. The text appears on the screen.")
    calls = _ultra_chat_stub(monkeypatch, dropped_code)
    body = _chat("eff-ultra-rej",
                 "how do I print a greeting in Python?",
                 deepthink=True, effort="ultra")
    assert body["reply"] == _REWRITE_CODE, body
    assert body["deepthink_effort"] == "ultra", body
    # 3 clean-model calls: the rewrite, then the verification —
    # which is retried once without the thinking context, the
    # same retry shape as the rewrite — and both verification
    # attempts are rejected for the dropped code block.
    assert len(calls["prompts"]) == 3, calls["prompts"]
    assert "Verify the final answer below" in calls["prompts"][1]
    assert "Verify the final answer below" in calls["prompts"][2]
    assert ("The reasoning that produced the final answer"
            not in calls["prompts"][2])


# --- verification (unit) ----------------------------------------------


def test_verify_deepthink_answer_direct(monkeypatch):
    """Unit: the verification returns the verified text, and
    returns None — without calling the model — when there is
    no thinking to verify against."""
    stub = _rewrite_stub(_VERIFIED_PARIS)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", stub)
    out = _verify_deepthink_answer(
        "what is the capital of France?", _CLEAN_PARIS,
        "api reasoning: Paris is the capital")
    assert out == _VERIFIED_PARIS
    assert stub.seen["exclude"] == {"nvidia"}

    def _must_not_run(*args, **kwargs):
        raise AssertionError("llm.chat must not run without thinking")

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _must_not_run)
    assert _verify_deepthink_answer(
        "what is the capital of France?", _CLEAN_PARIS,
        None) is None


def test_verify_deepthink_answer_rejects_dropped_code(monkeypatch):
    """Unit: a verification that drops a fenced code block is
    rejected, like the rewrite."""
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda messages, temperature=0.0, max_tokens=None,
        min_interval=None, **kwargs:
        "In Python, use the print function to show a greeting.")
    assert _verify_deepthink_answer(
        "how do I print a greeting in Python?", _REWRITE_CODE,
        "api reasoning: print") is None
