"""§86 (Documents pill): use_documents on /agent/chat — a
per-message flag (like chat_mode) that answers documents-first.

- Flag ON -> the free node returns needs_documents (no free
  answer is generated) and the caller runs /qa/ask with a free
  fallback; the LLM is never asked for a free answer.
- Flag OFF -> no retrieval is triggered: a documents question
  is answered by the free chat, needs_documents stays False.
- A memory intent with the flag ON is still answered from the
  saved memories only, never routed to retrieval (decision
  74-fix).
- The registry allows the Documents pill in every mode, while
  the Search/DeepThink restriction (PILL_MODES) is unchanged.
No LLM key needed: the model and the search are stubbed.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent.agent import clear_sessions
from problem3_agent.app import router as agent_router
from problem3_agent.modes import LEGACY_MODES, MODES, PILL_MODES

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_sessions():
    clear_sessions()
    yield
    clear_sessions()


def _fake_chat_factory(calls):
    """The free-chat router prompt -> a general_question JSON;
    any other prompt -> a canned free answer. Every call is
    recorded with its system prompt, so a test can prove the
    free answer was (or was not) generated."""
    def fake_chat(messages, **kwargs):
        system = messages[0]["content"] if messages else ""
        user = messages[-1]["content"] if messages else ""
        calls.append(system)
        if "You route one free-chat message" in user:
            return ('{"intent": "general_question", "memory_keys": [], '
                    '"need_conversation_history": false, '
                    '"need_web_search": false, "confidence": 0.9}')
        return "The answer is 4."
    return fake_chat


@pytest.fixture
def _stubbed(monkeypatch):
    """No search keys, no Gemini, a stubbed LLM (module-level,
    so the free router's classifier sees the same stub)."""
    calls: list[str] = []
    monkeypatch.setattr("problem3_agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.llm.chat",
                        _fake_chat_factory(calls))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kwargs: {"provider": None, "results": [],
                                   "failed": []})
    return calls


def _chat(session_id, message, **extra):
    body = {"session_id": session_id, "message": message, "free": True}
    body.update(extra)
    r = client.post("/agent/chat", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_use_documents_on_returns_needs_documents(_stubbed):
    """Flag ON: the free node routes a documents question to the
    RAG path (needs_documents, empty reply) and never generates
    a free answer — no generation call reaches the model."""
    calls = _stubbed
    d = _chat("s-doc-on", "How many days of annual leave do employees get?",
              use_documents=True)
    free_chat = d["data"]["free_chat"]
    assert free_chat["needs_documents"] is True
    assert d["reply"] == ""
    assert not any("friendly, helpful general assistant" in c
                   for c in calls), calls


def test_use_documents_off_never_triggers_retrieval(_stubbed):
    """Flag OFF (the default): the same documents question is
    answered by the free chat — needs_documents stays False, so
    no retrieval call is made for this message (decision 81)."""
    d = _chat("s-doc-off", "How many days of annual leave do employees get?")
    free_chat = d["data"]["free_chat"]
    assert not free_chat.get("needs_documents")
    assert "The answer is 4." in d["reply"]


def test_use_documents_on_never_routes_memory_intents(_stubbed):
    """Flag ON + a memory update: the message is still handled
    by the free chat (memory intents are answered from the
    saved memories and the conversation only, decision 74-fix)
    — the pill must not route a personal message to retrieval."""
    d = _chat("s-doc-mem", "remember my name is Mahmoud",
              use_documents=True)
    free_chat = d["data"]["free_chat"]
    assert not free_chat.get("needs_documents")
    assert d["reply"]


def test_use_documents_on_prompt_mode_routes_too(_stubbed):
    """Flag ON in a prompt mode (writing): the free node returns
    needs_documents as well — the pill is a property of the
    message, not of the mode."""
    d = _chat("s-doc-writing",
              "Draft a cover letter for a software engineer",
              chat_mode="writing", use_documents=True)
    assert d["data"]["free_chat"]["needs_documents"] is True
    assert d["reply"] == ""


def test_documents_pill_allowed_in_every_mode():
    """The registry: every one of the 7 listed modes (§92 +
    libraries mode + coding mode) allows the Documents pill, and so does
    every legacy mode — while PILL_MODES (the Search/DeepThink
    gate) is all 7 listed modes since §101 (tutor and writing
    allow both pills now) + libraries mode + coding mode."""
    assert len(MODES) == 7
    assert all(m["pills"].get("documents") is True for m in MODES), \
        [m["id"] for m in MODES if not m["pills"].get("documents")]
    assert len(LEGACY_MODES) == 9
    assert all(m["pills"].get("documents") is True
               for m in LEGACY_MODES), \
        [m["id"] for m in LEGACY_MODES
         if not m["pills"].get("documents")]
    assert PILL_MODES == frozenset({"free", "documents",
                                    "deep_research", "tutor",
                                    "writing", "libraries", "coding"})
