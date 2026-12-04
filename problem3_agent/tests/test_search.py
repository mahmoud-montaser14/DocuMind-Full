"""Decision 55 tests — smart web search for the free chat.

The LLM is stubbed (no key needed); the search API is stubbed
with a canned Serper response. The wiring is exercised end to
end through POST /agent/chat with free=true.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent import agent
from problem3_agent.agent import clear_sessions
from problem3_agent.app import router as agent_router
from problem3_agent.search import (format_results, rule_says_no_search,
                                   search_config, web_search)

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_sessions():
    clear_sessions()
    yield
    clear_sessions()


def _chat(session_id, message):
    r = client.post("/agent/chat",
                    json={"session_id": session_id, "message": message,
                          "free": True})
    assert r.status_code == 200, r.text
    return r.json()


# --- rule gate -------------------------------------------------

@pytest.mark.parametrize("message", [
    "hello", "hi", "السلام عليكم", "اهلا", "صباح الخير",
    "thanks", "شكرا", "تمام",
    "write a story about a cat", "اكتبلي قصة عن القمر",
    "what do you think of this idea", "رأيك ايه في الكلام ده",
    "write code to sort a list", "اكتب كود يطبع الارقام",
    "احسب 12 في 7", "calculate the area of a circle",
])
def test_rule_gate_blocks_no_search_messages(message):
    assert rule_says_no_search(message) is True, message


@pytest.mark.parametrize("message", [
    "What is the price of the dollar today?",
    "Who won the match yesterday?",
    "آخر أخبار الذكاء الاصطناعي",
    "سعر الذهب النهاردة كام؟",
    "Explain photosynthesis",
    "اشرح لي التمثيل الضوئي",
])
def test_rule_gate_passes_searchable_messages(message):
    assert rule_says_no_search(message) is False, message


# --- config ----------------------------------------------------

def test_search_config_missing_or_placeholder(monkeypatch):
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    assert search_config() is None
    monkeypatch.setenv("SERPER_API_KEY", "your_serper_api_key_here")
    assert search_config() is None
    monkeypatch.setenv("SERPER_API_KEY", "abc123realkey")
    assert search_config() == "abc123realkey"


# --- Serper parsing --------------------------------------------

_SERPER_RESPONSE = {
    "organic": [
        {"title": "Dollar price today",
         "snippet": "The dollar is trading at 48.5 EGP today.",
         "link": "https://example.com/dollar"},
        {"title": "Second result",
         "snippet": "x" * 500,
         "link": "https://example.org/second"},
        {"title": "", "snippet": "no title", "link": "https://bad.example/"},
        {"title": "No link", "snippet": "no link", "link": ""},
    ],
}


class _FakeResp:
    def __init__(self, status=200, payload=None):
        self.status_code = status
        self._payload = payload or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def test_web_search_parses_serper_results():
    seen = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        seen["url"] = url
        seen["query"] = json["q"]
        seen["key"] = headers["X-API-KEY"]
        return _FakeResp(200, _SERPER_RESPONSE)

    results = web_search("dollar price today", "fake-key",
                         http_post=fake_post)
    assert seen["url"].endswith("/search")
    assert seen["query"] == "dollar price today"
    assert seen["key"] == "fake-key"
    # Only the two well-formed results survive; long snippets are cut.
    assert [r["title"] for r in results] == ["Dollar price today",
                                             "Second result"]
    assert results[0]["link"] == "https://example.com/dollar"
    assert len(results[1]["snippet"]) <= 300


def test_web_search_raises_on_api_error():
    def fake_post(url, json=None, headers=None, timeout=None):
        return _FakeResp(401, {"error": "invalid key"})

    with pytest.raises(RuntimeError):
        web_search("anything", "bad-key", http_post=fake_post)


def test_format_results_is_dated_and_capped():
    text = format_results([{"title": "T", "snippet": "S",
                            "link": "https://example.com"}])
    assert "Web search results (retrieved " in text
    assert "1. T" in text and "https://example.com" in text


# --- free-chat wiring ------------------------------------------

def _stubbed_chat(calls, decide_json, answer="The answer."):
    """Fake llm.chat: the decide call (JSON prompt) gets the canned
    decision; the answer call gets `answer`. Every call is recorded
    with its system prompt so tests can inspect what the model saw."""
    def fake(messages, temperature=0.0, max_tokens=1024, min_interval=None):
        system = messages[0]["content"]
        calls.append(system)
        if system.startswith("Answer with valid JSON only"):
            return decide_json
        assert "friendly, helpful general assistant" in system
        return answer
    return fake


def test_free_chat_searches_when_decide_says_yes(monkeypatch):
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat(calls,
                      '{"needed": true, "query": "dollar price today"}',
                      answer="The dollar is 48.5 EGP [1]."))
    monkeypatch.setattr("problem3_agent.agent.search_config",
                        lambda: "fake-key")
    monkeypatch.setattr(
        "problem3_agent.agent.web_search",
        lambda q, k: [{"title": "Dollar price today",
                       "snippet": "The dollar is trading at 48.5 EGP.",
                       "link": "https://example.com/dollar"}])
    body = _chat("s-search", "What is the price of the dollar today?")
    free = body["data"]["free_chat"]
    assert free["search"]["used"] is True
    assert free["search"]["query"] == "dollar price today"
    assert free["search"]["sources"][0]["link"] == \
        "https://example.com/dollar"
    assert body["grounding"]["grounded"] is True
    assert body["grounding"]["source"] == "web search"
    actions = [t["action"] for t in body["trace"]]
    assert "search_decide" in actions and "search_used" in actions
    # The answer call saw the search results as grounding.
    assert any("Web search results" in c for c in calls), calls
    assert body["reply"] == "The dollar is 48.5 EGP [1]."


def test_free_chat_no_search_without_key(monkeypatch):
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat(calls, '{"needed": true, "query": "x"}'))
    monkeypatch.setattr("problem3_agent.agent.search_config",
                        lambda: None)
    body = _chat("s-nokey", "What is the price of the dollar today?")
    # One call only (the answer) — the decide step never ran.
    assert len(calls) == 1
    assert "search" not in body["data"]["free_chat"]
    assert body["grounding"]["grounded"] is False


def test_free_chat_no_search_for_greeting(monkeypatch):
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat(calls, '{"needed": true, "query": "x"}',
                      answer="Hello! How can I help?"))
    monkeypatch.setattr("problem3_agent.agent.search_config",
                        lambda: "fake-key")
    body = _chat("s-greet", "hello")
    assert len(calls) == 1, calls
    assert "search" not in body["data"]["free_chat"]
    assert body["reply"].startswith("Hello!")


def test_free_chat_search_failure_falls_back(monkeypatch):
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat(calls,
                      '{"needed": true, "query": "dollar price today"}',
                      answer="I do not know the current price."))
    monkeypatch.setattr("problem3_agent.agent.search_config",
                        lambda: "fake-key")

    def failing_search(q, k):
        raise RuntimeError("HTTP 401")

    monkeypatch.setattr("problem3_agent.agent.web_search", failing_search)
    body = _chat("s-fail", "What is the price of the dollar today?")
    assert "search" not in body["data"]["free_chat"]
    actions = [t["action"] for t in body["trace"]]
    assert "search_failed" in actions
    assert body["reply"] == "I do not know the current price."
    # The answer call still happened (no crash, no invented search).
    assert len(calls) == 2


def test_free_chat_decide_no_means_no_search(monkeypatch):
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat(calls, '{"needed": false, "query": ""}'))
    monkeypatch.setattr("problem3_agent.agent.search_config",
                        lambda: "fake-key")
    monkeypatch.setattr("problem3_agent.agent.web_search",
                        lambda q, k: pytest.fail("search must not run"))
    body = _chat("s-decidno", "Explain photosynthesis")
    assert "search" not in body["data"]["free_chat"]
    assert len(calls) == 2  # decide + answer
