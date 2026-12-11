"""§100 (Items 4/5, user requests 2026-12-07): web search in
TUTOR and WRITING modes — search ON.

Tutor: a forced search grounds the explanation in web results
(the note contract is reused, so prompt + verification both
run against the search results); an empty/failed search falls
back to the normal note path; without force_search no search
runs at all.

Writing: a forced search appends the web results to the
writing system prompt and the answer carries the search data;
the writing system-prompt marker still holds with no pills.

§101 (user request 2026-12-07, reversing §100): DeepThink
works in tutor and writing normally — the two tests that
asserted it NEVER reaches the reasoning model now assert it
DOES (they encoded the reversed decision, not a regression).

No LLM key needed: the model and the search are stubbed.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent import agent as agent_module
from problem3_agent import free_router as free_router_module
from problem3_agent.agent import _EXPLAIN_CACHE, clear_sessions
from problem3_agent.app import router as agent_router

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)

RESULTS = {
    "provider": "tavily",
    "results": [
        {"title": "Photosynthesis — Wikipedia",
         "link": "https://en.wikipedia.org/wiki/Photosynthesis",
         "snippet": "Photosynthesis converts light energy.",
         "content": "Photosynthesis converts sunlight into "
                    "chemical energy in plants."},
        {"title": "Photosynthesis — Britannica",
         "link": "https://www.britannica.com/science/photosynthesis",
         "snippet": "Plants use chlorophyll to capture light.",
         "content": "Plants use chlorophyll to capture light "
                    "and make glucose."},
    ],
    "failed": [],
}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    clear_sessions()
    free_router_module._LLM_CACHE.clear()
    free_router_module._DOC_CACHE.clear()
    _EXPLAIN_CACHE.clear()
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    yield
    clear_sessions()
    free_router_module._LLM_CACHE.clear()
    free_router_module._DOC_CACHE.clear()
    _EXPLAIN_CACHE.clear()


def _chat(session_id, message, **kwargs):
    body = {"session_id": session_id, "message": message}
    body.update(kwargs)
    r = client.post("/agent/chat", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def _search(results):
    return lambda q, **kwargs: results


def _fake_llm(monkeypatch):
    """Explain prompt -> explanation JSON (single-sentence
    values, so verification counts 5 sentences); verify
    prompt -> all-true verdicts (one per numbered sentence);
    anything else (quiz generation) -> raise, so the tutor
    check question falls back to the deterministic bank."""
    seen = {}

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, **kwargs):
        text = "\n".join(m["content"] for m in messages)
        if "For each numbered sentence below" in text:
            # Only the numbered lines AFTER the "Sentences:"
            # marker count — the source note above it (web
            # results) is itself a numbered list.
            after = text.split("Sentences:", 1)[1]
            lines = [ln for ln in after.splitlines()
                     if ln.split(".")[0].strip().isdigit()]
            return json.dumps({"verdicts": [True] * len(lines)})
        if "Explain the topic below" in text:
            seen["explain"] = text
            return json.dumps({
                "definition": "Photosynthesis converts sunlight "
                              "into chemical energy.",
                "key_points": [
                    "Plants use chlorophyll to capture light.",
                    "Water and carbon dioxide are the inputs."],
                "example": "A leaf in sunlight makes glucose.",
                "common_mistake": "Photosynthesis does not happen "
                                  "in the dark."})
        raise AssertionError("unexpected LLM call: " + text[:120])

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    return seen


def _actions(body):
    return [t["action"] for t in body.get("trace", [])]


# --- Tutor + search ---------------------------------------------------


def test_tutor_force_search_grounds_explanation_in_web(monkeypatch):
    """Tutor + force_search: the explanation is grounded in the
    web results (source "web search"), the search data rides
    on the reply, and the trace says the search was used."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search(RESULTS))
    seen = _fake_llm(monkeypatch)
    body = _chat("tw-1", "explain photosynthesis",
                 mode="tutor", force_search=True)
    assert body["chat_mode"] == "tutor", body
    assert body["intent"] == "explain_topic", body
    exp = body["data"]["explanation"]
    assert exp["grounded"] is True, exp
    assert exp["source"] == "web search", exp
    assert "Photosynthesis converts sunlight" in exp["definition"], exp
    # The note the model was asked from IS the web results.
    assert "web search" in seen["explain"], seen
    assert "Photosynthesis — Wikipedia" in seen["explain"], seen
    search = body["data"]["free_chat"]["search"]
    assert search["used"] is True, search
    assert search["query"] == "explain photosynthesis", search
    assert search["provider"] == "tavily", search
    assert [s["title"] for s in search["sources"]] == [
        "Photosynthesis — Wikipedia", "Photosynthesis — Britannica"]
    assert "tutor_search_used" in _actions(body), body["trace"]
    # The grounded badge derives from data.explanation.
    assert body["grounding"]["grounded"] is True, body
    assert body["grounding"]["source"] == "web search", body


def test_tutor_force_search_empty_falls_back_to_note(monkeypatch):
    """Tutor + force_search with no results: no crash, no
    search data on the reply — the normal note path runs
    (here the curated mitosis note grounds the explanation),
    and the trace records the empty search."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search({"provider": None, "results": [],
                                 "failed": []}))
    _fake_llm(monkeypatch)
    body = _chat("tw-2", "explain mitosis",
                 mode="tutor", force_search=True)
    assert body["chat_mode"] == "tutor", body
    assert body["intent"] == "explain_topic", body
    exp = body["data"]["explanation"]
    assert exp["grounded"] is True, exp
    assert exp["source"] == "mitosis", exp
    assert body["data"].get("free_chat") is None, body
    assert "tutor_search_empty" in _actions(body), body["trace"]
    assert "tutor_search_used" not in _actions(body), body["trace"]


def test_tutor_force_search_failure_falls_back_to_note(monkeypatch):
    """Tutor + force_search with a raising search: the same
    fallback, with the failure traced — never a 500."""

    def _boom(q, **kwargs):
        raise RuntimeError("search down")

    monkeypatch.setattr("problem3_agent.agent.fallback_search", _boom)
    _fake_llm(monkeypatch)
    body = _chat("tw-3", "explain mitosis",
                 mode="tutor", force_search=True)
    assert body["chat_mode"] == "tutor", body
    exp = body["data"]["explanation"]
    assert exp["grounded"] is True, exp
    assert exp["source"] == "mitosis", exp
    assert body["data"].get("free_chat") is None, body
    assert "tutor_search_failed" in _actions(body), body["trace"]


def test_tutor_deepthink_now_reaches_reasoning(monkeypatch):
    """§101: DeepThink in tutor works normally now (user request
    2026-12-07, reversing §100): a deepthink flag routes the
    explanation through the reasoning model and surfaces its
    thinking — while the search itself still grounds it."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search(RESULTS))
    _fake_llm(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat_with_reasoning",
        lambda *a, **k: (json.dumps({
            "definition": "Photosynthesis converts sunlight "
                          "into chemical energy.",
            "key_points": [
                "Plants use chlorophyll to capture light.",
                "Water and carbon dioxide are the inputs."],
            "example": "A leaf in sunlight makes glucose.",
            "common_mistake": "Photosynthesis does not happen "
                              "in the dark."}),
                         "reasoning about photosynthesis", True))
    body = _chat("tw-4", "explain photosynthesis",
                 mode="tutor", force_search=True, deepthink=True)
    assert body["intent"] == "explain_topic", body
    assert body["thinking"] == "reasoning about photosynthesis", body
    assert body["deepthink_effort"] == "high", body
    assert body["deepthink_status"] == "ok", body
    # ... while the search itself still ran and grounded it.
    assert body["data"]["explanation"]["grounded"] is True, body
    assert body["data"]["explanation"]["source"] == "web search", body
    assert body["data"]["free_chat"]["search"]["used"] is True, body


def test_tutor_without_force_search_never_searches(monkeypatch):
    """Tutor WITHOUT force_search is unchanged: no search runs
    at all (the strict tutor still answers from its notes —
    here the curated photosynthesis note — never the web)."""

    def _must_not_search(q, **kwargs):
        raise AssertionError("fallback_search must not run without "
                             "force_search in tutor mode")

    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _must_not_search)
    _fake_llm(monkeypatch)
    body = _chat("tw-5", "explain photosynthesis", mode="tutor")
    assert body["intent"] == "explain_topic", body
    exp = body["data"]["explanation"]
    assert exp["grounded"] is True, exp
    assert exp["source"] == "photosynthesis", exp
    assert body["data"].get("free_chat") is None, body


def test_tutor_web_explanation_is_not_cached(monkeypatch):
    """A web-grounded explanation is never cached: the same
    question twice runs the search twice (live results go
    stale), and the second answer is still grounded."""
    calls = {"n": 0}

    def _counting_search(q, **kwargs):
        calls["n"] += 1
        return RESULTS

    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _counting_search)
    _fake_llm(monkeypatch)
    first = _chat("tw-6", "explain photosynthesis",
                  mode="tutor", force_search=True)
    second = _chat("tw-6", "explain photosynthesis",
                   mode="tutor", force_search=True)
    assert first["data"]["explanation"]["grounded"] is True, first
    assert second["data"]["explanation"]["grounded"] is True, second
    assert calls["n"] == 2, calls


# --- Writing + search -------------------------------------------------


def test_writing_force_search_grounds_answer(monkeypatch):
    """Writing + force_search: the web results are appended to
    the writing system prompt, and the answer carries the
    search data with sources."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search(RESULTS))
    seen = {}

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, **kwargs):
        seen["system"] = "\n".join(
            m["content"] for m in messages if m["role"] == "system")
        return "Mode answer."

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("tw-7", "Write an introduction about AI",
                 mode="writing", force_search=True)
    assert body["chat_mode"] == "writing", body
    assert body["reply"] == "Mode answer.", body
    assert "Writing mode" in seen["system"], seen
    assert "Photosynthesis — Wikipedia" in seen["system"], seen
    search = body["data"]["free_chat"]["search"]
    assert search["used"] is True, search
    assert search["provider"] == "tavily", search
    assert [s["title"] for s in search["sources"]] == [
        "Photosynthesis — Wikipedia", "Photosynthesis — Britannica"]


def test_writing_deepthink_now_reaches_reasoning(monkeypatch):
    """§101: DeepThink in writing works normally now (user
    request 2026-12-07, reversing §100 Item 5): a deepthink
    flag routes the writing answer through the reasoning model
    and surfaces its thinking."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search({"provider": None, "results": [],
                                 "failed": []}))
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat_with_reasoning",
        lambda *a, **k: ("Mode answer.", "api reasoning", True))
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        lambda *a, **k: "Mode answer.")
    body = _chat("tw-8", "Write an introduction about AI",
                 mode="writing", deepthink=True)
    assert body["chat_mode"] == "writing", body
    assert body["reply"] == "Mode answer.", body
    assert body["thinking"] == "api reasoning", body
    assert body["deepthink_effort"] == "high", body
    assert body["deepthink_status"] == "ok", body


def test_writing_mode_constrained_system_prompt(monkeypatch):
    """Writing with no pills is unchanged: the free chain runs
    with its own constrained system instruction (the marker
    test that lived in test_modes._PROMPT_MODES before §100
    moved writing out of the ignores-pills set)."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search({"provider": None, "results": [],
                                 "failed": []}))
    seen = {}

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, **kwargs):
        seen["system"] = "\n".join(
            m["content"] for m in messages if m["role"] == "system")
        return "Mode answer."

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("tw-9", "photosynthesis", mode="writing")
    assert body["chat_mode"] == "writing", body
    assert body["reply"] == "Mode answer.", body
    assert "Writing mode" in seen["system"], seen
