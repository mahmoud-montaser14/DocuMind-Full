"""§perf (streaming round) — POST /qa/ask/stream.

No live LLM calls: llm.chat / llm.available are fakes and
the prompt guard is forced off; one document is seeded
directly into the in-memory store. Run ONLY this file as
the smoke check (Mahmoud's 01:30 EET testing rule — no
full suite, no harness).
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import app as qa_app

app = FastAPI()
app.include_router(qa_app.router)
client = TestClient(app)

AI_EDU_TEXT = (
    "Artificial intelligence is transforming education. "
    "AI tutors help students learn, and education with AI is "
    "personalised for every student. Students also surf the web "
    "for learning resources.")
QUESTION = "How is artificial intelligence transforming education?"


def _sse_events(text: str):
    """Parse an SSE body into [(event, json-data), ...]."""
    events = []
    cur_event = None
    cur_data: list[str] = []
    for line in text.splitlines():
        if line.startswith("event: "):
            cur_event = line[len("event: "):]
        elif line.startswith("data: "):
            cur_data.append(line[len("data: "):])
        elif line == "" and cur_event is not None:
            events.append((cur_event, json.loads("".join(cur_data))))
            cur_event, cur_data = None, []
    return events


@pytest.fixture(autouse=True)
def _offline_seeded(monkeypatch):
    """Anonymous (no Supabase env), guard off, one seeded
    document, clean store + history before and after."""
    for var in ("SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY",
                "SUPABASE_ANON_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("problem3_agent.llm.guard_score",
                        lambda text: None)
    monkeypatch.setattr("problem1_rag.app.llm.available",
                        lambda: True)
    qa_app.store.clear()
    qa_app._history.clear()
    qa_app.store.add("chunk-1", "doc-1", AI_EDU_TEXT)
    yield
    qa_app.store.clear()
    qa_app._history.clear()


def _fake_chat_streaming(messages, temperature=0.0, max_tokens=None,
                         timeout_s=None, max_attempts=None,
                         min_interval=None, on_token=None):
    if on_token is not None:
        on_token("AI is ")
        on_token("transforming education.")
    return "AI is transforming education."


def test_ask_stream_token_then_done(monkeypatch):
    """token events in order, then `done` with the FULL /ask
    payload (answer, citations, retrieved, mode)."""
    monkeypatch.setattr("problem1_rag.app.llm.chat",
                        _fake_chat_streaming)
    r = client.post("/qa/ask/stream", json={"question": QUESTION})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/event-stream")
    events = _sse_events(r.text)
    assert events[0] == ("token", {"text": "AI is "})
    assert events[1] == ("token", {"text": "transforming education."})
    assert events[2][0] == "done"
    done = events[2][1]
    assert done["answer"] == "AI is transforming education."
    assert done["mode"] == "llm-grounded"
    assert done["abstained"] is False
    assert done["citations"], "grounded answer must carry citations"
    assert done["retrieved"], "grounded answer must carry retrieved"
    assert done["retrieved"][0]["doc_id"] == "doc-1"
    assert len(events) == 3


def test_ask_stream_without_on_token_returns_done_only(monkeypatch):
    """When llm.chat has no on_token parameter yet (the llm.py
    change not landed), the endpoint still returns the done
    payload — no tokens, no 500."""

    def fake_chat(messages, temperature=0.0, max_tokens=None,
                  timeout_s=None, max_attempts=None, min_interval=None):
        return "AI is transforming education."

    monkeypatch.setattr("problem1_rag.app.llm.chat", fake_chat)
    r = client.post("/qa/ask/stream", json={"question": QUESTION})
    assert r.status_code == 200, r.text
    events = _sse_events(r.text)
    assert len(events) == 1 and events[0][0] == "done"
    assert events[0][1]["answer"] == "AI is transforming education."


def test_ask_non_stream_unchanged(monkeypatch):
    """The /ask extraction (ask -> _ask_impl wrapper) did not
    change the non-stream endpoint's contract."""
    monkeypatch.setattr("problem1_rag.app.llm.chat",
                        _fake_chat_streaming)
    r = client.post("/qa/ask", json={"question": QUESTION})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"] == "AI is transforming education."
    assert body["mode"] == "llm-grounded"
    assert body["citations"] and body["retrieved"]


def test_ask_stream_validates_like_ask():
    """An empty question is a real 400 before the stream
    starts, exactly like /ask."""
    r = client.post("/qa/ask/stream", json={"question": "   "})
    assert r.status_code == 400
    r = client.post("/qa/ask/stream",
                    json={"question": QUESTION,
                          "scope": {"type": "weird"}})
    assert r.status_code == 400


def test_ask_stream_error_event(monkeypatch):
    """A turn failure inside the stream is an `error` event:
    a notebook scope as an anonymous caller is a 400 in
    /ask, and an error event here."""
    monkeypatch.setattr("problem1_rag.app.llm.chat",
                        _fake_chat_streaming)
    r = client.post("/qa/ask/stream",
                    json={"question": QUESTION,
                          "scope": {"type": "notebook",
                                    "notebook_id": "nb-1"}})
    assert r.status_code == 200, r.text
    assert _sse_events(r.text) == [
        ("error", {"message": "Notebooks need an account."})]
