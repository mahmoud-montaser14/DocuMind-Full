"""§86 (Documents pill): /qa/ask free_fallback — documents-first
with a free fallback, never an abstention when the pill is ON.

- Flag ON + docs cover -> grounded answer with citations.
- Flag ON + docs do NOT cover -> free answer WITH the marker
  and NO abstention string anywhere in the reply.
- Flag OFF (the default) -> today's abstention, unchanged.
- A model abstention after answerable retrieval is healed the
  same way when the flag is ON.
- No LLM at all + flag ON -> marker + a short no-model note,
  still no abstention string.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag.app import (ABSTENTION_TEXT, FREE_FALLBACK_MARKER,
                              FREE_FALLBACK_MARKER_AR, UPLOADS_DIR,
                              router as qa_router)

app = FastAPI()
app.include_router(qa_router)
client = TestClient(app)
SAMPLES_1 = Path(__file__).resolve().parents[2] / "src" / "problem1_rag" / "sample_docs"

FREE_ANSWER = "The weather in Cairo tomorrow is sunny, high 28C."
GROUNDED_ANSWER = ("Annual leave is 21 days per year "
                   "[leave-policy.txt#c0].")


@pytest.fixture(autouse=True)
def _clean_uploads():
    """Uploads are saved to disk by the endpoint: remove every file a
    test saved, so tests never leave real files in uploads/."""
    before = set(UPLOADS_DIR.iterdir()) if UPLOADS_DIR.exists() else set()
    yield
    if UPLOADS_DIR.exists():
        for p in UPLOADS_DIR.iterdir():
            if p not in before and p.is_file():
                p.unlink()


def _upload_samples():
    files = [("files", (p.name, p.read_bytes(), "text/plain"))
             for p in sorted(SAMPLES_1.glob("*.txt"))]
    r = client.post("/qa/upload", files=files)
    assert r.status_code == 200, r.text


def _fake_chat_factory(grounded_reply):
    """Translation -> identical (no retry); grounded prompt ->
    grounded_reply; anything else (the free fallback) -> a free
    general-knowledge answer."""
    def fake_chat(messages, **kwargs):
        system = messages[0]["content"]
        user = messages[-1]["content"]
        if "Translate the following question" in system:
            return user
        if "Documents:" in user:
            return grounded_reply
        return FREE_ANSWER
    return fake_chat


def test_free_fallback_on_covered_question_is_grounded(monkeypatch):
    """Flag ON + docs cover -> the grounded answer with citations,
    free_fallback False: the flag changes nothing when the
    documents do cover the question."""
    _upload_samples()
    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat",
                        _fake_chat_factory(GROUNDED_ANSWER))

    r = client.post("/qa/ask", json={
        "question": "How many days of annual leave do employees get?",
        "free_fallback": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["abstained"] is False
    assert body["free_fallback"] is False
    assert body["citations"], body
    assert "21" in body["answer"]
    assert FREE_FALLBACK_MARKER not in body["answer"]


def test_free_fallback_on_uncovered_question_is_free_with_marker(monkeypatch):
    """Flag ON + docs do NOT cover -> a free answer WITH the
    marker and NO abstention string anywhere in the reply."""
    _upload_samples()
    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat",
                        _fake_chat_factory(GROUNDED_ANSWER))

    r = client.post("/qa/ask", json={
        "question": "What is the weather in Cairo tomorrow?",
        "free_fallback": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["abstained"] is False
    assert body["free_fallback"] is True
    assert body["mode"] == "free-fallback"
    assert body["citations"] == []
    assert body["answer"].startswith(FREE_FALLBACK_MARKER + "\n\n")
    assert FREE_ANSWER in body["answer"]
    dumped = json.dumps(body)
    assert "couldn't find" not in dumped.lower()
    assert "لم أجد هذا" not in dumped


def test_free_fallback_off_keeps_the_abstention(monkeypatch):
    """Flag OFF (the default) -> the honest abstention, exactly
    as before: the flag only ever replaces abstention, never
    the grounded path."""
    _upload_samples()
    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat",
                        _fake_chat_factory(GROUNDED_ANSWER))

    r = client.post("/qa/ask", json={
        "question": "What is the weather in Cairo tomorrow?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["abstained"] is True
    assert body["free_fallback"] is False
    assert body["answer"] == ABSTENTION_TEXT


def test_free_fallback_arabic_question_gets_arabic_marker(monkeypatch):
    """The marker is localised like the abstention text
    (Arabic-script presence decides): an Arabic question gets
    the Arabic marker, never the English abstention."""
    _upload_samples()
    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat",
                        _fake_chat_factory(GROUNDED_ANSWER))

    r = client.post("/qa/ask", json={
        "question": "ما هو الطقس في القاهرة غداً؟",
        "free_fallback": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["abstained"] is False
    assert body["free_fallback"] is True
    assert body["answer"].startswith(FREE_FALLBACK_MARKER_AR + "\n\n")
    dumped = json.dumps(body)
    assert "couldn't find" not in dumped.lower()
    assert "لم أجد هذا" not in dumped


def test_free_fallback_heals_a_model_abstention(monkeypatch):
    """Retrieval covered the question but the model abstained
    anyway: with the flag ON the answer still comes back free
    with the marker — no branch of the pill-ON path returns
    the abstention sentence."""
    _upload_samples()
    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: True)
    monkeypatch.setattr("problem1_rag.app.llm.chat",
                        _fake_chat_factory(ABSTENTION_TEXT))

    r = client.post("/qa/ask", json={
        "question": "How many days of annual leave do employees get?",
        "free_fallback": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["abstained"] is False
    assert body["free_fallback"] is True
    assert body["answer"].startswith(FREE_FALLBACK_MARKER + "\n\n")
    assert FREE_ANSWER in body["answer"]
    dumped = json.dumps(body)
    assert "couldn't find" not in dumped.lower()


def test_free_fallback_without_llm_still_never_abstains(monkeypatch):
    """No model at all + flag ON -> marker + a short no-model
    note: the reply still carries no abstention string."""
    _upload_samples()
    monkeypatch.setattr("problem1_rag.app.llm.available", lambda: False)

    r = client.post("/qa/ask", json={
        "question": "What is the weather in Cairo tomorrow?",
        "free_fallback": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["abstained"] is False
    assert body["free_fallback"] is True
    assert body["answer"].startswith(FREE_FALLBACK_MARKER + "\n\n")
    dumped = json.dumps(body)
    assert "couldn't find" not in dumped.lower()
    assert "لم أجد هذا" not in dumped
