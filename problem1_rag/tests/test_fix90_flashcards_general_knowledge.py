"""Fix round §90 — water-cycle flashcards generate 0 cards.

Live evidence (4ec9881 verification): "Make 8 flashcards about
the water cycle", "Make flashcards about the water cycle" and
"اعمل بطاقات تعليمية عن دورة الماء" (DeepThink on and off) all
ended "The model did not return usable flashcards."; a fifth
attempt in a fresh flashcards-mode chat ended "No documents in
the library cover this topic." In the same deployment, 10 LLM
flashcards generated fine and were on-topic.

Diagnosis (reproduced locally with the real Qwen qwen3.8-27b
through the exact server path): TWO defects, one root cause —
the library does not cover the water cycle, and the endpoint
had no honest way to say so:

1. The retrieval gate is lexical-accident-driven: it passes
   when any library chunk shares ONE generic token with the
   topic ("cycle" in "machine learning life cycle" gives
   "water cycle" a keyword score of 0.5 and a combined score
   of 0.247, above the 0.12 threshold), and fails when no
   token is shared (Arabic "دورة الماء" scores 0.000 against
   the English documents). The same uncovered topic therefore
   400s in one wording and proceeds in another.
2. When the gate passes, §89's topic rule corners the model:
   the retrieved documents hold zero facts about the water
   cycle, and the prompt forbids inventing facts AND forbids
   padding with off-topic cards — so the honest model answers
   literally {"cards": []}, _parse_cards returns [], and the
   endpoint 502s. (Before §89 the same call padded the deck
   with the off-topic Stephen Oommen TED card.)

Fix: the library topic path falls back to general-knowledge
cards (grounded: false) when the library does not cover the
topic — either the gate fails (the old 400) or the grounded
call returns nothing usable (the live 502). The topic rule
still binds every card to the topic, and the client marks
the deck honestly (Free-chat source + ungrounded badge).
A notebook deck never falls back, and an LLM failure (503)
never falls back either.

All tests use the in-memory FakeSupabase from
test_supabase_store.py and a scripted LLM stub: no network,
no real project, no real Groq call.
"""
import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import app as qa_app
from problem1_rag import flashcards as fc
from problem1_rag import notebooks as nb
from problem1_rag.embeddings import VectorStore
from problem1_rag.retrieval import is_answerable, retrieve
from problem1_rag.tests.test_supabase_store import (
    FakeSupabase, _store_with_fake)

app = FastAPI()
app.include_router(qa_app.router)
app.include_router(nb.router)
app.include_router(fc.router)
client = TestClient(app)

LEAVE_TEXT = ("Annual leave is 21 days per year. The maximum annual "
              "leave that can be carried over is 7 days; the rest is "
              "forfeited.")
# A realistic GeeksforGeeks-style chunk: it shares exactly ONE
# generic token ("cycle") with the water-cycle topic — and that
# is enough to pass the retrieval gate (see the gate test).
CYCLE_TEXT = ("The machine learning life cycle consists of data "
              "collection, data preparation, model training, "
              "evaluation and deployment. Large language models "
              "are trained on huge text corpora and can be "
              "adapted with retrieval-augmented generation.")
TWO_CARDS = json.dumps({"cards": [
    {"question": "What is evaporation?",
     "answer": "Water turning into vapour."},
    {"question": "What is condensation?",
     "answer": "Vapour turning into liquid."}]})
EMPTY_CARDS = json.dumps({"cards": []})

A = {"Authorization": "Bearer <redacted>"}


def _clear_state():
    qa_app.store.clear()
    qa_app._history.clear()
    qa_app._loaded_files.clear()
    qa_app.stores.clear()
    qa_app._histories.clear()
    qa_app._notebook_histories.clear()
    qa_app._loaded_files_by_user.clear()


@pytest.fixture
def fc_env(monkeypatch):
    """Fake Supabase + auth ENABLED, wired into app, notebooks
    and flashcards — the same wiring as test_flashcards.py's
    fc_env."""
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.setattr("problem1_rag.notebooks._sb", sb)
    monkeypatch.setattr("problem1_rag.flashcards._sb", sb)
    monkeypatch.setenv("SUPABASE_URL", "https://fake.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "test-anon-key")
    auth_client = httpx.Client(
        transport=httpx.MockTransport(fake.handler),
        base_url="https://fake.supabase.co")
    monkeypatch.setattr("problem1_rag.auth._client", auth_client)
    monkeypatch.setattr("problem1_rag.auth._cache", {})
    _clear_state()
    yield fake, sb
    _clear_state()


@pytest.fixture
def llm_env(fc_env, monkeypatch):
    """fc_env + a scripted LLM: replies is a per-test queue of
    reply strings (or exceptions to raise). Yields
    (fake, sb, calls, replies) — appending to `replies`
    scripts the next call."""
    fake, sb = fc_env
    calls = []
    replies: list = []

    def fake_chat(messages, **kwargs):
        calls.append((messages, kwargs))
        if not replies:
            raise AssertionError("llm.chat called more times "
                                 "than scripted")
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(fc.llm, "available", lambda: True)
    monkeypatch.setattr(fc.llm, "chat", fake_chat)
    yield fake, sb, calls, replies


def _upload(headers, filename="notes.txt", text=LEAVE_TEXT):
    return client.post("/qa/upload", files=[
        ("files", (filename, text.encode(), "text/plain"))],
        headers=headers)


def _generate_topic(headers, topic, notebook_id=None, count=2):
    body = {"topic": topic, "count": count}
    if notebook_id is not None:
        body["notebook_id"] = notebook_id
    return client.post("/notebooks/flashcards", headers=headers,
                       json=body)


def _seed_notebook(headers, doc="leave.txt", text=LEAVE_TEXT,
                   title="Physics"):
    assert _upload(headers, doc, text).status_code == 200
    r = client.post("/notebooks", headers=headers,
                    json={"title": title})
    assert r.status_code == 201, r.text
    nb_id = r.json()["id"]
    r = client.post(f"/notebooks/{nb_id}/documents",
                    headers=headers, json={"doc_id": doc})
    assert r.status_code == 200, r.text
    return nb_id


# --- Diagnosis pins ---------------------------------------------------


def test_retrieval_gate_passes_on_one_generic_token():
    """The gate mechanism behind the live inconsistency: one
    shared generic token ("cycle") is enough for "water
    cycle" to pass the 0.12 threshold against a chunk about
    the machine-learning life cycle — while the Arabic topic
    shares no token with the English documents and scores
    exactly 0. The same uncovered topic therefore 400s in
    one wording and proceeds in another. (Fails on a gate
    that required a real topical match.)"""
    store = VectorStore()
    store.add("c1", "geeksforgeeks", CYCLE_TEXT)
    results = retrieve(store, "water cycle", top_k=5)
    assert is_answerable(results)
    assert results[0]["doc_id"] == "geeksforgeeks"
    assert results[0]["combined_score"] >= 0.12
    arabic = retrieve(store, "دورة الماء", top_k=5)
    assert not is_answerable(arabic)
    assert arabic[0]["combined_score"] == 0.0


# --- The fix: library fallback ----------------------------------------


def test_cornered_model_falls_back_to_general_knowledge(llm_env):
    """The exact live bug: the gate passes (one "cycle"
    token), the grounded call gets documents with zero
    water-cycle facts, and the honest model answers
    {"cards": []} — the §89 topic rule forbids inventing and
    forbids padding. The endpoint must fall back to
    general-knowledge cards (grounded false) instead of
    502ing. (Fails on pre-change code with the 502.)"""
    _fake, _sb, calls, replies = llm_env
    assert _upload(A, "cycle.txt", CYCLE_TEXT).status_code == 200
    replies.extend([EMPTY_CARDS, TWO_CARDS])
    r = _generate_topic(A, "water cycle")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["grounded"] is False
    assert body["stored"] is False
    assert body["notebook_id"] is None
    assert len(body["cards"]) == 2
    assert body["cards"][0]["question"] == "What is evaporation?"
    assert len(calls) == 2
    # Call 1: grounded — the retrieved chunk is in the prompt,
    # and the topic rule binds every card to the topic.
    grounded_system = calls[0][0][0]["content"]
    assert "from the documents below" in grounded_system
    assert "Every card must be about water cycle" in grounded_system
    assert CYCLE_TEXT in calls[0][0][1]["content"]
    # Call 2: general knowledge — no documents anywhere.
    general_system = calls[1][0][0]["content"]
    assert "from your own general knowledge" in general_system
    assert "Every card must be about water cycle" in general_system
    assert "Documents" not in calls[1][0][1]["content"]
    assert calls[1][0][1]["content"] == "Topic: water cycle"


def test_second_uncovered_topic_falls_back(llm_env):
    """A second uncovered general-knowledge topic — the
    fallback is not water-cycle-specific."""
    _fake, _sb, calls, replies = llm_env
    assert _upload(A, "leave.txt", LEAVE_TEXT).status_code == 200
    replies.append(TWO_CARDS)
    r = _generate_topic(A, "photosynthesis")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["grounded"] is False
    assert len(body["cards"]) == 2
    assert len(calls) == 1
    assert "from your own general knowledge" in \
        calls[0][0][0]["content"]


def test_arabic_uncovered_topic_falls_back_in_arabic(llm_env):
    """An Arabic topic the library does not cover falls back
    too — and the fallback cards are Arabic (the language
    follows the request, not the documents)."""
    _fake, _sb, calls, replies = llm_env
    assert _upload(A, "leave.txt", LEAVE_TEXT).status_code == 200
    replies.append(TWO_CARDS)
    r = _generate_topic(A, "دورة الماء")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["grounded"] is False
    assert len(body["cards"]) == 2
    system = calls[0][0][0]["content"]
    assert "in Arabic" in system
    assert "keep technical terms in English" in system


def test_general_knowledge_prompt_binds_every_card_to_topic(
        monkeypatch):
    """The fallback prompt keeps the §89 on-topic binding:
    every card about the topic, fewer cards rather than
    off-topic padding — the general-knowledge deck cannot
    pad with an unrelated card either."""
    calls = []

    def fake_chat(messages, **kwargs):
        calls.append((messages, kwargs))
        return TWO_CARDS

    monkeypatch.setattr(fc.llm, "chat", fake_chat)
    cards = fc._generate_cards_general_knowledge("water cycle", 10)
    assert len(cards) == 2
    system = calls[0][0][0]["content"]
    assert "about water cycle" in system
    assert "up to 10 flashcards" in system
    assert "Every card must be about water cycle" in system
    assert "write fewer cards rather than padding the deck" in system
    assert "document" not in system.lower()
    assert calls[0][0][1]["content"] == "Topic: water cycle"


# --- What does NOT fall back ------------------------------------------


def test_notebook_topic_uncovered_stays_grounded_502(llm_env):
    """A notebook deck never falls back: cards from a notebook
    are that notebook's sources by definition, so a topic the
    notebook does not cover still 502s — with exactly one LLM
    call and no general-knowledge attempt."""
    _fake, _sb, calls, replies = llm_env
    nb_id = _seed_notebook(A)
    replies.append(EMPTY_CARDS)
    r = _generate_topic(A, "water cycle", notebook_id=nb_id)
    assert r.status_code == 502, r.text
    assert "usable flashcards" in r.json()["detail"]
    assert len(calls) == 1
    assert "from the documents below" in calls[0][0][0]["content"]


def test_llm_failure_503_propagates_without_fallback(llm_env):
    """An LLM failure is a real error, not an uncovered topic:
    the grounded call raises, the endpoint answers 503, and
    no general-knowledge call is attempted — there is no
    second model to try."""
    _fake, _sb, calls, replies = llm_env
    assert _upload(A, "cycle.txt", CYCLE_TEXT).status_code == 200
    replies.append(RuntimeError("provider down"))
    r = _generate_topic(A, "water cycle")
    assert r.status_code == 503, r.text
    assert len(calls) == 1
