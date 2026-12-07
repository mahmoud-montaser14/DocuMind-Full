"""§97 — server fix round, problem3 side.

3d: a free question mid-quiz ("ما هي عاصمة فرنسا؟" at
fractions Q2, score 1/10) used to append a fresh 1-question
check quiz on the free topic and OVERWRITE current_quiz —
the fractions quiz was lost, never resumed. Now the check
question is skipped while a quiz is active: the free answer
stands alone and the active quiz survives the turn (the next
answer still grades it, at its own index and score).
3a (agent path): Documents mode + source بحث ("لخّص لي
باختصار ما الموجود في مستنداتي") used to run the web-search
branch and ask the user to send the documents the library
already holds. Now the free node answers from the real
library inventory (titles + citations, mode library-meta)
whatever source the message carries — signed-in only; an
anonymous turn falls through to the old behaviour.
"""
import copy
import sys
import time
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import app as qa_app
from problem1_rag.tests.test_supabase_store import (
    FakeSupabase, _store_with_fake)
from problem3_agent import agent, tutor_store
from problem3_agent.agent import clear_sessions
from problem3_agent.app import router as agent_router

app = FastAPI()
app.include_router(qa_app.router)
app.include_router(agent_router)
client = TestClient(app)

A = {"Authorization": "Bearer <redacted>"}
LEAVE_TEXT = ("Annual leave is 21 days per year. The maximum annual "
              "leave that can be carried over is 7 days; the rest is "
              "forfeited.")
AI_EDU_TEXT = (
    "Artificial intelligence is transforming education. "
    "AI tutors help students learn, and education with AI is "
    "personalised for every student.")


@pytest.fixture(autouse=True)
def _clean_sessions():
    clear_sessions()
    yield
    clear_sessions()


def _chat(session_id, message, mode=None, free=False, headers=None,
          **extra):
    body = {"session_id": session_id, "message": message, "free": free}
    if mode is not None:
        body["chat_mode"] = mode
    body.update(extra)
    r = client.post("/agent/chat", json=body, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()


def _no_llm(monkeypatch):
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: False)


class _FakeTutorStore:
    """In-memory tutor_sessions (same shape as the §95 fake):
    save deep-copies, like Supabase JSON snapshots."""

    def __init__(self):
        self.rows = {}

    def get_tutor_session(self, session_id):
        row = self.rows.get(session_id)
        return copy.deepcopy(row) if row is not None else None

    def save_tutor_session(self, session_id, state, user_id=None,
                           version=None):
        # §98 (N-14): mirror the real store — a user_id binds
        # the row to that user under _owner_user_id.
        # §98 (F-05): mirror the real store's CAS — an explicit
        # version must beat the stored one or the write is
        # refused; a missing version bumps the stored one.
        saved = copy.deepcopy(state)
        if user_id is not None:
            saved["_owner_user_id"] = user_id
        stored = (self.rows.get(session_id) or {}).get("state") or {}
        stored_version = stored.get("_tutor_version") or 0
        if version is None:
            incoming = stored_version + 1
        else:
            incoming = version
            if incoming <= stored_version:
                raise tutor_store.TutorStoreError(
                    f"stale tutor version {incoming} <= stored "
                    f"{stored_version} for session {session_id}")
        saved["_tutor_version"] = incoming
        self.rows[session_id] = {"state": saved,
                                 "updated_at": time.time()}

    def delete_tutor_session(self, session_id):
        self.rows.pop(session_id, None)


@pytest.fixture
def _fake_store(monkeypatch):
    store = _FakeTutorStore()
    monkeypatch.setattr(
        "problem3_agent.agent.tutor_store.enabled", lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.tutor_store.get_tutor_session",
        store.get_tutor_session)
    monkeypatch.setattr(
        "problem3_agent.agent.tutor_store.save_tutor_session",
        store.save_tutor_session)
    monkeypatch.setattr(
        "problem3_agent.agent.tutor_store.delete_tutor_session",
        store.delete_tutor_session)
    return store


def _paris_llm(monkeypatch):
    """The LLM answers ONLY the Paris explanation (the free
    question under test); every other call raises, so quiz
    generation / grading fall back to the deterministic bank
    exactly as with no LLM at all."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.guard_score",
                        lambda *a, **k: None)

    def _chat_fn(messages, **kwargs):
        prompt = messages[-1]["content"]
        if "France" in prompt or "Paris" in prompt \
                or "عاصمة" in prompt or "فرنسا" in prompt:
            import json
            return json.dumps({
                "definition": "باريس هي عاصمة فرنسا.",
                "key_points": ["باريس هي العاصمة",
                               "تقع في شمال فرنسا"],
                "example": "برج إيفل في باريس.",
                "common_mistake": "الخلط بين باريس ومدينة أخرى."})
        raise RuntimeError("no LLM for this prompt in this test")

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _chat_fn)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat_utility",
        lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("no utility LLM in this test")))


# --- 3d: a free question must not clobber the active quiz -------------------


def test_free_question_mid_quiz_keeps_quiz(monkeypatch, _fake_store):
    """The live 3d shape: fractions quiz started, Q1 answered
    ("b", score 1/10, Q2 shown), then a free question in the
    same thread. The free answer stands alone (Paris, no new
    1-question quiz), the fractions quiz survives untouched —
    and the next "b" grades Q2 (index 1, score stays 1 — Q2's
    answer is "c") and shows Q3. The quiz turns run with no
    LLM (the curated fractions bank, like the §95 tests — the
    English quiz, whose bank is arithmetic; the Arabic quiz
    uses generic study questions instead); the Paris LLM is
    enabled ONLY for the free turn, so the bank — not the
    LLM-failure template set — is what is graded."""
    _no_llm(monkeypatch)
    first = _chat("quiz3d", "quiz me on fractions", mode="tutor")
    assert first["intent"] == "generate_quiz", first
    assert "What is 1/2 + 1/4?" in first["reply"], first

    second = _chat("quiz3d", "b", mode="tutor")
    assert second["intent"] == "evaluate_answer", second
    assert second["data"]["evaluation"]["score"] == 1, second
    assert "Question 2" in second["reply"], second

    _paris_llm(monkeypatch)
    free = _chat("quiz3d", "ما هي عاصمة فرنسا؟", mode="tutor")
    assert "باريس" in free["reply"], free
    # No new 1-question quiz on Paris: no quiz block in the
    # reply, no quiz data at all.
    assert "السؤال 1 من 1" not in free["reply"], free
    assert "quiz" not in (free.get("data") or {}), free
    assert free.get("data", {}).get("explanation") is not None, free
    # The fractions quiz survives the free turn untouched.
    session = agent.get_session("quiz3d")
    quiz = session["current_quiz"]
    assert quiz["current_index"] == 1, quiz
    assert quiz["score"] == 1, quiz
    assert len(quiz["questions"]) == 10, quiz

    _no_llm(monkeypatch)
    third = _chat("quiz3d", "b", mode="tutor")
    assert third["intent"] == "evaluate_answer", third
    ev = third["data"]["evaluation"]
    assert ev["question_index"] == 1, ev
    assert ev["correct"] is False, ev
    assert ev["score"] == 1, ev  # wrong answer: score stays
    assert "What is 2/3 of 12?" in third["reply"], third


def test_free_question_with_no_active_quiz_still_teaches(
        monkeypatch, _fake_store):
    """The other side of the guard: with NO quiz active, a
    teach turn still ends with its one check question (the
    §91 behaviour) — the guard skips it only while a quiz
    runs, it does not remove it."""
    _paris_llm(monkeypatch)
    free = _chat("quiz3d-free", "ما هي عاصمة فرنسا؟", mode="tutor")
    assert "باريس" in free["reply"], free
    session = agent.get_session("quiz3d-free")
    quiz = session.get("current_quiz")
    assert quiz is not None, session
    assert len(quiz["questions"]) == 1, quiz


# --- 3a: the agent free node answers a meta question from the library -------


@pytest.fixture
def lib_env(monkeypatch):
    """Fake Supabase + auth ENABLED, wired into problem1 (the
    library the agent reads) — the same wiring as the
    notebook nb_env."""
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.setattr("problem1_rag.notebooks._sb", sb)
    monkeypatch.setattr("problem1_rag.deep_research._sb", sb)
    monkeypatch.setattr("problem1_rag.library_meta._sb", sb)
    monkeypatch.setenv("SUPABASE_URL", "https://fake.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "test-anon-key")
    auth_client = httpx.Client(
        transport=httpx.MockTransport(fake.handler),
        base_url="https://fake.supabase.co")
    monkeypatch.setattr("problem1_rag.auth._client", auth_client)
    monkeypatch.setattr("problem1_rag.auth._cache", {})
    qa_app.store.clear()
    qa_app._history.clear()
    qa_app._loaded_files.clear()
    qa_app.stores.clear()
    qa_app._histories.clear()
    qa_app._notebook_histories.clear()
    qa_app._loaded_files_by_user.clear()
    yield fake, sb
    qa_app.store.clear()
    qa_app._history.clear()
    qa_app._loaded_files.clear()
    qa_app.stores.clear()
    qa_app._histories.clear()
    qa_app._notebook_histories.clear()
    qa_app._loaded_files_by_user.clear()


def _seed_library():
    for name, text in (("leave-policy.txt", LEAVE_TEXT),
                       ("ai-education.txt", AI_EDU_TEXT)):
        r = client.post("/qa/upload", files=[
            ("files", (name, text.encode(), "text/plain"))],
            headers=A)
        assert r.status_code == 200, r.text


def test_agent_meta_question_with_search_source(lib_env, monkeypatch):
    """The live 3a path, end to end: signed-in, Documents mode
    (chat_mode free — the client sends toolMode free) with
    force_search=True (source بحث). The reply is the library
    inventory — real titles, cited, mode library-meta,
    grounding source library — NOT a web search and never
    'send me the documents'."""
    _no_llm(monkeypatch)
    _seed_library()
    body = _chat("meta1",
                 "لخّص لي باختصار ما الموجود في مستنداتي",
                 mode="free", headers=A, force_search=True)
    assert "leave-policy.txt" in body["reply"], body
    assert "ai-education.txt" in body["reply"], body
    assert "أرسل" not in body["reply"] and "ارسل" not in body["reply"], body
    free_chat = body["data"]["free_chat"]
    assert free_chat["mode"] == "library-meta", body
    assert free_chat["citations"], body
    assert body["grounding"]["grounded"] is True, body
    assert body["grounding"]["source"] == "library", body


@pytest.mark.parametrize("question", [
    "اعطني ملخص مستنداتي باختصار",
    "ايه الملفات الموجودة عندي؟",
    "ممكن تلخصلي مستنداتي؟",
    "show me what's in my library",
])
def test_agent_meta_unlisted_phrasings(lib_env, monkeypatch, question):
    """Unlisted wordings of the same intent, same path — the
    inventory answer, not a search."""
    _no_llm(monkeypatch)
    _seed_library()
    body = _chat("meta2", question, mode="free", headers=A,
                 force_search=True)
    assert body["data"]["free_chat"]["mode"] == "library-meta", body
    assert "leave-policy.txt" in body["reply"], body


def test_agent_meta_anonymous_falls_through(lib_env, monkeypatch):
    """Anonymous turn (no Bearer token): no library user, so
    the meta answer does not fire — the turn runs exactly as
    before (200, no crash, no invented inventory)."""
    _no_llm(monkeypatch)
    _seed_library()
    body = _chat("meta3",
                 "لخّص لي باختصار ما الموجود في مستنداتي",
                 mode="free", force_search=True)
    assert body["data"]["free_chat"].get("mode") != "library-meta", body
    assert "leave-policy.txt" not in body["reply"], body


def test_agent_topic_question_with_search_is_not_meta(lib_env,
                                                     monkeypatch):
    """A topic question with force_search is NOT a meta
    question: it falls through to the search/free path, never
    the inventory answer."""
    _no_llm(monkeypatch)
    _seed_library()
    body = _chat("meta4", "لخص لي الكسور من مستنداتي",
                 mode="free", headers=A, force_search=True)
    assert body["data"]["free_chat"].get("mode") != "library-meta", body
