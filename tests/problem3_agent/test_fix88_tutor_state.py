"""§88 — tutor/quiz state survives a cold start, and a quiz
asks for exactly as many questions as the student asked for.

Live failures of commit 1693580:
1. One question requested → 3 questions given. The server
   always generated 3 and handed all 3 to the client, which
   rendered them. Now the request's count is parsed (a general
   number rule, either language) and the generation makes
   exactly that many; data.quiz.questions carries only the
   question being asked, with total_questions naming the size.
2. A bare "a" answer → "There is no active quiz right now",
   and quiz mode asked for a topic it already had. The SQLite
   checkpointer lives in /tmp on Vercel — per-container — so
   the quiz was lost on a cold start. The persistent fields
   are now ALSO saved to Supabase (tutor_sessions) after every
   turn and restored when the local checkpointer is empty.
   A cold start is simulated here with clear_sessions() (the
   local checkpointer is wiped) while the fake Supabase store
   keeps the saved state.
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

from problem3_agent import tutor_store
from problem3_agent.agent import (
    _requested_quiz_count,
    clear_sessions,
    get_session,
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


def _chat(session_id, message, mode=None, free=False):
    body = {"session_id": session_id, "message": message, "free": free}
    if mode is not None:
        body["chat_mode"] = mode
    r = client.post("/agent/chat", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def _no_llm(monkeypatch):
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: False)


# --- requested quiz count --------------------------------------------

_COUNT_CASES = [
    # (message, expected count)
    ("Give me one question on photosynthesis", 1),
    ("Ask me a question about gravity", 1),
    ("اسألني سؤال عن الجاذبية", 1),
    ("Give me 1 question on mitosis", 1),
    ("سؤال واحد عن الكسور", 1),
    ("Give me two questions on fractions", 2),
    ("اسألني سؤالين عن الكسور", 2),
    ("Give me 3 questions on gravity", 3),
    ("3 أسئلة عن الجاذبية", 3),
    ("٣ أسئلة عن الجاذبية", 3),
    ("five MCQs on the water cycle", 5),
    ("خمسة أسئلة عن دورة الماء", 5),
    ("Give me 10 questions on chemistry", 10),
    ("Give me 11 questions on chemistry", 10),  # clamped
    ("quiz me on photosynthesis", 10),  # no count noun: default (§91: 10)
    ("Give me questions on gravity", 10),  # bare plural: default (§91: 10)
    ("quiz me on chapter 5", 10),  # a number that is NOT a count (§91: 10)
    ("Give me a quiz on photosynthesis", 10),
    ("اختبرني في الكسور", 10),
]


@pytest.mark.parametrize("message,expected", _COUNT_CASES)
def test_requested_quiz_count(message, expected):
    """The count rule generalises: digits, number words, and
    the singular/dual, in either language — including unlisted
    cases (chapter 5 is a topic, not a count; 11 clamps)."""
    assert _requested_quiz_count(message) == expected


def test_one_question_request_is_a_quiz_request(monkeypatch):
    """§88 router gap, found by the count test: "give me one
    question on X" is a quiz request — the keyword list only
    knew the plural "give me questions", so the request fell
    through to clarify. The rule is general (give/ask ME +
    a question-count noun), and it must NOT fire for "I want
    to ask a question about X" — that asks a question, it
    does not ask to be quizzed."""
    from problem3_agent.agent import classify_message
    intent, topic, _reason = classify_message(
        "Give me one question on photosynthesis", {})
    assert intent == "generate_quiz", (intent, topic)
    assert topic == "photosynthesis", topic
    intent, _topic, _reason = classify_message(
        "I want to ask a question about photosynthesis", {})
    assert intent != "generate_quiz", intent
    intent, topic, _reason = classify_message(
        "اسألني سؤال عن الجاذبية", {})
    assert intent == "generate_quiz", (intent, topic)
    """The live failure: "one question" used to generate 3 and
    the client showed all 3. Now exactly 1 is generated, the
    client payload carries 1, and the reply says 1 question."""
    _no_llm(monkeypatch)
    body = _chat("q1", "Give me one question on photosynthesis",
                 mode="tutor")
    assert body["intent"] == "generate_quiz", body
    quiz = body["data"]["quiz"]
    assert len(quiz["questions"]) == 1, quiz
    assert quiz["total_questions"] == 1, quiz
    assert "1 question" in body["reply"], body
    assert "Question 1" in body["reply"], body
    # The full quiz still lives in the session for grading.
    session = get_session("q1")
    assert len(session["current_quiz"]["questions"]) == 1


def test_arabic_one_question_request(monkeypatch):
    """Unlisted Arabic case: "سؤال واحد" generates exactly 1,
    and the reply names it as one question."""
    _no_llm(monkeypatch)
    body = _chat("q1ar", "اسألني سؤال واحد عن الكسور", mode="tutor")
    assert body["intent"] == "generate_quiz", body
    quiz = body["data"]["quiz"]
    assert len(quiz["questions"]) == 1, quiz
    assert quiz["total_questions"] == 1, quiz
    assert "سؤال واحد" in body["reply"], body


def test_default_quiz_is_ten(monkeypatch):
    """§91 (user instruction "خليهم ١٠ علي الأقل"): no count
    asked — the default is 10 generated, 1 shown,
    total_questions 10."""
    _no_llm(monkeypatch)
    body = _chat("q3", "quiz me on photosynthesis", mode="tutor")
    assert body["intent"] == "generate_quiz", body
    quiz = body["data"]["quiz"]
    assert len(quiz["questions"]) == 1, quiz
    assert quiz["total_questions"] == 10, quiz
    assert "10 questions" in body["reply"], body


# --- Supabase-backed tutor state --------------------------------------

class _FakeTutorStore:
    """In-memory tutor_sessions: save deep-copies (Supabase
    stores JSON, a snapshot — a shared reference would let
    later grading mutate the saved row)."""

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


def test_bare_letter_grades_after_cold_start(monkeypatch, _fake_store):
    """The live failure, reproduced: a quiz is started, the
    local checkpointer is wiped (a cold Vercel instance), and
    the bare "a" answer is still graded against the active
    quiz — not "There is no active quiz right now"."""
    _no_llm(monkeypatch)
    first = _chat("cold1", "quiz me on photosynthesis", mode="tutor")
    assert first["intent"] == "generate_quiz", first
    assert "cold1" in _fake_store.rows  # persisted after the turn

    clear_sessions()  # the cold start: local state is gone
    assert get_session("cold1")["current_quiz"] is not None  # restored

    second = _chat("cold1", "a", mode="tutor")
    assert second["intent"] == "evaluate_answer", second
    assert second["data"]["evaluation"] is not None, second
    assert "no active quiz" not in second["reply"].lower(), second


def test_quiz_mode_resumes_topic_after_cold_start(monkeypatch,
                                                  _fake_store):
    """Quiz state after a cold start: a no-topic quiz request
    reuses the restored last_topic instead of asking "I need
    a bit more" — the live quiz-mode clarify. (In quiz mode
    with an active quiz, a bare message IS an answer attempt
    by design — so the resume is proven with a fresh quiz
    request here, and the bare-letter grading above.)"""
    _no_llm(monkeypatch)
    _chat("cold2", "quiz me on photosynthesis", mode="tutor")
    clear_sessions()
    body = _chat("cold2", "give me a quiz", mode="tutor")
    assert body["intent"] == "generate_quiz", body
    assert body["data"]["quiz"]["topic"] == "photosynthesis", body


def test_expired_remote_state_is_ignored(monkeypatch, _fake_store):
    """A saved state older than the 24 h TTL is not restored:
    the bare "a" is not graded as an answer to a dead quiz."""
    _no_llm(monkeypatch)
    _chat("cold3", "quiz me on photosynthesis", mode="tutor")
    row = _fake_store.rows["cold3"]
    row["state"]["updated_at"] = time.time() - 25 * 3600
    clear_sessions()
    assert get_session("cold3")["current_quiz"] is None
    body = _chat("cold3", "a", mode="tutor")
    assert body["intent"] != "evaluate_answer", body
    assert body["data"].get("evaluation") is None, body


def test_persist_failure_never_breaks_the_turn(monkeypatch):
    """Supabase down mid-turn: the quiz is still generated and
    answered — persistence fails open, inside the helper."""
    _no_llm(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.tutor_store.enabled", lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.tutor_store.get_tutor_session",
        lambda session_id: None)
    monkeypatch.setattr(
        "problem3_agent.agent.tutor_store.save_tutor_session",
        lambda session_id, state: (_ for _ in ()).throw(
            tutor_store.TutorStoreError("boom")))
    body = _chat("cold4", "quiz me on photosynthesis", mode="tutor")
    assert body["intent"] == "generate_quiz", body
    assert body["data"]["quiz"]["total_questions"] == 10, body


def test_arabic_bare_letter_grades_after_cold_start(monkeypatch,
                                                    _fake_store):
    """Unlisted case: the Arabic full form ("الإجابة هي a")
    also grades after a cold start, not just the bare letter."""
    _no_llm(monkeypatch)
    _chat("cold5", "quiz me on photosynthesis", mode="tutor")
    clear_sessions()
    body = _chat("cold5", "الإجابة هي a", mode="tutor")
    assert body["intent"] == "evaluate_answer", body
    assert body["data"]["evaluation"] is not None, body


# --- tutor_store transport --------------------------------------------

def test_tutor_store_get_save_roundtrip(monkeypatch):
    """The REST layer itself, stubbed HTTP: a saved state reads
    back, an unknown session reads None, and the upsert carries
    the session id and the state."""
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "fake-service-key")
    saved = {}

    def handler(request):
        if request.method == "POST":
            import json as _json
            saved["body"] = _json.loads(request.content)
            saved["url"] = str(request.url)
            return httpx.Response(201, json={})
        if request.method == "GET":
            state = saved.get("body", {}).get("state")
            rows = ([{"state": state, "updated_at": "2026-12-06T00:00:00Z"}]
                    if state is not None else [])
            return httpx.Response(200, json=rows)
        return httpx.Response(404, json={})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert tutor_store.enabled()
    assert tutor_store.get_tutor_session("s1", client=client) is None
    tutor_store.save_tutor_session(
        "s1", {"current_quiz": {"topic": "x"}}, client=client)
    assert saved["body"]["session_id"] == "s1"
    # §98 (F-05): the first save stamps version 1.
    assert saved["body"]["state"] == {"current_quiz": {"topic": "x"},
                                      "_tutor_version": 1}
    assert "on_conflict=session_id" in saved["url"]
    row = tutor_store.get_tutor_session("s1", client=client)
    assert row["state"] == {"current_quiz": {"topic": "x"},
                            "_tutor_version": 1}


def test_tutor_store_disabled_without_config(monkeypatch):
    """No Supabase env: the store is disabled and every call
    raises instead of touching the network."""
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    assert tutor_store.enabled() is False
    with pytest.raises(tutor_store.TutorStoreError):
        tutor_store.get_tutor_session("s1")
