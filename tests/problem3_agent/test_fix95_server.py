"""§95 — server fix round, items 1 and 3.

1. Quiz progression stalls on the second answer (LIVE,
signed-in): a second "b" re-graded Q1 verbatim, score stuck
at (1/10), Q3 never appeared. Root cause, reproduced here:
the local checkpointer is per-instance on Vercel, and
handle_message restored from Supabase ONLY when the local
checkpointer was empty — so when turns bounced A -> B -> A,
instance A's stale (turn-1) checkpoint was non-empty, the
restore was skipped, and the quiz rewound to Q1. The fix is
newer-wins: on a tutor/quiz turn the Supabase row is read and
the newer copy (by updated_at) seeds the turn. The test below
drives two independent checkpointer/graph pairs ("instances")
sharing only the fake Supabase store, exactly the A -> B -> A
bounce — it fails on pre-fix code (turn 3 re-grades Q1) and
passes after.
3. Study-plan table content in English despite an Arabic
request (LIVE): the template was English-only; _format_plan
localised only the headers. The template content is now
localised by the message's language from a deterministic
Arabic bank (same topics, same shape) — no LLM call, no
per-topic list: the language decides, the topic picks the
row. Proved with an Arabic topic, an English topic, and an
unlisted topic in each language.
"""
import copy
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent import agent, tutor_store
from problem3_agent.agent import (
    _format_plan,
    clear_sessions,
)
from problem3_agent.app import router as agent_router
from problem3_agent.tools import study_plan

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


# --- the §88 fake Supabase tutor store -------------------------------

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


# --- 1. quiz survives the A -> B -> A instance bounce -----------------

class _TwoInstances:
    """Two independent checkpointer/graph pairs sharing only
    the fake Supabase store — two Vercel instances. `use`
    swaps the module globals the router reads at call time.
    Restores instance A and closes B on exit."""

    def __init__(self, monkeypatch, tmp_path):
        self._monkeypatch = monkeypatch
        self.saver_a = agent._SAVER
        self.graph_a = agent._GRAPH
        monkeypatch.setattr(agent, "_CHECKPOINT_PATH",
                            tmp_path / "checkpoints_b.db")
        self.saver_b = agent._open_saver()
        monkeypatch.setattr(agent, "_SAVER", self.saver_b)
        self.graph_b = agent._build_graph()
        monkeypatch.setattr(agent, "_GRAPH", self.graph_b)
        self.use("A")

    def use(self, which):
        if which == "A":
            agent._SAVER, agent._GRAPH = self.saver_a, self.graph_a
        else:
            agent._SAVER, agent._GRAPH = self.saver_b, self.graph_b

    def close(self):
        self.use("A")
        try:
            self.saver_b.conn.close()
        except Exception:  # noqa: BLE001 - already closed
            pass


def test_quiz_advances_across_instance_bounce(monkeypatch,
                                              _fake_store,
                                              tmp_path):
    """The live failure, reproduced: quiz start on instance A,
    first "b" on instance B (cold — B restores from Supabase),
    second "b" back on A, whose local checkpoint is still the
    turn-1 copy. Pre-fix, turn 3 re-graded Q1 verbatim (score
    stuck, Q3 never shown); now the newer Supabase copy wins
    and the quiz advances to Q3 with the score advanced."""
    _no_llm(monkeypatch)
    instances = _TwoInstances(monkeypatch, tmp_path)
    try:
        instances.use("A")
        first = _chat("bounce1", "اختبرني في الكسور بالعربية",
                      mode="tutor")
        assert first["intent"] == "generate_quiz", first
        assert "السؤال 1 من 10 أسئلة" in first["reply"], first

        instances.use("B")
        second = _chat("bounce1", "b", mode="tutor")
        assert second["intent"] == "evaluate_answer", second
        assert second["data"]["evaluation"]["score"] == 1, second
        assert "السؤال 2" in second["reply"], second
        # The turn-2 persist landed (index 1) — the row turn 3
        # must resume from.
        assert _fake_store.rows["bounce1"]["state"][
            "current_quiz"]["current_index"] == 1

        instances.use("A")
        third = _chat("bounce1", "b", mode="tutor")
        assert third["intent"] == "evaluate_answer", third
        assert third["reply"] != second["reply"], third
        assert third["data"]["evaluation"]["score"] == 2, third
        assert third["data"]["evaluation"]["question_index"] == 1, \
            third
        assert "السؤال 3" in third["reply"], third
    finally:
        instances.close()


def test_wrong_second_answer_still_shows_q3(monkeypatch,
                                            _fake_store,
                                            tmp_path):
    """The exact live shape: the fractions bank's Q2 answer is
    "c", so the second "b" is WRONG — the score legitimately
    stays 1/10, but Q3 must still appear. Pre-fix, turn 3
    re-graded Q1 (score 1, Q2 shown again); now it grades Q2
    as wrong and asks Q3."""
    _no_llm(monkeypatch)
    instances = _TwoInstances(monkeypatch, tmp_path)
    try:
        instances.use("A")
        first = _chat("bounce2", "quiz me on fractions",
                      mode="tutor")
        assert first["intent"] == "generate_quiz", first
        assert "What is 1/2 + 1/4?" in first["reply"], first

        instances.use("B")
        second = _chat("bounce2", "b", mode="tutor")
        assert second["data"]["evaluation"]["score"] == 1, second
        assert "equivalent to 1/2" in second["reply"], second

        instances.use("A")
        third = _chat("bounce2", "b", mode="tutor")
        assert third["reply"] != second["reply"], third
        ev = third["data"]["evaluation"]
        assert ev["correct"] is False, ev
        assert ev["score"] == 1, ev  # wrong answer: score stays
        assert ev["question_index"] == 1, ev
        assert "What is 2/3 of 12?" in third["reply"], third
    finally:
        instances.close()


def test_local_newer_than_remote_wins(monkeypatch, _fake_store):
    """The newer-wins rule cuts both ways: a local checkpoint
    NEWER than the Supabase row (a persist failed after the
    local turn) is kept, not rewound to the older remote copy.
    The remote row is stale here by construction — the local
    index-1 state must survive the turn."""
    _no_llm(monkeypatch)
    _chat("newer1", "quiz me on fractions", mode="tutor")
    _chat("newer1", "b", mode="tutor")
    session = agent.get_session("newer1")
    assert session["current_quiz"]["current_index"] == 1
    # Rewind the remote row to the turn-1 state (index 0).
    # §98 (F-05): the version is rewound with the content —
    # the CAS invariant is that version and content advance
    # together, so a row claiming version 2 while holding
    # turn-1 content cannot occur through the real code path;
    # leaving the version at 2 would make the row (correctly)
    # look newer than the local checkpoint.
    row = _fake_store.rows["newer1"]
    row["state"]["current_quiz"]["current_index"] = 0
    row["state"]["current_quiz"]["score"] = 0
    row["state"]["updated_at"] = time.time() - 60
    row["state"]["_tutor_version"] = 1
    body = _chat("newer1", "b", mode="tutor")
    assert body["data"]["evaluation"]["question_index"] == 1, body
    assert "What is 2/3 of 12?" in body["reply"], body


# --- 3. study-plan template content follows the message language -----

def test_study_plan_arabic_topic_is_arabic():
    """§95.3: an Arabic plan's CELLS are Arabic — sub-topics,
    activities, review and tip — not the English template
    under Arabic headers."""
    plan = study_plan("الكسور", days=3, language="ar")
    assert plan["topic"] == "الكسور"
    day1 = plan["plan"][0]
    assert day1["topic"] == "ما معنى الكسر: البسط والمقام"
    assert day1["activities"][0].startswith("اقرأ:")
    assert "Read:" not in str(plan["plan"])
    assert "Review:" not in str(plan["plan"])
    assert day1["review"] == "لا مراجعة بعد — هذا هو اليوم الأول"
    assert plan["plan"][1]["review"].startswith("خصص 10 دقائق")
    assert "Short daily sessions" not in plan["tip"]
    assert "جلسات قصيرة" in plan["tip"]
    reply = _format_plan(plan, message="اعمل خطة دراسة للكسور 3 أيام")
    assert "| اليوم | الموضوع | المهمة |" in reply
    assert "Introduction" not in reply and "Variables" not in reply


def test_study_plan_english_topic_stays_english():
    """The mirror: an English plan is unchanged English."""
    plan = study_plan("fractions", days=3, language="en")
    day1 = plan["plan"][0]
    assert day1["topic"] == ("What a fraction means: numerator "
                             "and denominator")
    assert day1["activities"][0].startswith("Read:")
    assert day1["review"] == "No review yet — this is day 1"
    assert "Short daily sessions" in plan["tip"]


def test_study_plan_unlisted_topic_each_language():
    """Unlisted topics fall back to the GENERIC bank — in the
    request's language, not always English."""
    ar = study_plan("الذرة", days=2, language="ar")
    assert ar["plan"][0]["topic"] == "مقدمة والمفردات الأساسية"
    assert ar["plan"][0]["activities"][0].startswith("اقرأ:")
    en = study_plan("black holes", days=2, language="en")
    assert en["plan"][0]["topic"] == ("Introduction and key "
                                       "vocabulary")
    assert en["plan"][0]["activities"][0].startswith("Read:")


def test_study_plan_language_defaults_from_topic():
    """No language passed: the topic's own script decides —
    an Arabic topic gets the Arabic bank, an English topic
    the English one."""
    assert study_plan("الكسور")["plan"][0]["topic"] == (
        "ما معنى الكسر: البسط والمقام")
    assert study_plan("fractions")["plan"][0]["topic"] == (
        "What a fraction means: numerator and denominator")


def test_study_plan_chat_arabic_end_to_end(monkeypatch):
    """Through /agent/chat: an Arabic plan request renders a
    table whose cells are Arabic, including an unlisted topic
    (الجبر is banked; the request names it in Arabic)."""
    _no_llm(monkeypatch)
    body = _chat("plan1", "اعمل خطة دراسة للجبر 3 أيام",
                 mode="tutor")
    assert body["intent"] == "study_plan", body
    assert "المتغيرات والتعابير والمعادلات" in body["reply"], body
    assert "Variables, expressions" not in body["reply"], body
    assert "اقرأ:" in body["reply"], body


def test_study_plan_chat_english_end_to_end(monkeypatch):
    """The English mirror through /agent/chat."""
    _no_llm(monkeypatch)
    body = _chat("plan2", "Make a study plan for algebra over 3 days",
                 mode="tutor")
    assert body["intent"] == "study_plan", body
    assert "Variables, expressions and equations" in body["reply"], \
        body
    assert "المتغيرات" not in body["reply"], body
