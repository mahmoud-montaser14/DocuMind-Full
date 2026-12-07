"""§98 coordinator — F-05: tutor/quiz state gets a compare-and-swap
version counter (same pattern as the F-31 chat-sync counter).

The store keeps a monotonic `_tutor_version` inside the state's
jsonb (no schema change — same pattern as the N-14 owner key):
save_tutor_session(version=None) bumps the stored version, an
explicit version must be strictly greater than the stored one
or the write is refused with TutorStoreError (callers fail
open, so a refused stale save never breaks a turn — the newer
quiz stays). agent.py computes version = base + 1 on every
persist, declares _tutor_version in AgentState (an undeclared
key is dropped by LangGraph), and get_session prefers the
restored copy when its version is higher even when the
updated_at timestamps tie (the persist writes the same
updated_at to both stores).

The RPC-level follow-up is
problem1_rag/supabase_schema_98_tutor_version.sql — NOT run
live; the handler-side CAS here is the enforcement.
"""
import copy
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent import tutor_store
from problem3_agent.agent import (
    _persist_tutor_state,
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


# --- store-level CAS (stubbed HTTP) ---------------------------------------

def _transport(monkeypatch):
    """A fake Supabase keyed by session id, like the §88
    roundtrip test — the GET parses session_id=eq.<id>."""
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "fake-service-key")
    db = {}

    def handler(request):
        if request.method == "POST":
            import json as _json
            body = _json.loads(request.content)
            db[body["session_id"]] = body["state"]
            return httpx.Response(201, json={})
        if request.method == "GET":
            qs = parse_qs(urlparse(str(request.url)).query)
            sid = (qs.get("session_id") or [""])[0].removeprefix("eq.")
            state = db.get(sid)
            rows = ([{"state": state,
                      "updated_at": "2026-12-06T00:00:00Z"}]
                    if state is not None else [])
            return httpx.Response(200, json=rows)
        return httpx.Response(404, json={})

    return db, httpx.Client(transport=httpx.MockTransport(handler))


def test_store_first_save_stamps_version_one(monkeypatch):
    _db, http = _transport(monkeypatch)
    tutor_store.save_tutor_session(
        "s1", {"current_quiz": {"topic": "x"}}, client=http)
    row = tutor_store.get_tutor_session("s1", client=http)
    assert row["state"]["_tutor_version"] == 1


def test_store_bump_without_version_is_monotonic(monkeypatch):
    _db, http = _transport(monkeypatch)
    tutor_store.save_tutor_session("s1", {"a": 1}, client=http)
    tutor_store.save_tutor_session("s1", {"a": 2}, client=http)
    tutor_store.save_tutor_session("s1", {"a": 3}, client=http)
    row = tutor_store.get_tutor_session("s1", client=http)
    assert row["state"]["_tutor_version"] == 3
    assert row["state"]["a"] == 3


def test_store_stale_explicit_version_is_refused(monkeypatch):
    _db, http = _transport(monkeypatch)
    tutor_store.save_tutor_session(
        "s1", {"a": 1}, client=http, version=5)
    row = tutor_store.get_tutor_session("s1", client=http)
    assert row["state"]["_tutor_version"] == 5
    # Equal version: refused, row untouched.
    with pytest.raises(tutor_store.TutorStoreError):
        tutor_store.save_tutor_session(
            "s1", {"a": 99}, client=http, version=5)
    # Lower version: refused, row untouched.
    with pytest.raises(tutor_store.TutorStoreError):
        tutor_store.save_tutor_session(
            "s1", {"a": 99}, client=http, version=3)
    row = tutor_store.get_tutor_session("s1", client=http)
    assert row["state"]["a"] == 1
    assert row["state"]["_tutor_version"] == 5
    # A greater version is accepted.
    tutor_store.save_tutor_session(
        "s1", {"a": 2}, client=http, version=6)
    row = tutor_store.get_tutor_session("s1", client=http)
    assert row["state"]["a"] == 2
    assert row["state"]["_tutor_version"] == 6


def test_store_caller_supplied_version_key_is_ignored(monkeypatch):
    """A state dict that already carries _tutor_version must not
    decide the counter — the explicit argument (or the bump)
    does. A client that forges a high version must not be able
    to freeze the row against later legitimate saves."""
    _db, http = _transport(monkeypatch)
    tutor_store.save_tutor_session(
        "s1", {"a": 1, "_tutor_version": 999}, client=http)
    row = tutor_store.get_tutor_session("s1", client=http)
    assert row["state"]["_tutor_version"] == 1
    # The forged 999 did not stick, so the next bump is 2.
    tutor_store.save_tutor_session("s1", {"a": 2}, client=http)
    row = tutor_store.get_tutor_session("s1", client=http)
    assert row["state"]["_tutor_version"] == 2


def test_store_version_and_owner_compose(monkeypatch):
    _db, http = _transport(monkeypatch)
    tutor_store.save_tutor_session(
        "s1", {"history": []}, client=http, user_id="user-a",
        version=4)
    row = tutor_store.get_tutor_session("s1", client=http)
    assert row["state"]["_tutor_version"] == 4
    assert row["state"]["_owner_user_id"] == "user-a"


# --- agent-level CAS (fake in-memory store) --------------------------------

class _FakeTutorStore:
    """In-memory tutor_sessions mirroring the real store's CAS
    (same shape as the §88/§95/§96/§97 fakes)."""

    def __init__(self):
        self.rows = {}

    def get_tutor_session(self, session_id):
        row = self.rows.get(session_id)
        return copy.deepcopy(row) if row is not None else None

    def save_tutor_session(self, session_id, state, user_id=None,
                           version=None):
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


def test_version_advances_one_per_turn(monkeypatch, _fake_store):
    """Two tutor turns in one session: the row's version goes
    1 -> 2, and the second turn's state (quiz at Q2) is what is
    stored — the version survives the graph round-trip (it is
    declared in AgentState, so LangGraph does not drop it)."""
    _no_llm(monkeypatch)
    first = _chat("f05a", "اختبرني في الكسور بالعربية", mode="tutor")
    assert first["intent"] == "generate_quiz", first
    assert _fake_store.rows["f05a"]["state"]["_tutor_version"] == 1
    second = _chat("f05a", "b", mode="tutor")
    assert second["intent"] == "evaluate_answer", second
    row = _fake_store.rows["f05a"]["state"]
    assert row["_tutor_version"] == 2
    assert row["current_quiz"]["current_index"] == 1


def test_stale_persist_is_refused_and_row_survives(monkeypatch,
                                                   _fake_store):
    """A persist built on an old base version is refused and the
    newer row is left exactly as it was — the live data-loss
    shape (a stale instance overwriting a newer quiz) cannot
    happen. The turn itself still completes (fail-open)."""
    _no_llm(monkeypatch)
    _chat("f05b", "اختبرني في الكسور بالعربية", mode="tutor")
    _chat("f05b", "b", mode="tutor")
    before = copy.deepcopy(_fake_store.rows["f05b"])
    assert before["state"]["_tutor_version"] == 2
    # A stale writer: a turn whose base was version 1.
    _persist_tutor_state("f05b", {
        "history": [], "current_plan": None,
        "current_quiz": None, "last_tool": None,
        "last_topic": None, "pending_clarification": None,
        "updated_at": time.time(), "_tutor_version": 1},
        library_user_id=None)
    assert _fake_store.rows["f05b"] == before


def test_get_session_prefers_higher_version_on_tied_timestamp(
        monkeypatch, _fake_store):
    """The persist writes the SAME updated_at to both stores, so
    a same-turn restore ties on timestamp — the version is what
    breaks the tie. A restored copy with a higher version wins
    even when its updated_at equals the local one."""
    _no_llm(monkeypatch)
    _chat("f05c", "اختبرني في الكسور بالعربية", mode="tutor")
    local = get_session("f05c")
    assert local["_tutor_version"] == 1
    tied = local["updated_at"]
    # Another instance saved a newer version at the same time.
    newer = copy.deepcopy(_fake_store.rows["f05c"]["state"])
    newer["_tutor_version"] = 3
    newer["updated_at"] = tied
    newer["current_quiz"] = {"topic": "restored-topic",
                             "questions": [], "current_index": 0,
                             "score": 0}
    _fake_store.rows["f05c"]["state"] = newer
    restored = get_session("f05c")
    assert restored["_tutor_version"] == 3
    assert restored["current_quiz"]["topic"] == "restored-topic"
