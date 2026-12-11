"""§98 platform tests — N-14 (tutor/quiz sessions bound to user id).

Scoped fix: a tutor session is bound to the user id whenever
a turn carries a verified token; anonymous free chat keeps
working exactly as before.

- tutor_store.save_tutor_session(..., user_id=...) stamps the
  owner inside the saved state's jsonb (reserved key
  _owner_user_id — no schema change); a caller-supplied key
  in `state` is ignored/stripped, so a client can never stamp
  its own owner.
- tutor_store.is_session_owned_by_other() is the gate: True
  only when a stored owner exists AND differs from the
  caller; unowned / missing / store-error / anonymous all
  allow (fail-open).
- POST /agent/chat answers 403 when a signed-in caller tries
  to resume another user's session, and 200 otherwise
  (including anonymous turns and store outages).

No network: Supabase is faked with httpx.MockTransport; the
agent endpoint's handle_message is stubbed for the gate
tests (the gate runs before it).
"""
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag.auth import Principal
from problem3_agent import tutor_store
from problem3_agent.app import router as agent_router


# --- fake Supabase ---------------------------------------------------------


class _FakeTutorSupabase:
    """In-memory tutor_sessions table behind a MockTransport."""

    def __init__(self):
        self.rows = {}
        self.fail = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.fail:
            raise httpx.ConnectError("boom", request=request)
        if request.method == "GET":
            session_id = request.url.params.get("session_id", "")
            session_id = session_id.removeprefix("eq.")
            row = self.rows.get(session_id)
            return httpx.Response(
                200, json=[row] if row else [])
        if request.method == "POST":
            import json as _json
            body = _json.loads(request.content.decode())
            row = {"session_id": body["session_id"],
                   "state": body["state"],
                   "updated_at": "2026-12-07T00:00:00Z"}
            self.rows[body["session_id"]] = row
            return httpx.Response(200, json=[row])
        if request.method == "DELETE":
            session_id = request.url.params.get("session_id", "")
            self.rows.pop(session_id.removeprefix("eq."), None)
            return httpx.Response(200, json=[])
        return httpx.Response(404, json={})


@pytest.fixture
def tutor_env(monkeypatch):
    fake = _FakeTutorSupabase()
    monkeypatch.setenv("SUPABASE_URL", "https://fake.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    client = httpx.Client(transport=httpx.MockTransport(fake.handler))
    yield fake, client


# --- tutor_store: owner stamping -------------------------------------------


def test_save_stamps_owner_and_get_returns_it(tutor_env):
    fake, client = tutor_env
    tutor_store.save_tutor_session(
        "s1", {"history": [], "updated_at": 1.0},
        client=client, user_id="user-a")
    row = tutor_store.get_tutor_session("s1", client=client)
    assert row["state"]["_owner_user_id"] == "user-a"
    assert row["state"]["history"] == []
    assert tutor_store.get_session_owner("s1", client=client) == "user-a"


def test_save_without_user_id_leaves_session_unowned(tutor_env):
    fake, client = tutor_env
    tutor_store.save_tutor_session(
        "s1", {"history": [], "updated_at": 1.0}, client=client)
    row = tutor_store.get_tutor_session("s1", client=client)
    assert "_owner_user_id" not in row["state"]
    assert tutor_store.get_session_owner("s1", client=client) is None


def test_caller_supplied_owner_key_is_ignored(tutor_env):
    """A state dict that already carries _owner_user_id must not
    decide ownership: without an explicit user_id it is
    stripped; with one, the explicit argument wins."""
    fake, client = tutor_env
    tutor_store.save_tutor_session(
        "s1", {"history": [], "_owner_user_id": "user-evil"},
        client=client)
    row = tutor_store.get_tutor_session("s1", client=client)
    assert "_owner_user_id" not in row["state"]
    tutor_store.save_tutor_session(
        "s1", {"history": [], "_owner_user_id": "user-evil"},
        client=client, user_id="user-a")
    row = tutor_store.get_tutor_session("s1", client=client)
    assert row["state"]["_owner_user_id"] == "user-a"


def test_save_roundtrip_keeps_old_call_shape(tutor_env):
    """The pre-§98 call shape (session_id, state, client) still
    works — agent.py calls it that way until the server worker
    wires the user id through."""
    fake, client = tutor_env
    tutor_store.save_tutor_session(
        "s1", {"history": ["q"], "updated_at": 2.0}, client)
    row = tutor_store.get_tutor_session("s1", client)
    assert row["state"]["history"] == ["q"]


# --- tutor_store: ownership gate -------------------------------------------


def _seed_owned(fake, client, session_id="s1", owner="user-a"):
    tutor_store.save_tutor_session(
        session_id, {"history": [], "updated_at": 1.0},
        client=client, user_id=owner)


def test_owned_by_other_blocks_only_the_other_user(tutor_env):
    fake, client = tutor_env
    _seed_owned(fake, client)
    assert tutor_store.is_session_owned_by_other(
        "s1", "user-a", client=client) is False
    assert tutor_store.is_session_owned_by_other(
        "s1", "user-b", client=client) is True


def test_unowned_or_missing_session_allows_everyone(tutor_env):
    fake, client = tutor_env
    tutor_store.save_tutor_session(
        "s1", {"history": []}, client=client)
    assert tutor_store.is_session_owned_by_other(
        "s1", "user-a", client=client) is False
    assert tutor_store.is_session_owned_by_other(
        "s2", "user-a", client=client) is False


def test_store_error_fails_open(tutor_env):
    fake, client = tutor_env
    _seed_owned(fake, client)
    fake.fail = True
    assert tutor_store.is_session_owned_by_other(
        "s1", "user-b", client=client) is False
    assert tutor_store.get_session_owner("s1", client=client) is None


def test_empty_user_id_never_blocked(tutor_env):
    fake, client = tutor_env
    _seed_owned(fake, client)
    assert tutor_store.is_session_owned_by_other(
        "s1", "", client=client) is False
    assert tutor_store.is_session_owned_by_other(
        "s1", None, client=client) is False


# --- /agent/chat gate --------------------------------------------------------


@pytest.fixture
def agent_client(monkeypatch):
    app = FastAPI()
    app.include_router(agent_router)
    client = TestClient(app, raise_server_exceptions=False)
    monkeypatch.setattr(
        "problem3_agent.app.handle_message",
        lambda *a, **k: {"reply": "ok", "mode": "free"})
    return client


def _signed_in(monkeypatch, user_id="user-a"):
    monkeypatch.setattr("problem1_rag.auth.auth_enabled",
                        lambda: True)
    monkeypatch.setattr(
        "problem1_rag.auth.verify_token",
        lambda token: Principal(user_id=user_id,
                                email="a@x", token=token))


def _gate(monkeypatch, owned_by_other):
    monkeypatch.setattr(
        "problem3_agent.app.tutor_store.enabled", lambda: True)
    monkeypatch.setattr(
        "problem3_agent.app.tutor_store.is_session_owned_by_other",
        lambda session_id, user_id: owned_by_other)


def test_chat_403_when_session_belongs_to_another_user(
        monkeypatch, agent_client):
    _signed_in(monkeypatch, "user-a")
    _gate(monkeypatch, owned_by_other=True)
    r = agent_client.post(
        "/agent/chat",
        json={"session_id": "s1", "message": "hi", "free": True},
        headers={"Authorization": "Bearer tok-a"})
    assert r.status_code == 403, r.text
    assert "another account" in r.json()["detail"]


def test_chat_200_when_session_is_mine(monkeypatch, agent_client):
    _signed_in(monkeypatch, "user-a")
    _gate(monkeypatch, owned_by_other=False)
    r = agent_client.post(
        "/agent/chat",
        json={"session_id": "s1", "message": "hi", "free": True},
        headers={"Authorization": "Bearer tok-a"})
    assert r.status_code == 200, r.text
    assert r.json()["reply"] == "ok"


def test_chat_anonymous_free_chat_untouched(monkeypatch, agent_client):
    """No token at all: the gate is skipped entirely — signed-out
    free chat works exactly as before, even when the store is
    enabled and the session is owned by someone."""
    monkeypatch.setattr(
        "problem3_agent.app.tutor_store.enabled", lambda: True)
    monkeypatch.setattr(
        "problem3_agent.app.tutor_store.is_session_owned_by_other",
        lambda session_id, user_id: (_ for _ in ()).throw(
            AssertionError("gate must not run anonymously")))
    r = agent_client.post(
        "/agent/chat",
        json={"session_id": "s1", "message": "hi", "free": True})
    assert r.status_code == 200, r.text


def test_chat_gate_store_error_fails_open(monkeypatch, agent_client):
    _signed_in(monkeypatch, "user-a")
    monkeypatch.setattr(
        "problem3_agent.app.tutor_store.enabled", lambda: True)
    monkeypatch.setattr(
        "problem3_agent.app.tutor_store.is_session_owned_by_other",
        lambda session_id, user_id: (_ for _ in ()).throw(
            RuntimeError("store down")))
    r = agent_client.post(
        "/agent/chat",
        json={"session_id": "s1", "message": "hi", "free": True},
        headers={"Authorization": "Bearer tok-a"})
    assert r.status_code == 200, r.text
