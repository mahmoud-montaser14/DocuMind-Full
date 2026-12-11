"""Decision 73 tests — cross-device chat history sync.

All tests use the in-memory FakeSupabase from
test_supabase_store.py (extended there with chat_sessions):
no network, no real project. A Bearer token IS the fake user
id — "user-a" / "user-b" are two different users.

Honest limit (design): true RLS enforcement can only be
proven against the live project — the fake enforces the same
owner checks in Python as a test-double of the policies, and
the live checklist does the two-real-users check.
"""
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import app as qa_app
from problem1_rag import chat_sync as chat_sync_module
from tests.problem1_rag.test_supabase_store import (
    FakeSupabase, _store_with_fake)

app = FastAPI()
app.include_router(qa_app.router)
app.include_router(chat_sync_module.router)
client = TestClient(app)

A = {"Authorization": "Bearer user-a"}
B = {"Authorization": "Bearer user-b"}
SIGN_IN_DETAIL = "Sign in to use your account."

MSGS_A = [
    {"who": "user", "text": "hello from A"},
    {"who": "bot", "text": "Hi A!", "source": "free",
     "grounding": None, "citations": None, "sources": None,
     "meta": None, "greeting": False},
]
MSGS_B = [
    {"who": "user", "text": "hello from B"},
    {"who": "bot", "text": "Hi B!", "source": "free"},
]


def _clear_state():
    qa_app.store.clear()
    qa_app._history.clear()
    qa_app._loaded_files.clear()
    qa_app.stores.clear()
    qa_app._histories.clear()
    qa_app._loaded_files_by_user.clear()


@pytest.fixture
def sync_env(monkeypatch):
    """Fake Supabase + auth ENABLED (env vars set), wired into
    the app and the chat-sync router."""
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.setattr("problem1_rag.chat_sync._sb", sb)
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
def anon_env(monkeypatch):
    """Fake Supabase wired in, auth DISABLED (no env vars) —
    the decision-69 configuration. Sync must stay local-only."""
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.setattr("problem1_rag.chat_sync._sb", sb)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    _clear_state()
    yield fake, sb
    _clear_state()


# --- 1. Store round-trip --------------------------------------------


def test_upsert_and_list_round_trip(sync_env):
    fake, sb = sync_env
    sb.upsert_chat_session("chat-1", "hello from A", MSGS_A,
                           "user-a", "user-a")
    rows = sb.list_chat_sessions("user-a", "user-a")
    assert len(rows) == 1, rows
    assert rows[0]["session_id"] == "chat-1"
    assert rows[0]["title"] == "hello from A"
    # The whole message array round-trips, metadata included.
    assert rows[0]["messages"] == MSGS_A


def test_list_is_scoped_per_user(sync_env):
    fake, sb = sync_env
    sb.upsert_chat_session("chat-1", "A chat", MSGS_A,
                           "user-a", "user-a")
    sb.upsert_chat_session("chat-1", "B chat", MSGS_B,
                           "user-b", "user-b")
    a = sb.list_chat_sessions("user-a", "user-a")
    b = sb.list_chat_sessions("user-b", "user-b")
    assert [r["session_id"] for r in a] == ["chat-1"]
    assert a[0]["title"] == "A chat"
    assert a[0]["messages"] == MSGS_A
    assert [r["session_id"] for r in b] == ["chat-1"]
    assert b[0]["title"] == "B chat"
    assert b[0]["messages"] == MSGS_B


def test_upsert_overwrites_same_session(sync_env):
    fake, sb = sync_env
    sb.upsert_chat_session("chat-1", "first", MSGS_A,
                           "user-a", "user-a")
    sb.upsert_chat_session("chat-1", "second", MSGS_B,
                           "user-a", "user-a")
    rows = sb.list_chat_sessions("user-a", "user-a")
    assert len(rows) == 1
    assert rows[0]["title"] == "second"
    assert rows[0]["messages"] == MSGS_B


def test_list_newest_first(sync_env):
    fake, sb = sync_env
    sb.upsert_chat_session("chat-old", "old", MSGS_A,
                           "user-a", "user-a")
    sb.upsert_chat_session("chat-new", "new", MSGS_B,
                           "user-a", "user-a")
    rows = sb.list_chat_sessions("user-a", "user-a")
    assert [r["session_id"] for r in rows] == ["chat-new", "chat-old"]


# --- 2. Store delete is scoped ---------------------------------------


def test_delete_chat_session_is_user_scoped(sync_env):
    """B deleting their session leaves A's identical session
    id untouched; deleting a session the caller does not own
    returns None; a token/user mismatch is a 403."""
    fake, sb = sync_env
    sb.upsert_chat_session("chat-1", "A chat", MSGS_A,
                           "user-a", "user-a")
    sb.upsert_chat_session("chat-1", "B chat", MSGS_B,
                           "user-b", "user-b")
    row = sb.delete_chat_session("chat-1", "user-b", "user-b")
    assert row is not None and row["user_id"] == "user-b"
    assert sb.list_chat_sessions("user-b", "user-b") == []
    assert len(sb.list_chat_sessions("user-a", "user-a")) == 1
    # A session the caller does not own returns None.
    assert sb.delete_chat_session("chat-1", "user-b", "user-b") is None
    # A token for another user than p_user_id is a 403.
    with pytest.raises(Exception) as exc:
        sb.delete_chat_session("chat-1", "user-a", "user-b")
    assert exc.value.status_code == 403
    # A's own delete works.
    row = sb.delete_chat_session("chat-1", "user-a", "user-a")
    assert row is not None and row["user_id"] == "user-a"
    assert sb.list_chat_sessions("user-a", "user-a") == []


# --- 3. Endpoints: auth ----------------------------------------------


def test_anonymous_and_bad_tokens_get_401(sync_env):
    fake, _sb = sync_env
    for headers, label in (({}, "no token"),
                           ({"Authorization": "Bearer bad-token"},
                            "garbage token")):
        r = client.get("/chat/sessions", headers=headers)
        assert r.status_code == 401, (label, r.text)
        assert r.json()["detail"] == SIGN_IN_DETAIL, (label, r.text)
        r = client.put("/chat/sessions/chat-1", headers=headers,
                       json={"title": "t", "messages": MSGS_A})
        assert r.status_code == 401, (label, r.text)
        r = client.delete("/chat/sessions/chat-1", headers=headers)
        assert r.status_code == 401, (label, r.text)


def test_unconfigured_get_is_empty_and_writes_are_503(anon_env):
    fake, _sb = anon_env
    r = client.get("/chat/sessions")
    assert r.status_code == 200, r.text
    assert r.json() == {"sessions": []}
    r = client.put("/chat/sessions/chat-1",
                   json={"title": "t", "messages": MSGS_A})
    assert r.status_code == 503, r.text
    r = client.delete("/chat/sessions/chat-1")
    assert r.status_code == 503, r.text


# --- 4. Endpoints: put / get / delete ---------------------------------


def test_endpoint_put_get_delete_flow(sync_env):
    fake, _sb = sync_env
    r = client.put("/chat/sessions/chat-1", headers=A,
                   json={"title": "hello from A", "messages": MSGS_A})
    assert r.status_code == 200, r.text
    assert r.json() == {"session_id": "chat-1",
                        "title": "hello from A", "messages": 2,
                        "mode": None}
    body = client.get("/chat/sessions", headers=A).json()
    assert len(body["sessions"]) == 1
    assert body["sessions"][0]["messages"] == MSGS_A
    # B sees nothing.
    assert client.get("/chat/sessions", headers=B).json() == {
        "sessions": []}
    r = client.delete("/chat/sessions/chat-1", headers=A)
    assert r.status_code == 200, r.text
    assert client.get("/chat/sessions", headers=A).json() == {
        "sessions": []}
    # Deleting again is a 404.
    r = client.delete("/chat/sessions/chat-1", headers=A)
    assert r.status_code == 404, r.text


def test_endpoint_cross_user_delete_is_404_and_leaves_other_intact(
        sync_env):
    """The live scenario from the decision-70 delete bug, for
    chat sessions: B deleting "chat-1" must not touch A's
    "chat-1" — B gets a 404 and A's session still lists."""
    fake, _sb = sync_env
    assert client.put("/chat/sessions/chat-1", headers=A,
                      json={"title": "A chat",
                            "messages": MSGS_A}).status_code == 200
    assert client.put("/chat/sessions/chat-1", headers=B,
                      json={"title": "B chat",
                            "messages": MSGS_B}).status_code == 200
    r = client.delete("/chat/sessions/chat-1", headers=B)
    assert r.status_code == 200, r.text
    r = client.delete("/chat/sessions/chat-1", headers=B)
    assert r.status_code == 404, r.text
    body = client.get("/chat/sessions", headers=A).json()
    assert len(body["sessions"]) == 1
    assert body["sessions"][0]["title"] == "A chat"
    assert body["sessions"][0]["messages"] == MSGS_A


# --- 5. Endpoints: validation -----------------------------------------


def test_endpoint_validation(sync_env):
    fake, _sb = sync_env
    # messages must be a list (pydantic rejects a wrong-typed
    # body with 422 before the handler runs).
    r = client.put("/chat/sessions/chat-1", headers=A,
                   json={"title": "t", "messages": {"who": "user"}})
    assert r.status_code == 422, r.text
    # A message needs who + text.
    r = client.put("/chat/sessions/chat-1", headers=A,
                   json={"title": "t",
                         "messages": [{"who": "user"}]})
    assert r.status_code == 400, r.text
    r = client.put("/chat/sessions/chat-1", headers=A,
                   json={"title": "t",
                         "messages": [{"who": "narrator",
                                       "text": "hi"}]})
    assert r.status_code == 400, r.text
    # More than 200 messages is a 400.
    big = [{"who": "user", "text": "hi"}] * 201
    r = client.put("/chat/sessions/chat-1", headers=A,
                   json={"title": "t", "messages": big})
    assert r.status_code == 400, r.text
    # A message over the char cap is a 400.
    r = client.put("/chat/sessions/chat-1", headers=A,
                   json={"title": "t",
                         "messages": [{"who": "user",
                                       "text": "x" * 20001}]})
    assert r.status_code == 400, r.text
    # Nothing was stored by the rejected calls.
    assert client.get("/chat/sessions", headers=A).json() == {
        "sessions": []}


def test_endpoint_put_keeps_only_known_message_keys(sync_env):
    fake, sb = sync_env
    r = client.put("/chat/sessions/chat-1", headers=A,
                   json={"title": "t", "messages": [
                       {"who": "user", "text": "hi",
                        "junk": "drop me", "source": "free"}]})
    assert r.status_code == 200, r.text
    rows = sb.list_chat_sessions("user-a", "user-a")
    assert rows[0]["messages"] == [
        {"who": "user", "text": "hi", "source": "free"}]


# --- 6. Supabase down ---------------------------------------------------


def test_supabase_down_is_502_on_reads_and_writes(sync_env):
    fake, _sb = sync_env
    fake.fail = True
    r = client.put("/chat/sessions/chat-1", headers=A,
                   json={"title": "t", "messages": MSGS_A})
    assert r.status_code == 502, r.text
    r = client.get("/chat/sessions", headers=A)
    assert r.status_code == 502, r.text
    r = client.delete("/chat/sessions/chat-1", headers=A)
    assert r.status_code == 502, r.text


# --- 7. Decision 75: notebook_id round-trip ---------------------------


def test_notebook_id_round_trips_through_upsert_and_list(sync_env):
    fake, sb = sync_env
    sb.upsert_chat_session("nb:nb-0001", "Physics", MSGS_A,
                           "user-a", "user-a", notebook_id="nb-0001")
    sb.upsert_chat_session("chat-1", "hello from A", MSGS_A,
                           "user-a", "user-a")
    rows = sb.list_chat_sessions("user-a", "user-a")
    by_id = {r["session_id"]: r for r in rows}
    assert by_id["nb:nb-0001"]["notebook_id"] == "nb-0001"
    # A plain chat carries no notebook_id.
    assert by_id["chat-1"]["notebook_id"] is None


def test_notebook_id_round_trips_through_the_endpoint(sync_env):
    fake, sb = sync_env
    r = client.put("/chat/sessions/nb:nb-0001", headers=A, json={
        "title": "Physics", "messages": MSGS_A,
        "notebook_id": "nb-0001"})
    assert r.status_code == 200, r.text
    r = client.get("/chat/sessions", headers=A)
    assert r.status_code == 200, r.text
    sessions = r.json()["sessions"]
    assert len(sessions) == 1
    assert sessions[0]["session_id"] == "nb:nb-0001"
    assert sessions[0]["notebook_id"] == "nb-0001"


def test_message_kind_key_survives_sync(sync_env):
    """Decision 75: a notebook's generated summary/plan/quiz is
    a bot message with a kind label — the label must survive the
    sync or the thread loses it on another device."""
    fake, sb = sync_env
    msgs = [{"who": "user", "text": "summarize"},
            {"who": "bot", "text": "generated text", "kind": "summary"}]
    r = client.put("/chat/sessions/nb:nb-0001", headers=A, json={
        "title": "Physics", "messages": msgs,
        "notebook_id": "nb-0001"})
    assert r.status_code == 200, r.text
    rows = sb.list_chat_sessions("user-a", "user-a")
    assert rows[0]["messages"][1] == {
        "who": "bot", "text": "generated text", "kind": "summary"}


# --- 8. Decision 84: mode field + thinking/audio/speak keys ------


def test_mode_round_trips_through_store(sync_env):
    fake, sb = sync_env
    sb.upsert_chat_session("chat-1", "research", MSGS_A,
                           "user-a", "user-a", mode="research")
    sb.upsert_chat_session("chat-2", "plain", MSGS_B,
                           "user-a", "user-a")
    rows = sb.list_chat_sessions("user-a", "user-a")
    by_id = {r["session_id"]: r for r in rows}
    assert by_id["chat-1"]["mode"] == "research"
    # No mode sent = NULL, exactly like a notebook_id-less
    # upsert.
    assert by_id["chat-2"]["mode"] is None
    # An upsert that drops the mode overwrites it with NULL
    # (same rule as notebook_id) — the client always sends
    # the mode, so a later save restores it.
    sb.upsert_chat_session("chat-1", "research", MSGS_A,
                           "user-a", "user-a")
    rows = sb.list_chat_sessions("user-a", "user-a")
    by_id = {r["session_id"]: r for r in rows}
    assert by_id["chat-1"]["mode"] is None


def test_mode_round_trips_through_the_endpoint(sync_env):
    fake, sb = sync_env
    r = client.put("/chat/sessions/chat-1", headers=A, json={
        "title": "research", "messages": MSGS_A,
        "mode": "research"})
    assert r.status_code == 200, r.text
    assert r.json()["mode"] == "research"
    body = client.get("/chat/sessions", headers=A).json()
    assert len(body["sessions"]) == 1
    assert body["sessions"][0]["mode"] == "research"
    # A thread saved without a mode lists mode null.
    r = client.put("/chat/sessions/chat-2", headers=A, json={
        "title": "plain", "messages": MSGS_B})
    assert r.status_code == 200, r.text
    assert r.json()["mode"] is None
    body = client.get("/chat/sessions", headers=A).json()
    by_id = {s["session_id"]: s for s in body["sessions"]}
    assert by_id["chat-2"]["mode"] is None
    # B still sees nothing.
    assert client.get("/chat/sessions", headers=B).json() == {
        "sessions": []}


def test_mode_is_trimmed_and_capped(sync_env):
    fake, sb = sync_env
    r = client.put("/chat/sessions/chat-1", headers=A, json={
        "title": "t", "messages": MSGS_A,
        "mode": "  research  "})
    assert r.status_code == 200, r.text
    assert r.json()["mode"] == "research"
    long_mode = "x" * 100
    r = client.put("/chat/sessions/chat-1", headers=A, json={
        "title": "t", "messages": MSGS_A, "mode": long_mode})
    assert r.status_code == 200, r.text
    assert r.json()["mode"] == "x" * 64
    rows = sb.list_chat_sessions("user-a", "user-a")
    assert rows[0]["mode"] == "x" * 64


def test_thinking_audio_speak_keys_survive_sync(sync_env):
    """Decision 84: a DeepThink reasoning block, an
    audio-overview attachment and a voice turn used to be
    dropped on save — the synced thread lost them on the
    other device. They must round-trip, while junk still
    drops."""
    fake, sb = sync_env
    msgs = [
        {"who": "user", "text": "explain YOLO",
         "thinking": None},
        {"who": "bot", "text": "YOLO is ...",
         "thinking": "The user asks about YOLO; answer in "
                     "Arabic, grounded.",
         "audio": {"script": "spoken overview",
                   "audio_base64": "AAA="},
         "speak": {"voice": "ar-EG", "rate": 1.0},
         "junk": "drop me"},
    ]
    r = client.put("/chat/sessions/chat-1", headers=A, json={
        "title": "deepthink", "messages": msgs,
        "mode": "free"})
    assert r.status_code == 200, r.text
    rows = sb.list_chat_sessions("user-a", "user-a")
    assert rows[0]["mode"] == "free"
    assert rows[0]["messages"] == [
        {"who": "user", "text": "explain YOLO",
         "thinking": None},
        {"who": "bot", "text": "YOLO is ...",
         "thinking": "The user asks about YOLO; answer in "
                     "Arabic, grounded.",
         "audio": {"script": "spoken overview",
                   "audio_base64": "AAA="},
         "speak": {"voice": "ar-EG", "rate": 1.0}}]
    # The GET round-trip keeps them too.
    body = client.get("/chat/sessions", headers=A).json()
    assert body["sessions"][0]["messages"] == rows[0]["messages"]


# --- Change 2: per-message mode ---------------------------------------


def test_per_message_chat_mode_survives_sync(sync_env):
    """Change 2: each stored message keeps the mode it was
    written in — both keys, `chat_mode` (the /agent/chat
    contract) and `mode` (the key the client stamps on stored
    messages) — through the upsert/list round-trip. The
    session mode is the latest message's mode. (Fails on
    pre-change code, where both keys were dropped on save.)"""
    fake, sb = sync_env
    msgs = [
        {"who": "user", "text": "explain photosynthesis",
         "mode": "tutor"},
        {"who": "bot", "text": "Photosynthesis ...",
         "mode": "tutor", "chat_mode": "tutor"},
        {"who": "user", "text": "what is the capital of France?",
         "chat_mode": "free"},
        {"who": "bot", "text": "Paris.", "mode": "free"},
        {"who": "user", "text": "quiz me on algebra",
         "mode": "quiz"},
    ]
    r = client.put("/chat/sessions/chat-1", headers=A, json={
        "title": "mixed", "messages": msgs, "mode": "quiz"})
    assert r.status_code == 200, r.text
    body = client.get("/chat/sessions", headers=A).json()
    assert body["sessions"][0]["messages"] == msgs
    assert body["sessions"][0]["mode"] == "quiz"


def test_session_mode_derived_from_messages_not_request(sync_env):
    """The badge-shift fix: the stored mode comes from the
    thread's OWN messages. A stale/wrong `mode` sent with the
    upsert is ignored when the messages carry modes. (Fails on
    pre-change code, which stored the request mode verbatim.)"""
    fake, sb = sync_env
    msgs = [
        {"who": "user", "text": "hello", "mode": "free"},
        {"who": "bot", "text": "Hi.", "mode": "free"},
    ]
    # The caller sends mode=tutor — a mode picked in ANOTHER
    # session — with this thread's unchanged messages.
    r = client.put("/chat/sessions/chat-1", headers=A, json={
        "title": "t", "messages": msgs, "mode": "tutor"})
    assert r.status_code == 200, r.text
    assert r.json()["mode"] == "free"
    rows = sb.list_chat_sessions("user-a", "user-a")
    assert rows[0]["mode"] == "free"


def test_badge_shift_scenario_two_threads(sync_env):
    """The live 0f85ac9 badge shift, replayed: thread A is a
    free thread, thread B a tutor thread. Saving A while the
    picker sits on tutor must not re-badge A."""
    fake, sb = sync_env
    a_msgs = [{"who": "user", "text": "hi", "mode": "free"}]
    b_msgs = [{"who": "user", "text": "explain", "mode": "tutor"}]
    client.put("/chat/sessions/chat-a", headers=A, json={
        "title": "A", "messages": a_msgs, "mode": "free"})
    client.put("/chat/sessions/chat-b", headers=A, json={
        "title": "B", "messages": b_msgs, "mode": "tutor"})
    # Re-save A with the picker on tutor (the buggy client
    # sent the picked mode for the thread being saved).
    r = client.put("/chat/sessions/chat-a", headers=A, json={
        "title": "A", "messages": a_msgs, "mode": "tutor"})
    assert r.status_code == 200, r.text
    body = client.get("/chat/sessions", headers=A).json()
    by_id = {s["session_id"]: s for s in body["sessions"]}
    assert by_id["chat-a"]["mode"] == "free"
    assert by_id["chat-b"]["mode"] == "tutor"


def test_session_mode_follows_latest_message_mode(sync_env):
    """A message sent in a new mode moves the badge: the
    stored mode is the LATEST message's mode, and a later
    upsert with a newer mode updates it — still one thread."""
    fake, sb = sync_env
    msgs = [{"who": "user", "text": "hi", "mode": "free"}]
    client.put("/chat/sessions/chat-1", headers=A, json={
        "title": "t", "messages": msgs, "mode": "free"})
    msgs.append({"who": "user", "text": "quiz me",
                 "mode": "quiz"})
    r = client.put("/chat/sessions/chat-1", headers=A, json={
        "title": "t", "messages": msgs, "mode": "free"})
    assert r.status_code == 200, r.text
    assert r.json()["mode"] == "quiz"
    rows = sb.list_chat_sessions("user-a", "user-a")
    assert len(rows) == 1
    assert rows[0]["mode"] == "quiz"


def test_session_mode_falls_back_to_request_without_message_modes(
        sync_env):
    """Legacy threads whose messages predate per-message modes
    keep the old behaviour: the request's mode is stored."""
    fake, sb = sync_env
    r = client.put("/chat/sessions/chat-1", headers=A, json={
        "title": "t", "messages": MSGS_A, "mode": "research"})
    assert r.status_code == 200, r.text
    assert r.json()["mode"] == "research"


def test_per_message_mode_must_be_string(sync_env):
    for key in ("mode", "chat_mode"):
        r = client.put("/chat/sessions/chat-1", headers=A, json={
            "title": "t",
            "messages": [{"who": "user", "text": "hi",
                          key: 123}]})
        assert r.status_code == 400, (key, r.text)


def test_blank_per_message_mode_dropped(sync_env):
    r = client.put("/chat/sessions/chat-1", headers=A, json={
        "title": "t",
        "messages": [{"who": "user", "text": "hi", "mode": "  ",
                      "chat_mode": ""}]})
    assert r.status_code == 200, r.text
    body = client.get("/chat/sessions", headers=A).json()
    assert body["sessions"][0]["messages"] == [
        {"who": "user", "text": "hi"}]
