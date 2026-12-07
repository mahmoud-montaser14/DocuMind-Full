"""§91 — soft-delete (restore support) for chat history.

Live incident 2026-12-07: a bulk delete deleted the WRONG
chats — 6 of the user's real chats vanished from the server —
because delete_chat_session did a hard `delete from
public.chat_sessions`, with no undo. §91 makes delete a soft
delete: DELETE sets deleted_at, the row stays, the list hides
it, and it comes back within 30 days — via the explicit
POST /chat/sessions/{id}/restore, or via the existing PUT
upsert (which clears deleted_at — the client-side restore
contract). The migration file is
problem1_rag/supabase_schema_91_chat_soft_delete.sql (NOT
run live by this task); these tests pin the same semantics
in the fake Supabase from test_supabase_store.py.

A Bearer token IS the fake user id — "user-a" / "user-b"
are two different users.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.tests.test_chat_sync import (
    A,
    B,
    MSGS_A,
    client,
    sync_env,  # noqa: F401  (fixture, re-exported for pytest)
)


def _put(session_id, headers, messages=None):
    return client.put(f"/chat/sessions/{session_id}",
                      headers=headers,
                      json={"title": f"chat {session_id}",
                            "messages": messages or MSGS_A})


def _list(headers):
    r = client.get("/chat/sessions", headers=headers)
    assert r.status_code == 200, r.text
    return [s["session_id"] for s in r.json()["sessions"]]


def _delete(session_id, headers):
    return client.delete(f"/chat/sessions/{session_id}",
                         headers=headers)


def _restore(session_id, headers):
    return client.post(f"/chat/sessions/{session_id}/restore",
                       headers=headers)


def test_delete_hides_but_keeps_the_row(sync_env):
    """§91: DELETE hides the chat from the list — but the row
    is still in the store with deleted_at set, so it can come
    back. A hard delete would have removed it."""
    fake, sb = sync_env
    assert _put("chat-1", A).status_code == 200
    assert "chat-1" in _list(A)
    assert _delete("chat-1", A).status_code == 200
    assert "chat-1" not in _list(A)
    row = fake.chat_sessions.get(("user-a", "chat-1"))
    assert row is not None, "the row must survive a soft delete"
    assert row.get("deleted_at"), row
    assert row["messages"] == MSGS_A, "the messages survive too"


def test_put_restores_a_deleted_chat(sync_env):
    """§91: the client restores via the EXISTING PUT upsert —
    re-PUTting a deleted chat clears deleted_at and it lists
    again, with its messages."""
    fake, sb = sync_env
    assert _put("chat-1", A).status_code == 200
    assert _delete("chat-1", A).status_code == 200
    assert "chat-1" not in _list(A)
    assert _put("chat-1", A).status_code == 200
    assert "chat-1" in _list(A)
    assert fake.chat_sessions[("user-a", "chat-1")].get(
        "deleted_at") is None


def test_restore_endpoint_round_trip(sync_env):
    """§91: POST /restore brings a deleted chat back; a second
    restore is a 404 (it is already active), and restoring an
    unknown session is a 404."""
    fake, sb = sync_env
    assert _put("chat-1", A).status_code == 200
    assert _delete("chat-1", A).status_code == 200
    r = _restore("chat-1", A)
    assert r.status_code == 200, r.text
    assert r.json() == {"session_id": "chat-1"}
    assert "chat-1" in _list(A)
    assert _restore("chat-1", A).status_code == 404
    assert _restore("no-such-chat", A).status_code == 404


def test_delete_twice_is_404(sync_env):
    """§91: deleting an already-deleted chat is a 404 — the
    second delete finds no live row."""
    fake, sb = sync_env
    assert _put("chat-1", A).status_code == 200
    assert _delete("chat-1", A).status_code == 200
    assert _delete("chat-1", A).status_code == 404


def test_other_users_chats_untouched(sync_env):
    """§91: a delete (or a restore) by another user is a 404
    and touches nothing — the owner's chat stays listed, and
    the other user's restore of the owner's deleted chat is
    a 404 that leaves it deleted."""
    fake, sb = sync_env
    assert _put("chat-1", A).status_code == 200
    assert _delete("chat-1", B).status_code == 404
    assert "chat-1" in _list(A)
    assert _delete("chat-1", A).status_code == 200
    assert _restore("chat-1", B).status_code == 404
    assert "chat-1" not in _list(A)
    row = fake.chat_sessions.get(("user-a", "chat-1"))
    assert row is not None and row.get("deleted_at")


def test_restore_after_30_days_is_404(sync_env):
    """§91: the restore window is 30 days — a chat deleted
    longer ago cannot come back (the row stays, listed
    nowhere)."""
    fake, sb = sync_env
    assert _put("chat-1", A).status_code == 200
    assert _delete("chat-1", A).status_code == 200
    row = fake.chat_sessions[("user-a", "chat-1")]
    row["deleted_at"] = "2026-10-01T00:00:00+00:00"
    assert _restore("chat-1", A).status_code == 404
    assert "chat-1" not in _list(A)


def test_store_restore_method_round_trip(sync_env):
    """§91: the store method itself — restore returns the row
    for the owner, None for a stranger or an active chat."""
    fake, sb = sync_env
    sb.upsert_chat_session("chat-1", "hello", MSGS_A, "user-a",
                           "user-a")
    assert sb.delete_chat_session("chat-1", "user-a",
                                  "user-a") is not None
    assert sb.list_chat_sessions("user-a", "user-a") == []
    row = sb.restore_chat_session("chat-1", "user-a", "user-a")
    assert row is not None and row["session_id"] == "chat-1"
    assert len(sb.list_chat_sessions("user-a", "user-a")) == 1
    # Already active: None. Another user: None.
    assert sb.restore_chat_session("chat-1", "user-a",
                                   "user-a") is None
    sb.delete_chat_session("chat-1", "user-a", "user-a")
    assert sb.restore_chat_session("chat-1", "user-b",
                                   "user-b") is None
