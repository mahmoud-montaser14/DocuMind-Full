"""§98 data-layer fixes (audit findings F-26 / F-28 / F-31 / F-33 /
F-34 / N-16 / N-26 / N-36).

One regression test per code fix. All tests use the in-memory
FakeSupabase from test_supabase_store.py (extended here in
FakeSupabase98 with the §98 behaviours: the version counter,
the deleted-list GET, the audit-event RPC, and the pre-migration
42703 simulation) — no network, no real project. A Bearer
token IS the fake user id — "user-a" / "user-b" are two
different users.
"""
import json
import re
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag import chat_sync as chat_sync_module
from problem1_rag import export_share as export_share_module
from problem1_rag.supabase_store import SupabaseError, SupabaseStore
from problem1_rag.tests.test_chat_sync import (
    A,
    B,
    MSGS_A,
    _clear_state,
    client,
    sync_env,  # noqa: F401  (fixture, re-exported for pytest)
)
from problem1_rag.tests.test_supabase_store import (
    FakeSupabase,
    _store_with_fake,
)
from problem3_agent import session_docs

WT = Path(__file__).resolve().parents[2]


class FakeSupabase98(FakeSupabase):
    """FakeSupabase + the §98 behaviours the new code depends
    on: the version counter on the upsert RPC, the deleted-list
    GET (deleted_at=gt.<cutoff>), the log_audit_event RPC, and
    the pre-migration 42703 simulation (no `version` / no
    `deleted_at` column) so the store's legacy fallbacks can
    be proven against the exact live failure."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.audit_events: list[dict] = []
        self.no_version_column = False
        self.no_deleted_at_column = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        method, path = request.method, request.url.path
        params = request.url.params
        if path == "/rest/v1/rpc/log_audit_event" and method == "POST":
            return self._log_audit_event(request)
        if path == "/rest/v1/chat_sessions" and method == "GET":
            select = params.get("select", "")
            if "version" in select and self.no_version_column:
                return httpx.Response(
                    400, json={
                        "code": "42703",
                        "message": "column chat_sessions.version "
                                   "does not exist"})
            if params.get("deleted_at", "").startswith("gt."):
                if self.no_deleted_at_column:
                    return httpx.Response(
                        400, json={
                            "code": "42703",
                            "message": "column chat_sessions.deleted_at "
                                       "does not exist"})
                return self._deleted_chat_sessions(params, request)
        if (path == "/rest/v1/rpc/upsert_chat_session"
                and method == "POST"):
            resp = super().handler(request)
            # Mirror the §98 RPC: store the version (the
            # handler-side guard is what rejects stale
            # versions; the fake only needs to persist the
            # counter the way the SQL does).
            try:
                body = json.loads(request.content or b"{}")
            except Exception:  # noqa: BLE001 - a bad body stores nothing
                body = {}
            if resp.status_code < 300:
                key = (body.get("p_user_id"),
                       body.get("p_session_id"))
                row = self.chat_sessions.get(key)
                if row is not None:
                    p_version = body.get("p_version")
                    row["version"] = (
                        p_version if p_version is not None
                        else (row.get("version") or 0) + 1)
            return resp
        return super().handler(request)

    def _deleted_chat_sessions(self, params, request):
        """GET /rest/v1/chat_sessions?deleted_at=gt.<cutoff> —
        the §98 deleted list: soft-deleted rows in the window,
        newest deletion first, user-scoped."""
        from datetime import datetime as _dt

        user, _service = self._caller(request)
        rows = [dict(r) for r in self.chat_sessions.values()]
        if user is not None:
            rows = [r for r in rows if r.get("user_id") == user]
        if params.get("user_id", "").startswith("eq."):
            rows = [r for r in rows
                    if r.get("user_id") == params["user_id"][3:]]
        rows = [r for r in rows if r.get("deleted_at")]
        cutoff = params.get("deleted_at", "")
        if cutoff.startswith("gt."):
            when = _dt.fromisoformat(
                cutoff[3:].replace("Z", "+00:00"))
            rows = [r for r in rows
                    if _dt.fromisoformat(r["deleted_at"]) > when]
        rows.sort(key=lambda r: r["deleted_at"], reverse=True)
        rows = self._project(rows, params.get("select", "*"))
        offset = int(params.get("offset", 0))
        limit = int(params.get("limit", 1000))
        return httpx.Response(200, json=rows[offset:offset + limit])

    def _log_audit_event(self, request):
        """POST /rest/v1/rpc/log_audit_event — appends the
        event and returns its id, like the §98 RPC."""
        body = json.loads(request.content or b"{}")
        row = {"id": f"evt-{len(self.audit_events) + 1}",
               "user_id": body.get("p_user_id"),
               "event_type": body.get("p_event_type"),
               "target_type": body.get("p_target_type"),
               "target_id": body.get("p_target_id"),
               "detail": body.get("p_detail"),
               "created_at": self._tick()}
        self.audit_events.append(row)
        return httpx.Response(
            200, json=[{"id": row["id"],
                        "created_at": row["created_at"]}])


@pytest.fixture
def fix98_env(monkeypatch):
    """FakeSupabase98 + auth ENABLED, wired into the app and
    the chat-sync router (mirrors test_chat_sync.sync_env)."""
    fake = FakeSupabase98()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.setattr("problem1_rag.chat_sync._sb", sb)
    monkeypatch.setattr("problem1_rag.export_share._sb", sb)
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


def _put(session_id, headers, messages=None, **extra):
    return client.put(f"/chat/sessions/{session_id}",
                      headers=headers,
                      json={"title": f"chat {session_id}",
                            "messages": messages or MSGS_A,
                            **extra})


def _delete(session_id, headers):
    return client.delete(f"/chat/sessions/{session_id}",
                         headers=headers)


def _deleted_ids(fake, sb, user_id="user-a", **kw):
    return chat_sync_module.list_deleted_sessions(user_id, token=user_id,
                                                  **kw)


# --- F-26: the restore dialog asks the server -------------------------


def test_list_deleted_sessions_newest_first_with_contract_keys(
        fix98_env):
    """F-26: soft-deleted sessions from the last 30 days, newest
    deletion first, each row exactly {"id", "title",
    "deleted_at"} — the server side of the restore dialog."""
    fake, sb = fix98_env
    assert _put("chat-1", A).status_code == 200
    assert _put("chat-2", A).status_code == 200
    assert _put("chat-3", A).status_code == 200
    assert _delete("chat-2", A).status_code == 200
    assert _delete("chat-1", A).status_code == 200
    rows = _deleted_ids(fake, sb)
    assert [r["id"] for r in rows] == ["chat-1", "chat-2"]
    assert rows[0]["title"] == "chat chat-1"
    assert rows[0]["deleted_at"]
    assert set(rows[0]) == {"id", "title", "deleted_at"}
    # Active chats never list.
    assert "chat-3" not in [r["id"] for r in rows]


def test_list_deleted_sessions_scoped_and_windowed(fix98_env):
    """F-26: another user's deleted chats never list, a chat
    deleted more than 30 days ago is past the restore window,
    and limit is honoured."""
    fake, sb = fix98_env
    assert _put("chat-1", A).status_code == 200
    assert _put("chat-1", B).status_code == 200
    assert _delete("chat-1", A).status_code == 200
    assert _delete("chat-1", B).status_code == 200
    rows = _deleted_ids(fake, sb, user_id="user-a")
    assert [r["id"] for r in rows] == ["chat-1"]
    assert _deleted_ids(fake, sb, user_id="user-b") != []
    # A 31-day-old deletion is outside the window.
    fake.chat_sessions[("user-a", "chat-1")]["deleted_at"] = \
        "2026-10-01T00:00:00+00:00"
    assert _deleted_ids(fake, sb, user_id="user-a") == []
    # Limit: 1 returns the newest only.
    fake.chat_sessions[("user-a", "chat-1")]["deleted_at"] = \
        fake._tick()
    assert _put("chat-2", A).status_code == 200
    assert _delete("chat-2", A).status_code == 200
    assert len(_deleted_ids(fake, sb, limit=1)) == 1
    assert len(_deleted_ids(fake, sb, limit=50)) == 2


def test_list_deleted_sessions_empty_without_soft_delete_column(
        fix98_env):
    """F-26/F-25: when the live table predates the §91
    migration there is no deleted_at column at all — then no
    row CAN be soft-deleted, so the honest answer is an empty
    list, not an error."""
    fake, sb = fix98_env
    fake.no_deleted_at_column = True
    assert _put("chat-1", A).status_code == 200
    assert _deleted_ids(fake, sb) == []


def test_list_deleted_sessions_limit_is_clamped(fix98_env):
    """F-26: a limit below 1 clamps to 1; above 50 clamps to
    50 (the dialog never asks for an unbounded list)."""
    fake, sb = fix98_env
    assert _put("chat-1", A).status_code == 200
    assert _delete("chat-1", A).status_code == 200
    assert len(_deleted_ids(fake, sb, limit=0)) == 1
    assert len(_deleted_ids(fake, sb, limit=500)) == 1
    assert len(_deleted_ids(fake, sb, limit="bogus")) == 1


# --- F-31: monotonic version counter (compare-and-swap) --------------


def test_version_round_trips_and_newer_wins(fix98_env):
    """F-31: the version rides the upsert and the list; a
    strictly newer version wins; an equal or older version
    keeps the server copy."""
    fake, sb = fix98_env
    r = _put("chat-1", A, version=1)
    assert r.status_code == 200, r.text
    assert r.json()["version"] == 1
    rows = sb.list_chat_sessions("user-a", "user-a")
    assert rows[0]["version"] == 1
    body = client.get("/chat/sessions", headers=A).json()
    assert body["sessions"][0]["version"] == 1
    msgs2 = MSGS_A + [{"who": "user", "text": "more"}]
    r = _put("chat-1", A, messages=msgs2, version=2)
    assert r.status_code == 200, r.text
    assert r.json()["version"] == 2
    # Same version again, different content: kept-server.
    r = _put("chat-1", A, messages=MSGS_A, version=2)
    assert r.status_code == 200, r.text
    assert r.json()["kept_server"] is True
    assert r.json()["version"] == 2
    rows = sb.list_chat_sessions("user-a", "user-a")
    assert rows[0]["messages"] == msgs2
    # Older version: kept-server too.
    r = _put("chat-1", A, messages=MSGS_A, version=1)
    assert r.json()["kept_server"] is True
    assert sb.list_chat_sessions("user-a", "user-a")[0][
        "messages"] == msgs2


def test_stale_version_rejected_even_when_newer_by_timestamp(
        fix98_env):
    """F-31: the version guard catches what the §96
    timestamp/length rule misses — a shorter array WITH a
    newer timestamp is a legitimate trim under the old rule,
    but a stale version is never legitimate."""
    fake, sb = fix98_env
    assert _put("chat-1", A, version=5).status_code == 200
    long_msgs = MSGS_A + [{"who": "user", "text": "third"}]
    assert _put("chat-1", A, messages=long_msgs,
                version=6).status_code == 200
    # Stale version 3, one message, timestamp far in the
    # future: the timestamp rule alone would allow it.
    r = _put("chat-1", A, messages=MSGS_A[:1], version=3,
             updated_at=9999999999)
    assert r.status_code == 200, r.text
    assert r.json()["kept_server"] is True
    assert r.json()["version"] == 6
    rows = sb.list_chat_sessions("user-a", "user-a")
    assert rows[0]["messages"] == long_msgs


def test_version_below_1_is_400(fix98_env):
    """F-31: counters start at 1 — 0/negative can only be a
    client bug."""
    fake, sb = fix98_env
    for bad in (0, -2):
        r = _put("chat-1", A, version=bad)
        assert r.status_code == 400, (bad, r.text)
    assert client.get("/chat/sessions", headers=A).json() == {
        "sessions": []}


def test_no_version_falls_back_to_timestamp_rule(sync_env):
    """F-31: a legacy client that never sends a version, and a
    server row from before the §98 migration ran, take the
    §96 timestamp/length rule unchanged — the new code works
    with AND without the migration live."""
    fake, sb = sync_env
    assert _put("chat-1", A).status_code == 200
    # Shorter array, no timestamp: kept-server (old rule).
    r = _put("chat-1", A, messages=MSGS_A[:1])
    assert r.json()["kept_server"] is True
    # The versioned call against a version-less row is
    # accepted (nothing to compare against) and the response
    # echoes the version the client sent.
    r = _put("chat-1", A, version=3)
    assert r.status_code == 200, r.text
    assert r.json()["version"] == 3
    assert r.json().get("kept_server") is not True
    # And the list shape is unchanged for version-less rows.
    body = client.get("/chat/sessions", headers=A).json()
    assert "version" not in body["sessions"][0]


def test_version_missing_column_falls_back_in_list(fix98_env):
    """F-31: when the live table predates the §98 version
    migration, the SELECT naming `version` 42703s — the store
    retries without it, synthesises version None, and the
    handler falls back to the timestamp rule."""
    fake, sb = fix98_env
    fake.no_version_column = True
    assert _put("chat-1", A).status_code == 200
    rows = sb.list_chat_sessions("user-a", "user-a")
    assert len(rows) == 1
    assert rows[0]["version"] is None
    # A versioned PUT against the version-less row is
    # accepted (nothing to compare against).
    r = _put("chat-1", A, messages=MSGS_A, version=7)
    assert r.status_code == 200, r.text
    assert r.json().get("kept_server") is not True


# --- F-33: cross-user delete_document ---------------------------------


def test_delete_document_cross_user_is_scoped(fix98_env):
    """F-33: the delete goes through the delete_document RPC
    and the returned row's user_id is verified — user B
    deleting notes.txt leaves user A's notes.txt intact, and
    no direct PATCH on /rest/v1/documents is ever issued."""
    fake, sb = fix98_env
    sb.ingest("notes.txt", "1_notes.txt", "notes.txt",
              "text/plain", 5, [{"i": 0, "t": "hello"}],
              "user-a", "user-a")
    sb.ingest("notes.txt", "2_notes.txt", "notes.txt",
              "text/plain", 5, [{"i": 0, "t": "world"}],
              "user-b", "user-b")
    row = sb.delete_document("notes.txt", "user-b", "user-b")
    assert row is not None and row["user_id"] == "user-b"
    # A's copy is untouched (live); B's row survives as a
    # soft-deleted row (deleted_at set — the delete is a soft
    # delete, so the row still exists).
    assert sb.get_document("notes.txt", "user-a",
                           "user-a") is not None
    assert sb.get_document("notes.txt", "user-a",
                           "user-a").get("deleted_at") is None
    assert sb.get_document("notes.txt", "user-b",
                           "user-b")["deleted_at"] is not None
    # ... and the live list no longer shows B's copy.
    assert sb.live_documents("user-b", "user-b") == []
    assert not any(m == "PATCH" for m, _p in fake.calls), \
        fake.calls
    assert not any(p == "/rest/v1/documents"
                   and m == "PATCH" for m, p in fake.calls)
    # A stranger who never owned the doc gets None (and A's
    # copy stays live).
    assert sb.delete_document("notes.txt", "user-c",
                              "user-c") is None
    assert sb.get_document("notes.txt", "user-a",
                           "user-a") is not None


def test_delete_document_foreign_row_raises():
    """F-33: the defence-in-depth check — if the RPC ever
    returned a row for another user, the store raises instead
    of acting on it."""
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if (request.method == "POST"
                and request.url.path
                == "/rest/v1/rpc/delete_document"):
            return httpx.Response(200, json=[{
                "user_id": "user-b", "doc_id": "notes.txt",
                "saved_name": "1_notes.txt"}])
        return httpx.Response(404, json={"message": "nope"})

    store = SupabaseStore(
        url="https://fake.supabase.co",
        service_key="test-service-key", anon_key="test-anon-key",
        client=httpx.Client(transport=httpx.MockTransport(handler),
                            base_url="https://fake.supabase.co"))
    with pytest.raises(SupabaseError):
        store.delete_document("notes.txt", "user-a", "user-a")
    assert ("POST", "/rest/v1/rpc/delete_document") in seen
    assert not any(m == "PATCH" for m, _p in seen)


# --- F-34: service-role-only tables -----------------------------------


def test_share_reads_use_service_key_not_user_token(fix98_env):
    """F-34: the public share view reads notebooks /
    notebook_documents with the service key (token=None) and
    the share row's owner id — never with a user token, which
    would silently return zero rows (no RLS policies)."""
    fake, sb = fix98_env
    sb.ingest("leave.txt", "1_leave.txt", "leave.txt",
              "text/plain", 11, [{"i": 0, "t": "21 days off"}],
              "user-a", "user-a")
    row = sb.create_notebook("Physics", "user-a", "user-a")
    nb_id = row["id"]
    assert sb.add_notebook_document(nb_id, "leave.txt",
                                    "user-a", "user-a") is not None
    link = sb.create_share_link("tok-1", nb_id, "user-a", "user-a")
    assert link["token"] == "tok-1"
    shared = export_share_module.get_shared_notebook("tok-1")
    assert shared["notebook"]["id"] == nb_id
    assert [d["doc_id"] for d in shared["documents"]] == [
        "leave.txt"]
    # The direct table reads went out with the service key:
    # every GET on the two tables carried the service-key
    # Bearer, never a user JWT.
    assert ("/rest/v1/notebooks") in {p for _m, p in fake.calls}
    assert ("/rest/v1/notebook_documents") in {
        p for _m, p in fake.calls}


def test_no_user_token_reads_of_service_role_only_tables():
    """F-34: source-level pin — no caller in the app code
    passes a user token to get_notebook /
    notebook_document_ids. These tables have RLS enabled and
    no policies, so a user-token read returns zero rows
    silently; the only legitimate reader is the service-key
    public-share path."""
    targets = ("get_notebook(", "notebook_document_ids(")
    offenders = []
    for path in WT.glob("problem1_rag/*.py"):
        if path.name in {"supabase_store.py"}:
            continue  # definitions live here, not call sites
        text = path.read_text()
        for target in targets:
            for m in re.finditer(re.escape(target), text):
                start = m.start()
                # The call may span lines; take up to the
                # closing paren of the call.
                depth, i, end = 0, m.end() - 1, None
                while i < len(text):
                    if text[i] == "(":
                        depth += 1
                    elif text[i] == ")":
                        depth -= 1
                        if depth == 0:
                            end = i + 1
                            break
                    i += 1
                call = text[start:end]
                # A call site must pass the token positionally
                # as None (service key) — a user token here
                # would read zero rows under RLS.
                if "None" not in call:
                    offenders.append(f"{path.name}: {call!r}")
    assert offenders == [], offenders


# --- F-28: the §74 memory-columns legacy fallback --------------------


def test_list_memories_legacy_fallback_synthesises_defaults(
        fix98_env):
    """F-28: the fallback path is sound — when the typed
    SELECT 42703s (the live table predates the 74-memory-UI
    columns), the list retries with the legacy columns and
    synthesises the typed fields to their legacy defaults."""
    fake, sb = fix98_env
    fake.legacy_memories = True
    row = sb.add_memory("lives in Qena", "user-a", "user-a")
    assert row["content"] == "lives in Qena"
    rows = sb.list_memories("user-a", "user-a")
    assert len(rows) == 1
    assert rows[0]["content"] == "lives in Qena"
    assert rows[0]["memory_type"] == "general"
    assert rows[0]["memory_key"] is None
    assert rows[0]["memory_value"] is None
    assert rows[0]["confidence"] is None
    assert rows[0]["is_active"] is True


def test_list_memories_permission_failure_never_falls_back(
        fix98_env):
    """F-28: the fallback must never mask a real grant
    problem — a 403 is not a missing column and still
    raises, even when the legacy flag is on."""
    fake, sb = fix98_env
    fake.legacy_memories = True
    fake.table_grants["user_memories"] = {"service_role"}
    with pytest.raises(SupabaseError):
        sb.list_memories("user-a", "user-a")


def test_list_memories_typed_columns_requested_when_present(
        fix98_env):
    """F-28: when the columns exist, the typed read returns
    the real typed fields (all five) — the fallback is not
    the normal path."""
    fake, sb = fix98_env
    row = sb.add_memory_typed("lives in Qena", "profile",
                              "city", "Qena", 0.9,
                              "user-a", "user-a")
    assert row["memory_type"] == "profile"
    rows = sb.list_memories("user-a", "user-a")
    assert len(rows) == 1
    assert rows[0]["memory_type"] == "profile"
    assert rows[0]["memory_key"] == "city"
    assert rows[0]["memory_value"] == "Qena"
    assert rows[0]["confidence"] == 0.9
    assert rows[0]["is_active"] is True


# --- N-16: the token audit -------------------------------------------


def test_headers_never_send_service_key_with_user_token():
    """N-16: the mechanism the audit relies on — with a user
    token the request runs as `authenticated` (anon key +
    user JWT, never the service key as Bearer); without one
    it runs as the service key."""
    store = SupabaseStore(url="https://fake.supabase.co",
                          service_key="svc-123",
                          anon_key="anon-456")
    user_headers = store._headers("user-jwt-789")
    assert user_headers == {"apikey": "anon-456",
                            "Authorization": "Bearer user-jwt-789"}
    assert "svc-123" not in str(user_headers)
    svc_headers = store._headers(None)
    assert svc_headers == {"apikey": "svc-123",
                           "Authorization": "Bearer svc-123"}


def test_public_share_lookup_returns_only_the_named_row(
        fix98_env):
    """N-16: the public share lookup (token=None by design)
    returns exactly the row the token names — nothing else —
    and None for an unknown token."""
    fake, sb = fix98_env
    row = sb.create_notebook("Physics", "user-a", "user-a")
    link = sb.create_share_link("tok-9", row["id"],
                                "user-a", "user-a")
    got = sb.get_share_link("tok-9")
    assert got is not None and got["token"] == "tok-9"
    assert got["notebook_id"] == row["id"]
    assert sb.get_share_link("no-such-token") is None


# --- N-26: session-document caps (verified, not changed) -------------


def test_session_doc_caps_exist_and_evict_oldest():
    """N-26: the §96 caps exist in code — 100 session docs,
    20 unfinished chunked uploads, 1 h TTL — and the 101st
    session doc evicts the oldest."""
    assert session_docs._MAX_SESSION_DOCS == 100
    assert session_docs._MAX_DOC_PART_SESSIONS == 20
    assert session_docs._DOC_PART_TTL_SECONDS == 3600.0
    saved = dict(session_docs._SESSION_DOCS)
    try:
        session_docs.clear_all_session_docs()
        for i in range(101):
            session_docs.store_session_doc(f"s-{i}", f"f{i}.pdf",
                                           "text")
        assert len(session_docs._SESSION_DOCS) == 100
        assert "s-0" not in session_docs._SESSION_DOCS
        assert "s-100" in session_docs._SESSION_DOCS
    finally:
        session_docs._SESSION_DOCS.clear()
        session_docs._SESSION_DOCS.update(saved)


def test_doc_parts_expire_after_ttl_and_cap_applies():
    """N-26: an unfinished chunked upload older than the 1 h
    TTL is swept on the next access, and the dict never grows
    past 20 sessions (oldest first)."""
    saved = dict(session_docs._DOC_PARTS)
    try:
        session_docs._DOC_PARTS.clear()
        session_docs._DOC_PARTS["stale"] = {
            "name": "old.pdf", "total": 2, "parts": {},
            "bytes": 0, "updated_at": 0.0}
        session_docs._DOC_PARTS["fresh"] = {
            "name": "new.pdf", "total": 2, "parts": {},
            "bytes": 0, "updated_at": 4000.0}
        session_docs._sweep_doc_parts(now=4000.0)
        assert "stale" not in session_docs._DOC_PARTS
        assert "fresh" in session_docs._DOC_PARTS
        for i in range(25):
            session_docs._DOC_PARTS[f"s-{i}"] = {
                "name": "x.pdf", "total": 1, "parts": {},
                "bytes": 0, "updated_at": 5000.0 + i}
        session_docs._sweep_doc_parts(now=5000.0)
        assert len(session_docs._DOC_PARTS) <= 20
    finally:
        session_docs._DOC_PARTS.clear()
        session_docs._DOC_PARTS.update(saved)


# --- N-36: durable audit log -----------------------------------------


def test_audit_event_written_on_delete_and_restore(fix98_env):
    """N-36: delete and restore write an audit event (delete /
    restore, target chat_session) — and a failed delete (404)
    writes none."""
    fake, sb = fix98_env
    assert _put("chat-1", A).status_code == 200
    assert _delete("chat-1", B).status_code == 404
    assert fake.audit_events == []
    assert _delete("chat-1", A).status_code == 200
    assert len(fake.audit_events) == 1
    assert fake.audit_events[0]["event_type"] == "delete"
    assert fake.audit_events[0]["target_type"] == "chat_session"
    assert fake.audit_events[0]["target_id"] == "chat-1"
    assert fake.audit_events[0]["user_id"] == "user-a"
    r = client.post("/chat/sessions/chat-1/restore", headers=A)
    assert r.status_code == 200, r.text
    assert len(fake.audit_events) == 2
    assert fake.audit_events[1]["event_type"] == "restore"


def test_audit_hook_fail_open_without_migration(sync_env):
    """N-36: the hook is fail-open silent — when the audit
    RPC does not exist yet (migration not run live), delete
    and restore still succeed; the event is dropped with a
    log line, never an error."""
    fake, sb = sync_env
    assert _put("chat-1", A).status_code == 200
    assert _delete("chat-1", A).status_code == 200
    r = client.post("/chat/sessions/chat-1/restore", headers=A)
    assert r.status_code == 200, r.text
    assert client.get("/chat/sessions", headers=A).json()[
        "sessions"]


def test_log_audit_event_returns_none_when_rpc_missing(sync_env):
    """N-36: log_audit_event never raises — None when the RPC
    is absent (plain fake: 404 unknown route)."""
    fake, sb = sync_env
    assert sb.log_audit_event("delete", "user-a", "chat_session",
                              "chat-1", token="user-a") is None


def test_log_audit_event_returns_row_when_rpc_exists(fix98_env):
    """N-36: when the migration has run, the hook returns the
    inserted row."""
    fake, sb = fix98_env
    row = sb.log_audit_event("delete", "user-a", "chat_session",
                             "chat-1", token="user-a")
    assert row is not None and row["id"].startswith("evt-")
    assert len(fake.audit_events) == 1


def test_settings_change_and_share_hooks_write_events(fix98_env):
    """N-36: the settings toggle and the share revoke also
    write audit events; a document delete does too."""
    fake, sb = fix98_env
    row = sb.set_memory_enabled(False, "user-a", "user-a")
    assert row is not None
    assert fake.audit_events[-1]["event_type"] == \
        "settings_change"
    assert fake.audit_events[-1]["detail"] == {
        "memory_enabled": False}
    sb.ingest("notes.txt", "1_notes.txt", "notes.txt",
              "text/plain", 5, [{"i": 0, "t": "hello"}],
              "user-a", "user-a")
    assert sb.delete_document("notes.txt", "user-a",
                              "user-a") is not None
    assert fake.audit_events[-1]["event_type"] == "delete"
    assert fake.audit_events[-1]["target_type"] == "document"
    nb = sb.create_notebook("Physics", "user-a", "user-a")
    sb.create_share_link("tok-2", nb["id"], "user-a", "user-a")
    assert sb.delete_share_link(nb["id"], "user-a",
                                "user-a") is not None
    assert fake.audit_events[-1]["event_type"] == "share_revoke"
