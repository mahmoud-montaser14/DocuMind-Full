"""Decision 70 tests — user accounts on Supabase Auth.

All tests use the in-memory FakeSupabase from
test_supabase_store.py (extended there with the users concept):
no network, no real project. A Bearer token IS the fake user
id — "user-a" / "user-b" are two different users.

Honest limit (design §6.6): true RLS enforcement can only be
proven against the live project — the fake enforces the same
owner checks in Python as a test-double of the policies, and
the live checklist (§8) does the two-real-users check.
"""
import hashlib
import re
import sys
import time
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag import app as qa_app
from problem1_rag import auth as auth_module
from problem1_rag.auth import Principal
from problem1_rag.supabase_store import SupabaseError
from tests.problem1_rag.test_supabase_store import (
    FakeSupabase, _store_with_fake, client)

LEAVE_TEXT = ("Annual leave is 21 days per year. The maximum annual "
              "leave that can be carried over is 7 days; the rest is "
              "forfeited.")
MANUAL_TEXT = "The thermostat needs 24 volts. Install it on a dry wall."
# The exact live scenario (2026-12-05): same filename, different
# content — different launch dates, so each user's answer proves
# which document was read.
ATLAS_A = ("The Atlas project launches on 12 March 2027. Its budget "
           "is 80,000 dollars. The project lead is Sara Ahmed.")
ATLAS_B = ("The Atlas project launches on 25 November 2027. Its budget "
           "is 15,000 dollars. The project lead is Omar Khalid.")
SIGN_IN_DETAIL = "Sign in to use your document library."

A = {"Authorization": "Bearer user-a"}
B = {"Authorization": "Bearer user-b"}


def _clear_state():
    qa_app.store.clear()
    qa_app._history.clear()
    qa_app._loaded_files.clear()
    qa_app.stores.clear()
    qa_app._histories.clear()
    qa_app._loaded_files_by_user.clear()


@pytest.fixture
def auth_env(monkeypatch):
    """Fake Supabase + auth ENABLED (env vars set), wired in."""
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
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
    """Fake Supabase wired in, auth DISABLED (no env vars) — the
    decision-69 configuration. Endpoints must behave exactly as
    before decision 70."""
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    _clear_state()
    yield fake, sb
    _clear_state()


def _userinfo_calls(fake):
    return [c for c in fake.calls if c == ("GET", "/auth/v1/user")]


def _upload(token_headers, filename="notes.txt", text=LEAVE_TEXT):
    return client.post("/qa/upload", files=[
        ("files", (filename, text.encode(), "text/plain"))],
        headers=token_headers)


# --- 1. Unconfigured byte-identical -------------------------------


def test_unconfigured_endpoints_accept_no_token_and_never_call_auth(anon_env):
    fake, _sb = anon_env
    r = _upload({})
    assert r.status_code == 200, r.text
    r = client.get("/qa/documents")
    assert r.status_code == 200, r.text
    assert [d["doc_id"] for d in r.json()["documents"]] == ["notes.txt"]
    r = client.post("/qa/ask", json={
        "question": "How many days of annual leave do employees get?"})
    assert r.status_code == 200, r.text
    assert not r.json()["abstained"]
    r = client.delete("/qa/documents/notes.txt")
    assert r.status_code == 200, r.text
    # Auth was never consulted: no userinfo call at all.
    assert _userinfo_calls(fake) == []
    # And the anonymous store is the one that was used.
    assert qa_app.stores == {}


# --- 2. Anonymous 401 ----------------------------------------------


def test_anonymous_and_bad_tokens_get_401_on_every_qa_endpoint(auth_env):
    fake, _sb = auth_env
    for headers, label in (({}, "no token"),
                           ({"Authorization": "Bearer bad-token"},
                            "garbage token"),
                           ({"Authorization": "Bearer expired-token"},
                            "expired token")):
        r = client.get("/qa/documents", headers=headers)
        assert r.status_code == 401, (label, r.text)
        assert r.json()["detail"] == SIGN_IN_DETAIL, (label, r.text)
        r = client.post("/qa/ask", json={"question": "hi"}, headers=headers)
        assert r.status_code == 401, (label, r.text)
        r = client.delete("/qa/documents/notes.txt", headers=headers)
        assert r.status_code == 401, (label, r.text)
        r = _upload(headers)
        assert r.status_code == 401, (label, r.text)
    # Nothing was indexed by the rejected calls.
    assert client.get("/qa/documents", headers=A).json()["documents"] == []


# --- 3. Isolation ----------------------------------------------------


def test_two_users_same_filename_are_isolated(auth_env):
    fake, _sb = auth_env
    assert _upload(A, "notes.txt", LEAVE_TEXT).status_code == 200
    assert _upload(B, "notes.txt", MANUAL_TEXT).status_code == 200
    # Each lists only their own document.
    docs_a = client.get("/qa/documents", headers=A).json()["documents"]
    docs_b = client.get("/qa/documents", headers=B).json()["documents"]
    assert [d["doc_id"] for d in docs_a] == ["notes.txt"]
    assert [d["doc_id"] for d in docs_b] == ["notes.txt"]
    # Each asks only their own chunks.
    r = client.post("/qa/ask", headers=A, json={
        "question": "How many days of annual leave do employees get?"})
    assert r.status_code == 200, r.text
    assert not r.json()["abstained"]
    assert r.json()["citations"][0]["doc_id"] == "notes.txt"
    r = client.post("/qa/ask", headers=B, json={
        "question": "How many volts does the thermostat need?"})
    assert r.status_code == 200, r.text
    assert not r.json()["abstained"]
    # A asking about B's topic abstains — and the abstention's
    # retrieved payload never contains B's text.
    r = client.post("/qa/ask", headers=A, json={
        "question": "How many volts does the thermostat need?"})
    assert r.status_code == 200, r.text
    assert r.json()["abstained"]
    retrieved_text = " ".join(c["text"] for c in r.json()["retrieved"])
    assert "24 volts" not in retrieved_text
    # A deletes notes.txt: B's doc is untouched and still listed.
    r = client.delete("/qa/documents/notes.txt", headers=A)
    assert r.status_code == 200, r.text
    assert client.get("/qa/documents", headers=A).json()["documents"] == []
    assert [d["doc_id"] for d in
            client.get("/qa/documents", headers=B).json()["documents"]] == ["notes.txt"]


def test_two_users_same_filename_different_content_both_answer(auth_env):
    """Regression for the live 2026-12-05 failure: user B uploading
    notes.txt while user A already had it failed with HTTP 409
    (duplicate key ... chunks_doc_id_chunk_index_key), because
    the decision-69 unique (doc_id, chunk_index) constraint was
    never dropped by the decision-70 SQL. Both uploads must
    succeed, each user must get their OWN answer, and B deleting
    must leave A answering."""
    fake, _sb = auth_env
    assert _upload(A, "notes.txt", ATLAS_A).status_code == 200
    r = _upload(B, "notes.txt", ATLAS_B)
    assert r.status_code == 200, r.text
    # Each lists only their own document.
    assert [d["doc_id"] for d in
            client.get("/qa/documents", headers=A).json()["documents"]] == ["notes.txt"]
    assert [d["doc_id"] for d in
            client.get("/qa/documents", headers=B).json()["documents"]] == ["notes.txt"]
    # Each ask returns their own launch date — never the other's.
    r = client.post("/qa/ask", headers=A, json={
        "question": "When does the Atlas project launch?"})
    assert r.status_code == 200, r.text
    assert not r.json()["abstained"]
    assert "12 March 2027" in r.json()["answer"], r.json()
    assert "25 November 2027" not in r.json()["answer"]
    r = client.post("/qa/ask", headers=B, json={
        "question": "When does the Atlas project launch?"})
    assert r.status_code == 200, r.text
    assert not r.json()["abstained"]
    assert "25 November 2027" in r.json()["answer"], r.json()
    assert "12 March 2027" not in r.json()["answer"]
    # B deletes notes.txt: A's doc is untouched and still answers.
    r = client.delete("/qa/documents/notes.txt", headers=B)
    assert r.status_code == 200, r.text
    assert client.get("/qa/documents", headers=B).json()["documents"] == []
    assert [d["doc_id"] for d in
            client.get("/qa/documents", headers=A).json()["documents"]] == ["notes.txt"]
    r = client.post("/qa/ask", headers=A, json={
        "question": "When does the Atlas project launch?"})
    assert r.status_code == 200, r.text
    assert not r.json()["abstained"]
    assert "12 March 2027" in r.json()["answer"], r.json()
    # B's own ask now finds nothing — B's library is really empty.
    r = client.post("/qa/ask", headers=B, json={
        "question": "When does the Atlas project launch?"})
    assert r.status_code == 400, r.text
    assert "No documents uploaded yet." in r.json()["detail"]
    # The live follow-up (2026-12-05 ~06:33 EET): B deleting
    # also deleted A's notes.txt. So A deletes now — A's list
    # empties, and B's stays empty (it already was).
    r = client.delete("/qa/documents/notes.txt", headers=A)
    assert r.status_code == 200, r.text
    assert client.get("/qa/documents", headers=A).json()["documents"] == []
    assert client.get("/qa/documents", headers=B).json()["documents"] == []


# --- 4. No cross-user delete ------------------------------------------


def test_delete_of_another_users_doc_is_404_and_untouched(auth_env):
    fake, _sb = auth_env
    assert _upload(B, "notes.txt", MANUAL_TEXT).status_code == 200
    saved_b = [k for k in fake.objects if k.startswith("user-b/")]
    assert len(saved_b) == 1
    r = client.delete("/qa/documents/notes.txt", headers=A)
    assert r.status_code == 404, r.text
    # B's row and Storage object are untouched.
    assert fake.documents.get(("user-b", "notes.txt")) is not None
    assert fake.documents[("user-b", "notes.txt")]["deleted_at"] is None
    assert saved_b[0] in fake.objects
    assert [d["doc_id"] for d in
            client.get("/qa/documents", headers=B).json()["documents"]] == ["notes.txt"]


# --- 5. Token verification --------------------------------------------


def test_userinfo_called_once_per_token_per_ttl(auth_env):
    fake, _sb = auth_env
    assert _upload(A).status_code == 200
    # The upload verified the token once; the asks reuse the cache.
    assert len(_userinfo_calls(fake)) == 1
    # Two asks, still one userinfo call (the second hits the cache).
    client.post("/qa/ask", headers=A, json={
        "question": "How many days of annual leave do employees get?"})
    client.post("/qa/ask", headers=A, json={
        "question": "How many days of annual leave do employees get?"})
    calls = _userinfo_calls(fake)
    assert len(calls) == 1, calls
    # After the TTL expires, the next call verifies again.
    key = hashlib.sha256(b"user-a").hexdigest()
    principal, _exp = auth_module._cache[key]
    auth_module._cache[key] = (principal, time.monotonic() - 1)
    client.post("/qa/ask", headers=A, json={
        "question": "How many days of annual leave do employees get?"})
    assert len(_userinfo_calls(fake)) == 2


def test_auth_outage_is_502_not_fail_open(auth_env):
    fake, _sb = auth_env
    # A 500 from userinfo -> 502 on the endpoint.
    fake.fail = True
    r = client.post("/qa/ask", headers={"Authorization": "Bearer user-c"},
                    json={"question": "hi"})
    assert r.status_code == 502, r.text
    fake.fail = False
    # Userinfo unreachable -> 502 as well.
    fake.fail_connect = True
    r = client.post("/qa/ask", headers={"Authorization": "Bearer user-d"},
                    json={"question": "hi"})
    assert r.status_code == 502, r.text
    fake.fail_connect = False


def test_token_never_appears_in_logs(auth_env, caplog):
    fake, _sb = auth_env
    fake.fail = True
    with caplog.at_level("INFO", logger="aspirant"):
        with pytest.raises(auth_module.AuthUnavailable):
            auth_module.verify_token("user-very-secret-token")
    assert "user-very-secret-token" not in caplog.text
    fake.fail = False


# --- 6. RLS simulation + SQL pin ---------------------------------------


def test_fake_enforces_ownership_like_rls(auth_env):
    fake, sb = auth_env
    assert _upload(A, "notes.txt", LEAVE_TEXT).status_code == 200
    # A read with B's token returns nothing.
    assert sb.live_documents("user-a", "user-b") == []
    assert sb.get_document("notes.txt", "user-a", "user-b") is None
    assert sb.chunks_for(["notes.txt"], "user-a", "user-b") == []
    # The RPC rejects a p_user_id that is not the token's user.
    with pytest.raises(SupabaseError) as exc:
        sb.ingest("notes.txt", "99999999_notes.txt", "notes.txt",
                  "text/plain", 10, [{"i": 0, "t": "x"}],
                  "user-a", "user-b")
    assert exc.value.status_code == 403
    # A Storage PUT under another user's prefix is rejected.
    with pytest.raises(SupabaseError) as exc:
        sb.put_object("notes.txt", b"x", "text/plain", "user-a", "user-b")
    assert exc.value.status_code == 403
    # And A's own data is untouched by the rejected calls.
    assert sb.live_documents("user-a", "user-a") != []
    assert fake.documents.get(("user-a", "notes.txt")) is not None


def test_schema_70_sql_has_the_ownership_enforcement():
    sql = (Path(__file__).resolve().parents[2] / "migrations"
           / "supabase_schema_70.sql").read_text()
    for needle in ('"users own their documents"',
                   '"users own their chunks"',
                   '"users own their objects"',
                   "auth.uid() = user_id",
                   "p_user_id",
                   "ingest_document: user mismatch",
                   "primary key (user_id, doc_id)",
                   "primary key (user_id, chunk_id)"):
        assert needle in sql, needle
    assert "security definer" in sql.lower()
    # The execute grant names the NEW 7-arg signature (the design's
    # §4 grant named the old 6-arg function, which is dropped).
    assert "ingest_document(uuid, text, text, text, text, integer, jsonb)" in sql
    # Decision-70 fix: the decision-69 unique (doc_id,
    # chunk_index) is dropped and replaced by a user-scoped one
    # (live HTTP 409, 2026-12-05 — two users, same filename).
    assert "drop constraint if exists chunks_doc_id_chunk_index_key" in sql
    assert "chunks_user_doc_chunk_idx" in sql
    assert "unique (user_id, doc_id, chunk_index)" in sql
    # Decision-70 delete fix (live cross-user delete,
    # 2026-12-05 ~06:33 EET): the delete is a SECURITY DEFINER
    # RPC with an in-function ownership check, not a PATCH.
    assert "delete_document" in sql
    assert "delete_document: user mismatch" in sql
    assert "delete_document(text, uuid)" in sql
    assert "security definer" in sql.lower()


def test_delete_goes_through_the_rpc_not_a_patch(auth_env):
    """Static pin (decision-70 delete fix): the store's delete
    path must call the delete_document RPC — the PATCH that
    leaked live must not come back. On the pre-fix tree this
    fails: soft_delete PATCHed /rest/v1/documents."""
    source = (Path(__file__).resolve().parents[2] / "src" / "problem1_rag"
              / "supabase_store.py").read_text()
    assert "rpc/delete_document" in source
    assert "def soft_delete" not in source
    assert "def delete_document" in source


# --- 7. Per-user stores -------------------------------------------------


def test_uploads_land_in_separate_stores_and_never_in_anonymous(auth_env):
    fake, _sb = auth_env
    assert _upload(A, "a.txt", LEAVE_TEXT).status_code == 200
    assert _upload(B, "b.txt", MANUAL_TEXT).status_code == 200
    store_a = qa_app._store_for(Principal(user_id="user-a"))
    store_b = qa_app._store_for(Principal(user_id="user-b"))
    assert store_a is not store_b
    assert [d["doc_id"] for d in store_a.documents()] == ["a.txt"]
    assert [d["doc_id"] for d in store_b.documents()] == ["b.txt"]
    # The anonymous store is untouched by user uploads.
    assert qa_app.store.documents() == []
    assert qa_app._store_for(Principal()) is qa_app.store


# --- 8. History partition ------------------------------------------------


def test_follow_up_rewrite_uses_only_the_callers_history(auth_env):
    fake, _sb = auth_env
    assert _upload(A, "a.txt", LEAVE_TEXT).status_code == 200
    assert _upload(B, "b.txt", MANUAL_TEXT).status_code == 200
    r = client.post("/qa/ask", headers=A, json={
        "question": "How many days of annual leave do employees get?"})
    assert r.status_code == 200 and not r.json()["abstained"], r.text
    r = client.post("/qa/ask", headers=B, json={
        "question": "How many volts does the thermostat need?"})
    assert r.status_code == 200 and not r.json()["abstained"], r.text
    # A's follow-up rewrites from A's question only.
    r = client.post("/qa/ask", headers=A, json={
        "question": "and the second one?"})
    assert r.status_code == 200, r.text
    rewritten = r.json().get("rewritten_question") or ""
    assert "annual leave" in rewritten
    assert "volts" not in rewritten
    # The histories themselves are separate lists.
    assert len(qa_app._histories["user-a"]) == 2
    assert len(qa_app._histories["user-b"]) == 1
    assert "volts" in qa_app._histories["user-b"][0]["question"]
    assert all("volts" not in h["question"]
               for h in qa_app._histories["user-a"])


# --- 9. Namespaced Storage keys -------------------------------------------


def test_storage_keys_are_namespaced_per_user(auth_env):
    fake, _sb = auth_env
    r = _upload(A, "notes.txt", LEAVE_TEXT)
    assert r.status_code == 200, r.text
    saved_name = r.json()["saved_files"][0]
    assert re.fullmatch(r"\d{8}_notes\.txt", saved_name), saved_name
    namespaced = f"user-a/{saved_name}"
    assert namespaced in fake.objects
    assert fake.objects[namespaced][0] == LEAVE_TEXT.encode()
    # The bare saved name is never an object key for a user upload.
    assert saved_name not in fake.objects
    # Delete removes exactly that namespaced key.
    r = client.delete("/qa/documents/notes.txt", headers=A)
    assert r.status_code == 200, r.text
    assert namespaced not in fake.objects
    assert fake.objects == {}
