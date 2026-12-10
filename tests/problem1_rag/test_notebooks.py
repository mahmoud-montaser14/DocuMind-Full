"""Decision 75 tests — Notebooks.

All tests use the in-memory FakeSupabase from
test_supabase_store.py (extended there with the notebooks
tables + RPCs): no network, no real project. A Bearer token
IS the fake user id — "user-a" / "user-b" are two different
users.

Honest limit (design §6.6, same as decision 70): true RLS
enforcement can only be proven against the live project —
the fake enforces the same owner checks in Python as a
test-double of the policies, and the live checklist (§6)
does the two-real-users check.
"""
import os
import sys
import tempfile
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import app as qa_app
from problem1_rag import links as lk
from problem1_rag import notebooks as nb
from problem1_rag.embeddings import VectorStore
from problem1_rag.retrieval import retrieve
from tests.problem1_rag.test_supabase_store import (
    FakeSupabase, _store_with_fake)

# Same pattern as test_chat_sync.py / test_memory.py: a minimal
# app with just the routers under test (the shared client in
# test_supabase_store.py only mounts the qa router).
app = FastAPI()
app.include_router(qa_app.router)
app.include_router(nb.router)
client = TestClient(app)

LEAVE_TEXT = ("Annual leave is 21 days per year. The maximum annual "
              "leave that can be carried over is 7 days; the rest is "
              "forfeited.")
MANUAL_TEXT = "The thermostat needs 24 volts. Install it on a dry wall."
CAKE_TEXT = ("The cake needs 200 grams of sugar. Bake at 180 degrees "
             "for 30 minutes.")
LONG_TEXT = ("Photosynthesis is how plants make food. " * 400)

A = {"Authorization": "Bearer user-a"}
B = {"Authorization": "Bearer user-b"}


def _clear_state():
    qa_app.store.clear()
    qa_app._history.clear()
    qa_app._loaded_files.clear()
    qa_app.stores.clear()
    qa_app._histories.clear()
    qa_app._notebook_histories.clear()
    qa_app._loaded_files_by_user.clear()


@pytest.fixture
def nb_env(monkeypatch):
    """Fake Supabase + auth ENABLED, wired into app, notebooks
    and chat_sync — the same wiring as test_auth.py's auth_env."""
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.setattr("problem1_rag.notebooks._sb", sb)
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
    """Fake Supabase wired in, auth DISABLED (no env vars)."""
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.setattr("problem1_rag.notebooks._sb", sb)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    auth_client = httpx.Client(
        transport=httpx.MockTransport(fake.handler),
        base_url="https://fake.supabase.co")
    monkeypatch.setattr("problem1_rag.auth._client", auth_client)
    monkeypatch.setattr("problem1_rag.auth._cache", {})
    _clear_state()
    yield fake, sb
    _clear_state()


def _upload(headers, filename="notes.txt", text=LEAVE_TEXT):
    return client.post("/qa/upload", files=[
        ("files", (filename, text.encode(), "text/plain"))],
        headers=headers)


def _mk_notebook(headers, title="Physics"):
    r = client.post("/notebooks", headers=headers,
                    json={"title": title})
    assert r.status_code == 201, r.text
    return r.json()


def _add_doc(headers, nb_id, doc_id):
    return client.post(f"/notebooks/{nb_id}/documents",
                       headers=headers, json={"doc_id": doc_id})


def _ask(headers, question, notebook_id=None):
    body = {"question": question}
    if notebook_id is not None:
        body["notebook_id"] = notebook_id
    return client.post("/qa/ask", headers=headers, json=body)


# --- 1. CRUD -----------------------------------------------------------


def test_create_list_rename_delete_notebook(nb_env):
    _fake, _sb = nb_env
    r = client.get("/notebooks", headers=A)
    assert r.status_code == 200 and r.json() == {"notebooks": []}
    row = _mk_notebook(A, "Physics")
    assert row["title"] == "Physics" and row["doc_count"] == 0
    assert row["id"].startswith("nb-")
    r = client.get("/notebooks", headers=A)
    assert [n["title"] for n in r.json()["notebooks"]] == ["Physics"]
    r = client.patch(f"/notebooks/{row['id']}", headers=A,
                     json={"title": "Physics 101"})
    assert r.status_code == 200, r.text
    assert r.json()["title"] == "Physics 101"
    r = client.delete(f"/notebooks/{row['id']}", headers=A)
    assert r.status_code == 200, r.text
    assert r.json() == {"id": row["id"]}
    r = client.get("/notebooks", headers=A)
    assert r.json() == {"notebooks": []}


def test_create_notebook_title_validation(nb_env):
    _fake, _sb = nb_env
    for bad in ("", "   ", "x" * 201):
        r = client.post("/notebooks", headers=A,
                        json={"title": bad})
        assert r.status_code == 400, (bad[:10], r.text)
    r = client.patch("/notebooks/nb-9999", headers=A,
                     json={"title": ""})
    assert r.status_code == 400, r.text


def test_rename_delete_unknown_notebook_404(nb_env):
    _fake, _sb = nb_env
    r = client.patch("/notebooks/nb-9999", headers=A,
                     json={"title": "Nope"})
    assert r.status_code == 404, r.text
    r = client.delete("/notebooks/nb-9999", headers=A)
    assert r.status_code == 404, r.text
    r = client.get("/notebooks/nb-9999/documents", headers=A)
    assert r.status_code == 404, r.text


# --- 2. Ownership ------------------------------------------------------


def test_notebook_crud_is_user_scoped(nb_env):
    _fake, _sb = nb_env
    row = _mk_notebook(A, "Physics")
    nb_id = row["id"]
    # B's list is empty; A's notebook reads as absent to B.
    assert client.get("/notebooks", headers=B).json() == {"notebooks": []}
    r = client.patch(f"/notebooks/{nb_id}", headers=B,
                     json={"title": "Mine"})
    assert r.status_code == 404, r.text
    r = client.delete(f"/notebooks/{nb_id}", headers=B)
    assert r.status_code == 404, r.text
    r = client.get(f"/notebooks/{nb_id}/documents", headers=B)
    assert r.status_code == 404, r.text
    # B cannot add A's document to A's notebook.
    assert _upload(A, "notes.txt").status_code == 200
    r = _add_doc(B, nb_id, "notes.txt")
    assert r.status_code == 404, r.text
    # A's notebook is untouched.
    r = client.get("/notebooks", headers=A)
    assert [n["title"] for n in r.json()["notebooks"]] == ["Physics"]


# --- 3. Documents in a notebook ---------------------------------------


def test_add_remove_documents_and_doc_count(nb_env):
    _fake, _sb = nb_env
    assert _upload(A, "leave.txt", LEAVE_TEXT).status_code == 200
    assert _upload(A, "manual.txt", MANUAL_TEXT).status_code == 200
    row = _mk_notebook(A, "Study")
    nb_id = row["id"]
    r = _add_doc(A, nb_id, "leave.txt")
    assert r.status_code == 200 and r.json() == {"doc_id": "leave.txt"}
    r = _add_doc(A, nb_id, "manual.txt")
    assert r.status_code == 200, r.text
    r = client.get(f"/notebooks/{nb_id}/documents", headers=A)
    assert r.json() == {"documents": ["leave.txt", "manual.txt"]}
    r = client.get("/notebooks", headers=A)
    assert r.json()["notebooks"][0]["doc_count"] == 2
    # Duplicate -> 409, unknown doc -> 404.
    r = _add_doc(A, nb_id, "leave.txt")
    assert r.status_code == 409, r.text
    r = _add_doc(A, nb_id, "no-such.txt")
    assert r.status_code == 404, r.text
    # Remove -> doc_count drops; removing again -> 404.
    r = client.delete(f"/notebooks/{nb_id}/documents/manual.txt",
                      headers=A)
    assert r.status_code == 200, r.text
    assert r.json() == {"doc_id": "manual.txt"}
    r = client.get(f"/notebooks/{nb_id}/documents", headers=A)
    assert r.json() == {"documents": ["leave.txt"]}
    r = client.delete(f"/notebooks/{nb_id}/documents/manual.txt",
                      headers=A)
    assert r.status_code == 404, r.text


def test_cap_50_documents(nb_env):
    fake, _sb = nb_env
    row = _mk_notebook(A, "Full")
    nb_id = row["id"]
    # Seed 50 library documents straight into the fake (the cap
    # is a property of the RPC, not of the upload path).
    for i in range(50):
        fake.documents[("user-a", f"doc-{i:02d}.txt")] = {
            "user_id": "user-a", "doc_id": f"doc-{i:02d}.txt",
            "saved_name": f"00000000_doc-{i:02d}.txt",
            "original_name": f"doc-{i:02d}.txt", "mime": "text/plain",
            "size_bytes": 10, "chunk_count": 1,
            "created_at": "2026-12-05T00:00:00+00:00",
            "updated_at": "2026-12-05T00:00:00+00:00",
            "deleted_at": None}
    for i in range(50):
        r = _add_doc(A, nb_id, f"doc-{i:02d}.txt")
        assert r.status_code == 200, (i, r.text)
    fake.documents[("user-a", "doc-50.txt")] = {
        "user_id": "user-a", "doc_id": "doc-50.txt",
        "saved_name": "00000000_doc-50.txt",
        "original_name": "doc-50.txt", "mime": "text/plain",
        "size_bytes": 10, "chunk_count": 1,
        "created_at": "2026-12-05T00:00:00+00:00",
        "updated_at": "2026-12-05T00:00:00+00:00",
        "deleted_at": None}
    r = _add_doc(A, nb_id, "doc-50.txt")
    assert r.status_code == 400, r.text
    assert "50" in r.json()["detail"]


def test_delete_notebook_leaves_library_docs(nb_env):
    _fake, _sb = nb_env
    assert _upload(A, "leave.txt", LEAVE_TEXT).status_code == 200
    row = _mk_notebook(A, "Study")
    assert _add_doc(A, row["id"], "leave.txt").status_code == 200
    r = client.delete(f"/notebooks/{row['id']}", headers=A)
    assert r.status_code == 200, r.text
    # The library document survives and still answers.
    r = client.get("/qa/documents", headers=A)
    assert [d["doc_id"] for d in r.json()["documents"]] == ["leave.txt"]
    r = _ask(A, "How many days of annual leave do employees get?")
    assert r.status_code == 200 and not r.json()["abstained"], r.text


def test_delete_library_doc_removes_it_from_notebook(nb_env):
    _fake, _sb = nb_env
    assert _upload(A, "leave.txt", LEAVE_TEXT).status_code == 200
    row = _mk_notebook(A, "Study")
    assert _add_doc(A, row["id"], "leave.txt").status_code == 200
    r = client.delete("/qa/documents/leave.txt", headers=A)
    assert r.status_code == 200, r.text
    r = client.get(f"/notebooks/{row['id']}/documents", headers=A)
    assert r.json() == {"documents": []}


# --- 4. Notebook-scoped ask -------------------------------------------


def test_scoped_ask_answers_only_from_notebook_docs(nb_env):
    _fake, _sb = nb_env
    assert _upload(A, "leave.txt", LEAVE_TEXT).status_code == 200
    assert _upload(A, "cake.txt", CAKE_TEXT).status_code == 200
    row = _mk_notebook(A, "HR")
    nb_id = row["id"]
    assert _add_doc(A, nb_id, "leave.txt").status_code == 200
    # Answerable from the notebook's own doc — and only that doc.
    r = _ask(A, "How many days of annual leave do employees get?",
             notebook_id=nb_id)
    assert r.status_code == 200 and not r.json()["abstained"], r.text
    assert r.json()["notebook_id"] == nb_id
    assert [c["chunk_id"] for c in r.json()["citations"]] == ["leave.txt#c0"]
    # The cake doc is in the library but NOT in the notebook:
    # the same question abstains inside the notebook.
    r = _ask(A, "How many grams of sugar does the cake need?",
             notebook_id=nb_id)
    assert r.status_code == 200 and r.json()["abstained"], r.text
    assert r.json()["notebook_id"] == nb_id
    # ...while the whole-library ask answers it.
    r = _ask(A, "How many grams of sugar does the cake need?")
    assert r.status_code == 200 and not r.json()["abstained"], r.text
    assert r.json()["notebook_id"] is None
    assert [c["chunk_id"] for c in r.json()["citations"]][0] == "cake.txt#c0"


def test_scoped_ask_empty_notebook_400(nb_env):
    _fake, _sb = nb_env
    row = _mk_notebook(A, "Empty")
    r = _ask(A, "How many days of annual leave do employees get?",
             notebook_id=row["id"])
    assert r.status_code == 400, r.text
    assert r.json()["detail"] == "This notebook has no documents yet."


def test_scoped_ask_unknown_notebook_404(nb_env):
    _fake, _sb = nb_env
    r = _ask(A, "How many days of annual leave do employees get?",
             notebook_id="nb-9999")
    assert r.status_code == 404, r.text


def test_scoped_ask_cross_user_notebook_404(nb_env):
    _fake, _sb = nb_env
    assert _upload(A, "leave.txt", LEAVE_TEXT).status_code == 200
    row = _mk_notebook(A, "HR")
    assert _add_doc(A, row["id"], "leave.txt").status_code == 200
    r = _ask(B, "How many days of annual leave do employees get?",
             notebook_id=row["id"])
    assert r.status_code == 404, r.text


def test_follow_up_history_does_not_leak_between_scopes(nb_env):
    _fake, _sb = nb_env
    assert _upload(A, "leave.txt", LEAVE_TEXT).status_code == 200
    assert _upload(A, "manual.txt", MANUAL_TEXT).status_code == 200
    row = _mk_notebook(A, "Devices")
    nb_id = row["id"]
    assert _add_doc(A, nb_id, "manual.txt").status_code == 200
    # Library question, then notebook question.
    r = _ask(A, "How many days of annual leave do employees get?")
    assert r.status_code == 200 and not r.json()["abstained"], r.text
    r = _ask(A, "How many volts does the thermostat need?",
             notebook_id=nb_id)
    assert r.status_code == 200 and not r.json()["abstained"], r.text
    # Library follow-up rewrites from the LIBRARY history only.
    r = _ask(A, "and the second one?")
    assert r.status_code == 200, r.text
    rewritten = r.json().get("rewritten_question") or ""
    assert "annual leave" in rewritten
    assert "volts" not in rewritten
    # Notebook follow-up rewrites from the NOTEBOOK history only.
    r = _ask(A, "and the second one?", notebook_id=nb_id)
    assert r.status_code == 200, r.text
    rewritten = r.json().get("rewritten_question") or ""
    assert "volts" in rewritten
    assert "annual leave" not in rewritten


# --- 5. Retrieval doc_ids filter (unit) -------------------------------


def test_retrieve_doc_ids_filter():
    store = VectorStore()
    store.add("leave.txt#c0", "leave.txt", LEAVE_TEXT)
    store.add("cake.txt#c0", "cake.txt", CAKE_TEXT)
    # The best chunk for this question lives in cake.txt — a
    # filter that excludes it leaves nothing answerable.
    hits = retrieve(store, "How many grams of sugar does the cake need?",
                    doc_ids={"leave.txt"})
    assert hits == [] or all(
        h["combined_score"] < 0.12 for h in hits)
    # The same filter with the right doc answers.
    hits = retrieve(store, "How many grams of sugar does the cake need?",
                    doc_ids={"cake.txt"})
    assert hits and hits[0]["doc_id"] == "cake.txt"
    assert hits[0]["combined_score"] >= 0.12
    # No filter (the old behaviour) is unchanged.
    hits = retrieve(store, "How many grams of sugar does the cake need?")
    assert hits and hits[0]["doc_id"] == "cake.txt"


# --- 6. One-click actions ----------------------------------------------


@pytest.fixture
def llm_env(nb_env, monkeypatch):
    """nb_env + a fake LLM that records its prompts."""
    fake, sb = nb_env
    calls = []

    def fake_chat(messages, **kwargs):
        calls.append((messages, kwargs))
        return "generated text"

    monkeypatch.setattr(nb.llm, "available", lambda: True)
    monkeypatch.setattr(nb.llm, "chat", fake_chat)
    yield fake, sb, calls


def _seed_notebook(headers, doc="leave.txt", text=LEAVE_TEXT):
    assert _upload(headers, doc, text).status_code == 200
    row = _mk_notebook(headers, "Study")
    assert _add_doc(headers, row["id"], doc).status_code == 200
    return row["id"]


def test_summary_plan_quiz_generate(llm_env):
    _fake, _sb, calls = llm_env
    nb_id = _seed_notebook(A)
    for kind, system_words in (
            ("summary", "Summarize the documents below in English"),
            ("plan", "Build a study plan from the documents below in English"),
            ("quiz", "Write 10 quiz questions from the documents below in English")):
        r = client.post(f"/notebooks/{nb_id}/{kind}", headers=A,
                        json={"lang": "en"})
        assert r.status_code == 200, (kind, r.text)
        assert r.json() == {"kind": kind, "text": "generated text"}
        messages, kwargs = calls[-1]
        assert messages[0]["role"] == "system"
        assert system_words in messages[0]["content"]
        assert "Only use facts from the documents." in messages[0]["content"]
        assert LEAVE_TEXT in messages[1]["content"]
        assert kwargs["temperature"] == 0.0
        # Free reply length: notebook generation sends no cap.
        assert "max_tokens" not in kwargs


def test_actions_use_request_language(llm_env):
    _fake, _sb, calls = llm_env
    nb_id = _seed_notebook(A)
    r = client.post(f"/notebooks/{nb_id}/summary", headers=A,
                    json={"lang": "ar"})
    assert r.status_code == 200, r.text
    assert "in Arabic" in calls[-1][0][0]["content"]
    # Invalid lang falls back to English.
    r = client.post(f"/notebooks/{nb_id}/summary", headers=A,
                    json={"lang": "xx"})
    assert r.status_code == 200, r.text
    assert "in English" in calls[-1][0][0]["content"]


def test_actions_need_llm(nb_env, monkeypatch):
    _fake, _sb = nb_env
    nb_id = _seed_notebook(A)
    monkeypatch.setattr(nb.llm, "available", lambda: False)
    for kind in ("summary", "plan", "quiz"):
        r = client.post(f"/notebooks/{nb_id}/{kind}", headers=A,
                        json={"lang": "en"})
        assert r.status_code == 503, (kind, r.text)
        assert r.json()["detail"] == "No language model is configured."


def test_actions_truncation_note(llm_env):
    _fake, _sb, calls = llm_env
    nb_id = _seed_notebook(A, "long.txt", LONG_TEXT)
    r = client.post(f"/notebooks/{nb_id}/summary", headers=A,
                    json={"lang": "en"})
    assert r.status_code == 200, r.text
    user_prompt = calls[-1][0][1]["content"]
    assert "truncated excerpt" in user_prompt
    assert len(user_prompt) < 12000 + 600


def test_actions_empty_or_unknown_notebook(llm_env):
    _fake, _sb, calls = llm_env
    row = _mk_notebook(A, "Empty")
    r = client.post(f"/notebooks/{row['id']}/summary", headers=A,
                    json={"lang": "en"})
    assert r.status_code == 400, r.text
    assert r.json()["detail"] == "This notebook has no documents yet."
    assert calls == []
    r = client.post("/notebooks/nb-9999/summary", headers=A,
                    json={"lang": "en"})
    assert r.status_code == 404, r.text
    r = client.post(f"/notebooks/{row['id']}/summary", headers=B,
                    json={"lang": "en"})
    assert r.status_code == 404, r.text


# --- 7. Anonymous / unconfigured ---------------------------------------


def test_anonymous_notebooks(anon_env):
    _fake, _sb = anon_env
    r = client.get("/notebooks")
    assert r.status_code == 200 and r.json() == {"notebooks": []}
    r = client.post("/notebooks", json={"title": "Physics"})
    assert r.status_code == 503, r.text
    r = client.get("/notebooks/nb-0001/documents")
    assert r.status_code == 200 and r.json() == {"documents": []}
    r = client.post("/qa/ask", json={
        "question": "anything", "notebook_id": "nb-0001"})
    assert r.status_code == 400, r.text
    assert "Notebooks need an account" in r.json()["detail"]


# --- 8. Static SQL guard: the 75-fix-2 live bug ------------------------
# Live 2026-12-05 ~16:19 EET the Add button did nothing: the POST
# returned 502 "column reference \"user_id\" is ambiguous".
# add_notebook_document RETURNS TABLE (notebook_id, user_id,
# doc_id, added_at), so those names are OUT parameters in
# PL/pgSQL — a BARE column reference (user_id, notebook_id,
# doc_id) is ambiguous against them and the function fails on
# its FIRST CALL (CREATE OR REPLACE does not plan the body, and
# the FakeSupabase never runs real SQL, so no local test caught
# it). Every column reference in that function must be qualified
# with its table name.
import re as _re


def test_add_notebook_document_sql_has_no_bare_column_refs():
    sql = (Path(__file__).resolve().parents[2] / "migrations"
           / "supabase_schema_75.sql").read_text()
    start = sql.index("create or replace function "
                       "public.add_notebook_document(")
    end = sql.index("grant execute on function",
                    start)
    body = sql[start:end]
    # The qualified forms the fix uses.
    for needle in ("notebooks.user_id = p_user_id",
                   "documents.user_id = p_user_id",
                   "documents.doc_id = p_doc_id",
                   "notebook_documents.notebook_id = p_notebook_id",
                   "notebook_documents.doc_id = p_doc_id"):
        assert needle in body, needle
    # No BARE reference may remain: a column name not preceded
    # by a qualifier (word char or dot).
    for col in ("user_id", "notebook_id", "doc_id"):
        bare = _re.findall(r"(?<![\w.])" + col + r"\s*=\s*p_",
                           body)
        assert bare == [], (col, bare)


# --- 9. Quick-add links (decision 75-add) ---------------------------

PAGE_TEXT = "Example page text. " * 50
PAGE_URL = "https://example.com/article"


def _link_env(nb_env, monkeypatch):
    fake, _sb = nb_env
    monkeypatch.setattr(
        nb, "_fetch_link_content",
        lambda url, http_get=None, yt_api=None: (PAGE_TEXT, "page", None, None))
    return fake


def test_add_link_success(nb_env, monkeypatch):
    fake = _link_env(nb_env, monkeypatch)
    row = _mk_notebook(A, "Physics")
    r = client.post(f"/notebooks/{row['id']}/links",
                    headers=A, json={"url": PAGE_URL})
    assert r.status_code == 200, r.text
    doc_id = r.json()["doc_id"]
    assert doc_id == nb._link_doc_id(PAGE_URL)
    assert doc_id.startswith("link_example-com_")
    assert doc_id.endswith(".txt")
    assert r.json()["transcript_error"] is None
    # In the notebook...
    r = client.get(f"/notebooks/{row['id']}/documents", headers=A)
    assert r.json()["documents"] == [doc_id]
    # ...and a normal library document (first chunk carries
    # the Source line, so the origin is visible and citable).
    assert ("user-a", doc_id) in fake.documents
    first = [c for c in fake.chunks.values()
             if c["doc_id"] == doc_id and c["chunk_index"] == 0]
    assert len(first) == 1
    # The stored text starts with the Source line; chunking
    # collapses the newline to a space, so assert on the line
    # without it.
    assert first[0]["text"].startswith(f"Source: {PAGE_URL}")
    assert "Example page text." in first[0]["text"]
    r = client.get("/qa/documents", headers=A)
    assert doc_id in [d["doc_id"] for d in r.json()["documents"]]


def test_link_doc_id_is_deterministic():
    u = "https://docs.example.co.uk/a/b?x=1"
    assert nb._link_doc_id(u) == nb._link_doc_id(u)
    assert nb._link_doc_id(u) != nb._link_doc_id(u + "c")
    assert nb._link_doc_id(u).startswith("link_docs-example-co-uk_")


def test_fetch_link_text_caps_and_rejects_empty():
    long_page = "x" * 100000

    class Resp:
        text = long_page

        def raise_for_status(self):
            pass

    assert len(nb._fetch_link_text(
        "https://example.com", http_get=lambda *a, **k: Resp())) == 50000

    class EmptyResp:
        text = "   \n"

        def raise_for_status(self):
            pass

    with pytest.raises(ValueError):
        nb._fetch_link_text(
            "https://example.com", http_get=lambda *a, **k: EmptyResp())


def test_add_link_bad_urls(nb_env, monkeypatch):
    fake, _sb = nb_env

    def _no_fetch(url, http_get=None, yt_api=None):
        raise AssertionError("fetch must not run for a bad URL")

    monkeypatch.setattr(nb, "_fetch_link_content", _no_fetch)
    row = _mk_notebook(A, "Physics")
    for bad in ("ftp://example.com/a", "example.com", "",
                "https://", "x" * 2049):
        r = client.post(f"/notebooks/{row['id']}/links",
                        headers=A, json={"url": bad})
        assert r.status_code == 400, (bad, r.text)
    # Nothing was ingested or added.
    assert fake.documents == {}
    r = client.get(f"/notebooks/{row['id']}/documents", headers=A)
    assert r.json()["documents"] == []


def test_add_link_unknown_notebook(nb_env, monkeypatch):
    _link_env(nb_env, monkeypatch)
    r = client.post("/notebooks/nb-9999/links",
                    headers=A, json={"url": PAGE_URL})
    assert r.status_code == 404, r.text


def test_add_link_fetch_failure(nb_env, monkeypatch):
    fake, _sb = nb_env

    def _boom(url, http_get=None, yt_api=None):
        raise httpx.ConnectError(
            "fake down",
            request=httpx.Request("GET", "https://r.jina.ai/x"))

    monkeypatch.setattr(nb, "_fetch_link_content", _boom)
    row = _mk_notebook(A, "Physics")
    r = client.post(f"/notebooks/{row['id']}/links",
                    headers=A, json={"url": PAGE_URL})
    assert r.status_code == 502, r.text
    assert "Could not fetch" in r.json()["detail"]
    assert fake.documents == {}
    r = client.get(f"/notebooks/{row['id']}/documents", headers=A)
    assert r.json()["documents"] == []


def test_add_link_cross_user(nb_env, monkeypatch):
    _link_env(nb_env, monkeypatch)
    row = _mk_notebook(A, "Physics")
    r = client.post(f"/notebooks/{row['id']}/links",
                    headers=B, json={"url": PAGE_URL})
    assert r.status_code == 404, r.text


def test_add_link_duplicate(nb_env, monkeypatch):
    # Decision 79-part: a re-add REFRESHES instead of 409ing —
    # the same URL re-fetches and replaces the document.
    fake = _link_env(nb_env, monkeypatch)
    row = _mk_notebook(A, "Physics")
    r = client.post(f"/notebooks/{row['id']}/links",
                    headers=A, json={"url": PAGE_URL})
    assert r.status_code == 200, r.text
    assert r.json()["refreshed"] is False
    assert r.json()["source"] == "page"
    doc_id = r.json()["doc_id"]
    monkeypatch.setattr(
        nb, "_fetch_link_content",
        lambda url, http_get=None, yt_api=None: (
            "Updated page text.", "page", None, None))
    r = client.post(f"/notebooks/{row['id']}/links",
                    headers=A, json={"url": PAGE_URL})
    assert r.status_code == 200, r.text
    assert r.json()["doc_id"] == doc_id
    assert r.json()["refreshed"] is True
    r = client.get(f"/notebooks/{row['id']}/documents", headers=A)
    assert r.json()["documents"] == [doc_id]
    # The old content is gone, the new content is stored.
    texts = [c["text"] for c in fake.chunks.values()
             if c["doc_id"] == doc_id]
    assert texts and all("Updated page text." in t for t in texts)
    assert not any("Example page text." in t for t in texts)
    # Removing it from the notebook and re-adding the same link
    # still works (the document is already in the library; the
    # ingest upserts, it does not duplicate).
    r = client.delete(f"/notebooks/{row['id']}/documents/{doc_id}",
                      headers=A)
    assert r.status_code == 200, r.text
    r = client.post(f"/notebooks/{row['id']}/links",
                    headers=A, json={"url": PAGE_URL})
    assert r.status_code == 200, r.text
    assert r.json()["doc_id"] == doc_id
    assert r.json()["refreshed"] is False


def test_add_link_anonymous(anon_env):
    r = client.post("/notebooks/nb-0001/links",
                    json={"url": PAGE_URL})
    assert r.status_code == 503, r.text


# --- 10. Link extraction (decision 79-part) -------------------------
# YouTube transcript first (Arabic, then English, then any),
# Jina page fallback, refresh on re-add, library /qa/links.

YT_ID = "dQw4w9WgXcQ"
YT_URL = f"https://youtu.be/{YT_ID}"
YT_WATCH = f"https://www.youtube.com/watch?v={YT_ID}&t=30s"
TRANSCRIPT_BODY = "[00:00] Hello world.\n[00:05] Second line."


class _FakeSegment:
    def __init__(self, text, start):
        self.text = text
        self.start = start
        self.duration = 1.0


class _FakeTranscript:
    def __init__(self, language_code, is_generated, segments):
        self.language_code = language_code
        self.is_generated = is_generated
        self._segments = segments

    def fetch(self):
        return self._segments


class _FakeListing:
    """TranscriptList double: find_* raise NoTranscriptFound
    exactly like the real one when nothing matches."""

    def __init__(self, transcripts):
        self._t = transcripts

    def _raise(self, langs):
        from youtube_transcript_api import NoTranscriptFound
        raise NoTranscriptFound(YT_ID, langs, self)

    def find_transcript(self, langs):
        for t in self._t:
            if not t.is_generated and t.language_code in langs:
                return t
        self._raise(langs)

    def find_generated_transcript(self, langs):
        for t in self._t:
            if t.is_generated and t.language_code in langs:
                return t
        self._raise(langs)

    def __iter__(self):
        return iter(self._t)


class _FakeYTApi:
    def __init__(self, listing):
        self._listing = listing

    def list(self, video_id):
        return self._listing


def _segs(*texts):
    return [_FakeSegment(t, i * 5.0) for i, t in enumerate(texts)]


def test_youtube_video_id_forms():
    good = {
        YT_URL: YT_ID,
        YT_WATCH: YT_ID,
        f"https://www.youtube.com/shorts/{YT_ID}": YT_ID,
        f"https://youtube.com/live/{YT_ID}": YT_ID,
        f"https://www.youtube.com/embed/{YT_ID}": YT_ID,
        f"https://m.youtube.com/watch?v={YT_ID}": YT_ID,
        f"https://music.youtube.com/watch?v={YT_ID}": YT_ID,
    }
    for url, want in good.items():
        assert lk._youtube_video_id(url) == want, url
    for bad in ("https://example.com/watch?v=" + YT_ID,
                "https://www.youtube.com/watch",
                "https://www.youtube.com/watch?v=short",
                "https://youtu.be/short",
                "https://vimeo.com/12345678901",
                "not a url"):
        assert lk._youtube_video_id(bad) is None, bad


def test_fetch_youtube_transcript_prefers_arabic():
    # Decision 79-fix-4: both languages are stored when
    # both exist — Arabic first, then English, in one
    # document headed per language, language "ar+en".
    listing = _FakeListing([
        _FakeTranscript("en", False, _segs("English line.")),
        _FakeTranscript("ar", False, _segs("Arabic line.")),
        _FakeTranscript("ar", True, _segs("Auto Arabic.")),
    ])
    body, lang = lk._fetch_youtube_transcript(
        YT_ID, api=_FakeYTApi(listing))
    assert lang == "ar+en"
    assert body == ("Transcript (Arabic):\n[00:00] Arabic line.\n"
                    "Transcript (English):\n[00:00] English line.")


def test_fetch_youtube_transcript_english_fallback():
    listing = _FakeListing([
        _FakeTranscript("en", False, _segs("English line.")),
        _FakeTranscript("en", True, _segs("Auto English.")),
    ])
    body, lang = lk._fetch_youtube_transcript(
        YT_ID, api=_FakeYTApi(listing))
    assert lang == "en"
    assert "English line." in body


def test_fetch_youtube_transcript_any_language():
    listing = _FakeListing([
        _FakeTranscript("fr", False, _segs("Ligne francaise.")),
    ])
    body, lang = lk._fetch_youtube_transcript(
        YT_ID, api=_FakeYTApi(listing))
    assert lang == "fr"
    assert "Ligne francaise." in body
    # Generated-only listing is used too, not an error.
    listing = _FakeListing([
        _FakeTranscript("es", True, _segs("Linea espanola.")),
    ])
    body, lang = lk._fetch_youtube_transcript(
        YT_ID, api=_FakeYTApi(listing))
    assert lang == "es"


def test_fetch_youtube_transcript_none_available():
    with pytest.raises(lk.TranscriptUnavailable):
        lk._fetch_youtube_transcript(YT_ID, api=_FakeYTApi(_FakeListing([])))


def test_fetch_youtube_transcript_timestamp_markers():
    listing = _FakeListing([
        _FakeTranscript("en", False, _segs("First.", "Second.", "Third.")),
    ])
    body, _lang = lk._fetch_youtube_transcript(
        YT_ID, api=_FakeYTApi(listing))
    assert body.split("\n") == [
        "[00:00] First.", "[00:05] Second.", "[00:10] Third."]


def _stub_ytdlp_missing(monkeypatch):
    """Stub the yt-dlp fallback as "not installed" (decision
    79-fix-2): the content path then keeps the API error as
    the reason, and — critically — never runs the real yt-dlp
    against the network in tests. The 79-fix tests below stub
    only the API fetch, so without this the real yt-dlp
    would fire on every one of them."""
    monkeypatch.setattr(
        lk, "_fetch_youtube_transcript_ytdlp",
        lambda video_id, ytdlp_factory=None: (
            _ for _ in ()).throw(
                lk.TranscriptUnavailable(lk._YTDLP_NOT_INSTALLED)))


def test_fetch_link_content_youtube_falls_back_to_page(monkeypatch):
    monkeypatch.setattr(
        lk, "_fetch_youtube_transcript",
        lambda video_id, api=None: (_ for _ in ()).throw(
            lk.TranscriptUnavailable("no captions")))
    _stub_ytdlp_missing(monkeypatch)

    class Resp:
        text = "Video page text."

        def raise_for_status(self):
            pass

    body, source, lang, err = lk._fetch_link_content(
        YT_URL, http_get=lambda *a, **k: Resp())
    assert source == "page"
    assert lang is None
    assert body == "Video page text."
    # 79-fix: the fallback now carries WHY the transcript
    # failed (class + message), not just the page.
    assert err == "TranscriptUnavailable: no captions"


def test_fetch_link_content_youtube_error_falls_back_to_page(monkeypatch):
    # Even a non-transcript error inside the transcript fetch
    # must fall back to the page, never fail the whole add.
    monkeypatch.setattr(
        lk, "_fetch_youtube_transcript",
        lambda video_id, api=None: (_ for _ in ()).throw(
            RuntimeError("boom")))
    _stub_ytdlp_missing(monkeypatch)

    class Resp:
        text = "Video page text."

        def raise_for_status(self):
            pass

    body, source, lang, err = lk._fetch_link_content(
        YT_URL, http_get=lambda *a, **k: Resp())
    assert (body, source, lang) == ("Video page text.", "page", None)
    assert err == "RuntimeError: boom"


def test_fetch_link_content_youtube_error_carries_real_class(monkeypatch):
    # Decision 79-fix: each transcript failure class surfaces
    # by name, so the live check can tell an IP block
    # (YouTubeRequestFailed) from disabled captions
    # (TranscriptsDisabled) from no matching language
    # (NoTranscriptFound) from a plain bug (RuntimeError).
    from youtube_transcript_api import (
        NoTranscriptFound, TranscriptsDisabled, YouTubeRequestFailed)

    def _boom(kind):
        if kind == "disabled":
            return TranscriptsDisabled(YT_ID)
        if kind == "notfound":
            return NoTranscriptFound(YT_ID, ["ar", "en"],
                                     _FakeListing([]))
        if kind == "request":
            from requests.exceptions import HTTPError
            return YouTubeRequestFailed(
                YT_ID, HTTPError("403 Client Error: Forbidden"))
        return RuntimeError("boom")

    class Resp:
        text = "Video page text."

        def raise_for_status(self):
            pass

    for kind, cls in (("disabled", "TranscriptsDisabled"),
                      ("notfound", "NoTranscriptFound"),
                      ("request", "YouTubeRequestFailed"),
                      ("generic", "RuntimeError")):
        monkeypatch.setattr(
            lk, "_fetch_youtube_transcript",
            lambda video_id, api=None, k=kind: (
                _ for _ in ()).throw(_boom(k)))
        _stub_ytdlp_missing(monkeypatch)
        _body, source, _lang, err = lk._fetch_link_content(
            YT_URL, http_get=lambda *a, **k: Resp())
        assert source == "page"
        assert err.startswith(cls + ":"), (kind, err)


def test_fetch_link_content_youtube_error_unwraps_cause(monkeypatch):
    # The real _fetch_youtube_transcript wraps the library
    # failure in TranscriptUnavailable (from exc): the
    # reported class must be the ORIGINAL one, not the
    # wrapper.
    from requests.exceptions import HTTPError
    from youtube_transcript_api import YouTubeRequestFailed
    inner = YouTubeRequestFailed(YT_ID, HTTPError("403"))
    wrapped = lk.TranscriptUnavailable("request failed")
    wrapped.__cause__ = inner
    monkeypatch.setattr(
        lk, "_fetch_youtube_transcript",
        lambda video_id, api=None: (_ for _ in ()).throw(wrapped))
    _stub_ytdlp_missing(monkeypatch)

    class Resp:
        text = "Video page text."

        def raise_for_status(self):
            pass

    _body, source, _lang, err = lk._fetch_link_content(
        YT_URL, http_get=lambda *a, **k: Resp())
    assert source == "page"
    assert err.startswith("YouTubeRequestFailed:"), err


def test_fetch_link_content_youtube_error_truncated(monkeypatch):
    # A long provider message must not blow up the status
    # line: the reason is capped at 300 chars.
    monkeypatch.setattr(
        lk, "_fetch_youtube_transcript",
        lambda video_id, api=None: (_ for _ in ()).throw(
            RuntimeError("x" * 500)))
    _stub_ytdlp_missing(monkeypatch)

    class Resp:
        text = "Video page text."

        def raise_for_status(self):
            pass

    _body, _source, _lang, err = lk._fetch_link_content(
        YT_URL, http_get=lambda *a, **k: Resp())
    assert len(err) == lk.TRANSCRIPT_ERROR_MAX_CHARS == 300
    assert err.startswith("RuntimeError: ")


def test_fetch_link_content_website_goes_to_jina():
    class Resp:
        text = "Article text."

        def raise_for_status(self):
            pass

    body, source, lang, err = lk._fetch_link_content(
        PAGE_URL, http_get=lambda *a, **k: Resp())
    assert (body, source, lang) == ("Article text.", "page", None)
    # A non-YouTube link never had a transcript attempt.
    assert err is None


def _yt_env(nb_env, monkeypatch, content):
    fake, _sb = nb_env
    monkeypatch.setattr(
        nb, "_fetch_link_content",
        lambda url, http_get=None, yt_api=None: content)
    return fake


def test_add_youtube_link_transcript(nb_env, monkeypatch):
    fake = _yt_env(nb_env, monkeypatch,
                   (TRANSCRIPT_BODY, "transcript", "ar", None))
    row = _mk_notebook(A, "Physics")
    r = client.post(f"/notebooks/{row['id']}/links",
                    headers=A, json={"url": YT_URL})
    assert r.status_code == 200, r.text
    assert r.json()["source"] == "transcript"
    assert r.json()["language"] == "ar"
    assert r.json()["refreshed"] is False
    assert r.json()["transcript_error"] is None
    doc_id = r.json()["doc_id"]
    assert doc_id == nb._link_doc_id(YT_URL)
    first = [c for c in fake.chunks.values()
             if c["doc_id"] == doc_id and c["chunk_index"] == 0]
    assert len(first) == 1
    assert first[0]["text"].startswith(f"Source: {YT_URL}")
    assert "Video transcript (YouTube, language: ar)" in first[0]["text"]
    assert "[00:00] Hello world." in first[0]["text"]


def test_add_youtube_link_page_fallback(nb_env, monkeypatch):
    _yt_env(nb_env, monkeypatch, (PAGE_TEXT, "page", None,
                                  "YouTubeRequestFailed: 403 Client Error"))
    row = _mk_notebook(A, "Physics")
    r = client.post(f"/notebooks/{row['id']}/links",
                    headers=A, json={"url": YT_URL})
    assert r.status_code == 200, r.text
    assert r.json()["source"] == "page"
    assert r.json()["language"] is None
    assert r.json()["refreshed"] is False
    # 79-fix: the fallback response carries WHY there is no
    # transcript, so the client status can show it.
    assert r.json()["transcript_error"] == \
        "YouTubeRequestFailed: 403 Client Error"


def test_add_link_refresh_replaces_content(nb_env, monkeypatch):
    fake = _link_env(nb_env, monkeypatch)
    row = _mk_notebook(A, "Physics")
    r = client.post(f"/notebooks/{row['id']}/links",
                    headers=A, json={"url": PAGE_URL})
    assert r.status_code == 200, r.text
    doc_id = r.json()["doc_id"]
    # The fetch now returns different text: the re-add must
    # replace the document, not duplicate it.
    monkeypatch.setattr(
        nb, "_fetch_link_content",
        lambda url, http_get=None, yt_api=None: (
            "New version of the page.", "page", None, None))
    r = client.post(f"/notebooks/{row['id']}/links",
                    headers=A, json={"url": PAGE_URL})
    assert r.status_code == 200, r.text
    assert r.json()["refreshed"] is True
    r = client.get(f"/notebooks/{row['id']}/documents", headers=A)
    assert r.json()["documents"] == [doc_id]
    texts = [c["text"] for c in fake.chunks.values()
             if c["doc_id"] == doc_id]
    assert texts and all("New version of the page." in t for t in texts)


def test_add_link_refresh_upgrades_page_to_transcript(nb_env, monkeypatch):
    # The user's exact case: a YouTube link first ingested as
    # the description page, then re-added once transcripts
    # exist — the document upgrades in place.
    fake = _yt_env(nb_env, monkeypatch, (PAGE_TEXT, "page", None, None))
    row = _mk_notebook(A, "Physics")
    r = client.post(f"/notebooks/{row['id']}/links",
                    headers=A, json={"url": YT_URL})
    assert r.status_code == 200, r.text
    assert r.json()["source"] == "page"
    doc_id = r.json()["doc_id"]
    monkeypatch.setattr(
        nb, "_fetch_link_content",
        lambda url, http_get=None, yt_api=None: (
            TRANSCRIPT_BODY, "transcript", "en", None))
    r = client.post(f"/notebooks/{row['id']}/links",
                    headers=A, json={"url": YT_URL})
    assert r.status_code == 200, r.text
    assert r.json()["source"] == "transcript"
    assert r.json()["refreshed"] is True
    texts = [c["text"] for c in fake.chunks.values()
             if c["doc_id"] == doc_id]
    assert any("Video transcript (YouTube, language: en)" in t
               for t in texts)
    assert any("[00:00] Hello world." in t for t in texts)


def test_add_link_refresh_fetch_failure_keeps_old(nb_env, monkeypatch):
    fake = _link_env(nb_env, monkeypatch)
    row = _mk_notebook(A, "Physics")
    r = client.post(f"/notebooks/{row['id']}/links",
                    headers=A, json={"url": PAGE_URL})
    assert r.status_code == 200, r.text
    doc_id = r.json()["doc_id"]

    def _boom(url, http_get=None, yt_api=None):
        raise httpx.ConnectError(
            "fake down",
            request=httpx.Request("GET", "https://r.jina.ai/x"))

    monkeypatch.setattr(nb, "_fetch_link_content", _boom)
    r = client.post(f"/notebooks/{row['id']}/links",
                    headers=A, json={"url": PAGE_URL})
    assert r.status_code == 502, r.text
    texts = [c["text"] for c in fake.chunks.values()
             if c["doc_id"] == doc_id]
    assert texts and any("Example page text." in t for t in texts)


def test_add_link_refresh_cross_user(nb_env, monkeypatch):
    _link_env(nb_env, monkeypatch)
    row = _mk_notebook(A, "Physics")
    r = client.post(f"/notebooks/{row['id']}/links",
                    headers=A, json={"url": PAGE_URL})
    assert r.status_code == 200, r.text
    # B cannot refresh (or even see) A's notebook.
    r = client.post(f"/notebooks/{row['id']}/links",
                    headers=B, json={"url": PAGE_URL})
    assert r.status_code == 404, r.text
    # B adding the same URL to B's own notebook is independent.
    brow = _mk_notebook(B, "B Physics")
    r = client.post(f"/notebooks/{brow['id']}/links",
                    headers=B, json={"url": PAGE_URL})
    assert r.status_code == 200, r.text
    assert r.json()["refreshed"] is False


def _qa_link_env(nb_env, monkeypatch, content):
    fake, _sb = nb_env
    monkeypatch.setattr(
        qa_app, "_fetch_link_content",
        lambda url, http_get=None, yt_api=None: content)
    return fake


def test_library_link_success(nb_env, monkeypatch):
    fake = _qa_link_env(nb_env, monkeypatch, (PAGE_TEXT, "page", None, None))
    r = client.post("/qa/links", headers=A, json={"url": PAGE_URL})
    assert r.status_code == 200, r.text
    assert r.json()["source"] == "page"
    assert r.json()["refreshed"] is False
    doc_id = r.json()["doc_id"]
    assert doc_id == nb._link_doc_id(PAGE_URL)
    r = client.get("/qa/documents", headers=A)
    assert doc_id in [d["doc_id"] for d in r.json()["documents"]]
    assert ("user-a", doc_id) in fake.documents


def test_library_link_youtube_transcript(nb_env, monkeypatch):
    _qa_link_env(nb_env, monkeypatch,
                 (TRANSCRIPT_BODY, "transcript", "ar", None))
    r = client.post("/qa/links", headers=A, json={"url": YT_URL})
    assert r.status_code == 200, r.text
    assert r.json()["source"] == "transcript"
    assert r.json()["language"] == "ar"
    assert r.json()["transcript_error"] is None


def test_library_link_youtube_page_fallback(nb_env, monkeypatch):
    # 79-fix: the library route carries the transcript
    # failure reason too, not just the notebook route.
    _qa_link_env(nb_env, monkeypatch,
                 (PAGE_TEXT, "page", None,
                  "TranscriptsDisabled: captions are disabled"))
    r = client.post("/qa/links", headers=A, json={"url": YT_URL})
    assert r.status_code == 200, r.text
    assert r.json()["source"] == "page"
    assert r.json()["transcript_error"] == \
        "TranscriptsDisabled: captions are disabled"


def test_library_link_refresh(nb_env, monkeypatch):
    fake = _qa_link_env(nb_env, monkeypatch, (PAGE_TEXT, "page", None, None))
    r = client.post("/qa/links", headers=A, json={"url": PAGE_URL})
    assert r.status_code == 200, r.text
    doc_id = r.json()["doc_id"]
    monkeypatch.setattr(
        qa_app, "_fetch_link_content",
        lambda url, http_get=None, yt_api=None: (
            "New version of the page.", "page", None, None))
    r = client.post("/qa/links", headers=A, json={"url": PAGE_URL})
    assert r.status_code == 200, r.text
    assert r.json()["refreshed"] is True
    r = client.get("/qa/documents", headers=A)
    ids = [d["doc_id"] for d in r.json()["documents"]]
    assert ids.count(doc_id) == 1
    texts = [c["text"] for c in fake.chunks.values()
             if c["doc_id"] == doc_id]
    assert texts and all("New version of the page." in t for t in texts)


def test_library_link_bad_url(nb_env, monkeypatch):
    fake = _qa_link_env(nb_env, monkeypatch, (PAGE_TEXT, "page", None, None))
    for bad in ("ftp://example.com/a", "example.com", ""):
        r = client.post("/qa/links", headers=A, json={"url": bad})
        assert r.status_code == 400, (bad, r.text)
    assert fake.documents == {}


def test_library_link_fetch_failure(nb_env, monkeypatch):
    fake = _qa_link_env(nb_env, monkeypatch, (PAGE_TEXT, "page", None, None))

    def _boom(url, http_get=None, yt_api=None):
        raise httpx.ConnectError(
            "fake down",
            request=httpx.Request("GET", "https://r.jina.ai/x"))

    monkeypatch.setattr(qa_app, "_fetch_link_content", _boom)
    r = client.post("/qa/links", headers=A, json={"url": PAGE_URL})
    assert r.status_code == 502, r.text
    assert fake.documents == {}


def test_library_link_cross_user(nb_env, monkeypatch):
    _qa_link_env(nb_env, monkeypatch, (PAGE_TEXT, "page", None, None))
    r = client.post("/qa/links", headers=A, json={"url": PAGE_URL})
    assert r.status_code == 200, r.text
    doc_id = r.json()["doc_id"]
    r = client.get("/qa/documents", headers=B)
    assert doc_id not in [d["doc_id"] for d in r.json()["documents"]]


def test_library_link_anonymous(anon_env, monkeypatch):
    monkeypatch.setattr(
        qa_app, "_fetch_link_content",
        lambda url, http_get=None, yt_api=None: (PAGE_TEXT, "page", None, None))
    r = client.post("/qa/links", json={"url": PAGE_URL})
    assert r.status_code == 200, r.text
    assert r.json()["source"] == "page"
    r = client.get("/qa/documents")
    assert r.json()["documents"], r.text


# --- 11. yt-dlp transcript fallback (decision 79-fix-2) ---------
# youtube-transcript-api is IP-blocked from Vercel's shared
# egress IPs (live RequestBlocked on a captioned TED talk),
# so yt-dlp — android player client first — is tried when
# the API fails. All fakes: no network, no real yt-dlp run.

_VTT_EN = """WEBVTT
Kind: captions
Language: en

00:00:00.500 --> 00:00:03.000
Hello, and welcome.

00:00:03.500 --> 00:00:06.000 align:start position:0%
This is the <c.colorE5E5E5>second</c> line
with a continuation.

NOTE a comment block
still a comment

00:01:05.000 --> 00:01:08.000
Third line &amp; more.

00:01:08.000 --> 00:01:10.000
Third line &amp; more.
"""

_VTT_AR = """WEBVTT

00:00:00.000 --> 00:00:02.000
مرحبا بالجميع.
"""

_VTT_FR = """WEBVTT

00:00:00.000 --> 00:00:02.000
Bonjour a tous.
"""


class _FakeDownloadError(Exception):
    """Stands in for yt_dlp.utils.DownloadError in fakes."""


class _FakeYoutubeDL:
    """Fake yt_dlp.YoutubeDL: writes VTT files for the
    requested subtitle language into the outtmpl dir."""

    def __init__(self, opts, subs=None, error=None):
        self._opts = opts
        self._subs = subs or {}
        self._error = error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_info(self, url, download=False):
        if self._error is not None:
            raise self._error
        if not download:
            return {"id": YT_ID}
        tmpdir = os.path.dirname(self._opts.get("outtmpl", ""))
        for lang in self._opts.get("subtitleslangs", []):
            if lang == ".*":
                wanted = list(self._subs)
            else:
                wanted = [lang] if lang in self._subs else []
            for want in wanted:
                path = os.path.join(tmpdir, f"{YT_ID}.{want}.vtt")
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(self._subs[want])
        return {"id": YT_ID}


def test_parse_vtt_markers_tags_and_duplicates():
    # Header, cue settings, inline tags, entities, NOTE
    # blocks and the repeated auto-caption line are all
    # handled; only [mm:ss]-marked content lines survive.
    assert lk._parse_vtt(_VTT_EN) == [
        "[00:00] Hello, and welcome.",
        "[00:03] This is the second line with a continuation.",
        "[01:05] Third line & more.",
    ]


def test_parse_vtt_cue_ids_and_hours():
    vtt = ("WEBVTT\n\n"
           "abc123\n"
           "00:00:01.000 --> 00:00:02.000\n"
           "Identified cue.\n\n"
           "01:02:03.000 --> 01:02:05.000\n"
           "An hour in.\n")
    assert lk._parse_vtt(vtt) == [
        "[00:01] Identified cue.", "[62:03] An hour in."]


def test_fetch_ytdlp_transcript_prefers_arabic():
    # Decision 79-fix-4: both languages are stored when
    # both exist — the Arabic round and the English round
    # each write their VTT, and both sections are kept.
    factory = lambda opts: _FakeYoutubeDL(
        opts, subs={"en": _VTT_EN, "ar": _VTT_AR})
    body, lang = lk._fetch_youtube_transcript_ytdlp(
        YT_ID, ytdlp_factory=factory)
    assert lang == "ar+en"
    assert body == ("Transcript (Arabic):\n[00:00] مرحبا بالجميع.\n"
                    "Transcript (English):\n"
                    "[00:00] Hello, and welcome.\n"
                    "[00:03] This is the second line with a "
                    "continuation.\n"
                    "[01:05] Third line & more.")


def test_fetch_ytdlp_transcript_rounds_and_options():
    # Only English exists: the Arabic round writes nothing,
    # the English round succeeds — and the options prove the
    # design (android client first, subtitles only, /tmp).
    seen = []

    def factory(opts):
        seen.append(opts)
        return _FakeYoutubeDL(opts, subs={"en": _VTT_EN})

    body, lang = lk._fetch_youtube_transcript_ytdlp(
        YT_ID, ytdlp_factory=factory)
    assert lang == "en"
    assert body.startswith("[00:00] Hello, and welcome.")
    assert [o["subtitleslangs"] for o in seen] == [["ar"], ["en"]]
    opts = seen[-1]
    assert opts["skip_download"] is True
    assert opts["writesubtitles"] is True
    assert opts["writeautomaticsub"] is True
    assert opts["subtitlesformat"] == "vtt/best"
    assert opts["quiet"] is True and opts["no_warnings"] is True
    assert opts["extractor_args"]["youtube"]["player_client"] == [
        "android", "web"]
    assert opts["outtmpl"].startswith(tempfile.gettempdir())


def test_fetch_ytdlp_transcript_any_language():
    # Neither Arabic nor English: the '.*' round takes
    # whatever track exists.
    factory = lambda opts: _FakeYoutubeDL(opts, subs={"fr": _VTT_FR})
    body, lang = lk._fetch_youtube_transcript_ytdlp(
        YT_ID, ytdlp_factory=factory)
    assert lang == "fr"
    assert body == "[00:00] Bonjour a tous."


def test_fetch_ytdlp_transcript_no_subs():
    factory = lambda opts: _FakeYoutubeDL(opts, subs={})
    with pytest.raises(lk.TranscriptUnavailable):
        lk._fetch_youtube_transcript_ytdlp(YT_ID, ytdlp_factory=factory)


def test_fetch_ytdlp_transcript_error_wraps_cause():
    factory = lambda opts: _FakeYoutubeDL(
        opts, error=_FakeDownloadError("HTTP Error 403: Forbidden"))
    with pytest.raises(lk.TranscriptUnavailable) as excinfo:
        lk._fetch_youtube_transcript_ytdlp(YT_ID, ytdlp_factory=factory)
    assert isinstance(excinfo.value.__cause__, _FakeDownloadError)


def test_fetch_ytdlp_temp_dir_cleaned_up(monkeypatch):
    created = []
    real_mkdtemp = tempfile.mkdtemp

    def spy_mkdtemp(*args, **kwargs):
        path = real_mkdtemp(*args, **kwargs)
        created.append(path)
        return path

    monkeypatch.setattr(tempfile, "mkdtemp", spy_mkdtemp)
    factory = lambda opts: _FakeYoutubeDL(opts, subs={"en": _VTT_EN})
    lk._fetch_youtube_transcript_ytdlp(YT_ID, ytdlp_factory=factory)
    assert created
    assert all(not os.path.exists(path) for path in created)


def test_fetch_link_content_api_fails_then_ytdlp_succeeds(monkeypatch):
    # The API is blocked, yt-dlp saves the transcript: the
    # add is a transcript, not a page fallback.
    monkeypatch.setattr(
        lk, "_fetch_youtube_transcript",
        lambda video_id, api=None: (_ for _ in ()).throw(
            lk.TranscriptUnavailable("blocked")))
    factory = lambda opts: _FakeYoutubeDL(opts, subs={"en": _VTT_EN})
    body, source, lang, err = lk._fetch_link_content(
        YT_URL, ytdlp_factory=factory)
    assert (source, lang, err) == ("transcript", "en", None)
    assert body.startswith("[00:00] Hello, and welcome.")


def test_fetch_link_content_both_fail_carries_ytdlp_error(monkeypatch):
    # Both transcript sources failed: the page fallback
    # carries the yt-dlp reason (the last attempt), with
    # the real class unwrapped.
    monkeypatch.setattr(
        lk, "_fetch_youtube_transcript",
        lambda video_id, api=None: (_ for _ in ()).throw(
            lk.TranscriptUnavailable("api blocked")))
    inner = _FakeDownloadError("HTTP Error 403: Forbidden")
    wrapped = lk.TranscriptUnavailable("yt-dlp failed")
    wrapped.__cause__ = inner
    monkeypatch.setattr(
        lk, "_fetch_youtube_transcript_ytdlp",
        lambda video_id, ytdlp_factory=None: (
            _ for _ in ()).throw(wrapped))

    class Resp:
        text = "Video page text."

        def raise_for_status(self):
            pass

    body, source, lang, err = lk._fetch_link_content(
        YT_URL, http_get=lambda *a, **k: Resp())
    assert (body, source, lang) == ("Video page text.", "page", None)
    assert err == "_FakeDownloadError: HTTP Error 403: Forbidden"


def test_fetch_link_content_api_succeeds_never_calls_ytdlp(monkeypatch):
    # The fast path still wins: yt-dlp must not run when
    # the API works.
    monkeypatch.setattr(
        lk, "_fetch_youtube_transcript",
        lambda video_id, api=None: ("[00:00] API line.", "en"))

    def _boom(video_id, ytdlp_factory=None):
        raise AssertionError("yt-dlp must not run when the API works")

    monkeypatch.setattr(lk, "_fetch_youtube_transcript_ytdlp", _boom)
    body, source, lang, err = lk._fetch_link_content(YT_URL)
    assert (body, source, lang, err) == (
        "[00:00] API line.", "transcript", "en", None)


def test_truncate_at_word():
    assert lk._truncate_at_word("short") == "short"
    assert lk._truncate_at_word("x" * 300) == "x" * 300
    # A long message with spaces: cut at a word boundary,
    # never mid-word, with the ellipsis marker.
    long_msg = "RuntimeError: " + " ".join(["word"] * 100)
    err = lk._truncate_at_word(long_msg)
    assert len(err) <= lk.TRANSCRIPT_ERROR_MAX_CHARS == 300
    assert err.endswith("…")
    assert err[:-1].endswith("word")
    assert "…" not in err[:-1]
    # One long word: cut at the limit, not collapsed to
    # the class name.
    one_word = "RuntimeError: " + "x" * 500
    err = lk._truncate_at_word(one_word)
    assert len(err) == 300
    assert err.startswith("RuntimeError: ")
    assert err.endswith("…")


def test_fetch_link_content_error_truncated_at_word(monkeypatch):
    # Decision 79-fix-2: the 300-char cut left
    # "...blocked b)" — the reason now ends at a word
    # boundary instead.
    monkeypatch.setattr(
        lk, "_fetch_youtube_transcript",
        lambda video_id, api=None: (_ for _ in ()).throw(
            lk.TranscriptUnavailable("api blocked")))
    long_reason = " ".join(["blocked"] * 60)
    wrapped = lk.TranscriptUnavailable("yt-dlp failed")
    wrapped.__cause__ = RuntimeError(long_reason)
    monkeypatch.setattr(
        lk, "_fetch_youtube_transcript_ytdlp",
        lambda video_id, ytdlp_factory=None: (
            _ for _ in ()).throw(wrapped))

    class Resp:
        text = "Video page text."

        def raise_for_status(self):
            pass

    _body, source, _lang, err = lk._fetch_link_content(
        YT_URL, http_get=lambda *a, **k: Resp())
    assert source == "page"
    assert err.startswith("RuntimeError: ")
    assert len(err) <= 300
    assert err.endswith("…")
    assert err[:-1].endswith("blocked")


# --- 12. Supadata transcript source (decision 79-fix-3) ----------
# youtube-transcript-api is IP-blocked from Vercel and yt-dlp
# is bot-walled there, so a keyed Supadata call is tried FIRST
# when SUPADATA_API_KEY is set. All fakes: no network, a fake
# key only ("test-key" — never a real one).

_SUPADATA_URL = "https://api.supadata.ai/v1/transcript"

_SUPADATA_CONTENT = {
    "lang": "ar",
    "content": [
        {"text": "Hello world.", "offset": 0, "duration": 1000,
         "lang": "ar"},
        {"text": "Second line.", "offset": 18800, "duration": 1000,
         "lang": "ar"},
        {"text": "   ", "offset": 25000, "duration": 500, "lang": "ar"},
        {"text": "Third line.", "offset": 3723000, "duration": 1000,
         "lang": "ar"},
    ],
}


class _FakeSupadataClient:
    """Fake httpx client for Supadata: canned responses per
    requested language, recording every call (url, params,
    headers, timeout) so the tests can prove the request
    shape — including that the key travels only in the
    x-api-key header."""

    def __init__(self, by_lang, status_by_lang=None):
        # by_lang: {"ar": payload, "en": payload, None:
        # payload} — or an Exception, raised by .json().
        self._by_lang = by_lang
        self._status_by_lang = status_by_lang or {}
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": dict(params or {}),
                           "headers": dict(headers or {}),
                           "timeout": timeout})
        lang = (params or {}).get("lang", None)
        status = self._status_by_lang.get(lang, 200)
        if status != 200:
            request = httpx.Request("GET", url)
            response = httpx.Response(status, request=request)
            raise httpx.HTTPStatusError(
                f"Client error '{status}' for url '{url}'",
                request=request, response=response)
        payload = self._by_lang.get(lang)

        class Resp:
            def raise_for_status(self):
                pass

            def json(self):
                if isinstance(payload, Exception):
                    raise payload
                return payload

        return Resp()


def test_fetch_supadata_transcript_arabic():
    fake = _FakeSupadataClient({"ar": _SUPADATA_CONTENT})
    body, lang = lk._fetch_youtube_transcript_supadata(
        YT_ID, YT_URL, "test-key", http_client=fake)
    assert lang == "ar"
    # Offsets are milliseconds: 18800 -> [00:18], 3723000 ->
    # [62:03]; the whitespace-only segment is skipped.
    assert body == ("[00:00] Hello world.\n[00:18] Second line.\n"
                    "[62:03] Third line.")
    # Decision 79-fix-4: Arabic succeeding no longer ends
    # the fetch — English is still attempted (the fake has
    # no English payload, so its round is malformed and is
    # tolerated because Arabic is already stored).
    assert len(fake.calls) == 2
    assert [c["params"].get("lang") for c in fake.calls] == [
        "ar", "en"]
    call = fake.calls[0]
    assert call["url"] == _SUPADATA_URL
    assert call["params"] == {"url": YT_URL, "lang": "ar"}
    assert call["headers"] == {"x-api-key": "test-key"}
    assert call["timeout"] == 30.0
    # The key travels only in the header — never in the URL
    # or the query params.
    assert "test-key" not in str(call["params"])


def test_fetch_supadata_transcript_english_fallback():
    # No Arabic transcript (404): English is tried next.
    fake = _FakeSupadataClient(
        {"en": {"lang": "en", "content": [
            {"text": "Hello world.", "offset": 0, "duration": 1000,
             "lang": "en"}]}},
        status_by_lang={"ar": 404})
    body, lang = lk._fetch_youtube_transcript_supadata(
        YT_ID, YT_URL, "test-key", http_client=fake)
    assert (lang, body) == ("en", "[00:00] Hello world.")
    assert [c["params"].get("lang") for c in fake.calls] == ["ar", "en"]


def test_fetch_supadata_transcript_default_language():
    # Neither Arabic nor English: the lang param is omitted
    # and the service default is used (here French).
    fake = _FakeSupadataClient(
        {None: {"lang": "fr", "content": [
            {"text": "Bonjour.", "offset": 5000, "duration": 1000,
             "lang": "fr"}]}},
        status_by_lang={"ar": 404, "en": 404})
    body, lang = lk._fetch_youtube_transcript_supadata(
        YT_ID, YT_URL, "test-key", http_client=fake)
    assert (lang, body) == ("fr", "[00:05] Bonjour.")
    assert "lang" not in fake.calls[-1]["params"]
    assert [c["params"].get("lang") for c in fake.calls] == [
        "ar", "en", None]


@pytest.mark.parametrize("status", [401, 402, 429, 500])
def test_fetch_supadata_transcript_http_error_raises(status):
    # Auth / credits / rate-limit / server errors are not
    # language problems: no next round, raise at once — and
    # the key never appears in the raised message.
    fake = _FakeSupadataClient({}, status_by_lang={"ar": status})
    with pytest.raises(lk.TranscriptUnavailable) as excinfo:
        lk._fetch_youtube_transcript_supadata(
            YT_ID, YT_URL, "test-key", http_client=fake)
    assert "test-key" not in str(excinfo.value)
    assert len(fake.calls) == 1


def test_fetch_supadata_transcript_empty_content_raises():
    # Empty content in every round: no transcript at all.
    fake = _FakeSupadataClient(
        {"ar": {"lang": "ar", "content": []},
         "en": {"lang": "en", "content": []},
         None: {"lang": "en", "content": []}})
    with pytest.raises(lk.TranscriptUnavailable):
        lk._fetch_youtube_transcript_supadata(
            YT_ID, YT_URL, "test-key", http_client=fake)
    assert len(fake.calls) == 3


def test_fetch_supadata_transcript_malformed_json_raises():
    fake = _FakeSupadataClient(
        {"ar": ValueError("No JSON object could be decoded")})
    with pytest.raises(lk.TranscriptUnavailable):
        lk._fetch_youtube_transcript_supadata(
            YT_ID, YT_URL, "test-key", http_client=fake)


def test_fetch_supadata_transcript_malformed_body_raises():
    fake = _FakeSupadataClient(
        {"ar": {"lang": "ar", "content": "not-a-list"}})
    with pytest.raises(lk.TranscriptUnavailable):
        lk._fetch_youtube_transcript_supadata(
            YT_ID, YT_URL, "test-key", http_client=fake)


def test_fetch_link_content_supadata_first_when_key_set(monkeypatch):
    # Key set: Supadata runs FIRST and the blocked API and
    # yt-dlp are never called.
    monkeypatch.setenv("SUPADATA_API_KEY", "test-key")
    monkeypatch.setattr(
        lk, "_fetch_youtube_transcript",
        lambda video_id, api=None: (_ for _ in ()).throw(
            AssertionError("API must not run when Supadata works")))
    monkeypatch.setattr(
        lk, "_fetch_youtube_transcript_ytdlp",
        lambda video_id, ytdlp_factory=None: (_ for _ in ()).throw(
            AssertionError(
                "yt-dlp must not run when Supadata works")))
    body, source, lang, err = lk._fetch_link_content(
        YT_URL,
        supadata_http_client=_FakeSupadataClient(
            {"ar": _SUPADATA_CONTENT}))
    assert (source, lang, err) == ("transcript", "ar", None)
    assert body.startswith("[00:00] Hello world.")


def test_fetch_link_content_supadata_fails_then_api_succeeds(monkeypatch):
    # Supadata 401 (bad key): the chain continues to the API,
    # which succeeds — the add is a transcript, no error.
    monkeypatch.setenv("SUPADATA_API_KEY", "test-key")
    fake = _FakeSupadataClient({}, status_by_lang={"ar": 401})
    monkeypatch.setattr(
        lk, "_fetch_youtube_transcript",
        lambda video_id, api=None: ("[00:00] API line.", "en"))
    monkeypatch.setattr(
        lk, "_fetch_youtube_transcript_ytdlp",
        lambda video_id, ytdlp_factory=None: (_ for _ in ()).throw(
            AssertionError("yt-dlp must not run when the API works")))
    body, source, lang, err = lk._fetch_link_content(
        YT_URL, supadata_http_client=fake)
    assert (body, source, lang, err) == (
        "[00:00] API line.", "transcript", "en", None)


def test_fetch_link_content_no_key_skips_supadata(monkeypatch):
    # No key: Supadata is never called — the API path runs
    # exactly as before.
    monkeypatch.delenv("SUPADATA_API_KEY", raising=False)

    def _boom(video_id, url, api_key, http_client=None):
        raise AssertionError("Supadata must not run without a key")

    monkeypatch.setattr(lk, "_fetch_youtube_transcript_supadata", _boom)
    monkeypatch.setattr(
        lk, "_fetch_youtube_transcript",
        lambda video_id, api=None: ("[00:00] API line.", "en"))
    body, source, lang, err = lk._fetch_link_content(YT_URL)
    assert (body, source, lang, err) == (
        "[00:00] API line.", "transcript", "en", None)


def test_fetch_link_content_supadata_key_never_leaks(monkeypatch, caplog):
    # Every transcript source fails: the fallback reason and
    # the logs must never contain the key. The reported
    # reason is the LAST failure (yt-dlp), per the existing
    # shape.
    monkeypatch.setenv("SUPADATA_API_KEY", "test-key")
    fake = _FakeSupadataClient({}, status_by_lang={"ar": 401})
    monkeypatch.setattr(
        lk, "_fetch_youtube_transcript",
        lambda video_id, api=None: (_ for _ in ()).throw(
            lk.TranscriptUnavailable("api blocked")))
    monkeypatch.setattr(
        lk, "_fetch_youtube_transcript_ytdlp",
        lambda video_id, ytdlp_factory=None: (_ for _ in ()).throw(
            lk.TranscriptUnavailable("ytdlp blocked")))

    class Resp:
        text = "Video page text."

        def raise_for_status(self):
            pass

    with caplog.at_level("WARNING", logger="aspirant"):
        body, source, lang, err = lk._fetch_link_content(
            YT_URL, http_get=lambda *a, **k: Resp(),
            supadata_http_client=fake)
    assert (body, source, lang) == ("Video page text.", "page", None)
    assert err == "TranscriptUnavailable: ytdlp blocked"
    assert "test-key" not in err
    assert "test-key" not in caplog.text

# --- 13. Both languages stored (decision 79-fix-4) -------------
# Live 2026-12-05 ~23:10–23:14 EET the Supadata fetch worked
# ("تمت إضافة تفريغ الفيديو", 10 chunks) but an English
# question about the captioned TED talk abstained twice —
# notebook and library-wide (best scores 0.063 / 0.117). A
# 20-minute talk full of "creativity" and "schools" cannot
# score 0.06 against its own English transcript: the stored
# transcript was Arabic-only (first-match-wins ar round +
# TED's Arabic subtitles), and token retrieval cannot match
# English questions to Arabic text. So every transcript
# source now collects Arabic AND English when both exist,
# in one document headed per language. All fakes: no
# network, a fake key only ("test-key" — never a real one).


def _supadata_payload(lang, *texts):
    return {"lang": lang, "content": [
        {"text": t, "offset": i * 5000, "duration": 1000,
         "lang": lang}
        for i, t in enumerate(texts)]}


def test_combine_transcript_sections_single_and_both():
    # One section: unchanged body and code, cap included.
    body, lang = lk._combine_transcript_sections(
        [("short body", "fr")])
    assert (body, lang) == ("short body", "fr")
    # Two sections: headed per language, language "ar+en".
    body, lang = lk._combine_transcript_sections(
        [("[00:00] Arabic line.", "ar"),
         ("[00:00] English line.", "en")])
    assert lang == "ar+en"
    assert body == ("Transcript (Arabic):\n[00:00] Arabic line.\n"
                    "Transcript (English):\n[00:00] English line.")
    # Header helper names both languages in the stored doc.
    assert lk._transcript_header("ar") == (
        "Video transcript (YouTube, language: ar)\n")
    assert lk._transcript_header("en") == (
        "Video transcript (YouTube, language: en)\n")
    assert lk._transcript_header("ar+en") == (
        "Video transcript (YouTube, languages: ar, en)\n")


def test_combine_transcript_sections_cap_split():
    # A long Arabic section is capped at half the budget and
    # cannot erase the English section.
    long_ar = "[00:00] " + "x" * 60000
    body, lang = lk._combine_transcript_sections(
        [(long_ar, "ar"), ("[00:00] English line.", "en")])
    assert lang == "ar+en"
    ar_part, en_part = body.split("Transcript (English):")
    # The Arabic section itself is capped at half the budget
    # (the extra char is the "\n" joining the two sections).
    assert len(ar_part) - len("Transcript (Arabic):\n") - 1 == \
        lk.MAX_LINK_TEXT_CHARS // 2
    assert en_part.strip() == "[00:00] English line."
    assert len(body) <= lk.MAX_LINK_TEXT_CHARS + len(
        "Transcript (Arabic):\nTranscript (English):\n")


def test_fetch_supadata_transcript_both_languages():
    # Both rounds succeed: one document, two headed
    # sections, language "ar+en" — and no default round.
    # (Supadata cost: 2 credits for this video, 1 per call.)
    fake = _FakeSupadataClient({
        "ar": _supadata_payload("ar", "Arabic line."),
        "en": _supadata_payload("en", "English line."),
    })
    body, lang = lk._fetch_youtube_transcript_supadata(
        YT_ID, YT_URL, "test-key", http_client=fake)
    assert lang == "ar+en"
    assert body == ("Transcript (Arabic):\n[00:00] Arabic line.\n"
                    "Transcript (English):\n[00:00] English line.")
    assert [c["params"].get("lang") for c in fake.calls] == [
        "ar", "en"]


def test_fetch_supadata_transcript_only_english():
    # No Arabic (404): English alone, single section —
    # the old behavior, unchanged.
    fake = _FakeSupadataClient(
        {"en": _supadata_payload("en", "English line.")},
        status_by_lang={"ar": 404})
    body, lang = lk._fetch_youtube_transcript_supadata(
        YT_ID, YT_URL, "test-key", http_client=fake)
    assert (lang, body) == ("en", "[00:00] English line.")
    assert [c["params"].get("lang") for c in fake.calls] == [
        "ar", "en"]


def test_fetch_supadata_transcript_second_round_error_tolerated():
    # Arabic stored, then the English round fails hard
    # (429): the Arabic transcript is still returned —
    # a partial transcript beats no transcript.
    fake = _FakeSupadataClient(
        {"ar": _supadata_payload("ar", "Arabic line.")},
        status_by_lang={"en": 429})
    body, lang = lk._fetch_youtube_transcript_supadata(
        YT_ID, YT_URL, "test-key", http_client=fake)
    assert (lang, body) == ("ar", "[00:00] Arabic line.")


def test_fetch_supadata_transcript_cap_split(monkeypatch):
    # A very long Arabic transcript does not starve the
    # English section: each is capped at half the budget.
    fake = _FakeSupadataClient({
        "ar": {"lang": "ar", "content": [
            {"text": "x" * 60000, "offset": 0, "duration": 1000,
             "lang": "ar"}]},
        "en": _supadata_payload("en", "English line."),
    })
    body, lang = lk._fetch_youtube_transcript_supadata(
        YT_ID, YT_URL, "test-key", http_client=fake)
    assert lang == "ar+en"
    ar_part, en_part = body.split("Transcript (English):")
    # The Arabic section itself is capped at half the budget
    # (the extra char is the "\n" joining the two sections).
    assert len(ar_part) - len("Transcript (Arabic):\n") - 1 == \
        lk.MAX_LINK_TEXT_CHARS // 2
    assert en_part.strip() == "[00:00] English line."


def test_fetch_ytdlp_transcript_both_languages():
    # The yt-dlp path collects both rounds too: the Arabic
    # round and the English round each write their VTT.
    factory = lambda opts: _FakeYoutubeDL(
        opts, subs={"en": _VTT_EN, "ar": _VTT_AR})
    body, lang = lk._fetch_youtube_transcript_ytdlp(
        YT_ID, ytdlp_factory=factory)
    assert lang == "ar+en"
    assert body.startswith(
        "Transcript (Arabic):\n[00:00] مرحبا بالجميع.\n"
        "Transcript (English):\n[00:00] Hello, and welcome.")


def test_fetch_link_content_supadata_both_languages(monkeypatch):
    # End to end through the chain: key set, Supadata
    # returns both languages — the add is one transcript
    # document in both languages, no error.
    monkeypatch.setenv("SUPADATA_API_KEY", "test-key")
    monkeypatch.setattr(
        lk, "_fetch_youtube_transcript",
        lambda video_id, api=None: (_ for _ in ()).throw(
            AssertionError("API must not run when Supadata works")))
    monkeypatch.setattr(
        lk, "_fetch_youtube_transcript_ytdlp",
        lambda video_id, ytdlp_factory=None: (_ for _ in ()).throw(
            AssertionError(
                "yt-dlp must not run when Supadata works")))
    fake = _FakeSupadataClient({
        "ar": _supadata_payload("ar", "Arabic line."),
        "en": _supadata_payload("en", "English line."),
    })
    body, source, lang, err = lk._fetch_link_content(
        YT_URL, supadata_http_client=fake)
    assert (source, lang, err) == ("transcript", "ar+en", None)
    assert body == ("Transcript (Arabic):\n[00:00] Arabic line.\n"
                    "Transcript (English):\n[00:00] English line.")


def test_add_youtube_link_both_languages_header(nb_env, monkeypatch):
    # The stored document names both languages in its
    # header line (notebook route).
    body = ("Transcript (Arabic):\n[00:00] Arabic line.\n"
            "Transcript (English):\n[00:00] English line.")
    fake = _yt_env(nb_env, monkeypatch,
                   (body, "transcript", "ar+en", None))
    row = _mk_notebook(A, "Physics")
    r = client.post(f"/notebooks/{row['id']}/links",
                    headers=A, json={"url": YT_URL})
    assert r.status_code == 200, r.text
    assert r.json()["language"] == "ar+en"
    doc_id = r.json()["doc_id"]
    first = [c for c in fake.chunks.values()
             if c["doc_id"] == doc_id and c["chunk_index"] == 0]
    assert len(first) == 1
    assert ("Video transcript (YouTube, languages: ar, en)"
            in first[0]["text"])
    assert "Transcript (Arabic):" in first[0]["text"]
    assert "Transcript (English):" in first[0]["text"]


def test_library_link_both_languages_header(nb_env, monkeypatch):
    # Same header on the library route (/qa/links).
    body = ("Transcript (Arabic):\n[00:00] Arabic line.\n"
            "Transcript (English):\n[00:00] English line.")
    fake = _qa_link_env(nb_env, monkeypatch,
                        (body, "transcript", "ar+en", None))
    r = client.post("/qa/links", headers=A, json={"url": YT_URL})
    assert r.status_code == 200, r.text
    assert r.json()["language"] == "ar+en"
    doc_id = r.json()["doc_id"]
    texts = [c["text"] for c in fake.chunks.values()
             if c["doc_id"] == doc_id]
    assert texts and any(
        "Video transcript (YouTube, languages: ar, en)" in t
        for t in texts)


def test_fetch_link_content_both_fail_still_falls_back(monkeypatch):
    # Chain order unchanged: every transcript source fails
    # -> the page fallback, with the last failure's reason.
    monkeypatch.delenv("SUPADATA_API_KEY", raising=False)
    monkeypatch.setattr(
        lk, "_fetch_youtube_transcript",
        lambda video_id, api=None: (_ for _ in ()).throw(
            lk.TranscriptUnavailable("api blocked")))
    _stub_ytdlp_missing(monkeypatch)

    class Resp:
        text = "Video page text."

        def raise_for_status(self):
            pass

    body, source, lang, err = lk._fetch_link_content(
        YT_URL, http_get=lambda *a, **k: Resp())
    assert (body, source, lang) == ("Video page text.", "page", None)
    assert err == "TranscriptUnavailable: api blocked"
