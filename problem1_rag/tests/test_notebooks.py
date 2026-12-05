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
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import app as qa_app
from problem1_rag import notebooks as nb
from problem1_rag.embeddings import VectorStore
from problem1_rag.retrieval import retrieve
from problem1_rag.tests.test_supabase_store import (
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
            ("quiz", "Write 5 quiz questions from the documents below in English")):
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
        assert kwargs["max_tokens"] == 1024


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
    sql = (Path(__file__).resolve().parents[1]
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
        nb, "_fetch_link_text",
        lambda url, http_get=None: PAGE_TEXT)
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
    long_page = "x" * 10000

    class Resp:
        text = long_page

        def raise_for_status(self):
            pass

    assert len(nb._fetch_link_text(
        "https://example.com", http_get=lambda *a, **k: Resp())) == 4000

    class EmptyResp:
        text = "   \n"

        def raise_for_status(self):
            pass

    with pytest.raises(ValueError):
        nb._fetch_link_text(
            "https://example.com", http_get=lambda *a, **k: EmptyResp())


def test_add_link_bad_urls(nb_env, monkeypatch):
    fake, _sb = nb_env

    def _no_fetch(url, http_get=None):
        raise AssertionError("fetch must not run for a bad URL")

    monkeypatch.setattr(nb, "_fetch_link_text", _no_fetch)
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

    def _boom(url, http_get=None):
        raise httpx.ConnectError(
            "fake down",
            request=httpx.Request("GET", "https://r.jina.ai/x"))

    monkeypatch.setattr(nb, "_fetch_link_text", _boom)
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
    fake = _link_env(nb_env, monkeypatch)
    row = _mk_notebook(A, "Physics")
    r = client.post(f"/notebooks/{row['id']}/links",
                    headers=A, json={"url": PAGE_URL})
    assert r.status_code == 200, r.text
    r = client.post(f"/notebooks/{row['id']}/links",
                    headers=A, json={"url": PAGE_URL})
    assert r.status_code == 409, r.text
    assert "already in this notebook" in r.json()["detail"]
    r = client.get(f"/notebooks/{row['id']}/documents", headers=A)
    assert len(r.json()["documents"]) == 1
    # Removing it from the notebook and re-adding the same link
    # works (the document is already in the library; the ingest
    # upserts, it does not duplicate).
    doc_id = r.json()["documents"][0]
    r = client.delete(f"/notebooks/{row['id']}/documents/{doc_id}",
                      headers=A)
    assert r.status_code == 200, r.text
    r = client.post(f"/notebooks/{row['id']}/links",
                    headers=A, json={"url": PAGE_URL})
    assert r.status_code == 200, r.text
    assert r.json()["doc_id"] == doc_id


def test_add_link_anonymous(anon_env):
    r = client.post("/notebooks/nb-0001/links",
                    json={"url": PAGE_URL})
    assert r.status_code == 503, r.text
