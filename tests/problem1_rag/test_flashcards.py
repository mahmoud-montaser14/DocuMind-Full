"""Decision 78 tests — Flashcards + Anki export.

All tests use the in-memory FakeSupabase from
test_supabase_store.py (extended there with the flashcards
table + RPCs): no network, no real project. A Bearer token
IS the fake user id — "user-a" / "user-b" are two different
users. The LLM is stubbed (no key, no network); the one
real-LLM property — generation is grounded only in the
notebook's documents — is pinned by asserting on the stubbed
prompt: the notebook's chunk text is in it, and the system
prompt forbids facts beyond the documents.

Honest limit (same as decision 70): true RLS enforcement can
only be proven against the live project — the fake enforces
the same owner checks in Python as a test-double of the
policies, and the SQL file carries the matching policy.
"""
import io
import json
import re
import sqlite3
import sys
import tempfile
import zipfile
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import app as qa_app
from problem1_rag import flashcards as fc
from problem1_rag import notebooks as nb
from tests.problem1_rag.test_supabase_store import (
    FakeSupabase, _store_with_fake)

# Same pattern as test_notebooks.py: a minimal app with just
# the routers under test (the shared client in
# test_supabase_store.py only mounts the qa router).
app = FastAPI()
app.include_router(qa_app.router)
app.include_router(nb.router)
app.include_router(fc.router)
client = TestClient(app)

LEAVE_TEXT = ("Annual leave is 21 days per year. The maximum annual "
              "leave that can be carried over is 7 days; the rest is "
              "forfeited.")
AR_TEXT = ("الإجازة السنوية 21 يومًا في السنة. الحد الأقصى لترحيل "
           "الإجازة 7 أيام، والباقي يُفقد.")
CAKE_TEXT = ("The cake needs 200 grams of sugar. Bake at 180 degrees "
             "for 30 minutes.")

A = {"Authorization": "Bearer user-a"}
B = {"Authorization": "Bearer user-b"}

TWO_CARDS = json.dumps({"cards": [
    {"question": "How many days of annual leave do employees get?",
     "answer": "21 days."},
    {"question": "How many days of leave can be carried over?",
     "answer": "7 days."}]})


def _clear_state():
    qa_app.store.clear()
    qa_app._history.clear()
    qa_app._loaded_files.clear()
    qa_app.stores.clear()
    qa_app._histories.clear()
    qa_app._notebook_histories.clear()
    qa_app._loaded_files_by_user.clear()


@pytest.fixture
def fc_env(monkeypatch):
    """Fake Supabase + auth ENABLED, wired into app, notebooks
    and flashcards — the same wiring as test_notebooks.py's
    nb_env."""
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.setattr("problem1_rag.notebooks._sb", sb)
    monkeypatch.setattr("problem1_rag.flashcards._sb", sb)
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
    monkeypatch.setattr("problem1_rag.flashcards._sb", sb)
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


@pytest.fixture
def llm_env(fc_env, monkeypatch):
    """fc_env + a fake LLM that records its prompts and
    returns TWO_CARDS."""
    fake, sb = fc_env
    calls = []

    def fake_chat(messages, **kwargs):
        calls.append((messages, kwargs))
        return TWO_CARDS

    monkeypatch.setattr(fc.llm, "available", lambda: True)
    monkeypatch.setattr(fc.llm, "chat", fake_chat)
    yield fake, sb, calls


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


def _seed_notebook(headers, doc="leave.txt", text=LEAVE_TEXT,
                   title="Physics"):
    assert _upload(headers, doc, text).status_code == 200
    row = _mk_notebook(headers, title)
    assert _add_doc(headers, row["id"], doc).status_code == 200
    return row["id"]


def _generate(headers, nb_id, count=2):
    return client.post(f"/notebooks/{nb_id}/flashcards",
                       headers=headers, json={"count": count})


# --- 1. Generation ----------------------------------------------------


def test_generate_flashcards_grounded_in_notebook_docs(llm_env):
    _fake, _sb, calls = llm_env
    nb_id = _seed_notebook(A)
    r = _generate(A, nb_id, count=2)
    assert r.status_code == 200, r.text
    cards = r.json()["cards"]
    assert len(cards) == 2
    assert cards[0]["question"] == \
        "How many days of annual leave do employees get?"
    assert cards[0]["answer"] == "21 days."
    assert cards[1]["answer"] == "7 days."
    assert all(c["id"] for c in cards)
    # Exactly ONE LLM call, grounded only in the notebook's
    # chunks: the doc text is in the prompt, the system prompt
    # forbids facts beyond the documents and demands JSON.
    assert len(calls) == 1
    messages, kwargs = calls[0]
    assert messages[0]["role"] == "system"
    assert "exactly 2 flashcards" in messages[0]["content"]
    assert "JSON only" in messages[0]["content"]
    assert "Never invent a fact" in messages[0]["content"]
    assert LEAVE_TEXT in messages[1]["content"]
    # The cake doc is NOT in this notebook: it must not leak
    # into the prompt.
    assert "cake" not in messages[1]["content"].lower()
    assert kwargs["temperature"] == 0.0
    assert "max_tokens" in kwargs
    # The cards are SAVED: the list endpoint shows them,
    # newest first.
    r = client.get(f"/notebooks/{nb_id}/flashcards", headers=A)
    assert r.status_code == 200, r.text
    assert [c["question"] for c in r.json()["cards"]] == [
        "How many days of leave can be carried over?",
        "How many days of annual leave do employees get?"]


def test_generate_uses_documents_language_arabic(llm_env, monkeypatch):
    _fake, _sb, calls = llm_env
    monkeypatch.setattr(
        fc.llm, "chat",
        lambda messages, **kw: (calls.append((messages, kw)), json.dumps(
            {"cards": [{"question": "كم عدد أيام الإجازة السنوية؟",
                        "answer": "21 يومًا."}]}))[1])
    nb_id = _seed_notebook(A, "leave-ar.txt", AR_TEXT)
    r = _generate(A, nb_id, count=1)
    assert r.status_code == 200, r.text
    assert r.json()["cards"][0]["question"] == \
        "كم عدد أيام الإجازة السنوية؟"
    assert "in Arabic" in calls[-1][0][0]["content"]
    assert AR_TEXT in calls[-1][0][1]["content"]


def test_generate_drops_malformed_cards(llm_env, monkeypatch):
    """Unlisted case: the model returns a mix of good and bad
    cards (empty question, missing answer, a bare string, an
    extra key). Only the good one is saved and returned —
    nothing malformed ever reaches the store."""
    fake, _sb, calls = llm_env
    monkeypatch.setattr(
        fc.llm, "chat",
        lambda messages, **kw: json.dumps({"cards": [
            {"question": "Good question?", "answer": "Good answer.",
             "extra": "ignored"},
            {"question": "   ", "answer": "No question."},
            {"question": "No answer?"},
            "not an object",
            {"question": "Also good?", "answer": "Yes."}]}))
    nb_id = _seed_notebook(A)
    r = _generate(A, nb_id, count=5)
    assert r.status_code == 200, r.text
    assert [c["question"] for c in r.json()["cards"]] == [
        "Good question?", "Also good?"]
    assert len(fake.flashcards) == 2


def test_generate_malformed_llm_reply_502(llm_env, monkeypatch):
    fake, _sb, _calls = llm_env
    monkeypatch.setattr(fc.llm, "chat",
                        lambda messages, **kw: "not json at all")
    nb_id = _seed_notebook(A)
    r = _generate(A, nb_id, count=2)
    assert r.status_code == 502, r.text
    assert "usable flashcards" in r.json()["detail"]
    assert fake.flashcards == {}


def test_generate_count_validation(llm_env):
    _fake, _sb, calls = llm_env
    nb_id = _seed_notebook(A)
    for bad in (0, -1, 21, 100):
        r = _generate(A, nb_id, count=bad)
        assert r.status_code == 400, (bad, r.text)
        assert "count must be 1–20" in r.json()["detail"]
    assert calls == []
    # No count -> the default: the prompt asks for 10.
    r = client.post(f"/notebooks/{nb_id}/flashcards",
                    headers=A, json={})
    assert r.status_code == 200, r.text
    assert "exactly 10 flashcards" in calls[-1][0][0]["content"]


def test_generate_empty_notebook_400(llm_env):
    _fake, _sb, calls = llm_env
    row = _mk_notebook(A, "Empty")
    r = _generate(A, row["id"], count=2)
    assert r.status_code == 400, r.text
    assert r.json()["detail"] == "This notebook has no documents yet."
    assert calls == []


def test_generate_unknown_and_cross_user_404(llm_env):
    _fake, _sb, calls = llm_env
    nb_id = _seed_notebook(A)
    r = _generate(A, "nb-9999", count=2)
    assert r.status_code == 404, r.text
    r = _generate(B, nb_id, count=2)
    assert r.status_code == 404, r.text
    assert calls == []


def test_generate_needs_llm(fc_env, monkeypatch):
    _fake, _sb = fc_env
    nb_id = _seed_notebook(A)
    monkeypatch.setattr(fc.llm, "available", lambda: False)
    r = _generate(A, nb_id, count=2)
    assert r.status_code == 503, r.text
    assert r.json()["detail"] == "No language model is configured."


# --- 2. List / delete -------------------------------------------------


def test_list_delete_round_trip(llm_env):
    _fake, _sb, _calls = llm_env
    nb_id = _seed_notebook(A)
    r = _generate(A, nb_id, count=2)
    assert r.status_code == 200, r.text
    generated = r.json()["cards"]
    # Newest first: the second generated card lists first
    # (the fake clock ticks one second per insert).
    r = client.get(f"/notebooks/{nb_id}/flashcards", headers=A)
    assert r.status_code == 200, r.text
    listed = r.json()["cards"]
    assert [c["id"] for c in listed] == \
        [c["id"] for c in reversed(generated)]
    # Delete the newest; the other survives.
    r = client.delete(f"/flashcards/{listed[0]['id']}", headers=A)
    assert r.status_code == 200, r.text
    assert r.json() == {"id": listed[0]["id"]}
    r = client.get(f"/notebooks/{nb_id}/flashcards", headers=A)
    assert [c["id"] for c in r.json()["cards"]] == [listed[1]["id"]]
    # Deleting again -> 404.
    r = client.delete(f"/flashcards/{listed[0]['id']}", headers=A)
    assert r.status_code == 404, r.text


def test_delete_unknown_and_cross_user_404(llm_env):
    _fake, _sb, _calls = llm_env
    nb_id = _seed_notebook(A)
    r = _generate(A, nb_id, count=2)
    card_id = r.json()["cards"][0]["id"]
    # B cannot delete A's card — and A's card is untouched.
    r = client.delete(f"/flashcards/{card_id}", headers=B)
    assert r.status_code == 404, r.text
    r = client.get(f"/notebooks/{nb_id}/flashcards", headers=A)
    assert len(r.json()["cards"]) == 2
    # B cannot even list A's notebook.
    r = client.get(f"/notebooks/{nb_id}/flashcards", headers=B)
    assert r.status_code == 404, r.text
    # A malformed id and a well-formed unknown id both 404.
    for bad in ("not-a-uuid", "00000000-0000-0000-0000-000000000000"):
        r = client.delete(f"/flashcards/{bad}", headers=A)
        assert r.status_code == 404, (bad, r.text)


# --- 3. Store round-trip ----------------------------------------------


def test_store_flashcards_round_trip(fc_env):
    _fake, sb = fc_env
    row = sb.create_notebook("Physics", "user-a", "user-a")
    nb_id = row["id"]
    rows = sb.add_flashcards(
        [{"question": "Q1?", "answer": "A1."},
         {"question": "Q2?", "answer": "A2."}],
        nb_id, "user-a", "user-a")
    assert len(rows) == 2
    assert rows[0]["question"] == "Q1?"
    assert rows[0]["notebook_id"] == nb_id
    listed = sb.list_flashcards(nb_id, "user-a", "user-a")
    assert [r["question"] for r in listed] == ["Q2?", "Q1?"]
    deleted = sb.delete_flashcard(rows[0]["id"], "user-a", "user-a")
    assert deleted is not None and deleted["id"] == rows[0]["id"]
    assert sb.list_flashcards(nb_id, "user-a", "user-a")[0]["id"] \
        == rows[1]["id"]
    assert sb.delete_flashcard(rows[0]["id"], "user-a", "user-a") is None


def test_store_flashcards_cross_user(fc_env):
    _fake, sb = fc_env
    row = sb.create_notebook("Physics", "user-a", "user-a")
    nb_id = row["id"]
    rows = sb.add_flashcards([{"question": "Q?", "answer": "A."}],
                             nb_id, "user-a", "user-a")
    card_id = rows[0]["id"]
    # B sees nothing and deletes nothing.
    assert sb.list_flashcards(nb_id, "user-b", "user-b") == []
    assert sb.delete_flashcard(card_id, "user-b", "user-b") is None
    # B cannot add to A's notebook either.
    with pytest.raises(Exception) as exc:
        sb.add_flashcards([{"question": "Q?", "answer": "A."}],
                          nb_id, "user-b", "user-b")
    assert "unknown notebook" in str(exc.value)
    # A's card is untouched.
    assert len(sb.list_flashcards(nb_id, "user-a", "user-a")) == 1


# --- 4. Anki export ----------------------------------------------------


def _apkg_notes(content: bytes):
    """(question, answer) pairs out of a .apkg's notes table."""
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        assert "collection.anki2" in zf.namelist()
        db_bytes = zf.read("collection.anki2")
    with tempfile.NamedTemporaryFile(suffix=".anki2",
                                     delete=False) as handle:
        handle.write(db_bytes)
        path = handle.name
    con = sqlite3.connect(path)
    try:
        rows = con.execute("select flds from notes").fetchall()
    finally:
        con.close()
    return [tuple(flds.split("\x1f")) for (flds,) in rows]


def test_export_apkg_is_valid(llm_env):
    _fake, _sb, _calls = llm_env
    nb_id = _seed_notebook(A, title="Physics")
    r = _generate(A, nb_id, count=2)
    assert r.status_code == 200, r.text
    r = client.get(f"/notebooks/{nb_id}/flashcards/export.apkg",
                   headers=A)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/octet-stream"
    assert "attachment" in r.headers["content-disposition"]
    assert 'filename="Physics.apkg"' in r.headers["content-disposition"]
    # A real .apkg: a zip (PK header) whose notes carry both
    # cards, question first, answer second.
    assert r.content[:2] == b"PK"
    notes = _apkg_notes(r.content)
    assert len(notes) == 2
    assert ("How many days of annual leave do employees get?",
            "21 days.") in notes
    assert ("How many days of leave can be carried over?",
            "7 days.") in notes


def test_export_filename_uses_notebook_title(llm_env):
    _fake, _sb, _calls = llm_env
    nb_id = _seed_notebook(A, title="My Study 101!")
    assert _generate(A, nb_id, count=2).status_code == 200
    r = client.get(f"/notebooks/{nb_id}/flashcards/export.apkg",
                   headers=A)
    assert r.status_code == 200, r.text
    assert 'filename="My_Study_101.apkg"' in \
        r.headers["content-disposition"]


def test_export_empty_400(llm_env):
    _fake, _sb, _calls = llm_env
    nb_id = _seed_notebook(A)
    r = client.get(f"/notebooks/{nb_id}/flashcards/export.apkg",
                   headers=A)
    assert r.status_code == 400, r.text
    assert r.json()["detail"] == "This notebook has no flashcards yet."


def test_export_unknown_and_cross_user_404(llm_env):
    _fake, _sb, _calls = llm_env
    nb_id = _seed_notebook(A)
    assert _generate(A, nb_id, count=2).status_code == 200
    r = client.get("/notebooks/nb-9999/flashcards/export.apkg",
                   headers=A)
    assert r.status_code == 404, r.text
    r = client.get(f"/notebooks/{nb_id}/flashcards/export.apkg",
                   headers=B)
    assert r.status_code == 404, r.text


# --- 5. Anonymous / unconfigured ---------------------------------------


def test_anonymous_flashcards(anon_env):
    _fake, _sb = anon_env
    r = client.get("/notebooks/nb-0001/flashcards")
    assert r.status_code == 200 and r.json() == {"cards": []}
    r = client.post("/notebooks/nb-0001/flashcards",
                    json={"count": 2})
    assert r.status_code == 503, r.text
    r = client.delete("/flashcards/00000000-0000-0000-0000-000000000000")
    assert r.status_code == 503, r.text
    r = client.get("/notebooks/nb-0001/flashcards/export.apkg")
    assert r.status_code == 503, r.text


# --- 6. Static SQL guards -----------------------------------------------
# The 75-fix-2 live bug, same shape here: add_flashcards RETURNS
# TABLE (id, notebook_id, question, answer, created_at), so those
# names are PL/pgSQL OUT parameters — a BARE column reference is
# ambiguous against them and the function fails on its FIRST CALL
# (CREATE OR REPLACE does not plan the body, and the FakeSupabase
# never runs real SQL, so no local test catches it). Every column
# reference in both functions must be qualified with its table.

_SQL = (Path(__file__).resolve().parents[2] / "migrations"
        / "supabase_schema_78_flashcards.sql").read_text()


def _function_body(name: str) -> str:
    start = _SQL.index("create or replace function public." + name + "(")
    end = _SQL.index("grant execute on function", start)
    return _SQL[start:end]


def test_flashcards_sql_has_table_rls_and_grants():
    assert "create table if not exists public.flashcards" in _SQL
    assert "references public.notebooks(id)" in _SQL
    assert "on delete cascade" in _SQL
    assert "alter table public.flashcards enable row level security" in _SQL
    assert '"users own their flashcards"' in _SQL
    assert "auth.uid() = user_id" in _SQL
    assert "grant select, insert, update, delete" in _SQL
    assert "on public.flashcards to authenticated" in _SQL
    assert "create or replace function public.add_flashcards(" in _SQL
    assert "create or replace function public.delete_flashcard(" in _SQL
    assert "grant execute on function" in _SQL
    assert "public.add_flashcards(uuid, jsonb, uuid)" in _SQL
    assert "public.delete_flashcard(uuid, uuid)" in _SQL


def test_flashcards_sql_has_no_bare_column_refs():
    body = _function_body("add_flashcards")
    for needle in ("notebooks.id = p_notebook_id",
                   "notebooks.user_id = p_user_id",
                   "flashcards.id, flashcards.notebook_id",
                   "flashcards.question, flashcards.answer",
                   "flashcards.created_at"):
        assert needle in body, needle
    for col in ("user_id", "notebook_id", "question", "answer",
                "id", "created_at"):
        bare = re.findall(r"(?<![\w.])" + col + r"\s*=\s*p_", body)
        assert bare == [], (col, bare)
    body = _function_body("delete_flashcard")
    for needle in ("flashcards.id = p_id",
                   "flashcards.user_id = p_user_id",
                   "flashcards.id, flashcards.user_id"):
        assert needle in body, needle
    for col in ("user_id", "id"):
        bare = re.findall(r"(?<![\w.])" + col + r"\s*=\s*p_", body)
        assert bare == [], (col, bare)


# --- 6. Decision 84: topic endpoint (notebook optional) ----------------


def _generate_topic(headers, topic, notebook_id=None, count=2):
    body = {"topic": topic, "count": count}
    if notebook_id is not None:
        body["notebook_id"] = notebook_id
    return client.post("/notebooks/flashcards", headers=headers,
                       json=body)


def test_topic_flashcards_with_notebook_stores(llm_env):
    """With a notebook_id the topic endpoint stores the cards
    in that notebook, like the Studio-tab endpoint — and the
    topic narrows the prompt."""
    _fake, _sb, calls = llm_env
    nb_id = _seed_notebook(A)
    r = _generate_topic(A, "annual leave", notebook_id=nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["stored"] is True
    assert body["notebook_id"] == nb_id
    assert body["grounded"] is True
    assert len(body["cards"]) == 2
    assert all(c["id"] for c in body["cards"])
    assert body["cards"][0]["question"] == \
        "How many days of annual leave do employees get?"
    assert len(calls) == 1
    messages, kwargs = calls[0]
    assert "about annual leave" in messages[0]["content"]
    assert LEAVE_TEXT in messages[1]["content"]
    assert "cake" not in messages[1]["content"].lower()
    # The cards are SAVED: the list endpoint shows them
    # (newest first, so the order is reversed).
    listed = client.get(f"/notebooks/{nb_id}/flashcards",
                        headers=A).json()["cards"]
    assert {c["id"] for c in listed} == \
        {c["id"] for c in body["cards"]}
    assert {c["question"] for c in listed} == {
        "How many days of annual leave do employees get?",
        "How many days of leave can be carried over?"}


def test_topic_flashcards_without_notebook_not_stored(llm_env):
    """Without a notebook_id the cards are grounded in the
    library documents that cover the topic and returned only
    (stored false, no ids) — there is no notebook to attach
    them to."""
    _fake, _sb, calls = llm_env
    assert _upload(A, "leave.txt", LEAVE_TEXT).status_code == 200
    r = _generate_topic(A, "annual leave")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["stored"] is False
    assert body["notebook_id"] is None
    assert body["grounded"] is True
    assert len(body["cards"]) == 2
    assert all("id" not in c for c in body["cards"])
    assert body["cards"][0]["answer"] == "21 days."
    assert len(calls) == 1
    messages, _kwargs = calls[0]
    assert "about annual leave" in messages[0]["content"]
    assert "from the library" in messages[1]["content"]
    assert LEAVE_TEXT in messages[1]["content"]


def test_topic_flashcards_library_without_coverage_falls_back(llm_env):
    """§90 supersedes the decision-84 contract pinned here
    before: a topic nothing in the library covers is NO
    LONGER a 400. Flashcards are a study tool — a user
    asking for cards about a normal topic expects cards —
    so the library path falls back to general knowledge
    (grounded false) instead of failing. The old 400
    ("cover this topic") must never surface for a library
    topic again. (Fails on pre-change code with the 400.)"""
    _fake, _sb, calls = llm_env
    assert _upload(A, "leave.txt", LEAVE_TEXT).status_code == 200
    r = _generate_topic(A, "water cycle")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["grounded"] is False
    assert body["stored"] is False
    assert body["notebook_id"] is None
    assert len(body["cards"]) == 2
    assert len(calls) == 1
    messages, _kwargs = calls[0]
    # The one call is the general-knowledge call: no documents
    # in the prompt at all, and no "from the documents" rule.
    assert "from your own general knowledge" in messages[0]["content"]
    assert "Documents" not in messages[1]["content"]
    assert LEAVE_TEXT not in messages[1]["content"]
    assert "Topic: water cycle" in messages[1]["content"]


def test_topic_flashcards_unknown_and_cross_user_404(llm_env):
    _fake, _sb, calls = llm_env
    nb_id = _seed_notebook(A)
    r = _generate_topic(A, "annual leave", notebook_id="nb-9999")
    assert r.status_code == 404, r.text
    r = _generate_topic(B, "annual leave", notebook_id=nb_id)
    assert r.status_code == 404, r.text
    assert calls == []


def test_topic_flashcards_validation(llm_env):
    _fake, _sb, calls = llm_env
    nb_id = _seed_notebook(A)
    # An empty topic is a 400 only WITHOUT a notebook: with
    # one, the whole notebook is the subject (Studio tab).
    for bad in ("", "   "):
        r = _generate_topic(A, bad)
        assert r.status_code == 400, r.text
        assert r.json()["detail"] == "topic must not be empty."
    for bad_count in (0, 21):
        r = _generate_topic(A, "annual leave", notebook_id=nb_id,
                            count=bad_count)
        assert r.status_code == 400, r.text
        assert "count must be 1" in r.json()["detail"]
    assert calls == []


def test_topic_flashcards_anonymous_503(anon_env):
    _fake, _sb = anon_env
    r = _generate_topic(None, "annual leave")
    assert r.status_code == 503, r.text
    assert r.json()["detail"] == "Flashcards are not configured."


# --- Change 5 + Studio fix: topic-optional generation, language -----


def test_topic_flashcards_without_topic_with_notebook(llm_env):
    """The live 0f85ac9 Studio failure: the Studio tab calls
    the topic endpoint with a notebook and NO topic, and the
    server answered 400 'topic must not be empty.' — the card
    never generated. With a notebook the topic is optional:
    the cards cover the whole notebook and are stored. (Fails
    on pre-change code with the 400.)"""
    _fake, _sb, calls = llm_env
    nb_id = _seed_notebook(A)
    r = client.post("/notebooks/flashcards", headers=A,
                    json={"notebook_id": nb_id, "count": 2})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["stored"] is True
    assert body["notebook_id"] == nb_id
    assert len(body["cards"]) == 2
    assert all(c["id"] for c in body["cards"])
    assert len(calls) == 1
    messages, _kwargs = calls[0]
    # No topic narrows the prompt: the cards cover the whole
    # notebook ("flashcards as JSON", no "about ...").
    assert "flashcards as JSON only" in messages[0]["content"]
    assert LEAVE_TEXT in messages[1]["content"]
    # The cards are SAVED, so the Anki export has something
    # to export (the live export failure was downstream of
    # this 400: no cards were ever saved).
    listed = client.get(f"/notebooks/{nb_id}/flashcards",
                        headers=A).json()["cards"]
    assert len(listed) == 2


def test_topic_flashcards_arabic_topic_english_docs(llm_env):
    """Change 5: an Arabic topic about English documents gets
    Arabic cards — the language follows the request, not the
    documents. (Fails on pre-change code, where the prompt
    said English.)"""
    _fake, _sb, calls = llm_env
    nb_id = _seed_notebook(A)
    r = _generate_topic(A, "بطاقات عن الإجازة السنوية",
                        notebook_id=nb_id)
    assert r.status_code == 200, r.text
    system = calls[0][0][0]["content"]
    assert "in Arabic" in system, system
    assert "keep technical terms in English" in system, system


def test_generate_then_export_end_to_end(llm_env):
    """The Studio flow end to end through the topic endpoint:
    generate (no topic, notebook scope) -> the cards are
    saved -> the Anki export downloads a real .apkg with
    those cards. (Fails on pre-change code at the generate
    step, and pins the export chain the live check never
    confirmed.)"""
    _fake, _sb, calls = llm_env
    nb_id = _seed_notebook(A, title="Physics")
    r = client.post("/notebooks/flashcards", headers=A,
                    json={"notebook_id": nb_id, "count": 2})
    assert r.status_code == 200, r.text
    r = client.get(f"/notebooks/{nb_id}/flashcards/export.apkg",
                   headers=A)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/octet-stream"
    assert r.content[:2] == b"PK"
    notes = _apkg_notes(r.content)
    assert len(notes) == 2
    assert ("How many days of annual leave do employees get?",
            "21 days.") in notes
