"""Decision 84 tests — unified modes, server P1.

Covers the problem1_rag side of the unified modes build:
- POST /qa/ask with an explicit `scope` object (library vs
  notebook), keeping the legacy `notebook_id` working;
- GET /notebooks/{id}/context (the capped notebook text for
  prompt modes that cannot read the store);
- the supabase_schema_84_unified_modes.sql migration file
  (parse/structure check only — never applied live).

All tests use the in-memory FakeSupabase from
test_supabase_store.py: no network, no real project. A Bearer
token IS the fake user id — "user-a" / "user-b" are two
different users. No LLM is stubbed here, so /qa/ask runs
the extractive fallback (the answer is the top chunk's
text) — the scope tests pin WHICH document the answer came
from, which is exactly what the scope decides.

The three topic-based endpoints (research / flashcards /
audio-overview) are tested in their own files
(test_deep_research.py, test_flashcards.py,
test_audio_overview.py), where their LLM/search/synthesis
stubs already live; the chat-sync mode field is tested in
test_chat_sync.py.
"""
import re
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import app as qa_app
from problem1_rag import notebooks as nb
from tests.problem1_rag.test_supabase_store import (
    FakeSupabase, _store_with_fake)

app = FastAPI()
app.include_router(qa_app.router)
app.include_router(nb.router)
client = TestClient(app)

LEAVE_TEXT = ("Annual leave is 21 days per year. The maximum annual "
              "leave that can be carried over is 7 days; the rest is "
              "forfeited.")
CAKE_TEXT = ("The cake needs 200 grams of sugar. Bake at 180 degrees "
             "for 30 minutes.")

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
    """Fake Supabase + auth ENABLED, wired into app and
    notebooks — the same wiring as test_notebooks.py."""
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.setattr("problem1_rag.notebooks._sb", sb)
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


def _seed_notebook(headers, doc="leave.txt", text=LEAVE_TEXT,
                   title="Physics"):
    assert _upload(headers, doc, text).status_code == 200
    row = _mk_notebook(headers, title)
    assert _add_doc(headers, row["id"], doc).status_code == 200
    return row["id"]


def _ask(headers, question, scope=None, notebook_id=None):
    body = {"question": question}
    if scope is not None:
        body["scope"] = scope
    if notebook_id is not None:
        body["notebook_id"] = notebook_id
    return client.post("/qa/ask", headers=headers, json=body)


# --- 1. /qa/ask scope: library ---------------------------------------


def test_ask_scope_library_answers_from_the_whole_library(nb_env):
    _fake, _sb = nb_env
    assert _upload(A, "leave.txt", LEAVE_TEXT).status_code == 200
    assert _upload(A, "cake.txt", CAKE_TEXT).status_code == 200
    r = _ask(A, "how many grams of sugar does the cake need?",
             scope={"type": "library"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert "200 grams of sugar" in body["answer"]
    assert body["abstained"] is False
    assert body["notebook_id"] is None
    assert body["scope"] == {"type": "library",
                             "notebook_id": None}


def test_ask_scope_library_beats_a_legacy_notebook_id(nb_env):
    """An explicit library scope wins over a legacy
    notebook_id in the same body: the Documents mode must
    never silently narrow to a notebook the client did not
    ask for."""
    _fake, _sb = nb_env
    nb_id = _seed_notebook(A)
    assert _upload(A, "cake.txt", CAKE_TEXT).status_code == 200
    r = _ask(A, "how many grams of sugar does the cake need?",
             scope={"type": "library"}, notebook_id=nb_id)
    assert r.status_code == 200, r.text
    assert "200 grams of sugar" in r.json()["answer"]
    assert r.json()["scope"] == {"type": "library",
                                 "notebook_id": None}


def test_ask_no_scope_is_library_by_default(nb_env):
    _fake, _sb = nb_env
    assert _upload(A, "leave.txt", LEAVE_TEXT).status_code == 200
    r = _ask(A, "how many days of annual leave?")
    assert r.status_code == 200, r.text
    assert r.json()["scope"] == {"type": "library",
                                 "notebook_id": None}


# --- 2. /qa/ask scope: notebook ---------------------------------------


def test_ask_scope_notebook_answers_only_from_notebook_docs(nb_env):
    _fake, _sb = nb_env
    nb_id = _seed_notebook(A)
    assert _upload(A, "cake.txt", CAKE_TEXT).status_code == 200
    # The leave question answers from the notebook.
    r = _ask(A, "how many days of annual leave?",
             scope={"type": "notebook", "notebook_id": nb_id})
    assert r.status_code == 200, r.text
    body = r.json()
    assert "21 days" in body["answer"]
    assert body["notebook_id"] == nb_id
    assert body["scope"] == {"type": "notebook",
                             "notebook_id": nb_id}
    # The cake question abstains: the cake doc is in the
    # library but NOT in this notebook.
    r = _ask(A, "how many grams of sugar does the cake need?",
             scope={"type": "notebook", "notebook_id": nb_id})
    assert r.status_code == 200, r.text
    assert r.json()["abstained"] is True
    assert r.json()["scope"] == {"type": "notebook",
                                 "notebook_id": nb_id}


def test_ask_scope_notebook_falls_back_to_legacy_notebook_id(nb_env):
    """scope notebook + no notebook_id inside the scope takes
    the legacy top-level notebook_id — the client may send
    either shape."""
    _fake, _sb = nb_env
    nb_id = _seed_notebook(A)
    r = _ask(A, "how many days of annual leave?",
             scope={"type": "notebook"}, notebook_id=nb_id)
    assert r.status_code == 200, r.text
    assert "21 days" in r.json()["answer"]
    assert r.json()["scope"] == {"type": "notebook",
                                 "notebook_id": nb_id}


def test_ask_scope_notebook_without_id_is_400(nb_env):
    _fake, _sb = nb_env
    assert _upload(A, "leave.txt", LEAVE_TEXT).status_code == 200
    r = _ask(A, "how many days of annual leave?",
             scope={"type": "notebook"})
    assert r.status_code == 400, r.text


def test_ask_scope_unknown_type_is_400(nb_env):
    _fake, _sb = nb_env
    assert _upload(A, "leave.txt", LEAVE_TEXT).status_code == 200
    r = _ask(A, "how many days of annual leave?",
             scope={"type": "everything"})
    assert r.status_code == 400, r.text


def test_ask_scope_notebook_unknown_and_cross_user_are_404(nb_env):
    _fake, _sb = nb_env
    nb_id = _seed_notebook(A)
    r = _ask(A, "how many days of annual leave?",
             scope={"type": "notebook", "notebook_id": "nb-9999"})
    assert r.status_code == 404, r.text
    # B's notebook reads exactly as absent for A.
    r = _ask(B, "how many days of annual leave?",
             scope={"type": "notebook", "notebook_id": nb_id})
    assert r.status_code == 404, r.text


def test_ask_scope_notebook_empty_is_400(nb_env):
    _fake, _sb = nb_env
    row = _mk_notebook(A, "Empty")
    r = _ask(A, "how many days of annual leave?",
             scope={"type": "notebook",
                    "notebook_id": row["id"]})
    assert r.status_code == 400, r.text


# --- 3. GET /notebooks/{id}/context -----------------------------------


def _context(headers, nb_id):
    return client.get(f"/notebooks/{nb_id}/context", headers=headers)


def test_notebook_context_returns_the_capped_text(nb_env):
    _fake, _sb = nb_env
    nb_id = _seed_notebook(A)
    r = _context(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["notebook_id"] == nb_id
    assert LEAVE_TEXT in body["text"]
    assert body["truncated"] is False


def test_notebook_context_truncates_a_big_notebook(nb_env):
    _fake, _sb = nb_env
    long_text = "Photosynthesis is how plants make food. " * 400
    nb_id = _seed_notebook(A, doc="long.txt", text=long_text,
                           title="Bio")
    r = _context(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["text"]) <= 12000
    assert body["truncated"] is True


def test_notebook_context_ownership_and_empty(nb_env):
    _fake, _sb = nb_env
    nb_id = _seed_notebook(A)
    # Another user's notebook reads exactly as absent.
    assert _context(B, nb_id).status_code == 404
    assert _context(A, "nb-9999").status_code == 404
    # An empty notebook is a 400 of its own.
    row = _mk_notebook(A, "Empty")
    r = _context(A, row["id"])
    assert r.status_code == 400, r.text


def test_notebook_context_anonymous_is_empty(anon_env):
    _fake, _sb = anon_env
    r = _context(None, "nb-0001")
    assert r.status_code == 200, r.text
    assert r.json() == {"notebook_id": "nb-0001", "text": "",
                        "truncated": False}


# --- 4. Migration file: parse/structure check only --------------------
# Never applied live — this only proves the file is
# well-formed and matches what the app sends.

_SQL_PATH = Path(__file__).resolve().parents[2] / "migrations" / \
    "supabase_schema_84_unified_modes.sql"


def _strip_sql_comments(text: str) -> str:
    """SQL without -- comments (a comment must never hide a
    missing semicolon or an unbalanced paren from the checks
    below)."""
    lines = []
    for line in text.splitlines():
        if "--" in line:
            line = line.split("--", 1)[0]
        lines.append(line)
    return "\n".join(lines)


def test_migration_file_exists_and_names_the_mode_column():
    assert _SQL_PATH.is_file(), f"missing {_SQL_PATH}"
    text = _SQL_PATH.read_text()
    assert "alter table public.chat_sessions" in text
    assert "add column if not exists mode text" in text
    # Both old upsert overloads are dropped (the 4-arg from
    # decision 73 and the 5-arg from decision 75) before the
    # new one is created.
    assert "drop function if exists" in text
    assert "public.upsert_chat_session(uuid, text, text, jsonb)" \
        in text
    assert "public.upsert_chat_session(uuid, text, text, jsonb, text)" \
        in text
    # The new 6-arg function, with p_mode defaulting to null.
    assert "p_mode text default null" in text
    assert "mode = excluded.mode" in text
    # Both roles get EXECUTE on the new overload.
    assert "public.upsert_chat_session(uuid, text, text, jsonb, " \
        "text, text)" in text
    assert text.count("to authenticated;") >= 1
    assert text.count("to service_role;") >= 1


def test_migration_file_parses_structurally():
    """A lightweight parse: dollar-quoted bodies balanced,
    parentheses balanced outside strings, every statement
    terminated. No Postgres available here and the file is
    never applied live — this catches typos, not semantics."""
    text = _strip_sql_comments(_SQL_PATH.read_text())
    # Dollar-quote tags ($$ ... $$) come in pairs.
    tags = re.findall(r"\$[A-Za-z0-9_]*\$", text)
    assert len(tags) % 2 == 0 and len(tags) >= 2, tags
    # Parentheses balance, ignoring string literals and the
    # dollar-quoted function body.
    body_start = text.find("$$")
    body_end = text.find("$$", body_start + 2)
    outside = text[:body_start] + text[body_end + 2:]
    depth = 0
    in_string = False
    i = 0
    while i < len(outside):
        ch = outside[i]
        if in_string:
            if ch == "'":
                in_string = False
            i += 1
            continue
        if ch == "'":
            in_string = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            assert depth >= 0, "unbalanced ) in migration"
        i += 1
    assert depth == 0, "unbalanced ( in migration"
    assert not in_string, "unterminated string in migration"
    # Every statement ends with a semicolon.
    statements = [s.strip() for s in outside.split(";")]
    assert all(s for s in statements[:-1]), \
        "empty statement (double semicolon?) in migration"


def test_migration_function_args_match_what_the_app_sends():
    """The RPC the app calls must take exactly the parameters
    the store sends: p_user_id, p_session_id, p_title,
    p_messages, p_notebook_id, p_mode — a mismatch here is
    the live 404/400 the fake can never catch."""
    from problem1_rag.supabase_store import SupabaseStore
    import inspect
    params = list(inspect.signature(
        SupabaseStore.upsert_chat_session).parameters)
    assert "mode" in params and "notebook_id" in params
    text = _SQL_PATH.read_text()
    match = re.search(
        r"create or replace function public\.upsert_chat_session"
        r"\((.*?)\) returns void",
        text, re.IGNORECASE | re.DOTALL)
    assert match, "upsert_chat_session definition not found"
    args = match.group(1)
    for name in ("p_user_id", "p_session_id", "p_title",
                 "p_messages", "p_notebook_id", "p_mode"):
        assert name in args, f"{name} missing from the RPC args"
