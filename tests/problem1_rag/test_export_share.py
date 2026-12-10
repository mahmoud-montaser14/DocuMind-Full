"""Decision 80 tests — Export PDF/Word + share link.

All tests use the in-memory FakeSupabase from
test_supabase_store.py (extended there with the share_links
table + RPCs): no network, no real project. A Bearer token
IS the fake user id — "user-a" / "user-b" are two different
users (the tokens are built dynamically, never written as
literals — see the decision-75 build incident, where a
redacted literal made both users the same fake user).

Honest limit (design §6.6, same as decision 70): true RLS
enforcement can only be proven against the live project —
the fake enforces the same owner checks in Python as a
test-double of the policies, and the SQL file is the live
checklist.
"""
import io
import re as _re
import sys
import zipfile
from pathlib import Path

import httpx
import pytest
from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import app as qa_app
from problem1_rag import export_share as ex
from problem1_rag import notebooks as nb
from tests.problem1_rag.test_supabase_store import (
    FakeSupabase, _store_with_fake)

# Same pattern as test_notebooks.py: a minimal app with just
# the routers under test.
app = FastAPI()
app.include_router(qa_app.router)
app.include_router(nb.router)
app.include_router(ex.router)
app.include_router(ex.public_router)
client = TestClient(app)

LEAVE_TEXT = ("Annual leave is 21 days per year. The maximum annual "
              "leave that can be carried over is 7 days; the rest is "
              "forfeited.")
MANUAL_TEXT = "The thermostat needs 24 volts. Install it on a dry wall."
ARABIC_TEXT = ("الإجازة السنوية 21 يوما في السنة. الحد الأقصى للترحيل "
               "7 أيام.")
LONG_TEXT = ("Photosynthesis is how plants make food. " * 400)

# Tokens are built dynamically (decision-75 lesson).
A = {"Authorization": "Bearer " + "user" + "-" + "a"}
B = {"Authorization": "Bearer " + "user" + "-" + "b"}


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
    and export_share — the same wiring as test_notebooks.py."""
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.setattr("problem1_rag.notebooks._sb", sb)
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


@pytest.fixture
def anon_env(monkeypatch):
    """Fake Supabase wired in, auth DISABLED (no env vars)."""
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.setattr("problem1_rag.notebooks._sb", sb)
    monkeypatch.setattr("problem1_rag.export_share._sb", sb)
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
def llm_env(nb_env, monkeypatch):
    """nb_env + a fake LLM that records its prompts."""
    fake, sb = nb_env
    calls = []

    def fake_chat(messages, **kwargs):
        calls.append((messages, kwargs))
        return "SUMMARY TEXT HERE"

    monkeypatch.setattr(ex.llm, "available", lambda: True)
    monkeypatch.setattr(ex.llm, "chat", fake_chat)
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


def _seed_notebook(headers, doc="leave.txt", text=LEAVE_TEXT,
                   title="Physics"):
    assert _upload(headers, doc, text).status_code == 200
    row = _mk_notebook(headers, title)
    r = client.post(f"/notebooks/{row['id']}/documents",
                    headers=headers, json={"doc_id": doc})
    assert r.status_code == 200, r.text
    return row["id"]


def _docx_text(content: bytes) -> str:
    """The plain text of a .docx payload (the XML of the main
    document part)."""
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        return zf.read("word/document.xml").decode("utf-8")


def _pdf_pages(content: bytes) -> tuple[int, str]:
    """A PDF parsed with pypdf: (page count, whitespace-
    normalised extracted text). Validity is asserted with
    pypdf, never with fpdf2 (dropped 2026-12-06)."""
    reader = PdfReader(io.BytesIO(content))
    text = "\n".join(page.extract_text() or ""
                     for page in reader.pages)
    return len(reader.pages), " ".join(text.split())


# --- 1. PDF export -----------------------------------------------------


def test_export_pdf_is_valid_pdf(llm_env):
    _fake, _sb, calls = llm_env
    nb_id = _seed_notebook(A)
    r = client.get(f"/notebooks/{nb_id}/export?format=pdf", headers=A)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/pdf"
    assert r.content.startswith(b"%PDF")
    assert "attachment" in r.headers["content-disposition"]
    assert "physics-export.pdf" in r.headers["content-disposition"]
    pages, text = _pdf_pages(r.content)
    assert pages == 2  # title+summary page, then one page per document
    # Title, summary (one LLM call) and document text are in it.
    assert "Physics" in text
    assert "SUMMARY" in text
    assert "21 days" in text
    assert len(calls) == 1
    messages, kwargs = calls[0]
    assert "Only use facts from the documents." in \
        messages[0]["content"]
    assert LEAVE_TEXT in messages[1]["content"]
    assert kwargs["temperature"] == 0.0


def test_export_pdf_without_llm_uses_excerpt(nb_env, monkeypatch):
    _fake, _sb = nb_env
    nb_id = _seed_notebook(A)
    monkeypatch.setattr(ex.llm, "available", lambda: False)
    r = client.get(f"/notebooks/{nb_id}/export?format=pdf", headers=A)
    assert r.status_code == 200, r.text
    assert r.content.startswith(b"%PDF")
    _pages, text = _pdf_pages(r.content)
    assert "21 days" in text
    assert "no language model" in text


def test_export_pdf_arabic_is_valid_with_note(nb_env, monkeypatch):
    # The honest PDF limitation: Arabic cannot be rendered by
    # the writer's WinAnsi-only built-in fonts, so the PDF
    # stays valid and carries a clear note — the Word export
    # carries the text.
    _fake, _sb = nb_env
    nb_id = _seed_notebook(A, "arabic.txt", ARABIC_TEXT)
    monkeypatch.setattr(ex.llm, "available", lambda: False)
    r = client.get(f"/notebooks/{nb_id}/export?format=pdf", headers=A)
    assert r.status_code == 200, r.text
    assert r.content.startswith(b"%PDF")
    _pages, text = _pdf_pages(r.content)
    assert "Arabic text" in text
    assert "Latin-only" in text


def test_export_pdf_long_document(nb_env, monkeypatch):
    _fake, _sb = nb_env
    nb_id = _seed_notebook(A, "long.txt", LONG_TEXT)
    monkeypatch.setattr(ex.llm, "available", lambda: False)
    r = client.get(f"/notebooks/{nb_id}/export?format=pdf", headers=A)
    assert r.status_code == 200, r.text
    assert r.content.startswith(b"%PDF")
    pages, text = _pdf_pages(r.content)
    assert pages > 2  # the long document flows over pages
    assert "Photosynthesis" in text


def test_export_pdf_writer_has_no_fpdf_dependency():
    """The PDF writer is zero-dependency: importing
    export_share must not pull fpdf (or fontTools) in —
    the 2026-12-06 bundle fix removed both."""
    assert "fpdf" not in sys.modules
    assert "fontTools" not in sys.modules


# --- 2. Word export ----------------------------------------------------


def test_export_docx_is_valid_zip_with_full_text(llm_env):
    _fake, _sb, _calls = llm_env
    nb_id = _seed_notebook(A)
    r = client.get(f"/notebooks/{nb_id}/export?format=docx", headers=A)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith(
        "application/vnd.openxmlformats-officedocument."
        "wordprocessingml.document")
    assert r.content[:2] == b"PK"
    assert "physics-export.docx" in r.headers["content-disposition"]
    xml = _docx_text(r.content)
    assert "Physics" in xml
    assert "SUMMARY TEXT HERE" in xml
    assert "21 days" in xml


def test_export_docx_keeps_arabic_text(nb_env, monkeypatch):
    _fake, _sb = nb_env
    nb_id = _seed_notebook(A, "arabic.txt", ARABIC_TEXT)
    monkeypatch.setattr(ex.llm, "available", lambda: False)
    r = client.get(f"/notebooks/{nb_id}/export?format=docx", headers=A)
    assert r.status_code == 200, r.text
    assert r.content[:2] == b"PK"
    xml = _docx_text(r.content)
    assert "الإجازة السنوية" in xml


# --- 3. Export errors --------------------------------------------------


def test_export_invalid_format_400(nb_env):
    _fake, _sb = nb_env
    nb_id = _seed_notebook(A)
    for bad in ("txt", "html", ""):
        r = client.get(
            f"/notebooks/{nb_id}/export?format={bad}", headers=A)
        assert r.status_code == 400, (bad, r.text)
    # Case and surrounding whitespace are tolerated.
    r = client.get(f"/notebooks/{nb_id}/export?format=%20PDF%20",
                   headers=A)
    assert r.status_code == 200, r.text
    assert r.content.startswith(b"%PDF")
    # The default (no format) is pdf.
    r = client.get(f"/notebooks/{nb_id}/export", headers=A)
    assert r.status_code == 200, r.text
    assert r.content.startswith(b"%PDF")


def test_export_empty_notebook_400(nb_env):
    _fake, _sb = nb_env
    row = _mk_notebook(A, "Empty")
    for fmt in ("pdf", "docx"):
        r = client.get(
            f"/notebooks/{row['id']}/export?format={fmt}", headers=A)
        assert r.status_code == 400, (fmt, r.text)
        assert r.json()["detail"] == "This notebook has no documents yet."


def test_export_unknown_and_cross_user_404(nb_env):
    _fake, _sb = nb_env
    nb_id = _seed_notebook(A)
    r = client.get("/notebooks/nb-9999/export?format=pdf", headers=A)
    assert r.status_code == 404, r.text
    r = client.get(f"/notebooks/{nb_id}/export?format=pdf", headers=B)
    assert r.status_code == 404, r.text
    r = client.get(f"/notebooks/{nb_id}/export?format=docx", headers=B)
    assert r.status_code == 404, r.text


def test_export_anonymous_503(anon_env):
    _fake, _sb = anon_env
    r = client.get("/notebooks/nb-0001/export?format=pdf")
    assert r.status_code == 503, r.text


# --- 4. Share create + public read -------------------------------------


def test_share_create_and_public_get(nb_env):
    _fake, _sb = nb_env
    nb_id = _seed_notebook(A)
    r = client.post(f"/notebooks/{nb_id}/share", headers=A)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["share_url"] == f"/share/{body['token']}"
    assert len(body["token"]) >= 20
    # The public GET needs no auth at all.
    r = client.get(body["share_url"])
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["notebook"] == {"id": nb_id, "title": "Physics"}
    assert len(data["documents"]) == 1
    doc = data["documents"][0]
    assert doc["doc_id"] == "leave.txt"
    assert doc["title"] == "leave.txt"
    assert "21 days" in doc["text"]


def test_share_create_twice_returns_same_token(nb_env):
    _fake, _sb = nb_env
    nb_id = _seed_notebook(A)
    r1 = client.post(f"/notebooks/{nb_id}/share", headers=A)
    r2 = client.post(f"/notebooks/{nb_id}/share", headers=A)
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json() == r2.json()
    assert len(_fake.share_links) == 1


def test_share_public_get_returns_only_that_notebook(nb_env):
    _fake, _sb = nb_env
    nb1 = _seed_notebook(A, "leave.txt", LEAVE_TEXT, "HR")
    nb2 = _seed_notebook(A, "manual.txt", MANUAL_TEXT, "Devices")
    r = client.post(f"/notebooks/{nb1}/share", headers=A)
    token = r.json()["token"]
    r = client.get(f"/share/{token}")
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["notebook"]["id"] == nb1
    assert [d["doc_id"] for d in data["documents"]] == ["leave.txt"]
    # The other notebook's document never leaks through this token.
    assert not any("thermostat" in d["text"]
                   for d in data["documents"])
    # ...and the other notebook has no share of its own.
    r = client.post(f"/notebooks/{nb2}/share", headers=A)
    assert r.json()["token"] != token


def test_share_public_get_needs_no_auth(nb_env, monkeypatch):
    # The share is created while signed in; the public read
    # then works with auth DISABLED entirely (env vars gone,
    # auth cache cleared) — the token is the only credential.
    # The store was built with explicit args, so it stays
    # enabled; only the auth layer is switched off.
    _fake, _sb = nb_env
    nb_id = _seed_notebook(A)
    token = client.post(f"/notebooks/{nb_id}/share",
                        headers=A).json()["token"]
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    monkeypatch.setattr("problem1_rag.auth._cache", {})
    r = client.get(f"/share/{token}")
    assert r.status_code == 200, r.text
    assert r.json()["notebook"]["id"] == nb_id
    assert "21 days" in r.json()["documents"][0]["text"]


def test_share_public_get_never_calls_owner_rpcs(nb_env):
    """Fix round 3: the public GET reads the notebook and its
    doc_ids DIRECTLY from the tables — the list_notebooks /
    list_notebook_documents RPCs raise 'user mismatch' for a
    service-key call (auth.uid() is NULL), which is exactly
    the live 400. The fake now models that refusal, so a
    regression to the RPC calls fails here."""
    fake, _sb = nb_env
    nb_id = _seed_notebook(A)
    token = client.post(f"/notebooks/{nb_id}/share",
                        headers=A).json()["token"]
    fake.calls.clear()
    r = client.get(f"/share/{token}")
    assert r.status_code == 200, r.text
    assert r.json()["notebook"] == {"id": nb_id, "title": "Physics"}
    assert [d["doc_id"] for d in r.json()["documents"]] == ["leave.txt"]
    rpc_paths = {p for _m, p in fake.calls
                 if p.startswith("/rest/v1/rpc/")}
    assert "/rest/v1/rpc/list_notebooks" not in rpc_paths, rpc_paths
    assert "/rest/v1/rpc/list_notebook_documents" not in rpc_paths, \
        rpc_paths
    assert ("/rest/v1/notebooks") in {p for _m, p in fake.calls}
    assert ("/rest/v1/notebook_documents") in \
        {p for _m, p in fake.calls}


def test_share_unknown_token_404(nb_env):
    _fake, _sb = nb_env
    r = client.get("/share/does-not-exist")
    assert r.status_code == 404, r.text


def test_share_revoke_then_public_get_404(nb_env):
    _fake, _sb = nb_env
    nb_id = _seed_notebook(A)
    token = client.post(f"/notebooks/{nb_id}/share",
                        headers=A).json()["token"]
    r = client.get(f"/share/{token}")
    assert r.status_code == 200, r.text
    r = client.delete(f"/notebooks/{nb_id}/share", headers=A)
    assert r.status_code == 200, r.text
    assert r.json() == {"revoked": True}
    r = client.get(f"/share/{token}")
    assert r.status_code == 404, r.text
    # Revoking again is a 404 (there is no share any more).
    r = client.delete(f"/notebooks/{nb_id}/share", headers=A)
    assert r.status_code == 404, r.text


def test_share_create_revoke_cross_user_404(nb_env):
    _fake, _sb = nb_env
    nb_id = _seed_notebook(A)
    r = client.post(f"/notebooks/{nb_id}/share", headers=B)
    assert r.status_code == 404, r.text
    r = client.post("/notebooks/nb-9999/share", headers=A)
    assert r.status_code == 404, r.text
    token = client.post(f"/notebooks/{nb_id}/share",
                        headers=A).json()["token"]
    r = client.delete(f"/notebooks/{nb_id}/share", headers=B)
    assert r.status_code == 404, r.text
    # B's revoke did not touch A's link.
    r = client.get(f"/share/{token}")
    assert r.status_code == 200, r.text
    r = client.delete("/notebooks/nb-9999/share", headers=A)
    assert r.status_code == 404, r.text


def test_share_anonymous_503(anon_env):
    _fake, _sb = anon_env
    r = client.post("/notebooks/nb-0001/share")
    assert r.status_code == 503, r.text
    r = client.delete("/notebooks/nb-0001/share")
    assert r.status_code == 503, r.text


# --- 5. Store round-trip ------------------------------------------------


def test_share_link_store_round_trip(nb_env):
    fake, sb = nb_env
    row = _mk_notebook(A, "Physics")
    nb_id = row["id"]
    assert sb.get_share_link_by_notebook(nb_id, "user-a",
                                         "user-a") is None
    assert sb.get_share_link("no-such-token") is None
    created = sb.create_share_link("tok-1", nb_id, "user-a", "user-a")
    assert created["token"] == "tok-1"
    assert created["notebook_id"] == nb_id
    found = sb.get_share_link_by_notebook(nb_id, "user-a", "user-a")
    assert found["token"] == "tok-1"
    assert sb.get_share_link("tok-1")["notebook_id"] == nb_id
    # The other user sees nothing.
    assert sb.get_share_link_by_notebook(nb_id, "user-b",
                                         "user-b") is None
    deleted = sb.delete_share_link(nb_id, "user-a", "user-a")
    assert deleted["token"] == "tok-1"
    assert sb.get_share_link("tok-1") is None
    assert sb.delete_share_link(nb_id, "user-a", "user-a") is None
    assert fake.share_links == {}


# --- 6. Static SQL guard: the 75-fix-2 live bug ------------------------
# Live 2026-12-05 the Add button did nothing: an RPC's RETURNS
# TABLE out-parameters collided with bare column references in
# its body. The share RPCs return plain column names (like the
# decision-75 RPCs, so the fake and the store agree on keys),
# and every column reference in their bodies must be qualified
# with its table name.
def test_share_sql_has_no_bare_column_refs():
    sql = (Path(__file__).resolve().parents[2] / "migrations"
           / "supabase_schema_80_share_links.sql").read_text()
    for fn in ("create_share_link", "get_share_link_by_notebook",
               "get_share_link", "delete_share_link"):
        start = sql.index(
            f"create or replace function public.{fn}(")
        end = sql.index("$$;", start)
        body = sql[start:end]
        for col in ("user_id", "notebook_id", "token"):
            bare = _re.findall(r"(?<![\w.])" + col + r"\s*=\s*p_",
                               body)
            assert bare == [], (fn, col, bare)
        for needle in ("share_links.user_id",
                       "share_links.notebook_id"):
            assert needle in body, (fn, needle)
