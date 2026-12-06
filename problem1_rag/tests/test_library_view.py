"""Decision 87 tests — Library view (server side).

GET /qa/documents enriches each row with `name` (original
filename) and `added_at` (YYYY-MM-DD, from Supabase
documents.created_at) when Supabase is enabled — the
in-memory store only knows doc_id + chunk count. Enrichment
is fail-open, and the delete-then-list + library link-add
contracts are pinned here (the client renders them in the
Library view; the harness drives the UI).
"""
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag import app as qa_app
from problem1_rag.supabase_store import SupabaseError
from problem1_rag.tests.test_auth import (
    A, _clear_state, _upload, anon_env, auth_env, client)

PAGE_TEXT = "Example page text. " * 50
PAGE_URL = "https://example.com/article"


def _list(auth_headers):
    r = client.get("/qa/documents", headers=auth_headers)
    assert r.status_code == 200, r.text
    return r.json()


def test_list_enriches_name_and_added_date(auth_env, monkeypatch):
    fake, sb = auth_env
    assert _upload(A).status_code == 200
    monkeypatch.setattr(sb, "live_documents", lambda user_id, token=None: [
        {"doc_id": "notes.txt", "original_name": "My Notes.txt",
         "created_at": "2026-12-01T10:00:00+00:00"}])
    docs = _list(A)["documents"]
    assert docs == [{"doc_id": "notes.txt", "chunks": 1,
                     "name": "My Notes.txt", "added_at": "2026-12-01"}]


def test_list_enrichment_only_matches_known_rows(auth_env, monkeypatch):
    """A doc with no Supabase row (local-only) still lists —
    just without name/added_at."""
    fake, sb = auth_env
    assert _upload(A).status_code == 200
    assert _upload(A, filename="other.txt").status_code == 200
    monkeypatch.setattr(sb, "live_documents", lambda user_id, token=None: [
        {"doc_id": "notes.txt", "original_name": "My Notes.txt",
         "created_at": "2026-12-01T10:00:00+00:00"}])
    docs = {d["doc_id"]: d for d in _list(A)["documents"]}
    assert docs["notes.txt"]["name"] == "My Notes.txt"
    assert docs["notes.txt"]["added_at"] == "2026-12-01"
    assert "name" not in docs["other.txt"]
    assert "added_at" not in docs["other.txt"]


def test_list_enrichment_fails_open(auth_env, monkeypatch):
    fake, sb = auth_env
    assert _upload(A).status_code == 200

    def _boom(user_id, token=None):
        raise SupabaseError("fake down")

    monkeypatch.setattr(sb, "live_documents", _boom)
    docs = _list(A)["documents"]
    assert docs == [{"doc_id": "notes.txt", "chunks": 1}]


def test_list_no_enrichment_without_supabase(anon_env):
    assert _upload({}).status_code == 200
    docs = _list({})["documents"]
    assert docs == [{"doc_id": "notes.txt", "chunks": 1}]


def test_delete_then_list_removes_doc_and_chunks(auth_env):
    fake, sb = auth_env
    assert _upload(A).status_code == 200
    assert _upload(A, filename="other.txt").status_code == 200
    before = _list(A)
    assert before["total_documents"] == 2
    assert before["total_chunks"] == 2
    r = client.delete("/qa/documents/notes.txt", headers=A)
    assert r.status_code == 200, r.text
    after = _list(A)
    assert [d["doc_id"] for d in after["documents"]] == ["other.txt"]
    assert after["total_documents"] == 1
    assert after["total_chunks"] == 1


def test_library_link_add_ingests_page(auth_env, monkeypatch):
    fake, sb = auth_env
    monkeypatch.setattr(
        qa_app, "_fetch_link_content",
        lambda url, http_get=None, yt_api=None: (PAGE_TEXT, "page", None, None))
    r = client.post("/qa/links", headers=A, json={"url": PAGE_URL})
    assert r.status_code == 200, r.text
    assert r.json()["refreshed"] is False
    assert r.json()["source"] == "page"
    doc_id = r.json()["doc_id"]
    assert doc_id in [d["doc_id"] for d in _list(A)["documents"]]
    # Re-adding the same URL refreshes instead of duplicating.
    r = client.post("/qa/links", headers=A, json={"url": PAGE_URL})
    assert r.status_code == 200, r.text
    assert r.json()["refreshed"] is True
    assert r.json()["doc_id"] == doc_id
    assert [d["doc_id"] for d in _list(A)["documents"]].count(doc_id) == 1


def test_library_link_add_fetch_failure_is_502(auth_env, monkeypatch):
    fake, sb = auth_env

    def _boom(url, http_get=None, yt_api=None):
        raise httpx.HTTPError("fake down")

    monkeypatch.setattr(qa_app, "_fetch_link_content", _boom)
    r = client.post("/qa/links", headers=A, json={"url": PAGE_URL})
    assert r.status_code == 502, r.text
    assert _list(A)["documents"] == []


def test_library_link_add_bad_url_is_400(auth_env):
    fake, sb = auth_env
    r = client.post("/qa/links", headers=A, json={"url": "not-a-url"})
    assert r.status_code == 400, r.text
    assert _list(A)["documents"] == []
