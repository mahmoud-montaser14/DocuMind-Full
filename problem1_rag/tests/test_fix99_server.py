"""§99 — server fix round, problem1 side: F-19 delete everywhere.

Mahmoud's decision 2 (2026-12-07): deleting a Studio saved
output deletes EVERYWHERE — the notebook membership AND the
underlying library document (Supabase row + Storage object +
in-memory index + disk file), exactly like DELETE
/qa/documents/{doc_id}. The §98 contract ("the document stays
in the library", harness check 406) is superseded by this
decision; see docs/decisions.md §99.

No network, no real Supabase: the FakeSupabase from
test_supabase_store answers the RPCs and Storage.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import app as qa_app
from problem1_rag import notebooks as nb
from problem1_rag.tests.test_audio_overview import (
    A, B, _mk_notebook, _seed_notebook, _upload, ao_env,  # noqa: F401
)
from problem1_rag.tests.test_fix97_server import (
    _outputs, _seed_mindmap_output, _seed_research_output,
)

app = FastAPI()
app.include_router(qa_app.router)
app.include_router(nb.router)
client = TestClient(app)


def _library_ids(headers):
    r = client.get("/qa/documents", headers=headers)
    assert r.status_code == 200, r.text
    return [d["doc_id"] for d in r.json()["documents"]]


def _notebook_ids(headers, nb_id):
    r = client.get(f"/notebooks/{nb_id}/documents", headers=headers)
    assert r.status_code == 200, r.text
    return r.json()["documents"]


def test_studio_output_delete_removes_library_document(
        ao_env, monkeypatch):
    """§99 F-19: DELETE a saved mindmap output — {ok: true},
    and the output is gone EVERYWHERE: the outputs list, the
    notebook's documents, the library list, and opening it
    404s. The notebook's plain source doc survives in both
    the notebook and the library."""
    nb_id, listed = _seed_mindmap_output(monkeypatch)
    out_id = listed["id"]
    assert out_id in _library_ids(A), _library_ids(A)
    assert out_id in _notebook_ids(A, nb_id)
    r = client.delete(
        f"/notebooks/{nb_id}/studio/outputs/{out_id}", headers=A)
    assert r.status_code == 200, r.text
    assert r.json() == {"ok": True}, r.json()
    assert _outputs(A, nb_id) == []
    assert out_id not in _notebook_ids(A, nb_id)
    assert out_id not in _library_ids(A), _library_ids(A)
    r = client.get(
        f"/notebooks/{nb_id}/studio/outputs/{out_id}", headers=A)
    assert r.status_code == 404, r.text
    # The plain source doc is untouched, in both places.
    assert "leave.txt" in _library_ids(A)
    assert "leave.txt" in _notebook_ids(A, nb_id)


def test_studio_output_delete_research_report_removes_library(
        ao_env):
    """§99 F-19, research reports: the same everywhere-delete
    — a saved research report leaves the library too, not
    just the notebook."""
    nb_id, output_id, _text = _seed_research_output()
    assert output_id in _library_ids(A), _library_ids(A)
    r = client.delete(
        f"/notebooks/{nb_id}/studio/outputs/{output_id}", headers=A)
    assert r.status_code == 200, r.text
    assert output_id not in _library_ids(A), _library_ids(A)
    assert output_id not in _notebook_ids(A, nb_id)
    assert _outputs(A, nb_id) == []


def test_studio_output_delete_foreign_404_library_survives(
        ao_env, monkeypatch):
    """§99 F-19, ownership: another user deleting the output
    404s and the owner's library copy survives — the
    everywhere-delete is still owner-scoped."""
    nb_id, listed = _seed_mindmap_output(monkeypatch)
    r = client.delete(
        f"/notebooks/{nb_id}/studio/outputs/{listed['id']}", headers=B)
    assert r.status_code == 404, r.text
    assert listed["id"] in _library_ids(A), _library_ids(A)
    assert _outputs(A, nb_id)[0]["id"] == listed["id"]


def test_studio_output_delete_non_output_doc_404_library_survives(
        ao_env, monkeypatch):
    """§99 F-19, scope: DELETE on a plain notebook doc still
    404s — the everywhere-delete applies to Studio outputs
    only, never to an ordinary library document."""
    nb_id, listed = _seed_mindmap_output(monkeypatch)
    r = client.delete(f"/notebooks/{nb_id}/studio/outputs/leave.txt",
                      headers=A)
    assert r.status_code == 404, r.text
    assert "leave.txt" in _library_ids(A)
    assert "leave.txt" in _notebook_ids(A, nb_id)
    assert _outputs(A, nb_id)[0]["id"] == listed["id"]
