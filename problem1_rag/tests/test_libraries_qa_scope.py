"""Libraries phases 4–5 — /qa/ask `libraries` scope end-to-end
(TestClient, mocked library service + mocked LLM).

Covers: the scope contract (request/response fields), provider
filtering by source_scope, book_id passthrough, validation of
the new scope fields, and — as regressions — that the existing
library / notebook scopes behave exactly as before.
"""
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag import app as qa_app
from problem1_rag.libraries import router as lib_router
from problem1_rag.libraries.schema import LibraryResult
from problem1_rag.tests.test_libraries_service import (
    FakeProvider, _service, _settings,
)

app = FastAPI()
app.include_router(qa_app.router)
client = TestClient(app)

QUERY = "ما هي شروط صحة البيع؟"
RELEVANT = LibraryResult(
    source_library="shamela", book_id="6336",
    book_title="التحبير شرح التحرير", author="المرداوي",
    volume=3, page=1056, printed_page=1056,
    text="شروط صحة البيع سبعة عند الفقهاء.",
    source_url="https://shamela.ws/book/6336/1055",
    citation_status="verified")
RELEVANT_TURATH = LibraryResult(
    source_library="turath", book_id="842", book_title="كتاب البيع",
    author="ابن قدامة", volume=1, page=50, printed_page=50,
    text="شروط صحة البيع سبعة عند الفقهاء.",
    source_url="https://app.turath.io/book/842",
    citation_status="verified")


@pytest.fixture(autouse=True)
def _reset_library_service():
    yield
    lib_router._set_service(None)


def _install_service(monkeypatch, shamela=None, turath=None):
    settings = _settings()
    providers = {}
    if shamela is not None:
        providers["shamela"] = shamela
    if turath is not None:
        providers["turath"] = turath
    lib_router._set_service(_service(settings, **providers))
    return settings


def _fake_llm(monkeypatch):
    monkeypatch.setattr("problem1_rag.app.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem1_rag.app.llm.chat",
        lambda messages, **kwargs: "شروط صحة البيع سبعة [L1].")
    # The prompt guard needs no key: pin it to None so the test
    # never depends on the agent's live guard state.
    monkeypatch.setattr("problem3_agent.llm.guard_score",
                        lambda q: None)


def _ask(body):
    return client.post("/qa/ask", json=body)


def test_libraries_scope_all_end_to_end(monkeypatch):
    _install_service(
        monkeypatch,
        shamela=FakeProvider("shamela", _settings(),
                             results=[RELEVANT]),
        turath=FakeProvider("turath", _settings(),
                            results=[RELEVANT_TURATH]))
    _fake_llm(monkeypatch)
    r = _ask({"question": QUERY,
              "scope": {"type": "libraries", "source_scope": "all"}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["mode"] == "libraries"
    assert body["abstained"] is False
    assert body["free_fallback"] is False
    assert "[L1]" in body["answer"]
    assert body["scope"] == {"type": "libraries",
                             "source_scope": "all", "book_id": None}
    assert body["citations"][0]["evidence_id"] == "L1"
    # Both books are cited; L1 is the Turath result — with
    # identical passage text, its title "كتاب البيع" matches a
    # query token ("البيع") while "التحبير شرح التحرير" matches
    # none, so the title boost ranks it first. That is the
    # designed behaviour, pinned here.
    assert {c["book_title"] for c in body["citations"]} == {
        "التحبير شرح التحرير", "كتاب البيع"}
    assert body["retrieved"][0]["book_title"] == "كتاب البيع"
    assert len(body["retrieved"]) == 2
    assert {d["source_library"] for d in body["retrieved"]} == {
        "shamela", "turath"}
    assert body["libraries"]["partial_failure"] is False
    assert body["libraries"]["providers"]["shamela"]["status"] == "success"
    assert body["libraries"]["providers"]["turath"]["status"] == "success"
    assert body["citations_verified"] is True
    assert body["insufficient_evidence"] is False
    assert body["best_score"] > 0.10


def test_libraries_scope_turath_only(monkeypatch):
    shamela = FakeProvider("shamela", _settings(), results=[RELEVANT])
    turath = FakeProvider("turath", _settings(),
                          results=[RELEVANT_TURATH])
    _install_service(monkeypatch, shamela=shamela, turath=turath)
    _fake_llm(monkeypatch)
    r = _ask({"question": QUERY,
              "scope": {"type": "libraries", "source_scope": "turath"}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["mode"] == "libraries"
    assert {d["source_library"] for d in body["retrieved"]} == {"turath"}
    assert "turath" in body["libraries"]["providers"]
    assert "shamela" not in body["libraries"]["providers"]
    assert shamela.calls == []  # the out-of-scope provider is untouched


def test_libraries_scope_book_id_passed_to_provider(monkeypatch):
    shamela = FakeProvider("shamela", _settings(), results=[RELEVANT])
    _install_service(monkeypatch, shamela=shamela)
    _fake_llm(monkeypatch)
    r = _ask({"question": QUERY,
              "scope": {"type": "libraries", "source_scope": "shamela",
                        "book_id": "6336"}})
    assert r.status_code == 200, r.text
    assert shamela.calls and shamela.calls[0]["book_id"] == "6336"
    assert r.json()["scope"]["book_id"] == "6336"


def test_libraries_scope_insufficient_evidence_abstains(monkeypatch):
    off_topic = LibraryResult(
        source_library="turath", book_id="2", book_title="كتاب النجوم",
        author="آخر", page=3,
        text="حديث عن النجوم والكواكب البعيدة.",
        source_url="https://app.turath.io/book/2",
        citation_status="verified")
    _install_service(
        monkeypatch,
        turath=FakeProvider("turath", _settings(), results=[off_topic]))
    _fake_llm(monkeypatch)
    r = _ask({"question": QUERY,
              "scope": {"type": "libraries", "source_scope": "turath"}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["mode"] == "libraries"
    assert body["abstained"] is True
    assert "غير كافية" in body["answer"]
    assert body["citations"] == []


def test_libraries_scope_invalid_source_scope_is_400(monkeypatch):
    _fake_llm(monkeypatch)
    r = _ask({"question": QUERY,
              "scope": {"type": "libraries", "source_scope": "all-books"}})
    assert r.status_code == 400


def test_unknown_scope_type_still_400(monkeypatch):
    _fake_llm(monkeypatch)
    r = _ask({"question": QUERY, "scope": {"type": "magical"}})
    assert r.status_code == 400


def test_library_scope_empty_store_still_400(monkeypatch):
    # Regression: the libraries branch must not hijack the
    # document-library path. The module-level store is shared
    # with other test files, so the expectation is
    # order-independent: either the empty-library 400 (store
    # empty) or a 200 whose mode is NOT "libraries" (store
    # seeded by an earlier test file).
    _fake_llm(monkeypatch)
    r = _ask({"question": "How many days of annual leave?"})
    if r.status_code == 400:
        assert "No documents uploaded yet." in r.json()["detail"]
    else:
        assert r.status_code == 200
        assert r.json()["mode"] != "libraries"


def test_notebook_scope_without_id_still_400(monkeypatch):
    _fake_llm(monkeypatch)
    r = _ask({"question": QUERY, "scope": {"type": "notebook"}})
    assert r.status_code == 400


# -- DeepThink ---------------------------------------------------------------

def _with_fake_reasoning(monkeypatch):
    def _fake_generate(messages, **kwargs):
        chat = kwargs["chat"]
        content = chat(messages, temperature=0.0, timeout_s=25.0,
                       max_attempts=1, min_interval=0.0)
        return content, "تفكير حول شروط البيع.", "ok"

    monkeypatch.setattr(
        "problem1_rag.libraries.reasoning.generate_with_reasoning",
        _fake_generate)


def test_libraries_scope_bad_deepthink_effort_is_400(monkeypatch):
    _install_service(
        monkeypatch,
        shamela=FakeProvider("shamela", _settings(),
                             results=[RELEVANT]),
        turath=FakeProvider("turath", _settings(),
                            results=[RELEVANT_TURATH]))
    _fake_llm(monkeypatch)
    r = _ask({"question": QUERY, "deepthink": True,
              "deepthink_effort": "bogus",
              "scope": {"type": "libraries", "source_scope": "all"}})
    assert r.status_code == 400


def test_libraries_scope_deepthink_surfaces_thinking(monkeypatch):
    _install_service(
        monkeypatch,
        shamela=FakeProvider("shamela", _settings(),
                             results=[RELEVANT]),
        turath=FakeProvider("turath", _settings(),
                            results=[RELEVANT_TURATH]))
    _fake_llm(monkeypatch)
    _with_fake_reasoning(monkeypatch)
    r = _ask({"question": QUERY, "deepthink": True,
              "scope": {"type": "libraries", "source_scope": "all"}})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "libraries"
    assert body["thinking"] == "تفكير حول شروط البيع."
    assert body["deepthink_status"] == "ok"
    assert body["deepthink_effort"] == "high"
    assert "[L1]" in body["answer"]


def test_libraries_scope_no_deepthink_fields_are_null(monkeypatch):
    _install_service(
        monkeypatch,
        shamela=FakeProvider("shamela", _settings(),
                             results=[RELEVANT]),
        turath=FakeProvider("turath", _settings(),
                            results=[RELEVANT_TURATH]))
    _fake_llm(monkeypatch)
    r = _ask({"question": QUERY,
              "scope": {"type": "libraries", "source_scope": "all"}})
    assert r.status_code == 200
    body = r.json()
    assert body["thinking"] is None
    assert body["deepthink_status"] is None
    assert body["deepthink_effort"] is None


def test_libraries_scope_deepthink_ignored_for_library_scope(
        monkeypatch):
    # The fields are ignored outside the libraries scope: a bad
    # effort on a plain library ask is never a deepthink 400.
    # (The ask itself may still 400 for an empty store — that
    # 400 is about the store, not the effort.)
    _fake_llm(monkeypatch)
    r = _ask({"question": QUERY, "deepthink": True,
              "deepthink_effort": "bogus"})
    if r.status_code == 400:
        assert "deepthink_effort" not in r.json()["detail"]
    else:
        assert r.status_code == 200
        assert r.json()["mode"] != "libraries"
