"""Libraries phase 6 — compare/research router tests (TestClient).

No network: the router's service is replaced with a
UnifiedLibrarySearch built on the fake providers from
test_libraries_service, and the LLM is monkeypatched to a fake
chat (expansion -> JSON, synthesis/comparison -> canned text).
Covers the spec §11 response shape for both new endpoints,
request validation, partial-failure surfacing, and the no-LLM
fallback through HTTP.
"""
import json
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries import router as lib_router
from problem1_rag.libraries.providers import LibraryProviderError
from problem1_rag.libraries.service import UnifiedLibrarySearch
from problem1_rag.tests.test_libraries_compare import (
    POS_A, POS_B, _chat_disagreement,
)
from problem1_rag.tests.test_libraries_research import _FakeChat
from problem1_rag.tests.test_libraries_service import (
    FakeProvider, _settings, _two_providers,
)


def _client_with(shamela=None, turath=None, settings=None):
    settings = settings or _settings()
    providers = {}
    if shamela is not None:
        providers["shamela"] = shamela
    if turath is not None:
        providers["turath"] = turath
    lib_router._set_service(
        UnifiedLibrarySearch(settings=settings, providers=providers))
    app = FastAPI()
    app.include_router(lib_router.router)
    return TestClient(app)


@pytest.fixture(autouse=True)
def _reset_service(monkeypatch):
    yield
    lib_router._set_service(None)


def _with_fake_llm(monkeypatch, chat):
    monkeypatch.setattr(lib_router, "_llm_for_request",
                        lambda: (chat, True))


def test_compare_returns_spec_shape(monkeypatch):
    settings = _settings()
    shamela, turath = _two_providers(settings)
    shamela._results = [POS_A]
    turath._results = [POS_B]
    client = _client_with(shamela, turath, settings)
    _with_fake_llm(monkeypatch, _chat_disagreement)
    resp = client.post("/libraries/compare", json={
        "question": "ما هي شروط صحة البيع؟", "source_scope": "all"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["request_id"]
    assert body["question"] == "ما هي شروط صحة البيع؟"
    assert body["source_scope"] == "all"
    assert body["disagreement_found"] is True
    assert body["sections"]["القول الأول ومصدره"]
    assert body["sections"]["أوجه الاختلاف"]
    assert len(body["groups"]) == 2
    assert body["groups"][0]["edition_note"]
    assert len(body["citations"]) == 2
    assert body["providers"]["shamela"]["status"] == "success"
    assert body["providers"]["turath"]["status"] == "success"
    assert body["partial_failure"] is False
    assert body["insufficient_evidence"] is False
    assert body["citations_verified"] is True


def test_compare_partial_failure_still_200(monkeypatch):
    settings = _settings()
    dead = FakeProvider(
        "shamela", settings,
        error=LibraryProviderError("shamela", "HTTP 500"))
    turath = FakeProvider("turath", settings, results=[POS_B])
    client = _client_with(dead, turath, settings)
    _with_fake_llm(monkeypatch, _chat_disagreement)
    resp = client.post("/libraries/compare", json={
        "question": "ما هي شروط صحة البيع؟"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["partial_failure"] is True
    assert body["providers"]["shamela"]["status"] == "error"
    assert "Traceback" not in resp.text


def test_compare_validation_errors(monkeypatch):
    settings = _settings()
    shamela, turath = _two_providers(settings)
    client = _client_with(shamela, turath, settings)
    _with_fake_llm(monkeypatch, _chat_disagreement)
    assert client.post("/libraries/compare",
                       json={"question": ""}).status_code == 422
    assert client.post("/libraries/compare", json={
        "question": "سؤال", "source_scope": "x"}).status_code == 422
    assert client.post("/libraries/compare", json={
        "question": "سؤال", "limit": 21}).status_code == 422


def test_compare_no_llm_fallback(monkeypatch):
    settings = _settings()
    shamela, turath = _two_providers(settings)
    shamela._results = [POS_A]
    turath._results = [POS_B]
    client = _client_with(shamela, turath, settings)
    monkeypatch.setattr(lib_router, "_llm_for_request",
                        lambda: (None, False))
    resp = client.post("/libraries/compare", json={
        "question": "ما هي شروط صحة البيع؟"})
    assert resp.status_code == 200
    body = resp.json()
    assert "غير متاح" in body["comparison"]
    assert len(body["groups"]) == 2
    assert body["disagreement_found"] is None


def test_research_returns_spec_shape(monkeypatch):
    settings = _settings()
    shamela, turath = _two_providers(settings)
    shamela._results = [POS_A]
    turath._results = [POS_B]
    client = _client_with(shamela, turath, settings)
    _with_fake_llm(monkeypatch, _FakeChat())
    resp = client.post("/libraries/research", json={
        "topic": "شروط صحة البيع", "source_scope": "all"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["request_id"]
    assert body["topic"] == "شروط صحة البيع"
    # Retrieval fix: the expansion seed is the extracted
    # search topic in NORMALISED spelling — queries_used
    # carries what the providers actually saw, while "topic"
    # above keeps the user's own wording.
    assert body["queries_used"][0] == "شروط صحه البيع"
    assert body["search_topic"] == "شروط صحه البيع"
    assert body["searches_run"] == len(body["queries_used"])
    assert body["searches_run"] >= 1
    assert len(body["themes"]) == 2
    assert body["themes"][0]["title"] == "شروط البيع"
    assert len(body["bibliography"]) == 2
    assert {b["evidence_id"] for b in body["bibliography"]} == {
        "L1", "L2"}
    assert len(body["groups"]) == 2
    assert "ليس تغطية شاملة" in body["coverage_note"]
    assert body["providers"]["shamela"]["status"] == "success"
    assert body["partial_failure"] is False
    assert body["citations_verified"] is True


def test_research_request_counts_are_honoured(monkeypatch):
    settings = _settings()
    shamela, turath = _two_providers(settings)
    shamela._results = [POS_A]
    turath._results = [POS_B]
    client = _client_with(shamela, turath, settings)
    _with_fake_llm(monkeypatch, _FakeChat(
        proposals=["شروط البيع", "صحة البيع", "أحكام البيع"]))
    resp = client.post("/libraries/research", json={
        "topic": "شروط صحة البيع", "max_searches": 2,
        "max_candidates": 5, "max_tokens": 512})
    assert resp.status_code == 200
    assert resp.json()["searches_run"] == 2


def test_research_validation_errors(monkeypatch):
    settings = _settings()
    shamela, turath = _two_providers(settings)
    client = _client_with(shamela, turath, settings)
    _with_fake_llm(monkeypatch, _FakeChat())
    assert client.post("/libraries/research",
                       json={"topic": ""}).status_code == 422
    assert client.post("/libraries/research", json={
        "topic": "موضوع", "max_searches": 11}).status_code == 422
    assert client.post("/libraries/research", json={
        "topic": "موضوع", "max_tokens": 100}).status_code == 422
    assert client.post("/libraries/research", json={
        "topic": "موضوع", "source_scope": "x"}).status_code == 422


def test_research_partial_failure_still_200(monkeypatch):
    settings = _settings()
    dead = FakeProvider(
        "turath", settings,
        error=LibraryProviderError("turath", "down"))
    shamela = FakeProvider("shamela", settings, results=[POS_A])
    client = _client_with(shamela, dead, settings)
    _with_fake_llm(monkeypatch, _FakeChat())
    resp = client.post("/libraries/research", json={
        "topic": "شروط صحة البيع"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["partial_failure"] is True
    assert body["providers"]["turath"]["status"] == "error"
    assert body["summary"] is not None


# -- DeepThink ---------------------------------------------------------------
# The router injects only the plain chat; the reasoning call
# itself is faked at the generate_with_reasoning seam (the
# module attribute the workflows import at call time).

def _with_fake_reasoning(monkeypatch, thinking="تفكير حول المقارنة."):
    def _fake_generate(messages, **kwargs):
        chat = kwargs["chat"]
        content = chat(messages, temperature=0.0, timeout_s=25.0,
                       max_attempts=1, min_interval=0.0)
        return content, thinking, "ok"

    monkeypatch.setattr(
        "problem1_rag.libraries.reasoning.generate_with_reasoning",
        _fake_generate)


def test_compare_bad_deepthink_effort_is_400(monkeypatch):
    settings = _settings()
    shamela, turath = _two_providers(settings)
    client = _client_with(shamela, turath, settings)
    _with_fake_llm(monkeypatch, _chat_disagreement)
    assert client.post("/libraries/compare", json={
        "question": "سؤال", "deepthink": True,
        "deepthink_effort": "bogus"}).status_code == 400


def test_research_bad_deepthink_effort_is_400(monkeypatch):
    settings = _settings()
    shamela, turath = _two_providers(settings)
    client = _client_with(shamela, turath, settings)
    _with_fake_llm(monkeypatch, _FakeChat())
    assert client.post("/libraries/research", json={
        "topic": "موضوع", "deepthink": True,
        "deepthink_effort": "extreme"}).status_code == 400


def test_compare_deepthink_fields_surface(monkeypatch):
    settings = _settings()
    shamela, turath = _two_providers(settings)
    shamela._results = [POS_A]
    turath._results = [POS_B]
    client = _client_with(shamela, turath, settings)
    _with_fake_llm(monkeypatch, _chat_disagreement)
    _with_fake_reasoning(monkeypatch)
    resp = client.post("/libraries/compare", json={
        "question": "ما هي شروط صحة البيع؟",
        "deepthink": True, "deepthink_effort": "medium"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["thinking"] == "تفكير حول المقارنة."
    assert body["deepthink_status"] == "ok"
    assert body["deepthink_effort"] == "medium"
    assert body["disagreement_found"] is True


def test_research_deepthink_fields_surface(monkeypatch):
    settings = _settings()
    shamela, turath = _two_providers(settings)
    shamela._results = [POS_A]
    turath._results = [POS_B]
    client = _client_with(shamela, turath, settings)
    _with_fake_llm(monkeypatch, _FakeChat())
    _with_fake_reasoning(monkeypatch, thinking="تفكير حول البحث.")
    resp = client.post("/libraries/research", json={
        "topic": "شروط صحة البيع", "deepthink": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["thinking"] == "تفكير حول البحث."
    assert body["deepthink_status"] == "ok"
    assert body["deepthink_effort"] == "high"
    assert body["summary"] is not None


def test_compare_no_deepthink_fields_are_null(monkeypatch):
    settings = _settings()
    shamela, turath = _two_providers(settings)
    shamela._results = [POS_A]
    turath._results = [POS_B]
    client = _client_with(shamela, turath, settings)
    _with_fake_llm(monkeypatch, _chat_disagreement)
    resp = client.post("/libraries/compare", json={
        "question": "ما هي شروط صحة البيع؟"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["thinking"] is None
    assert body["deepthink_status"] is None
    assert body["deepthink_effort"] is None
