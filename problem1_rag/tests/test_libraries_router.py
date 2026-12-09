"""Libraries phase 3 — router tests (TestClient, fake service).

No network: the router's service is replaced with a
UnifiedLibrarySearch built on the fake providers from
test_libraries_service. Covers the four mounted endpoints, request
validation, partial-failure surfacing, and the response shape of
spec §11 (request_id, providers{status}, pagination).
"""
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries import config as lib_config
from problem1_rag.libraries import router as lib_router
from problem1_rag.libraries.providers import LibraryProviderError
from problem1_rag.libraries.service import UnifiedLibrarySearch
from problem1_rag.tests.test_libraries_service import (
    FakeProvider, _result, _settings, _two_providers,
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
def _reset_service():
    yield
    lib_router._set_service(None)


def test_providers_lists_capabilities():
    settings = _settings()
    shamela, turath = _two_providers(settings)
    client = _client_with(shamela, turath, settings)
    resp = client.get("/libraries/providers")
    assert resp.status_code == 200
    body = resp.json()
    assert body["request_id"]
    by_name = {p["name"]: p for p in body["providers"]}
    assert by_name["shamela"]["enabled"] is True
    assert by_name["shamela"]["capabilities"]["search_books"] is True
    # The fakes declare every capability True; the REAL adapters'
    # honest capability flags are asserted in
    # test_libraries_adapters.py (Shamela: no get_book_info/author).
    assert by_name["shamela"]["capabilities"]["get_book_info"] is True
    assert by_name["turath"]["capabilities"]["get_book_info"] is True
    assert by_name["turath"]["base_url"] == "https://turath.example"
    assert body["defaults"]["max_results"] == 10


def test_search_both_returns_spec_shape():
    settings = _settings()
    shamela, turath = _two_providers(settings)
    client = _client_with(shamela, turath, settings)
    resp = client.post("/libraries/search", json={
        "query": "شروط صحة البيع", "source_scope": "all"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["request_id"]
    assert body["query"] == "شروط صحة البيع"
    assert body["source_scope"] == "all"
    assert len(body["results"]) == 2
    assert body["results"][0]["source_library"] == "shamela"
    assert body["results"][1]["source_library"] == "turath"
    assert body["providers"]["shamela"]["status"] == "success"
    assert body["providers"]["shamela"]["count"] == 1
    assert body["providers"]["turath"]["total"] == 4869
    assert body["pagination"]["shamela"]["next_cursor"] == "cursor-abc"
    assert body["cache_hit"] is False


def test_search_second_call_is_cache_hit():
    settings = _settings()
    shamela, turath = _two_providers(settings)
    client = _client_with(shamela, turath, settings)
    client.post("/libraries/search", json={"query": "سؤال مكرر"})
    resp = client.post("/libraries/search", json={"query": "سؤال مكرر"})
    assert resp.json()["cache_hit"] is True


def test_search_scope_and_book_filter():
    settings = _settings()
    shamela, turath = _two_providers(settings)
    client = _client_with(shamela, turath, settings)
    resp = client.post("/libraries/search", json={
        "query": "سؤال", "source_scope": "turath", "book_id": "842"})
    body = resp.json()
    assert [r["source_library"] for r in body["results"]] == ["turath"]
    assert set(body["providers"]) == {"turath"}
    assert turath.calls[0]["book_id"] == "842"


def test_search_partial_failure_still_200():
    settings = _settings()
    shamela, _ = _two_providers(settings)
    dead = FakeProvider(
        "turath", settings,
        error=LibraryProviderError("turath", "HTTP 500 on GET /search"))
    client = _client_with(shamela, dead, settings)
    resp = client.post("/libraries/search", json={"query": "سؤال"})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["results"]) == 1
    assert body["providers"]["turath"]["status"] == "error"
    assert body["providers"]["turath"]["error"]
    assert "Traceback" not in resp.text
    assert "turath" in body["providers"]["turath"]["error"]


def test_search_validation_errors():
    settings = _settings()
    shamela, turath = _two_providers(settings)
    client = _client_with(shamela, turath, settings)
    # Empty query: pydantic 422.
    assert client.post("/libraries/search",
                       json={"query": ""}).status_code == 422
    # Unknown scope: pydantic 422.
    assert client.post("/libraries/search", json={
        "query": "سؤال", "source_scope": "all-books"}).status_code == 422
    # Whitespace-only query: service-level 400, safe message.
    resp = client.post("/libraries/search", json={"query": "   "})
    assert resp.status_code == 400
    assert "empty" in resp.json()["detail"]
    # Limit over 20: pydantic 422.
    assert client.post("/libraries/search", json={
        "query": "سؤال", "limit": 21}).status_code == 422


def test_read_found_and_not_found():
    settings = _settings()
    page = _result("turath", "17616", "نص الصفحة",
                   book_title="مختصر صحيح مسلم", page=128,
                   digital_page_id=141)
    turath = FakeProvider("turath", settings, page_result=page)
    shamela = FakeProvider("shamela", settings)
    client = _client_with(shamela, turath, settings)
    resp = client.post("/libraries/read", json={
        "source_library": "turath", "book_id": "17616",
        "page_id": 141})
    assert resp.status_code == 200
    body = resp.json()
    assert body["found"] is True
    assert body["result"]["page"] == 128
    assert body["result"]["digital_page_id"] == 141

    empty = FakeProvider("turath", settings, page_result=None)
    client2 = _client_with(shamela, empty, settings)
    resp = client2.post("/libraries/read", json={
        "source_library": "turath", "book_id": "1", "page_id": 999})
    assert resp.json() == {"request_id": resp.json()["request_id"],
                           "result": None, "found": False}


def test_read_requires_page_id():
    settings = _settings()
    shamela, turath = _two_providers(settings)
    client = _client_with(shamela, turath, settings)
    resp = client.post("/libraries/read", json={
        "source_library": "turath", "book_id": "17616"})
    assert resp.status_code == 400
    assert "page_id" in resp.json()["detail"]


def test_read_unknown_library_is_422():
    settings = _settings()
    shamela, turath = _two_providers(settings)
    client = _client_with(shamela, turath, settings)
    assert client.post("/libraries/read", json={
        "source_library": "other", "book_id": "1",
        "page_id": 1}).status_code == 422


def test_health_overall_mapping():
    settings = _settings()
    shamela, turath = _two_providers(settings)
    client = _client_with(shamela, turath, settings)
    body = client.get("/libraries/health").json()
    assert body["overall"] == "ok"
    assert body["providers"]["shamela"]["status"] == "ok"

    dead = FakeProvider(
        "turath", settings,
        error=LibraryProviderError("turath", "down"))
    client2 = _client_with(shamela, dead, settings)
    body = client2.get("/libraries/health").json()
    assert body["overall"] == "degraded"
    assert body["providers"]["turath"]["status"] == "error"

    dead2 = FakeProvider(
        "shamela", settings,
        error=LibraryProviderError("shamela", "down"))
    client3 = _client_with(dead2, dead, settings)
    assert client3.get("/libraries/health").json()["overall"] == "down"
