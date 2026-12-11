"""Libraries — Turath scope: verified full-text library only.

User decision 2026-12-08 ("ماشي على المتحققة بس"): Turath search
is limited to مكتبة تراث (8,609 verified full-text books) — never
the OCR sub-libraries (المكتبة الوقفية / مكتبة المسجد النبوي).

Verified live 2026-12-08 (evidence in turath.py docstring): the
API exposes no scope parameter (a ``source=`` param is IGNORED by
/search), no sub-library field, and its whole book universe IS the
Turath library — OCR books return 404 / count 0 / empty page. These
mocked tests (no network) pin that contract: the adapter sends no
scope parameter, labels every result with the verified scope, and
never fabricates a result for an out-of-scope book id. Live
behaviour is pinned separately by the gated smoke tests in
test_libraries_live_smoke.py (LIBRARY_LIVE_SMOKE=1).
"""
import sys
from pathlib import Path

import asyncio
import functools

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries import config as lib_config
from problem1_rag.libraries import router as lib_router
from problem1_rag.libraries.providers import LibraryProviderError
from problem1_rag.libraries.service import UnifiedLibrarySearch
from problem1_rag.libraries.shamela import ShamelaProvider
from problem1_rag.libraries.turath import TurathProvider
from tests.problem1_rag import libraries_fixtures as fx
from tests.problem1_rag.test_libraries_service import (
    FakeProvider, _settings as svc_settings,
)

# OCR controls — ground truth from turath.io book pages
# ("المصادر" section): 1006126 is Waqfeya (حجة الوداع — ابن حزم,
# "النص (مستخرج آليًا)"), 1012568 is Mosque library. Both are
# outside the API's book universe (live: /book 404, /search count 0).
WAQFEYA_BOOK_ID = "1006126"
MOSQUE_BOOK_ID = "1012568"
TURATH_BOOK_ID = "842"  # تلقيح الأفهام — مكتبة تراث (positive control)


def _run(coro_fn):
    """Run an async test without pytest-asyncio (not installed)."""
    @functools.wraps(coro_fn)
    def wrapper(*args, **kwargs):
        return asyncio.run(coro_fn(*args, **kwargs))
    return wrapper


def _settings(**overrides):
    base = {"shamela_enabled": True, "turath_enabled": True,
            "request_timeout": 5.0, "max_results": 10,
            "cache_ttl": 300.0, "max_retries": 0}
    base.update(overrides)
    return lib_config.LibrarySettings(**base)


@pytest.fixture(autouse=True)
def _reset_service():
    yield
    lib_router._set_service(None)


@_run
async def test_search_sends_no_scope_parameter():
    """The adapter must NOT send a scope/source/library parameter:
    /search ignores ``source=`` (verified live), so sending one
    would be a placebo. Only q (+book/page) and ver=3 go out."""
    seen = []

    def capture(path, params):
        if path == "/search":
            seen.append(dict(params))
        return None

    provider = TurathProvider(
        _settings(), transport=fx.turath_transport(capture))
    await provider.search("شروط صحة البيع", limit=5)
    await provider.search("الصلاة", limit=5, book_id=TURATH_BOOK_ID)
    assert len(seen) == 2
    assert set(seen[0]) == {"q", "ver"}
    assert set(seen[1]) == {"q", "book", "ver"}
    for params in seen:
        assert not (set(params) & {"source", "scope", "library",
                                   "collection", "sub_library"})


@_run
async def test_search_ocr_book_id_returns_no_rows():
    """An OCR book id is outside the API's universe: /search answers
    count 0, and the adapter returns empty results — no error, no
    fabricated rows."""
    def ocr_empty(path, params):
        if path == "/search" and params.get("book") == WAQFEYA_BOOK_ID:
            return httpx.Response(200, json={"count": 0, "data": []})
        if path == "/search" and params.get("book") == MOSQUE_BOOK_ID:
            return httpx.Response(200, json={"count": 0, "data": []})
        return None

    provider = TurathProvider(
        _settings(), transport=fx.turath_transport(ocr_empty))
    for book_id in (WAQFEYA_BOOK_ID, MOSQUE_BOOK_ID):
        out = await provider.search("الصلاة", book_id=book_id)
        assert out.results == []
        assert out.total == 0


@_run
async def test_get_book_info_ocr_book_raises_not_fabricated():
    """An OCR book id has no /book record: the adapter surfaces the
    provider 404 as an error — it never invents book metadata."""
    def ocr_404(path, params):
        if path == "/book":
            return httpx.Response(404, json={"error": "not found"})
        return None

    provider = TurathProvider(
        _settings(), transport=fx.turath_transport(ocr_404))
    with pytest.raises(LibraryProviderError):
        await provider.get_book_info(WAQFEYA_BOOK_ID)


@_run
async def test_get_page_ocr_book_returns_none():
    """An OCR book id has no /page payload: empty response maps to
    None (not found), never to invented text."""
    def ocr_empty_page(path, params):
        if path == "/page":
            return httpx.Response(200, json={})
        return None

    provider = TurathProvider(
        _settings(), transport=fx.turath_transport(ocr_empty_page))
    assert await provider.get_page(WAQFEYA_BOOK_ID, page_id=1) is None


@_run
async def test_results_labelled_turath_sub_library():
    """Every Turath result — search rows and read pages — carries
    the verified endpoint scope, so no caller can mistake it for
    an OCR-library result."""
    provider = TurathProvider(
        _settings(), transport=fx.turath_transport())
    out = await provider.search("شروط صحة البيع", limit=10)
    assert out.results
    for row in out.results:
        assert row.source_library == "turath"
        assert row.sub_library == "turath"
    page = await provider.get_page("17616", page_id=141)
    assert page is not None
    assert page.sub_library == "turath"


def test_provider_scope_declared():
    """The provider declares its coverage; Shamela leaves scope
    undeclared (whole-library scope, no sub-libraries)."""
    turath = TurathProvider(_settings())
    assert turath.scope == "turath"
    assert turath.info(enabled=True).scope == "turath"
    shamela = ShamelaProvider(_settings())
    assert shamela.info(enabled=True).scope is None


def test_providers_endpoint_reports_turath_scope():
    """GET /libraries/providers reports the Turath scope so clients
    (and the UI) never imply wider coverage than the provider has."""
    settings = svc_settings()
    shamela = FakeProvider("shamela", settings)
    turath = TurathProvider(
        _settings(), transport=fx.turath_transport())
    lib_router._set_service(UnifiedLibrarySearch(
        settings=settings,
        providers={"shamela": shamela, "turath": turath}))
    app = FastAPI()
    app.include_router(lib_router.router)
    resp = TestClient(app).get("/libraries/providers")
    assert resp.status_code == 200
    by_name = {p["name"]: p for p in resp.json()["providers"]}
    assert by_name["turath"]["scope"] == "turath"
    assert by_name["shamela"]["scope"] is None
