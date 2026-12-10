"""Libraries — LIVE smoke tests (disabled by default).

Run only with an explicit opt-in, never in ordinary CI:

    LIBRARY_LIVE_SMOKE=1 pytest tests/problem1_rag/test_libraries_live_smoke.py

Each test hits the real provider over the network and asserts on
live behaviour (HTTP 200, real payload shapes, citation parsing on
real data). If a provider is down or changed its API, these fail
honestly — that is their job. They never write anything anywhere.
"""
import sys
from pathlib import Path

import asyncio
import functools
import os

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries import config as lib_config
from problem1_rag.libraries.providers import LibraryProviderError
from problem1_rag.libraries.service import UnifiedLibrarySearch
from problem1_rag.libraries.shamela import ShamelaProvider
from problem1_rag.libraries.turath import TurathProvider

pytestmark = pytest.mark.slow

LIVE = os.environ.get("LIBRARY_LIVE_SMOKE") == "1"


def _run(coro_fn):
    @functools.wraps(coro_fn)
    def wrapper(*args, **kwargs):
        return asyncio.run(coro_fn(*args, **kwargs))
    return wrapper


def _settings():
    return lib_config.LibrarySettings(
        request_timeout=20.0, max_results=10, cache_ttl=0.0,
        max_retries=1, live_smoke=True)


@pytest.mark.skipif(not LIVE, reason="live smoke disabled "
                    "(set LIBRARY_LIVE_SMOKE=1 to run)")
@_run
async def test_live_shamela_search_and_open():
    provider = ShamelaProvider(_settings())
    result = await provider.search("شروط صحة البيع", limit=5)
    assert result.results, "Shamela returned no sources"
    first = result.results[0]
    assert first.book_id and first.text
    assert first.source_url and first.source_url.startswith(
        "https://shamela.ws/book/")
    # Printed page and digital id are both sane ints when present.
    if first.page is not None:
        assert first.page > 0
    assert first.digital_page_id and first.digital_page_id > 0
    # Open the first page back through shamela_open.
    opened = await provider.get_page(
        first.book_id, page_id=first.digital_page_id)
    assert opened is not None
    assert opened.text and len(opened.text) > 0
    assert opened.book_id == first.book_id


@pytest.mark.skipif(not LIVE, reason="live smoke disabled "
                    "(set LIBRARY_LIVE_SMOKE=1 to run)")
@_run
async def test_live_turath_search_page_book_author():
    provider = TurathProvider(_settings())
    result = await provider.search("شروط صحة البيع", limit=5)
    assert result.total and result.total > 0
    assert result.results, "Turath returned no rows"
    first = result.results[0]
    assert first.book_id and first.text
    assert "<" not in first.text  # no HTML survives stripping
    assert first.source_url == (
        f"https://app.turath.io/book/{first.book_id}")
    page = await provider.get_page(
        first.book_id, page_id=first.digital_page_id or 1)
    assert page is not None and page.text
    info = await provider.get_book_info(first.book_id)
    assert info is not None and info.title
    author = await provider.get_author(44)
    assert author is not None and author.get("name") == "النووي"


@pytest.mark.skipif(not LIVE, reason="live smoke disabled "
                    "(set LIBRARY_LIVE_SMOKE=1 to run)")
@_run
async def test_live_unified_search_both_providers():
    svc = UnifiedLibrarySearch(settings=_settings())
    out = await svc.search("شروط صحة البيع", source_scope="all")
    assert out.results, "unified search returned nothing"
    libraries = {r.source_library for r in out.results}
    assert libraries, "no provider contributed results"
    for name, report in out.providers.items():
        assert report.status in ("success", "error")
    health = await svc.health()
    assert set(health) == {"shamela", "turath"}


@pytest.mark.skipif(not LIVE, reason="live smoke disabled "
                    "(set LIBRARY_LIVE_SMOKE=1 to run)")
@_run
async def test_live_turath_scope_ocr_books_excluded():
    """Turath scope pin (user decision 2026-12-08): the API serves
    ONLY the verified full-text library. OCR controls — Waqfeya book
    1006126 (حجة الوداع — ابن حزم, "النص (مستخرج آليًا)" on
    turath.io) and Mosque book 1012568 — must return nothing through
    every Turath call, while a Turath-library book resolves. If the
    provider ever extends /search to the OCR libraries, this fails
    honestly — that is its job."""
    provider = TurathProvider(_settings())
    for ocr_id in ("1006126", "1012568"):
        out = await provider.search("الصلاة", book_id=ocr_id)
        assert out.results == [], f"OCR book {ocr_id} returned rows"
        assert out.total == 0
        with pytest.raises(LibraryProviderError):
            await provider.get_book_info(ocr_id)
        assert await provider.get_page(ocr_id, page_id=1) is None
    # Positive control: a Turath-library book resolves, and live
    # search rows are labelled with the verified scope.
    info = await provider.get_book_info("842")
    assert info is not None and info.title
    result = await provider.search("شروط صحة البيع", limit=5)
    assert result.results
    assert all(r.sub_library == "turath" for r in result.results)
