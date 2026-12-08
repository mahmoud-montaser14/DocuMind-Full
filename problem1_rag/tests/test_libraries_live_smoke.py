"""Libraries — LIVE smoke tests (disabled by default).

Run only with an explicit opt-in, never in ordinary CI:

    LIBRARY_LIVE_SMOKE=1 pytest problem1_rag/tests/test_libraries_live_smoke.py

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
