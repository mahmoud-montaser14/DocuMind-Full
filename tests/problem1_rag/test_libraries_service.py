"""Libraries phase 3 — unified search service tests (no network).

Fake providers (subclasses of LibraryProvider) stand in for the
real adapters; the HTTP-level adapter behaviour is covered in
test_libraries_adapters.py. Covers: parallel both/one-provider
search, book filter, partial failure, timeout, disabled providers,
cache hit/expiry, pagination passthrough, read delegation, health.
"""
import sys
from pathlib import Path

import asyncio
import functools

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries import config as lib_config
from problem1_rag.libraries.providers import (
    LibraryProvider, LibraryProviderError, ProviderCapabilities,
    ProviderSearchResult, UnsupportedOperation,
)
from problem1_rag.libraries.schema import LibraryResult
from problem1_rag.libraries.service import UnifiedLibrarySearch


def _run(coro_fn):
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


def _result(library, book_id, text="نص", **over):
    data = {"source_library": library, "book_id": book_id, "text": text}
    data.update(over)
    return LibraryResult(**data)


class FakeProvider(LibraryProvider):
    capabilities = ProviderCapabilities(
        search_books=True, search_in_book=True, get_page=True,
        get_book_info=True, get_author=True, get_edition_info=True,
        canonical_urls=True)

    def __init__(self, name, settings, results=None, error=None,
                 delay=0.0, next_cursor=None, total=None,
                 page_result=None):
        super().__init__(settings=settings)
        self.name = name
        self._results = results or []
        self._error = error
        self._delay = delay
        self._next_cursor = next_cursor
        self._total = total
        self._page_result = page_result
        self.calls = []
        self.health_calls = 0

    def _base_url(self):
        return f"https://{self.name}.example"

    async def search(self, query, *, limit=10, book_id=None,
                     cursor=None, page=None, deadline=None):
        self.calls.append({"query": query, "limit": limit,
                           "book_id": book_id, "cursor": cursor,
                           "page": page})
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._error is not None:
            raise self._error
        rows = self._results
        if book_id is not None:
            rows = [r for r in rows if r.book_id == str(book_id)]
        return ProviderSearchResult(
            results=list(rows)[:limit],
            next_cursor=self._next_cursor, total=self._total)

    async def get_page(self, book_id, *, page_id=None, volume=None,
                       page=None, max_chars=10_000, deadline=None):
        self.calls.append({"read": True, "book_id": book_id,
                           "page_id": page_id})
        if self._error is not None:
            raise self._error
        return self._page_result

    async def health_check(self):
        self.health_calls += 1
        return self._error is None


def _service(settings=None, shamela=None, turath=None, clock=None):
    settings = settings or _settings()
    providers = {}
    if shamela is not None:
        providers["shamela"] = shamela
    if turath is not None:
        providers["turath"] = turath
    kwargs = {"settings": settings, "providers": providers}
    if clock is not None:
        kwargs["clock"] = clock
    return UnifiedLibrarySearch(**kwargs)


def _two_providers(settings=None):
    settings = settings or _settings()
    shamela = FakeProvider(
        "shamela", settings,
        results=[_result("shamela", "14827", "نص شاملا",
                         book_title="كتاب شاملا", author="المؤلف")],
        next_cursor="cursor-abc")
    turath = FakeProvider(
        "turath", settings,
        results=[_result("turath", "842", "نص تراث",
                         book_title="كتاب تراث", author="المؤلف",
                         page=6, digital_page_id=122)],
        total=4869, next_cursor="page:2")
    return shamela, turath


# ------------------------------------------------------------------- search
@_run
async def test_search_both_preserves_provider_identity():
    settings = _settings()
    shamela, turath = _two_providers(settings)
    svc = _service(settings, shamela, turath)
    out = await svc.search("شروط صحة البيع")
    assert len(out.results) == 2
    assert [r.source_library for r in out.results] == ["shamela", "turath"]
    assert out.providers["shamela"].status == "success"
    assert out.providers["shamela"].count == 1
    assert out.providers["turath"].status == "success"
    assert out.providers["turath"].total == 4869
    assert out.pagination["shamela"]["next_cursor"] == "cursor-abc"
    assert out.pagination["turath"]["next_cursor"] == "page:2"
    assert out.cache_hit is False


@_run
async def test_search_shamela_only_and_turath_only():
    settings = _settings()
    shamela, turath = _two_providers(settings)
    svc = _service(settings, shamela, turath)
    out = await svc.search("سؤال", source_scope="shamela")
    assert [r.source_library for r in out.results] == ["shamela"]
    assert set(out.providers) == {"shamela"}
    assert len(turath.calls) == 0
    out = await svc.search("سؤال", source_scope="turath")
    assert [r.source_library for r in out.results] == ["turath"]
    assert set(out.providers) == {"turath"}
    assert len(shamela.calls) == 1


@_run
async def test_search_book_filter_passed_to_providers():
    settings = _settings()
    shamela, turath = _two_providers(settings)
    svc = _service(settings, shamela, turath)
    out = await svc.search("سؤال", book_id="842")
    assert [r.book_id for r in out.results] == ["842"]
    assert shamela.calls[0]["book_id"] == "842"
    assert turath.calls[0]["book_id"] == "842"


@_run
async def test_search_partial_failure_returns_working_provider():
    settings = _settings()
    shamela, _ = _two_providers(settings)
    dead = FakeProvider(
        "turath", settings,
        error=LibraryProviderError("turath", "HTTP 500 on GET /search"))
    svc = _service(settings, shamela, dead)
    out = await svc.search("سؤال")
    assert len(out.results) == 1
    assert out.results[0].source_library == "shamela"
    assert out.providers["turath"].status == "error"
    assert "turath" in (out.providers["turath"].error or "")
    assert out.providers["shamela"].status == "success"


@_run
async def test_search_both_down_returns_error_reports_not_exception():
    settings = _settings()
    shamela = FakeProvider(
        "shamela", settings,
        error=LibraryProviderError("shamela", "unavailable"))
    turath = FakeProvider(
        "turath", settings,
        error=LibraryProviderError("turath", "unavailable"))
    svc = _service(settings, shamela, turath)
    out = await svc.search("سؤال")
    assert out.results == []
    assert out.providers["shamela"].status == "error"
    assert out.providers["turath"].status == "error"


@_run
async def test_search_disabled_provider_reported_not_called():
    settings = _settings(shamela_enabled=False)
    shamela, turath = _two_providers(settings)
    svc = _service(settings, shamela, turath)
    out = await svc.search("سؤال")
    assert [r.source_library for r in out.results] == ["turath"]
    assert out.providers["shamela"].status == "disabled"
    assert len(shamela.calls) == 0


@_run
async def test_search_timeout_is_per_provider_error():
    settings = _settings(request_timeout=0.05)
    shamela, _ = _two_providers(settings)
    slow = FakeProvider("turath", settings, delay=2.0,
                        results=[_result("turath", "1")])
    svc = _service(settings, shamela, slow)
    out = await svc.search("سؤال")
    assert [r.source_library for r in out.results] == ["shamela"]
    assert out.providers["turath"].status == "error"
    assert "timed out" in (out.providers["turath"].error or "")


@_run
async def test_search_parallel_not_serial():
    import time
    settings = _settings()
    slow_shamela = FakeProvider(
        "shamela", settings, delay=0.4,
        results=[_result("shamela", "1")])
    slow_turath = FakeProvider(
        "turath", settings, delay=0.4,
        results=[_result("turath", "2")])
    svc = _service(settings, slow_shamela, slow_turath)
    started = time.monotonic()
    out = await svc.search("سؤال")
    elapsed = time.monotonic() - started
    assert len(out.results) == 2
    # Serial would take ~0.8 s; parallel takes ~0.4 s.
    assert elapsed < 0.7


@_run
async def test_search_validation():
    settings = _settings()
    shamela, turath = _two_providers(settings)
    svc = _service(settings, shamela, turath)
    with pytest.raises(ValueError):
        await svc.search("")
    with pytest.raises(ValueError):
        await svc.search("   ")
    with pytest.raises(ValueError):
        await svc.search("x" * 501)
    with pytest.raises(ValueError):
        await svc.search("سؤال", source_scope="unknown")


@_run
async def test_search_limit_clamped_to_20():
    settings = _settings()
    shamela, turath = _two_providers(settings)
    svc = _service(settings, shamela, turath)
    await svc.search("سؤال", limit=100)
    assert shamela.calls[0]["limit"] == 20
    assert turath.calls[0]["limit"] == 20
    await svc.search("سؤال2", limit=0)
    assert shamela.calls[1]["limit"] == 1


@_run
async def test_search_pagination_passed_through_per_provider():
    settings = _settings()
    shamela, turath = _two_providers(settings)
    svc = _service(settings, shamela, turath)
    await svc.search("سؤال", pagination={"shamela": "cursor-abc",
                                         "turath": "page:2"})
    assert shamela.calls[0]["cursor"] == "cursor-abc"
    assert shamela.calls[0]["page"] is None
    assert turath.calls[0]["page"] == 2
    assert turath.calls[0]["cursor"] is None


# -------------------------------------------------------------------- cache
@_run
async def test_cache_hit_second_identical_search():
    settings = _settings()
    shamela, turath = _two_providers(settings)
    svc = _service(settings, shamela, turath)
    first = await svc.search("سؤال مكرر")
    assert first.cache_hit is False
    second = await svc.search("سؤال مكرر")
    assert second.cache_hit is True
    assert len(shamela.calls) == 1
    assert len(turath.calls) == 1
    assert second.results == first.results


@_run
async def test_cache_expiry_after_ttl():
    now = [1000.0]
    settings = _settings(cache_ttl=300.0)
    shamela, turath = _two_providers(settings)
    svc = _service(settings, shamela, turath, clock=lambda: now[0])
    await svc.search("سؤال")
    assert len(shamela.calls) == 1
    now[0] += 299.0
    await svc.search("سؤال")
    assert len(shamela.calls) == 1  # still cached
    now[0] += 2.0  # 301 s past the first write
    await svc.search("سؤال")
    assert len(shamela.calls) == 2  # expired, refetched


@_run
async def test_cache_disabled_with_zero_ttl():
    settings = _settings(cache_ttl=0)
    shamela, turath = _two_providers(settings)
    svc = _service(settings, shamela, turath)
    await svc.search("سؤال")
    await svc.search("سؤال")
    assert len(shamela.calls) == 2


@_run
async def test_total_outage_is_not_cached():
    settings = _settings()
    shamela = FakeProvider(
        "shamela", settings,
        error=LibraryProviderError("shamela", "down"))
    turath = FakeProvider(
        "turath", settings,
        error=LibraryProviderError("turath", "down"))
    svc = _service(settings, shamela, turath)
    await svc.search("سؤال")
    await svc.search("سؤال")
    assert len(shamela.calls) == 2
    assert len(turath.calls) == 2


@_run
async def test_cache_key_distinguishes_scope_and_book():
    settings = _settings()
    shamela, turath = _two_providers(settings)
    svc = _service(settings, shamela, turath)
    await svc.search("سؤال", source_scope="all")
    await svc.search("سؤال", source_scope="shamela")
    await svc.search("سؤال", source_scope="all", book_id="842")
    assert len(shamela.calls) == 3
    assert len(turath.calls) == 2


# --------------------------------------------------------------------- read
@_run
async def test_read_delegates_to_provider():
    settings = _settings()
    page = _result("turath", "17616", "نص الصفحة",
                   book_title="مختصر صحيح مسلم", page=128,
                   digital_page_id=141)
    turath = FakeProvider("turath", settings, page_result=page)
    shamela = FakeProvider("shamela", settings)
    svc = _service(settings, shamela, turath)
    got = await svc.read("turath", "17616", page_id=141)
    assert got is not None
    assert got.page == 128
    assert got.digital_page_id == 141
    assert turath.calls[0]["page_id"] == 141


@_run
async def test_read_unknown_library_and_disabled():
    settings = _settings()
    svc = _service(settings, *_two_providers(settings))
    with pytest.raises(ValueError):
        await svc.read("unknown", "1", page_id=1)
    settings_off = _settings(turath_enabled=False)
    svc_off = _service(settings_off, *_two_providers(settings_off))
    with pytest.raises(UnsupportedOperation):
        await svc_off.read("turath", "1", page_id=1)


@_run
async def test_read_returns_none_when_provider_has_no_page():
    settings = _settings()
    turath = FakeProvider("turath", settings, page_result=None)
    svc = _service(settings, FakeProvider("shamela", settings), turath)
    assert await svc.read("turath", "1", page_id=999) is None


# ------------------------------------------------------------------- health
@_run
async def test_health_ok_degraded_down():
    settings = _settings()
    shamela, turath = _two_providers(settings)
    svc = _service(settings, shamela, turath)
    reports = await svc.health()
    assert reports["shamela"]["status"] == "ok"
    assert reports["turath"]["status"] == "ok"
    assert "latency_ms" in reports["shamela"]

    dead = FakeProvider(
        "turath", settings,
        error=LibraryProviderError("turath", "down"))
    svc2 = _service(settings, shamela, dead)
    reports = await svc2.health()
    assert reports["shamela"]["status"] == "ok"
    assert reports["turath"]["status"] == "error"

    settings_off = _settings(shamela_enabled=False)
    svc3 = _service(settings_off, shamela, turath)
    reports = await svc3.health()
    assert reports["shamela"]["status"] == "disabled"
