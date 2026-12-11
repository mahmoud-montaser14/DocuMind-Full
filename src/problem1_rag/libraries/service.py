"""Live Multi-Library Arabic RAG — unified live search service (phase 3).

* Parallel retrieval: ``asyncio.gather`` over the in-scope providers,
  each with its own timeout (from ``LIBRARY_REQUEST_TIMEOUT``) — one
  provider never waits for the other.
* Partial failure: a dead provider yields ``status: "error"`` in the
  per-provider report and the working provider's results are still
  returned. The search only fails outright when NO provider is
  enabled/available.
* Provider identity is preserved per result (``source_library``);
  results are concatenated in provider order (Shamela first, then
  Turath — the auditor's order), NOT merged or re-ranked here.
  Cross-provider fusion is phase 4.
* Opaque pagination passes through per provider: Shamela's
  ``next_cursor`` verbatim; Turath's page number as ``page:<n>``.
* Short-lived IN-MEMORY cache only (TTL ``LIBRARY_CACHE_TTL``,
  default 300 s, capped at 200 entries, oldest evicted). Search
  responses only — never book dumps, never Supabase, never disk.
  Live-only per spec §1.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from .config import LibrarySettings, get_settings
from .providers import (
    LibraryProvider, LibraryProviderError, ProviderSearchResult,
    UnsupportedOperation,
)
from .schema import LibraryResult
from .shamela import ShamelaProvider
from .turath import TurathProvider

logger = logging.getLogger("problem1_rag.libraries.service")

PROVIDER_ORDER = ("shamela", "turath")
MAX_QUERY_CHARS = 500
_CACHE_MAX_ENTRIES = 200


@dataclass
class ProviderReport:
    status: str  # success | partial | error | disabled
    timing_ms: float = 0.0
    count: int = 0
    total: int | None = None
    error: str | None = None


@dataclass
class SearchOutcome:
    results: list[LibraryResult] = field(default_factory=list)
    providers: dict[str, ProviderReport] = field(default_factory=dict)
    pagination: dict = field(default_factory=dict)
    cache_hit: bool = False


class UnifiedLibrarySearch:
    """Parallel live search over Shamela + Turath."""

    def __init__(self, settings: LibrarySettings | None = None,
                 providers: dict[str, LibraryProvider] | None = None,
                 clock=time.monotonic) -> None:
        self.settings = settings or get_settings()
        self._clock = clock
        self._providers = providers or {
            "shamela": ShamelaProvider(self.settings),
            "turath": TurathProvider(self.settings),
        }
        # key -> (expires_at_monotonic, SearchOutcome); in-memory only.
        self._cache: OrderedDict[str, tuple[float, SearchOutcome]] = (
            OrderedDict())

    # -- provider registry ------------------------------------------------
    def provider_names(self) -> list[str]:
        return [name for name in PROVIDER_ORDER
                if name in self._providers]

    def is_enabled(self, name: str) -> bool:
        if name == "shamela":
            return self.settings.shamela_enabled
        if name == "turath":
            return self.settings.turath_enabled
        return False

    def get_provider(self, name: str) -> LibraryProvider | None:
        return self._providers.get(name)

    # -- cache --------------------------------------------------------------
    def _cache_key(self, query: str, scope: str, book_id: str | None,
                   limit: int, pagination: dict | None) -> str:
        blob = json.dumps(
            {"q": query, "scope": scope, "book_id": book_id,
             "limit": limit, "pagination": pagination or {}},
            ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> SearchOutcome | None:
        entry = self._cache.get(key)
        if entry is None:
            return None
        expires_at, outcome = entry
        if self._clock() >= expires_at:
            del self._cache[key]
            return None
        self._cache.move_to_end(key)
        outcome.cache_hit = True
        return outcome

    def _cache_put(self, key: str, outcome: SearchOutcome) -> None:
        if self.settings.cache_ttl <= 0:
            return
        self._cache[key] = (self._clock() + self.settings.cache_ttl,
                            outcome)
        self._cache.move_to_end(key)
        while len(self._cache) > _CACHE_MAX_ENTRIES:
            self._cache.popitem(last=False)

    def clear_cache(self) -> None:
        self._cache.clear()

    # -- search ---------------------------------------------------------------
    def _validate(self, query: str, scope: str,
                  limit: int | None) -> int:
        if not query or not query.strip():
            raise ValueError("query must not be empty")
        if len(query) > MAX_QUERY_CHARS:
            raise ValueError(
                f"query exceeds {MAX_QUERY_CHARS} characters")
        if scope not in ("all", "shamela", "turath"):
            raise ValueError(f"unknown source_scope {scope!r}")
        limit = self.settings.max_results if limit is None else limit
        return max(1, min(20, int(limit)))

    @staticmethod
    def _provider_cursor(pagination: dict | None, name: str,
                         ) -> tuple[str | None, int | None]:
        """Split the opaque pagination blob per provider: Shamela
        takes a cursor string, Turath a page number."""
        if not pagination:
            return None, None
        raw = pagination.get(name)
        if name == "shamela":
            return (raw if isinstance(raw, str) else None), None
        if isinstance(raw, int):
            return None, raw
        if isinstance(raw, str) and raw.startswith("page:"):
            try:
                return None, int(raw.split(":", 1)[1])
            except ValueError:
                return None, None
        return None, None

    def _deadline_timeout(self, deadline: float | None) -> float | None:
        """Per-call wait_for timeout bounded by the step
        deadline (Stage F12): the provider's
        ``request_timeout`` (20 s) capped at the time left on
        the deadline, with a 2 s floor so a call started just
        inside the budget can still finish — a step may
        overrun its 45 s budget by at most ~2 s per call,
        never by a full 20 s. ``None`` when no deadline is
        set (the old fixed timeout)."""
        if deadline is None:
            return self.settings.request_timeout
        remaining = deadline - self._clock()
        return max(2.0, min(self.settings.request_timeout, remaining))

    def _deadline_spent(self, deadline: float | None) -> bool:
        """True when the budget is effectively spent — under
        ~0.5 s remain, too short for even a floor-bounded
        call to be useful (Stage F12 skip rule). A call
        started with more than that still runs: its wait is
        capped by _deadline_timeout (2 s floor), so it can
        finish just past the deadline and the step degrades
        to partial evidence instead of nothing."""
        if deadline is None:
            return False
        return deadline - self._clock() <= 0.5

    async def _search_one(self, name: str, provider: LibraryProvider,
                          query: str, limit: int, book_id: str | None,
                          pagination: dict | None,
                          deadline: float | None = None,
                          ) -> tuple[str, ProviderReport,
                                    ProviderSearchResult | None]:
        cursor, page = self._provider_cursor(pagination, name)
        started = self._clock()
        if self._deadline_spent(deadline):
            # Too short to be useful: report the provider as
            # unavailable for this step instead of starting a
            # call that cannot finish inside the budget.
            return name, ProviderReport(
                status="error", timing_ms=0.0,
                error=f"{name} unavailable: step deadline spent"), None
        try:
            result = await asyncio.wait_for(
                provider.search(query, limit=limit, book_id=book_id,
                                cursor=cursor, page=page,
                                deadline=deadline),
                timeout=self._deadline_timeout(deadline))
        except (asyncio.TimeoutError, LibraryProviderError) as exc:
            elapsed_ms = (self._clock() - started) * 1000
            safe = ("timed out" if isinstance(exc, asyncio.TimeoutError)
                    else str(exc))
            logger.warning("library provider failed name=%s error=%s",
                           name, safe)
            return name, ProviderReport(
                status="error", timing_ms=round(elapsed_ms, 1),
                error=f"{name} unavailable: {safe}"), None
        except Exception as exc:  # noqa: BLE001 - one provider must
            # never take the whole search down with an unexpected error
            elapsed_ms = (self._clock() - started) * 1000
            logger.warning("library provider failed name=%s error=%r",
                           name, exc)
            return name, ProviderReport(
                status="error", timing_ms=round(elapsed_ms, 1),
                error=f"{name} unavailable: unexpected error"), None
        elapsed_ms = (self._clock() - started) * 1000
        return name, ProviderReport(
            status="success", timing_ms=round(elapsed_ms, 1),
            count=len(result.results), total=result.total), result

    async def search(self, query: str, source_scope: str = "all",
                     book_id: str | None = None,
                     limit: int | None = None,
                     pagination: dict | None = None,
                     deadline: float | None = None) -> SearchOutcome:
        limit = self._validate(query, source_scope, limit)
        query = query.strip()
        wanted = (PROVIDER_ORDER if source_scope == "all"
                  else (source_scope,))
        key = self._cache_key(query, source_scope, book_id, limit,
                              pagination)
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        outcome = SearchOutcome()
        tasks = []
        for name in wanted:
            provider = self._providers.get(name)
            if provider is None or not self.is_enabled(name):
                outcome.providers[name] = ProviderReport(
                    status="disabled",
                    error=f"{name} is disabled by configuration")
                continue
            tasks.append(self._search_one(
                name, provider, query, limit, book_id, pagination,
                deadline=deadline))
        if tasks:
            for name, report, result in await asyncio.gather(*tasks):
                outcome.providers[name] = report
                if result is not None:
                    outcome.results.extend(result.results)
                    page_blob: dict = {}
                    if result.next_cursor is not None:
                        page_blob["next_cursor"] = result.next_cursor
                    if result.total is not None:
                        page_blob["total"] = result.total
                    if page_blob:
                        outcome.pagination[name] = page_blob
        # Hard cap the merged list at the requested limit *per
        # provider* semantics: each provider already limited itself;
        # the merge may hold up to len(wanted) * limit. That is the
        # documented phase-3 behaviour; phase 4 fusion re-ranks and
        # re-caps the merged set.
        if not outcome.providers:
            raise ValueError("no library provider is configured")
        # Cache only when at least one provider answered — a total
        # outage must not be cached as an empty result.
        if any(r.status == "success"
               for r in outcome.providers.values()):
            self._cache_put(key, outcome)
        return outcome

    # -- read / health ---------------------------------------------------------
    async def search_in_book(self, query: str, *,
                             source_library: str, book_id: str,
                             limit: int | None = None,
                             book_ids: list[str] | None = None,
                             deadline: float | None = None,
                             ) -> SearchOutcome:
        """Server-side scoped search inside one book (§2.4
        fallback ONLY — never the first call: the book IDs
        come from a prior search's results, never a fixed
        list). Shamela uses the real ``shamela_find_scoped``
        tool; Turath maps onto its server-side ``?book=``
        search. `book_ids` (Shamela only, up to 20) scopes
        one call to several books at once; Turath ignores it
        and searches `book_id`. Providers without a scoped
        implementation raise UnsupportedOperation — the caller
        treats that as "no scoped results", never an error.
        Not cached (a follow-up call, not a repeatable query).
        """
        provider = self._providers.get(source_library)
        if provider is None:
            raise ValueError(
                f"unknown source_library {source_library!r}")
        if not self.is_enabled(source_library):
            raise UnsupportedOperation(
                source_library, f"{source_library} is disabled")
        limit = self._validate(query, "all", limit)
        query = query.strip()
        started = self._clock()
        if self._deadline_spent(deadline):
            return SearchOutcome(
                results=[],
                providers={source_library: ProviderReport(
                    status="error", timing_ms=0.0,
                    error=f"{source_library} unavailable: "
                          "step deadline spent")})
        try:
            result = await asyncio.wait_for(
                provider.search_scoped(
                    query, book_ids=book_ids or [book_id],
                    limit=limit, deadline=deadline),
                timeout=self._deadline_timeout(deadline))
        except (asyncio.TimeoutError, LibraryProviderError) as exc:
            elapsed_ms = (self._clock() - started) * 1000
            safe = ("timed out" if isinstance(exc, asyncio.TimeoutError)
                    else str(exc))
            logger.warning(
                "library scoped provider failed name=%s error=%s",
                source_library, safe)
            return SearchOutcome(
                results=[],
                providers={source_library: ProviderReport(
                    status="error", timing_ms=round(elapsed_ms, 1),
                    error=f"{source_library} unavailable: {safe}")})
        elapsed_ms = (self._clock() - started) * 1000
        return SearchOutcome(
            results=list(result.results),
            providers={source_library: ProviderReport(
                status="success", timing_ms=round(elapsed_ms, 1),
                count=len(result.results), total=result.total)})

    async def read(self, source_library: str, book_id: str, *,
                   page_id: int | None = None,
                   volume: int | None = None,
                   page: int | None = None,
                   max_chars: int = 10_000,
                   deadline: float | None = None) -> LibraryResult | None:
        provider = self._providers.get(source_library)
        if provider is None:
            raise ValueError(f"unknown source_library {source_library!r}")
        if not self.is_enabled(source_library):
            raise UnsupportedOperation(
                source_library, f"{source_library} is disabled")
        if not provider.capabilities.get_page:
            raise UnsupportedOperation(
                source_library, "get_page not supported")
        if self._deadline_spent(deadline):
            raise LibraryProviderError(
                source_library, "step deadline spent")
        try:
            return await asyncio.wait_for(
                provider.get_page(
                    book_id, page_id=page_id, volume=volume,
                    page=page, max_chars=max_chars,
                    deadline=deadline),
                timeout=self._deadline_timeout(deadline))
        except asyncio.TimeoutError as exc:
            raise LibraryProviderError(
                source_library, "timed out") from exc

    async def health(self) -> dict[str, dict]:
        """Per-provider liveness (never raises)."""
        reports: dict[str, dict] = {}
        for name in PROVIDER_ORDER:
            provider = self._providers.get(name)
            if provider is None or not self.is_enabled(name):
                reports[name] = {"status": "disabled"}
                continue
            started = self._clock()
            try:
                ok = await asyncio.wait_for(
                    provider.health_check(),
                    timeout=self.settings.request_timeout)
            except Exception:  # noqa: BLE001 - health never raises
                ok = False
            reports[name] = {
                "status": "ok" if ok else "error",
                "latency_ms": round((self._clock() - started) * 1000, 1),
            }
        return reports


def build_service(settings: LibrarySettings | None = None,
                  providers: dict[str, LibraryProvider] | None = None,
                  ) -> UnifiedLibrarySearch:
    """Factory used by the router (and tests, with fakes)."""
    return UnifiedLibrarySearch(settings=settings, providers=providers)
