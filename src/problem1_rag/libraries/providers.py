"""Live Multi-Library Arabic RAG — provider abstraction (spec §3).

A provider must never claim an operation it does not support: every
capability is an explicit flag, and unsupported methods raise
``UnsupportedOperation`` instead of faking a result. The base class
owns the shared transport concerns — per-call ``httpx.AsyncClient``
(serverless-friendly: no shared connection state across cold starts),
per-request timeout, bounded retries with exponential backoff +
jitter on transient failures only (timeout / transport error /
429 / 5xx), and safe error messages (provider name + status only,
never stack traces or secrets).
"""
from __future__ import annotations

import asyncio
import logging
import os
import random
from dataclasses import dataclass, field

import httpx

from .config import LibrarySettings, get_settings
from .schema import BookInfo, LibraryResult

logger = logging.getLogger("problem1_rag.libraries")


def _env_proxy() -> str | None:
    """Egress proxy from the environment, if one is configured.
    Checked in HTTPS-first order; returns the raw URL (never logged).
    """
    for key in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        value = os.environ.get(key)
        if value:
            return value
    return None


def _env_ca_bundle() -> str | bool:
    """CA bundle for TLS verification. ``trust_env=False`` (see
    ``_client``) stops httpcore honouring ``SSL_CERT_FILE``, so pass
    the bundle explicitly when the environment sets one — this VM's
    egress proxy MITMs TLS with a CA in that bundle, and without it
    verification fails. Verification is NEVER disabled: without an
    env bundle this returns True (httpx/certifi defaults)."""
    bundle = os.environ.get("SSL_CERT_FILE")
    if bundle and os.path.isfile(bundle):
        return bundle
    return True


class LibraryProviderError(RuntimeError):
    """A provider call failed (safe message — no internals leaked)."""

    def __init__(self, provider: str, message: str) -> None:
        super().__init__(f"{provider}: {message}")
        self.provider = provider
        self.message = message


class LibraryProviderTimeout(LibraryProviderError):
    """The provider did not answer within the configured timeout."""


class LibraryProviderUnavailable(LibraryProviderError):
    """The provider answered with a non-transient failure (4xx/5xx
    after retries, malformed response)."""


class UnsupportedOperation(LibraryProviderError):
    """The caller asked for an operation this provider does not
    support (see ``ProviderCapabilities``)."""


@dataclass(frozen=True)
class ProviderCapabilities:
    """Explicit capability declarations (spec §3). False means the
    provider genuinely does not offer it — never claim otherwise."""

    search_books: bool = False
    # Search restricted to one book. Shamela implements this by
    # filtering live search results client-side (its scoped tool is
    # follow-up-only); Turath implements it server-side (?book=).
    search_in_book: bool = False
    get_page: bool = False
    get_book_info: bool = False
    get_author: bool = False
    get_edition_info: bool = False
    canonical_urls: bool = False


@dataclass
class ProviderSearchResult:
    """One provider's answer to one search call."""

    results: list[LibraryResult] = field(default_factory=list)
    # Opaque pagination token to pass back verbatim (Shamela
    # ``next_cursor``). None = no further pages known.
    next_cursor: str | None = None
    # Total matches when the provider reports one (Turath ``count``).
    # Shamela is cursor-only: always None. Never estimated.
    total: int | None = None


@dataclass(frozen=True)
class ProviderInfo:
    name: str
    enabled: bool
    capabilities: ProviderCapabilities
    base_url: str
    # Declared coverage scope (spec §3 — never claim more than the
    # provider serves). None = undeclared. Turath declares "turath":
    # the verified full-text library only (see turath.py); Shamela
    # leaves this undeclared (whole-library scope, no sub-libraries).
    scope: str | None = None


class LibraryProvider:
    """Common interface for one live library backend (spec §3)."""

    name: str = "base"
    capabilities: ProviderCapabilities = ProviderCapabilities()
    # Declared coverage scope; None = undeclared. A provider that
    # serves only part of its brand's catalog MUST declare it here
    # (and in its adapter docstring, with the verification evidence)
    # so the API never implies wider coverage than the provider has.
    scope: str | None = None

    def __init__(self, settings: LibrarySettings | None = None,
                 transport: httpx.AsyncTransport | None = None) -> None:
        self.settings = settings or get_settings()
        # ``transport`` is a test seam: production passes None and
        # gets a real network transport; tests inject
        # httpx.MockTransport with canned provider responses.
        self._transport = transport
        self._log = logging.getLogger(
            f"problem1_rag.libraries.{self.name}")

    # -- transport helpers -------------------------------------------
    def _client(self) -> httpx.AsyncClient:
        # Proxy handling: httpx's default trust_env=True parses
        # NO_PROXY from the environment, and this VM's NO_PROXY
        # contains bare IPv6 entries that httpx 0.28 cannot parse
        # (InvalidURL on client construction — while curl works).
        # So: trust_env=False, and pass the egress proxy explicitly
        # when the environment sets one (this VM needs it for egress;
        # Vercel sets none and goes direct). The proxy URL is ambient
        # runtime config, used in-process only, never logged. When a
        # test transport is injected, no proxy is applied at all so
        # MockTransport always wins.
        proxy = (None if self._transport is not None
                 else _env_proxy())
        return httpx.AsyncClient(
            transport=self._transport,
            timeout=self.settings.request_timeout,
            headers={"Accept": "application/json",
                     "User-Agent": "DocuMind-Libraries/1.0"},
            trust_env=False,
            proxy=proxy,
            verify=_env_ca_bundle(),
        )

    @staticmethod
    def _is_transient(status: int | None) -> bool:
        return status is None or status == 429 or status >= 500

    async def _sleep_backoff(self, attempt: int) -> None:
        # 0.5s, 1s, 2s … + up to 250 ms jitter. Bounded: attempts are
        # capped by settings.max_retries, so this never loops forever.
        delay = 0.5 * (2 ** attempt) + random.uniform(0, 0.25)
        await asyncio.sleep(delay)

    async def _call_with_retry(self, label: str, call,
                               deadline: float | None = None):
        """Run ``call(client)`` with bounded retries on transient
        failures. ``call`` is an async callable taking the client.
        Raises LibraryProviderTimeout / LibraryProviderUnavailable.
        Stage F12: when a ``deadline`` (absolute
        ``time.monotonic()``) is passed, every attempt is
        bounded by the time left on it — an attempt is skipped
        outright when under ~2 s remain, a retry is skipped
        when the backoff + a useful attempt no longer fit, and
        a slow attempt is cut off at the remaining budget
        (2 s floor) instead of running the full
        ``request_timeout`` past the step's budget. A slow
        provider therefore degrades this step instead of
        blowing its 45 s deadline with 3 × 20 s attempts."""
        import time as _time

        def _remaining() -> float | None:
            if deadline is None:
                return None
            return deadline - _time.monotonic()

        last_error: Exception | None = None
        attempts = 1 + max(0, self.settings.max_retries)
        for attempt in range(attempts):
            remaining = _remaining()
            if remaining is not None and remaining <= 2.0:
                # No useful attempt fits any more: report a
                # timeout instead of starting a call that
                # cannot finish inside the budget.
                raise LibraryProviderTimeout(
                    self.name, f"timed out on {label}")
            try:
                async with self._client() as client:
                    if remaining is None:
                        return await call(client)
                    timeout = max(
                        2.0, min(self.settings.request_timeout,
                                 remaining))
                    return await asyncio.wait_for(
                        call(client), timeout=timeout)
            except asyncio.TimeoutError as exc:
                last_error = exc
                self._log.warning(
                    "provider timeout attempt=%d/%d label=%s",
                    attempt + 1, attempts, label)
            except httpx.TimeoutException as exc:
                last_error = exc
                self._log.warning(
                    "provider timeout attempt=%d/%d label=%s",
                    attempt + 1, attempts, label)
            except httpx.TransportError as exc:
                last_error = exc
                self._log.warning(
                    "provider transport error attempt=%d/%d label=%s",
                    attempt + 1, attempts, label)
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if not self._is_transient(status) or attempt == attempts - 1:
                    raise LibraryProviderUnavailable(
                        self.name,
                        f"HTTP {status} on {label}") from exc
                last_error = exc
                self._log.warning(
                    "provider HTTP %s attempt=%d/%d label=%s",
                    status, attempt + 1, attempts, label)
            if attempt < attempts - 1:
                # A retry only when the backoff + a useful
                # attempt still fit inside the deadline.
                remaining = _remaining()
                if remaining is not None and remaining <= 3.0:
                    break
                await self._sleep_backoff(attempt)
        if isinstance(last_error, (httpx.TimeoutException,
                                   asyncio.TimeoutError)):
            raise LibraryProviderTimeout(
                self.name, f"timed out on {label}") from last_error
        raise LibraryProviderUnavailable(
            self.name, f"unavailable on {label}") from last_error

    # -- interface (subclasses implement what they declare) ----------
    async def search(self, query: str, *, limit: int = 10,
                     book_id: str | None = None,
                     cursor: str | None = None,
                     page: int | None = None,
                     deadline: float | None = None) -> ProviderSearchResult:
        raise UnsupportedOperation(self.name, "search not supported")

    async def search_scoped(self, query: str, *,
                            book_ids: list[str] | None = None,
                            book_names: list[str] | None = None,
                            category_ids: list[int] | None = None,
                            limit: int = 10,
                            difficulty: str = "easy",
                            cursor: str | None = None,
                            deadline: float | None = None,
                            ) -> ProviderSearchResult:
        """Follow-up search scoped to books / categories
        (radical redesign §0.3/§2.4). Default: unsupported —
        a provider implements it only when its API offers a
        real server-side scope. Shamela implements
        ``shamela_find_scoped`` (follow-up only, never the
        first call); Turath maps it onto its server-side
        ``?book=`` search."""
        raise UnsupportedOperation(self.name,
                                   "search_scoped not supported")

    async def get_page(self, book_id: str, *,
                       page_id: int | None = None,
                       volume: int | None = None,
                       page: int | None = None,
                       max_chars: int = 10_000,
                       deadline: float | None = None) -> LibraryResult | None:
        raise UnsupportedOperation(self.name, "get_page not supported")

    async def get_book_info(self, book_id: str) -> BookInfo | None:
        raise UnsupportedOperation(self.name, "get_book_info not supported")

    async def get_author(self, author_id: int) -> dict | None:
        raise UnsupportedOperation(self.name, "get_author not supported")

    async def health_check(self) -> bool:
        """Cheap liveness probe. True = provider answered; False =
        anything else (never raises)."""
        raise UnsupportedOperation(self.name, "health_check not supported")

    def info(self, enabled: bool) -> ProviderInfo:
        return ProviderInfo(
            name=self.name, enabled=enabled,
            capabilities=self.capabilities,
            base_url=self._base_url(), scope=self.scope)

    def _base_url(self) -> str:
        return ""
