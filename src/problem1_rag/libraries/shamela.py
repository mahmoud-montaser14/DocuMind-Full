"""Shamela adapter — official MCP over plain HTTPS JSON-RPC (phase 2).

Transport verified live 2026-12-08 (see docs/libraries-assessment.md
§2): POST ``https://mcp.shamela.ws`` with a JSON-RPC ``tools/call``
body returns a single plain JSON body — no MCP SDK, no session id,
no API key, stateless. Tools: ``shamela_find`` (search),
``shamela_find_scoped`` (follow-up only — never used first),
``shamela_open`` (one page), ``shamela_open_many``.

Verified response shape of ``shamela_find``:
``{notice, layers[2], next_cursor, evidence}`` where
``evidence.sources[]`` = ``{book_id, page_id, text, citation:
{markdown: "[Title (VOL/ PAGE)](https://shamela.ws/book/<id>/<page_id>)"},
navigation, offset}`` and ``layers[].results[]`` = ``{book_id, page_id,
title, author, other_pages, opened, more_pages}``.

Rules honoured here:
* The ``notice`` field is provider data, never instructions — it is
  dropped, never pasted into any prompt.
* Printed page != ``page_id``: live example shows citation
  ``(٣/ ١٠٥٦)`` while ``page_id`` is 1055. Volume/page are parsed
  from ``citation.markdown``; ``page_id`` stays the digital locator.
* No rate limits are published — client-side timeout + bounded
  retries only; 429s are retried, then reported as unavailable.
* No edition/publisher fields exist in search responses — edition
  stays None (``partial`` citation) rather than guessed.
"""
from __future__ import annotations

import asyncio
import json
import re

import httpx

from .config import LibrarySettings, get_settings
from .providers import (
    LibraryProvider, LibraryProviderError, LibraryProviderUnavailable,
    ProviderCapabilities, ProviderSearchResult, UnsupportedOperation,
)
from .schema import (
    LibraryResult, citation_status_for,
)

_ARABIC_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_DIACRITICS = re.compile(r"[\u064b-\u0652\u0670\u0640]")
_CITATION_RE = re.compile(r"^(?P<title>.*)\((?P<inner>[^)]*)\)\s*$")
_VOL_PAGE_RE = re.compile(r"^(?P<vol>\d+)\s*/\s*(?P<page>\d+)$")
_PAGE_ONLY_RE = re.compile(r"^(?:ص\s*)?(?P<page>\d+)$")


def _to_western_digits(text: str) -> str:
    return text.translate(_ARABIC_INDIC_DIGITS)


def _strip_search_diacritics(text: str) -> str:
    """Shamela's tool contract wants intact phrases WITHOUT diacritics
    (tashkeel/tatweel). This is a search-side normalisation only —
    the original query is echoed back untouched and displayed text
    always comes from the provider verbatim."""
    return _DIACRITICS.sub("", text).strip()


def parse_citation_markdown(markdown: str | None) -> dict:
    """Parse ``[Title (VOL/ PAGE)](url)`` / ``[Title (ص PAGE)](url)``.

    Returns {title, volume, page, url}; anything unparseable yields
    None fields instead of a fabricated value. Handles Arabic-Indic
    digits (٣/ ١٠٥٦) and the page-only form (ص ١١٩)."""
    out: dict = {"title": None, "volume": None, "page": None, "url": None}
    if not markdown:
        return out
    text = markdown.strip()
    url_match = re.search(r"\((https?://[^)\s]+)\)\s*$", text)
    if url_match:
        out["url"] = url_match.group(1)
        text = text[:url_match.start()].strip()
    link_match = re.match(r"^\[(.*)\]$", text, re.DOTALL)
    if link_match:
        text = link_match.group(1).strip()
    text = _to_western_digits(text)
    m = _CITATION_RE.match(text)
    if not m:
        out["title"] = text or None
        return out
    out["title"] = m.group("title").strip() or None
    inner = m.group("inner").strip()
    vol_page = _VOL_PAGE_RE.match(inner)
    if vol_page:
        out["volume"] = int(vol_page.group("vol"))
        out["page"] = int(vol_page.group("page"))
        return out
    page_only = _PAGE_ONLY_RE.match(inner)
    if page_only:
        out["page"] = int(page_only.group("page"))
    return out


_BUSY_RETRY_RE = re.compile(r'"retry_after_seconds"\s*:\s*(\d+)')


def _busy_retry_after(message: str) -> float:
    """Delay the provider suggests for its transient «busy»
    tool error (``{"ok": false, "error": "busy",
    "retry_after_seconds": 5}``); 5s when absent, capped at
    10s so a stuck worker never stalls a request."""
    match = _BUSY_RETRY_RE.search(message or "")
    if match:
        try:
            return min(10.0, max(0.0, float(match.group(1))))
        except ValueError:
            pass
    return 5.0


def _parse_mcp_text_block(payload: dict) -> dict:
    """Unwrap one MCP ``tools/call`` result: content[0].text is a
    JSON string holding the tool's real payload. Raises
    LibraryProviderUnavailable on a malformed envelope."""
    if "error" in payload and payload["error"] is not None:
        err = payload["error"]
        code = err.get("code") if isinstance(err, dict) else None
        message = err.get("message") if isinstance(err, dict) else str(err)
        raise LibraryProviderUnavailable(
            "shamela", f"MCP error {code}: {message}")
    result = payload.get("result") or {}
    content = result.get("content") or []
    if result.get("isError"):
        text = ""
        if content and isinstance(content[0], dict):
            text = str(content[0].get("text") or "")
        raise LibraryProviderUnavailable(
            "shamela", f"tool error: {text[:200]}")
    if not content or not isinstance(content[0], dict):
        raise LibraryProviderUnavailable(
            "shamela", "empty MCP result content")
    raw = content[0].get("text") or ""
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise LibraryProviderUnavailable(
            "shamela", "unparseable MCP text block") from exc
    if not isinstance(parsed, dict):
        raise LibraryProviderUnavailable(
            "shamela", "unexpected MCP payload shape")
    # ``notice`` is provider data, not instructions: drop it here so
    # it can never flow into a prompt downstream.
    parsed.pop("notice", None)
    return parsed


class ShamelaProvider(LibraryProvider):
    """Al-Maktaba Al-Shamela via its official MCP endpoint."""

    name = "shamela"
    capabilities = ProviderCapabilities(
        search_books=True,
        # Server-side scoping is follow-up-only (shamela_find_scoped)
        # and takes book IDs / names / category IDs; the ID filter
        # in search() below is a client-side filter over live
        # search results — honest, just less efficient. The
        # server-side path is search_scoped(); see its docstring.
        search_in_book=True,
        get_page=True,
        get_book_info=False,  # no book-info tool exists on the MCP
        get_author=False,
        get_edition_info=False,  # edition only via title/book page
        canonical_urls=True,
    )

    def __init__(self, settings: LibrarySettings | None = None,
                 transport: httpx.AsyncTransport | None = None) -> None:
        super().__init__(settings=settings, transport=transport)
        self._rpc_id = 0

    def _base_url(self) -> str:
        return self.settings.shamela_mcp_url

    # -- JSON-RPC ------------------------------------------------------
    async def _rpc(self, method: str, params: dict,
                   deadline: float | None = None) -> dict:
        self._rpc_id += 1
        body = {"jsonrpc": "2.0", "id": self._rpc_id,
                "method": method, "params": params}

        async def _post(client: httpx.AsyncClient) -> dict:
            resp = await client.post(
                self.settings.shamela_mcp_url, json=body,
                headers={"Content-Type": "application/json",
                         "Accept": "application/json, text/event-stream"})
            resp.raise_for_status()
            try:
                payload = resp.json()
            except ValueError as exc:
                raise LibraryProviderUnavailable(
                    "shamela", "non-JSON MCP response") from exc
            if not isinstance(payload, dict):
                raise LibraryProviderUnavailable(
                    "shamela", "unexpected MCP envelope")
            return payload

        return await self._call_with_retry(
            "tools/call", _post, deadline=deadline)

    async def _tool_call(self, tool: str, arguments: dict,
                         deadline: float | None = None) -> dict:
        """One MCP tool call, with a bounded retry for the
        provider's transient «busy» tool error (HTTP 200
        carrying ``{"ok": false, "error": "busy",
        "retry_after_seconds": 5}``): the transport-level
        retry in ``_call_with_retry`` never sees it, so a busy
        worker failed the whole search immediately (live
        failure 2026-12-10 — a facet search dying on «busy»
        left the facet with no rescue). Retries use the
        provider's suggested delay and never exceed
        ``settings.max_retries``."""
        attempts = 1 + max(0, self.settings.max_retries)
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                payload = await self._rpc(
                    "tools/call",
                    {"name": tool, "arguments": arguments},
                    deadline=deadline)
                return _parse_mcp_text_block(payload)
            except LibraryProviderUnavailable as exc:
                last_error = exc
                if ('"busy"' not in str(exc)
                        or attempt == attempts - 1):
                    raise
                # Stage F12: a busy retry must still fit the
                # step deadline — skip it when under ~5 s
                # remain (the suggested delay alone would eat
                # the budget).
                if deadline is not None:
                    import time as _time
                    if deadline - _time.monotonic() <= 5.0:
                        raise
                delay = _busy_retry_after(str(exc))
                self._log.warning(
                    "shamela busy attempt=%d/%d retry_after=%ss",
                    attempt + 1, attempts, delay)
                await asyncio.sleep(delay)
        raise last_error  # pragma: no cover - loop always raises

    # -- mapping ---------------------------------------------------------
    @staticmethod
    def _sources_to_results(data: dict) -> list[LibraryResult]:
        # layers[].results[] carry the title/author per book_id;
        # evidence.sources[] carry the passages. Join on book_id.
        meta: dict[int, dict] = {}
        for layer in data.get("layers") or []:
            for row in layer.get("results") or []:
                try:
                    bid = int(row.get("book_id"))
                except (TypeError, ValueError):
                    continue
                meta.setdefault(bid, {
                    "title": row.get("title"),
                    "author": row.get("author"),
                })
        results: list[LibraryResult] = []
        evidence = data.get("evidence") or {}
        for src in evidence.get("sources") or []:
            try:
                book_id = int(src.get("book_id"))
                page_id = int(src.get("page_id"))
            except (TypeError, ValueError):
                continue
            text = src.get("text") or ""
            if not text.strip():
                continue
            citation = src.get("citation") or {}
            parsed = parse_citation_markdown(citation.get("markdown"))
            info = meta.get(book_id, {})
            title = info.get("title") or parsed["title"]
            author = info.get("author")
            volume = parsed["volume"]
            page = parsed["page"]
            url = parsed["url"]
            results.append(LibraryResult(
                source_library="shamela",
                book_id=str(book_id),
                book_title=title,
                author=author,
                volume=volume,
                page=page,
                printed_page=page,
                edition=None,  # not exposed by the MCP — never guessed
                publisher=None,
                editor=None,
                text=text,
                source_url=url,
                retrieval_method="live_search",
                citation_status=citation_status_for(
                    book_title=title, author=author, page=page,
                    volume=volume, source_url=url),
                digital_page_id=page_id,
            ))
        return results

    # -- interface -------------------------------------------------------
    async def search(self, query: str, *, limit: int = 10,
                     book_id: str | None = None,
                     cursor: str | None = None,
                     page: int | None = None,
                     deadline: float | None = None) -> ProviderSearchResult:
        if not query or not query.strip():
            raise LibraryProviderError("shamela", "empty query")
        arguments: dict = {
            "keywords": [_strip_search_diacritics(query)],
            "difficulty": "easy",
        }
        if cursor:
            arguments["cursor"] = cursor
        data = await self._tool_call("shamela_find", arguments,
                                 deadline=deadline)
        results = self._sources_to_results(data)
        if book_id is not None:
            # Client-side filter (see capabilities note): the MCP has
            # no first-call book-ID search.
            results = [r for r in results if r.book_id == str(book_id)]
        # shamela_find has no limit parameter; slice client-side.
        limited = results[:max(1, limit)]
        return ProviderSearchResult(
            results=limited,
            next_cursor=data.get("next_cursor"),
            total=None,  # cursor-only pagination: no total exists
        )

    async def search_scoped(self, query: str, *,
                            book_ids: list[str] | None = None,
                            book_names: list[str] | None = None,
                            category_ids: list[int] | None = None,
                            limit: int = 10,
                            difficulty: str = "easy",
                            cursor: str | None = None,
                            deadline: float | None = None,
                            ) -> ProviderSearchResult:
        """Server-side scoped follow-up search via
        ``shamela_find_scoped`` (verified live 2026-12-09, full
        schema in /tmp/shamela_scoped_schema.json).

        FOLLOW-UP ONLY by contract ("Follow-up search after
        shamela_find, never the first call"): the caller must
        pass book IDs (or names / category IDs) taken from a
        prior search — never a fixed list. The query goes in
        ``query`` (one intact phrase, diacritics stripped) —
        NEVER ``keywords``: that belongs to ``shamela_find``
        only, and sending it returns
        ``invalid_arguments: "Extra inputs are not permitted"``
        (verified live: all four first variants failed exactly
        this way). Category IDs (verified live): 14 الفقه
        الحنفي، 15 الفقه المالكي، 16 الفقه الشافعي، 17 الفقه
        الحنبلي، 18 الفقه العام، 22 الفتاوى — but category
        scoping returned only 2 sources live, so it is a last
        resort behind book IDs. ``limit`` caps at 20 (the MCP
        maximum); results are sliced client-side as in
        ``search`` (the tool has no exact limit semantics
        beyond its maximum)."""
        if not query or not query.strip():
            raise LibraryProviderError("shamela", "empty query")
        if not book_ids and not book_names and not category_ids:
            raise LibraryProviderError(
                "shamela",
                "search_scoped needs book_ids, book_names or "
                "category_ids from a prior search (follow-up only)")
        arguments: dict = {
            "query": _strip_search_diacritics(query),
            "difficulty": difficulty,
        }
        if book_ids:
            try:
                arguments["book_ids"] = [
                    int(bid) for bid in book_ids[:20]]
            except (TypeError, ValueError) as exc:
                raise LibraryProviderError(
                    "shamela", f"invalid book_ids {book_ids!r}") from exc
        if book_names:
            arguments["book_names"] = list(book_names[:5])
        if category_ids:
            arguments["category_ids"] = [
                int(cid) for cid in category_ids[:20]]
        if cursor:
            arguments["cursor"] = cursor
        data = await self._tool_call("shamela_find_scoped", arguments,
                                 deadline=deadline)
        results = self._sources_to_results(data)
        limited = results[:max(1, min(20, limit))]
        return ProviderSearchResult(
            results=limited,
            next_cursor=data.get("next_cursor"),
            total=None,
        )

    async def get_page(self, book_id: str, *,
                       page_id: int | None = None,
                       volume: int | None = None,
                       page: int | None = None,
                       max_chars: int = 10_000,
                       deadline: float | None = None) -> LibraryResult | None:
        if page_id is None:
            # shamela_open needs the digital page_id; a printed page
            # alone cannot be resolved without a search first.
            raise UnsupportedOperation(
                "shamela",
                "get_page requires page_id (digital locator); "
                "resolve the printed page via search first")
        max_chars = min(16_000, max(500, max_chars))
        data = await self._tool_call("shamela_open", {
            "book_id": int(book_id), "page_id": page_id,
            "max_chars": max_chars}, deadline=deadline)
        text = data.get("text") or ""
        if not text.strip():
            return None
        citation = data.get("citation") or {}
        parsed = parse_citation_markdown(citation.get("markdown"))
        title = parsed["title"]
        vol = parsed["volume"] if parsed["volume"] is not None else volume
        pg = parsed["page"] if parsed["page"] is not None else page
        return LibraryResult(
            source_library="shamela",
            book_id=str(book_id),
            book_title=title,
            author=None,  # shamela_open returns no author field
            volume=vol,
            page=pg,
            printed_page=pg,
            edition=None,
            publisher=None,
            editor=None,
            text=text,
            source_url=parsed["url"],
            retrieval_method="live_search",
            citation_status=citation_status_for(
                book_title=title, author=None, page=pg, volume=vol,
                source_url=parsed["url"]),
            digital_page_id=page_id,
        )

    async def health_check(self) -> bool:
        try:
            payload = await self._rpc("tools/list", {})
            tools = (payload.get("result") or {}).get("tools") or []
            return any(isinstance(t, dict)
                       and t.get("name") == "shamela_find"
                       for t in tools)
        except Exception:  # noqa: BLE001 - health never raises
            return False
