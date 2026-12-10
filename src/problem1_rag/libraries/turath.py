"""Turath adapter — direct public REST API (phase 2).

Transport verified live 2026-12-08 (see docs/libraries-assessment.md
§3): plain HTTPS GET to ``https://api.turath.io``, no key. The two
third-party MCP servers (adelpro/turath-mcp, opin22/turath-mcp) are
both stdio-only / self-hosted and unusable from Vercel serverless,
so this adapter calls the same underlying endpoints directly:

* ``GET /search?q=…&ver=3`` (+ ``page=``, ``book=``) — 20/page,
  ``count`` total; ``book=`` server-side book filter VERIFIED live.
* ``GET /page?book_id=…&pg=…&ver=3`` — one page; ``pg`` is the
  DIGITAL ``page_id`` (live example: pg=141 -> page_id 141,
  printed page 128).
* ``GET /book?id=…&include=indexes&ver=3`` — metadata + indexes
  (``page_map``, ``print_pg_to_pg``, ``volume_bounds``); SMOKE-TESTED
  2026-12-08: HTTP 200, 225 KB for id 17616.
* ``GET /author?id=…&ver=3`` — author metadata.

Verified quirks handled here:
* ``meta`` arrives as a JSON-ENCODED STRING, not an object.
* ``text``/``snip`` contain HTML markup (``<em>`` highlights,
  ``<span data-type="title">``) — stripped before display/embedding.
* ``page`` (printed) and ``page_id`` (digital) are both present.
* ``vol`` may be a non-numeric label (e.g. "مقدمة") — kept as
  ``volume_label``, never forced into an int.

BLOCKED (recorded, not faked): ``https://files.turath.io/books/<id>.json``
(the full-book dump behind the MCPs' ``get_book_file``) returns
HTTP 404 for BOTH ids in the SDK docs' own examples (17616, 147927),
tested 2026-12-08 — so no full-book dump is implemented. Live-only
``get_page`` is the retrieval path anyway; a bulk dump would violate
the spec's no-mirror rule even if it worked.

SCOPE — VERIFIED FULL-TEXT LIBRARY ONLY (resolved 2026-12-08,
user decision "ماشي على المتحققة بس"). The provider serves ONLY
مكتبة تراث (8,609 verified full-text books, official collection
``/collection/turath``) — never the OCR sub-libraries (المكتبة
الوقفية, مكتبة المسجد النبوي). Evidence, all probed live 2026-12-08:
* No scope parameter exists: the SDK's ``SearchOptions``
  (author/book/category/page/precision/sortField), the MCP
  ``search`` tool args, and the official SPA's filter keys
  (``['book','author','cat']``) agree — there is nothing to send.
  A ``source=`` query param was TESTED and is IGNORED by /search
  (identical count + results for turath/waqfeya/prophet-mosque/
  bogus/no-source), so sending one would be a placebo — never send it.
* No sub-library field exists in /search rows or /book meta, and
  /book ``type`` (1/2/5/6) varies WITHIN the Turath library, so it
  is never mapped to a sub-library (see schema.py).
* /search returns Turath-library books only: 149 distinct books
  sampled across 3 queries + deep pages (5/10/20) — 0 outside the
  official 8,609-URL books sitemap (== the published Turath-library
  size); the MCP README's "8,500+ books" matches the same 8,609.
* Positive OCR controls (ground truth from turath.io book pages,
  "المصادر" section): Waqfeya book 1006126 (حجة الوداع — ابن حزم,
  "النص (مستخرج آليًا)") and Mosque book 1012568 — /book → 404,
  /search?book=<id> → count 0, /page → empty. The API's book
  universe IS the Turath library; OCR books are unreachable through
  it, so the restriction holds at the transport, not by filtering.
  Every result is therefore labelled ``sub_library="turath"`` (the
  verified endpoint scope, not a per-row field) and the provider
  declares ``scope = "turath"`` for /libraries/providers.
Caveat (honest): the API is undocumented, so the provider could
extend /search to the OCR libraries without notice. No per-result
API check can guard against that (no field exists); the live smoke
tests in test_libraries_live_smoke.py pin the current coverage
(OCR controls return nothing) and fail honestly if it changes.
"""
from __future__ import annotations

import html as html_lib
import json
import re
from html.parser import HTMLParser

import httpx

from .config import LibrarySettings, get_settings
from .providers import (
    LibraryProvider, LibraryProviderError, LibraryProviderUnavailable,
    ProviderCapabilities, ProviderSearchResult, UnsupportedOperation,
)
from .schema import (
    BookInfo, LibraryResult, citation_status_for,
)

_TAG_RE = re.compile(r"<[^>]+>")


class _TextExtractor(HTMLParser):
    """Strip tags, keep text. <br>/<p> become a space so words do
    not glue together."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):  # noqa: D102
        if tag in ("br", "p", "div"):
            self.parts.append(" ")

    def handle_data(self, data):  # noqa: D102
        self.parts.append(data)

    def text(self) -> str:
        return re.sub(r"\s+", " ", "".join(self.parts)).strip()


def strip_html(value: str | None) -> str:
    """Remove provider HTML markup + entities from a passage. The
    result is display text, not a new quotation — the words are the
    provider's, only the highlight tags are gone."""
    if not value:
        return ""
    parser = _TextExtractor()
    try:
        parser.feed(value)
        text = parser.text()
    except Exception:  # noqa: BLE001 - fall back to regex stripping
        text = _TAG_RE.sub(" ", value)
    return html_lib.unescape(text).strip()


def parse_meta(raw) -> dict:
    """Turath ``meta`` is a JSON-encoded string. Returns {} (never
    raises) when it is missing or unparseable — the caller then
    reports the result as ``partial`` instead of failing the search."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def parse_info_block(info: str | None) -> dict:
    """Parse Turath's free-text ``meta.info`` block (real provider
    data, e.g. ``المؤلف: …\\nالمحقق: …\\nالناشر: …\\nالطبعة: …``)
    into author/editor/publisher/edition. Missing lines stay None —
    never inferred."""
    out = {"author": None, "editor": None, "publisher": None,
           "edition": None, "title": None, "volumes_count": None}
    if not info:
        return out
    labels = {"الكتاب": "title", "المؤلف": "author",
              "المحقق": "editor", "الناشر": "publisher",
              "الطبعة": "edition"}
    for line in info.splitlines():
        line = line.strip()
        if not line or line.startswith("["):
            continue
        m = re.match(r"^([^:：]+)\s*:\s*(.+)$", line)
        if not m:
            continue
        key = labels.get(m.group(1).strip())
        if key:
            out[key] = m.group(2).strip() or None
        elif m.group(1).strip() == "عدد الأجزاء":
            digits = re.search(r"\d+", m.group(2))
            out["volumes_count"] = int(digits.group(0)) if digits else None
    return out


def _as_int(value) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


class TurathProvider(LibraryProvider):
    """Turath (تراث) via its direct public API — no key, no MCP.

    Scope: the verified full-text library ONLY (``/collection/turath``,
    8,609 books). See the module docstring for the verification
    evidence. Every result this adapter returns carries
    ``sub_library="turath"``.
    """

    name = "turath"
    # Official collection slug of the verified full-text library.
    scope = "turath"
    capabilities = ProviderCapabilities(
        search_books=True,
        search_in_book=True,  # server-side: ?book=<id> (verified)
        get_page=True,
        get_book_info=True,
        get_author=True,
        get_edition_info=True,  # via /book meta.info الطبعة line
        canonical_urls=True,  # app.turath.io/book/<id> (book-level;
        # per-page deep link unverified — never constructed)
    )

    def __init__(self, settings: LibrarySettings | None = None,
                 transport: httpx.AsyncTransport | None = None) -> None:
        super().__init__(settings=settings, transport=transport)

    def _base_url(self) -> str:
        return self.settings.turath_api_url

    # -- HTTP ----------------------------------------------------------
    async def _get_json(self, path: str, params: dict,
                        deadline: float | None = None) -> dict:
        params = {**params, "ver": 3}
        url = f"{self.settings.turath_api_url}{path}"

        async def _get(client: httpx.AsyncClient) -> dict:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            try:
                payload = resp.json()
            except ValueError as exc:
                raise LibraryProviderUnavailable(
                    "turath", "non-JSON response") from exc
            if not isinstance(payload, dict):
                raise LibraryProviderUnavailable(
                    "turath", "unexpected response shape")
            return payload

        return await self._call_with_retry(
            f"GET {path}", _get, deadline=deadline)

    # -- mapping ---------------------------------------------------------
    def _row_to_result(self, row: dict) -> LibraryResult | None:
        try:
            book_id = int(row.get("book_id"))
        except (TypeError, ValueError):
            return None
        meta = parse_meta(row.get("meta"))
        text = strip_html(row.get("text")) or strip_html(row.get("snip"))
        if not text:
            return None
        title = meta.get("book_name")
        author = meta.get("author_name")
        vol_raw = meta.get("vol")
        volume = _as_int(vol_raw)
        volume_label = None if volume is not None else (
            str(vol_raw).strip() if vol_raw not in (None, "") else None)
        page = _as_int(meta.get("page"))
        page_id = _as_int(meta.get("page_id"))
        return LibraryResult(
            source_library="turath",
            sub_library="turath",  # verified endpoint scope (see
            # module docstring) — the API exposes no per-row field.
            book_id=str(book_id),
            book_title=title,
            author=author,
            volume=volume,
            volume_label=volume_label,
            page=page,
            printed_page=page,
            edition=None,  # search rows carry no edition data
            publisher=None,
            editor=None,
            text=text,
            source_url=f"https://app.turath.io/book/{book_id}",
            retrieval_method="live_search",
            citation_status=citation_status_for(
                book_title=title, author=author, page=page,
                volume=volume,
                source_url=f"https://app.turath.io/book/{book_id}"),
            digital_page_id=page_id,
        )

    # -- interface -------------------------------------------------------
    async def search(self, query: str, *, limit: int = 10,
                     book_id: str | None = None,
                     cursor: str | None = None,
                     page: int | None = None,
                     deadline: float | None = None) -> ProviderSearchResult:
        if not query or not query.strip():
            raise LibraryProviderError("turath", "empty query")
        params: dict = {"q": query.strip()}
        if page is not None:
            params["page"] = max(1, page)
        if book_id is not None:
            try:
                params["book"] = int(book_id)
            except (TypeError, ValueError) as exc:
                raise LibraryProviderError(
                    "turath", f"invalid book_id {book_id!r}") from exc
        payload = await self._get_json("/search", params,
                                   deadline=deadline)
        results: list[LibraryResult] = []
        for row in payload.get("data") or []:
            if isinstance(row, dict):
                mapped = self._row_to_result(row)
                if mapped is not None:
                    results.append(mapped)
        # API serves 20/page; honour the caller's smaller limit.
        limited = results[:max(1, limit)]
        total = _as_int(payload.get("count"))
        current_page = page or 1
        next_page = None
        if total is not None and current_page * 20 < total:
            next_page = current_page + 1
        # Turath pagination is a page NUMBER, not a cursor: encode
        # it in next_cursor as "page:<n>" so the service can pass it
        # back opaquely; the router exposes it as turath.next_page.
        return ProviderSearchResult(
            results=limited,
            next_cursor=f"page:{next_page}" if next_page else None,
            total=total,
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
        """Thin alias for the shared scoped interface (§6.2):
        Turath's book-scoped search already exists and is
        server-side (``GET /search?q=…&book=<id>&ver=3``), so
        this maps onto ``search(book_id=…)``. Only the FIRST
        book ID is used — the API takes one ``book=`` per
        call; callers needing several books call once per
        book. `book_names` / `category_ids` / `difficulty` /
        `cursor` have no Turath equivalent and are ignored
        (never faked into a scope the API does not offer)."""
        if not book_ids:
            raise LibraryProviderError(
                "turath",
                "search_scoped needs book_ids from a prior search")
        return await self.search(query, limit=limit,
                                 book_id=book_ids[0],
                                 deadline=deadline)

    async def get_page(self, book_id: str, *,
                       page_id: int | None = None,
                       volume: int | None = None,
                       page: int | None = None,
                       max_chars: int = 10_000,
                       deadline: float | None = None) -> LibraryResult | None:
        if page_id is None:
            raise UnsupportedOperation(
                "turath",
                "get_page requires page_id (digital locator); "
                "resolve the printed page via /book print_pg_to_pg "
                "or via search first")
        try:
            bid = int(book_id)
        except (TypeError, ValueError) as exc:
            raise LibraryProviderError(
                "turath", f"invalid book_id {book_id!r}") from exc
        payload = await self._get_json(
            "/page", {"book_id": bid, "pg": page_id},
            deadline=deadline)
        meta = payload.get("meta") or {}
        if isinstance(meta, str):
            meta = parse_meta(meta)
        text = strip_html(payload.get("text"))
        if not text:
            return None
        title = meta.get("book_name")
        author = meta.get("author_name")
        vol_raw = meta.get("vol")
        vol = _as_int(vol_raw)
        volume_label = None if vol is not None else (
            str(vol_raw).strip() if vol_raw not in (None, "") else None)
        pg = _as_int(meta.get("page"))
        pid = _as_int(meta.get("page_id"))
        return LibraryResult(
            source_library="turath",
            sub_library="turath",  # verified endpoint scope (see
            # module docstring) — the API exposes no per-row field.
            book_id=str(bid),
            book_title=title,
            author=author,
            volume=vol if vol is not None else volume,
            volume_label=volume_label,
            page=pg if pg is not None else page,
            printed_page=pg if pg is not None else page,
            edition=None,  # /page carries no edition data
            publisher=None,
            editor=None,
            text=text[:max(500, max_chars)],
            source_url=f"https://app.turath.io/book/{bid}",
            retrieval_method="live_search",
            citation_status=citation_status_for(
                book_title=title, author=author,
                page=pg if pg is not None else page,
                volume=vol if vol is not None else volume,
                source_url=f"https://app.turath.io/book/{bid}"),
            digital_page_id=pid if pid is not None else page_id,
        )

    async def get_book_info(self, book_id: str) -> BookInfo | None:
        try:
            bid = int(book_id)
        except (TypeError, ValueError) as exc:
            raise LibraryProviderError(
                "turath", f"invalid book_id {book_id!r}") from exc
        payload = await self._get_json(
            "/book", {"id": bid, "include": "indexes"})
        meta = payload.get("meta") or {}
        if isinstance(meta, str):
            meta = parse_meta(meta)
        if not meta:
            return None
        info = parse_info_block(meta.get("info"))
        indexes = payload.get("indexes") or {}
        volumes = indexes.get("volumes") or []
        return BookInfo(
            source_library="turath",
            book_id=str(bid),
            title=meta.get("name") or info["title"],
            author=info["author"],
            author_id=_as_int(meta.get("author_id")),
            editor=info["editor"],
            publisher=info["publisher"],
            edition=info["edition"],
            category_id=_as_int(meta.get("cat_id")),
            volumes=[str(v) for v in volumes],
            source_url=f"https://app.turath.io/book/{bid}",
            raw_meta={k: meta.get(k) for k in
                      ("id", "type", "printed", "version", "cat_id",
                       "author_id", "date_built")},
        )

    async def get_author(self, author_id: int) -> dict | None:
        payload = await self._get_json("/author", {"id": int(author_id)})
        if not payload.get("id") and not payload.get("name"):
            return None
        return {"id": payload.get("id"),
                "name": payload.get("name"),
                "biography": payload.get("biography")}

    async def health_check(self) -> bool:
        # /author?id=44 (النووي) is a small, stable probe — cheaper
        # than a search and independent of any query text.
        try:
            author = await self.get_author(44)
            return bool(author and author.get("name"))
        except Exception:  # noqa: BLE001 - health never raises
            return False
