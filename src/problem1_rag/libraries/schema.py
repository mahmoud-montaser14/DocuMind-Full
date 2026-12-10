"""Live Multi-Library Arabic RAG — unified result schema (spec §6, §10).

One schema for both providers. Rules, enforced here and in every
adapter:

* Missing values are ``None`` — never invent an author, edition,
  publisher, page, or URL.
* ``text`` is the provider's ORIGINAL verbatim passage. Any
  normalisation happens on a ranking copy elsewhere, never here.
* Printed page (``page``) and digital locator (``digital_page_id``)
  are different numbers — never use one as the other.
* Different editions are never merged: two results from the same
  title with different edition/publisher data stay two results.
* ``citation_status``: ``verified`` = book + author + page/volume +
  source URL all present; ``partial`` = attributable to a book but
  some citation metadata is missing; ``unavailable`` = the passage
  cannot be reliably attributed to a source at all.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

CitationStatus = Literal["verified", "partial", "unavailable"]
SourceLibrary = Literal["shamela", "turath"]


class LibraryResult(BaseModel):
    """One retrieved passage, normalised across providers (spec §6)."""

    source_library: SourceLibrary
    book_id: str
    book_title: str | None = None
    author: str | None = None
    volume: int | None = None
    # Raw volume label when the provider's volume is not a number
    # (Turath: "مقدمة" for the introduction volume).
    volume_label: str | None = None
    # Printed page number (what a reader cites). NOT the digital id.
    page: int | None = None
    printed_page: int | None = None
    edition: str | None = None
    publisher: str | None = None
    editor: str | None = None
    # Original verbatim passage text from the provider.
    text: str
    source_url: str | None = None
    retrieval_method: str = "live_search"
    # Provider-supplied relevance, when the provider returns one.
    # Both live providers rank without exposing a score, so this is
    # None for phase 2–3; phase 4 derives fusion scores from rank.
    relevance_score: float | None = None
    citation_status: CitationStatus = "partial"
    # Digital locator (Shamela ``page_id`` / Turath ``page_id``) —
    # the id to pass back to the provider's read call. Never cited
    # as a printed page.
    digital_page_id: int | None = None
    # Multi-page enumeration span (radical redesign §1.5): when
    # continuation pages were merged into this one evidence unit,
    # the printed-page range they span, e.g. "246–249". None =
    # a single page; the citation renders the range instead of
    # the single page. Never invented — set only from pages
    # actually fetched live.
    page_range: str | None = None
    # Cross-provider duplicates collapsed into THIS result by
    # ``ranking._dedupe``: the same passage served by a second
    # library (same fatwa on Shamela and Turath) keeps ONE
    # evidence record, and the collapsed copies' citations are
    # recorded here so provenance is not lost — the surviving
    # group can still say which libraries served the passage.
    # Each entry: {"source_library", "book_id", "source_url"}.
    merged_copies: list[dict] = Field(default_factory=list)
    # Turath only: the API exposes NO per-row sub-library field
    # (no field in /search or /book, verified 2026-12-08) and /book
    # ``type`` varies within the Turath library, so it is never
    # guessed from ``type``. Instead Turath results carry the
    # VERIFIED endpoint scope "turath" (the 8,609-book full-text
    # library — the API's whole book universe; OCR books return
    # 404 / count 0 / empty page, see turath.py). Shamela leaves
    # this None (whole-library scope, no sub-libraries).
    sub_library: str | None = None

    def model_post_init(self, __context) -> None:  # noqa: D102
        # printed_page mirrors page when only one is known; the
        # adapters set both explicitly when the provider gives both.
        if self.printed_page is None:
            object.__setattr__(self, "printed_page", self.page)


def citation_status_for(*, book_title, author, page, volume,
                        source_url) -> CitationStatus:
    """Derive citation_status from which fields are actually present."""
    if book_title and source_url and (page is not None or volume is not None):
        # Author is desirable but a book+page+URL attribution is
        # already verifiable; missing author alone -> partial.
        return "verified" if author else "partial"
    if book_title or source_url:
        return "partial"
    return "unavailable"


class BookInfo(BaseModel):
    """Book metadata as returned by a provider (never invented)."""

    source_library: SourceLibrary
    book_id: str
    title: str | None = None
    author: str | None = None
    author_id: int | None = None
    editor: str | None = None
    publisher: str | None = None
    edition: str | None = None
    category_id: int | None = None
    volumes: list[str] = Field(default_factory=list)
    source_url: str | None = None
    # Provider-native metadata kept verbatim for traceability.
    raw_meta: dict = Field(default_factory=dict)
