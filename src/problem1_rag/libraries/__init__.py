"""Live Multi-Library Arabic RAG (Shamela + Turath) — phases 2–3.

Provider layer (phase 2) + unified live search (phase 3) +
Arabic hybrid retrieval (phase 4) + citation-grounded RAG
(phase 5). Live-only: no book corpus is downloaded, mirrored,
or persisted; search responses live in a short-lived in-memory
cache at most (TTL ``LIBRARY_CACHE_TTL``). See
docs/libraries-phase4-5.md.
"""
from __future__ import annotations

from .citations import (
    Citation, build_evidence_context, extract_cited_ids, format_citation,
    strip_unknown_citations, verify_citations,
)
from .config import LibrarySettings, get_settings
from .facets import (
    assemble_facet_evidence, collect_facet_evidence, detect_grouping,
    facet_coverage_note, facets_needing_lists,
)
from .lists import detect_enumerations
from .normalize import (
    extract_quoted_phrases, normalize_arabic, normalize_tokens, phrase_in,
)
from .providers import LibraryProvider
from .rag import answer_from_libraries
from .ranking import (
    LibraryReranker, NoOpReranker, RankedResult, apply_reranker,
    is_answerable, rank_candidates, resolve_reranker,
)
from .research import (
    SourceGroup, compare_from_libraries, expand_queries,
    group_by_book_author, research_from_libraries,
)
from .schema import BookInfo, LibraryResult
from .service import UnifiedLibrarySearch, build_service
from .shamela import ShamelaProvider
from .turath import TurathProvider

__all__ = [
    "BookInfo",
    "Citation",
    "LibraryProvider",
    "LibraryReranker",
    "LibraryResult",
    "LibrarySettings",
    "NoOpReranker",
    "RankedResult",
    "ShamelaProvider",
    "SourceGroup",
    "TurathProvider",
    "UnifiedLibrarySearch",
    "answer_from_libraries",
    "apply_reranker",
    "assemble_facet_evidence",
    "collect_facet_evidence",
    "detect_enumerations",
    "detect_grouping",
    "facet_coverage_note",
    "facets_needing_lists",
    "build_evidence_context",
    "build_service",
    "compare_from_libraries",
    "expand_queries",
    "extract_cited_ids",
    "extract_quoted_phrases",
    "format_citation",
    "get_settings",
    "group_by_book_author",
    "is_answerable",
    "normalize_arabic",
    "normalize_tokens",
    "phrase_in",
    "rank_candidates",
    "research_from_libraries",
    "resolve_reranker",
    "strip_unknown_citations",
    "verify_citations",
]
