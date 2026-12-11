"""Live Multi-Library Arabic RAG — facet decomposition +
per-facet evidence assembly (radical redesign 2026-12-09,
design §2–§3).

Mahmoud's proposal, adopted as the pipeline shape: decompose
the question into facets first; run one parallel live search
per facet (topic + facet) so no facet can be crowded out by
another; assemble per-facet evidence with reserved slots
inside a 15-passage window; hand the LLM evidence labelled by
facet, with coverage judged per facet by whether an
ENUMERATION for that facet is present — never by whether the
facet's name was merely mentioned.

This module owns the madhhab machinery moved out of rag.py
(``_MADHHAB_NAMES`` / ``asks_all_madhhabs`` /
``covered_madhhabs`` / ``covered_madhhabs_by_position`` /
``facet_search_query``) so rag.py and research.py both import
from here — never the reverse. ``lists.py`` (pure detection)
and ``ranking.py`` are the only other imports from this
package; ``topic.py`` supplies the search-topic extraction.

Coverage, redefined (§3): a facet counts as covered ONLY when
an enumeration attributed to it (confirmed A1/A2, or
provisional A3 — the design's recommended default for D4,
flagged for Mahmoud's confirmation) is in the assembled
evidence. Mentioning the facet's name, attributing a single
position to it, or having two passing mentions — none of
these is coverage any more. ``covered_madhhabs_by_position``
is kept, but demoted: it feeds only the human-readable
coverage note's "mentioned" state, never any trigger.
``schools_needing_evidence`` (min-2-passages) is deleted:
one complete enumeration is coverage; two passing mentions
are not.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field

from .citations import (
    assign_evidence_ids, provider_note as _shared_provider_note,
    remaining as _shared_remaining,
)
from .config import LibrarySettings, get_settings
from .lists import (
    _COUNT_NOUNS, attribute_enumeration, attributed_facets,
    detect_enumerations, ends_mid_list, variants_for_facet,
)
from .normalize import normalize_arabic, normalize_words
from .ranking import RankedResult, apply_reranker, rank_candidates

from .grouping import (
    Decomposition,
    _FACET_CUE_WORDS,
    _GROUP_WORDS,
    _MADHHAB_NAMES,
    _MADHHAB_NORM_VARIANTS,
    _MADHHAB_VARIANTS,
    _MAX_FACETS,
    _NAMED_GROUP_RES,
    _named_groups,
    asks_all_madhhabs,
    covered_madhhabs,
    covered_madhhabs_by_position,
    detect_grouping,
    facet_search_queries,
    facet_search_query,
    logger,
)

from .assembly import (
    FacetStatus,
    _ListInfo,
    _enum_info,
    _facet_variants_for,
    _result_key,
    assemble_facet_evidence,
    facet_coverage_note,
    facet_list_status,
    facets_needing_lists,
)

from .retrieval import (
    FacetRetrieval,
    _enum_info_for,
    _facet_for_query,
    _facet_statuses,
    _has_complete_list,
    _merge_providers,
    _provider_note,
    _remaining,
    _run_batch,
    _scoped_fallback,
    collect_facet_evidence,
    fetch_continuations,
)
