"""Live Multi-Library Arabic RAG — configuration (phases 2–3).

Both providers are verified keyless (see docs/libraries-assessment.md):
Shamela's official MCP needs no key; Turath's direct public API needs
no key. Env vars therefore carry only on/off switches, base URLs and
shared limits — never secrets. A placeholder in .env.example is not a
key; if a provider ever requires one, add it then, never commit it.

All reads go through ``get_settings()`` (fresh ``os.environ`` reads)
so tests can monkeypatch env vars per test without import reloads.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


def _as_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _as_int(value: str | None, default: int) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError, AttributeError):
        return default


def _as_float(value: str | None, default: float) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError, AttributeError):
        return default


@dataclass(frozen=True)
class LibrarySettings:
    shamela_enabled: bool = True
    shamela_mcp_url: str = "https://mcp.shamela.ws"
    turath_enabled: bool = True
    turath_api_url: str = "https://api.turath.io"
    # Per-provider request timeout (seconds). Must stay well inside
    # the 45 s /qa/ask deadline and the 60 s Vercel function cap.
    request_timeout: float = 20.0
    max_results: int = 10
    cache_ttl: float = 300.0
    # Bounded retries on transient failures (timeout / 5xx / 429).
    # Total attempts per call = 1 + max_retries. Never infinite.
    max_retries: int = 2
    # Live smoke tests (tests/problem1_rag/test_libraries_live_smoke.py)
    # are DISABLED unless this is set to 1 — ordinary CI must never
    # depend on the libraries being online.
    live_smoke: bool = False
    # -- Phase 4: hybrid ranking (see libraries/ranking.py) --------
    # "weighted" (default) = w_lex * lexical + w_sem * semantic
    # (magnitude-preserving — the honest score for thresholds and
    # display); "rrf" = Reciprocal Rank Fusion (purely ordinal).
    rank_mode: str = "weighted"
    rank_lexical_weight: float = 0.5
    rank_semantic_weight: float = 0.5
    # RRF constant k (1/(k + rank) per ranker); 60 is the usual.
    rank_rrf_k: int = 60
    # Candidates kept after fusion (also the cap on evidence).
    # Raised 10 -> 20 (radical redesign §5.4): with evidence 15,
    # passages ranked 11–15 were unreachable by construction.
    rank_top_k: int = 20
    # -- Phase 5: grounded RAG (see libraries/rag.py) --------------
    # Evidence passages fed to the LLM (top of the fused ranking).
    # Raised 5 -> 15 (Mahmoud's instruction 2026-12-09, §5.1):
    # the count exists so the per-facet reservations (§2.3) have
    # room to hold four facets' lists plus general evidence. The
    # count alone is NOT the fix — acceptance is complete
    # per-facet enumerations in the evidence (§5.3).
    max_evidence: int = 15
    # Total evidence-context characters for the LLM prompt.
    # Raised 12,000 -> 24,000 (§5.2): 15 passages at the
    # measured mean (~1,350 chars) need ~20,000; the budget is
    # enforced by dropping whole lowest-priority passages,
    # never by truncating inside an enumeration.
    max_evidence_chars: int = 24_000
    # Opt-in: fetch the fuller page (get_page) for the top
    # evidence instead of answering from search snippets only.
    # Default off — snippets + the grounding prompt's
    # "snippet is not a full passage" rule are the default;
    # enrichment costs extra provider calls inside the 45 s
    # /qa/ask deadline. Measured later.
    enrich_pages: bool = False
    # Reranker (phase 4 hook only — NO vendor is implemented in
    # this phase; a non-empty value logs a warning and keeps the
    # no-op reranker. See libraries/ranking.py resolve_reranker).
    reranker_provider: str = ""
    reranker_model: str = ""
    # -- Phase 6: comparison + research (see libraries/research.py)
    # Evidence passages fed to the comparison LLM (top of the
    # fused ranking). More than /qa/ask's 5: a comparison needs
    # at least two positions, each with its own passages.
    compare_max_evidence: int = 15
    # Total comparison evidence-context characters.
    compare_max_evidence_chars: int = 24_000
    # Research defaults (request values override, hard-capped in
    # the workflow): parallel searches, candidates kept after
    # fusion, evidence passages fed to synthesis, synthesis
    # context characters, and the LLM token budget for the
    # synthesis call (passed as max_tokens to the chat call).
    research_max_searches: int = 5
    research_max_candidates: int = 20
    research_max_evidence: int = 15
    research_max_evidence_chars: int = 24_000
    research_max_tokens: int = 2000
    # -- Radical redesign (2026-12-09, see
    # docs/libraries-radical-redesign.md) -------------------------
    # NOTE: no max_facet_queries setting — the implemented
    # budget (§2.5) is the absolute cap of 10 live searches
    # plus the natural per-path counts (General/Compare <=6,
    # Research <=9); a single cap of 6 would contradict the
    # design for Research.
    # List-aware ranking boost (§5.5): starting value, validated
    # against the measured pre/post rank of the known list
    # passages (see the implementation report); tune in 0.05
    # steps, never silently.
    list_boost_weight: float = 0.10
    # The facet batch runs only when this much deadline remains
    # (§2.2, D6: the existing 25 s rule, kept).
    facet_deadline_reserve_s: float = 25.0


def get_settings() -> LibrarySettings:
    """Read the library env vars (safe defaults, no keys required)."""
    return LibrarySettings(
        shamela_enabled=_as_bool(os.environ.get("SHAMELA_ENABLED"), True),
        shamela_mcp_url=(os.environ.get("SHAMELA_MCP_URL")
                         or "https://mcp.shamela.ws").rstrip("/"),
        turath_enabled=_as_bool(os.environ.get("TURATH_ENABLED"), True),
        turath_api_url=(os.environ.get("TURATH_API_URL")
                        or "https://api.turath.io").rstrip("/"),
        request_timeout=float(
            _as_int(os.environ.get("LIBRARY_REQUEST_TIMEOUT"), 20)),
        max_results=_as_int(os.environ.get("LIBRARY_MAX_RESULTS"), 10),
        cache_ttl=float(
            _as_int(os.environ.get("LIBRARY_CACHE_TTL"), 300)),
        max_retries=max(
            0, _as_int(os.environ.get("LIBRARY_MAX_RETRIES"), 2)),
        live_smoke=_as_bool(os.environ.get("LIBRARY_LIVE_SMOKE"), False),
        rank_mode=(os.environ.get("LIBRARY_RANK_MODE") or "weighted"),
        rank_lexical_weight=_as_float(
            os.environ.get("LIBRARY_RANK_LEXICAL_WEIGHT"), 0.5),
        rank_semantic_weight=_as_float(
            os.environ.get("LIBRARY_RANK_SEMANTIC_WEIGHT"), 0.5),
        rank_rrf_k=_as_int(os.environ.get("LIBRARY_RANK_RRF_K"), 60),
        rank_top_k=_as_int(os.environ.get("LIBRARY_RANK_TOP_K"), 20),
        max_evidence=_as_int(os.environ.get("LIBRARY_MAX_EVIDENCE"), 15),
        max_evidence_chars=_as_int(
            os.environ.get("LIBRARY_MAX_EVIDENCE_CHARS"), 24_000),
        enrich_pages=_as_bool(
            os.environ.get("LIBRARY_ENRICH_PAGES"), False),
        reranker_provider=(os.environ.get("LIBRARY_RERANKER_PROVIDER")
                           or ""),
        reranker_model=(os.environ.get("LIBRARY_RERANKER_MODEL") or ""),
        compare_max_evidence=_as_int(
            os.environ.get("LIBRARY_COMPARE_MAX_EVIDENCE"), 15),
        compare_max_evidence_chars=_as_int(
            os.environ.get("LIBRARY_COMPARE_MAX_EVIDENCE_CHARS"), 24_000),
        research_max_searches=_as_int(
            os.environ.get("LIBRARY_RESEARCH_MAX_SEARCHES"), 5),
        research_max_candidates=_as_int(
            os.environ.get("LIBRARY_RESEARCH_MAX_CANDIDATES"), 20),
        research_max_evidence=_as_int(
            os.environ.get("LIBRARY_RESEARCH_MAX_EVIDENCE"), 15),
        research_max_evidence_chars=_as_int(
            os.environ.get("LIBRARY_RESEARCH_MAX_EVIDENCE_CHARS"), 24_000),
        research_max_tokens=_as_int(
            os.environ.get("LIBRARY_RESEARCH_MAX_TOKENS"), 2000),
        list_boost_weight=_as_float(
            os.environ.get("LIBRARY_LIST_BOOST_WEIGHT"), 0.10),
        facet_deadline_reserve_s=_as_float(
            os.environ.get("LIBRARY_FACET_DEADLINE_RESERVE_S"), 25.0),
    )
