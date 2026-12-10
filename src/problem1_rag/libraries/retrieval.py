"""Live Multi-Library Arabic RAG — facet retrieval flow.

Split out of ``facets.py`` (Phase 4 refactor, 2026-12-10). ``FacetRetrieval`` and ``collect_facet_evidence`` move whole (decompose -> base + facet batches -> assemble -> continuation -> scoped fallback -> statuses), with the batch/continuation/fallback helpers. Moved whole, no behavior change. Ownership contract (see ``facets.py``):
rag.py and research.py import from here — never the reverse.
"""

from __future__ import annotations

import asyncio
from dataclasses import (
    dataclass,
    field,
)
from .citations import (
    provider_note as _shared_provider_note,
    remaining as _shared_remaining,
)
from .config import (
    LibrarySettings,
    get_settings,
)
from .lists import (
    attribute_enumeration,
    detect_enumerations,
    ends_mid_list,
)
from .ranking import (
    RankedResult,
    apply_reranker,
    rank_candidates,
)

from .assembly import (
    _facet_variants_for,
    _result_key,
    assemble_facet_evidence,
    facet_list_status,
    facets_needing_lists,
)

from .grouping import (
    Decomposition,
    _MADHHAB_NAMES,
    detect_grouping,
    facet_search_queries,
    facet_search_query,
    logger,
)



# -- shared retrieval orchestration (§2–§3, §2.4, §4) --------------------------

@dataclass
class FacetRetrieval:
    """Everything the three paths need from the shared
    retrieval flow: the assembled evidence, the per-facet
    pools and statuses, the provider picture, and the search
    accounting (queries used, searches run)."""

    evidence: list[RankedResult] = field(default_factory=list)
    evidence_by_facet: dict = field(default_factory=dict)
    ranked_by_facet: dict = field(default_factory=dict)
    decomposition: Decomposition | None = None
    facets: list[dict] = field(default_factory=list)
    providers: dict = field(default_factory=dict)
    partial_failure: bool = False
    queries_used: list[str] = field(default_factory=list)
    searches_run: int = 0
    facet_status: dict = field(default_factory=dict)
    # Distinct live candidates across all pools (dedupe key),
    # for the Research coverage note ("استُرجع N مقطعًا").
    candidates: int = 0



def _remaining(deadline: float | None) -> float | None:
    # Phase 1: shared in citations.remaining (the same
    # byte-identical copy rag.py and research.py had).
    return _shared_remaining(deadline)



def _merge_providers(providers: dict, outcome) -> None:
    """Accumulate one search outcome's per-provider reports
    into `providers` (same rule as the old per-path code: a
    provider that failed the base search but answered a later
    search must not stay «unavailable»)."""
    for name, rep in outcome.providers.items():
        slot = providers.setdefault(name, {
            "status": rep.status, "timing_ms": 0.0,
            "count": 0, "total": rep.total, "error": rep.error})
        slot["timing_ms"] = round(
            slot["timing_ms"] + rep.timing_ms, 1)
        slot["count"] += rep.count
        if rep.total is not None:
            slot["total"] = rep.total
        if rep.status == "success":
            slot["status"] = "success"
            slot["error"] = None
        elif slot["status"] != "success" and rep.error:
            slot["error"] = rep.error



def _provider_note(providers: dict) -> tuple[str, bool]:
    # Phase 1: shared in citations.provider_note (the same
    # logic; this copy inlined the note string instead of
    # using the constant).
    return _shared_provider_note(providers)



def _facet_statuses(evidence_by_facet, *, facets, topic,
                    facet_status, all_evidence):
    """Payload per-facet array (§2.3): name, search status,
    passage count, list status, covering attribution."""
    all_text = "\n".join(
        (it.result.text or "") for it in (all_evidence or []))
    variants = _facet_variants_for(facets)
    out = []
    for facet in facets:
        status = facet_list_status(
            evidence_by_facet.get(facet, []), facet=facet,
            topic=topic, facet_variants=variants,
            all_evidence_text=all_text)
        status.status = facet_status.get(facet, "ok")
        out.append(status.to_dict())
    return out



async def _run_batch(service, queries, *, source_scope, book_id,
                     limit, deadline: float | None = None,
                     required: bool = False):
    """One parallel search batch. Returns {query: outcome |
    exception} plus per-query facet labels. Fail-open: a
    failed search yields no pool for its query, never an
    error. Stage F12: the deadline is threaded into every
    provider call, and a follow-up batch (``required=False``)
    is skipped outright when under ~2 s remain — the base
    batch (``required=True``) always runs, bounded per call
    by the service's deadline timeout instead."""
    if not required and deadline is not None:
        remaining = _remaining(deadline)
        if remaining is not None and remaining <= 2.0:
            return {}
    async def _one(query):
        try:
            outcome = await service.search(
                query, source_scope=source_scope, book_id=book_id,
                limit=limit, deadline=deadline)
            return query, outcome
        except Exception as exc:  # noqa: BLE001 - fail-open
            logger.warning("library facet search failed %r: %r",
                           query, exc)
            return query, exc

    results = await asyncio.gather(
        *(_one(q) for q in queries), return_exceptions=True)
    out = {}
    for item in results:
        if isinstance(item, Exception):
            continue
        query, outcome = item
        out[query] = outcome
    return out



async def fetch_continuations(evidence: list[RankedResult], *,
                              service, topic: str,
                              deadline: float | None = None,
                              max_extra_pages: int = 3) -> None:
    """Continuation merge (§1.5): for each evidence item whose
    enumeration is cut at the page end, fetch the next page(s)
    — `get_page` with `digital_page_id + 1`, up to
    `max_extra_pages` — and merge them into ONE evidence unit
    with `page_range` (e.g. "246–249"). The design says up to
    2 extra pages; the reference enumeration it measures
    (موسوعة pp.246–249) spans FOUR pages, so 3 extra pages
    are needed for the unit the acceptance criterion names —
    flagged as a deviation in the implementation report. If
    continuation fails, the unit stays partial and the answer
    says so; the list is never silently presented as complete.
    Mutates the items' results in place. Stage F12: the
    deadline is USED now (it was accepted but ignored): the
    whole fetch is skipped when under ~10 s remain, each
    page fetch checks the budget first, and the per-page
    wait is capped at the time left (2 s floor) — a
    continuation can no longer eat the step's budget with
    up to 3 pages × 5 s per item."""
    if deadline is not None:
        remaining = _remaining(deadline)
        if remaining is not None and remaining < 10.0:
            return

    async def _one(item: RankedResult):
        result = item.result
        if result.digital_page_id is None:
            return
        enums = detect_enumerations(result.text or "", topic=topic)
        target = None
        for enum in enums:
            if enum.declines:
                continue
            if ends_mid_list(enum, result.text or ""):
                target = enum
                break
        if target is None:
            return
        texts = [result.text or ""]
        first_page = result.page
        last_page = result.page
        next_dpid = result.digital_page_id + 1
        for _ in range(max_extra_pages):
            if deadline is not None:
                remaining = _remaining(deadline)
                if remaining is None or remaining <= 2.0:
                    break
                page_timeout = max(2.0, min(5.0, remaining))
            else:
                page_timeout = 5.0
            try:
                page = await asyncio.wait_for(
                    service.read(result.source_library,
                                 result.book_id,
                                 page_id=next_dpid,
                                 deadline=deadline),
                    timeout=page_timeout)
            except Exception:  # noqa: BLE001 - unit stays partial
                break
            if page is None or not (page.text or "").strip():
                break
            texts.append(page.text)
            if page.page is not None:
                last_page = page.page
            merged_text = "\n".join(texts)
            enums = detect_enumerations(merged_text, topic=topic)
            next_dpid = ((page.digital_page_id or next_dpid) + 1)
            if not any(ends_mid_list(e, merged_text) for e in enums
                       if not e.declines):
                break
        if len(texts) > 1:
            result.text = "\n".join(texts)
            if first_page is not None and last_page is not None:
                if last_page != first_page:
                    result.page_range = f"{first_page}–{last_page}"
            result.retrieval_method = "live_page"

    await asyncio.gather(*(_one(it) for it in evidence),
                         return_exceptions=True)



async def _scoped_fallback(service, *, needing, ranked_by_facet,
                           search_topic, source_scope, book_id,
                           limit, settings, embed_fn, deadline,
                           facet_status):
    """§2.4: for each facet still incomplete after the
    per-facet batch + continuation, ONE scoped call per facet
    (book IDs from that facet's own pool only, never a fixed
    list). Shamela: `search_scoped` with `book_ids`
    (preferred); Turath: `search_in_book` for its top book.
    Returns {facet: [RankedResult]} to merge into the pools,
    or {} when nothing applies. Bounded and fail-open."""
    added: dict[str, list[RankedResult]] = {}
    for facet in needing:
        remaining = _remaining(deadline)
        if remaining is not None and remaining <= 10.0:
            break
        pool = list(ranked_by_facet.get(facet) or [])
        if not pool:
            continue
        scoped_q = (facet_search_query(search_topic, [facet])
                    + " الاول الثاني")
        shamela_books: list[str] = []
        turath_books: list[str] = []
        for item in pool:
            lib = item.result.source_library
            if lib == "shamela" and item.result.book_id not in shamela_books:
                shamela_books.append(item.result.book_id)
            elif lib == "turath" and item.result.book_id not in turath_books:
                turath_books.append(item.result.book_id)
        new_results = []
        if shamela_books:
            try:
                outcome = await service.search_in_book(
                    scoped_q, source_library="shamela",
                    book_id=shamela_books[0], limit=limit,
                    book_ids=shamela_books[:20], deadline=deadline)
                new_results.extend(outcome.results)
            except Exception as exc:  # noqa: BLE001 - fail-open
                logger.warning(
                    "library scoped fallback failed (shamela): %r", exc)
        if turath_books:
            try:
                outcome = await service.search_in_book(
                    scoped_q, source_library="turath",
                    book_id=turath_books[0], limit=limit,
                    deadline=deadline)
                new_results.extend(outcome.results)
            except Exception as exc:  # noqa: BLE001 - fail-open
                logger.warning(
                    "library scoped fallback failed (turath): %r", exc)
        if new_results:
            # Full map (all pool facets + needing): the A3
            # guard must see attribution to a DIFFERENT facet.
            _all = [f for f in ranked_by_facet if f is not None]
            _all += [f for f in needing if f not in _all]
            variants = _facet_variants_for(_all)
            ranked = rank_candidates(
                new_results, scoped_q, settings=settings,
                embed_fn=embed_fn, facet=facet,
                topic=search_topic, facet_variants=variants)
            ranked = apply_reranker(ranked, scoped_q, settings=settings)
            if ranked:
                added[facet] = ranked
    return added



async def collect_facet_evidence(
        *, service, question: str, search_topic: str,
        source_scope: str = "all", book_id: str | None = None,
        limit: int | None = None, deadline: float | None = None,
        settings: LibrarySettings | None = None, embed_fn=None,
        chat=None, chat_available: bool | None = None,
        max_evidence: int = 15, research_mode: bool = False,
        max_searches: int = 6, base_queries: list[str] | None = None,
        ) -> FacetRetrieval:
    """The ONE shared retrieval flow (§3.2), called identically
    from General, Compare and Research:

    decompose -> round 0 base search -> round 1 expansion
    (gated on an answerable base) + per-facet batch (parallel)
    -> rank per pool -> assemble (reserved slots) ->
    facets_needing_lists -> continuation fetch -> scoped
    fallback (bounded) -> re-assemble -> per-facet statuses.

    `base_queries` (Research) replaces the single base query
    with the bounded expansion list; otherwise the base batch
    is [search_topic] plus at most ONE expansion query (§4).
    `research_mode` enables the evidence-derived facet trigger
    for bare topics: when decomposition yields no facets but
    the base evidence holds a complete enumeration for >=1
    madhhab while another is still needing, the needing
    schools become facets for a second batch (the Stage A
    research rule, now list-aware — a bare topic that shows
    no school structure at all spends no facet search).

    Total live searches per request: <=6 + scoped (<=1 per
    needing facet, absolute cap 10 — `_MAX_SEARCHES_HARD`).
    Every failure is fail-open: a facet whose search fails is
    reported `facet_status: "error"`, never silently treated
    as "no evidence".
    """
    settings = settings or get_settings()
    decomposition = detect_grouping(question)
    facets: list[str | None] = list(decomposition.facets)
    facet_status: dict[str, str] = {}
    providers: dict = {}
    queries_used: list[str] = []
    searches_run = 0
    ranked_by_facet: dict[str | None, list[RankedResult]] = {}

    # -- round 0: base batch only ---------------------------------
    # The base search runs FIRST, alone: the expansion LLM call
    # (§4) and the facet batch (round 1) must never fire when
    # the base search returns nothing — the no-results and
    # insufficient-evidence paths never call the LLM, exactly
    # as before. (Research's base batch IS its expansion list,
    # computed by the caller before this function runs.)
    base_batch: list[str] = (
        list(base_queries[:max_searches])
        if base_queries is not None else [search_topic])
    outcomes0 = await _run_batch(
        service, base_batch, source_scope=source_scope,
        book_id=book_id, limit=limit, deadline=deadline,
        required=True)
    searches_run += len(base_batch)
    queries_used.extend(base_batch)
    base_results = []
    for _query, outcome in outcomes0.items():
        if isinstance(outcome, Exception):
            continue
        _merge_providers(providers, outcome)
        base_results.extend(outcome.results)
    if not base_results:
        # Nothing retrieved anywhere: no facet search could
        # rescue this (the old paths required a non-empty base
        # too), and no LLM call is spent.
        _note, _partial = _provider_note(providers)
        return FacetRetrieval(
            evidence=[], evidence_by_facet={}, ranked_by_facet={},
            decomposition=decomposition, facets=[],
            providers=providers, partial_failure=_partial,
            queries_used=queries_used, searches_run=searches_run,
            facet_status=facet_status)
    ranked_by_facet[None] = rank_candidates(
        base_results, search_topic, settings=settings,
        embed_fn=embed_fn, topic=search_topic)
    ranked_by_facet[None] = apply_reranker(
        ranked_by_facet[None], search_topic, settings=settings)

    # -- round 1: expansion (gated) + per-facet batch --------------
    # §4: at most ONE expansion query, in parallel with the
    # facet batch. One bounded LLM call — and ONLY when the base
    # pool is answerable (D8): an unanswerable base must never
    # spend an LLM call on expansion, and the abstention paths
    # keep their "the LLM is never asked to guess" guarantee.
    # Skipped when the deadline is short (gated behind > 30 s
    # remaining). The facet batch itself needs no LLM, so it
    # still runs on an unanswerable base — a facet search can
    # rescue what the base query missed.
    from .ranking import is_answerable as _is_answerable
    round1: list[str] = []
    expanded: list[str] | None = None
    remaining = _remaining(deadline)
    if (base_queries is None and chat is not None
            and _is_answerable(ranked_by_facet[None])
            and (remaining is None or remaining > 30.0)):
        try:
            from .research import expand_queries
            expanded = expand_queries(
                search_topic, max_queries=6, chat=chat,
                chat_available=chat_available, deadline=deadline)
            for candidate in expanded:
                if (candidate not in base_batch
                        and candidate != search_topic):
                    round1.append(candidate)
                    break
        except Exception:  # noqa: BLE001 - expansion is best-effort
            logger.warning("library expansion failed; continuing "
                           "with topic + facet queries")
    # Implied groups (§2.1): reuse the SAME expansion output —
    # no second LLM call. A proposal naming a group after عند
    # becomes a facet; most proposals name none, and the
    # pipeline then stays with the deterministic decomposition.
    if decomposition.group_kind == "none" and expanded is not None:
        implied = detect_grouping(
            question,
            expand_queries_fn=lambda *a, **k: list(expanded or []),
            chat=None, chat_available=False)
        if implied.group_kind != "none":
            decomposition = implied
            facets = list(decomposition.facets)
    facet_queries = facet_search_queries(
        search_topic, [f for f in facets if f is not None])
    # Stage F12 fan-out cap: when the budget is tight,
    # fewer, better queries over more, slower ones — a
    # broad question keeps its first two facets (canonical
    # facet order, so the cap is deterministic) and drops
    # the rest instead of starting a batch it cannot
    # finish. With a full budget the cap never engages.
    remaining = _remaining(deadline)
    if (remaining is not None and remaining < 20.0
            and len(facet_queries) > 2):
        facet_queries = facet_queries[:2]
    # Budget (§2.5): total live searches <= 6 + scoped, absolute
    # cap 10. The <= 6 emerges naturally for General/Compare
    # (1 base + <= 1 expansion + <= 4 facets); Research's base
    # batch IS its expansion list (up to 5), so its total may
    # reach 9 — still inside the absolute cap.
    allowed_total = max(1, min(10, len(base_batch) + len(round1)
                               + len(facet_queries)))
    for query in facet_queries:
        if len(base_batch) + len(round1) >= allowed_total:
            break
        round1.append(query)

    # Resolve which facet each round-1 query belongs to (facet
    # queries are the "عند" form for exactly one facet).
    facet_by_query: dict[str, str] = {}
    for facet in facets:
        if facet is None:
            continue
        facet_by_query[facet_search_query(search_topic, [facet])] = facet

    remaining = _remaining(deadline)
    run_facets = bool(facet_queries) and (
        remaining is None
        or remaining > settings.facet_deadline_reserve_s)
    if not run_facets:
        # Deadline too short for the facet batch: the expansion
        # query (if any) still runs — it is one search, not a
        # batch — but the facet queries do not.
        round1 = [q for q in round1 if q not in facet_by_query]
    outcomes = await _run_batch(
        service, round1, source_scope=source_scope,
        book_id=book_id, limit=limit, deadline=deadline)
    searches_run += len(round1)
    queries_used.extend(round1)
    for query, outcome in outcomes.items():
        if isinstance(outcome, Exception):
            facet = facet_by_query.get(query)
            if facet:
                facet_status[facet] = "error"
            continue
        _merge_providers(providers, outcome)
        facet = facet_by_query.get(query)
        if facet is None:
            base_results.extend(outcome.results)
        else:
            ranked_by_facet.setdefault(facet, []).extend(
                outcome.results)
    if base_results:
        # The base pool grows when the expansion query returns
        # (its results join the base pool, as in Research):
        # re-rank it once, with the same cap.
        ranked_by_facet[None] = rank_candidates(
            base_results, search_topic, settings=settings,
            embed_fn=embed_fn, topic=search_topic)
        ranked_by_facet[None] = apply_reranker(
            ranked_by_facet[None], search_topic, settings=settings)
    # Full decomposition map: the A3 guard must see
    # attribution to a DIFFERENT facet, not just this pool's.
    _pool_variants = _facet_variants_for(
        [f for f in facets if f is not None])
    for facet, results in list(ranked_by_facet.items()):
        if facet is None:
            continue
        variants = _pool_variants
        ranked = rank_candidates(
            results, facet_search_query(search_topic, [facet]),
            settings=settings, embed_fn=embed_fn, facet=facet,
            topic=search_topic, facet_variants=variants)
        ranked_by_facet[facet] = apply_reranker(
            ranked, search_topic, settings=settings)

    # -- Research bare-topic trigger: partial school structure --
    if research_mode and decomposition.group_kind == "none":
        base_ranked = ranked_by_facet.get(None) or []
        if base_ranked:
            top = base_ranked[:max(1, max_evidence)]
            covered_facets = [
                name for name, _ in _MADHHAB_NAMES
                if any(_enum_info_for(it, search_topic, name)
                       for it in top)]
            needing = [name for name, _ in _MADHHAB_NAMES
                       if name not in covered_facets]
            # The trigger is a COMPLETE enumeration for >=1
            # school (not a bare position): a bare topic with
            # no school structure spends no facet search.
            has_complete = any(
                _has_complete_list(top, search_topic, name)
                for name in covered_facets)
            if has_complete and needing and searches_run < max_searches:
                needing_facets = [
                    name for name in needing
                    if name in [n for n, _ in _MADHHAB_NAMES]]
                facet_qs = facet_search_queries(
                    search_topic, needing_facets)
                facet_qs = facet_qs[:max(0, max_searches - searches_run)]
                # Stage F12: this second batch is follow-up
                # work — it runs only when the facet reserve
                # (25 s) still holds, never on a spent budget.
                _trig_remaining = _remaining(deadline)
                if (_trig_remaining is not None
                        and _trig_remaining <= 25.0):
                    facet_qs = []
                if facet_qs:
                    outcomes2 = await _run_batch(
                        service, facet_qs, source_scope=source_scope,
                        book_id=book_id, limit=limit,
                        deadline=deadline)
                    searches_run += len(facet_qs)
                    queries_used.extend(facet_qs)
                    for query, outcome in outcomes2.items():
                        if isinstance(outcome, Exception):
                            continue
                        _merge_providers(providers, outcome)
                        facet = _facet_for_query(
                            query, search_topic, needing_facets)
                        if facet is None:
                            base_results.extend(outcome.results)
                            continue
                        variants = _facet_variants_for(
                            [n for n, _ in _MADHHAB_NAMES])
                        ranked = rank_candidates(
                            outcome.results,
                            facet_search_query(search_topic, [facet]),
                            settings=settings, embed_fn=embed_fn,
                            facet=facet, topic=search_topic,
                            facet_variants=variants)
                        ranked_by_facet.setdefault(facet, []).extend(
                            apply_reranker(ranked, search_topic,
                                           settings=settings))
                    facets = needing_facets
                    decomposition = Decomposition(
                        group_kind="implied", facets=needing_facets)

    # -- assemble ------------------------------------------------------
    evidence, evidence_by_facet = assemble_facet_evidence(
        ranked_by_facet, topic=search_topic, max_evidence=max_evidence)
    # -- continuation fetch (§1.5), then re-assemble ------------------
    if evidence:
        await fetch_continuations(
            evidence, service=service, topic=search_topic,
            deadline=deadline)
        # Texts changed: re-rank is unnecessary (order kept),
        # but the coverage computation re-reads the merged text.
        evidence, evidence_by_facet = assemble_facet_evidence(
            ranked_by_facet, topic=search_topic,
            max_evidence=max_evidence)
        # Continuation fetch ran on the assembled items, which
        # are the same objects the pools hold — but the second
        # assembly may pick different items; fetch again for any
        # newly selected partial that is cut at page end.
        await fetch_continuations(
            evidence, service=service, topic=search_topic,
            deadline=deadline)
        evidence, evidence_by_facet = assemble_facet_evidence(
            ranked_by_facet, topic=search_topic,
            max_evidence=max_evidence)
    # -- scoped fallback (§2.4) ---------------------------------------
    active_facets = [f for f in facets if f is not None]
    if active_facets:
        needing = facets_needing_lists(
            evidence_by_facet, facets=active_facets, topic=search_topic)
        if needing:
            added = await _scoped_fallback(
                service, needing=needing, ranked_by_facet=ranked_by_facet,
                search_topic=search_topic, source_scope=source_scope,
                book_id=book_id, limit=limit, settings=settings,
                embed_fn=embed_fn, deadline=deadline,
                facet_status=facet_status)
            if added:
                searches_run += len(added)
                for facet, ranked in added.items():
                    ranked_by_facet.setdefault(facet, []).extend(ranked)
                    queries_used.append(
                        facet_search_query(search_topic, [facet])
                        + " [scoped]")
                evidence, evidence_by_facet = assemble_facet_evidence(
                    ranked_by_facet, topic=search_topic,
                    max_evidence=max_evidence)
                await fetch_continuations(
                    evidence, service=service, topic=search_topic,
                    deadline=deadline)
                evidence, evidence_by_facet = assemble_facet_evidence(
                    ranked_by_facet, topic=search_topic,
                    max_evidence=max_evidence)
    note, partial_failure = _provider_note(providers)
    facet_payload = _facet_statuses(
        evidence_by_facet, facets=active_facets, topic=search_topic,
        facet_status=facet_status, all_evidence=evidence)
    seen_keys: set = set()
    for pool in ranked_by_facet.values():
        for item in pool:
            seen_keys.add(_result_key(item))
    return FacetRetrieval(
        evidence=evidence, evidence_by_facet=evidence_by_facet,
        ranked_by_facet=ranked_by_facet,
        decomposition=decomposition, facets=facet_payload,
        providers=providers, partial_failure=partial_failure,
        queries_used=queries_used, searches_run=searches_run,
        facet_status=facet_status,
        candidates=len(seen_keys))



def _facet_for_query(query: str, search_topic: str,
                     facets: list[str]) -> str | None:
    """Which facet a facet query belongs to, by rebuilding the
    query form per facet (the query text alone is ambiguous
    when two facet names share a prefix)."""
    for facet in facets:
        if query == facet_search_query(search_topic, [facet]):
            return facet
    return None



def _enum_info_for(item: RankedResult, topic: str, facet: str) -> bool:
    """True when `item` holds an enumeration attributed to
    `facet` (used by the Research bare-topic trigger). The
    FULL madhhab map: with a single-facet map the A3 guard
    cannot see that the passage attributes the list to a
    DIFFERENT school, so every school read as covered."""
    variants = _facet_variants_for([n for n, _ in _MADHHAB_NAMES])
    for enum in detect_enumerations(item.result.text or "", topic=topic):
        if enum.declines:
            continue
        attribute_enumeration(
            enum, facet_names=[facet], retrieved_by_facet=facet,
            facet_variants=variants,
            passage_text=item.result.text or "")
        if enum.facet == facet:
            return True
    return False



def _has_complete_list(items: list[RankedResult], topic: str,
                       facet: str) -> bool:
    """True when `items` hold a COMPLETE enumeration attributed
    to `facet`. Full madhhab map, as in `_enum_info_for`
    (the A3 guard must see other-facet attributions)."""
    variants = _facet_variants_for([n for n, _ in _MADHHAB_NAMES])
    for item in items:
        for enum in detect_enumerations(item.result.text or "",
                                        topic=topic):
            if enum.declines:
                continue
            attribute_enumeration(
                enum, facet_names=[facet], retrieved_by_facet=facet,
                facet_variants=variants,
                passage_text=item.result.text or "")
            if (enum.completeness == "complete"
                    and enum.facet == facet):
                return True
    return False
