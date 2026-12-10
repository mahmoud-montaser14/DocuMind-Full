"""Live Multi-Library Arabic RAG — HTTP routes (phases 3 + 6).

Mounted at ``/libraries`` (no ``/api`` prefix — the backend uses
``/qa/*`` and ``/agent/*``). Endpoints:

* ``GET  /libraries/providers`` — provider list + capabilities.
* ``POST /libraries/search``    — unified live search (spec §11).
* ``POST /libraries/read``      — read one retrieved page/passage.
* ``GET  /libraries/health``    — per-provider liveness.
* ``POST /libraries/compare``   — cross-book comparison (§8).
* ``POST /libraries/research``  — research assistant (§9).

Response contract (spec §11): request IDs, provider-level timing,
result counts, safe error messages, bounded retries (in the
adapters), no stack traces or secrets in responses. A dead provider
never fails the whole request: its report says ``error`` and the
working provider's results are returned.
"""
from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading
import uuid
from collections.abc import Iterator
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..workflow import request_deadline
from .config import get_settings
from .providers import LibraryProviderError, UnsupportedOperation
from .schema import LibraryResult
from .service import UnifiedLibrarySearch, build_service

logger = logging.getLogger("problem1_rag.libraries.router")

router = APIRouter(prefix="/libraries", tags=["libraries"])

# Module-level service (one per process — Vercel serverless: one per
# invocation). Tests replace it via ``_set_service``.
_service: UnifiedLibrarySearch | None = None


def get_service() -> UnifiedLibrarySearch:
    global _service
    if _service is None:
        _service = build_service()
    return _service


def _set_service(service: UnifiedLibrarySearch | None) -> None:
    """Test seam: inject a service with fake providers."""
    global _service
    _service = service


def _request_id() -> str:
    return uuid.uuid4().hex[:12]


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    source_scope: Literal["all", "shamela", "turath"] = "all"
    book_id: str | None = None
    limit: int | None = Field(default=None, ge=1, le=20)
    # Opaque per-provider pagination, passed back verbatim:
    # {"shamela": "<next_cursor>", "turath": "page:<n>" | <n>}.
    pagination: dict | None = None


class ProviderReportOut(BaseModel):
    status: str
    timing_ms: float = 0.0
    count: int = 0
    total: int | None = None
    error: str | None = None


class SearchResponse(BaseModel):
    request_id: str
    query: str
    source_scope: str
    results: list[LibraryResult]
    providers: dict[str, ProviderReportOut]
    pagination: dict | None = None
    cache_hit: bool = False


class ReadRequest(BaseModel):
    source_library: Literal["shamela", "turath"]
    book_id: str = Field(min_length=1)
    # Digital locator (Shamela/Turath ``page_id``). Required: a
    # printed page alone cannot be resolved without a search first.
    page_id: int | None = None
    volume: int | None = None
    page: int | None = None
    max_chars: int = Field(default=10_000, ge=500, le=16_000)


class ReadResponse(BaseModel):
    request_id: str
    result: LibraryResult | None = None
    found: bool = False


@router.get("/providers")
def list_providers() -> dict:
    """Providers, their enabled state and explicit capabilities."""
    service = get_service()
    settings = get_settings()
    out = []
    for name in service.provider_names():
        provider = service.get_provider(name)
        if provider is None:
            continue
        info = provider.info(enabled=service.is_enabled(name))
        out.append({
            "name": info.name,
            "enabled": info.enabled,
            # Declared coverage scope (Turath: "turath" = the
            # verified full-text library only; None = undeclared).
            "scope": info.scope,
            "capabilities": {
                "search_books": info.capabilities.search_books,
                "search_in_book": info.capabilities.search_in_book,
                "get_page": info.capabilities.get_page,
                "get_book_info": info.capabilities.get_book_info,
                "get_author": info.capabilities.get_author,
                "get_edition_info": info.capabilities.get_edition_info,
                "canonical_urls": info.capabilities.canonical_urls,
            },
            "base_url": info.base_url,
        })
    return {"request_id": _request_id(), "providers": out,
            "defaults": {
                "request_timeout_s": settings.request_timeout,
                "max_results": settings.max_results,
                "cache_ttl_s": settings.cache_ttl,
            }}


@router.post("/search", response_model=SearchResponse)
async def search_libraries(body: SearchRequest) -> SearchResponse:
    request_id = _request_id()
    service = get_service()
    try:
        # Stage F12: every /libraries/* endpoint sets its own
        # 45 s deadline, so the per-call timeouts inside the
        # service are bounded by the step budget instead of
        # running the fixed 20 s each past the 60 s cap.
        outcome = await service.search(
            body.query, source_scope=body.source_scope,
            book_id=body.book_id, limit=body.limit,
            pagination=body.pagination,
            deadline=request_deadline())
    except ValueError as exc:
        # Bad input (empty/over-long query, unknown scope): 400 with
        # a safe message, never a stack trace.
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    providers = {
        name: ProviderReportOut(
            status=report.status, timing_ms=report.timing_ms,
            count=report.count, total=report.total,
            error=report.error)
        for name, report in outcome.providers.items()
    }
    logger.info(
        "libraries search request_id=%s scope=%s results=%d "
        "providers=%s cache_hit=%s",
        request_id, body.source_scope, len(outcome.results),
        {name: r.status for name, r in outcome.providers.items()},
        outcome.cache_hit,
        extra={"event": "libraries_search", "request_id": request_id})
    return SearchResponse(
        request_id=request_id, query=body.query.strip(),
        source_scope=body.source_scope, results=outcome.results,
        providers=providers,
        pagination=outcome.pagination or None,
        cache_hit=outcome.cache_hit)


@router.post("/read", response_model=ReadResponse)
async def read_passage(body: ReadRequest) -> ReadResponse:
    request_id = _request_id()
    if body.page_id is None:
        raise HTTPException(
            status_code=400,
            detail="page_id (digital locator) is required; resolve a "
                   "printed page via search first")
    service = get_service()
    try:
        result = await service.read(
            body.source_library, body.book_id, page_id=body.page_id,
            volume=body.volume, page=body.page,
            max_chars=body.max_chars,
            deadline=request_deadline())
    except UnsupportedOperation as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (LibraryProviderError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    if result is None:
        return ReadResponse(request_id=request_id, found=False)
    return ReadResponse(request_id=request_id, result=result, found=True)


@router.get("/health")
async def libraries_health() -> dict:
    """Per-provider liveness. Overall is ok / degraded / down."""
    request_id = _request_id()
    reports = await get_service().health()
    statuses = [r["status"] for r in reports.values()]
    if statuses and all(s == "ok" for s in statuses):
        overall = "ok"
    elif any(s == "ok" for s in statuses):
        overall = "degraded"
    else:
        overall = "down"
    return {"request_id": request_id, "overall": overall,
            "providers": reports}


# -- phase 6: compare + research (spec §8–§9, §11) -----------------------

class GroupPassageOut(BaseModel):
    evidence_id: str
    text: str
    volume: int | None = None
    volume_label: str | None = None
    page: int | None = None
    printed_page: int | None = None
    source_url: str | None = None
    # Cross-provider copies of this passage collapsed onto it
    # by ranking._dedupe (same fatwa served by both libraries):
    # each entry names the other library + its book id / URL.
    merged_copies: list[dict] = []
    citation_status: str = "partial"


class SourceGroupOut(BaseModel):
    source_library: str
    # Every library that served a passage in this group —
    # the primary library plus any merged cross-provider
    # copies — so one fatwa carried by two libraries is
    # never mistaken for two sources.
    source_libraries: list[str] = []
    book_id: str
    book_title: str | None = None
    author: str | None = None
    edition: str | None = None
    publisher: str | None = None
    editor: str | None = None
    edition_note: str
    evidence_ids: list[str] = []
    passages: list[GroupPassageOut] = []


class CitationOut(BaseModel):
    evidence_id: str
    citation: str
    book_title: str | None = None
    author: str | None = None
    volume: int | None = None
    volume_label: str | None = None
    page: int | None = None
    printed_page: int | None = None
    edition: str | None = None
    publisher: str | None = None
    source_url: str | None = None
    source_library: str
    citation_status: str


class CompareRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    source_scope: Literal["all", "shamela", "turath"] = "all"
    book_id: str | None = None
    # Accepted for API compatibility, but Compare ALWAYS
    # searches 20/provider (compare_from_libraries forces
    # it): a comparison needs the wide pool, and the old
    # "explicit limit respected" behaviour let the frontend's
    # pinned limit: 10 silently defeat the 10 -> 20 widening
    # (Stage A item 1, 2026-12-09).
    limit: int | None = Field(default=None, ge=1, le=20)
    deepthink: bool = False
    deepthink_effort: str | None = None
    # Stage F10 (session context): the thread's recent user
    # messages, sent by the client — the comparison's language
    # follows the whole session, never the hard Arabic rule
    # alone. Absent = the question alone decides.
    session_messages: list[str] | None = None


class CompareResponse(BaseModel):
    request_id: str
    question: str
    source_scope: str
    # What was actually searched (the extracted topic, not the
    # raw question) — observability for the deferred topicality
    # gate.
    search_topic: str = ""
    comparison: str | None = None
    sections: dict[str, str] = {}
    disagreement_found: bool | None = None
    # True when the evidence holds a single distinct source:
    # no two-opinion comparison was generated (the comparison
    # text says so honestly instead).
    single_source: bool = False
    groups: list[SourceGroupOut] = []
    citations: list[CitationOut] = []
    retrieved: list[LibraryResult] = []
    providers: dict[str, ProviderReportOut] = {}
    partial_failure: bool = False
    insufficient_evidence: bool = False
    generation_failed: bool = False
    citations_verified: bool = True
    thinking: str | None = None
    deepthink_status: str | None = None
    deepthink_effort: str | None = None


class ResearchRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=500)
    source_scope: Literal["all", "shamela", "turath"] = "all"
    book_id: str | None = None
    # Request-controlled counts (env defaults apply when omitted);
    # hard-capped in the workflow (10 searches / 50 candidates /
    # 4000 tokens) so one request cannot multiply provider usage.
    max_searches: int | None = Field(default=None, ge=1, le=10)
    max_candidates: int | None = Field(default=None, ge=1, le=50)
    max_tokens: int | None = Field(default=None, ge=256, le=4000)
    deepthink: bool = False
    deepthink_effort: str | None = None
    # Stage F10 (session context): see CompareRequest.
    session_messages: list[str] | None = None


class ThemeOut(BaseModel):
    title: str = ""
    text: str = ""
    evidence_ids: list[str] = []


class ResearchResponse(BaseModel):
    request_id: str
    topic: str
    source_scope: str
    # What was actually searched (the extracted topic, not the
    # raw question) — observability for the deferred topicality
    # gate.
    search_topic: str = ""
    queries_used: list[str] = []
    searches_run: int = 0
    summary: str | None = None
    themes: list[ThemeOut] = []
    bibliography: list[CitationOut] = []
    groups: list[SourceGroupOut] = []
    citations: list[CitationOut] = []
    retrieved: list[LibraryResult] = []
    providers: dict[str, ProviderReportOut] = {}
    partial_failure: bool = False
    insufficient_evidence: bool = False
    generation_failed: bool = False
    citations_verified: bool = True
    coverage_note: str = ""
    thinking: str | None = None
    deepthink_status: str | None = None
    deepthink_effort: str | None = None


def _providers_out(providers: dict) -> dict[str, ProviderReportOut]:
    return {
        name: ProviderReportOut(
            status=rep.get("status", "error"),
            timing_ms=rep.get("timing_ms", 0.0),
            count=rep.get("count", 0), total=rep.get("total"),
            error=rep.get("error"))
        for name, rep in (providers or {}).items()
    }


def _llm_for_request():
    """The existing LLM chain (lazy import — the router stays
    importable without the LLM stack). Returns
    ``(chat, chat_available)``."""
    from .. import llm as _llm
    return _llm.chat, _llm.available()


def _validate_deepthink_effort(effort: str | None) -> None:
    """Unknown effort is a 400, never a silent default
    (mirrors problem3_agent/app.py)."""
    if effort is None:
        return
    from .reasoning import DEEPTHINK_EFFORTS
    if effort.strip().lower() not in DEEPTHINK_EFFORTS:
        raise HTTPException(
            status_code=400,
            detail=f"unknown deepthink_effort {effort!r}; "
                   "use low, medium, high or ultra.")


@router.post("/compare", response_model=CompareResponse)
async def compare_libraries(body: CompareRequest) -> CompareResponse:
    request_id = _request_id()
    _validate_deepthink_effort(body.deepthink_effort)
    from .research import compare_from_libraries
    chat, chat_available = _llm_for_request()
    try:
        out = await compare_from_libraries(
            question=body.question.strip(),
            source_scope=body.source_scope, book_id=body.book_id,
            limit=body.limit, service=get_service(),
            chat=chat, chat_available=chat_available,
            deepthink=body.deepthink,
            deepthink_effort=body.deepthink_effort,
            session_messages=body.session_messages,
            deadline=request_deadline())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    logger.info(
        "libraries compare request_id=%s scope=%s groups=%d "
        "disagreement=%s providers=%s",
        request_id, body.source_scope, len(out["groups"]),
        out["disagreement_found"],
        {n: r["status"] for n, r in out["providers"].items()},
        extra={"event": "libraries_compare", "request_id": request_id})
    return _compare_response(request_id, body, out)


def _compare_response(request_id: str, body: CompareRequest,
                      out: dict) -> CompareResponse:
    """The CompareResponse shape, shared by the plain and the
    streaming endpoint — the `done` payload is exactly what
    POST /libraries/compare returns."""
    return CompareResponse(
        request_id=request_id, question=body.question.strip(),
        source_scope=body.source_scope,
        search_topic=out.get("search_topic", ""),
        comparison=out["comparison"], sections=out["sections"],
        disagreement_found=out["disagreement_found"],
        single_source=out.get("single_source", False),
        groups=out["groups"], citations=out["citations"],
        retrieved=out["retrieved"],
        providers=_providers_out(out["providers"]),
        partial_failure=out["partial_failure"],
        insufficient_evidence=out["insufficient_evidence"],
        generation_failed=out["generation_failed"],
        citations_verified=out["citations_verified"],
        thinking=out.get("thinking"),
        deepthink_status=out.get("deepthink_status"),
        deepthink_effort=out.get("deepthink_effort"))


def _sse_event(event: str, data: str) -> str:
    """One SSE frame (same contract as /qa/ask/stream):
    `event: <name>` + a single-line JSON `data:` + a blank
    line. json.dumps never emits a literal newline, so one
    frame is always exactly three lines."""
    return f"event: {event}\ndata: {data}\n\n"


def _stream_response(events: "queue.Queue") -> StreamingResponse:
    """Drain a (kind, payload) queue as SSE: `token`
    {"text": ...} deltas in order, then one `done` with the
    full payload, or one `error` {"message": ...}."""
    def _generate() -> Iterator[str]:
        while True:
            kind, payload = events.get()
            if kind == "token":
                yield _sse_event(
                    "token",
                    json.dumps({"text": payload}, ensure_ascii=False))
            elif kind == "done":
                yield _sse_event(
                    "done", json.dumps(payload, ensure_ascii=False))
                return
            else:  # error
                yield _sse_event(
                    "error", json.dumps(payload, ensure_ascii=False))
                return

    return StreamingResponse(
        _generate(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache",
                 "X-Accel-Buffering": "no"})


@router.post("/compare/stream")
def compare_libraries_stream(body: CompareRequest):
    """Streaming twin of POST /libraries/compare (Stage F10):
    the same request body, the same turn — but the
    comparison arrives as Server-Sent Events with the same
    contract as /qa/ask/stream: `token` {"text": ...}
    deltas from the comparison generation call, then `done`
    with the FULL CompareResponse payload exactly as
    /libraries/compare returns it (sections, groups,
    citations), or `error` {"message": ...}. The client
    renders the structured payload from `done`, never from
    the token stream — the token text is progressive display
    only. A DeepThink turn streams no tokens (the reasoning
    path takes no token callback) and its answer rides in
    `done`. The turn runs in a worker thread (asyncio.run)
    and pushes into a queue the generator drains. A
    ValueError inside the turn (bad input) surfaces as an
    `error` event; the client's fallback to the plain call
    then returns the real 400."""
    request_id = _request_id()
    _validate_deepthink_effort(body.deepthink_effort)
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400,
                            detail="question must not be empty.")
    # Stage F12: the stream twin gets the same 45 s deadline
    # as the plain call — the deadline is set here, before
    # the worker thread starts, so the whole turn is bounded.
    deadline = request_deadline()
    events: queue.Queue = queue.Queue()

    def _run() -> None:
        try:
            from .research import compare_from_libraries
            chat, chat_available = _llm_for_request()
            out = asyncio.run(compare_from_libraries(
                question=question, source_scope=body.source_scope,
                book_id=body.book_id, limit=body.limit,
                service=get_service(), chat=chat,
                chat_available=chat_available,
                deepthink=body.deepthink,
                deepthink_effort=body.deepthink_effort,
                session_messages=body.session_messages,
                deadline=deadline,
                on_token=lambda text: events.put(("token", text))))
            events.put(("done", _compare_response(
                request_id, body, out).model_dump()))
        except HTTPException as exc:
            events.put(("error", {"message": str(exc.detail)}))
        except Exception as exc:  # noqa: BLE001 - error event
            events.put(("error", {"message": str(exc)}))

    threading.Thread(target=_run, daemon=True).start()
    return _stream_response(events)


@router.post("/research", response_model=ResearchResponse)
async def research_libraries(body: ResearchRequest) -> ResearchResponse:
    request_id = _request_id()
    _validate_deepthink_effort(body.deepthink_effort)
    from .research import research_from_libraries
    chat, chat_available = _llm_for_request()
    try:
        out = await research_from_libraries(
            topic=body.topic.strip(),
            source_scope=body.source_scope, book_id=body.book_id,
            max_searches=body.max_searches,
            max_candidates=body.max_candidates,
            max_tokens=body.max_tokens, service=get_service(),
            chat=chat, chat_available=chat_available,
            deepthink=body.deepthink,
            deepthink_effort=body.deepthink_effort,
            session_messages=body.session_messages,
            deadline=request_deadline())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    logger.info(
        "libraries research request_id=%s scope=%s searches=%d "
        "themes=%d providers=%s",
        request_id, body.source_scope, out["searches_run"],
        len(out["themes"]),
        {n: r["status"] for n, r in out["providers"].items()},
        extra={"event": "libraries_research", "request_id": request_id})
    return _research_response(request_id, body, out)


def _research_response(request_id: str, body: ResearchRequest,
                       out: dict) -> ResearchResponse:
    """The ResearchResponse shape, shared by the plain and
    the streaming endpoint — the `done` payload is exactly
    what POST /libraries/research returns."""
    return ResearchResponse(
        request_id=request_id, topic=body.topic.strip(),
        source_scope=body.source_scope,
        search_topic=out.get("search_topic", ""),
        queries_used=out["queries_used"],
        searches_run=out["searches_run"],
        summary=out["summary"], themes=out["themes"],
        bibliography=out["bibliography"], groups=out["groups"],
        citations=out["citations"], retrieved=out["retrieved"],
        providers=_providers_out(out["providers"]),
        partial_failure=out["partial_failure"],
        insufficient_evidence=out["insufficient_evidence"],
        generation_failed=out["generation_failed"],
        citations_verified=out["citations_verified"],
        coverage_note=out["coverage_note"],
        thinking=out.get("thinking"),
        deepthink_status=out.get("deepthink_status"),
        deepthink_effort=out.get("deepthink_effort"))


@router.post("/research/stream")
def research_libraries_stream(body: ResearchRequest):
    """Streaming twin of POST /libraries/research (Stage
    F10): same contract as /compare/stream above — `token`
    deltas from the summary generation call, then `done`
    with the FULL ResearchResponse payload exactly as
    /libraries/research returns it (themes, bibliography,
    groups, citations). A DeepThink turn streams no tokens
    and its answer rides in `done`."""
    request_id = _request_id()
    _validate_deepthink_effort(body.deepthink_effort)
    topic = body.topic.strip()
    if not topic:
        raise HTTPException(status_code=400,
                            detail="topic must not be empty.")
    # Stage F12: same 45 s deadline as the plain call, set
    # before the worker thread starts.
    deadline = request_deadline()
    events: queue.Queue = queue.Queue()

    def _run() -> None:
        try:
            from .research import research_from_libraries
            chat, chat_available = _llm_for_request()
            out = asyncio.run(research_from_libraries(
                topic=topic, source_scope=body.source_scope,
                book_id=body.book_id,
                max_searches=body.max_searches,
                max_candidates=body.max_candidates,
                max_tokens=body.max_tokens, service=get_service(),
                chat=chat, chat_available=chat_available,
                deepthink=body.deepthink,
                deepthink_effort=body.deepthink_effort,
                session_messages=body.session_messages,
                deadline=deadline,
                on_token=lambda text: events.put(("token", text))))
            events.put(("done", _research_response(
                request_id, body, out).model_dump()))
        except HTTPException as exc:
            events.put(("error", {"message": str(exc.detail)}))
        except Exception as exc:  # noqa: BLE001 - error event
            events.put(("error", {"message": str(exc)}))

    threading.Thread(target=_run, daemon=True).start()
    return _stream_response(events)


# -- Stage F12: split chain (prepare + generate) ---------------------------
# The 60 s Vercel Hobby cap cannot be raised, so no single
# invocation may need more than 60 s: retrieval and generation
# run as separately-invoked steps, each with its own 45 s
# deadline, orchestrated by the client. The client carries the
# retrieval payload between the calls (functions are stateless
# — no server-side session storage). The single-call endpoints
# above stay as thin wrappers over the same halves.

class RetrievalPayloadOut(BaseModel):
    """The prepare payload: the retrieval the generate step
    needs, plus the honesty flags. Groups / citations /
    ``retrieved`` are derived server-side from the evidence
    here; the generate step re-derives them and never trusts
    client-provided ones."""
    search_topic: str = ""
    evidence: list[dict] = []
    evidence_by_facet: dict[str, list[str]] = {}
    decomposition: dict | None = None
    facets: list[dict] = []
    providers: dict[str, ProviderReportOut] = {}
    queries_used: list[str] = []
    searches_run: int = 0
    candidates: int = 0
    facet_status: dict = {}
    partial_failure: bool = False
    # True when the prepare step hit its deadline WITH usable
    # passages (the client proceeds to generate; the answer's
    # coverage note says the evidence is partial).
    partial: bool = False
    timed_out: bool = False
    # Honest reply text when there is nothing to generate
    # from (timeout note, or the no-results note).
    note: str = ""
    groups: list[SourceGroupOut] = []
    citations: list[CitationOut] = []
    retrieved: list[LibraryResult] = []


class ComparePrepareRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    source_scope: Literal["all", "shamela", "turath"] = "all"
    book_id: str | None = None
    limit: int | None = Field(default=None, ge=1, le=20)


class ComparePrepareResponse(BaseModel):
    request_id: str
    question: str
    source_scope: str
    retrieval: RetrievalPayloadOut


class CompareGenerateRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    source_scope: Literal["all", "shamela", "turath"] = "all"
    book_id: str | None = None
    retrieval: RetrievalPayloadOut
    deepthink: bool = False
    deepthink_effort: str | None = None
    session_messages: list[str] | None = None


class ResearchPrepareRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=500)
    source_scope: Literal["all", "shamela", "turath"] = "all"
    book_id: str | None = None
    max_searches: int | None = Field(default=None, ge=1, le=10)
    max_candidates: int | None = Field(default=None, ge=1, le=50)


class ResearchPrepareResponse(BaseModel):
    request_id: str
    topic: str
    source_scope: str
    retrieval: RetrievalPayloadOut


class ResearchGenerateRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=500)
    source_scope: Literal["all", "shamela", "turath"] = "all"
    book_id: str | None = None
    retrieval: RetrievalPayloadOut
    max_tokens: int | None = Field(default=None, ge=256, le=4000)
    deepthink: bool = False
    deepthink_effort: str | None = None
    session_messages: list[str] | None = None


def _retrieval_payload(prepared: dict, settings, *,
                       compare: bool) -> dict:
    """The prepare payload dict for one prepared retrieval
    (compare uses the comparison evidence window, research
    the research window)."""
    from .research import retrieval_payload_for
    max_chars = (settings.compare_max_evidence_chars if compare
                 else settings.research_max_evidence_chars)
    return retrieval_payload_for(
        prepared["retrieval"], prepared["search_topic"],
        timed_out=prepared["timed_out"],
        partial=prepared["partial"], note=prepared["note"],
        settings=settings, max_chars=max_chars)


@router.post("/compare/prepare", response_model=ComparePrepareResponse)
async def prepare_compare_libraries(
        body: ComparePrepareRequest) -> ComparePrepareResponse:
    """Retrieval ONLY for a comparison (own 45 s deadline):
    decompose -> provider searches -> assembly, incl.
    continuations + scoped fallback. Returns the retrieval
    payload the client carries into /compare/generate."""
    request_id = _request_id()
    from .research import prepare_compare_evidence
    settings = get_settings()
    chat, chat_available = _llm_for_request()
    prepared = await prepare_compare_evidence(
        question=body.question.strip(),
        source_scope=body.source_scope, book_id=body.book_id,
        limit=body.limit, service=get_service(),
        chat=chat, chat_available=chat_available,
        settings=settings, deadline=request_deadline())
    return ComparePrepareResponse(
        request_id=request_id, question=body.question.strip(),
        source_scope=body.source_scope,
        retrieval=_retrieval_payload(prepared, settings,
                                     compare=True))


@router.post("/compare/generate", response_model=CompareResponse)
async def generate_compare_libraries(
        body: CompareGenerateRequest) -> CompareResponse:
    """Generation ONLY for a comparison (own 45 s deadline):
    accepts the question + the prepare payload, rebuilds the
    retrieval server-side, and returns the exact
    CompareResponse shape. Groups/citations are re-derived
    from the evidence, never trusted from the client."""
    request_id = _request_id()
    _validate_deepthink_effort(body.deepthink_effort)
    from .research import generate_compare_from_retrieval
    from .retrieval_payload import retrieval_from_payload
    chat, chat_available = _llm_for_request()
    retrieval = retrieval_from_payload(body.retrieval.model_dump())
    try:
        out = await generate_compare_from_retrieval(
            question=body.question.strip(), retrieval=retrieval,
            search_topic=body.retrieval.search_topic,
            timed_out=body.retrieval.timed_out,
            partial=body.retrieval.partial,
            source_scope=body.source_scope, book_id=body.book_id,
            service=get_service(), chat=chat,
            chat_available=chat_available,
            deepthink=body.deepthink,
            deepthink_effort=body.deepthink_effort,
            session_messages=body.session_messages,
            deadline=request_deadline())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _compare_response(request_id, body, out)


@router.post("/compare/generate/stream")
def generate_compare_libraries_stream(body: CompareGenerateRequest):
    """Streaming twin of POST /libraries/compare/generate:
    same contract as /compare/stream — `token` deltas from
    the comparison generation call, then `done` with the
    FULL CompareResponse payload exactly as
    /libraries/compare/generate returns it. The client's
    fallback is the plain generate POST only — it never
    re-runs the whole chain."""
    request_id = _request_id()
    _validate_deepthink_effort(body.deepthink_effort)
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400,
                            detail="question must not be empty.")
    deadline = request_deadline()
    retrieval_payload = body.retrieval.model_dump()
    search_topic = body.retrieval.search_topic
    timed_out = body.retrieval.timed_out
    partial = body.retrieval.partial
    events: queue.Queue = queue.Queue()

    def _run() -> None:
        try:
            from .research import generate_compare_from_retrieval
            from .retrieval_payload import retrieval_from_payload
            chat, chat_available = _llm_for_request()
            retrieval = retrieval_from_payload(retrieval_payload)
            out = asyncio.run(generate_compare_from_retrieval(
                question=question, retrieval=retrieval,
                search_topic=search_topic, timed_out=timed_out,
                partial=partial, source_scope=body.source_scope,
                book_id=body.book_id, service=get_service(),
                chat=chat, chat_available=chat_available,
                deepthink=body.deepthink,
                deepthink_effort=body.deepthink_effort,
                session_messages=body.session_messages,
                deadline=deadline,
                on_token=lambda text: events.put(("token", text))))
            events.put(("done", _compare_response(
                request_id, body, out).model_dump()))
        except HTTPException as exc:
            events.put(("error", {"message": str(exc.detail)}))
        except Exception as exc:  # noqa: BLE001 - error event
            events.put(("error", {"message": str(exc)}))

    threading.Thread(target=_run, daemon=True).start()
    return _stream_response(events)


@router.post("/research/prepare", response_model=ResearchPrepareResponse)
async def prepare_research_libraries(
        body: ResearchPrepareRequest) -> ResearchPrepareResponse:
    """Retrieval ONLY for a research turn (own 45 s
    deadline): bounded expansion as the base batch -> the
    shared facet flow. Returns the retrieval payload the
    client carries into /research/generate."""
    request_id = _request_id()
    from .research import prepare_research_evidence
    settings = get_settings()
    chat, chat_available = _llm_for_request()
    prepared = await prepare_research_evidence(
        topic=body.topic.strip(),
        source_scope=body.source_scope, book_id=body.book_id,
        max_searches=body.max_searches,
        max_candidates=body.max_candidates,
        service=get_service(), chat=chat,
        chat_available=chat_available, settings=settings,
        deadline=request_deadline())
    return ResearchPrepareResponse(
        request_id=request_id, topic=body.topic.strip(),
        source_scope=body.source_scope,
        retrieval=_retrieval_payload(prepared, settings,
                                     compare=False))


@router.post("/research/generate", response_model=ResearchResponse)
async def generate_research_libraries(
        body: ResearchGenerateRequest) -> ResearchResponse:
    """Generation ONLY for a research turn (own 45 s
    deadline): accepts the topic + the prepare payload and
    returns the exact ResearchResponse shape."""
    request_id = _request_id()
    _validate_deepthink_effort(body.deepthink_effort)
    from .research import generate_research_from_retrieval
    from .retrieval_payload import retrieval_from_payload
    chat, chat_available = _llm_for_request()
    retrieval = retrieval_from_payload(body.retrieval.model_dump())
    try:
        out = await generate_research_from_retrieval(
            topic=body.topic.strip(), retrieval=retrieval,
            search_topic=body.retrieval.search_topic,
            timed_out=body.retrieval.timed_out,
            partial=body.retrieval.partial,
            chat=chat, chat_available=chat_available,
            max_tokens=body.max_tokens,
            deepthink=body.deepthink,
            deepthink_effort=body.deepthink_effort,
            session_messages=body.session_messages,
            deadline=request_deadline())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _research_response(request_id, body, out)


@router.post("/research/generate/stream")
def generate_research_libraries_stream(body: ResearchGenerateRequest):
    """Streaming twin of POST /libraries/research/generate:
    same contract as /research/stream — `token` deltas from
    the summary generation call, then `done` with the FULL
    ResearchResponse payload exactly as
    /libraries/research/generate returns it."""
    request_id = _request_id()
    _validate_deepthink_effort(body.deepthink_effort)
    topic = body.topic.strip()
    if not topic:
        raise HTTPException(status_code=400,
                            detail="topic must not be empty.")
    deadline = request_deadline()
    retrieval_payload = body.retrieval.model_dump()
    search_topic = body.retrieval.search_topic
    timed_out = body.retrieval.timed_out
    partial = body.retrieval.partial
    events: queue.Queue = queue.Queue()

    def _run() -> None:
        try:
            from .research import generate_research_from_retrieval
            from .retrieval_payload import retrieval_from_payload
            chat, chat_available = _llm_for_request()
            retrieval = retrieval_from_payload(retrieval_payload)
            out = asyncio.run(generate_research_from_retrieval(
                topic=topic, retrieval=retrieval,
                search_topic=search_topic, timed_out=timed_out,
                partial=partial, chat=chat,
                chat_available=chat_available,
                max_tokens=body.max_tokens,
                deepthink=body.deepthink,
                deepthink_effort=body.deepthink_effort,
                session_messages=body.session_messages,
                deadline=deadline,
                on_token=lambda text: events.put(("token", text))))
            events.put(("done", _research_response(
                request_id, body, out).model_dump()))
        except HTTPException as exc:
            events.put(("error", {"message": str(exc.detail)}))
        except Exception as exc:  # noqa: BLE001 - error event
            events.put(("error", {"message": str(exc)}))

    threading.Thread(target=_run, daemon=True).start()
    return _stream_response(events)
