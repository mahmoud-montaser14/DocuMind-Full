"""Stage F12: retrieval-payload round-trip for the split
libraries chain.

The client carries the retrieval payload between the
prepare and generate calls (Vercel functions are stateless
across invocations — no server-side session storage).
``research.retrieval_payload_for`` builds the JSON-able
payload from a FacetRetrieval; this module rebuilds the
FacetRetrieval from the payload on the generate side.

Reconstruction is deliberately lossy in exactly the ways
that do not matter: the per-pool ranking inputs are gone,
so ``ranked_by_facet[None]`` is the assembled evidence in
final order and the per-facet pools are the
``evidence_by_facet`` slices. Scores ride along rounded to
4 decimals (the ``is_answerable`` bar is 0.10, far above
rounding noise), and evidence IDs / facet labels /
attribution ride along verbatim, so grouping, citations,
coverage and the disagreement guards see the same evidence
the prepare step assembled. Groups and citations are
RE-DERIVED by the generate half from the reconstructed
evidence — nothing in the payload is trusted as a group or
a citation.
"""
from __future__ import annotations

from .grouping import Decomposition
from .ranking import RankedResult
from .retrieval import FacetRetrieval
from .schema import LibraryResult


def ranked_result_from_dict(data: dict) -> RankedResult:
    """One ``RankedResult.to_dict()`` record back into a
    RankedResult. Unknown keys are dropped (the record
    carries the LibraryResult fields plus the derived
    scores); ``relevance_score`` in the record is the
    fusion score rounded — it lands on the result, as the
    record's own shape does."""
    result_fields = {
        key: value for key, value in (data or {}).items()
        if key in LibraryResult.model_fields
    }
    result = LibraryResult(**result_fields)
    scores = data.get("rank_scores") or {}

    def _score(name: str) -> float:
        try:
            return float(scores.get(name) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    try:
        fusion = float(data.get("relevance_score") or 0.0)
    except (TypeError, ValueError):
        fusion = 0.0
    return RankedResult(
        result=result, fusion_score=fusion,
        lexical_score=_score("lexical"),
        semantic_score=_score("semantic"),
        phrase_score=_score("phrase"),
        title_score=_score("title"),
        author_score=_score("author"),
        metadata_score=_score("metadata"),
        completeness_score=_score("completeness"),
        focus_score=_score("focus"),
        list_score=_score("list"),
        facet=data.get("facet"),
        attribution=data.get("attribution") or "none",
        evidence_id=data.get("evidence_id"),
        semantic_available=bool(
            scores.get("semantic_available", True)))


def retrieval_from_payload(payload: dict) -> FacetRetrieval:
    """Rebuild a FacetRetrieval from a prepare payload
    (``research.retrieval_payload_for`` output, after a
    JSON round-trip through the client)."""
    payload = payload or {}
    evidence = [ranked_result_from_dict(item)
                for item in payload.get("evidence") or []]
    by_id = {item.evidence_id: item for item in evidence
             if item.evidence_id}
    evidence_by_facet: dict = {}
    for facet, ids in (payload.get("evidence_by_facet") or {}).items():
        key = facet or None
        evidence_by_facet[key] = [
            by_id[evidence_id] for evidence_id in (ids or [])
            if evidence_id in by_id]
    ranked_by_facet: dict = {None: list(evidence)}
    for facet, items in evidence_by_facet.items():
        if facet is not None:
            ranked_by_facet[facet] = list(items)
    decomp = payload.get("decomposition") or {}
    group_kind = decomp.get("group_kind") or "none"
    if group_kind == "none":
        facets = [None]
    else:
        facets = list(decomp.get("facets") or [])
    decomposition = Decomposition(group_kind=group_kind,
                                  facets=facets)
    return FacetRetrieval(
        evidence=evidence,
        evidence_by_facet=evidence_by_facet,
        ranked_by_facet=ranked_by_facet,
        decomposition=decomposition,
        facets=list(payload.get("facets") or []),
        providers=dict(payload.get("providers") or {}),
        partial_failure=bool(payload.get("partial_failure")),
        queries_used=list(payload.get("queries_used") or []),
        searches_run=int(payload.get("searches_run") or 0),
        facet_status=dict(payload.get("facet_status") or {}),
        candidates=int(payload.get("candidates") or 0))
