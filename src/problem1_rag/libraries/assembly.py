"""Live Multi-Library Arabic RAG — facet evidence assembly.

Split out of ``facets.py`` (Phase 4 refactor, 2026-12-10). ``_enum_info`` (per-facet best enum), ``FacetStatus``,
``assemble_facet_evidence``, the list-aware coverage helpers (``facets_needing_lists``, ``facet_list_status``,
``facet_coverage_note``). Moved whole, no behavior change.
"""

from __future__ import annotations

from dataclasses import dataclass
from .citations import assign_evidence_ids
from .lists import (
    attribute_enumeration,
    detect_enumerations,
    variants_for_facet,
)
from .normalize import normalize_arabic
from .ranking import RankedResult

from .grouping import (
    _MADHHAB_NORM_VARIANTS,
    covered_madhhabs,
)



# -- per-item list info (cached per assembly run) ---------------------------

@dataclass
class _ListInfo:
    """What the assembly needs to know about one ranked item:
    its best enumeration for `topic`, and whether that
    enumeration is attributed to a facet."""

    enum: object | None = None  # lists.Enumeration | None
    facet: str | None = None
    attribution: str = "none"  # confirmed | provisional | none



def _enum_info(item: RankedResult, topic: str, *,
               facet: str | None,
               retrieved_by_facet: str | None,
               facet_variants: dict[str, tuple[str, ...]],
               cache: dict) -> _ListInfo:
    """Detect + attribute the item's best enumeration FOR THE
    FACET BEING EVALUATED, cached on (result identity, facet)
    inside one assembly run. One passage can carry lists for
    SEVERAL facets (p.7440: Shafi'i 13 AND Hanafi 8; p.36:
    four school lists in sequence) — the old single-best pick
    kept only the first enum, so a facet could never claim its
    own list from a shared passage: the Hanbali 14 sat in
    evidence while the Hanbali facet read "partial" (Stage E).
    The best enum ATTRIBUTED TO THIS facet wins (complete
    first, then most items); when none attributes to it, the
    item holds no list for this facet."""
    key = (id(item.result), facet, retrieved_by_facet)
    cached = cache.get(key)
    if cached is not None:
        return cached
    info = _ListInfo()
    enums = detect_enumerations(item.result.text or "", topic=topic)
    facet_names = [facet] if facet else []
    attributed: list = []
    for enum in enums:
        if enum.declines:
            continue
        attribute_enumeration(
            enum, facet_names=facet_names,
            retrieved_by_facet=retrieved_by_facet,
            facet_variants=facet_variants,
            passage_text=item.result.text or "")
        attributed.append(enum)
    if facet:
        own = [enum for enum in attributed if enum.facet == facet]
        best = max(
            own,
            key=lambda e: (e.completeness == "complete",
                           len(e.items)),
            default=None)
    else:
        best = None
        for enum in attributed:
            if best is None:
                best = enum
            elif (enum.completeness == "complete"
                    and best.completeness != "complete"):
                best = enum
    if best is not None:
        info.enum = best
        info.facet = best.facet
        info.attribution = best.attribution
    cache[key] = info
    return info



# Stage F9: the closed madhhab table, indexed by NORMALISED
# spelling. The decomposition writes facet names with ه
# (الحنابله) while the table keys use ة (الحنابلة): a raw
# lookup misses, the generic derivation runs instead, and it
# produces the wrong nisba — الحنابلي (alef kept) where the
# texts write الحنبلي. Every downstream consumer of the
# variants (attribution, coverage, the F9 Research list
# check) then fails to see the school's own list: live, the
# Research answer HAD a Hanbali numbered list and the
# detector still reported it missing, wasting a repair
# retry and emitting a false honest note.
_MADHHAB_VARIANTS_BY_NORM = {
    normalize_arabic(k): v for k, v in _MADHHAB_NORM_VARIANTS.items()
}


def _madhhab_variants(facet: str) -> tuple[str, ...] | None:
    """Closed-table variants for a school facet, looked up by
    normalised spelling (ة/ه and alef forms unified). None
    for a non-school facet."""
    return _MADHHAB_VARIANTS_BY_NORM.get(normalize_arabic(facet or ""))


def _facet_variants_for(facets: list[str | None]) -> dict[str, tuple[str, ...]]:
    """Spelling variants per facet: the explicit madhhab table
    for schools, generic derivation for named groups. The
    closed madhhab table is ALWAYS included, even when the
    decomposition names only two schools: the A3 guard ("only
    when the passage attributes the list to NO different
    facet") must see attribution to ANY school — a Shafi'i
    list evaluated for Maliki with a Maliki-only map reads
    as "provisional Maliki", which is exactly the
    mislabelling §3 forbids."""
    out: dict[str, tuple[str, ...]] = dict(_MADHHAB_NORM_VARIANTS)
    for facet in facets:
        if facet is None:
            continue
        table = _madhhab_variants(facet)
        if table is not None:
            out[facet] = table
        else:
            out[facet] = variants_for_facet(facet)
    return out



# -- assembly (§2.3) ----------------------------------------------------------

@dataclass
class FacetStatus:
    """Per-facet retrieval outcome for the payload: whether a
    complete enumeration was retrieved, and how it is
    attributed. `list_status` is "complete" | "partial" |
    "mentioned_only" | "absent"; `status` is "ok" | "error"
    (a facet whose search failed is reported, never silently
    treated as "no evidence")."""

    name: str
    status: str = "ok"
    passages: int = 0
    list_status: str = "absent"
    attribution: str | None = None
    evidence_id: str | None = None
    item_count: int | None = None

    def to_dict(self) -> dict:
        return {"name": self.name, "status": self.status,
                "passages": self.passages,
                "list_status": self.list_status,
                "attribution": self.attribution,
                "evidence_id": self.evidence_id,
                "item_count": self.item_count}



def _result_key(item: RankedResult) -> tuple:
    """Dedupe key for one ranked item across pools: same
    library + book + page locator + normalised text. Two
    editions of one title, or two pages of one book, never
    collapse."""
    result = item.result
    locator = (result.digital_page_id if result.digital_page_id is not None
               else result.page)
    return (result.source_library, result.book_id, locator,
            normalize_arabic(result.text or ""))



def assemble_facet_evidence(
        ranked_by_facet: dict[str | None, list[RankedResult]],
        *, topic: str, max_evidence: int = 15) -> tuple[list[RankedResult], dict[str, list[RankedResult]]]:
    """Fill the `max_evidence` window from per-facet pools
    (§2.3). Reserved slots per facet + flex slots:

    | n_facets | reserved each | flex |
    |---:|---:|---:|
    | 2 | 7 | 1 |
    | 3 | 5 | 0 |
    | 4 | 3 | 3 |
    | 5 | 3 | 0 |

    (``reserved = max(2, 15 // n)`` for the 15-window; smaller
    windows scale down so reservations never exceed the
    window.) Reserved slots are filled with the facet's best
    **list-bearing** passages first (complete enumerations
    attributed to the facet, then complete provisional ones,
    then partials), then its best other passages — but a slot
    is filled ONLY by a passage that is attributed to the
    facet or is eligible for provisional attribution to it
    (an enumeration with no other-facet attribution): a
    passage attributed to a DIFFERENT facet never occupies
    this facet's reservation, and an unfilled reservation
    rolls into flex. Flex slots go to the globally best
    remaining passages (any pool), so a facet with an
    unusually rich pool is not capped at its reservation.

    Sole-carrier protection: assembly builds up, never evicts
    — a passage that is the only list carrier for facet F is
    selected into F's reservation first and is never displaced
    by a flex fill. One passage can cover several facets: it
    is selected once, under the first facet that claims it,
    and its ``facet`` label is that facet (its other facets
    are recorded in the coverage computation, which re-reads
    attribution from the text).

    Returns ``(evidence, evidence_by_facet)``: the assembled
    list in final order (each item's ``facet`` /
    ``attribution`` / ``evidence_id`` set — "L1".. in final
    order), and the per-facet slice of it. The single-facet
    (no-grouping) case collapses to the top-`max_evidence`
    of the base pool, in rank order.
    """
    facets = [f for f in ranked_by_facet if f is not None]
    base_pool = list(ranked_by_facet.get(None) or [])
    max_evidence = max(1, max_evidence)
    variants = _facet_variants_for(facets)
    cache: dict = {}

    if not facets:
        evidence = base_pool[:max_evidence]
        for item in evidence:
            item.facet = None
            item.attribution = "none"
        assign_evidence_ids(evidence)
        return evidence, {}

    n = len(facets)
    reserved = max(2, max_evidence // n) if max_evidence >= 2 * n \
        else max(1, max_evidence // n)
    if reserved * n > max_evidence:
        reserved = max(1, max_evidence // n)
    flex_n = max_evidence - reserved * n

    def _pool_order(pool: list[RankedResult], facet: str
                    ) -> list[RankedResult]:
        """Within-facet order: complete attributed lists,
        complete provisional lists, partial attributed lists,
        then everything else by fusion. Items already selected
        for another facet are skipped by the caller."""
        def _key(item: RankedResult):
            info = _enum_info(
                item, topic, facet=facet, retrieved_by_facet=facet,
                facet_variants=variants, cache=cache)
            enum = info.enum
            if enum is None:
                return (3, 0, -item.fusion_score)
            if enum.completeness == "complete":
                if info.facet == facet and info.attribution == "confirmed":
                    return (0, 0, -item.fusion_score)
                if info.facet == facet:
                    return (1, 0, -item.fusion_score)
                return (3, 0, -item.fusion_score)
            return (2, 0, -item.fusion_score)
        return sorted(pool, key=_key)

    evidence: list[RankedResult] = []
    seen: set[tuple] = set()
    evidence_by_facet: dict[str, list[RankedResult]] = {
        facet: [] for facet in facets}

    # Pool membership per passage: one passage can sit in
    # several pools (the base pool, its own facet's pool, and
    # ANOTHER facet's pool when a provider answers that
    # query with it). Provenance is what the A3 check keys
    # on: a passage a facet did not retrieve can never be
    # provisionally THAT facet's list — but an explicitly
    # attributed list (A1) is eligible from ANY pool, so a
    # cross-pool carrier reaches its own facet's reservation.
    membership: dict[tuple, set] = {}
    for pool_facet, pool in ranked_by_facet.items():
        for item in pool:
            membership.setdefault(_result_key(item), set()).add(
                pool_facet)

    def _provenance(item: RankedResult, facet: str):
        pools = membership.get(_result_key(item), set())
        if facet in pools:
            return facet
        others = [pf for pf in pools if pf is not None]
        return others[0] if others else None

    def _claim(item: RankedResult, facet: str, *, attributed: bool):
        key = _result_key(item)
        if key in seen:
            return False
        seen.add(key)
        if attributed:
            item.facet = facet
            item.attribution = _enum_info(
                item, topic, facet=facet,
                retrieved_by_facet=_provenance(item, facet),
                facet_variants=variants, cache=cache).attribution
        else:
            item.facet = None
            item.attribution = "none"
        evidence.append(item)
        if attributed:
            evidence_by_facet[facet].append(item)
        return True

    # Reserved slots, facet by facet (canonical facet order,
    # so the window is deterministic).
    for facet in facets:
        pool = _pool_order(
            list(ranked_by_facet.get(facet) or []), facet)
        # Cross-pool candidates: passages attributed to this
        # facet that another facet's query returned (a
        # provider answers "عند المالكية" with a Hanbali
        # list — the Maliki pool holds it, the Hanbali pool
        # never saw it). The facet's own pool stays first;
        # cross-pool carriers follow in fusion order.
        cross: list[RankedResult] = []
        for pool_facet, other_pool in ranked_by_facet.items():
            if pool_facet is None or pool_facet == facet:
                continue
            cross.extend(other_pool)
        cross.sort(key=lambda it: (-it.fusion_score, it.provider_rank))
        pool_keys = {_result_key(it) for it in pool}
        for item in cross:
            if _result_key(item) not in pool_keys:
                pool_keys.add(_result_key(item))
                pool.append(item)
        filled = 0
        for item in pool:
            if filled >= reserved or len(evidence) >= max_evidence:
                break
            info = _enum_info(
                item, topic, facet=facet,
                retrieved_by_facet=_provenance(item, facet),
                facet_variants=variants, cache=cache)
            if info.enum is None or info.facet != facet:
                continue
            if _claim(item, facet, attributed=True):
                filled += 1
    # Flex slots: globally best remaining passages, any pool,
    # by fusion — including the base pool and the facet pools'
    # non-list passages.
    flex_pool: list[RankedResult] = []
    for pool in ranked_by_facet.values():
        flex_pool.extend(pool)
    flex_pool.sort(key=lambda it: (-it.fusion_score, it.provider_rank))
    flex_budget = max_evidence - len(evidence)
    for item in flex_pool:
        if flex_budget <= 0:
            break
        if _result_key(item) in seen:
            continue
        # A flex fill never displaces a reserved carrier: the
        # reservations are already in `evidence`, and flex only
        # appends — so sole carriers are safe by construction.
        if _claim(item, facet="", attributed=False):
            flex_budget -= 1
    # Rebuild the per-facet slices from the final evidence's
    # own attribution — a passage that entered via flex (or
    # via another facet's reservation) still belongs to the
    # facet its list is attributed to. Without this, a
    # cross-pool carrier (n1: returned by the Maliki query,
    # attributed to Hanbali) never appears in Hanbali's slice
    # and Hanbali reads as "mentioned only" although its
    # complete list IS in evidence.
    evidence_by_facet = {facet: [] for facet in facets}
    for item in evidence:
        claimed: list[str] = []
        for facet in facets:
            info = _enum_info(
                item, topic, facet=facet,
                retrieved_by_facet=_provenance(item, facet),
                facet_variants=variants, cache=cache)
            if info.enum is not None and info.facet == facet:
                claimed.append(facet)
        if claimed:
            # First attributed facet owns the label; the
            # passage is listed under every facet it covers.
            if not item.facet:
                item.facet = claimed[0]
                item.attribution = _enum_info(
                    item, topic, facet=claimed[0],
                    retrieved_by_facet=_provenance(item, claimed[0]),
                    facet_variants=variants, cache=cache).attribution
            for facet in claimed:
                evidence_by_facet[facet].append(item)
        elif item.facet in evidence_by_facet:
            evidence_by_facet[item.facet].append(item)
    assign_evidence_ids(evidence)
    return evidence, evidence_by_facet



# -- list-aware coverage (§3) -------------------------------------------------

def facets_needing_lists(evidence_by_facet: dict[str, list[RankedResult]],
                         *, facets: list[str], topic: str,
                         facet_variants: dict[str, tuple[str, ...]] | None = None
                         ) -> list[str]:
    """Facets with NO complete enumeration attributed to them
    in their assembled evidence (§3.1). A partial enumeration
    counts as needing (it triggers continuation fetch, then
    the scoped fallback). The min-passages rule is deleted:
    one complete enumeration is coverage; two passing mentions
    are not. Provisional attribution (A3) satisfies coverage
    per the D4 recommended default, flagged for confirmation.
    """
    variants = dict(_MADHHAB_NORM_VARIANTS)
    variants.update(dict(facet_variants or {}))
    for facet in facets:
        variants.setdefault(
            facet, _madhhab_variants(facet)
            or variants_for_facet(facet))
    needing: list[str] = []
    for facet in facets:
        covered = False
        for item in evidence_by_facet.get(facet, []):
            enums = detect_enumerations(item.result.text or "",
                                        topic=topic)
            for enum in enums:
                if enum.declines:
                    continue
                attribute_enumeration(
                    enum, facet_names=[facet],
                    retrieved_by_facet=facet,
                    facet_variants=variants,
                    passage_text=item.result.text or "")
                if (enum.completeness == "complete"
                        and enum.facet == facet):
                    covered = True
                    break
            if covered:
                break
        if not covered:
            needing.append(facet)
    return needing



def facet_list_status(items: list[RankedResult], *, facet: str,
                      topic: str, facet_variants: dict | None = None,
                      all_evidence_text: str = "") -> FacetStatus:
    """One facet's coverage state from its assembled evidence:
    complete (with the covering passage's evidence ID, item
    count and attribution) / partial / mentioned_only /
    absent. "Mentioned" is a name-mention in the assembled
    evidence — it is reported as mentioned, never as covered."""
    status = FacetStatus(name=facet, passages=len(items))
    variants = dict(_MADHHAB_NORM_VARIANTS)
    variants.update(dict(facet_variants or {}))
    variants.setdefault(
        facet, _madhhab_variants(facet)
        or variants_for_facet(facet))
    best_partial = None
    # Stage F: a confirmed school list outranks a provisional
    # one as the facet's citation. The first complete in ranked
    # order is usually the confirmed list — but in Research the
    # general 9-run (p.246, provisional to whichever facet
    # evaluates it) ranks above the genuine school list
    # (p.813 Maliki 14, confirmed), so the Maliki facet cited
    # the general enumeration although the school-specific list
    # was in evidence. A confirmed complete names its school in
    # its own head; a provisional one is attributed by context
    # only. Within a tier, ranked order still decides.
    best_confirmed = None
    best_other = None
    for item in items:
        enums = detect_enumerations(item.result.text or "", topic=topic)
        for enum in enums:
            if enum.declines:
                continue
            attribute_enumeration(
                enum, facet_names=[facet],
                retrieved_by_facet=facet,
                facet_variants=variants,
                passage_text=item.result.text or "")
            if enum.completeness == "complete" and enum.facet == facet:
                if enum.attribution == "confirmed":
                    if best_confirmed is None:
                        best_confirmed = (item, enum)
                elif best_other is None:
                    best_other = (item, enum)
            if enum.completeness == "partial" and enum.facet == facet:
                if best_partial is None:
                    best_partial = (item, enum)
    best_complete = best_confirmed or best_other
    if best_complete is not None:
        item, enum = best_complete
        status.list_status = "complete"
        status.attribution = enum.attribution
        status.evidence_id = item.evidence_id
        status.item_count = len(enum.items)
        return status
    if best_partial is not None:
        item, enum = best_partial
        status.list_status = "partial"
        status.attribution = enum.attribution
        status.evidence_id = item.evidence_id
        status.item_count = len(enum.items)
        return status
    if all_evidence_text and facet in covered_madhhabs(all_evidence_text):
        status.list_status = "mentioned_only"
    elif all_evidence_text and any(
            normalize_arabic(v) in normalize_arabic(all_evidence_text)
            for v in variants.get(facet, ())):
        status.list_status = "mentioned_only"
    else:
        status.list_status = "absent"
    return status



def facet_coverage_note(question: str,
                        evidence_by_facet: dict[str, list[RankedResult]],
                        *, topic: str,
                        all_evidence: list[RankedResult] | None = None
                        ) -> str | None:
    """Per-facet coverage note (§3.1), replacing the old
    mention-based note. Per facet it states one of complete
    ("قائمة كاملة: N بندًا [L<n>]") / partial ("قائمة جزئية:
    k من N بندًا") / mentioned_only ("ذُكر المذهب ولم تُسترجع
    له قائمة") / absent ("لم يرد"). None when the question
    carries no grouping cue, or when every facet is complete.
    The old note's wording ("الأدلة تذكر X ولا تذكر Y") is
    retired: it is exactly the mention-for-coverage confusion.
    """
    facets = list(evidence_by_facet)
    if not facets:
        return None
    all_text = "\n".join(
        (it.result.text or "") for it in (all_evidence or []))
    variants = _facet_variants_for(facets)
    parts: list[str] = []
    all_complete = True
    for facet in facets:
        status = facet_list_status(
            evidence_by_facet.get(facet, []), facet=facet,
            topic=topic, facet_variants=variants,
            all_evidence_text=all_text)
        if status.list_status == "complete":
            parts.append(
                f"{facet}: قائمة كاملة: {status.item_count} بندًا "
                f"[{status.evidence_id}]")
        else:
            all_complete = False
            if status.list_status == "partial":
                declared = ""
                parts.append(
                    f"{facet}: قائمة جزئية: {status.item_count} بندًا"
                    f"{declared} [{status.evidence_id}]")
            elif status.list_status == "mentioned_only":
                parts.append(
                    f"{facet}: ذُكر المذهب ولم تُسترجع له قائمة")
            else:
                parts.append(f"{facet}: لم يرد في الأدلة المسترجعة")
    if all_complete:
        return None
    return ("\n\nتنبيه عن التغطية: " + "؛ ".join(parts) + "؛ "
            "ولم تُسترجع قائمة كاملة لكل مذهب، فهذه الإجابة "
            "ليست عرضًا كاملًا لكل المذاهب.")
