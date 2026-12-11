"""Live Multi-Library Arabic RAG — completeness, orchestration, scoring.

Split out of ``lists.py`` (Phase 4 refactor, 2026-12-10). ``_completeness``, ``detect_enumerations`` (thin orchestrator: find -> gate -> complete), ``ends_mid_list`` and ``list_score``. Moved whole, no behavior change.
"""

from __future__ import annotations

from .normalize import normalize_arabic

from .attribution import attribute_enumeration

from .detection import (
    Enumeration,
    _TERMINATORS,
    _blank_footnote_regions,
    _find_colon_lists,
    _find_count_declarations,
    _find_count_lists,
    _find_numbered_runs,
    _find_ordinal_runs,
    passage_declines,
)

from .topic_gate import (
    _has_list_identity,
    _topic_gate,
)



def _completeness(items: list[str], declared_count: int | None,
                  markers: str = "", marker_count: int | None = None
                  ) -> str:
    """§1.5 (Phase 7 — the >=3 floor is GONE): complete iff
    the items match the shape's own count anchor — the
    declared count (any n >= 1, including 1 and 2: the
    genuine Hanafi 2-item hajj list and a declared 1-item
    list ARE complete), or the marker count for an
    ordinal/numbered run with no declared count (items ==
    markers). The floor knowingly mislabelled those genuine
    short lists; the noun-phrase parser is what now keeps
    footnote bodies and prose fragments out, so the floor is
    unnecessary.

    A bare comma-split (L4) is NEVER complete, however many
    fragments it yields. Fewer/more items than declared, or
    fewer items than markers, is partial. No items is none.

    A repeated SINGLE-WORD item means the split chopped
    prose, not a list — a genuine enumeration never lists
    the same bare word twice (the شرح مختصر الخرقي p.15
    seven-bones discussion certified complete with
    "طالب" twice). A repeated MULTI-WORD phrase is
    legitimate: the Shafi'i 18 and the Hanbali 14 in
    المسبوك both genuinely list "الطمأنينة فيه" after
    several pillars, and the unqualified rule certified
    neither.
    """
    if not items:
        return "none"
    seen: set[str] = set()
    for item in items:
        if len(item.split()) == 1:
            if item in seen:
                return "partial"
            seen.add(item)
    if markers == "L4":
        return "partial"
    if declared_count is not None:
        return "complete" if len(items) == declared_count else "partial"
    if markers in ("L1", "L2") and marker_count is not None:
        return "complete" if len(items) == marker_count else "partial"
    return "complete"



def detect_enumerations(text: str, *, topic: str) -> list[Enumeration]:
    """All enumerations in `text` that pass the topic-head gate
    (§1.3). A declining passage (L5) returns a single
    declines-only enumeration — it holds no list and can never
    satisfy coverage. Overlapping detections of the same list
    (an L3 count attached to its L1/L2 sequence, an L4 colon
    inside an L1 run) collapse to the strongest shape."""
    # Detection runs on the FOOTNOTE-BLANKED normalised text
    # (citation spans blanked, offsets preserved — see
    # detection._blank_footnote_regions), never on a
    # word-matched "هامش" check.
    norm = _blank_footnote_regions(normalize_arabic(text or ""))
    if not norm:
        return []
    declines = passage_declines(text)
    candidates: list[dict] = []
    candidates.extend(_find_ordinal_runs(norm))
    candidates.extend(_find_numbered_runs(norm))
    count_lists = _find_count_lists(norm)
    # Attach a declared count to an L1/L2 sequence it precedes
    # (the دليل الطالب / Zarqashi form: the count is stated,
    # then the ordinals follow): the NEAREST declaration
    # ending within the 150-char head window before the
    # sequence's first marker. Live hardening: the old rule
    # took the FIRST declaration within 300 chars — with
    # bare numbers matching as declarations, the genuine
    # p.7440 Shafi'i 13 inherited a phantom 9 from the prose
    # "لا تسعه فتوى" 127 chars earlier, and item markers of
    # a previous list declared the next one.
    declarations = _find_count_declarations(norm)
    for cand in candidates:
        nearest = None
        for decl in declarations:
            gap = cand["first_start"] - decl["end"]
            if 0 <= gap <= 150 and (
                    nearest is None or decl["end"] > nearest["end"]):
                nearest = decl
        if nearest is not None:
            cand["declared_count"] = nearest["value"]
    candidates.extend(count_lists)
    candidates.extend(_find_colon_lists(norm))
    # Over-count trim (Stage E live hardening): when the
    # split yields MORE fragments than the source's own
    # declared number, the excess is trailing prose / a
    # quotation / the next sentence's opening — the p.366
    # wudu 4 split to 10 (verse + جمهور paragraph), the hajj
    # jumhur 4 split to 8 (the Hanafi sentence absorbed),
    # the p.813 Maliki 14 split to 17 (the 14th item's
    # "ثم..." order-chain). The first `declared` fragments
    # are the true items in every measured case; the excess
    # is dropped, never counted. (A source that genuinely
    # lists more plausible items than it declares is the
    # known opposite risk — unmeasured live; the trim
    # prefers the source's own number.)
    for cand in candidates:
        declared = cand.get("declared_count")
        if (declared is not None
                and len(cand["items"]) > declared):
            cand["items"] = cand["items"][:declared]
    # A candidate with no items is not an enumeration (the
    # old code emitted 0-item L2s from footnote-marker runs,
    # which then displaced genuine lists in the collapse).
    candidates = [cand for cand in candidates if cand["items"]]
    # Strict topic gate BEFORE the collapse (Stage E): a
    # gate-failing candidate must never displace a
    # gate-passing list that overlaps it (a وضوء L4 whose
    # span covers the prayer list that follows it).
    gated = [cand for cand in candidates
             if _topic_gate(norm, cand["first_start"], topic)]
    # Passage context (Stage F): when a strict-passing
    # enumeration in the SAME passage already established the
    # topic, a sibling list whose head names the topic's
    # enumeration noun and passes every hard reject inherits
    # the topic instead of being dropped for not re-naming it
    # (the p.36 Maliki 14 — "وعند المالكية: الفرائض: أربعة
    # عشر فرضًا:" — the topic "أركان الصلاة" is named once,
    # by the passage's Shafi'i list and its opening, not once
    # per school list). No chaining: context comes only from
    # strict-passing enums, never from another relaxed one.
    if gated:
        gated_ids = {id(c) for c in gated}
        for cand in candidates:
            if id(cand) in gated_ids:
                continue
            if _topic_gate(norm, cand["first_start"], topic,
                           allow_inherit=True) \
                    and _has_list_identity(cand):
                gated.append(cand)
    candidates = gated
    # Collapse overlaps: shape priority first (an L1 ordinal
    # run beats an L4 colon list that merely contains its
    # opening colon — "أركان الصلاة: الأول: ..." is L1, not
    # L4), then earliest start. Two non-overlapping lists in
    # one passage both survive.
    _SHAPE_ORDER = {"L1": 0, "L2": 1, "L3": 2, "L4": 3}
    candidates.sort(key=lambda c: (
        _SHAPE_ORDER[c["markers"]], c["first_start"]))
    kept: list[dict] = []
    for cand in candidates:
        overlap = False
        for other in kept:
            if (cand["first_start"] < other["last_item_end"]
                    and other["first_start"] < cand["last_item_end"]):
                overlap = True
                break
        if not overlap:
            kept.append(cand)
    out: list[Enumeration] = []
    for cand in kept:
        out.append(Enumeration(
            items=list(cand["items"]),
            declared_count=cand.get("declared_count"),
            markers=cand["markers"],
            head=cand["head"],
            completeness=_completeness(
                cand["items"], cand.get("declared_count"),
                cand["markers"], cand.get("marker_count")),
            declines=declines,
            last_item_end=cand["last_item_end"],
            head_start=cand["head_start"],
            head_end=cand["first_start"],
        ))
    if declines:
        # A declining passage never yields a usable list: any
        # shape found above is marked declining, and a passage
        # with no shape at all still reports the decline so
        # callers can say the source declined instead of
        # inventing the list.
        for enum in out:
            enum.declines = True
        if not out:
            out.append(Enumeration(
                markers="", head=norm[:150], declines=True))
    return out



def ends_mid_list(enum: Enumeration, text: str) -> bool:
    """True when the passage ends mid-enumeration (§1.5): the
    last detected item's discussion is still open when the
    text runs out. Footnote material after the last item does
    NOT close the list (Stage E, rule 5): the موسوعة p.246
    cut ends "...، والمشهور من مذهب _________ (^1) بدائع
    الصنائع (1/ 114). (^2) انظر: تبيين الحقائق (1/ 103)." —
    116 chars past the last item, over the old fixed 20-char
    threshold, and the footnote bodies carry periods that
    read as sentence ends. So the tail is judged AFTER
    stripping footnote spans: an unterminated remainder is a
    cut; a remainder holding a complete sentence is finished;
    a tail of footnotes only is a cut iff the item's own
    sentence was still open (a comma/semicolon boundary, not
    a period). A text ending exactly at the last item is a
    cut iff it ends with no terminator."""
    if not enum.items or enum.last_item_end < 0:
        return False
    norm = normalize_arabic(text or "")
    stripped = norm.rstrip()
    if not stripped:
        return False
    tail = stripped[enum.last_item_end:]
    if not tail.strip():
        return stripped[-1] not in _TERMINATORS
    scrubbed = _blank_footnote_regions(tail, require_citation=False)
    rest = scrubbed.strip(" \t\n,;،؛")
    if not rest:
        boundary = stripped[
            enum.last_item_end:enum.last_item_end + 1]
        return boundary in ",;،؛"
    return not any(ch in rest for ch in _TERMINATORS)



def list_score(text: str, topic: str, *, facet: str | None = None,
               facet_variants: dict[str, tuple[str, ...]] | None = None,
               retrieved_by_facet: str | None = None) -> float:
    """The §5.5 ranking signal for one passage (0..1):

    * 1.0 — complete enumeration attributed to the facet
      (A1/A2), or, in the global pool, a complete enumeration
      whose head matches the topic.
    * 0.7 — complete enumeration, unattributed (A0) or
      provisional (A3).
    * 0.4 — partial enumeration (topic-matching head).
    * 0.0 — no enumeration, or an enumeration failing the
      topic-head gate (p.92 scores 0.0 — its list is real but
      off-topic), or a declining passage.

    The topic-head gate (§1.3) is a precondition for any
    non-zero score, so a hajj-pillars list can never be
    boosted into a prayer answer.
    """
    enums = detect_enumerations(text, topic=topic)
    if not enums:
        return 0.0
    facet_names = [facet] if facet else []
    best = 0.0
    for enum in enums:
        if enum.declines:
            continue
        attribute_enumeration(
            enum, facet_names=facet_names,
            retrieved_by_facet=retrieved_by_facet,
            facet_variants=facet_variants, passage_text=text)
        if enum.completeness == "complete":
            if facet is None:
                best = max(best, 1.0)
            elif enum.facet == facet and enum.attribution == "confirmed":
                best = max(best, 1.0)
            else:
                best = max(best, 0.7)
        elif enum.completeness == "partial":
            best = max(best, 0.4)
    return best
