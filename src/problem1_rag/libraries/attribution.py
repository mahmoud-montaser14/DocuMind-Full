"""Live Multi-Library Arabic RAG — list attribution.

Split out of ``lists.py`` (Phase 4 refactor, 2026-12-10). Facet-variant derivation and A1/A2/A3 attribution of a detected enumeration (``variants_for_facet``,
``attributed_facets``, ``attribute_enumeration``). Moved whole, no behavior change.
"""

from __future__ import annotations

import re
from .normalize import (
    normalize_arabic,
    normalize_words,
)

from .detection import (
    Enumeration,
    _POSITION_MARKERS,
    _QUOTED_BOOK_RE,
)



# -- attribution (§1.2) -----------------------------------------------------

def variants_for_facet(name: str) -> tuple[str, ...]:
    """Generic spelling variants for a facet name: the name
    itself, without the leading ال, and the singular -ي form
    for ة/ه-final plurals ("المالكيه" -> "مالكي"، "الحنابله"
    -> "حنبلي"). The closed madhhab set carries its own
    explicit table in facets.py (الأحناف -> حنفي is not
    derivable from the name alone); this derivation is the
    fallback for named groups the question itself supplies."""
    norm = normalize_arabic(name or "")
    if not norm:
        return ()
    variants = [norm]
    if norm.startswith("ال"):
        variants.append(norm[2:])
    if norm.endswith("ه") and len(norm) > 2:
        variants.append(norm[:-1] + "ي")
    if norm.endswith("يه"):
        variants.append(norm[:-2] + "ي")
    return tuple(dict.fromkeys(variants))



def _attribution_regex(variants: tuple[str, ...]) -> tuple[re.Pattern, re.Pattern, re.Pattern]:
    """(marker+facet, facet+marker, bare-variant) regexes over
    normalised text — the rag.py position machinery,
    generalised to arbitrary facet variants."""
    alt = "|".join(sorted(
        {normalize_arabic(v) for v in variants if v}, key=len,
        reverse=True))
    marker_first = re.compile(
        r"(?:%s)\s+((?:ال)?(?:%s)(?:\s+و(?:ال)?(?:%s))*)"
        % ("|".join(_POSITION_MARKERS), alt, alt))
    facet_first = re.compile(
        r"((?:ال)?(?:%s))\s+(?:قال|يقول|يري|ذهب|اشترط|يشترط|"
        r"يشترطون|يرون|قالوا)" % alt)
    bare = re.compile(r"(?:ال)?(%s)" % alt)
    return marker_first, facet_first, bare



def attributed_facets(text: str, facet_variants: dict[str, tuple[str, ...]]
                      ) -> list[str]:
    """Facets that `text` attributes a POSITION to (A1 shapes
    only): "عند <facet>" / "قال <facet>" / "<facet> يقول..." —
    never a bare collective mention. Canonical order is the
    dict's insertion order. This is the generic form of
    rag.py's `covered_madhhabs_by_position`."""
    norm = normalize_arabic(text or "")
    found: set[str] = set()
    # ONE combined regex over every facet's variants — the
    # per-name loop could not see a chain: in "عند الحنابلة
    # والمالكية" the Maliki regex needs a marker immediately
    # before "المالكية", but the marker sits before the FIRST
    # school, so the second school was invisible and the
    # chain read as a single attribution.
    variant_to_name: dict[str, str] = {}
    for name, variants in facet_variants.items():
        for v in variants or ():
            key = normalize_arabic(v)
            variant_to_name[key] = name
            if key.startswith("ال"):
                # `bare` captures the variant WITHOUT ال.
                variant_to_name[key[2:]] = name
    if not variant_to_name:
        return []
    marker_first, facet_first, bare = _attribution_regex(
        tuple(variant_to_name))
    for match in marker_first.finditer(norm):
        for tok in bare.findall(match.group(1)):
            if tok in variant_to_name:
                found.add(variant_to_name[tok])
    for match in facet_first.finditer(norm):
        tok = bare.match(match.group(1))
        if tok and tok.group(1) in variant_to_name:
            found.add(variant_to_name[tok.group(1)])
    return [name for name in facet_variants if name in found]



def attribute_enumeration(enum: Enumeration, *, facet_names: list[str],
                          retrieved_by_facet: str | None = None,
                          facet_variants: dict[str, tuple[str, ...]] | None = None,
                          passage_text: str | None = None) -> Enumeration:
    """Apply A1/A2/A3/A0 to `enum` (first match wins). `facet_names`
    are the decomposed facets, never hardcoded; `facet_variants`
    supplies explicit spelling variants per facet (the madhhab
    table lives in facets.py) and falls back to
    `variants_for_facet` when absent. `passage_text` is the full
    passage the enum came from — A1 looks in the list's OWN HEAD
    inside it (Stage E, rule 3: the old 300-char lookback before
    the head let any "عند <school>" in the surrounding prose
    confirm a bogus list); when omitted, only the enum head is
    searched. Returns the same enum, mutated.

    A3 (provisional) satisfies coverage per the design's
    recommended default (D4 — needs Mahmoud's confirmation):
    the enum is attributed to the facet whose own search
    returned it, marked provisional, and only when the passage
    attributes the list to NO different facet.
    """
    if enum.declines or not enum.items:
        enum.attribution = "none"
        enum.facet = None
        return enum
    variants = dict(facet_variants or {})
    for name in facet_names:
        variants.setdefault(name, variants_for_facet(name))
    # The attribution window: the list's OWN HEAD only — NEVER
    # the list items, and NEVER the 300 chars before the head.
    # A school named inside one item ("النية ركن عند المالكية")
    # is a per-item note, not an attribution of the whole list
    # (the موسوعة list is A0, not A1-Maliki) — and a school
    # named anywhere in the preceding prose ("عند المالكية"
    # three sentences before a hadith narration) is not an
    # attribution of this enumeration either (Stage E, rule 3).
    if passage_text and enum.head_start >= 0 and enum.head_end >= 0:
        norm_passage = normalize_arabic(passage_text)
        window = norm_passage[enum.head_start:enum.head_end]
    else:
        window = normalize_arabic(enum.head)
    # Sentence bound (rule 3): a school named in a PREVIOUS
    # sentence does not govern this enumeration — the window
    # starts after the last sentence terminator inside it
    # (".!؟…" only: "؛" separates clauses inside one
    # sentence). Without this, "والمعتمد عند المالكية أن
    # النية ركن." (a finished sentence about النية) confirmed
    # the consensus list that follows it (الزحيلي p.815).
    cut = max((window.rfind(ch) for ch in ".!؟…"), default=-1)
    if cut >= 0:
        window = window[cut + 1:]
    # L7 — a "قال في <book>:" between the attribution and the
    # head hands the list to the QUOTED book, never to the
    # quoting passage.
    quoted = _QUOTED_BOOK_RE.search(window)
    if quoted:
        enum.attribution = "quoted"
        enum.facet = None
        enum.quoted_source = quoted.group(0).strip()
        return enum
    # A1 — explicit in-passage attribution.
    attributed = attributed_facets(window, variants)
    if attributed:
        enum.attribution = "confirmed"
        # Prefer the facet being evaluated (facet_names): a
        # list attributed to several schools ("عند الشافعية
        # والأحناف...") covers EACH of them — the
        # first-attributed default would hand it to one
        # school only and the other facets would read as
        # uncovered although the list names them.
        enum.facet = next(
            (name for name in facet_names if name in attributed),
            attributed[0])
        return enum
    # A2 — the list head itself names the facet. The head
    # here is the ATTRIBUTION WINDOW (the list's own head),
    # not the full head string: for an L3 the head string
    # carries a 150-char lookback the window excludes (see
    # _find_count_lists), so a school named in the preceding
    # sentence must not confirm the list. Without passage
    # text the window falls back to the head string (the
    # callers that matter all pass the passage).
    head_words = set(normalize_words(window))
    for name in facet_names:
        if set(normalize_words(name)) & head_words or \
                any(normalize_arabic(v) in window
                    for v in variants.get(name, ())):
            enum.attribution = "confirmed"
            enum.facet = name
            return enum
    # A3 — provisional, from facet-query provenance.
    if retrieved_by_facet:
        other = [name for name in attributed
                 if name != retrieved_by_facet]
        if not other:
            enum.attribution = "provisional"
            enum.facet = retrieved_by_facet
            return enum
    enum.attribution = "none"
    enum.facet = None
    return enum
