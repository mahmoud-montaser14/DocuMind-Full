"""Live Multi-Library Arabic RAG — facet grouping.

Split out of ``facets.py`` (Phase 4 refactor, 2026-12-10). Madhhab/grouping detection: the closed canonical school tables, ``asks_all_madhhabs`` / ``covered_madhhabs*``, ``Decomposition`` / ``detect_grouping`` and the facet search-query builders. Moved whole, no behavior change.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from .lists import (
    _COUNT_NOUNS,
    attributed_facets,
)
from .normalize import (
    normalize_arabic,
    normalize_words,
)
from .lists import _TOPIC_SCAFFOLD_WORDS as _FACET_CUE_WORDS




logger = logging.getLogger("problem1_rag.libraries.facets")


# -- the closed canonical set of Sunni madhhabs ---------------------------
# Not a topic list: these exist only so a "كل مذهب" question can
# be checked for completeness against the evidence, for ANY
# topic (pillars, conditions, zakat, ...). No question topic is
# hardcoded here.
_MADHHAB_NAMES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("الشافعية", ("شافعي", "الشافعي", "الشافعية")),
    ("الأحناف", ("حنفي", "الحنفي", "الأحناف", "الحنفية")),
    ("المالكية", ("مالكي", "المالكي", "المالكية")),
    ("الحنابلة", ("حنبلي", "الحنبلي", "الحنابلة")),
)

_MADHHAB_VARIANTS: dict[str, tuple[str, ...]] = {
    name: variants for name, variants in _MADHHAB_NAMES}

# Normalised spelling variants for position attribution
# (rag.py's _VARIANT_TO_MADHHAB, moved here): longest first so
# «الشافعيه» matches whole, never as «شافعي» + a stray ه.
# Note the Hanbali plural is «حنابله» (with alef) — the
# Stage C bug 2b was the misspelling «حنبله».
_MADHHAB_NORM_VARIANTS: dict[str, tuple[str, ...]] = {
    "الشافعية": ("شافعيه", "شافعي"),
    "الأحناف": ("حنفيه", "احناف", "حنفي"),
    "المالكية": ("مالكيه", "مالكي"),
    "الحنابلة": ("حنابله", "حنبلي"),
}



def asks_all_madhhabs(question: str) -> bool:
    """True when the question asks for every madhhab — a
    universality cue (كل / جميع + مذهب / المذاهب), not a
    topic. Any question carrying the cue gets the coverage
    check, whatever its subject. Cue words are matched on
    punctuation-free tokens (`normalize_words`): the live
    failure was a question ending in ؟, where
    `normalize_arabic(...).split()` produced the token
    "مذهب?" and the cue never fired."""
    words = set(normalize_words(question or ""))
    universal = bool(words & {"كل", "جميع"})
    schools = bool(words & {"مذهب", "مذاهب", "المذهب", "المذاهب"})
    return (universal and schools) or (
        "المذاهب الاربعه" in normalize_arabic(question or ""))



def covered_madhhabs(evidence_text: str) -> list[str]:
    """Which of the four madhhabs the evidence text actually
    names (normalised matching, so الشافعية/الشافعي/شافعي all
    count). Order is the canonical order above. Name-mention
    only — it never drives a trigger any more (§3.1)."""
    norm = normalize_arabic(evidence_text or "")
    covered = []
    for name, variants in _MADHHAB_NAMES:
        if any(normalize_arabic(v) in norm for v in variants):
            covered.append(name)
    return covered



def covered_madhhabs_by_position(evidence_text: str) -> list[str]:
    """Which of the four madhhabs the evidence actually
    attributes a position to — «عند الشافعية»، «قال الشافعي»،
    «مذهب الأحناف»، «الشافعية يشترطون» — never for a bare
    collective mention. Kept, but DEMOTED (§3.1): it feeds
    only the coverage note's "mentioned" state. It no longer
    drives any trigger — a position is not a list."""
    return attributed_facets(
        evidence_text or "", _MADHHAB_NORM_VARIANTS)



# Universality scaffolding — shared with lists.py (the
# detection gate strips the same words from the topic before
# picking its most specific token).


# Normalised spellings of the four schools, for facet-query
# building: a school name in the topic is grouping scope, not
# subject matter — the facet itself («عند المالكية») supplies
# it, so it is stripped from the query core like the other
# scaffold words. Built from the closed table, never listed
# by hand.
_MADHHAB_NORM_WORDS: frozenset[str] = frozenset(
    normalize_arabic(v)
    for _, variants in _MADHHAB_NAMES for v in variants)


def _is_school_word(word: str) -> bool:
    """True when `word` names one of the four schools — the
    normalised variant, or the variant with the conjunction
    attached («والمالكي»)."""
    base = word[1:] if word.startswith("و") and len(word) > 1 else word
    return base in _MADHHAB_NORM_WORDS


def facet_search_query(question: str, missing: list[str]) -> str:
    """Supplementary search query for the missing facets: the
    TOPIC CORE (the search topic minus the universality
    scaffolding) + «عند» + the facet names. The «عند» form is
    what the providers answer with list-bearing passages
    (verified live 2026-12-09: «اركان الصلاه عند المالكيه
    الحنابله» surfaces موسوعة أحكام الصلوات الخمس p.246, the
    p.92 Maliki/Hanbali fatwa and الزحيلي p.771 in the top 4
    — while the full topic + bare school names returned only
    passing mentions and off-topic fatwas). The query is built
    from the topic itself + the facets — no topic is hardcoded.
    A topic that is nothing but scaffolding falls back to the
    full topic."""
    # School names in the topic are stripped from the core too
    # (stage F8): the facet supplies the school scope, so a
    # topic like «اركان الصلاه في الحنبلي والمالكي» must not
    # become «... في الحنبلي والمالكي عند المالكيه» — the
    # doubled scope returns comparative fatwas instead of the
    # canonical lists (verified live 2026-12-10: the same
    # «اركان الصلاه عند المالكيه» query surfaces المسبوك p.36
    # with all four lists). «عند» itself is stripped as well:
    # it is the facet marker the query appends, so a topic
    # that already carries it («... عند المالكيه») would
    # otherwise double it («عند عند الحنابله»).
    core = [w for w in normalize_words(question or "")
            if w not in _FACET_CUE_WORDS and w != "عند"
            and not _is_school_word(w)]
    base = " ".join(core) if core else (question or "").strip()
    return f"{base} عند {' '.join(missing)}"



# -- decomposition (§2.1) ---------------------------------------------------

@dataclass
class Decomposition:
    """The question, decomposed before any search. `group_kind`
    is "madhhab" / "named" / "implied" / "none"; `facets` the
    facet names (a single None facet = no grouping: the
    pipeline collapses exactly to base behaviour)."""

    group_kind: str
    facets: list[str | None]

    def to_dict(self) -> dict:
        return {"group_kind": self.group_kind,
                "facets": [f for f in self.facets if f is not None]}



_NAMED_GROUP_RES = (
    # "عند الشافعية والمالكية" / "عند ابن تيمية وابن القيم"
    re.compile(r"عند\s+((?:ال)?[\w]+(?:\s+و(?:ال)?[\w]+)*)"),
    # "بين الشافعية والمالكية"
    re.compile(r"بين\s+((?:ال)?[\w]+(?:\s+و(?:ال)?[\w]+)*)"),
)

_GROUP_WORDS = frozenset({
    "قارن", "اقوال", "اراء", "الفقهاء", "العلماء", "مواقف",
    "الخلاف", "اختلاف"})

_MAX_FACETS = 4



def _named_groups(question: str) -> list[str]:
    """Groups the question names itself, after عند / بين:
    each 1–3-word noun phrase, split on و. The madhhab cue
    and the bare-topic cases never reach here (the caller
    checks them first). A phrase that is only scaffolding
    ("عند الفقهاء") is not a group — it names no school or
    scholar."""
    norm = normalize_arabic(question or "")
    found: list[str] = []
    for pattern in _NAMED_GROUP_RES:
        for match in pattern.finditer(norm):
            chunk = match.group(1)
            # The conjunction is ATTACHED in Arabic ("الشافعية
            # والمالكية", not "الشافعية و المالكية"), so split
            # before an attached و and strip it — splitting on
            # a standalone " و " never fires and the whole
            # chain reads as one group.
            for part in re.split(r"\s+(?=و[\w])", chunk):
                part = re.sub(r"^و(?=[\w])", "", part.strip())
                if not part or len(part.split()) > 3:
                    continue
                words = set(part.split())
                # Generic words name no group: "عند الفقهاء" /
                # "بين أقوال العلماء" is not a facet. Compared
                # on the BARE forms (a leading ال is stripped:
                # "الأركان" is the same word as "أركان" for
                # this check), so both spellings are excluded.
                # Stage E: enumeration/count nouns are generic
                # too — a facet name must be a school/grouping,
                # never the topic word itself: "قارن بين أركان
                # الصلاة عند المالكية والحنابلة" captured
                # "أركان" as a facet from the "بين" phrase,
                # because the regex takes the first word after
                # بين. The count nouns (``lists._COUNT_NOUNS``)
                # name the subject, never a group — "أركان" /
                # "شروط" / "فرائض" / "واجبات" / "سنن" /
                # "نواقض" / "أحكام" / "مسائل" / "أقوال" /
                # "بنود" and their singulars are all excluded.
                bare = {w[2:] if w.startswith("ال") else w
                        for w in words}
                if bare <= {"الفقهاء", "العلماء", "المذاهب",
                            "الائمه", "الاقوال", "الاراء",
                            "فقهاء", "علماء", "مذاهب", "ائمه",
                            "اقوال", "اراء", "احكام", "مسائل"} \
                        | set(_COUNT_NOUNS):
                    continue
                if part not in found:
                    found.append(part)
    return found[:_MAX_FACETS]



def _named_madhhabs(question: str) -> list[str]:
    """Canonical schools the question itself names — in ANY
    construction, not just «بين/عند»: «في المذهب الحنبلي
    والمالكي»، «حسب المذهب المالكي»، «عند الحنابلة». The
    closed four-school set, in canonical order, returned in
    the NORMALISED form ``_named_groups`` uses (ة -> ه) so
    the facet machinery sees one convention. Naming a school
    is an explicit user signal, never an invention: the
    per-facet searches then run for exactly those schools.
    A question that names no school returns []."""
    norm = normalize_arabic(question or "")
    found = []
    for name, variants in _MADHHAB_NAMES:
        if any(normalize_arabic(v) in norm for v in variants):
            found.append(normalize_arabic(name))
    return found


def detect_grouping(question: str, *, expand_queries_fn=None,
                    chat=None, chat_available: bool | None = None,
                    ) -> Decomposition:
    """Decompose `question` into facets (§2.1), before any
    search:

    * Madhhab case — deterministic, no LLM: the universality
      cue (كل / جميع + مذهب / المذاهب, or "المذاهب الأربعة")
      gives exactly the four canonical schools.
    * Named schools — from the question text itself, in ANY
      construction («في المذهب الحنبلي والمالكي»، «عند
      الحنابلة»): the closed four-school set.
    * Named groups — from the question text itself ("عند
      الشافعية والمالكية"، "بين ابن تيمية وابن القيم").
    * Implied groups ("قارن بين أقوال العلماء"، "ما هي أقوال
      الفقهاء") — ONE bounded LLM call reusing the research
      expansion; a proposed facet must share a token with the
      question and name a group after عند; failure degrades to
      no facets.
    * No grouping — a single None facet: the pipeline
      collapses to base behaviour with zero extra cost.
      Decomposition must never *invent* facets for a plain
      question.
    """
    if asks_all_madhhabs(question):
        return Decomposition(
            group_kind="madhhab",
            facets=[name for name, _ in _MADHHAB_NAMES])
    named_schools = _named_madhhabs(question)
    if named_schools:
        return Decomposition(group_kind="named",
                             facets=named_schools)
    named = _named_groups(question)
    if named:
        return Decomposition(group_kind="named", facets=named)
    words = set(normalize_words(question or ""))
    if words & _GROUP_WORDS and expand_queries_fn is not None:
        # Implied groups: ask the bounded expansion for
        # alternative phrasings, and keep only the ones that
        # name a group after عند. Most proposals name no group
        # — that is the honest outcome, and the pipeline
        # collapses to base behaviour.
        try:
            from .topic import extract_search_topic
            topic = extract_search_topic(question)
            proposals = expand_queries_fn(
                topic, max_queries=6, chat=chat,
                chat_available=chat_available)
        except Exception:  # noqa: BLE001 - degrade to no facets
            proposals = []
        implied: list[str] = []
        for proposal in proposals or []:
            for group in _named_groups(proposal):
                if group not in implied:
                    implied.append(group)
        if implied:
            return Decomposition(group_kind="implied",
                                 facets=implied[:_MAX_FACETS])
    return Decomposition(group_kind="none", facets=[None])



def facet_search_queries(search_topic: str,
                         facets: list[str | None]) -> list[str]:
    """One query per facet (§2.2): the "عند" form
    (topic + "عند" + facet). The base topic search runs
    alongside them in the same batch; the caller caps the
    total at the §2.5 budget."""
    return [facet_search_query(search_topic, [facet])
            for facet in facets if facet is not None]
