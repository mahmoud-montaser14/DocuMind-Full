"""Live Multi-Library Arabic RAG — list (enumeration) detection
(radical redesign 2026-12-09, design §1).

General for ANY "list per X" question (pillars per school,
conditions of a sale, nullifiers of ablution, ...). Nothing here
names a madhhab, a topic, or a book. Detection runs on normalised
text (``normalize_arabic`` / ``normalize_words``) but the evidence
keeps the provider's verbatim wording — the detected items are
used only for counting, completeness and coverage decisions,
never displayed as quotations.

Shapes (§1.1), all gated on the list head matching the search
topic (§1.3):

* **L1 — ordinal sequence:** >=3 sequential ordinal markers
  (الأول، الثاني، ... / أولها، ثانيها، ... / أحدها، ثانيها، ...
  / الأولى، الثانية، ...) in ascending order, inline or
  line-based. A run may start at any ordinal (a continuation
  page starts at السابع), so "sequential" means each next
  marker is the previous + 1.
* **L2 — numbered sequence:** >=2 numbered markers (1. / ١- /
  ١. ...) in ascending order. A digit in parentheses "(١)" or
  brackets "[1]" is a FOOTNOTE / citation reference, never a
  marker.
* **L3 — count declaration + items:** a count phrase ("أربعة
  عشر"، "عدها ثمانية"، "أركانها ستة") followed within 200 chars
  by "وهي:" / "فهي:" / ":" and >=2 items, or followed by an
  L1/L2 sequence (the declared count is then attached to it).
* **L4 — headed colon list without a count:** list head + ":"
  + >=3 comma-separated items, each a noun phrase (Phase 7:
  the NP test, not a word-count cap, is what keeps prose
  out), so ordinary prose never matches. An L4 is
  NEVER complete (Stage E, strict rule 1): a bare comma-split
  with no declared count and no ordinal/numbered markers is
  at most partial — it is the shape every prose false positive
  took (a hadith narration, a fatwa, a verse chopped at its
  commas). Only an ordinal/numbered run (L1/L2) or a
  declared-count list (L3, or an L1/L2 with an attached
  count) can be complete, and a declared-count list only
  when the split lands EXACTLY on the declared number
  (rule 4: "أربع عشرة فريضة" must yield 14 items).

Attribution (§1.2), first match wins: A1 explicit in-passage
("عند <facet>"، "قال <facet>"، "مذهب <facet>"، "<facet>
يقولون/يشترطون") — position patterns generalised from rag.py's
``_POSITION_MARKERS`` / ``_VARIANT_TO_MADHHAB`` machinery, here
over arbitrary facet names. A1 is searched in the list's OWN
HEAD only (Stage E, rule 3): the old 300-char lookback before
the head let any "عند <school>" in the surrounding prose
confirm a bogus list. A2 list-head attribution ("فرائض
الصلاة عند المالكية: ..."); A3 provisional (the passage holds
an enumeration, was returned by facet F's own search, and names
no *different* facet); A0 unattributed.

Exclusions (§1.4): L5 declining sources ("يحتاج إلى بحث لا
يتسع"، "فليرجع إلى كتب"، "لا يتسع مجال الفتوى") can never
satisfy coverage, even with a number in the text; L6 counts
without items are not enumerations; L7 a list inside a
quotation of another book keeps the *quoted* book's
attribution, never the quoting passage's.

Completeness (§1.5, Phase 7 — the >=3 floor is gone):
complete iff the items match the shape's own count anchor —
the declared count (any n >= 1, including a genuine 1- or
2-item list) or the marker count for an ordinal/numbered run
with no declared count. A bare comma-split (L4) is never
complete; fewer/more items than the anchor is partial. No
items is none. The floor is unnecessary now that the
noun-phrase parser — not a length cap — is what keeps
footnote bodies and prose fragments out.

Pure functions, no I/O, no LLM — fully unit-testable, including
on unlisted forms.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .arabic_numbers import ARABIC_NUMBER_WORDS
from .normalize import (
    normalize_arabic, normalize_tokens, normalize_words,
)

from .detection import (
    Enumeration,
    _CHAIN_BREAK_WORDS,
    _COUNT_NOUNS,
    _COUNT_NOUN_ALT,
    _COUNT_NOUN_STEMS,
    _CITATION_RE,
    _DECLINE_PATTERNS,
    _DETACHED_PRONOUNS,
    _ENUM_NOUN_GROUPS,
    _ENUM_NOUN_GROUP_FORMS,
    _FILLER,
    _FOOTNOTE_MARK_RE,
    _FOOTNOTE_SPAN_RE,
    _LIST_MARKER_RE,
    _MAX_LIST_NUMBER,
    _NUMBERED_RE,
    _NUMBER_SINGLE_ALTS,
    _NUMBER_WORDS,
    _NUMBER_WORD_ALTS,
    _ORDINALS,
    _POSITION_MARKERS,
    _PREPOSITIONS,
    _PRONOUN_STEMS,
    _QUOTED_BOOK_RE,
    _REL_PRONOUN_WORDS,
    _SENTENCE_PARTICLES,
    _SPAN_RES,
    _SUBTYPE_NON_NOUNS,
    _TERMINATORS,
    _TOPIC_SCAFFOLD_WORDS,
    _VERB_TEST_NOUNS,
    _bare_stem,
    _blank_footnote_regions,
    _clean_item,
    _count_noun_bare,
    _enum_noun_group,
    _find_colon_lists,
    _find_count_declarations,
    _find_count_lists,
    _find_numbered_runs,
    _find_ordinal_runs,
    _first_clause_item,
    _group_forms,
    _is_noun_phrase,
    _is_verb_form,
    _leading_noun_phrase,
    _numbered_run_to_enum,
    _ordinal_at,
    _ordinal_run_to_enum,
    _parallel_split,
    _parse_count_value,
    _refine_items,
    _sentence_chain_runs,
    _split_items,
    _split_sentences,
    _strip_spans,
    _word_tokens,
    passage_declines,
)

from .topic_gate import (
    _expand_variants,
    _has_list_identity,
    _has_subtype,
    _introducing_context,
    _is_differences_list,
    _runs_decide,
    _topic_chain,
    _topic_gate,
)

from .scoring import (
    _completeness,
    detect_enumerations,
    ends_mid_list,
    list_score,
)

from .attribution import (
    _attribution_regex,
    attribute_enumeration,
    attributed_facets,
    variants_for_facet,
)
