"""Live Multi-Library Arabic RAG — enumeration shape detection.

Split out of ``lists.py`` (Phase 4 refactor, 2026-12-10) into flat ``libraries/`` modules. L1–L4 finders, item splitting/refinement, and the data tables (number words, count nouns, ordinals, decline/difference markers, footnote patterns). Moved whole, no behavior change — the Stage E/F guards move together with the finders that use them, in original order.

Phase 7 (2026-12-10) — ONE principle replaces the accrued
guard library: an enumeration is a sequence of noun-phrase
items introduced by a sentence naming the topic chain. A
fragment is an item iff it parses as a noun phrase
(``_is_noun_phrase``); a sentence is an introducer iff its
count-noun runs name the topic chain (``topic_gate``). The
deleted guards — ``_PROSE_OPENERS``, ``_REL_PRONOUNS``,
``_REFINE_PREPS``, the 8/15-word caps, the "هامش" word check,
the last-sentence re-check, the >=3 completeness floor — all
follow from that one test. What stays is legitimate
vocabulary (the closed number system / ordinals, the four
schools, bounded lookaheads) and the layout layer (footnote
spans are blanked, never word-matched).
"""

from __future__ import annotations

import re
from dataclasses import (
    dataclass,
    field,
)
from .arabic_numbers import ARABIC_NUMBER_WORDS
from .normalize import (
    normalize_arabic,
    normalize_tokens,
)




# -- number words (normalised forms: ة -> ه, alef variants -> ا) -----
# Phase 1: one home in arabic_numbers.py, shared with the tutor
# router's quiz-count table (agent._QUIZ_COUNT_WORDS_AR).
_NUMBER_WORDS: dict[str, int] = ARABIC_NUMBER_WORDS

# Longest first, so "خمسه عشر" matches as one number, never
# "خمسه" + a stray "عشر" (the citations.py count rule).
_NUMBER_WORD_ALTS = sorted(_NUMBER_WORDS, key=len, reverse=True)

# Single-word number forms, for the filler lookahead below.
_NUMBER_SINGLE_ALTS = "|".join(sorted(
    (k for k in _NUMBER_WORDS if " " not in k),
    key=len, reverse=True))

# One filler word between a count noun and its number (or
# its qualifier): any word EXCEPT a number word or a digit.
# Without the lookahead a greedy filler swallows the first
# half of a two-word number — "أربعة عشر" matched as filler
# "أربعه" + number "عشر" = 10 (the live DALIL_293 bug: the
# Hanbali 14 read as 10, and its L1 read partial for the
# wrong count).
_FILLER = (r"(?:(?!\d)(?!(?:%s)\b)\S+\s+)"
           % _NUMBER_SINGLE_ALTS)

_COUNT_NOUNS = (
    # NORMALISED forms (alef variants -> ا, ة -> ه, ئ -> ي):
    # these are matched against normalised text (the count
    # regexes) and normalised question words (the facet
    # exclusion in facets.py), so "فرائض" must be written
    # "فرايض" and "مسائل" "مسايل" — the un-normalised
    # spellings never matched anything (Stage E fix).
    "اركان", "ركنا", "ركن", "شروط", "شرطا", "شرط",
    "فرايض", "فريضه", "فروض", "فرض", "بنود", "بندا", "بند",
    "احكام", "حكما", "حكم", "اقوال", "قولا", "قول",
    "مسايل", "مساله", "سنن", "سنه",
    "واجبات", "واجبا", "واجب", "نواقض", "ناقضا", "ناقض",
)

_COUNT_NOUN_ALT = "|".join(sorted(_COUNT_NOUNS, key=len, reverse=True))

# The dual is part of the Arabic number system: a dual count
# noun ("ركنان" / two pillars) declares its own count, 2,
# with no separate number word. The duals are DERIVED from
# the singular count nouns (stem + ان/ين; a ة becomes ت),
# not hand-listed — a closed morphological class, like
# _NUMBER_WORDS. Without this the genuine Hanafi 2-item
# hajj list ("وعند الحنفية ركنان: الوقوف بعرفة، وطواف
# الزيارة") matches no declaration in either detector, so
# the ≥3 floor's removal alone never certifies it.
_SINGULAR_COUNT_NOUNS = ("ركن", "شرط", "فرض", "بند", "حكم",
                         "قول", "واجب", "ناقض", "مساله", "سنه",
                         "فريضه")
_DUAL_COUNT_NOUNS = frozenset(
    (n[:-1] + "ت" + suf if n.endswith("ه") else n + suf)
    for n in _SINGULAR_COUNT_NOUNS for suf in ("ان", "ين"))
_DUAL_COUNT_NOUN_ALT = "|".join(
    sorted(_DUAL_COUNT_NOUNS, key=len, reverse=True))

# Universality scaffolding stripped from a search topic before
# it is used for detection / gating / facet queries: «حسب /
# وفق كل مذهب» and the «المذاهب الأربعة» marker carry the cue,
# not the subject. (facets.py reuses this set for the facet
# query form — one definition, two uses.)
_TOPIC_SCAFFOLD_WORDS = frozenset({
    "حسب", "وفق", "كل", "جميع", "مذهب", "مذاهب",
    "المذهب", "المذاهب", "الاربعه"})



# Stemmed count-noun forms (the stemmer is lossy: "بنود" ->
# "نود"، "مسائل" -> "مسايل"), computed, never hand-listed.
_COUNT_NOUN_STEMS: frozenset[str] = frozenset(
    tok for noun in _COUNT_NOUNS for tok in normalize_tokens(noun))


# Enumeration-noun groups (Stage E live hardening, rule 2):
# the head must name WHAT is enumerated, not just the domain.
# Each group is one concept's morphological family (singular /
# plural / dual) in NORMALISED word forms. The single semantic
# group is pillars: a school calls them أركان, another فرائض,
# a third فروض — the Maliki "فرائض الصلاة أربع عشرة" IS the
# pillars list for the "أركان الصلاة" topic. Every other group
# is one noun's own forms: a سنن list is not an أركان list, a
# شروط list is not a فرائض list. Stems are computed (members
# plus their ها-suffixed forms — the stemmer yields "ارك"
# for "اركان" but "اركان" for "اركانها", so both spellings
# must be covered), never hand-listed.
_ENUM_NOUN_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"اركان", "ركن", "ركنا", "ركنان",
               "فرايض", "فريضه", "فروض", "فرض"}),
    frozenset({"احكام", "حكم", "حكما"}),
    frozenset({"شروط", "شرط", "شرطا"}),
    frozenset({"سنن", "سنه"}),
    frozenset({"واجبات", "واجب", "واجبا"}),
    frozenset({"مسايل", "مساله"}),
    frozenset({"اقوال", "قول", "قولا"}),
    frozenset({"بنود", "بند", "بندا"}),
    frozenset({"نواقض", "ناقض", "ناقضا"}),
)



def _group_forms(group: frozenset[str]) -> frozenset[str]:
    """All spellings one enumeration-noun group can appear
    under: the members' stems plus the members themselves
    (the stemmer is lossy — "اركان" -> "ارك" but "اركانها"
    -> "اركان" — so both the stemmed and the bare forms must
    be covered)."""
    forms: set[str] = set(group)
    for word in group:
        forms.update(normalize_tokens(word))
        forms.update(normalize_tokens(word + "ها"))
    return frozenset(forms)



_ENUM_NOUN_GROUP_FORMS: tuple[frozenset[str], ...] = tuple(
    _group_forms(group) for group in _ENUM_NOUN_GROUPS)



def _enum_noun_group(stem: str) -> frozenset[str]:
    """Forms of the enumeration-noun group `stem` belongs to
    (pillars, rulings, conditions, ...); a singleton when the
    stem is in no group."""
    for forms in _ENUM_NOUN_GROUP_FORMS:
        if stem in forms:
            return forms
    return frozenset({stem})


# Words that END the topic's subject chain (Stage E, rule 2):
# prepositions / conjunctions, universality scaffolding (a
# BREAK, not a skip — "حسب المالكية" must not merge the school
# into the subject chain), and number words (raw normalised
# forms, including the parts of two-word numbers). A chain
# break is where the subject stops and a qualifier, a facet
# name, or a count begins.
_CHAIN_BREAK_WORDS: frozenset[str] = frozenset({
    "عند", "في", "من", "الي", "علي", "عن", "حول", "بين", "مع",
    "و", "او",
    *_TOPIC_SCAFFOLD_WORDS,
    *_NUMBER_WORDS, "احد", "اثنا", "اثني", "عشر",
})

# Particles that are never a governed noun: a negation /
# conditional particle after the most-specific token is a
# verb phrase, not a subtype ("صلاة الجنازة لا تصح" — the
# funeral topic's own list would otherwise be rejected
# because "لا" looks like a governed noun).
_SUBTYPE_NON_NOUNS: frozenset[str] = frozenset({
    "لا", "لم", "لن", "ما", "ليس", "ان", "قد", "سوف",
})


# Pronoun / demonstrative stems: dropped from a head run's
# governed chain (they name no subject). Most are stopwords
# the stemmer already drops; the set is the backstop.
_PRONOUN_STEMS: frozenset[str] = frozenset({
    "هي", "هو", "هم", "هن", "ها", "هما", "ذلك", "هذه", "هذا",
    "ذي", "ذو", "ذلكم", "هولاء",
})


# -- ordinals (normalised forms) ----------------------------------------
# Two-word forms (11–19) are matched on the token stream, not by
# string search, so "الحادي عشر" is one ordinal, never "الحادي"
# + a stray "عشر".

_ORDINALS: dict[str, int] = {
    "الاول": 1, "اولها": 1, "احدها": 1, "الاولي": 1, "اولاهما": 1,
    "الثاني": 2, "ثانيها": 2, "الثانيه": 2,
    "الثالث": 3, "ثالثها": 3, "الثالثه": 3,
    "الرابع": 4, "رابعها": 4, "الرابعه": 4,
    "الخامس": 5, "خامسها": 5, "الخامسه": 5,
    "السادس": 6, "سادسها": 6, "السادسه": 6,
    "السابع": 7, "سابعها": 7, "السابعه": 7,
    "الثامن": 8, "ثامنها": 8, "الثامنه": 8,
    "التاسع": 9, "تاسعها": 9, "التاسعه": 9,
    "العاشر": 10, "عاشرها": 10, "العاشره": 10,
    "الحادي عشر": 11, "الحاديه عشر": 11,
    "الثاني عشر": 12, "الثانيه عشر": 12,
    "الثالث عشر": 13, "الثالثه عشر": 13,
    "الرابع عشر": 14, "الرابعه عشر": 14,
    "الخامس عشر": 15, "الخامسه عشر": 15,
    "السادس عشر": 16, "السادسه عشر": 16,
    "السابع عشر": 17, "السابعه عشر": 17,
    "الثامن عشر": 18, "الثامنه عشر": 18,
    "التاسع عشر": 19, "التاسعه عشر": 19,
    "العشرون": 20,
}


# -- decline patterns (L5) — a passage matching one of these
# DECLINES to enumerate; it can never satisfy coverage, even if
# it contains a number ("المذاهب الأربعة"). Reference case:
# فتاوى الشبكة الإسلامية p.7375.
_DECLINE_PATTERNS = (
    "يحتاج الي بحث لا يتسع",
    "فليرجع الي كتب",
    "لا يتسع مجال الفتوي",
    "لا يتسع المجال",
    "يحتاج الي بحث",
)

# Difference lists (§1.3) are recognised by CONSTRUCTION
# in the introducing sentence — a comparison noun (فروق /
# فرق / اختلاف / خلاف) or "غير" + the topic's enumeration
# noun — see topic_gate._is_differences_list. The old word
# tuple lived here; the construction check is the general
# form of it. Reference case: p.92 ("ويمكن تلخيص معظم
# الفروق بينهما في الأقوال والأفعال في غير الأركان فيما يلي").

# Quotation of another book (L7): "قال في <book>:" between an
# attribution and the list head hands the list to the quoted
# book, never to the quoting passage.
_QUOTED_BOOK_RE = re.compile(r"قال في\s+[^:؛،]{1,60}:")


_POSITION_MARKERS = (
    "قال", "يقول", "يري", "ذهب", "عند", "مذهب", "قول", "راي",
    "اشترط", "يشترط", "يشترطون", "قالوا", "يرون", "يذهب")

_TERMINATORS = ".؛!؟…"

# Footnote references in Shamela page text: "(^١)" / "(1)" /
# "[1]" markers with their bodies up to the next sentence
# terminator ("(^1) بدائع الصنائع (1/ 114)."), plus bare
# markers. A page that ends mid-list usually ends with the
# cut item's own continuation followed by these footnotes —
# the terminators inside the footnotes must not read as "the
# list finished with a complete sentence".
_FOOTNOTE_SPAN_RE = re.compile(r"\(\^?\d+\)[^.؛!؟…]*[.؛!؟…]")

_FOOTNOTE_MARK_RE = re.compile(r"\(\^?\d+\)|\[\d+\]")



@dataclass
class Enumeration:
    """One detected enumeration in a passage.

    ``items`` are normalised-form strings (detection runs on
    normalised text); they are used for counting/completeness,
    never displayed as quotations — the evidence keeps the
    provider's verbatim text. ``head`` is the normalised text
    before the first item (the list head the topic gate saw).
    ``attribution`` is "confirmed" (A1/A2), "provisional"
    (A3), "none" (A0) or "quoted" (L7 — see ``quoted_source``).
    ``page_range`` is set by the continuation merge (§1.5),
    never by detection.
    """

    items: list[str] = field(default_factory=list)
    declared_count: int | None = None
    markers: str = ""  # "L1" | "L2" | "L3" | "L4" | ""
    head: str = ""
    attribution: str = "none"
    facet: str | None = None
    completeness: str = "none"  # "complete" | "partial" | "none"
    page_range: str | None = None
    declines: bool = False
    quoted_source: str | None = None
    # Character span (into the NORMALISED text) of the last
    # detected item — the cut-at-page-end signal (§1.5).
    last_item_end: int = -1
    # Span of the list HEAD in the normalised text: A1
    # attribution is searched HERE ONLY (Stage E, rule 3) —
    # never inside the list items, and never in the prose
    # before the head. A per-item school note ("النية ركن عند
    # المالكية" inside the موسوعة list) does not attribute
    # the whole list to that school (A0, §1.2).
    head_start: int = -1
    head_end: int = -1



def passage_declines(text: str) -> bool:
    """True when `text` matches a decline pattern (L5)."""
    norm = normalize_arabic(text or "")
    return any(pat in norm for pat in _DECLINE_PATTERNS)



def _clean_item(raw: str) -> str:
    """One list item, cleaned: leading/trailing punctuation and
    the leading conjunction و stripped, whitespace collapsed.
    Empty or over-long fragments are dropped by the caller.
    The strip set covers BOTH the Arabic marks and the ASCII
    marks normalisation maps them to (، -> ",", ؛ -> ";")."""
    item = (raw or "").strip(" \t\n:،؛,.ـ-–—()\"'«»")
    # The list-introducer "وهي"/"فهي" (\"أربعة وهي: غسل
    # الوجه...\") is stripped as a unit BEFORE the single-و
    # strip below: stripping only the و would leave \"هي
    # غسل الوجه\", which the NP test then drops —
    # the live wudu L2 lost its genuine first item that
    # way. A BARE \"هي\" (no و/ف) is still a sentence
    # pronoun and still dies by the NP test.
    item = re.sub(r"^[وف]هي(?=\s|$)", "", item).strip()
    item = re.sub(r"^و(?=[\w])", "", item).strip()
    # The NFKC expansion of the ﷺ / ﷷ honorific ligatures
    # ("صلي الله عليه وسلم" / "صلي الله عليه واله وسلم")
    # is a fixed formula, not item content — and its "صلي"
    # would trip the verb test and drop the whole item
    # ("الصلاة على النبي -ﷺ-" is a genuine item).
    item = _HONORIFIC_RE.sub("", item)
    item = re.sub(r"\s+", " ", item).strip()
    return item



# The NFKC expansion of the ﷺ / ﷷ honorific ligatures.
_HONORIFIC_RE = re.compile(
    r"صلي الله عليه(?: واله)? وسلم")


# -- noun-phrase principle (Phase 7) --------------------------------------
# One principle replaces the accrued guard library: an
# enumeration is a sequence of noun-phrase items introduced
# by a sentence naming the topic chain. A fragment is an item
# iff it parses as a noun phrase (``_is_noun_phrase``); the
# word classes below are closed GRAMMATICAL classes
# (prepositions, pronouns, particles, verb morphology), never
# topic lists.

# Standalone prepositions (normalised forms): a fragment
# OPENING with one is a prepositional phrase, never a noun
# phrase; mid-fragment they are ordinary NP qualifiers.
_PREPOSITIONS: frozenset[str] = frozenset({
    "في", "من", "الي", "علي", "عن", "بعد", "قبل", "بين",
    "لدي", "عند", "مع", "منذ", "حتي", "فيما", "حسب",
    "حول", "دون", "فوق", "تحت", "وراء",
})

# Detached pronouns / demonstratives (normalised forms): a
# fragment opening with one is a sentence, never an item;
# mid-fragment they are a copula / apposition and allowed
# ("والطواف وهو طواف الزياره" IS an item).
_DETACHED_PRONOUNS: frozenset[str] = frozenset({
    "هو", "هي", "هما", "هم", "هن", "ذلك", "هذا", "هذه",
    "ذو", "ذي", "هولاء", "اولئك",
})

# Sentence particles (normalised forms): a fragment opening
# with one is a sentence / clause, never an item; mid-fragment
# they are ordinary connectives and allowed. "يا" is the
# vocative ("يا أيها الذين آمنوا" is a sentence).
_SENTENCE_PARTICLES: frozenset[str] = frozenset({
    "قد", "ان", "اذا", "لما", "اذ", "حيث", "كما", "لكن",
    "لان", "اما", "بل", "ليس", "انما", "بينما", "سوف",
    "لم", "لن", "ما", "لا", "يا",
})

# Relative pronouns (normalised forms): a fragment CONTAINING
# one anywhere is a clause, never a noun phrase.
_REL_PRONOUN_WORDS: frozenset[str] = frozenset({
    "التي", "الذي", "الذين", "اللاتي", "اللتان", "اللذان",
    "اللتين",
})

# Noun forms the verb test would otherwise flag (normalised
# forms): masdar-shaped nouns that are ITEM HEADS in fiqh
# use — "كون المبيع مباحا" is an item, "يوم عرفه" is an
# item — and the middle-weak / present-prefix templates
# below cannot tell them from verbs. A closed morphological
# guard, not a topic list.
_VERB_TEST_NOUNS: frozenset[str] = frozenset({
    "يوم", "نور", "نفس", "تقوي",
    "كون", "صوم", "نوم", "دين", "دار", "باب", "مال",
    "حال", "عام", "نار", "سير", "موت", "بيت", "عين",
    "يمين", "يسار", "يقين", "نسيان",
    # ى-final masdars that are ALSO past-verb forms once the
    # normaliser folds ى to ي ("رمي" is both "he threw" and
    # "throwing"; "سعي" both "he strove" and "striving").
    # As item heads they are masdars ("ورمي الجمار",
    # "والسعي بين الصفا والمروة"), so the ى-template must
    # not flag them. The verb-only ى-forms ("صلي" / "روي" /
    # "قضي" / "حكي" / "دعي" / "نسي" — their masdars are
    # "صلاه" / "روايه" / "قضاء" / "حكايه" / "دعاء" /
    # "نسيان") stay verbs.
    "رمي", "سعي", "مشي", "جري", "بني", "هدي", "رضي", "بكي",
})



def _np_token(word: str) -> str:
    """A word token with edge punctuation stripped, for the
    NP test — "(١)" reads as the digit ١, "قيل:" as قيل."""
    return (word or "").strip(" \t:،؛,.ـ-–—()\"'«»[]")



def _is_verb_form(token: str) -> bool:
    """True when a normalised word form is a VERB — by
    morphology, not by a word list. Present tense: a ي/ت/ن
    prefix (أ is NOT one — it would flag أركان / أحكام /
    أقوال as verbs) with >=2 letters after it — a 3-letter
    present verb with a doubled root ("يصح" / it is valid,
    "يحل" / it is permissible, "يجب" / it is obligatory)
    is common in fiqh prose and must be caught. The one
    exception: a 3-letter word ending in ه (the normalised
    ta marbuta) is a feminine NOUN ("نيه" / intention) —
    verbs do not end in ة, and a verb + pronoun suffix is
    >=4 letters ("يفعله"), so the ه-exclusion applies only
    to 3-letter forms. Past: a 3-letter middle-weak form
    (قال / قيل / زاد / قام), a 3-letter form ending in ي
    (normalised ى: صلي / روي / قضي), or a form ending in وا
    (past plural). A token starting with ال is a definite
    noun, never a verb; a leading و/ف is a conjunction,
    stripped first.
    Known limitation, accepted: sound triliteral past verbs
    (ضرب / مسح / ذكر / أخذ) are masdar-shaped — the topic
    gate, not this test, is their backstop. The failure mode
    is partial, never false-complete."""
    t = token or ""
    # A preposition or a sentence particle is never a verb
    # — the templates below would otherwise flag them
    # ("علي" / "الي" end in ي, "بين" / "حول" / "دون" are
    # middle-weak, "لان" / "ليس" are middle-weak). Checked
    # before AND after the conjunction strip ("وراء" is one
    # word, not و + "راء").
    if t in _PREPOSITIONS or t in _SENTENCE_PARTICLES:
        return False
    if t.startswith("و") and len(t) > 1:
        t = t[1:]
    # "فيهما" / "فيها" / "فيما" (في + pronoun) is a
    # prepositional phrase, not a verb: stripping the ف
    # would leave a ي-initial form ("يهما") that the
    # present-prefix test flags.
    if t.startswith("في"):
        return False
    if t.startswith("ف") and len(t) > 1:
        t = t[1:]
    if t.startswith("في"):
        return False
    if not t or t.startswith("ال"):
        return False
    if t in _PREPOSITIONS or t in _SENTENCE_PARTICLES:
        return False
    if t in _VERB_TEST_NOUNS:
        return False
    # A ت-initial تفعيل masdar ("تسليم" / "تعليم" /
    # "تكبير" / "تسليمه") is a noun, not a present-tense
    # verb: 5+ letters with ي as the 4th letter. A 4-letter
    # ت-form with ي 4th ("تصلي" / "تقضي") stays a verb.
    if t[0] == "ت" and len(t) >= 5 and t[3] == "ي":
        return False
    if (t[0] in "يتن" and len(t) >= 3
            and not (len(t) == 3 and t.endswith("ه"))):
        return True
    # A 3-letter word ending in ه (the normalised ta
    # marbuta) is a feminine NOUN, never a verb — Arabic
    # verbs do not end in ة ("نيه" / intention, "صيه" /
    # "حيه" / "ديه" are nouns the middle-weak template
    # would otherwise flag).
    if (len(t) == 3 and t[1] in "ايو" and not t.endswith("ه")
            and t not in _COUNT_NOUNS):
        return True
    if len(t) == 3 and t.endswith("ي") and t not in _COUNT_NOUNS:
        return True
    if len(t) >= 4 and t.endswith("وا"):
        return True
    return False



def _strip_leading_conjunctions(words: list[str]) -> list[str]:
    """Strip leading conjunctions (standalone ثم, attached
    و/ف) from a word list — "والركوع" is the noun "الركوع",
    "ثم ركعتين" is the noun "ركعتين", "وثم قام" is the verb
    "قام"."""
    words = list(words)
    while words:
        head = words[0]
        if head == "ثم":
            words = words[1:]
        elif head.startswith("و") and len(head) > 1:
            words[0] = head[1:]
        elif head.startswith("ف") and len(head) > 1:
            words[0] = head[1:]
        else:
            break
    return words



def _is_noun_phrase(fragment: str) -> bool:
    """True when a fragment parses as a noun phrase: its
    first word is noun-like and no word in it is a verb, a
    relative pronoun, or a bare digit. First-word rejects:
    a detached pronoun ("هو" / "وهو"), a relative pronoun,
    a preposition ("في" / "للإمام"), a sentence particle
    ("قد" / "أما" / "إنما"), a verb, or a bare digit. A
    number WORD as first token is allowed (a quantifier:
    "سبعة أشواط"). Mid-fragment, detached pronouns are
    allowed (copula / apposition — "والطواف وهو طواف
    الزياره" IS an item) and prepositions / particles are
    ordinary qualifiers; only a relative pronoun, a verb,
    or a bare digit rejects."""
    words = [_np_token(w) for w in (fragment or "").split()]
    words = _strip_leading_conjunctions([w for w in words if w])
    if not words:
        return False
    # A count declaration restated is not an item: "أركانه
    # ثلاثة" (its pillars are three) is a statement of the
    # count, not a pillar — the p.602 phantom certified it
    # as a Hanbali Hajj pillar. The declaration grammar
    # itself is the test: when the whole fragment parses as
    # a count declaration (a count noun + a number, or a
    # bare dual "ركنان"), it is an echo of the declaration,
    # never an item. A genuine item with a number word is
    # untouched ("سبعة أشواط" — "أشواط" is not a count
    # noun, so the declaration grammar does not match it).
    frag_norm = " ".join(words)
    for decl in _find_count_declarations(frag_norm):
        if decl["start"] <= 1 and decl["end"] >= len(frag_norm) - 1:
            return False
    head = words[0]
    if (head in ("و", "ف", "ثم")
            or head in _DETACHED_PRONOUNS
            or head in _REL_PRONOUN_WORDS
            or head in _PREPOSITIONS
            or head in _SENTENCE_PARTICLES
            or head.startswith(("لل", "بال", "كال"))
            or re.fullmatch(r"[0-9٠-٩]+", head)
            or _is_verb_form(head)):
        return False
    for word in words[1:]:
        if (word in _REL_PRONOUN_WORDS
                or re.fullmatch(r"[0-9٠-٩]+", word)
                or _is_verb_form(word)):
            return False
    # A noun phrase ends in a noun / adjective, not in a bare
    # demonstrative or detached pronoun: "جملة ذلك" (the sum
    # of that) is a discourse reference, not a list item —
    # the p.602 phantom certified it as a Hajj pillar.
    # (A pronoun SUFFIX is different — "القيام به" ends in
    # a qualifier, and stays an item.)
    if words[-1] in _DETACHED_PRONOUNS or words[-1] in (
            "ذلك", "هذا", "هذه", "هولاء", "ذو", "ذي", "ذلكم"):
        return False
    return True



def _leading_noun_phrase(fragment: str) -> str:
    """The fragment's leading run of noun-like words (up to
    the first verb / relative pronoun / particle / preposition
    / pronoun / digit) — the item a trailing-prose fragment
    opens with ("السجود قال الفقهاء..." opens with the item
    "السجود"). "" when the first word is not noun-like."""
    words = [_np_token(w) for w in (fragment or "").split()]
    words = _strip_leading_conjunctions([w for w in words if w])
    out: list[str] = []
    for word in words:
        bare = word[1:] if word.startswith(("و", "ف")) \
            and len(word) > 1 else word
        if (word in _REL_PRONOUN_WORDS
                or bare in _REL_PRONOUN_WORDS
                or word in _PREPOSITIONS
                or bare in _PREPOSITIONS
                or word in _SENTENCE_PARTICLES
                or bare in _SENTENCE_PARTICLES
                or word in _DETACHED_PRONOUNS
                or bare in _DETACHED_PRONOUNS
                or word.startswith(("لل", "بال", "كال"))
                or re.fullmatch(r"[0-9٠-٩]+", word)
                or _is_verb_form(word)):
            break
        out.append(word)
    return " ".join(out)



def _w_inside_prepositional_phrase(before: str) -> bool:
    """True when a و at the end of `before` would conjoin
    inside a prepositional phrase: the last preposition in
    `before` governs a SINGLE noun up to the و ("بين الصفا
    والمروة" — "الصفا" is one noun after بين; "للإمام
    والمنفرد" — "الإمام" is one noun under لـ), so the و
    conjoins objects of that preposition, not items. A
    longer governed phrase means the و joins a new item
    ("النية للصلاة المخصوصة والقيام" — "الصلاة المخصوصة"
    is two words, so the و is a top-level join)."""
    words = [_np_token(w) for w in (before or "").split()]
    words = [w for w in words if w]
    prep_idx = -1
    prep_attached = False
    for i, word in enumerate(words):
        if word in _PREPOSITIONS:
            prep_idx, prep_attached = i, False
        elif word.startswith(("لل", "بال", "كال")):
            prep_idx, prep_attached = i, True
    if prep_idx < 0:
        return False
    if prep_attached:
        governed = [words[prep_idx][2:]] + words[prep_idx + 1:]
    else:
        governed = words[prep_idx + 1:]
    return (len(governed) == 1
            and _is_noun_phrase(governed[0]))



def _parallel_split(segment: str) -> list[str]:
    """Split a segment on و at points where the و joins two
    parallel noun phrases — not when it sits inside a
    prepositional phrase (see
    ``_w_inside_prepositional_phrase``). A split point is
    valid only when both sides parse as noun phrases: "طواف
    الإفاضة والسعي بين الصفا والمروة" splits at "والسعي"
    but NOT at "والمروة"; "الاعتدال بعد الركوع والسجود"
    does not split; "تفتح واوه وتضم" does not split (the
    left side is a verb phrase)."""
    parts: list[str] = []
    rest = segment or ""
    while True:
        split_at = None
        for match in re.finditer(r"\s+(?=و[\w])", rest):
            before = rest[:match.start()]
            after = rest[match.end():]
            nxt = re.search(r"\s+(?=و[\w])", after)
            right = after[:nxt.start()] if nxt else after
            if (not _is_noun_phrase(before)
                    or not _is_noun_phrase(right)):
                continue
            if _w_inside_prepositional_phrase(before):
                continue
            split_at = match.start()
            break
        if split_at is None:
            break
        parts.append(rest[:split_at].strip())
        rest = rest[split_at:].strip()
    parts.append(rest.strip())
    return [p for p in parts if p]



# Volume/page references in a footnote body ("١/ ٩٦",
# "1/ 114", "ص: ٩٦"): the citation pattern that marks a
# footnote span as a citation, not main text.
_CITATION_RE = re.compile(r"[0-9٠-٩]+\s*/\s*[0-9٠-٩]+"
                          r"|ص\s*:\s*[0-9٠-٩]+")

# A numbered-list marker inside a footnote span ("١ -",
# "٢." after a footnote marker): the span is main text
# (the list continues inside it), never a citation.
_LIST_MARKER_RE = re.compile(r"(?:^|\s)[0-9٠-٩]{1,2}\s*[-–—:.]")



def _blank_footnote_regions(norm: str, *,
                            require_citation: bool = True) -> str:
    """Blank footnote spans in normalised text, replacing
    them with equal-length spaces so every character offset
    stays aligned. With ``require_citation`` (the passage
    level): a span is blanked ONLY when its body carries a
    volume/page citation AND holds no list marker — a
    footnote body without a citation is main text (the p.36
    Hanafi 6's "(^٢) وهي على سبيل الإجمال ما يلي: ١ -
    القيام." must survive), and a span holding a list
    marker is the list itself. Bare markers are blanked on
    their own (they carry no text). With
    ``require_citation=False`` (the ``ends_mid_list`` tail
    scrub): every span is blanked, as before."""
    out = list(norm)
    for match in _FOOTNOTE_SPAN_RE.finditer(norm):
        span = match.group(0)
        close = span.find(")")
        body = span[close + 1:] if close >= 0 else span
        if require_citation and not (
                _CITATION_RE.search(body)
                and not _LIST_MARKER_RE.search(body)):
            continue
        for i in range(match.start(), match.end()):
            out[i] = " "
    blanked = "".join(out)
    # Bare markers are blanked ONLY in the broad (tail-scrub)
    # mode: at the passage level a bare marker is handled by
    # the run-to-enum footnote cut, and blanking it would
    # leave its citation body ("تحفة الفقهاء ١/ ٩٦") glued
    # to the item, whose bare digits then kill the NP test.
    if require_citation:
        return blanked
    return _FOOTNOTE_MARK_RE.sub(
        lambda m: " " * len(m.group(0)), blanked)



def _split_sentences(norm: str) -> list[tuple[int, int]]:
    """(start, end) spans of the sentences in normalised
    text — split on terminators .!؟… only (؛ and , are
    clause separators inside a sentence)."""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in re.finditer(r"[.!؟…]", norm):
        spans.append((start, match.end()))
        start = match.end()
    if start < len(norm):
        spans.append((start, len(norm)))
    return spans



_PRONOUN_SUFFIXES: tuple[str, ...] = (
    "ها", "هما", "هم", "هن", "كما", "كم", "كن", "ه", "ك", "ي", "نا",
)


def _strip_pronoun_suffix(word: str) -> str:
    """`word` minus one attached pronoun suffix, longest
    first ("عندهم" -> "عند", "فيه" -> "في", "منها" ->
    "من"). A preposition + pronoun is still a preposition,
    never a governed noun."""
    for suf in _PRONOUN_SUFFIXES:
        if word.endswith(suf) and len(word) > len(suf):
            return word[:-len(suf)]
    return word


def _count_noun_bare(word: str) -> str | None:
    """The bare count-noun form of a word (ال stripped, a
    pronoun suffix stripped), or None when it is not a count
    noun — "أركانها" -> "اركان", "فرائضها" -> "فرايض"."""
    bare = word[2:] if word.startswith("ال") else word
    # The word itself may already be a count noun — "ركن"
    # ends in "كن" and "ركنا" ends in "نا", so stripping a
    # suffix first would eat the noun itself ("ركن" -> "ر").
    # Membership is checked before any strip.
    # A leading conjunction (و/ف) attaches to the count noun
    # ("وواجبات" is و + واجبات; "فأركان" is ف + أركان) —
    # the same form is tried with the conjunction stripped.
    # The membership-first order keeps "فرض" (ف is a root
    # letter there) intact.
    candidates = [bare]
    if bare.startswith(("و", "ف")) and len(bare) > 1:
        candidates.append(bare[1:])
    for cand in candidates:
        if cand in _COUNT_NOUNS or cand in _DUAL_COUNT_NOUNS:
            return cand
        stripped = _strip_pronoun_suffix(cand)
        if stripped in _COUNT_NOUNS:
            return stripped
    return None



def _sentence_chain_runs(sentence: str) -> list[list[str]]:
    """Governed-noun runs after each count noun in a
    sentence: the idafa chain it governs. After the count
    noun, take consecutive noun tokens; a number word is
    skipped ONLY when a لـ-prefixed noun follows it
    ("فرائض أربعة للوضوء" -> [وضوء]); a بـ/كـ-prefixed
    token, a bare preposition, a pronoun, a verb, or a
    number word with no لـ-noun after it ends the run. A
    run is capped at 3 governed nouns. When the count noun
    governs nothing after it, the backwards-PP rule applies:
    a noun before it, governed by في / من / على / عن / بـ /
    لـ ("في الصلاة ستة أركان" -> [صلا]) — but NOT by عند /
    لدى, which mark attribution ("عند الشافعية أركان" has
    no run). Runs are stemmed, as the gate compares them
    against the topic chain's stems."""
    norm = normalize_arabic(sentence or "")
    tokens = [(m.group(0), m.start(), m.end())
              for m in re.finditer(r"\w+", norm, re.UNICODE)]
    runs: list[list[str]] = []
    i = 0
    while i < len(tokens):
        if _count_noun_bare(tokens[i][0]) is None:
            i += 1
            continue
        governed: list[str] = []
        j = i + 1
        while j < len(tokens) and len(governed) < 3:
            word = tokens[j][0]
            if word in _NUMBER_WORDS:
                # A number word is skipped only when a
                # لـ-prefixed noun follows it; otherwise
                # the chain ends at the count.
                nxt = tokens[j + 1][0] if j + 1 < len(tokens) \
                    else ""
                if nxt.startswith("لل") or (
                        nxt.startswith("ل") and len(nxt) > 1
                        and not _is_verb_form(nxt)):
                    j += 1
                    continue
                break
            # A preposition + pronoun ("عندهم" / "فيه" /
            # "منها" / "بينهم" / "معه") is still a
            # preposition, never a governed noun — the
            # stemmer does not strip these ("عندهم" ->
            # "عندهم", "بينهم" -> "ينهم"), so the suffix is
            # stripped here and the bare form checked.
            # A single-letter bare form (ب / ل / ك) is the
            # preposition prefix itself ("له" -> "ل").
            bare_word = _strip_pronoun_suffix(word)
            if (word in _CHAIN_BREAK_WORDS
                    or bare_word in _CHAIN_BREAK_WORDS
                    or bare_word in _PREPOSITIONS
                    or bare_word in ("ب", "ل", "ك")
                    or word.startswith(("ب", "ك"))
                    or _is_verb_form(word)):
                break
            stems = normalize_tokens(word)
            if any(_bare_stem(tok) in _PRONOUN_STEMS
                   for tok in stems):
                break
            governed.extend(tok for tok in stems
                            if tok not in _PRONOUN_STEMS)
            j += 1
        if not governed:
            governed = _backwards_pp_run(tokens, i)
        # A count noun with no governed noun (a pronoun-headed
        # count — "أركانه أربعة", whose subject lives in the
        # previous sentence) contributes no run: an empty run
        # is truthy as a list element, and would block the
        # previous-sentence adjacency the gate relies on.
        if governed:
            runs.append(governed)
        i = j if j > i else i + 1
    return runs



def _backwards_pp_run(tokens: list[tuple[str, int, int]],
                      idx: int) -> list[str]:
    """The governed noun BEFORE a count noun that governs
    nothing after it: skip number words backwards; the noun
    counts when it is preceded by في / من / على / عن, or
    carries لـ / بـ itself."""
    j = idx - 1
    while j >= 0 and tokens[j][0] in _NUMBER_WORDS:
        j -= 1
    if j < 0:
        return []
    noun = tokens[j][0]
    if (noun in _CHAIN_BREAK_WORDS or _is_verb_form(noun)
            or noun in _NUMBER_WORDS):
        return []
    if noun.startswith(("لل", "بال", "كال")):
        stripped = noun[2:]
    elif noun.startswith(("ل", "ب")) and len(noun) > 1:
        stripped = noun[1:]
    elif (j - 1 >= 0
          and tokens[j - 1][0] in ("في", "من", "علي", "عن")):
        stripped = noun
    else:
        return []
    stems = normalize_tokens(stripped)
    if any(_bare_stem(tok) in _PRONOUN_STEMS for tok in stems):
        return []
    return [tok for tok in stems if tok not in _PRONOUN_STEMS]



def _bare_stem(tok: str) -> str:
    """A stem with ال and any attached ف/و/ب/ل/ك prefix
    stripped (both orders) — "فهي" -> "هي", "فالاركان"
    -> "اركان". (Moved here from topic_gate.py: the chain
    parser needs it, and the gate imports it from here.)"""
    out = tok or ""
    for _ in range(2):
        if out.startswith("ال"):
            out = out[2:]
        elif out and out[0] in "فوبلك":
            out = out[1:]
        else:
            break
    return out



def _refine_items(items: list[str], declared_count: int | None
                  ) -> list[str]:
    """When a count+items list holds FEWER comma-segments than
    the count the source itself declares, try splitting each
    segment on the attached conjunction (``_parallel_split``:
    "والركوع والاعتدال بعده" is two items, not one) — and
    accept the refined split ONLY when it lands exactly on
    the declared count. The source's own number is the
    validator, so the rule generalises without a hardcoded
    item list: Zuhayli's "قراءة الفاتحة للإمام والمنفرد" (a
    qualifier, not a second item) refines to 15 against a
    declared 14 and is rejected, while Zarqashi's 6 segments
    refine to exactly the declared 8 and are accepted. The
    rule fails toward partial, never toward a false complete.
    """
    if (declared_count is None or len(items) >= declared_count
            or not items):
        return items
    refined: list[str] = []
    for item in items:
        for part in _parallel_split(item):
            cleaned = _clean_item(part)
            if cleaned:
                refined.append(cleaned)
    return refined if len(refined) == declared_count else items



def _split_items(segment: str) -> list[str]:
    """Split a colon-tail / count-tail into items. Comma (،)
    split first; when that yields fewer than 2 items, split
    on the attached conjunction (``_parallel_split``:
    "النية والقيام" -> two items). Fragments are SPLIT at
    sentence terminators (each side judged on its own
    merits: the p.813 Maliki list puts a period after item
    12 and keeps listing), and a fragment is an item iff it
    parses as a noun phrase (``_is_noun_phrase``) — no
    word-count cap, no opener list. A colon inside a
    fragment opens a gloss: the pre-colon noun phrase is the
    item, the gloss is dropped ("النية: وهي قصد..." -> the
    item "النية"). A post-terminator subpart that states a
    COUNT or an ORDINAL before its colon, or that holds a
    second colon after its first, is a NEW enumeration
    opening — the list has ended there. A trailing-prose
    fragment is dropped — unless it is the last fragment
    and >=2 items already precede it, in which case its
    leading noun phrase is the item.
    """
    segment = _strip_spans(segment or "")
    parts = [p for p in re.split(r"[,;،؛]", segment) if p.strip()]
    if len(parts) < 2:
        parts = _parallel_split(segment)
    # A period inside one comma-fragment SEPARATES items as
    # often as it ends the list: the p.813 Maliki 14th-item
    # region reads "...والطمأنينة في جميع الأركان.
    # والاعتدال بعد الركوع والسجود، وترتيب الأركان..." —
    # the author put a period after item 12 and kept
    # listing. So fragments are SPLIT at sentence
    # terminators (each side judged on its own merits), never
    # truncated at the first one. (A subpart dropped by the
    # NP test does not end the list: "في قوله تعالى" can sit
    # between genuine items.)
    grouped: list[list[str]] = [
        [s for s in re.split(r"[.!؟…]", part) if s.strip()]
        for part in parts]
    total = sum(len(g) for g in grouped)
    out: list[str] = []
    flat_idx = 0
    list_ended = False
    for group in grouped:
        if list_ended:
            break
        for sub_idx, sub in enumerate(group):
            flat_idx += 1
            item = _clean_item(sub)
            if not item:
                continue
            if sub_idx >= 1:
                # A new enumeration opening after the list
                # has ended: a post-terminator subpart that
                # states a COUNT or an ORDINAL before its
                # colon ("وأركانه عند الشافعية خمسة:
                # الإحرام" — the live hajj L12 spillover,
                # which filled the Hanbali-4's 4th slot with
                # the Shafi'i-5's opening; "الركن الأول:
                # الإحرام" — a new list's heading), or that
                # holds a second colon after its first (a
                # nested heading / exposition, not a gloss).
                # The number must come BEFORE the colon: an
                # item's own gloss states its number after
                # it ("الطواف: وهو سبعة أشواط") and must not
                # end the list.
                colon_at = sub.find(":")
                if colon_at > 0:
                    pre = sub[:colon_at]
                    post = sub[colon_at + 1:]
                    if (any(tok in _NUMBER_WORDS
                            or tok in _ORDINALS
                            or tok in _DUAL_COUNT_NOUNS
                            for tok in pre.split())
                            or ":" in post):
                        list_ended = True
                        break
            # A colon inside the fragment opens a gloss:
            # the pre-colon noun phrase is the item.
            colon_at = item.find(":")
            if colon_at > 0:
                pre = _clean_item(item[:colon_at])
                if pre and _is_noun_phrase(pre):
                    item = pre
            if not _is_noun_phrase(item):
                # Trailing prose after the final item: in
                # "القيام والركوع والسجود أركان الصلاة حسب
                # كل مذهب..." the last fragment is the item
                # "السجود" PLUS the sentence continuing
                # after the list. Keep the fragment's opening
                # noun phrase ONLY when it is the last part
                # and >=2 items already precede it: we are
                # inside a joined list, not facing a lone
                # prose fragment. Only a pre-terminator
                # fragment is rescued — a long post-terminator
                # one is the next sentence's opening, never
                # an item with trailing prose.
                if (sub_idx == 0 and flat_idx == total
                        and len(out) >= 2):
                    head = _leading_noun_phrase(item)
                    if head:
                        out.append(head)
                continue
            out.append(item)
    return out



# Spans that never hold list items: parenthetical asides
# "(...)" / "[...]", verse quotations ﴿...﴿, quoted speech
# "..." / «...», and dash asides -...- (the gloss after an
# item, e.g. "-وهو طواف الزيارة، ويسمى أيضًا طواف
# الإفاضة-"). Stripped (not split) so their commas never
# cut an item. Unbalanced spans are left intact — a missing
# closer means the text is corrupt, not parenthetical.
_SPAN_RES = (
    re.compile(r"\([^()]*\)"),
    re.compile(r"\[[^\[\]]*\]"),
    re.compile(r"﴿[^﴾﴿]*﴾"),
    re.compile(r"\"[^\"]*\""),
    re.compile(r"«[^»]*»"),
    re.compile(r"(?<=\s)[-–—][^-–—]{1,120}[-–—](?=[\s،؛.,])"),
)



def _strip_spans(segment: str) -> str:
    """Replace parenthetical / quotation spans with a space."""
    out = segment
    for pattern in _SPAN_RES:
        out = pattern.sub(" ", out)
    return out



# The noun-phrase test (``_is_noun_phrase``) is what a
# prose opener / relative pronoun used to be: a fragment
# opening with a pronoun, a particle, a preposition or a
# verb is a sentence, never an item — and a fragment
# containing a relative pronoun or a verb is a clause. The
# old word sets are deleted with the principle they served.



def _word_tokens(norm: str) -> list[tuple[str, int, int]]:
    """(word, start, end) for every word token in normalised
    text — punctuation is a boundary, never part of a token."""
    return [(m.group(0), m.start(), m.end())
            for m in re.finditer(r"\w+", norm, re.UNICODE)]



def _ordinal_at(tokens: list[tuple[str, int, int]], i: int
                ) -> tuple[int, int] | None:
    """Ordinal value + token span starting at token `i`, or
    None. Two-word ordinals (11–19) consume two tokens. A
    leading attached conjunction و is stripped first: in
    running prose only the FIRST ordinal stands bare ("الأول")
    — the rest carry it ("والثاني"، "والثالث")."""
    word = tokens[i][0]
    if word.startswith("و") and len(word) > 1:
        word = word[1:]
    if i + 1 < len(tokens):
        second = tokens[i + 1][0]
        if second.startswith("و") and len(second) > 1:
            second = second[1:]
        two = f"{word} {second}"
        if two in _ORDINALS:
            return _ORDINALS[two], 2
    if word in _ORDINALS:
        return _ORDINALS[word], 1
    return None



def _find_ordinal_runs(norm: str) -> list[dict]:
    """Runs of >=3 sequential ordinal markers (L1). Each run:
    {value_start, markers: [(value, tok_idx)], items, head,
    last_item_end}. Items are the text segments between
    consecutive markers (first clause only, <= 15 words)."""
    tokens = _word_tokens(norm)
    occurrences: list[tuple[int, int, int, int]] = []  # value, tok_idx, start, end
    i = 0
    while i < len(tokens):
        hit = _ordinal_at(tokens, i)
        if hit is None:
            i += 1
            continue
        value, span = hit
        occurrences.append((value, i, tokens[i][1],
                            tokens[i + span - 1][2]))
        i += span
    runs: list[dict] = []
    current: list[tuple[int, int, int, int]] = []
    for occ in occurrences:
        if current and occ[0] == current[-1][0] + 1:
            current.append(occ)
        else:
            if len(current) >= 3:
                runs.append(_ordinal_run_to_enum(norm, tokens, current))
            current = [occ]
    if len(current) >= 3:
        runs.append(_ordinal_run_to_enum(norm, tokens, current))
    return runs



def _first_clause_item(segment: str) -> str | None:
    """The item in a list-marker segment: the first clause,
    cut at a footnote marker ("القيام (^١) تحفة الفقهاء
    ١/ ٩٦" -> the item "القيام" — the marker ends the
    item's text), with a gloss colon stripped to its
    pre-colon noun phrase ("الإحرام: تعريف الإحرام: ..." ->
    "الإحرام") — iff it parses as a noun phrase."""
    cut = re.split(r"\(\^?[0-9٠-٩]+\)", segment, maxsplit=1)[0]
    cut = re.split(r"[,;،؛.]", cut, maxsplit=1)[0]
    item = _clean_item(cut)
    if not item:
        return None
    colon_at = item.find(":")
    if colon_at > 0:
        pre = _clean_item(item[:colon_at])
        if pre and _is_noun_phrase(pre):
            item = pre
    return item if _is_noun_phrase(item) else None



def _ordinal_run_to_enum(norm: str, tokens, markers) -> dict:
    """One ordinal run -> enum dict (items = segments between
    markers, head = 150 chars before the first marker)."""
    items: list[str] = []
    last_end = -1
    for j, (_value, _tok_idx, start, end) in enumerate(markers):
        seg_start = end
        seg_end = (markers[j + 1][2] if j + 1 < len(markers)
                   else min(len(norm), end + 400))
        segment = norm[seg_start:seg_end]
        item = _first_clause_item(segment)
        if item:
            items.append(item)
        if j == len(markers) - 1:
            # The last item ends where its first clause ends
            # (or at the segment end when there is no clause
            # boundary) — this is the cut-at-page-end signal
            # (§1.5), so it must be the item's real end, never
            # the 400-char lookahead window.
            boundary = re.search(r"[,;،؛.]", segment)
            last_end = (seg_start + boundary.start()
                        if boundary else seg_end)
    head_start = max(0, markers[0][2] - 150)
    return {
        "markers": "L1",
        "items": items,
        "marker_count": len(markers),
        "head": norm[head_start:markers[0][2]].strip(),
        "last_item_end": last_end,
        "head_start": head_start,
        "first_start": markers[0][2],
    }



# A numbered list marker is a bare digit + dot/dash/colon
# ("١- النية"، "1. النية"). A digit in PARENTHESES "(١)"
# or brackets "[1]" is a FOOTNOTE / citation reference, never
# a list marker — the live General run certified a 1-item
# "list" (مسائل حرب الكرماني p.32) whose only item was the
# footnote body "ينظر التعليق علي المساله (45", because the
# old regex accepted "(١)" as a marker and the phantom
# declared count 1 made it "complete". The prefix is
# whitespace / start-of-string only; the suffix never ")".
_NUMBERED_RE = re.compile(
    r"(?:^|\s)(\d{1,2})(?:[.\-:]|\s+[-–—:])")


# A numbered run is a LIST only when it starts at a plausible
# list number. The detector's own count vocabulary caps at 20
# ("عشرون" / "العشرون"), and no fiqh enumeration in these
# libraries exceeds 20 items — so a run starting above 20 is
# structural numbering (paragraph / section numbers of an
# encyclopaedia or commentary), never an enumeration.
# Reference case (Stage F): الموسوعة الفقهية الكويتية p.49,
# paragraphs ٤٧–٤٩ read as a complete 3-item list.
_MAX_LIST_NUMBER = 20



def _find_numbered_runs(norm: str) -> list[dict]:
    """Runs of >=2 ascending numbered markers (L2). A run
    starting above ``_MAX_LIST_NUMBER`` is structural
    numbering (paragraph / section numbers), never a list —
    see the constant's note."""
    matches = [(int(m.group(1)), m.start(1), m.end())
               for m in _NUMBERED_RE.finditer(norm)]
    runs: list[dict] = []
    current: list[tuple[int, int, int]] = []
    for match in matches:
        if current and match[0] == current[-1][0] + 1:
            current.append(match)
        else:
            if (len(current) >= 2
                    and current[0][0] <= _MAX_LIST_NUMBER):
                runs.append(_numbered_run_to_enum(norm, current))
            current = [match]
    if (len(current) >= 2
            and current[0][0] <= _MAX_LIST_NUMBER):
        runs.append(_numbered_run_to_enum(norm, current))
    return runs



def _numbered_run_to_enum(norm: str, markers) -> dict:
    items: list[str] = []
    last_end = -1
    for j, (_value, start, end) in enumerate(markers):
        seg_end = (markers[j + 1][1] if j + 1 < len(markers)
                   else min(len(norm), end + 400))
        segment = norm[end:seg_end]
        item = _first_clause_item(segment)
        if item:
            items.append(item)
        if j == len(markers) - 1:
            boundary = re.search(r"[,;،؛.]", segment)
            last_end = (end + boundary.start()
                        if boundary else seg_end)
    head_start = max(0, markers[0][1] - 150)
    return {
        "markers": "L2",
        "items": items,
        "marker_count": len(markers),
        "head": norm[head_start:markers[0][1]].strip(),
        "last_item_end": last_end,
        "head_start": head_start,
        "first_start": markers[0][1],
    }



def _parse_count_value(norm: str, start: int, end: int) -> int | None:
    """The count value of the number token(s) at `norm[start:end]`
    — digits, or a one/two-word number word."""
    raw = norm[start:end].strip()
    if re.fullmatch(r"\d+", raw):
        return int(raw)
    return _NUMBER_WORDS.get(raw)



def _find_count_declarations(norm: str) -> list[dict]:
    """Count phrases: (number + optional countable noun), (countable
    noun + number), or (عدها/عددها + number). Returns
    {value, start, end} per declaration, longest number-word
    match first."""
    out: list[dict] = []
    number_alt = r"(?:\d+|" + "|".join(_NUMBER_WORD_ALTS) + r")"
    # A pronoun suffix may attach to the noun ("أركانها
    # ستة"، "فرائضها أربعة") — the noun + number form must
    # still match.
    pronoun = r"(?:ها|هما|هم|هن|ه|ك|ي|نا|كما|كم|كن)?"
    patterns = (
        # "عدها ثمانية" / "عددها أربعة عشر" / "عدد الأركان 14"
        re.compile(r"(?:عدها|عددها|عدد)\s+(%s)" % number_alt),
        # "أربعة عشر فريضة" / "ثمانية أركان" / "14 ركنًا" —
        # the countable noun is REQUIRED (Stage E live
        # hardening): the old optional noun matched EVERY
        # bare number 1–20 — list-item markers ("١- ... ٢-
        # ... ١٣-") and prose words ("لا تسعه فتوى" -> 9)
        # all became "declarations", and the attachment
        # below handed the genuine p.7440 Shafi'i 13 a
        # phantom declared 9, reading it partial.
        re.compile(r"(%s)\s+(%s)" % (number_alt, _COUNT_NOUN_ALT)),
        # "أركانها ستة" / "فرائض الصلاة أربع عشرة" /
        # "أركان الإيمان ستة" — the number governs from the
        # noun, with up to 2 governed words between them
        # (the subject noun: "الإيمان"، "الصلاة"، "الوضوء").
        # The filler never swallows a number word (see
        # _FILLER), so "أربعة عشر" matches as 14, never as
        # filler "أربعه" + number "عشر" = 10.
        re.compile(r"(?:%s)%s\s+(?:%s){0,2}(%s)" % (
            _COUNT_NOUN_ALT, pronoun, _FILLER, number_alt)),
        # "أركان الحج عند الجمهور أربعة" — a prepositional
        # qualifier ("عند الجمهور" / "في الصحيح عندهم" /
        # "فيما اتجه إليه جمهور الفقهاء") may stand between
        # the noun and its number. The topic word may come
        # between the noun and the qualifier ("أركان الحج
        # عند ..." — the live hajj jumhur-4 was missed
        # without this: the noun and the qualifier are 1
        # word apart), and a verb phrase may come between
        # the qualifier and the number ("فيما اتجه إليه
        # جمهور الفقهاء أربعة" — 4 words; the live hajj
        # L7 declaration was missed without this). Bounded
        # to 2 words before the qualifier and 4 after it,
        # so prose ("أركان الصلاة في كتابه") rarely
        # matches — and a match still needs a colon +
        # items + the topic gate to become an L3.
        re.compile(r"(?:%s)%s\s+(?:%s){0,2}(?:عند|في|فيما|"
                   r"لدي|علي|من)\s+(?:%s){0,4}(%s)" % (
                       _COUNT_NOUN_ALT, pronoun, _FILLER,
                       _FILLER, number_alt)),
    )
    seen: set[tuple[int, int]] = set()
    for pattern in patterns:
        for match in pattern.finditer(norm):
            value = _parse_count_value(
                norm, match.start(1), match.end(1))
            if value is None or not 1 <= value <= 20:
                continue
            # A section/item number is not a declared count:
            # "ج - أركان الصلاة: ٨ - اختلف الفقهاء..." matched
            # "٨" as a declaration of 8 (the live General L10
            # phantom — the jumhur prayer list then certified
            # as a "complete 8, confirmed Hanbali"). A number
            # followed at once by a dash is a section marker,
            # never a count ("أركان الصلاة ستة:" / "أربعة
            # أشياء" never end in a dash).
            tail = norm[match.end(1):match.end(1) + 3]
            if re.match(r"\s*[-–—]", tail):
                continue
            key = (match.start(), match.end())
            if key in seen:
                continue
            seen.add(key)
            out.append({"value": value, "start": match.start(),
                        "end": match.end()})
    # A dual count noun declares its own count, 2 — see
    # _DUAL_COUNT_NOUNS. Same dash rejection as above: a
    # dual followed at once by a dash is a section marker.
    for match in re.finditer(
            r"(%s)" % _DUAL_COUNT_NOUN_ALT, norm):
        tail = norm[match.end(1):match.end(1) + 3]
        if re.match(r"\s*[-–—]", tail):
            continue
        key = (match.start(), match.end())
        if key in seen:
            continue
        seen.add(key)
        out.append({"value": 2, "start": match.start(),
                    "end": match.end()})
    out.sort(key=lambda d: d["start"])
    return out



def _last_item_end_in_tail(tail: str, items: list[str]) -> int:
    """The offset (within `tail`) where the last item's text
    ends — the true end of the list, not the tail end. The
    collapse in detect_enumerations uses this to tell two
    lists in one passage apart: an L3's tail runs 400 chars
    and swallows the next list that follows it, so the
    Hanafi-2 was collapsed away by the jumhur-4 whose tail
    covered it. The last item's cleaned text is searched
    from the END of the tail (rfind) — the items are in
    order, so the last item's text is its last occurrence.
    Falls back to the tail end when the text is not found
    verbatim (cleaning changed it)."""
    if not items:
        return len(tail)
    pos = tail.rfind(items[-1])
    return pos + len(items[-1]) if pos >= 0 else len(tail)


def _find_count_lists(norm: str) -> list[dict]:
    """L3: a count declaration followed within 200 chars by
    "وهي:" / "فهي:" / ":" and >=2 items."""
    out: list[dict] = []
    for decl in _find_count_declarations(norm):
        window = norm[decl["end"]:decl["end"] + 200]
        colon = re.search(r"(?:وهي|فهي)?\s*:", window)
        if colon is None:
            continue
        tail_start = decl["end"] + colon.end()
        tail = norm[tail_start:tail_start + 400]
        items = _refine_items(
            _split_items(tail), decl["value"])
        if not items:
            continue
        head_start = max(0, decl["start"] - 150)
        out.append({
            "markers": "L3",
            "items": items,
            "declared_count": decl["value"],
            "head": norm[head_start:decl["start"]].strip()
                    + " " + norm[decl["start"]:tail_start].strip(),
            "last_item_end": tail_start + _last_item_end_in_tail(
                tail, items),
            # Attribution window (rule 3): the span ends at
            # the colon (first_start=tail_start), so the
            # declaration itself is inside it — "أركان
            # الصلاة عند المالكية أربعة عشر:" attributes
            # itself. The window START stays 150 chars
            # back (the head string's lookback), and
            # attribute_enumeration cuts it at the last
            # sentence terminator, so a school named in the
            # PREVIOUS sentence never confirms the list
            # (الزحيلي p.815: "والمعتمد عند المالكية أن
            # النية ركن." ends a sentence; the consensus
            # list that follows is NOT Maliki), while a
            # school named in the list's own introducing
            # sentence still does (p.813: "قال المالكية
            # كما ذكر العلامة خليل..." introduces the
            # Maliki 14 in the same sentence).
            "head_start": head_start,
            "first_start": tail_start,
        })
    return out



def _find_colon_lists(norm: str) -> list[dict]:
    """L4: a colon followed by >=3 short comma-separated items.
    The head is the 150 chars before the colon; the colon must
    not already belong to an L1/L2/L3 enumeration (the caller
    dedupes by span overlap). There is NO topic pre-filter
    here any more (Stage E): the old one — "the head shares
    one topic token" — is exactly what let a وضوء list and a
    hadith narration into a prayer answer. Every colon is a
    candidate; ``detect_enumerations`` applies the strict
    topic gate BEFORE collapsing overlaps, so a gate-failing
    L4 can never displace a gate-passing list."""
    out: list[dict] = []
    for match in re.finditer(r":", norm):
        # A colon inside a square-bracket citation ("[المائدة:
        # ٦/ ٥]") never introduces a list — it is a volume/page
        # reference. Measured live on الزحيلي p.366: the
        # citation colon's head is the verse itself (which
        # names الصلاة), so the topic gate passes it and the
        # verse's commas read as list items. Only the last 100
        # chars before the colon are checked, so an unbalanced
        # bracket far earlier in the passage cannot swallow a
        # genuine list colon.
        window = norm[max(0, match.start() - 100):match.start()]
        if window.rfind("[") > window.rfind("]"):
            continue
        head_start = max(0, match.start() - 150)
        head = norm[head_start:match.start()].strip()
        tail = norm[match.end():match.end() + 400]
        # A heading colon is not a list colon: "أركان الحج:
        # أركان الحج فيما اتجه إليه جمهور الفقهاء أربعة:
        # الإحرام، ..." — the title colon's tail opens with a
        # headed phrase that itself holds the real list colon,
        # and the title colon's L4 (missing the first item)
        # then displaces the real one in the collapse
        # (earliest start wins). Skip the colon when its first
        # comma-fragment holds another colon AND the text after
        # that inner colon contains a count declaration (a
        # nested declaration — the phrase is a heading
        # restating the count, not an item). A genuine first
        # item with an explanatory colon ("النية: وهي قصد...")
        # has no declaration after its colon and survives.
        first_frag = re.split(r"[,;،؛]", tail, maxsplit=1)[0]
        if ":" in first_frag:
            inner = first_frag.split(":", 1)[1]
            if _find_count_declarations(inner):
                continue
        items = _split_items(tail)
        if len(items) < 3:
            continue
        out.append({
            "markers": "L4",
            "items": items,
            "head": head,
            "last_item_end": match.end() + _last_item_end_in_tail(
                tail, items),
            "head_start": head_start,
            "first_start": match.start(),
        })
    return out
