"""Live Multi-Library Arabic RAG — topic gate.

Split out of ``lists.py`` (Phase 4 refactor, 2026-12-10). The topic chain, subtype/identity checks and ``_topic_gate`` itself (Stage E/F hardening, moved together, in original order — the guards interact and must not be reordered, dropped or simplified here).

Phase 7 (2026-12-10) — the gate is rebuilt on the one
principle: a list is introduced by a SENTENCE naming the
topic chain. The introducing sentence is the sentence
containing the candidate's first marker/colon, truncated at
the marker — item text never feeds the gate. Its count-noun
runs come from the sentence-chain parser
(``detection._sentence_chain_runs``), which replaces
``_head_runs``; the last-sentence re-check, the
passage-head subtype scan's head half, and the "هامش" word
check are gone (the first is subsumed by sentence
segmentation, the second lives on as the passage-opening
scan, the third by the footnote layout layer). The
differences check is now a CONSTRUCTION check
(``_is_differences_list``), not a word tuple.
"""

from __future__ import annotations

import re
from .normalize import (
    normalize_arabic,
    normalize_tokens,
    normalize_words,
)

from .detection import (
    _CHAIN_BREAK_WORDS,
    _PREPOSITIONS,
    _COUNT_NOUNS,
    _COUNT_NOUN_STEMS,
    _ENUM_NOUN_GROUP_FORMS,
    _NUMBER_WORDS,
    _PRONOUN_STEMS,
    _SUBTYPE_NON_NOUNS,
    _bare_stem,
    _enum_noun_group,
    _sentence_chain_runs,
    _split_sentences,
)



def _topic_chain(topic: str) -> list[str]:
    """Stemmed tokens of the topic's SUBJECT chain (Stage E,
    rule 2): the leading idafa run — the enumeration noun plus
    its governed nouns ("اركان الصلاه" -> [ارك, صلا]، "شروط
    صحه البيع" -> [شروط, صحه, يع]). The chain stops at the
    first break word (a preposition, a scaffold word, or a
    number): what follows is a qualifier, a facet name, or a
    count, never the subject. The "most specific" token is the
    chain's LAST token — the governed noun that distinguishes
    "أركان الصلاة" from "أركان الحج" and from "فرائض الوضوء".

    When the leading run does not start with a count noun
    ("مذهب الشافعي في أركان الصلاة" — the school is a
    qualifier, the subject follows the preposition), the
    first LATER run that starts with a count noun is the
    chain instead. With no count-noun run at all, the first
    run is the chain. An all-scaffolding topic yields []."""
    runs: list[list[str]] = [[]]
    for word in normalize_words(topic or ""):
        if word in _CHAIN_BREAK_WORDS:
            runs.append([])
        else:
            runs[-1].append(word)
    stemmed = [[tok for w in run for tok in normalize_tokens(w)]
               for run in runs]
    stemmed = [run for run in stemmed if run]
    for run in stemmed:
        if run[0] in _COUNT_NOUN_STEMS:
            return run
    return stemmed[0] if stemmed else []



def _expand_variants(words: set[str]) -> tuple[set[str], set[str]]:
    """(raw+stripped word variants, their stems) for a word
    set — the attached-prefix expansion the enum-noun check
    needs (see _topic_gate): "فأركان" / "وأركان" /
    "فالاركان" stem to "فارك" / "وارك", so each word is
    tried bare, prefix-stripped, and ال-stripped in both
    orders. "فرائض" itself starts with ف — the ORIGINAL
    word is always tried first, so the strip never breaks
    a word that already matches."""
    variants: set[str] = set()
    for word in words:
        variants.add(word)
        stripped = word[2:] if word.startswith("ال") else word
        variants.add(stripped)
        if stripped and stripped[0] in "فوبلك":
            variants.add(stripped[1:])
        if word and word[0] in "فوبلك":
            rest = word[1:]
            variants.add(rest)
            if rest.startswith("ال"):
                variants.add(rest[2:])
    stems: set[str] = set()
    for variant in variants:
        stems.update(normalize_tokens(variant))
    return variants, stems



def _is_elative(word: str) -> bool:
    """True when `word` is an elative (superlative) adjective
    — the أفعل pattern: after stripping ال, exactly 4 letters
    starting with an alef ("أعظم" / "أكبر" / "أفضل" /
    "أحسن" — normalised to "اعظم" / "اكبر" / "افضل" /
    "احسن", the normaliser folding أ/إ/آ to ا). An elative
    after a noun is a qualifier (na't — "الحج الأعظم" is the
    greatest Hajj, not a subtype of Hajj), never an
    idafa-governed noun, so it is not a subtype. Only the
    4-letter form is exempt: 3-letter alef-initial words are
    often nouns ("أصل" / "أمر" / "أجر" / "أهل") and stay
    subtype triggers. The 4-letter alef-initial class is
    names and elative / descriptive adjectives (plus "إمام"
    — "صلاة الإمام" is still prayer, so exempting it is
    acceptable)."""
    bare = word[2:] if word.startswith("ال") else word
    return len(bare) == 4 and bare[0] in "اأإآ"


def _is_faila_adjective(word: str) -> bool:
    """True when `word` is a فعيل / فعيلة descriptive adjective
    — 4 letters with ي 3rd ("كثير" / "كبير" / "عظيم") or 5
    letters ending in ه with ي 3rd ("كثيره" / "كبيره" /
    "عظيمه"). An adjective after a noun is a qualifier
    ("أركان الصلاة كثيرة" — the pillars of prayer are many),
    never an idafa-governed noun, so it is not a subtype.
    The pattern is morphological, not a word list; a
    4-letter فعيل noun ("حديد" / iron, "عبيد" / slaves)
    cannot follow a topic token in a fiqh introducing
    sentence, so exempting the pattern is safe."""
    bare = word[2:] if word.startswith("ال") else word
    if len(bare) == 4 and bare[2] == "ي":
        return True
    return (len(bare) == 5 and bare[2] == "ي"
            and bare.endswith("ه"))


def _has_subtype(text: str, specific: str, chain: list[str]) -> bool:
    """True when the most-specific token is followed in the
    SAME clause by a governed noun — the phrase names a
    SUBTYPE of the topic, not the topic itself ("صلاة
    الجنازة" is not "الصلاة" — the funeral-prayer 6 at
    فتاوى p.12447 certified as the Hanbali prayer-pillars
    list). A word starting with "و" is a conjoined phrase
    (the basmala "والصلاة والسلام" is not a subtype), a
    break word / number / pronoun / nisba adjective is not
    a governed noun, and a topic-chain token is the topic
    itself. The stemmer keeps attached prefixes ("فصلاة"
    -> "فصلا"), so the specific token is matched on the
    BARE stem — otherwise "فصلاة الجنازة" slips past."""
    norm = normalize_arabic(text or "")
    tokens = [(m.group(0), m.start(), m.end())
              for m in re.finditer(r"\w+", norm, re.UNICODE)]
    for idx, (word, _s, e) in enumerate(tokens):
        if specific not in [_bare_stem(t)
                            for t in normalize_tokens(word)]:
            continue
        if idx + 1 >= len(tokens):
            continue
        nxt, ns, _ne = tokens[idx + 1]
        gap = norm[e:ns]
        if any(ch in gap for ch in ":.،؛!؟…?[]()"):
            continue
        # A bare digit is a footnote marker, never a governed
        # noun ("أركان الصلاة (١) ستة" is not a subtype).
        if re.fullmatch(r"[0-9٠-٩]+", nxt):
            continue
        # A preposition is never a governed noun ("الحج فيما
        # اتجه" — فيما is a prepositional phrase, not a
        # subtype of Hajj). _CHAIN_BREAK_WORDS holds the
        # common ones; _PREPOSITIONS holds the rest
        # (فيما / لدي / منذ / حتي).
        if (nxt.startswith("و") or nxt in _CHAIN_BREAK_WORDS
                or nxt in _PREPOSITIONS):
            continue
        # A بـ/كـ-prefixed token is a prepositional phrase,
        # never a governed noun ("الإيمان بالله" is faith in
        # God, not a subtype of faith) — the same rule the
        # chain parser applies to governed runs.
        if (not nxt.startswith("ال")
                and nxt.startswith(("ب", "ك"))):
            continue
        nxt_bare = nxt[2:] if nxt.startswith("ال") else nxt
        nxt_stems = normalize_tokens(nxt)
        if (nxt_bare in _NUMBER_WORDS or nxt in _NUMBER_WORDS
                or any(_bare_stem(t) in _PRONOUN_STEMS
                       for t in nxt_stems)
                or nxt.endswith("ي")
                or _is_elative(nxt)
                or _is_faila_adjective(nxt)
                or nxt in _SUBTYPE_NON_NOUNS
                or any(t in chain for t in nxt_stems)):
            continue
        return True
    return False



# Comparison nouns (normalised forms, ال stripped when
# compared): a list introduced by a sentence naming one is
# a list of DIFFERENCES, not a list of the topic.
_COMPARISON_NOUNS: frozenset[str] = frozenset({
    "فروق", "فرق", "اختلاف", "خلاف",
})



def _is_differences_list(context: str, enum_forms: frozenset[str]
                         ) -> bool:
    """True when the introducing context names a list of
    DIFFERENCES / non-topic rulings, not a list of the topic
    itself — by CONSTRUCTION, not by a word tuple: a
    comparison noun ("فروق" / "الفرق" / "اختلاف" — the p.92
    list is "فروق ... بين مذهبي الحنابلة والمالكية"), or
    "غير" followed within a few words by the topic's own
    enumeration noun ("في غير الأركان" / "غير الأركان" /
    "في غير الشروط"). Reference case: p.92."""
    words = normalize_words(context or "")
    bare = [(w[2:] if w.startswith("ال") else w) for w in words]
    if any(w in _COMPARISON_NOUNS for w in bare):
        return True
    for i, word in enumerate(bare):
        if word != "غير":
            continue
        for nxt in bare[i + 1:i + 4]:
            stems = normalize_tokens(nxt)
            if nxt in enum_forms or set(stems) & enum_forms:
                return True
    return False



def _has_list_identity(cand: dict) -> bool:
    """Stage F: a list inheriting the passage topic must be
    identifiable AS a school list — by the count its source
    declares. A bare "وعند <school>" in the head is NOT
    enough: the funeral Hanbali 6 has an L4 shape whose head
    reads "وعند الحنابله اركانها سته, قال المرداوي في الانصاف"
    (school named, no count) yet lists the GENERAL prayer,
    not the funeral prayer — the marker alone would let it
    inherit the funeral topic. The declared count is the
    signal that survives: the p.36 Maliki 14 and Hanbali 14
    both declare theirs. A commentary ordinal run ("منحة
    السلوك الأول: القيام...") declares none, and must not
    inherit — it would otherwise displace the genuine list
    in the collapse (the p.36 phantom L1 overlaps the
    Hanbali 14 and outranks it on shape)."""
    return cand.get("declared_count") is not None



def _introducing_context(norm: str, first_start: int
                         ) -> tuple[str, list[list[str]], str,
                                    list[list[str]]]:
    """The gate's context for a candidate whose first marker
    / colon is at ``first_start``: the INTRODUCING sentence
    (the sentence containing the marker, truncated AT the
    marker — item text never feeds the gate) and its runs,
    plus the ADJACENT previous sentence and its runs. The
    previous sentence is the Q&A adjacency case: a list
    introduced by "وهي:" / "الجواب:" names its topic in the
    question sentence before it ("أركان الصلاة عند الشافعية
    كثيرة. وهي: ..." / the tayammum fatwa's question). The
    caller decides whether to use the previous sentence
    (only when the introducing sentence holds no count
    noun)."""
    sentences = _split_sentences(norm)
    idx = 0
    for i, (start, end) in enumerate(sentences):
        if start <= first_start < end:
            idx = i
            break
    else:
        idx = len(sentences) - 1 if sentences else 0
    start, _end = sentences[idx] if sentences else (0, 0)
    introducing = norm[start:first_start]
    s0_runs = _sentence_chain_runs(introducing)
    if idx > 0:
        prev_start, prev_end = sentences[idx - 1]
        previous = norm[prev_start:prev_end]
        prev_runs = _sentence_chain_runs(previous)
    else:
        previous, prev_runs = "", []
    return introducing, s0_runs, previous, prev_runs



def _runs_decide(runs: list[list[str]], specific: str) -> bool | None:
    """The run rule over a set of count-noun runs: True when
    a run contains the most-specific token (the list is about
    the topic), False when a run governs a DIFFERENT concrete
    subject (a run whose last governed token is concrete and
    not the specific token — a parent / middle token of the
    topic chain, or a predicate adjective like "كثيره"), None
    when no run decides. A run ending in a nisba (-ي) is a
    school attribution, never a subject, so it never
    rejects."""
    for run in runs:
        if specific in run:
            return True
    for run in runs:
        if run and not run[-1].endswith("ي"):
            return False
    return None



def _topic_gate(norm: str, first_start: int, topic: str, *,
                allow_inherit: bool = False) -> bool:
    """§1.3 (strict — Stage E, rule 2, live-hardened, Phase 7
    sentence form): the list's INTRODUCING sentence must
    match the question's CORE topic terms, not any single
    shared token. The topic's most-specific token is the LAST
    token of its subject chain; the introducing context
    passes when

    * it names the topic's ENUMERATION noun (the chain's
      first token, or its synonym group — أركان / فرائض /
      فروض are one concept, the Maliki "فرائض" IS the
      pillars list for the "أركان الصلاة" topic), AND
    * a count-noun run in it contains the most-specific
      token ("فرائض الصلاة" for the prayer topic), or no
      count-noun run in it governs a DIFFERENT concrete
      subject and the most-specific token appears in it.

    The enumeration-noun requirement is the live lesson of
    the first E2E pass: the domain token alone (صلا)
    certified an 'awra list (الأساس p.573), a
    reasons-for-obligation list (السعة والضيق p.209), a
    tawaf-meanings list (نهاية المطلب), a sunnah list
    (موسوعة p.272) and a hand-washing list (الزحيلي p.393)
    as prayer-pillars lists — every one of them mentions
    prayer, none of them enumerates pillars. The head must
    name what is enumerated.

    The old item-token fallback ("the specific token appears
    in the items") is REMOVED for the same reason: the
    reasons list and the tawaf list passed ONLY through
    their items mentioning prayer. A pronoun-headed list
    ("وهي:") with no enumeration noun in its introducing
    context is now rejected — genuine fiqh enumerations are
    introduced by a naming sentence ("أركان الصلاة عند
    الشافعية هي كالتالي:") and the L3 declared form carries
    its noun in the declaration itself.

    A count-noun run governing a different concrete noun
    ("فرائض الوضوء" for the prayer topic, "أركان الحج"
    for the prayer topic) is REJECTED outright. A governed
    noun in nisba form (ending in ي — "مالكي"، "شافعي") is
    a school attribution, never a subject, so it never
    rejects. The introducing context must not be a
    differences-list (p.92), and must not name a SUBTYPE of
    the topic ("صلاة الجنازة" is not "الصلاة" — scanned
    over the introducing context AND the passage opening,
    first 200 chars).

    Passage inheritance (Stage F, ``allow_inherit``): a list
    in a passage where a strict-passing enumeration already
    established the topic inherits that topic. Fiqh passages
    list the schools in sequence, naming the topic once for
    the passage, not once per list — the p.36 Maliki 14
    ("وعند المالكية: الفرائض: أربعة عشر فرضًا:") never
    re-names الصلاة; the passage's Shafi'i list does. The
    walk-back scans the preceding sentences nearest-first:
    the first sentence with a run that decides, decides —
    a run containing the specific token inherits, a run
    governing a different concrete subject stops the walk
    (reject). Every hard reject above still applies, so a
    list governing a different subject, a subtype, a
    differences list or a footnote block never inherits.
    No chaining: context comes only from strict-passing
    enums, never from another relaxed one."""
    chain = _topic_chain(topic)
    if not chain:
        return True
    specific = chain[-1]
    introducing, s0_runs, previous, prev_runs = \
        _introducing_context(norm, first_start)
    # The adjacent previous sentence joins the context ONLY
    # when the introducing sentence holds no count noun (the
    # Q&A adjacency case).
    if s0_runs:
        context_runs = s0_runs
        context_text = introducing
    else:
        context_runs = s0_runs + prev_runs
        context_text = (previous + " " + introducing
                        if previous else introducing)
    enum_forms = _enum_noun_group(chain[0])
    # Hard reject first: a differences list (the old gate
    # checked this before anything else).
    if _is_differences_list(context_text, enum_forms):
        return False
    # The enumeration noun must be named in the introducing
    # context.
    context_words = set(normalize_words(context_text))
    variants, variant_stems = _expand_variants(context_words)
    context_stems: set[str] = set()
    for word in context_words:
        context_stems.update(normalize_tokens(word))
    if not (variants & enum_forms or variant_stems & enum_forms
            or context_words & enum_forms
            or context_stems & enum_forms):
        return False
    # The passage-opening subtype is a HARD reject, before
    # the run rule: when the passage itself is ABOUT a
    # subtype (its title / question names "صلاة الجنازة"),
    # no enumeration in it certifies for the general topic —
    # even one whose introducing sentence names the general
    # prayer ("وأقل ما يجزئ في الصلاة ستة أركان" is the
    # funeral prayer's pillars, not the obligatory prayer's).
    # The old gate reached the same verdict only through the
    # bogus [قال] run (it had no verb check); with verbs
    # correctly breaking runs, the subtype check itself must
    # do the work. The introducing-context subtype stays
    # AFTER the run rule (below): an adjective in the
    # introducing sentence ("أركان الصلاة كثيرة") must not
    # override a run that names the topic.
    # The opening is cut at a word boundary, never mid-word:
    # a 200-char cut once split "على" into "عل", which the
    # subtype scanner then read as a governed noun and
    # rejected the genuine Zuhayli 14.
    opening = norm[:200]
    if len(norm) > 200 and not norm[200].isspace():
        cut = opening.rfind(" ")
        if cut > 0:
            opening = opening[:cut]
    if _has_subtype(opening, specific, chain):
        return False
    # The run rule over the introducing context: a count-noun
    # run that names the topic wins outright ("أركان الصلاة
    # كثيرة" — "كثيره" is an adjective, not a subtype; the
    # Zuhayli 14 head names the topic through its run).
    decided = _runs_decide(context_runs, specific)
    if decided is not None:
        return decided
    # Subtype guard over the introducing context — only when
    # no run decides: a governed noun after the
    # most-specific token names a SUBTYPE of the topic
    # ("صلاة الجنازة" is not "الصلاة").
    if _has_subtype(context_text, specific, chain):
        return False
    # The most-specific token must appear in the list's OWN
    # introducing sentence (the old "specific in last_stems"
    # rule — last_stems was the INTRODUCING sentence's stems,
    # never the previous sentence's): the tayammum passage
    # (الموسوعة الكويتية p.112) passed on "نية استباحة
    # الصلاة" in the PREVIOUS sentence (the Shafi'i-5
    # tayammum sentence), certifying the Hanbali tayammum 4
    # as a prayer-pillars list and suppressing the Hanbali
    # scoped fallback in General. That case passes through
    # the RUN rule (the previous sentence's run contains the
    # specific token), not through this fallback — the
    # fallback is sentence-bound on purpose: the funeral
    # Hanbali 6's introducing sentence ("وعند الحنابلة
    # أركانها ستة، قال المرداوي في الإنصاف:") does NOT name
    # الجنازة; the الجنازة in the PREVIOUS (Maliki) sentence
    # must not certify it for the funeral topic.
    s0_words = set(normalize_words(introducing))
    _s0_variants, s0_stems = _expand_variants(s0_words)
    for word in s0_words:
        s0_stems.update(normalize_tokens(word))
    if specific in s0_stems:
        return True
    # Passage inheritance: walk back through the preceding
    # sentences (nearest first); the first sentence with a
    # deciding run decides.
    if allow_inherit:
        sentences = _split_sentences(norm)
        idx = 0
        for i, (start, end) in enumerate(sentences):
            if start <= first_start < end:
                idx = i
                break
        else:
            idx = len(sentences) - 1 if sentences else 0
        for j in range(idx - 1, -1, -1):
            s_start, s_end = sentences[j]
            runs = _sentence_chain_runs(norm[s_start:s_end])
            decided = _runs_decide(runs, specific)
            if decided is not None:
                return decided
    return False
