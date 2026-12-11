"""Live Multi-Library Arabic RAG — search-topic extraction
(retrieval fix, 2026-12-08).

The reported failure: the question "قارن بين أقوال العلماء في
شروط صحة البيع" went VERBATIM to both providers, so the
instruction words (قارن، أقوال، العلماء، في) became search
terms and on-topic passages fell below the providers' top 10,
where the limit truncated them. The abstention guard then
fired correctly on off-topic evidence — the retrieval was the
failure, not the guard.

This module extracts the SEARCH TOPIC from the question
before searching: the instruction scaffolding is stripped
and only the topic phrase is searched. It is the
libraries-side equivalent of §102's ``_resolve_topic`` in
``problem3_agent/agent.py`` — with one deliberate difference:
``_resolve_topic`` returns the FULL message when it names its
own subject, because tutor prompts work on full questions.
Libraries cannot do that: providers do keyword search, so
instruction words pollute retrieval. Libraries need actual
stripping; §102 supplies only the scaffolding /
substantiveness machinery, not the return value.

Structural scaffolding-pattern stripping, NOT a hardcoded
word list: the frames are the closed class of intent verbs
and question frames, anchored to the START of the question,
plus trailing request modifiers. The topic itself is never
enumerated — any unlisted topic survives, because only the
leading frame and trailing modifiers are removed.

The returned topic is in NORMALISED spelling (see
``normalize.normalize_arabic``): providers already match
normalised text better, and ranking normalises anyway. The
user-facing question is never touched — prompts keep the
original, so the comparison intent ("قارن") still reaches
the LLM. Only search + ranking + facet-query construction
use the topic.

Fallback: when nothing substantive remains after stripping
("قارن بين أقوال العلماء", "اشرح أكتر"), the normalised FULL
question is returned — extraction failure degrades to exactly
today's behaviour, never worse. Empty input returns "".
"""
from __future__ import annotations

import re

from .normalize import normalize_arabic, normalize_tokens

# -- leading frames ------------------------------------------------------
# Each pattern is anchored ^ and applied once, in order, longest /
# most specific first. A frame is an intent verb (or question
# opener) plus the optional scholar phrase it introduces
# ("أقوال العلماء", "آراء الفقهاء") plus the preposition that
# joins it to the topic. All parts are optional except the
# opener itself, so "قارن…" and "قارن بين أقوال العلماء في…"
# both strip to the topic.
#
# The bare masdar "شرح" is deliberately NOT an imperative:
# "شرح البخاري" is a book title, not a request to explain.
_SCHOLAR_PHRASE = (
    r"(اقوال|اراء|مواقف)?\s*"
    r"(العلماء|الفقهاء|المذاهب|الائمه)?\s*"
    r"(في|حول|عن|بين)?\s*"
)
_LEADING_FRAMES = [
    # Compare: "قارن بين أقوال العلماء في X" -> X.
    re.compile(r"^قارن\s+(بين\s+)?" + _SCHOLAR_PHRASE),
    # Question openers: "ما حكم X" -> X, "ما الفرق بين X و Y"
    # -> "X و Y" (the joining و is kept), "ما قول العلماء في
    # X" -> X.
    re.compile(
        r"^ما\s+(هو|هي|حكم|قول|راي|معني|تعريف|الفرق بين)\s*"
        + r"(العلماء|الفقهاء|المذاهب|الائمه)?\s*"
        + r"(في|عن|حول)?\s*"),
    re.compile(r"^هل\s+"),
    # Imperatives: "اشرح X", "لخص آراء الفقهاء في X",
    # "ابحث عن X" -> X.
    re.compile(
        r"^(اشرح|اشرحي|عرف|فسر|بين|وضح|اذكر|لخص|اختصر|ابحث|"
        r"علمني|اخبرني|حدثني|تكلم)\s+(لي\s+)?"
        + _SCHOLAR_PHRASE),
    re.compile(r"^(اسئله|سؤال)\s+(عن|حول|في)\s+"),
    # English (secondary — the corpus is Arabic): the same
    # shapes, so an English-framed question still searches
    # its topic.
    re.compile(
        r"^(compare|contrast)\s+(the\s+)?"
        r"(opinions|views|positions)?\s*"
        r"(of\s+(scholars|jurists))?\s*(on|about)?\s*"),
    re.compile(
        r"^what\s+(is|are)\s+(the\s+)?"
        r"(ruling|opinion|meaning|definition|difference between)\s*"
        r"(on|about|of)?\s*"),
    # Bare "What is X?" — after the specific frame above, so
    # "What is the ruling on riba?" still strips to "riba"
    # through the ruling frame, not to "the ruling on riba".
    re.compile(r"^what\s+(is|are)\s+(the\s+)?"),
    re.compile(
        r"^(explain|define|describe|discuss|summarize|summarise|"
        r"clarify)\s+"),
]

# A leading preposition left behind by a frame that did not
# consume it ("اشرح في X" is already consumed by the frame;
# this is the safety net). Stripped ONLY when a frame was
# stripped — a bare topic starting with في ("في ظلال القرآن")
# keeps it.
_LEADING_PREPOSITION = re.compile(r"^(في|عن|حول|على|من)\s+")

# Trailing request modifiers — the same idea as
# _strip_trailing_stops in problem3_agent/tools.py: they frame
# the request, they never name its subject.
_TRAILING_MODIFIERS = re.compile(
    r"\s+(باختصار|بالتفصيل|بايجاز|ببساطه|من فضلك|لو سمحت)$")
_TRAILING_MODIFIERS_EN = re.compile(
    r"\s+(please|in short|in detail|briefly)$")
_TRAILING_PUNCT = "?!.,;"


def _scaffold_tokens() -> frozenset[str]:
    """Tokens that carry no subject matter of their own, built
    the §102 way — ``normalize_tokens`` over small local phrase
    lists, so the set holds the STEMMED forms the
    substantiveness test actually sees: (i) intent-verb tokens,
    (ii) the frames' own nouns (they only flip the verdict when
    NOTHING ELSE remains, so a medial "العلماء" in a real topic
    such as "مكانة العلماء في الإسلام" is unaffected), (iii)
    continuations / anaphora / modifiers."""
    phrases = [
        # (i) intent verbs + question openers.
        "قارن اشرح اشرحي عرف فسر بين وضح اذكر لخص اختصر ابحث "
        "علمني اخبرني حدثني تكلم اسئله سؤال ما هو هي حكم قول "
        "راي معني تعريف الفرق هل compare contrast what is are "
        "ruling opinion meaning definition difference explain "
        "define describe discuss summarize summarise clarify",
        # (ii) the frames' own nouns.
        "اقوال اراء مواقف العلماء الفقهاء المذاهب الائمه "
        "opinions views positions scholars jurists",
        # (iii) continuations / anaphora / modifiers.
        "اكتر اكثر كمان كمل تابع استمر الموضوع ده دي دا دول "
        "عنه عنها فيه فيها عليه عليها لي ليه ايه باختصار بايجاز "
        "بالتفصيل ببساطه اختصار ايجاز تفصيل بساطه من فضلك لو سمحت "
        "please short brief detail simply in",
    ]
    out: set[str] = set()
    for phrase in phrases:
        out.update(normalize_tokens(phrase))
    return frozenset(out)


_SCAFFOLD_TOKENS = _scaffold_tokens()


def _strip_trailing(text: str) -> str:
    """One trailing request modifier, then trailing punctuation
    and whitespace."""
    text = _TRAILING_MODIFIERS.sub("", text)
    text = _TRAILING_MODIFIERS_EN.sub("", text)
    return text.rstrip(_TRAILING_PUNCT).strip()


def extract_search_topic(question: str) -> str:
    """The search topic for `question`, in normalised spelling
    — or the normalised full question when stripping leaves
    nothing substantive. "" only for empty / whitespace input.

    The original question is never mutated; callers keep it
    for prompts, coverage notes and payloads, and use this
    return ONLY for search + ranking + facet queries."""
    if not question or not question.strip():
        return ""
    full = normalize_arabic(question)
    remainder = full
    stripped = False
    for frame in _LEADING_FRAMES:
        m = frame.match(remainder)
        if m and m.end() > 0:
            remainder = remainder[m.end():]
            stripped = True
    if stripped:
        m = _LEADING_PREPOSITION.match(remainder)
        if m:
            remainder = remainder[m.end():]
    remainder = _strip_trailing(remainder)
    if remainder:
        content = set(normalize_tokens(remainder)) - _SCAFFOLD_TOKENS
        if content:
            return remainder
    # Degenerate: the question was all scaffolding, or no frame
    # matched a bare topic — search the full question, exactly
    # as before this fix.
    return _strip_trailing(full)
