"""Problem 3 tools: topic knowledge and extraction.

Split out of ``tools.py`` (Phase 2 refactor, 2026-12-09). Topic banks,
``extract_topic`` / ``canonical_topic`` and the extraction helpers —
moved whole, no behavior change.
"""
from __future__ import annotations

import re


KNOWN_TOPICS = [
    "photosynthesis",
    "cell biology",
    "cells",
    "algebra",
    "gravity",
    "evolution",
    "fractions",
    "water cycle",
    "periodic table",
    "chemistry",
    "mitosis",
    # Arabic notes (the same ten topics, Arabic keys).
    "التمثيل الضوئي",
    "الخلية",
    "الجبر",
    "الجاذبية",
    "التطور",
    "الكسور",
    "دورة الماء",
    "الجدول الدوري",
    "الكيمياء",
    "الانقسام الخلوي",
]


def is_arabic(text: str) -> bool:
    """True when the text contains Arabic script. Used to pick the
    reply language and the Arabic fallback templates."""
    return bool(text) and re.search(r"[\u0600-\u06FF]", text) is not None


# §94: stray tokens that are not part of the topic or the intent.
# A digit anywhere in a token marks it a test id / count
# ("91-2", "3", "2ب", "٧"), never a topic word — in Arabic and
# in English alike, and whether the digits are ASCII or
# Arabic-Indic.
_DIGIT_IN_TOKEN_RE = re.compile(r"[0-9٠-٩]")


def strip_stray_tokens(message: str) -> str:
    """Drop the tokens that are not part of the topic or the
    intent, before routing and topic extraction — by their
    SHAPE, not by a list of known ids:

    - parenthetical asides "(...)" / "（...）" — an aside, never
      the request ("علمني عن الجبر (91-2ب)" is a request about
      الجبر, the "(91-2ب)" is a test id);
    - a leading label ending in ":" when the label carries a
      digit ("Quiz 7:", "اختبار91-2:") — a test id in front of
      the real request, not the request itself. A label with no
      digit ("اختبار:") is left alone: it may BE the intent;
    - any remaining token that contains a digit ("91-2", "3",
      "2ب") — a test id or a count, never the topic.

    Counts and day numbers are read from the ORIGINAL message
    elsewhere (extract_days, _requested_quiz_count), so dropping
    them from this routing copy loses nothing. The original
    message is never rewritten — this is only the copy the
    router and the topic extractor read."""
    text = (message or "").strip()
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"（[^）]*）", " ", text)
    label = re.match(r"^[^:\n]{1,40}:\s*", text)
    if label and _DIGIT_IN_TOKEN_RE.search(label.group(0)):
        text = text[label.end():]
    words = [w for w in text.split()
             if not _DIGIT_IN_TOKEN_RE.search(w)]
    return " ".join(words).strip()


def _bank_lookup(bank: dict, topic: str):
    """Substring match on the lower-cased topic string, so a topic
    the LLM router phrases freely ("mitosis and meiosis") still
    finds the bank keyed "mitosis". First key in dict order wins."""
    text = (topic or "").strip().lower()
    for key, value in bank.items():
        if key in text:
            return value
    return None

# §106: function words that can never be part of a topic phrase —
# prepositions, pronouns, intent verbs, journey markers,
# politeness, articles. The extension in _extend_known_topic stops
# at the first of these, so "الجبر الخطي من الصفر" extends to
# "الجبر الخطي" and "اشرح لي الجبر" stays "الجبر".
_TOPIC_PHRASE_STOPS = frozenset({
    # Arabic prepositions / pronouns.
    "في", "من", "على", "عن", "إلى", "الي", "ل", "ب", "ك", "لي",
    "هو", "هي", "هذا", "هذه", "ذلك", "تلك",
    # Arabic intent verbs.
    "اشرح", "اشرحي", "علمني", "فهمني", "عرف", "عرّف", "شرح",
    "اختبرني", "امتحنني", "اسألني", "اسئلني", "ادرس", "أذاكر",
    "اذاكر", "أتعلم", "اتعلم", "أراجع", "اراجع", "ساعدني",
    "اعطني", "أعطني", "اعمل", "ممكن", "عايز", "عايزك",
    # Journey markers ("from zero to hero", "from scratch").
    "صفر", "الصفر", "زيرو", "هيرو", "البداية", "البدايه",
    "بداية", "بدايه",
    # Request modifiers ("briefly" and friends are not the topic).
    "باختصار", "بإختصار", "بإيجاز", "briefly", "short", "concise",
    # §106 (coordinator): intent nouns / duration words — "خطة
    # دراسة للجاذبية" is a study PLAN for gravity, not a topic
    # called "خطة دراسة الجاذبية", and "photosynthesis over
    # days" is a plan spanning days. Without these the
    # known-topic extension swallows the intent into the topic
    # and every downstream step (quiz "on it", the session's
    # last_topic, the plan itself) inherits the junk.
    "خطة", "دراسة", "جدول", "امتحان", "اختبار", "اسئلة",
    "أسئلة", "سؤال", "كويز", "مراجعة",
    "ايام", "أيام", "يوم", "يوما", "يومين", "اسابيع",
    "أسابيع", "اسبوع", "أسبوع", "ساعات", "ساعة", "دقائق",
    "دقيقة", "days", "day", "weeks", "week", "hours", "hour",
    "over", "plan", "quiz", "test", "exam", "questions",
    # Politeness.
    "فضلك", "سمحت",
    # English prepositions / articles / intent verbs / markers.
    "in", "on", "about", "of", "for", "to", "from", "the", "a",
    "an", "explain", "teach", "learn", "study", "what", "is",
    "how", "why", "take", "me", "zero", "hero", "scratch",
    "please",
})


def _extend_known_topic(lower: str, known: str) -> str:
    """§106: the known topic plus its adjacent content words.

    Finds the known topic's word-span in the message and takes up
    to 2 content words before it and up to 2 after it, stopping
    at the first _TOPIC_PHRASE_STOPS word or the message edge.
    "الجبر الخطي" → "الجبر الخطي"; "organic chemistry" →
    "organic chemistry"; "الجبر" on its own stays "الجبر".
    """
    words = lower.split()
    known_words = known.split()
    n = len(known_words)
    for i in range(len(words) - n + 1):
        if words[i:i + n] != known_words:
            continue
        start, end = i, i + n
        while start > 0 and start > i - 2 \
                and words[start - 1] not in _TOPIC_PHRASE_STOPS:
            start -= 1
        while end < len(words) and end < i + n + 2 \
                and words[end] not in _TOPIC_PHRASE_STOPS:
            end += 1
        return " ".join(words[start:end])
    return known


# Canonical topic for a raw topic string: the first known topic that
# appears in it, otherwise the raw string itself (title-cased).
# The لِـ + ال merge applies here too ("للجاذبية" is ل + الجاذبية):
# normalise word-initial لل to ال before matching, so a topic the
# LLM router phrases with a preposition still finds its bank.
def canonical_topic(raw: str) -> str:
    text = re.sub(r"\bلل", "ال", (raw or "").strip().lower())
    for topic in KNOWN_TOPICS:
        if topic in text:
            # §106: as in extract_topic — collapse to the known
            # topic only when nothing else in the string is a
            # content word ("الجبر" → "الجبر"); a qualifier
            # survives ("الجبر الخطي" stays "الجبر الخطي").
            rest = text.replace(topic, " ", 1).split()
            if not any(w not in _TOPIC_PHRASE_STOPS for w in rest):
                return topic
            return (raw or "").strip()
    return (raw or "").strip()


def _strip_trailing_stops(candidate: str) -> str:
    """§106: drop trailing _TOPIC_PHRASE_STOPS words from a
    captured topic ("اشرح لي X باختصار" → "X", never "X
    باختصار"). The known-topic branch already stops at these
    words via _extend_known_topic; the regex branches below
    capture the whole tail, so a request modifier would leak
    into the routed topic — and from there into the evidence
    gate, whose longest-token rule would then refuse real
    evidence over a word the evidence never has to contain.
    Never strips below one word."""
    candidate = (candidate or "").strip()
    while True:
        parts = candidate.split()
        if len(parts) > 1 and parts[-1] in _TOPIC_PHRASE_STOPS:
            candidate = " ".join(parts[:-1])
        else:
            return candidate


def extract_topic(message: str) -> str:
    """Best-effort topic extraction from a free-text message.

    Looks for a known topic first; otherwise takes the words after
    "about", "on", "for" or "of", or the whole message if it is short.
    Returns "" when nothing usable is found.

    Stray tokens (test ids, parentheticals, counts — see
    strip_stray_tokens) are dropped first, so "علمني عن الجبر
    (91-2ب)" yields الجبر instead of nothing.
    """
    text = strip_stray_tokens(message)
    lower = text.lower()
    # Word-initial لل is the preposition لِـ merged with the article
    # ("للجاذبية" = ل + الجاذبية): restore ال so known topics match.
    lower = re.sub(r"\bلل", "ال", lower)
    for topic in KNOWN_TOPICS:
        if topic in lower:
            # §106: a known topic is the HEAD of a longer phrase,
            # not the whole topic ("الجبر الخطي" is not "الجبر").
            # Extend the match with the adjacent content words
            # (up to 2 each side), stopping at the first function
            # word — see _TOPIC_PHRASE_STOPS. The regex branches
            # below still run when no known topic matched.
            return _extend_known_topic(lower, topic)
    m = re.search(
        r"(?:what is|what are|what's|define|meaning of|how does|how do)"
        r"\s+(?:the\s+)?([a-z][a-z ]{1,40}?)(?:\s*\?)?$",
        lower,
    )
    if m:
        candidate = m.group(1).strip()
        if candidate and candidate not in {"a", "an", "the", "me", "my", "it"}:
            return candidate
    # Arabic intent + topic: "اشرح X", "ما هو X؟", "اختبرني في X" —
    # X is Arabic words (letters U+0621-U+064A, so ؟ and ، do not
    # stick to the last word).
    m = re.search(
        r"(?:ما هو|ما هي|ما هى|اشرح(?: لي)?|عرف|عرّف|شرح|علمني|"
        r"فهمني|اختبرني في|امتحنني في|أسئلة عن|اسئلة عن)\s+"
        r"([\u0621-\u064A][\u0621-\u064A ]{1,40}?)"
        r"(?:\s*[؟?]\s*)?$",
        lower,
    )
    if m:
        candidate = m.group(1).strip()
        candidate = re.sub(r"\s+(من فضلك|لو سمحت)$", "", candidate)
        # §94: "علمني عن X" — the preposition is not part of the
        # topic. The English branch below strips its leading
        # preposition ("on it" -> "it") the same way; the Arabic
        # branch never did, so "علمني عن التكامل" came back as
        # the topic "عن التكامل".
        candidate = re.sub(r"^(عن|حول|في|على|من)\s+", "", candidate)
        candidate = _strip_trailing_stops(candidate)
        if candidate and candidate not in {"ال", "هذا", "هذه", "ذلك"}:
            return candidate
    m = re.search(
        r"(?:about|on|for|of|explain|study|quiz|plan)\s+"
        r"([a-z][a-z ]{1,40}?)(?:\s+over|\s+in|\s+for|\s*$|\?)",
        lower,
    )
    if m:
        candidate = m.group(1).strip()
        # Drop trailing filler words.
        candidate = re.sub(r"\s+(please|today|tomorrow)$", "", candidate)
        # "quiz on it" must not become a topic: strip a leading
        # preposition ("on it" -> "it") and reject pronouns / filler
        # on their own, so the router falls back to the session topic.
        candidate = re.sub(r"^(on|about|for|of)\s+", "", candidate)
        if candidate and candidate not in {
                "a", "an", "the", "me", "my", "it", "this", "that",
                "them", "this one", "that one"}:
            return candidate
    # Arabic preposition + topic: "أسئلة عن X", "خطة لـ X".
    m = re.search(
        r"(?:عن|حول|في|على|من)\s+"
        r"([\u0621-\u064A][\u0621-\u064A ]{1,40}?)"
        r"(?:\s+في|\s+على|\s*[؟?]\s*)?$",
        lower,
    )
    if m:
        candidate = m.group(1).strip()
        candidate = re.sub(r"\s+(من فضلك|لو سمحت)$", "", candidate)
        # §106: the group can itself start with a preposition
        # when the message has two in a row ("من في X" — the
        # regex takes "من" as its preposition and "في X" as the
        # group). A topic never starts with a preposition, so
        # strip one (same §94 pattern as the intent branch).
        candidate = re.sub(r"^(عن|حول|في|على|من)\s+", "", candidate)
        candidate = _strip_trailing_stops(candidate)
        if candidate and candidate not in {
                "هذا", "هذه", "ذلك", "تلك", "هذا الموضوع"}:
            return candidate
    # A short bare message ("quantum computing") is itself the topic —
    # but only as a multi-word phrase: a single unknown word such as
    # "asdfqwer" is gibberish, not a topic. Single-word topics are
    # already caught above by the known-topic check.
    words = re.sub(r"[^a-z\u0621-\u064A ]", "", lower).strip()
    _intent_words = {"make", "give", "help", "explain", "quiz", "plan",
                     "study", "test", "ask", "tell", "show", "need",
                     "want", "can", "you", "me", "i", "a", "an", "the",
                     "please", "for", "on", "about", "to", "do", "my",
                     "create", "generate", "get", "start",
                     "اشرح", "اختبر", "امتحن", "اسألني", "اسئلني",
                     "خطة", "جدول", "ادرس", "علمني", "فهمني", "عرف",
                     "شرح", "أسئلة", "اسئلة", "اختبار", "امتحان",
                     "سؤال", "أعطني", "اعطني", "ممكن", "كويز",
                     "اعمل", "عليه", "عليها",
                     # Vague-study words, not topics ("ساعدني أذاكر"
                     # is a request with no topic, not a topic), and
                     # language qualifiers ("بالعربي" = "in Arabic").
                     "ساعدني", "أذاكر", "اذاكر", "أتعلم", "اتعلم",
                     "أراجع", "اراجع", "مذاكرة", "بالعربي", "بالعربية"}
    if words and 2 <= len(words.split()) <= 4 and len(words) <= 40 \
            and not (set(words.split()) & _intent_words):
        return words
    return ""


def extract_days(message: str) -> int:
    # §96 (F5, live): a duration comes ONLY from an explicit
    # duration phrase — a number next to a days word. The number
    # must START at a word boundary: a digit glued to a preceding
    # word ("اختبار95", "خطة95 يوم") is a test id / label, never
    # a duration — without the boundary "خطة95 يوم" read 95 as
    # 95 days (clamped to 14). "5 أيام" and "5-day plan" still
    # read as 5; a bare "95" with no days word never did.
    m = re.search(r"(?<!\w)(\d+)[\s-]*(?:days?|day|أيام|يوم)",
                  (message or "").lower())
    if m:
        return max(1, min(int(m.group(1)), 14))
    return 3


def extract_level(message: str) -> str:
    lower = (message or "").lower()
    for level in ("beginner", "intermediate", "advanced"):
        if level in lower:
            return level
    for level, ar in (("beginner", "مبتدئ"), ("intermediate", "متوسط"),
                      ("advanced", "متقدم")):
        if ar in lower:
            return level
    return "beginner"
