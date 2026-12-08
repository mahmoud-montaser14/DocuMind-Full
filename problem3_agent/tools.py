"""Tools for the Problem 3 study assistant.

Each tool is a plain function: it takes its inputs, returns a dict.
No tool calls the LLM directly for its structure — the LLM is only
used (in agent.py) to *enrich* the content of explain_topic and
generate_quiz, and only when a key is present. Every tool has a
deterministic template/bank fallback, so the agent works with no key.
"""
from __future__ import annotations

import re

# --- Topic knowledge -------------------------------------------------
# Small built-in banks keyed by topic keywords. Matching is by
# substring on the lower-cased topic string, so "photosynthesis" and
# "the photosynthesis process" both hit the same bank.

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


# Sub-topics per known topic, used to fill the day-by-day plan.
PLAN_SUBTOPICS = {
    "photosynthesis": [
        "What photosynthesis is and why plants need it",
        "Light-dependent reactions and chlorophyll",
        "The Calvin cycle and glucose production",
        "Factors that affect the rate of photosynthesis",
    ],
    "cells": [
        "What a cell is and cell theory",
        "Cell organelles and what each one does",
        "Plant cells vs animal cells",
        "How cells get energy",
    ],
    "cell biology": [
        "What a cell is and cell theory",
        "Cell organelles and what each one does",
        "Plant cells vs animal cells",
        "How cells get energy",
    ],
    "algebra": [
        "Variables, expressions and equations",
        "Solving linear equations",
        "Factoring and quadratics",
        "Word problems and practice",
    ],
    "gravity": [
        "What gravity is and Newton's law",
        "Mass, weight and free fall",
        "Orbits and the Moon",
        "Gravity in everyday life",
    ],
    "evolution": [
        "What evolution is and natural selection",
        "Variation and adaptation",
        "Evidence for evolution: fossils and DNA",
        "Speciation and common misconceptions",
    ],
    "fractions": [
        "What a fraction means: numerator and denominator",
        "Equivalent fractions and simplifying",
        "Adding and subtracting fractions",
        "Multiplying and dividing fractions",
    ],
    "water cycle": [
        "Evaporation and transpiration",
        "Condensation and clouds",
        "Precipitation and collection",
        "The water cycle in nature",
    ],
    "periodic table": [
        "How the periodic table is organised",
        "Groups and periods",
        "Metals, non-metals and metalloids",
        "Trends: reactivity and atomic size",
    ],
    "chemistry": [
        "Atoms, elements and compounds",
        "Chemical bonds",
        "Chemical reactions and equations",
        "Acids, bases and pH",
    ],
    "mitosis": [
        "What mitosis is and why cells divide",
        "The stages of mitosis: prophase to telophase",
        "Mitosis vs meiosis",
        "Where mitosis happens: growth and repair",
    ],
}

GENERIC_SUBTOPICS = [
    "Introduction and key vocabulary",
    "Core concepts and how they fit together",
    "Worked examples and common mistakes",
    "Practice, self-testing and review",
]

# Arabic sub-topics, mirroring PLAN_SUBTOPICS key for key (§95):
# an Arabic request gets Arabic plan CONTENT, not an English
# template wearing Arabic headers — live, an Arabic plan's cells
# read "Introduction to Variables and Expressions". The bank is
# small (11 topics), so it is translated by hand and stays
# deterministic: no LLM call, no per-topic special case — the
# message's language decides, the same rule as everywhere else
# (decision 85), and the topic (either language) picks the row.
PLAN_SUBTOPICS_AR = {
    "photosynthesis": [
        "ما هو التمثيل الضوئي ولماذا تحتاجه النباتات",
        "التفاعلات المعتمدة على الضوء والكلوروفيل",
        "دورة كالفن وإنتاج الجلوكوز",
        "العوامل المؤثرة في معدل التمثيل الضوئي",
    ],
    "cells": [
        "ما هي الخلية ونظرية الخلية",
        "عضيات الخلية ووظيفة كل منها",
        "الخلايا النباتية مقابل الخلايا الحيوانية",
        "كيف تحصل الخلايا على الطاقة",
    ],
    "cell biology": [
        "ما هي الخلية ونظرية الخلية",
        "عضيات الخلية ووظيفة كل منها",
        "الخلايا النباتية مقابل الخلايا الحيوانية",
        "كيف تحصل الخلايا على الطاقة",
    ],
    "algebra": [
        "المتغيرات والتعابير والمعادلات",
        "حل المعادلات الخطية",
        "التحليل والمعادلات التربيعية",
        "المسائل اللفظية والتدريب",
    ],
    "gravity": [
        "ما هي الجاذبية وقانون نيوتن",
        "الكتلة والوزن والسقوط الحر",
        "المدارات والقمر",
        "الجاذبية في الحياة اليومية",
    ],
    "evolution": [
        "ما هو التطور والانتقاء الطبيعي",
        "التنوع والتكيف",
        "أدلة التطور: الحفريات والحمض النووي",
        "تكون الأنواع والمفاهيم الخاطئة الشائعة",
    ],
    "fractions": [
        "ما معنى الكسر: البسط والمقام",
        "الكسور المتكافئة والتبسيط",
        "جمع الكسور وطرحها",
        "ضرب الكسور وقسمتها",
    ],
    "water cycle": [
        "التبخر والنتح",
        "التكثف والسحب",
        "الهطول والتجميع",
        "دورة الماء في الطبيعة",
    ],
    "periodic table": [
        "كيف ينظم الجدول الدوري",
        "المجموعات والدورات",
        "الفلزات واللافلزات وأشباه الفلزات",
        "الاتجاهات: النشاط الكيميائي والحجم الذري",
    ],
    "chemistry": [
        "الذرات والعناصر والمركبات",
        "الروابط الكيميائية",
        "التفاعلات والمعادلات الكيميائية",
        "الأحماض والقواعد والرقم الهيدروجيني",
    ],
    "mitosis": [
        "ما هو الانقسام الخلوي ولماذا تنقسم الخلايا",
        "مراحل الانقسام الخلوي: من الطور التمهيدي إلى الطور النهائي",
        "الانقسام الخلوي مقابل الانقسام الاختزالي",
        "أين يحدث الانقسام الخلوي: النمو والإصلاح",
    ],
}

GENERIC_SUBTOPICS_AR = [
    "مقدمة والمفردات الأساسية",
    "المفاهيم الأساسية وكيف ترتبط ببعضها",
    "أمثلة محلولة وأخطاء شائعة",
    "تدريب واختبار ذاتي ومراجعة",
]

# The Arabic bank is keyed by the English topic names AND the
# Arabic ones, so a topic in either language finds its row:
# canonical_topic returns the name as it appeared in the
# message ("fractions" or "الكسور"), and the language — not the
# topic's spelling — decides which bank is read.
_TOPIC_AR = {
    "photosynthesis": "التمثيل الضوئي",
    "cells": "الخلية",
    "algebra": "الجبر",
    "gravity": "الجاذبية",
    "evolution": "التطور",
    "fractions": "الكسور",
    "water cycle": "دورة الماء",
    "periodic table": "الجدول الدوري",
    "chemistry": "الكيمياء",
    "mitosis": "الانقسام الخلوي",
}
PLAN_SUBTOPICS_AR.update(
    {_TOPIC_AR[k]: v for k, v in PLAN_SUBTOPICS_AR.items()
     if k in _TOPIC_AR})


def study_plan(topic: str, days: int = 3, level: str = "beginner",
               language: str | None = None) -> dict:
    """Return a day-by-day study plan for a topic.

    Deterministic: sub-topics come from PLAN_SUBTOPICS (or the generic
    list for an unknown topic), each day has activities and a review
    slot. No LLM call is made for plans. `language` ("ar" / "en")
    is the message's language — the caller passes it, so an Arabic
    request gets Arabic plan content (sub-topics, activities,
    review, tip) from the Arabic bank, not the English template
    with Arabic headers. When omitted, the topic's own language
    decides.
    """
    topic = canonical_topic(topic) or "general study"
    ar = (language or ("ar" if is_arabic(topic) else "en")) == "ar"
    if ar:
        subs = _bank_lookup(PLAN_SUBTOPICS_AR, topic) \
            or GENERIC_SUBTOPICS_AR
        acts_last = [
            "مراجعة: {sub}",
            "حل مجموعة تدريبات متنوعة على كل ما سبق",
            "اكتب ملخصاً من صفحة واحدة من ذاكرتك",
        ]
        acts_advanced = [
            "اقرأ: {sub}",
            "حل مثالين صعبين بدون الرجوع للملاحظات",
            "اشرح الفكرة بكلماتك الخاصة",
        ]
        acts_default = [
            "اقرأ: {sub}",
            "دوّن ملاحظات قصيرة بكلماتك الخاصة",
            "جرّب 5 أسئلة تدريبية على هذا الجزء",
        ]
        review_later = "خصص 10 دقائق لمراجعة ملاحظات الأمس"
        review_first = "لا مراجعة بعد — هذا هو اليوم الأول"
        tip = ("جلسات قصيرة يومياً أفضل من جلسة حفظ واحدة طويلة. "
               "إذا شعرت أن اليوم سهل جداً، انتقل لليوم التالي مبكراً.")
    else:
        subs = _bank_lookup(PLAN_SUBTOPICS, topic) or GENERIC_SUBTOPICS
        acts_last = [
            "Review: {sub}",
            "Do a mixed practice set on everything so far",
            "Write a one-page summary from memory",
        ]
        acts_advanced = [
            "Read: {sub}",
            "Work through two hard examples without notes",
            "Teach the idea back in your own words",
        ]
        acts_default = [
            "Read: {sub}",
            "Take short notes in your own words",
            "Try 5 practice questions on this part",
        ]
        review_later = "Spend 10 minutes reviewing yesterday's notes"
        review_first = "No review yet — this is day 1"
        tip = ("Short daily sessions beat one long cram session. "
               "If a day feels too easy, move to the next day early.")
    plan_days = []
    for day in range(1, days + 1):
        sub = subs[(day - 1) % len(subs)]
        if day == days:
            templates = acts_last
        elif level == "advanced":
            templates = acts_advanced
        else:
            templates = acts_default
        plan_days.append({
            "day": day,
            "topic": sub,
            "activities": [t.format(sub=sub) for t in templates],
            "review": review_later if day > 1 else review_first,
        })
    return {
        "topic": topic,
        "days": days,
        "level": level,
        "plan": plan_days,
        "tip": tip,
    }


# --- Explanations ----------------------------------------------------

EXPLAIN_BANK = {
    "photosynthesis": {
        "definition": "Photosynthesis is the process by which green "
                      "plants, algae and some bacteria use sunlight, "
                      "water and carbon dioxide to make glucose and "
                      "release oxygen.",
        "key_points": [
            "It happens in chloroplasts, using the pigment chlorophyll.",
            "Light-dependent reactions capture sunlight energy.",
            "The Calvin cycle uses that energy to build glucose from CO2.",
            "Overall: 6CO2 + 6H2O + light -> C6H12O6 + 6O2.",
        ],
        "example": "A leaf in sunlight takes in CO2 through its "
                   "stomata and water from its roots, and produces "
                   "the glucose the plant uses for growth.",
        "common_mistake": "Saying plants get their food from the "
                          "soil. They get minerals from soil, but "
                          "their food (glucose) is made by "
                          "photosynthesis.",
    },
    "gravity": {
        "definition": "Gravity is the force that attracts any two "
                      "masses towards each other. On Earth it pulls "
                      "objects towards the planet's centre.",
        "key_points": [
            "Newton's law: the force grows with the masses and "
            "shrinks with distance squared.",
            "Mass is how much matter something has; weight is the "
            "force of gravity on that mass.",
            "In free fall, objects accelerate at about 9.8 m/s^2 "
            "near Earth's surface, whatever their mass.",
        ],
        "example": "Drop a feather and a hammer on the Moon (no air) "
                   "and they land at the same time — Apollo 15 "
                   "demonstrated this.",
        "common_mistake": "Confusing mass and weight: your mass is "
                          "the same on the Moon, your weight is about "
                          "one sixth of Earth's.",
    },
    "algebra": {
        "definition": "Algebra is the branch of maths that uses "
                      "letters (variables) to stand for unknown "
                      "numbers, so you can write general rules and "
                      "solve equations.",
        "key_points": [
            "A variable is a letter that stands for a number.",
            "An equation says two expressions are equal.",
            "Whatever you do to one side of an equation, do to the other.",
            "Solving means isolating the variable on one side.",
        ],
        "example": "If 2x + 3 = 11, subtract 3 from both sides "
                   "(2x = 8), then divide by 2: x = 4.",
        "common_mistake": "Forgetting to apply an operation to both "
                          "sides — e.g. subtracting 3 from the left "
                          "only and getting 2x = 11.",
    },
    "fractions": {
        "definition": "A fraction is a part of a whole, written as "
                      "one number over another: the numerator (top) "
                      "counts the parts, the denominator (bottom) "
                      "says how many parts make the whole.",
        "key_points": [
            "The denominator can never be zero.",
            "Equivalent fractions name the same value (1/2 = 2/4).",
            "To add fractions, first make the denominators equal.",
            "Multiplying fractions: multiply straight across.",
        ],
        "example": "1/2 of a pizza plus 1/4 of a pizza is 3/4: "
                   "convert to 2/4 + 1/4 = 3/4.",
        "common_mistake": "Adding the denominators as well as the "
                          "numerators: 1/2 + 1/4 is 3/4, not 2/6.",
    },
    "evolution": {
        "definition": "Evolution is change in the inherited traits "
                      "of a population over generations, driven "
                      "mainly by natural selection.",
        "key_points": [
            "Individuals vary; some variations help survival.",
            "Better-adapted individuals leave more offspring.",
            "Over many generations the population changes.",
            "Evidence comes from fossils, DNA and observed selection.",
        ],
        "example": "Peppered moths: dark moths became common in "
                   "polluted areas because birds could not see them "
                   "on sooty trees.",
        "common_mistake": "Saying individuals evolve. Populations "
                          "evolve over generations; an individual "
                          "does not change its genes during its life.",
    },
    "cells": {
        "definition": "A cell is the smallest unit of life. All "
                      "living things are made of one or more cells.",
        "key_points": [
            "The nucleus holds the DNA and controls the cell.",
            "Mitochondria release energy by respiration.",
            "The cell membrane controls what enters and leaves.",
            "Plant cells also have a cell wall and chloroplasts.",
        ],
        "example": "A muscle cell has many mitochondria because it "
                   "needs a lot of energy to contract.",
        "common_mistake": "Saying plant and animal cells are the "
                          "same — plant cells have a cell wall, "
                          "chloroplasts and a large vacuole.",
    },
    "mitosis": {
        "definition": "Mitosis is the division of one body cell into "
                      "two genetically identical daughter cells, used "
                      "for growth and repair.",
        "key_points": [
            "One cell divides into two identical daughter cells.",
            "The daughter cells have the same number of chromosomes "
            "as the parent cell.",
            "Mitosis is used for growth, repair and replacement — "
            "not for making sex cells (that is meiosis).",
        ],
        "example": "A cut in your skin heals because nearby cells "
                   "divide by mitosis to replace the damaged ones.",
        "common_mistake": "Mixing up mitosis and meiosis: mitosis "
                          "makes identical body cells, while meiosis "
                          "makes four different sex cells with half "
                          "the chromosomes.",
    },
    "water cycle": {
        "definition": "The water cycle is the continuous movement of "
                      "water between the Earth and the atmosphere, "
                      "through evaporation, condensation and "
                      "precipitation.",
        "key_points": [
            "The Sun's heat evaporates water from seas, lakes and land.",
            "Water vapour cools and condenses into clouds.",
            "Water falls back as precipitation and collects again.",
        ],
        "example": "A puddle dries up on a sunny day (evaporation), "
                   "clouds form, and later it rains (precipitation).",
        "common_mistake": "Thinking the water cycle uses water up — "
                          "the same water is recycled again and again.",
    },
    "periodic table": {
        "definition": "The periodic table organises all known chemical "
                      "elements by atomic number, in rows and columns "
                      "that group elements with similar properties.",
        "key_points": [
            "Elements are ordered by atomic number (number of protons).",
            "Columns (groups) share similar chemical properties.",
            "Rows (periods) show the number of electron shells.",
        ],
        "example": "Sodium and potassium are in the same group, so "
                   "both react violently with water.",
        "common_mistake": "Reading across a row as if elements in a "
                          "row are similar — similarity runs down a "
                          "group, not across a period.",
    },
    "chemistry": {
        "definition": "Chemistry is the study of matter: what "
                      "substances are made of, how they behave, and "
                      "how they change into other substances.",
        "key_points": [
            "All matter is made of atoms, which combine into molecules.",
            "A chemical change makes new substances; a physical change "
            "does not.",
            "Acids, bases and salts are three big families of compounds.",
        ],
        "example": "Burning wood is a chemical change: wood and "
                   "oxygen become ash, smoke and carbon dioxide.",
        "common_mistake": "Confusing melting (a physical change) with "
                          "a chemical reaction — melted ice is still "
                          "water.",
    },
    "cell biology": {
        "definition": "A cell is the smallest unit of life. All "
                      "living things are made of one or more cells.",
        "key_points": [
            "The nucleus holds the DNA and controls the cell.",
            "Mitochondria release energy by respiration.",
            "The cell membrane controls what enters and leaves.",
            "Plant cells also have a cell wall and chloroplasts.",
        ],
        "example": "A muscle cell has many mitochondria because it "
                   "needs a lot of energy to contract.",
        "common_mistake": "Saying plant and animal cells are the "
                          "same — plant cells have a cell wall, "
                          "chloroplasts and a large vacuole.",
    },
}


def explain_topic(topic: str) -> dict:
    """Return a short structured explanation for a topic.

    Deterministic template: definition, key points, example, common
    mistake. Unknown topics get the generic template filled with the
    topic name — never an invented fact about the topic.
    """
    topic = canonical_topic(topic) or "this topic"
    bank = _bank_lookup(EXPLAIN_BANK, topic)
    if bank is not None:
        return {"topic": topic, **bank}
    if is_arabic(topic):
        # Arabic generic template: same shape as the English one,
        # in Arabic — an Arabic topic with no bank still gets an
        # Arabic answer, not an English template around an Arabic name.
        return {
            "topic": topic,
            "definition": f"{topic} هو الموضوع الذي سألت عنه. ابدأ "
                          "بتعلم مفرداته الأساسية، ثم أفكاره الرئيسية، "
                          "ثم الأمثلة المحلولة.",
            "key_points": [
                f"تعلم المصطلحات الأساسية المستخدمة في {topic}.",
                f"افهم الأفكار الرئيسية في {topic} وكيف ترتبط ببعضها.",
                f"تدرّب على أمثلة عن {topic} وتحقق من إجاباتك.",
            ],
            "example": f"حل مثالاً محلولاً عن {topic} خطوة بخطوة، "
                       "ثم جرّب مثالاً مشابهاً بنفسك.",
            "common_mistake": f"المرور على {topic} بسرعة دون اختبار "
                              "نفسك — اختبر نفسك بعد كل جزء بدلاً من "
                              "إعادة القراءة فقط.",
        }
    return {
        "topic": topic,
        "definition": f"{topic.title()} is the topic you asked about. "
                      "Start by learning its key vocabulary, then its "
                      "core ideas, then worked examples.",
        "key_points": [
            f"Learn the key terms used in {topic}.",
            f"Understand the core ideas behind {topic} and how they connect.",
            f"Practise with examples of {topic} and check your answers.",
        ],
        "example": f"Work through one worked example of {topic} step "
                   "by step, then try a similar one on your own.",
        "common_mistake": f"Rushing through {topic} without testing "
                          "yourself — quiz yourself after each part "
                          "instead of only re-reading.",
    }


# --- Quiz ------------------------------------------------------------

# Each question: question, options (4), correct (0-based index),
# explanation. Banks are small by design — see the limitations in
# evaluation.md.
QUIZ_BANK = {
    "photosynthesis": [
        {
            "question": "Where in a plant cell does photosynthesis mainly take place?",
            "options": ["Mitochondria", "Chloroplast", "Nucleus", "Vacuole"],
            "correct": 1,
            "explanation": "Chloroplasts contain chlorophyll, the pigment that captures sunlight.",
        },
        {
            "question": "Which gas do plants take in for photosynthesis?",
            "options": ["Oxygen", "Nitrogen", "Carbon dioxide", "Hydrogen"],
            "correct": 2,
            "explanation": "Plants take in CO2 and use it in the Calvin cycle to build glucose.",
        },
        {
            "question": "What is the main product of photosynthesis that the plant uses for energy and growth?",
            "options": ["Oxygen", "Glucose", "Water", "Chlorophyll"],
            "correct": 1,
            "explanation": "Glucose is the sugar the plant makes; oxygen is released as a by-product.",
        },
    ],
    "gravity": [
        {
            "question": "What happens to the gravitational force between two objects if the distance between them doubles?",
            "options": ["It doubles", "It halves", "It becomes one quarter", "It stays the same"],
            "correct": 2,
            "explanation": "Force falls with distance squared, so doubling distance gives 1/4 of the force.",
        },
        {
            "question": "What is the difference between mass and weight?",
            "options": ["They are the same thing", "Mass is how much matter there is; weight is the force of gravity on it", "Weight is measured in kilograms, mass in newtons", "Mass changes on the Moon, weight does not"],
            "correct": 1,
            "explanation": "Mass is constant; weight depends on the local gravity.",
        },
        {
            "question": "Near Earth's surface, objects in free fall accelerate at about:",
            "options": ["1.6 m/s^2", "9.8 m/s^2", "3.7 m/s^2", "0 m/s^2"],
            "correct": 1,
            "explanation": "g is about 9.8 m/s^2 near Earth, whatever the object's mass.",
        },
    ],
    "algebra": [
        {
            "question": "Solve for x: 2x + 3 = 11",
            "options": ["x = 3", "x = 4", "x = 5", "x = 7"],
            "correct": 1,
            "explanation": "Subtract 3 from both sides (2x = 8), then divide by 2: x = 4.",
        },
        {
            "question": "What is the value of 3x when x = 4?",
            "options": ["7", "12", "34", "1"],
            "correct": 1,
            "explanation": "3 times 4 is 12.",
        },
        {
            "question": "Which of these is an equation?",
            "options": ["3x + 2", "x = 5", "7 + y", "2a - b"],
            "correct": 1,
            "explanation": "An equation has an equals sign; the others are expressions.",
        },
    ],
    "fractions": [
        {
            "question": "What is 1/2 + 1/4?",
            "options": ["2/6", "3/4", "1/6", "2/4"],
            "correct": 1,
            "explanation": "Convert to 2/4 + 1/4 = 3/4. Never add the denominators.",
        },
        {
            "question": "Which fraction is equivalent to 1/2?",
            "options": ["2/3", "3/4", "2/4", "1/3"],
            "correct": 2,
            "explanation": "2/4 simplifies to 1/2.",
        },
        {
            "question": "What is 2/3 of 12?",
            "options": ["6", "8", "4", "18"],
            "correct": 1,
            "explanation": "12 divided by 3 is 4, times 2 is 8.",
        },
    ],
    "evolution": [
        {
            "question": "What is the main mechanism of evolution?",
            "options": ["Mutation only", "Natural selection", "Migration only", "Fossils"],
            "correct": 1,
            "explanation": "Natural selection: better-adapted individuals leave more offspring.",
        },
        {
            "question": "Who evolves — an individual or a population?",
            "options": ["An individual, during its life", "A population, over generations", "Only fossils evolve", "Neither — species never change"],
            "correct": 1,
            "explanation": "Populations evolve over generations; an individual does not change its genes.",
        },
        {
            "question": "Which of these is evidence for evolution?",
            "options": ["Fossils showing change over time", "That all animals look the same", "That species never go extinct", "That DNA is identical in all species"],
            "correct": 0,
            "explanation": "The fossil record shows species changing over time; DNA similarities also support common ancestry.",
        },
    ],
    "cells": [
        {
            "question": "Which organelle holds the cell's DNA?",
            "options": ["Mitochondrion", "Nucleus", "Ribosome", "Cell membrane"],
            "correct": 1,
            "explanation": "The nucleus holds the DNA and controls the cell.",
        },
        {
            "question": "Which organelle releases energy by respiration?",
            "options": ["Chloroplast", "Vacuole", "Mitochondrion", "Cell wall"],
            "correct": 2,
            "explanation": "Mitochondria release energy from glucose by respiration.",
        },
        {
            "question": "Which of these is found in plant cells but NOT in animal cells?",
            "options": ["Nucleus", "Mitochondrion", "Chloroplast", "Cell membrane"],
            "correct": 2,
            "explanation": "Chloroplasts (for photosynthesis) are in plant cells, not animal cells.",
        },
    ],
    "cell biology": [
        {
            "question": "Which organelle holds the cell's DNA?",
            "options": ["Mitochondrion", "Nucleus", "Ribosome", "Cell membrane"],
            "correct": 1,
            "explanation": "The nucleus holds the DNA and controls the cell.",
        },
        {
            "question": "Which organelle releases energy by respiration?",
            "options": ["Chloroplast", "Vacuole", "Mitochondrion", "Cell wall"],
            "correct": 2,
            "explanation": "Mitochondria release energy from glucose by respiration.",
        },
        {
            "question": "Which of these is found in plant cells but NOT in animal cells?",
            "options": ["Nucleus", "Mitochondrion", "Chloroplast", "Cell membrane"],
            "correct": 2,
            "explanation": "Chloroplasts (for photosynthesis) are in plant cells, not animal cells.",
        },
    ],
    "mitosis": [
        {
            "question": "What is the main purpose of mitosis?",
            "options": ["To make sex cells", "To make two identical body cells",
                        "To make energy", "To make proteins"],
            "correct": 1,
            "explanation": "Mitosis produces two genetically identical daughter cells for growth and repair.",
        },
        {
            "question": "How many daughter cells does mitosis produce?",
            "options": ["One", "Two", "Four", "Eight"],
            "correct": 1,
            "explanation": "Mitosis ends with two identical daughter cells.",
        },
        {
            "question": "Which of these is a stage of mitosis?",
            "options": ["Photosynthesis", "Prophase", "Fermentation", "Translation"],
            "correct": 1,
            "explanation": "Prophase is the first stage of mitosis, when chromosomes become visible.",
        },
    ],
    "water cycle": [
        {
            "question": "What is evaporation in the water cycle?",
            "options": ["Water falling as rain", "Water turning into vapour and rising",
                        "Water soaking into the ground", "Water freezing into ice"],
            "correct": 1,
            "explanation": "Evaporation is liquid water turning into vapour and rising into the air.",
        },
        {
            "question": "What is condensation?",
            "options": ["Water vapour cooling to form clouds", "Water running into rivers",
                        "Water being drunk by plants", "Water turning into snow"],
            "correct": 0,
            "explanation": "Condensation is water vapour cooling and changing back into liquid droplets (clouds).",
        },
        {
            "question": "What is precipitation?",
            "options": ["Water evaporating from lakes", "Water falling from clouds as rain or snow",
                        "Water moving underground", "Water being stored in oceans"],
            "correct": 1,
            "explanation": "Precipitation is water falling from clouds as rain, snow or hail.",
        },
    ],
    "periodic table": [
        {
            "question": "What does the periodic table organise?",
            "options": ["Animals by size", "Elements by atomic number",
                        "Planets by distance", "Rocks by colour"],
            "correct": 1,
            "explanation": "The periodic table orders the elements by atomic number.",
        },
        {
            "question": "What is the chemical symbol for gold?",
            "options": ["Ag", "Gd", "Au", "Go"],
            "correct": 2,
            "explanation": "Gold's symbol is Au, from its Latin name aurum.",
        },
        {
            "question": "Elements in the same group of the periodic table have...",
            "options": ["The same number of protons", "Similar chemical properties",
                        "The same mass", "The same colour"],
            "correct": 1,
            "explanation": "Elements in a group share similar chemical properties because they have the same number of outer electrons.",
        },
    ],
    "chemistry": [
        {
            "question": "What is an atom?",
            "options": ["The smallest unit of an element", "A type of molecule",
                        "A charged particle", "A chemical reaction"],
            "correct": 0,
            "explanation": "An atom is the smallest unit of an element that keeps its chemical properties.",
        },
        {
            "question": "What is the pH of a neutral solution at 25°C?",
            "options": ["0", "7", "14", "1"],
            "correct": 1,
            "explanation": "A neutral solution (like pure water) has pH 7.",
        },
        {
            "question": "Which of these is a chemical change?",
            "options": ["Melting ice", "Cutting paper", "Burning wood", "Dissolving sugar"],
            "correct": 2,
            "explanation": "Burning wood makes new substances (ash, smoke, carbon dioxide); the others only change form.",
        },
    ],
}


def _generic_quiz(topic: str) -> list:
    """Ten generic study questions for a topic with no bank
    (§91: the bank held 3, so a request for 10 fell back to 3
    — the default is 10 now, and the fallback must genuinely
    produce 10).

    Labelled as generic by the question wording — they test study
    method for the topic, not facts about it, so nothing is invented.
    """
    t = topic or "this topic"
    if is_arabic(t):
        return [
            {
                "question": f"ما أفضل خطوة أولى عند البدء في دراسة {t}؟",
                "options": [
                    "حفظ كل شيء مرة واحدة",
                    "تعلم المصطلحات الأساسية والصورة الكبيرة أولاً",
                    "البدء بأصعب الأسئلة",
                    "إعادة قراءة الملاحظات فقط",
                ],
                "correct": 1,
                "explanation": "المصطلحات الأساسية والصورة الكبيرة "
                               "تجعل باقي الموضوع أسهل للفهم.",
            },
            {
                "question": f"أي عادة دراسية تساعد أكثر على تذكر {t}؟",
                "options": [
                    "إعادة قراءة الصفحة نفسها مرات كثيرة",
                    "اختبار نفسك من الذاكرة",
                    "تظليل كل شيء",
                    "المذاكرة ليلة الامتحان فقط",
                ],
                "correct": 1,
                "explanation": "اختبار النفس من الذاكرة أفضل من "
                               "إعادة القراءة للحفظ طويل المدى.",
            },
            {
                "question": f"بعد دراسة {t}، ماذا تفعل أولاً؟",
                "options": [
                    "الانتقال لموضوع آخر دون رجوع",
                    "اختبار نفسك ومراجعة ما أخطأت فيه",
                    "التخلص من ملاحظاتك",
                    "دراسة موضوع مختلف فوراً",
                ],
                "correct": 1,
                "explanation": "اختبار سريع لنفسك يوضح ما ثبت في "
                               "ذهنك وما يحتاج مراجعة أخرى.",
            },
            {
                "question": f"ماذا تفعل عندما تتعثر في فهم {t}؟",
                "options": [
                    "أتوقف عن المذاكرة",
                    "أقسم الموضوع لأجزاء صغيرة وأجرب جزءاً واحداً",
                    "أتخطى كل شيء",
                    "أحفظ الإجابة",
                ],
                "correct": 1,
                "explanation": "تقسيم الموضوع الصعب لأجزاء صغيرة "
                               "يجعل كل جزء أسهل للفهم.",
            },
            {
                "question": f"كيف تتأكد أنك فهمت {t} فعلاً؟",
                "options": [
                    "أشرحه بكلماتي الخاصة",
                    "أعيد قراءته مرة واحدة",
                    "أنسخ الملاحظات",
                    "أظلله",
                ],
                "correct": 0,
                "explanation": "شرح الموضوع بكلماتك الخاصة يكشف "
                               "ما فهمته فعلاً وما حفظته فقط.",
            },
            {
                "question": f"متى أفضل وقت لمراجعة {t} بعد تعلمه أول مرة؟",
                "options": [
                    "بعد أسبوع فقط",
                    "فوراً ثم مرة أخرى بعد يوم",
                    "أبداً",
                    "قبل الامتحان فقط",
                ],
                "correct": 1,
                "explanation": "مراجعة سريعة فوراً ثم بعد يوم "
                               "تثبت المعلومة أفضل من تأجيلها.",
            },
            {
                "question": f"أي ملاحظات تساعد أكثر عند مراجعة {t}؟",
                "options": [
                    "ملخص قصير بكلماتي الخاصة",
                    "نسخة من الفصل كاملاً",
                    "ملاحظات لا أقرأها أبداً",
                    "العنوان فقط",
                ],
                "correct": 0,
                "explanation": "ملخص قصير بكلماتك الخاصة يراجع "
                               "أسرع من الفصل كاملاً.",
            },
            {
                "question": f"ما أفضل طريقة للتدرب على {t} قبل الاختبار؟",
                "options": [
                    "أجيب عن الأسئلة دون النظر إلى الإجابات أولاً",
                    "أقرأ الأسئلة والإجابات معاً",
                    "أقرأ العناوين فقط",
                    "أخمن دون مذاكرة",
                ],
                "correct": 0,
                "explanation": "الإجابة دون النظر أولاً تدرب "
                               "الذاكرة كما يفعل الاختبار الحقيقي.",
            },
            {
                "question": f"لماذا يساعد توزيع مذاكرة {t} على فترات؟",
                "options": [
                    "يعطي الذاكرة وقتاً لتثبيت المعلومة بين الجلسات",
                    "يجعل الموضوع أقصر",
                    "يلغي الحاجة إلى التدريب",
                    "ينفع للمواضيع السهلة فقط",
                ],
                "correct": 0,
                "explanation": "فترات الراحة بين الجلسات تساعد "
                               "الذاكرة على تثبيت المعلومة.",
            },
            {
                "question": f"ماذا تفعل مع الأخطاء التي تقع فيها أثناء التدرب على {t}؟",
                "options": [
                    "أتجاهلها",
                    "أراجعها وأعرف سببها",
                    "أخفيها",
                    "أكرر الخطأ نفسه",
                ],
                "correct": 1,
                "explanation": "مراجعة الخطأ ومعرفة سببه تمنع "
                               "تكراره في الاختبار.",
            },
        ]
    return [
        {
            "question": f"What is the best first step when you start studying {t}?",
            "options": [
                "Memorise everything at once",
                "Learn the key terms and the big picture first",
                "Skip to the hardest questions",
                "Only re-read your notes",
            ],
            "correct": 1,
            "explanation": "Key terms and the big picture give the rest of the topic something to hang on.",
        },
        {
            "question": f"Which study habit helps most for remembering {t}?",
            "options": [
                "Re-reading the same page many times",
                "Testing yourself from memory",
                "Highlighting everything",
                "Studying only the night before",
            ],
            "correct": 1,
            "explanation": "Retrieval practice — testing yourself — beats re-reading for long-term memory.",
        },
        {
            "question": f"After studying {t}, what should you do first?",
            "options": [
                "Move on and never look back",
                "Quiz yourself and review what you got wrong",
                "Throw your notes away",
                "Study a different topic immediately",
            ],
            "correct": 1,
            "explanation": "A quick self-quiz shows what stuck and what needs another look.",
        },
        {
            "question": f"What should you do when you get stuck on {t}?",
            "options": [
                "Give up",
                "Break it into smaller parts and try one part",
                "Skip everything",
                "Memorise the answer",
            ],
            "correct": 1,
            "explanation": "A hard topic broken into smaller parts is a set of easy ones.",
        },
        {
            "question": f"How can you check you really understand {t}?",
            "options": [
                "Explain it in your own words",
                "Re-read it once",
                "Copy the notes",
                "Highlight it",
            ],
            "correct": 0,
            "explanation": "Explaining in your own words exposes what you memorised without understanding.",
        },
        {
            "question": f"When is the best time to review {t} after first learning it?",
            "options": [
                "A week later only",
                "Right away and again after a day",
                "Never",
                "Only before the exam",
            ],
            "correct": 1,
            "explanation": "A quick review right away, then again after a day, beats one late review.",
        },
        {
            "question": f"Which notes help most when revising {t}?",
            "options": [
                "Your own short summary in your own words",
                "A photocopy of the whole chapter",
                "Notes you never read",
                "Only the title",
            ],
            "correct": 0,
            "explanation": "A short summary in your own words revises faster than the whole chapter.",
        },
        {
            "question": f"What is a good way to practise {t} before a test?",
            "options": [
                "Answer questions without looking at the answers first",
                "Read the questions and answers together",
                "Only read the headings",
                "Guess without studying",
            ],
            "correct": 0,
            "explanation": "Answering without peeking trains recall the way the test itself does.",
        },
        {
            "question": f"Why does spacing out your study of {t} help?",
            "options": [
                "It gives memory time to settle between sessions",
                "It makes the topic shorter",
                "It removes the need to practise",
                "It works only for easy topics",
            ],
            "correct": 0,
            "explanation": "Gaps between sessions give memory time to consolidate what you learned.",
        },
        {
            "question": f"What should you do with mistakes you make while practising {t}?",
            "options": [
                "Ignore them",
                "Review them and find out why they happened",
                "Hide them",
                "Repeat the same mistake",
            ],
            "correct": 1,
            "explanation": "Reviewing a mistake and its cause stops it coming back in the test.",
        },
    ]


def generate_quiz(topic: str, count: int = 3) -> dict:
    """Return `count` multiple-choice questions for a topic
    (§88: the student may ask for one question — the bank is
    sliced to the requested count. §91: the bank holds 3 per
    topic and the generic bank held 3, so a request for 10
    silently came back as 3 — a topic bank is now PADDED with
    distinct generic questions up to the requested count, so
    the fallback genuinely produces `count` questions, never
    fewer. The padding questions are study-method questions,
    labelled generic by their wording, so no fact about the
    topic is invented).

    Deterministic: from QUIZ_BANK for a known topic, otherwise the
    generic bank. The LLM (in agent.py) may replace this content when
    a key is present, but this fallback is always available.
    """
    count = max(1, min(10, count))
    topic = canonical_topic(topic) or "general study"
    questions = _bank_lookup(QUIZ_BANK, topic)
    picked = [dict(q) for q in (questions or [])]
    if len(picked) < count:
        seen = {q["question"] for q in picked}
        for q in _generic_quiz(topic):
            if len(picked) >= count:
                break
            if q["question"] not in seen:
                picked.append(dict(q))
                seen.add(q["question"])
    return {"topic": topic, "questions": picked[:count],
            "bank": "topic" if questions is not None else "generic"}


def _quiz_is_arabic(quiz: dict) -> bool:
    """The quiz's language, from its first question — the same
    language-of-message rule the rest of the tutor uses (decision
    85): an Arabic question is graded in Arabic, an English one
    in English. Falls back to the topic when the quiz has no
    questions yet."""
    questions = quiz.get("questions") or []
    if questions:
        return is_arabic(questions[0].get("question") or "")
    return is_arabic(quiz.get("topic") or "")


def _finish_grading(quiz: dict, is_correct: bool, feedback: str) -> dict:
    """Advance the quiz after a graded answer and build the result
    dict. Shared by the letter grader and the LLM free-text grader,
    so both update score/index/summary the same way. Mutates the
    quiz dict. The finished summary follows the quiz's language
    (§94): an Arabic quiz ends with an Arabic summary, not
    "Quiz finished: ..."."""
    questions = quiz.get("questions") or []
    idx = quiz.get("current_index", 0)
    if idx >= len(questions):
        return {
            "finished": True,
            "correct": None,
            "feedback": ("الاختبار ده خلص خلاص."
                         if _quiz_is_arabic(quiz)
                         else "That quiz is already finished."),
            "score": quiz.get("score", 0),
            "total": len(questions),
            "next_question": None,
        }
    if is_correct:
        quiz["score"] = quiz.get("score", 0) + 1
    quiz["current_index"] = idx + 1
    quiz["total_answered"] = quiz.get("total_answered", 0) + 1
    finished = quiz["current_index"] >= len(questions)
    result = {
        "finished": finished,
        "correct": is_correct,
        "feedback": feedback,
        "score": quiz.get("score", 0),
        "total": len(questions),
        "question_index": idx,
        "next_question": None if finished else questions[quiz["current_index"]],
    }
    if finished:
        if _quiz_is_arabic(quiz):
            result["summary"] = (
                f"انتهى الاختبار: {quiz.get('score', 0)}/"
                f"{len(questions)} إجابة صحيحة في "
                f"{quiz.get('topic', 'هذا الموضوع')}.")
        else:
            result["summary"] = (
                f"Quiz finished: {quiz.get('score', 0)}/{len(questions)} "
                f"correct on {quiz.get('topic', 'this topic')}.")
    return result


def evaluate_answer(quiz: dict, answer_text: str) -> dict:
    """Grade the student's answer to the current quiz question.

    Returns correct/incorrect + feedback + the next question, or a
    score summary when the quiz is finished. Mutates the quiz dict
    (advances the index, updates the score). The feedback follows
    the QUESTION's language (§94, decision 85): an Arabic question
    is graded with Arabic feedback, an English one with English —
    the answer's own language does not decide it, so an Arabic
    "الإجابة هي b" to an English question still gets "Correct!".
    """
    questions = quiz.get("questions") or []
    idx = quiz.get("current_index", 0)
    if idx >= len(questions):
        return {
            "finished": True,
            "correct": None,
            "feedback": ("الاختبار ده خلص خلاص."
                         if _quiz_is_arabic(quiz)
                         else "That quiz is already finished."),
            "score": quiz.get("score", 0),
            "total": len(questions),
            "next_question": None,
        }
    question = questions[idx]
    chosen = _parse_answer(answer_text, question)
    correct_idx = question["correct"]
    is_correct = chosen is not None and chosen == correct_idx
    ar = is_arabic(question["question"])
    if chosen is None:
        feedback = (
            f"مش قادر أحدد قصدك أنهي اختيار. الإجابة الصحيحة كانت "
            f"{chr(97 + correct_idx).upper()}) "
            f"{question['options'][correct_idx]}. "
            f"{question['explanation']}"
        ) if ar else (
            f"I could not tell which option you meant. The correct "
            f"answer was {chr(97 + correct_idx).upper()}) "
            f"{question['options'][correct_idx]}. "
            f"{question['explanation']}"
        )
    elif is_correct:
        feedback = (f"صحيح! {question['explanation']}" if ar
                    else f"Correct! {question['explanation']}")
    else:
        picked = question["options"][chosen] if 0 <= chosen < len(question["options"]) else answer_text
        feedback = (
            f"مش بالظبط — اخترت {picked}. الإجابة الصحيحة هي "
            f"{chr(97 + correct_idx).upper()}) "
            f"{question['options'][correct_idx]}. "
            f"{question['explanation']}"
        ) if ar else (
            f"Not quite — you picked {picked}. The correct answer is "
            f"{chr(97 + correct_idx).upper()}) "
            f"{question['options'][correct_idx]}. "
            f"{question['explanation']}"
        )
    return _finish_grading(quiz, is_correct, feedback)


def _parse_answer(answer_text: str, question: dict) -> int | None:
    """Parse an answer into a 0-based option index, or None.

    Accepts a letter (a-d), a number (1-4), "option b", "answer is c",
    or the full option text.
    """
    text = (answer_text or "").strip().lower()
    # Full option text match first.
    for i, opt in enumerate(question["options"]):
        if opt.lower() == text:
            return i
    m = re.search(r"\b([a-d])\b", text)
    if m:
        return ord(m.group(1)) - ord("a")
    m = re.search(r"\b([1-4])\b", text)
    if m:
        return int(m.group(1)) - 1
    return None
