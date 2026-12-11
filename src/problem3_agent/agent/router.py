"""Intent routing for the agent package.

Split out of agent.py in Phase 6 (2026-12-10) -- pure move,
no behavior change. See docs/refactor-20261209.md.
"""

from __future__ import annotations

import re
from problem1_rag.libraries.arabic_numbers import (
    ARABIC_QUIZ_COUNT_WORDS_AR, ENGLISH_QUIZ_COUNT_WORDS)
from ..tools import (
    _finish_grading,
    canonical_topic,
    evaluate_answer,
    explain_topic,
    extract_days,
    extract_level,
    extract_topic,
    generate_quiz,
    is_arabic,
    strip_stray_tokens,
    study_plan,
)
from ..session_docs import (clear_all_session_docs, clear_session_doc,
                           get_session_doc, has_session_doc,
                           retrieve_session_note)
from .. import llm
from .llm_calls import (
    _lang_instruction,
    _new_trace,
)
from .repair import (
    _AR_PRONOUN_SUFFIXES,
    _EN_INFLECTIONS,
    _EXPLAIN_PHRASAL,
    _EXPLAIN_VERB_STEMS,
    _PLAN_STEMS,
    _PLAN_TABLE_STUDY_WORDS,
    _QUESTION_WORDS_AR,
    _QUESTION_WORDS_EN,
    _QUIZ_NOUNS,
    _QUIZ_VERB_STEMS,
    _REQUEST_VERBS_AR,
    _REQUEST_VERBS_EN,
    _glossary_note,
    _norm_ar,
    _resolve_topic,
)
from .state import (
    _ROUTER_CACHE,
    _ROUTER_CACHE_MAX,
)


_GREETINGS = {"hi", "hello", "hey", "good morning", "good afternoon",
              "good evening", "salam", "hiya", "yo",
              "مرحبا", "مرحباً", "أهلا", "اهلا", "هلا", "السلام عليكم",
              "سلام", "أهلاً", "اهلاً"}

_AR_GREETING_RE = re.compile(
    r"^(مرحبا|مرحباً|أهلا|اهلا|أهلاً|اهلاً|هلا|سلام|السلام عليكم)"
    r"(?:\s|[،,.!?]|$)")

# Phase 7b — structural intent signals (replacing the phrase
# lists and the §88 regexes). A quiz is recognised only by
# STRUCTURE, never by a bare word: "quiz" / "test" as a bare noun
# mis-routes ("I want the latest quiz results" is not a quiz
# request; "I have a test on Friday" is not one either).
#
# _is_quiz_request — one general rule (§88, generalised):
# (a) a quiz verb with a first-person object — "quiz me",
# "test myself", "اختبرني", "تختبرني في الجبر" (the verb stem
# + the ني/ـي suffix, or the verb followed by me/my/myself);
# the passive counts too — "I want to be tested" is the
# student being tested (first-person subject + "be" + the quiz
# participle); (b) a request verb + "me" + a question-count
# noun within a few words — "give me one question", "اسألني
# سؤال" (the "me" is load-bearing: "I want to ask a question
# about gravity" asks a question (explain), it does not ask to
# BE quizzed — "ask a question" has no "me" and never matches);
# (c) a creation verb + a quiz noun as its direct object —
# "make a quiz", "create a test for me" (the noun must be the
# head, followed by a preposition, a number, or the end —
# "latest quiz results" has "quiz" as a modifier of "results",
# so it does not match); (d) a quiz noun as a phrase head —
# "أسئلة عن X", "questions about fractions" (the noun leads and
# is not the object of a verb — "ask a question about X" has
# "ask" two words before the noun, so it does not match).
_ARABIC_LETTERS_RE = re.compile(r"[\u0600-\u06FF]")

_QUIZ_REQUEST_RE_EN = re.compile(
    r"\b(give|ask|show|make|create|generate|prepare)\s+me\b"
    r".{0,20}?\b(questions?|quiz(?:zes)?|tests?|mcqs?)\b")

_QUIZ_REQUEST_RE_AR = re.compile(
    r"\b(اعطني|اسالني|اسئلني|اعمل|اعملي|جهز|حضر|اطرح)\b"
    r".{0,20}?\b(اسئله|سؤال|اختبار|امتحان|كويز)\b")

_QUIZ_CREATE_RE_EN = re.compile(
    r"\b(make|create|generate|prepare)\s+(a|an|some|one)?\s*"
    r"(quiz|test|mcq)\b(?=\s*(on|about|for|in|of|to|،|,|؟|\?|$))")

_QUIZ_PASSIVE_RE_EN = re.compile(
    r"\b(I|me|my)\b.{0,15}?\bbe\s+(tested|quizzed|asked|examined)\b",
    re.IGNORECASE)

_TELL_ABOUT_RE = re.compile(
    r"\btell\s+me\s+about\b|\bحدثني\s+عن\b", re.IGNORECASE)

_PHRASAL_EXPLAIN_RES = (
    re.compile(r"\bgo\s+over\b", re.IGNORECASE),
    re.compile(r"\b(walk|talk)\s+(me\s+)?through\b", re.IGNORECASE),
)

# Prepositions a quiz noun may be followed by when it is the
# head of its phrase ("أسئلة عن X", "questions about Y").
_QUIZ_HEAD_PREPS = frozenset({
    "عن", "في", "من", "الي", "على", "about", "on", "in", "for",
    "of", "to"})
# Bare request markers a quiz noun may follow as a phrase head.
_QUIZ_HEAD_MARKERS = frozenset({"ممكن", "please", "عايز", "عاوز",
                                "اريد", "بدي", "احب"})


# The known intent vocabulary — a suffix is stripped only when
# the result is one of these stems (see _stem_of): the Arabic
# pronoun suffixes "ه" / "له" / "ي" / "ك" are ambiguous with
# word-final letters ("خطة" ends in ة, "أسئلة" ends in له),
# so stripping them blindly eats the noun itself.
_KNOWN_STEMS = frozenset(
    _QUIZ_VERB_STEMS + _QUIZ_NOUNS + _REQUEST_VERBS_EN
    + _REQUEST_VERBS_AR + _PLAN_STEMS + _EXPLAIN_VERB_STEMS
    + _QUESTION_WORDS_EN + _QUESTION_WORDS_AR)

# Suffixes that are unambiguous pronouns (strip whenever the
# remainder is still a word); the rest ("له" / "ها" / "ه" /
# "ك" / "ي") strip only when the result is a known stem.
_UNAMBIGUOUS_SUFFIXES = frozenset({
    "هما", "لهم", "لها", "هم", "هن", "كم", "كن",
    "ني", "نا", "لي", "لك", "لهم"})


def _stem_of(token: str) -> str:
    """The morphological stem of one normalised token: the word
    with its attached prefixes, verb prefixes, pronoun suffixes
    and English inflections stripped — so "تختبرني" and
    "اختبرني" both stem to "اختبر", "تشرح" to "شرح", and
    "tested" to "test". Arabic and English are stripped by
    different rules (a script check), so "gravity" never loses
    its "y" to the Arabic pronoun suffix "ي". A stem is never
    shorter than 2 letters. The definite article marks a NOUN:
    "التعلم" (learning, a topic) stems to "تعلم", never to
    "علم" — the ت in it is part of the noun, not a verb prefix,
    so a bare topic never matches the explain verb "علم"."""
    t = (token or "").strip()
    if not t:
        return ""
    if _ARABIC_LETTERS_RE.search(t):
        # Definite article: a noun — strip ال once; the
        # remainder is a noun stem (no verb-prefix stripping).
        if t.startswith("ال") and len(t) - 2 >= 2:
            return t[2:]
        # Attached conjunction / preposition (و/ب/ل/ف).
        for prefix in ("و", "ب", "ل", "ف"):
            if t.startswith(prefix) and len(t) - len(prefix) >= 3:
                t = t[len(prefix):]
                break
        # Present-tense verb prefix (أ/ت/ي/ن/س): strip one,
        # only when the remainder is still a word.
        if t and t[0] in "أتينس" and len(t) >= 4:
            t = t[1:]
        # Pronoun suffix: strip the longest matching one.
        # The suffix sets are frozensets (no order), so sort by
        # length first — otherwise "ي" can strip before "ني"
        # and "اختبرني" stems to "اختبرن". An ambiguous suffix
        # ("له" / "ها" / "ه" / "ك" / "ي") strips only when the
        # result is a known stem — "خطه" (خطة) keeps its ة and
        # "اسئله" (أسئلة) keeps its له, while "اشرحه" still
        # strips to "اشرح".
        for suf in sorted(_AR_PRONOUN_SUFFIXES, key=len,
                          reverse=True):
            if (t.endswith(suf) and len(t) - len(suf) >= 2
                    and (suf in _UNAMBIGUOUS_SUFFIXES
                         or t[:-len(suf)] in _KNOWN_STEMS)):
                t = t[:-len(suf)]
                break
        return t
    # English: strip one inflection, longest first.
    for suf in ("ing", "zes", "ed", "es", "er", "ers", "s", "d"):
        if t.endswith(suf) and len(t) - len(suf) >= 2:
            return t[:-len(suf)]
    return t


def _message_tokens(message: str) -> list[str]:
    """Normalised word tokens of a message, in order
    (lower-cased, Arabic spelling unified, diacritics stripped).
    Word boundaries are what keep "hi" out of "this" and "test"
    out of "latest" — matching is on tokens, never substrings."""
    norm = _norm_ar((message or "").lower())
    return re.findall(r"[\w]+", norm, re.UNICODE)


def _has_stem(tokens: list[str], stems) -> bool:
    return any(_stem_of(tok) in stems for tok in tokens)


def _is_quiz_request(message: str) -> bool:
    """True when the message structurally asks to BE quizzed
    (see the four patterns in the comment above
    _QUIZ_REQUEST_RE_EN)."""
    text = message or ""
    lower = text.lower()
    norm = _norm_ar(lower)
    tokens = _message_tokens(text)
    # (b) request verb + "me" + question-count noun (§88).
    if (_QUIZ_REQUEST_RE_EN.search(lower) is not None
            or _QUIZ_REQUEST_RE_AR.search(norm) is not None):
        return True
    # (c) creation verb + quiz noun as its direct object.
    if _QUIZ_CREATE_RE_EN.search(lower) is not None:
        return True
    # (a) passive: a first-person subject + "be" + quiz participle.
    if _QUIZ_PASSIVE_RE_EN.search(lower) is not None:
        return True
    for i, tok in enumerate(tokens):
        stem = _stem_of(tok)
        if stem not in _QUIZ_VERB_STEMS:
            continue
        # (a) a quiz verb with a first-person object: the ني/ـي
        # suffix on the verb itself ("اختبرني", "تختبرني"), or
        # the verb followed by me/my/myself ("quiz me",
        # "test my knowledge").
        if (tok.endswith("ني")
                or (i + 1 < len(tokens)
                    and tokens[i + 1] in ("me", "my", "myself"))):
            return True
        # (a) the Arabic verb already carries the "me"
        # ("اسالني" / "اعطني" are verb + me in one word).
        if tok in _REQUEST_VERBS_AR and stem in _QUIZ_VERB_STEMS:
            return True
    # (d) a quiz noun as a phrase head: it leads the message
    # (or follows a bare request marker like "ممكن" / "please"),
    # and is followed by a preposition (or the end) — "أسئلة عن
    # X", "questions about Y", "ممكن أسئلة عن الجبر". A noun
    # deeper in the message is the object of a verb ("I have a
    # biology test" — "test" is what the student HAS, not what
    # they ask for; "I want to ask a question" — "question" is
    # what they ask, not a quiz request), so it does not match.
    for i, tok in enumerate(tokens):
        if _stem_of(tok) not in _QUIZ_NOUNS:
            continue
        if i == 0 or (i == 1 and tokens[0] in _QUIZ_HEAD_MARKERS):
            nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
            if not nxt or nxt in _QUIZ_HEAD_PREPS:
                return True
    return False


def _is_question_shape(message: str) -> bool:
    """True when the message is shaped as a question — an
    interrogative at the start, a question mark with an
    interrogative anywhere, a confusion marker + an
    interrogative ("I don't get how..."), or "stuck on" /
    "confused about" + a topic. A bare interrogative mid-sentence
    is NOT enough ("I know how to do it" is a statement, not a
    question). The interrogatives are a closed particle class."""
    text = (message or "").strip()
    if not text:
        return False
    lower = text.lower()
    norm = _norm_ar(lower)
    tokens = _message_tokens(text)
    if not tokens:
        return False
    first = tokens[0]
    if (first in _QUESTION_WORDS_EN
            or _stem_of(first) in _QUESTION_WORDS_AR):
        return True
    if text.endswith(("?", "؟")) and any(
            tok in _QUESTION_WORDS_EN
            or _stem_of(tok) in _QUESTION_WORDS_AR
            for tok in tokens):
        return True
    if re.search(
            r"(don'?t get|don'?t understand|مش فاهم|مش عارف)"
            r".{0,30}?\b(what|how|why|when|where|who|which|"
            r"هل|ما|ماذا|كيف|لماذا|متي|اين|من)\b",
            norm):
        return True
    if re.search(r"\bstuck on\b|\bconfused about\b", lower):
        return True
    return False


_PLAN_PREP_RES = (
    re.compile(r"\bprepare\s+for\b", re.IGNORECASE),
    re.compile(r"\bget\s+ready\s+for\b", re.IGNORECASE),
)


def _has_plan_signal(message: str) -> bool:
    """A study-plan signal: a plan stem ("plan" / "schedule" /
    "خطة" / "خطط"), a qualified "جدول" (with a study word, or
    after a request verb — "الجدول الدوري" is a table, not a
    schedule), or a prepositional plan verb ("prepare for",
    "get ready for" — the old list's "prepare for" /
    "get ready for", recognised by verb + preposition)."""
    tokens = _message_tokens(message)
    if _has_stem(tokens, _PLAN_STEMS):
        return True
    lower = (message or "").lower()
    if any(rx.search(lower) is not None for rx in _PLAN_PREP_RES):
        return True
    stems = [_stem_of(tok) for tok in tokens]
    if "جدول" in stems:
        if any(s in _PLAN_TABLE_STUDY_WORDS for s in stems):
            return True
        if any(s in _REQUEST_VERBS_EN or tok in _REQUEST_VERBS_AR
               for s, tok in zip(stems, tokens)):
            return True
    return False


def _has_explain_signal(message: str) -> bool:
    """An explain verb stem, a phrasal explain verb ("go over",
    "walk/talk me through"), "tell me about" (the "about" is
    load-bearing — "tell me a joke" is not an explanation), or
    question-shape."""
    tokens = _message_tokens(message)
    if _has_stem(tokens, _EXPLAIN_VERB_STEMS):
        return True
    lower = (message or "").lower()
    if _TELL_ABOUT_RE.search(lower) is not None:
        return True
    if any(rx.search(lower) is not None
           for rx in _PHRASAL_EXPLAIN_RES):
        return True
    return _is_question_shape(message)


def _structural_intent(message: str) -> str | None:
    """The intent the structural signals decide, or None when
    they do not decide — the deterministic half of the router.
    Order is quiz → plan → learn-path → explain (a plan for a
    quiz is a plan; a zero-to-hero request is a path, not one
    explanation)."""
    text = message or ""
    tokens = _message_tokens(text)
    if _is_quiz_request(text):
        return "generate_quiz"
    if _has_stem(tokens, _PLAN_STEMS):
        return "study_plan"
    if _is_learn_path_request(text):
        return "learn_path"
    if _has_explain_signal(text):
        return "explain_topic"
    return None

# Fix round 86: the Arabic full form ("الإجابة هي a", "أختار b",
# "إجابتي c") is a quiz answer too. Before, only the English
# introducers matched, so an Arabic full form bypassed the
# deterministic grader and depended on the LLM grader — live it
# was graded (LLM available), but with no LLM it fell through
# to "I could not grade that". The bare letter already matched
# (first alternative) and already graded when a quiz is active.
_ANSWER_RE = re.compile(
    r"^\s*([a-d]|[1-4])\s*[.)]?\s*$"
    r"|^\s*(option|answer|choice)\s+([a-d]|[1-4])\b"
    r"|^\s*(my answer|the answer|i think|i choose|i pick|i'll go with|"
    r"i will go with)\b"
    r"|^\s*(الإجابة|الاجابة|الإجابه|الاجابه|إجابتي|اجابتي|"
    r"الجواب|جوابي|أختار|اختار|اخترت|سأختار)\b\s*"
    r"(هي|هو)?\s*([a-d]|[1-4])\b",
    re.IGNORECASE,
)



def _router_cache_key(message: str, session: dict) -> tuple:
    quiz = session.get("current_quiz") or {}
    quiz_active = bool(quiz and quiz.get("current_index", 0)
                       < len(quiz.get("questions", [])))
    return (message.strip().lower(),
            session.get("last_topic") or "",
            quiz_active,
            quiz.get("topic") if quiz_active else "")



def _has_strong_intent(message: str) -> bool:
    """A strong intent signal is present — a structural intent
    (quiz / plan / learn-path / explain) or an answer shape.
    Used by the greeting-rest check, the pending-clarification
    check, and the LLM-router gate: when it is True the
    structural signals already decided, so the LLM is not
    consulted for the intent."""
    return (_structural_intent(message) is not None
            or _ANSWER_RE.search(message) is not None)



def _quiz_active(session: dict) -> bool:
    quiz = session.get("current_quiz")
    return bool(quiz and quiz.get("current_index", 0) < len(quiz.get("questions", [])))



# Requested quiz size (§88): a quiz request names its size next
# to a question-count noun — "one question", "3 أسئلة", "five
# MCQs", "سؤال واحد", "٣ أسئلة" — or in the singular alone
# ("ask me a question", "اسألني سؤال" = 1), or the Arabic dual
# ("سؤالين" = 2). A bare plural ("give me questions") or no
# count noun at all ("quiz me") keeps the default 10 (§91,
# the user's instruction: "خليهم ١٠ علي الأقل"). The count
# is clamped 1..10: the bank holds 3 per topic and the LLM is
# asked for exactly N, so a huge N would only waste a
# generation — and the bank fallback pads with distinct generic
# questions up to N (tools.generate_quiz), so 10 is genuinely
# produced on every path, not just the LLM one. Matching is on
# the normalised spelling (see _norm_ar), so "أسئلة" matches as
# "اسئله" and "ثلاثة" as "ثلاثه"; Arabic-Indic digits are
# translated first. This is a general number rule, not a list
# of quiz phrases — any number next to any question-count noun
# works, in either language.
_QUIZ_COUNT_WORDS_EN = ENGLISH_QUIZ_COUNT_WORDS

# Phase 1: one home in problem1_rag.libraries.arabic_numbers —
# derived from the detector's number table (see that module),
# never hand-listed a second time.
_QUIZ_COUNT_WORDS_AR = ARABIC_QUIZ_COUNT_WORDS_AR

_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

_QUIZ_COUNT_NOUNS_NORM = r"(?:questions?|mcqs?|اسئله|سؤال)"

_QUIZ_DEFAULT_COUNT = 10

_QUIZ_MAX_COUNT = 10



def _requested_quiz_count(message: str) -> int:
    """How many questions this quiz request asks for (1..10,
    default 10). See the table above for the rule."""
    text = (message or "").translate(_ARABIC_DIGITS)
    lower = text.lower()
    norm = _norm_ar(lower)
    nouns = _QUIZ_COUNT_NOUNS_NORM
    # Arabic dual: سؤالين / سؤالان = 2, with no other number.
    if re.search(r"\bسؤالين\b|\bسؤالان\b", norm):
        return 2
    # A digit next to a count noun, either order ("3 أسئلة",
    # "questions 5"). §96 (F5): the digit must not be glued to
    # a preceding word, and a noun must be separated from a
    # following digit by whitespace — "أسئلة95" / "اختبار95"
    # is a test id / label, never a count ("5أسئلة" still reads
    # as 5: the digit starts at a boundary and the noun
    # follows it).
    match = (re.search(r"(?<!\w)(\d{1,2})\s*" + nouns, norm)
             or re.search(nouns + r"\s+(\d{1,2})", norm))
    if match:
        return max(1, min(_QUIZ_MAX_COUNT, int(match.group(1))))
    # An English number word next to a count noun.
    words_en = "|".join(_QUIZ_COUNT_WORDS_EN)
    match = re.search(r"\b(" + words_en + r")\s+" + nouns, lower)
    if match:
        return _QUIZ_COUNT_WORDS_EN[match.group(1)]
    # An Arabic number word next to a count noun, either order.
    words_ar = "|".join(_QUIZ_COUNT_WORDS_AR)
    match = (re.search(r"(" + words_ar + r")\s*" + nouns, norm)
             or re.search(nouns + r"\s*(" + words_ar + r")", norm))
    if match:
        return _QUIZ_COUNT_WORDS_AR[match.group(1)]
    # A singular question noun with no plural and no number
    # ("ask me a question", "اسألني سؤال") asks for one.
    if (re.search(r"\b(a|one)\s+question\b", lower)
            or (re.search(r"\bسؤال\b", norm)
                and not re.search(r"اسئله|questions", norm))):
        return 1
    return _QUIZ_DEFAULT_COUNT



# §103: curated learning resources for well-known topics —
# named, real resources only (Khan Academy, MIT OCW, standard
# textbooks, official docs). Each entry is (match substrings,
# [(name, purpose in Arabic, purpose in English)]). An
# unlisted topic gets NO resources, never an invented one.
_LEARN_RESOURCES = (
    (("algebra", "linear algebra", "الجبر"), [
        ("Khan Academy — Linear Algebra",
         "تمارين وأساسيات خطوة بخطوة",
         "step-by-step basics and drills"),
        ("MIT 18.06SC — Linear Algebra (Gilbert Strang)",
         "محاضرات ومسائل", "lectures and problem sets"),
        ("Linear Algebra Done Right (Axler)",
         "للنظرية والبراهين", "for theory and proofs"),
        ("Schaum's Outline of Linear Algebra",
         "تمارين كثيرة محلولة", "many solved exercises"),
        ("NumPy linear algebra docs",
         "للتطبيق بالكود", "for applying it in code"),
    ]),
    (("calculus", "التفاضل", "التكامل"), [
        ("Khan Academy — Calculus",
         "أساسيات وتمارين", "basics and drills"),
        ("MIT 18.01SC — Single Variable Calculus",
         "محاضرات ومسائل", "lectures and problem sets"),
        ("Calculus (Stewart)",
         "مرجع شامل مع تمارين", "a comprehensive reference"),
    ]),
    (("probability", "الاحتمالات", "الاحتمال"), [
        ("Khan Academy — Statistics and Probability",
         "أساسيات وتمارين", "basics and drills"),
        ("MIT 18.05 — Introduction to Probability and Statistics",
         "محاضرات ومسائل", "lectures and problem sets"),
        ("Introduction to Probability (Blitzstein & Hwang)",
         "للنظرية والأمثلة", "for theory and examples"),
    ]),
    (("statistics", "الإحصاء"), [
        ("Khan Academy — Statistics",
         "أساسيات وتمارين", "basics and drills"),
        ("OpenIntro Statistics",
         "كتاب مجاني مع تمارين", "a free book with exercises"),
        ("MIT 18.05 — Introduction to Probability and Statistics",
         "محاضرات ومسائل", "lectures and problem sets"),
    ]),
    (("machine learning", "تعلم الآلة", "التعلم الآلي"), [
        ("Machine Learning Specialization (Andrew Ng, Coursera)",
         "البداية المعتمدة للمجال",
         "the standard starting point"),
        ("Hands-On Machine Learning (Géron)",
         "للتطبيق العملي", "for hands-on practice"),
        ("fast.ai — Practical Deep Learning",
         "تعلم بالمشاريع", "learn by building"),
        ("scikit-learn docs",
         "مرجع المكتبة", "the library reference"),
    ]),
    (("deep learning", "التعلم العميق"), [
        ("fast.ai — Practical Deep Learning",
         "تعلم بالمشاريع", "learn by building"),
        ("Deep Learning (Goodfellow, Bengio & Courville)",
         "مرجع النظرية", "the theory reference"),
        ("PyTorch tutorials",
         "للتطبيق بالكود", "for applying it in code"),
    ]),
    (("python", "بايثون"), [
        ("Python docs tutorial",
         "المرجع الرسمي", "the official tutorial"),
        ("Python Crash Course (Matthes)",
         "للمبتدئين بالمشاريع", "beginner-friendly, project-based"),
        ("Real Python",
         "دروس عملية", "practical tutorials"),
    ]),
    (("data structures", "هياكل البيانات"), [
        ("Introduction to Algorithms (CLRS)",
         "مرجع النظرية", "the theory reference"),
        ("VisuAlgo",
         "تصور تفاعلي للخوارزميات",
         "interactive visualisations"),
        ("LeetCode",
         "تمارين ومسائل", "practice problems"),
    ]),
)



def _resources_for_topic(topic: str) -> list:
    """§103: curated resources for a well-known topic, or [] —
    never invented. Matches on the topic's text (Arabic or
    English), so the canonical "algebra" and the asked
    "الجبر الخطي" find the same list."""
    if not topic:
        return []
    norm = _norm_ar((topic or "").lower())
    for keys, resources in _LEARN_RESOURCES:
        if any(_norm_ar(k) in norm for k in keys):
            return resources
    return []



# §103: a zero-to-hero / from-zero learning request — the
# student wants a staged path, not one flat explanation.
# Journey markers only: the topic comes from the message
# itself (extract_topic / _resolve_topic), never from this
# list. A study-plan or quiz keyword wins over a journey
# marker ("خطة دراسة ... من الصفر" is a study plan), so the
# fresh check runs after the quiz/plan blocks in
# classify_message and before the explain block.
_LEARN_PATH_STRONG = (
    "zero to hero", "from zero to hero", "take me from zero",
    "زيرو تو هيرو", "من زيرو",
)

_LEARN_PATH_AR = ("من الصفر", "من البدايه")

_LEARN_PATH_EN_WEAK = ("from zero", "from scratch")

_LEARN_VERBS = (
    "علمني", "علم", "اتعلم", "أتعلم", "خدني", "خذني", "تاخدني",
    "وصلني", "teach", "learn", "take me", "walk me through",
    "show me", "guide me",
)

_LEARN_PATH_CONTINUE = (
    "كمل", "كمّل", "كمل الدرس", "الدرس التالي", "التالي",
    "اللي بعده", "المرحلة التالية", "المرحله التاليه",
    "واصل", "استمر", "كمل المسار",
    "next", "continue", "next lesson", "next stage", "go on",
)



def _is_learn_path_request(message: str) -> bool:
    """§103: True when the message asks to be taken from zero
    to hero on a topic — a staged path, not one explanation.
    Strong markers ("zero to hero", "من زيرو") are enough
    alone; the Arabic "من الصفر" / "من البدايه" are enough
    with a topic (nothing else says that); the English "from
    zero" / "from scratch" need a learn verb, so "count from
    zero" is not a path."""
    text = (message or "").strip()
    if not text:
        return False
    lower = text.lower()
    norm = _norm_ar(lower)
    if any(_norm_ar(m) in norm for m in _LEARN_PATH_STRONG):
        return True
    if any(_norm_ar(m) in norm for m in _LEARN_PATH_AR):
        return True
    if any(m in lower for m in _LEARN_PATH_EN_WEAK):
        if any(v in lower for v in _LEARN_VERBS):
            return True
        return _has_explain_signal(message)
    return False



def _is_learn_path_continuation(message: str, has_path: bool) -> bool:
    """§103: True when the message continues an active learning
    path ("كمل", "next lesson", ...) — there must be one, so
    the same words elsewhere mean nothing."""
    if not has_path:
        return False
    norm = _norm_ar((message or "").strip().lower())
    return any(_norm_ar(m) in norm for m in _LEARN_PATH_CONTINUE)



def _llm_learn_path_roadmap(topic: str, message: str) -> dict:
    """§103: one JSON call for the stages of a zero-to-hero path
    on the topic — 4 to 7 stages, from the very basics to a
    working command of the topic. Each stage has a short name
    (the concrete concept it teaches — the name the explain
    node will teach) and a one-line goal (what the student can
    do after it). Returns {"stages": [...]}. Raises on an
    invalid answer — the caller falls back to a single-stage
    path (the topic itself)."""
    from . import _llm_json
    lang = "Arabic" if is_arabic(message or topic) else "English"
    glossary = _glossary_note(f"{topic} {message}")
    glossary_block = ("\n" + glossary) if glossary else ""
    data = _llm_json(
        "Plan a zero-to-hero learning path for a student on the "
        "topic below: 4 to 7 stages, from the very basics to a "
        "working command of the topic. Each stage has a short "
        "name (the concrete concept it teaches) and a one-line "
        "goal (what the student can do after it). Every stage "
        "must be a concept OF this topic — a stage that belongs "
        "to a neighbouring or broader subject is wrong. Return "
        "JSON only: {\"stages\": [{\"name\": ..., \"goal\": ...}, "
        "...]}. "
        f"{_lang_instruction(lang, 'stages')}{glossary_block}\n"
        f"The student asked: {message}\n"
        f"Topic: {topic}")
    stages = data.get("stages")
    if (not isinstance(stages, list) or not 2 <= len(stages) <= 8
            or any(not isinstance(s, dict) or not s.get("name")
                   for s in stages)):
        raise ValueError("LLM learning path has the wrong shape")
    return {"stages": [{"name": str(s["name"]),
                        "goal": str(s.get("goal") or "")}
                       for s in stages]}



def _format_learn_path_roadmap(topic: str, stages: list, ar: bool,
                               resources: list | None = None) -> str:
    """§103: the roadmap header of a learning path — the stage
    list, then the curated resources when the topic has any.
    The stage names stay as the model wrote them."""
    total = len(stages)
    if ar:
        lines = [f"خطة التعلم: {topic} — {total} مراحل:"]
        for i, s in enumerate(stages, 1):
            goal = f" — {s['goal']}" if s.get("goal") else ""
            lines.append(f"{i}. {s['name']}{goal}")
        if resources:
            lines.append("مصادر للمسار:")
            for name, purpose, _en in resources:
                lines.append(f"- {name} — {purpose}")
    else:
        lines = [f"Learning path: {topic} — {total} stages:"]
        for i, s in enumerate(stages, 1):
            goal = f" — {s['goal']}" if s.get("goal") else ""
            lines.append(f"{i}. {s['name']}{goal}")
        if resources:
            lines.append("Resources for this path:")
            for name, _ar, purpose in resources:
                lines.append(f"- {name} — {purpose}")
    return "\n".join(lines)



def _learn_path_progress_line(current: int, total: int, ar: bool) -> str:
    """§103: the progress line a learning-path reply ends with
    — machine-readable for the free-chat continuation detector
    ("الدرس N من M" / "Lesson N of M") and human-readable for
    the student."""
    if ar:
        return (f"الدرس {current + 1} من {total} — رد بـ «كمل» "
                "للدرس التالي.")
    return (f"Lesson {current + 1} of {total} — reply \"continue\" "
            "for the next lesson.")



def _learn_path_footer(stages: list, current: int, ar: bool) -> str:
    """§103: what the student can do after this stage, and what
    comes next — never a mastery claim. The last stage points
    at the wrap-up instead of a next lesson."""
    goal = (stages[current] or {}).get("goal") or ""
    if ar:
        lines = []
        if goal:
            lines.append(f"بعد الدرس ده تقدر: {goal}")
        if current + 1 < len(stages):
            lines.append(
                f"الدرس الجاي: {stages[current + 1]['name']} — "
                "رد بـ «كمل» لما تكون جاهز.")
        else:
            lines.append("دي آخر مرحلة في المسار — رد بـ «كمل» "
                         "للخلاصة.")
        return "\n".join(lines)
    lines = []
    if goal:
        lines.append(f"After this lesson you can: {goal}")
    if current + 1 < len(stages):
        lines.append(
            f"Next lesson: {stages[current + 1]['name']} — "
            "reply \"continue\" when you are ready.")
    else:
        lines.append("That was the last stage — reply \"continue\" "
                     "for the wrap-up.")
    return "\n".join(lines)



def _restore_topic_spelling(topic: str, original: str) -> str:
    """§106: the learn-path branch extracts the topic from the
    _norm_ar-normalized message (so journey markers match in
    either spelling), but the topic itself must keep the
    spelling the user typed — _norm_ar's own contract is that
    the extracted topic is never rewritten ("الكيمياء العضويه"
    in a roadmap header is a misspelling, not a match).
    Align the topic's words to a contiguous run of the
    original message's words (compared after _norm_ar) and
    return the original run; fall back to the topic unchanged
    when no run matches (e.g. the topic came from the session,
    not this message)."""
    words = (topic or "").split()
    if not words:
        return topic or ""
    orig = (original or "").split()
    norm_topic = [_norm_ar(w) for w in words]
    n = len(norm_topic)
    for i in range(len(orig) - n + 1):
        if [_norm_ar(w) for w in orig[i:i + n]] == norm_topic:
            return " ".join(orig[i:i + n])
    return topic



def classify_message(message: str, session: dict | None = None) -> tuple:
    """Deterministic intent classification.

    Returns (intent, topic, reason). Intents: study_plan,
    explain_topic, generate_quiz, learn_path, evaluate_answer,
    clarify, greeting, unknown. Topic falls back to the session's
    last topic when the message names an intent but no new topic.
    """
    session = session or {}
    text = (message or "").strip()
    # §94: stray tokens (test ids, parentheticals, counts — see
    # strip_stray_tokens) are dropped from the copy the router
    # reads, so "اختبار91-2: علمني عن الجبر" routes as the teach
    # request it is, not as a quiz, and "علمني عن الجبر (91-2ب)"
    # still finds its topic. The routing decision depends on the
    # intent words, never on a stray token. The ORIGINAL text is
    # kept for the answer check below: a bare "3" is still an
    # answer, even though "3" is a stray token for routing.
    cleaned = strip_stray_tokens(text)
    lower = cleaned.lower()
    session_topic = session.get("last_topic") or ""

    # A greeting only wins when the message IS a greeting. A leading
    # "hello" / "السلام عليكم" followed by a real request ("explain
    # gravity", "اشرح لي...") is that request, not a greeting (bug
    # found 2026-12-03: "السلام عليكم هل من الممكن ان تشرح لي..."
    # came back greeting and the question was never answered).
    # The remainder after the greeting prefix decides: empty, or
    # with no intent signal (e.g. "hi there", "السلام عليكم ورحمة
    # الله وبركاته"), stays a greeting; anything else falls through
    # to the intent checks below.
    if lower in _GREETINGS:
        return "greeting", "", "message is a greeting"
    greet = re.match(
        r"^(hi|hello|hey|good (morning|afternoon|evening))\b", lower) \
        or _AR_GREETING_RE.match(lower)
    if greet:
        rest = lower[greet.end():].strip(" \t،,.!?؟")
        # A greeting continuation ("ورحمة الله وبركاته") is still a
        # greeting, not a topic: strip it before deciding.
        for cont in ("ورحمة الله وبركاته", "ورحمة الله", "وبركاته"):
            if rest.startswith(cont):
                rest = rest[len(cont):].strip(" \t،,.!?؟")
                break
        if not rest or (not _has_strong_intent(rest)
                        and not extract_topic(rest)):
            return "greeting", "", "message is a greeting"
    topic = extract_topic(cleaned)

    # Structural intent first: a quiz/plan/explain request beats
    # an answer-shaped message (e.g. "quiz me on gravity").
    # The match is morphological (see _stem_of), so "تختبرني"
    # matches the "اختبر" stem and "tested" the "test" stem.
    if _is_quiz_request(cleaned):
        # §102: the topic is the message's own subject when it
        # names one — only a genuine follow-up inherits the
        # session topic (see _resolve_topic).
        use_topic = _resolve_topic(topic, cleaned, session_topic)
        if use_topic:
            return ("generate_quiz", use_topic,
                    "message structurally asks to be quizzed and names "
                    "a topic (from the message or the session)")
        # A quiz request with no topic, but a document is uploaded
        # in this session: quiz the document ("اعمل عليه كويز").
        if has_session_doc(session.get("session_id") or ""):
            return ("generate_quiz", "",
                    "message asks for a quiz and a document is "
                    "uploaded in this session, so the document is "
                    "the topic")
        return ("clarify", "",
                "message asks for a quiz but names no topic")
    if _has_plan_signal(cleaned):
        # §102: see _resolve_topic — a new subject is the
        # message's own, never the inherited session topic.
        use_topic = _resolve_topic(topic, cleaned, session_topic)
        if use_topic:
            return ("study_plan", use_topic,
                    "message names a plan and a topic "
                    "(from the message or the session)")
        # A study-plan request with no topic, but a document is
        # uploaded in this session: plan the document ("عايز خطه
        # دراسه للكتاب دا").
        if has_session_doc(session.get("session_id") or ""):
            return ("study_plan", "",
                    "message asks for a study plan and a document "
                    "is uploaded in this session, so the document is "
                    "the topic")
        return ("clarify", "",
                "message asks for a study plan but names no topic")
    # §103: a zero-to-hero request is a staged path, not one
    # explanation — it wins over the explain keyword ("علمني
    # الجبر من الصفر" is a path), but a study-plan or quiz
    # keyword already won above.
    if _is_learn_path_request(cleaned):
        # The journey markers are not the topic: "learn python
        # from scratch" extracts "from scratch" as its topic —
        # strip the markers (longest first, on the normalized
        # spelling, so "من البداية" and "من البدايه" both go)
        # and re-extract, so the path is about python, not
        # about "from scratch".
        stripped = _norm_ar(cleaned)
        for marker in sorted(
                _LEARN_PATH_STRONG + _LEARN_PATH_AR
                + _LEARN_PATH_EN_WEAK, key=len, reverse=True):
            stripped = stripped.replace(_norm_ar(marker), " ")
        stripped = re.sub(r"\s+", " ", stripped).strip()
        use_topic = _resolve_topic(
            extract_topic(stripped) or topic, stripped,
            session_topic)
        # §106: the topic above was extracted from the
        # _norm_ar-normalized copy — restore the spelling the
        # user typed before it reaches the roadmap header, the
        # prompt and the persisted path state.
        use_topic = _restore_topic_spelling(use_topic, cleaned)
        if use_topic:
            return ("learn_path", use_topic,
                    "message asks to be taken from zero to hero "
                    "on a topic (from the message or the session)")
        if has_session_doc(session.get("session_id") or ""):
            return ("learn_path", "",
                    "message asks for a zero-to-hero path and a "
                    "document is uploaded in this session, so the "
                    "document is the topic")
        return ("clarify", "",
                "message asks for a zero-to-hero path but names "
                "no topic")

    if _has_explain_signal(cleaned):
        # §102: see _resolve_topic — this is the live stale-topic
        # site: a comparison question ("ما الفرق بين X و Y؟")
        # yields no extractable topic, and the old fallback
        # handed it the previous turn's topic.
        use_topic = _resolve_topic(topic, cleaned, session_topic)
        if use_topic:
            return ("explain_topic", use_topic,
                    "message structurally asks for an explanation and "
                    "names a topic (from the message or the session)")
        # An explanation request with no topic, but a document is
        # uploaded in this session: the document IS the topic
        # ("اشرح الملف", "summarize this") — explain it instead of
        # asking what the topic is.
        if has_session_doc(session.get("session_id") or ""):
            return ("explain_topic", "",
                    "message asks for an explanation and a document "
                    "is uploaded in this session, so the document is "
                    "the topic")
        return ("clarify", "",
                "message asks for an explanation but names no topic")

    # §103: continuing an active learning path ("كمل") — checked
    # after the strong intents and before the quiz-answer
    # catch-all, so "كمل" is a continuation, not a free-text
    # answer to the check question (the node nudges the student
    # to answer it first). A letter answer still grades.
    _lp = (session or {}).get("learn_path") or {}
    if _is_learn_path_continuation(cleaned, bool(_lp.get("stages"))):
        return ("learn_path", _lp.get("topic") or session_topic,
                "an active learning path is being continued")

    # An answer to the active quiz question.
    if _quiz_active(session) and _ANSWER_RE.search(text):
        return ("evaluate_answer", session_topic,
                "a quiz is active and the message looks like an answer "
                "(letter, number, or 'my answer is …')")

    # A free-text answer to the active quiz question. Strong intents
    # (quiz/plan/explain) already returned above, so anything left
    # while a quiz is active is an answer attempt, not a new request
    # — it is graded by the LLM when a key is present, and otherwise
    # the student is asked for a letter instead of being marked
    # wrong for wording.
    if _quiz_active(session):
        return ("evaluate_answer", session_topic,
                "a quiz is active and the message has no other intent, "
                "so it is graded as a free-text answer")

    # A bare topic, or a vague study request: something is missing.
    if topic:
        return ("clarify", topic,
                "message names a topic but no clear intent — "
                "I need to know what to do with it")
    if re.search(r"\b(help|study|learn|revise)\b", lower) or re.search(
            r"ساعدني|أذاكر|اذاكر|أتعلم|اتعلم|أراجع|اراجع|مذاكرة", lower):
        return ("clarify", "",
                "message is a vague study request with no topic "
                "and no clear intent")
    return ("unknown", "", "no intent keyword, topic or answer pattern matched")



def _llm_classify(message: str, session: dict) -> tuple:
    """Classify one message with the LLM (temperature 0, JSON only).

    Used ONLY when the keyword rules cannot decide the intent
    (`unknown`, or `clarify` with a topic but no intent) — the LLM
    is the fallback router, not the router. Returns (intent, topic).
    Raises on an invalid intent, a non-string topic, or an LLM
    failure (the caller keeps the keyword result `unknown`).
    The session context (last topic, active quiz) is in the prompt
    so the LLM can route answers and follow-ups, not just fresh
    requests."""
    from . import _llm_json
    _INTENTS = {"study_plan", "explain_topic", "generate_quiz",
                "learn_path", "evaluate_answer", "clarify",
                "greeting", "unknown"}
    last_topic = session.get("last_topic") or ""
    quiz = session.get("current_quiz") or {}
    quiz_active = bool(quiz and quiz.get("current_index", 0)
                       < len(quiz.get("questions", [])))
    context = []
    if last_topic:
        context.append(f"The student's last topic was '{last_topic}'.")
    if quiz_active:
        context.append(f"A quiz on '{quiz.get('topic')}' is currently "
                       "active; a message answering it is evaluate_answer.")
    context.append("No quiz is active." if not quiz_active else "")
    prompt = (
        "You route one student message for a study assistant. "
        "Return JSON only: {\"intent\": ..., \"topic\": ...}. "
        "intent is exactly one of: study_plan (wants a study plan or "
        "schedule), explain_topic (wants a topic explained, compared, "
        "or clarified), generate_quiz (wants quiz/test/practice "
        "questions), learn_path (wants to learn a topic from zero "
        "to hero — a staged path, not one explanation), "
        "evaluate_answer (answers the active quiz "
        "question), clarify (the message names a topic but no clear "
        "intent, or asks for study help with no topic), greeting "
        "(says hello), unknown (no study intent at all, e.g. "
        "gibberish or a joke request). topic is the subject in 1-5 "
        "words, or null when there is none — never invent one. A "
        "bare topic name alone (e.g. \"mitosis\") is clarify with "
        "that topic, not unknown. A student stuck on homework about "
        "a topic, or confused about a topic, usually wants an "
        "explanation of that topic.\n"
        "Examples (different messages, same patterns):\n"
        "- \"I can't tell apart the nucleus and the nucleolus, help?\""
        " -> {\"intent\": \"explain_topic\", \"topic\": \"nucleus and "
        "nucleolus\"}\n"
        "- \"I'm stuck on my chemistry homework\" -> "
        "{\"intent\": \"explain_topic\", \"topic\": \"chemistry\"}\n"
        "- \"My history exam is next Monday and I'm lost\" -> "
        "{\"intent\": \"study_plan\", \"topic\": \"history\"}\n"
        "- \"اشرح لي الجاذبية\" -> "
        "{\"intent\": \"explain_topic\", \"topic\": \"الجاذبية\"}\n"
        "- \"اختبرني في الكسور\" -> "
        "{\"intent\": \"generate_quiz\", \"topic\": \"الكسور\"}\n"
        "- \"Take me from zero to hero in linear algebra\" -> "
        "{\"intent\": \"learn_path\", \"topic\": \"linear algebra\"}\n"
        "- \"blorp\" -> {\"intent\": \"unknown\", \"topic\": null}\n"
        + "\n".join(c for c in context if c)
        + f"\nMessage: {message}")
    data = _llm_json(prompt, min_interval=2.0, utility=True)
    intent = data.get("intent")
    if intent not in _INTENTS:
        raise ValueError(f"LLM router returned unknown intent {intent!r}")
    topic = data.get("topic")
    if topic is not None and not isinstance(topic, str):
        raise ValueError("LLM router returned a non-string topic")
    return intent, (topic or "").strip()



def _node_route(state: dict) -> dict:
    """Route node: pending-clarification completion, then the
    keyword rules, then (only when the rules cannot decide) the LLM
    router — with the exact-match cache. Sets intent / topic /
    router and the router trace steps."""
    from . import _llm_classify
    trace = _new_trace(state)
    clean = state["message"]
    # §94: the router reads the stray-token-free copy (see
    # classify_message) — a "Quiz 7:" label or "(test)" aside
    # must not flip the routing. The original message is kept
    # for the LLM router and for history.
    routed = strip_stray_tokens(clean)
    session = state  # the graph state IS the session
    chat_mode = state.get("chat_mode") or "free"
    if chat_mode == "quiz":
        # Unified quiz mode: the same quiz engine as the tutor
        # (_node_quiz / _node_grade, current_quiz in the session
        # state), but the mode itself decides the intent — no
        # keyword router needed. While a quiz is active, any
        # message that is not a fresh quiz request on a new topic
        # is an answer attempt; otherwise the message (or the
        # session's last topic, or the uploaded document) starts
        # a quiz; with no topic at all, clarify asks for one.
        # A pending clarification (topic supplied after the
        # ask) completes exactly like the tutor's.
        pending = state.get("pending_clarification")
        if pending and not _has_strong_intent(routed):
            pending_topic = extract_topic(clean)
            if pending_topic:
                trace.add("router",
                          "pending clarification completed: the "
                          f"student supplied the quiz topic "
                          f"'{pending_topic}' (deterministic rule, "
                          "not the LLM)")
                return {"intent": "generate_quiz",
                        "topic": pending_topic, "router": "keyword",
                        "pending_clarification": None,
                        "trace": trace.steps}
        norm = _norm_ar(routed.lower())
        quiz_topic = extract_topic(clean) or ""
        # §96 (P2-2): an explicit quiz-request phrase ALWAYS wins
        # over grading — even on the same topic as the active
        # quiz. A student re-asking "اختبرني في الكسور" mid-quiz
        # wants a fresh quiz, not to have the request graded as
        # an answer; the old same-topic condition swallowed the
        # request and graded it instead.
        fresh_request = (_is_quiz_request(routed)
                         and bool(quiz_topic))
        if _quiz_active(state) and not fresh_request:
            trace.add("router",
                      "quiz mode: a quiz is active and the message "
                      "is not a fresh quiz request, so it is graded "
                      "as an answer (deterministic rule, not the LLM)")
            return {"intent": "evaluate_answer",
                    "topic": state.get("last_topic") or "",
                    "router": "keyword", "trace": trace.steps}
        topic = (quiz_topic or state.get("last_topic") or "")
        if topic or has_session_doc(state.get("session_id") or ""):
            label = topic or "the uploaded document"
            trace.add("router",
                      f"quiz mode: starting a quiz on '{label}' "
                      "(deterministic rule, not the LLM)")
            return {"intent": "generate_quiz", "topic": topic,
                    "router": "keyword", "trace": trace.steps}
        trace.add("router",
                  "quiz mode: no topic to quiz on, so I ask for "
                  "one instead of guessing (deterministic rule, "
                  "not the LLM)")
        return {"intent": "clarify", "topic": "",
                "router": "keyword", "trace": trace.steps}
    if state.get("free") and chat_mode != "tutor":
        # Free chat: no TUTOR router — no greeting trap, no
        # clarification, no "unknown". The message is answered
        # directly by the free node (the unified chat screen's
        # mode), whose own router (decision 74-fix) decides the
        # tool policy there. The tutor section never sets this
        # flag.
        trace.add("free_chat",
                  "free chat: the tutor router is skipped — the "
                  "message is answered directly, whatever it is")
        return {"intent": "free_chat", "topic": "",
                "router": "free", "trace": trace.steps}
    pending = state.get("pending_clarification")
    intent = topic = reason = None
    router_used = "keyword"
    updates: dict = {}
    if pending and not _has_strong_intent(routed):
        pending_topic = extract_topic(clean)
        if pending_topic:
            intent = pending.get("intent") or "study_plan"
            topic = pending_topic
            reason = ("pending clarification completed: the student "
                      f"supplied the missing topic '{pending_topic}' "
                      f"for the pending {intent}")
            trace.add("router",
                      reason + " (deterministic rule, not the LLM)")
            updates["pending_clarification"] = None
    if intent is None:
        intent, topic, reason = classify_message(clean, session)
        trace.add("router",
                  f"intent={intent}: {reason} (deterministic rule, "
                  "not the LLM)")
        # The LLM router runs only when the rules could not decide
        # the intent: `unknown`, or `clarify` where the rules found
        # a topic but no intent ("Could you go over gravity?").
        # It never runs when the rules already know the intent, and
        # never when a clarification is only missing a topic
        # ("make a quiz") — the LLM must not invent one.
        needs_llm = (intent == "unknown"
                     or (intent == "clarify" and topic
                         and not _has_strong_intent(routed)))
        if needs_llm and llm.available():
            # Keyword rules found nothing: one constrained LLM call
            # may route the paraphrase. Any failure or invalid
            # answer keeps the keyword result — the LLM never
            # invents an intent for a message with none, and it
            # never overrides a rule that already decided. A
            # repeated message in the same session context reuses
            # the cached decision instead of calling.
            cache_key = _router_cache_key(clean, session)
            cached = _ROUTER_CACHE.get(cache_key)
            if cached is not None:
                intent, topic = cached
                router_used = "llm"
                trace.add("llm_router_cached",
                          f"intent={intent}: same message and session "
                          "context as before, so the cached LLM "
                          "decision is reused (no LLM call)")
            else:
                try:
                    llm_intent, llm_topic = _llm_classify(clean, session)
                    session_topic = session.get("last_topic") or ""
                    if llm_intent in ("study_plan", "explain_topic",
                                      "generate_quiz", "learn_path"):
                        # §102: the LLM's topic, the keyword
                        # topic, or the message's own subject —
                        # the session topic only for a genuine
                        # follow-up (see _resolve_topic).
                        use_topic = _resolve_topic(
                            llm_topic or topic, routed, session_topic)
                        if not use_topic:
                            llm_intent, llm_topic = "clarify", ""
                        else:
                            llm_topic = use_topic
                    intent, topic = llm_intent, llm_topic
                    router_used = "llm"
                    if len(_ROUTER_CACHE) >= _ROUTER_CACHE_MAX:
                        _ROUTER_CACHE.pop(next(iter(_ROUTER_CACHE)))
                    _ROUTER_CACHE[cache_key] = (intent, topic)
                    trace.add("llm_router",
                              f"intent={intent}: keyword rules could not "
                              "decide the intent, so the LLM classified it "
                              f"(topic={topic!r})")
                except Exception as exc:  # noqa: BLE001 - keep keyword result
                    trace.add("llm_router_failed",
                              f"LLM routing failed ({exc}); keeping the "
                              f"keyword result '{intent}'")
        if intent != "clarify":
            updates["pending_clarification"] = None
    updates.update({"intent": intent, "topic": topic,
                    "router": router_used, "trace": trace.steps})
    return updates



def _route_to_node(state: dict) -> str:
    """Conditional edge from the route node: the intent selects the
    action node."""
    return state.get("intent") or "unknown"



def _node_greet(state: dict) -> dict:
    trace = _new_trace(state)
    trace.add("greeting", "no tool needed for a greeting")
    if is_arabic(state.get("message") or ""):
        reply = ("أهلاً! أقدر أساعدك في المذاكرة. اطلب مني خطة "
                 "دراسة أو شرح موضوع أو اختبار — مثلاً: 'اعمل خطة "
                 "دراسة للتمثيل الضوئي لمدة 3 أيام' أو 'اشرح "
                 "الجاذبية' أو 'اختبرني في الجبر'.")
    else:
        reply = ("Hi! I can help you study. Ask me for a study "
                 "plan, an explanation, or a quiz — for example: "
                 "'Make a study plan for photosynthesis over 3 "
                 "days', 'Explain gravity', or 'Quiz me on algebra'.")
    return {
        "reply": reply,
        "trace": trace.steps,
    }



def _node_unknown(state: dict) -> dict:
    trace = _new_trace(state)
    trace.add("unknown", "no intent matched, so no tool is selected")
    # Fix round 86: a bare quiz answer ("a", "B", " c ") with no
    # quiz active in this thread is not a mystery message — it is
    # an answer to a quiz this thread does not have. The quiz
    # state lives in the server's per-instance SQLite
    # checkpointer, so a turn that lands on a fresh instance
    # finds no quiz; the parser itself already grades bare
    # letters fine when the quiz IS active (proven by test).
    # Say so plainly instead of the generic unknown reply, so
    # the student re-asks for the quiz instead of wondering
    # what the tutor did not understand. The language follows
    # the message or, for a bare letter, the session's topic.
    if _ANSWER_RE.search(state.get("message") or ""):
        ar = is_arabic(state.get("message") or "") or is_arabic(
            state.get("last_topic") or "")
        trace.add("unknown_no_quiz",
                  "the message looks like a quiz answer but no "
                  "quiz is active in this thread, so I say so "
                  "instead of the generic unknown reply")
        reply = ("مفيش اختبار شغال دلوقتي. اطلب اختبار جديد — "
                 "مثلاً: 'اختبرني في التمثيل الضوئي' — وبعدها "
                 "جاوب بحرف الإجابة.") if ar else \
            ("There is no active quiz right now. Ask me for a "
             "quiz first — for example 'Quiz me on "
             "photosynthesis' — then answer with the letter.")
        return {"reply": reply, "trace": trace.steps}
    if is_arabic(state.get("message") or ""):
        reply = ("مش متأكد قصدك إيه بالظبط. أقدر أعمل خطة دراسة، "
                 "أو أشرح موضوع، أو أعملك اختبار، أو أصحح إجابتك "
                 "في الاختبار. جرّب حاجة زي 'اشرح التمثيل الضوئي' "
                 "أو 'اختبرني في الكسور'.")
    else:
        reply = ("I am not sure what you mean by that. I can make "
                 "a study plan, explain a topic, quiz you, or check "
                 "your answer to a quiz question. Try something "
                 "like 'Explain photosynthesis' or 'Quiz me on "
                 "fractions'.")
    return {
        "reply": reply,
        "trace": trace.steps,
    }
