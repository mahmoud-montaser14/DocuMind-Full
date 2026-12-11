"""Session-context language (Stage F9 tutor, shared by every
mode since Stage F10).

The user's rule: the answer language comes from the WHOLE
SESSION context (all prior user messages in the thread),
unless the user explicitly specifies a language in the
current message — an explicit instruction always wins.

Intent-based, not a pattern list: the session vote counts
only messages whose language is determinable (Arabic script
vs Latin stopwords); neutral messages (a number, a bare
name, a lone emoji) vote nothing, and recency breaks ties.
An explicit request is a language NAME plus a request verb
("answer in English", "رد بالإنجليزي") or a bare adverbial
in a short message ("in English", "بالعربي") — a bare
mention of a language ("I like English books") is a topic,
not an instruction, and a translation question ("What does
'answer' mean in Arabic?") asks about a word, not for a
reply language.
"""
from __future__ import annotations

import re

from problem1_rag.libraries.normalize import normalize_arabic


# Request verbs that turn a language NAME into an explicit
# language instruction. The verb + name pair is the intent;
# "speak" is deliberately NOT here — "Do you speak
# English?" asks about a capability, not for a reply
# language.
_REQUEST_VERBS_EN = (
    "answer", "respond", "reply", "write", "explain", "tell",
    "use")
_REQUEST_VERBS_AR = (
    "رد", "جاوب", "أجب", "اجب", "اكتب", "اشرح", "علّم", "علم",
    "قول", "اتكلم", "تكلم", "تحدث")
# Words that mark a TRANSLATION question, not a language
# choice: "What does 'answer' mean in Arabic?" asks what a
# word means IN Arabic — the reply language stays the
# session's. Any of these anywhere in the message vetoes
# the explicit-request reading.
_TRANSLATION_WORDS_EN = (
    "mean", "means", "meaning", "translate", "translation")
_TRANSLATION_WORDS_AR = ("معنى", "يعني", "ترجم", "ترجمة")
# Arabic forms of the two languages the tutor answers in
# (bare + the بـ adverbial). The English display names come
# from _LANGUAGE_NAMES at call time, so every language the
# system knows is recognisable — the tutor only honours
# Arabic/English, and the caller decides what an explicit
# request for another language means.
_ARABIC_NAMES = {
    "ar": ("العربية", "العربي", "عربي", "بالعربية", "بالعربي"),
    "en": ("الإنجليزية", "الإنجليزي", "إنجليزي", "انجليزي",
           "بالإنجليزية", "بالإنجليزي"),
}
# Adverbial forms only ("in X" / "بالX"): the form a
# language choice takes. A bare name ("English history")
# is a topic, never an instruction. The "in X" forms are
# built from _LANGUAGE_NAMES at call time (see
# _adverbial_names), so every known language has one.
_ARABIC_ADVERBIAL = {
    "ar": ("بالعربية", "بالعربي"),
    "en": ("بالإنجليزية", "بالإنجليزي"),
}


def _language_names() -> dict[str, tuple[str, ...]]:
    """code -> all recognised name forms (English display
    name, its "in X" adverbial, + Arabic forms for ar/en)."""
    from .nodes_free import _LANGUAGE_NAMES
    names: dict[str, list[str]] = {}
    for code, display in _LANGUAGE_NAMES.items():
        names[code] = [display.lower(), "in " + display.lower()]
    for code, forms in _ARABIC_NAMES.items():
        names.setdefault(code, []).extend(forms)
    return {code: tuple(forms) for code, forms in names.items()}


def _adverbial_names() -> dict[str, tuple[str, ...]]:
    """code -> adverbial forms only ("in X" / "بالX"). The
    "in X" form is built for every language the system
    knows, so "answer in French" is recognised as an
    explicit request for French (the caller decides it
    cannot be honoured)."""
    from .nodes_free import _LANGUAGE_NAMES
    out: dict[str, list[str]] = {}
    for code, display in _LANGUAGE_NAMES.items():
        out.setdefault(code, []).append("in " + display.lower())
    for code, forms in _ARABIC_ADVERBIAL.items():
        out.setdefault(code, []).extend(forms)
    return {code: tuple(forms) for code, forms in out.items()}


def _word_re(word: str) -> "re.Pattern[str]":
    return re.compile(r"\b" + re.escape(word) + r"\b",
                      re.IGNORECASE)


def _verb_adjacent_to_name(hay: str, name: str) -> bool:
    """True when a request verb is immediately followed by
    `name` ("رد عربي", "Answer English") — the bare name
    right after the verb is an instruction; a name two words
    on ("Tell me about English") is a topic, not a language
    choice."""
    words = hay.split()
    verbs = {normalize_arabic(v).lower()
             for v in _REQUEST_VERBS_EN + _REQUEST_VERBS_AR}
    return any(w in verbs and i + 1 < len(words)
               and words[i + 1] == name
               for i, w in enumerate(words))


def explicit_language_request(message: str) -> str | None:
    """The language the user explicitly asks the reply to be
    in, or None. Returns the display name ("Arabic" /
    "English" / ...). Rules, in order:
    - a translation question is never a language choice;
    - verb + adverbial name ("answer in English",
      "رد بالإنجليزي"), any length;
    - verb immediately followed by a bare name, short
      message only ("رد عربي") — a name two words on
      ("Tell me about English") is a topic;
    - bare adverbial, short message only, no question mark
      ("in English", "بالعربي").
    A bare name without a verb is a topic ("I like English
    books", "English history") — never an instruction."""
    text = message or ""
    if not text.strip():
        return None
    # One haystack for every match: normalised (alef/yeh
    # variants unified, diacritics stripped) and lowercased —
    # the name and verb forms are normalised the same way,
    # so "بالإنجليزي" matches text that writes "بالانجليزي".
    hay = normalize_arabic(text).lower()
    words = hay.split()
    if any(_word_re(normalize_arabic(w).lower()).search(hay)
           for w in _TRANSLATION_WORDS_EN):
        return None
    if any(_word_re(normalize_arabic(w).lower()).search(hay)
           for w in _TRANSLATION_WORDS_AR):
        return None
    has_verb = (any(_word_re(normalize_arabic(v).lower()).search(hay)
                    for v in _REQUEST_VERBS_EN)
                or any(_word_re(normalize_arabic(v).lower()).search(hay)
                       for v in _REQUEST_VERBS_AR))
    has_question = "?" in text or "؟" in text
    short = len(words) <= 4
    names = _language_names()
    adverbials = _adverbial_names()
    # Longest name first, so "in english" beats "english".
    ordered: list[tuple[str, str, bool]] = []
    for code, forms in names.items():
        for form in forms:
            ordered.append((code, form, form in adverbials.get(code, ())))
    ordered.sort(key=lambda item: -len(item[1]))
    for code, form, is_adverbial in ordered:
        needle = normalize_arabic(form).lower()
        if not _word_re(needle).search(hay):
            continue
        if has_verb and is_adverbial:
            return _display_name(code)
        if (has_verb and short and not has_question
                and not is_adverbial
                and _verb_adjacent_to_name(hay, needle)):
            return _display_name(code)
        if short and is_adverbial and not has_question:
            return _display_name(code)
    return None


def _display_name(code: str) -> str:
    from .nodes_free import _LANGUAGE_NAMES
    return _LANGUAGE_NAMES.get(code, code)


_LATIN_WORD_RE = re.compile(r"[A-Za-z]+")


def session_language(messages) -> str | None:
    """The session's language from its user messages:
    majority vote over determinable messages, recency
    breaking ties. `messages` are history entries ({"role",
    "content"}) or plain strings; only user messages vote
    (an assistant reply in the wrong language must not
    reinforce itself). Returns "Arabic" / "English" / None
    (no determinable user message). Only Arabic/English
    vote: the tutor answers in those two, and any other
    language is neither.

    Stage F10: the vote is SCRIPT-based, not stopword-based.
    The old detector (_detect_language) returned "unknown"
    for short English messages with no stopwords ("Explain
    photosynthesis", "make flashcards") — so a whole English
    session of imperatives voted nothing and the session
    rule silently did nothing. A message votes Arabic when
    it carries any Arabic letter; else it votes English
    when it carries at least two Latin words (a sentence in
    a Latin-script language — English, in this two-language
    system). A BARE Latin word ("fractions", "LLMs") votes
    nothing: a single word is usually a topic or a name,
    language-neutral in either session. Numbers, symbols
    and other scripts abstain."""
    votes = {"Arabic": 0, "English": 0}
    last: str | None = None
    for m in messages or []:
        if isinstance(m, dict):
            if m.get("role") not in (None, "user"):
                continue
            text = m.get("content") or ""
        else:
            text = str(m or "")
        if _ARABIC_LETTER_RE.search(text):
            votes["Arabic"] += 1
            last = "Arabic"
        elif len(_LATIN_WORD_RE.findall(text)) >= 2:
            votes["English"] += 1
            last = "English"
    if votes["Arabic"] == votes["English"]:
        return last if votes["Arabic"] else None
    return ("Arabic" if votes["Arabic"] > votes["English"]
            else "English")


_ARABIC_LETTER_RE = re.compile(r"[\u0600-\u06ff]")


def reply_language(message: str, history=None) -> str:
    """The reply language for one turn, from the WHOLE
    SESSION context (Stage F10 — the user's rule, now shared
    by every mode, not only the tutor): an explicit language
    instruction in the current message always wins; else the
    session's language (majority vote over the history's user
    messages, recency breaking ties); else the current
    message's own script (any Arabic letter → Arabic).
    `history` is the graph history ({"role", "content"}) or
    plain user-message strings, as session_language takes
    them. An explicit request for a language the system does
    not answer in (French, ...) falls back to the session,
    not to English — same rule as the tutor's F9 wiring.
    Returns "Arabic" or "English", never None."""
    explicit = explicit_language_request(message or "")
    if explicit is not None and explicit in ("Arabic", "English"):
        return explicit
    session = session_language(history or [])
    if session is not None:
        return session
    return ("Arabic"
            if _ARABIC_LETTER_RE.search(message or "")
            else "English")
