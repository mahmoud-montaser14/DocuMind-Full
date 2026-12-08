"""Grounding retrieval for Problem 3 — curated source notes.

The notes in source_notes/ are the agent's source of truth: short,
hand-written factual notes, one per bank topic, consistent with the
question/explanation banks in tools.py. The LLM generates
explanations and quizzes FROM a retrieved note (when one exists for
the topic) instead of from its own memory, so the content is
grounded in a source the evaluation can check.

Retrieval is deliberately simple and deterministic — this is a
topic-keyed lookup plus token matching over ten short notes, not
semantic search:
1. If the topic names a note key ("mitosis", "water cycle"), that
   note wins (longest key first, so "cell biology" beats "cells").
2. Otherwise the query's content tokens are scored against every
   note's tokens; the best note wins if at least one content token
   matches (so "the Calvin cycle" finds the photosynthesis note,
   which covers it).
3. Nothing matches -> None: the caller falls back to the ungrounded
   LLM path, labelled honestly (grounded=False).

Nothing here imports Problem 1 or any shared package — the notes
and the retriever live in this folder, like everything else in
this problem.
"""
from __future__ import annotations

import re
from pathlib import Path

_NOTES_DIR = Path(__file__).resolve().parent / "source_notes"

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "in", "on", "for", "about",
    "to", "is", "are", "was", "were", "what", "how", "why", "when",
    "where", "which", "who", "does", "do", "can", "you", "me", "my",
    "i", "explain", "tell", "give", "please", "happens", "happen",
    "during", "difference", "between", "sort", "out", "confused",
    "stuck", "help", "need", "know", "understand", "like", "five",
    "some", "questions", "quiz", "plan", "study", "test", "exam",
}

# Arabic stopwords (raw forms, checked before normalisation):
# pronouns, prepositions, question words and intent words — never
# topic content ("دورة", "الماء", "الخلية" are content, not stops).
_AR_STOPWORDS = {
    "ما", "هو", "هي", "هم", "هن", "أنت", "انت", "أنتم", "انتم", "أنا",
    "انا", "نحن", "هذا", "هذه", "ذلك", "تلك", "هؤلاء", "أولئك",
    "اولئك", "في", "من", "إلى", "الى", "عن", "على", "أن", "ان", "إن",
    "لا", "لم", "لن", "هل", "كيف", "لماذا", "ماذا", "متى", "أين",
    "اين", "أي", "اي", "أو", "او", "و", "ثم", "لكن", "إذا", "اذا",
    "لو", "قد", "لقد", "كان", "كانت", "يكون", "تكون", "مع", "بعد",
    "قبل", "بين", "عند", "لدي", "هناك", "كل", "بعض", "الذي", "التي",
    "الذين", "اللاتي", "اللواتي", "اشرح", "اشرحي", "عرف", "عرّف",
    "شرح", "اختبر", "اختبرني", "امتحن", "امتحنني", "أسئلة",
    "اسئلة", "سؤال", "اختبار", "امتحان", "ادرس", "علمني", "فهمني",
    "أريد", "اريد", "أعطني", "اعطني", "لي", "لك", "له", "لها", "به",
    "بها", "فيه", "فيها", "منه", "منها", "إليه", "اليه", "إليها",
    "اليها", "عليه", "عليها", "ليس", "ليست",
}

_AR_DIACRITICS = re.compile(r"[\u064B-\u0652\u0640]")
_AR_ALEF = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه",
                          "ى": "ي"})


def _normalize_ar_token(token: str) -> str:
    """Light Arabic normalisation for retrieval matching only:
    strip diacritics, unify alef forms and ة/ى endings, and drop
    the definite article ال — so 'الانقسام' matches 'انقسام' and
    'الخلية' matches 'خلية'. The note text itself is never
    changed; this only affects which note a query matches."""
    token = _AR_DIACRITICS.sub("", token)
    token = token.translate(_AR_ALEF)
    # The preposition لِـ merges with the article in writing
    # ("للجاذبية" is ل + الجاذبية, alef dropped): restore ال first.
    if token.startswith("لل") and len(token) >= 4:
        token = "ال" + token[2:]
    if token.startswith("ال") and len(token) >= 4:
        token = token[2:]
    return token


def _content_tokens(text: str) -> set:
    """Content words of a query or a note, English and Arabic:
    lowercase English words minus stopwords, plus normalised
    Arabic words minus Arabic stopwords."""
    tokens = {t for t in re.findall(r"[a-z]+", (text or "").lower())
              if t not in _STOPWORDS}
    # Arabic letters only (U+0621-U+064A): the wider Arabic block
    # would also swallow punctuation such as ؟ and ، into tokens.
    for t in re.findall(r"[\u0621-\u064A]+", text or ""):
        if t in _AR_STOPWORDS:
            continue
        norm = _normalize_ar_token(t)
        if norm:
            tokens.add(norm)
    return tokens

_NOTES: dict | None = None


def _load_notes() -> dict:
    """Load every note once (key -> text); the key is the filename
    without .txt, with '-' turned back into a space."""
    global _NOTES
    if _NOTES is None:
        notes = {}
        if _NOTES_DIR.is_dir():
            for path in sorted(_NOTES_DIR.glob("*.txt")):
                key = path.stem.replace("-", " ")
                notes[key] = path.read_text(encoding="utf-8").strip()
        _NOTES = notes
    return _NOTES


def list_note_topics() -> list:
    """The topics with a source note, sorted."""
    return sorted(_load_notes())


def retrieve_note(topic: str) -> dict | None:
    """Find the source note for a topic, or None.

    Returns {"key": <topic key>, "text": <note text>}."""
    notes = _load_notes()
    if not notes or not (topic or "").strip():
        return None
    text = (topic or "").strip().lower()
    # Same لِـ + ال merge as in _normalize_ar_token: a topic such
    # as "للجاذبية" must still match the "الجاذبية" key.
    text = re.sub(r"\bلل", "ال", text)
    # 1. Topic-keyed lookup (longest key first).
    for key in sorted(notes, key=len, reverse=True):
        if key in text:
            return {"key": key, "text": notes[key]}
    # 2. Token matching on content words (English and Arabic).
    # Score is (body matches, definition-paragraph matches): a
    # token in the note's opening paragraph — the definition —
    # breaks ties, so "الخلايا" finds the cells note (its
    # definition is about cells) rather than the mitosis note
    # (which only mentions cells in passing).
    query_tokens = _content_tokens(text)
    if not query_tokens:
        return None
    best_key, best_score = None, (0, 0)
    for key in sorted(notes):
        note_text = notes[key]
        body_score = len(query_tokens & _content_tokens(note_text))
        # Head = title + first paragraph (the definition): notes
        # start with a title line, a blank line, then the definition.
        parts = note_text.split("\n\n")
        head = "\n\n".join(parts[:2])
        head_score = len(query_tokens & _content_tokens(head))
        score = (body_score, head_score)
        if score > best_score:
            best_key, best_score = key, score
    if best_key is None:
        return None
    # §106: a note grounds a topic only if it evidences a strict
    # majority of the topic's content tokens in its body. A
    # single shared word is not evidence — live, the algebra
    # note (which mentions factoring "التحليل" in passing)
    # grounded "التحليل العددي" (numerical analysis), a
    # different subject sharing one word of two. The head
    # (title + definition) stays a tie-breaker only, as
    # designed: the photosynthesis note covers the Calvin cycle
    # in its body, not its definition, and must still ground it.
    if 2 * best_score[0] <= len(query_tokens):
        return None
    return {"key": best_key, "text": notes[best_key]}
