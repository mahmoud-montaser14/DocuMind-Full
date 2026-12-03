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
    # 1. Topic-keyed lookup (longest key first).
    for key in sorted(notes, key=len, reverse=True):
        if key in text:
            return {"key": key, "text": notes[key]}
    # 2. Token matching on content words.
    query_tokens = {t for t in re.findall(r"[a-z]+", text)
                    if t not in _STOPWORDS}
    if not query_tokens:
        return None
    best_key, best_score = None, 0
    for key in sorted(notes):
        note_tokens = set(re.findall(r"[a-z]+", notes[key].lower()))
        score = len(query_tokens & note_tokens)
        if score > best_score:
            best_key, best_score = key, score
    if best_key is None:
        return None
    return {"key": best_key, "text": notes[best_key]}
