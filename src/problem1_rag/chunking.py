"""Chunking: split text into overlapping chunks without splitting meaning
across boundaries where it can be avoided.

Chunks are ~500 tokens (≈2,000 characters) with 200 characters of overlap,
split on paragraph, then sentence, boundaries.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

CHUNK_SIZE_CHARS = 2000
CHUNK_OVERLAP_CHARS = 200

# Arabic question mark ؟ (U+061F) splits sentences the same way . ! ?
# do; Arabic text otherwise chunks exactly like English (character
# counts, not words — no ASCII assumption anywhere in this file).
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?؟])\s+")


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str


def chunk_text(text: str, doc_id: str, size: int = CHUNK_SIZE_CHARS,
               overlap: int = CHUNK_OVERLAP_CHARS) -> list[Chunk]:
    """Split `text` into overlapping chunks, keeping sentences intact."""
    sentences: list[str] = []
    for paragraph in text.split("\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        sentences.extend(s for s in _SENTENCE_SPLIT.split(paragraph) if s.strip())
    if not sentences:
        return []

    chunks: list[Chunk] = []
    current = ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) > size and current:
            chunks.append(current)
            # Overlap: carry the tail of the previous chunk forward.
            current = current[-overlap:] + " " + sentence if len(current) > overlap else sentence
            current = current.strip()
        else:
            current = candidate
    if current.strip():
        chunks.append(current)
    return [Chunk(id=f"{doc_id}#c{i}", doc_id=doc_id, text=c.strip())
            for i, c in enumerate(chunks) if c.strip()]
