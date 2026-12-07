"""Per-session uploaded documents for Problem 3 — the tutor can
answer from a PDF the student uploaded in the tutor tab.

Self-contained like everything else in this problem: the PDF is
read with pypdf (already a project dependency), the text is kept
in memory keyed by session id — one active document per session,
uploading a new one replaces it — and retrieval reuses the same
token matching as retrieval.py over ~1500-char chunks.

The document is a grounding source exactly like a source note:
retrieve_session_note() returns {"key", "text", "doc_id"} — the
key is the file name (shown as the badge source), the text is the
best-matching chunk. When the question names no topic (or names
the document itself — "الملف", "the file"), the opening chunk is
the ground: the student is asking about the document.
"""
from __future__ import annotations

import time
import uuid

from .retrieval import _content_tokens

MAX_DOC_BYTES = 10 * 1024 * 1024
MAX_DOC_CHARS = 300_000
# Multi-part upload (decision 42): the live site rejects request
# bodies over 4.5 MB, so a big PDF arrives in <= 4 MB pieces.
MAX_CHUNK_BYTES = 4 * 1024 * 1024
MAX_TOTAL_BYTES = 50 * 1024 * 1024
_CHUNK_CHARS = 1500
_MAX_SESSION_DOCS = 100
# §96 (P2-4): multi-part uploads were unbounded and never
# expired — abandoned chunked uploads leaked memory forever.
# At most 20 sessions may hold unfinished parts, each swept
# after 1 hour of inactivity (checked on every access).
_MAX_DOC_PART_SESSIONS = 20
_DOC_PART_TTL_SECONDS = 3600.0

_SESSION_DOCS: dict = {}
_DOC_PARTS: dict = {}
# Chunked + tokenized forms, cached per doc_id (§96, P2-4):
# retrieve_session_note re-chunked the whole document and
# re-tokenized every chunk on EVERY tutor turn. The cache is
# invalidated when the session's document is replaced or
# cleared; the token sets ride with the chunks they came from.
_DOC_CACHE: dict = {}


def extract_pdf_text(data: bytes) -> tuple[str, int]:
    """Extract the text layer of a PDF, or raise ValueError when
    there is nothing readable (e.g. a scanned image-only PDF)."""
    # §98 (N-17): magic bytes before pypdf — a renamed
    # non-PDF must fail here with a clear message, not inside
    # the parser.
    if data[:5] != b"%PDF-":
        raise ValueError(
            "not a PDF file: content does not start with '%PDF-'")
    from pypdf import PdfReader

    from io import BytesIO
    reader = PdfReader(BytesIO(data))
    pages = len(reader.pages)
    parts = []
    total = 0
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception:  # noqa: BLE001 - one bad page must not kill the doc
            text = ""
        if text.strip():
            parts.append(text)
            total += len(text)
        # Only the first MAX_DOC_CHARS are stored, so stop reading
        # pages once they are collected — a 500-page book must not
        # pay extraction time for pages nobody will ground in.
        if total >= MAX_DOC_CHARS:
            break
    text = "\n".join(parts).strip()
    if not text:
        raise ValueError(
            "no readable text in this PDF (it may be a scanned image)")
    return text[:MAX_DOC_CHARS], pages


def _sweep_doc_parts(now: float | None = None) -> None:
    """Drop unfinished multi-part uploads older than the TTL,
    and (when still over the cap) the oldest ones first. Runs
    on every store/assemble access, so an abandoned upload
    never lingers past an hour and the dict never grows past
    the cap."""
    now = time.monotonic() if now is None else now
    stale = [sid for sid, parts in _DOC_PARTS.items()
             if now - parts.get("updated_at", 0) > _DOC_PART_TTL_SECONDS]
    for sid in stale:
        _DOC_PARTS.pop(sid, None)
    while len(_DOC_PARTS) > _MAX_DOC_PART_SESSIONS:
        oldest = min(_DOC_PARTS,
                     key=lambda sid: _DOC_PARTS[sid].get("updated_at", 0))
        _DOC_PARTS.pop(oldest, None)


def store_session_doc(session_id: str, filename: str,
                      text: str, pages: int = 0) -> dict:
    """Replace the session's active document. Returns its record."""
    if len(_SESSION_DOCS) >= _MAX_SESSION_DOCS:
        _SESSION_DOCS.pop(next(iter(_SESSION_DOCS)))
    doc = {"doc_id": "doc-" + uuid.uuid4().hex[:12],
           "title": filename, "text": text[:MAX_DOC_CHARS],
           "chars": min(len(text), MAX_DOC_CHARS), "pages": pages}
    _SESSION_DOCS[session_id] = doc
    # A replaced document invalidates its cached chunks/tokens.
    _DOC_CACHE.pop(session_id, None)
    return doc


def get_session_doc(session_id: str) -> dict | None:
    """The session's active document, or None."""
    return _SESSION_DOCS.get(session_id)


def has_session_doc(session_id: str) -> bool:
    """Whether the session has an uploaded document."""
    return session_id in _SESSION_DOCS


def clear_session_doc(session_id: str) -> bool:
    """Drop the session's document. Returns True if one existed."""
    _DOC_CACHE.pop(session_id, None)
    return _SESSION_DOCS.pop(session_id, None) is not None


def clear_all_session_docs() -> None:
    """Drop every session's document (session wipe / tests)."""
    _SESSION_DOCS.clear()
    _DOC_PARTS.clear()
    _DOC_CACHE.clear()


def store_doc_part(session_id: str, filename: str, index: int,
                   total: int, data: bytes) -> dict:
    """Store one chunk of a multi-part upload. Returns {"received",
    "total", "complete"}. A first chunk (index 0) resets any
    previous parts for the session, so a fresh upload never mixes
    with an abandoned one. Raises ValueError on a bad index/total,
    an oversize chunk, or a file over MAX_TOTAL_BYTES."""
    if total < 1 or index < 0 or index >= total:
        raise ValueError("bad chunk index or total.")
    if len(data) > MAX_CHUNK_BYTES:
        raise ValueError("chunk is larger than 4 MB.")
    # §96 (P2-4): sweep stale/over-cap uploads on every access,
    # so an abandoned chunked upload never lingers past an hour
    # and the dict never grows past the cap.
    _sweep_doc_parts()
    parts = _DOC_PARTS.get(session_id)
    if (index == 0 or parts is None or parts["total"] != total
            or parts["name"] != filename):
        parts = {"name": filename, "total": total, "parts": {},
                 "bytes": 0, "updated_at": time.monotonic()}
        _DOC_PARTS[session_id] = parts
    if index not in parts["parts"]:
        parts["bytes"] += len(data)
        if parts["bytes"] > MAX_TOTAL_BYTES:
            _DOC_PARTS.pop(session_id, None)
            raise ValueError("PDF is larger than 50 MB.")
    parts["parts"][index] = data
    # Every chunk refreshes the activity stamp: the TTL is an
    # inactivity timeout, so a slow upload in progress is never
    # swept mid-flight.
    parts["updated_at"] = time.monotonic()
    return {"received": len(parts["parts"]), "total": total,
            "complete": len(parts["parts"]) == total}


def assemble_doc_parts(session_id: str) -> bytes | None:
    """The full file bytes once every part arrived, else None.
    Consumes the parts, so a second assembly returns None."""
    _sweep_doc_parts()
    parts = _DOC_PARTS.get(session_id)
    if parts is None or len(parts["parts"]) != parts["total"]:
        return None
    data = b"".join(parts["parts"][i] for i in range(parts["total"]))
    _DOC_PARTS.pop(session_id, None)
    return data


def clear_doc_parts(session_id: str) -> None:
    """Drop an unfinished multi-part upload for the session."""
    _DOC_PARTS.pop(session_id, None)


def _chunk_text(text: str) -> list:
    """Split the document into ~1500-char chunks on paragraph
    boundaries (a single long paragraph is hard-split)."""
    chunks, current = [], ""
    for para in (text or "").split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if current and len(current) + len(para) + 2 > _CHUNK_CHARS:
            chunks.append(current)
            current = para
        else:
            current = (current + "\n\n" + para) if current else para
    if current:
        chunks.append(current)
    out = []
    for chunk in chunks:
        while len(chunk) > _CHUNK_CHARS:
            out.append(chunk[:_CHUNK_CHARS])
            chunk = chunk[_CHUNK_CHARS:]
        if chunk:
            out.append(chunk)
    return out


def retrieve_session_note(session_id: str, query: str,
                          allow_first_chunk: bool = False) -> dict | None:
    """Find the document chunk that grounds a question, or None.

    The best chunk is the one sharing the most content tokens
    with the query (same matching as the source notes). When the
    question names no topic at all and allow_first_chunk is set —
    the student is asking about the document itself — the opening
    chunk is returned: a summary or opinion question has no
    tokens to match on, and the document's opening is the honest
    ground for it."""
    doc = _SESSION_DOCS.get(session_id)
    if doc is None:
        return None
    chunks = _chunk_text(doc["text"])
    if not chunks:
        return None
    query_tokens = _content_tokens(query)
    if query_tokens:
        best, best_score = None, 0
        for chunk in chunks:
            score = len(query_tokens & _content_tokens(chunk))
            if score > best_score:
                best, best_score = chunk, score
        if best is not None:
            return {"key": doc["title"], "text": best,
                    "doc_id": doc["doc_id"]}
    if allow_first_chunk:
        return {"key": doc["title"], "text": chunks[0],
                "doc_id": doc["doc_id"]}
    return None
