"""Document loading: PDF and TXT, with validation and size limits.

Fail fast with a clear message instead of failing expensively inside
an LLM call (see think-like-a-genai-engineer/think-like-a-genai-engineer.md, section 4).
"""
from __future__ import annotations

import io

MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {".pdf", ".txt"}


class DocumentLoadError(ValueError):
    """Raised when a document cannot be loaded or is invalid."""


def extract_text(filename: str, data: bytes) -> str:
    """Return the plain text of a PDF or TXT upload."""
    if len(data) == 0:
        raise DocumentLoadError("Empty file: nothing to process.")
    if len(data) > MAX_FILE_BYTES:
        raise DocumentLoadError(
            f"File too large ({len(data)} bytes); limit is {MAX_FILE_BYTES} bytes."
        )
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise DocumentLoadError(
            f"Unsupported file type '{ext}'; only PDF and TXT are accepted."
        )
    if ext == ".txt":
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DocumentLoadError(f"TXT file is not valid UTF-8: {exc}") from exc
    else:
        # §98 (N-17): magic bytes, not just the extension — a
        # renamed .txt must not reach pypdf, and a renamed
        # binary must not be treated as a document.
        if data[:5] != b"%PDF-":
            raise DocumentLoadError(
                "Not a PDF file: the content does not start with "
                "the PDF magic bytes '%PDF-'.")
        text = _extract_pdf(data)
    if not text.strip():
        raise DocumentLoadError(
            "No extractable text found (empty document, or a scanned/image PDF "
            "with no text layer — OCR is out of scope; see evaluation.md)."
        )
    return text


def _extract_pdf(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise DocumentLoadError("pypdf is not installed.") from exc
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:
        raise DocumentLoadError(f"Corrupted or unreadable PDF: {exc}") from exc
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return "\n".join(pages)
