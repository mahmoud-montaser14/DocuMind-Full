"""Document loading: PDF and plain text, with validation and size limits.

Fail fast with a clear message instead of failing expensively inside
an LLM call (see think-like-a-genai-engineer/think-like-a-genai-engineer.md, section 4).
"""
from __future__ import annotations

import io

MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
# Coding mode (2026-12-08): source-code files are plain text too
# — they decode as UTF-8 exactly like .txt and index through
# the same chunking. The set is the upload gate AND the code
# filter for coding-mode context (problem3_agent imports it
# to pick code documents out of the library), so keep the two
# in sync by construction: one set, defined here.
CODE_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".c", ".h",
    ".cpp", ".cc", ".cxx", ".hpp", ".go", ".rs", ".cs", ".php",
    ".rb", ".swift", ".kt", ".kts", ".scala", ".sh", ".sql",
    ".html", ".css", ".scss", ".json", ".yaml", ".yml", ".toml",
}
ALLOWED_EXTENSIONS = {".pdf", ".txt"} | CODE_EXTENSIONS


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
            f"Unsupported file type '{ext}'; only PDF, TXT and "
            f"source-code files are accepted."
        )
    if ext != ".pdf":
        # Plain text — .txt and every code extension decode as
        # UTF-8; a binary file renamed to .py fails here with a
        # clear message instead of indexing garbage.
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DocumentLoadError(
                f"File is not valid UTF-8: {exc}") from exc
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
