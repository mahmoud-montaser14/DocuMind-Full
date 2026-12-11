"""Problem 5 — Document Extraction router: upload a PDF, get JSON.

Upload persistence: every accepted invoice is saved to disk in the
ONE shared uploads/ folder at the repo root (see decision 9 in
docs/decisions.md), as <8-digit-random>_<original-filename>
(see _save_upload_unique). Limits: .pdf / .txt only, 10 MB per file.
Order of checks: file type (from the filename, before any bytes are
read) -> size (bounded streaming read, never an unbounded load) ->
content validation (extract_text: empty / corrupted / no-text files
are rejected) -> save -> extract. A rejected file is never saved.
Problem 5 is stateless per upload (no index to rebuild), so there is
no startup auto-load here — but its files land in the same shared
folder, and Problem 1 auto-loads everything in it on startup.
See decision 8 in docs/decisions.md.
"""
from __future__ import annotations

import secrets
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from problem1_rag.logging_config import Timer, new_trace_id
from .pdf_loader import DocumentLoadError, extract_text
from .extraction import extract

router = APIRouter(prefix="/extract", tags=["problem5-extraction"])

ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".txt"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB per file
MAX_FILENAME_ATTEMPTS = 10
# Shared uploads folder at the repo root (parents[2] of this file's
# folder), used by both problems — not one folder per problem.
UPLOADS_DIR = Path(__file__).resolve().parents[2] / "uploads"
# Fallback for read-only filesystems (e.g. Vercel serverless, where
# only /tmp is writable). Extraction is stateless per request, so the
# fallback fully works here: the file is read back in the same request.
_TMP_UPLOADS_DIR = Path(tempfile.gettempdir()) / "documind-uploads"


def _safe_filename(filename: str | None) -> str:
    """Basename only (no directories), non-empty, or HTTP 400."""
    name = Path(filename or "").name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Empty filename: a file must have a name.")
    stem, ext = name.rsplit(".", 1) if "." in name else (name, "")
    if not stem:
        name = f"file.{ext}" if ext else "file"
    return name


def _validate_extension(filename: str) -> None:
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'; only .pdf and .txt are accepted.",
        )


async def _read_upload_bounded(f: UploadFile) -> bytes:
    """Read an upload in 1 MB chunks; HTTP 413 as soon as it exceeds
    MAX_UPLOAD_BYTES, without loading an unbounded file into memory."""
    data = bytearray()
    while True:
        chunk = await f.read(1024 * 1024)
        if not chunk:
            return bytes(data)
        data += chunk
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File '{f.filename}' is too large; limit is 10 MB per file.",
            )


def _save_upload_unique(filename: str, data: bytes) -> str:
    """Save to the shared uploads/ folder at the repo root as
    <8-digit-random>_<original-filename>.

    The random number is drawn with secrets; after merging, the name is
    checked against the disk, and on a collision a new number is drawn
    (up to MAX_FILENAME_ATTEMPTS tries). The file is opened with "xb"
    so an existing file can never be overwritten, even in a race.
    Returns the saved filename. Raises HTTP 500 if no unique name
    could be allocated. When the project directory is not writable
    (read-only serverless filesystems), saves to the /tmp fallback
    instead (see _TMP_UPLOADS_DIR).
    """
    last_exc: Exception | None = None
    for directory in (UPLOADS_DIR, _TMP_UPLOADS_DIR):
        try:
            directory.mkdir(parents=True, exist_ok=True)
            for _ in range(MAX_FILENAME_ATTEMPTS):
                random_number = secrets.randbelow(90_000_000) + 10_000_000  # 8 digits
                saved_name = f"{random_number}_{filename}"
                path = directory / saved_name
                try:
                    with open(path, "xb") as fh:
                        fh.write(data)
                    return saved_name
                except FileExistsError:
                    continue
        except OSError as exc:
            last_exc = exc
            continue
    if last_exc is None:
        raise HTTPException(
            status_code=500,
            detail=f"Could not allocate a unique filename for '{filename}' after "
                   f"{MAX_FILENAME_ATTEMPTS} attempts.",
        )
    raise HTTPException(
        status_code=500,
        detail=f"Could not save '{filename}': {last_exc}",
    )


@router.post("/upload")
async def upload(file: UploadFile = File(...)):
    trace_id = new_trace_id()
    # Type first (from the filename), then size (bounded read).
    name = _safe_filename(file.filename)
    _validate_extension(name)
    data = await _read_upload_bounded(file)
    # Content validation before saving, so a rejected file is never
    # written to disk (empty / corrupted / scanned-with-no-text).
    try:
        with Timer("load", trace_id):
            text = extract_text(name, data)
    except DocumentLoadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    saved_name = _save_upload_unique(name, data)
    with Timer("extract", trace_id):
        invoice, mode = extract(text)
    return {"trace_id": trace_id, "filename": name, "saved_as": saved_name,
            "mode": mode, "invoice": invoice.model_dump()}
