"""Problem 1 — ask pipeline: upload / ingest.

Split out of ``app.py`` (Phase 4 refactor, 2026-12-10). Upload validation/saving, ``ingest_text_document`` (the shared ingest path), the Supabase watermark sync, the soft per-user library cap, disk cleanup and the startup auto-load (``load_saved_uploads``). Moved whole, no behavior change. ``UPLOADS_DIR`` / ``MAX_UPLOAD_BYTES`` are entry-owned constants read live through ``_LiveAppAttr`` (tests patch ``problem1_rag.app``); ``_sb`` / ``_context_for`` likewise.
"""

from __future__ import annotations

import secrets
import tempfile
from pathlib import Path
from fastapi import (
    HTTPException,
    UploadFile,
)
from ..auth import (
    Principal,
    auth_enabled,
)
from ..chunking import chunk_text
from ..failopen import note_failopen as _note_failopen
from ..logging_config import logger
from ..pdf_loader import (
    CODE_EXTENSIONS,
    DocumentLoadError,
    extract_text,
)
from ..supabase_store import SupabaseError
from .context import _LiveAppAttr

from .context import (
    _histories,
    _history,
    _loaded_files,
    _loaded_files_by_user,
    _notebook_histories,
    _store_for,
    store,
    stores,
)

_sb = _LiveAppAttr("_sb")

_context_for = _LiveAppAttr("_context_for")

UPLOADS_DIR = _LiveAppAttr("UPLOADS_DIR", Path(__file__).resolve().parents[3] / "uploads")

MAX_UPLOAD_BYTES = _LiveAppAttr("MAX_UPLOAD_BYTES", 10 * 1024 * 1024)


# --- Upload persistence (shared folder, auto-load) -------------------
# Every accepted upload is saved to disk in the ONE shared uploads/
# folder at the repo root (see decision 9 in docs/decisions.md), so
# the files survive a server restart — and on startup the server
# re-indexes them automatically (load_saved_uploads, called from the
# FastAPI lifespan handler, never on import), so nothing has to be
# re-uploaded after a restart. Trade-off, stated honestly: every
# .pdf/.txt file in the shared folder is indexed for Problem 1,
# including invoices uploaded for Problem 5 — delete a file from
# uploads/ and restart to remove it from the index.
# Limits: .pdf / .txt only, 10 MB per file. Order of checks: file type
# (from the filename, before any bytes are read) -> size (bounded
# streaming read, never an unbounded load) -> content validation
# (extract_text: empty / corrupted / no-text files are rejected) ->
# save -> index. A rejected file is never saved and never indexed, and
# if one file in a multi-file request is rejected, the whole request
# is rejected and nothing is saved or indexed.
ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".txt"} | CODE_EXTENSIONS

MAX_FILENAME_ATTEMPTS = 10

# §98 (N-25): the library's soft per-user cap. Chats are
# capped (MAX_SESSION_MESSAGES / list limits) but the library
# never was: one user could grow it without bound while the
# sync, the retrieval and the overview all scan it. 200
# documents / 50,000 chunks per user is generous for a
# personal library (the live library holds a handful) and
# small enough to keep every scan cheap. SOFT: the upload and
# link routes refuse past the cap with an honest message
# (delete something first); the shared ingest path
# (ingest_text_document) does NOT enforce it, so system saves
# — research reports, Studio outputs, notebook links — can
# never fail because the library is full.
MAX_LIBRARY_DOCS_PER_USER = 200

MAX_LIBRARY_CHUNKS_PER_USER = 50_000

# §98 (F-11): Problem 5's uploads live under uploads/p5/ —
# never in the shared root — and the Problem 1 indexer skips
# that prefix, so P5 files are never indexed into the P1
# library. (P5 is not mounted in main.py yet; this is the
# namespace contract its upload path must use.)
P5_UPLOADS_SUBDIR = "p5"

# Fallback for read-only filesystems (e.g. Vercel serverless, where
# only /tmp is writable): uploads saved here are per-container and do
# not survive cold starts, but the upload works and the file is indexed
# in this container's memory.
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
            detail=f"Unsupported file type '{ext}'; only .pdf, .txt "
                   f"and source-code files are accepted.",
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



def _new_saved_name(filename: str) -> str:
    """<8-digit-random>_<original-filename>, without touching disk.

    Same scheme as _save_upload_unique, for the Supabase path
    (decision 69): the file bytes go to Storage, so no local name
    needs allocating. Collisions are as unlikely as the disk
    path's first draw (1 in 90M); the ingest RPC keys on doc_id,
    not on the saved name.
    """
    random_number = secrets.randbelow(90_000_000) + 10_000_000
    return f"{random_number}_{filename}"



def ingest_text_document(user: Principal, filename: str, text: str,
                         mime: str = "text/plain") -> dict:
    """Ingest already-extracted text as a normal library document.

    The shared ingest path (decision 75-add): the upload handler
    extracts the text first (PDF/TXT parsing), the notebook link
    route fetches it first — both end here, so the chunk/index/
    store code lives in exactly one place. Chunks the text, then
    writes through to Supabase (Storage PUT + ingest RPC) when
    configured, else saves to the shared uploads/ folder and
    indexes in memory. The doc_id IS the filename, like an
    upload. Returns the same per-file dict the upload response
    carries (the client renders the document list optimistically
    from it, so it needs the per-file chunk count). A Supabase
    failure is a 502 and nothing is indexed.
    """
    if not (text or "").strip():
        raise HTTPException(
            status_code=400,
            detail=f"'{filename}' has no text to index.")
    data = text.encode("utf-8")
    chunks = chunk_text(text, doc_id=filename)
    user_store, _h, _loaded = _context_for(user)
    if _sb.enabled():
        # Decision 69: write through to Supabase (Storage PUT,
        # then the atomic ingest RPC). A Supabase failure rejects
        # the file with 502 — nothing indexed, nothing saved
        # locally. Decision 70: the write carries the caller's
        # identity (namespaced object key + p_user_id); an
        # anonymous caller here means the store is a test fake —
        # the request path always has a user when Supabase is
        # configured.
        saved_name = _new_saved_name(filename)
        try:
            _sb.put_object(saved_name, data, mime,
                           user.user_id, user.token)
        except SupabaseError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Supabase unavailable, '{filename}' was not indexed: {exc}",
            ) from exc
        try:
            _sb.ingest(filename, saved_name, filename, mime,
                       len(data),
                       [{"i": i, "t": c.text}
                        for i, c in enumerate(chunks)],
                       user.user_id, user.token)
        except SupabaseError as exc:
            try:
                _sb.delete_object(saved_name, user.user_id, user.token)
            except SupabaseError:
                pass
            raise HTTPException(
                status_code=502,
                detail=f"Supabase unavailable, '{filename}' was not indexed: {exc}",
            ) from exc
    else:
        saved_name = _save_upload_unique(filename, data)
    # The in-memory store is indexed in BOTH paths: it is the
    # read path for /qa/ask (the Supabase sync is best-effort
    # refresh, not the read path — a Supabase write that did
    # not also land in memory would leave the question
    # unanswerable until the next sync).
    for chunk in chunks:
        user_store.add(chunk.id, chunk.doc_id, chunk.text)
    return {"filename": filename, "saved_as": saved_name,
            "chars": len(text), "chunks": len(chunks)}



def _sync_supabase(user: Principal) -> bool:
    """Best-effort watermark sync (decision 69). Never raises: a
    sync failure must never turn an answerable question into a 500
    — the in-memory cache answers instead, possibly stale. The
    sync runs on the caller's own store (decision 70).
    Returns True when the store is in sync (or Supabase is
    unconfigured — the in-memory store IS the library then,
    not a stale copy); False when the sync failed and the
    answer below runs on possibly-stale memory (§98, F-10:
    callers surface that as `stale_context`). A failure is
    also counted in failopen (N-34) so it stops being silent."""
    user_store, _h, user_loaded = _context_for(user)
    try:
        result = _sb.sync(user_store, user_loaded, user.user_id,
                          user.token)
    except Exception as exc:  # sync() itself never raises; belt and braces
        logger.info("supabase sync failed (fail-open): %s", exc)
        _note_failopen("supabase_sync")
        return False
    # sync() never raises either: it reports a failed check as
    # {"checked": False, "error": ...}. That is the stale case —
    # but only when Supabase is configured at all; unconfigured,
    # checked is False too, and the in-memory store IS the
    # library, not a stale copy of it.
    if (_sb.enabled() and isinstance(result, dict)
            and result.get("checked") is False):
        logger.info("supabase sync failed (fail-open): %s",
                    result.get("error") or "check failed")
        _note_failopen("supabase_sync")
        return False
    return True



def _library_cap_reached(user: Principal,
                         extra_docs: int = 0) -> str | None:
    """The honest refusal when the caller's library is at the
    soft cap (§98, N-25), else None. Counts the caller's own
    documents and chunks only; `extra_docs` counts documents
    this request would ADD (a re-upload of an existing
    document replaces it and adds none)."""
    user_store = _store_for(user)
    docs = len(user_store.documents())
    chunks = len(user_store)
    if docs + extra_docs > MAX_LIBRARY_DOCS_PER_USER:
        return (f"Library limit reached: {docs} documents "
                f"(max {MAX_LIBRARY_DOCS_PER_USER} per user). "
                "Delete some documents first, then upload again.")
    if chunks >= MAX_LIBRARY_CHUNKS_PER_USER:
        return (f"Library limit reached: {chunks} chunks "
                f"(max {MAX_LIBRARY_CHUNKS_PER_USER} per user). "
                "Delete some documents first, then upload again.")
    return None



def _delete_disk_files(doc_id: str) -> list[str]:
    """Unlink saved files matching doc_id in both upload dirs."""
    deleted_files: list[str] = []
    for directory in (UPLOADS_DIR, _TMP_UPLOADS_DIR):
        if not directory.exists():
            continue
        for path in list(directory.iterdir()):
            if not path.is_file():
                continue
            if path.name == doc_id or path.name.endswith("_" + doc_id):
                try:
                    path.unlink()
                except OSError:
                    continue
                deleted_files.append(path.name)
    return deleted_files



def load_saved_uploads() -> dict:
    """Rebuild the in-memory index from the shared uploads/ folder.

    Called on server startup ONLY (from the FastAPI lifespan handler
    in run.py / main.py), never on import — the evaluation harness
    creates TestClient(app) without entering a lifespan context, so
    its golden-set behaviour is unchanged. Idempotent: the store and
    the conversation history are cleared first, so calling it twice
    never double-indexes. Files are scanned in sorted filename order;
    only .pdf/.txt files are loaded, and a corrupted / empty / no-text
    file is skipped with a log line instead of crashing startup.
    Returns counts: files_loaded, files_skipped (with reasons), and
    chunks_indexed.
    """
    store.clear()
    _history.clear()
    _loaded_files.clear()
    stores.clear()
    _histories.clear()
    _notebook_histories.clear()
    _loaded_files_by_user.clear()
    if _sb.enabled():
        if auth_enabled():
            # Decision 70: per-user libraries load on demand
            # through the per-request sync — loading every user's
            # documents into the shared anonymous store at startup
            # would leak them to everyone. Nothing to load here.
            return {"files_loaded": 0, "files_skipped": [],
                    "chunks_indexed": 0, "total_chunks": 0}
        # Decision 69: the durable library lives in Supabase; the
        # disk scan below is only for the unconfigured case. If
        # Supabase is unreachable at startup, return an EMPTY index
        # (never fall back to disk — disk files on Vercel are stale
        # and could resurrect remotely deleted documents); the next
        # request's sync heals the index.
        try:
            return _sb.load_all(store, _loaded_files)
        except SupabaseError as exc:
            logger.error("auto-load: Supabase unreachable: %s", exc)
            return {"files_loaded": 0, "files_skipped": [],
                    "chunks_indexed": 0, "total_chunks": 0}
    files_loaded = 0
    files_skipped: list[dict] = []
    chunks_indexed = 0
    # Where the files live: the project uploads/ when it exists (local
    # runs and tests), otherwise the /tmp fallback (read-only serverless
    # filesystems, where uploads/ can never be created). Never both:
    # scanning /tmp alongside a real uploads/ would index stray files
    # left there by other runs.
    if UPLOADS_DIR.exists():
        uploads_dirs = (UPLOADS_DIR,)
    elif _TMP_UPLOADS_DIR.exists():
        uploads_dirs = (_TMP_UPLOADS_DIR,)
    else:
        logger.info("auto-load: no uploads/ folder yet, index stays empty")
        return {"files_loaded": 0, "files_skipped": [],
                "chunks_indexed": 0, "total_chunks": 0}
    paths: list[Path] = []
    for uploads_dir in uploads_dirs:
        paths.extend(sorted(uploads_dir.iterdir(), key=lambda p: p.name))
    for path in paths:
        # §98 (F-11): the p5/ namespace is never indexed into
        # the Problem 1 library — Problem 5's files live under
        # uploads/p5/ by contract. (iterdir is top-level only,
        # so a p5 directory would be skipped by is_file()
        # anyway; the explicit check pins the contract for any
        # future recursive scan.)
        if path.name == P5_UPLOADS_SUBDIR:
            continue
        if not path.is_file() or path.name in _loaded_files:
            continue
        if path.suffix.lower() not in ALLOWED_UPLOAD_EXTENSIONS:
            files_skipped.append({
                "filename": path.name,
                "reason": f"Unsupported file type '{path.suffix}'; "
                          "only .pdf, .txt and source-code files are auto-loaded."})
            logger.info("auto-load: skipped %s (unsupported type)", path.name)
            continue
        try:
            data = path.read_bytes()
            text = extract_text(path.name, data)
        except DocumentLoadError as exc:
            files_skipped.append({"filename": path.name, "reason": str(exc)})
            logger.info("auto-load: skipped %s: %s", path.name, exc)
            continue
        except OSError as exc:
            files_skipped.append({"filename": path.name, "reason": str(exc)})
            logger.info("auto-load: skipped %s: %s", path.name, exc)
            continue
        n = 0
        for chunk in chunk_text(text, doc_id=path.name):
            store.add(chunk.id, chunk.doc_id, chunk.text)
            n += 1
        files_loaded += 1
        chunks_indexed += n
        _loaded_files.add(path.name)
    logger.info("auto-load: files_loaded=%d files_skipped=%d chunks=%d",
                files_loaded, len(files_skipped), chunks_indexed)
    return {"files_loaded": files_loaded, "files_skipped": files_skipped,
            "chunks_indexed": chunks_indexed, "total_chunks": len(store)}
