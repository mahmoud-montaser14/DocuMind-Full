"""Notebooks: CRUD + document/source routes.

Split out of ``notebooks.py`` (Phase 2 refactor, 2026-12-09) into the
``notebooks/`` package. Notebook create/rename/delete, document and
link management, and the text/OCR source routes — moved whole, no
behavior change. Shared helpers live in ``_common``.
"""
from __future__ import annotations

import httpx
import re
import secrets
from datetime import datetime, timezone
from fastapi import Depends, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from .. import ocr
from ..app import ingest_text_document
from ..auth import Principal, require_account_user
from ..links import _clean_link_url, _link_doc_id, _transcript_header
from ..supabase_store import SupabaseError
from ._common import (
    DocRequest,
    LinkRequest,
    MAX_NOTEBOOK_DOCS,
    MAX_TITLE_CHARS,
    TextSourceRequest,
    TitleRequest,
    _LANG_NAMES,
    _clean_title,
    _fetch_link_content,
    _notebook_context,
    _notebook_or_404,
    _sb,
    router,
)


@router.get("")
def list_notebooks(user: Principal = Depends(require_account_user)):
    """The caller's notebooks, newest first, with doc counts."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        return {"notebooks": []}
    try:
        rows = _sb.list_notebooks(user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    return {"notebooks": [
        {"id": r["id"], "title": r["title"],
         "doc_count": r.get("doc_count", 0),
         "updated_at": r.get("updated_at")} for r in rows]}


@router.post("", status_code=201)
def create_notebook(req: TitleRequest,
                    user: Principal = Depends(require_account_user)):
    """Create a notebook."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    title = _clean_title(req.title)
    try:
        row = _sb.create_notebook(title, user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    return {"id": row["id"], "title": row["title"],
            "doc_count": 0, "updated_at": row.get("updated_at")}


@router.patch("/{notebook_id}")
def rename_notebook(notebook_id: str, req: TitleRequest,
                    user: Principal = Depends(require_account_user)):
    """Rename a notebook, or 404 when not owned."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    title = _clean_title(req.title)
    try:
        row = _sb.rename_notebook(notebook_id, title,
                                  user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown notebook '{notebook_id}'.")
    return {"id": row["id"], "title": row["title"],
            "updated_at": row.get("updated_at")}


@router.delete("/{notebook_id}")
def delete_notebook(notebook_id: str,
                    user: Principal = Depends(require_account_user)):
    """Delete a notebook (its documents stay in the library),
    or 404 when not owned."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    try:
        row = _sb.delete_notebook(notebook_id,
                                  user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown notebook '{notebook_id}'.")
    return {"id": notebook_id}


@router.get("/{notebook_id}/documents")
def list_notebook_documents(
        notebook_id: str,
        user: Principal = Depends(require_account_user)):
    """The notebook's doc_ids, or 404 when not owned."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        return {"documents": []}
    try:
        doc_ids = _sb.list_notebook_documents(
            notebook_id, user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    # list_notebook_documents returns [] both for an empty
    # notebook and for one the caller does not own — the
    # ownership check tells them apart.
    _notebook_or_404(user, notebook_id)
    return {"documents": doc_ids}


@router.post("/{notebook_id}/documents")
def add_notebook_document(
        notebook_id: str, req: DocRequest,
        user: Principal = Depends(require_account_user)):
    """Add a document to a notebook: 404 unknown notebook/doc,
    400 at the 50-doc cap, 409 when already in the notebook."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    doc_id = (req.doc_id or "").strip()
    if not doc_id:
        raise HTTPException(status_code=400,
                            detail="doc_id must not be empty.")
    try:
        row = _sb.add_notebook_document(notebook_id, doc_id,
                                        user.user_id, user.token)
    except SupabaseError as exc:
        detail = str(exc)
        if "notebook full" in detail:
            raise HTTPException(
                status_code=400,
                detail=f"This notebook already holds "
                       f"{MAX_NOTEBOOK_DOCS} documents.") from exc
        if "already in notebook" in detail:
            raise HTTPException(
                status_code=409,
                detail=f"'{doc_id}' is already in this notebook.") from exc
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown notebook '{notebook_id}' or document "
                   f"'{doc_id}'.")
    return {"doc_id": doc_id}


@router.post("/{notebook_id}/links")
def add_notebook_link(notebook_id: str, req: LinkRequest,
                      user: Principal = Depends(require_account_user)):
    """Add a web link to a notebook (decisions 75-add, 79-part):
    extract the link (a YouTube URL fetches the video
    transcript first, falling back to the video page; any other
    URL fetches the page via Jina Reader), save it as a normal
    .txt library document (first line "Source: <url>", plus a
    "Video transcript" line for transcripts), and add it to the
    notebook. The response carries source ("transcript" or
    "page"), the transcript language, transcript_error (the
    truncated transcript-failure reason, only when a YouTube
    URL fell back to the page — decision 79-fix), and
    refreshed — re-adding
    a link that is already in the notebook re-fetches and
    replaces the document instead of 409ing (the ingest
    upserts). 400 bad URL, 404 unknown notebook, 502 fetch or
    ingest failure. The document stays in the library even if
    the add step fails — the error says so."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    url = _clean_link_url(req.url)
    _notebook_or_404(user, notebook_id)
    doc_id = _link_doc_id(url)
    try:
        doc_ids = _sb.list_notebook_documents(
            notebook_id, user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    # Decision 79-part: a re-add refreshes instead of 409ing —
    # the membership check comes first, so a refresh is never
    # blocked by the 50-doc cap (the document is already
    # counted). The fetch runs before the ingest, so a failed
    # refresh leaves the old content untouched.
    already_member = doc_id in doc_ids
    if not already_member and len(doc_ids) >= MAX_NOTEBOOK_DOCS:
        raise HTTPException(
            status_code=400,
            detail=f"This notebook already holds "
                   f"{MAX_NOTEBOOK_DOCS} documents.")
    try:
        body, source, language, transcript_error = \
            _fetch_link_content(url)
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not fetch '{url}': {exc}") from exc
    # The shared ingest path (decision 75-add): the stored text
    # starts with its source line, so the origin is visible and
    # citable. An ingest failure is a 502 from the helper. The
    # ingest upserts (decision 69 RPC): re-ingesting the same
    # doc_id deletes the old chunks and stores the new ones.
    if source == "transcript":
        stored = (f"Source: {url}\n"
                  f"{_transcript_header(language)}"
                  f"{body}")
    else:
        stored = f"Source: {url}\n{body}"
    ingest_text_document(user, doc_id, stored)
    if already_member:
        return {"doc_id": doc_id, "source": source,
                "language": language, "refreshed": True,
                "transcript_error": transcript_error}
    try:
        row = _sb.add_notebook_document(notebook_id, doc_id,
                                        user.user_id, user.token)
    except SupabaseError as exc:
        detail = str(exc)
        if "notebook full" in detail:
            raise HTTPException(
                status_code=400,
                detail=f"This notebook already holds "
                       f"{MAX_NOTEBOOK_DOCS} documents.") from exc
        if "already in notebook" in detail:
            raise HTTPException(
                status_code=409,
                detail=f"'{doc_id}' is already in this notebook.") from exc
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown notebook '{notebook_id}' or document "
                   f"'{doc_id}'.")
    return {"doc_id": doc_id, "source": source,
            "language": language, "refreshed": False,
            "transcript_error": transcript_error}


@router.delete("/{notebook_id}/documents/{doc_id}")
def remove_notebook_document(
        notebook_id: str, doc_id: str,
        user: Principal = Depends(require_account_user)):
    """Remove a document from a notebook, or 404."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    try:
        row = _sb.remove_notebook_document(notebook_id, doc_id,
                                           user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown notebook '{notebook_id}' or document "
                   f"'{doc_id}'.")
    return {"doc_id": doc_id}


@router.get("/{notebook_id}/context")
def notebook_context(notebook_id: str,
                     user: Principal = Depends(require_account_user)):
    """The notebook's chunks as one capped text (decision 84,
    unified modes): the unified chat passes this to prompt
    modes that cannot read the store themselves. Ownership-
    checked (404 for another user's notebook), 400 when the
    notebook is empty, 502 when Supabase is down — the same
    errors as _notebook_context's other callers. Anonymous
    answers empty (no account, no notebook), like the other
    notebook GETs."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        return {"notebook_id": notebook_id, "text": "",
                "truncated": False}
    text, truncated = _notebook_context(user, notebook_id)
    return {"notebook_id": notebook_id, "text": text,
            "truncated": truncated}


# --- Add-source endpoints (§97, item 12) ------------------------------
# Pasted text / recorder transcript and OCR, as notebook
# sources. Every created document lands in the notebook's
# documents through the same storage as existing uploads
# (ingest_text_document + add_notebook_document), so it is
# immediately usable by RAG / chat / Studio. No LLM call for
# pasted text; OCR is one bounded Gemini vision call (see
# problem1_rag/ocr.py). Drive picker: deferred, not built.
# Play Books: not feasible, not built.


def _source_doc_id(prefix: str, title: str) -> str:
    """The saved document's id: <prefix>-<slug>-<8 hex>.txt —
    the same shape as research reports, so each creation is
    a new document and a re-add never overwrites."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:30]
    return f"{prefix}-{slug or 'source'}-{secrets.token_hex(4)}.txt"


def _dated_title(prefix: str) -> str:
    """A date-based title (UTC, labelled as such) for a source
    created without one — the recorder path usually sends
    its own date/time title already."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"{prefix} — {now}"


def _add_source_document(user: Principal, notebook_id: str,
                         doc_id: str) -> None:
    """The notebook add for a freshly ingested source
    document, with the add endpoint's error mapping (400 at
    the 50-doc cap, 404 unknown notebook/doc, 502 Supabase
    down). The document stays in the library when the add
    fails — the error says so, like the links flow."""
    try:
        row = _sb.add_notebook_document(notebook_id, doc_id,
                                        user.user_id, user.token)
    except SupabaseError as exc:
        detail = str(exc)
        if "notebook full" in detail:
            raise HTTPException(
                status_code=400,
                detail=f"This notebook already holds "
                       f"{MAX_NOTEBOOK_DOCS} documents.") from exc
        if "already in notebook" in detail:
            raise HTTPException(
                status_code=409,
                detail=f"'{doc_id}' is already in this "
                       f"notebook.") from exc
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown notebook '{notebook_id}' or document "
                   f"'{doc_id}'.")


@router.post("/{notebook_id}/sources/text")
def add_text_source(notebook_id: str, req: TextSourceRequest,
                    user: Principal = Depends(require_account_user)):
    """Create a .txt document in the notebook from pasted text
    — the 'النص المنسوخ' row, and the recorder-transcript
    path (the client sends the transcript with a generated
    date/time title). {doc_id, title}. No LLM call. Empty
    text is an honest 400, never an empty document."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    _notebook_or_404(user, notebook_id)
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400,
                            detail="text must not be empty.")
    lang = (req.language or "").strip().lower()
    if lang not in _LANG_NAMES:
        lang = "en"
    title = (req.title or "").strip()
    if not title:
        title = _dated_title("Pasted text")
    if len(title) > MAX_TITLE_CHARS:
        raise HTTPException(
            status_code=400,
            detail="title must be 1–200 characters.")
    doc_id = _source_doc_id("text", title)
    try:
        ingest_text_document(user, doc_id, text)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - ingest is 502-shaped
        raise HTTPException(
            status_code=502,
            detail=f"Could not save the text: {exc}") from exc
    _add_source_document(user, notebook_id, doc_id)
    return {"doc_id": doc_id, "title": title}


@router.post("/{notebook_id}/sources/ocr")
def add_ocr_source(notebook_id: str,
                   file: UploadFile = File(...),
                   user: Principal = Depends(require_account_user)):
    """Create a TEXT document in the notebook from a photo's
    text (Gemini vision — see problem1_rag/ocr.py).
    {doc_id, title, chars} on success. On OCR failure or no
    text found: an honest error body {error, reason} and NO
    document — never an empty document, never the raw image
    saved as one. When no Gemini key is configured the
    endpoint answers 503 {error: "ocr_unavailable", reason}."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    _notebook_or_404(user, notebook_id)
    available, reason = ocr.ocr_available()
    if not available:
        return JSONResponse(
            status_code=503,
            content={"error": "ocr_unavailable", "reason": reason})
    mime_type = (file.content_type or "").split(";")[0].strip().lower()
    if mime_type not in ocr.ALLOWED_IMAGE_TYPES:
        return JSONResponse(
            status_code=400,
            content={"error": "ocr_invalid_file",
                     "reason": f"Expected an image file "
                               f"(jpeg, png, webp or gif), got "
                               f"'{mime_type or 'unknown'}'."})
    try:
        image_bytes = file.file.read()
    except Exception as exc:  # noqa: BLE001 - unreadable upload
        return JSONResponse(
            status_code=400,
            content={"error": "ocr_invalid_file",
                     "reason": f"Could not read the image: {exc}"})
    if len(image_bytes) > ocr.MAX_IMAGE_BYTES:
        return JSONResponse(
            status_code=400,
            content={"error": "ocr_invalid_file",
                     "reason": f"Image is too large "
                               f"({len(image_bytes)} bytes, max "
                               f"{ocr.MAX_IMAGE_BYTES})."})
    if not image_bytes:
        return JSONResponse(
            status_code=400,
            content={"error": "ocr_invalid_file",
                     "reason": "The uploaded image is empty."})
    try:
        text = ocr.extract_text(image_bytes, mime_type)
    except ocr.OCRError as exc:
        return JSONResponse(
            status_code=502,
            content={"error": "ocr_failed", "reason": str(exc)})
    if not text.strip():
        return JSONResponse(
            status_code=422,
            content={"error": "ocr_no_text",
                     "reason": "No readable text was found in "
                               "the image."})
    filename = (file.filename or "").strip()
    stem = filename.rsplit(".", 1)[0].strip() if filename else ""
    title = stem if stem else _dated_title("OCR text")
    if len(title) > MAX_TITLE_CHARS:
        title = title[:MAX_TITLE_CHARS]
    doc_id = _source_doc_id("ocr", title)
    try:
        ingest_text_document(user, doc_id, text.strip())
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - ingest is 502-shaped
        raise HTTPException(
            status_code=502,
            detail=f"Could not save the OCR text: {exc}") from exc
    _add_source_document(user, notebook_id, doc_id)
    return {"doc_id": doc_id, "title": title,
            "chars": len(text.strip())}


@router.get("/{notebook_id}/sources/capabilities")
def source_capabilities(notebook_id: str,
                        user: Principal = Depends(require_account_user)):
    """{ocr_available, ocr_reason}: whether the OCR row can
    work, from the same configuration check the OCR endpoint
    uses. Cheap — no billable vision call is made to probe."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    _notebook_or_404(user, notebook_id)
    available, reason = ocr.ocr_available()
    return {"ocr_available": available, "ocr_reason": reason}
