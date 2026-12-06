"""Export PDF/Word + share link (decision 80).

A notebook's owner can export it as a PDF or a Word document
(the title, a generated summary, and the full text of each
document) and can create one public share link for it
(GET /share/{token} reads that notebook only, with no account).

Auth: the export and the share create/revoke require a
signed-in owner (require_account_user, the decision-75
pattern); a notebook of another user reads exactly as absent
(404). The public share GET has NO auth dependency at all —
the token is the credential, and the lookup RPC returns only
the row the token names.

PDF: fpdf2 with its core Latin fonts. fpdf2 ships no Arabic
font and does no Arabic shaping, and no Arabic-capable TTF
lives in this repo (and none is downloaded at runtime), so a
PDF of Arabic content is still a valid PDF but carries the
Latin content plus a clear note saying the Arabic text is
omitted — the Word export (python-docx) carries the full
Arabic text natively. That limitation is stated in the
decision entry, not hidden.

Summary: ONE LLM call (problem1's llm.chat, failover chain),
grounded in the notebook's documents (capped at 12,000 chars,
the decision-75 context cap). No LLM — or a failed LLM call —
falls back to an excerpt of the documents' own text, labelled
as such; the export never fails for want of a summary.

Caps (so one huge notebook cannot blow up the response):
20,000 chars per document, 100,000 chars total across the
export and the public share view.
"""
from __future__ import annotations

import io
import re
import secrets

from fastapi import APIRouter, Depends, HTTPException, Response
from fpdf import FPDF

from . import llm
from .auth import Principal, require_account_user
from .supabase_store import SupabaseError, supabase as _sb

router = APIRouter(prefix="/notebooks", tags=["notebooks"])
public_router = APIRouter(prefix="/share", tags=["share"])

MAX_SUMMARY_CONTEXT_CHARS = 12000
MAX_DOC_CHARS = 20000
MAX_TOTAL_CHARS = 100000
MAX_SUMMARY_CHARS = 2000
FORMATS = {
    "pdf": ("application/pdf", "pdf"),
    "docx": ("application/vnd.openxmlformats-officedocument.wordprocessingml.document",
             "docx"),
}
NO_LLM_DETAIL = "No language model is configured."
NOT_CONFIGURED_DETAIL = "Export is not configured."

_SUMMARY_SYSTEM = (
    "Summarize the documents below in {lang}. Lead with the "
    "3-5 most important points as a short list, then one "
    "concise paragraph. Only use facts from the documents.")
_TRUNCATED_NOTE = (
    "Note: the documents below are a truncated excerpt (the "
    "first 12,000 characters) - use only what is shown here, "
    "never pretend full coverage.")
_ARABIC_PDF_NOTE = (
    "[Note: this document contains Arabic text, which the PDF "
    "export cannot render (it uses Latin-only fonts) - use the "
    "Word export for the full text.]")
_NON_LATIN_PDF_NOTE = (
    "[Note: some characters in this document cannot be shown "
    "in the PDF export (Latin-only fonts) - use the Word "
    "export for the full text.]")


def _is_arabic(text: str) -> bool:
    """True when the text carries Arabic letters (script
    detection — the same rule the retrieval layer uses)."""
    return any("\u0600" <= ch <= "\u06ff" for ch in (text or ""))


def _latin1(text: str) -> tuple[str, bool]:
    """The text with every non-Latin-1 character dropped, plus
    whether anything was dropped (fpdf2's core fonts are
    Latin-1 only — anything else would raise)."""
    kept = "".join(ch for ch in (text or "") if ord(ch) < 256)
    return kept, len(kept) != len(text or "")


def _safe_filename(title: str, ext: str) -> str:
    """An ASCII attachment filename from the notebook title."""
    slug = re.sub(r"[^A-Za-z0-9]+", "-",
                  (title or "").strip()).strip("-").lower()
    return f"{slug or 'notebook'}-export.{ext}"


def _notebook_or_404(user: Principal, notebook_id: str) -> dict:
    """The notebook row, or 404 — a notebook of another user
    reads exactly as absent (the decision-75 helper, repeated
    here so this module does not import notebooks.py)."""
    try:
        rows = _sb.list_notebooks(user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    for row in rows:
        if row["id"] == notebook_id:
            return row
    raise HTTPException(
        status_code=404,
        detail=f"Unknown notebook '{notebook_id}'.")


def _notebook_doc_ids(user: Principal, notebook_id: str) -> list[str]:
    """The notebook's doc_ids, after the ownership check (404)
    — and a 400 when the notebook is empty."""
    _notebook_or_404(user, notebook_id)
    try:
        doc_ids = _sb.list_notebook_documents(
            notebook_id, user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if not doc_ids:
        raise HTTPException(
            status_code=400,
            detail="This notebook has no documents yet.")
    return doc_ids


def _notebook_documents(user_id: str, token, notebook_id: str,
                        doc_ids: list[str]) -> list[dict]:
    """The notebook's documents as [{doc_id, title, text}],
    in notebook order, from the chunk store (fresh from
    Supabase, not the in-memory cache — a doc added on
    another device counts immediately). Each document's text
    is capped at MAX_DOC_CHARS and the total at
    MAX_TOTAL_CHARS; a cut is marked in the text."""
    try:
        rows = _sb.chunks_for(doc_ids, user_id, token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    by_doc: dict[str, list[str]] = {}
    for row in rows:
        by_doc.setdefault(row["doc_id"], []).append(row["text"])
    docs: list[dict] = []
    total = 0
    for doc_id in doc_ids:
        if total >= MAX_TOTAL_CHARS:
            break
        text = "\n".join(by_doc.get(doc_id, []))
        if not text:
            continue
        allowed = min(MAX_DOC_CHARS, MAX_TOTAL_CHARS - total)
        truncated = len(text) > allowed
        if truncated:
            text = text[:allowed] + "\n[... truncated ...]"
        try:
            doc = _sb.get_document(doc_id, user_id, token)
        except SupabaseError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Supabase unavailable: {exc}") from exc
        title = (doc or {}).get("original_name") or doc_id
        docs.append({"doc_id": doc_id, "title": title, "text": text})
        total += len(text)
    return docs


def _summary_text(docs: list[dict]) -> tuple[str, bool]:
    """The export summary: ONE LLM call over the notebook's
    documents (capped at the 12,000-char context cap), or —
    when no LLM is configured, or the call fails — an excerpt
    of the documents' own text, labelled as such. Returns
    (summary, from_llm). Never raises: the export must not
    fail for want of a summary."""
    context = "\n\n".join(
        f"--- {d['title']} ---\n{d['text']}" for d in docs)
    truncated = len(context) > MAX_SUMMARY_CONTEXT_CHARS
    if truncated:
        context = context[:MAX_SUMMARY_CONTEXT_CHARS]
    lang = "Arabic" if any(_is_arabic(d["text"]) for d in docs) \
        else "English"
    if llm.available():
        user_prompt = f"Documents (from the notebook):\n\n{context}"
        if truncated:
            user_prompt += f"\n\n{_TRUNCATED_NOTE}"
        try:
            reply = llm.chat(
                [{"role": "system",
                  "content": _SUMMARY_SYSTEM.format(lang=lang)},
                 {"role": "user", "content": user_prompt}],
                temperature=0.0)
        except Exception:  # noqa: BLE001 - fall back to excerpt
            pass
        else:
            if reply and reply.strip():
                return reply.strip(), True
    excerpt = context[:MAX_SUMMARY_CHARS]
    if len(context) > MAX_SUMMARY_CHARS:
        excerpt += "\n[... excerpt continues in the documents below ...]"
    return ("Summary (excerpt - no language model was used):\n\n"
            + excerpt), False


def _build_pdf(title: str, summary: str,
               docs: list[dict]) -> bytes:
    """The export as PDF bytes (fpdf2, core Latin fonts,
    compression off so the text stays inspectable). Arabic /
    non-Latin text cannot be rendered — it is dropped and the
    section carries the note (see the module docstring)."""
    pdf = FPDF()
    pdf.set_compression(False)
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.multi_cell(0, 10, _latin1(title)[0] or "Notebook",
                   new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 14)
    pdf.multi_cell(0, 10, "Summary",
                   new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    body, dropped = _latin1(summary)
    pdf.multi_cell(0, 6, body, new_x="LMARGIN", new_y="NEXT")
    if dropped:
        pdf.set_font("Helvetica", "I", 10)
        note = (_ARABIC_PDF_NOTE if _is_arabic(summary)
                else _NON_LATIN_PDF_NOTE)
        pdf.multi_cell(0, 6, note, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
    for doc in docs:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 14)
        pdf.multi_cell(0, 10, _latin1(doc["title"])[0] or doc["doc_id"],
                   new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        body, dropped = _latin1(doc["text"])
        pdf.multi_cell(0, 6, body, new_x="LMARGIN", new_y="NEXT")
        if dropped:
            pdf.set_font("Helvetica", "I", 10)
            note = (_ARABIC_PDF_NOTE if _is_arabic(doc["text"])
                    else _NON_LATIN_PDF_NOTE)
            pdf.multi_cell(0, 6, note, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def _build_docx(title: str, summary: str,
                docs: list[dict]) -> bytes:
    """The export as Word bytes (python-docx handles Arabic
    natively — the full text, in both languages, is kept)."""
    from docx import Document

    doc = Document()
    doc.add_heading(title, level=0)
    doc.add_heading("Summary", level=1)
    doc.add_paragraph(summary)
    for item in docs:
        doc.add_heading(item["title"], level=1)
        doc.add_paragraph(item["text"])
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


@router.get("/{notebook_id}/export")
def export_notebook(notebook_id: str, format: str = "pdf",
                    user: Principal = Depends(require_account_user)):
    """Export a notebook as a PDF or Word file: the title, a
    generated summary (one LLM call, or the documents' own
    text when no LLM), and the full text of each document.
    Invalid format -> 400; empty notebook -> 400; not owned
    -> 404; anonymous -> 503."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail=NOT_CONFIGURED_DETAIL)
    notebook = _notebook_or_404(user, notebook_id)
    fmt = (format or "").strip().lower()
    if fmt not in FORMATS:
        raise HTTPException(
            status_code=400,
            detail="format must be 'pdf' or 'docx'.")
    doc_ids = _notebook_doc_ids(user, notebook_id)
    docs = _notebook_documents(user.user_id, user.token,
                               notebook_id, doc_ids)
    if not docs:
        raise HTTPException(
            status_code=400,
            detail="This notebook has no documents yet.")
    summary, _from_llm = _summary_text(docs)
    media_type, ext = FORMATS[fmt]
    if fmt == "pdf":
        payload = _build_pdf(notebook["title"], summary, docs)
    else:
        payload = _build_docx(notebook["title"], summary, docs)
    filename = _safe_filename(notebook["title"], ext)
    return Response(
        content=payload, media_type=media_type,
        headers={"Content-Disposition":
                 f'attachment; filename="{filename}"'})


@router.post("/{notebook_id}/share")
def create_share_link(notebook_id: str,
                      user: Principal = Depends(require_account_user)):
    """Create (or return the existing) public share link for a
    notebook. One link per notebook; creating twice returns
    the same token. Not owned -> 404; anonymous -> 503."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Sharing is not configured.")
    _notebook_or_404(user, notebook_id)
    try:
        existing = _sb.get_share_link_by_notebook(
            notebook_id, user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if existing is not None:
        token = existing["token"]
        return {"share_url": f"/share/{token}", "token": token}
    token = secrets.token_urlsafe(24)
    try:
        row = _sb.create_share_link(token, notebook_id,
                                    user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    return {"share_url": f"/share/{row['token']}",
            "token": row["token"]}


@router.delete("/{notebook_id}/share")
def revoke_share_link(notebook_id: str,
                      user: Principal = Depends(require_account_user)):
    """Revoke a notebook's share link. 404 when the caller has
    no share for it (or does not own the notebook); anonymous
    -> 503."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Sharing is not configured.")
    _notebook_or_404(user, notebook_id)
    try:
        row = _sb.delete_share_link(notebook_id,
                                    user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"No share link for notebook '{notebook_id}'.")
    return {"revoked": True}


@public_router.get("/{token}")
def get_shared_notebook(token: str):
    """PUBLIC: read the notebook a share token names — no
    account, no Bearer token. Returns only that notebook's
    documents (capped), never anything else. Unknown or
    revoked token -> 404. The lookup runs under the service
    key (the store's token=None path); the share row's owner
    scopes every read after it."""
    try:
        row = _sb.get_share_link(token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if row is None:
        raise HTTPException(
            status_code=404,
            detail="Unknown share link.")
    owner_id = row["user_id"]
    notebook_id = row["notebook_id"]
    try:
        notebooks = _sb.list_notebooks(owner_id, None)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    notebook = next((r for r in notebooks if r["id"] == notebook_id),
                    None)
    if notebook is None:
        raise HTTPException(
            status_code=404,
            detail="Unknown share link.")
    try:
        doc_ids = _sb.list_notebook_documents(notebook_id, owner_id,
                                              None)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    docs = _notebook_documents(owner_id, None, notebook_id, doc_ids)
    return {"notebook": {"id": notebook_id,
                         "title": notebook["title"]},
            "documents": docs}
