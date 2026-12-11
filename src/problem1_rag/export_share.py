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

PDF: a zero-dependency minimal writer in this module
(valid PDF 1.4, the built-in Helvetica family — no font
embedding, no third-party package; fpdf2 was dropped
2026-12-06, see decisions §80). The built-in fonts are
Latin-only (WinAnsi), so a PDF of Arabic content is still
a valid PDF but carries the Latin content plus a clear
note saying the Arabic text is omitted — the Word export
(python-docx) carries the full Arabic text natively. That
limitation is stated in the decision entry, not hidden.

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
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Response

from . import llm
from .auth import Principal, require_account_user
from .supabase_store import SupabaseError, supabase as _sb

# Default lifetime of a NEW share link (§98, N-19): 30 days.
# The default lives in the migration
# (supabase_schema_98_share_expiry.sql — column default +
# RPC default), so new links expire even when created through
# the old store code; this constant is the documented value
# the code agrees with, and what create_share_link reports.
SHARE_LINK_TTL_DAYS = 30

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


# WinAnsi (cp1252) extras: Unicode punctuation that has no
# Latin-1 code point but does have a cp1252 byte — the old
# fpdf2 core fonts encoded these the same way, so keeping
# them is no worse than the old PDF writer.
_CP1252_EXTRA = {
    "\u20ac": 0x80, "\u201a": 0x82, "\u0192": 0x83, "\u201e": 0x84,
    "\u2026": 0x85, "\u2020": 0x86, "\u2021": 0x87, "\u02c6": 0x88,
    "\u2030": 0x89, "\u0160": 0x8a, "\u2039": 0x8b, "\u0152": 0x8c,
    "\u017d": 0x8e, "\u2018": 0x91, "\u2019": 0x92, "\u201c": 0x93,
    "\u201d": 0x94, "\u2022": 0x95, "\u2013": 0x96, "\u2014": 0x97,
    "\u02dc": 0x98, "\u2122": 0x99, "\u0161": 0x9a, "\u203a": 0x9b,
    "\u0153": 0x9c, "\u017e": 0x9e, "\u0178": 0x9f,
}


def _winansi(text: str) -> tuple[bytes, bool]:
    """The text as WinAnsi (cp1252) bytes, plus whether any
    character could not be represented and was dropped (the
    built-in Helvetica fonts are WinAnsi-only — anything
    else would not render). Tabs become spaces, carriage
    returns become newlines, other control characters are
    dropped silently (they carry no text)."""
    out = bytearray()
    dropped = False
    for ch in text or "":
        code = ord(ch)
        if ch == "\t":
            out.append(0x20)
        elif ch in ("\n", "\r"):
            out.append(0x0A)
        elif code < 32 or code == 127:
            continue
        elif code < 128:
            out.append(code)
        elif ch in _CP1252_EXTRA:
            out.append(_CP1252_EXTRA[ch])
        elif 160 <= code <= 255:
            out.append(code)
        else:
            dropped = True
    return bytes(out), dropped


# Adobe AFM widths (units per 1000 em) for the built-in
# Helvetica family, bytes 32-255 in WinAnsi order. The
# regular table serves Helvetica and Helvetica-Oblique
# (oblique is the slanted regular face, same widths).
# Measured from the standard AFM data (the values fpdf2's
# core fonts used) — static data, no dependency.
_HELVETICA_WIDTHS = (
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278,
    556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556,
    1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778,
    667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556,
    333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556,
    556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584, 350,
    556, 350, 222, 556, 333, 1000, 556, 556, 333, 1000, 667, 333, 1000, 350, 611, 350,
    350, 222, 222, 333, 333, 350, 556, 1000, 333, 1000, 500, 333, 944, 350, 500, 667,
    278, 333, 556, 556, 556, 556, 260, 556, 333, 737, 370, 556, 584, 333, 737, 333,
    400, 584, 333, 333, 333, 556, 537, 278, 333, 333, 365, 556, 834, 834, 834, 611,
    667, 667, 667, 667, 667, 667, 1000, 722, 667, 667, 667, 667, 278, 278, 278, 278,
    722, 722, 778, 778, 778, 778, 778, 584, 778, 722, 722, 722, 722, 667, 667, 611,
    556, 556, 556, 556, 556, 556, 889, 500, 556, 556, 556, 556, 278, 278, 278, 278,
    556, 556, 556, 556, 556, 556, 556, 584, 611, 556, 556, 556, 556, 500, 556, 500,
)
_HELVETICA_BOLD_WIDTHS = (
    278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278,
    556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 333, 333, 584, 584, 584, 611,
    975, 722, 722, 722, 722, 667, 611, 778, 722, 278, 556, 722, 611, 833, 722, 778,
    667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 333, 278, 333, 584, 556,
    333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556, 278, 889, 611, 611,
    611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584, 350,
    556, 350, 278, 556, 500, 1000, 556, 556, 333, 1000, 667, 333, 1000, 350, 611, 350,
    350, 278, 278, 500, 500, 350, 556, 1000, 333, 1000, 556, 333, 944, 350, 500, 667,
    278, 333, 556, 556, 556, 556, 280, 556, 333, 737, 370, 556, 584, 333, 737, 333,
    400, 584, 333, 333, 333, 611, 556, 278, 333, 333, 365, 556, 834, 834, 834, 611,
    722, 722, 722, 722, 722, 722, 1000, 722, 667, 667, 667, 667, 278, 278, 278, 278,
    722, 722, 778, 778, 778, 778, 778, 584, 778, 722, 722, 722, 722, 667, 667, 611,
    556, 556, 556, 556, 556, 556, 889, 556, 556, 556, 556, 556, 278, 278, 278, 278,
    611, 611, 611, 611, 611, 611, 611, 584, 611, 611, 611, 611, 611, 556, 611, 556,
)

_PDF_PAGE_W = 595.28  # A4, points
_PDF_PAGE_H = 841.89
_PDF_MARGIN = 40.0
_PDF_TEXT_W = _PDF_PAGE_W - 2 * _PDF_MARGIN


def _text_width(data: bytes, size: float, bold: bool) -> float:
    """The width of WinAnsi bytes at a font size, in points."""
    table = _HELVETICA_BOLD_WIDTHS if bold else _HELVETICA_WIDTHS
    total = 0
    for byte in data:
        if 32 <= byte <= 255:
            total += table[byte - 32]
    return total * size / 1000.0


def _break_long_word(word: bytes, size: float, bold: bool,
                     max_width: float) -> list[bytes]:
    """A word wider than one line, broken by characters."""
    lines: list[bytes] = []
    current = bytearray()
    width = 0.0
    for byte in word:
        bw = _text_width(bytes([byte]), size, bold)
        if current and width + bw > max_width:
            lines.append(bytes(current))
            current = bytearray()
            width = 0.0
        current.append(byte)
        width += bw
    if current:
        lines.append(bytes(current))
    return lines


def _wrap_lines(data: bytes, size: float, bold: bool,
                max_width: float) -> list[bytes]:
    """The WinAnsi bytes of one paragraph, word-wrapped to
    lines that fit max_width (a single word longer than the
    line is hard-broken by characters)."""
    lines: list[bytes] = []
    current = b""
    for word in data.split(b" "):
        if not word:
            continue
        word_w = _text_width(word, size, bold)
        if word_w > max_width:
            if current:
                lines.append(current)
                current = b""
            lines.extend(_break_long_word(word, size, bold,
                                          max_width))
            continue
        sep_w = _text_width(b" ", size, bold) if current else 0.0
        if (_text_width(current, size, bold) + sep_w + word_w
                <= max_width):
            current = current + b" " + word if current else word
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [b""]


def _pdf_escape(data: bytes) -> bytes:
    """Literal-string escaping: backslash and parentheses."""
    return (data.replace(b"\\", b"\\\\")
                .replace(b"(", b"\\(").replace(b")", b"\\)"))


class _PdfWriter:
    """A minimal PDF 1.4 writer: A4 pages, built-in Helvetica
    (regular / bold / oblique, WinAnsi), uncompressed content
    streams so the text stays inspectable. No dependency."""

    def __init__(self) -> None:
        self._pages: list[list[tuple[str, float, float, bytes]]] = [[]]
        self._y = _PDF_PAGE_H - _PDF_MARGIN

    def new_page(self) -> None:
        self._pages.append([])
        self._y = _PDF_PAGE_H - _PDF_MARGIN

    def text(self, font: str, size: float, data: bytes,
             leading: float | None = None) -> None:
        """A paragraph (newlines split) in the given font at
        the current position, flowing onto new pages. font is
        F1 (regular), F2 (bold) or F3 (oblique)."""
        bold = font == "F2"
        leading = leading or size * 1.4
        for para in data.split(b"\n"):
            for line in _wrap_lines(para, size, bold, _PDF_TEXT_W):
                if self._y - size < _PDF_MARGIN:
                    self.new_page()
                self._pages[-1].append((font, size, self._y, line))
                self._y -= leading

    def gap(self, points: float) -> None:
        self._y -= points

    def build(self) -> bytes:
        n_pages = len(self._pages)
        # Objects: 1 catalog, 2 pages, 3 F1, 4 F2, 5 F3, then
        # per page a page object + a content object.
        objects: list[bytes] = []
        kids = " ".join(f"{6 + 2 * i} 0 R" for i in range(n_pages))
        objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
        objects.append(
            f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>"
            .encode("ascii"))
        for base in ("Helvetica", "Helvetica-Bold",
                     "Helvetica-Oblique"):
            objects.append(
                f"<< /Type /Font /Subtype /Type1 /BaseFont /{base} "
                f"/Encoding /WinAnsiEncoding >>".encode("ascii"))
        for i, lines in enumerate(self._pages):
            content_no = 7 + 2 * i
            stream = bytearray()
            for font, size, y, line in lines:
                stream += (b"BT /" + font.encode("ascii") +
                           f" {size:g} Tf ".encode("ascii") +
                           f"{_PDF_MARGIN:g} {y:g} Td (".encode("ascii") +
                           _pdf_escape(line) + b") Tj ET\n")
            objects.append(
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 "
                f"{_PDF_PAGE_W:g} {_PDF_PAGE_H:g}] /Resources << /Font "
                f"<< /F1 3 0 R /F2 4 0 R /F3 5 0 R >> >> "
                f"/Contents {content_no} 0 R >>".encode("ascii"))
            objects.append(
                b"<< /Length " + str(len(stream)).encode("ascii")
                + b" >>\nstream\n" + bytes(stream) + b"endstream")
        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = []
        for i, obj in enumerate(objects, start=1):
            offsets.append(len(out))
            out += f"{i} 0 obj\n".encode("ascii") + obj + b"\nendobj\n"
        xref_at = len(out)
        out += f"xref\n0 {len(objects) + 1}\n".encode("ascii")
        out += b"0000000000 65535 f \n"
        for off in offsets:
            out += f"{off:010d} 00000 n \n".encode("ascii")
        out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
                f"startxref\n{xref_at}\n%%EOF".encode("ascii"))
        return bytes(out)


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
    """The export as PDF bytes (the minimal writer above:
    built-in Helvetica, WinAnsi, uncompressed streams so the
    text stays inspectable). Arabic / non-Latin text cannot
    be rendered — it is dropped and the section carries the
    note (see the module docstring)."""
    pdf = _PdfWriter()
    title_bytes, _ = _winansi(title)
    pdf.text("F2", 18, title_bytes or b"Notebook", leading=24)
    pdf.gap(8)
    pdf.text("F2", 14, b"Summary", leading=19)
    body, dropped = _winansi(summary)
    pdf.text("F1", 11, body, leading=15)
    if dropped:
        note = (_ARABIC_PDF_NOTE if _is_arabic(summary)
                else _NON_LATIN_PDF_NOTE)
        pdf.text("F3", 10, _winansi(note)[0], leading=13.5)
    for doc in docs:
        pdf.new_page()
        head, _ = _winansi(doc["title"])
        pdf.text("F2", 14, head or _winansi(doc["doc_id"])[0],
                 leading=19)
        body, dropped = _winansi(doc["text"])
        pdf.text("F1", 11, body, leading=15)
        if dropped:
            note = (_ARABIC_PDF_NOTE if _is_arabic(doc["text"])
                    else _NON_LATIN_PDF_NOTE)
            pdf.text("F3", 10, _winansi(note)[0], leading=13.5)
    return pdf.build()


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


def _share_link_expired(row: dict) -> bool:
    """True when a share row carries an expires_at in the past
    (§98, N-19). A missing / unparsable expires_at means "no
    expiry" — links created before the §98 migration have no
    expiry column at all and are deliberately unaffected
    (grandfathered, never expire). A naive timestamp is read
    as UTC."""
    raw = row.get("expires_at") if isinstance(row, dict) else None
    if not raw:
        return False
    try:
        if isinstance(raw, datetime):
            expires = raw
        else:
            expires = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
    except (ValueError, TypeError):
        return False
    return expires <= datetime.now(timezone.utc)


@router.post("/{notebook_id}/share")
def create_share_link(notebook_id: str,
                      user: Principal = Depends(require_account_user)):
    """Create (or return the existing) public share link for a
    notebook. One link per notebook; creating twice returns
    the same token. Not owned -> 404; anonymous -> 503.
    New links expire SHARE_LINK_TTL_DAYS (30) days after
    creation (§98, N-19) — the expiry is stamped by the
    database default, and reported here when the row carries
    it; links created before the §98 migration have no expiry
    and keep working."""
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
        body = {"share_url": f"/share/{token}", "token": token}
        if existing.get("expires_at"):
            body["expires_at"] = existing["expires_at"]
        return body
    token = secrets.token_urlsafe(24)
    try:
        row = _sb.create_share_link(token, notebook_id,
                                    user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    body = {"share_url": f"/share/{row['token']}",
            "token": row["token"]}
    if row.get("expires_at"):
        body["expires_at"] = row["expires_at"]
    return body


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
    scopes every read after it. Fix round 3: the notebook and
    its doc_ids are read DIRECTLY from the notebooks /
    notebook_documents tables (get_notebook /
    notebook_document_ids) — the list_notebooks and
    list_notebook_documents RPCs check auth.uid() =
    p_user_id inside, and auth.uid() is NULL for a
    service-key call, so they raised 'user mismatch' for an
    anonymous visitor (live 2026-12-06)."""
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
    if _share_link_expired(row):
        # §98 (N-19): expired, not unknown — say so honestly
        # (410 Gone, not a bare 404).
        raise HTTPException(
            status_code=410,
            detail="This share link has expired.")
    owner_id = row["user_id"]
    notebook_id = row["notebook_id"]
    try:
        notebook = _sb.get_notebook(notebook_id, owner_id, None)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if notebook is None:
        raise HTTPException(
            status_code=404,
            detail="Unknown share link.")
    try:
        doc_ids = _sb.notebook_document_ids(notebook_id, owner_id,
                                            None)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    docs = _notebook_documents(owner_id, None, notebook_id, doc_ids)
    return {"notebook": {"id": notebook_id,
                         "title": notebook["title"]},
            "documents": docs}
