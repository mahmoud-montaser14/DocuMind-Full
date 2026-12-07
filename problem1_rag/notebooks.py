"""Notebooks (decision 75): group documents, ask within one
notebook, one-click summary / study plan / quiz.

GET /notebooks lists the caller's notebooks; POST creates one;
PATCH renames; DELETE removes one (its documents stay in the
library). Each notebook's documents are managed through
/notebooks/{id}/documents. The three actions generate plain
text from the notebook's own chunks with one LLM call each
(problem1's llm.chat, failover chain included) — the text is
returned, NOT stored server-side: the client appends it as a
bot message in the notebook's chat thread (session id
"nb:<notebook-id>"), so it persists through chat sync.

Auth: require_account_user on every route (401 anonymous
when configured; unconfigured Supabase -> GETs answer empty
and writes are 503, same as chat sync — there is no server
to sync to, and the browser stays local-only). Supabase
failures are 502 — a notebook call that cannot reach the
server must not pretend success (unlike ask, where the
in-memory cache can answer).

Honest limits (design §7): one thread per notebook (capped
at 200 messages like every chat); the actions generate plain
text, not interactive quizzes (decision 78) or audio
(decision 76); the 12,000-char context cap means a big
notebook's actions see an excerpt, stated in the prompt —
the scoped ASK has no such cap (retrieval is top-5 over all
the notebook's chunks).
"""
from __future__ import annotations

import json

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from . import llm
from .app import _context_for, _sync_supabase, ingest_text_document
from .auth import Principal, require_account_user
from .links import (
    _clean_link_url, _fetch_link_content, _fetch_link_text,
    _link_doc_id, _transcript_header)
from .retrieval import is_answerable, retrieve
from .supabase_store import SupabaseError, supabase as _sb

router = APIRouter(prefix="/notebooks", tags=["notebooks"])

MAX_TITLE_CHARS = 200
MAX_NOTEBOOK_DOCS = 50
MAX_CONTEXT_CHARS = 12000
EMPTY_NOTEBOOK_DETAIL = "This notebook has no documents yet."
NO_LLM_DETAIL = "No language model is configured."

_LANG_NAMES = {"ar": "Arabic", "en": "English"}

_SUMMARY_SYSTEM = (
    "Summarize the documents below in {lang}. Lead with the "
    "3–5 most important points as a short list, then a concise "
    "paragraph per document. Only use facts from the documents.")
_PLAN_SYSTEM = (
    "Build a study plan from the documents below in {lang}. "
    "Each day's topic must come from what is actually in the "
    "documents — do not invent topics the documents do not "
    "cover. Return JSON with keys topic (string), days "
    "(number), level (string), plan (a list of one object per "
    "day, each with day (number), topic (string), activities "
    "(a list of 3 strings), review (string)), tip (string). "
    "Only use facts from the documents.")
_QUIZ_SYSTEM = (
    "Write 5 quiz questions from the documents below in {lang}, "
    "each with 4 options (A–D) and the correct answer marked. "
    "Only use facts from the documents. Return the questions "
    "as a plain list, no extra commentary.")
_TRUNCATED_NOTE = (
    "Note: the documents below are a truncated excerpt (the "
    "first 12,000 characters) — use only what is shown here, "
    "never pretend full coverage.")


class TitleRequest(BaseModel):
    title: str = ""


class DocRequest(BaseModel):
    doc_id: str = ""


class LinkRequest(BaseModel):
    url: str = ""




class ActionRequest(BaseModel):
    lang: str | None = None


def _clean_title(title) -> str:
    """Trimmed title, or 400 when it is not 1–200 chars."""
    title = (title or "").strip()
    if not (1 <= len(title) <= MAX_TITLE_CHARS):
        raise HTTPException(
            status_code=400,
            detail="title must be 1–200 characters.")
    return title


def _lang_of(req: ActionRequest) -> str:
    """"ar" or "en" (invalid or missing -> "en")."""
    lang = (req.lang or "").strip().lower()
    return lang if lang in _LANG_NAMES else "en"


def _notebook_or_404(user: Principal, notebook_id: str) -> dict:
    """The notebook row, or 404 — a notebook of another user
    reads exactly as absent."""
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
        raise HTTPException(status_code=400,
                            detail=EMPTY_NOTEBOOK_DETAIL)
    return doc_ids


def _notebook_context(user: Principal,
                      notebook_id: str) -> tuple[str, bool]:
    """The notebook's chunks as one text (in chunk order,
    capped at MAX_CONTEXT_CHARS) plus whether it was cut.
    Fresh from Supabase, not the in-memory cache — a doc
    added on another device counts immediately."""
    doc_ids = _notebook_doc_ids(user, notebook_id)
    try:
        rows = _sb.chunks_for(doc_ids, user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    parts: list[str] = []
    total = 0
    truncated = False
    for row in rows:
        piece = f"--- {row['doc_id']} ---\n{row['text']}"
        if total + len(piece) + 2 > MAX_CONTEXT_CHARS:
            truncated = True
            break
        parts.append(piece)
        total += len(piece) + 2
    return "\n\n".join(parts), truncated


def _coverage_for_topic(user: Principal, topic: str,
                        notebook_id: str | None = None
                        ) -> tuple[bool, list[str]]:
    """(covered, doc_ids) for a topic — one retrieval, no LLM
    call (§88, audio-overview pre-check). The same relevance
    gate as /qa/ask and _library_context_for_topic, so the
    pre-check and the generation agree: covered means the
    generation endpoint will find context; uncovered means it
    will 400. Library scope when notebook_id is None, else
    that notebook's documents only. 404 for an unknown (or
    another user's) notebook, 502 on a Supabase failure — the
    same errors the generation endpoint raises. An empty
    notebook is uncovered (not an error): there is nothing to
    generate from, and the client says so before generating.
    The sync runs first, so a document added on another device
    counts."""
    _sync_supabase(user)
    user_store, _h, _loaded = _context_for(user)
    doc_ids: set | None = None
    if notebook_id is not None:
        if user.anonymous or not _sb.enabled():
            raise HTTPException(
                status_code=400,
                detail="Notebooks need an account.")
        try:
            notebooks = _sb.list_notebooks(user.user_id, user.token)
            docs = _sb.list_notebook_documents(
                notebook_id, user.user_id, user.token)
        except SupabaseError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Supabase unavailable: {exc}") from exc
        if notebook_id not in {n["id"] for n in notebooks}:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown notebook '{notebook_id}'.")
        if not docs:
            return False, []
        doc_ids = set(docs)
    results = retrieve(user_store, topic, top_k=5, doc_ids=doc_ids)
    if not is_answerable(results):
        return False, []
    return True, sorted({r["doc_id"] for r in results})


def _library_context_for_topic(user: Principal,
                               topic: str) -> tuple[str, bool]:
    """The library chunks relevant to `topic` as one text
    (top-5 retrieval, the same relevance gate as /qa/ask),
    capped at MAX_CONTEXT_CHARS, plus whether it was cut.

    Decision 84 (unified modes): the topic-based flashcards
    and audio-overview endpoints need grounded context when
    no notebook is given — the library is the grounding, not
    the model's own knowledge. A 400 when nothing in the
    library covers the topic: the caller must not invent
    cards or a script from nothing. The sync runs first, so
    a document added on another device counts."""
    _sync_supabase(user)
    user_store, _h, _loaded = _context_for(user)
    results = retrieve(user_store, topic, top_k=5)
    if not is_answerable(results):
        raise HTTPException(
            status_code=400,
            detail="No documents in the library cover this topic.")
    parts: list[str] = []
    total = 0
    truncated = False
    for row in results:
        piece = f"--- {row['doc_id']} ---\n{row['text']}"
        if total + len(piece) + 2 > MAX_CONTEXT_CHARS:
            truncated = True
            break
        parts.append(piece)
        total += len(piece) + 2
    return "\n\n".join(parts), truncated


def _format_notebook_plan(topic: str, days: int, level: str,
                          plan_days: list, tip: str,
                          lang: str) -> str:
    """Render a notebook study plan as a markdown table (§96,
    E2/F2: the notebook plan path returned the model's free
    text — headings and bullets, no table — while the tutor
    path renders a real table from structured data. The table
    is produced HERE from the structured JSON plan, never by
    asking the model for markdown — same columns as the
    tutor's _format_plan, اليوم | الموضوع | المهمة in Arabic,
    Day | Topic | Task in English, one row per activity plus a
    review row per day; a "|" inside cell text becomes ｜ so
    a cell can never split the table)."""
    def cell(value) -> str:
        return str(value or "").replace("|", "｜").replace(
            "\n", " ").strip()

    if lang == "ar":
        level_name = {"beginner": "مبتدئ",
                      "intermediate": "متوسط",
                      "advanced": "متقدم"}.get(level, level)
        lines = [f"إليك خطة الدراسة لـ {topic} لمدة {days} أيام "
                 f"(مستوى {level_name}):",
                 "",
                 "| اليوم | الموضوع | المهمة |",
                 "| --- | --- | --- |"]
        for day in plan_days:
            for act in day["activities"]:
                lines.append(f"| {day.get('day', '')} "
                             f"| {cell(day['topic'])} "
                             f"| {cell(act)} |")
            lines.append(f"| {day.get('day', '')} "
                         f"| {cell(day['topic'])} "
                         f"| مراجعة: {cell(day.get('review', ''))} |")
        lines.append("")
        if tip:
            lines.append(f"نصيحة: {tip}")
        return "\n".join(lines)
    lines = [f"Here is your {days}-day study plan for {topic} "
             f"({level} level):",
             "",
             "| Day | Topic | Task |",
             "| --- | --- | --- |"]
    for day in plan_days:
        for act in day["activities"]:
            lines.append(f"| {day.get('day', '')} "
                         f"| {cell(day['topic'])} "
                         f"| {cell(act)} |")
        lines.append(f"| {day.get('day', '')} "
                     f"| {cell(day['topic'])} "
                     f"| Review: {cell(day.get('review', ''))} |")
    lines.append("")
    if tip:
        lines.append(f"Tip: {tip}")
    return "\n".join(lines)


def _plan_table_from_json(reply: str, lang: str) -> str | None:
    """A notebook plan reply parsed as structured JSON and
    rendered as a markdown table (§96, E2/F2). Returns None
    when the reply is not usable JSON in the plan shape — the
    caller then returns the raw text, so a bad JSON never
    fails the action (the plan is still a plan, just not a
    table). The model sometimes wraps JSON in ``` fences;
    those are stripped before parsing."""
    text = (reply or "").strip()
    if text.startswith("```"):
        text = text.lstrip("`").lstrip()
        if text.lower().startswith("json"):
            text = text[4:].lstrip()
        if text.endswith("```"):
            text = text[:-3].rstrip()
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    plan_days = data.get("plan")
    if (not isinstance(plan_days, list) or not plan_days
            or any(not isinstance(d, dict) or not d.get("topic")
                   or not isinstance(d.get("activities"), list)
                   or not d["activities"] for d in plan_days)):
        return None
    topic = str(data.get("topic") or "").strip() or "study plan"
    level = str(data.get("level") or "beginner")
    tip = str(data.get("tip") or "").strip()
    return _format_notebook_plan(topic, len(plan_days), level,
                                 plan_days, tip, lang)


def _generate(user: Principal, notebook_id: str, kind: str,
              system_template: str, lang: str) -> dict:
    """One LLM call for one action. No LLM -> 503 (never a
    fake summary). The text is returned, not stored. The plan
    action's reply is structured JSON rendered as a markdown
    table here (§96, E2/F2); an unusable JSON falls back to
    the raw text."""
    if not llm.available():
        raise HTTPException(status_code=503, detail=NO_LLM_DETAIL)
    text, truncated = _notebook_context(user, notebook_id)
    system = system_template.format(lang=_LANG_NAMES[lang])
    user_prompt = f"Documents (from the notebook):\n\n{text}"
    if truncated:
        user_prompt += f"\n\n{_TRUNCATED_NOTE}"
    try:
        reply = llm.chat(
            [{"role": "system", "content": system},
             {"role": "user", "content": user_prompt}],
            temperature=0.0,
            timeout_s=25.0, max_attempts=1, min_interval=0.0)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if kind == "plan":
        table = _plan_table_from_json(reply, lang)
        if table is not None:
            return {"kind": kind, "text": table}
    return {"kind": kind, "text": reply}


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


@router.post("/{notebook_id}/summary")
def notebook_summary(notebook_id: str, req: ActionRequest,
                     user: Principal = Depends(require_account_user)):
    """One LLM call: a summary of the notebook's documents."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    return _generate(user, notebook_id, "summary",
                     _SUMMARY_SYSTEM, _lang_of(req))


@router.post("/{notebook_id}/plan")
def notebook_plan(notebook_id: str, req: ActionRequest,
                  user: Principal = Depends(require_account_user)):
    """One LLM call: a study plan from the notebook's documents."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    return _generate(user, notebook_id, "plan",
                     _PLAN_SYSTEM, _lang_of(req))


@router.post("/{notebook_id}/quiz")
def notebook_quiz(notebook_id: str, req: ActionRequest,
                  user: Principal = Depends(require_account_user)):
    """One LLM call: 5 quiz questions from the notebook's
    documents (plain text, not a structured quiz — v1)."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    return _generate(user, notebook_id, "quiz",
                     _QUIZ_SYSTEM, _lang_of(req))
