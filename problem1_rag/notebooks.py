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

import hashlib
import json
import re
import secrets
from datetime import datetime, timezone

import httpx
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from . import llm, ocr
from .app import (_context_for, _delete_disk_files, _sync_supabase,
                  DATA_ONLY_INSTRUCTION, ingest_text_document,
                  wrap_data_context)
from .auth import Principal, require_account_user
from .bounded_call import bounded_llm_call
from .failopen import note_failopen as _note_failopen
from .library_meta import is_library_meta_question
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
# The Chat-tab overview (§97, item 10): a 2–3 sentence summary
# of the notebook's sources, in the UI language. Grounded in
# the notebook's documents ONLY — never general knowledge.
_OVERVIEW_SYSTEM = (
    "Summarize the documents below in {lang} in 2–3 sentences: "
    "what the sources are about, in plain language. Only use "
    "facts from the documents — never add facts from your own "
    "knowledge. If the documents do not say enough for a "
    "summary, reply with an empty string instead of inventing "
    "one.")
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
# §98 (N-05): the overview's own context cap. The overview
# took ~30 s live because it sent the whole 12,000-char
# notebook context to the model; 8,000 chars still cover a
# 2–3 sentence summary, and the doc-id cache already avoids
# regenerating. The truncated note names the real cap, so the
# model never pretends full coverage.
_OVERVIEW_MAX_CONTEXT_CHARS = 8000
_OVERVIEW_TRUNCATED_NOTE = (
    "Note: the documents below are a truncated excerpt (the "
    "first 8,000 characters) — use only what is shown here, "
    "never pretend full coverage.")
# Studio generations (§97, item 11): NotebookLM parity for
# mind map / slides / data table — one bounded LLM call each,
# grounded in the notebook's documents only. The model must
# return JSON only; every node / slide / cell must come from
# the documents, never invented. VIDEO is explicitly out: no
# video-generation model exists, so no video endpoint is
# built (a fake one would be worse than none).
_MINDMAP_SYSTEM = (
    "Build a mind map from the documents below in {lang}. "
    "Return JSON ONLY, no other text: an object with keys "
    "label (string, the central topic) and children (a list "
    "of branch objects, each with label and children). Keep "
    "at most 3 levels below the central topic, at most 6 "
    "branches, at most 5 leaves per branch. Every label must "
    "come from what is actually in the documents — do not "
    "invent topics the documents do not cover.")
_SLIDES_SYSTEM = (
    "Build a slide outline from the documents below in "
    "{lang}. Return JSON ONLY, no other text: an object with "
    "keys title (string, the deck title) and slides (a list "
    "of 6–10 objects, each with title (string) and bullets "
    "(a list of 2–5 short strings)). Every slide title and "
    "bullet must come from what is actually in the "
    "documents — do not invent content the documents do not "
    "cover.")
_DATATABLE_SYSTEM = (
    "Extract structured tabular data from the documents "
    "below in {lang}. Return JSON ONLY, no other text: an "
    "object with keys tables (a list of objects, each with "
    "title (string), headers (a list of strings) and rows "
    "(a list of lists of strings or numbers, one per row, "
    "each exactly as long as headers)) and charts (a list "
    "of at most 2 objects, each with title (string), labels "
    "(a list of strings) and values (a list of numbers, "
    "one per label)). Only include a table or chart for "
    "data the documents ACTUALLY contain — copy the numbers "
    "exactly, never invent or estimate any value. When the "
    "documents contain no tabular or numeric content at "
    "all, return {{\"tables\": [], \"charts\": []}}.")
# Studio output doc_ids (saved like research reports: a .txt
# library document + a notebook add — see _save_report in
# deep_research.py). The prefix is what GET /studio/outputs
# lists on; the kind after it is the output kind.
_STUDIO_DOC_PREFIXES = {
    "research-": "research",
    "studio-mindmap-": "mindmap",
    "studio-slides-": "slides",
    "studio-data-table-": "data-table",
}
_STUDIO_MAX_NODES = 100
_STUDIO_MAX_DEPTH = 4
_STUDIO_MAX_SLIDES = 12
_STUDIO_MAX_TABLES = 5
_STUDIO_MAX_ROWS = 50
_STUDIO_MAX_CHARTS = 2
_STUDIO_LLM_TIMEOUT_S = 25.0
_NO_TABULAR_DETAIL = ("No tabular content was found in these "
                      "documents.")


class TitleRequest(BaseModel):
    title: str = ""


class DocRequest(BaseModel):
    doc_id: str = ""


class LinkRequest(BaseModel):
    url: str = ""




class ActionRequest(BaseModel):
    lang: str | None = None


class TextSourceRequest(BaseModel):
    """Pasted text / recorder transcript as a new source
    (§97, item 12): title optional (a date-based title is
    generated when absent), text required, language optional
    (ar/en — accepted and validated, not persisted: retrieval
    is language-agnostic)."""
    title: str | None = None
    text: str = ""
    language: str | None = None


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


def _library_context_whole(user: Principal) -> tuple[str, bool]:
    """The WHOLE library's chunks as one text (in chunk order,
    capped at MAX_CONTEXT_CHARS) plus whether it was cut.
    §97 (item 4): a meta question / whole-scope overview
    ("summarize my documents") is grounded in the whole
    library, exactly like a notebook overview is grounded in
    the whole notebook — the topic retrieval gate must not
    decide it (a meta question has no topic to retrieve for).
    Fresh from Supabase, not the in-memory cache — a doc added
    on another device counts immediately. A 400 when the
    library is empty: there is nothing to generate from. The
    script is still grounded in documents only — the scope is
    wider, the grounding rule is unchanged."""
    _sync_supabase(user)
    try:
        rows = _sb.live_documents(user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if not rows:
        raise HTTPException(
            status_code=400,
            detail="No documents in the library cover this topic.")
    doc_ids = [r["doc_id"] for r in rows]
    try:
        chunks = _sb.chunks_for(doc_ids, user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    parts: list[str] = []
    total = 0
    truncated = False
    for row in chunks:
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
    call (§88, audio-overview pre-check). The pre-check mirrors
    the generation path EXACTLY (§97, item 4 — the §88 claim
    that the two never disagree was false for a meta-question
    title: generation for a notebook scope reads the WHOLE
    notebook, so a title the retrieval gate cannot match still
    generates, and the pre-check refused it).

    Notebook scope: generation uses the whole notebook
    (_notebook_context), so the topic retrieval gate must not
    gate the pre-check either — covered iff the notebook has
    ≥1 document, whatever the topic is. Library scope: a
    meta question / whole-scope overview request ("summarize my
    documents") is covered iff the library has ≥1 document —
    generation reads the whole library for it; any other topic
    keeps the retrieval gate (the same relevance gate as
    /qa/ask and _library_context_for_topic). 404 for an unknown
    (or another user's) notebook, 502 on a Supabase failure —
    the same errors the generation endpoint raises. An empty
    scope is uncovered (not an error): there is nothing to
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
        # §97: the notebook's documents ARE the generation
        # context, whole — no retrieval gate on the topic.
        return True, sorted(docs)
    # Library scope: a meta question is a whole-scope overview,
    # not a topic to retrieve for — covered iff the library
    # holds anything at all.
    if is_library_meta_question(topic):
        docs = user_store.documents()
        if not docs:
            return False, []
        return True, sorted({d["doc_id"] for d in docs})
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
    # §98 (N-15): the notebook documents are DATA, not
    # instructions — wrapped in the delimiters, with the
    # instruction appended to the system prompt.
    system += DATA_ONLY_INSTRUCTION
    user_prompt = ("Documents (from the notebook):\n\n"
                   f"{wrap_data_context(text)}")
    if truncated:
        user_prompt += f"\n\n{_TRUNCATED_NOTE}"
    try:
        # §98 (N-30): the one bounded call (25 s, one attempt,
        # no throttle).
        reply = bounded_llm_call(
            llm,
            [{"role": "system", "content": system},
             {"role": "user", "content": user_prompt}],
            budget_s=25.0, temperature=0.0)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if kind == "plan":
        table = _plan_table_from_json(reply, lang)
        if table is not None:
            return {"kind": kind, "text": table}
    if kind == "summary":
        # §100 (F-07): the summary is free-text factual prose
        # about the documents, rendered into the chat log — a
        # derived number in it needs the same "غير موثّق" mark
        # as a chat answer. Quiz stems are questions (premises,
        # not claims) and plan numbers are schedule
        # allocations, so neither kind is marked.
        reply = _mark_unsourced_numbers(reply, text)
    return {"kind": kind, "text": reply}


# --- Chat-tab overview cache (§97, item 10) -----------------------
# In-process dict, keyed by (user_id, notebook_id, language,
# fingerprint) where the fingerprint hashes the sorted source
# doc ids + their display names + the context text — so a
# summary regenerates exactly when the sources change: a doc
# added or removed, a doc renamed, or a doc's content changed.
# Same per-instance limitation as the Orpheus counter: a cold
# start or another instance misses the cache and regenerates
# (one extra LLM call, never a stale summary). Bounded at 200
# entries, oldest evicted first — the cache must never grow
# forever on a long-lived instance.
_OVERVIEW_CACHE_MAX = 200
_overview_cache: dict[tuple, dict] = {}

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


def _is_arabic(text: str) -> bool:
    """Arabic wins when the text is mostly Arabic (the same rule
    the audio overview uses for the script language)."""
    if not text:
        return False
    arabic = len(_ARABIC_RE.findall(text))
    return arabic > len(text) / 3


def reset_overview_cache_for_tests() -> None:
    """Clear the overview cache (tests only)."""
    _overview_cache.clear()


def _overview_fingerprint(doc_ids: list[str], names: dict,
                          text: str) -> str:
    """The cache fingerprint for one overview: the sorted source
    doc ids, their display names (a rename invalidates), and
    the context text itself (a content change invalidates)."""
    material = ("\n".join(
        f"{d}\x00{names.get(d, d)}" for d in doc_ids)
        + "\n---\n" + text)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _overview_summary(text: str, truncated: bool,
                      lang: str) -> tuple[str | None, str | None]:
    """(summary, error) for one notebook context: one bounded
    LLM call, grounded in the notebook's documents only. Any
    failure — no LLM, a failed call, an empty reply — returns
    (None, <short error>); the summary is never invented, and
    the caller still returns the source list with it."""
    if not llm.available():
        return None, NO_LLM_DETAIL
    system = _OVERVIEW_SYSTEM.format(lang=_LANG_NAMES[lang])
    # §98 (N-15): DATA delimiters + instruction, as in
    # _generate. The truncated note names the overview's own
    # 8,000-char cap (N-05), not the 12,000-char notebook cap.
    system += DATA_ONLY_INSTRUCTION
    user_prompt = ("Documents (from the notebook):\n\n"
                   f"{wrap_data_context(text)}")
    if truncated:
        user_prompt += f"\n\n{_OVERVIEW_TRUNCATED_NOTE}"
    try:
        # §98 (N-30): the one bounded call (15 s, one attempt,
        # no throttle).
        reply = bounded_llm_call(
            llm,
            [{"role": "system", "content": system},
             {"role": "user", "content": user_prompt}],
            budget_s=15.0, temperature=0.0)
    except Exception:  # noqa: BLE001 - any failure is a null summary
        return None, "The overview could not be generated."
    reply = (reply or "").strip()
    if not reply:
        return None, "The overview came back empty."
    return reply, None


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


@router.get("/{notebook_id}/overview")
def notebook_overview(notebook_id: str, language: str | None = None,
                      user: Principal = Depends(require_account_user)):
    """The Chat tab's prepared overview (§97, item 10): the
    notebook's title is the client's, but the source count, the
    source doc ids and a short summary of the sources come from
    here — {notebook_id, source_count, doc_ids (sorted),
    summary (string or null), error (string or null)}.

    One LLM call per notebook, grounded in the notebook's
    documents only (the same whole-notebook context the audio
    overview uses — never general knowledge for the summary
    text). The summary is 2–3 sentences in the UI language:
    the `language` query param (ar/en) wins; absent or invalid
    it defaults to the documents' language. The summary is
    cached server-side, keyed by notebook + sorted sources +
    language, and regenerates ONLY when the sources change
    (added / removed / renamed / content changed — see
    _overview_fingerprint). An empty notebook answers
    source_count 0, doc_ids [], summary null — no LLM call at
    all. A generation failure answers summary null + a short
    error, never invented text. Ownership-checked like the
    other notebook endpoints: an unknown (or another user's)
    notebook 404s, anonymous 503s, Supabase down 502s."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    _notebook_or_404(user, notebook_id)
    try:
        rows = _sb.live_documents(user.user_id, user.token)
        nb_doc_ids = _sb.list_notebook_documents(
            notebook_id, user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    names = {r["doc_id"]: r.get("original_name") or r["doc_id"]
             for r in rows}
    doc_ids = sorted(set(nb_doc_ids))
    if not doc_ids:
        return {"notebook_id": notebook_id, "source_count": 0,
                "doc_ids": [], "summary": None, "error": None}
    text, truncated = _notebook_context(user, notebook_id)
    # §98 (N-05): cap the context sent to the overview LLM at
    # ~8,000 chars — the 12,000-char notebook context is what
    # made the overview take ~30 s live. The doc-id cache
    # below is unchanged: a capped summary regenerates exactly
    # when the sources change.
    if len(text) > _OVERVIEW_MAX_CONTEXT_CHARS:
        text = text[:_OVERVIEW_MAX_CONTEXT_CHARS]
        truncated = True
    lang = (language or "").strip().lower()
    if lang not in _LANG_NAMES:
        lang = "ar" if _is_arabic(text) else "en"
    fingerprint = _overview_fingerprint(doc_ids, names, text)
    key = (user.user_id, notebook_id, lang, fingerprint)
    hit = _overview_cache.get(key)
    if hit is not None:
        return dict(hit)
    summary, error = _overview_summary(text, truncated, lang)
    if error is not None:
        # §98 (C5/N-34): an overview failure is a fail-open
        # event — counted, so it stops being silent.
        _note_failopen("overview")
    body = {"notebook_id": notebook_id,
            "source_count": len(doc_ids), "doc_ids": doc_ids,
            "summary": summary, "error": error}
    _overview_cache[key] = body
    if len(_overview_cache) > _OVERVIEW_CACHE_MAX:
        _overview_cache.pop(next(iter(_overview_cache)))
    return dict(body)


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


# --- Studio generations (§97, item 11) ---------------------------------
# Mind map / slides / data table from the notebook's documents
# only — NotebookLM parity except VIDEO, which is explicitly
# out (no video-generation model exists; a fake video
# endpoint would be worse than none).
#
# Storage reuses the research-report pattern exactly (see
# deep_research._save_report): the generation is saved as a
# .txt library document (ingest_text_document) and added to
# the notebook (add_notebook_document), so it shows up in the
# notebook's documents and in GET /studio/outputs. The save
# is best-effort: a failure never fails the generation — the
# response still carries the payload, like research. No new
# storage system was invented.


def _studio_doc_id(kind: str, title: str) -> str:
    """The saved document's id: studio-<kind>-<slug>-<8 hex>.txt
    (research- reports use the same shape with their topic).
    The random suffix makes each run a new document — a
    re-run must not overwrite the previous output."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:30]
    return f"studio-{kind}-{slug or 'output'}-{secrets.token_hex(4)}.txt"


def _parse_llm_json(reply: str):
    """The LLM's reply as a parsed object, or None: fenced
    ```json blocks are stripped first; anything unparseable
    is a generation failure, never served half-parsed."""
    text = (reply or "").strip()
    if not text:
        return None
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$",
                     text, re.DOTALL | re.IGNORECASE)
    if fence is not None:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return None


def _clean_label(value) -> str | None:
    """A node/slide/table label: a non-empty string, capped —
    or None when it is not one."""
    if not isinstance(value, str):
        return None
    label = value.strip()
    if not label:
        return None
    return label[:120]


def _clean_mindmap_node(node, depth: int,
                        budget: list[int]):
    """One mind-map node, validated: {label, children}. A
    malformed child is dropped, never served broken; the
    budget caps the whole tree so a runaway reply cannot
    blow up the response. None when the node itself is
    unusable."""
    if budget[0] <= 0 or depth > _STUDIO_MAX_DEPTH:
        return None
    if not isinstance(node, dict):
        return None
    label = _clean_label(node.get("label"))
    if label is None:
        return None
    budget[0] -= 1
    children = []
    raw_children = node.get("children") or []
    if isinstance(raw_children, list):
        for child in raw_children:
            cleaned = _clean_mindmap_node(child, depth + 1, budget)
            if cleaned is not None:
                children.append(cleaned)
    return {"label": label, "children": children}


def _clean_mindmap(data) -> dict | None:
    """The mind-map tree, or None: the root needs a label and
    at least one valid branch — a bare root is a degenerate
    map, not a mind map."""
    tree = _clean_mindmap_node(data, 0, [_STUDIO_MAX_NODES])
    if tree is None or not tree["children"]:
        return None
    return tree


def _clean_slides(data) -> tuple[str | None, list[dict] | None]:
    """(deck title, slides) or (None, None): a slide needs a
    title and 1–6 non-empty bullets; malformed slides are
    dropped. A bare list reply is accepted as the slides."""
    if isinstance(data, list):
        data = {"slides": data}
    if not isinstance(data, dict):
        return None, None
    raw = data.get("slides")
    if not isinstance(raw, list):
        return None, None
    slides: list[dict] = []
    for item in raw[:_STUDIO_MAX_SLIDES]:
        if not isinstance(item, dict):
            continue
        title = _clean_label(item.get("title"))
        bullets = item.get("bullets")
        if title is None or not isinstance(bullets, list):
            continue
        clean_bullets = []
        for bullet in bullets[:6]:
            if isinstance(bullet, str) and bullet.strip():
                clean_bullets.append(bullet.strip()[:200])
        if not clean_bullets:
            continue
        slides.append({"title": title, "bullets": clean_bullets})
    if not slides:
        return None, None
    deck_title = _clean_label(data.get("title")) or slides[0]["title"]
    return deck_title, slides


def _is_numeric_cell(value) -> tuple[bool, str | None]:
    """(is_numeric, canonical_text): a JSON number, or a string
    that parses as one ("49", "1,200", "49.5"), is numeric —
    the kind of cell a model can invent. Booleans are not
    numbers here (they render as Yes/No). The canonical text
    is the form the source check looks for ("49.0" -> "49")."""
    if isinstance(value, bool):
        return False, None
    if isinstance(value, (int, float)):
        return True, (str(int(value)) if float(value).is_integer()
                      else repr(value))
    if isinstance(value, str):
        raw = value.strip().replace(",", "").replace("٬", "")
        if not raw:
            return False, None
        try:
            num = float(raw)
        except ValueError:
            return False, None
        return True, (str(int(num)) if num.is_integer() else raw)
    return False, None


def _number_sourced(canonical: str, context_text: str) -> bool:
    """True when this number appears verbatim in the notebook
    context (§98, F-07): the number is sourced, not invented.
    Matching is on digit boundaries in a comma-stripped
    context, so "49" matches "49" and "49.0" but not "490"
    or "149". No context at all means unsourced — a number
    with nothing to check against cannot be called sourced.
    Arabic-Indic digits (٠-٩) and Extended Arabic-Indic digits
    (۰-۹) in the CONTEXT are folded to Western digits first:
    classical evidence writes ١٣ where an answer writes 13,
    and the two spellings of the same number must count as
    the same number (a "13" the evidence states as ١٣ is
    sourced, never «غير موثّق»)."""
    if not context_text:
        return False
    _AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
                               "01234567890123456789")
    flat = context_text.replace(",", "").replace("٬", "")
    flat = flat.translate(_AR_DIGITS)
    canonical = canonical.translate(_AR_DIGITS)
    variants = {canonical}
    try:
        num = float(canonical)
        variants.add(str(int(num)) if num.is_integer()
                     else repr(num))
        variants.add(f"{num:.1f}")
    except ValueError:
        pass
    for variant in variants:
        if re.search(rf"(?<!\d){re.escape(variant)}(?!\d)",
                     flat):
            return True
    return False


# §100 (F-07): the same verbatim rule as _number_sourced,
# for FREE TEXT — the live chat failure: the LLM computed
# 49.38% from a 120/85/200 table and the chat answer showed
# it with no mark at all, because §98 tagged only Studio
# tables/charts. Never marked: fenced/inline code, [doc#...]
# citations (the digit in "c0" is not a value), a line-start
# "1." / "1)" ordinal (structure, not a value — a mid-line
# "Total 7." IS a value and is marked), and a version-like
# "1.2.3". The mark is the same plain text
# _render_studio_text uses, so it survives markdown rendering
# and a page text search alike.
_UNSOURCED_MARK = " (غير موثّق)"
# Spans never number-marked: code (fences + inline), [doc#...]
# chunk citations — and, since phases 4–5, [L<n>] library
# evidence citations (the digit inside "[L1]" is an evidence
# ID, never a value to source-check).
_SKIP_SPAN_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`|\[doc#[^\]]*\]|\[L\d+\])")
_NUMBER_TOKEN_RE = re.compile(
    r"(?<!\d)(?<!\.)\d[\d,]*(?:\.\d+)?%?(?!\d)")


def _mark_unsourced_numbers(text: str, context_text: str) -> str:
    """Return `text` with every number the context never
    states verbatim carrying the "غير موثّق" mark. No context
    means no check — the text returns unchanged, never a mark
    on every number (a free answer is labelled model
    knowledge elsewhere). Already-marked numbers are left
    alone, so marking is idempotent. The client mirrors this
    function in JS (markUnsourcedNumbers) for the /qa/ask
    chat answers, whose context the server returns as
    `retrieved` — this helper covers the notebook actions
    (_generate) whose context never leaves the server."""
    if not text or not context_text:
        return text
    marks = (_UNSOURCED_MARK, " (Unsourced)")
    parts = _SKIP_SPAN_RE.split(text)
    for i in range(0, len(parts), 2):
        part = parts[i]

        def _mark_match(m, _part=part):
            tok = m.group(0)
            end = m.end()
            after = _part[end:]
            if any(after.startswith(mark) for mark in marks):
                return tok
            line_start = _part.rfind("\n", 0, m.start()) + 1
            at_line_start = _part[line_start:m.start()].strip() == ""
            if after.startswith("."):
                # "1.2.3" is version-like; a line-start "1."
                # is a list ordinal — neither is a value. A
                # mid-line "Total 7." is a sentence-final
                # value and falls through to the sourced check.
                if (len(after) > 1 and after[1].isdigit()) \
                        or at_line_start:
                    return tok
            # Line-start "1)" ordinal: structure, not a value.
            # The same holds for a line-start "1-" / "1–" /
            # "1—" ordinal — Arabic lists are commonly written
            # "١- ..." / "1- ...", and the number there is the
            # item's position, never a value to source-check
            # (live failure: "1 (غير موثّق)- النية ..." stamped
            # a list ordinal as unverified).
            if "." not in tok and "%" not in tok \
                    and after[:1] in (")", "-", "–", "—") \
                    and at_line_start:
                return tok
            canonical = tok.replace(",", "").rstrip("%")
            if _number_sourced(canonical, context_text):
                return tok
            return tok + _UNSOURCED_MARK

        parts[i] = _NUMBER_TOKEN_RE.sub(_mark_match, part)
    return "".join(parts)


def _clean_datatable(data, context_text: str = "") -> tuple[list[dict], list[dict]]:
    """(tables, charts), structurally valid only. A table row
    must be exactly as long as its headers — a short/long
    row is dropped, never padded with invented cells. A
    chart value must be a real number — a non-numeric value
    drops its label/value pair, never a guessed number.
    Both lists may legitimately be empty: the caller then
    answers the honest no-tabular-content note.
    §98 (F-07): every NUMERIC cell is tagged sourced or
    "غير موثّق" (unsourced) — a table whose numbers cannot be
    found verbatim in the notebook context cannot be trusted
    server-side, so the tag travels with the table
    ("cell_sourced", parallel to "rows": True for text cells,
    which are not numbers, and for numeric cells found in the
    context; False for numeric cells the context never
    states) and with each chart ("value_sourced", parallel to
    "values"). The client renders the False cells with the
    "غير موثّق" mark; the saved .txt does the same (see
    _render_studio_text). Without context (the caller did not
    pass any) every numeric cell is unsourced — never
    presumed sourced."""
    tables: list[dict] = []
    charts: list[dict] = []
    if not isinstance(data, dict):
        return tables, charts
    raw_tables = data.get("tables")
    if isinstance(raw_tables, list):
        for item in raw_tables[:_STUDIO_MAX_TABLES]:
            if not isinstance(item, dict):
                continue
            title = _clean_label(item.get("title")) or "Table"
            headers = item.get("headers")
            if not isinstance(headers, list) or not headers:
                continue
            clean_headers = []
            for header in headers[:12]:
                if isinstance(header, str) and header.strip():
                    clean_headers.append(header.strip()[:120])
            if not clean_headers:
                continue
            rows = []
            rows_sourced = []
            raw_rows = item.get("rows")
            if isinstance(raw_rows, list):
                for row in raw_rows[:_STUDIO_MAX_ROWS]:
                    if not isinstance(row, list):
                        continue
                    if len(row) != len(clean_headers):
                        continue
                    clean_row = []
                    clean_sourced = []
                    ok = True
                    for cell in row:
                        if isinstance(cell, bool):
                            clean_row.append("Yes" if cell else "No")
                            clean_sourced.append(True)
                        elif isinstance(cell, (int, float)):
                            numeric, canonical = _is_numeric_cell(cell)
                            clean_row.append(str(cell))
                            clean_sourced.append(
                                _number_sourced(canonical or "",
                                                context_text)
                                if numeric else True)
                        elif isinstance(cell, str):
                            numeric, canonical = _is_numeric_cell(cell)
                            clean_row.append(cell.strip()[:200])
                            clean_sourced.append(
                                _number_sourced(canonical or "",
                                                context_text)
                                if numeric else True)
                        else:
                            ok = False
                            break
                    if ok:
                        rows.append(clean_row)
                        rows_sourced.append(clean_sourced)
            if not rows:
                continue
            tables.append({"title": title, "headers": clean_headers,
                           "rows": rows,
                           "cell_sourced": rows_sourced})
    raw_charts = data.get("charts")
    if isinstance(raw_charts, list):
        for item in raw_charts[:_STUDIO_MAX_CHARTS]:
            if not isinstance(item, dict):
                continue
            title = _clean_label(item.get("title")) or "Chart"
            labels = item.get("labels")
            values = item.get("values")
            if not isinstance(labels, list) \
                    or not isinstance(values, list):
                continue
            pairs = []
            for label, value in zip(labels, values):
                if not isinstance(label, str) or not label.strip():
                    continue
                if isinstance(value, bool) \
                        or not isinstance(value, (int, float)):
                    continue
                _numeric, canonical = _is_numeric_cell(value)
                pairs.append((label.strip()[:120], value,
                              _number_sourced(canonical or "",
                                              context_text)))
            if len(pairs) < 2:
                continue
            charts.append({"title": title,
                           "labels": [p[0] for p in pairs],
                           "values": [p[1] for p in pairs],
                           "value_sourced": [p[2] for p in pairs]})
    return tables, charts


def _render_studio_text(kind: str, title: str, payload: dict) -> str:
    """The saved .txt document for one Studio output: the
    first line is the human title GET /studio/outputs lists,
    then the content as plain text / markdown tables — the
    same 'title first, content after' shape as the research
    report's stored text."""
    if kind == "mindmap":
        lines = [f"Mind map: {title}", ""]

        def walk(node, depth):
            lines.append("  " * depth + "- " + node["label"])
            for child in node["children"]:
                walk(child, depth + 1)

        walk(payload["tree"], 0)
        return "\n".join(lines)
    if kind == "slides":
        lines = [f"Slides: {title}", ""]
        for slide in payload["slides"]:
            lines.append(f"## {slide['title']}")
            lines.append("")
            for bullet in slide["bullets"]:
                lines.append(f"- {bullet}")
            lines.append("")
        return "\n".join(lines)
    lines = [f"Data tables: {title}", ""]
    for table in payload["tables"]:
        lines.append(f"## {table['title']}")
        lines.append("")
        lines.append(" | ".join(table["headers"]))
        lines.append(" | ".join("---" for _ in table["headers"]))
        # §98 (F-07): a numeric cell the notebook context never
        # states is rendered with the "غير موثّق" mark, so the
        # saved document never presents an invented number as
        # fact. Text cells and sourced numbers render plain.
        sourced = table.get("cell_sourced") or []
        for i, row in enumerate(table["rows"]):
            marks = sourced[i] if i < len(sourced) else []
            cells = [
                (cell if j >= len(marks) or marks[j] else
                 f"{cell} (غير موثّق)")
                for j, cell in enumerate(row)]
            lines.append(" | ".join(cells))
        lines.append("")
    for chart in payload["charts"]:
        lines.append(f"## {chart['title']}")
        lines.append("")
        value_sourced = chart.get("value_sourced") or []
        for j, (label, value) in enumerate(
                zip(chart["labels"], chart["values"])):
            mark = "" if (j >= len(value_sourced)
                          or value_sourced[j]) else " (غير موثّق)"
            lines.append(f"- {label}: {value}{mark}")
        lines.append("")
    return "\n".join(lines)


def _save_studio_output(user: Principal, notebook_id: str,
                        kind: str, title: str,
                        payload: dict) -> str | None:
    """Save one Studio output into the notebook (shared ingest
    path + notebook add, the research-report flow).
    Best-effort: any failure returns None and the endpoint
    still returns the payload."""
    doc_id = _studio_doc_id(kind, title)
    try:
        ingest_text_document(
            user, doc_id, _render_studio_text(kind, title, payload))
    except Exception:  # noqa: BLE001 - save never fails generation
        return None
    try:
        row = _sb.add_notebook_document(notebook_id, doc_id,
                                        user.user_id, user.token)
    except SupabaseError:
        return None
    if row is None:
        return None
    return doc_id


def _studio_generate(user: Principal, notebook_id: str, kind: str,
                     system_template: str, lang: str):
    """One bounded LLM call for one Studio generation, over
    the whole notebook (the same context the audio overview
    uses). Returns (payload, error): the payload is the
    cleaned structure, the error a short honest string —
    never a broken structure, never invented content. An
    empty notebook is an error here (no LLM call at all);
    a Supabase failure still 502s."""
    if not llm.available():
        return None, NO_LLM_DETAIL
    try:
        text, truncated = _notebook_context(user, notebook_id)
    except HTTPException as exc:
        if exc.status_code == 400:
            # Empty notebook: _notebook_context's 400 is the
            # honest error, returned in-body per the contract.
            return None, EMPTY_NOTEBOOK_DETAIL
        raise
    system = system_template.format(lang=_LANG_NAMES[lang])
    # §98 (N-15): DATA delimiters + instruction, as in
    # _generate.
    system += DATA_ONLY_INSTRUCTION
    user_prompt = ("Documents (from the notebook):\n\n"
                   f"{wrap_data_context(text)}")
    if truncated:
        user_prompt += f"\n\n{_TRUNCATED_NOTE}"
    try:
        # §98 (N-30): the one bounded call (25 s, one attempt,
        # no throttle).
        reply = bounded_llm_call(
            llm,
            [{"role": "system", "content": system},
             {"role": "user", "content": user_prompt}],
            budget_s=_STUDIO_LLM_TIMEOUT_S, temperature=0.0)
    except RuntimeError as exc:
        return None, str(exc)
    data = _parse_llm_json(reply)
    if data is None:
        return None, ("The output could not be generated: the "
                      "model's reply was not valid JSON.")
    if kind == "mindmap":
        tree = _clean_mindmap(data)
        if tree is None:
            return None, ("The mind map could not be generated: "
                          "the model's reply had no usable "
                          "structure.")
        return {"tree": tree}, None
    if kind == "slides":
        title, slides = _clean_slides(data)
        if slides is None:
            return None, ("The slides could not be generated: "
                          "the model's reply had no usable "
                          "structure.")
        return {"title": title, "slides": slides}, None
    # §98 (F-07): the notebook context rides along so every
    # numeric cell can be tagged sourced / "غير موثّق".
    tables, charts = _clean_datatable(data, context_text=text)
    if not tables and not charts:
        # Honest, not empty: the docs genuinely hold no
        # tabular/numeric content — never invent numbers to
        # fill a table.
        return {"tables": [], "charts": []}, _NO_TABULAR_DETAIL
    return {"tables": tables, "charts": charts}, None


def _studio_endpoint(user: Principal, notebook_id: str, kind: str,
                     system_template: str, lang: str) -> dict:
    """One Studio generation endpoint: ownership first (404
    foreign), then generate, then save best-effort. The
    response shape is the contract: {notebook_id, <payload>,
    error} — error null on success."""
    _notebook_or_404(user, notebook_id)
    payload, error = _studio_generate(user, notebook_id, kind,
                                      system_template, lang)
    if payload is None:
        empty = {"mindmap": {"tree": None},
                 "slides": {"title": None, "slides": []},
                 "data-table": {"tables": [], "charts": []}}[kind]
        return {"notebook_id": notebook_id, **empty, "error": error}
    title = (payload.get("title")
             or (payload.get("tree") or {}).get("label")
             or (payload.get("tables") or [{}])[0].get("title")
             or (payload.get("charts") or [{}])[0].get("title")
             or "Studio output")
    if error is None:
        # The no-tabular-content answer is not an output to
        # save: an empty tables/charts document would be noise
        # in the notebook.
        _save_studio_output(user, notebook_id, kind, title, payload)
    return {"notebook_id": notebook_id, **payload, "error": error}


@router.post("/{notebook_id}/studio/mindmap")
def studio_mindmap(notebook_id: str, req: ActionRequest,
                   user: Principal = Depends(require_account_user)):
    """A mind map (central topic → branches → leaves) from the
    notebook's documents. {notebook_id, tree, error}."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    return _studio_endpoint(user, notebook_id, "mindmap",
                            _MINDMAP_SYSTEM, _lang_of(req))


@router.post("/{notebook_id}/studio/slides")
def studio_slides(notebook_id: str, req: ActionRequest,
                  user: Principal = Depends(require_account_user)):
    """A slide outline (6–10 slides, title + bullets) from the
    notebook's documents. {notebook_id, title, slides, error}."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    return _studio_endpoint(user, notebook_id, "slides",
                            _SLIDES_SYSTEM, _lang_of(req))


@router.post("/{notebook_id}/studio/data-table")
def studio_data_table(notebook_id: str, req: ActionRequest,
                      user: Principal = Depends(require_account_user)):
    """Structured tabular data from the notebook's documents:
    tables + up to 2 chartable series, only where the docs
    actually contain numbers. {notebook_id, tables, charts,
    error} — error carries the no-tabular-content note when
    the docs hold none."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    return _studio_endpoint(user, notebook_id, "data-table",
                            _DATATABLE_SYSTEM, _lang_of(req))


_OUTPUT_TITLE_PREFIXES = ("Mind map: ", "Slides: ",
                         "Data tables: ")


def _studio_output_title(doc_id: str, first_line: str | None) -> str:
    """The list title for one saved output.

    Research reports (research-<topic-slug>-<hex>.txt): the
    title is the topic slug, humanised — chunking collapses
    newlines, so the saved text's first line is NOT the title
    line ("Deep Research: Quantum batteries Background
    Background from the sources [1]…"); the slug IS the topic
    the report was researched on, so it is the only title
    signal that survives chunking.
    Studio outputs (studio-<kind>-…): the saved text starts
    with "<Kind>: <title>" and the chunker collapses the rest
    of the chunk onto the same line, so the title is cut at
    the first structural separator (" ## ", " - ", " | ").
    Anything else falls back to the doc_id humanised."""
    if doc_id.startswith("research-"):
        stem = doc_id[len("research-"):]
        if stem.endswith(".txt"):
            stem = stem[:-4]
        stem = re.sub(r"-[0-9a-f]{8}$", "", stem)
        topic = stem.replace("-", " ").strip()
        if topic:
            return "Deep Research: " + topic[0].upper() + topic[1:]
    if first_line:
        text = " ".join(first_line.split())
        for prefix in _OUTPUT_TITLE_PREFIXES:
            if text.startswith(prefix):
                rest = text[len(prefix):]
                cut = len(rest)
                for sep in (" ## ", " - ", " | "):
                    idx = rest.find(sep)
                    if idx != -1:
                        cut = min(cut, idx)
                title = (prefix + rest[:cut]).strip()
                if title:
                    return title[:120]
        return text[:120]
    stem = doc_id
    for prefix in _STUDIO_DOC_PREFIXES:
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break
    if stem.endswith(".txt"):
        stem = stem[:-4]
    stem = re.sub(r"-[0-9a-f]{8}$", "", stem)
    return stem.replace("-", " ").strip() or doc_id


@router.get("/{notebook_id}/studio/outputs")
def studio_outputs(notebook_id: str,
                   user: Principal = Depends(require_account_user)):
    """The notebook's saved Studio outputs, newest first:
    {outputs: [{id, kind, title, created_at}]}. The storage
    is the notebook's own documents — a saved output IS a
    document (research- / studio- prefix), so this lists the
    notebook's documents with those prefixes and reads each
    one's title from its saved text's first line. No new
    storage exists to list from."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    _notebook_or_404(user, notebook_id)
    try:
        doc_ids = _sb.list_notebook_documents(
            notebook_id, user.user_id, user.token)
        rows = _sb.live_documents(user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    meta = {r["doc_id"]: r for r in rows}
    wanted = []
    for doc_id in doc_ids:
        for prefix, kind in _STUDIO_DOC_PREFIXES.items():
            if doc_id.startswith(prefix):
                wanted.append((doc_id, kind))
                break
    if not wanted:
        return {"outputs": []}
    try:
        chunks = _sb.chunks_for([d for d, _ in wanted],
                                user.user_id, user.token)
    except SupabaseError:
        chunks = []
    first_lines: dict[str, str] = {}
    for row in chunks:
        doc_id = row["doc_id"]
        if doc_id in first_lines:
            continue
        text = (row.get("text") or "")
        for line in text.splitlines():
            if line.strip():
                first_lines[doc_id] = line.strip()
                break
    outputs = []
    # list_notebook_documents is add order (oldest first);
    # the list reads newest first.
    for doc_id, kind in reversed(wanted):
        row = meta.get(doc_id) or {}
        outputs.append({
            "id": doc_id,
            "kind": kind,
            "title": _studio_output_title(
                doc_id, first_lines.get(doc_id)),
            "created_at": row.get("created_at"),
        })
    return {"outputs": outputs}


def _studio_output_kind(output_id: str) -> str | None:
    """The output kind for a saved-output doc_id, or None when
    the id is not a Studio/research output at all (the prefix
    is what GET /studio/outputs lists on)."""
    for prefix, kind in _STUDIO_DOC_PREFIXES.items():
        if output_id.startswith(prefix):
            return kind
    return None


def _studio_output_or_404(user: Principal, notebook_id: str,
                          output_id: str) -> str:
    """The kind of one saved output of THIS notebook, or 404:
    ownership first (a foreign notebook reads as absent, like
    the list endpoint), then the output prefix (a non-output
    doc id is never an output), then notebook membership (a
    library doc that is not in this notebook is not this
    notebook's output)."""
    _notebook_or_404(user, notebook_id)
    kind = _studio_output_kind(output_id)
    if kind is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown studio output '{output_id}'.")
    try:
        doc_ids = _sb.list_notebook_documents(
            notebook_id, user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if output_id not in doc_ids:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown studio output '{output_id}'.")
    return kind


@router.get("/{notebook_id}/studio/outputs/{output_id}")
def studio_output(notebook_id: str, output_id: str,
                  user: Principal = Depends(require_account_user)):
    """One saved Studio/research output, re-opened: {id, kind,
    title, text} where text is the saved document's raw text,
    verbatim. The client re-renders it by kind and falls back
    to plain text when the payload is not parseable by kind —
    so the text is never re-shaped here. The read is the
    Storage object written at ingest (get_object): the chunks
    are overlapping and newline-collapsed, so they cannot
    reconstruct the saved text — no raw-object read existed
    before this endpoint, and no new storage was invented for
    it. Anonymous 503s like the list endpoint; anything that
    is not this notebook's saved output 404s; Supabase down
    502s. No LLM call."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    kind = _studio_output_or_404(user, notebook_id, output_id)
    try:
        row = _sb.get_document(output_id, user.user_id, user.token)
        if row is None:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown studio output '{output_id}'.")
        data = _sb.get_object(row["saved_name"],
                              user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    text = data.decode("utf-8", errors="replace")
    first_line = next(
        (line.strip() for line in text.splitlines() if line.strip()),
        None)
    return {"id": output_id, "kind": kind,
            "title": _studio_output_title(output_id, first_line),
            "text": text}


@router.delete("/{notebook_id}/studio/outputs/{output_id}")
def delete_studio_output(notebook_id: str, output_id: str,
                         user: Principal = Depends(require_account_user)):
    """Delete one saved Studio/research output: {ok: true}.

    §99 (F-19, Mahmoud's decision 2): the delete is
    EVERYWHERE, not notebook-only. The output is a library
    document (saved by _save_studio_output through the shared
    ingest path), so deleting it removes the notebook
    membership (remove_notebook_document RPC, the same path
    DELETE /notebooks/{id}/documents/{doc_id} uses) AND the
    underlying library document — the delete_document RPC
    (soft-delete, owner-scoped, the decision-70 path), its
    Storage object, its in-memory index, and any disk file,
    exactly like DELETE /documents/{doc_id}. The output can
    never resurface in the library, in another notebook, or
    in RAG after this call.

    The prefix + notebook-membership checks in
    _studio_output_or_404 still scope the endpoint to output
    docs only — a non-output doc, a doc of another notebook,
    or a foreign notebook all 404 with nothing deleted. When
    the library row is already gone (membership lingered
    after a library delete) the notebook removal is still the
    result and the call succeeds. Anonymous 503s like the
    list endpoint; Supabase down 502s."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    _studio_output_or_404(user, notebook_id, output_id)
    try:
        row = _sb.remove_notebook_document(
            notebook_id, output_id, user.user_id, user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable: {exc}") from exc
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown studio output '{output_id}'.")
    # §99 (F-19): delete the library document too — the same
    # three steps DELETE /documents/{doc_id} takes (RPC row,
    # Storage object, in-memory index + disk files). A
    # Supabase failure here 502s like the library delete does;
    # the notebook membership above is already gone, and the
    # row soft-delete is what keeps the doc out of every
    # other notebook (§75 RPC behaviour).
    try:
        lib_row = _sb.delete_document(output_id, user.user_id,
                                      user.token)
    except SupabaseError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Supabase unavailable, '{output_id}' was not "
                   f"deleted: {exc}") from exc
    if lib_row is not None:
        try:
            _sb.delete_object(lib_row["saved_name"], user.user_id,
                              user.token)
        except SupabaseError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Supabase unavailable, '{output_id}' was "
                       f"not deleted: {exc}") from exc
    user_store, _h, user_loaded = _context_for(user)
    user_store.remove_document(output_id)
    _delete_disk_files(output_id)
    user_loaded.discard(output_id)
    if lib_row is not None:
        user_loaded.discard(lib_row["saved_name"])
    return {"ok": True}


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
