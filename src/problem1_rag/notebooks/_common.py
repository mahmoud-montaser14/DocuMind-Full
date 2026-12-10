"""Notebooks: shared router, constants, models, and helpers.

Split out of ``notebooks.py`` (Phase 2 refactor, 2026-12-09) into the
``notebooks/`` package. Everything the CRUD, actions, and Studio
modules share lives here — the ``router``, the request models, the
context/coverage helpers, ``_generate``, and the number-sourcing
helpers (used by ``_generate`` and by Studio's data-table cleaner, so
they belong to the shared layer, not to either side). Moved whole, no
behavior change.

``_sb`` is a forwarding proxy, not the store itself: tests monkeypatch
``problem1_rag.notebooks._sb`` (the package attribute), so the code
must read the *current* package attribute at call time. The proxy
forwards every attribute access to ``sys.modules[__package__]._sb`` —
the real singleton by default, the fake under patch. ``__init__.py``
binds the real singleton as the package attribute.
"""
from __future__ import annotations

import sys
import json
import re
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from .. import llm
from ..app import DATA_ONLY_INSTRUCTION, _context_for, _sync_supabase, wrap_data_context
from ..auth import Principal
from ..bounded_call import bounded_llm_call
from ..library_meta import is_library_meta_question
from ..retrieval import is_answerable, retrieve
from ..supabase_store import SupabaseError



class _PkgProxy:
    """Forward attribute access AND calls to the same-named attribute
    of the package module (``problem1_rag.notebooks``) at use time.

    Tests monkeypatch ``problem1_rag.notebooks._sb`` (the store) and
    ``problem1_rag.notebooks._fetch_link_content`` (link fetching)
    with fakes; the submodules must see the fakes. A plain import
    binding would freeze the real value at import time, so the proxy
    re-reads the package attribute on every access/call instead.
    """

    def __init__(self, name):
        object.__setattr__(self, "_pkg_name", name)

    def __getattr__(self, name):
        target = getattr(sys.modules[__package__], self._pkg_name)
        return getattr(target, name)

    def __call__(self, *args, **kwargs):
        target = getattr(sys.modules[__package__], self._pkg_name)
        return target(*args, **kwargs)


_sb = _PkgProxy("_sb")
_fetch_link_content = _PkgProxy("_fetch_link_content")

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
    "Write 10 quiz questions from the documents below in {lang}, "
    "each with 4 options (A–D) and the correct answer marked. "
    "Only use facts from the documents. State a model, product "
    "or software version number only when it appears verbatim "
    "in the documents below; otherwise name the model or "
    "product without any version number — never guess, complete "
    "or update a version. Return the questions "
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
    if kind == "quiz":
        # Stage F9: invented model/product versions — the live
        # notebook quiz certified "Gemini 3.1 Pro" as the
        # correct answer although no such version exists. A
        # version the documents never state (as a name+number
        # pair) loses its number; the bare name stays — the
        # §106 rule, applied to the whole quiz text so options
        # and answer markers stay consistent with each other.
        from ..version_guard import drop_unsourced_versions
        reply = drop_unsourced_versions(reply, text)
    return {"kind": kind, "text": reply}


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
