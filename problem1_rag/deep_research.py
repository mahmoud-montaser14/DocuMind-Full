"""Deep Research (decision 77): a researched report for a notebook.

POST /notebooks/{notebook_id}/research {topic} plans 3-5
sub-questions with ONE LLM call, runs the existing web-search
chain (problem3_agent/search.py `fallback_search` — one call
per sub-question, at most 5) for each, then synthesizes a
structured report with ONE more LLM call, grounded ONLY in the
search results plus the notebook's own documents (when it has
any). The report is saved as a .txt document inside the
notebook through the shared ingest path
(`ingest_text_document` + `add_notebook_document`, the same
flow as the notebook link add in notebooks.py), so it appears
in Sources; when saving fails the report is still returned
with doc_id null.

The report's `sources` list is built server-side from the real
search results (title + URL, deduplicated) — never from the
LLM — so a source URL in the response is always one the
search actually returned. The notebook's documents have no
URL, so they are NOT in `sources`: they feed the synthesis as
an extra evidence block and are cited by file name in the
section text. A failed search never fails the research (that
sub-question is skipped); only when there is no evidence at
all — no search results AND no notebook documents — does the
endpoint answer 502 instead of inventing a report.

Auth/isolation: signed-in user only (require_account_user);
the notebook must belong to the caller or 404 (the same
ownership check as notebooks.py); anonymous is 503, like the
other notebook writes. No LLM configured is 503. An empty
topic is 400.

One deliberate exception to the "no problem imports another"
rule in main.py's docstring: this module imports
`fallback_search` from problem3_agent.search instead of
re-implementing the search chain (the task requires reusing
it). problem3_agent/__init__.py is a bare docstring, so the
import pulls in only search.py (stdlib + httpx).
"""
from __future__ import annotations

import json
import re
import secrets

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from problem3_agent.search import fallback_search

from . import llm
from .app import ingest_text_document
from .auth import Principal, require_account_user
from .notebooks import _LANG_NAMES, _notebook_or_404
from .supabase_store import SupabaseError, supabase as _sb

router = APIRouter(prefix="/notebooks", tags=["deep-research"])

MAX_TOPIC_CHARS = 500
MAX_QUESTIONS = 5
MAX_CONTEXT_CHARS = 12000  # notebook documents, same cap as notebooks.py
MAX_EVIDENCE_CHARS = 8000
NO_LLM_DETAIL = "No language model is configured."
NO_EVIDENCE_DETAIL = (
    "Web search returned no results for this topic, and the "
    "notebook has no documents to research from.")

_PLAN_SYSTEM = (
    "You plan a short web research task. Given one topic, reply "
    "with JSON only: {\"questions\": [...]} — 3 to 5 specific, "
    "searchable sub-questions that together cover the topic from "
    "different angles. Each question is one sentence and "
    "self-contained (repeat the topic's key terms — never refer "
    "to it as 'this' or 'it'). Write the questions in {lang}."
    "{terms} Reply with JSON only, nothing "
    "else.")

_SYNTH_SYSTEM = (
    "You write a research report from the web search results "
    "below (and the notebook documents, when given). Reply with "
    "JSON only: {\"title\": ..., \"sections\": [{\"title\": ..., "
    "\"text\": ...}]}. Rules: use ONLY facts from the sources "
    "below — never add facts from your own knowledge; if the "
    "sources do not cover something, say so in the report "
    "instead of guessing. Write 3-5 sections, each with a short "
    "title and 2-4 sentences. Refer to web sources by their "
    "number ([1], [2], ...) so the reader can check them, and "
    "cite notebook documents by their file name; never invent "
    "a URL, a title, or a source. Write the report in {lang}."
    "{terms}")


_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


def _topic_language(topic: str) -> str:
    """'ar' when the topic carries any Arabic letter, else
    'en': the report follows the USER's request, never the
    (mostly English) search results — an Arabic topic gets
    an Arabic report."""
    return "ar" if _ARABIC_RE.search(topic or "") else "en"


# Arabic reports keep technical terms in English in their
# standard form — never translated (the per-message language
# rule, change 5).
_AR_TERMS_RULE = (
    " When the report is Arabic, write Arabic prose but keep "
    "technical terms in English in their standard form — "
    "never translate a technical term into Arabic.")


def _language_terms(lang: str) -> str:
    """The mixed-input rule for an Arabic report; nothing for
    English (its terms are already English)."""
    return _AR_TERMS_RULE if lang == "ar" else ""


class ResearchRequest(BaseModel):
    topic: str = ""


def _plan_questions(topic: str, lang: str = "en") -> list[str]:
    """One LLM call -> 3-5 sub-questions (capped at 5).

    Any failure — the call itself, unusable JSON, an empty list
    — falls back to the topic itself as the single question:
    planning must never fail the research. The questions are
    written in the topic's language, so the searches run in
    the language the user asked in."""
    try:
        # .replace, not .format: the system text carries JSON
        # braces ({"questions": [...]}) that .format would read
        # as placeholders.
        reply = llm.chat(
            [{"role": "system",
              "content": _PLAN_SYSTEM.replace(
                  "{lang}", _LANG_NAMES[lang]).replace(
                      "{terms}", _language_terms(lang))},
             {"role": "user", "content": topic}],
            temperature=0.0, max_tokens=512).strip()
    except Exception:  # noqa: BLE001 - plan failure degrades, never fails
        return [topic]
    try:
        parsed = json.loads(reply)
    except (json.JSONDecodeError, ValueError):
        return [topic]
    questions = parsed.get("questions") \
        if isinstance(parsed, dict) else None
    if not isinstance(questions, list):
        return [topic]
    cleaned = [str(q).strip() for q in questions
               if str(q or "").strip()]
    if not cleaned:
        return [topic]
    return cleaned[:MAX_QUESTIONS]


def _run_searches(questions: list[str]) -> list[tuple[str, list[dict]]]:
    """One `fallback_search` call per question (at most 5 total).

    A failed search is skipped, never fatal — the provider
    failover already lives inside fallback_search, and a stub
    that raises (a dead provider) is treated the same way.
    Returns [(question, results)] with results deduplicated by
    URL across all questions, so the evidence numbering matches
    the returned `sources` list exactly."""
    seen: set[str] = set()
    per_question: list[tuple[str, list[dict]]] = []
    for question in questions:
        try:
            out = fallback_search(question)
        except Exception:  # noqa: BLE001 - one dead search skips
            per_question.append((question, []))
            continue
        kept = []
        for result in (out.get("results") or []):
            url = (result.get("link") or "").strip()
            title = (result.get("title") or "").strip()
            if not url or not title or url in seen:
                continue
            seen.add(url)
            kept.append(result)
        per_question.append((question, kept))
    return per_question


def _sources_from(per_question: list[tuple[str, list[dict]]]) \
        -> list[dict]:
    """The report's sources, built from the real search results
    only — title + URL, in first-seen order. The LLM never
    supplies a source, so no URL here can be invented."""
    return [{"title": r["title"], "url": r["link"]}
            for _q, results in per_question for r in results]


def _notebook_context_best_effort(user: Principal,
                                  notebook_id: str) -> str:
    """The notebook's chunks as one text (chunk order, capped
    at MAX_CONTEXT_CHARS). Best-effort: any store failure or an
    empty notebook yields "" — the notebook is an extra source,
    never a requirement. Unlike notebooks._notebook_context it
    never raises 400/404/502."""
    try:
        doc_ids = _sb.list_notebook_documents(
            notebook_id, user.user_id, user.token)
    except SupabaseError:
        return ""
    if not doc_ids:
        return ""
    try:
        rows = _sb.chunks_for(doc_ids, user.user_id, user.token)
    except SupabaseError:
        return ""
    parts: list[str] = []
    total = 0
    for row in rows:
        piece = f"--- {row['doc_id']} ---\n{row['text']}"
        if total + len(piece) + 2 > MAX_CONTEXT_CHARS:
            break
        parts.append(piece)
        total += len(piece) + 2
    return "\n\n".join(parts)


def _format_evidence(per_question: list[tuple[str, list[dict]]],
                     notebook_text: str) -> str:
    """Numbered evidence for the synthesis prompt. The numbers
    match the `sources` list order (same deduped results, same
    order), so a [n] reference in the report points at
    sources[n-1]."""
    lines: list[str] = []
    n = 0
    for question, results in per_question:
        for result in results:
            n += 1
            body = (result.get("content")
                    or result.get("snippet") or "").strip()
            lines.append(f"[{n}] {result['title']}\n"
                         f"{result['link']}\n{body[:500]}")
    text = "\n\n".join(lines)
    if notebook_text:
        text += ("\n\nNotebook documents (the user's own files — "
                 "cite them by file name):\n" + notebook_text)
    return text[:MAX_EVIDENCE_CHARS]


def _template_report(topic: str,
                     per_question: list[tuple[str, list[dict]]],
                     notebook_text: str) -> dict:
    """Deterministic report from the evidence, used when the
    synthesis LLM call fails or its JSON is unusable: one
    section per sub-question that got results, plus the
    notebook excerpt when there is one. No invented content —
    every sentence comes from a search result or a notebook
    document."""
    sections = []
    for question, results in per_question:
        if not results:
            continue
        bits = []
        for result in results:
            body = (result.get("content")
                    or result.get("snippet") or "").strip()
            bits.append(f"{result['title']}: {body}" if body
                        else result['title'])
        sections.append({"title": question, "text": " ".join(bits)})
    if notebook_text:
        sections.append({"title": "From your notebook",
                         "text": notebook_text[:2000]})
    if not sections:
        sections = [{"title": topic,
                     "text": "No search results were available "
                             "for this topic."}]
    return {"title": topic, "sections": sections}


def _synthesize(topic: str,
                per_question: list[tuple[str, list[dict]]],
                notebook_text: str, lang: str = "en") -> dict:
    """One LLM call -> {"title", "sections": [...]}.

    The reply must be JSON with a non-empty title and at least
    one section carrying a title and text; anything else falls
    back to the deterministic template report. The report is
    written in the topic's language (the user's request),
    never in the search results' language."""
    evidence = _format_evidence(per_question, notebook_text)
    try:
        # .replace, not .format: the system text carries JSON
        # braces ({"title": ..., "sections": [...]}) that
        # .format would read as placeholders.
        reply = llm.chat(
            [{"role": "system",
              "content": _SYNTH_SYSTEM.replace(
                  "{lang}", _LANG_NAMES[lang]).replace(
                      "{terms}", _language_terms(lang))},
             {"role": "user",
              "content": f"Topic: {topic}\n\nSources:\n{evidence}"}],
            temperature=0.0).strip()
        parsed = json.loads(reply)
    except Exception:  # noqa: BLE001 - bad call/JSON -> template
        return _template_report(topic, per_question, notebook_text)
    if not isinstance(parsed, dict):
        return _template_report(topic, per_question, notebook_text)
    title = (parsed.get("title") or "").strip()
    raw_sections = parsed.get("sections")
    if not title or not isinstance(raw_sections, list):
        return _template_report(topic, per_question, notebook_text)
    sections = []
    for section in raw_sections[:6]:
        if not isinstance(section, dict):
            continue
        stitle = (section.get("title") or "").strip()
        stext = (section.get("text") or "").strip()
        if stitle and stext:
            sections.append({"title": stitle, "text": stext})
    if not sections:
        return _template_report(topic, per_question, notebook_text)
    return {"title": title, "sections": sections}


def _research_doc_id(topic: str) -> str:
    """The report's doc_id: research-<topic-slug>-<8 hex>.txt.
    The random suffix makes each run a new document (unlike the
    deterministic link doc_id, a re-run must not overwrite the
    previous report)."""
    slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")[:30]
    return f"research-{slug or 'report'}-{secrets.token_hex(4)}.txt"


def _render_report_text(report: dict, sources: list[dict]) -> str:
    """The report as the stored .txt document: title, sections,
    then the numbered source list (the same URLs as the
    response)."""
    lines = [f"Deep Research: {report['title']}", ""]
    for section in report["sections"]:
        lines.append(section["title"])
        lines.append("")
        lines.append(section["text"])
        lines.append("")
    lines.append("Sources:")
    for i, source in enumerate(sources, 1):
        lines.append(f"[{i}] {source['title']} — {source['url']}")
    return "\n".join(lines)


def _save_report(user: Principal, notebook_id: str, topic: str,
                 report: dict, sources: list[dict]) -> str | None:
    """Save the report into the notebook (shared ingest path +
    notebook add, the links flow). Best-effort: any failure
    returns None and the endpoint still returns the report with
    doc_id null. The document may stay in the library when the
    notebook add fails — same as the links flow."""
    doc_id = _research_doc_id(topic)
    try:
        ingest_text_document(
            user, doc_id, _render_report_text(report, sources))
    except Exception:  # noqa: BLE001 - save never fails research
        return None
    try:
        row = _sb.add_notebook_document(notebook_id, doc_id,
                                        user.user_id, user.token)
    except SupabaseError:
        return None
    if row is None:
        return None
    return doc_id


class TopicResearchRequest(BaseModel):
    """{"topic": ..., "notebook_id"?: ...} — decision 84:
    research a topic with an OPTIONAL notebook. Without one
    the report is grounded in web search alone and is NOT
    saved; with one it also uses the notebook's documents
    and is saved into it, like the notebook-bound endpoint."""
    topic: str = ""
    notebook_id: str | None = None


def _research_core(user: Principal, topic: str,
                   notebook_id: str | None) -> dict:
    """Plan -> search -> synthesize -> save-when-notebook.
    The shared core of both research endpoints: the
    notebook-bound one (Studio tab) and the topic one
    (unified modes). Ownership is checked when a notebook
    is given; without one there is nothing to save and the
    report is grounded in web search alone."""
    if notebook_id is not None:
        _notebook_or_404(user, notebook_id)
    if not llm.available():
        raise HTTPException(status_code=503, detail=NO_LLM_DETAIL)
    # The report's language follows the user's request (the
    # topic), never the search results: plan questions and
    # synthesis both run in it.
    lang = _topic_language(topic)
    questions = _plan_questions(topic, lang)
    per_question = _run_searches(questions)
    notebook_text = (_notebook_context_best_effort(user, notebook_id)
                     if notebook_id is not None else "")
    if not any(results for _q, results in per_question) \
            and not notebook_text:
        raise HTTPException(
            status_code=502,
            detail=(NO_EVIDENCE_DETAIL if notebook_id is not None
                    else "Web search returned no results for "
                         "this topic."))
    sources = _sources_from(per_question)
    report = _synthesize(topic, per_question, notebook_text, lang)
    doc_id = (_save_report(user, notebook_id, topic, report, sources)
              if notebook_id is not None else None)
    return {"report": report, "sources": sources, "doc_id": doc_id,
            "notebook_id": notebook_id}


@router.post("/research")
def research_topic(req: TopicResearchRequest,
                   user: Principal = Depends(require_account_user)):
    """Research a topic, optionally in a notebook: plan ->
    search -> synthesize, saved into the notebook only when
    notebook_id is given (doc_id null otherwise). Returns
    {"report": {"title", "sections": [{"title", "text"}]},
    "sources": [{"title", "url"}], "doc_id": str | null,
    "notebook_id": str | null}."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Deep Research is not configured.")
    topic = (req.topic or "").strip()
    if not topic:
        raise HTTPException(status_code=400,
                            detail="topic must not be empty.")
    if len(topic) > MAX_TOPIC_CHARS:
        raise HTTPException(status_code=400,
                            detail="topic is too long.")
    notebook_id = (req.notebook_id or "").strip() or None
    return _research_core(user, topic, notebook_id)


@router.post("/{notebook_id}/research")
def deep_research(notebook_id: str, req: ResearchRequest,
                  user: Principal = Depends(require_account_user)):
    """Research a topic for a notebook: plan -> search ->
    synthesize -> save. Returns {"report": {"title", "sections":
    [{"title", "text"}]}, "sources": [{"title", "url"}],
    "doc_id": str | null, "notebook_id": str}."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Deep Research is not configured.")
    topic = (req.topic or "").strip()
    if not topic:
        raise HTTPException(status_code=400,
                            detail="topic must not be empty.")
    if len(topic) > MAX_TOPIC_CHARS:
        raise HTTPException(status_code=400,
                            detail="topic is too long.")
    return _research_core(user, topic, notebook_id)
