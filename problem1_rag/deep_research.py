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
section text. A chat deep-research (no notebook) DOES list
the library documents it used as sources — with
``kind: "library"`` and their doc_id, and no URL — so the UI
can show them as library sources; when the library has
nothing relevant on the topic the report says so honestly
instead of citing nothing or inventing a section. A failed
search never fails the research (that sub-question is skipped);
only when there is no evidence at all — no search results AND
no notebook documents AND no relevant library documents —
does the endpoint answer 502 instead of inventing a report.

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

# The honest note appended to a chat deep-research report when
# the library was read and has nothing relevant on the topic
# (§95): the report says so instead of silently citing no
# library source. Keyed by the report's language.
_LIBRARY_EMPTY_NOTE = {
    "en": ("From your library",
           "Your library has no documents on this topic — this "
           "report is based on web sources only."),
    "ar": ("من مكتبتك",
           "لا توجد في مكتبتك مستندات عن هذا الموضوع — هذا "
           "التقرير مبني على مصادر الويب فقط."),
}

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
    "below (and the user's own documents, when given). Reply with "
    "JSON only: {\"title\": ..., \"sections\": [{\"title\": ..., "
    "\"text\": ...}]}. Rules: use ONLY facts from the sources "
    "below — never add facts from your own knowledge; if the "
    "sources do not cover something, say so in the report "
    "instead of guessing. Write 3-5 sections, each with a short "
    "title and 2-4 sentences. Refer to web sources by their "
    "number ([1], [2], ...) so the reader can check them, and "
    "cite the user's own documents by their file name; never invent "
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


def _topic_tokens(topic: str) -> list[str]:
    """The topic's content words, for best-effort library
    relevance: word tokens of 3+ letters (either language),
    case-folded. A topic with no such token ("AI") falls back
    to the whole topic string, so a short topic can still
    match. No stopword list: a shared word is weak evidence
    on its own, but the synthesis prompt — use only what
    covers the topic, say when it does not — is the final
    judge, and a document is cited only when one of its
    chunks shared a topic word."""
    tokens = [t for t in re.findall(r"[\w\u0600-\u06FF]+",
                                    (topic or "").casefold())
              if len(t) >= 3]
    if tokens:
        return tokens
    whole = (topic or "").strip().casefold()
    return [whole] if whole else []


def _library_context_best_effort(
        user: Principal, topic: str) -> tuple[str, list[dict], bool]:
    """(text, docs, read_ok) — the library chunks RELEVANT to
    the topic, best-effort, following the notebook pattern:
    list the user's documents, fetch their chunks, cap at
    MAX_CONTEXT_CHARS. A chunk counts when it shares a topic
    word (see _topic_tokens); `docs` names only the documents
    that contributed a chunk, in first-seen order, as
    {"doc_id", "title"} for the `sources` list. read_ok is
    False when the store could not be read at all — the
    caller must then NOT claim the library had nothing (it
    could not tell); an empty or irrelevant library reads
    fine and returns ("", [], True)."""
    try:
        rows = _sb.live_documents(user.user_id, user.token)
    except SupabaseError:
        return "", [], False
    if not rows:
        return "", [], True
    names = {r["doc_id"]: r.get("original_name") or r["doc_id"]
             for r in rows}
    try:
        chunks = _sb.chunks_for(list(names), user.user_id, user.token)
    except SupabaseError:
        return "", [], False
    tokens = _topic_tokens(topic)
    if not tokens:
        return "", [], True
    parts: list[str] = []
    docs: list[dict] = []
    seen: set[str] = set()
    total = 0
    for row in chunks:
        text = (row.get("text") or "")
        folded = text.casefold()
        if not any(tok in folded for tok in tokens):
            continue
        doc_id = row["doc_id"]
        piece = (f"--- {names.get(doc_id, doc_id)} ---\n{text}")
        if total + len(piece) + 2 > MAX_CONTEXT_CHARS:
            break
        parts.append(piece)
        total += len(piece) + 2
        if doc_id not in seen:
            seen.add(doc_id)
            docs.append({"doc_id": doc_id,
                         "title": names.get(doc_id, doc_id)})
    return "\n\n".join(parts), docs, True


def _format_evidence(per_question: list[tuple[str, list[dict]]],
                     notebook_text: str,
                     library_text: str = "") -> str:
    """Numbered evidence for the synthesis prompt. The numbers
    match the `sources` list order (same deduped results, same
    order), so a [n] reference in the report points at
    sources[n-1]. The user's own documents — notebook or
    library — ride as a named block, cited by file name, not
    by number (their `sources` entries carry no URL)."""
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
    if library_text:
        text += ("\n\nLibrary documents (the user's own files — "
                 "cite them by file name):\n" + library_text)
    return text[:MAX_EVIDENCE_CHARS]


def _template_report(topic: str,
                     per_question: list[tuple[str, list[dict]]],
                     notebook_text: str,
                     library_text: str = "") -> dict:
    """Deterministic report from the evidence, used when the
    synthesis LLM call fails or its JSON is unusable: one
    section per sub-question that got results, plus the
    notebook excerpt when there is one, plus the library
    excerpt when there is one. No invented content —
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
    if library_text:
        sections.append({"title": "From your library",
                         "text": library_text[:2000]})
    if not sections:
        sections = [{"title": topic,
                     "text": "No search results were available "
                             "for this topic."}]
    return {"title": topic, "sections": sections}


def _synthesize(topic: str,
                per_question: list[tuple[str, list[dict]]],
                notebook_text: str, lang: str = "en",
                library_text: str = "") -> dict:
    """One LLM call -> {"title", "sections": [...]}.

    The reply must be JSON with a non-empty title and at least
    one section carrying a title and text; anything else falls
    back to the deterministic template report. The report is
    written in the topic's language (the user's request),
    never in the search results' language."""
    evidence = _format_evidence(per_question, notebook_text,
                                library_text)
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
        return _template_report(topic, per_question, notebook_text,
                                library_text)
    if not isinstance(parsed, dict):
        return _template_report(topic, per_question, notebook_text,
                                library_text)
    title = (parsed.get("title") or "").strip()
    raw_sections = parsed.get("sections")
    if not title or not isinstance(raw_sections, list):
        return _template_report(topic, per_question, notebook_text,
                                library_text)
    sections = []
    for section in raw_sections[:6]:
        if not isinstance(section, dict):
            continue
        stitle = (section.get("title") or "").strip()
        stext = (section.get("text") or "").strip()
        if stitle and stext:
            sections.append({"title": stitle, "text": stext})
    if not sections:
        return _template_report(topic, per_question, notebook_text,
                                library_text)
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
        if source.get("kind") == "library":
            # A library document has no URL — never invent one.
            lines.append(f"[{i}] {source['title']} — your library "
                         "document")
        else:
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
    the report is grounded in web search plus the library's
    own documents (§95) and is NOT saved; with one it also
    uses the notebook's documents and is saved into it, like
    the notebook-bound endpoint."""
    topic: str = ""
    notebook_id: str | None = None


def _research_core(user: Principal, topic: str,
                   notebook_id: str | None) -> dict:
    """Plan -> search -> synthesize -> save-when-notebook.
    The shared core of both research endpoints: the
    notebook-bound one (Studio tab) and the topic one
    (unified modes). Ownership is checked when a notebook
    is given; without one there is nothing to save and the
    report is grounded in web search plus the library's own
    documents (§95) — never web-only when the library has
    something on the topic."""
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
    # §95: a chat deep-research (no notebook) was web-only by
    # design — live, a report came back with ~25 web sources
    # and none from the library. The whole library is
    # consulted best-effort here, the same pattern as the
    # notebook helper (list docs, fetch chunks, cap); a
    # notebook-scoped research keeps its scope — its documents
    # are its evidence, not the library.
    library_text, library_docs, library_read = "", [], False
    if notebook_id is None:
        library_text, library_docs, library_read = \
            _library_context_best_effort(user, topic)
    if not any(results for _q, results in per_question) \
            and not notebook_text and not library_text:
        if notebook_id is not None:
            detail = NO_EVIDENCE_DETAIL
        elif library_read:
            # The library was read: it really has nothing here.
            detail = ("Web search returned no results for this "
                      "topic, and your library has nothing on it.")
        else:
            # The library could not be read at all: do not claim
            # it has nothing — only the web half is known.
            detail = ("Web search returned no results for "
                      "this topic.")
        raise HTTPException(status_code=502, detail=detail)
    sources = _sources_from(per_question)
    # Library documents have no URL: they are listed with
    # library provenance (kind + doc_id) after the web
    # sources, so the [n] numbering of the web sources is
    # undisturbed and the UI can show them as library
    # sources. Only documents that contributed a relevant
    # chunk are listed — never the whole library.
    sources.extend({"title": doc["title"], "url": "",
                    "kind": "library", "doc_id": doc["doc_id"]}
                   for doc in library_docs)
    report = _synthesize(topic, per_question, notebook_text, lang,
                         library_text)
    if notebook_id is None and library_read and not library_text:
        # The library was read and has nothing relevant on this
        # topic: say so honestly, in the report's language — a
        # deterministic section appended here, never left to
        # the model, and never a fake library section. A failed
        # library read (library_read False) says nothing: the
        # library may hold documents the read could not reach.
        title, text = _LIBRARY_EMPTY_NOTE[lang]
        report = dict(report)
        report["sections"] = list(report.get("sections") or []) + [
            {"title": title, "text": text}]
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
