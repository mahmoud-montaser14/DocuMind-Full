"""Notebooks: overview / summary / plan / quiz actions.

Split out of ``notebooks.py`` (Phase 2 refactor, 2026-12-09) into the
``notebooks/`` package. The four one-LLM-call actions plus the
overview cache — moved whole, no behavior change. Shared helpers
(``_generate``, ``_notebook_context``) live in ``_common``.
"""
from __future__ import annotations

import hashlib
import re
from fastapi import Depends, HTTPException
from .. import llm
from ..app import DATA_ONLY_INSTRUCTION, wrap_data_context
from ..auth import Principal, require_account_user
from ..bounded_call import bounded_llm_call
from ..failopen import note_failopen as _note_failopen
from ..supabase_store import SupabaseError
from ._common import (
    ActionRequest,
    NO_LLM_DETAIL,
    _LANG_NAMES,
    _OVERVIEW_MAX_CONTEXT_CHARS,
    _OVERVIEW_SYSTEM,
    _OVERVIEW_TRUNCATED_NOTE,
    _PLAN_SYSTEM,
    _QUIZ_SYSTEM,
    _SUMMARY_SYSTEM,
    _generate,
    _lang_of,
    _notebook_context,
    _notebook_or_404,
    _sb,
    router,
)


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
    """One LLM call: 10 quiz questions from the notebook's
    documents (plain text, not a structured quiz — v1)."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Notebooks are not configured.")
    return _generate(user, notebook_id, "quiz",
                     _QUIZ_SYSTEM, _lang_of(req))
