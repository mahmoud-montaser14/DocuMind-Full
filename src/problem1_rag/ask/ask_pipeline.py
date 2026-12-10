"""Problem 1 — ask pipeline: the grounded-answer turn.

Split out of ``app.py`` (Phase 4 refactor, 2026-12-10). ``_ask_impl`` broken into stages over one ``AskContext``: scope (validation + sync + notebook +
prompt guard + libraries branch) -> prepare (library-meta
+ inventory + follow-up rewrite + empty library) -> retrieve (retrieval + translation retry + abstention) -> generate (generation + abstention/refusal retries + final payload). Each stage returns a final payload dict or None to continue. Stages move the original code verbatim; only the stage boundaries and the context object are new.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import inspect
from fastapi import HTTPException
from .. import llm
from ..auth import Principal
from ..quota_state import record_llm_tokens_estimate as _record_llm_tokens_estimate
from ..library_meta import (
    is_library_meta_question as _is_library_meta_question,
    library_inventory as _library_inventory,
    library_meta_answer as _library_meta_answer,
    question_language as _question_language,
    resolve_session_language as _resolve_session_language,
)
from ..logging_config import (
    Timer,
    logger,
    new_trace_id,
)
from ..prompts import (
    SYSTEM_PROMPT,
    build_user_prompt,
)
from ..retrieval import (
    RELEVANCE_THRESHOLD,
    is_answerable,
    retrieve,
)
from ..supabase_store import SupabaseError
from .context import _LiveAppAttr

from .context import (
    AskRequest,
    DATA_ONLY_INSTRUCTION,
    _deadline_spent,
    _history_for,
    _remaining_timeout,
    _request_deadline,
    wrap_data_context,
)

from .fallback import (
    ABSTENTION_TEXT,
    _abstention_text,
    _free_fallback_answer,
    _free_fallback_declined_text,
    _free_fallback_marker,
    _free_fallback_no_model_text,
    _generation_failed_text,
    _generation_retry_question,
    _is_access_refusal,
)

from .followup import (
    _glued_query,
    _is_follow_up,
    _rewrite_follow_up,
    _translate_question,
)

_sb = _LiveAppAttr("_sb")

_context_for = _LiveAppAttr("_context_for")

_sync_supabase = _LiveAppAttr("_sync_supabase")



@dataclass
class AskContext:
    """Per-request state for one /qa/ask turn, carried
    through the ask stages. Fields are set by the prologue
    and the stages that own them; a stage returns a final
    payload dict to stop the turn, or None to continue.
    """

    req: AskRequest
    user: Principal
    on_token: object = None
    # Stage F10: the reply language ("ar" / "en") for this
    # turn, resolved from the whole session in the prologue.
    reply_lang: str = "en"
    stream_kwargs: dict = field(default_factory=dict)
    trace_id: str = ""
    deadline: float | None = None
    question: str = ""
    scope_type: str = "library"
    notebook_id: str | None = None
    source_scope: str = "all"
    libraries_book_id: str | None = None
    stale_context: bool = False
    doc_ids: set | None = None
    user_store: object = None
    user_history: list = field(default_factory=list)
    free_inventory: str = ""
    rewritten_question: str | None = None
    retrieval_question: str = ""
    translated_question: str | None = None
    results: list = field(default_factory=list)
    best: float = 0.0


def _gen_prompt(ctx, gen_question: str) -> str:
    p = build_user_prompt(gen_question, ctx.results)
    # §98 (N-15): the retrieved context is DATA, not
    # instructions — wrap it in the delimiters (the
    # system prompt carries DATA_ONLY_INSTRUCTION at
    # the call sites below). build_user_prompt's shape
    # is fixed ("Documents:\n<context>\n\nQuestion: ..."),
    # so the wrap is string surgery on that shape, not
    # a second prompt builder.
    marker = "\n\nQuestion: "
    if p.startswith("Documents:\n") and marker in p:
        head, tail = p.split(marker, 1)
        context = head[len("Documents:\n"):]
        p = ("Documents:\n" + wrap_data_context(context)
             + marker + tail)
    if ctx.user_history:
        p = (f"Previous question: {ctx.user_history[-1]['question']}\n"
             f"Previous answer: {ctx.user_history[-1]['answer']}\n\n" + p)
    return p


def _ask_prologue(ctx):
    """Request prologue: principal, stream kwargs, store, deadline, question. Raises 400 on an empty question."""
    if not isinstance(ctx.user, Principal):
        ctx.user = Principal()
    # §perf (streaming): llm.chat gains on_token in the same
    # round (shared_llm.run_chain contract — the parameter
    # lands in problem1_rag/llm.py alongside this change).
    # Until it does, the generation calls below run exactly
    # as before and only the `done` event carries the answer
    # — the endpoint never 500s on the missing parameter.
    ctx.stream_kwargs = ({"on_token": ctx.on_token}
                      if ctx.on_token is not None and "on_token" in
                      inspect.signature(llm.chat).parameters
                      else {})
    ctx.user_store, _user_history, _loaded = _context_for(ctx.user)
    ctx.trace_id = new_trace_id()
    # §96 (P0-2): the request deadline — every LLM call below
    # draws its timeout from the time left on it.
    ctx.deadline = _request_deadline()
    ctx.question = ctx.req.question.strip()
    if not ctx.question:
        raise HTTPException(status_code=400, detail="Question is empty.")
    # Stage F10: the reply language from the WHOLE SESSION
    # (the client's session_messages + this question) — an
    # explicit instruction wins, else the session vote, else
    # the question's own script. Every localised text and
    # generation prompt below uses this, never the question
    # alone.
    ctx.reply_lang = _resolve_session_language(
        ctx.question, ctx.req.session_messages)


async def _stage_scope(ctx):
    """Scope resolution, Supabase sync, notebook doc_ids, the prompt guard, and the libraries branch (grounded-only). Returns a final payload dict or None to continue."""
    if ctx.req.scope is not None:
        ctx.scope_type = (ctx.req.scope.type or "").strip().lower()
        if ctx.scope_type not in {"library", "notebook", "libraries"}:
            raise HTTPException(
                status_code=400,
                detail="scope.type must be 'library', 'notebook' "
                       "or 'libraries'.")
        if ctx.scope_type == "notebook":
            ctx.notebook_id = ((ctx.req.scope.notebook_id or ctx.req.notebook_id
                            or "").strip() or None)
            if ctx.notebook_id is None:
                raise HTTPException(
                    status_code=400,
                    detail="scope 'notebook' needs a notebook_id.")
            ctx.source_scope = "all"
            ctx.libraries_book_id = None
        elif ctx.scope_type == "libraries":
            # Phases 4–5: live Shamela/Turath scope. Validated
            # here, answered by the libraries branch below (the
            # document-library paths never run for it).
            ctx.source_scope = (ctx.req.scope.source_scope or "all").strip().lower()
            if ctx.source_scope not in {"all", "shamela", "turath"}:
                raise HTTPException(
                    status_code=400,
                    detail="scope.source_scope must be 'all', "
                           "'shamela' or 'turath'.")
            ctx.libraries_book_id = ((ctx.req.scope.book_id or "").strip()
                                 or None)
            ctx.notebook_id = None
        else:
            ctx.notebook_id = None
            ctx.source_scope = "all"
            ctx.libraries_book_id = None
    else:
        ctx.scope_type = ("notebook" if (ctx.req.notebook_id or "").strip()
                      else "library")
        ctx.notebook_id = (ctx.req.notebook_id or "").strip() or None
        ctx.source_scope = "all"
        ctx.libraries_book_id = None
    # Decision 69: pull any documents other instances uploaded or
    # deleted before answering — the sync is fail-open, so a
    # Supabase outage never turns an answer into a 500.
    # §98 (F-10): when it failed, this request answers from
    # possibly-stale memory, and every response below carries
    # `stale_context: true` so the client can say so.
    ctx.stale_context = not _sync_supabase(ctx.user)
    # Decision 75: notebook scope — the notebook must exist and
    # belong to the caller (else 404, exactly as absent); its doc
    # list comes fresh from Supabase, not the in-memory cache, so
    # a doc added on another device counts immediately. An empty
    # notebook is a 400 of its own (distinct from "No documents
    # uploaded yet."). Without a notebook the whole library is
    # the scope, as before.
    ctx.doc_ids = None
    if ctx.notebook_id is not None:
        # A notebook belongs to an account — an anonymous caller
        # has none, and neither does an unconfigured Supabase.
        if ctx.user.anonymous or not _sb.enabled():
            raise HTTPException(
                status_code=400,
                detail="Notebooks need an account.")
        try:
            notebooks = _sb.list_notebooks(ctx.user.user_id, ctx.user.token)
            ctx.doc_ids = _sb.list_notebook_documents(
                ctx.notebook_id, ctx.user.user_id, ctx.user.token)
        except SupabaseError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Supabase unavailable: {exc}") from exc
        if ctx.notebook_id not in {n["id"] for n in notebooks}:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown notebook '{ctx.notebook_id}'.")
        if not ctx.doc_ids:
            raise HTTPException(
                status_code=400,
                detail="This notebook has no documents yet.")
        ctx.doc_ids = set(ctx.doc_ids)
    # §98 (N-15): the prompt-guard refusal, on the RAG path
    # itself — /agent/chat already refuses high guard scores,
    # but /qa/ask never checked the guard at all, so a jailbreak
    # aimed at the documents reached the generation prompt
    # unchecked. A high score refuses (never fail-open); None
    # (guard unavailable — no Groq primary, or its call failed)
    # proceeds, and the DATA delimiters below are the layer
    # that covers what the guard misses. The check is lazy
    # (problem3_agent.llm owns the guard; this module must not
    # import the agent at module level) and best-effort: a
    # guard import/call failure proceeds as before.
    try:
        from problem3_agent import llm as _agent_llm
        _guard = _agent_llm.guard_score(ctx.question)
        if _guard is not None \
                and _guard >= _agent_llm.PROMPT_GUARD_THRESHOLD:
            logger.info("trace=%s prompt-guard refused /qa/ask "
                        "(score %.3f)", ctx.trace_id, _guard)
            refusal = ("عذراً، مش قادر أساعد في الطلب ده."
                       if ctx.reply_lang == "ar" else
                       "Sorry, I can't help with that request.")
            return {"trace_id": ctx.trace_id, "answer": refusal,
                    "abstained": False, "free_fallback": False,
                    "best_score": 0.0, "citations": [],
                    "mode": "guard-refused",
                    "notebook_id": ctx.notebook_id,
                    "scope": {"type": ctx.scope_type,
                              "notebook_id": ctx.notebook_id},
                    "question": ctx.question, "retrieved": [],
                    "rewritten_question": None,
                    "translated_question": None,
                    "stale_context": ctx.stale_context}
    except Exception:  # noqa: BLE001 - guard failure proceeds
        pass
    # Phases 4–5 (libraries scope): live Shamela/Turath RAG.
    # Runs here — after scope validation + the prompt guard,
    # before the document-library paths (meta questions,
    # empty-library 400, follow-up rewrite, document
    # retrieval) — so none of those can pre-empt it, and the
    # 45 s deadline still bounds the whole turn. The libraries
    # scope is grounded-only: it never free-falls to general
    # knowledge, and its turns are NOT appended to the
    # document-library follow-up history (a libraries turn
    # must never rewrite a later documents question).
    # /ask/stream runs the same _ask_impl, so a libraries turn
    # streams no tokens — the answer rides in the `done`
    # payload, exactly like the free-fallback path.
    if ctx.scope_type == "libraries":
        from ..libraries.rag import answer_from_libraries
        from ..libraries.reasoning import DEEPTHINK_EFFORTS
        if (ctx.req.deepthink_effort is not None
                and ctx.req.deepthink_effort.strip().lower()
                not in DEEPTHINK_EFFORTS):
            raise HTTPException(
                status_code=400,
                detail=f"unknown deepthink_effort "
                       f"{ctx.req.deepthink_effort!r}; use low, medium, "
                       "high or ultra.")
        lib = await answer_from_libraries(
            question=ctx.question, source_scope=ctx.source_scope,
            book_id=ctx.libraries_book_id, deadline=ctx.deadline,
            chat=llm.chat, chat_available=llm.available(),
            deepthink=ctx.req.deepthink,
            deepthink_effort=ctx.req.deepthink_effort,
            session_messages=ctx.req.session_messages,
            on_token=ctx.on_token)
        return {"trace_id": ctx.trace_id,
                "answer": lib["answer"],
                "abstained": lib["abstained"],
                "free_fallback": False,
                "best_score": lib["best_score"],
                "citations": lib["citations"],
                "mode": "libraries",
                "notebook_id": None,
                "scope": {"type": "libraries",
                          "source_scope": ctx.source_scope,
                          "book_id": ctx.libraries_book_id},
                "question": ctx.question,
                "retrieved": lib["retrieved"],
                "rewritten_question": None,
                "translated_question": None,
                "stale_context": ctx.stale_context,
                "thinking": lib.get("thinking"),
                "deepthink_status": lib.get("deepthink_status"),
                "deepthink_effort": lib.get("deepthink_effort"),
                "libraries": {
                    "providers": lib["providers"],
                    "partial_failure": lib["partial_failure"],
                    "source_scope": ctx.source_scope,
                    "search_topic": lib.get("search_topic", ""),
                    "book_id": ctx.libraries_book_id},
                "insufficient_evidence": lib["insufficient_evidence"],
                "generation_failed": lib["generation_failed"],
                "citations_verified": lib["citations_verified"]}


def _stage_prepare(ctx):
    """Library-meta check, free-fallback inventory, notebook-scoped history, follow-up rewrite, empty library. Returns a final payload dict or None to continue."""
    if _is_library_meta_question(ctx.question):
        meta = _library_meta_answer(ctx.user, ctx.user_store, ctx.question,
                                    ctx.doc_ids)
        if meta is not None:
            meta_answer, meta_citations, meta_retrieved = meta
            ctx.user_history = _history_for(ctx.user, ctx.notebook_id)
            ctx.user_history.append({"question": ctx.question,
                                 "answer": meta_answer})
            return {"trace_id": ctx.trace_id,
                    "answer": meta_answer,
                    "abstained": False, "free_fallback": False,
                    "best_score": 0.0,
                    "citations": meta_citations,
                    "mode": "library-meta",
                    "notebook_id": ctx.notebook_id,
                    "scope": {"type": ctx.scope_type,
                              "notebook_id": ctx.notebook_id},
                    "question": ctx.question,
                    "retrieved": meta_retrieved,
                    "rewritten_question": None,
                    "translated_question": None,
                    "stale_context": ctx.stale_context}
        # §98 (F-01): a meta question that falls through logs
        # its reason instead of failing silently.
        logger.info("trace=%s library-meta fell through: the "
                    "scope holds no documents with opening "
                    "chunks", ctx.trace_id)
    # §96 (P1-5): the empty-library 400 lives AFTER the
    # follow-up rewrite below, not here — with the Documents
    # pill ON an empty library is a free answer, not an error.
    # §95: the free-fallback prompt carries the scoped library
    # inventory (titles only), so a meta question ("what's in
    # my documents") is answered from the real list instead of
    # the model inventing an access refusal. Built only when
    # the pill is ON — the only path that uses it.
    ctx.free_inventory = (_library_inventory(ctx.user, ctx.user_store, ctx.doc_ids)
                      if ctx.req.free_fallback else "")
    # Decision 75: the follow-up history is scoped to the
    # notebook (None = whole library) — a follow-up inside a
    # notebook resolves against that notebook's previous Q/A
    # and never against the library chat.
    ctx.user_history = _history_for(ctx.user, ctx.notebook_id)
    # Rewrite follow-ups BEFORE retrieval, so the relevance gate sees a
    # standalone question. The original question is kept everywhere else.
    ctx.rewritten_question: str | None = None
    ctx.retrieval_question = ctx.question
    if _is_follow_up(ctx.question, ctx.user_history):
        ctx.rewritten_question = _rewrite_follow_up(ctx.question, ctx.user_history,
                                                ctx.user_store,
                                                deadline=ctx.deadline)
        ctx.retrieval_question = ctx.rewritten_question
        logger.info("trace=%s follow-up rewrite: %r -> %r",
                    ctx.trace_id, ctx.question, ctx.rewritten_question)
    # §96 (P1-5): an empty library with the Documents pill ON
    # goes straight to the free answer with an empty inventory
    # — the pill promises general knowledge when the documents
    # do not cover the question, and an empty library covers
    # nothing. Without the pill the 400 stands.
    if ctx.doc_ids is None and len(ctx.user_store) == 0:
        if not ctx.req.free_fallback:
            raise HTTPException(
                status_code=400,
                detail="No documents uploaded yet.")
        free_answer = _free_fallback_answer(ctx.retrieval_question, "",
                                            deadline=ctx.deadline,
                lang=ctx.reply_lang)
        if free_answer is None:
            free_answer = _free_fallback_no_model_text(ctx.question, lang=ctx.reply_lang)
        return {"trace_id": ctx.trace_id,
                "answer": _free_fallback_marker(ctx.question, lang=ctx.reply_lang)
                          + "\n\n" + free_answer,
                "abstained": False, "free_fallback": True,
                "best_score": 0.0,
                "citations": [], "mode": "free-fallback",
                "notebook_id": ctx.notebook_id,
                "scope": {"type": ctx.scope_type,
                          "notebook_id": ctx.notebook_id},
                "retrieved": [],
                "rewritten_question": ctx.rewritten_question,
                "translated_question": None,
                "stale_context": ctx.stale_context}


def _stage_retrieve(ctx):
    """Retrieval, translation retry, abstention / free-fallback branch. Returns a final payload dict or None to continue."""
    with Timer("retrieve", ctx.trace_id):
        ctx.results = retrieve(ctx.user_store, ctx.retrieval_question, top_k=5,
                           doc_ids=ctx.doc_ids)
    ctx.best = ctx.results[0]["combined_score"] if ctx.results else 0.0
    # Decision 66-fix-2: fallback-only query translation — the
    # first retrieval abstained, so the question may be in the
    # other language than the documents. Translate it once and
    # retry retrieval; the translated question is used ONLY for
    # retrieval — generation below still gets retrieval_question
    # (the user's own wording), so the answer comes back in the
    # language the user asked in. A failed translation, or a
    # retry that still abstains, falls through to the honest
    # abstention below. Normal questions pay no extra call.
    ctx.translated_question = None
    if not is_answerable(ctx.results):
        ctx.translated_question = _translate_question(ctx.retrieval_question,
                                                  deadline=ctx.deadline)
        if ctx.translated_question:
            # Decision 66-fix-2b: the model may translate a
            # borrowed compound as two words ("I want a road map")
            # while the document spells it as one ("roadmap") —
            # the split form scores 0.000 and the retry abstains.
            # Try the glued variant too; the unglued translation
            # is tried first, so a glued variant can only add
            # matches, never remove them.
            retry_queries = [ctx.translated_question]
            glued = _glued_query(ctx.translated_question)
            if glued and glued != ctx.translated_question:
                retry_queries.append(glued)
            for retry_question in retry_queries:
                with Timer("retrieve-translated", ctx.trace_id):
                    retry = retrieve(ctx.user_store, retry_question,
                                     top_k=5, doc_ids=ctx.doc_ids)
                if is_answerable(retry):
                    ctx.results = retry
                    ctx.best = ctx.results[0]["combined_score"]
                    logger.info("trace=%s translated retrieval %r -> %r "
                                "(via %r) best=%.3f",
                                ctx.trace_id, ctx.retrieval_question,
                                ctx.translated_question, retry_question, ctx.best)
                    break
    if not is_answerable(ctx.results):
        logger.info("trace=%s abstain best_score=%.3f threshold=%.2f",
                    ctx.trace_id, ctx.best, RELEVANCE_THRESHOLD)
        # §86 (Documents pill): the pill is ON for this message,
        # so the strict-abstention path is replaced — the
        # question is answered FREELY from general knowledge
        # with the marker, never with the abstention sentence.
        # The retrieved chunks ride along (text included) as
        # before, for transparency; the answer itself carries
        # no citations, because no chunk grounds it.
        # §96 (F7, live): a question about the library ITSELF —
        # "what are the key points in my documents?" — is
        # answered from the actual documents in scope (titles +
        # opening chunks, cited), never the generic free
        # fallback and never the abstention. Retrieval abstains
        # on it because no chunk matches "key points in my
        # documents" as content — the question is about the
        # library, not a topic in it.
        if _is_library_meta_question(ctx.retrieval_question):
            meta = _library_meta_answer(ctx.user, ctx.user_store, ctx.question,
                                        ctx.doc_ids)
            if meta is not None:
                meta_answer, meta_citations, meta_retrieved = meta
                ctx.user_history.append({"question": ctx.question,
                                     "answer": meta_answer})
                return {"trace_id": ctx.trace_id,
                        "answer": meta_answer,
                        "abstained": False, "free_fallback": False,
                        "best_score": round(ctx.best, 3),
                        "citations": meta_citations,
                        "mode": "library-meta",
                        "notebook_id": ctx.notebook_id,
                        "scope": {"type": ctx.scope_type,
                                  "notebook_id": ctx.notebook_id},
                        "question": ctx.question,
                        "retrieved": meta_retrieved,
                        "rewritten_question": ctx.rewritten_question,
                        "translated_question": ctx.translated_question,
                    "stale_context": ctx.stale_context}
        if ctx.req.free_fallback:
            free_answer = _free_fallback_answer(
                ctx.retrieval_question, ctx.free_inventory, deadline=ctx.deadline,
                lang=ctx.reply_lang)
            if free_answer is None:
                free_answer = _free_fallback_no_model_text(ctx.question, lang=ctx.reply_lang)
            marker = _free_fallback_marker(ctx.question, lang=ctx.reply_lang)
            return {"trace_id": ctx.trace_id,
                    "answer": marker + "\n\n" + free_answer,
                    "abstained": False, "free_fallback": True,
                    "best_score": round(ctx.best, 3),
                    "citations": [], "mode": "free-fallback",
                    "notebook_id": ctx.notebook_id,
                    "scope": {"type": ctx.scope_type,
                              "notebook_id": ctx.notebook_id},
                    "retrieved": [{"doc_id": r["doc_id"],
                                   "chunk_id": r["chunk_id"],
                                   "score": round(r["combined_score"], 3),
                                   "text": r["text"]} for r in ctx.results],
                    "rewritten_question": ctx.rewritten_question,
                    "translated_question": ctx.translated_question,
                    "stale_context": ctx.stale_context}
        # The chat's free fallback answers from the document: the
        # top retrieved chunks ride along (text included) so the
        # free chat can see the document instead of hitting the
        # same dead end. The RAG section itself still shows only
        # the honest abstention — in the question's language
        # (change 5), not always English.
        return {"trace_id": ctx.trace_id, "answer": _abstention_text(ctx.question, lang=ctx.reply_lang),
                "abstained": True, "free_fallback": False,
                "best_score": round(ctx.best, 3),
                "citations": [], "mode": "abstention",
                "notebook_id": ctx.notebook_id,
                "scope": {"type": ctx.scope_type,
                          "notebook_id": ctx.notebook_id},
                "retrieved": [{"doc_id": r["doc_id"],
                               "chunk_id": r["chunk_id"],
                               "score": round(r["combined_score"], 3),
                               "text": r["text"]} for r in ctx.results],
                "rewritten_question": ctx.rewritten_question,
                "translated_question": ctx.translated_question,
                    "stale_context": ctx.stale_context}


def _stage_generate(ctx):
    """Generation (+ abstention/refusal retries), the honest generation-failed payload, history append, final payload. Always returns the payload."""
    citations = [{"chunk_id": r["chunk_id"], "doc_id": r["doc_id"],
                  "score": round(r["combined_score"], 3)} for r in ctx.results]
    retrieved = [{"doc_id": r["doc_id"],
                  "chunk_id": r["chunk_id"],
                  "score": round(r["combined_score"], 3),
                  "text": r["text"]} for r in ctx.results]
    generation_retried = False
    generation_failed = False
    generation_timed_out = False
    failed_answer: str | None = None
    if llm.available():
        # Generate from the rewritten question, not the ambiguous
        # original: "the second one" on its own led the LLM to
        # answer about sick leave (the document's second leave
        # type) instead of the second part of the previous
        # question (what happens to the rest). The original
        # question is still stored in history and the response.
        # §96 (P1-4/P0-2): generation is bounded by the request
        # deadline and guarded — a provider failure after
        # answerable retrieval used to propagate as a bare 500.
        # Past the deadline there is no time to generate at all:
        # the honest timeout note below answers instead.
        if _deadline_spent(ctx.deadline):
            generation_failed = True
            generation_timed_out = True
            answer = ""
        else:
            try:
                with Timer("generate", ctx.trace_id):
                    _gen_system = SYSTEM_PROMPT + DATA_ONLY_INSTRUCTION
                    # Stage F10: the generation prompt says
                    # "same language as the question" — when
                    # the SESSION language differs from the
                    # question's wording, the session wins
                    # (an Arabic session whose latest question
                    # is English words still gets an Arabic
                    # grounded answer).
                    if (ctx.reply_lang
                            != _question_language(ctx.question)):
                        _gen_system += (
                            "\nAnswer in "
                            + ("Arabic" if ctx.reply_lang == "ar"
                               else "English")
                            + " — the conversation has been in "
                            "that language, even though this "
                            "question may be worded in the other "
                            "language.")
                    _gen_user = _gen_prompt(ctx, ctx.retrieval_question)
                    answer = llm.chat(
                        [{"role": "system", "content": _gen_system},
                         {"role": "user", "content": _gen_user}],
                        timeout_s=_remaining_timeout(ctx.deadline, cap=25.0),
                        max_attempts=1, min_interval=0.0,
                        **ctx.stream_kwargs)
                    # §98 (C2): the Groq TPD estimate for this
                    # call (chars/4 of prompt + reply).
                    _record_llm_tokens_estimate(len(_gen_system)
                                                + len(_gen_user),
                                                len(answer or ""))
                    # Decision 66-fix-2c: the model can abstain on the
                    # cross-lingual generation prompt even though retrieval
                    # found the answer — live, it output the abstention
                    # sentence with the chunk cited, twice, while a
                    # capable model answers the identical prompt grounded.
                    # Retry generation ONCE with the question in the
                    # documents' language (the translated question that
                    # made retrieval answerable), keeping the original
                    # question and an answer-language instruction. The
                    # retry fires only on a model abstention after a
                    # translated retry — normal generation is untouched,
                    # and a second abstention (or a failed call) keeps the
                    # honest abstention. At temperature 0 a same-prompt
                    # retry would abstain again, so the prompt must differ.
                    if (answer.strip() == ABSTENTION_TEXT
                            and ctx.translated_question is not None
                            and not _deadline_spent(ctx.deadline)):
                        try:
                            _retry_user = _gen_prompt(ctx, 
                                _generation_retry_question(
                                    ctx.translated_question, ctx.question,
                                    ctx.reply_lang))
                            retry_answer = llm.chat(
                                [{"role": "system",
                                  "content": _gen_system},
                                 {"role": "user",
                                  "content": _retry_user}],
                                timeout_s=_remaining_timeout(ctx.deadline,
                                                             cap=20.0),
                                max_attempts=1, min_interval=0.0,
                                **ctx.stream_kwargs)
                            _record_llm_tokens_estimate(
                                len(_gen_system) + len(_retry_user),
                                len(retry_answer or ""))
                        except Exception as exc:
                            logger.info("trace=%s generation retry failed: %s",
                                        ctx.trace_id, exc)
                            retry_answer = None
                        if retry_answer and retry_answer.strip() != ABSTENTION_TEXT:
                            answer = retry_answer
                            generation_retried = True
                            logger.info("trace=%s generation retry answered "
                                        "after model abstention", ctx.trace_id)
            except RuntimeError as exc:
                # §96 (P1-4): never a bare 500 — the honest-error
                # payload below answers instead (free fallback
                # when the pill is ON).
                logger.info("trace=%s generation failed: %s",
                            ctx.trace_id, exc)
                generation_failed = True
                generation_timed_out = _deadline_spent(ctx.deadline)
                answer = ""
        # §96 (P1-11): the access-refusal guard also covers the
        # grounded generation answer, not only the free fallback.
        # One retry with the instruction repeated explicitly; a
        # second refusal is an honest declined note, never a
        # refusal passed off as a grounded answer.
        if not generation_failed and _is_access_refusal(answer):
            logger.info("trace=%s generation refused on document "
                        "access; retrying once", ctx.trace_id)
            try:
                _refusal_user = _gen_prompt(ctx, ctx.retrieval_question)
                retry_answer = llm.chat(
                    [{"role": "system",
                      "content": SYSTEM_PROMPT + DATA_ONLY_INSTRUCTION + (
                          "\nAnswer the question from the documents "
                          "above. Do not refuse on the grounds that "
                          "you cannot access the user's documents or "
                          "files.")},
                     {"role": "user", "content": _refusal_user}],
                    timeout_s=_remaining_timeout(ctx.deadline, cap=20.0),
                    max_attempts=1, min_interval=0.0,
                    **ctx.stream_kwargs)
                _record_llm_tokens_estimate(
                    len(SYSTEM_PROMPT) + len(DATA_ONLY_INSTRUCTION)
                    + len(_refusal_user), len(retry_answer or ""))
            except Exception as exc:  # noqa: BLE001 - honest note
                logger.info("trace=%s generation refusal retry "
                            "failed: %s", ctx.trace_id, exc)
                retry_answer = None
            if retry_answer and not _is_access_refusal(retry_answer):
                answer = retry_answer
            else:
                answer = _free_fallback_declined_text(ctx.question, lang=ctx.reply_lang)
                failed_answer = answer
                generation_failed = True
        mode = "llm-grounded"
    else:
        # No API key: extractive fallback, clearly labelled — never invented.
        answer = ctx.results[0]["text"][:800]
        mode = "extractive-fallback (no LLM_API_KEY)"
    if generation_failed:
        # §96 (P1-4): the honest-error payload, same shape as the
        # other returns (answer + abstained + citations + mode +
        # retrieved) — never a bare 500. With the pill ON the
        # free fallback answers instead; without it the note
        # says the generation failed (or timed out).
        if ctx.req.free_fallback:
            free_answer = _free_fallback_answer(
                ctx.retrieval_question, ctx.free_inventory, deadline=ctx.deadline,
                lang=ctx.reply_lang)
            if free_answer is None:
                free_answer = _free_fallback_no_model_text(ctx.question, lang=ctx.reply_lang)
            return {"trace_id": ctx.trace_id,
                    "answer": _free_fallback_marker(ctx.question, lang=ctx.reply_lang)
                              + "\n\n" + free_answer,
                    "abstained": False, "free_fallback": True,
                    "best_score": round(ctx.best, 3),
                    "citations": [], "mode": "free-fallback",
                    "notebook_id": ctx.notebook_id,
                    "scope": {"type": ctx.scope_type,
                              "notebook_id": ctx.notebook_id},
                    "question": ctx.question,
                    "retrieved": retrieved,
                    "rewritten_question": ctx.rewritten_question,
                    "translated_question": ctx.translated_question,
                    "generation_retried": generation_retried,
                    "stale_context": ctx.stale_context}
        return {"trace_id": ctx.trace_id,
                "answer": (failed_answer
                           if failed_answer is not None
                           else _generation_failed_text(
                               ctx.question,
                               timed_out=generation_timed_out,
                               lang=ctx.reply_lang)),
                "abstained": False, "free_fallback": False,
                "best_score": round(ctx.best, 3),
                "citations": citations, "mode": "generation-failed",
                "notebook_id": ctx.notebook_id,
                "scope": {"type": ctx.scope_type,
                          "notebook_id": ctx.notebook_id},
                "question": ctx.question,
                "retrieved": retrieved,
                "rewritten_question": ctx.rewritten_question,
                "translated_question": ctx.translated_question,
                "generation_retried": generation_retried,
                    "stale_context": ctx.stale_context}
    ctx.user_history.append({"question": ctx.question, "answer": answer})
    # A model abstention that survived the retry is still an
    # abstention: the answer is localised like the retrieval
    # one (change 5), and the flag says so — the client used
    # to see abstained False with the English sentinel text
    # here, and only the text-equality fallback caught it.
    # §86: with the Documents pill ON, even a model abstention
    # after answerable retrieval becomes a free answer with
    # the marker — the pill-ON path never returns the
    # abstention sentence from any branch.
    model_abstained = answer.strip() == ABSTENTION_TEXT
    free_fallback_used = False
    if model_abstained and ctx.req.free_fallback:
        free_answer = _free_fallback_answer(
            ctx.retrieval_question, ctx.free_inventory, deadline=ctx.deadline,
                lang=ctx.reply_lang)
        if free_answer is None:
            free_answer = _free_fallback_no_model_text(ctx.question, lang=ctx.reply_lang)
        answer = _free_fallback_marker(ctx.question, lang=ctx.reply_lang) + "\n\n" + free_answer
        model_abstained = False
        free_fallback_used = True
        mode = "free-fallback"
        citations = []
    if model_abstained:
        answer = _abstention_text(ctx.question, lang=ctx.reply_lang)
    return {"trace_id": ctx.trace_id, "answer": answer,
            "abstained": model_abstained,
            "free_fallback": free_fallback_used,
            "best_score": round(ctx.best, 3), "citations": citations, "mode": mode,
            "notebook_id": ctx.notebook_id,
            "scope": {"type": ctx.scope_type, "notebook_id": ctx.notebook_id},
            "question": ctx.question,
            # §96 (P2-1): the grounded return carries the same
            # retrieved list as both abstention branches, so
            # clients render retrieved chunks without
            # special-casing the success path.
            "retrieved": retrieved,
            "rewritten_question": ctx.rewritten_question,
            "translated_question": ctx.translated_question,
            "generation_retried": generation_retried,
                    "stale_context": ctx.stale_context}


async def _ask_impl(req: AskRequest, user: Principal,
                    on_token=None):
    """One /qa/ask turn: retrieval, generation, abstention /
    free-fallback handling — exactly what POST /ask returned
    before, as the same dict. `on_token`, when set, is the
    streaming callback: the final generation llm.chat call(s)
    pass it through (shared_llm.run_chain contract), so the
    caller sees the reply's deltas in order as the model
    generates them. The returned dict stays authoritative —
    a generation retry (abstention / access-refusal) streams
    its own deltas after the first call's, and the `done`
    payload carries the retry's answer. The free-fallback
    path (generation failed) streams nothing: it answers
    from a different call, and its text rides in `done`."""
    ctx = AskContext(req=req, user=user, on_token=on_token)
    _ask_prologue(ctx)
    result = await _stage_scope(ctx)
    if result is not None:
        return result
    result = _stage_prepare(ctx)
    if result is not None:
        return result
    result = _stage_retrieve(ctx)
    if result is not None:
        return result
    return _stage_generate(ctx)
