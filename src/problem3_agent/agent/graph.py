"""LangGraph graph + entry point for the agent package.

Split out of agent.py in Phase 6 (2026-12-10) -- pure move,
no behavior change. See docs/refactor-20261209.md.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.state import CompiledStateGraph

from typing import Callable, TypedDict
from langgraph.graph import END, START, StateGraph
import os
import time
from problem1_rag.logging_config import Timer, logger, new_trace_id
from ..session_docs import (clear_all_session_docs, clear_session_doc,
                           get_session_doc, has_session_doc,
                           retrieve_session_note)
from ..tools import (
    _finish_grading,
    canonical_topic,
    evaluate_answer,
    explain_topic,
    extract_days,
    extract_level,
    extract_topic,
    generate_quiz,
    is_arabic,
    strip_stray_tokens,
    study_plan,
)
from .. import llm
from ..modes import (MODE_MARKERS, deepthink_allowed, normalize_mode,
                    search_allowed)
from .common import _live, _set_live
from .nodes_free import (
    _VOICE_MAX_CHARS,
    _enforce_summary_length,
    _node_free,
    _summary_passage,
    _voice_speakable_excerpt,
)
from .nodes_tutor import (
    _node_clarify,
    _node_explain,
    _node_finalize,
    _node_grade,
    _node_learn_path,
    _node_quiz,
    _node_study_plan,
)
from .repair import (
    _fix_reversed_tech_phrases,
    _fix_wrong_term_phrases,
    _split_thinking,
)
from .router import (
    _node_greet,
    _node_route,
    _node_unknown,
    _route_to_node,
)
from .state import (
    AgentState,
    MAX_STEPS,
    SESSION_TTL_SECONDS,
    _CHECKPOINT_PATH,
    _EXPLAIN_CACHE,
    _ON_PROGRESS,
    _ON_TOKEN,
    _ROUTER_CACHE,
    _SAVER,
    _TMP_CHECKPOINT_PATH,
    _delete_remote_tutor_state,
    _fresh_session,
    _open_saver,
    _restore_tutor_state,
    _restore_tutor_state_with_status,
)



def get_session(session_id: str) -> dict:
    """Read the session (the graph's persisted state) for a session
    id. A session with no checkpoint, or one older than the TTL, is
    returned as a fresh session — it is not created until the first
    graph run. §88: when the local checkpointer is empty, the
    Supabase-saved state is restored instead, so a session
    survives a cold start."""
    from . import _GRAPH
    values = _GRAPH.get_state(
        {"configurable": {"thread_id": session_id}}).values or {}
    # §95: the same newer-wins rule as handle_message — a
    # non-empty local checkpoint can be stale when another
    # instance served a later turn, so the Supabase copy wins
    # when it is newer (its TTL is already enforced inside
    # _restore_tutor_state, which returns None when expired).
    restored = _restore_tutor_state(session_id)
    # §98 (F-05): the version breaks updated_at ties — the
    # persist writes the SAME updated_at to both stores, so a
    # same-turn restore would otherwise lose to the local
    # copy and the next persist would re-try the same version
    # and be refused as stale. A higher restored version wins
    # even when the timestamps tie.
    if restored is not None and ((restored.get("updated_at") or 0)
            > (values.get("updated_at") or 0)
            or (restored.get("_tutor_version") or 0)
            > (values.get("_tutor_version") or 0)):
        session = _fresh_session(session_id)
        session.update(restored)
        return session
    if not values:
        if restored is None:
            return _fresh_session(session_id)
        session = _fresh_session(session_id)
        session.update(restored)
        return session
    updated_at = values.get("updated_at") or 0
    if time.time() - updated_at > SESSION_TTL_SECONDS:
        return _fresh_session(session_id)
    session = _fresh_session(session_id)
    session.update(values)
    return session



def clear_sessions() -> None:
    """Wipe every session: delete all checkpoint threads, drop the
    router cache, and recompile the graph on a fresh saver. Used by
    the test fixture (before and after every test)."""
    global _SAVER, _GRAPH
    _SAVER = _live("_SAVER", _SAVER)
    _checkpoint_path = _live("_CHECKPOINT_PATH", _CHECKPOINT_PATH)
    _tmp_checkpoint_path = _live("_TMP_CHECKPOINT_PATH", _TMP_CHECKPOINT_PATH)
    _ROUTER_CACHE.clear()
    _EXPLAIN_CACHE.clear()
    clear_all_session_docs()
    try:
        _SAVER.conn.close()
    except Exception:  # noqa: BLE001 - the connection may already be closed
        pass
    # §96 (P2-13): _open_saver tries the project path first and
    # falls back to /tmp when it is not writable — so the saver
    # may live on EITHER path, and unlinking only the project
    # one left a stale /tmp checkpoint behind (a wiped session
    # resurrected on the next open). Unlink both, with their
    # WAL sidecars.
    for _path in (_checkpoint_path, _tmp_checkpoint_path):
        try:
            _path.unlink(missing_ok=True)
            for suffix in ("-wal", "-shm"):
                _path.with_name(_path.name + suffix).unlink(
                    missing_ok=True)
        except OSError:
            pass
    _SAVER = _open_saver()
    _set_live("_SAVER", _SAVER)
    _GRAPH = _build_graph()
    _set_live("_GRAPH", _GRAPH)


# Test hook (documented in the README): if a message contains the
# literal token "[force-tool-error]", the selected tool raises, the
# agent retries once, and then returns a graceful error. The token is
# stripped from the user-visible message. It only affects tool calls
# (greetings / clarifications have no tool to fail).
# §96 (P1-13): the hook is GATED behind the environment — an
# unauthenticated caller must not be able to force tool failures
# in production. DOCUMIND_ENABLE_FORCE_ERROR=1 turns it on (the
# test suite opts in per test); off by default. Read per call so
# tests can enable it with monkeypatch.setenv.
FORCE_ERROR_TOKEN = "[force-tool-error]"



def _force_error_enabled() -> bool:
    return os.environ.get("DOCUMIND_ENABLE_FORCE_ERROR", "") == "1"


# §98 (F-01): the library-meta fall-through reasons, logged
# wherever _library_meta_reply returns None — a meta question
# that falls through must leave a trace, never silence.
# §98 (F-12): tool-kind modes (the composer tools: summarize
# / translate) never wear the library/RAG badge — their reply
# is a transformation of supplied text, not a grounded answer.
_TOOL_KIND_MODES = frozenset({"summarize", "translate"})



def _build_graph():
    builder = StateGraph(AgentState)
    builder.add_node("route", _node_route)
    builder.add_node("greet", _node_greet)
    builder.add_node("unknown_reply", _node_unknown)
    builder.add_node("clarify_reply", _node_clarify)
    builder.add_node("do_free", _node_free)
    builder.add_node("do_study_plan", _node_study_plan)
    builder.add_node("do_explain", _node_explain)
    builder.add_node("do_learn_path", _node_learn_path)
    builder.add_node("do_quiz", _node_quiz)
    builder.add_node("do_grade", _node_grade)
    builder.add_node("finalize", _node_finalize)
    builder.add_edge(START, "route")
    builder.add_conditional_edges("route", _route_to_node, {
        "greeting": "greet",
        "unknown": "unknown_reply",
        "clarify": "clarify_reply",
        "free_chat": "do_free",
        "study_plan": "do_study_plan",
        "explain_topic": "do_explain",
        "learn_path": "do_learn_path",
        "generate_quiz": "do_quiz",
        "evaluate_answer": "do_grade",
    })
    for node in ("greet", "unknown_reply", "clarify_reply",
                 "do_free", "do_study_plan", "do_explain",
                 "do_learn_path", "do_quiz", "do_grade"):
        builder.add_edge(node, "finalize")
    builder.add_edge("finalize", END)
    return builder.compile(
        checkpointer=_live("_SAVER", _SAVER))



_GRAPH = _build_graph()



@dataclass
class _TurnContext:
    """Explicit context for handle_message's staged helpers
    (Phase 6).

    The request params (handle_message's own) and the
    live-resolved entry values are set once by handle_message;
    the stages fill the intermediates as the turn progresses.
    Carrying the live values here (instead of each stage
    re-reading the entry) keeps one live-read site, so a test
    patch on agent.<name> still reaches every stage.
    """

    # Request (handle_message's params; `free` is re-derived
    # from the mode by the prologue).
    session_id: str
    message: str
    free: bool
    context: str | None
    context_source: str | None
    memories: str | None
    force_search: bool
    deepthink: bool
    deepthink_effort: str | None
    use_documents: bool
    check_documents: bool
    mode: str | None
    scope: dict | None
    simplify_level: str | None
    library_user_id: str | None
    library_token: str | None
    on_token: Callable[[str], None] | None
    on_progress: Callable[[str], None] | None
    # Live-resolved entry values.
    graph: "CompiledStateGraph"
    saver: "SqliteSaver"
    deadline_var: "ContextVar[float | None]"
    persist_tutor_state: Callable
    repair_foreign_slips: Callable
    # Intermediates, filled by the stages.
    trace_id: str = ""
    clean: str = ""
    chat_mode: str = "free"
    force_error: bool = False
    guard: float | None = None
    config: dict = field(default_factory=dict)
    saved: dict = field(default_factory=dict)
    restored: dict | None = None
    restore_ok: bool = True
    use_restored: bool = False
    final: dict = field(default_factory=dict)
    # §98 (F-03): the turn deadline, kept so the slip repair
    # draws on the SAME 55 s window as the graph turn — a fresh
    # window there let a turn reach ~110 s, over the function
    # cap. None until the invoke stage sets it.
    turn_deadline_s: float | None = None


def _turn_prologue(ctx: _TurnContext) -> dict | None:
    """Prologue + prompt-guard (Phase 6 stage 1).

    Computes the turn's cleaned message, mode and
    guard score, and returns the guard-refusal
    response when the guard blocks — or None to
    continue to the graph. The refusal runs no
    node, writes no history and persists nothing.
    """
    ctx.trace_id = new_trace_id()
    raw = ctx.message or ""
    # §96 (P1-13): the test hook only fires when the env gate is
    # on — otherwise the token is just stripped text.
    ctx.force_error = _force_error_enabled() and FORCE_ERROR_TOKEN in raw
    ctx.clean = raw.replace(FORCE_ERROR_TOKEN, "").strip()
    ctx.chat_mode = normalize_mode(ctx.mode, ctx.free)
    # The tutor is the only mode that does NOT take the free
    # shortcut in the router: `free` is derived from the mode,
    # so a caller cannot ask for tutor + free at once.
    ctx.free = ctx.chat_mode != "tutor"
    # §96 (P2-12): the prompt-guard check lives HERE, before the
    # graph runs, so it covers every mode — the tutor and the
    # prompt modes never reached _node_free's own check. Same
    # fail-open semantics as _node_free: guard_score None
    # (unavailable, or its call failed) never blocks, and the
    # refusal is the same polite text with no mention of the
    # filter. _node_free keeps its own check for direct node
    # callers. A refused turn runs no node, writes no history
    # and persists nothing.
    ctx.guard = llm.guard_score(ctx.clean)
    if ctx.guard is not None and ctx.guard >= llm.PROMPT_GUARD_THRESHOLD:
        ar = is_arabic(ctx.clean)
        reply = ("عذراً، مش قادر أساعد في الطلب ده.") if ar else \
            ("Sorry, I can't help with that request.")
        # §96 (P2-12): the trace records the block, same action
        # and reason as _node_free's own check — a refused turn
        # is visible in the trace, not a silent empty one.
        return {
            "trace_id": ctx.trace_id,
            "session_id": ctx.session_id,
            "intent": "",
            "router": "keyword",
            "tool": "free_chat",
            "mode": "rule-based-fallback",
            "chat_mode": ctx.chat_mode,
            "scope": ctx.scope,
            "reply": reply,
            "message": reply,
            "thinking": None,
            "deepthink_effort": None,
            "deepthink_status": None,
            "deepthink_verified": False,
            "trace": [{"step": 1, "action": "prompt_guard_blocked",
                       "reason": (
                           f"prompt-guard score {ctx.guard:.3f} is at or "
                           f"above the {llm.PROMPT_GUARD_THRESHOLD} "
                           "threshold; refusing without calling any "
                           "model")}],
            "steps": 1,
            "max_steps": MAX_STEPS,
            "data": {"free_chat": {"grounded": False,
                                   "verified": False,
                                   "needs_documents": False}},
            "grounding": {"grounded": False, "source": None,
                          "verified": False,
                          "language": "ar" if ar else "en"},
            **({"voice_excerpt_truncated": False,
                "speakable_chars": len(reply)}
               if ctx.chat_mode == "voice" else {}),
        }
    return None


def _turn_restore(ctx: _TurnContext) -> None:
    """Restore the session state (Phase 6 stage 2).

    Loads the local checkpoint and the Supabase
    row (the source of truth on a stale instance),
    keeps the newer copy, and expires a session
    past SESSION_TTL_SECONDS. Runs inside the
    Timer in handle_message.
    """
    ctx.config = {"configurable": {"thread_id": ctx.session_id}}
    ctx.saved = ctx.graph.get_state(ctx.config).values or {}
    # §96 (P0-1): the local checkpointer is per-instance on
    # Vercel, so a NON-empty local state can still be STALE
    # — a turn served by another instance since this one
    # last ran has a newer quiz in Supabase, and restoring
    # only in tutor/quiz mode (§95) let a FREE turn on a
    # fresh/stale instance persist its empty local state
    # over the newer remote quiz: live data loss. The
    # Supabase row is the source of truth, so it is read on
    # EVERY mode now, and the newer copy (by updated_at)
    # seeds the turn. Fail-open, inside the helper: a
    # failed read keeps the local state — but then the turn
    # must NOT persist (below), because persisting a state
    # that never saw the remote row could clobber it.
    # The restored fields seed the invoke input below, which
    # overwrites the stale local fields for this turn (and
    # the turn's persist then heals the local checkpoint).
    ctx.restored, ctx.restore_ok = \
        _restore_tutor_state_with_status(ctx.session_id)
    # §98 (F-05): the version breaks updated_at ties — the
    # persist writes the SAME updated_at to both stores, so
    # a same-turn restore would otherwise lose to the local
    # copy and the next persist would re-try the same version
    # and be refused as stale. A higher restored version
    # wins even when the timestamps tie.
    ctx.use_restored = (
        ctx.restored is not None
        and ((ctx.restored.get("updated_at") or 0)
             > (ctx.saved.get("updated_at") or 0)
             or (ctx.restored.get("_tutor_version") or 0)
             > (ctx.saved.get("_tutor_version") or 0)))
    if not ctx.use_restored and ctx.saved and time.time() - (
            ctx.saved.get("updated_at") or 0) > SESSION_TTL_SECONDS:
        ctx.saver.delete_thread(ctx.session_id)
        clear_session_doc(ctx.session_id)
        _delete_remote_tutor_state(ctx.session_id)
        ctx.saved = {}


def _turn_invoke(ctx: _TurnContext) -> None:
    """Build the invoke input and run the graph
    (Phase 6 stage 3).

    Sets the per-turn deadline and the streaming
    callbacks on their contextvars for the invoke
    only, and resets them in the finally — a
    leaked deadline or callback would poison
    later turns on this thread. Runs inside the
    Timer in handle_message.
    """
    invoke_input = {
        "session_id": ctx.session_id,
        "message": ctx.clean,
        "force_error": ctx.force_error,
        "free": ctx.free,
        "chat_mode": ctx.chat_mode,
        "scope": ctx.scope,
        "context": ctx.context,
        "context_source": ctx.context_source,
        "memories": ctx.memories,
        "force_search": ctx.force_search,
        "deepthink": ctx.deepthink,
        "deepthink_effort": ctx.deepthink_effort,
        "use_documents": ctx.use_documents,
        "check_documents": ctx.check_documents,
        "simplify_level": ctx.simplify_level,
        # §97 (3a): the signed-in library user for this turn
        # (plain strings — a Principal is not
        # checkpoint-safe); None on an anonymous turn.
        # skip_slip_repair is reset fresh every turn; only
        # the library-meta node sets it True.
        "library_user_id": ctx.library_user_id,
        "library_token": ctx.library_token,
        "skip_slip_repair": False,
        # §perf: the entry prompt-guard outcome, shared
        # with _node_free so a free turn scores the message
        # once, not twice. `guard` is the score the entry
        # guard above already computed (None when the guard
        # was unavailable — fail open, same as before).
        "prompt_guard_score": ctx.guard,
        "prompt_guard_done": True,
        "thinking": None,
        "deepthink_status": None,
        "deepthink_verified": False,
        "trace_id": ctx.trace_id,
        "trace": [],
        "intent": "",
        "topic": "",
        "router": "keyword",
        "tool": None,
        "mode": "rule-based-fallback",
        "reply": "",
        "data": {},
    }
    # §88: the graph input fields below are the transient
    # per-turn values; the restored persistent fields ride
    # along and become this thread's state. §95: seed ONLY
    # when the remote copy won (use_restored) — an older
    # remote must never overwrite a fresher local state.
    if ctx.use_restored:
        invoke_input.update(ctx.restored)
    # §96 (P1-12): one per-turn deadline (55 s) for every
    # LLM JSON call in this turn — router, explain/plan/
    # quiz/grade, verify — so a slow early call cannot
    # leave a later one with no time (see _TURN_DEADLINE).
    # The token is reset in the finally: a leaked deadline
    # would poison later turns on this thread.
    # §98 (F-03): the value is kept in `ctx.turn_deadline_s` so
    # the slip repair below reuses this window instead of
    # starting a fresh 55 s one.
    ctx.turn_deadline_s = time.monotonic() + 55.0
    _deadline_token = ctx.deadline_var.set(ctx.turn_deadline_s)
    # §perf: the streaming callback rides the _ON_TOKEN
    # contextvar for the graph invoke only — never the
    # graph state (a callable there breaks the msgpack
    # checkpointer). Reset in the finally, like the
    # deadline: a leaked callback could fire on a later
    # turn.
    _on_token_token = _ON_TOKEN.set(ctx.on_token)
    _on_progress_token = _ON_PROGRESS.set(ctx.on_progress)
    try:
        ctx.final = ctx.graph.invoke(invoke_input, ctx.config)
    finally:
        ctx.deadline_var.reset(_deadline_token)
        _ON_TOKEN.reset(_on_token_token)
        _ON_PROGRESS.reset(_on_progress_token)


def _turn_persist(ctx: _TurnContext) -> None:
    """Persist the turn to Supabase (Phase 6 stage 4).

    Persist-only-when-winner: skipped when the
    restore read failed, and when the turn's mode
    never touches tutor state, no restore was done
    and the local state was empty.
    """
    # §88: persist the turn's state to Supabase, so the next
    # turn — on whatever instance it lands on — resumes the
    # quiz instead of losing it. Fail-open, inside the helper.
    # §96 (P0-1) persist-only-when-winner: the persist is
    # skipped when the restore read FAILED (the remote row is
    # unknown — persisting a state that never saw it could
    # clobber a newer quiz), and when the turn's mode never
    # touches tutor state, no restore was done, and the local
    # state was empty (a free turn on a fresh instance has
    # nothing to preserve — persisting would only create a
    # row holding that free turn). A free turn that DID
    # restore a newer remote quiz persists it back (seeded
    # above), so the quiz survives the turn.
    if ctx.restore_ok and (ctx.chat_mode in ("tutor", "quiz")
                       or ctx.use_restored or bool(ctx.saved)):
        # §98 (N-14): the turn's verified user id binds the
        # saved row to that user — without it the 403 gate in
        # problem3_agent/app.py has nothing to check against.
        ctx.persist_tutor_state(ctx.session_id, ctx.final, ctx.library_user_id)


def _turn_repair_reply(ctx: _TurnContext) -> tuple[
        str, bool, int | None]:
    """Sanitise + repair the reply (Phase 6 stage 5).

    The single place every reply leaves the agent:
    think-tag sanitise, foreign-slip repair on
    the SAME turn deadline as the graph turn,
    summarize bound, reversed-phrase and
    wrong-term fixes, voice trim. Returns
    (reply, voice_truncated, voice_speakable_chars).
    """
    # Grounding summary for the UI badge: whether this turn's
    # explanation, quiz, or plan came from a verified source note
    # or from the model's knowledge. All four are None when the
    # turn produced none of them (greeting, clarification,
    # grading) — the badge is then hidden. A template plan has
    # no grounded/source keys, so it hides the badge as before.
    # Fix round 4, defence in depth: the final answer is
    # sanitized once here, at the single place every reply
    # leaves the agent — so no node path, not even one that
    # never calls _split_thinking itself, can ever leak a
    # think/section marker to the client. Only the answer is
    # cleaned; the thinking trace the node extracted stays as
    # it was.
    reply = _split_thinking(ctx.final.get("reply", "") or "")[0]
    # Fix round 8: foreign-word slips (a prompt instruction
    # alone is proven insufficient — the reasoning model's
    # thinking says "Ensure no English" and still slips).
    # Detect + one constrained repair call, only when slips are
    # found; the thinking block is never touched. See
    # _repair_foreign_slips.
    # Fix round 10: the repair does NOT run on a DeepThink
    # answer rewritten by the clean default model. The detector
    # flags the words of "You Only Look Once", so the repair
    # would translate the acronym expansion and re-introduce
    # the exact mistranslation the rewrite just fixed ("YOLO
    # (أنت فقط انظر مرة)", live 0e30086). A rewritten answer
    # is already clean; a failed rewrite keeps the draft, and
    # the repair still runs for that case as the backstop.
    # §97 (3a): a deterministic library-meta reply (quoted
    # document titles + excerpts) skips the slip repair too —
    # the repair would "fix" real titles into translations.
    # final carries the node's flag (reset fresh every turn in
    # invoke_input, so a stale True can never leak across).
    if not ctx.final.get("deepthink_rewritten") and not ctx.final.get(
            "skip_slip_repair"):
        # §98 (F-03): the repair draws on the SAME turn
        # deadline as the graph turn above — NOT a fresh 55 s
        # window (the graph turn already spent its own, so a
        # fresh window let a turn reach ~110 s, over the
        # function cap). Past the deadline _llm_json raises
        # _TurnTimeoutError and _repair_foreign_slips keeps the
        # best text, so the reply is never lost to the budget.
        if ctx.turn_deadline_s is not None:
            _repair_token = ctx.deadline_var.set(ctx.turn_deadline_s)
            try:
                reply = ctx.repair_foreign_slips(reply, ctx.clean)
            finally:
                ctx.deadline_var.reset(_repair_token)
        else:
            reply = ctx.repair_foreign_slips(reply, ctx.clean)
    # §91: the summarize bound, applied once more at the single
    # place every reply leaves the agent — the repair above can
    # only shrink a reply, but a reply that never passed through
    # _node_free's enforcement still cannot leak a long summary.
    # Idempotent: a reply already within budget is unchanged.
    if ctx.chat_mode == "summarize":
        reply = _enforce_summary_length(
            reply, _summary_passage(ctx.clean, ctx.context))
    # §91: reversed parentheticals (see _fix_reversed_tech_phrases)
    # are fixed on EVERY reply here — the repair above skips
    # DeepThink-rewritten answers, and the rewrite prompt alone
    # does not reliably fix them, so a rewritten answer could
    # still carry "تعلم الآلة (ال التعلم)". The fix only fires
    # on reversed order, so legitimate parentheticals are never
    # touched, and it is idempotent.
    reply = _fix_reversed_tech_phrases(reply)
    # §103: wrong Arabic renderings of technical terms (the
    # "المقاييس" / swapped-gloss failures) — fixed on EVERY
    # reply here, like the reversed phrases above. The fixer
    # only fires on a gloss anchored to its English term, so
    # legitimate renderings are never touched; idempotent.
    reply = _fix_wrong_term_phrases(reply)
    # §93: the voice bound, applied once more at the single
    # place every reply leaves the agent — the slip repair
    # above can only shrink a reply, but a reply that never
    # passed through _node_free's trim still cannot leak a
    # long voice answer. Idempotent: a reply already within
    # budget is unchanged, and an empty excerpt leaves it
    # as-is.
    # §96 (P2-10): the voice fields for the response — whether
    # the returned reply is a truncated excerpt of a longer
    # answer, and how many of its characters are speakable.
    # Captured HERE, at the trim, because after the trim the
    # original length is gone.
    voice_truncated = False
    if ctx.chat_mode == "voice" and len(reply) > _VOICE_MAX_CHARS:
        excerpt, _trimmed = _voice_speakable_excerpt(
            reply, _VOICE_MAX_CHARS)
        if excerpt:
            reply = excerpt
            voice_truncated = bool(_trimmed)
    if ctx.chat_mode == "voice" and not voice_truncated:
        # The node may already have trimmed (its own
        # "voice_trimmed" trace step) before the reply reached
        # here — that is a truncation too. Best-effort: the
        # trace caps at MAX_STEPS, so a dropped step is missed.
        voice_truncated = any(
            isinstance(step, dict)
            and step.get("action") == "voice_trimmed"
            for step in (ctx.final.get("trace") or []))
    voice_speakable_chars = None
    if ctx.chat_mode == "voice":
        voice_speakable_chars = len(
            _voice_speakable_excerpt(reply, _VOICE_MAX_CHARS)[0])
    return reply, voice_truncated, voice_speakable_chars


def _turn_response(ctx: _TurnContext, reply: str,
                   voice_truncated: bool,
                   voice_speakable_chars: int | None) -> dict:
    """Assemble the response dict (Phase 6 stage 6).

    Grounding badge, tool-kind override, notebook
    history share, Groq token estimate, and the
    return dict itself.
    """
    data = ctx.final.get("data", {}) or {}
    src = data.get("explanation") or data.get("quiz") \
        or data.get("plan") or data.get("free_chat") or {}
    grounding = {
        "grounded": src.get("grounded"),
        "source": src.get("source"),
        "verified": src.get("verified"),
        "language": "ar" if is_arabic(reply) else "en",
    }
    # §98 (F-12): a tool-kind reply (summarize / translate)
    # must never wear the library/RAG badge — it is a
    # transformation of supplied text, not a grounded answer,
    # even when it was given an attached document as context
    # (that context made free_data grounded True, which the
    # client then badged as RAG in a documents thread).
    if ctx.chat_mode in _TOOL_KIND_MODES:
        grounding = {"grounded": False, "source": None,
                     "verified": False,
                     "language": grounding["language"]}
        free_chat = data.get("free_chat")
        if isinstance(free_chat, dict):
            free_chat["grounded"] = False
            free_chat["source"] = None
            free_chat["verified"] = False
    # §98 (F-02): share this turn with the /qa/ask history for
    # the same notebook, so a follow-up asked there ("summarise
    # this notebook's source in 5 points") resolves against
    # what the agent just answered instead of starting from an
    # empty history and saying "not found". Best-effort and
    # capped: the agent's own checkpointer history is
    # untouched, and a failure here never fails the turn.
    if (isinstance(ctx.scope, dict)
            and (ctx.scope.get("type") or "").strip().lower()
            == "notebook"
            and (ctx.scope.get("notebook_id") or "").strip()
            and ctx.library_user_id and reply.strip()):
        try:
            from problem1_rag.app import _notebook_histories
            key = (ctx.library_user_id,
                   (ctx.scope.get("notebook_id") or "").strip())
            entries = _notebook_histories.setdefault(key, [])
            entries.append({"question": ctx.clean, "answer": reply})
            del entries[:-10]
        except Exception:  # noqa: BLE001 - history share is best-effort
            pass
    # §98 (C2): the Groq TPD estimate for this turn (chars/4
    # of the message + reply) — model answers only, never
    # rule-based fallbacks.
    if ctx.final.get("mode") in ("llm", "free"):
        try:
            from problem1_rag.quota_state import (
                record_llm_tokens_estimate)
            record_llm_tokens_estimate(len(ctx.clean), len(reply))
        except Exception:  # noqa: BLE001 - accounting never breaks chat
            pass

    return {
        "trace_id": ctx.trace_id,
        "session_id": ctx.session_id,
        "intent": ctx.final.get("intent", ""),
        "router": ctx.final.get("router", "keyword"),
        "tool": ctx.final.get("tool"),
        "mode": ctx.final.get("mode", "rule-based-fallback"),
        "chat_mode": ctx.chat_mode,
        "scope": ctx.scope,
        "reply": reply,
        "message": reply,
        "thinking": ctx.final.get("thinking"),
        "deepthink_effort": ctx.final.get("deepthink_effort"),
        # §98 (F-10): True when this turn's tutor-state restore
        # read failed and the turn ran on possibly-stale local
        # state (fail-open) — the client renders the staleness
        # note from this field.
        "stale_context": not ctx.restore_ok,
        # §91: whether DeepThink actually ran and whether Ultra's
        # verification accepted — the client badges them, and the
        # honest-failure note is already in the reply text.
        "deepthink_status": ctx.final.get("deepthink_status"),
        "deepthink_verified": ctx.final.get("deepthink_verified", False),
        "trace": ctx.final.get("trace", []),
        "steps": len(ctx.final.get("trace", [])),
        "max_steps": MAX_STEPS,
        "data": data,
        "grounding": grounding,
        # §96 (P2-10): voice mode only — whether the reply is a
        # truncated excerpt of a longer answer, and how many of
        # its characters are speakable (0 when no sentence fits
        # the budget). Other modes carry neither key.
        **({"voice_excerpt_truncated": voice_truncated,
            "speakable_chars": voice_speakable_chars}
           if ctx.chat_mode == "voice" else {}),
    }



def handle_message(session_id: str, message: str, free: bool = False,
                   context: str | None = None,
                   context_source: str | None = None,
                   memories: str | None = None,
                   force_search: bool = False,
                   deepthink: bool = False,
                   deepthink_effort: str | None = None,
                   use_documents: bool = False,
                   check_documents: bool = False,
                   mode: str | None = None,
                   scope: dict | None = None,
                   simplify_level: str | None = None,
                   library_user_id: str | None = None,
                   library_token: str | None = None,
                   on_token: Callable[[str], None] | None = None,
                   on_progress: Callable[[str], None] | None = None) -> dict:
    """One agent turn: run the graph for this session (thread id =
    session id). The checkpointer loads the session's saved state,
    the route node decides the intent, the action node runs the
    tool, finalize appends the turn to history — and the
    checkpointer saves it all. An expired session (no turn for
    SESSION_TTL_SECONDS) is deleted first, so the turn starts
    fresh.

    `on_token` (§perf, the stream worker's SSE endpoint): a
    callback the final reply-generation chat() call invokes per
    generated token, so the client can render the reply as it
    streams. It rides the _ON_TOKEN contextvar for the graph
    invoke only — never the graph state (a callable in the
    state breaks the msgpack checkpointer) — and _node_free
    forwards it to that one chat() call, never to guard /
    classify / quiz / repair calls. None (the default) is a
    normal non-streaming turn: nothing extra is passed anywhere.

    `on_progress` (§106 F-106-1): same ride, same lifetime — a
    callback the nodes invoke at the start of a long silent
    phase (search / explain / quiz / plan / reason / grade),
    so the SSE endpoint can forward a `progress` event and the
    client can show an honest stage label instead of a dead
    "يكتب…" wait. Display only; a `progress` event never
    carries answer text and is superseded by the first token.

    Unified modes: `mode` is the chat mode for THIS message (see
    modes.py); without it the legacy `free` flag decides (free
    chat vs tutor). The mode is a property of the message, not
    of the conversation: one session/thread serves every mode,
    switching modes never starts a new session, and the tutor
    and the quiz share this session's checkpoint, so switching
    away from a tutor/quiz conversation and back resumes it.
    `simplify_level` rides with a simplify-mode message only
    (very_simple / simple / medium, default simple — the app
    layer validates it). The response carries `chat_mode` (the
    mode actually used for this message, for the client badge)
    alongside `mode` (unchanged: the tool mode, "llm" /
    "rule-based-fallback" / "free"), plus the `scope` echo. The
    session's stored mode (chat_sessions.mode, decision 84) is
    the LATEST mode used in it — the client upserts it with
    each message; the server never splits a session by mode."""
    from . import (
        _GRAPH,
        _SAVER,
        _TURN_DEADLINE,
        _persist_tutor_state,
        _repair_foreign_slips,
    )

    ctx = _TurnContext(
        session_id=session_id, message=message, free=free,
        context=context, context_source=context_source,
        memories=memories, force_search=force_search,
        deepthink=deepthink, deepthink_effort=deepthink_effort,
        use_documents=use_documents, check_documents=check_documents,
        mode=mode, scope=scope, simplify_level=simplify_level,
        library_user_id=library_user_id, library_token=library_token,
        on_token=on_token, on_progress=on_progress,
        graph=_GRAPH, saver=_SAVER, deadline_var=_TURN_DEADLINE,
        persist_tutor_state=_persist_tutor_state,
        repair_foreign_slips=_repair_foreign_slips,
    )
    refusal = _turn_prologue(ctx)
    if refusal is not None:
        return refusal
    with Timer("agent", ctx.trace_id):
        _turn_restore(ctx)
        _turn_invoke(ctx)
    _turn_persist(ctx)
    reply, voice_truncated, voice_speakable_chars = _turn_repair_reply(ctx)
    return _turn_response(ctx, reply, voice_truncated,
                          voice_speakable_chars)
