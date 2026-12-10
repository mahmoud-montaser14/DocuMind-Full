"""Shared module-level state for the agent package.

Split out of agent.py in Phase 6 (2026-12-10) -- pure move,
no behavior change. See docs/refactor-20261209.md.
"""

from __future__ import annotations

from typing import Callable, TypedDict
from pathlib import Path
from langgraph.checkpoint.sqlite import SqliteSaver
import contextvars
import sqlite3
import tempfile
import time
from problem1_rag.logging_config import Timer, logger, new_trace_id
from .. import tutor_store
from .common import _live


MAX_STEPS = 7

MAX_HISTORY = 10

# A session with no turn for a day is treated as expired: the next
# message starts a fresh session (the old checkpoint is deleted).
SESSION_TTL_SECONDS = 24 * 3600


# Exact-match cache for LLM routing decisions, keyed by
# (message, last topic, quiz active, quiz topic): the router's
# answer depends only on those, so a repeated message in the same
# context costs no LLM call. In-memory only, capped at 200 entries
# (oldest dropped); a cache miss is never an error, it just calls
# the LLM. Cleared with the sessions.
_ROUTER_CACHE: dict = {}

_ROUTER_CACHE_MAX = 200


# Exact-match cache for verified LLM explanations, keyed by
# (canonical topic, note key, doc_id, reply language): a repeated
# explanation for a common topic costs no LLM call. Only grounded
# explanations that passed post-generation verification are cached
# — an unverified or ungrounded explanation is generated fresh
# each time. In-memory only, capped at 50 entries (oldest
# dropped); a cache miss is never an error, it just calls the
# LLM. Cleared with the sessions.
_EXPLAIN_CACHE: dict = {}

_EXPLAIN_CACHE_MAX = 50


# --- LangGraph state and checkpointer --------------------------------
# The graph's state IS the session: the persistent fields below are
# saved by the SQLite checkpointer after every turn (keyed by the
# session id as the thread id); the transient per-turn fields are
# supplied fresh on every invoke and overwritten by the nodes.
# The connection is opened with check_same_thread=False because the
# ASGI server may call from different threads; turns are sequential
# per session in practice (one student, one conversation at a time).

# NOTE (Phase 6): this module lives in agent/, one level
# below the old agent.py -- .parent.parent restores the
# original problem3_agent/sessions/ location.
_CHECKPOINT_PATH = (Path(__file__).resolve().parent.parent
                    / "sessions" / "checkpoints.db")

# Fallback for read-only filesystems (e.g. Vercel serverless, where
# only /tmp is writable): sessions there are per-container and do not
# survive cold starts, but the app starts and the tutor works.


class AgentState(TypedDict, total=False):
    # Persistent (checkpointer-saved).
    session_id: str
    history: list
    current_plan: dict | None
    current_quiz: dict | None
    last_tool: str | None
    last_topic: str | None
    pending_clarification: dict | None
    updated_at: float
    # §103: the zero-to-hero path state (topic, stages,
    # current). Persistent, declared here for the same reason
    # as _tutor_version: an undeclared key is dropped from the
    # graph input AND from the node's updates, so the path
    # would restart on every turn.
    learn_path: dict | None
    # §98 (F-05): the monotonic version counter for the
    # tutor-state compare-and-swap. Persistent, declared here
    # for the same reason as check_documents: an undeclared
    # key is dropped from the graph input AND from the node's
    # updates, so the restored version would never survive a
    # turn and the next persist would re-try the same version
    # and be refused as stale.
    _tutor_version: int
    # Transient (supplied fresh each turn).
    message: str
    force_error: bool
    free: bool
    # Unified modes (server P3 build): the chat mode for this
    # turn ("free", "tutor", "quiz", "socratic", ... — see
    # modes.py), supplied fresh each turn by POST /agent/chat.
    # The tutor router and the free node branch on it; the
    # checkpointer persists the tutor/quiz state (history,
    # current_plan, current_quiz) across a switch-away and
    # switch-back, because those live under the same session_id.
    chat_mode: str
    # Documents-mode scope ({type: "library"} or {type:
    # "notebook", notebook_id}), supplied fresh each turn. The
    # server only echoes it back — the library search itself
    # runs through /qa/ask on the client.
    scope: dict | None
    # Optional document context for the free chat (the unified
    # chat's fallback after a RAG abstention on an attached
    # document): the document text the free answer is grounded in,
    # and its display source (a file name). Absent on the tutor.
    context: str | None
    context_source: str | None
    # Decision 74: the user's saved memories, as one pre-formatted
    # "- fact" string, supplied fresh each turn by the browser
    # (which fetches them from /memory). Read ONLY by _node_free
    # — the tutor never sees them, by design.
    memories: str | None
    # Decision 74-memory-UI, item B: per-request composer pills.
    # force_search adds a web search for this message; deepthink
    # routes this message through the reasoning model. Both are
    # transient, supplied fresh each turn; the global defaults
    # never change.
    force_search: bool
    deepthink: bool
    # §86: DeepThink effort (low / medium / high / ultra) — the
    # reasoning depth for THIS message, supplied fresh each turn
    # like chat_mode. Declared here for the same reason as
    # check_documents: an undeclared key is dropped from the
    # graph input and the node would always see the default.
    # None means "not sent" — the node normalises it to high.
    deepthink_effort: str | None
    # §86 (Documents pill): per-message, transient, supplied
    # fresh each turn — this message is answered documents-first
    # (the free node returns needs_documents and the caller runs
    # /qa/ask with a free fallback). Declared here for the same
    # reason as check_documents: an undeclared key is dropped
    # from the graph input and the node would always see False.
    use_documents: bool
    # Decision 81: check_documents asks the free-chat router
    # whether the message is about the user's documents. Also
    # transient, supplied fresh each turn. (Without this field
    # LangGraph drops the value from the graph input, so the
    # router never sees it, needs_documents is always False, and
    # no document question ever reaches the library — the client
    # change alone cannot work.)
    check_documents: bool
    # Change 7: simplify mode's per-message level
    # (very_simple / simple / medium, default simple),
    # supplied fresh each turn. Declared here for the same
    # reason as check_documents: an undeclared key is dropped
    # from the graph input and the node would always see the
    # default.
    simplify_level: str | None
    # Decision 74-memory-UI, thinking trace: the reasoning for
    # this turn (DeepThink only), surfaced to the UI in a
    # collapsible block; None otherwise.
    thinking: str | None
    # §97 (3a): the signed-in library user for this turn, as
    # plain strings (a Principal object is not checkpoint-safe):
    # the agent's free node answers a library-meta question
    # from the real library only when these are set — they come
    # from the request's Bearer token, resolved in
    # problem3_agent/app.py. Transient, supplied fresh each
    # turn; None on an anonymous turn. Declared here so
    # LangGraph keeps the values (an undeclared key is dropped
    # from the graph input, decision 81).
    library_user_id: str | None
    library_token: str | None
    # §perf: the entry prompt-guard result, shared with _node_free
    # so a free turn scores the message once, not twice (the
    # entry guard in handle_message already ran it before the
    # graph). prompt_guard_done True means the score below is
    # this turn's entry-guard outcome; a direct node call
    # leaves both unset and _node_free runs its own check.
    # Both are plain JSON values, so the checkpointer stores
    # them like any other transient field.
    prompt_guard_score: float | None
    prompt_guard_done: bool
    # §97 (3a): True when this turn's reply is a deterministic
    # answer built from quoted document text (the library-meta
    # answer) — handle_message skips the foreign-slip repair
    # for it, or the repair would "fix" real document titles
    # into translations. Set fresh (False) in invoke_input
    # every turn; only the meta node sets it True.
    skip_slip_repair: bool
    # Fix round 10: True when this turn's DeepThink reply was
    # rewritten by the clean default model (see
    # _rewrite_deepthink_answer). handle_message reads it to
    # skip the boundary repair for rewritten answers — the
    # repair would re-introduce the mistranslation the rewrite
    # just fixed (the detector flags "You Only Look Once").
    # Declared here so LangGraph keeps the value (an undeclared
    # key is dropped, decision 81).
    deepthink_rewritten: bool
    # §91: whether DeepThink actually ran this turn ("ok",
    # "reasoning_failed", "no_thinking") — None when DeepThink
    # was not requested — and whether Ultra's verification pass
    # accepted. handle_message surfaces both to the client.
    # Declared here for the same reason as deepthink_rewritten:
    # without the declaration LangGraph drops the keys from the
    # node's updates and the response always reads None/False
    # (found by the §91 tests: the node computed "ok" and the
    # client still saw None).
    deepthink_status: str | None
    deepthink_verified: bool
    trace_id: str
    trace: list
    intent: str
    topic: str
    router: str
    tool: str | None
    mode: str
    reply: str
    data: dict



def _fresh_session(session_id: str) -> dict:
    return {
        "session_id": session_id,
        "history": [],
        "current_plan": None,
        "current_quiz": None,
        "last_tool": None,
        "last_topic": None,
        "pending_clarification": None,
    }



_TMP_CHECKPOINT_PATH = (
    Path(tempfile.gettempdir()) / "documind-sessions" / "checkpoints.db"
)



def _open_saver() -> SqliteSaver:
    """Open the checkpointer, falling back to /tmp when the project
    directory is not writable (serverless / read-only filesystems)."""
    last_exc: Exception | None = None
    _checkpoint_path = _live("_CHECKPOINT_PATH", _CHECKPOINT_PATH)
    _tmp_checkpoint_path = _live("_TMP_CHECKPOINT_PATH", _TMP_CHECKPOINT_PATH)
    for path in (_checkpoint_path, _tmp_checkpoint_path):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(path), check_same_thread=False)
            saver = SqliteSaver(conn)
            saver.setup()
            return saver
        except (OSError, sqlite3.OperationalError) as exc:
            # Read-only dir/file, or a parent that cannot be created:
            # fall back to the writable temp location.
            logger.warning("Cannot open session DB at %s (%s); "
                           "trying fallback location", path, exc)
            last_exc = exc
    raise RuntimeError(
        f"Could not open the session database at {_checkpoint_path} "
        f"or {_tmp_checkpoint_path}: {last_exc}"
    )



_SAVER = _open_saver()



# --- Supabase tutor-state persistence (§88) -----------------------
# The checkpointer above is per-container on Vercel (/tmp), so a
# quiz started on one instance is gone on the next — live, a bare
# "a" answer came back "There is no active quiz right now" and
# quiz mode asked for a topic it already had. The persistent
# fields below are ALSO saved to Supabase (tutor_store.py,
# table tutor_sessions) after every turn, and restored when the
# local checkpointer is empty. Every helper fails OPEN: a
# persistence failure is logged, never raised — the local
# checkpointer still holds this instance's state, and a failed
# restore just starts a fresh session.
_PERSISTENT_SESSION_FIELDS = (
    "history", "current_plan", "current_quiz", "last_tool",
    "last_topic", "pending_clarification", "updated_at",
    # §103: the zero-to-hero path state (topic, stages,
    # current) — it must round-trip, or the path would
    # restart on every cold start.
    "learn_path",
    # §98 (F-05): the monotonic version counter — it must
    # round-trip through the local checkpointer and the
    # restore filter, or the next persist would re-try the
    # same version and be refused as stale.
    "_tutor_version")



def _restore_tutor_state_with_status(
        session_id: str) -> tuple[dict | None, bool]:
    """(state, read_ok) — the Supabase-saved persistent state
    for this session, plus whether the read succeeded.
    read_ok is False ONLY when the store is enabled and the
    read itself raised: then the caller cannot tell what the
    remote row holds, and must NOT persist over it (see
    handle_message). A missing or expired row is a successful
    read of nothing (read_ok True, state None) — as is a
    disabled store, whose persist is a no-op anyway."""
    if not tutor_store.enabled():
        return None, True
    try:
        row = tutor_store.get_tutor_session(session_id)
    except Exception as exc:  # noqa: BLE001 - fail open
        logger.info("tutor state restore failed (fail-open): %s", exc)
        try:
            from problem1_rag.failopen import note_failopen
            note_failopen("tutor_restore")
        except Exception:  # noqa: BLE001 - counting never breaks chat
            pass
        return None, False
    if row is None:
        return None, True
    state = row.get("state") or {}
    updated_at = state.get("updated_at") or 0
    if time.time() - updated_at > SESSION_TTL_SECONDS:
        return None, True  # expired: the caller starts fresh
    restored = {k: state[k] for k in _PERSISTENT_SESSION_FIELDS
                if k in state}
    if restored:
        logger.info("tutor state restored from Supabase for "
                    "session %s (quiz active: %s)",
                    session_id,
                    bool((restored.get("current_quiz") or {}).get(
                        "questions")))
    return (restored or None), True



def _restore_tutor_state(session_id: str) -> dict | None:
    """The Supabase-saved persistent state for this session, or
    None when Supabase is unconfigured, the session was never
    saved, the saved state expired, or the read failed."""
    return _restore_tutor_state_with_status(session_id)[0]



def _persist_tutor_state(session_id: str, final: dict,
                         library_user_id: str | None = None) -> None:
    """Save this turn's persistent tutor state to Supabase.
    Fail-open: a persistence failure is logged, never raised.
    §98 (N-14): the turn's verified user id rides along as
    `user_id`, so the saved row is bound to that user (the
    403 gate in problem3_agent/app.py then refuses the
    session to anyone else). Anonymous turns pass None and
    stay unowned, as before."""
    if not tutor_store.enabled():
        return
    state = {k: final.get(k) for k in _PERSISTENT_SESSION_FIELDS}
    state["updated_at"] = final.get("updated_at") or time.time()
    # §98 (F-05): the turn's base version + 1 — the store
    # refuses the write when another instance already saved a
    # newer version (fail-open: the turn still completes, and
    # the next turn restores the newer row instead).
    version = (final.get("_tutor_version") or 0) + 1
    try:
        tutor_store.save_tutor_session(session_id, state,
                                       user_id=library_user_id,
                                       version=version)
        final["_tutor_version"] = version
    except Exception as exc:  # noqa: BLE001 - fail open
        logger.info("tutor state persist failed (fail-open): %s", exc)
        try:
            from problem1_rag.failopen import note_failopen
            note_failopen("tutor_persist")
        except Exception:  # noqa: BLE001 - counting never breaks chat
            pass



def _delete_remote_tutor_state(session_id: str) -> None:
    """Delete the Supabase-saved state (TTL expiry cleanup).
    Fail-open, like the rest of this section."""
    if not tutor_store.enabled():
        return
    try:
        tutor_store.delete_tutor_session(session_id)
    except Exception as exc:  # noqa: BLE001 - fail open
        logger.info("tutor state delete failed (fail-open): %s", exc)



# §96 (P1-12): the per-turn deadline, set by handle_message
# (55 s from turn entry) and read by _llm_json: every JSON
# §perf: the streaming callback for this turn (handle_message's
# `on_token`), carried in a contextvar like _TURN_DEADLINE —
# NOT in the graph state. A callable in the state breaks the
# checkpointer: this langgraph's SqliteSaver serialises state
# with msgpack, and a closure raises "TypeError: Type is not
# msgpack serializable: function" on the first checkpoint
# write (probed 2026-12-08). The contextvar is set for the
# _GRAPH.invoke call only and reset right after, so a leaked
# callback can never fire on a later turn. _node_free reads it
# for its final reply-generation chat() call only — never for
# guard / classify / quiz / repair calls.
_ON_TOKEN: contextvars.ContextVar[Callable[[str], None] | None] = \
    contextvars.ContextVar("documind_on_token", default=None)

# §106 (F-106-1): the progress callback rides the same way as
# _ON_TOKEN — a contextvar set for the _GRAPH.invoke call only,
# never the graph state (a callable in state breaks the msgpack
# checkpointer). Nodes call _emit_progress("<stage>") at the start
# of a long silent phase (search / explain / quiz / plan / reason /
# grade); the SSE endpoint forwards each call as a `progress`
# event so the client can replace the dead "يكتب…" wait with an
# honest stage label. A stage is a fixed key, never user text.
_ON_PROGRESS: contextvars.ContextVar[Callable[[str], None] | None] = \
    contextvars.ContextVar("documind_on_progress", default=None)



# call in the turn draws on the same clock, so a slow router
# call cannot leave the quiz generation with no time. None
# outside a turn (direct node calls, tests) — then the plain
# per-call defaults apply.
_TURN_DEADLINE: contextvars.ContextVar[float | None] = \
    contextvars.ContextVar("documind_turn_deadline", default=None)
