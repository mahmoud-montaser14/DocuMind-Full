"""Agent for Problem 3 — router + tools + session state, built on
LangGraph.

Routing decisions are made by deterministic rules (keywords /
regex) FIRST. The LLM only routes when the rules cannot decide the
intent: `unknown`, or `clarify` where the rules found a topic but
no intent. One constrained call, temperature 0, JSON with intent +
topic, one retry, keyword result kept on any failure. The LLM never
decides what the agent does next when the rules already know — it
only covers the paraphrases the rules cannot see ("I keep mixing up
mitosis and meiosis, can you sort me out?" has no explain keyword
and no known topic; "Could you go over gravity?" has a topic but no
intent keyword).

The workflow is a real LangGraph graph: a `route` node (rules +
LLM router), conditional edges on the intent to one node per action
(greeting / unknown / clarify / study plan / explain / quiz /
grade), and a `finalize` node that appends the turn to history.
Session state lives in the graph's state and is persisted by a
SQLite checkpointer (SqliteSaver), so a session survives a server
restart; sessions older than SESSION_TTL_SECONDS are treated as
expired. The in-memory dict store is gone. §88: the SQLite file
lives in /tmp on Vercel, so it is per-container — a quiz started
on one instance is gone on the next. The persistent fields are
therefore ALSO saved to Supabase (tutor_store.py, table
tutor_sessions) after every turn and restored when the local
checkpointer is empty, so a quiz survives a cold start.

Every response carries a "trace" list of steps, each with the action
taken and the reason it was selected, so the evaluation can show why
each action was chosen. MAX_STEPS = 7 caps the work per request —
raised from 6 in the final test phase: the §105.3 search race added
a real seventh step to the fallback-search flow (search_raced), and
with the cap at 6 the language-retry outcome step was silently
dropped by the guard, so the retry ran but the trace never said so.
The cap must fit the steps the code actually emits, or outcome
steps vanish without a sound.
The response also carries a "router" field: "keyword" when the
deterministic rules decided, "llm" when the LLM router decided.
"""
from __future__ import annotations

import contextvars
import inspect
import json
import os
import re
import sqlite3
import tempfile
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from . import llm
from . import tutor_store
from .free_router import route_free_chat, select_memories
from .logging_config import Timer, logger, new_trace_id
from .modes import (MODE_MARKERS, deepthink_allowed, normalize_mode,
                    search_allowed)
from .retrieval import retrieve_note
from .search import (SNIPPET_ONLY_PROVIDERS, fallback_search,
                     fetch_page_text, format_results, gemini_config,
                     gemini_grounded_answer,
                     gemini_grounding_should_prefer_fallback, today_str)
from .session_docs import (clear_all_session_docs, clear_session_doc,
                           get_session_doc, has_session_doc,
                           retrieve_session_note)
from .tools import (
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

_CHECKPOINT_PATH = Path(__file__).resolve().parent / "sessions" / "checkpoints.db"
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
    for path in (_CHECKPOINT_PATH, _TMP_CHECKPOINT_PATH):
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
        f"Could not open the session database at {_CHECKPOINT_PATH} "
        f"or {_TMP_CHECKPOINT_PATH}: {last_exc}"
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


def get_session(session_id: str) -> dict:
    """Read the session (the graph's persisted state) for a session
    id. A session with no checkpoint, or one older than the TTL, is
    returned as a fresh session — it is not created until the first
    graph run. §88: when the local checkpointer is empty, the
    Supabase-saved state is restored instead, so a session
    survives a cold start."""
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
    for _path in (_CHECKPOINT_PATH, _TMP_CHECKPOINT_PATH):
        try:
            _path.unlink(missing_ok=True)
            for suffix in ("-wal", "-shm"):
                _path.with_name(_path.name + suffix).unlink(
                    missing_ok=True)
        except OSError:
            pass
    _SAVER = _open_saver()
    _GRAPH = _build_graph()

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

_GREETINGS = {"hi", "hello", "hey", "good morning", "good afternoon",
              "good evening", "salam", "hiya", "yo",
              "مرحبا", "مرحباً", "أهلا", "اهلا", "هلا", "السلام عليكم",
              "سلام", "أهلاً", "اهلاً"}
_AR_GREETING_RE = re.compile(
    r"^(مرحبا|مرحباً|أهلا|اهلا|أهلاً|اهلاً|هلا|سلام|السلام عليكم)"
    r"(?:\s|[،,.!?]|$)")
_QUIZ_WORDS = ("quiz", "test me", "test myself", "test my",
               "mcq", "multiple choice", "practice questions",
               "practice on", "give me questions",
               "ask me questions",
               "اختبرني", "امتحنني", "اختبر", "امتحن", "أسئلة",
               "اسئلة", "اختبار", "امتحان", "اسألني", "اسئلني",
               "سؤال وجواب", "كويز")
# §88: a quiz REQUEST names the asking, not just the word
# "quiz" — "give me one question on photosynthesis" is a quiz
# request, but the keyword list above only knows the plural
# "give me questions". The rule is general, not a phrase list:
# a give/ask verb aimed at the student (give ME / ask ME —
# the Arabic verbs already carry the "me": اسألني، أعطني)
# followed within a few words by a question-count noun.
# The "me" is load-bearing: "I want to ask a question about
# gravity" asks a question (explain), it does not ask to BE
# quizzed — "ask a question" has no "me" and never matches.
# Matched on the normalised spelling (see _norm_ar).
_QUIZ_REQUEST_RE_EN = re.compile(
    r"\b(give|ask|show|make|create|generate|prepare)\s+me\b"
    r".{0,20}?\b(questions?|mcqs?)\b")
_QUIZ_REQUEST_RE_AR = re.compile(
    r"\b(اعطني|اسالني|اسئلني|اعمل|اعملي|جهز|حضر|اطرح)\b"
    r".{0,20}?\b(اسئله|سؤال)\b")
_PLAN_WORDS = ("study plan", "study schedule", "schedule", "timetable",
               "roadmap", "study timetable", "revision plan", "make a plan",
               "prepare for", "get ready for", "plan for", "help me study",
               "i need a plan",
               "plan to study", "study routine",
               "خطة دراسة", "خطة مذاكرة", "خطة", "جدول دراسة",
               "جدول مذاكرة", "جدول مراجعة", "استعد للامتحان",
               "التحضير للامتحان", "خطة مراجعة")
_EXPLAIN_WORDS = ("explain", "what is", "what are", "what's", "define",
                  "meaning of", "how does", "how do", "tell me about",
                  "teach me", "walk me through", "go over", "stuck on",
                  "why is", "why does",
                  "why do", "summarize", "summarise", "summary", "sum up",
                  "اشرح", "اشرحي", "ما هو", "ما هي", "ما هى", "عرف",
                  "عرّف", "شرح", "ما معنى", "كيف", "لماذا", "علمني",
                  "فهمني", "ما الفرق", "لخص", "لخّص", "ملخص", "تلخيص",
                  "اختصر")
# Fix round 86: the Arabic full form ("الإجابة هي a", "أختار b",
# "إجابتي c") is a quiz answer too. Before, only the English
# introducers matched, so an Arabic full form bypassed the
# deterministic grader and depended on the LLM grader — live it
# was graded (LLM available), but with no LLM it fell through
# to "I could not grade that". The bare letter already matched
# (first alternative) and already graded when a quiz is active.
_ANSWER_RE = re.compile(
    r"^\s*([a-d]|[1-4])\s*[.)]?\s*$"
    r"|^\s*(option|answer|choice)\s+([a-d]|[1-4])\b"
    r"|^\s*(my answer|the answer|i think|i choose|i pick|i'll go with|"
    r"i will go with)\b"
    r"|^\s*(الإجابة|الاجابة|الإجابه|الاجابه|إجابتي|اجابتي|"
    r"الجواب|جوابي|أختار|اختار|اخترت|سأختار)\b\s*"
    r"(هي|هو)?\s*([a-d]|[1-4])\b",
    re.IGNORECASE,
)


class ToolError(RuntimeError):
    """A tool failed (including after its one retry)."""


def _router_cache_key(message: str, session: dict) -> tuple:
    quiz = session.get("current_quiz") or {}
    quiz_active = bool(quiz and quiz.get("current_index", 0)
                       < len(quiz.get("questions", [])))
    return (message.strip().lower(),
            session.get("last_topic") or "",
            quiz_active,
            quiz.get("topic") if quiz_active else "")


def _norm_ar(text: str) -> str:
    """Normalize Arabic spelling for keyword matching: Egyptian
    Arabic writes ة as ه and ى as ي ("خطه" for "خطة"), and أ/إ/آ
    as ا — without this, "عايز خطه دراسه للكتاب دا" misses the
    study-plan keywords and falls through to the LLM router.
    Applied to the message AND the keyword lists, so both sides
    match; the original text (and the extracted topic) is never
    rewritten."""
    return (text.replace("ة", "ه").replace("ى", "ي")
                .replace("أ", "ا").replace("إ", "ا").replace("آ", "ا"))


def _has_strong_intent(message: str) -> bool:
    lower = message.lower()
    norm = _norm_ar(lower)
    return (any(_norm_ar(w) in norm for w in _QUIZ_WORDS)
            or _QUIZ_REQUEST_RE_EN.search(lower) is not None
            or _QUIZ_REQUEST_RE_AR.search(norm) is not None
            or any(_norm_ar(w) in norm for w in _PLAN_WORDS)
            or any(_norm_ar(w) in norm for w in _EXPLAIN_WORDS)
            or _ANSWER_RE.search(message) is not None)


def _quiz_active(session: dict) -> bool:
    quiz = session.get("current_quiz")
    return bool(quiz and quiz.get("current_index", 0) < len(quiz.get("questions", [])))


# Requested quiz size (§88): a quiz request names its size next
# to a question-count noun — "one question", "3 أسئلة", "five
# MCQs", "سؤال واحد", "٣ أسئلة" — or in the singular alone
# ("ask me a question", "اسألني سؤال" = 1), or the Arabic dual
# ("سؤالين" = 2). A bare plural ("give me questions") or no
# count noun at all ("quiz me") keeps the default 10 (§91,
# the user's instruction: "خليهم ١٠ علي الأقل"). The count
# is clamped 1..10: the bank holds 3 per topic and the LLM is
# asked for exactly N, so a huge N would only waste a
# generation — and the bank fallback pads with distinct generic
# questions up to N (tools.generate_quiz), so 10 is genuinely
# produced on every path, not just the LLM one. Matching is on
# the normalised spelling (see _norm_ar), so "أسئلة" matches as
# "اسئله" and "ثلاثة" as "ثلاثه"; Arabic-Indic digits are
# translated first. This is a general number rule, not a list
# of quiz phrases — any number next to any question-count noun
# works, in either language.
_QUIZ_COUNT_WORDS_EN = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_QUIZ_COUNT_WORDS_AR = {
    "واحد": 1, "واحده": 1, "اثنان": 2, "اثنين": 2, "اتنين": 2,
    "ثلاثه": 3, "تلاته": 3, "اربعه": 4, "خمسه": 5, "سته": 6,
    "سبعه": 7, "ثمانيه": 8, "تسعه": 9, "عشره": 10}
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_QUIZ_COUNT_NOUNS_NORM = r"(?:questions?|mcqs?|اسئله|سؤال)"
_QUIZ_DEFAULT_COUNT = 10
_QUIZ_MAX_COUNT = 10


def _requested_quiz_count(message: str) -> int:
    """How many questions this quiz request asks for (1..10,
    default 10). See the table above for the rule."""
    text = (message or "").translate(_ARABIC_DIGITS)
    lower = text.lower()
    norm = _norm_ar(lower)
    nouns = _QUIZ_COUNT_NOUNS_NORM
    # Arabic dual: سؤالين / سؤالان = 2, with no other number.
    if re.search(r"\bسؤالين\b|\bسؤالان\b", norm):
        return 2
    # A digit next to a count noun, either order ("3 أسئلة",
    # "questions 5"). §96 (F5): the digit must not be glued to
    # a preceding word, and a noun must be separated from a
    # following digit by whitespace — "أسئلة95" / "اختبار95"
    # is a test id / label, never a count ("5أسئلة" still reads
    # as 5: the digit starts at a boundary and the noun
    # follows it).
    match = (re.search(r"(?<!\w)(\d{1,2})\s*" + nouns, norm)
             or re.search(nouns + r"\s+(\d{1,2})", norm))
    if match:
        return max(1, min(_QUIZ_MAX_COUNT, int(match.group(1))))
    # An English number word next to a count noun.
    words_en = "|".join(_QUIZ_COUNT_WORDS_EN)
    match = re.search(r"\b(" + words_en + r")\s+" + nouns, lower)
    if match:
        return _QUIZ_COUNT_WORDS_EN[match.group(1)]
    # An Arabic number word next to a count noun, either order.
    words_ar = "|".join(_QUIZ_COUNT_WORDS_AR)
    match = (re.search(r"(" + words_ar + r")\s*" + nouns, norm)
             or re.search(nouns + r"\s*(" + words_ar + r")", norm))
    if match:
        return _QUIZ_COUNT_WORDS_AR[match.group(1)]
    # A singular question noun with no plural and no number
    # ("ask me a question", "اسألني سؤال") asks for one.
    if (re.search(r"\b(a|one)\s+question\b", lower)
            or (re.search(r"\bسؤال\b", norm)
                and not re.search(r"اسئله|questions", norm))):
        return 1
    return _QUIZ_DEFAULT_COUNT


# §103: curated learning resources for well-known topics —
# named, real resources only (Khan Academy, MIT OCW, standard
# textbooks, official docs). Each entry is (match substrings,
# [(name, purpose in Arabic, purpose in English)]). An
# unlisted topic gets NO resources, never an invented one.
_LEARN_RESOURCES = (
    (("algebra", "linear algebra", "الجبر"), [
        ("Khan Academy — Linear Algebra",
         "تمارين وأساسيات خطوة بخطوة",
         "step-by-step basics and drills"),
        ("MIT 18.06SC — Linear Algebra (Gilbert Strang)",
         "محاضرات ومسائل", "lectures and problem sets"),
        ("Linear Algebra Done Right (Axler)",
         "للنظرية والبراهين", "for theory and proofs"),
        ("Schaum's Outline of Linear Algebra",
         "تمارين كثيرة محلولة", "many solved exercises"),
        ("NumPy linear algebra docs",
         "للتطبيق بالكود", "for applying it in code"),
    ]),
    (("calculus", "التفاضل", "التكامل"), [
        ("Khan Academy — Calculus",
         "أساسيات وتمارين", "basics and drills"),
        ("MIT 18.01SC — Single Variable Calculus",
         "محاضرات ومسائل", "lectures and problem sets"),
        ("Calculus (Stewart)",
         "مرجع شامل مع تمارين", "a comprehensive reference"),
    ]),
    (("probability", "الاحتمالات", "الاحتمال"), [
        ("Khan Academy — Statistics and Probability",
         "أساسيات وتمارين", "basics and drills"),
        ("MIT 18.05 — Introduction to Probability and Statistics",
         "محاضرات ومسائل", "lectures and problem sets"),
        ("Introduction to Probability (Blitzstein & Hwang)",
         "للنظرية والأمثلة", "for theory and examples"),
    ]),
    (("statistics", "الإحصاء"), [
        ("Khan Academy — Statistics",
         "أساسيات وتمارين", "basics and drills"),
        ("OpenIntro Statistics",
         "كتاب مجاني مع تمارين", "a free book with exercises"),
        ("MIT 18.05 — Introduction to Probability and Statistics",
         "محاضرات ومسائل", "lectures and problem sets"),
    ]),
    (("machine learning", "تعلم الآلة", "التعلم الآلي"), [
        ("Machine Learning Specialization (Andrew Ng, Coursera)",
         "البداية المعتمدة للمجال",
         "the standard starting point"),
        ("Hands-On Machine Learning (Géron)",
         "للتطبيق العملي", "for hands-on practice"),
        ("fast.ai — Practical Deep Learning",
         "تعلم بالمشاريع", "learn by building"),
        ("scikit-learn docs",
         "مرجع المكتبة", "the library reference"),
    ]),
    (("deep learning", "التعلم العميق"), [
        ("fast.ai — Practical Deep Learning",
         "تعلم بالمشاريع", "learn by building"),
        ("Deep Learning (Goodfellow, Bengio & Courville)",
         "مرجع النظرية", "the theory reference"),
        ("PyTorch tutorials",
         "للتطبيق بالكود", "for applying it in code"),
    ]),
    (("python", "بايثون"), [
        ("Python docs tutorial",
         "المرجع الرسمي", "the official tutorial"),
        ("Python Crash Course (Matthes)",
         "للمبتدئين بالمشاريع", "beginner-friendly, project-based"),
        ("Real Python",
         "دروس عملية", "practical tutorials"),
    ]),
    (("data structures", "هياكل البيانات"), [
        ("Introduction to Algorithms (CLRS)",
         "مرجع النظرية", "the theory reference"),
        ("VisuAlgo",
         "تصور تفاعلي للخوارزميات",
         "interactive visualisations"),
        ("LeetCode",
         "تمارين ومسائل", "practice problems"),
    ]),
)


def _resources_for_topic(topic: str) -> list:
    """§103: curated resources for a well-known topic, or [] —
    never invented. Matches on the topic's text (Arabic or
    English), so the canonical "algebra" and the asked
    "الجبر الخطي" find the same list."""
    if not topic:
        return []
    norm = _norm_ar((topic or "").lower())
    for keys, resources in _LEARN_RESOURCES:
        if any(_norm_ar(k) in norm for k in keys):
            return resources
    return []


# §103: a zero-to-hero / from-zero learning request — the
# student wants a staged path, not one flat explanation.
# Journey markers only: the topic comes from the message
# itself (extract_topic / _resolve_topic), never from this
# list. A study-plan or quiz keyword wins over a journey
# marker ("خطة دراسة ... من الصفر" is a study plan), so the
# fresh check runs after the quiz/plan blocks in
# classify_message and before the explain block.
_LEARN_PATH_STRONG = (
    "zero to hero", "from zero to hero", "take me from zero",
    "زيرو تو هيرو", "من زيرو",
)
_LEARN_PATH_AR = ("من الصفر", "من البدايه")
_LEARN_PATH_EN_WEAK = ("from zero", "from scratch")
_LEARN_VERBS = (
    "علمني", "علم", "اتعلم", "أتعلم", "خدني", "خذني", "تاخدني",
    "وصلني", "teach", "learn", "take me", "walk me through",
    "show me", "guide me",
)
_LEARN_PATH_CONTINUE = (
    "كمل", "كمّل", "كمل الدرس", "الدرس التالي", "التالي",
    "اللي بعده", "المرحلة التالية", "المرحله التاليه",
    "واصل", "استمر", "كمل المسار",
    "next", "continue", "next lesson", "next stage", "go on",
)


def _is_learn_path_request(message: str) -> bool:
    """§103: True when the message asks to be taken from zero
    to hero on a topic — a staged path, not one explanation.
    Strong markers ("zero to hero", "من زيرو") are enough
    alone; the Arabic "من الصفر" / "من البدايه" are enough
    with a topic (nothing else says that); the English "from
    zero" / "from scratch" need a learn verb, so "count from
    zero" is not a path."""
    text = (message or "").strip()
    if not text:
        return False
    lower = text.lower()
    norm = _norm_ar(lower)
    if any(_norm_ar(m) in norm for m in _LEARN_PATH_STRONG):
        return True
    if any(_norm_ar(m) in norm for m in _LEARN_PATH_AR):
        return True
    if any(m in lower for m in _LEARN_PATH_EN_WEAK):
        if any(v in lower for v in _LEARN_VERBS):
            return True
        return any(_norm_ar(w) in norm for w in _EXPLAIN_WORDS)
    return False


def _is_learn_path_continuation(message: str, has_path: bool) -> bool:
    """§103: True when the message continues an active learning
    path ("كمل", "next lesson", ...) — there must be one, so
    the same words elsewhere mean nothing."""
    if not has_path:
        return False
    norm = _norm_ar((message or "").strip().lower())
    return any(_norm_ar(m) in norm for m in _LEARN_PATH_CONTINUE)


def _llm_learn_path_roadmap(topic: str, message: str) -> dict:
    """§103: one JSON call for the stages of a zero-to-hero path
    on the topic — 4 to 7 stages, from the very basics to a
    working command of the topic. Each stage has a short name
    (the concrete concept it teaches — the name the explain
    node will teach) and a one-line goal (what the student can
    do after it). Returns {"stages": [...]}. Raises on an
    invalid answer — the caller falls back to a single-stage
    path (the topic itself)."""
    lang = "Arabic" if is_arabic(message or topic) else "English"
    glossary = _glossary_note(f"{topic} {message}")
    glossary_block = ("\n" + glossary) if glossary else ""
    data = _llm_json(
        "Plan a zero-to-hero learning path for a student on the "
        "topic below: 4 to 7 stages, from the very basics to a "
        "working command of the topic. Each stage has a short "
        "name (the concrete concept it teaches) and a one-line "
        "goal (what the student can do after it). Every stage "
        "must be a concept OF this topic — a stage that belongs "
        "to a neighbouring or broader subject is wrong. Return "
        "JSON only: {\"stages\": [{\"name\": ..., \"goal\": ...}, "
        "...]}. "
        f"{_lang_instruction(lang, 'stages')}{glossary_block}\n"
        f"The student asked: {message}\n"
        f"Topic: {topic}")
    stages = data.get("stages")
    if (not isinstance(stages, list) or not 2 <= len(stages) <= 8
            or any(not isinstance(s, dict) or not s.get("name")
                   for s in stages)):
        raise ValueError("LLM learning path has the wrong shape")
    return {"stages": [{"name": str(s["name"]),
                        "goal": str(s.get("goal") or "")}
                       for s in stages]}


def _format_learn_path_roadmap(topic: str, stages: list, ar: bool,
                               resources: list | None = None) -> str:
    """§103: the roadmap header of a learning path — the stage
    list, then the curated resources when the topic has any.
    The stage names stay as the model wrote them."""
    total = len(stages)
    if ar:
        lines = [f"خطة التعلم: {topic} — {total} مراحل:"]
        for i, s in enumerate(stages, 1):
            goal = f" — {s['goal']}" if s.get("goal") else ""
            lines.append(f"{i}. {s['name']}{goal}")
        if resources:
            lines.append("مصادر للمسار:")
            for name, purpose, _en in resources:
                lines.append(f"- {name} — {purpose}")
    else:
        lines = [f"Learning path: {topic} — {total} stages:"]
        for i, s in enumerate(stages, 1):
            goal = f" — {s['goal']}" if s.get("goal") else ""
            lines.append(f"{i}. {s['name']}{goal}")
        if resources:
            lines.append("Resources for this path:")
            for name, _ar, purpose in resources:
                lines.append(f"- {name} — {purpose}")
    return "\n".join(lines)


def _learn_path_progress_line(current: int, total: int, ar: bool) -> str:
    """§103: the progress line a learning-path reply ends with
    — machine-readable for the free-chat continuation detector
    ("الدرس N من M" / "Lesson N of M") and human-readable for
    the student."""
    if ar:
        return (f"الدرس {current + 1} من {total} — رد بـ «كمل» "
                "للدرس التالي.")
    return (f"Lesson {current + 1} of {total} — reply \"continue\" "
            "for the next lesson.")


def _learn_path_footer(stages: list, current: int, ar: bool) -> str:
    """§103: what the student can do after this stage, and what
    comes next — never a mastery claim. The last stage points
    at the wrap-up instead of a next lesson."""
    goal = (stages[current] or {}).get("goal") or ""
    if ar:
        lines = []
        if goal:
            lines.append(f"بعد الدرس ده تقدر: {goal}")
        if current + 1 < len(stages):
            lines.append(
                f"الدرس الجاي: {stages[current + 1]['name']} — "
                "رد بـ «كمل» لما تكون جاهز.")
        else:
            lines.append("دي آخر مرحلة في المسار — رد بـ «كمل» "
                         "للخلاصة.")
        return "\n".join(lines)
    lines = []
    if goal:
        lines.append(f"After this lesson you can: {goal}")
    if current + 1 < len(stages):
        lines.append(
            f"Next lesson: {stages[current + 1]['name']} — "
            "reply \"continue\" when you are ready.")
    else:
        lines.append("That was the last stage — reply \"continue\" "
                     "for the wrap-up.")
    return "\n".join(lines)


def _restore_topic_spelling(topic: str, original: str) -> str:
    """§106: the learn-path branch extracts the topic from the
    _norm_ar-normalized message (so journey markers match in
    either spelling), but the topic itself must keep the
    spelling the user typed — _norm_ar's own contract is that
    the extracted topic is never rewritten ("الكيمياء العضويه"
    in a roadmap header is a misspelling, not a match).
    Align the topic's words to a contiguous run of the
    original message's words (compared after _norm_ar) and
    return the original run; fall back to the topic unchanged
    when no run matches (e.g. the topic came from the session,
    not this message)."""
    words = (topic or "").split()
    if not words:
        return topic or ""
    orig = (original or "").split()
    norm_topic = [_norm_ar(w) for w in words]
    n = len(norm_topic)
    for i in range(len(orig) - n + 1):
        if [_norm_ar(w) for w in orig[i:i + n]] == norm_topic:
            return " ".join(orig[i:i + n])
    return topic


def classify_message(message: str, session: dict | None = None) -> tuple:
    """Deterministic intent classification.

    Returns (intent, topic, reason). Intents: study_plan,
    explain_topic, generate_quiz, learn_path, evaluate_answer,
    clarify, greeting, unknown. Topic falls back to the session's
    last topic when the message names an intent but no new topic.
    """
    session = session or {}
    text = (message or "").strip()
    # §94: stray tokens (test ids, parentheticals, counts — see
    # strip_stray_tokens) are dropped from the copy the router
    # reads, so "اختبار91-2: علمني عن الجبر" routes as the teach
    # request it is, not as a quiz, and "علمني عن الجبر (91-2ب)"
    # still finds its topic. The routing decision depends on the
    # intent words, never on a stray token. The ORIGINAL text is
    # kept for the answer check below: a bare "3" is still an
    # answer, even though "3" is a stray token for routing.
    cleaned = strip_stray_tokens(text)
    lower = cleaned.lower()
    session_topic = session.get("last_topic") or ""

    # A greeting only wins when the message IS a greeting. A leading
    # "hello" / "السلام عليكم" followed by a real request ("explain
    # gravity", "اشرح لي...") is that request, not a greeting (bug
    # found 2026-12-03: "السلام عليكم هل من الممكن ان تشرح لي..."
    # came back greeting and the question was never answered).
    # The remainder after the greeting prefix decides: empty, or
    # with no intent signal (e.g. "hi there", "السلام عليكم ورحمة
    # الله وبركاته"), stays a greeting; anything else falls through
    # to the intent checks below.
    if lower in _GREETINGS:
        return "greeting", "", "message is a greeting"
    greet = re.match(
        r"^(hi|hello|hey|good (morning|afternoon|evening))\b", lower) \
        or _AR_GREETING_RE.match(lower)
    if greet:
        rest = lower[greet.end():].strip(" \t،,.!?؟")
        # A greeting continuation ("ورحمة الله وبركاته") is still a
        # greeting, not a topic: strip it before deciding.
        for cont in ("ورحمة الله وبركاته", "ورحمة الله", "وبركاته"):
            if rest.startswith(cont):
                rest = rest[len(cont):].strip(" \t،,.!?؟")
                break
        if not rest or (not _has_strong_intent(rest)
                        and not extract_topic(rest)):
            return "greeting", "", "message is a greeting"
    topic = extract_topic(cleaned)

    # Strong intent keywords first: a quiz/plan/explain request beats
    # an answer-shaped message (e.g. "quiz me on gravity"). The
    # match is on the normalized spelling (see _norm_ar), so
    # "خطه" matches the "خطة" keyword.
    norm = _norm_ar(lower)
    if (any(_norm_ar(w) in norm for w in _QUIZ_WORDS)
            or _QUIZ_REQUEST_RE_EN.search(lower) is not None
            or _QUIZ_REQUEST_RE_AR.search(norm) is not None):
        # §102: the topic is the message's own subject when it
        # names one — only a genuine follow-up inherits the
        # session topic (see _resolve_topic).
        use_topic = _resolve_topic(topic, cleaned, session_topic)
        if use_topic:
            return ("generate_quiz", use_topic,
                    "message contains a quiz keyword and a topic "
                    "(from the message or the session)")
        # A quiz request with no topic, but a document is uploaded
        # in this session: quiz the document ("اعمل عليه كويز").
        if has_session_doc(session.get("session_id") or ""):
            return ("generate_quiz", "",
                    "message asks for a quiz and a document is "
                    "uploaded in this session, so the document is "
                    "the topic")
        return ("clarify", "",
                "message asks for a quiz but names no topic")
    if any(_norm_ar(w) in norm for w in _PLAN_WORDS):
        # §102: see _resolve_topic — a new subject is the
        # message's own, never the inherited session topic.
        use_topic = _resolve_topic(topic, cleaned, session_topic)
        if use_topic:
            return ("study_plan", use_topic,
                    "message contains a study-plan keyword and a topic "
                    "(from the message or the session)")
        # A study-plan request with no topic, but a document is
        # uploaded in this session: plan the document ("عايز خطه
        # دراسه للكتاب دا").
        if has_session_doc(session.get("session_id") or ""):
            return ("study_plan", "",
                    "message asks for a study plan and a document "
                    "is uploaded in this session, so the document is "
                    "the topic")
        return ("clarify", "",
                "message asks for a study plan but names no topic")
    # §103: a zero-to-hero request is a staged path, not one
    # explanation — it wins over the explain keyword ("علمني
    # الجبر من الصفر" is a path), but a study-plan or quiz
    # keyword already won above.
    if _is_learn_path_request(cleaned):
        # The journey markers are not the topic: "learn python
        # from scratch" extracts "from scratch" as its topic —
        # strip the markers (longest first, on the normalized
        # spelling, so "من البداية" and "من البدايه" both go)
        # and re-extract, so the path is about python, not
        # about "from scratch".
        stripped = _norm_ar(cleaned)
        for marker in sorted(
                _LEARN_PATH_STRONG + _LEARN_PATH_AR
                + _LEARN_PATH_EN_WEAK, key=len, reverse=True):
            stripped = stripped.replace(_norm_ar(marker), " ")
        stripped = re.sub(r"\s+", " ", stripped).strip()
        use_topic = _resolve_topic(
            extract_topic(stripped) or topic, stripped,
            session_topic)
        # §106: the topic above was extracted from the
        # _norm_ar-normalized copy — restore the spelling the
        # user typed before it reaches the roadmap header, the
        # prompt and the persisted path state.
        use_topic = _restore_topic_spelling(use_topic, cleaned)
        if use_topic:
            return ("learn_path", use_topic,
                    "message asks to be taken from zero to hero "
                    "on a topic (from the message or the session)")
        if has_session_doc(session.get("session_id") or ""):
            return ("learn_path", "",
                    "message asks for a zero-to-hero path and a "
                    "document is uploaded in this session, so the "
                    "document is the topic")
        return ("clarify", "",
                "message asks for a zero-to-hero path but names "
                "no topic")

    if any(_norm_ar(w) in norm for w in _EXPLAIN_WORDS):
        # §102: see _resolve_topic — this is the live stale-topic
        # site: a comparison question ("ما الفرق بين X و Y؟")
        # yields no extractable topic, and the old fallback
        # handed it the previous turn's topic.
        use_topic = _resolve_topic(topic, cleaned, session_topic)
        if use_topic:
            return ("explain_topic", use_topic,
                    "message contains an explanation keyword and a topic "
                    "(from the message or the session)")
        # An explanation request with no topic, but a document is
        # uploaded in this session: the document IS the topic
        # ("اشرح الملف", "summarize this") — explain it instead of
        # asking what the topic is.
        if has_session_doc(session.get("session_id") or ""):
            return ("explain_topic", "",
                    "message asks for an explanation and a document "
                    "is uploaded in this session, so the document is "
                    "the topic")
        return ("clarify", "",
                "message asks for an explanation but names no topic")

    # §103: continuing an active learning path ("كمل") — checked
    # after the strong intents and before the quiz-answer
    # catch-all, so "كمل" is a continuation, not a free-text
    # answer to the check question (the node nudges the student
    # to answer it first). A letter answer still grades.
    _lp = (session or {}).get("learn_path") or {}
    if _is_learn_path_continuation(cleaned, bool(_lp.get("stages"))):
        return ("learn_path", _lp.get("topic") or session_topic,
                "an active learning path is being continued")

    # An answer to the active quiz question.
    if _quiz_active(session) and _ANSWER_RE.search(text):
        return ("evaluate_answer", session_topic,
                "a quiz is active and the message looks like an answer "
                "(letter, number, or 'my answer is …')")

    # A free-text answer to the active quiz question. Strong intents
    # (quiz/plan/explain) already returned above, so anything left
    # while a quiz is active is an answer attempt, not a new request
    # — it is graded by the LLM when a key is present, and otherwise
    # the student is asked for a letter instead of being marked
    # wrong for wording.
    if _quiz_active(session):
        return ("evaluate_answer", session_topic,
                "a quiz is active and the message has no other intent, "
                "so it is graded as a free-text answer")

    # A bare topic, or a vague study request: something is missing.
    if topic:
        return ("clarify", topic,
                "message names a topic but no clear intent — "
                "I need to know what to do with it")
    if re.search(r"\b(help|study|learn|revise)\b", lower) or re.search(
            r"ساعدني|أذاكر|اذاكر|أتعلم|اتعلم|أراجع|اراجع|مذاكرة", lower):
        return ("clarify", "",
                "message is a vague study request with no topic "
                "and no clear intent")
    return ("unknown", "", "no intent keyword, topic or answer pattern matched")


class _Trace:
    """Step list capped at MAX_STEPS — the max-steps guard."""

    def __init__(self) -> None:
        self.steps: list = []
        self.truncated = False

    def add(self, action: str, reason: str) -> bool:
        if len(self.steps) >= MAX_STEPS:
            self.truncated = True
            logger.info("max-steps guard: step '%s' dropped", action)
            return False
        self.steps.append({"step": len(self.steps) + 1,
                           "action": action, "reason": reason})
        return True


def _call_tool_with_retry(trace: _Trace, tool_name: str, fn, force_error: bool):
    """Call a tool; on failure retry once, then raise ToolError.

    With the test hook on, the tool raises on both attempts, so the
    retry is exercised and the caller returns a graceful error.
    """
    last_exc: Exception | None = None
    for attempt in (1, 2):
        try:
            if force_error:
                raise RuntimeError(f"forced test error in {tool_name}")
            return fn()
        except Exception as exc:  # noqa: BLE001 - retry then graceful error
            last_exc = exc
            trace.add(f"{tool_name}_failed",
                      f"attempt {attempt} of {tool_name} raised "
                      f"{type(exc).__name__}; "
                      + ("retrying once" if attempt == 1 else "no retries left"))
            if attempt == 1:
                continue
    raise ToolError(f"{tool_name} failed after 1 retry: {last_exc}")


def _llm_classify(message: str, session: dict) -> tuple:
    """Classify one message with the LLM (temperature 0, JSON only).

    Used ONLY when the keyword rules cannot decide the intent
    (`unknown`, or `clarify` with a topic but no intent) — the LLM
    is the fallback router, not the router. Returns (intent, topic).
    Raises on an invalid intent, a non-string topic, or an LLM
    failure (the caller keeps the keyword result `unknown`).
    The session context (last topic, active quiz) is in the prompt
    so the LLM can route answers and follow-ups, not just fresh
    requests."""
    _INTENTS = {"study_plan", "explain_topic", "generate_quiz",
                "learn_path", "evaluate_answer", "clarify",
                "greeting", "unknown"}
    last_topic = session.get("last_topic") or ""
    quiz = session.get("current_quiz") or {}
    quiz_active = bool(quiz and quiz.get("current_index", 0)
                       < len(quiz.get("questions", [])))
    context = []
    if last_topic:
        context.append(f"The student's last topic was '{last_topic}'.")
    if quiz_active:
        context.append(f"A quiz on '{quiz.get('topic')}' is currently "
                       "active; a message answering it is evaluate_answer.")
    context.append("No quiz is active." if not quiz_active else "")
    prompt = (
        "You route one student message for a study assistant. "
        "Return JSON only: {\"intent\": ..., \"topic\": ...}. "
        "intent is exactly one of: study_plan (wants a study plan or "
        "schedule), explain_topic (wants a topic explained, compared, "
        "or clarified), generate_quiz (wants quiz/test/practice "
        "questions), learn_path (wants to learn a topic from zero "
        "to hero — a staged path, not one explanation), "
        "evaluate_answer (answers the active quiz "
        "question), clarify (the message names a topic but no clear "
        "intent, or asks for study help with no topic), greeting "
        "(says hello), unknown (no study intent at all, e.g. "
        "gibberish or a joke request). topic is the subject in 1-5 "
        "words, or null when there is none — never invent one. A "
        "bare topic name alone (e.g. \"mitosis\") is clarify with "
        "that topic, not unknown. A student stuck on homework about "
        "a topic, or confused about a topic, usually wants an "
        "explanation of that topic.\n"
        "Examples (different messages, same patterns):\n"
        "- \"I can't tell apart the nucleus and the nucleolus, help?\""
        " -> {\"intent\": \"explain_topic\", \"topic\": \"nucleus and "
        "nucleolus\"}\n"
        "- \"I'm stuck on my chemistry homework\" -> "
        "{\"intent\": \"explain_topic\", \"topic\": \"chemistry\"}\n"
        "- \"My history exam is next Monday and I'm lost\" -> "
        "{\"intent\": \"study_plan\", \"topic\": \"history\"}\n"
        "- \"اشرح لي الجاذبية\" -> "
        "{\"intent\": \"explain_topic\", \"topic\": \"الجاذبية\"}\n"
        "- \"اختبرني في الكسور\" -> "
        "{\"intent\": \"generate_quiz\", \"topic\": \"الكسور\"}\n"
        "- \"Take me from zero to hero in linear algebra\" -> "
        "{\"intent\": \"learn_path\", \"topic\": \"linear algebra\"}\n"
        "- \"blorp\" -> {\"intent\": \"unknown\", \"topic\": null}\n"
        + "\n".join(c for c in context if c)
        + f"\nMessage: {message}")
    data = _llm_json(prompt, min_interval=2.0, utility=True)
    intent = data.get("intent")
    if intent not in _INTENTS:
        raise ValueError(f"LLM router returned unknown intent {intent!r}")
    topic = data.get("topic")
    if topic is not None and not isinstance(topic, str):
        raise ValueError("LLM router returned a non-string topic")
    return intent, (topic or "").strip()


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


def _emit_progress(stage: str) -> None:
    """Fire the turn's progress callback for `stage`, if one was
    set by handle_message. Never raises (a progress failure must
    not fail the turn) and never fires after the final answer's
    first token — the caller sites are all phase starts."""
    cb = _ON_PROGRESS.get()
    if cb is None:
        return
    try:
        cb(stage)
    except Exception:  # noqa: BLE001 - progress is display-only
        pass


def _accepts_kwarg(fn, name: str) -> bool:
    """Whether fn can be called with keyword `name`: True when
    it declares the parameter or takes **kwargs. The LLM layer
    gains new optional kwargs over time (per_model_throttle,
    on_token); a caller that passes one blindly raises
    TypeError on a fixed-signature chat() — problem1_rag/llm.py
    chat() has no **kwargs today — so the flag is sent only
    when the callee accepts it, and the call works exactly as
    before until the plumbing lands."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if name in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD
               for p in params.values())


def _per_model_throttle_kwargs(fn) -> dict:
    """{"per_model_throttle": True} when the LLM-layer callable
    accepts it, else {} — the per-model throttle (keyed by
    (provider, model), same MIN_INTERVAL_S spacing) is being
    added to shared_llm by the stream worker; until
    problem1_rag/llm.py forwards it, the flag is simply not
    sent instead of breaking every JSON call."""
    return {"per_model_throttle": True} \
        if _accepts_kwarg(fn, "per_model_throttle") else {}


def _on_token_kwargs(fn, on_token) -> dict:
    """{"on_token": on_token} when the chat callable accepts it,
    else {} — the streaming callback is forwarded only to a
    reply-generation chat() that takes it."""
    return {"on_token": on_token} \
        if _accepts_kwarg(fn, "on_token") else {}


# call in the turn draws on the same clock, so a slow router
# call cannot leave the quiz generation with no time. None
# outside a turn (direct node calls, tests) — then the plain
# per-call defaults apply.
_TURN_DEADLINE: contextvars.ContextVar[float | None] = \
    contextvars.ContextVar("documind_turn_deadline", default=None)

# §98 (F-01): the library-meta fall-through reasons, logged
# wherever _library_meta_reply returns None — a meta question
# that falls through must leave a trace, never silence.
# §98 (F-12): tool-kind modes (the composer tools: summarize
# / translate) never wear the library/RAG badge — their reply
# is a transformation of supplied text, not a grounded answer.
_TOOL_KIND_MODES = frozenset({"summarize", "translate"})
# §96 (P1-2): one total-turn deadline for the free node (~50 s
# from node entry): the search phase, the reasoning call, the
# rewrite/verification and the plain call all draw on it, so
# the SUM stays inside the ~60 s function timeout instead of
# each leg being bounded alone.
_FREE_TURN_BUDGET_S = 50.0
_FREE_TURN_MIN_TIMEOUT_S = 2.0


class _TurnTimeoutError(RuntimeError):
    """Raised when the turn's deadline is spent before an LLM
    call may start — the caller answers honestly ("the model
    did not answer in time") instead of letting the platform
    kill the request."""


def _sticky_exclude() -> set[str]:
    """The Groq providers to exclude from llm.chat when
    stickiness says prefer NVIDIA first (§98, N-12): after 3
    consecutive Groq failures in 10 minutes the chain tries
    NVIDIA before Groq, until a Groq success clears the
    streak. Empty when Groq is healthy — the normal order is
    untouched. Never raises: stickiness must never break a
    turn."""
    try:
        from problem1_rag.quota_state import (
            groq_provider_names, prefer_nvidia_first)
        if not prefer_nvidia_first():
            return set()
        return groq_provider_names(llm.resolve_llm_chain())
    except Exception:  # noqa: BLE001 - stickiness never breaks chat
        return set()


def _note_llm_outcome(success: bool) -> None:
    """Record one llm.chat outcome for Groq stickiness (§98,
    N-12): a reply from a Groq provider clears the failure
    streak; a total chain failure counts one Groq failure
    (the chain starts with Groq). Never raises."""
    try:
        from problem1_rag.quota_state import (
            note_groq_failure, note_groq_success)
        if not success:
            note_groq_failure()
            return
        name = llm.last_provider_name()
        if name == "groq-120b":
            note_groq_success()
        elif name == "primary":
            chain = llm.resolve_llm_chain()
            primary = next(
                (p for p in chain if p.get("name") == "primary"),
                None)
            if primary is not None and "groq.com" in (
                    primary.get("base_url") or ""):
                note_groq_success()
    except Exception:  # noqa: BLE001 - accounting never breaks chat
        return


def _sticky_kwargs() -> dict:
    """{"exclude": {...}} when Groq stickiness is active (§98,
    N-12), else {} — for llm.chat call sites that build their
    kwargs literally."""
    excluded = _sticky_exclude()
    return {"exclude": excluded} if excluded else {}


def _chain_walk_timeout(cap: float,
                        deadline: float | None) -> float:
    """The per-provider timeout for one llm.chat chain walk
    that must fit inside an overall deadline (§98, N-13): the
    walk tries each provider in turn with the SAME timeout_s,
    so a flat cap multiplies by the chain length (a 15 s cap
    over 4 providers is a 60 s walk). Dividing the time left
    on the deadline by the chain length keeps the whole walk
    inside it. No deadline (or no configured chain — the test
    environment, where the chain is empty) keeps the plain
    cap. The floor is the 2 s minimum: a walk that cannot
    afford even that never starts (the caller checks the
    deadline first)."""
    if deadline is None:
        return cap
    try:
        n = max(1, len(llm.resolve_llm_chain()))
    except Exception:  # noqa: BLE001 - fall back to the plain cap
        n = 1
    remaining = deadline - time.monotonic()
    return max(_FREE_TURN_MIN_TIMEOUT_S,
               min(cap, remaining / n))


def _llm_json(prompt: str, min_interval: float | None = None,
              exclude: set[str] | frozenset | None = None,
              utility: bool = False) -> dict:
    """One LLM call returning parsed JSON; retry once on any failure
    or invalid JSON, then raise (caller falls back to the template).
    `exclude` is passed to llm.chat (fix round 11: the slip repair
    must never be mapped by the reasoning model — the same
    poison-provider rule as the rewrite).
    `utility=True` (§86) routes the call through the Groq utility
    model first (allam-2-7b — the tutor router's JSON is a small
    structured call, the same shape the free router already
    routes that way): the first attempt is chat_utility, the
    retry is the default chain (Qwen first) — the Qwen fallback
    for any utility call that returns invalid JSON. Only the
    router passes utility=True; explain / plan / quiz / grade /
    verify stay on the default chain, so tutor content quality
    never changes model.
    min_interval overrides the client's default throttle — the
    router passes 2 s (small, rare calls), and so do the two
    verification calls (they are the same shape: one small JSON
    answer, ~1 s of model time); content generation keeps the
    7 s default. A 2 s generation throttle was tried and rejected
    as unproven: the live run that tested it coincided with the
    shared key's daily quota being exhausted (see evaluation.md),
    so no clean measurement exists and the known-good 7 s stays.
    §96 (P1-12): every call is bounded — timeout_s 15 s for a
    utility call, 25 s for a content call, max_attempts=1 at the
    LLM layer — and when a turn deadline is set (handle_message)
    the timeout SHRINKS to what the turn has left; past the
    deadline the call never starts (RuntimeError), so the caller
    falls back instead of the platform killing the request.
    The JSON-level retry (attempt 2) runs only while the turn
    still has time for it."""
    messages = [
        {"role": "system",
         "content": "Answer with valid JSON only. No markdown fences, "
                    "no extra text. Temperature 0."},
        {"role": "user", "content": prompt},
    ]

    def _timeout_for() -> float:
        # The per-call cap, shrunk to the turn's remaining
        # budget when one is set.
        cap = 15.0 if utility else 25.0
        deadline = _TURN_DEADLINE.get()
        if deadline is None:
            return cap
        remaining = deadline - time.monotonic()
        if remaining <= _FREE_TURN_MIN_TIMEOUT_S:
            raise _TurnTimeoutError(
                "turn deadline spent before the LLM JSON call")
        return min(cap, remaining)

    last_exc: Exception | None = None
    # §98 (N-12): stickiness merges with the caller's exclude
    # (e.g. the slip repair's {"nvidia"}) — both apply.
    merged_exclude = (set(exclude) | _sticky_exclude()) \
        if exclude else _sticky_exclude()
    for attempt in (1, 2):
        try:
            # Pass exclude only when set: llm.chat's default is
            # "exclude nothing", and callers that never exclude
            # (the router, the verification calls) must keep
            # working with stubs that do not take the kwarg.
            kwargs: dict = {"temperature": 0.0, "max_tokens": 1024,
                            "min_interval": min_interval,
                            "timeout_s": _timeout_for(),
                            "max_attempts": 1}
            if merged_exclude:
                kwargs["exclude"] = merged_exclude
            # §perf: the per-model throttle rides along when the
            # LLM layer accepts it (see _per_model_throttle_kwargs
            # — not sent until the plumbing lands).
            chat_fn = (llm.chat_utility if utility and attempt == 1
                       else llm.chat)
            raw = chat_fn(messages, **kwargs,
                          **_per_model_throttle_kwargs(chat_fn))
            _note_llm_outcome(True)
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
                cleaned = re.sub(r"\s*```$", "", cleaned)
            data = json.loads(cleaned)
            if not isinstance(data, dict):
                raise ValueError("LLM returned JSON that is not an object")
            return data
        except _TurnTimeoutError:
            # The turn's deadline — never retried, never wrapped:
            # the caller falls back on it directly.
            raise
        except Exception as exc:  # noqa: BLE001 - retry once, then fallback
            last_exc = exc
            if attempt == 1:
                continue
    # §98 (N-12): the whole chain failed — one Groq failure
    # for the stickiness streak (the chain starts with Groq).
    _note_llm_outcome(False)
    raise RuntimeError(f"LLM JSON failed after 1 retry: {last_exc}")


def _llm_json_reasoning(prompt: str, min_interval: float | None = None,
                        exclude: set[str] | frozenset | None = None,
                        echo_ref: str | None = None
                        ) -> tuple[dict, str | None, bool]:
    """§101: the DeepThink twin of _llm_json — one LLM call
    returning parsed JSON, generated through the reasoning
    model. Returns (data, thinking, used_reasoning_model).
    Attempt 1 is llm.chat_with_reasoning (one long attempt, the
    §88 DeepThink rule — the reasoning model needs time, but a
    failed attempt fails over fast instead of retrying the same
    slow model); attempt 2 is the plain default chain, exactly
    like _llm_json's retry — so a reasoning failure still
    yields an answer, with used=False and no thinking. Both
    attempts draw on the same DeepThink budget as _node_free
    (one 45 s reasoning timeout, 50 s overall, shrunk to the
    turn's remaining time). Raises RuntimeError after both
    fail, like _llm_json. The thinking is the reasoning field
    plus any <think> tags in the content (the fallback chain
    is asked with the think instruction, so its content can
    carry them) — the JSON content itself is cleaned of them
    before parsing, so no think tag can ever break the parse
    or leak into a field value. §102: `echo_ref` is the
    instruction half of the prompt (the caller knows it) —
    the thinking is sanitised against it, never against the
    question or the source notes, which real reasoning may
    legitimately restate."""
    messages = [
        {"role": "system",
         "content": "Answer with valid JSON only. No markdown fences, "
                    "no extra text. Temperature 0."},
        {"role": "user", "content": prompt},
    ]

    def _timeout_for(attempt: int) -> float:
        # §106: attempt 1 (reasoning + its internal fallback walk)
        # may not consume the retry reserve — the plain-chain retry
        # must still have its slice when attempt 1 fails. Attempt 2
        # draws on what is left, capped like a plain JSON call.
        cap = _DEEPTHINK_REASONING_TIMEOUT_S
        deadline = _TURN_DEADLINE.get()
        if deadline is None:
            budget_end = time.monotonic() + _DEEPTHINK_BUDGET_S
            if attempt == 1:
                return min(cap, max(
                    _FREE_TURN_MIN_TIMEOUT_S,
                    budget_end - time.monotonic()
                    - _LLM_JSON_REASONING_RETRY_RESERVE_S))
            return min(25.0, max(
                _FREE_TURN_MIN_TIMEOUT_S,
                budget_end - time.monotonic()))
        remaining = deadline - time.monotonic()
        if attempt == 1:
            # No time for reasoning once the reserve + the floor
            # are gone — the caller must go straight to the plain
            # retry instead of starting a reasoning call that
            # cannot finish (signalled by returning 0.0; see the
            # skip below).
            if remaining <= _LLM_JSON_REASONING_RETRY_RESERVE_S \
                    + _FREE_TURN_MIN_TIMEOUT_S:
                return 0.0
            return min(cap, remaining
                       - _LLM_JSON_REASONING_RETRY_RESERVE_S)
        if remaining <= _FREE_TURN_MIN_TIMEOUT_S:
            raise _TurnTimeoutError(
                "turn deadline spent before the LLM JSON call")
        return min(25.0, remaining)

    def _deadline_for() -> float:
        # §106: attempt 1's deadline stops at the reserve — its
        # internal fallback walk is bounded by the same deadline,
        # so it cannot eat the retry's slice either.
        budget_end = time.monotonic() + _DEEPTHINK_BUDGET_S
        deadline = _TURN_DEADLINE.get()
        end = min(deadline, budget_end) if deadline is not None \
            else budget_end
        return end - _LLM_JSON_REASONING_RETRY_RESERVE_S

    def _parse(raw: str) -> dict:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError("LLM returned JSON that is not an object")
        return data

    merged_exclude = (set(exclude) | _sticky_exclude()) \
        if exclude else _sticky_exclude()
    last_exc: Exception | None = None
    for attempt in (1, 2):
        try:
            # §106: the reasoning attempt gets the reasoning cap
            # (reasoning + JSON share it); the plain retry keeps
            # 1024 — it pays for no reasoning. Attempt 1's timeout
            # is also capped by the reserve (see _timeout_for).
            kwargs: dict = {
                "temperature": 0.0,
                "max_tokens": _DEEPTHINK_REASONING_MAX_TOKENS
                if attempt == 1 else 1024,
                "min_interval": min_interval,
                "timeout_s": _timeout_for(attempt),
                "max_attempts": 1}
            if merged_exclude:
                kwargs["exclude"] = merged_exclude
            if attempt == 1 and kwargs["timeout_s"] <= 0.0:
                # §106: no time for a reasoning attempt once the
                # reserve is all that is left — go straight to the
                # plain retry. deepthink_used stays False, so the
                # caller reports reasoning_failed honestly: the
                # turn answers plainly instead of timing out.
                last_exc = RuntimeError(
                    "no time left for the reasoning attempt; "
                    "using the plain chain")
                continue
            if attempt == 1:
                raw, reasoning, used = llm.chat_with_reasoning(
                    messages, fallback_instruction=_THINK_INSTRUCTION,
                    deadline=_deadline_for(), **kwargs,
                    **_per_model_throttle_kwargs(
                        llm.chat_with_reasoning))
                clean, extracted = _split_thinking(raw)
                thinking = "\n\n".join(
                    t for t in (reasoning, extracted) if t) or None
                # §102: the reasoning may echo the prompt/system
                # instructions — strip the echo before it can
                # reach the client as a thinking block. An
                # echo-only result is no thinking at all, so the
                # caller reports no_thinking for it.
                thinking = _sanitize_thinking(thinking, messages,
                                              echo_ref=echo_ref)
                data = _parse(clean)
                _note_llm_outcome(True)
                return data, thinking, used
            raw = llm.chat(messages, **kwargs,
                           **_per_model_throttle_kwargs(llm.chat))
            _note_llm_outcome(True)
            clean, _extracted = _split_thinking(raw)
            return _parse(clean), None, False
        except _TurnTimeoutError:
            raise
        except Exception as exc:  # noqa: BLE001 - retry once, then raise
            last_exc = exc
            if attempt == 1:
                continue
    _note_llm_outcome(False)
    raise RuntimeError(
        f"LLM JSON (reasoning) failed after 1 retry: {last_exc}")


# When the production model's training data ends (decision 57).
# Default is the Qwen3 cutoff reported by the provider (31 March
# 2025, OpenRouter); override with LLM_KNOWLEDGE_CUTOFF when the
# production model changes — the prompt must name the cutoff of
# the model actually answering. (Decision 58: the grounded
# Gemini path decides for itself whether to search, so the
# cutoff line governs the main-model fallback only.)
MODEL_KNOWLEDGE_CUTOFF = (
    os.environ.get("LLM_KNOWLEDGE_CUTOFF", "31 March 2025").strip()
    or "31 March 2025")


def _lang_instruction(lang: str, noun: str) -> str:
    """'Write the {noun} in {lang}' — plus, for Arabic, the
    mixed-input rule: Arabic prose, technical terms kept in
    English in their standard form, never translated. The
    tutor's JSON prompts (explain / plan / quiz / grade) all
    build their language line through here, so the rule is
    stated the same way everywhere."""
    sentence = f"Write the {noun} in {lang}."
    if lang == "Arabic":
        sentence += (" Keep technical terms in English in their "
                     "standard form — never translate a technical "
                     "term into Arabic.")
    # Fix round 86 (FAIL 2, tutor side): the tutor's JSON prompts
    # never said to emit LaTeX either, so a tutor explanation of
    # a formula came back as plain text and KaTeX had nothing to
    # render. Same rule as the free chat, worded for JSON string
    # values.
    sentence += (" When the text contains mathematics, write "
                 "equations in LaTeX between $$...$$ (display) or "
                 "$...$ (inline) inside the JSON string values — "
                 "never as plain text.")
    return sentence


def _llm_explain(topic: str, note: dict | None = None,
                 message: str = "", reasoning: bool = False,
                 with_check: bool = False,
                 context_topic: str | None = None) -> dict:
    """Explain a topic with the LLM. When a source note is given,
    the prompt includes it and forbids inventing facts beyond it —
    the explanation is grounded in the note, not in the model's
    memory. Returns the explanation with 'grounded' (bool) and
    'source' (note key or None). `message` is the student's raw
    message: when the topic is empty (the document itself is the
    topic), the reply language follows it, not the empty topic.
    §101: `reasoning=True` generates the explanation through
    the reasoning model (_llm_json_reasoning) and adds
    'thinking', 'deepthink_status' ("ok" / "no_thinking" /
    "reasoning_failed", the _node_free semantics) and
    'deepthink_used' — the tutor's DeepThink path. The prompt
    is identical either way, so the explanation's content does
    not depend on which model wrote it.
    §perf: `with_check=True` merges the check question into
    this one call (the old separate _llm_quiz call for it is
    gone): the model writes the explanation AND one question
    testing the definition it just wrote, in the same JSON,
    returned as 'check_question' (raw — the caller validates
    it with rules, and a missing or malformed question never
    fails the explanation; the caller falls back to the bank).
    The §103 focus rule is kept — the question tests the idea,
    not a list, and is self-contained — but the focus is the
    definition in this same answer, not a value passed in from
    a previous call."""
    # Reply language: for a session document the question's
    # language decides (the user asked in Arabic about an
    # English CV, so the summary is Arabic); for a curated note
    # the note's language decides, as before. The topic the
    # model is asked about is the document itself (its file
    # name) when the note is a document — "لخص الملف" as a
    # topic makes the model explain the phrase instead of
    # summarising the document.
    if note is not None and note.get("doc_id"):
        lang = "Arabic" if is_arabic(message or topic) else "English"
        prompt_topic = note["key"]
    elif note is not None:
        # Reply language follows the student's message, not the
        # note: an Arabic question about an English note is
        # answered in Arabic (the note's language decided it
        # before the per-message language rule).
        lang = "Arabic" if is_arabic(message or topic) else "English"
        prompt_topic = topic
    else:
        # §103: the reply language follows the student's
        # MESSAGE, not the topic — the live tutor answer came
        # back in English to an Arabic question because the
        # topic was the English subject name ("Foundational
        # Essentials: Linear Algebra"). The topic is only the
        # fallback when the message is empty.
        lang = "Arabic" if is_arabic(message or topic) else "English"
        prompt_topic = topic
    # §103: the terminology lines for the technical terms this
    # topic and message actually mention (empty unless one is
    # named) — so the model copies the correct Arabic rendering
    # instead of inventing one ("المقاييس" for Eigenvector).
    glossary = _glossary_note(f"{topic} {message}")
    glossary_block = ("\n" + glossary) if glossary else ""
    # §perf (with_check): the merged check question — one JSON
    # key more, and the focus line the question must obey. The
    # note branch adds the only-from-the-notes rule the old
    # _llm_quiz note branch carried.
    check_keys = (", check_question (an object with question "
                  "(string), options (list of exactly 4 strings), "
                  "correct (0-based index, 0-3), explanation "
                  "(string))") if with_check else ""
    check_line = ""
    if with_check:
        check_line = (
            " Also include ONE check question as check_question: "
            "it must test understanding of the definition you "
            "just wrote — what it means, why it works, how to "
            "use it — NOT about which item from a list of "
            "applications or examples it covers, and NOT a "
            "question whose stem refers to a list ('which of "
            "the following', 'التالية') without the list itself "
            "in the stem. The question must be self-contained: "
            "a student reading only the question and its "
            "options must be able to answer it.")
        if note is not None:
            check_line += (" The check question must come only "
                           "from the source notes, like the "
                           "explanation.")
    # §106: a learn-path stage is taught as a concept OF its
    # parent topic — the model is told so in the prompt, so a
    # stage name that also exists as a school topic (variables,
    # equations) is still taught with this topic's vocabulary
    # and ideas. Plain explanations pass nothing here.
    context_line = ""
    if context_topic:
        context_line = (
            f" This is one stage of a zero-to-hero learning path "
            f"on '{context_topic}': teach it as a concept of "
            f"{context_topic}, using that topic's vocabulary and "
            f"ideas — not as a standalone school topic.")
    if note is not None:
        prompt = (
            "Explain the topic below for a student, using ONLY the "
            "information in the source notes. Do not add facts that "
            "are not in the notes. If the notes do not cover "
            "something, say so instead of inventing it. Return JSON "
            "with keys definition (string), key_points (list of "
            "strings), example (string), common_mistake (string)"
            f"{check_keys}; keep it short.{check_line} {context_line}"
            f"{_lang_instruction(lang, 'explanation')}{glossary_block}\n"
            f"Source notes ({note['key']}):\n{note['text']}\n"
            f"Topic: {prompt_topic}")
    else:
        prompt = (
            "Explain the topic below for a student. Return JSON with "
            "keys definition (string), key_points (list of strings), "
            "example (string), common_mistake (string)"
            f"{check_keys}. Do not "
            "invent facts you are unsure of; keep it short."
            f"{check_line} {context_line}"
            f"{_lang_instruction(lang, 'explanation')}{glossary_block}\n"
            f"Topic: {topic}")
    thinking: str | None = None
    deepthink_used = False
    if reasoning:
        # §102: the echo reference is the instruction half of
        # this prompt — the lines before the source notes (plus
        # the "Source notes (...):" header, which is prompt
        # scaffolding) or before the Topic line when there is no
        # note. The note body and the topic are data: thinking
        # that restates them is reasoning about the question,
        # not an echo, so they stay out of the reference.
        if note is not None:
            echo_ref = (prompt.split("Source notes (")[0]
                        + f"Source notes ({note['key']}):")
        else:
            echo_ref = prompt.split("\nTopic:")[0]
        data, thinking, deepthink_used = _llm_json_reasoning(
            prompt, echo_ref=echo_ref)
    else:
        data = _llm_json(prompt)
    for key in ("definition", "key_points", "example", "common_mistake"):
        if key not in data:
            raise ValueError(f"LLM explanation is missing key '{key}'")
    if not isinstance(data["key_points"], list) or not data["key_points"]:
        raise ValueError("LLM explanation key_points must be a non-empty list")
    # Display topic: when the document itself is the topic (empty
    # topic), the heading names the file instead of being blank.
    display_topic = topic or (note["key"] if note is not None
                              and note.get("doc_id") else "")
    out = {"topic": display_topic, "definition": data["definition"],
           "key_points": [str(p) for p in data["key_points"]],
           "example": data["example"],
           "common_mistake": data["common_mistake"],
           "grounded": note is not None,
           "source": note["key"] if note is not None else None}
    if with_check:
        # Raw, unvalidated — the caller rule-checks it
        # (_rule_check_check_question) and falls back to the
        # bank when it is missing or malformed; a bad question
        # never fails the explanation.
        out["check_question"] = data.get("check_question")
    if reasoning:
        out["thinking"] = thinking
        out["deepthink_used"] = deepthink_used
        out["deepthink_status"] = (
            "ok" if deepthink_used and thinking else
            "no_thinking" if deepthink_used else "reasoning_failed")
    return out


def _llm_plan(topic: str, note: dict, days: int, level: str,
              message: str = "") -> dict:
    """Build a study plan from an uploaded document with the LLM.
    The plan's day topics come from the document's own contents
    (its opening — table of contents, introduction, first
    chapters), not from the generic template: a plan for a book
    must name what is actually in the book. Returns the plan in
    the tool's shape, with 'grounded' (True) and 'source' (the
    file name). Raises on an invalid answer (the caller falls
    back to the template). `message` is the student's raw
    message, used for the reply language when the topic is empty
    (the document itself is the topic)."""
    # Reply language follows the student's message (the topic),
    # as in _llm_explain for documents; the topic the model is
    # asked about is the document itself (its file name).
    lang = "Arabic" if is_arabic(message or topic) else "English"
    context = note["text"][:6000]
    prompt = (
        "Build a study plan for a student from the document below. "
        "Each day's topic must come from what is actually in the "
        "document (its chapters, sections, or ideas) — do not invent "
        "topics the document does not cover. Return JSON with keys "
        "topic (string), days (number), level (string), plan (a list "
        "of one object per day, each with day (number), topic "
        "(string), activities (list of 3 strings), review (string)), "
        "tip (string). "
        f"{_lang_instruction(lang, 'plan')}\n"
        f"Document ({note['title']}):\n{context}\n"
        f"Topic: {note['title']}\n"
        f"Days: {days}\n"
        f"Level: {level}")
    data = _llm_json(prompt)
    plan_days = data.get("plan")
    if (not isinstance(plan_days, list) or len(plan_days) != days
            or any(not isinstance(d, dict) or not d.get("topic")
                   or not isinstance(d.get("activities"), list)
                   or not d["activities"] for d in plan_days)):
        raise ValueError("LLM plan has the wrong shape")
    # Display topic: when the document itself is the topic (empty
    # topic), the heading names the file instead of being blank.
    display_topic = topic or note["title"]
    return {"topic": display_topic, "days": days, "level": level,
            "plan": [{"day": d.get("day", i + 1),
                      "topic": str(d["topic"]),
                      "activities": [str(a) for a in d["activities"]],
                      "review": str(d.get("review") or "")}
                     for i, d in enumerate(plan_days)],
            "tip": str(data.get("tip") or ""),
            "grounded": True, "source": note["title"], "verified": False}


def _llm_grade(question: dict, student_text: str) -> dict:
    """Grade a free-text answer with the LLM (temperature 0, JSON).

    Returns {"correct": bool, "feedback": str}. Correct is true
    when the student's answer means the same as the correct option,
    even if worded differently. Raises on an invalid answer (the
    caller asks for a letter instead). The feedback is written in
    the question's language — the quiz's language — so an Arabic
    quiz is graded with Arabic feedback."""
    options = "\n".join(
        f"  {chr(97 + i)}) {o}" for i, o in enumerate(question["options"]))
    lang = "Arabic" if is_arabic(question["question"]) else "English"
    data = _llm_json(
        "Grade the student's free-text answer to this multiple-choice "
        "question. Return JSON only: {\"correct\": true/false, "
        "\"feedback\": \"one short sentence\"}. correct is true when "
        "the student's answer means the same as the correct option, "
        "even if it is worded differently. Do not mark a vague or "
        "unrelated answer correct. "
        f"{_lang_instruction(lang, 'feedback')}\n"
        f"Question: {question['question']}\n{options}\n"
        f"Correct option: {chr(97 + question['correct'])}) "
        f"{question['options'][question['correct']]}\n"
        f"Student's answer: {student_text}")
    if not isinstance(data.get("correct"), bool) \
            or not isinstance(data.get("feedback"), str):
        raise ValueError("LLM grade has the wrong shape")
    return data


def _llm_quiz(topic: str, note: dict | None = None,
              message: str = "", count: int = 10,
              focus: str | None = None) -> dict:
    """Generate a quiz with the LLM. When a source note is given,
    the questions must come ONLY from it — the quiz is grounded in
    the note. Returns the quiz with 'grounded' (bool) and 'source'
    (note key or None). `message` is the student's raw message,
    used for the reply language when the topic is empty (the
    document itself is the topic). `count` is how many questions
    the student asked for (§88: _requested_quiz_count, default
    10) — the model is asked for exactly that many, and the
    result is validated against it. `focus` (§103) is the idea
    just taught (usually the explanation's definition): when
    given, the questions must test understanding of THAT idea,
    not recall of a list — the live tutor check question asked
    which field from the applications list, which tests nothing
    about the concept itself."""
    # Reply language: as in _llm_explain — for a session
    # document the question's language decides, otherwise the
    # note's language does. The topic the model is asked about
    # is the document itself when the note is one.
    if note is not None and note.get("doc_id"):
        lang = "Arabic" if is_arabic(message or topic) else "English"
        prompt_topic = note["key"]
    elif note is not None:
        # Reply language follows the student's message, not the
        # note — as in _llm_explain.
        lang = "Arabic" if is_arabic(message or topic) else "English"
        prompt_topic = topic
    else:
        # §103: as in _llm_explain — the message decides the
        # language, not the topic (an English topic name must
        # never flip an Arabic question into an English quiz).
        lang = "Arabic" if is_arabic(message or topic) else "English"
        prompt_topic = topic
    # §103: the focus (the idea just taught) and the
    # terminology lines for the terms named here.
    focus_line = ""
    if focus:
        focus_line = (
            " The questions must test understanding of this idea: "
            f"{focus}. Ask about the idea itself — what it means, "
            "why it works, how to use it — NOT about which item "
            "from a list of applications or examples it covers, "
            "and NOT a question whose stem refers to a list "
            "('which of the following', 'التالية') without the "
            "list itself in the stem. Every question must be "
            "self-contained: a student reading only the question "
            "and its options must be able to answer it.")
    glossary = _glossary_note(f"{topic} {message} {focus or ''}")
    glossary_block = ("\n" + glossary) if glossary else ""
    if note is not None:
        prompt = (
            f"Write {count} multiple-choice questions on the topic "
            "below for a student, using ONLY the information in "
            "the source notes. Do not ask about facts that are not "
            "in the notes. Return JSON with key questions: a list "
            f"of exactly {count} objects, each with question "
            "(string), options (list of exactly 4 strings), "
            "correct (0-based index, 0-3), explanation (string). "
            f"{_lang_instruction(lang, 'questions')}{focus_line}"
            f"{glossary_block}\n"
            f"Source notes ({note['key']}):\n{note['text']}\n"
            f"Topic: {prompt_topic}")
    else:
        prompt = (
            f"Write {count} multiple-choice questions on the topic "
            "below for a student. Return JSON with key questions: "
            f"a list of exactly {count} objects, each with "
            "question (string), options (list of exactly 4 "
            "strings), correct (0-based index, 0-3), explanation "
            "(string). Do not invent facts you are unsure of. "
            f"{_lang_instruction(lang, 'questions')}{focus_line}"
            f"{glossary_block}"
            "\nTopic: " + topic)
    data = _llm_json(prompt)
    questions = data.get("questions")
    if not isinstance(questions, list) or len(questions) != count:
        raise ValueError(
            f"LLM quiz must contain exactly {count} questions")
    for q in questions:
        if not isinstance(q, dict) or not isinstance(q.get("options"), list) \
                or len(q["options"]) != 4 \
                or q.get("correct") not in (0, 1, 2, 3) \
                or not q.get("question") or not q.get("explanation"):
            raise ValueError("LLM quiz question has the wrong shape")
    # Display topic: when the document itself is the topic (empty
    # topic), the quiz names the file instead of being blank.
    display_topic = topic or (note["key"] if note is not None
                              and note.get("doc_id") else "")
    return {"topic": display_topic, "questions": questions, "bank": "llm",
            "grounded": note is not None,
            "source": note["key"] if note is not None else None}


_DANGLING_STEM_RE = re.compile(
    r"(التالية|التالي|مما يلي|مما يأتي|من التالي|من التالية|"
    r"which of the following|the following)\s*[:؟?]?\s*$",
    re.IGNORECASE)


def _check_question_self_contained(question: str) -> bool:
    """§103: a check/quiz question must be self-contained — a
    stem that only points at a list ("which of the following",
    "التالية") or is too short to ask anything is dropped at
    verification, and the bank supplies the replacement. A stem
    that NAMES the list it refers to ("which of the following
    applications is ...") is fine — the test is on the bare
    pointer, not the phrase."""
    stem = (question or "").strip()
    if len(stem) < 8:
        return False
    return _DANGLING_STEM_RE.search(stem) is None


def _verify_quiz(quiz: dict, note: dict | None = None) -> dict:
    """Verify an LLM-generated quiz by asking the LLM to answer its
    own questions independently — one call for all questions, no
    hint of the stored answers — then dropping any question whose
    stored correct answer disagrees with the fresh answer, or
    which has NO correct option at all (§96, F4: a question whose
    options do not include the true answer cannot be fixed by
    re-answering — the fresh answer must still pick one, so the
    key can look right while the question is wrong. The verifier
    therefore also judges, per question, whether any option is
    actually correct). Returns the quiz with 'verified' (kept
    count) and 'dropped' counts. When a source note is given, the
    re-answer is grounded in the same note, so a question whose
    key contradicts the note is dropped too. Raises when the
    verification answer itself is invalid (the caller keeps the
    generated quiz unverified). The same model checking itself
    cannot catch a fact it consistently believes, so this catches
    slips and mismatched keys, not all factual errors — see the
    evaluation for the honest limit."""
    # §103: a question whose stem only points at a list — the
    # live tutor check question was the bare stem "التالية:"
    # with four options and no referent — is dropped before
    # verification, not verified: it is unanswerable on its
    # own. When every question dangles, the quiz comes back
    # empty and the caller falls back to the deterministic bank.
    questions = [q for q in quiz["questions"]
                 if _check_question_self_contained(
                     q.get("question") or "")]
    stem_dropped = len(quiz["questions"]) - len(questions)
    if not questions:
        quiz = dict(quiz)
        quiz["questions"] = []
        quiz["verified"] = 0
        quiz["dropped"] = stem_dropped
        return quiz
    lines = []
    for i, q in enumerate(questions):
        lines.append(f"Q{i + 1}: {q['question']}")
        for j, opt in enumerate(q["options"]):
            lines.append(f"  {chr(97 + j)}) {opt}")
    data = _llm_json(
        "Answer each multiple-choice question below by yourself"
        + (" using ONLY the source notes below"
           f"\nSource notes ({note['key']}):\n{note['text']}"
           if note is not None else "")
        + ". Also judge, for each question, whether any of its "
          "options is actually correct — a question whose options "
          "do not include the right answer has none. Return JSON "
          "only: {\"answers\": [index, ...], \"has_correct\": "
          "[true/false, ...]} with one 0-based index and one "
          "boolean per question, in order.\n" + "\n".join(lines),
        min_interval=2.0)
    answers = data.get("answers")
    if (not isinstance(answers, list) or len(answers) != len(questions)
            or any(a not in (0, 1, 2, 3) for a in answers)):
        raise ValueError("LLM quiz verification has the wrong shape")
    # has_correct is new (§96, F4): an older verification stub
    # that returns only "answers" is treated as "every question
    # has a correct option" — the check is fail-open, never a
    # reason to drop a question on a stale answer shape.
    has_correct = data.get("has_correct")
    if (not isinstance(has_correct, list)
            or len(has_correct) != len(questions)
            or any(v not in (True, False) for v in has_correct)):
        has_correct = [True] * len(questions)
    kept, dropped = [], 0
    for q, a, ok in zip(questions, answers, has_correct):
        if a == q["correct"] and ok:
            kept.append(q)
        else:
            dropped += 1
    quiz = dict(quiz)
    quiz["questions"] = kept
    quiz["verified"] = len(kept)
    quiz["dropped"] = dropped + stem_dropped
    return quiz


_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?؟])\s+(?=[A-Z0-9\"“\u0600-\u06FF])")


def _split_sentences(text: str) -> list:
    """Split short explanation text into sentences (a definition or
    key point is usually one sentence; a key point can be two).
    Works for English and Arabic: Arabic sentences end with . or ؟
    and start with an Arabic letter, so both are in the split
    pattern — without them a multi-sentence Arabic key point would
    be verified as one un-splittable block."""
    return [s.strip() for s in
            _SENTENCE_SPLIT_RE.split((text or "").strip()) if s.strip()]


class _CoreDroppedError(ValueError):
    """Verification dropped a core part of the explanation
    (definition, all key points, example or common mistake)."""


def _verify_explanation(exp: dict, note: dict) -> dict:
    """Verify an LLM-generated explanation sentence by sentence
    against the same source note it was generated from — one LLM
    call, no hint of which sentences are suspect. A sentence the
    note does not support is dropped; a key point that loses all
    its sentences is dropped too. If the definition, the key
    points, the example or the common mistake ends up empty, the
    explanation is not trusted and _CoreDroppedError is raised
    (the caller falls back to the template). Returns the cleaned
    explanation with 'verified' (True) and 'dropped' (count).
    Raises on an invalid verification answer (the caller keeps the
    generated explanation unverified). The same model checking
    itself cannot catch a fact it consistently believes — like the
    quiz check, this catches slips and off-note additions, not
    every factual error; grounding is the real fix for that."""
    fields = [("definition", [exp["definition"]]),
              ("key_points", list(exp["key_points"])),
              ("example", [exp["example"]]),
              ("common_mistake", [exp["common_mistake"]])]
    items = []  # (field, item index, sentence)
    for field, values in fields:
        for i, value in enumerate(values):
            for s in _split_sentences(value):
                items.append((field, i, s))
    lines = [f"{n + 1}. {s}" for n, (_, _, s) in enumerate(items)]
    data = _llm_json(
        "For each numbered sentence below, say whether it is "
        "supported by the source notes. A sentence is supported if "
        "the notes state it, or if it follows directly from them. "
        "A rewording of a note fact counts as supported — do not "
        "mark a sentence unsupported just because it uses "
        "different words. A sentence that adds a fact not in the "
        "notes, or that contradicts the notes, is unsupported. "
        "Return JSON only: {\"verdicts\": [true, false, ...]} with "
        "one boolean per sentence, in order.\n"
        f"Source notes ({note['key']}):\n{note['text']}\n"
        "Sentences:\n" + "\n".join(lines),
        min_interval=2.0)
    verdicts = data.get("verdicts")
    if (not isinstance(verdicts, list) or len(verdicts) != len(items)
            or any(v not in (True, False) for v in verdicts)):
        raise ValueError("LLM explanation verification has the wrong shape")
    kept: dict = {}
    dropped = 0
    for (field, i, s), ok in zip(items, verdicts):
        if ok:
            kept.setdefault(field, {}).setdefault(i, []).append(s)
        else:
            dropped += 1
    definition = " ".join(kept.get("definition", {}).get(0, []))
    key_points = [" ".join(v) for _, v in sorted(
        kept.get("key_points", {}).items())]
    example = " ".join(kept.get("example", {}).get(0, []))
    common_mistake = " ".join(kept.get("common_mistake", {}).get(0, []))
    if not definition or not key_points or not example \
            or not common_mistake:
        raise _CoreDroppedError(
            "verification dropped a core part of the explanation")
    out = dict(exp)
    out.update({"definition": definition, "key_points": key_points,
                "example": example, "common_mistake": common_mistake,
                "verified": True, "dropped": dropped})
    return out


# §perf: the deterministic template's signature phrases — an LLM
# explanation that repeats them is the generic template wearing
# an LLM's voice, not an explanation of the topic (see
# tools.explain_topic's generic branches).
_TEMPLATE_PHRASES = (
    "هو الموضوع الذي سألت عنه",
    "is the topic you asked about",
)


def _rule_check_explanation(exp: dict) -> None:
    """§perf: the rule-based replacement for the _verify_explanation
    LLM pass in the tutor explain turn (plan §3.5a — the merge
    saves the second LLM call and its ~7 s throttle wait). What
    rules CAN check: every core part is present and non-empty
    (definition, key points, example, common mistake) and the
    text does not repeat the generic template. What they CANNOT
    check — and the honest limit of this change — is whether
    each sentence is supported by the source note: a fluent but
    off-note sentence now passes, where the LLM verifier used
    to drop it. Raises _CoreDroppedError on a core failure, the
    same signal the LLM verdict used to raise, so the caller's
    handling (§101: keep a web/doc-grounded explanation
    grounded but unverified; template for a curated note) is
    unchanged."""
    for field in ("definition", "example", "common_mistake"):
        value = exp.get(field)
        if not isinstance(value, str) or not value.strip():
            raise _CoreDroppedError(
                f"rule check: explanation {field} is empty")
    key_points = exp.get("key_points")
    if (not isinstance(key_points, list) or not key_points
            or any(not isinstance(p, str) or not p.strip()
                   for p in key_points)):
        raise _CoreDroppedError(
            "rule check: explanation key_points is empty")
    text = " ".join([exp["definition"], *key_points,
                     exp["example"], exp["common_mistake"]]).lower()
    for phrase in _TEMPLATE_PHRASES:
        if phrase.lower() in text:
            raise _CoreDroppedError(
                "rule check: explanation repeats the generic "
                "template")


def _rule_check_check_question(candidate, grounded: bool) \
        -> dict | None:
    """§perf: the rule-based replacement for the _verify_quiz
    LLM pass on the tutor's ONE check question (plan §3.5a).
    Validates the merged candidate (or a fresh _llm_quiz
    question): a self-contained stem
    (_check_question_self_contained, §103 — a stem that only
    points at a list is unanswerable on its own), exactly 4
    distinct non-empty options, a correct index among them,
    and a non-empty explanation; on an ungrounded turn the
    question must not cite sources (§101 — the bank is
    source-free by construction, and a generated question that
    still cites sources is dropped for it). Returns the
    cleaned question dict, or None — the caller falls back to
    the deterministic bank, never to another LLM call."""
    if not isinstance(candidate, dict):
        return None
    question = candidate.get("question")
    options = candidate.get("options")
    correct = candidate.get("correct")
    explanation = candidate.get("explanation")
    if not isinstance(question, str) or not question.strip():
        return None
    if not _check_question_self_contained(question):
        return None
    if (not isinstance(options, list) or len(options) != 4
            or any(not isinstance(o, str) or not o.strip()
                   for o in options)
            or len({o.strip() for o in options}) != 4):
        return None
    if (not isinstance(correct, int) or isinstance(correct, bool)
            or correct not in (0, 1, 2, 3)):
        return None
    if not isinstance(explanation, str) or not explanation.strip():
        return None
    if not grounded and _question_cites_sources(question):
        return None
    return {"question": question.strip(),
            "options": [o.strip() for o in options],
            "correct": correct,
            "explanation": explanation.strip()}


def _format_plan(plan: dict, message: str = "") -> str:
    """Render a study plan as a markdown table (§94: the old
    renderer emitted an English bullet list — "Day 1: ..." — so
    no study plan ever showed a table, whatever the tutor was
    asked. The plan is structured data (template or LLM JSON),
    so the table is produced HERE, the one rendering point for
    every plan path — tutor action and notebook Studio alike —
    not by asking the model for markdown).

    Columns are اليوم | الموضوع | المهمة in the message's
    language (Day | Topic | Task in English), one row per
    activity plus a review row per day. A "|" inside cell text
    is replaced with ｜ so a cell can never split the table,
    and newlines collapse to spaces — the §91 md() renderer
    needs a header row + separator row + "|" rows, nothing
    else."""
    ar = is_arabic(message or plan.get("topic") or "")

    def cell(value) -> str:
        return str(value or "").replace("|", "｜").replace(
            "\n", " ").strip()

    if ar:
        level = {"beginner": "مبتدئ", "intermediate": "متوسط",
                 "advanced": "متقدم"}.get(plan["level"], plan["level"])
        lines = [f"إليك خطة الدراسة لـ {plan['topic']} لمدة "
                 f"{plan['days']} أيام (مستوى {level}):",
                 "",
                 "| اليوم | الموضوع | المهمة |",
                 "| --- | --- | --- |"]
        for day in plan["plan"]:
            for act in day["activities"]:
                lines.append(f"| {day['day']} | {cell(day['topic'])} "
                             f"| {cell(act)} |")
            lines.append(f"| {day['day']} | {cell(day['topic'])} "
                         f"| مراجعة: {cell(day['review'])} |")
        lines.append("")
        lines.append(f"نصيحة: {plan['tip']}")
        return "\n".join(lines)
    lines = [f"Here is your {plan['days']}-day study plan for "
             f"{plan['topic']} ({plan['level']} level):",
             "",
             "| Day | Topic | Task |",
             "| --- | --- | --- |"]
    for day in plan["plan"]:
        for act in day["activities"]:
            lines.append(f"| {day['day']} | {cell(day['topic'])} "
                         f"| {cell(act)} |")
        lines.append(f"| {day['day']} | {cell(day['topic'])} "
                     f"| Review: {cell(day['review'])} |")
    lines.append("")
    lines.append(f"Tip: {plan['tip']}")
    return "\n".join(lines)


def _format_explanation(exp: dict) -> str:
    """Render an explanation as text. Labels follow the
    explanation's language: an Arabic explanation gets Arabic
    labels, so the reply reads as one language, not a mix."""
    if is_arabic(exp.get("definition") or "") \
            or is_arabic(exp.get("topic") or ""):
        lines = [f"{exp['topic']} — باختصار:",
                 f"\n{exp['definition']}",
                 "\nالنقاط الأساسية:"]
        lines += [f"  - {p}" for p in exp["key_points"]]
        lines.append(f"\nمثال: {exp['example']}")
        lines.append(f"\nخطأ شائع: {exp['common_mistake']}")
        return "\n".join(lines)
    lines = [f"{exp['topic'].title()} — in short:",
             f"\n{exp['definition']}",
             "\nKey points:"]
    lines += [f"  - {p}" for p in exp["key_points"]]
    lines.append(f"\nExample: {exp['example']}")
    lines.append(f"\nCommon mistake: {exp['common_mistake']}")
    return "\n".join(lines)


def _format_question(question: dict, number: int) -> str:
    if is_arabic(question.get("question") or ""):
        lines = [f"السؤال {number}: {question['question']}"]
        for i, opt in enumerate(question["options"]):
            lines.append(f"  {chr(97 + i)}) {opt}")
        lines.append("أجب بحرف الإجابة (a أو b أو c أو d).")
        return "\n".join(lines)
    lines = [f"Question {number}: {question['question']}"]
    for i, opt in enumerate(question["options"]):
        lines.append(f"  {chr(97 + i)}) {opt}")
    lines.append("Reply with the letter of your answer (a, b, c or d).")
    return "\n".join(lines)


def _new_trace(state: dict) -> "_Trace":
    """A trace object continuing the steps already in the state
    (nodes share one trace per turn; the cap is MAX_STEPS)."""
    trace = _Trace()
    trace.steps = list(state.get("trace") or [])
    return trace


def _graceful_error(trace: "_Trace", exc: Exception) -> dict:
    """The ToolError outcome, shared by every tool node: the tool
    failed even after one retry, so stop instead of looping and
    tell the student what to do."""
    trace.add("graceful_error",
              "the tool failed even after one retry, so I stop "
              "instead of looping and tell the student what to do")
    return {
        "reply": (f"Sorry — something went wrong while I was working on "
                  f"that ({exc}). Nothing was lost: your session is "
                  f"still here. Please try again, or rephrase your "
                  f"request — for example, ask for the plan or quiz "
                  f"again with the topic named."),
        "data": {"error": str(exc)},
        "mode": "rule-based-fallback",
        "trace": trace.steps,
    }


def _node_route(state: dict) -> dict:
    """Route node: pending-clarification completion, then the
    keyword rules, then (only when the rules cannot decide) the LLM
    router — with the exact-match cache. Sets intent / topic /
    router and the router trace steps."""
    trace = _new_trace(state)
    clean = state["message"]
    # §94: the router reads the stray-token-free copy (see
    # classify_message) — a "Quiz 7:" label or "(test)" aside
    # must not flip the routing. The original message is kept
    # for the LLM router and for history.
    routed = strip_stray_tokens(clean)
    session = state  # the graph state IS the session
    chat_mode = state.get("chat_mode") or "free"
    if chat_mode == "quiz":
        # Unified quiz mode: the same quiz engine as the tutor
        # (_node_quiz / _node_grade, current_quiz in the session
        # state), but the mode itself decides the intent — no
        # keyword router needed. While a quiz is active, any
        # message that is not a fresh quiz request on a new topic
        # is an answer attempt; otherwise the message (or the
        # session's last topic, or the uploaded document) starts
        # a quiz; with no topic at all, clarify asks for one.
        # A pending clarification (topic supplied after the
        # ask) completes exactly like the tutor's.
        pending = state.get("pending_clarification")
        if pending and not _has_strong_intent(routed):
            pending_topic = extract_topic(clean)
            if pending_topic:
                trace.add("router",
                          "pending clarification completed: the "
                          f"student supplied the quiz topic "
                          f"'{pending_topic}' (deterministic rule, "
                          "not the LLM)")
                return {"intent": "generate_quiz",
                        "topic": pending_topic, "router": "keyword",
                        "pending_clarification": None,
                        "trace": trace.steps}
        norm = _norm_ar(routed.lower())
        quiz_topic = extract_topic(clean) or ""
        # §96 (P2-2): an explicit quiz-request phrase ALWAYS wins
        # over grading — even on the same topic as the active
        # quiz. A student re-asking "اختبرني في الكسور" mid-quiz
        # wants a fresh quiz, not to have the request graded as
        # an answer; the old same-topic condition swallowed the
        # request and graded it instead.
        fresh_request = (
            (any(_norm_ar(w) in norm for w in _QUIZ_WORDS)
             or _QUIZ_REQUEST_RE_EN.search(routed.lower()) is not None
             or _QUIZ_REQUEST_RE_AR.search(norm) is not None)
            and bool(quiz_topic))
        if _quiz_active(state) and not fresh_request:
            trace.add("router",
                      "quiz mode: a quiz is active and the message "
                      "is not a fresh quiz request, so it is graded "
                      "as an answer (deterministic rule, not the LLM)")
            return {"intent": "evaluate_answer",
                    "topic": state.get("last_topic") or "",
                    "router": "keyword", "trace": trace.steps}
        topic = (quiz_topic or state.get("last_topic") or "")
        if topic or has_session_doc(state.get("session_id") or ""):
            label = topic or "the uploaded document"
            trace.add("router",
                      f"quiz mode: starting a quiz on '{label}' "
                      "(deterministic rule, not the LLM)")
            return {"intent": "generate_quiz", "topic": topic,
                    "router": "keyword", "trace": trace.steps}
        trace.add("router",
                  "quiz mode: no topic to quiz on, so I ask for "
                  "one instead of guessing (deterministic rule, "
                  "not the LLM)")
        return {"intent": "clarify", "topic": "",
                "router": "keyword", "trace": trace.steps}
    if state.get("free") and chat_mode != "tutor":
        # Free chat: no TUTOR router — no greeting trap, no
        # clarification, no "unknown". The message is answered
        # directly by the free node (the unified chat screen's
        # mode), whose own router (decision 74-fix) decides the
        # tool policy there. The tutor section never sets this
        # flag.
        trace.add("free_chat",
                  "free chat: the tutor router is skipped — the "
                  "message is answered directly, whatever it is")
        return {"intent": "free_chat", "topic": "",
                "router": "free", "trace": trace.steps}
    pending = state.get("pending_clarification")
    intent = topic = reason = None
    router_used = "keyword"
    updates: dict = {}
    if pending and not _has_strong_intent(routed):
        pending_topic = extract_topic(clean)
        if pending_topic:
            intent = pending.get("intent") or "study_plan"
            topic = pending_topic
            reason = ("pending clarification completed: the student "
                      f"supplied the missing topic '{pending_topic}' "
                      f"for the pending {intent}")
            trace.add("router",
                      reason + " (deterministic rule, not the LLM)")
            updates["pending_clarification"] = None
    if intent is None:
        intent, topic, reason = classify_message(clean, session)
        trace.add("router",
                  f"intent={intent}: {reason} (deterministic rule, "
                  "not the LLM)")
        # The LLM router runs only when the rules could not decide
        # the intent: `unknown`, or `clarify` where the rules found
        # a topic but no intent ("Could you go over gravity?").
        # It never runs when the rules already know the intent, and
        # never when a clarification is only missing a topic
        # ("make a quiz") — the LLM must not invent one.
        needs_llm = (intent == "unknown"
                     or (intent == "clarify" and topic
                         and not _has_strong_intent(routed)))
        if needs_llm and llm.available():
            # Keyword rules found nothing: one constrained LLM call
            # may route the paraphrase. Any failure or invalid
            # answer keeps the keyword result — the LLM never
            # invents an intent for a message with none, and it
            # never overrides a rule that already decided. A
            # repeated message in the same session context reuses
            # the cached decision instead of calling.
            cache_key = _router_cache_key(clean, session)
            cached = _ROUTER_CACHE.get(cache_key)
            if cached is not None:
                intent, topic = cached
                router_used = "llm"
                trace.add("llm_router_cached",
                          f"intent={intent}: same message and session "
                          "context as before, so the cached LLM "
                          "decision is reused (no LLM call)")
            else:
                try:
                    llm_intent, llm_topic = _llm_classify(clean, session)
                    session_topic = session.get("last_topic") or ""
                    if llm_intent in ("study_plan", "explain_topic",
                                      "generate_quiz", "learn_path"):
                        # §102: the LLM's topic, the keyword
                        # topic, or the message's own subject —
                        # the session topic only for a genuine
                        # follow-up (see _resolve_topic).
                        use_topic = _resolve_topic(
                            llm_topic or topic, routed, session_topic)
                        if not use_topic:
                            llm_intent, llm_topic = "clarify", ""
                        else:
                            llm_topic = use_topic
                    intent, topic = llm_intent, llm_topic
                    router_used = "llm"
                    if len(_ROUTER_CACHE) >= _ROUTER_CACHE_MAX:
                        _ROUTER_CACHE.pop(next(iter(_ROUTER_CACHE)))
                    _ROUTER_CACHE[cache_key] = (intent, topic)
                    trace.add("llm_router",
                              f"intent={intent}: keyword rules could not "
                              "decide the intent, so the LLM classified it "
                              f"(topic={topic!r})")
                except Exception as exc:  # noqa: BLE001 - keep keyword result
                    trace.add("llm_router_failed",
                              f"LLM routing failed ({exc}); keeping the "
                              f"keyword result '{intent}'")
        if intent != "clarify":
            updates["pending_clarification"] = None
    updates.update({"intent": intent, "topic": topic,
                    "router": router_used, "trace": trace.steps})
    return updates


def _route_to_node(state: dict) -> str:
    """Conditional edge from the route node: the intent selects the
    action node."""
    return state.get("intent") or "unknown"


def _node_greet(state: dict) -> dict:
    trace = _new_trace(state)
    trace.add("greeting", "no tool needed for a greeting")
    if is_arabic(state.get("message") or ""):
        reply = ("أهلاً! أقدر أساعدك في المذاكرة. اطلب مني خطة "
                 "دراسة أو شرح موضوع أو اختبار — مثلاً: 'اعمل خطة "
                 "دراسة للتمثيل الضوئي لمدة 3 أيام' أو 'اشرح "
                 "الجاذبية' أو 'اختبرني في الجبر'.")
    else:
        reply = ("Hi! I can help you study. Ask me for a study "
                 "plan, an explanation, or a quiz — for example: "
                 "'Make a study plan for photosynthesis over 3 "
                 "days', 'Explain gravity', or 'Quiz me on algebra'.")
    return {
        "reply": reply,
        "trace": trace.steps,
    }


def _node_unknown(state: dict) -> dict:
    trace = _new_trace(state)
    trace.add("unknown", "no intent matched, so no tool is selected")
    # Fix round 86: a bare quiz answer ("a", "B", " c ") with no
    # quiz active in this thread is not a mystery message — it is
    # an answer to a quiz this thread does not have. The quiz
    # state lives in the server's per-instance SQLite
    # checkpointer, so a turn that lands on a fresh instance
    # finds no quiz; the parser itself already grades bare
    # letters fine when the quiz IS active (proven by test).
    # Say so plainly instead of the generic unknown reply, so
    # the student re-asks for the quiz instead of wondering
    # what the tutor did not understand. The language follows
    # the message or, for a bare letter, the session's topic.
    if _ANSWER_RE.search(state.get("message") or ""):
        ar = is_arabic(state.get("message") or "") or is_arabic(
            state.get("last_topic") or "")
        trace.add("unknown_no_quiz",
                  "the message looks like a quiz answer but no "
                  "quiz is active in this thread, so I say so "
                  "instead of the generic unknown reply")
        reply = ("مفيش اختبار شغال دلوقتي. اطلب اختبار جديد — "
                 "مثلاً: 'اختبرني في التمثيل الضوئي' — وبعدها "
                 "جاوب بحرف الإجابة.") if ar else \
            ("There is no active quiz right now. Ask me for a "
             "quiz first — for example 'Quiz me on "
             "photosynthesis' — then answer with the letter.")
        return {"reply": reply, "trace": trace.steps}
    if is_arabic(state.get("message") or ""):
        reply = ("مش متأكد قصدك إيه بالظبط. أقدر أعمل خطة دراسة، "
                 "أو أشرح موضوع، أو أعملك اختبار، أو أصحح إجابتك "
                 "في الاختبار. جرّب حاجة زي 'اشرح التمثيل الضوئي' "
                 "أو 'اختبرني في الكسور'.")
    else:
        reply = ("I am not sure what you mean by that. I can make "
                 "a study plan, explain a topic, quiz you, or check "
                 "your answer to a quiz question. Try something "
                 "like 'Explain photosynthesis' or 'Quiz me on "
                 "fractions'.")
    return {
        "reply": reply,
        "trace": trace.steps,
    }


# Decision 67: a grounded answer came back entirely in English
# to an Arabic question (live check 2026-12-04) — the old "in the
# user's language" phrase was too soft to hold. The language rule
# is now a standalone, unmissable instruction, first in
# _GROUNDED_FORMAT and in the free-chat system prompts: answer in
# the SAME language as the user's message, never switching.
# Honest limit: a prompt instruction reduces the slips but cannot
# guarantee 100% (model non-determinism).
_LANGUAGE_RULE = (
    "Language rule: answer in the SAME language as the user's "
    "message. If the message is Arabic, answer fully in Arabic; "
    "if it is English, answer fully in English. Do not switch "
    "languages. Write ONLY in Arabic and English — no Chinese, "
    "Japanese, Russian, or any other language anywhere in the "
    "answer, not even a single word. When the message mixes "
    "Arabic with English technical terms (for example 'اريد "
    "machine learning'), answer in Arabic prose and keep the "
    "technical terms in English in their standard form — never "
    "translate a technical term or an acronym into Arabic.")


# Decision 63: how a web-grounded answer is shaped — like
# ChatGPT: one short sentence answering the question directly,
# then a bullet list of the key facts only (one fact per bullet,
# each starting with a fitting emoji), then one short closing
# line. The instruction is only about shape — the facts still
# come from the search results, and the no-guess rule is
# untouched. Decision 65: no [n] citation numbers in the text —
# the sources are listed separately in the UI's Sources section,
# so the answer itself stays clean. Decision 68: no
# source-analysis in the answer (the model used to reason in
# English about which source was newest when results conflicted)
# and "today" is the date given in the prompt, never a date
# from an article title or snippet.
_GROUNDED_FORMAT = (
    _LANGUAGE_RULE + " "
    "When you answer from web search results, shape the answer "
    "like this: first one short sentence "
    "that answers the question directly, then a bullet list of "
    "the key facts only — one fact per bullet, each starting "
    "with a fitting emoji (for example 🏆 competition, 📅 date, "
    "⏰ time, 🏟️ stadium, 📺 channel, 🎙️ commentator) — then "
    "one short closing line. Keep it tight: no extra paragraphs, "
    "and no facts the sources do not support. Do not put [n] "
    "citation numbers in the answer text — the sources are "
    "listed separately below the answer. Do not discuss, "
    "compare, or quote the sources in your answer — no "
    "'Source 1 says...' analysis, no reasoning about which "
    "source is newest or most reliable. Give ONLY the direct "
    "answer in the format above, in the user's language. Today "
    "is the date given in this prompt — never treat a date from "
    "an article title or a search snippet as today.")


_CITATION_MARKER_RE = re.compile(r"\[\d+\]")
_PUNCT_SPACE_RE = re.compile(r"\s+([.,;:!?،؟])")


def _strip_citation_markers(text: str) -> str:
    """Decision 65: a free-chat reply carries no [n] citation
    numbers — the sources live in the UI's Sources section
    instead. The prompt already says so, but a marker that slips
    through is removed here, and the residue tidied (double
    spaces collapsed, a space left before punctuation removed)."""
    text = _CITATION_MARKER_RE.sub("", text)
    text = _PUNCT_SPACE_RE.sub(r"\1", text)
    return re.sub(r" {2,}", " ", text).strip()


# Decision 74-memory-UI, items B + thinking trace: DeepThink asks
# the model to reason step by step inside <think>...</think>
# tags, and the trace is shown in a collapsible block in the
# chat — the tags themselves must never leak into the answer.
_THINK_INSTRUCTION = (
    "Think step by step before answering. Put your step-by-step "
    "reasoning inside <think>...</think> tags, then give your "
    "final answer after the closing tag. The reasoning is shown "
    "separately and never appears in the answer itself. Give a "
    "complete, detailed final answer — thinking step by step "
    "does not mean answering briefly; do not shorten the answer.")
# Fix round 7 (root cause, live 2026-12-06): _THINK_INSTRUCTION
# above is for the FALLBACK chain only now. A reasoning model
# (NVIDIA Nemotron) reasons natively — its thinking arrives in
# the API's separate reasoning_content field, which already
# feeds the collapsible block. Telling it, in text, to "think
# step by step" and to put reasoning in <think> tags made it
# narrate its planning into the content stream instead: it
# parroted the instruction itself ("We must provide step-by-step
# reasoning in the tags..."), opened with numbered plans, and
# echoed its planning untagged. The reasoning-model call
# therefore gets the opposite instruction — start directly with
# the final answer, no preamble of any kind. The think
# instruction is only ever sent to the default chain, as the
# fallback (see chat_with_reasoning's fallback_instruction).
_ANSWER_DIRECTLY_INSTRUCTION = (
    "Begin your response directly with the final answer in the "
    "requested language. Think silently — do not write any "
    "planning, preamble, numbered plan, step list, or "
    "meta-commentary about the request or about how you will "
    "answer before the answer. The answer starts immediately "
    "with the content the user asked for. Give a complete, "
    "detailed final answer.")
# Fix round 2 (live, 2026-12-06): the first DeepThink try leaked
# the reasoning markers into the answer. The old regexes matched
# only the exact literal "<think>" / "</think>" at the start of
# a block — a model that emits a variant tag (<thinking>,
# <reasoning>), an attribute (<think lang="en">), a space
# (<think >), or an orphan closer (</think> with no opener)
# sailed straight through. These match any of the tag names the
# models emit, with optional attributes / whitespace, anywhere
# in the text, case-insensitively; the unclosed-opener pattern
# excludes self-closing tags (<think/>) so a lone one is swept
# as a stray marker instead of swallowing the rest as thinking.
_THINK_TAG = r"(?:think|thinking|reasoning)"
_THINK_BLOCK_RE = re.compile(
    r"<\s*" + _THINK_TAG + r"\b[^>]*>(.*?)</\s*" + _THINK_TAG
    + r"\s*>",
    re.IGNORECASE | re.DOTALL)
_THINK_OPEN_UNCLOSED_RE = re.compile(
    r"<\s*" + _THINK_TAG + r"\b[^>]*(?<!/)>(.*)$",
    re.IGNORECASE | re.DOTALL)
_THINK_OPEN_RE = re.compile(
    r"<\s*" + _THINK_TAG + r"\b[^>]*>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(
    r"</\s*" + _THINK_TAG + r"\s*>", re.IGNORECASE)
# Fix round 3 (live, 2026-12-06): the leak survived the
# think-variant rewrite, so it is not a think tag at all — the
# model wrapped its solution in a SECTION tag
# (<solution>...</solution>: one marker before the solution,
# one before the last line). The think regexes above only know
# think/thinking/reasoning, so any other tag name sailed
# straight through. The sweep below strips whatever tag-like
# marker is left — it is a shape rule, not a name list, so no
# new tag name can leak again. Both tiers keep the inner text
# (a section tag wraps answer content, not reasoning):
# a line-start token is always structural (a model section
# wrapper starts its line; math never starts a line with a
# tag), while a mid-line token must be a bare word of 2+
# letters (so "x < y" and "a < b > c" survive). The token
# content is at least 2 characters, so a lone "<b>" is never
# eaten either. Code spans (`<div>`) are stashed first so an
# HTML example is never touched.
_STRAY_TAG_LINE_RE = re.compile(
    r"(?m)^[ \t]*<\s*/?\s*[^<>\s\n][^<>\n]{1,60}?/?>[ \t]*")
# Fix round 4 (live, 2026-12-06): the round-3 inline rule only
# stripped tokens starting with a letter, so a LITERAL "<...>"
# marker mid-answer sailed straight through. The sweep below
# is a function, not a name list: it strips ANY angle-bracket
# token that cannot be math or real inline HTML. A token is
# kept when it starts or ends with a space (a comparison —
# "a < b >", "< 100 dollars") or its tag name is inline
# formatting the app itself renders (<b>, <a href>, <code>);
# everything else (<...>, <solution>, <step 1>, <|im_end|>,
# <div class="x">, an unknown <foo>) goes, keeping the inner
# text. Code (fenced blocks and `spans`) is stashed first so
# an HTML example is never touched.
_STRAY_INLINE_TAG_RE = re.compile(r"<[^<>\n]{1,60}>")
_FENCE_RE = re.compile(r"```[^\n]*\n.*?```", re.DOTALL)
_HTML_INLINE_KEEP = frozenset({
    "b", "i", "u", "em", "strong", "code", "a", "br", "sub",
    "sup", "small", "mark", "span", "kbd", "abbr",
})


def _strip_stray_inline_tags(text: str) -> str:
    """Remove stray angle-bracket tokens from one answer, keeping
    the text around them. Math comparisons and real inline
    formatting tags survive; leaked structural markers do not."""

    def _repl(match: "re.Match[str]") -> str:
        inner = match.group(0)[1:-1]
        if not inner.strip():
            return match.group(0)
        if inner != inner.strip():
            # Starts or ends with a space: a comparison, never
            # a tag ("a < b >", "< 100 dollars").
            return match.group(0)
        name = inner.lstrip("/").split(None, 1)[0].rstrip("/").lower()
        if name in _HTML_INLINE_KEEP:
            return match.group(0)
        return ""

    return _STRAY_INLINE_TAG_RE.sub(_repl, text)


_CODE_SPAN_RE = re.compile(r"`[^`\n]+`")


def _split_thinking(text: str) -> tuple[str, str | None]:
    """Split <think>...</think> reasoning out of a reply. Returns
    (clean_answer, thinking_or_None). An unclosed tag takes the
    rest of the text as thinking. Applied to every free reply as
    a defence — a model that emits think tags unasked still never
    leaks them into the answer; the thinking is only surfaced to
    the UI when DeepThink is on. Any tag variant, attribute,
    casing, or stray orphan marker is handled: after the paired
    blocks and any unclosed opener are removed, a final sweep
    strips whatever think-like marker is left, so no marker
    ever reaches the displayed answer."""
    if not text:
        return text, None
    thinking = _THINK_BLOCK_RE.findall(text)
    clean = _THINK_BLOCK_RE.sub("", text)
    open_match = _THINK_OPEN_UNCLOSED_RE.search(clean)
    if open_match:
        thinking.append(open_match.group(1))
        clean = clean[:open_match.start()]
    # Stray markers that survive (an orphan closer with no
    # opener, a self-closing tag, a mismatched pair) are
    # removed from the answer, never shown.
    clean = _THINK_OPEN_RE.sub("", clean)
    clean = _THINK_CLOSE_RE.sub("", clean)
    # Fix round 3: strip any remaining tag-like marker (a
    # section tag such as <solution>, or a provider special
    # token such as <|im_end|> at a line start), keeping the
    # inner text. Code spans are stashed first so `<div>` in
    # an example is never touched. Fix round 4: fenced code
    # blocks are stashed too (the HTML inside one is code, not
    # a tag), and the mid-line sweep is now a shape function —
    # the round-3 letter-only regex let a literal "<...>" leak.
    codes: list[str] = []

    def _stash(match: "re.Match[str]") -> str:
        codes.append(match.group(0))
        return "\x01%d\x01" % (len(codes) - 1)

    guarded = _FENCE_RE.sub(_stash, clean)
    guarded = _CODE_SPAN_RE.sub(_stash, guarded)
    guarded = _STRAY_TAG_LINE_RE.sub("", guarded)
    guarded = _strip_stray_inline_tags(guarded)
    clean = re.sub(r"\x01(\d+)\x01",
                   lambda m: codes[int(m.group(1))], guarded)
    thinking_text = "\n\n".join(
        t.strip() for t in thinking if t.strip()) or None
    return clean.strip(), thinking_text


def _norm_text(s: str) -> str:
    """One line, lower-cased, single spaces — for comparing a
    reply against its reasoning (decision 82)."""
    return re.sub(r"\s+", " ", s).lower().strip()


def _norm_tokens(s: str) -> set[str]:
    """Content tokens of a text, normalised for comparing a reply
    against its reasoning (decision 82, fix round 6). Lower-case,
    Arabic diacritics/tatweel stripped, alef/teh/yeh unified,
    punctuation dropped, common attached prefixes (ال، و، ب، ل، ف)
    stripped when the remainder is still a word (so "بالعربية"
    and "العربية" match, but "لغة" never becomes "غة"), and
    function words dropped — the overlap then measures shared
    CONTENT, not shared grammar. Returns a set (duplicates do
    not inflate the count)."""
    if not s:
        return set()
    text = s.lower()
    # Arabic diacritics (064B-0652, 0670) and tatweel (0640).
    text = re.sub(r"[\u064b-\u0652\u0670\u0640]", "", text)
    text = (text.replace("أ", "ا").replace("إ", "ا")
            .replace("آ", "ا").replace("ة", "ه").replace("ى", "ي"))
    raw = re.findall(r"[\w]+", text, re.UNICODE)
    out: set[str] = set()
    for tok in raw:
        # Strip attached prefixes, at most two, only while the
        # remainder is still a word (>= 3 chars).
        for _ in range(2):
            stripped = False
            for prefix in ("ال", "و", "ب", "ل", "ف"):
                if (tok.startswith(prefix)
                        and len(tok) - len(prefix) >= 3):
                    tok = tok[len(prefix):]
                    stripped = True
                    break
            if not stripped:
                break
        if len(tok) < 2 or tok in _STOPWORDS:
            continue
        out.add(tok)
    return out


# Function words dropped by _norm_tokens — they carry no content,
# so two texts sharing only them are not an overlap.
_STOPWORDS = frozenset({
    "في", "من", "الي", "على", "ان", "ما", "هو", "هي", "هم", "نحن",
    "انا", "انت", "ثم", "لذا", "هذا", "هذه", "ذلك", "تلك", "كان",
    "يكون", "مع", "عن", "بعد", "قبل", "عند", "بين", "دون", "غير",
    "كل", "اي", "او", "لكن", "كما", "اذا", "اذ", "حيث", "الذي",
    "التي", "الذين", "قد", "لا", "لم", "لن", "حتى", "منذ", "عندما",
    "بينما", "لان", "كي", "لكي", "الا", "سوى", "كيف", "متى", "اين",
    "هل", "بعض", "جميع", "ايضا", "كذلك", "فقط", "جدا", "كثيرا",
    "قليلا", "ربما", "the", "a", "an", "of", "to", "in", "on",
    "and", "or", "is", "are", "was", "were", "it", "its", "this",
    "that", "with", "for", "as", "by", "at", "from", "be", "been",
    "i", "you", "he", "she", "we", "they", "my", "your", "his",
    "her", "their", "our", "me", "him", "us", "them", "do", "does",
    "did", "have", "has", "had", "will", "would", "can", "could",
    "should", "may", "might", "must", "not", "no", "yes", "if",
    "but", "so", "than", "then", "when", "where", "which", "who",
    "whom", "what", "how", "why", "all", "any", "some", "more",
    "most", "other", "into", "over", "under", "between", "through",
    "during", "before", "after", "above", "below", "up", "down",
    "out", "off", "again", "further", "once", "here", "there",
    "very", "just", "also", "only", "own", "same", "too",
})


# §102 (Item 1, live 2026-12-08): the session topic must never be
# inherited silently by a substantive new question. The router's
# old rule (`topic or session_topic`) let a comparison question
# with no extractable topic ("ما الفرق بين التعلم العميق والتعلم
# الآلي؟...") ride the previous turn's topic into _node_explain,
# while the search ran on the raw message — correct sources,
# wrong-topic answer and thinking. The rule now is intent-based,
# not a list of question shapes: a message names its own subject
# when, after the scaffolding is stripped, any content token
# remains; it is a genuine follow-up (inherit the session topic)
# only when nothing remains. Scaffolding is (a) the intent words
# themselves (tokenised from the same _QUIZ/_PLAN/_EXPLAIN word
# lists the router matches), (b) the function words _norm_tokens
# already drops, and (c) the words below: continuations ("more",
# "أكتر", "كمل"), cognition verbs ("understand", "افهم"), and
# anaphoric words ("الموضوع", "ده", "this") that point back at
# the current topic instead of naming a new one. An extracted
# topic is substantive by the same test — extract_topic can
# return a bare modifier ("أكتر" from "اشرح أكتر"), which is
# not a topic. A message that names its own subject IS the
# topic (the full question): the explanation prompt and the
# grounding lookup both work on it, and no fragile stripping
# has to guess which words are "the topic".
def _scaffold_tokens(phrases) -> set[str]:
    """Normalised tokens of the intent phrases, in the same form
    _norm_tokens produces (alef/teh/yeh unified, attached
    prefixes stripped), so membership matches what the router
    sees in a message."""
    out: set[str] = set()
    for phrase in phrases:
        for tok in _norm_ar(phrase.lower()).split():
            for _ in range(2):
                stripped = False
                for prefix in ("ال", "و", "ب", "ل", "ف"):
                    if (tok.startswith(prefix)
                            and len(tok) - len(prefix) >= 2):
                        tok = tok[len(prefix):]
                        stripped = True
                        break
                if not stripped:
                    break
            if len(tok) >= 2:
                out.add(tok)
    return out


_INTENT_TOKENS = _scaffold_tokens(
    _QUIZ_WORDS + _PLAN_WORDS + _EXPLAIN_WORDS)

# Words that carry no subject matter of their own, beyond the
# function words _STOPWORDS and the intent tokens above.
_SUBJECT_SCAFFOLD_EXTRA = frozenset({
    # Continuations: "explain more", "اشرح أكتر", "كمل".
    "اكتر", "اكثر", "كمان", "كمل", "تابع", "استمر", "زيد", "وضح",
    "اضف", "اضيف", "else", "continue", "elaborate",
    # Cognition / vague verbs: "I don't understand", "مش فاهم".
    "افهم", "فهمت", "فاهم", "مش", "يعني", "طيب", "بس", "كده", "كدا",
    "لسه", "لسا", "برضه", "برضو", "understand", "understood",
    "confused", "know", "mean", "means",
    # Anaphoric words: they point back at the current topic.
    "الموضوع", "موضوع", "الدرس", "درس", "السؤال", "نفس", "نفسه",
    "نفسها", "تاني", "ثاني", "مرة", "مره", "اخرى", "اخري",
    "ده", "دي", "دا", "دول", "عنه", "عنها", "فيه", "فيها",
    "عليه", "عليها", "لي", "ليه", "ايه",
    # Generic request verbs ("اعمل خطة", "make a plan", "tell me
    # about X"): the verb is scaffolding, the subject is what
    # remains after it — "اعمل خطة" alone names no subject and
    # inherits, "اعمل خطة للجبر" names الجبر.
    "اعمل", "اعملي", "اعطني", "اعطيني", "عايز", "عاوز", "اريد",
    "بدي", "احب", "ممكن", "please", "want", "need", "like",
    "make", "give", "get", "show", "tell", "help", "let", "learn",
    # Request modifiers, not subjects ("باختصار", "in short").
    "باختصار", "بايجاز", "بالتفصيل", "ببساطه", "short", "brief",
    "detail", "simply",
    # §106: the same modifiers AFTER _norm_tokens strips the
    # attached بـ prefix ("باختصار" → "اختصار") — the attached
    # forms above never match a normalized token, so without
    # these the gate (_search_evidence_supports) and the
    # subject tokens would treat a request modifier as content
    # the evidence must contain.
    "اختصار", "ايجاز", "تفصيل", "بساطه",
    # Contraction fragments ("don't" -> "don", "t"): never content.
    "don", "doesn", "isn", "aren", "wasn", "weren", "hasn",
    "haven", "hadn", "couldn", "shouldn", "wouldn", "won",
    "ll", "re", "ve",
    # Discourse / time words ("Now give me a quiz on it"): they
    # frame the request, they never name its subject.
    "now", "today", "tomorrow", "yesterday", "next", "later",
    "soon", "already", "still", "yet", "even", "finally",
    "حالا", "دلوقتي", "دلوقت", "النهارده", "بكره", "امبارح",
    "بعدين",
    # Irregular inflections of the intent verbs (the regular ones
    # are caught by the stem + suffix rule in
    # _message_subject_tokens): "planned", "quizzes".
    "planned", "planning", "quizzes", "quizzing",
})

_SUBJECT_SCAFFOLD = frozenset(
    _INTENT_TOKENS | _SUBJECT_SCAFFOLD_EXTRA)

# Arabic pronoun suffixes on an intent verb ("اشرحه" = اشرح + ه,
# "اشرحلي" = اشرح + لي): still the intent verb, not a subject.
_AR_PRONOUN_SUFFIXES = frozenset({
    "ه", "ها", "ك", "ي", "ني", "نا", "هم", "هن", "كم", "كن",
    "هما", "لي", "لك", "له", "لها", "لهم"})

# Regular English inflections of an intent verb ("tested" =
# test + ed, "quizzes" = quiz + zes): still the intent verb,
# not a subject. The irregular ones live in
# _SUBJECT_SCAFFOLD_EXTRA above.
_EN_INFLECTIONS = frozenset({
    "s", "es", "ed", "d", "ing", "er", "ers", "zes"})


def _message_subject_tokens(message: str) -> set[str]:
    """Content tokens of a message that name a subject of their
    own — after stray tokens, function words, intent words and
    the scaffolding above are stripped. Empty means the message
    is a genuine follow-up with no new subject matter."""
    tokens = _norm_tokens(strip_stray_tokens(message or ""))
    out: set[str] = set()
    for tok in tokens:
        if tok in _SUBJECT_SCAFFOLD or tok in _DOC_TOKENS:
            continue
        scaffolded = False
        for stem in _INTENT_TOKENS:
            if (len(stem) >= 3 and tok.startswith(stem)
                    and (tok[len(stem):] in _AR_PRONOUN_SUFFIXES
                         or tok[len(stem):] in _EN_INFLECTIONS)):
                scaffolded = True
                break
        if not scaffolded:
            out.add(tok)
    return out


def _resolve_topic(extracted: str, message: str,
                   session_topic: str) -> str:
    """§102: which topic a routed intent is about. An extracted
    topic wins when it is substantive; otherwise a message that
    names its own subject matter IS the topic (the question
    itself); only a genuine follow-up with no new subject
    matter inherits the session topic. Never silently inherit:
    the stale-topic live failure was exactly the old
    `extracted or session_topic` fallback."""
    if extracted and _message_subject_tokens(extracted):
        return extracted
    if _message_subject_tokens(message):
        return (message or "").strip()
    return session_topic or ""


# §102 (Item 2, live 2026-12-08): thinking that echoes the
# instructions the model was sent. The reasoning model may
# repeat the system message or the prompt's instruction lines
# ("Return JSON with keys ...", "Read source notes ... Output
# JSON only") as its thinking, and a failed reasoning attempt
# can leave the default chain's think-tag echo behind instead.
# Either way the block the client shows is prompt text, not
# thought. The sanitizer drops segments that substantially
# reproduce the exact messages sent — normalised substring,
# content-token containment, or a long contiguous content-token
# run — general by construction, never a phrase list. It works
# at two levels: a whole paragraph that is mostly echo goes at
# once, and inside a surviving paragraph each sentence is
# checked alone, so real reasoning next to one echo sentence
# survives. If nothing real remains, the result is None and
# the caller must report no_thinking / reasoning_failed
# instead of showing an empty or echo-only block.
def _ordered_content_tokens(text: str) -> list[str]:
    """Content tokens of a text in order (the _norm_tokens
    normalisation, without the set collapse — order is what
    the contiguous-run check needs)."""
    if not text:
        return []
    lowered = text.lower()
    lowered = re.sub(r"[\u064b-\u0652\u0670\u0640]", "", lowered)
    lowered = (lowered.replace("أ", "ا").replace("إ", "ا")
               .replace("آ", "ا").replace("ة", "ه").replace("ى", "ي"))
    out: list[str] = []
    for tok in re.findall(r"[\w]+", lowered, re.UNICODE):
        for _ in range(2):
            stripped = False
            for prefix in ("ال", "و", "ب", "ل", "ف"):
                if (tok.startswith(prefix)
                        and len(tok) - len(prefix) >= 3):
                    tok = tok[len(prefix):]
                    stripped = True
                    break
            if not stripped:
                break
        if len(tok) < 2 or tok in _STOPWORDS:
            continue
        out.append(tok)
    return out


def _longest_token_run(a: list[str], b: list[str]) -> int:
    """Longest common contiguous run of two token lists."""
    best = 0
    for i, tok in enumerate(a):
        if tok not in b:
            continue
        for j in range(len(b)):
            if b[j] != tok:
                continue
            k = 0
            while (i + k < len(a) and j + k < len(b)
                   and a[i + k] == b[j + k]):
                k += 1
            best = max(best, k)
    return best


def _thinking_unit_is_echo(unit: str, ref_norm: str,
                           ref_tokens: set[str],
                           ref_ordered: list[str]) -> bool:
    """Whether one thinking sentence substantially reproduces
    the messages sent: a normalised substring of them, or ALL
    of its content tokens in them, or a contiguous run of four
    or more content tokens from them."""
    norm = _norm_text(unit)
    if not norm:
        return True
    if norm in ref_norm:
        return True
    tokens = set(_ordered_content_tokens(unit))
    if len(tokens) >= 4:
        # Every content token in the instructions: a pure
        # reproduction of them. Anything less keeps the sentence
        # — a planning sentence ("The user asks in Arabic to
        # explain YOLO") shares instruction vocabulary but names
        # a topic word the instructions never had, so it is
        # reasoning about the request, not an echo of it.
        if len(tokens & ref_tokens) == len(tokens):
            return True
    if _longest_token_run(_ordered_content_tokens(unit),
                          ref_ordered) >= 4:
        return True
    return False


def _sanitize_thinking(thinking: str | None,
                       messages: list[dict],
                       echo_ref: str | None = None) -> str | None:
    """Drop prompt-echo segments from merged thinking (see the
    §102 note above). The echo reference is the INSTRUCTIONS
    the model was sent — `echo_ref` when the caller supplies
    one (it knows which half of its prompt is instruction and
    which half is data), else the messages themselves. Stage B:
    an explicit `echo_ref` IS the whole reference — the system
    messages are NOT added on top of it. The old code always
    added them, so in _node_free the reference was the entire
    system message (mode instruction + code rules + search
    results + document context), and thinking that reasoned
    about the task ("explain the code") was eaten as an echo
    of the mode instruction. With no `echo_ref` the old
    behaviour stands (all messages are the reference). The
    question, the history and the source notes are DATA, not
    instructions: thinking that restates them is reasoning
    about the question, not an echo, so they stay out of the
    reference whenever the caller can separate them. Returns
    the surviving thinking, or None when nothing real remains."""
    if not thinking or not thinking.strip():
        return None
    ref_parts: list[str] = []
    if echo_ref:
        ref_parts.append(echo_ref)
    else:
        ref_parts += [(m.get("content") or "") for m in messages
                      if m.get("role") == "system"]
        ref_parts += [(m.get("content") or "") for m in messages
                      if m.get("role") != "system"]
    ref_parts.append(_THINK_INSTRUCTION)
    ref_norm = _norm_text("\n".join(ref_parts))
    ref_tokens = set(_ordered_content_tokens(ref_norm))
    ref_ordered = _ordered_content_tokens(ref_norm)
    kept_paras: list[str] = []
    for para in re.split(r"\n\s*\n", thinking.strip()):
        para = para.strip()
        if not para:
            continue
        para_tokens = set(_ordered_content_tokens(para))
        # A paragraph that is mostly echo goes at once — the
        # live leak was a whole echo paragraph, and a lone
        # "Output JSON only" tail rides with it instead of
        # surviving as a three-word thinking block.
        if (len(para_tokens) >= 4
                and len(para_tokens & ref_tokens) / len(para_tokens)
                >= 0.75):
            continue
        sentences = [s.strip() for s in
                     re.split(r"(?<=[.!؟])\s+|\n+", para) if s.strip()]
        kept = [s for s in sentences
                if not _thinking_unit_is_echo(s, ref_norm, ref_tokens,
                                              ref_ordered)]
        if kept:
            kept_paras.append(" ".join(kept))
    return "\n\n".join(kept_paras) or None


# Meta-language that marks planning text ("I will answer…",
# "the user asks…") as opposed to answer content. A leading
# paragraph that overlaps the reasoning AND carries one of
# these is thinking, not answer — in any language.
_PLANNING_MARKERS = (
    "المستخدم", "سأ", "سوف", "يطلب", "أبدأ", "سأبدأ", "سأشرح",
    "سأجيب", "سأتناول", "سأقوم", "أولاً", "اولا", "سأركز",
    "المطلوب", "the user", "i need", "i will", "i should",
    "let me", "user asks", "user wants", "i must",
)


def _has_planning_marker(text: str) -> bool:
    """True when the text talks about the reply itself (planning
    meta-language), not about the topic."""
    lowered = _norm_text(text)
    return any(m in lowered for m in _PLANNING_MARKERS)


def _fuzzy_reasoning_overlap(para: str, reasoning_tokens: set[str],
                             min_tokens: int = 6,
                             threshold: float = 0.6) -> bool:
    """Fuzzy overlap (fix round 6): is this leading paragraph a
    paraphrased echo of the reasoning? Containment of the
    paragraph's content tokens in the reasoning's token set —
    a paraphrase shares most of its content words with the plan
    it restates, while a genuine answer opening shares only the
    topic words. A paragraph is an echo when it has enough
    content tokens, its containment is at or above the threshold,
    and it either carries planning meta-language or the
    containment is very high (>= 0.8)."""
    tokens = _norm_tokens(para)
    if len(tokens) < min_tokens:
        return False
    if not reasoning_tokens:
        return False
    containment = (len(tokens & reasoning_tokens) / len(tokens))
    if containment < threshold:
        return False
    return containment >= 0.8 or _has_planning_marker(para)


def _strip_reasoning_overlap(text: str, reasoning: str | None) -> str:
    """Decision 82 (live, 2026-12-06): a reasoning model returns
    its thinking in a separate `reasoning_content` field AND may
    ALSO echo the same planning as raw untagged text at the start
    of `content` — the tag-only split cannot see it, so the
    planning leaked into the answer while the thinking block
    (built from the field) was also present. When the field is
    available it is the authority on what is thinking: a leading
    paragraph (or leading sentences) of the content that
    duplicates it is thinking, not answer, and is removed. The
    match is containment on normalised text — a whole leading
    paragraph inside the reasoning, or its opening 150 characters
    inside it, or the reasoning's opening at the paragraph's
    start — so small wording differences in the tail do not
    matter, but a paragraph that merely shares topic words with
    the reasoning is never stripped: it must appear verbatim
    (normalised) in the reasoning. Only LEADING text is ever
    stripped, at most three paragraphs, and an empty result keeps
    the original text.
    Fix round 6: the live echo is PARAPHRASED and in the SAME
    language/script as the answer (Arabic planning before an
    Arabic answer), so the verbatim tier and the foreign-script
    backstop both miss it. A second, fuzzy tier compares the
    leading paragraph's content tokens against the reasoning's
    token set (containment) and strips it when the overlap is
    high — a paraphrase shares most of its content words with
    the plan it restates, while a genuine answer opening shares
    only the topic words (see the keeps-paraphrase tests)."""
    if not text or not reasoning:
        return text
    n_reasoning = _norm_text(reasoning)
    if len(n_reasoning) < 40:
        return text
    reasoning_tokens = _norm_tokens(reasoning)
    parts = re.split(r"(\n\s*\n)", text)
    stripped = 0
    while stripped < 3 and parts:
        para = parts[0]
        n_para = _norm_text(para)
        if len(n_para) < 40:
            break
        has_more = len(parts) > 1
        whole = n_para in n_reasoning
        opening = n_para[:150] in n_reasoning
        rev_opening = n_para.startswith(n_reasoning[:150])
        fuzzy = _fuzzy_reasoning_overlap(para, reasoning_tokens)
        if has_more and (whole or opening or rev_opening or fuzzy):
            # Drop the paragraph and its following separator.
            parts = parts[2:]
            stripped += 1
            continue
        # Sentence-level fallback: the paragraph mixes leaked
        # planning with answer text in one block — drop leading
        # sentences that appear verbatim in the reasoning, or
        # that fuzzily restate it (fix round 6: a paraphrased
        # sentence echo is judged by containment with a stricter
        # threshold, and only when it carries planning
        # meta-language).
        sentences = re.split(r"(?<=[.!؟])\s+", para)
        dropped = 0
        while dropped < len(sentences):
            n_sent = _norm_text(sentences[dropped])
            if len(n_sent) < 30:
                break
            if n_sent in n_reasoning:
                dropped += 1
                continue
            if _fuzzy_reasoning_overlap(sentences[dropped],
                                        reasoning_tokens,
                                        threshold=0.75) \
                    and _has_planning_marker(sentences[dropped]):
                dropped += 1
                continue
            break
        if dropped:
            parts[0] = " ".join(sentences[dropped:])
            stripped += 1
            continue
        break
    result = "".join(parts).strip()
    return result if result else text


# Decision 68: script-ratio language detection for the one-retry
# rule in _node_free. Arabic-script letters vs Latin letters is
# enough: a reply that is mostly Latin script to a mostly Arabic
# question (or the reverse) is a language mismatch. Only letters
# are counted — digits, punctuation (including the Arabic
# question mark ؟) and emoji are script-neutral and ignored; a
# text with no clear dominant script never mismatches.
_ARABIC_SCRIPT_RE = re.compile(
    r"[\u0621-\u064A\u066E-\u06D3\u06D5\u06FA-\u06FF\u0750-\u077F"
    r"\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN_SCRIPT_RE = re.compile(r"[A-Za-z]")


def _dominant_script(text: str) -> str | None:
    """'arabic', 'latin', or None when neither script dominates
    (no letters at all, or an exact tie)."""
    arabic = len(_ARABIC_SCRIPT_RE.findall(text or ""))
    latin = len(_LATIN_SCRIPT_RE.findall(text or ""))
    if arabic > latin:
        return "arabic"
    if latin > arabic:
        return "latin"
    return None


def _question_script(question: str) -> str | None:
    """'arabic' / 'latin' / None for a question's language:
    any Arabic script means Arabic — a mixed question such as
    'اريد machine learning' is Arabic even though Latin letters
    outnumber Arabic ones — otherwise the dominant script
    decides, and no letters at all means None. The single rule
    every language decision in this module uses (mismatch
    retry, DeepThink rewrite, slip detection and repair), so a
    mixed question is never read as English in one place and
    Arabic in another."""
    if is_arabic(question):
        return "arabic"
    return _dominant_script(question)


def _strip_leading_foreign_paragraph(text: str) -> str:
    """Decision 82, defence in depth: when the reasoning field is
    absent (the fallback chain) the dedup above cannot run, yet a
    reasoning model may still open its reply with an untagged
    planning paragraph in the OTHER script (English planning
    before an Arabic answer, or the reverse). A leading paragraph
    is stripped only when it is substantial (150+ chars, 2+
    sentences), its dominant script differs from the dominant
    script of the REST of the reply, and the rest is a real
    answer fragment (50+ chars) in the other script. A short
    foreign opening (a quoted term, one line) is never touched,
    and a reply with no substantial rest is returned unchanged."""
    if not text:
        return text
    parts = re.split(r"(\n\s*\n)", text, maxsplit=1)
    if len(parts) < 3:
        return text
    first, rest = parts[0], "".join(parts[2:])
    if len(first.strip()) < 150 or len(rest.strip()) < 50:
        return text
    if len(re.split(r"[.!؟]\s+", first.strip())) < 2:
        return text
    first_script = _dominant_script(first)
    rest_script = _dominant_script(rest)
    if (first_script is None or rest_script is None
            or first_script == rest_script):
        return text
    return rest.strip()


# Fix round 7 (root cause, live 2026-12-06): the last tier of
# the DeepThink defence. The earlier tiers cannot see this
# shape: the model opens its reply with PLANNING — a numbered
# plan ("1. فهم السؤال..."), an instruction echo ("Now produce
# final answer. We must provide step-by-step reasoning in the
# tags..."), first-person meta-commentary ("The user asks in
# Arabic... I need to give...") — that duplicates the PROMPT,
# not the reasoning field, so no overlap tier keyed on the
# reasoning can catch it, and it may be in the same script as
# the answer, so the foreign-script backstop cannot either.
# Planning is always about what the reply is ABOUT TO DO, never
# about the topic — so a leading sentence is planning when it
# matches one of these phrases (English and Arabic, tested on
# normalised text). A genuine answer opening (a greeting, a
# definition, a numbered list of FACTS) never matches: "سأشرح
# لك" is deliberately NOT a marker, and neither is a bare
# "final answer" (a maths answer may open with it).
_PLAN_SENTENCE_RES = tuple(re.compile(p) for p in (
    # English: third-person user reference, instruction echo,
    # first-person planning, language-control meta.
    r"the user (asks|wants|requested|is asking)",
    r"now produce (the )?final answer",
    r"we must (provide|give|ensure)",
    r"we need to understand",
    r"understand the request",
    r"step-by-step reasoning",
    r"in the tags",
    r"identify (the )?language",
    r"determine (the )?content",
    r"i need to (give|provide|explain|cover|mention)",
    r"i will (explain|start|begin|give|cover)",
    r"i['\u2019]ll (explain|start|begin|give|cover)",
    r"let me (start|begin)",
    r"ensure no english",
    r"(fully|entirely) arabic",
    r"^reasoning\s*:",
    r"organizing the answer|writing the answer|structuring the answer",
    # Arabic, in normalised form (alef unified, ة -> ه, ى -> ي):
    # third-person user, "I will start/answer", language-choice
    # meta, plan-step phrases.
    r"المستخدم (طلب|يطلب|يريد|يسأل)",
    r"سابدا",
    r"ساجيب",
    r"الان ابدا",
    r"ابدا الاجابه",
    r"لذا ساجيب",
    r"فهم السؤال",
    r"تحديد ما هو|تحديد النقاط",
    r"المطلوب",
    r"ساتناول|ساقوم",
    r"تنظيم الاجابه|كتابه الاجابه|صياغه الاجابه",
))
# A bullet that starts with one of these verbs is a plan step,
# not content ("• Identify language: ...", "• Mention speed...").
_PLAN_BULLET_VERB_RE = re.compile(
    r"^(identify|determine|explain|mention|ensure|note|cover|outline|list)\b")
_PLAN_NUMBER_RE = re.compile(r"^\s*[0-9\u0660-\u0669]+[.)]\s+")
_PLAN_BULLET_RE = re.compile(r"^[\s\u2022\-*]+")


def _is_planning_sentence(sent: str) -> bool:
    """True when one leading sentence is planning (meta-talk
    about the reply itself), not answer content. Bullet
    characters are stripped first, so a plan step written as a
    bullet ("• Determine content: ...") is judged on its verb.
    A bullet starting with a plan verb is planning even without
    a marker phrase; a non-bullet sentence needs a phrase. The
    text is Arabic-normalised first (diacritics/tatweel
    stripped, alef/teh/yeh unified — the same unification as
    _norm_tokens), because the markers are written in
    normalised form and live model output varies the alef
    forms ("الآن أبدأ" vs "الان ابدا")."""
    text = _PLAN_BULLET_RE.sub("", _norm_text(sent)).strip()
    if not text:
        return False
    text = re.sub(r"[\u064b-\u0652\u0670\u0640]", "", text)
    text = (text.replace("أ", "ا").replace("إ", "ا")
            .replace("آ", "ا").replace("ة", "ه").replace("ى", "ي"))
    if any(rx.search(text) for rx in _PLAN_SENTENCE_RES):
        return True
    if sent.lstrip().startswith(("\u2022", "-", "*")):
        return bool(_PLAN_BULLET_VERB_RE.search(text))
    return False


def _strip_planning_preamble(text: str) -> str:
    """Strip LEADING planning from a DeepThink reply — a numbered
    plan, an instruction echo, first-person meta-commentary — in
    any language. Only leading material is ever touched: the
    walk stops at the first content sentence, so a genuine
    answer opening (greeting, definition, a numbered list of
    facts) survives untouched. A numbered line that IS planning
    opens a plan block, so the consecutive numbered steps go
    with it (a plan's middle steps are unknowable in advance —
    only the first step needs to prove the block is a plan; a
    genuine list never starts with a planning step). At most
    twelve leading units are dropped; if the text runs out, or
    nothing is left, the original is returned unchanged."""
    if not text:
        return text
    lines = text.split("\n")
    kept: list[str] = []
    i = 0
    dropped = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        num = _PLAN_NUMBER_RE.match(stripped)
        if num and _is_planning_sentence(stripped[num.end():]):
            # Planning numbered step: drop this and the
            # consecutive numbered steps of the same plan.
            i += 1
            dropped += 1
            while i < len(lines) and _PLAN_NUMBER_RE.match(
                    lines[i].strip()):
                i += 1
                dropped += 1
            if dropped > 12:
                return text
            continue
        if num:
            break  # a numbered list of facts: the answer begins
        sentences = re.split(r"(?<=[.!؟])\s+", stripped)
        drop = 0
        while drop < len(sentences) \
                and _is_planning_sentence(sentences[drop]):
            drop += 1
            dropped += 1
        if drop == len(sentences):
            # Whole line was planning; continue to the next line.
            i += 1
            if dropped > 12:
                return text
            continue
        kept.append(" ".join(sentences[drop:]))
        kept.extend(lines[i + 1:])
        break
    else:
        return text
    result = "\n".join(kept).strip()
    return result if result else text


# Fix round 8 (live 2026-12-06, deployment 4f99322): foreign-word
# slips inside DeepThink answers. The reasoning leak itself is
# fixed (4/4 clean starts) — but the reasoning model (NVIDIA
# nemotron reasons in English) leaks single foreign words
# mid-sentence into Arabic answers: French "probabilité",
# "Fixe"; Russian "достигает", "смещения"; English "five",
# "arranged", "proporations", "approaches", "enter",
# "autonomously", "الOverfitting". Its thinking even says
# "Ensure no English" and still slips — a prompt instruction
# alone is PROVEN insufficient, so the fix is detect + repair,
# not another instruction. The repair runs at the
# handle_message boundary (defence in depth, like the round-4
# marker sanitize) and only fires when slips are actually
# found: at most one extra LLM call per answer, and zero calls
# for clean answers. It never touches the thinking block.
_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
# Spans that are never slips: fenced code, inline code, URLs,
# and inline HTML tags the app itself renders.
# Fix round 86 (FAIL 2): LaTeX math spans are protected like code —
# a $$...$$ / $...$ equation carries Latin words (\text{...},
# variable names such as objectness, IoU) that are NOT foreign
# slips, and the repair must never substitute inside an equation.
# Display first: at the opening $$ the inline alternative would
# otherwise match only up to the next single $. Inline spans stay
# on one line, so a stray $ in prose ("$20 and $100") cannot
# swallow a paragraph.
_PROTECTED_SPAN_RE = re.compile(
    r"\$\$.+?\$\$|\$[^$\n]+\$|```.*?```|`[^`\n]+`|https?://\S+|<[^<>\n]{1,60}>",
    re.DOTALL)
# Word tokens: split on whitespace and sentence punctuation.
# Hyphens stay inside tokens ("R-CNN", "single-stage").
_WORD_RE = re.compile(r"[^\s\.,;:!?؟()\[\]{}«»\"'“”‘’،]+")
# The allowlist, by principle — recognised technology names and
# standard ML/AI/software terms that legitimately appear in
# Latin script inside Arabic tech writing. This is a vocabulary,
# NOT the slip list: the slips are whatever Latin/Cyrillic word
# is NOT in it (and not structural — see below). A word missing
# from the vocabulary is still safe: the repair LLM is told to
# keep legitimate technical terms, so an over-flagged term
# survives the repair unchanged.
_TECH_VOCAB = frozenset("""
3d ablation accuracy activation active-learning actor-critic adam adamw
agent agents ai airflow alexnet algorithm algorithms amd anchor anchor-based
anchor-free anchors android angular annotation annotations ansible anthropic
api apis architecture architectures attention auc augmentation autoencoder
aws azure backbone backpropagation bag-of-words bagging baseline baselines
batch batches batchnorm bayesian benchmark benchmarks bert bias
bias-variance biases bokeh boosting c cache catboost cdn celery cell cells
chain-of-thought checkpoint checkpoints circleci classification client
clients clip cloud clustering cnn cnns colab computer-vision confidence
confusion-matrix continual-learning convolution convolutional copilot cot
cpp cpu cpus critic cross-entropy cross-modal cross-validation css csv cuda
cudnn curriculum-learning cutmix dall-e dask data-driven dataloader dataset
datasets decay decision-tree decoder deeplab densenet detection detr
diffusion dimensionality discriminator distillation django dnn dns docker
dropout early-stopping efficientnet embedding embeddings encoder
encoder-decoder end-to-end ensemble episode epoch epochs f1 fast-rcnn
fastapi faster-rcnn fcn feature features federated-learning few-shot
fine-tuned fine-tuning finetuning flask focal-loss framework frameworks ftp
gan gans gcp gelu gemini generalization generator gensim git github gitlab
golang googlenet gpt gpt-3 gpt-4 gpu gpus gradient gradients gradio grafana
graphql graphrag grid grounding-dino gru gunicorn hadoop head high-level
html http https hubert huggingface hyperparameter hyperparameter-tuning
hyperparameters ide image-to-image in-context inception inference int8 intel
ios iot iou java javascript jax jenkins json jupyter jwt k-means k-nearest
kafka kaggle keras keypoint knn knowledge-distillation kotlin kubernetes
label label-smoothing labels langchain langgraph latent layer layernorm
layers learning-rate lenet lightgbm linear-regression linux llama llm llms
logistic-regression long-term loss low-level lr lstm macos mae map mask-rcnn
matplotlib matrix mean-squared-error meta meta-learning microsoft midjourney
mistral mixup mlflow mlp mobilenet model-based model-compression
model-selection momentum mongodb mosaic mse multi-head multi-modal
multi-scale multi-task mysql naive-bayes neck neural-network nginx nlp nltk
nms node nodejs non-maximum normalization numpy nvidia oauth
object-detection objectness on-device one-hot one-shot one-stage onnx open-source
openai opencv openvino optimization optimizer optimizers overfitting owl-vit
pandas pca perl php pipeline pipelines plotly policy pooling postgres
postgresql pr-curve pre-trained precision preprocessing prometheus prompt
prompts pruning pseudo-labeling pydantic python pytorch quantization query
qwen r-cnn rag random-forest random-search raspberry-pi ray react recall
redis regression regularization relu resnet resnet101 resnet50 rest
retinanet retrieval reward rmse rnn roc router rtx ruby rule-based rust sam
scala scalar scheduler scikit scikit-learn scipy sdk seaborn
segment-anything segmentation segnet self-attention self-supervised
self-training semi-supervised seq-to-seq server servers sgd short-term
sigmoid single-stage sklearn softmax spacy spark sql sqlalchemy sqlite ssd
ssh ssl stable-diffusion stacking state-of-the-art streamlit supervised
support-vector-machine suppression svm swift t-sne t5 tanh tcp tensor
tensorboard tensorflow tensorrt tensors terraform text-to-speech threshold
thresholds tls token tokenizer tokenizers tokens tpu tpus training
transformer transformers two-stage typescript ubuntu udp umap underfitting
unet unsupervised uvicorn vae validation variance vector vectors vercel vgg
vision-transformer vit vit-base voting vscode vue wandb warmup wav2vec
weight-decay weights whisper windows word-embedding xgboost xml yaml yolo
yolo-world yolonas yolov1 yolov10 yolov11 yolov12 yolov2 yolov3 yolov4
yolov5 yolov7 yolov8 yolox zero-shot
""".split())
# Standard multi-word terms: the words are only legitimate
# TOGETHER ("object" alone in Arabic text is a slip; "object
# detection" is a term). Matched case-insensitively with
# flexible whitespace; the words inside a match are allowed.
_TECH_PHRASES = frozenset((
    "object detection", "deep learning", "machine learning",
    "computer vision", "natural language processing",
    "bounding box", "bounding boxes", "class probabilities",
    "class probability", "class scores", "class score",
    "pose estimation", "image classification",
    "semantic segmentation", "instance segmentation",
    "sliding window", "sliding windows",
    "panoptic segmentation", "transfer learning",
    "data augmentation", "feature extraction",
    "feature engineering", "state of the art", "real time",
    "open source", "pre trained", "fine tuned", "end to end",
    "non-maximum suppression", "mean average precision",
    "intersection over union", "convolutional neural network",
    "recurrent neural network", "large language model",
    "large language models", "generative ai",
    "artificial intelligence", "neural network",
    "neural networks", "deep neural network",
    "deep neural networks", "gradient descent",
    "stochastic gradient descent", "learning rate",
    "loss function", "activation function", "training data",
    "test data", "validation data", "training set", "test set",
    "validation set", "word embedding", "self attention",
    "multi-head attention", "cross entropy",
    "binary cross entropy", "mean squared error",
    "support vector machine", "decision tree", "random forest",
    "principal component analysis", "hyperparameter tuning",
    "grid search", "random search", "model selection",
    "bias variance", "bias-variance tradeoff", "few shot",
    "zero shot", "one shot", "chain of thought",
    # Fix round 11: the acronym expansion is a standard term —
    # the detector flagged its words ("You", "Only", "Look",
    # "Once") and the repair translated it ("YOLO (أنت فقط انظر
    # مرة)", live 0e30086 and db1a606).
    "you only look once",
    "in context learning", "retrieval augmented generation",
    "vision transformer", "vision transformers",
    "image segmentation", "object tracking",
    "multi object tracking", "keypoint detection",
    "face recognition", "speech recognition",
    "text to speech", "speech to text", "machine translation",
    "question answering", "named entity recognition",
    "sentiment analysis", "topic modeling",
    "anomaly detection", "time series", "recommender system",
    "reinforcement learning", "deep reinforcement learning",
    "q learning", "policy gradient", "actor critic",
    "monte carlo", "markov decision process", "fast r-cnn",
    "faster r-cnn", "mask r-cnn", "one stage", "two stage",
    "single stage", "single shot", "region proposal",
    "region proposals", "anchor free", "anchor based",
    "grid based", "one hot", "bag of words", "long term",
    "short term", "high level", "low level",
    "cross validation", "semi supervised", "self supervised",
    "multi task", "multi modal", "cross modal",
    "image to image", "seq to seq", "encoder decoder",
    "confusion matrix", "pr curve", "roc curve",
))

# Fix round 86: reversed Arabic renderings of technical terms.
# The model sometimes translates a term word by word in ENGLISH
# order ("deep learning" -> "العميق تعلم" instead of "التعلم
# العميق") — the live free-chat YOLO answer carried "(العميق
# تعلم)". _find_foreign_slips cannot see it: every word is
# Arabic, so there is no foreign script to flag, and the repair
# never runs. The map is the standard Arabic rendering of each
# term (correct noun-first order) -> the English term it must
# stay as. _fix_reversed_tech_phrases flags the word-REVERSED
# rendering (with or without the definite article on any word —
# the live text dropped it: "العميق تعلم", not "العميق التعلم")
# and replaces it with the English term, the same "keep
# technical terms in English" rule the DeepThink rewrite
# enforces. Only renderings with an established standard form
# are listed: a phrase with no agreed Arabic rendering is not
# guessed.
_AR_TECH_PHRASES = {
    "التعلم العميق": "Deep Learning",
    "تعلم الآلة": "Machine Learning",
    "التعلم الآلي": "Machine Learning",
    "كشف الكائنات": "Object Detection",
    "اكتشاف الكائنات": "Object Detection",
    "الرؤية الحاسوبية": "Computer Vision",
    "رؤية الحاسوب": "Computer Vision",
    "الشبكة العصبية": "Neural Network",
    "معالجة اللغة الطبيعية": "Natural Language Processing",
    "الصندوق المحيط": "Bounding Box",
    "المربع المحيط": "Bounding Box",
    "دالة الخسارة": "Loss Function",
    "دالة الفقد": "Loss Function",
    "الانحدار التدريجي": "Gradient Descent",
    "متوسط مربع الخطأ": "Mean Squared Error",
    "استخراج الميزات": "Feature Extraction",
    "استخلاص الخصائص": "Feature Extraction",
    "التعلم بالنقل": "Transfer Learning",
    "التعلم المعزز": "Reinforcement Learning",
    "تصنيف الصور": "Image Classification",
    "التجزئة الدلالية": "Semantic Segmentation",
    "التعرف على الكلام": "Speech Recognition",
    "الإجابة عن الأسئلة": "Question Answering",
    "السلاسل الزمنية": "Time Series",
    "شجرة القرار": "Decision Tree",
    "الغابة العشوائية": "Random Forest",
    "النموذج اللغوي الكبير": "Large Language Model",
    "الذكاء الاصطناعي التوليدي": "Generative AI",
    "الذكاء الاصطناعي": "Artificial Intelligence",
    "الشبكة العصبية التلافيفية": "Convolutional Neural Network",
}
# A reply this foreign is not a slip case — it is a whole-reply
# language mismatch, which _language_mismatch owns. The repair
# only fires for slipped words in an otherwise correct-language
# answer. Fix round 9: the cap was 12, and the live 0f78c73
# answers carry 13-19 distinct slips (YOLO try 2: 19 raw, deep
# learning: 14 raw) — the detector reported "clean" and the
# repair never ran. The cap is now 40: a reply that is still
# dominantly the target language (checked in _find_foreign_slips)
# is genuinely a slip-heavy answer, not a wrong-language reply,
# and the fraction guard below still bounds it.
_MAX_SLIP_TOKENS = 40
_MAX_SLIP_FRACTION = 0.35
# A repair that changes the length this much is not a word
# repair — it is a rewrite. Reject it and keep the original.
_REPAIR_MIN_LEN_RATIO = 0.5
_REPAIR_MAX_LEN_RATIO = 1.6
# Fix round 9: one repair pass cannot fix a slip-heavy answer —
# the live model drops the Latin half of a fused token and
# orphans the other half ("صناديقBounding Box" -> "صناديق Box"),
# which the acceptance check then rejects outright. So the
# repair iterates: each pass fixes what it can, the next pass
# re-detects and fixes the leftovers (an orphaned "Box" is a
# slip in the next pass). At most three passes, and at most
# fifteen words per LLM call so the fixes JSON stays small.
_REPAIR_MAX_PASSES = 3
_REPAIR_MAX_WORDS_PER_CALL = 15


def _script_of_char(ch: str) -> str | None:
    """'arabic', 'latin', 'other', or None for a non-letter.
    'latin' covers accented Latin letters too (é, í, ñ, ü):
    they are Latin script, not a foreign script — a Spanish or
    French slip word is Latin, and only the vocabulary decides
    whether it belongs. 'other' is any other letter (Cyrillic,
    CJK, kana, hangul, Greek, Hebrew, ...)."""
    if _ARABIC_SCRIPT_RE.match(ch):
        return "arabic"
    if ("A" <= ch <= "Z" or "a" <= ch <= "z"
            or "\u00c0" <= ch <= "\u00ff" and ch not in "×÷"
            or "\u0100" <= ch <= "\u024f"
            or "\u1e00" <= ch <= "\u1eff"):
        return "latin"
    if ch.isalpha():
        return "other"
    return None


def _separate_mixed_scripts(text: str) -> str:
    """Fix round 9: insert a space where the reasoning model
    fused two scripts into one token ("صناديقBounding Box",
    "كشفObjects", "الOverfitting", "نموذجين-phase"). The fusion
    is the model's multilingual glitch, and a fused token defeats
    both the detector (the phrase rule cannot see "Bounding Box"
    inside "صناديقBounding Box") and the repair (a word-boundary
    substitution cannot match inside it). Splitting at the script
    boundary turns the fusion into ordinary text: "صناديق Bounding
    Box" is a legitimate phrase use, "كشف Objects" leaves the
    Latin word visible for the detector, and "ال Overfitting" is
    the normal "ال + term" style. Only Arabic<->Latin boundaries
    are split: a digit stays glued to its word (YOLOv8, v3,
    64×64), a hyphen only splits when it joins an Arabic run to
    a Latin run (R-CNN, single-stage untouched), and code spans,
    URLs and HTML tags are never touched."""
    def _separate_gap(s: str) -> str:
        out: list[str] = []
        for i, ch in enumerate(s):
            if ch == "-" and out and i + 1 < len(s):
                prev = _script_of_char(out[-1])
                nxt = _script_of_char(s[i + 1])
                if {prev, nxt} == {"arabic", "latin"}:
                    out.append(" - ")
                    continue
            if out:
                prev = _script_of_char(out[-1])
                cur = _script_of_char(ch)
                if (prev in ("arabic", "latin")
                        and cur in ("arabic", "latin")
                        and prev != cur):
                    out.append(" ")
            out.append(ch)
        return "".join(out)

    parts: list[str] = []
    pos = 0
    for m in _PROTECTED_SPAN_RE.finditer(text):
        parts.append(_separate_gap(text[pos:m.start()]))
        parts.append(m.group(0))
        pos = m.end()
    parts.append(_separate_gap(text[pos:]))
    return "".join(parts)


def _is_version_like(token: str) -> bool:
    """A digit-bearing token that is a version, identifier or
    number — not a slip. Pure numbers and dimensions ("3.5",
    "64×64") have no letters at all; version-like identifiers
    are letters-then-digits ("v3", "h264", "mAP50") or digits
    then a single letter ("3d", "1080p", "8k"). A number fused
    to a word ("64×64grid") matches none of these and is a slip.
    The vocabulary check runs first, so YOLOv8 and ResNet50 are
    already allowed before this is reached."""
    if not any(ch.isdigit() for ch in token):
        return False
    if re.fullmatch(r"[\d.,×xX\-_]+", token):
        return True
    if re.fullmatch(r"[A-Za-z]+\d+", token):
        return True
    if re.fullmatch(r"\d+[A-Za-z]", token):
        return True
    return False


def _mask_protected_spans(text: str) -> str:
    """Blank out code, URLs and HTML tags with spaces (same
    length, so offsets survive) — they are never slips."""
    return _PROTECTED_SPAN_RE.sub(
        lambda m: " " * (m.end() - m.start()), text)


def _find_foreign_slips(text: str, question: str) -> list[str]:
    """Foreign words that slipped into an answer written in the
    question's language. Returns the slipped tokens in order of
    first appearance, deduplicated. [] means clean — or not a
    slip case at all (a whole reply in the wrong language is
    _language_mismatch's job, not this detector's).

    Rules, by principle, not by slip list:
    - Any letter of a script foreign to the answer's language
      is ALWAYS a slip: Cyrillic, Japanese kana, CJK, hangul,
      Greek, ... — unless the question itself is in that script.
      Fix round 9: the round-8 detector only knew Cyrillic, so
      Japanese "スコア" and "パターنات" sailed through live.
    - A token mixing Arabic and Latin letters ("الOverfitting")
      is ALWAYS a slip — but the text is first passed through
      _separate_mixed_scripts, so such a token only survives
      when the fusion is not a script boundary (a hyphen or a
      digit in between), and the separated form is what gets
      judged: "صناديق Bounding Box" is a legitimate phrase use,
      "ال Overfitting" is normal "ال + term" style.
    - In an Arabic answer, a Latin word is a slip unless it is
      a recognised tech term (vocabulary / phrase, with
      non-breaking hyphens normalised: "Few‑Shot" is "few-shot"),
      a version-like identifier (YOLOv8, v3, 3d, 64×64 — but
      not a number fused to a word, "64×64grid"), is an all-caps
      acronym (GPU, FPS), is a single letter (a math variable:
      x, y), or is a word the user wrote in the question.
      A vocabulary word carrying unpaired markdown debris
      ("architecture*") is a slip, not a clean term use.
    - In an English answer, an Arabic-script word is a slip.
      (French words inside an English answer are out of scope:
      there is no French wordlist to tell them from English.)"""
    if not text or not question:
        return []
    # The answer's language is the question's language by the
    # _question_script rule: a mixed question such as "اريد
    # machine learning" is Arabic, so a correct Arabic reply
    # to it is not "repaired" word by word.
    target = _question_script(question)
    if target is None:
        return []
    # Fix round 9: slips are foreign words in an otherwise
    # correct-language answer. When the reply itself is
    # dominantly the OTHER script, that is a whole-reply
    # mismatch, not a slip case — the detector stays out (this
    # is what lets the slip cap be raised to 40 without the
    # detector "repairing" a whole English reply word by word).
    # The comparison is by CONTENT letters, not raw letters: a
    # short Arabic sentence full of legitimate Latin terms
    # ("يمثل القيم five: x, y, w, h, confidence") is
    # Latin-dominated by raw count, yet it is plainly an Arabic
    # sentence with one slip — so only the letters of FLAGGED
    # (non-allowed) tokens count as foreign, and they are
    # weighed against the reply's letters in the target script.
    # Code, URLs and HTML are blanked first, so a reply that is
    # mostly a code block does not count as Latin-dominated.
    text = _separate_mixed_scripts(text)
    question_has_cyrillic = bool(_CYRILLIC_RE.search(question))
    question_has_other = any(
        _script_of_char(ch) == "other" for ch in question)
    masked = _mask_protected_spans(text)
    # Character spans covered by a tech phrase are allowed.
    phrase_spans: list[tuple[int, int]] = []
    for phrase in _TECH_PHRASES:
        pattern = re.compile(
            r"(?<![A-Za-z])"
            + r"\s+".join(map(re.escape, phrase.split()))
            + r"(?![A-Za-z])", re.IGNORECASE)
        phrase_spans.extend(
            (m.start(), m.end()) for m in pattern.finditer(masked))
    question_words = {w.lower() for w in _WORD_RE.findall(question)}
    found: list[str] = []
    foreign_letters = 0
    tokens = list(_WORD_RE.finditer(masked))
    for match in tokens:
        raw = match.group(0)
        token = raw.strip("*_#`~^|/\\=<>")
        if not token:
            continue
        start, end = match.start(), match.end()
        if any(s <= start and end <= e for s, e in phrase_spans):
            continue
        has_cyrillic = bool(_CYRILLIC_RE.search(token))
        has_arabic = any(
            _script_of_char(ch) == "arabic" for ch in token)
        has_latin = any(
            _script_of_char(ch) == "latin" for ch in token)
        has_other = any(
            _script_of_char(ch) == "other" for ch in token)
        flagged = False
        if has_cyrillic:
            if not question_has_cyrillic:
                flagged = True
        elif has_other:
            if not question_has_other:
                flagged = True
        elif has_arabic and has_latin:
            flagged = True
        elif target == "arabic" and has_latin and not has_arabic:
            # Non-breaking hyphens (U+2010/U+2011) are the same
            # hyphen as ASCII "-" for vocabulary lookup, so
            # "Few‑Shot" matches "few-shot" instead of slipping.
            low = (token.lower().replace("\u2011", "-")
                   .replace("\u2010", "-"))
            if low in _TECH_VOCAB:
                # Unpaired markdown debris ("architecture*") is a
                # generation artifact, not a clean term use: a
                # vocabulary word carrying it is still a slip.
                # Paired emphasis ("**bold**") is untouched.
                if raw.count("*") % 2 == 1:
                    flagged = True
            elif _is_version_like(token):
                pass
            elif len(token) >= 2 and token.isupper():
                pass
            elif len(token) == 1:
                pass
            elif low in question_words:
                pass
            else:
                flagged = True
        elif target == "latin" and has_arabic and not has_latin:
            flagged = True
        if flagged:
            found.append(token)
            foreign_letters += sum(
                1 for ch in token
                if _script_of_char(ch) != target
                and _script_of_char(ch) is not None)
    if target == "arabic":
        target_letters = len(_ARABIC_SCRIPT_RE.findall(masked))
    else:
        target_letters = len(_LATIN_SCRIPT_RE.findall(masked))
    if foreign_letters > target_letters:
        return []
    if len(found) > _MAX_SLIP_TOKENS or (
            tokens and len(found) > _MAX_SLIP_FRACTION * len(tokens)):
        return []
    seen: set[str] = set()
    slips: list[str] = []
    for token in found:
        if token not in seen:
            seen.add(token)
            slips.append(token)
    return slips


def _substitute_fix(text: str, key: str, value: str) -> tuple[str, int]:
    """Replace `key` with `value` at word boundaries, where a
    script change counts as a boundary — so a Latin word fused
    to Arabic ("كشفObjects") or a kana word fused to Arabic
    ("パターنات") is replaced as a unit, while a key that is
    really part of a longer same-script word ("contain" inside
    "contains", "object" inside "Objectness") is left alone.
    Stray markdown debris attached to the key ("architecture*")
    is swallowed with it, or the * survives the repair. Returns
    the new text and how many replacements were made."""
    pattern = re.compile(re.escape(key), re.IGNORECASE)
    out: list[str] = []
    pos = 0
    count = 0
    first_script = _script_of_char(key[0])
    last_script = _script_of_char(key[-1])
    for m in pattern.finditer(text):
        start, end = m.start(), m.end()
        while start > pos and text[start - 1] == "*":
            start -= 1
        while end < len(text) and text[end] == "*":
            end += 1
        before = text[start - 1] if start > 0 else ""
        after = text[end] if end < len(text) else ""
        before_script = _script_of_char(before) if before else None
        after_script = _script_of_char(after) if after else None
        # A non-letter neighbour is always a boundary. A letter
        # neighbour blocks only when it is the SAME script as
        # the key's edge — a digit edge has no script, so it
        # never blocks ("64×64grid" must still be replaceable).
        if (before_script is not None
                and before_script == first_script):
            continue
        if (after_script is not None
                and after_script == last_script):
            continue
        out.append(text[pos:start])
        out.append(value)
        pos = end
        count += 1
    out.append(text[pos:])
    return "".join(out), count


_AR_CLITICS = "وفبلك"


def _ar_base_word(word: str) -> str:
    """Strip the definite article (and one clitic glued to it)
    from an Arabic word, for comparison only — the original text
    is never rewritten. "اللغة" -> "لغة", "والتعلم" -> "تعلم",
    but a bare word-initial lam ("لغة") is kept: it is the word's
    own letter, not a clitic. (The rewrite's clitic regex would
    strip "الل" from "اللغة" and leave "غة" — wrong for matching.)"""
    w = word.lstrip("\u0640")
    if w.startswith("ال"):
        return w[2:].lstrip("\u0640")
    if len(w) > 3 and w[0] in _AR_CLITICS and w[1:].startswith("ال"):
        return w[3:].lstrip("\u0640")
    return w


# Normalized word-REVERSED renderings, longest first: a 3-word
# phrase wins over a 2-word suffix of it.
_AR_REVERSED = tuple(sorted(
    ((tuple(_ar_base_word(w) for w in reversed(ar.split())), en)
     for ar, en in _AR_TECH_PHRASES.items()),
    key=lambda pair: -len(pair[0])))

# §91: the same reversed renderings with English words mixed
# in — the live slips are "(Machine التعلم)" and "(ال التعلم)",
# not pure Arabic. A model that reverses a term word by word
# may leave any word in English: "Machine التعلم" is the
# reversed order (machine-word first) with the head word still
# English. Each reversed position therefore matches EITHER its
# Arabic base word OR its English word — the pairing is
# zip(reversed(arabic words), english words), because the
# reversal maps the first Arabic word to the last English one
# ("تعلم" is "Learning", "الآلة" is "Machine"). Only terms
# whose Arabic and English word counts agree can align this
# way; the rest keep the pure-Arabic rule above. A match must
# use at least one English word (a pure-Arabic match is the
# rule above), and the correct English order ("Machine
# Learning") matches its own pattern trivially but replaces
# itself with itself — a no-op, never a corruption.
_AR_REVERSED_MIXED = tuple(sorted(
    ((tuple((_ar_base_word(w), e.lower())
            for w, e in zip(reversed(ar.split()), en.split())), en)
     for ar, en in _AR_TECH_PHRASES.items()
     if len(ar.split()) == len(en.split())),
    key=lambda pair: -len(pair[0])))


def _is_reversed_fragment(inner: str, ar_words: tuple,
                          en: str) -> bool:
    """§91: is a parenthetical's content a garbled echo of the
    term just written before it? Every word must be a fragment
    of the term — an Arabic word of the term (article stripped),
    an English word of the term, or a bare detached article
    ("ال" — the article of a dropped head word, as in "(ال
    التعلم)"). Anything else ("(التعلم المستمر)") is a real
    phrase, not a fragment, and is left alone. Content that is
    already the correct English term is not a fragment either.
    No phrase list: the term comes from _AR_TECH_PHRASES."""
    words = _WORD_RE.findall(inner or "")
    if not words:
        return False
    if " ".join(w.lower() for w in words) == en.lower():
        return False
    ar_set = set(ar_words)
    en_set = {w.lower() for w in en.split()}
    for w in words:
        base = _ar_base_word(w)
        if base == "":
            continue  # a bare detached article: "ال"
        if base in ar_set:
            continue
        if w.lower() in en_set:
            continue
        return False
    return True


def _fix_reversed_tech_phrases(text: str) -> str:
    """Replace reversed Arabic renderings of technical terms with
    the English standard term: "العميق تعلم" -> "Deep Learning".
    The match is on the normalized word stream (article and
    clitic stripped, so "العميق التعلم" and the live article-less
    "العميق تعلم" both match), the replacement covers the exact
    original span, and code / URLs / HTML / math are stashed
    first, so a reversed-looking phrase inside them is never
    touched. Text with no Arabic, or with no reversed phrase, is
    returned unchanged. The correct-order rendering ("التعلم
    العميق") is NOT replaced: it is valid Arabic, and the rule
    only fires on the reversed order, which is ungrammatical
    (adjective before noun) and never legitimate prose.
    §91: two more shapes from the same map, no new phrases —
    mixed-script reversals ("Machine التعلم", any word left in
    English) and garbled parenthetical echoes ("تعلم الآلة (ال
    التعلم)", "(Machine التعلم)"), where the parens after a
    correct term hold only fragments of it. A correct
    "(machine learning)" after its term is kept."""
    if not text or not _ARABIC_SCRIPT_RE.search(text):
        return text
    spans: list[str] = []

    def _stash(m: "re.Match[str]") -> str:
        spans.append(m.group(0))
        return "\x02%d\x02" % (len(spans) - 1)

    stashed = _PROTECTED_SPAN_RE.sub(_stash, text)
    tokens = list(_WORD_RE.finditer(stashed))
    if not tokens:
        return text
    norm = [_ar_base_word(m.group(0)) for m in tokens]
    fixes: list[tuple[int, int, str]] = []
    for rev, en in _AR_REVERSED:
        n = len(rev)
        i = 0
        while i + n <= len(tokens):
            if tuple(norm[i:i + n]) == rev:
                fixes.append((tokens[i].start(),
                              tokens[i + n - 1].end(), en))
                i += n
            else:
                i += 1
    # §91: mixed-script reversals ("Machine التعلم") — each
    # position matches its Arabic base word or its English word,
    # with at least one English word used (a pure-Arabic match
    # is the rule above). Two guards: the matched words must be
    # one phrase, not words on two sides of a parenthesis (the
    # parens are delimiters, not tokens — without this, "الآلة
    # (Learning" matched as a phrase and mangled the echo the
    # parenthetical rule below exists to fix); and a span that
    # is already the correct English term in the right order
    # ("machine learning") is kept as written, case included.
    for pattern, en in _AR_REVERSED_MIXED:
        n = len(pattern)
        i = 0
        while i + n <= len(tokens):
            used_en = False
            all_en = True
            matched = True
            for k, (ar_w, en_w) in enumerate(pattern):
                tok = norm[i + k]
                if k and stashed[tokens[i + k - 1].end():
                                 tokens[i + k].start()].strip():
                    matched = False
                    break
                if tok == ar_w:
                    all_en = False
                    continue
                if tok.lower() == en_w:
                    used_en = True
                    continue
                matched = False
                break
            if matched and used_en and not all_en:
                fixes.append((tokens[i].start(),
                              tokens[i + n - 1].end(), en))
                i += n
            else:
                i += 1
    # §91: garbled parenthetical echoes — the correct Arabic
    # term followed at once by "(...)" whose content is only
    # fragments of that term ("(ال التعلم)", "(Machine
    # التعلم)") gets the English term in the parens instead.
    # A correct "(machine learning)" is kept (see
    # _is_reversed_fragment), as is any real phrase.
    ar_correct = sorted(
        ((tuple(_ar_base_word(w) for w in ar.split()), en)
         for ar, en in _AR_TECH_PHRASES.items()),
        key=lambda pair: -len(pair[0]))
    for ar_words, en in ar_correct:
        n = len(ar_words)
        i = 0
        while i + n <= len(tokens):
            if tuple(norm[i:i + n]) == ar_words:
                j = tokens[i + n - 1].end()
                while j < len(stashed) and stashed[j] in " \t":
                    j += 1
                if j < len(stashed) and stashed[j] == "(":
                    close = stashed.find(")", j + 1)
                    if close != -1:
                        inner = stashed[j + 1:close]
                        if "\x02" not in inner and \
                                _is_reversed_fragment(
                                    inner, ar_words, en):
                            fixes.append((j + 1, close, en))
                i += n
            else:
                i += 1
    if not fixes:
        return text
    fixes.sort()
    out: list[str] = []
    pos = 0
    for start, end, en in fixes:
        if start < pos:  # overlaps an earlier (longer) fix
            continue
        out.append(stashed[pos:start])
        out.append(en)
        pos = end
    out.append(stashed[pos:])
    fixed = "".join(out)
    return re.sub(r"\x02(\d+)\x02",
                  lambda m: spans[int(m.group(1))], fixed)


# §103: standard Arabic renderings of technical terms, and the
# wrong renderings the model invented live (2026-12-08 benchmark
# vs DeepSeek — free chat wrote Eigenvector as "المقاييس", and
# the tutor glossed Eigenvalue as "المتجهات الذاتية", swapping
# the pair). The table is the authority the prompt glossary and
# the deterministic fixer both read: the English term, its
# correct Arabic rendering, and the wrong Arabic rendering(s)
# the model has used for it (empty when none is known). The
# glossary only names terms the message actually mentions — a
# lookup by term, not a list of topics — so an unlisted topic
# that mentions Eigenvector gets the right rendering too.
_TERM_ARABIC = (
    # (English term, correct Arabic, wrong Arabic renderings)
    ("Eigenvalue", "القيم الذاتية", ()),
    ("Eigenvector", "المتجهات الذاتية", ("المقاييس",)),
    ("Linear combination", "التركيب الخطي",
     ("خطأ خطي", "الخطأ الخطي")),
    ("Linear transformation", "التحويل الخطي", ()),
    ("Vector space", "الفضاء المتجهي", ()),
    ("Matrix", "المصفوفة", ()),
    ("Vector", "المتجه", ()),
    ("Determinant", "المحدد", ()),
    ("Basis", "الأساس", ()),
    ("Span", "الامتداد الخطي", ()),
    ("Rank", "الرتبة", ()),
    ("Kernel", "النواة", ()),
    ("Gradient descent", "الانحدار التدريجي", ()),
    ("Singular value decomposition", "تحليل القيم المنفردة", ()),
    ("Principal component analysis", "تحليل المكونات الرئيسية", ()),
    ("Least squares", "المربعات الصغرى", ()),
    ("Neural network", "الشبكة العصبية", ()),
    ("Machine learning", "التعلم الآلي", ()),
    ("Deep learning", "التعلم العميق", ()),
)
_TERM_ARABIC_BY_EN = {en.lower(): ar for en, ar, _ in _TERM_ARABIC}
_TERM_ARABIC_BY_AR = {ar: en for en, ar, _ in _TERM_ARABIC}
_TERM_ARABIC_ALL = {ar for _, ar, _ in _TERM_ARABIC} | {
    w for _, _, ws in _TERM_ARABIC for w in ws}
_TERM_WRONG_ARABIC = {w: (en, ar) for en, ar, ws in _TERM_ARABIC
                      for w in ws}


def _strip_ar_plural_suffix(word: str) -> str:
    """Strip one regular Arabic plural/feminine suffix for
    matching: ات / ون / ين / ة — so "المتجهات" matches the
    glossary's "المتجه" and "المصفوفة" matches "المصفوفة".
    Only when the word stays ≥3 chars, so short words are
    never emptied. The input is expected _norm_ar'd, so the
    feminine ending is ه, not ة."""
    for suf in ("ات", "ون", "ين", "ه"):
        if word.endswith(suf) and len(word) > len(suf) + 2:
            return word[:-len(suf)]
    return word


def _glossary_note(text: str) -> str:
    """§103: the terminology lines for the technical terms the
    text actually mentions — each with its correct Arabic
    rendering and, when one is known, the wrong rendering
    never to use. A term counts as mentioned by its English
    form (case-insensitive, plural-tolerant), by its correct
    Arabic rendering (plural-tolerant: "المتجهات" matches
    "المتجه"), or by a known wrong rendering ("المقاييس" in
    the text fires the Eigenvector line, correcting it).
    Empty when no listed term is mentioned, so most prompts
    are untouched."""
    if not text:
        return ""
    lower = text.lower()
    norm_text = " ".join(_strip_ar_plural_suffix(w)
                         for w in _norm_ar(text).split())
    norm_raw = _norm_ar(text)
    lines = []
    for en, ar, wrong in _TERM_ARABIC:
        hit = re.search(r"(?<![A-Za-z])" + re.escape(en.lower())
                        + r"s?(?![A-Za-z])", lower)
        if not hit:
            ar_norm = " ".join(_strip_ar_plural_suffix(w)
                               for w in _norm_ar(ar).split())
            if ar_norm and ar_norm in norm_text:
                hit = True
        if not hit:
            for w in wrong:
                if _norm_ar(w) in norm_raw:
                    hit = True
                    break
        if hit:
            line = f"{en} = {ar}"
            if wrong:
                line += " (never " + ", ".join(wrong) + ")"
            lines.append(line)
    if not lines:
        return ""
    return ("Terminology — use these exact Arabic renderings when "
            "you write these terms in Arabic (or keep the English "
            "term): " + "; ".join(lines) + ".")


def _fix_wrong_term_phrases(text: str) -> str:
    """§103: deterministic repair for wrong Arabic renderings
    of technical terms — the blind spot of the slip repair
    (every word here is Arabic, so _find_foreign_slips cannot
    see it) and of _fix_reversed_tech_phrases (these are not
    reversed renderings). Four shapes: (1) a swapped gloss
    anchored on the English term — "Eigenvalue (المتجهات
    الذاتية)" — the parenthetical is replaced with the term's
    own Arabic; (1b) the same mismatch written entirely in
    Arabic — "القيم الذاتية (المتجهات الذاتية)" — the live
    tutor confusion; (2) a known wrong rendering as the gloss
    — "المقاييس (Eigenvectors)" — replaced the same way; (2b)
    a known wrong rendering standing bare, replaced only when
    the text is about that term's family (some other listed
    rendering or the English term also appears), so a
    legitimate "مقاييس الأداء" is never touched. Plus the one
    unambiguous wrong phrase, "خطأ خطي" (the live
    mistranslation of "linear combination"), replaced with
    "تركيب خطي" wherever it appears. Code / URLs / HTML /
    math are stashed first, as in _fix_reversed_tech_phrases.
    Idempotent: a correct gloss is never touched."""
    if not text or not _ARABIC_SCRIPT_RE.search(text):
        return text
    spans: list[str] = []

    def _stash(m: "re.Match[str]") -> str:
        spans.append(m.group(0))
        return "\x02%d\x02" % (len(spans) - 1)

    stashed = _PROTECTED_SPAN_RE.sub(_stash, text)
    terms = sorted(_TERM_ARABIC_BY_EN, key=len, reverse=True)
    # (1) English term with an Arabic gloss in parens.
    gloss_pat = re.compile(
        r"\b(" + "|".join(re.escape(t) for t in terms) + r")s?"
        r"\s*\(\s*([^()]{1,40}?)\s*\)", re.IGNORECASE)

    def _fix_gloss(m: "re.Match[str]") -> str:
        correct = _TERM_ARABIC_BY_EN[m.group(1).lower()]
        gloss = m.group(2).strip()
        if gloss in _TERM_ARABIC_ALL and gloss != correct:
            return f"{m.group(1)} ({correct})"
        return m.group(0)

    fixed = gloss_pat.sub(_fix_gloss, stashed)
    # (1b) An Arabic term with an Arabic gloss in parens that is
    # a DIFFERENT listed term — "القيم الذاتية (المتجهات
    # الذاتية)" — the live tutor confusion, written entirely in
    # Arabic, which (1) cannot see (no English term). A
    # parenthetical gloss denotes the same concept, so two
    # different listed terms there is always a mismatch; the
    # gloss is replaced with the head term's English.
    ar_terms = sorted(_TERM_ARABIC_BY_AR, key=len, reverse=True)
    ar_gloss_pat = re.compile(
        r"(" + "|".join(re.escape(t) for t in ar_terms) + r")"
        r"\s*\(\s*([^()]{1,40}?)\s*\)")

    def _fix_ar_gloss(m: "re.Match[str]") -> str:
        head = m.group(1)
        gloss = m.group(2).strip()
        if gloss in _TERM_ARABIC_BY_AR and gloss != head:
            return f"{head} ({_TERM_ARABIC_BY_AR[head]})"
        return m.group(0)

    fixed = ar_gloss_pat.sub(_fix_ar_gloss, fixed)
    # (2) A known wrong Arabic rendering with the English term
    # in parens — "المقاييس (Eigenvectors)".
    if _TERM_WRONG_ARABIC:
        wrong_pat = re.compile(
            r"(" + "|".join(re.escape(w)
                            for w in _TERM_WRONG_ARABIC) + r")"
            r"\s*\(\s*(" + "|".join(re.escape(t) for t in terms)
            + r")s?\s*\)")

        def _fix_reverse_gloss(m: "re.Match[str]") -> str:
            _en, ar = _TERM_WRONG_ARABIC[m.group(1)]
            return f"{ar} ({m.group(2)})"

        fixed = wrong_pat.sub(_fix_reverse_gloss, fixed)
    # (2b) A known wrong rendering standing bare — "Eigenvector
    # يسمى المقاييس" — replaced with the correct Arabic, but
    # only when the text is about that term's family: some
    # OTHER correct listed rendering, or the English term,
    # must also appear, so a legitimate "مقاييس الأداء"
    # (performance measures, no vector term anywhere) is
    # never touched.
    correct_ar = set(_TERM_ARABIC_BY_AR)
    for wrong_w, (en_w, ar_w) in _TERM_WRONG_ARABIC.items():
        if wrong_w not in fixed:
            continue
        family = any(c in fixed for c in correct_ar if c != ar_w)
        if not family:
            family = bool(re.search(
                r"(?<![A-Za-z])" + re.escape(en_w.lower())
                + r"s?(?![A-Za-z])", fixed.lower()))
        if family:
            fixed = fixed.replace(wrong_w, ar_w)
    # (3) The bare wrong phrase, wherever it appears.
    fixed = fixed.replace("الخطأ الخطي", "التركيب الخطي")
    fixed = fixed.replace("خطأ خطي", "تركيب خطي")
    return re.sub(r"\x02(\d+)\x02",
                  lambda m: spans[int(m.group(1))], fixed)


# §103: scripts that are never legitimate in an Arabic/English
# answer — CJK, Cyrillic, Hebrew and the like. Greek is NOT in
# the set: λ, Σ, π are legitimate maths. The slip repair is
# LLM-dependent (it can fail on quota, throttle or the turn
# deadline — the live free-chat answer kept its CJK/Cyrillic
# fragments through it), so the strip is the deterministic
# last tier: after the repair passes, any such character still
# in the prose is removed, not repaired — a missing word beats
# gibberish in the user's language. Scripts the QUESTION
# itself uses are never stripped (a Russian question may
# legitimately quote Russian).
_CJK_RE = re.compile(
    r"[\u3400-\u4DBF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]")
_HEBREW_RE = re.compile(r"[\u0590-\u05FF]")


def _strip_never_legitimate_scripts(text: str, question: str) -> str:
    """§103: remove CJK / Cyrillic / Hebrew characters from the
    prose of a reply — code, URLs, HTML and math are stashed
    first and restored byte-identical, and a script the
    question itself uses is never stripped. A strip that
    leaves doubled spaces or a space before punctuation is
    tidied like the citation strip."""
    if not text:
        return text
    question = question or ""
    drop_cyrillic = not _CYRILLIC_RE.search(question)
    drop_cjk = not _CJK_RE.search(question)
    drop_hebrew = not _HEBREW_RE.search(question)
    if not (drop_cyrillic or drop_cjk or drop_hebrew):
        return text
    spans: list[str] = []

    def _stash(m: "re.Match[str]") -> str:
        spans.append(m.group(0))
        return "\x02%d\x02" % (len(spans) - 1)

    stashed = _PROTECTED_SPAN_RE.sub(_stash, text)
    if drop_cyrillic:
        stashed = _CYRILLIC_RE.sub("", stashed)
    if drop_cjk:
        stashed = _CJK_RE.sub("", stashed)
    if drop_hebrew:
        stashed = _HEBREW_RE.sub("", stashed)
    stashed = re.sub(r" {2,}", " ", stashed)
    stashed = re.sub(r"\s+([.,;:!?،؟])", r"\1", stashed)
    return re.sub(r"\x02(\d+)\x02",
                  lambda m: spans[int(m.group(1))], stashed)


def _repair_foreign_slips(text: str, question: str) -> str:
    """Constrained repair passes for foreign-word slips: the
    detector names the slipped words, a small LLM JSON call
    maps each to its correct replacement IN ITS SENTENCE, and
    the replacements are applied deterministically. A pass is
    accepted only when the detector finds strictly fewer slips
    in the result and the length stays sane — otherwise the
    previous text is kept, so a bad repair can never make the
    answer worse. No slips means no LLM call at all. Any
    failure (bad JSON, no usable fixes, repair rejected) also
    returns the best text so far: the answer is never lost.

    Fix round 9: the round-8 single pass could not fix a
    slip-heavy answer, for two reasons proven live. First, the
    repair LLM's natural fix for a fused token drops the Latin
    half and orphans the other half ("صناديقBounding Box" ->
    "صناديق Box"), so the strict acceptance check rejected the
    whole repair and kept the original — the repair now
    iterates, so an orphaned "Box" is itself a slip in the
    next pass and gets fixed there. Second, the text is first
    passed through _separate_mixed_scripts, so the detector
    and the repair agree on the fused tokens (a fused phrase
    word is already clean; a fused stray word is visible to
    the repair). At most three passes, at most fifteen words
    per call, so the fixes JSON stays small.

    Fix round 86: reversed Arabic renderings of technical terms
    ("العميق تعلم") are fixed deterministically FIRST — the
    detector below cannot see them (no foreign script), so they
    are replaced with the English standard term before slip
    detection runs. A DeepThink answer rewritten by the clean
    model never reaches this function (handle_message skips it),
    and the rewrite prompt already owns word order there."""
    text = _fix_reversed_tech_phrases(text)
    text = _separate_mixed_scripts(text)
    best = text
    for _ in range(_REPAIR_MAX_PASSES):
        slips = _find_foreign_slips(text, question)
        if not slips:
            return text
        batch = slips[:_REPAIR_MAX_WORDS_PER_CALL]
        # The answer's language is the question's language by
        # the _question_script rule — the same target the
        # detector used, so the repair never "fixes" a correct
        # Arabic reply to a mixed question into English.
        target = _question_script(question)
        lang_name = "Arabic" if target == "arabic" else "English"
        prompt = (
            f"You fix foreign words that slipped into an otherwise "
            f"{lang_name} answer.\n"
            "The answer text is below. The following words do not "
            "belong in it: " + ", ".join(batch) + ".\n"
            "Return JSON only: {\"fixes\": {\"<word as it appears>\": "
            f"\"<correct {lang_name} replacement>\"}}.\n"
            "Rules:\n"
            "- Replace the listed words. Change nothing else: "
            "keep the structure, length, punctuation, numbers, code, "
            "URLs, and all technical terms (YOLO, CNN, GPU, FPS, "
            "R-CNN, Python, Object Detection, Deep Learning, ...) "
            "exactly as they are.\n"
            "- Each replacement must be the correct " + lang_name
            + " for that word IN ITS SENTENCE — use the sentence "
            "context, so a verb gets the right tense and form.\n"
            "- If a listed word is actually a legitimate technical "
            "term, map it to itself (keep it unchanged).\n"
            "- If a listed word is a misspelled technical term, map "
            "it to the correctly spelled term.\n"
            "- Also fix any obviously garbled word fragment in the "
            "text (a word fused to stray punctuation such as * or "
            "a quote mark, or a fragment of a word) — replace the "
            "fragment with the correct " + lang_name + " word for "
            "its sentence.\n"
            "Text:\n" + text)
        try:
            # Fix round 11: the repair's word mappings must never
            # come from the reasoning model (same poison-provider
            # rule as the rewrite — its bad Arabic is what the
            # repair is cleaning up).
            data = _llm_json(prompt, min_interval=2.0,
                             exclude={"nvidia"})
        except Exception:  # noqa: BLE001 - keep the best text
            return best
        fixes = data.get("fixes") if isinstance(data, dict) else None
        if not isinstance(fixes, dict) or not fixes:
            return best
        repaired = text
        applied = 0
        # Fix round 11: substitutions must never touch code, URLs
        # or HTML. The detector masks them when FINDING slips, but
        # the substitution was global — so a word flagged in the
        # prose was also replaced inside a fenced code block
        # (live db1a606: "def forward" became "def الأمامي",
        # "images.size(0)" became "images.الحجم(0)"). Stash the
        # protected spans, substitute in the prose only, then
        # restore them byte-identical.
        _spans: list[str] = []

        def _stash_span(m: "re.Match[str]") -> str:
            _spans.append(m.group(0))
            return "\x02%d\x02" % (len(_spans) - 1)

        stashed = _PROTECTED_SPAN_RE.sub(_stash_span, repaired)
        for key, value in fixes.items():
            if not isinstance(key, str) or not isinstance(value, str):
                continue
            key = key.strip()
            value = value.strip()
            if not key or not value or "\n" in value or len(value) > 80:
                continue
            stashed, n = _substitute_fix(stashed, key, value)
            if n:
                applied += 1
        repaired = re.sub(r"\x02(\d+)\x02",
                          lambda m: _spans[int(m.group(1))], stashed)
        if not applied:
            return best
        if not (_REPAIR_MIN_LEN_RATIO * len(text)
                <= len(repaired)
                <= _REPAIR_MAX_LEN_RATIO * len(text)):
            return best
        if len(_find_foreign_slips(repaired, question)) >= len(slips):
            return best
        text = repaired
        best = repaired
    # §103: deterministic last tier — the passes above are LLM
    # calls and can fail (quota, throttle, turn deadline); the
    # live free-chat answer kept its CJK/Cyrillic fragments
    # through them. Any never-legitimate script still in the
    # prose is stripped, not repaired.
    stripped = _strip_never_legitimate_scripts(best, question)
    if stripped != best:
        logger.info("stripped never-legitimate script characters "
                    "the slip repair could not fix")
        best = stripped
    return best


# Fix round 10: the architectural rewrite for DeepThink answers.
# The reasoning model's Arabic is unreliable in TWO directions
# at once — foreign-word slips (rounds 8–9) AND mistranslations
# (live 0e30086: "YOLO (أنت فقط انظر مرة)", reversed "(العميق
# التعلم)", "للشبهات" for objects, "فقدان" for loss). A word
# repair cannot fix either reliably: it mistranslates the very
# terms it should keep (the detector flags the words of "You
# Only Look Once", so the repair translated the acronym
# expansion). The fix is to rewrite the whole answer with the
# clean default model (llm.chat — the failover chain whose
# primary is Groq Qwen, proven live to write clean Arabic in
# free chat), from the question + thinking + draft. The thinking
# block still comes from the reasoning model, unchanged.
# A rewrite that changes the length this much is a summary or
# an invention, not a rewrite — reject it and keep the draft.
_REWRITE_MIN_LEN_RATIO = 0.5
_REWRITE_MAX_LEN_RATIO = 1.8
# The thinking is supporting context for the rewriter, not the
# answer — cap it so a long reasoning trace cannot blow the
# prompt budget (the prompt guard caps at 90,000 chars anyway).
# Fix round 11: 2000, not 8000 — live reasoning is short, and
# every character of thinking is prompt tokens against the
# primary's per-minute budget; a long draft plus 8000 chars of
# thinking is what pushes a rewrite call over it.
_REWRITE_THINKING_CHARS = 2000

# §86: DeepThink effort levels (user: "عايز اضيف effort من
# اول low لغاية ultra"). The level rides per-message as
# deepthink_effort and controls the reasoning depth of the
# DeepThink path ONLY — it never changes the pills, the modes,
# or the failover chain.
#   low:    fast answer, default model, minimal reasoning —
#           effectively DeepThink off (quick, concise).
#   medium: reasoning model, concise thinking + clean rewrite.
#   high:   reasoning model, full thinking + clean rewrite —
#           the DeepThink ON behaviour before this change.
#   ultra:  reasoning model, full thinking + clean rewrite +
#           an extra verification pass (clean model only).
# The default when DeepThink is turned on is high, so existing
# behaviour is preserved. The thinking budget is a prompt
# budget, not a truncation of the answer: the rewrite /
# verification prompt shows at most this many chars of
# thinking (with a "[...]" marker) — the draft itself is
# never cut.
_DEEPTHINK_EFFORTS = ("low", "medium", "high", "ultra")
_DEEPTHINK_DEFAULT_EFFORT = "high"
_DEEPTHINK_THINKING_CHARS = {
    "low": 0, "medium": 600, "high": _REWRITE_THINKING_CHARS,
    "ultra": 4000}
# Medium reasons concisely: the reasoning model is told to keep
# its thinking brief. A prompt instruction, not a token cap —
# the API exposes no reasoning budget here — and it must never
# contain the step-by-step text (fix round 7: that instruction
# is for the fallback chain only, and the reasoning model would
# narrate it into the content stream).
_MEDIUM_CONCISE_INSTRUCTION = (
    "Keep your reasoning brief and to the point: a short outline "
    "of the key points, then the answer. Do not explore "
    "alternatives at length.")
# §88 — DeepThink latency budget. Ultra never answered live in
# 4 min: the reasoning call retried 3 x 30 s, then the rewrite
# and the verification each walked the unbounded chain (3
# attempts x 30 s per provider, plus OTPM waits). The reasoning
# call gets ONE long attempt (a reasoning model needs time, but
# a failed attempt must fail over fast, not retry the same slow
# model), and the rewrite / verification are skipped outright
# once the turn's budget is spent — the draft is kept, never
# lost. Low needs none of this: it already takes the plain
# default-model path (deepthink is False for low), and its live
# slowness was the OTPM waits fixed in the LLM client.
_DEEPTHINK_REASONING_TIMEOUT_S = 45.0
_DEEPTHINK_BUDGET_S = 50.0
# §106: the reasoning attempt's output cap. Reasoning tokens share
# max_tokens with the answer (NVIDIA docs: set it to 4096 or higher
# for a reasoning model, or the reply is cut off inside the
# reasoning with finish_reason "length"). The tutor JSON needs
# ~350-600 content tokens on top of the reasoning; 1024 was spent
# on reasoning alone, so the JSON came back truncated and the turn
# reported reasoning_failed. The plain-chain retry keeps 1024 —
# it pays for no reasoning.
_DEEPTHINK_REASONING_MAX_TOKENS = 4096
# §106: budget reserved for the plain-chain retry (attempt 2) —
# one JSON walk: Groq Qwen ~5 s + one failover. Attempt 1 (reasoning
# + its internal fallback walk) may never consume this slice.
_LLM_JSON_REASONING_RETRY_RESERVE_S = 15.0
_DEEPTHINK_PASS_TIMEOUT_S = 15.0
_DEEPTHINK_PASS_MAX_ATTEMPTS = 1


def _normalize_deepthink_effort(value: object) -> str:
    """The effort for this message: one of _DEEPTHINK_EFFORTS,
    case-insensitive; anything missing or unknown is the
    default (high). The API layer rejects unknown values with
    a 400 — this is the backstop for direct handle_message
    callers, so an unknown level can never silently change
    the DeepThink path."""
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _DEEPTHINK_EFFORTS:
            return lowered
    return _DEEPTHINK_DEFAULT_EFFORT


def _deepthink_not_attempted_fields(state: dict) -> dict:
    """The deepthink trio for a turn that answered WITHOUT
    attempting reasoning (Stage B): a reroute (the caller runs
    the library search instead), a deterministic answer (the
    library-meta reply, the learn-path reply, the grounded
    answer), or a failure before the reasoning call (no LLM,
    search forced but failed, turn deadline spent). The status
    says reasoning was not attempted — never a fake "ok" — the
    effort is the one the user asked for (None when DeepThink
    was not requested for this mode), and verified is False.
    The client shows no generic DeepThink note for a truthy
    status, so a reroute the client continues elsewhere
    (/qa/ask) never wears one — the live bug was exactly that
    note, caused by these returns carrying no status at all."""
    requested = bool(state.get("deepthink")) and deepthink_allowed(
        state.get("chat_mode"))
    effort = _normalize_deepthink_effort(state.get("deepthink_effort"))
    return {"deepthink_status": ("not_attempted" if requested else None),
            "deepthink_effort": effort if requested else None,
            "deepthink_verified": False}


# Arabic clitic prefixes: the definite article (with or
# without the tatweel) and the single-letter conjunctions /
# prepositions. They glue to the following word in normal
# Arabic writing, including to a Latin technical term.
_REWRITE_CLITIC_PREFIX_RE = re.compile(r"^(?:الـ?|[وفبلك])+")


def _rewrite_has_hard_slips(text: str, question: str) -> bool:
    """Unambiguous foreign contamination in a rewritten answer:
    a letter of a script foreign to both the answer language and
    Latin (Cyrillic, kana, CJK, ...), or a token fusing Arabic
    and Latin letters. Latin words alone are NOT hard slips —
    technical terms stay in English — so this never rejects a
    clean rewrite for its vocabulary. That is the trap a
    _find_foreign_slips check would fall into: it flags the
    words of "You Only Look Once", so a clean rewrite would be
    rejected for containing them. Code, URLs and HTML are
    masked, and a script the question itself uses is allowed.
    Fix round 11: an Arabic clitic prefix glued to a Latin term
    ("وYOLOv3", "الـBackbone", "وبYOLO") is normal Arabic
    orthography — the conjunctions/prepositions and the
    definite article attach to the following word — not a slip.
    The prefixes are stripped before the script check, so only
    a token with a substantive Arabic part fused to Latin
    ("كشفObjects") counts. (Proven by the real-model probe:
    a perfect rewrite was rejected for "وYOLOv3".)"""
    if not text or not question:
        return False
    question_has_other = any(
        _script_of_char(ch) == "other" for ch in question)
    masked = _mask_protected_spans(text)
    for match in _WORD_RE.finditer(masked):
        token = _REWRITE_CLITIC_PREFIX_RE.sub("", match.group(0))
        if not token:
            continue
        scripts = {_script_of_char(ch) for ch in token}
        scripts.discard(None)
        if "other" in scripts and not question_has_other:
            return True
        if "arabic" in scripts and "latin" in scripts:
            return True
    return False


def _rewrite_deepthink_answer(question: str, draft: str,
                              thinking: str | None,
                              thinking_chars: int
                              = _REWRITE_THINKING_CHARS,
                              deadline: float | None = None,
                              deepen: bool = False
                              ) -> str | None:
    """Rewrite a DeepThink draft with the clean default model.
    Returns the rewritten answer, or None when the rewrite must
    not be used (no question language, empty draft, rewrite call
    failed, empty rewrite, length outside the sanity ratios,
    hard foreign contamination in the rewrite, or a fenced code
    block altered or dropped). The caller keeps the draft in
    every None case — the answer is never lost.
    The rewrite is accepted on length + hard-slip checks only:
    _find_foreign_slips is deliberately NOT run on it, because
    it flags the words of "You Only Look Once" and would reject
    a clean rewrite for its technical terms.
    Fix round 11: the rewrite never runs on the reasoning model
    (exclude={"nvidia"}) — a silent failover to it on a primary
    429 returns garbled text the acceptance checks cannot catch
    (proven: the exact live try-1 text passes them verbatim),
    and a realistic rewrite call is ~5000-10000 tokens against
    Groq's 6000 TPM, so long drafts plausibly 429. §86: it also
    never runs on the Groq failover model (groq_failover=False)
    — gpt-oss-120b kept "يولو (أنت فقط انظر مرة)" at low AND
    medium reasoning effort and added foreign slips at medium;
    Qwen stays the rewrite model. When the
    first call fails it is retried once without the thinking
    context, the smaller prompt. Every fenced code block from
    the draft must survive verbatim in the rewrite, or it is
    rejected — the rewrite must never alter code.
    §86: `thinking_chars` is the effort's thinking budget for
    the prompt (medium 600, high 2000, ultra 4000) — the
    default is the high value, so existing callers are
    unchanged."""
    # Target language: any Arabic script in the question means
    # Arabic (see _question_script). A question with no letters
    # at all still skips the rewrite, as before. The failover /
    # exclusion / retry logic below is untouched (rounds 10/11).
    target = _question_script(question)
    if target is None or not draft.strip():
        return None
    lang_name = "Arabic" if target == "arabic" else "English"
    # The draft's fenced code blocks, for the post-check below —
    # normalised the same way the rewrite output is (the
    # citation strip collapses spaces and removes [n]), so the
    # comparison is apples to apples whether or not the caller
    # pre-stripped the draft (live, _generate already did).
    draft_blocks = [_strip_citation_markers(block)
                    for block in _FENCE_RE.findall(draft)]

    def _build_prompt(use_thinking: str | None) -> str:
        thinking_part = ""
        if use_thinking:
            shown = use_thinking.strip()
            if len(shown) > thinking_chars:
                shown = shown[:thinking_chars] + "\n[...]"
            thinking_part = (
                "\n\nThe reasoning that led to the draft answer (context "
                "only — do not quote it, and do not put any of it in the "
                "answer):\n" + shown)
        # Code-emission guarantee (round 11 follow-up): the draft
        # had no code example to preserve, so the rewrite must ADD
        # one when the topic is technical — otherwise the gap (an
        # explanation with no example) survives the rewrite. A
        # draft that already has a block needs no addition; the
        # verbatim rule below covers it.
        code_rule = (
            "- If the draft explains a technical or programming "
            "topic but contains no code example, add one short, "
            "correct fenced code example (with the language tag) "
            "that illustrates the main concept.\n"
            if not _FENCE_RE.search(draft) else "")
        # §91 (Ultra): the rewrite is not just a language
        # cleanup — the live Ultra answer was a reworded copy of
        # the default answer, same structure, nothing deeper.
        # When deepening, the reasoning is used to STRENGTHEN
        # the answer: add any important point, example, or
        # qualification from the reasoning that the draft missed,
        # so the final answer is materially deeper than the
        # draft, not just cleaner. The length ratios still bound
        # it (a rewrite that doubles the draft is rejected).
        deepen_rule = (
            "- Use the reasoning to strengthen the answer: add "
            "any important point, example, or qualification from "
            "the reasoning that the draft missed — the final "
            "answer must be deeper than the draft, not just a "
            "cleaner rewording of it.\n"
            if deepen else "")
        return (
            f"Rewrite the draft answer below in clean, natural {lang_name}. "
            f"The draft was written by another model whose {lang_name} is "
            "unreliable: it mixes in foreign words and mistranslates "
            "technical terms word by word.\n"
            "Rules:\n"
            "- Preserve EVERYTHING: every section, heading, fact, number, "
            "example, code block, table and equation. Do not shorten, "
            "summarise, or drop anything.\n"
            + deepen_rule +
            "- Write every equation in LaTeX: a display equation between "
            "$$...$$ on its own line, an inline expression between $...$ "
            "inside a sentence. If the draft states a formula as plain "
            "text, convert it to LaTeX — never leave a formula as plain "
            "text.\n"
            "- Write natural " + lang_name + " with correct word order.\n"
            "- Keep technical terms in English in their standard form: "
            "YOLO (You Only Look Once), Deep Learning, Machine Learning, "
            "Backbone, Loss, Loss Function, Mean Squared Error, Bounding "
            "Boxes, Object Detection, and every other technical term. "
            "Never translate a technical term or an acronym expansion "
            f"into {lang_name}.\n"
            "- Fix any foreign word, garbled fragment, or wrong-word "
            "translation in the draft.\n"
            "- Also fix Arabic phrases that are literal word-by-word "
            "renderings of technical terms — use the standard Arabic "
            "term instead. For example, real-time applications are "
            "تطبيقات الزمن الحقيقي, Loss is الخسارة, objects are "
            "الكائنات, and Backbone stays Backbone. Do not invent "
            "technical terms — and if a term in the draft is not a "
            "real technique (it was invented by the draft's model), "
            "drop it rather than preserving it.\n"
            "- Reproduce every code block byte-for-byte: never "
            "translate identifiers inside code, and never drop "
            "a block.\n"
            + code_rule +
            "- Return ONLY the rewritten answer, nothing else.\n"
            f"Question:\n{question}\n\nDraft answer:\n{draft}"
            + thinking_part)

    def _attempt(use_thinking: str | None) -> str | None:
        # §88: past the turn's DeepThink budget, do not start
        # another pass — the caller keeps the draft.
        if deadline is not None and time.monotonic() > deadline:
            return None
        try:
            rewritten = llm.chat(
                [{"role": "system",
                  "content": "You rewrite draft answers into clean, "
                             f"natural {lang_name}. Return only the "
                             "rewritten answer."},
                 {"role": "user",
                  "content": _build_prompt(use_thinking)}],
                temperature=0.0, exclude={"nvidia"},
                groq_failover=False,
                # §88: bounded — one short attempt per provider,
                # never the unbounded 3 x 30 s chain.
                # §98 (N-13): the walk divides the time left on
                # the DeepThink deadline by the chain length.
                timeout_s=_chain_walk_timeout(
                    _DEEPTHINK_PASS_TIMEOUT_S, deadline),
                max_attempts=_DEEPTHINK_PASS_MAX_ATTEMPTS)
        except Exception:  # noqa: BLE001 - retry or keep the draft
            return None
        rewritten, _ = _split_thinking(rewritten)
        rewritten = _strip_citation_markers(rewritten).strip()
        if not rewritten:
            return None
        # Every fenced code block from the draft must survive
        # verbatim — the rewrite must never alter code (live
        # db1a606 broke identifiers; the repair's global
        # substitution is fixed separately, and the rewrite is
        # held to the same bar deterministically).
        if any(block not in rewritten for block in draft_blocks):
            return None
        if not (_REWRITE_MIN_LEN_RATIO * len(draft)
                <= len(rewritten)
                <= _REWRITE_MAX_LEN_RATIO * len(draft)):
            return None
        if _rewrite_has_hard_slips(rewritten, question):
            return None
        return rewritten

    out = _attempt(thinking)
    if out is None and thinking:
        # The first call failed (most plausibly the primary
        # rate-limited on the large prompt) — retry once
        # without the thinking context, the smaller prompt.
        out = _attempt(None)
    return out


def _verify_deepthink_answer(question: str, answer: str,
                             thinking: str | None,
                             thinking_chars: int
                             = _DEEPTHINK_THINKING_CHARS["ultra"],
                             deadline: float | None = None
                             ) -> str | None:
    """§86, Ultra only: a second clean-model pass over the final
    answer (the rewrite, or the draft when the rewrite was
    rejected). The verifier re-reads the answer against the
    thinking that produced it, fixes mistranslations and errors
    the reasoning contradicts, and checks every fenced code
    block survives verbatim. Returns the verified answer, or
    None when it must not be used — the caller keeps the
    current answer in every None case, so the answer is never
    lost. The same safeguards as the rewrite: the clean
    default model only (exclude={"nvidia"} — the reasoning
    model must never verify its own answer), one retry without
    the thinking context, and acceptance on length ratios +
    hard slips + code-verbatim only (no _find_foreign_slips,
    for the same "You Only Look Once" reason). Skipped when
    there is no thinking to verify against. §88: `deadline`
    is the turn's DeepThink budget — past it, no pass starts,
    and each attempt is bounded like the rewrite's."""
    target = _question_script(question)
    if target is None or not answer.strip() or not thinking:
        return None
    lang_name = "Arabic" if target == "arabic" else "English"
    answer_blocks = [_strip_citation_markers(block)
                     for block in _FENCE_RE.findall(answer)]

    def _build_prompt(use_thinking: str | None) -> str:
        thinking_part = ""
        if use_thinking:
            shown = use_thinking.strip()
            if len(shown) > thinking_chars:
                shown = shown[:thinking_chars] + "\n[...]"
            thinking_part = (
                "\n\nThe reasoning that produced the final answer "
                "(context only — do not quote it, and do not put "
                "any of it in the answer):\n" + shown)
        return (
            f"Verify the final answer below in clean, natural {lang_name}. "
            "The answer was written by another model whose "
            f"{lang_name} is unreliable: it mixes in foreign words "
            "and mistranslates technical terms word by word.\n"
            "Rules:\n"
            "- Re-read the answer against the reasoning: fix any "
            "mistranslation, wrong word, or factual error the "
            "reasoning contradicts.\n"
            "- Fix any foreign word, garbled fragment, or wrong-word "
            "translation that is still in the answer.\n"
            "- Preserve EVERYTHING else: every section, heading, "
            "fact, number, example, code block, table and equation. "
            "Do not shorten, summarise, or drop anything.\n"
            "- Keep technical terms in English in their standard "
            "form: YOLO (You Only Look Once), Deep Learning, "
            "Machine Learning, Backbone, Loss, Loss Function, Mean "
            "Squared Error, Bounding Boxes, Object Detection, and "
            "every other technical term. Never translate a technical "
            f"term or an acronym expansion into {lang_name}.\n"
            "- Reproduce every code block byte-for-byte: never "
            "translate identifiers inside code, and never drop "
            "a block.\n"
            "- Return ONLY the verified answer, nothing else.\n"
            f"Question:\n{question}\n\nFinal answer:\n{answer}"
            + thinking_part)

    def _attempt(use_thinking: str | None) -> str | None:
        # §88: past the turn's DeepThink budget, do not start
        # another pass — the caller keeps the answer.
        if deadline is not None and time.monotonic() > deadline:
            return None
        try:
            verified = llm.chat(
                [{"role": "system",
                  "content": "You verify final answers against "
                             "their reasoning. Return only the "
                             f"verified answer, in {lang_name}."},
                 {"role": "user",
                  "content": _build_prompt(use_thinking)}],
                temperature=0.0, exclude={"nvidia"},
                groq_failover=False,
                # §88: bounded — one short attempt per provider,
                # never the unbounded 3 x 30 s chain.
                # §98 (N-13): the walk divides the time left on
                # the DeepThink deadline by the chain length.
                timeout_s=_chain_walk_timeout(
                    _DEEPTHINK_PASS_TIMEOUT_S, deadline),
                max_attempts=_DEEPTHINK_PASS_MAX_ATTEMPTS)
        except Exception:  # noqa: BLE001 - retry or keep the answer
            return None
        verified, _ = _split_thinking(verified)
        verified = _strip_citation_markers(verified).strip()
        if not verified:
            return None
        if any(block not in verified for block in answer_blocks):
            return None
        if not (_REWRITE_MIN_LEN_RATIO * len(answer)
                <= len(verified)
                <= _REWRITE_MAX_LEN_RATIO * len(answer)):
            return None
        if _rewrite_has_hard_slips(verified, question):
            return None
        return verified

    out = _attempt(thinking)
    if out is None and thinking:
        # Same retry shape as the rewrite: once without the
        # thinking context, the smaller prompt.
        out = _attempt(None)
    return out


# Fix round 8: this only catches a WHOLE reply in the wrong
# language (dominant script). Single-word slips never flip the
# dominant script, so this retry can never fix them — and a
# regeneration can slip again. _repair_foreign_slips owns the
# slip case; this retry stays for whole-reply mismatches only.
# Do not extend it to slips.
def _language_mismatch(question: str, reply: str) -> bool:
    """True when the question and the reply are dominated by
    different scripts — e.g. an Arabic question answered with
    mostly-English analysis. Mixed text is fine as long as the
    question's script still dominates the reply: a few Latin
    words such as 'beIN Sports' inside an Arabic answer do not
    count as a mismatch. The QUESTION side uses _question_script
    (any-Arabic-letter rule), not the dominant script: a mixed
    question such as 'اريد machine learning' is Arabic even
    though Latin letters outnumber Arabic ones — the
    dominant-script test called it English, so a fully English
    reply to it was never retried. The REPLY side keeps the
    dominant script: Arabic prose with English technical terms
    still dominates Arabic, as it should."""
    question_script = _question_script(question)
    reply_script = _dominant_script(reply)
    return (question_script is not None and reply_script is not None
            and question_script != reply_script)


# Access-refusal markers (§96, P1-11): the short phrases a model
# uses when it refuses for lack of document access, in both
# languages — the same set as problem1_rag/app.py (one guard,
# two call sites). A refusal guard, not a question classifier:
# it only ever inspects an answer the model already produced.
_ACCESS_REFUSAL_MARKERS = (
    "can't access", "cannot access", "couldn't access",
    "could not access", "don't have access", "do not have access",
    "no access to", "not able to access", "unable to access",
    "i don't have access", "i cannot access",
    "لا يمكنني الوصول", "لا أستطيع الوصول", "لا استطيع الوصول",
    "ليس لدي وصول", "لا يمكنني الاطلاع", "لا أستطيع الاطلاع",
    "لا استطيع الاطلاع", "ليس لدي صلاحية", "لا أملك صلاحية",
    "لا املك صلاحية", "لا يمكنني الوصول إلى مستنداتك",
    "لا يمكنني الوصول الى مستنداتك",
)


def _is_access_refusal(answer: str) -> bool:
    """True when the answer refuses on the grounds of document
    access (mirrors problem1_rag/app.py, tightened §96).
    Normalised matching only: the answer AND the markers are
    lowercased with punctuation stripped, so a refusal with
    different punctuation still matches. Anchored, not bare
    substring: a refusal marker counts when it opens the answer
    (after a leading apology, e.g. "Sorry, I don't have
    access…"), or — anywhere in the text — when it names the
    user's OWN documents/files ("…your documents",
    "…مستنداتك"). A genuine answer that merely mentions access
    in another sense ("you have no access to that setting
    because…") matches neither rule and is not a refusal."""
    def _norm(text: str) -> str:
        text = re.sub(r"[^\w\s\u0600-\u06ff]", " ", text.lower())
        return re.sub(r"\s+", " ", text).strip()

    text = _norm(answer or "")
    if not text:
        return False
    for prefix in ("sorry", "i m sorry", "unfortunately",
                   "عذرا", "للاسف", "للأسف"):
        if text.startswith(prefix + " "):
            text = text[len(prefix):].strip(" ,:")
            break
    markers = [_norm(marker) for marker in _ACCESS_REFUSAL_MARKERS]
    if any(text.startswith(marker) for marker in markers):
        return True
    # Markers that name the user's own documents/files count
    # anywhere: a refusal buried mid-answer still refuses.
    _own_doc_keys = ("your document", "your file",
                     "personal document", "مستندات", "ملفات",
                     "الوثائق", "صلاحية")
    specific = [m for m in markers
                if any(key in m for key in _own_doc_keys)]
    return any(marker in text for marker in specific)


def _language_retry_note(question_is_arabic: bool) -> str:
    """The language rule, repeated for a retry — explicit and
    absolute, naming the required language. The Arabic case
    still allows English technical terms in their standard
    form (the mixed-input rule): 'no English at all' would
    force the model to translate 'Machine Learning' into
    Arabic, which is exactly the mistranslation the rule
    exists to prevent."""
    if question_is_arabic:
        return ("IMPORTANT: the user's message is in Arabic. Your "
                "ENTIRE answer must be in Arabic — every word, "
                "including the bullet list and the closing line. "
                "Technical terms stay in English in their standard "
                "form (Machine Learning, Deep Learning, YOLO) — "
                "never translate a technical term into Arabic — "
                "but do not write any other English.")
    return ("IMPORTANT: the user's message is in English. Your "
            "ENTIRE answer must be in English — every word, "
            "including the bullet list and the closing line. "
            "Do not write any Arabic.")


def _with_memories(prompt: str, memories: str | None) -> str:
    """Append the user's saved memories to a free-chat system
    prompt (decision 74). The memories are facts the user
    explicitly asked to be remembered; the model uses them when
    they are relevant. An empty value leaves the prompt
    untouched — most turns carry no memories."""
    if not memories:
        return prompt
    return (prompt + "\nThings to remember about this user (saved "
            "by them earlier — use them when they are relevant to "
            f"the answer):\n{memories}")


# Decision 74-fix: personal-memory rules, in BOTH free-chat
# system prompts (plain and grounded) — the base text, not
# conditional on memories existing. The model must answer
# questions about the user from the saved facts and the
# conversation first, never by searching the web for the user's
# own information, and never invent a name or personal detail.
# The rules are the safety net for the router: even when a
# personal question is misrouted to the grounded path, the
# model still answers from memory, not from a search.
_PERSONAL_MEMORY_RULES = (
    "Personal memory rules: if the user asks about themselves — "
    "their name, age, job, preferences, or anything they told "
    "you before — answer from the saved facts above and from "
    "this conversation first. Never use a web search for "
    "personal information the user already gave you. "
    "If no such fact is saved, say plainly, in the user's "
    "language, that you do not have it saved — never invent a "
    "name or any personal detail.")


# Unified modes (server P3 build): the free chain answers every
# prompt mode with a constrained system instruction on top of
# the base free-chat prompt — socratic asks guiding questions
# instead of answering, writing drafts and revises, summarize
# summarises the topic or the supplied context, translate
# translates, study_plan builds a plan, voice answers in a
# concise speakable style, flashcards generates question/answer
# cards. Tutor and quiz never reach this node (the router sends
# them to the tutor/quiz nodes); documents, deep_research and
# audio_overview are handled by the branches at the top of
# _node_free, not by a prompt.
_MODE_SYSTEM_PROMPTS = {
    "socratic": (
        "Socratic mode: do NOT give the answer directly. Ask one "
        "guiding question at a time that leads the user to "
        "discover the answer themselves; acknowledge each reply "
        "and ask the next question. Only summarise the answer "
        "once the user has reasoned it out."),
    "writing": (
        "Writing mode: help the user write and revise — the "
        "output is WRITTEN PROSE: flowing paragraphs of "
        "sentences in the requested language and style. No "
        "bullet lists, no numbered lists, no headings, no "
        "formulas, no code blocks, no explainer sections. When "
        "they provide text, return an improved version in prose "
        "plus a short prose note on what changed and why. When "
        "they ask for a draft, write it as prose."),
    "coding": (
        "Coding mode: help the user with programming — explain "
        "code, write or generate code, debug a pasted error "
        "together with its code, review code, suggest a "
        "refactor, or convert code between languages. Answer "
        "in the language the user asked in. Put every code "
        "sample in a fenced code block tagged with its "
        "language (```python, ```javascript, …) and keep the "
        "code complete and runnable — never a fragment that "
        "cannot run on its own unless the user asked for a "
        "snippet. Explain briefly what the code does and why, "
        "in plain words before or after the block. When code "
        "from the user's library is provided as context, use "
        "it: refer to the real function and file names in it "
        "instead of inventing names. When the user pastes an "
        "error without the code that raised it, say what is "
        "missing and what to paste. Never claim to have run "
        "the code or to have edited any file — this mode only "
        "answers in chat."),
    "summarize": (
        "Summarise mode: summarise the topic or the provided "
        "context — and ONLY that context, never add facts from "
        "outside it. A summary is SHORTER than its input: your "
        "whole answer must be at most 40% as long (in characters) "
        "as the text you were given. Do NOT rephrase the whole "
        "text first — return only the concise key points as short "
        "bullet points (at most 6), each one sentence. No "
        "introduction paragraph, no full rephrase, no section "
        "headings. When no passage is given, just a topic, keep "
        "the summary to one short paragraph plus at most 4 "
        "bullets."),
    "translate": (
        "Translation mode: translate the user's text into the "
        "other language — Arabic text into English, English text "
        "into Arabic — unless the user names a target language, "
        "in which case use it. Preserve meaning, tone and "
        "technical terms; keep proper names as they are. Return "
        "the translation ONLY — nothing else: no explanation of "
        "the text, no bullet points, no headings, no formulas, "
        "no code, no introduction, no note. A translation is "
        "about the same length as the text given. If no target "
        "language is named, translate into English and say so "
        "in one short line AFTER the translation, separated "
        "from it."),
    "study_plan": (
        "Study-plan mode: build a structured study plan for the "
        "topic (or the provided context): a day-by-day breakdown "
        "with a goal per day, the key ideas to cover, and a short "
        "review or quiz at the end. If the user gives no duration "
        "or level, assume 3 days, beginner level."),
    "voice": (
        "Voice mode: the user is listening, not reading. Answer "
        "in at most 3 short speakable sentences, about 200 "
        "characters in total, in plain words that read well "
        "aloud. No markdown tables, no lists, no code blocks, "
        "no formulas, no headings."),
    "flashcards": (
        "Flashcards mode: generate study flashcards from the "
        "topic or the provided context: a numbered list of cards, "
        "each with a front (a short question) and a back (a short "
        "answer), one card per two lines ('Front:' / 'Back:'). "
        "Keep each side to one or two sentences. When context is "
        "provided, base every card on it."),
}

# §91: a summary must actually be SHORTER than its input.
# The live failure: "لخص لي النص التالي: ..." came back as the
# full text rephrased at nearly full length PLUS 4 real bullet
# points — the answer as a whole was NOT shorter than the input.
# The prompt above now carries the bound (at most 40% of the
# input), but a prompt is a wish, not a guarantee — so the
# server enforces it deterministically on the reply: when the
# user supplied a passage (a long pasted text, or an attached
# document's context), a reply longer than 40% of it is cut to
# its bullet points (the concise key points, the full rephrase
# dropped); with no bullets, to its first sentences within the
# budget. A short "summarise this topic" request has no passage
# to measure against, so it is never cut. The check is on
# character length, in either language, and it never invents
# text — it only drops.
_SUMMARY_MAX_FRACTION = 0.40
_SUMMARY_MIN_PASSAGE_CHARS = 300
_SUMMARIZE_WORD_RE = re.compile(r"لخص|اختصر|ملخص|summar",
                                re.IGNORECASE)
_BULLET_LINE_RE = re.compile(r"\s*(?:[-*•\u2022]|\d+[.)])\s+")


def _summary_passage(message: str, context: str | None) -> str:
    """The passage a summarize request is about: an attached
    document's context when one was supplied, else the text
    after a "summarise the following text:" instruction head
    (the head names a summary request and is short), else the
    whole message. A bare topic ("summarise machine learning")
    is its own passage — short, so the length bound never
    fires on it."""
    if (context or "").strip():
        return context.strip()
    text = (message or "").strip()
    for sep in (":", "："):
        if sep in text:
            head, _, tail = text.partition(sep)
            if (len(head) <= 80
                    and _SUMMARIZE_WORD_RE.search(head)
                    and len(tail.strip()) >= _SUMMARY_MIN_PASSAGE_CHARS):
                return tail.strip()
            break
    return text


def _enforce_summary_length(reply: str, passage: str) -> str:
    """Cut a summary to at most 40% of its passage's length.
    Inside the budget the reply is returned unchanged; over it,
    only the bullet-point key points survive (in order, as many
    as fit); with no bullets, the first sentences within the
    budget. A passage under 300 chars is never cut — there is
    nothing to measure a topic summary against."""
    passage = (passage or "").strip()
    if len(passage) < _SUMMARY_MIN_PASSAGE_CHARS:
        return reply
    budget = max(1, int(len(passage) * _SUMMARY_MAX_FRACTION))
    if len(reply) <= budget:
        return reply
    points = [ln for ln in (reply or "").splitlines()
              if ln.strip() and _BULLET_LINE_RE.match(ln)]
    if points:
        kept: list[str] = []
        total = 0
        for ln in points:
            ln = ln.strip()
            if kept and total + len(ln) + 1 > budget:
                break
            kept.append(ln)
            total += len(ln) + 1
        if kept:
            return "\n".join(kept)
    sentences = [s.strip() for s in
                 _SENTENCE_SPLIT_RE.split((reply or "").strip())
                 if s.strip()]
    kept = []
    total = 0
    for s in sentences:
        if kept and total + len(s) + 1 > budget:
            break
        kept.append(s)
        total += len(s) + 1
    if kept:
        return " ".join(kept)
    return (reply or "")[:budget].rstrip()


# §93: voice replies are SPOKEN by the client in one /tts call —
# one text of at most 200 chars per Orpheus request (100
# requests/day per model). The prompt above now carries the
# bound (at most 3 short sentences, about 200 chars), but a
# prompt is a wish, not a guarantee — so the server enforces
# it deterministically on the reply: strip the markdown (a
# spoken answer has no fences, links, bold markers or lists),
# then keep the first complete sentences that fit the budget.
# A reply whose first sentence alone exceeds the budget yields
# an empty excerpt — the caller must show the text with an
# honest note, never speak a clipped fragment. Pure and
# deterministic: no LLM calls, no I/O.
_VOICE_MAX_CHARS = 200
_VOICE_TERMINATORS = ".!?؟۔"
_VOICE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_VOICE_LINK_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)"
                            r"|\[([^\]]+)\]\([^)]*\)")
_VOICE_BOLD_RE = re.compile(r"(\*\*|__)(.+?)\1")
_VOICE_ITALIC_RE = re.compile(r"(?<!\w)([*_])([^*_]+?)\1(?!\w)")
_VOICE_HEADING_RE = re.compile(r"(?m)^\s*#{1,6}\s+")
_VOICE_LIST_RE = re.compile(
    r"(?m)^\s*(?:[-*•\u2022]|\d+[.)])\s+")
_VOICE_QUOTE_RE = re.compile(r"(?m)^\s*>\s?")
_VOICE_HRULE_RE = re.compile(r"(?m)^\s*[-*_]{3,}\s*$")


def _strip_voice_markdown(text: str) -> str:
    """Speakable words out of a markdown reply: fenced code
    blocks go entirely (code is never spoken), links keep
    their text, bold/italic markers, headings, list markers,
    blockquotes and rules are dropped, and whitespace is
    collapsed to single spaces."""
    cleaned = _VOICE_FENCE_RE.sub(" ", text or "")
    cleaned = _VOICE_LINK_RE.sub(
        lambda m: m.group(1) if m.group(1) is not None
        else m.group(2), cleaned)
    cleaned = cleaned.replace("`", "")
    cleaned = _VOICE_BOLD_RE.sub(r"\2", cleaned)
    cleaned = _VOICE_ITALIC_RE.sub(r"\2", cleaned)
    cleaned = _VOICE_HEADING_RE.sub("", cleaned)
    cleaned = _VOICE_LIST_RE.sub("", cleaned)
    cleaned = _VOICE_QUOTE_RE.sub("", cleaned)
    cleaned = _VOICE_HRULE_RE.sub("", cleaned)
    return " ".join(cleaned.split())


def _split_voice_sentences(text: str) -> list[str]:
    """Complete sentences, terminator kept: Latin [. ! ?],
    Arabic [؟] and [۔]. A period between two digits is a
    decimal, not a sentence end. A trailing fragment with no
    terminator is not a sentence and is dropped."""
    sentences: list[str] = []
    start = 0
    for i, ch in enumerate(text):
        if ch not in _VOICE_TERMINATORS:
            continue
        if (ch == "." and start < i < len(text) - 1
                and text[i - 1].isdigit()
                and text[i + 1].isdigit()):
            continue
        sentence = text[start:i + 1].strip()
        if sentence:
            sentences.append(sentence)
        start = i + 1
    return sentences


def _voice_speakable_excerpt(
        text: str | None, max_chars: int = _VOICE_MAX_CHARS
        ) -> tuple[str, bool]:
    """The speakable excerpt of a voice reply: markdown
    stripped, then the first complete sentences that fit
    within `max_chars`. Returns (excerpt, truncated). Empty
    input -> ("", False); a reply with no terminator that fits
    -> the whole trimmed text; a first sentence longer than
    the budget -> ("", True)."""
    cleaned = _strip_voice_markdown(text or "")
    if not cleaned:
        return "", False
    if len(cleaned) <= max_chars:
        return cleaned, False
    kept: list[str] = []
    total = 0
    for sentence in _split_voice_sentences(cleaned):
        extra = len(sentence) + (1 if kept else 0)
        if total + extra > max_chars:
            break
        kept.append(sentence)
        total += extra
    if not kept:
        return "", True
    return " ".join(kept), True


# §91: mode contracts — a prompt mode must output its OWN kind,
# not the generic explainer. The live failure: "تعلم الاله" in
# TRANSLATE and in WRITING mode came back as nearly identical
# answers — the same ML explainer (components, Loss, MSE
# formula). Translate translated nothing; writing wrote no
# prose. The cause is prompt dilution: the mode instruction is
# one line, while the base free-chat prompt says "give a
# complete, detailed answer", the code/math rules ask for a code
# example and LaTeX formulas, and the web search appends ML
# facts — the model explains, whatever the mode. A stronger
# prompt alone is the same wish; so the server CHECKS the
# output kind (shape rules, no phrase lists — the same
# generalisation rule as the quiz/tutor fixes):
#  * translate: a translation — short relative to its input,
#    no bullets, no headings, no code, no formulas;
#  * writing: prose — paragraphs of sentences, no explainer
#    bullet list, no display formula, no section headings.
# A reply that fails its kind gets ONE constrained repair
# retry (a minimal prompt, no search results, no explainer
# instructions); if that still fails, an honest short note in
# the right kind — never the wrong-kind answer. The checks run
# on the final reply in _node_free, after the language retry.
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•\u2022]|\d+[.)])\s+",
                             re.MULTILINE)
_HEADER_LINE_RE = re.compile(r"^\s*#{1,6}\s+\S", re.MULTILINE)
_DISPLAY_MATH_RE = re.compile(r"\$\$.+?\$\$", re.DOTALL)


def _count_bullet_lines(reply: str) -> int:
    """Bullet / numbered-list lines in a reply."""
    return len(_BULLET_LINE_RE.findall(reply or ""))


def _check_translation(reply: str, source: str) -> bool:
    """Is this reply a translation of `source`? A translation
    is about the input's size (at most ~2.5x its characters,
    with a 40-char floor for a short phrase — §96: the old
    120-char floor let a short explainer of a short phrase
    pass), carries no explainer structure at all: no bullets,
    no headings, no fenced code, no display formula — and is
    written in the TARGET script (§96: an Arabic source is
    translated into English, an English source into Arabic, so
    a reply dominated by the source script is an explanation,
    not a translation). A reply with no letters at all (a bare
    number) cannot be judged on script and passes that leg."""
    text = (reply or "").strip()
    if not text:
        return False
    if _count_bullet_lines(text) or _HEADER_LINE_RE.search(text) \
            or _FENCE_RE.search(text) or _DISPLAY_MATH_RE.search(text):
        return False
    target = "latin" if is_arabic(source or "") else "arabic"
    script = _dominant_script(text)
    if script is not None and script != target:
        return False
    bound = max(40, int(2.5 * len(source or "")))
    return len(text) <= bound


def _check_prose(reply: str) -> bool:
    """Is this reply written prose? Prose is paragraphs of
    sentences: at least one paragraph line (not a bullet, not
    a heading), and no explainer shape — NO bullet lines at
    all (§96: the old rule allowed one, so a one-bullet
    explainer passed as prose), no display formula, fewer than
    2 headings. A bulleted explainer with formulas fails,
    whatever it says. A short plain sentence IS prose — the
    check rejects the explainer shape, not short answers (§91
    follow-up: the modes tests stub "Mode answer.", 12 chars
    of plain prose, and a 60-char bar rejected it)."""
    text = (reply or "").strip()
    if not text:
        return False
    if _count_bullet_lines(text) >= 1 \
            or _DISPLAY_MATH_RE.search(text) \
            or len(_HEADER_LINE_RE.findall(text)) >= 2:
        return False
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return any(not _BULLET_LINE_RE.match(ln)
               and not ln.startswith("#") for ln in lines)


_MODE_KIND_CHECKS = {
    "translate": _check_translation,
    "writing": _check_prose,
}


def _mode_kind_honest_note(chat_mode: str, ar: bool) -> str:
    """The honest short reply when a mode's output kind could
    not be produced even after the repair retry — a failure
    note in the right kind, never a wrong-kind answer."""
    if chat_mode == "translate":
        return ("عذراً، لم أتمكن من ترجمة النص — جرّب مرة أخرى."
                if ar else
                "Sorry, I could not translate that text — "
                "please try again.")
    return ("عذراً، لم أتمكن من كتابة النص — جرّب مرة أخرى."
            if ar else
            "Sorry, I could not write that text — "
            "please try again.")


def _mode_kind_repair_prompt(chat_mode: str, question: str,
                             ar: bool) -> str:
    """The one repair prompt: minimal, no search results, no
    explainer instructions — just the kind, the question, and
    the ban on the wrong shape."""
    if chat_mode == "translate":
        target = "English" if ar else "Arabic"
        return (
            f"Translate the following text into {target}. "
            "Return ONLY the translation, nothing else — no "
            "explanation, no bullet points, no headings, no code, "
            "no formulas, no introduction. If the text is already "
            f"in {target}, return it unchanged.\n\nText:\n{question}")
    return (
        "Write the following as flowing prose paragraphs in the "
        "same language as the request. Paragraphs of sentences "
        "only — no bullet points, no numbered lists, no headings, "
        "no formulas, no code blocks, no introduction about what "
        "you are doing.\n\nRequest:\n" + question)

# Code-emission guarantee (live-verified gap, round 11
# follow-up): the deep-learning DeepThink answer contained NO
# Python code example, so code integrity could not be verified.
# The gap is emission, not preservation — the acceptance check
# (code blocks verbatim) already holds, so the free system
# prompt and the DeepThink rewrite instruction now ask for a
# short code example whenever the topic is technical.
_CODE_EXAMPLE_RULE = (
    "If the question is about a technical or programming topic, "
    "include one short, correct code example in a fenced code "
    "block (with the language tag) that illustrates the main "
    "concept — in addition to the explanation, not instead of it.")


# Fix round 86 (FAIL 2, model side): KaTeX never had anything to
# render — the model answered "confidence = objectness × IoU" as
# plain text, and even an explicit "write LaTeX between $$...$$"
# request came back with no $$ markers. No prompt anywhere told
# it to emit LaTeX (grep: zero hits for LaTeX / $$ in the agent).
# The client renders $$...$$ (display) and $...$ (inline) as
# formatted math, so every answer prompt now says so: the free
# system prompt (which the DeepThink draft also uses), the
# grounded variant, the DeepThink rewrite, and the tutor's shared
# language line (_lang_instruction). The rule names the failure
# (plain-text formulas) because the model otherwise treats a
# formula as ordinary prose.
_MATH_RULE = (
    "When the answer contains mathematics — a formula, an equation, "
    "or a mathematical expression — write it in LaTeX: a display "
    "equation between $$...$$ on its own line, an inline expression "
    "between $...$ inside a sentence. Never write a formula as plain "
    "text (for example never 'confidence = objectness × IoU'); write "
    "$$\\text{confidence} = \\text{objectness} \\times \\text{IoU}$$ "
    "instead.")


# Fix round 86 (live free-chat bug, user's own screenshot): the
# user asked "اي هي عيوب capacitor app" (answered about
# Capacitor, the framework), then "ممكن يبقا احسن من فلاتر" — and
# the model asked whether they meant water filters or a UI,
# because "فلاتر" is both Flutter and (water) filters and the
# follow-up elides its subject (Capacitor). The history WAS in
# the prompt — the last six turns reach both LLM paths (the
# main-model messages list and gemini_grounded_answer's
# contents) — the model simply did not resolve the ambiguity
# from it: nothing in either free-chat system prompt told it to.
# Both prompts now say so, as a general rule with no word lists
# and no special-casing of any word: resolve pronouns, missing
# subjects and ambiguous words from the conversation first,
# preferring the topic already being discussed, and only clarify
# when the context genuinely does not disambiguate — with
# options from the same topic only, never an unrelated sense of
# the word.
_DISAMBIGUATION_RULE = (
    "Resolving what the user means: read the conversation "
    "history FIRST, before asking anything. A pronoun, a "
    "missing subject, or a word with more than one meaning "
    "takes its meaning from the conversation so far — prefer "
    "the topic already being discussed. A follow-up question "
    "is about the same topic as the previous turns, even when "
    "its subject is left out or a word in it could mean "
    "something else in another domain. Resolve it SILENTLY in "
    "your answer — never explain, narrate, or mention the "
    "ambiguity, the pronouns, or how you resolved them; just "
    "answer with the resolved meaning. (gpt-oss-120b narrated "
    "its disambiguation as a meta-preamble live 2026-12-06 — "
    "the answer must never do that.) Only ask a clarifying "
    "question when the conversation genuinely does not settle "
    "what the user means — and then offer options from the "
    "SAME topic only, never an unrelated meaning of the word.")


def _mode_marker_reply(state: dict, trace: "_Trace",
                       chat_mode: str) -> dict:
    """A mode whose real work lives in another endpoint (see
    modes.MODE_MARKERS): return a short redirect-style reply in
    the user's language and never hallucinate the report or the
    audio. The `mode_marker` data tells the client where to go."""
    ar = is_arabic(state.get("message") or "")
    redirect = MODE_MARKERS[chat_mode]
    if chat_mode == "deep_research":
        reply = ("البحث المعمّق بيتعمل من تبويب «بحث معمّق» — هناك "
                 "بجهّز لك تقرير كامل من مصادرك وبحث الويب، بدل "
                 "إجابة سريعة هنا.") if ar else \
            ("Deep Research runs from the Deep Research tab — it "
             "builds you a full report from your sources and web "
             "search there, instead of a quick answer here.")
    else:  # audio_overview
        reply = ("النظرة الصوتية بتتولد من تبويب الاستوديو — اختار "
                 "مصدر أو موضوع وهيتم تحويله لملخص صوتي تقدر "
                 "تسمعه.") if ar else \
            ("The Audio Overview is generated from the Studio tab "
             "— pick a source or topic and it becomes a spoken "
             "summary you can listen to.")
    trace.add("mode_marker",
              f"{chat_mode} has no /agent/chat answer: the client "
              f"runs it at {redirect}")
    return {"tool": "mode_marker", "mode": "rule-based-fallback",
            "data": {"mode_marker": {"mode": chat_mode,
                                     "redirect": redirect},
                     "free_chat": {"grounded": False,
                                   "verified": False,
                                   "needs_documents": False}},
            "reply": reply,
            "router": "keyword",
            "thinking": None,
            "trace": trace.steps}


# Simplify levels (change 7): the client's per-message level
# choice maps to Problem 4's age_group — the engine's only
# knob. very_simple is the youngest (shortest sentences, 10
# words); simple is 10-12; medium is the engine default (no
# age target, 12 words — the same cap as 10-12, only the LLM
# prompt's age label differs). The level ALSO rides the
# multilingual LLM path below, as a plain-language instruction
# (the engine's age_group is meaningless to it).
_SIMPLIFY_LEVEL_TO_AGE = {
    "very_simple": "7-9",
    "simple": "10-12",
    "medium": None,
}
_SIMPLIFY_LEVEL_INSTRUCTION = {
    "very_simple": ("very simple words and very short sentences, "
                    "suitable for a young child"),
    "simple": ("simple words and short sentences"),
    "medium": ("slightly simpler words and shorter sentences, "
               "keeping most of the details"),
}


# Multilingual simplification (user request 2026-12-06: "وخلي
# التبسيط يقدر يتعامل مع اي لغه"). The Problem 4 engine is
# English-by-design, so it stays the English path only — every
# other language is simplified by the LLM chain with a
# language-aware prompt. Detection is a small deterministic
# heuristic, no new dependency: any Arabic script means Arabic
# (the same rule _question_script uses), other non-Latin
# scripts map to their most common language, and Latin text is
# scored on distinctive stopwords. The prompt ALWAYS also says
# "the same language as the passage", so a mis-detected Latin
# language still comes back in the passage's own language —
# the detected name is a hint, never the only instruction.
# A text no rule recognises is "unknown": the LLM path runs
# with the same-language instruction only.
_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
_HAN_RE = re.compile(r"[\u4E00-\u9FFF]")
_KANA_RE = re.compile(r"[\u3040-\u30FF]")
_HANGUL_RE = re.compile(r"[\uAC00-\uD7AF]")
_HEBREW_RE = re.compile(r"[\u0590-\u05FF]")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_GREEK_RE = re.compile(r"[\u0370-\u03FF]")
_LATIN_STOPWORDS = {
    # Distinctive stopwords only — words shared across
    # languages ("la" is French/Italian/Spanish) count for
    # every language that has them, and the highest count
    # wins; ties go to the first language listed.
    "en": {"the", "and", "is", "are", "was", "were", "this",
           "that", "with", "from", "have", "has", "which",
           "their", "there", "when", "what", "about"},
    "fr": {"les", "des", "une", "est", "sont", "dans", "pour",
           "avec", "plus", "mais", "comme", "sur", "par",
           "qui", "que", "aux", "être", "nous", "vous"},
    "es": {"los", "las", "una", "son", "está", "están",
           "para", "con", "pero", "como", "sobre", "entre",
           "cuando", "este", "esta", "también", "muy", "más"},
    "de": {"die", "der", "das", "und", "ist", "sind", "mit",
           "von", "für", "nicht", "eine", "einer", "einem",
           "werden", "auch", "aber", "nach", "bei"},
    "it": {"gli", "che", "sono", "nella", "delle", "degli",
           "anche", "come", "quando", "questa", "questo",
           "molto", "della", "nello", "sulla"},
    "pt": {"os", "as", "uma", "são", "está", "estão", "para",
           "com", "mas", "como", "sobre", "entre", "quando",
           "este", "esta", "também", "muito", "mais"},
    "nl": {"het", "een", "van", "zijn", "niet", "voor",
           "met", "door", "ook", "maar", "naar", "deze",
           "wordt", "kunnen", "heeft"},
}
_LANGUAGE_NAMES = {
    "ar": "Arabic", "en": "English", "fr": "French",
    "es": "Spanish", "de": "German", "it": "Italian",
    "pt": "Portuguese", "nl": "Dutch", "ru": "Russian",
    "zh": "Chinese", "ja": "Japanese", "ko": "Korean",
    "he": "Hebrew", "hi": "Hindi", "el": "Greek",
}


def _detect_language(text: str) -> tuple[str, str | None]:
    """(code, display name) for a passage: "ar" when any Arabic
    script is present, the most common language for other
    non-Latin scripts, the best stopword match for Latin text,
    and ("unknown", None) when nothing recognises it. The code
    is what data.simplify.language reports; the name (when
    known) is what the LLM prompt names."""
    if is_arabic(text):
        return "ar", "Arabic"
    if _CYRILLIC_RE.search(text):
        return "ru", "Russian"
    if _KANA_RE.search(text):
        return "ja", "Japanese"
    if _HANGUL_RE.search(text):
        return "ko", "Korean"
    if _HAN_RE.search(text):
        return "zh", "Chinese"
    if _HEBREW_RE.search(text):
        return "he", "Hebrew"
    if _DEVANAGARI_RE.search(text):
        return "hi", "Hindi"
    if _GREEK_RE.search(text):
        return "el", "Greek"
    words = set(re.findall(r"[a-zà-ÿ]+", text.lower()))
    if not words:
        return "unknown", None
    best: str | None = None
    best_score = 0
    for code, stopwords in _LATIN_STOPWORDS.items():
        score = len(words & stopwords)
        if score > best_score:
            best, best_score = code, score
    if best is None:
        return "unknown", None
    return best, _LANGUAGE_NAMES[best]


_SIMPLE_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?؟。！…])\s+|\s*\n+\s*")


def _split_simple_sentences(text: str) -> list[str]:
    """Sentence split for a simplified passage in any language:
    Latin [. ! ?], Arabic [؟], CJK [。！] and ellipsis, plus
    line breaks. The Problem 4 splitter only knows [. ! ?]."""
    return [part.strip() for part in
            _SIMPLE_SENTENCE_SPLIT_RE.split(text.strip())
            if part.strip()]


# §86 (FAIL 4): bounds for the multilingual simplify LLM call
# (see _llm_simplify_multilingual). 15 s x 1 attempt per
# provider, no throttle, capped completion: the worst case
# with the full 3-provider chain (NVIDIA excluded) is 45 s,
# inside the 60 s function timeout. The output is a
# simplification of a passage capped at 2000 chars, so 1024
# tokens is generous headroom; a pathological slow provider
# fails fast with a clean error instead of hanging the call.
_SIMPLIFY_LLM_TIMEOUT_S = 15.0
_SIMPLIFY_LLM_MAX_ATTEMPTS = 1
_SIMPLIFY_LLM_MAX_TOKENS = 1024


def _llm_simplify_multilingual(text: str, level: str,
                               lang_code: str,
                               lang_name: str | None) -> str:
    """Simplify a non-English passage through the LLM chain
    (one call, clean default model, temperature 0.0). §86: the
    call runs on the Groq utility model first (allam-2-7b —
    genuine Arabic simplification passed live, 1.3 s/call),
    falling back to the default chain on any failure. The
    prompt names the detected language when known and always
    says "the same language as the passage", so the output
    language follows the input even when detection is unsure.
    The reasoning model is excluded (exclude={"nvidia"}) — the
    same rule as the DeepThink rewrite: its Arabic is bad, and
    a silent failover to it would return garbled text the
    acceptance checks below cannot catch. Returns the
    simplified text, or raises (caller falls back to the
    labelled rule-based path — never a silent passthrough).
    Acceptance: non-empty, actually changed (a verbatim return
    is not a simplification), no longer than twice the input,
    and — when the output's own language is recognisable — the
    same language as the input (a French passage answered in
    English is rejected, not served).

    §86 (FAIL 4): the call is BOUNDED — one attempt per
    provider, 15 s per attempt, no 7 s throttle, capped
    completion. The old unbounded call (3 attempts x 30 s per
    provider + 429 backoff + throttle = 114 s per provider,
    228 s for the Groq+Gemini chain, 342 s with OpenAI) ran
    past the function timeout live and the client saw a 504
    after ~5 min; a healthy provider answers this prompt in
    ~2 s, so a bound call fails fast and honestly instead of
    hanging. Worst case with the full 3-provider chain is
    3 x 15 s = 45 s, inside the 60 s function timeout."""
    level_line = (f"Simplification level: {level} — use "
                  f"{_SIMPLIFY_LEVEL_INSTRUCTION[level]}.")
    if lang_name:
        lang_line = (f"The passage below is written in "
                     f"{lang_name}. Simplify it in {lang_name} — "
                     f"the SAME language as the passage, never "
                     f"another language.")
    else:
        lang_line = ("Simplify the passage below in the SAME "
                     "language it is written in — never another "
                     "language.")
    prompt = (
        f"{lang_line}\n{level_line}\n"
        "Rules:\n"
        "- Keep every fact, number and name from the passage; "
        "do not add anything and do not drop anything important.\n"
        "- Keep technical terms in their standard form — never "
        "translate a technical term or an acronym.\n"
        "- Return ONLY the simplified passage, nothing else.\n\n"
        f"Passage:\n{text}")
    raw = llm.chat_utility(
        [{"role": "system",
          "content": "You simplify text for young readers. "
                     "Return only the simplified passage."},
         {"role": "user", "content": prompt}],
        temperature=0.0, exclude={"nvidia"},
        max_tokens=_SIMPLIFY_LLM_MAX_TOKENS, min_interval=0.0,
        timeout_s=_SIMPLIFY_LLM_TIMEOUT_S,
        max_attempts=_SIMPLIFY_LLM_MAX_ATTEMPTS)
    simplified, _ = _split_thinking(raw)
    simplified = simplified.strip()
    if not simplified:
        raise ValueError("LLM simplification returned empty text")
    if simplified == text.strip():
        raise ValueError("LLM simplification returned the passage "
                         "unchanged")
    if len(simplified) > 2 * len(text):
        raise ValueError("LLM simplification is implausibly long")
    out_lang, _ = _detect_language(simplified)
    if out_lang != "unknown" and out_lang != lang_code:
        raise ValueError(
            f"LLM simplification switched language "
            f"({lang_code} -> {out_lang})")
    return simplified


def _node_simplify(state: dict, trace: "_Trace") -> dict:
    """Simplify mode: the message IS the passage, simplified in
    place. No free router, no search, no memory routing: a
    pasted passage is not a question, and routing it through
    the free chain would search the web for it. The level rides
    per-message (state["simplify_level"], default "simple").

    Language (multilingual, user request 2026-12-06): the
    passage is simplified in ITS OWN language, whatever it is.
    English goes through Problem 4's engine as before (its
    word lists, validator and splitter are English, and its
    LLM path + rule-based fallback are the verified English
    behaviour). Any other language goes through the LLM chain
    with a language-aware prompt (_llm_simplify_multilingual,
    reasoning model excluded). When the LLM is unavailable or
    its output fails acceptance, the rule-based engine answers
    instead — but ONLY when it actually changed the text
    (labelled with fallback + passthrough=False). For
    non-English text that is usually a verbatim passthrough,
    and a verbatim passthrough is NEVER served as a
    simplification: it answers as an honest llm_unavailable
    error instead (§86 FAIL 4 — the live retry returned the
    paragraph verbatim with no error, because the client never
    reads the fallback/passthrough flags). The response shape
    stays the client's contract: data.simplify.simplified_text
    (what the client renders) plus sentences, key_words,
    reading levels, engine_mode, level, age_group, language —
    with language_name added. key_words and the reading levels
    are the Problem 4 engine's English-only measures, so the
    multilingual path reports them empty rather than inventing
    numbers for another language. The endpoint's guards (empty
    / too long / blocklisted word) are answered as in-language
    chat replies, not HTTP errors — the chat endpoint already
    400s an empty message before this node runs."""
    from problem4_inclusive.simplify import (
        MAX_TEXT_CHARS,
        contains_blocklisted_word,
        simplify,
        simplify_rule_based,
    )

    clean = state["message"]
    lang_code, lang_name = _detect_language(clean)
    ar = lang_code == "ar"
    level = (state.get("simplify_level") or "simple").strip().lower()
    if level not in _SIMPLIFY_LEVEL_TO_AGE:
        level = "simple"
    age_group = _SIMPLIFY_LEVEL_TO_AGE[level]

    def _error_reply(code: str, reply: str) -> dict:
        trace.add("simplify",
                  f"Problem 4 engine refused the passage: {code}")
        return {"tool": "simplify", "mode": "rule-based-fallback",
                "data": {"simplify": {
                    "error": code, "level": level,
                    "age_group": age_group,
                    "language": lang_code,
                    "language_name": lang_name}},
                "reply": reply,
                "router": "keyword",
                "thinking": None,
                "trace": trace.steps}

    if not clean:
        return _error_reply(
            "empty_text",
            "الصق النص اللي عايز تبسّطه هنا." if ar else
            "Paste the text you want simplified here.")
    if len(clean) > MAX_TEXT_CHARS:
        return _error_reply(
            "too_long",
            f"النص طويل جداً — الحد الأقصى {MAX_TEXT_CHARS} حرف."
            if ar else
            "Text is too long — the limit is "
            f"{MAX_TEXT_CHARS} characters.")
    if contains_blocklisted_word(clean):
        return _error_reply(
            "blocklisted_word",
            "النص فيه كلمة الأداة مش بتقبلها للقراء الصغار."
            if ar else
            "The text contains a word this tool does not accept "
            "for young readers.")
    if lang_code == "en":
        # English: Problem 4's engine as before — its LLM path
        # when a key is set, rule-based fallback otherwise.
        result = simplify(clean, age_group, highlight_keywords=True)
        trace.add("simplify",
                  f"Problem 4 engine, level={level} "
                  f"age_group={age_group or 'default'} "
                  f"engine_mode={result['mode']}")
        return {"tool": "simplify", "mode": result["mode"],
                "data": {"simplify": {
                    "simplified_text": result["simplified_text"],
                    "sentences": result["sentences"],
                    "key_words": result["key_words"],
                    "reading_level_before":
                        result["reading_level_before"],
                    "reading_level_after":
                        result["reading_level_after"],
                    "engine_mode": result["mode"],
                    "level": level,
                    "age_group": age_group,
                    "language": "en",
                    "language_name": "English"}},
                "reply": result["simplified_text"],
                "router": "keyword",
                "thinking": None,
                "trace": trace.steps}
    # Non-English (or unrecognised): the LLM chain, language-aware.
    try:
        simplified = _llm_simplify_multilingual(
            clean, level, lang_code, lang_name)
    except Exception as exc:  # noqa: BLE001 - labelled fallback
        # Last resort only: the rule-based engine has no words
        # to replace and no breaks to split on in this language,
        # so this is effectively a passthrough — and a
        # passthrough must NEVER be served as a simplification:
        # §86 (FAIL 4) the live retry returned the paragraph
        # VERBATIM with no error, because the client never
        # reads the fallback/passthrough flags. When the
        # rule-based output is the input unchanged, answer with
        # an honest error instead (the same shape as the other
        # _error_reply refusals). Only a fallback that actually
        # changed the text is served, labelled as before.
        # simplify_rule_based is called directly (not
        # simplify()) so the engine's own English-validated LLM
        # path is not wasted on a passage it would reject anyway.
        sentences = simplify_rule_based(clean, age_group)
        simplified = " ".join(sentences)
        trace.add("simplify",
                  f"LLM simplification failed ({exc}); "
                  f"rule-based fallback for {lang_code} — "
                  f"passthrough={simplified == clean}")
        if simplified == clean:
            return _error_reply(
                "llm_unavailable",
                "التبسيط مش متاح دلوقتي — جرّب تاني بعد شوية."
                if ar else
                "Simplification is unavailable right now — "
                "please try again in a moment.")
        return {"tool": "simplify", "mode": "rule-based-fallback",
                "data": {"simplify": {
                    "simplified_text": simplified,
                    "sentences": sentences,
                    "key_words": [],
                    "reading_level_before": {},
                    "reading_level_after": {},
                    "engine_mode": "rule-based-fallback",
                    "level": level,
                    "age_group": age_group,
                    "language": lang_code,
                    "language_name": lang_name,
                    "fallback": "llm-unavailable",
                    "passthrough": False}},
                "reply": simplified,
                "router": "keyword",
                "thinking": None,
                "trace": trace.steps}
    trace.add("simplify",
              f"LLM simplification, language={lang_code} "
              f"level={level}")
    return {"tool": "simplify", "mode": "llm",
            "data": {"simplify": {
                "simplified_text": simplified,
                "sentences": _split_simple_sentences(simplified),
                "key_words": [],
                "reading_level_before": {},
                "reading_level_after": {},
                "engine_mode": "llm",
                "level": level,
                "age_group": age_group,
                "language": lang_code,
                "language_name": lang_name}},
            "reply": simplified,
            "router": "keyword",
            "thinking": None,
            "trace": trace.steps}


def _notebook_doc_ids_for_scope(state: dict, user) -> set | None:
    """The doc_ids a notebook-scoped meta question is answered
    from (§98, F-02): the notebook's own documents, resolved
    live from Supabase. None for library scope (the whole
    library) and when the scope carries no notebook. Raises
    SupabaseError when the notebook's documents cannot be
    read — the caller then falls through with a log line
    instead of answering from the wrong scope."""
    scope = state.get("scope") or {}
    if not isinstance(scope, dict):
        return None
    if (scope.get("type") or "").strip().lower() != "notebook":
        return None
    notebook_id = (scope.get("notebook_id") or "").strip()
    if not notebook_id:
        return None
    from problem1_rag.supabase_store import supabase as _sb
    return set(_sb.list_notebook_documents(
        notebook_id, user.user_id, user.token))


def _library_meta_reply(state: dict, trace: "_Trace",
                        clean: str) -> dict | None:
    """The library-meta answer for the free node (§97, 3a), or
    None when this turn is not one. A question about the
    library itself ("summarize what's in my documents") is
    answered from the REAL library inventory — titles + opening
    chunks, cited — whatever source the message carries
    (Documents mode + source بحث used to run the web-search
    branch and the model asked the user to send the documents
    the library already holds). Only when the caller resolved
    a signed-in user (state carries library_user_id).
    §98 (F-01): every fall-through logs its reason — an
    anonymous turn, a failed sync, or an empty library used to
    return None with no trace at all, which is how the live
    Group B failure stayed invisible. And when the in-memory
    store is empty after the sync, the answer is tried once
    more against a live Supabase read (library_meta.
    supabase_backed_store) before giving up: a sync that
    failed fail-open must not make the library look empty.
    A notebook-scoped turn (§98, F-02) answers from the
    notebook's documents only. The reply is deterministic
    (no LLM call), so skip_slip_repair is set: the foreign-slip
    repair would "fix" real document titles into translations.
    The citations ride in data.free_chat.citations and the mode
    marker in data.free_chat.mode ("library-meta") for the
    client; the top-level grounding (built by handle_message
    from free_chat) reads grounded True, source "library"."""
    from problem1_rag.library_meta import is_library_meta_question
    if not is_library_meta_question(clean):
        return None
    user_id = state.get("library_user_id")
    if not user_id:
        logger.info(
            "library-meta fell through: anonymous turn (no "
            "library user id, so no inventory to answer from)")
        trace.add("library_meta_skipped",
                  "the message asks about the library itself but "
                  "the turn is anonymous, so there is no inventory "
                  "to answer from")
        return None
    try:
        from problem1_rag.app import (
            _library_meta_answer, _store_for, _sync_supabase)
        from problem1_rag.auth import Principal
        from problem1_rag.library_meta import supabase_backed_store
        from problem1_rag.supabase_store import SupabaseError
        user = Principal(user_id=user_id,
                         token=state.get("library_token"))
        try:
            doc_ids = _notebook_doc_ids_for_scope(state, user)
        except SupabaseError as exc:
            logger.info(
                "library-meta fell through: could not resolve "
                "the notebook's documents (%s)", exc)
            trace.add("library_meta_skipped",
                      "the message asks about this notebook, but "
                      "its documents could not be read, so the "
                      "question is not answered from the wrong "
                      "scope")
            return None
        _sync_supabase(user)
        meta = _library_meta_answer(user, _store_for(user), clean,
                                    doc_ids)
        if meta is None:
            # The in-memory store is empty — the sync may have
            # failed fail-open, leaving this instance with no
            # library at all. One live read before giving up
            # (Supabase-configured deployments only; a local
            # store has no live copy to fall back to).
            from problem1_rag.supabase_store import (
                supabase as _sb_live)
            if _sb_live.enabled():
                try:
                    live_store = supabase_backed_store(user, doc_ids)
                    meta = _library_meta_answer(user, live_store,
                                                clean, doc_ids)
                    if meta is not None:
                        logger.info(
                            "library-meta answered from a live "
                            "Supabase read: the in-memory store "
                            "was empty after the sync")
                        trace.add("library_meta_supabase",
                                  "the in-memory library was empty "
                                  "after the sync, so the answer was "
                                  "read live from Supabase instead")
                except SupabaseError as exc:
                    logger.info(
                        "library-meta fell through: live Supabase "
                        "read failed (%s)", exc)
        if meta is None:
            logger.info(
                "library-meta fell through: the scope holds no "
                "documents with opening chunks to answer from")
            trace.add("library_meta_skipped",
                      "the message asks about the library itself, "
                      "but the scope holds no documents to list")
            return None
    except Exception as exc:  # noqa: BLE001 - fail-open to the old path
        logger.info("library-meta fell through: %s", exc)
        trace.add("library_meta_skipped",
                  f"the library-meta answer failed ({exc}); "
                  "falling through to the old path")
        return None
    answer, citations, _retrieved = meta
    trace.add("library_meta",
              "the message asks about the library itself, so it "
              "is answered from the real inventory (titles + "
              "opening chunks, cited) instead of a web search "
              "or a free answer")
    return {
        "tool": "free_chat",
        "mode": "free",
        "data": {"free_chat": {
            "grounded": True, "verified": True,
            "source": "library", "mode": "library-meta",
            "citations": citations, "needs_documents": False}},
        "reply": answer,
        "router": "keyword",
        "thinking": None,
        # Stage B: a deterministic inventory answer — no
        # reasoning was attempted for this turn.
        **_deepthink_not_attempted_fields(state),
        "trace": trace.steps,
        "skip_slip_repair": True,
    }


# Coding mode (2026-12-08, option 1 — in-app chat mode).
#
# Long context WITHOUT dumping whole files into one prompt:
# the library's code files are chunked at upload time exactly
# like every other document, and _code_context_for retrieves
# only the chunks relevant to this question (hybrid dense +
# keyword, relevance-gated) — per-file chunking, relevance
# selection, never the whole repo. Pasted code rides in the
# message itself, which is the user's own selection. The
# assembled context is capped so a turn stays inside Groq's
# free-tier token budget; when the whole prompt is still too
# big for that budget, _coding_prefers_gemini routes the turn
# to Gemini (1M context) instead — Groq's 8K tokens/min cap
# is per-account and shared, so a big code paste fails there
# no matter which Groq model answers. The model routing
# itself needs no new names: the chain already starts with
# Groq's verified code flagship qwen/qwen3.8-27b (Preview,
# 131K context, max output 16,384) and fails over to
# openai/gpt-oss-120b (Production, 131K context, max output
# 65,536) — both verified live on the Groq models page
# 2026-12-08 — then NVIDIA, Gemini, OpenAI. DeepThink in
# coding mode already works through the existing reasoning
# path (NVIDIA reasoning model); only the plain path needs
# the Gemini preference.
_CODE_CONTEXT_MAX_CHARS = 12_000
_CODE_CONTEXT_TOP_K = 5
_CODING_GEMINI_PROMPT_TOKENS = 4_000
_CODE_EXT_TO_LANG = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".java": "java",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp",
    ".cxx": "cpp", ".hpp": "cpp", ".go": "go", ".rs": "rust",
    ".cs": "csharp", ".php": "php", ".rb": "ruby",
    ".swift": "swift", ".kt": "kotlin", ".kts": "kotlin",
    ".scala": "scala", ".sh": "bash", ".sql": "sql",
    ".html": "html", ".css": "css", ".scss": "scss",
    ".json": "json", ".yaml": "yaml", ".yml": "yaml",
    ".toml": "toml",
}


def _coding_prompt_tokens(system: str, clean: str,
                          history: list | None) -> int:
    """Rough prompt size in tokens for a coding turn — chars/4
    is the standard approximation and is all the routing
    decision needs. The history rides in the prompt too, so it
    counts."""
    total = len(system or "") + len(clean or "")
    for h in history or []:
        total += len((h or {}).get("content") or "")
    return total // 4


def _coding_prefers_gemini(prompt_tokens: int) -> bool:
    """True when a coding turn's prompt is too big for Groq's
    free-tier 8K tokens/min budget to answer comfortably — the
    prompt alone eats most of the minute's budget, leaving no
    room for the reply (or for a concurrent turn). Gemini's 1M
    context and separate quota take the turn instead. Pure
    predicate, so it is unit-testable without an LLM."""
    return prompt_tokens > _CODING_GEMINI_PROMPT_TOKENS


def _code_context_for(state: dict, clean: str,
                      trace: "_Trace") -> tuple | None:
    """The relevant library code for a coding turn, or None.

    Retrieves the top chunks of the user's CODE files only
    (doc_id IS the filename, so the extension filter is exact)
    for this question, relevance-gated like document RAG —
    never the whole file, never the whole library. Returns
    (context_text, [filenames]) with the text already fenced
    per file, capped at _CODE_CONTEXT_MAX_CHARS. Fail-open by
    design: anonymous turns, an empty code library, no
    relevant chunk, or any retrieval error all return None
    and the turn answers from the pasted code alone — a code
    answer must never become a 500 because the context lookup
    failed."""
    user_id = state.get("library_user_id")
    if not user_id:
        return None
    try:
        from problem1_rag.app import _context_for, _sync_supabase
        from problem1_rag.auth import Principal
        from problem1_rag.pdf_loader import CODE_EXTENSIONS
        from problem1_rag.retrieval import (
            RELEVANCE_THRESHOLD, retrieve)
        from pathlib import Path
        user = Principal(user_id=user_id,
                         token=state.get("library_token"))
        _sync_supabase(user)
        store = _context_for(user)[0]
        code_ids = {
            d["doc_id"] for d in store.documents()
            if Path(d["doc_id"]).suffix.lower() in CODE_EXTENSIONS}
        if not code_ids:
            trace.add("code_context_none",
                      "no code files in the library, so the turn "
                      "answers from the pasted code alone")
            return None
        hits = [h for h in retrieve(
            store, clean, top_k=_CODE_CONTEXT_TOP_K,
            doc_ids=code_ids)
            if h["combined_score"] >= RELEVANCE_THRESHOLD]
        if not hits:
            trace.add("code_context_none",
                      "no library code chunk was relevant to this "
                      "question, so the turn answers from the "
                      "pasted code alone")
            return None
        parts = []
        used = []
        total = 0
        for h in hits:
            filename = h["doc_id"]
            lang = _CODE_EXT_TO_LANG.get(
                Path(filename).suffix.lower(), "")
            text = h["text"]
            block = (f"From {filename}:\n```{lang}\n{text}\n```")
            if total + len(block) > _CODE_CONTEXT_MAX_CHARS:
                room = _CODE_CONTEXT_MAX_CHARS - total
                if room <= 0:
                    break
                block = block[:room]
            parts.append(block)
            if filename not in used:
                used.append(filename)
            total += len(block)
            if total >= _CODE_CONTEXT_MAX_CHARS:
                break
        trace.add("code_context",
                  f"retrieved {len(hits)} relevant code chunk(s) "
                  f"from {len(used)} file(s): "
                  f"{', '.join(used)}")
        return "\n\n".join(parts), used
    except Exception as exc:  # noqa: BLE001 - fail-open by design
        logger.info("code context lookup failed (%s); answering "
                    "from the pasted code alone", exc)
        trace.add("code_context_failed",
                  "the library code lookup failed, so the turn "
                  "answers from the pasted code alone")
        return None


# §103: the progress line a free-chat learning-path reply ends
# with — "الدرس N من M" / "Lesson N of M" — parsed back to
# find the path's current stage and total.
_LEARN_PATH_PROGRESS_RE = re.compile(
    r"الدرس\s+(\d+)\s+من\s+(\d+)|Lesson\s+(\d+)\s+of\s+(\d+)")


def _free_learn_path_progress(history: list) -> tuple | None:
    """§103: (current_1based, total) of the free-chat learning
    path in the history, from the progress line the path's own
    replies end with — or None when no path is in progress."""
    for h in reversed(history or []):
        if (h or {}).get("role") != "assistant":
            continue
        m = _LEARN_PATH_PROGRESS_RE.search(h.get("content") or "")
        if m:
            cur = int(m.group(1) or m.group(3))
            total = int(m.group(2) or m.group(4))
            return cur, total
    return None


def _free_learn_path_reply(state: dict, trace: "_Trace", clean: str,
                           history: list, ar: bool,
                           remaining_s) -> dict | None:
    """§103: the free-chat zero-to-hero path — roadmap + one
    stage at a time, in one LLM call per turn. A fresh request
    gets the roadmap, stage 1, one check question and the
    progress line; a continuation grades the previous check
    answer — unless the message is a bare "كمل" — and teaches
    the next stage. Returns the free-chat reply dict, or None
    when this message is not a learning-path turn (the caller
    falls through to the normal chain). The path is only
    continued on a bare continuation phrase or a letter/number
    check answer: any other message while a path is in
    progress is a normal free turn (the path pauses — the
    progress line stays in history, and "كمل" resumes it).
    The free-chat check is graded by the model itself from the
    question in the history (no key is recorded, unlike the
    tutor's key-based grading)."""
    progress = _free_learn_path_progress(history)
    bare_continue = _is_learn_path_continuation(clean, True)
    letter_answer = bool(re.match(
        r"^\s*([a-d]|[1-4]|[أبجده])\s*[.)]?\s*$", clean,
        re.IGNORECASE))
    continuing = (progress is not None
                  and (bare_continue or letter_answer))
    if not continuing and not _is_learn_path_request(clean):
        return None
    if not llm.available():
        return None
    if remaining_s() <= _FREE_TURN_MIN_TIMEOUT_S:
        return None
    lang_name = "Arabic" if ar else "English"
    topic = _resolve_topic(extract_topic(clean), clean, "")
    if continuing:
        cur, total = progress
        if cur >= total:
            system = (
                "You are wrapping up a zero-to-hero learning path "
                "with the student. The history's last assistant "
                "message taught the final stage. "
                f"{_LANGUAGE_RULE} "
                "Congratulate briefly, list concretely what the "
                "student can now do (the stages' goals from the "
                "history), and suggest one next topic — never "
                "claim they have mastered everything. Answer in "
                f"{lang_name}.")
        else:
            if bare_continue:
                grade_line = ("The student just said to continue — "
                              "do not grade anything.")
            else:
                grade_line = ("The student's message is the answer "
                              "to the previous check question (a "
                              "letter): grade it in one line — "
                              "correct or wrong, and why, briefly.")
            system = (
                "You are continuing a zero-to-hero learning path "
                "with the student. The history's last assistant "
                "message taught one stage and ended with a check "
                "question. "
                f"{_LANGUAGE_RULE} {grade_line} "
                "Then teach the NEXT stage only, briefly and "
                "clearly (definition, one example, one common "
                "mistake), then ask exactly ONE new "
                "multiple-choice check question about it "
                "(options a) b) c) d), NO answer given), then "
                "the progress line: "
                + (f"\"الدرس {cur + 1} من {total} — رد بـ «كمل» "
                   "للدرس التالي.\"" if ar else
                   f"\"Lesson {cur + 1} of {total} — reply "
                   "\\\"continue\\\" for the next lesson.\"")
                + " Never claim the student has mastered the "
                  "topic after one stage.")
        trace.add("free_learn_path_continue",
                  f"learning path continues at stage {cur + 1} "
                  f"of {total}")
    else:
        if not topic:
            return None
        resources = _resources_for_topic(topic)
        res_block = ""
        if resources:
            items = "\n".join(
                f"- {name} — {purpose_ar if ar else purpose_en}"
                for name, purpose_ar, purpose_en in resources)
            res_block = ("\nMention these resources at the end of "
                         "the roadmap, and no others:\n" + items)
        glossary = _glossary_note(f"{topic} {clean}")
        glossary_block = ("\n" + glossary) if glossary else ""
        system = (
            f"You are a friendly tutor taking the student from "
            f"zero to hero on {topic}. {_LANGUAGE_RULE}"
            f"{glossary_block}"
            "Structure your answer EXACTLY like this:\n"
            "1. A short roadmap: 4 to 7 numbered stages, each "
            "one line — stage name, then what the student can "
            "do after it.\n"
            "2. Then teach ONLY stage 1, briefly and clearly: a "
            "definition, one example, one common mistake.\n"
            "3. End with exactly ONE multiple-choice check "
            "question about stage 1, with options a) b) c) d) "
            "— and NO answer given; the student answers it "
            "next.\n"
            "4. End with the progress line: "
            + ("\"الدرس 1 من N — رد بـ «كمل» للدرس التالي.\" "
               "(N is your roadmap's stage count)" if ar else
               "\"Lesson 1 of N — reply \\\"continue\\\" for the "
               "next lesson.\" (N is your roadmap's stage count)")
            + res_block +
            "\nNever claim the student has mastered the topic "
            "after one stage. End with what they can do now and "
            "what comes next, not with a mastery claim.")
        trace.add("free_learn_path_fresh",
                  f"zero-to-hero path started on '{topic}'")
    messages = ([{"role": "system", "content": system}]
                + [{"role": h.get("role", "user"),
                    "content": h.get("content", "")}
                   for h in history]
                + [{"role": "user", "content": clean}])
    try:
        reply = llm.chat(
            messages, temperature=0.0,
            timeout_s=min(25.0, max(_FREE_TURN_MIN_TIMEOUT_S,
                                    remaining_s())),
            max_attempts=1, min_interval=0.0, **_sticky_kwargs())
    except Exception as exc:  # noqa: BLE001 - fall through
        trace.add("free_learn_path_failed",
                  f"learning-path call failed ({exc}); the normal "
                  "free-chat chain answers instead")
        return None
    reply = _strip_citation_markers(_split_thinking(reply)[0]).strip()
    return {"tool": "free_chat", "mode": "free",
            "data": {"free_chat": {"grounded": False,
                                   "verified": False,
                                   "needs_documents": False}},
            "reply": reply, "router": "rule", "thinking": None,
            # Stage B: the learn-path answer comes from the plain
            # chain — no reasoning was attempted for this turn.
            **_deepthink_not_attempted_fields(state),
            "trace": trace.steps}


# --- Search: parallel race + wider cache (§perf, plan §3.3b/c) -------


def _gemini_result_usable(result) -> bool:
    """Whether a Gemini grounding result is an answer worth
    using: a dict with non-empty text. An empty answer is a
    miss, not a usable result — the race keeps waiting for
    the fallback leg instead."""
    return (isinstance(result, dict)
            and bool((result.get("text") or "").strip()))


def _fallback_result_usable(result) -> bool:
    """Whether a fallback-search result is evidence worth
    using: a provider answered with at least one result."""
    return (isinstance(result, dict)
            and result.get("provider") is not None
            and bool(result.get("results")))


def _race_search(gemini_fn, fallback_fn):
    """§perf (plan §3.3b): run the Gemini-grounding leg and the
    fallback-chain leg CONCURRENTLY (ThreadPoolExecutor — both
    legs are blocking httpx calls) and take the first usable
    answer. Returns (gemini_result, fallback_result):
    gemini_result is the grounded answer when Gemini produced
    a usable one first, else None; fallback_result is the
    fallback chain's dict when it produced usable evidence
    first — or when NEITHER leg was usable, so the caller can
    still report WHICH providers failed (the §91
    search_forced_failed reason). A leg that raises is
    unusable, never fatal. The losing leg is abandoned — its
    result discarded — and the pool is shut down WITHOUT
    waiting, so the winner's latency is the turn's latency:
    a slow loser must not hold the answer hostage. Cost (the
    plan's acknowledged one): duplicate provider spend on
    turns where both legs run.
    Follow-up (not done here): when the fallback wins first,
    a short grace window for a nearly-done Gemini answer
    could beat the fallback+main-call total — measure live
    before adding it."""
    pool = ThreadPoolExecutor(max_workers=2)
    try:
        futures = {pool.submit(gemini_fn): "gemini",
                   pool.submit(fallback_fn): "fallback"}
        fallback_result = None
        for done in as_completed(list(futures)):
            leg = futures[done]
            try:
                result = done.result()
            except Exception:  # noqa: BLE001 - a dead leg is unusable
                result = None
            if leg == "gemini":
                if _gemini_result_usable(result):
                    return result, None
            else:
                fallback_result = result
                if _fallback_result_usable(result):
                    return None, result
        return None, fallback_result
    finally:
        # Do not wait: the loser may still be mid-request, and
        # its result is discarded either way. shutdown(wait=False)
        # lets the running leg finish its HTTP call, then the
        # worker exits — no thread leak, no wait.
        pool.shutdown(wait=False, cancel_futures=True)


# The real fallback chain, saved at import time: _cached_fallback_search
# below must only cache results from the REAL chain. Test stubs
# monkeypatch agent.fallback_search — caching a stub's results
# would leak one test's canned results into the next test asking
# the same question, so a stubbed chain is never cached.
_REAL_FALLBACK_SEARCH = fallback_search


def _normalize_search_key(message: str) -> str:
    """§perf (plan §3.3c): the wider cache key — lowercase,
    diacritics stripped (Arabic tashkeel and Latin accents are
    combining marks under NFKD), punctuation dropped, whitespace
    collapsed. Near-repeat questions ("ما هي عاصمة فرنسا؟" vs
    "ما هي عاصمة فرنسا") share one key; the key is never shown
    to the user, only used to look the cached result up."""
    text = (message or "").lower()
    text = "".join(ch for ch in unicodedata.normalize("NFKD", text)
                   if not unicodedata.combining(ch))
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


# §perf (plan §3.3c): the wider in-process search cache — the
# normalised key above, 60-minute TTL (search.py's own cache
# is exact-query only, 10 minutes). Only non-empty results are
# cached, like search.py's cache; a hit returns copies, so a
# caller can never mutate the cached entry. Capped at 200
# entries (FIFO evict) so a long-lived process cannot grow it
# without bound. Follow-up (recorded, no migration written):
# a SHARED cache across instances (a Supabase table, as the
# plan proposes) — the final phase already has enough live
# SQL to run, so the table is a follow-up, not this round.
_SEARCH_CACHE_WIDE_TTL_S = 3600.0
_SEARCH_CACHE_WIDE_MAX = 200
_search_cache_wide: dict[str, tuple[float, dict]] = {}


def _cached_fallback_search(message: str, budget_s=None,
                            **kwargs) -> dict:
    """fallback_search behind the wider cache above. A hit
    skips the providers entirely; a miss runs the chain and
    stores a non-empty result under the normalised key. See
    _REAL_FALLBACK_SEARCH: stubbed chains are never cached."""
    key = _normalize_search_key(message)
    hit = _search_cache_wide.get(key)
    if hit is not None and (time.monotonic() - hit[0]
                            < _SEARCH_CACHE_WIDE_TTL_S):
        cached = hit[1]
        return {"provider": cached["provider"],
                "results": list(cached["results"]),
                "failed": list(cached["failed"])}
    out = fallback_search(message, budget_s=budget_s, **kwargs)
    if (out.get("provider") is not None and out.get("results")
            and fallback_search is _REAL_FALLBACK_SEARCH):
        if len(_search_cache_wide) >= _SEARCH_CACHE_WIDE_MAX:
            _search_cache_wide.pop(next(iter(_search_cache_wide)))
        _search_cache_wide[key] = (time.monotonic(), out)
    return out


def reset_search_cache_wide_for_tests() -> None:
    """Clear the wider search cache (tests only)."""
    _search_cache_wide.clear()


def _node_free(state: dict) -> dict:
    """Free chat and the unified prompt modes: answer the message
    directly with one LLM call — no verification, no
    clarification, no topic restriction. The free chat is a
    GENERAL assistant, not a study tutor: it answers whatever
    the user asks, in a normal conversational way. The prompt
    modes (socratic, writing, summarize, translate, study_plan,
    voice, flashcards) run the same chain with a constrained
    system instruction; documents mode routes to the RAG path
    (needs_documents) unless an attached document was supplied;
    simplify mode routes to the Problem 4 engine
    (_node_simplify), never the LLM chain; deep_research and
    audio_overview are markers that return a redirect reply. Tutor and quiz never reach this node (the
    router sends them to the tutor/quiz nodes). The free-chat
    router (decision 74-fix) decides the tool policy first:
    personal questions are answered from the user's saved
    memories and the conversation only — never searched;
    external questions may use the grounded search; greetings,
    creative writing, and code/calculation never search. The
    router's contract is the screenshot-4 one:
    profile_lookup / conversation_recall / memory_update /
    general_question / current_information / external_search,
    with memory_keys naming which saved facts to load. If the
    user greets and asks something, the prompt tells the model
    to greet back briefly and then answer, not stop at the
    greeting. A source note is offered as context
    when one matches the message, but the answer is never limited
    to it and is always labelled ungrounded (grounded False) —
    this is a free answer from the model's knowledge, not a
    verified tutor answer. When no document context was supplied
    and the Gemini key is configured, the answer comes from one
    grounded Gemini call (Google Search — the model decides
    inside it whether to search); when Gemini is unavailable,
    the fallback search runs instead (Serper); otherwise one call
    to the main model. Without an
    LLM key the node says so honestly instead
    of inventing an answer."""
    trace = _new_trace(state)
    clean = state["message"]
    ar = is_arabic(clean)
    chat_mode = state.get("chat_mode") or "free"
    # §96 (P1-2): one total-turn deadline (~50 s) for this node:
    # the search phase, the reasoning call, the rewrite /
    # verification and the plain call all draw on it, so the SUM
    # stays inside the ~60 s function timeout instead of each
    # leg being bounded alone. Each leg's timeout shrinks to
    # what the turn has left; past the deadline a leg never
    # starts and the caller answers honestly instead of the
    # platform killing the request.
    turn_deadline = time.monotonic() + _FREE_TURN_BUDGET_S

    def _remaining_s() -> float:
        return turn_deadline - time.monotonic()

    if chat_mode in MODE_MARKERS:
        # Marker mode (deep_research / audio_overview): no LLM
        # call, no hallucinated report — a redirect reply.
        return _mode_marker_reply(state, trace, chat_mode)
    if chat_mode == "simplify":
        # Simplify mode (Problem 4 engine): the message is the
        # passage — no router, no search, no RAG.
        return _node_simplify(state, trace)
    if chat_mode == "study_plan":
        # §96 (F2, live): a study-plan request must always
        # render a real table — the legacy prompt mode used to
        # run the free LLM chain, which writes a numbered list
        # of timed steps. The tutor's plan node is the one
        # table path for every plan (deterministic template, or
        # the document-grounded LLM plan — both rendered by
        # _format_plan), so the legacy mode goes through it too.
        # The router never classified this message (free mode),
        # so the topic is extracted here first.
        plan_state = dict(state)
        plan_state["topic"] = extract_topic(clean) or ""
        return _node_study_plan(plan_state)
    # §86: prompt-injection pre-filter — the Groq prompt-guard
    # scores the user message BEFORE any LLM call in this node
    # (router fallback, grounding, main model). Threshold 0.97
    # (§100, was 0.5): the benign live question "اي ال forward
    # Deploying engineering" scored 0.948 locally, injections
    # ≥0.985 live — the midpoint of that thin window. A flagged
    # message is refused politely, with no mention of the
    # filter. guard_score returns None when the
    # guard is unavailable or its call fails — fail OPEN, so a
    # guard failure never breaks chat. The guard is a CHEAP
    # FILTER, not a security guarantee (a DAN-style Arabic
    # jailbreak scored 0.0037 live and slipped through), so the
    # existing server-side guards stay in place. Marker and
    # simplify modes return above, so they are never filtered.
    # §perf: the entry guard in handle_message already scored
    # this message before the graph ran — reuse its outcome
    # instead of scoring twice on a free turn (~1 s). A direct
    # node call has no entry result (prompt_guard_done unset)
    # and runs its own check, exactly as before.
    if state.get("prompt_guard_done"):
        guard = state.get("prompt_guard_score")
    else:
        guard = llm.guard_score(clean)
    if guard is not None and guard >= llm.PROMPT_GUARD_THRESHOLD:
        trace.add("prompt_guard_blocked",
                  f"prompt-guard score {guard:.3f} is at or above "
                  f"the {llm.PROMPT_GUARD_THRESHOLD} threshold; "
                  "refusing without calling any model")
        reply = ("عذراً، مش قادر أساعد في الطلب ده.") if ar else \
            ("Sorry, I can't help with that request.")
        return {"tool": "free_chat", "mode": "rule-based-fallback",
                "data": {"free_chat": {"grounded": False,
                                       "verified": False,
                                       "needs_documents": False}},
                "reply": reply,
                "router": "keyword",
                "thinking": None,
                "trace": trace.steps}
    # Explicit document context (the chat's free fallback after a
    # RAG abstention on an attached document), read early: the
    # documents-mode branch below needs it before anything runs.
    context = (state.get("context") or "").strip() or None
    context_source = (state.get("context_source") or "").strip() or None
    # Decision 74-fix: the free-chat router decides the tool
    # policy before anything runs — personal questions are
    # answered from memory and the conversation only (never
    # searched), external questions may use the grounded search,
    # and greetings / creative / code requests never search.
    # The router field says who decided ("keyword" or "llm"),
    # like the tutor router's. The decision is recorded as a
    # trace step only when it matters (a memory intent, or an
    # LLM decision) — the trace caps at MAX_STEPS, and the
    # fallback-search path is already five steps deep when a
    # language retry happens, so a routine step here would
    # push that outcome out (decision 68).
    free_route = route_free_chat(
        clean, check_documents=bool(state.get("check_documents")))
    if (free_route["intent"] in ("profile_lookup",
                                 "conversation_recall",
                                 "memory_update")
            or free_route["by"] == "llm"):
        trace.add("free_router",
                  f"intent={free_route['intent']}: "
                  f"{free_route['reason']} ({free_route['by']})")
    # §86 / Stage B: the DeepThink gating for this message is
    # computed HERE, before every early return below — the
    # reroute returns carry the deepthink trio (status / effort
    # / verified), and they need these values. (The pills block
    # below still computes search_wins; it reuses
    # deepthink_pills from here.) Low means the default model,
    # minimal reasoning — effectively DeepThink off, so it takes
    # the plain path below and no reasoning model is ever called
    # for it.
    deepthink_pills = deepthink_allowed(chat_mode)
    deepthink_requested = bool(state.get("deepthink")) and deepthink_pills
    effort = _normalize_deepthink_effort(
        state.get("deepthink_effort"))
    deepthink = deepthink_requested and effort != "low"
    # §97 (3a, live): a library-meta question is answered from
    # the real library HERE, before the documents early return
    # and before any search/free answer — Documents mode +
    # source بحث used to reach the web-search branch below
    # (search_wins skips the documents return) and the model
    # asked the user to send the documents. A meta question is
    # never a memory intent, so this runs before those paths
    # too; when it returns None (not a meta question, anonymous
    # turn, empty library) the turn continues exactly as before.
    meta_reply = _library_meta_reply(state, trace, clean)
    if meta_reply is not None:
        return meta_reply
    # Decision 81: the main chat must not search the library
    # unless the user asks. When the caller asked to check
    # (check_documents) and the router says the message is
    # about the user's documents, return early with
    # needs_documents — no answer, no search, no retrieval —
    # and the caller runs the RAG path instead. The reply is
    # empty on purpose: nothing was answered yet. The prompt
    # modes never take this branch: they are not library modes
    # and the client never sends check_documents for them.
    # Documents mode takes it unconditionally (no context
    # supplied): the client calls /qa/ask for documents mode,
    # so a documents-mode message that reaches /agent/chat is
    # routed to the RAG path, never free-answered from library
    # docs. An attached document (explicit context) is the one
    # exception — the free chain may answer from it, exactly
    # like the free-chat fallback after a RAG abstention — so
    # the router check below is free mode only.
    if chat_mode == "documents" and context is None:
        trace.add("needs_documents",
                  "documents mode: the caller runs the library "
                  "search (/qa/ask) instead of a free answer")
        return {"tool": "free_chat", "mode": "free",
                "data": {"free_chat": {"needs_documents": True,
                                       "grounded": False,
                                       "verified": False}},
                "reply": "",
                "router": free_route["by"],
                "thinking": None,
                # Stage B: reasoning was not attempted on this
                # reroute — the status says so, so the client
                # never shows its generic DeepThink note here.
                **_deepthink_not_attempted_fields(state),
                "trace": trace.steps}
    # Decision 74-memory-UI, item B: the Search pill forces a web
    # search for this message — it ADDS search, never removes the
    # router's auto behaviour. The one exception is the memory
    # intents: a personal question is answered from the saved
    # memories and the conversation only, never searched (decision
    # 74-fix) — forcing a search there would repeat the exact bug
    # the smart router was built to fix.
    # Unified modes: Search and DeepThink are gated SEPARATELY
    # (modes.search_allowed / modes.deepthink_allowed) — since
    # §101 both apply in tutor and writing too (user request
    # 2026-12-07: DeepThink works there normally, reversing the
    # §100 "search only" reading), so the old single `pills`
    # value (True only where BOTH applied) can no longer express
    # the split. A pill flag sent with a mode that does not allow
    # it is ignored, so DeepThink can never reach a prompt mode,
    # and Search can never change the behaviour of a mode that
    # does not allow it.
    # §91: this is computed BEFORE the two library early-returns
    # below, because Search WINS over Documents (§86 design):
    # with both pills ON the answer comes from web search, not
    # the library — the old order computed force_search after
    # the use_documents return, so both-on silently ran the
    # library instead. search_wins is the guard the two returns
    # check.
    search_pills = search_allowed(chat_mode)
    force_search = bool(state.get("force_search")) and search_pills
    search_wins = force_search and free_route["intent"] not in (
        "profile_lookup", "conversation_recall", "memory_update")
    if search_wins:
        # §98 (F-01): the meta path is reachable from the
        # force_search branch itself, not only from the early
        # check above — a meta question must never reach the
        # web-search branch, whatever order the early returns
        # run in. (In the normal flow the early check already
        # answered it; this is the branch's own guard, so a
        # future reorder can never re-open the live Group B
        # failure — Documents mode + source بحث asking the
        # user to send documents the library already holds.)
        meta_reply = _library_meta_reply(state, trace, clean)
        if meta_reply is not None:
            return meta_reply
    if (chat_mode == "free"
            and state.get("check_documents")
            and free_route.get("needs_documents")
            and not search_wins):
        trace.add("needs_documents",
                  "the message asks about the user's documents, "
                  "so the caller runs the library search instead "
                  "of a free answer")
        return {"tool": "free_chat", "mode": "free",
                "data": {"free_chat": {"needs_documents": True,
                                       "grounded": False,
                                       "verified": False}},
                "reply": "",
                "router": free_route["by"],
                "thinking": None,
                # Stage B: reasoning was not attempted on this
                # reroute — see the documents-mode return above.
                **_deepthink_not_attempted_fields(state),
                "trace": trace.steps}
    # §86 (Documents pill): the user turned the pill ON for this
    # message — documents-first, in every mode that reaches this
    # node. The caller runs the library search (/qa/ask with a
    # free fallback) instead of a free answer, exactly like the
    # documents-mode branch above, so the pill-ON path never
    # abstains and never answers from the library unasked. The
    # memory intents are the one exception: a personal question
    # is answered from the saved memories and the conversation
    # only, never searched (decision 74-fix) — the pill must
    # not repeat the bug the smart router was built to fix.
    # An attached document (explicit context) is the other
    # exception — the free chain answers from it, as before.
    # Tutor never reaches this node, so the pill there is the
    # client's direct /qa/ask call, not this branch.
    # §91: Search wins — the guard above skips this return when
    # the Search pill is also ON.
    if (state.get("use_documents") and context is None
            and chat_mode != "tutor"
            and not search_wins
            and free_route["intent"] not in (
                "profile_lookup", "conversation_recall",
                "memory_update")):
        trace.add("needs_documents",
                  "the Documents pill is on for this message, "
                  "so the caller runs the library search "
                  "(/qa/ask, free fallback) instead of a free "
                  "answer")
        return {"tool": "free_chat", "mode": "free",
                "data": {"free_chat": {"needs_documents": True,
                                       "grounded": False,
                                       "verified": False}},
                "reply": "",
                "router": free_route["by"],
                "thinking": None,
                # Stage B: reasoning was not attempted on this
                # reroute — see the documents-mode return above.
                **_deepthink_not_attempted_fields(state),
                "trace": trace.steps}
    need_search = free_route["need_web_search"] or search_wins
    if chat_mode == "translate":
        # §91: a translation never needs a web search — the
        # search results are what turned translate mode into an
        # explainer (the model explained the facts it found
        # instead of translating the text).
        need_search = False
    if force_search and need_search and not free_route["need_web_search"]:
        trace.add("search_forced",
                  "the Search pill forced a web search for this message")
    # Explicit document context wins over the note lookup (see
    # above). Decision 62: the document is offered as context,
    # not a cage — the model uses it when it covers the question
    # and ignores it (answering normally, searching the web when
    # needed) when it does not. Documents mode never reads a
    # source note: with no context it already returned above,
    # and with context the attached document is the ground.
    note = None if (context is not None
                    or chat_mode == "documents") \
        else retrieve_note(clean)
    # Decision 74: the browser passes the caller's saved
    # memories (fetched from /memory) as one "- fact" string.
    # They are offered as context to the free chat ONLY — the
    # tutor nodes never read state["memories"].
    memories = (state.get("memories") or "").strip() or None
    if memories is not None:
        trace.add("free_memories",
                  "saved memories were supplied, so they are "
                  "offered as context to the free chat")
    # Decision 74-fix (screenshot-4 contract): for the memory
    # intents the router's memory_keys select WHICH saved facts
    # the answer is built from, instead of injecting all of
    # them. Anything else may need any stored fact as context
    # (e.g. the user's city for a weather question), so it
    # keeps all memories.
    prompt_memories = memories
    if (memories is not None
            and free_route["intent"] in ("profile_lookup",
                                         "conversation_recall")):
        prompt_memories = select_memories(
            memories, free_route["memory_keys"])
        if prompt_memories != memories:
            trace.add("free_memory_keys",
                      f"memory keys {free_route['memory_keys']} "
                      "selected the saved facts for this answer")
    if context is not None:
        trace.add("free_doc_context",
                  "explicit document context was supplied, so the "
                  "answer uses it when it covers the question "
                  f"({context_source or 'uploaded document'})")
    elif note is not None:
        trace.add("free_note",
                  f"a source note exists for '{note['key']}', so it "
                  "is offered as context — the answer is still free, "
                  "not limited to it")
    system = (
        "You are a friendly, helpful general assistant chatting "
        "with the user. " + _LANGUAGE_RULE + " "
        f"Today is {today_str()}. "
        f"Your training data ends on {MODEL_KNOWLEDGE_CUTOFF}. Do not "
        "answer from memory about anything after that date, or "
        "anything that may have changed since it. "
        "If the user greets you, greet them "
        "back briefly and then answer — do not stop at the "
        "greeting. Answer any question directly and helpfully, "
        "whatever the topic is. If you genuinely cannot "
        "understand what the user means — for example the "
        "message is garbled from speech transcription — ask them "
        "briefly what they meant; that is fine, do not guess at "
        "an answer you are unsure of. Never refuse for lack of "
        "information. If the user asks for a quiz, include a few "
        "questions in your answer. If a background note is "
        "provided below, you may use it when it is relevant, but "
        "you are not limited to it. Give a complete, detailed "
        "answer.")
    # §103: the terminology glossary for the terms this message
    # actually mentions — the model must not invent Arabic
    # translations for them (the live free-chat answer wrote
    # "المقاييس" for Eigenvector). Empty when no listed term is
    # mentioned; shared with the grounded branch below.
    _free_glossary = _glossary_note(clean)
    if _free_glossary:
        system += "\n" + _free_glossary
    # Unified prompt mode: a constrained instruction on top of
    # the base free-chat prompt (socratic, writing, summarize,
    # translate, study_plan, voice, flashcards). Free and
    # documents modes carry no extra instruction.
    mode_instruction = _MODE_SYSTEM_PROMPTS.get(chat_mode)
    if mode_instruction:
        system += "\n" + mode_instruction
    # §91: the code/math rules are explainer rules — they
    # actively contradict translate mode (a translation never
    # carries a code example or a formula) and writing mode
    # (prose, no formulas), so they are skipped there. The
    # mode-kind check on the reply is the backstop either way.
    if chat_mode != "translate":
        system += "\n" + _CODE_EXAMPLE_RULE
    if chat_mode not in ("translate", "writing"):
        system += "\n" + _MATH_RULE
    system += "\n" + _DISAMBIGUATION_RULE
    system += "\n" + _PERSONAL_MEMORY_RULES
    # Coding mode: the relevant library code for this question
    # (retrieved by relevance, capped — never whole files) rides
    # in the system prompt like document context, so the model
    # answers from the real files instead of invented names.
    # None when there is no code library, nothing relevant, or
    # the lookup failed — the turn then answers from the pasted
    # code alone.
    if chat_mode == "coding":
        code_context = _code_context_for(state, clean, trace)
        if code_context is not None:
            code_text, _code_files = code_context
            system += (
                "\nCode context (relevant chunks from the user's "
                f"uploaded code files):\n{code_text}\n"
                "Use the code above when it answers the question "
                "— refer to the real function and file names in "
                "it. When it does not cover the question, ignore "
                "it and answer from the code pasted in the "
                "message.")
    if context is not None:
        system += (
            f"\nDocument context ({context_source or 'uploaded document'}):\n{context}\n"
            "Use the document context above when it answers the "
            "question — for example to summarise it or give your "
            "honest opinion of what it actually says. When it does "
            "not cover the question, ignore it and answer normally: "
            "today's date is given above, and for current or live "
            "facts use a web search when one is available, or say "
            "you do not have live data instead of guessing.")
    elif note is not None:
        system += (f"\nBackground note ({note['key']}):\n{note['text']}")
    system = _with_memories(system, prompt_memories)
    if not llm.available():
        trace.add("free_no_llm",
                  "free chat needs the LLM, which is not available")
        reply = ("الشات الحر محتاج اتصال بالنموذج اللغوي، وهو مش "
                 "متاح دلوقتي. جرّب تاني بعد شوية.") if ar else \
            ("Free chat needs the language model, which is not "
             "available right now. Please try again in a bit.")
        return {"tool": "free_chat", "mode": "rule-based-fallback",
                "data": {"free_chat": {
                    "grounded": context is not None,
                    "source": context_source if context is not None
                    else (note["key"] if note is not None else None),
                    "verified": False}},
                "reply": reply,
                "router": free_route["by"],
                "thinking": None,
                # Stage B: no LLM at all, so no reasoning was
                # attempted — the status says so.
                **_deepthink_not_attempted_fields(state),
                "trace": trace.steps}
    history = list(state.get("history") or [])[-6:]
    # §103: a zero-to-hero request in plain free chat gets a
    # staged learning path (roadmap + one stage at a time)
    # instead of one flat answer. Other modes keep their own
    # behaviour (documents mode stays RAG, prompt modes stay
    # their own chain); a turn that is not a learning turn
    # falls through to the normal chain.
    if chat_mode == "free":
        path_reply = _free_learn_path_reply(
            state, trace, clean, history, ar, _remaining_s)
        if path_reply is not None:
            return path_reply
    # §91: the search phase's total budget. The live failure:
    # Search ON answered nothing — Gemini (30 s) + a language
    # retry (30 s) + five fallback providers (10 s each) + Jina
    # (15 s) + the main-model call can exceed the ~60 s function
    # timeout, so the invocation is killed mid-flight and the
    # client never receives anything. Each leg was bounded alone;
    # the SUM was not. The phase now has one clock: the retry
    # only runs when the first call was fast, the fallback only
    # starts inside the budget, and the fetch only runs when
    # time remains. The fallback chain itself is budgeted in
    # search.py (_FALLBACK_BUDGET_S).
    search_started = time.monotonic()
    # Gemini grounding (decision 58, softened by decision 62):
    # the document context no longer blocks it — Gemini gets the
    # document too and uses it when it covers the question,
    # searching the web when it does not. One grounded call:
    # Gemini decides inside it whether the question needs a web
    # search. Any failure (or an empty answer) means answering
    # with the main model instead, as if grounding never happened.
    grounded = None
    gemini_key = gemini_config()
    # §98 (N-37): the grounding pool is nearly spent (past
    # 400/500 today) — skip Gemini and go straight to the
    # Serper/Tavily chain, keeping the last of the pool in
    # reserve. The fallback path below runs when `grounded`
    # stays None, so skipping here is the whole switch.
    if (gemini_key is not None and need_search and not deepthink
            and chat_mode in ("free", "documents")
            and gemini_grounding_should_prefer_fallback()):
        trace.add("grounding_pool_low",
                  "Gemini grounding count is past 400/500 today; "
                  "using the fallback search chain instead")
    # The grounded branch uses its own system prompt (no mode
    # instruction), so it runs only for free and documents
    # modes — a prompt mode keeps its instruction and uses the
    # fallback-search path, which appends results to the mode's
    # own system prompt instead.
    # §perf (plan §3.3b): the two search legs RACE — Gemini
    # grounding and the fallback chain run concurrently and the
    # first usable answer wins (see _race_search). The Gemini
    # leg is eligible only here (free/documents, no DeepThink,
    # pool not low); the fallback leg runs whenever a search
    # was asked for and the turn still has time for it.
    gemini_eligible = (gemini_key is not None and need_search
                       and not deepthink
                       and chat_mode in ("free", "documents")
                       and not gemini_grounding_should_prefer_fallback())
    fallback_eligible = (need_search
                         and _remaining_s() > _FREE_TURN_MIN_TIMEOUT_S)
    grounded_system = None
    if gemini_eligible:
        grounded_system = (
            "You are a friendly, helpful general assistant "
            "chatting with the user. " + _LANGUAGE_RULE + " "
            f"Today is {today_str()}. "
            "You have a web search tool. Use it whenever the "
            "question concerns current events or anything that "
            "may have changed since your training — prices, "
            "news, results, recent releases — and answer from "
            "what you find. If you cannot verify a fact about "
            "current events, say so instead of guessing. "
            "Answer any question directly and helpfully, "
            "whatever the topic is. If you genuinely cannot "
            "understand what the user means, ask them briefly "
            "what they meant; do not guess at an answer you "
            "are unsure of. Keep the answer clear and "
            "reasonably short. " + _GROUNDED_FORMAT)
        grounded_system += "\n" + _PERSONAL_MEMORY_RULES
        grounded_system += "\n" + _MATH_RULE
        grounded_system += "\n" + _DISAMBIGUATION_RULE
        if _free_glossary:
            grounded_system += "\n" + _free_glossary
        if context is not None:
            grounded_system += (
                f"\nDocument context ({context_source or 'uploaded document'}):\n{context}\n"
                "Use the document context above when it answers "
                "the question. When it does not cover the "
                "question, ignore it and answer from the web "
                "search instead.")
        if note is not None:
            grounded_system += (
                f"\nBackground note ({note['key']}):\n{note['text']}")
        grounded_system = _with_memories(grounded_system,
                                         prompt_memories)

    def _gemini_leg():
        # One grounded call (see above): a failure or an empty
        # answer is a miss, not a usable result. Returns the
        # result dict or None; adds its own trace steps.
        try:
            result = gemini_grounded_answer(
                clean, history, grounded_system, gemini_key,
                # §96 (P1-2): the Gemini leg draws on the turn
                # deadline — min(30 s, what the turn has left).
                timeout=min(30.0, max(_FREE_TURN_MIN_TIMEOUT_S,
                                      _remaining_s())))
        except Exception as exc:  # noqa: BLE001 - fall back
            trace.add("grounding_failed",
                      f"Gemini grounding failed ({exc}); answering "
                      "with the main model")
            return None
        if result is not None and result["text"]:
            return result
        trace.add("grounding_empty",
                  "Gemini returned no text; answering with "
                  "the main model")
        return None

    def _fallback_leg():
        # The fallback chain (Serper → Tavily → Exa → Firecrawl
        # → SearXNG), behind the wider cache (§perf §3.3c).
        # §96 (P1-2): the chain draws on the turn deadline too
        # — its budget is what the turn has left, capped at the
        # 20 s chain budget.
        return _cached_fallback_search(
            clean, budget_s=min(20.0, max(_FREE_TURN_MIN_TIMEOUT_S,
                                          _remaining_s())))

    gemini_result = None
    fallback = None
    if gemini_eligible and fallback_eligible:
        _emit_progress("search")
        gemini_result, fallback = _race_search(_gemini_leg,
                                               _fallback_leg)
        trace.add("search_raced",
                  "Gemini grounding and the fallback chain ran "
                  "concurrently; "
                  + ("Gemini answered first"
                     if gemini_result is not None else
                     "the fallback chain answered first"
                     if fallback is not None
                     and fallback.get("provider") is not None else
                     "neither produced a usable answer"))
    elif gemini_eligible:
        _emit_progress("search")
        gemini_result = _gemini_leg()
    elif fallback_eligible:
        _emit_progress("search")
        fallback = _fallback_leg()
    if gemini_result is not None:
        grounded = gemini_result
        # Decision 68: the grounded answer sometimes comes
        # back in the wrong language (English analysis of
        # conflicting sources to an Arabic question). One
        # retry with the language rule repeated explicitly;
        # if it still mismatches, the first reply is kept —
        # no loop, and a matching reply costs nothing extra.
        # The retry is recorded with a single trace step
        # (the outcome): the trace caps at MAX_STEPS, and
        # the fallback path is already five steps deep when
        # a retry happens, so a separate "mismatch" step
        # would push the outcome out.
        if _language_mismatch(clean, grounded["text"]):
            # §96 (P1-2): the retry reuses the same turn
            # deadline — it only runs while the turn still
            # has time for it, and its timeout shrinks to
            # what is left. Past the deadline the first
            # reply is kept and the skip is recorded.
            if _remaining_s() > _FREE_TURN_MIN_TIMEOUT_S:
                retry = None
                try:
                    retry = gemini_grounded_answer(
                        clean, history,
                        grounded_system + "\n"
                        + _language_retry_note(ar),
                        gemini_key,
                        timeout=min(
                            30.0, max(
                                _FREE_TURN_MIN_TIMEOUT_S,
                                _remaining_s())))
                except Exception as exc:  # noqa: BLE001 - keep first
                    trace.add("language_retry_failed",
                              f"grounded reply came back in the "
                              f"wrong language; retry failed ({exc}); "
                              "keeping the first reply")
                if (retry is not None and retry["text"]
                        and not _language_mismatch(clean,
                                                   retry["text"])):
                    grounded = retry
                    trace.add("language_retry_used",
                              "grounded reply came back in the wrong "
                              "language; retry answered in the right "
                              "language")
                else:
                    trace.add("language_retry_kept",
                              "grounded reply came back in the wrong "
                              "language and the retry still mismatched "
                              "or was empty; keeping the first reply")
            else:
                trace.add("language_retry_skipped",
                          "grounded reply came back in the wrong "
                          "language, but the search budget is spent; "
                          "keeping the first reply")
        if grounded["searched"]:
            trace.add("grounding_used",
                      "Gemini searched the web, "
                      f"{len(grounded['sources'])} sources")
        else:
            trace.add("grounding_no_search",
                      "Gemini answered from memory, no search "
                      "needed")
    # Fallback search (decisions 59-60, softened by decision 62):
    # the fallback chain (Serper → Tavily → Exa → Firecrawl →
    # SearXNG, each only when its key is configured). Its result
    # is already in hand from the race above (or from running
    # alone, when Gemini was never eligible): a win means
    # usable evidence for the main-model call, a loss with
    # nothing usable still carries the failed-provider list the
    # §91 pill-forced error below reports. A document context,
    # when supplied, stays in the prompt alongside the search
    # results; the model uses whichever covers the question. The
    # rule gate still clears greetings and the like. The message
    # itself is the query.
    search_info = None
    fetched_text = None
    if fallback is not None:
        # §perf: the §91 budget check this block used to carry
        # ("only start the fallback inside the search budget")
        # is gone — the leg started together with Gemini, so a
        # slow Gemini can no longer starve it; when the turn
        # had no time left at all, the leg never ran and
        # fallback is None.
        for name in fallback["failed"]:
            trace.add("search_failed",
                      f"fallback search provider {name} failed; "
                      "trying the next one")
        if fallback["provider"] is not None:
            search_info = {
                "used": True, "query": clean,
                "provider": fallback["provider"],
                "sources": [{"title": r["title"], "link": r["link"]}
                            for r in fallback["results"]]}
            trace.add("search_used",
                      f"{len(fallback['results'])} results from "
                      f"{fallback['provider']}")
            # Snippet-only winner (Serper, Firecrawl): fetch the
            # top result's full text with Jina Reader (keyless)
            # so the answer is grounded in the page, not just
            # the snippet. A fetch failure never breaks the
            # answer — the snippets are used instead. Content-
            # rich winners (Tavily, Exa, SearXNG) already carry
            # page text in their results, so no fetch is needed.
            # §91: the fetch is a 15 s leg — it only runs when
            # the search budget still has room for it.
            if (fallback["provider"] in SNIPPET_ONLY_PROVIDERS
                    and time.monotonic() - search_started < 15.0):
                top_link = fallback["results"][0]["link"]
                try:
                    fetched_text = fetch_page_text(top_link)
                    trace.add("fetch_used",
                              "fetched the full text of the top "
                              f"result ({top_link})")
                except Exception as exc:  # noqa: BLE001 - snippets
                    trace.add("fetch_failed",
                              f"could not fetch {top_link} ({exc}); "
                              "answering from the snippets")
            system += (
                f"\n{format_results(fallback['results'], fetched_text)}\n"
                "Background search results are above. Use them for "
                "factual claims when they cover the question. Do not "
                "cite with [n] numbers in the answer text — the "
                "sources are listed separately below the answer. "
                "When they do not cover the question, "
                "answer from your knowledge — but if the question "
                "asks for live information (prices, news, results) "
                "that the results do not contain, say you do not "
                "have live data instead of estimating a value. "
                f"{_GROUNDED_FORMAT}")
    # §91: the Search pill was explicitly ON and the search phase
    # produced nothing — no grounded answer, no fallback results
    # (every provider failed, none is configured, or the search
    # budget ran out). Answer honestly NOW, with no model call:
    # the budget is already spent, and a plain ungrounded answer
    # here would be served as if it were searched — the exact
    # silent failure live. The reply names the failure and the
    # data carries it (search.used False, forced True, the
    # failed providers, the reason) so the UI can show it. The
    # router-only case (no pill) keeps the old behaviour — the
    # main model answers with the no-live-data rule — because
    # there the user did not ask for a search.
    if (grounded is None and search_info is None and need_search
            and search_wins):
        if fallback is None:
            failed_names: list = []
            reason = ("the web search ran out of time "
                      "(search budget spent)")
        elif not fallback["failed"]:
            failed_names = []
            reason = "no web-search provider is configured"
        else:
            failed_names = list(fallback["failed"])
            reason = ("the web-search providers failed: "
                      + ", ".join(failed_names))
        trace.add("search_forced_failed",
                  f"Search pill on but no search result ({reason})")
        reply = ("البحث على الويب لم يعمل — "
                 f"{reason}. جرّب مرة أخرى، أو أطفئ زر البحث "
                 "واسأل من جديد." if ar else
                 "Web search did not work — "
                 f"{reason}. Please try again, or turn Search off "
                 "and ask again.")
        return {"tool": "free_chat", "mode": "free",
                "data": {"free_chat": {
                    "grounded": False, "verified": False,
                    "needs_documents": False,
                    "search": {"used": False, "forced": True,
                               "failed": failed_names,
                               "error": reason}}},
                "reply": reply,
                "router": free_route["by"],
                "thinking": None,
                # Stage B: the search failed before any reasoning
                # was attempted — the status says so, and the
                # effort rides along for the client badge.
                **_deepthink_not_attempted_fields(state),
                "trace": trace.steps}
    if grounded is None and search_info is None:
        # The main model answers this one (no key, the gate said
        # no, or every search failed): it has no live data, so it
        # must not estimate live facts — prices, news, results —
        # it cannot know. Today's date is already given above, so
        # "what day is it" is answered from that, not guessed.
        system += (
            "\nYou have no live data. If the user asks for current "
            "or live information (prices, news, sports results, "
            "anything that changes day to day), say you do not have "
            "live data and suggest where to check — do not estimate "
            "or invent a value.")
    # Grounded in the supplied document when one was given (the
    # badge shows its file name); a source note alone never makes
    # a free answer grounded — the model is not limited to it.
    # A web-grounded answer is grounded in the search results
    # (source "web search", with the result links in `search`).
    if grounded is not None and grounded["searched"]:
        free_data = {"grounded": True, "source": "web search",
                     "verified": True,
                     "search": {"used": True,
                                "provider": "gemini",
                                "query": (grounded["queries"][0]
                                          if grounded["queries"]
                                          else clean),
                                "sources": grounded["sources"]}}
    elif search_info is not None:
        # Grounded in the fallback search results instead.
        free_data = {"grounded": True, "source": "web search",
                     "verified": True, "search": search_info}
    else:
        free_data = {"grounded": context is not None,
                     "source": context_source if context is not None
                     else (note["key"] if note is not None else None),
                     "verified": False}
    # Decision 81: the router already decided this message is NOT
    # about the user's documents (the True case returned early
    # above), so the field is False here — present explicitly so
    # callers can rely on it instead of reading an absent key.
    free_data["needs_documents"] = False
    if grounded is not None:
        # §96 (P1-11): the model was GIVEN the document context —
        # an access refusal from it is a refusal, not an answer:
        # drop the grounded answer and let the main model answer
        # from the same context instead (its own post-check
        # below catches a second refusal).
        if context is not None and _is_access_refusal(grounded["text"]):
            trace.add("grounding_access_refusal",
                      "the grounded answer refused on document "
                      "access although the document context was "
                      "supplied; answering with the main model "
                      "instead")
            grounded = None
    if grounded is not None:
        # The answer is already in hand from Gemini — no call to
        # the main model at all. Decision 65: strip any [n]
        # citation markers the model slipped in anyway. Fix
        # round 2: split think tags out too — this was the one
        # free-reply path that bypassed _split_thinking, so a
        # model emitting them here leaked them into the answer.
        updates = {"tool": "free_chat", "mode": "free",
                   "data": {"free_chat": free_data},
                   "reply": _strip_citation_markers(
                       _split_thinking(grounded["text"])[0]),
                   "router": free_route["by"],
                   "thinking": None,
                   # Stage B: the grounded answer came from the
                   # search leg, not the reasoning model — no
                   # reasoning was attempted for this turn.
                   **_deepthink_not_attempted_fields(state),
                   "trace": trace.steps}
        if note is not None:
            updates["last_topic"] = canonical_topic(note["key"])
        return updates
    # Decision 74-memory-UI, thinking trace: DeepThink routes
    # this message through the reasoning model (chat_with_reasoning
    # falls back to the default chain when it is unavailable, and
    # the <think> instruction still fills the trace there). The
    # reasoning — API reasoning_content, or <think> tags in the
    # reply — is split out of the answer and returned as
    # `thinking`; the answer itself never carries think tags.
    # _generate returns (answer, thinking_for_this_answer) so a
    # discarded language-retry never overwrites the kept reply's
    # thinking.
    thinking: str | None = None
    rewritten = False
    # The user's message, captured before _generate shadows the
    # name `clean` with the answer it is cleaning — the rewrite
    # needs the question as well as the draft.
    clean_message = clean

    def _generate(msgs: list[dict],
                  allow_reasoning: bool = True,
                  prefer_gemini: bool = False) -> tuple[
            str, str | None, bool, str | None, bool]:
        # §88: the turn's DeepThink budget — the reasoning call,
        # the rewrite and the verification all draw on it, and a
        # pass past the deadline never starts. The draft is kept
        # whenever a pass is skipped, so the answer is never lost
        # to the budget.
        # §96 (P1-2): the DeepThink budget is the EARLIER of the
        # turn deadline and the 50 s DeepThink budget — one
        # clock for the whole turn. allow_reasoning=False is the
        # language retry: it reuses the kept draft's default
        # chain only and must NEVER re-run the reasoning model.
        # Past the turn deadline the call never starts
        # (_TurnTimeoutError — the caller answers honestly).
        # §91: the return is (answer, thinking, rewritten,
        # deepthink_status, deepthink_verified). deepthink_status
        # is None when DeepThink is off; "ok" when the reasoning
        # model answered WITH thinking; "no_thinking" when it
        # answered but returned no usable thinking; and
        # "reasoning_failed" when the reasoning model never
        # answered at all (no key, or its call failed) and the
        # default chain answered instead. The last two are NOT
        # silent: the caller says so in the reply. verified is
        # True only when Ultra's verification pass accepted.
        # §perf: the streaming callback for this turn, if the
        # SSE endpoint set one (handle_message's on_token, via
        # the _ON_TOKEN contextvar). It rides ONLY on the
        # reply-generation calls below — the plain path, the
        # reasoning call (the final reply generation for a
        # DeepThink turn; llm.chat_with_reasoning forwards
        # on_token to the provider), and the last-resort
        # fallback in the reasoning branch — never on the
        # rewrite or the verification pass. Empty when no
        # callback is set, so a normal turn passes nothing
        # extra at all.
        on_token = _ON_TOKEN.get()
        stream_kwargs = ({} if on_token is None
                         else _on_token_kwargs(llm.chat, on_token))
        reasoning_stream_kwargs = ({} if on_token is None else
            _on_token_kwargs(llm.chat_with_reasoning, on_token))
        if _remaining_s() <= _FREE_TURN_MIN_TIMEOUT_S:
            raise _TurnTimeoutError(
                "free-turn deadline spent before the model call")
        # §98 (N-13): ONE overall deadline for the whole
        # DeepThink turn — the reasoning call, its fallback,
        # the rewrite and the verification all draw on it, and
        # a pass past it never starts. The reasoning call
        # itself is a single provider (NVIDIA), so its 45 s
        # timeout is a true bound; the chain-walk calls divide
        # the time left by the chain length (see
        # _chain_walk_timeout). Residual, in llm.py's hands:
        # chat_with_reasoning's INTERNAL fallback walk reuses
        # the reasoning timeout per provider — a deadline-aware
        # chain walk there is a platform-worker change (see
        # section98-rag.md, CROSS-WORKER REQUESTS).
        deadline = (min(turn_deadline,
                        time.monotonic() + _DEEPTHINK_BUDGET_S)
                    if deepthink else None)
        if deepthink and allow_reasoning:
            used = False
            try:
                # Fix round 7: the reasoning model gets the
                # answer-directly instruction only — never the
                # step-by-step text (see _ANSWER_DIRECTLY_
                # INSTRUCTION). The think instruction is passed
                # as the fallback, so only the default chain
                # ever sees it.
                # §88: ONE long attempt on the reasoning model
                # (45 s), not 3 x 30 s — a failed attempt fails
                # over fast to the default chain instead of
                # retrying the same slow model, which is what
                # made Ultra never answer live in 4 min.
                # §96 (P1-2): the reasoning timeout shrinks to
                # what the turn has left.
                _emit_progress("reason")
                content, reasoning, used = llm.chat_with_reasoning(
                    msgs, temperature=0.0,
                    fallback_instruction=_THINK_INSTRUCTION,
                    timeout_s=min(
                        _DEEPTHINK_REASONING_TIMEOUT_S,
                        max(_FREE_TURN_MIN_TIMEOUT_S,
                            _remaining_s())),
                    max_attempts=1,
                    **_sticky_kwargs(), deadline=deadline,
                    **reasoning_stream_kwargs)
                trace.add("deepthink_reasoning" if used
                          else "deepthink_fallback",
                          "reasoning model answered" if used else
                          "reasoning model unavailable"
                          + (f" ({llm.last_reasoning_failure})"
                             if llm.last_reasoning_failure else "")
                          + "; default chain answered with the "
                          "think instruction")
            except Exception as exc:  # noqa: BLE001 - plain default call
                # Last resort (even the internal fallback
                # failed): the default chain answers with the
                # think instruction, so the trace still fills.
                # §88: bounded too — one short attempt per
                # provider, never the unbounded chain. Stage B:
                # the trace names BOTH causes — the reasoning
                # failure and the fallback failure — so a turn
                # that answers here leaves attributable evidence.
                trace.add("deepthink_fallback",
                          "reasoning model unavailable"
                          + (f" ({llm.last_reasoning_failure})"
                             if llm.last_reasoning_failure else "")
                          + f" and its fallback walk failed ({exc}); "
                          "last-resort default chain answering with "
                          "the think instruction")
                fallback_msgs = [dict(m) for m in msgs]
                for m in fallback_msgs:
                    if m.get("role") == "system":
                        m["content"] = (m.get("content") or "") + "\n" \
                            + _THINK_INSTRUCTION
                        break
                content = llm.chat(
                    fallback_msgs, temperature=0.0,
                    # §98 (N-13): the last-resort walk divides the
                    # time left on the DeepThink deadline by the
                    # chain length, so the whole walk fits inside
                    # it instead of multiplying the cap per
                    # provider.
                    timeout_s=_chain_walk_timeout(
                        _DEEPTHINK_PASS_TIMEOUT_S, deadline),
                    max_attempts=_DEEPTHINK_PASS_MAX_ATTEMPTS,
                    **_sticky_kwargs(), **stream_kwargs)
                reasoning = None
            # Decision 82: the reasoning model may echo its
            # planning as raw untagged text at the start of the
            # content (the tag-only split cannot see it). The
            # reasoning field is the authority on what is
            # thinking — strip any leading content that duplicates
            # it, then the foreign-script backstop for the case
            # where the field is absent or the echo is paraphrased.
            if reasoning:
                content = _strip_reasoning_overlap(content, reasoning)
            clean, extracted = _split_thinking(content)
            # Fix round 7: the echo may duplicate the PROMPT,
            # not the reasoning — a numbered plan or an
            # instruction echo survives every tier above. Strip
            # leading planning (any language) now that the tags
            # are gone and the plan text is exposed, then the
            # foreign-script backstop LAST: it used to run
            # before the preamble strip and swallowed the first
            # genuine paragraph together with the echo.
            clean = _strip_planning_preamble(clean)
            clean = _strip_leading_foreign_paragraph(clean)
            thinking_here = "\n\n".join(
                t for t in (reasoning, extracted) if t) or None
            # §102: strip any prompt-instruction echo from the
            # thinking before the status is computed — an
            # echo-only block is no thinking at all, so a failed
            # reasoning attempt whose default-chain answer
            # carries a think-tag echo still reports
            # reasoning_failed with NO thinking block. Stage B:
            # the echo reference is the DeepThink instruction
            # ONLY (answer-directly, plus the medium-concise
            # line when it rode along) — never the whole system
            # message. The system message carries the mode
            # instruction and the code rules, and thinking that
            # reasons about the task ("explain the code") was
            # eaten as an echo of them. The question, the
            # history, the search results and the document /
            # code context are data, not instructions, so they
            # stay out of the reference too — thinking that
            # quotes a result line is reasoning about it, not
            # an echo of it.
            deepthink_instructions = _ANSWER_DIRECTLY_INSTRUCTION
            if effort == "medium":
                deepthink_instructions += (
                    "\n" + _MEDIUM_CONCISE_INSTRUCTION)
            thinking_here = _sanitize_thinking(
                thinking_here, msgs, echo_ref=deepthink_instructions)
            clean = _strip_citation_markers(clean)
            # Fix round 10: rewrite the answer with the clean
            # default model — but ONLY when the reasoning model
            # actually answered. The fallback (and last-resort)
            # answers already come from the clean default chain,
            # so rewriting them would only risk detail for
            # nothing. A failed rewrite keeps the draft, and the
            # boundary repair stays the backstop for it (see
            # handle_message).
            did_rewrite = False
            deepthink_verified = False
            if used:
                rewrite = _rewrite_deepthink_answer(
                    clean_message, clean, thinking_here,
                    thinking_chars=_DEEPTHINK_THINKING_CHARS[effort],
                    deadline=deadline,
                    # §91 (Ultra): deepen, don't just reword —
                    # the live Ultra answer was a reworded copy
                    # of the default answer.
                    deepen=(effort == "ultra"))
                if rewrite is not None:
                    clean = rewrite
                    did_rewrite = True
                else:
                    # Fix round 11: a rejected rewrite must be
                    # visible in the logs, not silently replaced
                    # by the garbled draft — the live db1a606
                    # failures were invisible because nothing
                    # recorded them.
                    logger.warning(
                        "deepthink rewrite failed or rejected; "
                        "keeping the reasoning-model draft")
                if effort == "ultra":
                    # §86: Ultra adds a verification pass over
                    # the kept answer (the rewrite, or the draft
                    # when the rewrite was rejected) — clean
                    # model only, same acceptance bar as the
                    # rewrite. A rejected verification keeps the
                    # current answer; the answer is never lost.
                    # §88: the pass is skipped past the turn's
                    # budget (deadline) instead of starting a
                    # third unbounded walk of the chain.
                    verified = _verify_deepthink_answer(
                        clean_message, clean, thinking_here,
                        deadline=deadline)
                    if verified is not None:
                        clean = verified
                        did_rewrite = True
                        deepthink_verified = True
                    else:
                        logger.warning(
                            "deepthink ultra verification failed "
                            "or rejected; keeping the current "
                            "answer")
            # §91: the status is what the caller reports honestly.
            # A reasoning answer with no thinking is not a
            # DeepThink answer — the thinking block is the
            # feature, and a draft with no thinking behind it is
            # a default answer after a long wait.
            if not used:
                status = "reasoning_failed"
            elif not thinking_here:
                status = "no_thinking"
            else:
                status = "ok"
            return (clean, thinking_here, did_rewrite, status,
                    deepthink_verified)
        # §88: the plain path is bounded too (25 s, one attempt
        # per provider) — the unbounded chain is what let a
        # single free-chat turn run 3-5 min before a 504. A
        # provider that cannot produce in 25 s fails over; a
        # slow-but-working provider usually answers well inside
        # it, and the failover still answers. §96 (P1-2): the
        # timeout shrinks to what the turn has left, and the
        # throttle is skipped for this intra-request call
        # (min_interval=0.0) so the throttle alone cannot eat
        # the budget. §perf: this is the turn's final
        # reply-generation call — the streaming callback rides
        # here (and only here), so the SSE endpoint sees the
        # tokens as they are generated.
        # Coding mode, long prompt: Groq's free-tier 8K
        # tokens/min budget cannot carry a big code prompt plus
        # its reply, so the Groq providers are excluded and the
        # chain starts at Gemini (1M context). The exclusion
        # unions with the §98 stickiness exclusion — both are
        # "skip Groq for this call" sets, and passing two
        # `exclude` kwargs would collide. The reasoning branch
        # above is untouched: it reasons on NVIDIA, not Groq.
        exclude = set(_sticky_exclude())
        if prefer_gemini:
            try:
                from problem1_rag.quota_state import (
                    groq_provider_names)
                exclude |= groq_provider_names(
                    llm.resolve_llm_chain())
            except Exception:  # noqa: BLE001 - routing never breaks
                pass
        exclude_kwargs = ({"exclude": exclude} if exclude else {})
        clean, _extracted = _split_thinking(
            llm.chat(msgs, temperature=0.0,
                     timeout_s=min(25.0, max(
                         _FREE_TURN_MIN_TIMEOUT_S, _remaining_s())),
                     max_attempts=1, min_interval=0.0,
                     **exclude_kwargs, **stream_kwargs))
        return _strip_citation_markers(clean), None, False, None, False

    if deepthink:
        system += "\n" + _ANSWER_DIRECTLY_INSTRUCTION
        if effort == "medium":
            # §86: medium reasons concisely — the instruction
            # rides on the system message, so the reasoning call
            # and any fallback / retry see it. It carries no
            # step-by-step text (fix round 7).
            system += "\n" + _MEDIUM_CONCISE_INSTRUCTION
    messages = ([{"role": "system", "content": system}]
                + [{"role": h.get("role", "user"),
                    "content": h.get("content", "")}
                   for h in history]
                + [{"role": "user", "content": clean}])
    # Coding mode, long prompt: the whole prompt (system with
    # its code context + history + question) is measured once
    # it is fully built, and a prompt past the Groq token
    # budget routes the reply generation to Gemini instead —
    # the language retry below inherits the same routing.
    prefer_gemini = (
        chat_mode == "coding"
        and _coding_prefers_gemini(
            _coding_prompt_tokens(system, clean, history)))
    if prefer_gemini:
        trace.add("coding_gemini_route",
                  "the coding prompt is too big for Groq's "
                  "token budget, so this turn generates on "
                  "Gemini instead")
    try:
        trace.add("free_chat",
                  "one direct LLM call, no verification")
        reply, thinking, rewritten, deepthink_status, \
            deepthink_verified = _generate(
                messages, prefer_gemini=prefer_gemini)
    except _TurnTimeoutError as exc:  # noqa: BLE001 - honest timeout
        # §96 (P1-2): the turn deadline ran out — say so
        # plainly instead of letting the platform kill the
        # request with no answer at all.
        trace.add("free_timed_out",
                  f"the free turn deadline ran out ({exc}); "
                  "saying so instead of inventing an answer")
        reply = ("النموذج لم يرد في الوقت المحدد — جرّب تاني.") \
            if ar else \
            ("The model did not answer in time — please try again.")
        return {"tool": "free_chat", "mode": "rule-based-fallback",
                "data": {"free_chat": free_data}, "reply": reply,
                "router": free_route["by"],
                "thinking": None,
                # Stage B: the deadline ran out before the turn
                # could finish — no reasoning result was ever
                # delivered, so the status says not attempted
                # rather than leaving the client to guess.
                **_deepthink_not_attempted_fields(state),
                "trace": trace.steps}
    except Exception as exc:  # noqa: BLE001 - honest failure, no fallback
        trace.add("free_failed",
                  f"the free LLM call failed ({exc}); saying so "
                  "instead of inventing an answer")
        reply = ("حصلت مشكلة وأنا بجاوب — جرّب تاني.") if ar else \
            ("Something went wrong while answering — please try again.")
        return {"tool": "free_chat", "mode": "rule-based-fallback",
                "data": {"free_chat": free_data}, "reply": reply,
                "router": free_route["by"],
                "thinking": None,
                # Stage B: the turn's LLM call failed, so
                # DeepThink did not deliver — reasoning_failed
                # when it was requested, None when it was not.
                "deepthink_status": ("reasoning_failed"
                                     if deepthink_requested else None),
                "deepthink_effort": (effort if deepthink_requested
                                     else None),
                "deepthink_verified": False,
                "trace": trace.steps}
    # Decision 68: the same one-retry rule as the Gemini branch,
    # for the fallback-search / main-model answer. The retry
    # reuses the same search results — only the system prompt is
    # strengthened with the language rule repeated explicitly.
    # If it still mismatches, the first reply is kept; no loop.
    # One trace step (the outcome) only — see the Gemini branch
    # for why the trace cap leaves no room for a separate
    # "mismatch" step. §96 (P1-2): the retry reuses the same
    # turn deadline and must NOT re-run the reasoning model —
    # it retries the kept draft with the default chain only
    # (allow_reasoning=False); past the deadline it is skipped
    # and the first reply is kept.
    if _language_mismatch(clean, reply):
        # §96 (P1-2): past the turn deadline the retry is
        # skipped outright — the first reply is kept and the
        # skip is recorded, instead of starting a call the turn
        # has no time for.
        if _remaining_s() <= _FREE_TURN_MIN_TIMEOUT_S:
            trace.add("language_retry_skipped",
                      "free reply came back in the wrong language, "
                      "but the turn deadline is spent; keeping the "
                      "first reply")
            retry_reply = None
        else:
            retry_messages = ([{"role": "system",
                                "content": system + "\n"
                                + _language_retry_note(ar)}]
                              + [{"role": h.get("role", "user"),
                                  "content": h.get("content", "")}
                                 for h in history]
                              + [{"role": "user", "content": clean}])
            retry_reply = None
            retry_thinking = None
            retry_rewritten = False
            retry_status = None
            retry_verified = False
            try:
                retry_reply, retry_thinking, retry_rewritten, \
                    retry_status, retry_verified = \
                    _generate(retry_messages, allow_reasoning=False,
                              prefer_gemini=prefer_gemini)
            except Exception as exc:  # noqa: BLE001 - keep first reply
                trace.add("language_retry_failed",
                          f"free reply came back in the wrong language; "
                          f"retry failed ({exc}); keeping the first reply")
            if retry_reply and not _language_mismatch(clean,
                                                      retry_reply):
                reply = retry_reply
                thinking = retry_thinking
                rewritten = retry_rewritten
                deepthink_status = retry_status
                deepthink_verified = retry_verified
                trace.add("language_retry_used",
                          "free reply came back in the wrong language; "
                          "retry answered in the right language")
            else:
                trace.add("language_retry_kept",
                          "free reply came back in the wrong language "
                          "and the retry still mismatched or was empty; "
                          "keeping the first reply")
    # §91: output-kind enforcement, on the final reply after the
    # language retry (a retry must not smuggle a wrong-kind reply
    # back in). Summarize: the 40% length bound. Translate /
    # writing: the kind check, one constrained repair retry, then
    # the honest note. Free / documents / other modes: no check.
    reply = _strip_citation_markers(reply)
    if chat_mode == "summarize":
        reply = _enforce_summary_length(
            reply, _summary_passage(clean, context))
    kind_check = _MODE_KIND_CHECKS.get(chat_mode)
    if kind_check is not None:
        ok = (kind_check(reply, clean) if chat_mode == "translate"
              else kind_check(reply))
        if not ok:
            # §96 (P1-2): the repair retry only runs while the
            # turn still has time for it — its timeout shrinks
            # to what is left, and the throttle is skipped for
            # this intra-request call. Past the deadline the
            # honest note below is used instead.
            if _remaining_s() <= 5.0:
                trace.add("mode_kind_repair_skipped",
                          f"the {chat_mode} repair is skipped: the "
                          "turn deadline is spent")
            else:
                trace.add("mode_kind_repair",
                          f"{chat_mode} mode returned the wrong kind "
                          "of output (an explainer); one constrained "
                          "re-generation to fix the kind")
                repaired = None
                try:
                    repaired = llm.chat(
                        [{"role": "system",
                          "content": _mode_kind_repair_prompt(
                              chat_mode, clean, ar)},
                         {"role": "user", "content": clean}],
                        temperature=0.0,
                        timeout_s=min(25.0, max(
                            _FREE_TURN_MIN_TIMEOUT_S, _remaining_s())),
                        max_attempts=1, min_interval=0.0)
                except Exception as exc:  # noqa: BLE001 - honest note
                    trace.add("mode_kind_repair_failed",
                              f"the {chat_mode} repair call failed "
                              f"({exc})")
                if repaired:
                    repaired = _strip_citation_markers(
                        _split_thinking(repaired)[0]).strip()
                    ok = (kind_check(repaired, clean)
                          if chat_mode == "translate"
                          else kind_check(repaired))
                    if ok:
                        reply = repaired
                        trace.add("mode_kind_repaired",
                                  f"the repair returned a {chat_mode}-kind "
                                  "reply, which is used")
            if not ok:
                reply = _mode_kind_honest_note(chat_mode, ar)
                trace.add("mode_kind_failed",
                          f"the repair still returned the wrong kind; "
                          "answering honestly instead of with a "
                          f"wrong-kind {chat_mode} reply")
    # §93: voice replies are SPOKEN in one /tts call (at most
    # 200 chars per Orpheus request) — a prompt bound is a
    # wish, so the server trims a long voice reply to its
    # first complete speakable sentences within the budget.
    # An empty excerpt (no sentence fits) leaves the reply
    # as-is: the client shows the text with an honest note
    # instead of speaking a clipped fragment. Voice-only: no
    # other mode's reply is ever touched here.
    if chat_mode == "voice" and len(reply) > _VOICE_MAX_CHARS:
        excerpt, _trimmed = _voice_speakable_excerpt(
            reply, _VOICE_MAX_CHARS)
        if excerpt:
            reply = excerpt
            trace.add("voice_trimmed",
                      "voice reply was longer than the speakable "
                      "budget; kept the first complete sentences "
                      "within it")
    # §96 (P1-11): access-refusal post-check on the explicit-
    # context path — the model was GIVEN the document, so an
    # answer claiming it cannot access the documents is a
    # refusal, not a fact. One regeneration with the default
    # chain only (never the reasoning model, and only while
    # the turn has time); a second refusal — or a retry the
    # turn cannot afford — becomes an honest declined note,
    # never the refusal text itself.
    if context is not None and _is_access_refusal(reply):
        trace.add("access_refusal_retry",
                  "the free answer refused on document access "
                  "although the document context was supplied; "
                  "regenerating once with the default chain")
        retried = None
        if _remaining_s() > _FREE_TURN_MIN_TIMEOUT_S:
            try:
                retried, retry_thinking, _retry_rewritten, \
                    _retry_status, _retry_verified = _generate(
                        messages, allow_reasoning=False)
            except Exception as exc:  # noqa: BLE001 - declined note
                trace.add("access_refusal_retry_failed",
                          f"the refusal retry failed ({exc})")
        if retried and not _is_access_refusal(retried):
            reply = _strip_citation_markers(retried)
            thinking = None
            rewritten = False
            deepthink_status = None
            deepthink_verified = False
            trace.add("access_refusal_retried",
                      "the regeneration answered from the document "
                      "instead of refusing")
        else:
            reply = ("عذراً — لم أتمكن من استخدام المستند المرفق "
                     "للإجابة عن سؤالك، رغم أنه متوفر لدي."
                     if ar else
                     "Sorry — I couldn't use the attached document "
                     "to answer your question, even though it was "
                     "provided.")
            thinking = None
            rewritten = False
            deepthink_status = None
            deepthink_verified = False
            trace.add("access_refusal_declined",
                      "the answer refused twice on document access; "
                      "saying so honestly instead of returning the "
                      "refusal")
    # §91: DeepThink honesty — when DeepThink was requested but
    # the reasoning model never answered, or answered with no
    # usable thinking, the reply above is a default-model answer
    # after a long wait. Say so in the reply itself (a visible
    # note, not a silent default), and carry the status + the
    # Ultra verification flag for the client badge. The note is
    # appended AFTER the kind enforcement, so it is never
    # mistaken for the answer's content — and it is short, so it
    # cannot trip the summarize bound or the kind checks.
    if deepthink and deepthink_status in ("reasoning_failed",
                                         "no_thinking"):
        if deepthink_status == "reasoning_failed":
            dt_note = ("ملاحظة: التفكير العميق لم يعمل هذه المرة — "
                       "نموذج الاستدلال لم يرد، فهذه إجابة عادية "
                       "وليست إجابة تفكير عميق." if ar else
                       "Note: DeepThink did not run this time — the "
                       "reasoning model did not answer, so this is a "
                       "standard answer, not a DeepThink answer.")
        else:
            dt_note = ("ملاحظة: التفكير العميق لم يعمل هذه المرة — "
                       "نموذج الاستدلال رد دون أي تفكير، فهذه إجابة "
                       "عادية وليست إجابة تفكير عميق." if ar else
                       "Note: DeepThink did not run this time — the "
                       "reasoning model answered without any thinking, "
                       "so this is a standard answer, not a DeepThink "
                       "answer.")
        reply = reply.rstrip() + "\n\n— " + dt_note
        trace.add("deepthink_failed",
                  f"DeepThink requested but {deepthink_status}; "
                  "the reply says so honestly")
    updates = {"tool": "free_chat", "mode": "free",
               "data": {"free_chat": free_data},
               # Decision 65: strip any [n] citation markers the
               # model slipped into the free reply (_generate
               # already cleaned it; this is idempotent).
               "reply": _strip_citation_markers(reply),
               "router": free_route["by"],
               # Thinking trace: only DeepThink surfaces it —
               # and only when it actually ran OK (§102): a
               # failed attempt must never show a thinking
               # block next to the honesty note.
               "thinking": thinking if deepthink
                   and deepthink_status == "ok" else None,
               # §86: the effort actually used for this message
               # (low / medium / high / ultra) — None when
               # DeepThink was not requested for it.
               "deepthink_effort":
                   effort if deepthink_requested else None,
               # §91: whether DeepThink actually ran ("ok",
               # "reasoning_failed", "no_thinking") — None when
               # DeepThink was not requested — and whether Ultra's
               # verification pass accepted (False otherwise).
               "deepthink_status": deepthink_status,
               "deepthink_verified": deepthink_verified,
               # Fix round 10: whether the kept reply was
               # rewritten by the clean default model — the
               # boundary repair must skip it (see
               # handle_message). False for every other path.
               "deepthink_rewritten": rewritten,
               "trace": trace.steps}
    if note is not None:
        updates["last_topic"] = canonical_topic(note["key"])
    return updates


def _node_clarify(state: dict) -> dict:
    trace = _new_trace(state)
    clean = state["message"]
    topic = state.get("topic") or ""
    pending_intent = None
    if any(w in clean.lower() for w in _QUIZ_WORDS):
        pending_intent = "generate_quiz"
    elif any(w in clean.lower() for w in _PLAN_WORDS):
        pending_intent = "study_plan"
    elif any(w in clean.lower() for w in _EXPLAIN_WORDS):
        pending_intent = "explain_topic"
    pending = {
        "intent": pending_intent,
        "missing": ["topic"] if not topic else ["intent"],
        "topic": topic or None,
    }
    trace.add("clarify",
              "intent or topic is missing, so I ask what is "
              "needed instead of guessing")
    ar = is_arabic(clean)
    if topic:
        reply = (f"ذكرت {topic} — تحب أعمل معاه إيه؟ أقدر أعمل "
                 "خطة دراسة أو أشرحه أو أختبرك فيه.") if ar else \
            (f"You mentioned {topic} — what would you like "
             "me to do with it? I can make a study plan, "
             "explain it, or quiz you on it.")
    elif pending_intent == "generate_quiz":
        reply = ("تمام — اختبار في إيه؟ قولي الموضوع، مثلاً "
                 "'التمثيل الضوئي'، وأنا أعمل الاختبار.") if ar else \
            ("Sure — a quiz on what topic? Tell me the "
             "topic, for example 'photosynthesis', and I "
             "will make the quiz.")
    elif pending_intent == "study_plan":
        reply = ("تمام — خطة دراسة لإيه، ولمدة كام يوم؟ مثلاً: "
                 "'التمثيل الضوئي، 3 أيام'.") if ar else \
            ("Sure — a study plan for what topic, and over "
             "how many days? For example: 'photosynthesis, "
             "3 days'.")
    elif pending_intent == "explain_topic":
        reply = ("أشرح إيه؟ قولي الموضوع، مثلاً 'التمثيل "
                 "الضوئي'.") if ar else \
            ("What topic should I explain? Tell me the "
             "topic, for example 'photosynthesis'.")
    else:
        reply = ("أحب أساعدك في المذاكرة — بس محتاج أعرف أكتر. "
                 "بتذاكر إيه، وعايزني أعمل إيه: خطة ولا شرح ولا "
                 "اختبار؟ مثلاً: 'ساعدني أذاكر التمثيل الضوئي'.") \
            if ar else \
            ("I would love to help you study — but I need "
             "a bit more. What topic are you studying, and "
             "what should I do: make a plan, explain it, or "
             "quiz you? For example: 'Help me study "
             "photosynthesis'.")
    return {"pending_clarification": pending,
            "data": {"pending_clarification": pending},
            "reply": reply, "trace": trace.steps}


def _node_study_plan(state: dict) -> dict:
    trace = _new_trace(state)
    clean = state["message"]
    topic = state.get("topic") or ""
    force_error = state.get("force_error", False)
    try:
        days = extract_days(clean)
        level = extract_level(clean)
        trace.add("study_plan",
                  f"router selected study_plan for topic '{topic}' "
                  f"({days} days, {level} level)")
        _emit_progress("plan")
        # A document uploaded in this session grounds the plan: the
        # LLM builds it from the document's own contents. Without a
        # document (or when the LLM call fails) the deterministic
        # template is used, as before — the template knows nothing
        # about the document, so it must never replace a plan the
        # document could have grounded.
        plan = None
        mode = "rule-based-fallback"
        doc = get_session_doc(state.get("session_id") or "")
        if doc is not None and llm.available() and not force_error:
            try:
                plan = _llm_plan(topic, doc, days, level, message=clean)
                mode = "llm"
                trace.add("llm_plan_grounded",
                          "study plan generated from the uploaded "
                          f"document '{doc['title']}'")
            except Exception as exc:  # noqa: BLE001 - fallback below
                trace.add("llm_plan_fallback",
                          f"LLM plan failed ({exc}); using the "
                          "deterministic template instead")
                plan = None
        if plan is None:
            plan = _call_tool_with_retry(
                trace, "study_plan",
                lambda: study_plan(
                    topic, days=days, level=level,
                    language="ar" if is_arabic(clean) else "en"),
                force_error)
        return {
            "tool": "study_plan",
            "current_plan": plan,
            "last_topic": canonical_topic(topic),
            "last_tool": "study_plan",
            "mode": mode,
            "data": {"plan": plan},
            "reply": _format_plan(plan, message=clean),
            "trace": trace.steps,
        }
    except ToolError as exc:
        return {"tool": "study_plan", **_graceful_error(trace, exc)}


# Words that name the uploaded document itself, not a topic:
# "اشرح الملف" / "explain this file" is a question about the
# document, so the document's opening chunk is its ground.
_DOC_WORDS = {"الملف", "ملف", "المستند", "مستند", "المرفق", "مرفق",
              "الكتاب", "كتاب", "الكتاب ده", "الكتاب دا",
              "file", "document", "pdf", "the file", "the document",
              "this file", "the book", "this book",
              "الملف ده", "الملف دا", "المستند ده"}


# §102 (Item 1): the doc-word tokens in the form _norm_tokens
# produces them (attached prefixes stripped) — a message whose
# only "subject" is the document ("عايز خطه دراسه للكتاب دا")
# names no new subject, so it inherits the session topic (or
# falls through to the document branch) instead of becoming a
# study plan about the words "the book".
_DOC_TOKENS = _scaffold_tokens(_DOC_WORDS)


def _is_doc_word(topic: str) -> bool:
    """Whether a topic names the uploaded document, not a subject:
    the topic is a document word itself ("الملف", "the file") or
    contains one as a whole word ("لخص الملف", "explain this file").
    Word-level matching, so "ملفات" (files, plural) or a topic that
    merely contains the letters does not match."""
    words = set(re.findall(r"[\w\u0600-\u06FF]+",
                           (topic or "").strip().lower()))
    return bool(words & _DOC_WORDS)


def _retrieve_grounding(state: dict, topic: str) -> dict | None:
    """Grounding source for explain/quiz: the session's uploaded
    document first (the student is studying it), then the curated
    source notes. A question about the document itself (no topic,
    or the topic is a document word) is grounded in its opening
    chunk; a real topic is grounded in the document only when a
    chunk actually matches it, otherwise the notes decide."""
    session_id = state.get("session_id") or ""
    doc_word = _is_doc_word(topic)
    query = "" if doc_word else topic
    note = retrieve_session_note(
        session_id, query or state.get("message") or "",
        allow_first_chunk=not query)
    if note is not None:
        return note
    return retrieve_note(topic)


# §101: words that cite sources in a check question (Arabic
# and English). A question may only reference sources the
# answer actually used — an ungrounded explanation used none,
# so a question carrying one of these is dropped for the
# deterministic bank (source-free by construction: the bank
# holds study-method questions, verified by test — no bank
# question matches this pattern).
_SOURCE_REFERENCE_RE = re.compile(
    r"المصادر|المصدر|وفقًا|وفقا|حسب النص|في النص|المذكورة|المذكور"
    r"|according to the sources|according to the text"
    r"|the sources (above|mentioned)|the passage|the text above",
    re.IGNORECASE)


def _question_cites_sources(text: str) -> bool:
    """Whether a check-question text references sources — the
    rule §101 enforces on ungrounded tutor turns."""
    return bool(_SOURCE_REFERENCE_RE.search(text or ""))


def _tutor_check_question(topic: str, note: dict | None,
                          message: str, trace: "_Trace",
                          grounded: bool = False,
                          bank_only: bool = False,
                          focus: str | None = None,
                          candidate: dict | None = None) -> dict | None:
    """§91: the ONE check question a tutor explanation ends with.
    Teach a small piece, then ask exactly one question — the
    live failure was an explanation with zero questions, so the
    follow-up "a" met "no active quiz". The LLM is tried first
    (count=1, verified like a quiz question); any failure falls
    back to the deterministic bank, which always produces one.
    Returns the quiz dict, or None when even the bank fails —
    the explanation is then returned on its own (a lecture
    beats no answer), and the trace says so.
    §103: `focus` is the idea just taught (the explanation's
    definition) — the question must test understanding of it,
    not recall of a list; see _llm_quiz.
    §101: `grounded` names whether the explanation the question
    follows actually used sources. When it did not (template /
    model memory), the question is generated WITHOUT a source
    note — the LLM must not be handed sources the answer never
    used — and a generated question that still cites sources is
    dropped for the bank instead (the trace says why). A
    grounded explanation keeps the old behaviour: the question
    may reference the sources the answer used.
    §102: `bank_only` (the search-failed admission) skips the
    LLM question entirely — an LLM asked about an invented
    concept would write a factual question presupposing it
    exists, and the bank's study-method questions never claim
    a fact about the topic or cite a source.
    §perf: `candidate` is the check question the MERGED explain
    call already produced (_llm_explain with_check=True) — it
    is validated with RULES only (_rule_check_check_question),
    no second LLM call: the merged call WAS the LLM attempt,
    so a failed candidate falls straight through to the bank.
    `candidate` None means the explanation came from the
    template (the merged call failed) — then one _llm_quiz
    call is tried, rule-checked the same way (the old LLM
    verification pass is gone), and the bank is the fallback."""
    try:
        if llm.available() and not bank_only:
            if candidate is not None:
                # The merged call already produced this question:
                # rule checks only. A source-citing question on an
                # ungrounded turn is dropped for the bank (§101) —
                # the trace names that reason, not the shape.
                if (not grounded and _question_cites_sources(
                        candidate.get("question") or ""
                        if isinstance(candidate, dict) else "")):
                    trace.add("tutor_quiz_sources_dropped",
                              "the merged check question cited "
                              "sources the ungrounded explanation "
                              "never used; using the deterministic "
                              "bank instead")
                else:
                    question = _rule_check_check_question(
                        candidate, grounded)
                    if question is not None:
                        return {"topic": topic,
                                "questions": [question],
                                "bank": "llm", "grounded": grounded,
                                "source": note["key"]
                                if note is not None else None}
                    trace.add("tutor_quiz_candidate_dropped",
                              "the merged check question failed the "
                              "rule checks; using the deterministic "
                              "bank instead")
            else:
                # No merged candidate (template explanation): one
                # quiz call, rule-checked, no LLM verification.
                try:
                    quiz = _llm_quiz(topic, note, message=message,
                                     count=1, focus=focus)
                    first = (quiz.get("questions") or [None])[0]
                    if (not grounded and first is not None
                            and _question_cites_sources(
                                first.get("question") or "")):
                        trace.add("tutor_quiz_sources_dropped",
                                  "the generated check question cited "
                                  "sources the ungrounded explanation "
                                  "never used; using the deterministic "
                                  "bank instead")
                    else:
                        question = _rule_check_check_question(
                            first, grounded)
                        if question is not None:
                            return {"topic": quiz["topic"],
                                    "questions": [question],
                                    "bank": "llm",
                                    "grounded": quiz.get(
                                        "grounded", grounded),
                                    "source": quiz.get("source")}
                        trace.add("tutor_quiz_candidate_dropped",
                                  "the quiz question failed the rule "
                                  "checks; using the deterministic "
                                  "bank instead")
                except Exception as exc:  # noqa: BLE001 - bank below
                    trace.add("tutor_quiz_llm_failed",
                              f"tutor check-question LLM call failed "
                              f"({exc}); using the deterministic bank "
                              "instead")
        quiz = generate_quiz(topic, 1)
        if not grounded and quiz.get("questions") and \
                _question_cites_sources(
                    quiz["questions"][0].get("question") or ""):
            # Defence in depth: the bank is source-free by
            # construction, so this should never fire — but a
            # bank question citing sources must never reach an
            # ungrounded answer either.
            trace.add("tutor_quiz_bank_sources_dropped",
                      "even the deterministic bank question cited "
                      "sources; the explanation stands alone")
            return None
        return quiz
    except Exception as exc:  # noqa: BLE001 - explanation alone
        trace.add("tutor_quiz_failed",
                  f"no check question could be made ({exc}); the "
                  "explanation is returned on its own")
        return None


def _is_leftover_check_quiz(quiz: object, topic: str) -> bool:
    """§102 (Item 3): whether the active quiz is a check quiz
    from an earlier explanation that the student never answered
    and has now moved on from. A check quiz is tagged at
    creation (origin "check" on the session state — a real
    student-requested quiz carries no such tag, and an untagged
    quiz is NEVER retired, so the §97 protection of a real quiz
    is untouched). "Moved on" is a different canonical topic:
    a follow-up on the same topic keeps its check question,
    because the student may still answer it."""
    if not isinstance(quiz, dict) or quiz.get("origin") != "check":
        return False
    if quiz.get("current_index", 0) != 0 \
            or quiz.get("total_answered", 0) != 0:
        return False
    return canonical_topic(quiz.get("topic") or "") \
        != canonical_topic(topic or "")


def _gate_tokens(text: str) -> set[str]:
    """§106: content tokens for the evidence gate — _norm_tokens
    (diacritics/tatweel stripped, alef/teh/yeh unified, attached
    prefixes stripped, function words dropped) plus Arabic
    morphology stemming, applied to BOTH sides so spelling
    variants converge: a trailing "ات" plural ("متجهات" →
    "متجه", "احتمالات" → "احتمال") and trailing "ه"/"ي"
    endings ("ذاتيه" → "ذاتي" → "ذات", "تفاضليه" →
    "تفاضلي" → "تفاضل"). The folds run to a fixed point —
    a single pass does NOT converge ("الذاتية" → "ذاتي"
    while "الذاتي" → "ذات"), so the gate would refuse real
    evidence. With the fixed point, "زمكاني" also folds to
    "زمكان" — which is why the longest-token requirement in
    _search_evidence_supports is load-bearing, not decorative:
    the invented term still fails on "فلورنتيك"."""
    out = set()
    for tok in _norm_tokens(text or ""):
        # Stem to a fixed point: strip a plural "ات", then a
        # trailing "ه"/"ي" ending, and repeat — each strip can
        # expose the next ("متجهات" → "متجه" → "متج"). Both
        # sides stem the same way, so singular/plural and ة/ي
        # spellings converge instead of splitting apart.
        while True:
            if tok.endswith("ات") and len(tok) - 2 >= 3:
                tok = tok[:-2]
            elif len(tok) >= 4 and tok[-1] in ("ه", "ي"):
                tok = tok[:-1]
            else:
                break
        if len(tok) >= 2:
            out.add(tok)
    return out


def _search_evidence_supports(topic: str, results: list,
                              fetched: str | None = None) -> bool:
    """§106: does the retrieved evidence actually evidence the
    queried concept? Evidence-based, never a word list: the
    topic's content tokens (see _gate_tokens) are checked
    against the tokens of the results' titles, snippets and
    page content (+ the fetched top-result text). Supported iff
    at least half the topic tokens appear AND the longest topic
    token appears (ties: lexicographically first of the longest
    — deterministic). An exact-phrase hit is a fast path. An
    empty topic has nothing to check and passes. Used ONLY by
    the forced-search tutor branch in _node_explain, before
    the results become a grounding note. Request modifiers and
    intent scaffolding (_SUBJECT_SCAFFOLD — "باختصار" and friends)
    are dropped from the topic tokens first: the routed topic can
    carry a trailing modifier, and the evidence must never have to
    contain it."""
    tokens = sorted(
        t for t in _gate_tokens(topic or "")
        if t not in _SUBJECT_SCAFFOLD)
    if not tokens:
        return True
    # §106 (coordinator): cross-language evidence cannot be
    # judged by token overlap, so the gate fails OPEN on it.
    # An Arabic topic whose results come back entirely in
    # English (the normal search case — the §101 fixtures'
    # DL_RESULTS are English, and live search returns English
    # sources for Arabic questions all the time) shares no
    # script with the evidence, so the gate cannot tell
    # relevance from irrelevance and must pass, as before the
    # gate existed. The gate fires only when topic and evidence
    # share a script and the tokens don't support the topic
    # (the invented-term cases). A cross-language invented
    # term is therefore NOT caught by this gate — that needs
    # translation-aware matching, not token overlap.
    _ev_text = " ".join(
        f"{r.get('title', '')} {r.get('snippet', '')} "
        f"{r.get('content', '')}" for r in (results or []))
    if fetched:
        _ev_text += " " + fetched
    _topic_ar = bool(re.search(r"[\u0621-\u064A]", topic or ""))
    _topic_lat = bool(re.search(r"[A-Za-z]", topic or ""))
    if _topic_ar and not re.search(r"[\u0621-\u064A]", _ev_text):
        return True
    if _topic_lat and not _topic_ar \
            and not re.search(r"[A-Za-z]", _ev_text):
        return True
    if _norm_text(topic or "") and _norm_text(topic or "") in \
            _norm_text(" ".join(
                f"{r.get('title', '')} {r.get('snippet', '')} "
                f"{r.get('content', '')}" for r in (results or []))):
        return True
    evidence = set()
    for r in (results or []):
        evidence |= _gate_tokens(
            f"{r.get('title', '')} {r.get('snippet', '')} "
            f"{r.get('content', '')}")
    if fetched:
        evidence |= _gate_tokens(fetched)
    longest = max(tokens, key=lambda t: (len(t), t))
    matched = sum(1 for t in tokens if t in evidence)
    return 2 * matched >= len(tokens) and longest in evidence


def _tutor_search_no_results_reply(topic: str, message: str,
                                   irrelevant: bool = False) -> str:
    """§102 (Item 4): the honest answer when a forced tutor
    search found nothing and no note grounds the turn — an
    explicit admission in the message's language, never the
    generic template (which pretends the concept was explained)
    and never a model-memory explanation of a concept the
    search could not find. The subject is the topic as asked;
    a trailing "باختصار" is a request modifier, not part of
    the subject, so it is trimmed from the display name."""
    ar = is_arabic(message or topic)
    subject = re.sub(r"\s+باختصار\s*$", "",
                     (topic or "").strip()) \
        or ("هذا الموضوع" if ar else "this topic")
    if ar:
        if irrelevant:
            return (f"بحثت على الويب عن «{subject}» ووجدت نتائج، "
                    f"لكنها لا تتحدث عن «{subject}» تحديدًا — يبدو "
                    "أن هذا المفهوم غير موجود بهذا الاسم، أو أن "
                    "الاسم مكتوب بشكل مختلف. جرّب إعادة كتابة "
                    "الاسم، أو اسأل عن موضوع قريب منه.")
        return (f"بحثت على الويب عن «{subject}» ولم أجد أي نتائج — "
                "يبدو أن هذا المفهوم غير موجود بهذا الاسم، أو أن "
                "الاسم مكتوب بشكل مختلف. جرّب إعادة كتابة الاسم، "
                "أو اسأل عن موضوع قريب منه.")
    if irrelevant:
        return (f"I searched the web for “{subject}” and found "
                f"results, but none of them is about “{subject}” "
                "specifically — this concept may not exist under "
                "that name, or the spelling may differ. Try "
                "another spelling, or ask about a related topic.")
    return (f"I searched the web for “{subject}” and found no "
            "results — this concept may not exist under that "
            "name, or the spelling may differ. Try another "
            "spelling, or ask about a related topic.")


def _learn_path_teach_stage(state: dict, trace: "_Trace",
                            lp: dict, clean: str, ar: bool,
                            roadmap_header: bool = False) -> dict:
    """§103: teach lp["current"] through _node_explain — the
    stage gets the same grounding, DeepThink, check question
    and grading as any explanation — and wrap the reply with
    the roadmap header (fresh paths) or the progress line
    (continuations) plus the footer. The stage is taught by a
    synthesized message ("اشرح لي {stage} باختصار"), so the
    explain node's language and search use the stage; the
    graph state keeps the user's real message."""
    stages = lp["stages"]
    current = lp["current"]
    stage = stages[current]["name"]
    # §106: the stage is taught as part of its parent topic, not
    # standalone — the parent rides in the message (so the stage
    # search is about the stage IN this topic), in the state
    # (so the explain prompt names it), and the explain node
    # keeps the stage as the topic it grades and quizzes on.
    parent = lp["topic"]
    stage_message = (f"اشرح لي {stage} في {parent} باختصار" if ar else
                     f"Explain {stage} in {parent} briefly")
    stage_state = dict(state)
    stage_state["topic"] = stage
    stage_state["message"] = stage_message
    stage_state["learn_path_topic"] = parent
    exp_updates = _node_explain(stage_state)
    # The explain trace rides on the reply; the path steps go
    # first, then the explain steps, renumbered.
    steps = list(trace.steps) + list(exp_updates.get("trace") or [])
    renumbered = [{"step": i + 1, "action": s.get("action"),
                   "reason": s.get("reason")}
                  for i, s in enumerate(steps)]
    resources = _resources_for_topic(lp["topic"])
    if roadmap_header:
        head = _format_learn_path_roadmap(
            lp["topic"], stages, ar, resources)
        head += ("\n\n—\n"
                 + _learn_path_progress_line(current, len(stages), ar))
    else:
        head = _learn_path_progress_line(current, len(stages), ar)
    reply = (head + "\n\n" + (exp_updates.get("reply") or "")
             + "\n\n—\n" + _learn_path_footer(stages, current, ar))
    updates = dict(exp_updates)
    updates["tool"] = "learn_path"
    updates["mode"] = exp_updates.get("mode", "llm")
    updates["reply"] = reply
    updates["trace"] = renumbered
    updates["learn_path"] = lp
    updates["last_topic"] = canonical_topic(lp["topic"])
    updates.setdefault("data", {})
    updates["data"]["learn_path"] = {
        "topic": lp["topic"],
        "stages": [s["name"] for s in stages],
        "current": current, "total": len(stages)}
    return updates


def _learn_path_continue(state: dict, trace: "_Trace", lp: dict,
                         clean: str, ar: bool) -> dict:
    """§103: "كمل" on an active path. The stage's check
    question gates the next stage — while it is unanswered the
    student gets a nudge to answer it first, and the path does
    not advance. Answering, then "كمل", teaches the next
    stage; after the last stage it wraps up with concrete
    capabilities, never a mastery claim. The gate is
    answering, not correctness: the grader's feedback carries
    the correction, and the student is not blocked on one
    wrong answer."""
    stages = lp["stages"]
    current = lp["current"]
    if _quiz_active(state):
        quiz = state.get("current_quiz") or {}
        questions = quiz.get("questions") or []
        if questions:
            trace.add("learn_path_check_pending",
                      "a check question is still unanswered, so "
                      "the next stage waits for its answer")
            if ar:
                reply = ("قبل ما نكمل: جاوب على سؤال الدرس ده "
                         "الأول — هو اللي بيفتح الدرس الجاي.\n\n"
                         + _format_question(questions[0], 1))
            else:
                reply = ("Before we continue: answer this "
                         "lesson's check question first — it "
                         "unlocks the next lesson.\n\n"
                         + _format_question(questions[0], 1))
            return {"tool": "learn_path",
                    "mode": "rule-based-fallback",
                    "data": {"learn_path": {
                        "topic": lp["topic"],
                        "stages": [s["name"] for s in stages],
                        "current": current, "total": len(stages)}},
                    "reply": reply, "trace": trace.steps,
                    "learn_path": lp,
                    "last_topic": canonical_topic(lp["topic"])}
    nxt = current + 1
    if nxt >= len(stages):
        goals = [s.get("goal") for s in stages if s.get("goal")]
        trace.add("learn_path_done",
                  f"path on '{lp['topic']}' finished after "
                  f"{len(stages)} stages")
        if ar:
            lines = [f"خلصت مسار {lp['topic']} — دلوقتي تقدر:"]
            lines += [f"- {g}" for g in goals]
            lines.append("لو عايز تراجع أي مرحلة، قولي اسمها، أو "
                         "اطلب مسار جديد.")
        else:
            lines = [f"Finished the {lp['topic']} path — you can "
                     "now:"]
            lines += [f"- {g}" for g in goals]
            lines.append("To review a stage, name it, or ask for "
                         "a new path.")
        return {"tool": "learn_path",
                "mode": "rule-based-fallback",
                "data": {"learn_path": {
                    "topic": lp["topic"],
                    "stages": [s["name"] for s in stages],
                    "current": current, "total": len(stages)}},
                "reply": "\n".join(lines), "trace": trace.steps,
                "learn_path": None,
                "last_topic": canonical_topic(lp["topic"])}
    return _learn_path_teach_stage(state, trace,
                                   dict(lp, current=nxt), clean, ar)


def _node_learn_path(state: dict) -> dict:
    """§103: the zero-to-hero tutor — a staged path, not one
    flat explanation. A fresh request builds the roadmap (one
    LLM call) and teaches stage 1 through _node_explain, so a
    stage gets the same grounding, DeepThink, check question
    and grading as any explanation. A continuation ("كمل")
    teaches the next stage the same way. The path state
    (topic, stages, current) persists in the session, so the
    path survives a cold start; the check question gates the
    next stage — a continuation while it is unanswered gets a
    nudge to answer it first. When the last stage is done, a
    final "كمل" wraps up with what the student can now do —
    concrete capabilities, never a mastery claim."""
    trace = _new_trace(state)
    _emit_progress("plan")
    topic = state.get("topic") or ""
    clean = state["message"]
    ar = is_arabic(clean or topic)
    lp = dict(state.get("learn_path") or {})
    stages = lp.get("stages") or []
    # A continuation of an active path on the same topic.
    if stages and _is_learn_path_continuation(
            clean, bool(stages)):
        return _learn_path_continue(state, trace, lp, clean, ar)
    # A fresh path (or a restart on a new topic): the roadmap.
    if llm.available():
        try:
            roadmap = _llm_learn_path_roadmap(topic, clean)
            stages = roadmap["stages"]
            trace.add("learn_path_roadmap",
                      f"roadmap built: {len(stages)} stages for "
                      f"'{topic}'")
        except Exception as exc:  # noqa: BLE001 - single stage
            stages = [{"name": topic, "goal": ""}]
            trace.add("learn_path_roadmap_failed",
                      f"roadmap call failed ({exc}); teaching the "
                      "topic as one stage instead")
    else:
        stages = [{"name": topic, "goal": ""}]
        trace.add("learn_path_roadmap_skipped",
                  "no LLM key, so the path is the topic itself "
                  "as one stage")
    lp = {"topic": topic, "stages": stages, "current": 0}
    return _learn_path_teach_stage(state, trace, lp, clean, ar,
                                   roadmap_header=True)


def _node_explain(state: dict) -> dict:
    trace = _new_trace(state)
    topic = state.get("topic") or ""
    clean = state["message"]
    force_error = state.get("force_error", False)
    try:
        trace.add("explain_topic",
                  f"router selected explain_topic for topic '{topic}'")
        _emit_progress("explain")
        mode = "rule-based-fallback"
        # Grounding: the session's uploaded document first, then
        # the source note (see _retrieve_grounding). The LLM
        # explanation is generated FROM the note when one
        # exists; otherwise it is ungrounded (labelled honestly).
        # The note is only used on the LLM path — the fallback
        # template has its own (consistent) facts, so the trace
        # must not claim the template came from the note.
        # §100 (Item 4, user request 2026-12-07): Search forced
        # in tutor mode grounds the explanation in WEB results
        # instead of the document/note. The web note reuses the
        # _llm_explain note contract (prompt + verification both
        # run against it), so the answer is grounded in the
        # search results with their sources, not in model memory.
        # A failed or empty search falls back to the normal note
        # path — an ungrounded explanation beats no answer.
        web_note = None
        web_search = None
        # §102 (Item 4): whether the forced search failed — an
        # empty or failed search with no grounding note is an
        # honest "no results" admission below, not the generic
        # template and not a model-memory guess about a concept
        # the search could not find. A note-grounded turn is
        # different: the search failing there still leaves a
        # real note to explain from.
        search_failed = False
        search_irrelevant = False
        if state.get("force_search") and state.get("chat_mode") == "tutor":
            try:
                fb = _cached_fallback_search(clean)
                if fb.get("provider") is not None and fb.get("results"):
                    # §106: non-empty is not the same as relevant
                    # — the providers return loosely-related
                    # results for almost anything, and an invented
                    # concept must not be grounded in passages
                    # about a different thing. The gate checks the
                    # queried concept against the passages; a
                    # failure is treated exactly like an empty
                    # search (the §102 admission below), never
                    # like grounding.
                    if _search_evidence_supports(
                            topic, fb["results"]):
                        web_note = {"key": "web search",
                                    "text": format_results(
                                        fb["results"]),
                                    "doc_id": ""}
                        web_search = {
                            "used": True, "query": clean,
                            "provider": fb["provider"],
                            "sources": [{"title": r["title"],
                                         "link": r["link"]}
                                        for r in fb["results"]]}
                        trace.add("tutor_search_used",
                                  f"{len(fb['results'])} web results "
                                  f"from {fb['provider']} ground this "
                                  "explanation")
                    else:
                        search_failed = True
                        search_irrelevant = True
                        trace.add("tutor_search_irrelevant",
                                  f"forced web search returned "
                                  f"{len(fb['results'])} results, but "
                                  "none of them evidences "
                                  f"'{topic}'; treating the search "
                                  "as failed")
                else:
                    search_failed = True
                    trace.add("tutor_search_empty",
                              "forced web search returned no results; "
                              "falling back to the normal grounding")
            except Exception as exc:  # noqa: BLE001 - fall back to the note
                search_failed = True
                trace.add("tutor_search_failed",
                          f"forced web search failed ({exc}); falling "
                          "back to the normal grounding")
        note = web_note if web_note is not None \
            else _retrieve_grounding(state, topic)
        # §102 (Item 4): a forced search that found nothing,
        # with no document or curated note to fall back on —
        # there is nothing honest to explain from, so the turn
        # answers with the admission, not with the LLM and not
        # with the template (the generation block below is
        # skipped for it).
        no_results = search_failed and note is None
        if no_results:
            trace.add("tutor_search_no_results",
                      "forced web search found nothing relevant and "
                      "no source note grounds this topic, so the "
                      "reply admits that instead of explaining from "
                      "memory")
            exp = {"topic": topic,
                   "definition": _tutor_search_no_results_reply(
                       topic, clean,
                       irrelevant=search_irrelevant),
                   "key_points": [], "example": "",
                   "common_mistake": "", "grounded": False,
                   "source": None, "verified": False}
            mode = "search-no-results"
        # Cache key: the canonical topic plus the note it was
        # grounded in (the note is derived from the topic, but the
        # key makes the grounding explicit) plus the document id,
        # so a re-uploaded file with the same name never serves a
        # stale explanation from another document — plus the
        # REPLY language (§96 P1-7): the same topic asked in
        # Arabic and in English gets two different explanations,
        # and the cache must never serve the Arabic one to an
        # English question (or the reverse). The language is the
        # one _llm_explain uses for the reply (the message's
        # language when a note exists, the topic's otherwise).
        cache_lang = ("ar" if is_arabic(clean or topic) else "en"
                      if note is not None else
                      "ar" if is_arabic(topic) else "en")
        cache_key = (canonical_topic(topic),
                     note["key"] if note is not None else "",
                     note.get("doc_id", "") if note is not None else "",
                     cache_lang)
        # §101: DeepThink in the tutor (user request 2026-12-07 —
        # DeepThink works in tutor and writing normally, reversing
        # §100). Same gate as _node_free: the mode must allow it
        # (modes.deepthink_allowed) and the effort must not be
        # "low" — low is the plain path, no reasoning model ever
        # runs for it. thinking / deepthink_status are surfaced
        # on the reply like _node_free does, so the client can
        # show real DeepThink behaviour, not just the button.
        deepthink_requested = bool(state.get("deepthink")) and \
            deepthink_allowed(state.get("chat_mode"))
        effort = _normalize_deepthink_effort(
            state.get("deepthink_effort"))
        deepthink = deepthink_requested and effort != "low"
        thinking: str | None = None
        deepthink_status: str | None = None
        # §102 (Item 4): the no-results turn never generates —
        # its admission is already in `exp` above.
        if llm.available() and not no_results:
            trace.add("llm_enrich",
                      "LLM key is present, so I try one LLM call "
                      "for the explanation content")
            if note is not None:
                trace.add("llm_grounded",
                          f"a source note exists for '{note['key']}', "
                          "so the explanation is generated from it, "
                          "not from the model's memory")
            else:
                trace.add("llm_ungrounded",
                          "no source note exists for this topic, so "
                          "the explanation comes from the model's "
                          "memory and is not verified")
            # A verified explanation for this topic is cached: a
            # repeat costs no LLM call at all. Web-grounded
            # explanations are never cached: the search results
            # are live, and a cached answer would serve stale
            # web facts. A DeepThink explanation is never cached
            # either: the thinking is per-turn, and a cached
            # answer would surface a DeepThink reply with no
            # thinking behind it.
            cached = _EXPLAIN_CACHE.get(cache_key) \
                if note is not None and web_note is None \
                and not deepthink else None
            if cached is not None:
                exp = dict(cached)
                exp["key_points"] = list(cached["key_points"])
                mode = "llm"
                trace.add("llm_explain_cached",
                          "this topic was explained and verified "
                          "before, so the cached explanation is "
                          "reused with no LLM call")
            else:
                try:
                    # §perf (plan §3.5a): ONE call for the
                    # explanation AND the check question
                    # (with_check) — the old turn spent 4
                    # sequential _llm_json calls (explain,
                    # verify, quiz, verify-quiz) plus up to ~7 s
                    # of throttle wait between each; this turn
                    # spends 1 (2 only when the merged call
                    # fails and the template needs a quiz call).
                    exp = _llm_explain(topic, note, message=clean,
                                       reasoning=deepthink,
                                       with_check=True,
                                       context_topic=state.get(
                                           "learn_path_topic"))
                    mode = "llm"
                    thinking = exp.get("thinking")
                    deepthink_status = exp.get("deepthink_status")
                    if deepthink:
                        trace.add(
                            "deepthink_reasoning"
                            if deepthink_status == "ok"
                            else "deepthink_fallback",
                            "tutor explanation generated through the "
                            "reasoning model"
                            if deepthink_status == "ok" else
                            "reasoning model did not yield a DeepThink "
                            f"answer ({deepthink_status})")
                except Exception as exc:  # noqa: BLE001 - retry inside, then fallback
                    # §106: the cause used to be swallowed here, so a
                    # live reasoning failure left no attributable
                    # evidence — only the user-facing note. The
                    # RuntimeError already names it (truncation is a
                    # JSON error, starvation is _TurnTimeoutError).
                    trace.add("llm_fallback",
                              f"LLM call failed ({exc}) after one "
                              "retry; using the deterministic "
                              "explanation template instead")
                    exp = _call_tool_with_retry(
                        trace, "explain_topic",
                        lambda: explain_topic(topic), force_error)
                    exp = dict(exp, grounded=False, source=None,
                               verified=False, dropped=0)
                    if deepthink:
                        # The reasoning path produced nothing
                        # usable at all — the template is not a
                        # DeepThink answer, and the reply says so
                        # below (the _node_free honesty note).
                        deepthink_status = "reasoning_failed"
                else:
                    if note is not None:
                        # §perf (plan §3.5a): the LLM verification
                        # pass is gone — the merged call is already
                        # one call, and a second LLM call to check
                        # it would give back the ~7 s throttle wait
                        # the merge saves. Rule checks only
                        # (_rule_check_explanation): the core parts
                        # must be present and non-empty, and the
                        # text must not repeat the generic
                        # template. A rule failure raises the same
                        # _CoreDroppedError the LLM verdict used
                        # to raise, so the handling below is
                        # unchanged (§101: a web/doc-grounded
                        # explanation is kept grounded but
                        # unverified; a curated-note one falls
                        # back to the template). Honest limit: a
                        # fluent but off-note sentence now passes
                        # — the rules cannot check grounding.
                        try:
                            _rule_check_explanation(exp)
                            exp = dict(exp, verified=True, dropped=0)
                            trace.add(
                                "rule_verify_explain",
                                "rule check passed on the explanation: "
                                "definition, key points, example and "
                                "common mistake present, no template "
                                "phrases")
                            # Web-grounded explanations are never
                            # cached (live results go stale), and
                            # neither are DeepThink ones (the
                            # thinking is per-turn).
                            if web_note is None and not deepthink:
                                if len(_EXPLAIN_CACHE) >= _EXPLAIN_CACHE_MAX:
                                    _EXPLAIN_CACHE.pop(next(iter(_EXPLAIN_CACHE)))
                                _EXPLAIN_CACHE[cache_key] = dict(
                                    exp, key_points=list(exp["key_points"]))
                        except _CoreDroppedError as exc:
                            if note.get("doc_id"):
                                # The explanation was generated FROM
                                # the document, and the template
                                # knows nothing about it — keeping
                                # the generated explanation
                                # unverified (grounded, not
                                # verified) beats answering about a
                                # document with a generic template.
                                trace.add(
                                    "rule_verify_dropped_core_doc",
                                    "rule check dropped a core part "
                                    f"of the explanation ({exc}); the "
                                    "document-grounded explanation is "
                                    "kept unverified instead of the "
                                    "template, which says nothing "
                                    "about the document")
                                exp = dict(exp, verified=False, dropped=0)
                            elif web_note is not None:
                                # §101 (live 2026-12-07): the same
                                # rule as the document branch, for
                                # the web note — the explanation was
                                # generated FROM the search results,
                                # and the template knows nothing
                                # about them. Dropping to the
                                # template here was the live tutor+
                                # search failure: a generic
                                # ungrounded answer wearing no badge
                                # and no sources, although a search
                                # had run and grounded the draft.
                                # The kept explanation is grounded
                                # but NOT verified (verified=False),
                                # and the search evidence still
                                # rides on the reply below.
                                trace.add(
                                    "rule_verify_dropped_core_web",
                                    "rule check dropped a core part "
                                    f"of the explanation ({exc}); the "
                                    "web-grounded explanation is kept "
                                    "unverified instead of the "
                                    "template, which says nothing "
                                    "about the searched topic")
                                exp = dict(exp, verified=False, dropped=0)
                            else:
                                trace.add(
                                    "rule_verify_dropped_core",
                                    "rule check dropped a core part of "
                                    f"the explanation ({exc}); using the "
                                    "deterministic template instead")
                                exp = _call_tool_with_retry(
                                    trace, "explain_topic",
                                    lambda: explain_topic(topic), force_error)
                                exp = dict(exp, grounded=False, source=None,
                                           verified=False, dropped=0)
                                mode = "rule-based-fallback"
                        except Exception as exc:  # noqa: BLE001 - keep unverified
                            # Defensive only: the rule check raises
                            # nothing but _CoreDroppedError by
                            # design — an unexpected failure here
                            # must still not take the explanation
                            # away.
                            trace.add(
                                "rule_verify_failed",
                                f"explanation rule check failed ({exc}); "
                                "keeping the generated explanation "
                                "unverified")
                            exp = dict(exp, verified=False, dropped=0)
                    else:
                        exp = dict(exp, verified=False, dropped=0)
        elif not no_results:
            exp = _call_tool_with_retry(
                trace, "explain_topic",
                lambda: explain_topic(topic), force_error)
            exp = dict(exp, grounded=False, source=None,
                       verified=False, dropped=0)
            if deepthink:
                # No LLM key at all — the reasoning model could
                # not run either; the template is not a DeepThink
                # answer (honesty note below).
                deepthink_status = "reasoning_failed"
        # §91: a tutor must actually tutor — teach a small piece,
        # then ask exactly ONE question, and START a quiz in the
        # persisted state, so the follow-up answer is graded
        # instead of "no active quiz". The question rides in the
        # reply (one _format_question block) and in current_quiz
        # (the same shape _node_quiz stores), which
        # _persist_tutor_state saves to Supabase after the turn —
        # so the quiz survives a cold start exactly like a quiz
        # the student asked for. When no question could be made,
        # the explanation stands alone (trace says why).
        # §101: DeepThink honesty — the _node_free rule, for the
        # tutor: when DeepThink was requested but the reasoning
        # model never answered, or answered with no usable
        # thinking, the reply above is a default-model answer
        # after a long wait (or the template). Say so in the
        # reply itself, not silently.
        # §102 (Item 4): the no-results admission is the reply
        # itself — it must never pass through _format_explanation,
        # whose empty key-points/example sections would dress it
        # up as an explanation.
        reply = exp["definition"] if no_results \
            else _format_explanation(exp)
        if deepthink and deepthink_status in ("reasoning_failed",
                                              "no_thinking"):
            ar = is_arabic(clean)
            if deepthink_status == "reasoning_failed":
                dt_note = ("ملاحظة: التفكير العميق لم يعمل هذه المرة — "
                           "نموذج الاستدلال لم يرد، فهذه إجابة عادية "
                           "وليست إجابة تفكير عميق." if ar else
                           "Note: DeepThink did not run this time — the "
                           "reasoning model did not answer, so this is a "
                           "standard answer, not a DeepThink answer.")
            else:
                dt_note = ("ملاحظة: التفكير العميق لم يعمل هذه المرة — "
                           "نموذج الاستدلال رد دون أي تفكير، فهذه إجابة "
                           "عادية وليست إجابة تفكير عميق." if ar else
                           "Note: DeepThink did not run this time — the "
                           "reasoning model answered without any thinking, "
                           "so this is a standard answer, not a DeepThink "
                           "answer.")
            reply = reply.rstrip() + "\n\n— " + dt_note
            trace.add("deepthink_failed",
                      f"DeepThink requested but {deepthink_status}; "
                      "the reply says so honestly")
        updates: dict = {
            "tool": "explain_topic",
            "mode": mode,
            "last_topic": canonical_topic(topic),
            "last_tool": "explain_topic",
            "data": {"explanation": exp},
            "reply": reply,
            # Thinking trace: only DeepThink surfaces it (the
            # _node_free shape, so the client badges it the
            # same way); effort is the level actually used for
            # this message, None when DeepThink was not
            # requested for it. §102: only when DeepThink
            # actually ran OK — a failed attempt shows the
            # honesty note and NO thinking block.
            "thinking": thinking if deepthink
                and deepthink_status == "ok" else None,
            "deepthink_effort":
                effort if deepthink_requested else None,
            "deepthink_status": deepthink_status,
            "deepthink_verified": False,
            "trace": trace.steps,
        }
        # §97 (3d, live): a free question mid-quiz ("what is the
        # capital of France?" at fractions Q2, score 1/10) used
        # to append a fresh 1-question check quiz on the free
        # topic and OVERWRITE current_quiz — the fractions quiz
        # was lost, never resumed, and the next answer graded
        # the Paris quiz instead. A check question is only added
        # when NO quiz is active: while one runs, the
        # explanation stands alone and the active quiz survives
        # the turn untouched (the next answer still grades it,
        # at its own index and score).
        # §102 (Item 3): a leftover check quiz blocks every
        # later check question — after check 1 the 1-question
        # quiz sits active in the persisted state, so turns 2
        # and 3 hit "tutor_check_question_skipped" forever. A
        # NEW explain turn on a DIFFERENT topic means the
        # student moved on without answering the old check
        # question: retire it (traced) and ask a fresh one for
        # the new explanation. A real student-requested quiz is
        # never retired — only an origin-"check" quiz is — and
        # a same-topic follow-up keeps its check question, so
        # the student can still answer it.
        retired_check = False
        if state.get("chat_mode") == "tutor" \
                and _quiz_active(state) \
                and _is_leftover_check_quiz(
                    state.get("current_quiz"), topic):
            retired_check = True
            updates["current_quiz"] = None
            trace.add("tutor_check_question_retired",
                      "the active quiz is a leftover check quiz "
                      "from an earlier explanation on a different "
                      "topic, never answered, so it is retired "
                      "and a fresh check question is asked")
        if state.get("chat_mode") == "tutor" \
                and (not _quiz_active(state) or retired_check):
            # §101: the check question may only reference sources
            # the answer actually used — an ungrounded explanation
            # (template / model memory) used none, so it gets no
            # source note at all, and _tutor_check_question drops
            # any question that still cites sources.
            # §102 (Item 4): the no-results admission gets a
            # bank-only question — the LLM would write a factual
            # question presupposing the invented concept exists.
            # §103: the check question tests the idea just
            # taught — the explanation's definition is the
            # focus, so the question is about the concept,
            # not about a list the explanation happened to
            # mention.
            # §perf: the question the merged call already
            # produced rides along as the candidate — rule
            # checks only, no second LLM call. (focus still
            # rides for the template fallback inside, where
            # no candidate exists.)
            quiz = _tutor_check_question(
                topic, note if exp.get("grounded") else None,
                clean, trace, grounded=bool(exp.get("grounded")),
                bank_only=no_results,
                focus=(exp.get("definition") or "")[:300],
                candidate=exp.get("check_question"))
            if quiz is not None and quiz.get("questions"):
                quiz_state = {"topic": quiz["topic"],
                              "questions": quiz["questions"],
                              "current_index": 0, "score": 0,
                              "total_answered": 0,
                              # §102 (Item 3): the origin tag
                              # that lets a later explain turn
                              # tell this check quiz apart from a
                              # real student-requested quiz.
                              "origin": "check"}
                quiz_for_client = dict(quiz)
                quiz_for_client["questions"] = quiz["questions"][:1]
                quiz_for_client["total_questions"] = 1
                updates["current_quiz"] = quiz_state
                updates["data"] = {"explanation": exp,
                                   "quiz": quiz_for_client}
                updates["reply"] = (
                    reply + "\n\n"
                    + _format_question(quiz["questions"][0], 1))
                trace.add("tutor_check_question",
                          "the explanation ends with one check "
                          "question, and a 1-question quiz is now "
                          "active in the session state")
        elif state.get("chat_mode") == "tutor":
            trace.add("tutor_check_question_skipped",
                      "a quiz is already active, so no check "
                      "question is added — the active quiz "
                      "survives this free answer")
        if web_search is not None and exp.get("grounded"):
            # The client renders web sources from
            # data.free_chat.search (the free node's shape) and
            # the grounded badge from the top-level grounding
            # (derived from data.explanation by the entry point)
            # — no client change needed for the tutor to show
            # them. Only attached when the explanation actually
            # stayed grounded: a verification failure that fell
            # back to the template must not wear the search
            # badge.
            updates["data"]["free_chat"] = {"search": web_search}
        return updates
    except ToolError as exc:
        return {"tool": "explain_topic", **_graceful_error(trace, exc)}


def _quiz_state_usable(quiz: object) -> bool:
    """Whether a persisted quiz state can be graded (§96 P2-3):
    a dict with a non-empty list of question dicts and a
    current_index inside it. A restored or resumed state that
    fails this — empty questions, a missing list, an index past
    the end (or negative) — is not a quiz at all: the grader
    must say "no active quiz" instead of indexing into it."""
    if not isinstance(quiz, dict):
        return False
    questions = quiz.get("questions")
    if not isinstance(questions, list) or not questions:
        return False
    if not all(isinstance(q, dict) for q in questions):
        return False
    idx = quiz.get("current_index", 0)
    return isinstance(idx, int) and not isinstance(idx, bool) \
        and 0 <= idx < len(questions)


def _no_active_quiz(trace: "_Trace", clean: str) -> dict:
    """The no-active-quiz reply (§94 wording, message language)
    — the safe answer whenever grading is asked for a quiz
    state that is not usable."""
    return {
        "tool": "evaluate_answer",
        # §94: the reply follows the message's language
        # (decision 85) — same wording as _node_unknown.
        "reply": ("مفيش اختبار شغال دلوقتي. اطلب اختبار "
                  "جديد — مثلاً: 'اختبرني في التمثيل الضوئي' "
                  "— وبعدها جاوب بحرف الإجابة.")
                 if is_arabic(clean) else
                 ("There is no active quiz right now. Ask me "
                  "for a quiz first, for example 'Quiz me on "
                  "photosynthesis', then answer its questions."),
        "data": {"evaluation": None},
        "trace": trace.steps,
    }


def _top_up_quiz(quiz: dict, topic: str, count: int,
                 trace: "_Trace") -> dict:
    """Top a verified quiz back up to the requested count (§96,
    F1, live): verification drops shrink a 10-question quiz to
    5 — the student asked for 10 and the header said 5. The
    top-up comes from the deterministic bank (the same padding
    the §91 bank uses), never from another LLM call, and never
    duplicates a question already in the quiz. A quiz already
    at the requested count is returned unchanged."""
    questions = list(quiz.get("questions") or [])
    if len(questions) >= count:
        return quiz
    seen = {q.get("question") for q in questions}
    bank = generate_quiz(topic, count)
    added = 0
    for q in bank.get("questions") or []:
        if len(questions) >= count:
            break
        if q.get("question") in seen:
            continue
        questions.append(dict(q))
        seen.add(q.get("question"))
        added += 1
    if added:
        trace.add("quiz_top_up",
                  "verification dropped questions below the "
                  f"requested {count}; topped up with {added} "
                  "deterministic bank question(s)")
    quiz = dict(quiz)
    quiz["questions"] = questions
    quiz["topped_up"] = added
    return quiz


def _node_quiz(state: dict) -> dict:
    trace = _new_trace(state)
    topic = state.get("topic") or ""
    clean = state["message"]
    force_error = state.get("force_error", False)
    # §88: how many questions the student asked for (default 10)
    # — "one question" used to generate 3 and the client showed
    # all 3. The generation (LLM or bank) makes exactly that
    # many, and the reply asks the first one.
    count = _requested_quiz_count(clean)
    try:
        trace.add("generate_quiz",
                  f"router selected generate_quiz for topic '{topic}'")
        _emit_progress("quiz")
        mode = "rule-based-fallback"
        # Grounding: the session's uploaded document first, then
        # the source note — see _retrieve_grounding.
        note = _retrieve_grounding(state, topic)
        if llm.available():
            trace.add("llm_enrich",
                      "LLM key is present, so I try one LLM call "
                      "for the quiz content")
            if note is not None:
                trace.add("llm_grounded",
                          f"a source note exists for '{note['key']}', "
                          "so the quiz is generated from it, not "
                          "from the model's memory")
            else:
                trace.add("llm_ungrounded",
                          "no source note exists for this topic, so "
                          "the quiz comes from the model's memory "
                          "and is not verified against a source")
            try:
                quiz = _llm_quiz(topic, note, message=clean, count=count)
                mode = "llm"
            except Exception:  # noqa: BLE001 - retry inside, then fallback
                trace.add("llm_fallback",
                          "LLM call failed or returned invalid JSON "
                          "after one retry; using the deterministic "
                          "question bank instead")
                quiz = _call_tool_with_retry(
                    trace, "generate_quiz",
                    lambda: generate_quiz(topic, count), force_error)
                quiz = dict(quiz, grounded=False, source=None)
            else:
                # Verify the generated quiz: one call in which the
                # LLM answers its own questions fresh (from the
                # same note when one exists). Dropped questions are
                # removed; if every question fails, the generation
                # is not trusted and the bank is used instead. If
                # the verification call itself fails, the generated
                # quiz is kept unverified (a verification outage
                # must not take the quiz away).
                try:
                    quiz = _verify_quiz(quiz, note)
                    trace.add(
                        "llm_verify",
                        f"LLM re-answered its {quiz['verified'] + quiz['dropped']} "
                        f"questions: {quiz['verified']} verified, "
                        f"{quiz['dropped']} dropped")
                    if not quiz["questions"]:
                        raise ValueError(
                            "all LLM quiz questions failed verification")
                except Exception as exc:  # noqa: BLE001 - verification failure
                    if quiz.get("questions"):
                        trace.add(
                            "llm_verify_failed",
                            f"quiz verification failed ({exc}); "
                            "keeping the generated quiz unverified")
                    else:
                        trace.add(
                            "llm_fallback",
                            "every generated question failed "
                            "verification; using the deterministic "
                            "question bank instead")
                        quiz = _call_tool_with_retry(
                            trace, "generate_quiz",
                            lambda: generate_quiz(topic, count), force_error)
                        quiz = dict(quiz, grounded=False, source=None)
                        mode = "rule-based-fallback"
        else:
            quiz = _call_tool_with_retry(
                trace, "generate_quiz",
                lambda: generate_quiz(topic, count), force_error)
            quiz = dict(quiz, grounded=False, source=None)
        # §96 (F1, live): verification drops shrink the quiz
        # below the requested count — top it back up from the
        # deterministic bank, so a 10-question request is a
        # 10-question quiz even when half the LLM questions
        # fail verification.
        quiz = _top_up_quiz(quiz, topic, count, trace)
        # §96 (P2-3): a generated quiz with no questions is not
        # a quiz — the reply below indexes questions[0], so an
        # empty list would crash the turn. Fail honestly instead.
        if not isinstance(quiz.get("questions"), list) \
                or not quiz["questions"]:
            raise ValueError("generated quiz has no questions")
        quiz_state = {"topic": quiz["topic"],
                      "questions": quiz["questions"],
                      "current_index": 0, "score": 0,
                      "total_answered": 0}
        # §88: the client renders data.quiz.questions, so it
        # carries ONLY the question being asked right now — the
        # full set used to ride along and the client showed all
        # 3 when the student asked for 1. total_questions says
        # how many the quiz holds; the state above keeps them
        # all for grading. §91: the header used to say just
        # "(3 أسئلة)" while only Question 1 was shown — the
        # student read it as "3 questions, 2 missing". The
        # header now names the question actually shown AND the
        # quiz's real size ("Question 1 of 3"), where the size
        # is the count AFTER verification drops and the §96
        # top-up (never the requested count), so the header
        # number always equals the number of questions the quiz
        # actually holds.
        total = len(quiz["questions"])
        quiz_for_client = dict(quiz)
        quiz_for_client["questions"] = quiz["questions"][:1]
        quiz_for_client["total_questions"] = total
        reply_count = (("سؤال واحد" if total == 1
                        else f"السؤال 1 من {total} أسئلة")
                       if is_arabic(quiz["questions"][0].get("question") or "")
                       else ("1 question" if total == 1
                             else f"Question 1 of {total} questions"))
        return {
            "tool": "generate_quiz",
            "mode": mode,
            "current_quiz": quiz_state,
            "last_topic": canonical_topic(topic),
            "last_tool": "generate_quiz",
            "data": {"quiz": quiz_for_client},
            "reply": ((f"إليك اختبارك في {quiz['topic']} "
                      f"({reply_count}):\n\n")
                      if is_arabic(quiz["questions"][0].get("question") or "")
                      else (f"Here is your quiz on {quiz['topic']} "
                            f"({reply_count}):\n\n"))
                      + _format_question(quiz["questions"][0], 1),
            "trace": trace.steps,
        }
    except Exception as exc:  # noqa: BLE001 - honest failure, no crash
        # §96 (P2-3): any failure in the quiz node — a bad tool
        # call, an empty generation, a corrupt state — is a
        # graceful error, never a 500.
        return {"tool": "generate_quiz", **_graceful_error(trace, exc)}


def _node_grade(state: dict) -> dict:
    trace = _new_trace(state)
    clean = state["message"]
    force_error = state.get("force_error", False)
    quiz = state.get("current_quiz")
    try:
        trace.add("evaluate_answer",
                  "a quiz is active and the message looks like an "
                  "answer, so I grade it against the current question")
        _emit_progress("grade")
        # §96 (P2-3): validate the quiz state FIRST — a missing
        # or empty question list, a non-dict question, or an
        # index outside the questions is not a quiz at all, and
        # grading it would index past the end (or into the wrong
        # question). Route it to the no-active-quiz message.
        if not _quiz_state_usable(quiz):
            return _no_active_quiz(trace, clean)
        # Letter/number answers go through the deterministic
        # grader. Anything else is a free-text answer: the LLM
        # grades it when a key is present; without one (or if
        # grading fails) the question is NOT consumed — the student
        # is asked for a letter instead of being marked wrong for
        # wording. A finished quiz goes through the tool, which
        # answers "already finished" instead of indexing past the
        # last question.
        if quiz.get("current_index", 0) >= len(quiz.get("questions", [])):
            result = _call_tool_with_retry(
                trace, "evaluate_answer",
                lambda: evaluate_answer(quiz, clean), force_error)
        elif _ANSWER_RE.search(clean):
            result = _call_tool_with_retry(
                trace, "evaluate_answer",
                lambda: evaluate_answer(quiz, clean), force_error)
        else:
            question = quiz["questions"][quiz.get("current_index", 0)]
            # §94: the free-text grading wrapper follows the
            # QUESTION's language (decision 85) — _llm_grade
            # already writes its feedback in that language, but
            # the "Correct!" / "The correct answer is" wrapper
            # around it was always English.
            ar = is_arabic(question["question"])
            graded = False
            if llm.available():
                trace.add("llm_grade",
                          "free-text answer: one LLM call "
                          "grades it against the correct option")
                try:
                    grade = _llm_grade(question, clean)
                    correct_idx = question["correct"]
                    if grade["correct"]:
                        feedback = (f"صحيح! {grade['feedback']} "
                                    f"{question['explanation']}" if ar
                                    else f"Correct! {grade['feedback']} "
                                    f"{question['explanation']}")
                    else:
                        feedback = (
                            f"{grade['feedback']} الإجابة الصحيحة هي "
                            f"{chr(97 + correct_idx).upper()}) "
                            f"{question['options'][correct_idx]}. "
                            f"{question['explanation']}"
                        ) if ar else (
                            f"{grade['feedback']} The correct "
                            f"answer is "
                            f"{chr(97 + correct_idx).upper()}) "
                            f"{question['options'][correct_idx]}. "
                            f"{question['explanation']}")
                    result = _finish_grading(
                        quiz, grade["correct"], feedback)
                    graded = True
                except Exception as exc:  # noqa: BLE001 - ask for a letter
                    trace.add("llm_grade_failed",
                              f"LLM grading failed ({exc}); "
                              "asking for a letter instead")
            if not graded:
                idx = quiz.get("current_index", 0)
                result = {
                    "finished": False,
                    "correct": None,
                    "feedback": (
                        "مقدرتش أصحح دي كإجابة — رد بحرف الإجابة "
                        "(a أو b أو c أو d) أو بنص الاختيار بالظبط."
                    ) if ar else (
                        "I could not grade that as an answer — "
                        "reply with the letter of your answer "
                        "(a, b, c or d), or the exact option "
                        "text."),
                    "score": quiz.get("score", 0),
                    "total": len(quiz.get("questions", [])),
                    "question_index": idx,
                    "next_question": question,
                }
        reply = result["feedback"]
        if result.get("next_question") is not None:
            reply += ("\n\n" + _format_question(
                result["next_question"],
                quiz.get("current_index", 0) + 1))
        elif result.get("summary"):
            reply += "\n\n" + result["summary"]
        return {
            "tool": "evaluate_answer",
            "last_tool": "evaluate_answer",
            "current_quiz": quiz,
            "data": {"evaluation": result,
                     "quiz": {"topic": quiz.get("topic"),
                              "score": quiz.get("score", 0),
                              "current_index": quiz.get("current_index", 0),
                              "total": len(quiz.get("questions", []))}},
            "reply": reply,
            "trace": trace.steps,
        }
    except Exception as exc:  # noqa: BLE001 - honest failure, no crash
        # §96 (P2-3): any failure in the grade node is a graceful
        # error, never a 500.
        return {"tool": "evaluate_answer", **_graceful_error(trace, exc)}


def _node_finalize(state: dict) -> dict:
    """Every branch converges here: append the turn to history
    (capped) and stamp the session, so the checkpointer saves it."""
    history = list(state.get("history") or [])
    history.append({"role": "user", "content": state["message"]})
    history.append({"role": "assistant",
                    "content": state.get("reply", "")})
    return {"history": history[-MAX_HISTORY:],
            "updated_at": time.time()}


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
    return builder.compile(checkpointer=_SAVER)


_GRAPH = _build_graph()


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
    trace_id = new_trace_id()
    raw = message or ""
    # §96 (P1-13): the test hook only fires when the env gate is
    # on — otherwise the token is just stripped text.
    force_error = _force_error_enabled() and FORCE_ERROR_TOKEN in raw
    clean = raw.replace(FORCE_ERROR_TOKEN, "").strip()
    chat_mode = normalize_mode(mode, free)
    # The tutor is the only mode that does NOT take the free
    # shortcut in the router: `free` is derived from the mode,
    # so a caller cannot ask for tutor + free at once.
    free = chat_mode != "tutor"
    # §96 (P2-12): the prompt-guard check lives HERE, before the
    # graph runs, so it covers every mode — the tutor and the
    # prompt modes never reached _node_free's own check. Same
    # fail-open semantics as _node_free: guard_score None
    # (unavailable, or its call failed) never blocks, and the
    # refusal is the same polite text with no mention of the
    # filter. _node_free keeps its own check for direct node
    # callers. A refused turn runs no node, writes no history
    # and persists nothing.
    guard = llm.guard_score(clean)
    if guard is not None and guard >= llm.PROMPT_GUARD_THRESHOLD:
        ar = is_arabic(clean)
        reply = ("عذراً، مش قادر أساعد في الطلب ده.") if ar else \
            ("Sorry, I can't help with that request.")
        # §96 (P2-12): the trace records the block, same action
        # and reason as _node_free's own check — a refused turn
        # is visible in the trace, not a silent empty one.
        return {
            "trace_id": trace_id,
            "session_id": session_id,
            "intent": "",
            "router": "keyword",
            "tool": "free_chat",
            "mode": "rule-based-fallback",
            "chat_mode": chat_mode,
            "scope": scope,
            "reply": reply,
            "message": reply,
            "thinking": None,
            "deepthink_effort": None,
            "deepthink_status": None,
            "deepthink_verified": False,
            "trace": [{"step": 1, "action": "prompt_guard_blocked",
                       "reason": (
                           f"prompt-guard score {guard:.3f} is at or "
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
               if chat_mode == "voice" else {}),
        }
    config = {"configurable": {"thread_id": session_id}}
    # §98 (F-03): the turn deadline, kept so the slip repair
    # below draws on the SAME 55 s window as the graph turn —
    # a fresh window there let a turn reach ~110 s, over the
    # function cap.
    turn_deadline: float | None = None

    with Timer("agent", trace_id):
        saved = _GRAPH.get_state(config).values or {}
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
        restored, restore_ok = \
            _restore_tutor_state_with_status(session_id)
        # §98 (F-05): the version breaks updated_at ties — the
        # persist writes the SAME updated_at to both stores, so
        # a same-turn restore would otherwise lose to the local
        # copy and the next persist would re-try the same version
        # and be refused as stale. A higher restored version
        # wins even when the timestamps tie.
        use_restored = (
            restored is not None
            and ((restored.get("updated_at") or 0)
                 > (saved.get("updated_at") or 0)
                 or (restored.get("_tutor_version") or 0)
                 > (saved.get("_tutor_version") or 0)))
        if not use_restored and saved and time.time() - (
                saved.get("updated_at") or 0) > SESSION_TTL_SECONDS:
            _SAVER.delete_thread(session_id)
            clear_session_doc(session_id)
            _delete_remote_tutor_state(session_id)
            saved = {}
        invoke_input = {
            "session_id": session_id,
            "message": clean,
            "force_error": force_error,
            "free": free,
            "chat_mode": chat_mode,
            "scope": scope,
            "context": context,
            "context_source": context_source,
            "memories": memories,
            "force_search": force_search,
            "deepthink": deepthink,
            "deepthink_effort": deepthink_effort,
            "use_documents": use_documents,
            "check_documents": check_documents,
            "simplify_level": simplify_level,
            # §97 (3a): the signed-in library user for this turn
            # (plain strings — a Principal is not
            # checkpoint-safe); None on an anonymous turn.
            # skip_slip_repair is reset fresh every turn; only
            # the library-meta node sets it True.
            "library_user_id": library_user_id,
            "library_token": library_token,
            "skip_slip_repair": False,
            # §perf: the entry prompt-guard outcome, shared
            # with _node_free so a free turn scores the message
            # once, not twice. `guard` is the score the entry
            # guard above already computed (None when the guard
            # was unavailable — fail open, same as before).
            "prompt_guard_score": guard,
            "prompt_guard_done": True,
            "thinking": None,
            "deepthink_status": None,
            "deepthink_verified": False,
            "trace_id": trace_id,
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
        if use_restored:
            invoke_input.update(restored)
        # §96 (P1-12): one per-turn deadline (55 s) for every
        # LLM JSON call in this turn — router, explain/plan/
        # quiz/grade, verify — so a slow early call cannot
        # leave a later one with no time (see _TURN_DEADLINE).
        # The token is reset in the finally: a leaked deadline
        # would poison later turns on this thread.
        # §98 (F-03): the value is kept in `turn_deadline` so
        # the slip repair below reuses this window instead of
        # starting a fresh 55 s one.
        turn_deadline = time.monotonic() + 55.0
        _deadline_token = _TURN_DEADLINE.set(turn_deadline)
        # §perf: the streaming callback rides the _ON_TOKEN
        # contextvar for the graph invoke only — never the
        # graph state (a callable there breaks the msgpack
        # checkpointer). Reset in the finally, like the
        # deadline: a leaked callback could fire on a later
        # turn.
        _on_token_token = _ON_TOKEN.set(on_token)
        _on_progress_token = _ON_PROGRESS.set(on_progress)
        try:
            final = _GRAPH.invoke(invoke_input, config)
        finally:
            _TURN_DEADLINE.reset(_deadline_token)
            _ON_TOKEN.reset(_on_token_token)
            _ON_PROGRESS.reset(_on_progress_token)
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
    if restore_ok and (chat_mode in ("tutor", "quiz")
                       or use_restored or bool(saved)):
        # §98 (N-14): the turn's verified user id binds the
        # saved row to that user — without it the 403 gate in
        # problem3_agent/app.py has nothing to check against.
        _persist_tutor_state(session_id, final, library_user_id)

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
    reply = _split_thinking(final.get("reply", "") or "")[0]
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
    if not final.get("deepthink_rewritten") and not final.get(
            "skip_slip_repair"):
        # §98 (F-03): the repair draws on the SAME turn
        # deadline as the graph turn above — NOT a fresh 55 s
        # window (the graph turn already spent its own, so a
        # fresh window let a turn reach ~110 s, over the
        # function cap). Past the deadline _llm_json raises
        # _TurnTimeoutError and _repair_foreign_slips keeps the
        # best text, so the reply is never lost to the budget.
        if turn_deadline is not None:
            _repair_token = _TURN_DEADLINE.set(turn_deadline)
            try:
                reply = _repair_foreign_slips(reply, clean)
            finally:
                _TURN_DEADLINE.reset(_repair_token)
        else:
            reply = _repair_foreign_slips(reply, clean)
    # §91: the summarize bound, applied once more at the single
    # place every reply leaves the agent — the repair above can
    # only shrink a reply, but a reply that never passed through
    # _node_free's enforcement still cannot leak a long summary.
    # Idempotent: a reply already within budget is unchanged.
    if chat_mode == "summarize":
        reply = _enforce_summary_length(
            reply, _summary_passage(clean, context))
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
    if chat_mode == "voice" and len(reply) > _VOICE_MAX_CHARS:
        excerpt, _trimmed = _voice_speakable_excerpt(
            reply, _VOICE_MAX_CHARS)
        if excerpt:
            reply = excerpt
            voice_truncated = bool(_trimmed)
    if chat_mode == "voice" and not voice_truncated:
        # The node may already have trimmed (its own
        # "voice_trimmed" trace step) before the reply reached
        # here — that is a truncation too. Best-effort: the
        # trace caps at MAX_STEPS, so a dropped step is missed.
        voice_truncated = any(
            isinstance(step, dict)
            and step.get("action") == "voice_trimmed"
            for step in (final.get("trace") or []))
    voice_speakable_chars = None
    if chat_mode == "voice":
        voice_speakable_chars = len(
            _voice_speakable_excerpt(reply, _VOICE_MAX_CHARS)[0])
    data = final.get("data", {}) or {}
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
    if chat_mode in _TOOL_KIND_MODES:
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
    if (isinstance(scope, dict)
            and (scope.get("type") or "").strip().lower()
            == "notebook"
            and (scope.get("notebook_id") or "").strip()
            and library_user_id and reply.strip()):
        try:
            from problem1_rag.app import _notebook_histories
            key = (library_user_id,
                   (scope.get("notebook_id") or "").strip())
            entries = _notebook_histories.setdefault(key, [])
            entries.append({"question": clean, "answer": reply})
            del entries[:-10]
        except Exception:  # noqa: BLE001 - history share is best-effort
            pass
    # §98 (C2): the Groq TPD estimate for this turn (chars/4
    # of the message + reply) — model answers only, never
    # rule-based fallbacks.
    if final.get("mode") in ("llm", "free"):
        try:
            from problem1_rag.quota_state import (
                record_llm_tokens_estimate)
            record_llm_tokens_estimate(len(clean), len(reply))
        except Exception:  # noqa: BLE001 - accounting never breaks chat
            pass

    return {
        "trace_id": trace_id,
        "session_id": session_id,
        "intent": final.get("intent", ""),
        "router": final.get("router", "keyword"),
        "tool": final.get("tool"),
        "mode": final.get("mode", "rule-based-fallback"),
        "chat_mode": chat_mode,
        "scope": scope,
        "reply": reply,
        "message": reply,
        "thinking": final.get("thinking"),
        "deepthink_effort": final.get("deepthink_effort"),
        # §98 (F-10): True when this turn's tutor-state restore
        # read failed and the turn ran on possibly-stale local
        # state (fail-open) — the client renders the staleness
        # note from this field.
        "stale_context": not restore_ok,
        # §91: whether DeepThink actually ran and whether Ultra's
        # verification accepted — the client badges them, and the
        # honest-failure note is already in the reply text.
        "deepthink_status": final.get("deepthink_status"),
        "deepthink_verified": final.get("deepthink_verified", False),
        "trace": final.get("trace", []),
        "steps": len(final.get("trace", [])),
        "max_steps": MAX_STEPS,
        "data": data,
        "grounding": grounding,
        # §96 (P2-10): voice mode only — whether the reply is a
        # truncated excerpt of a longer answer, and how many of
        # its characters are speakable (0 when no sentence fits
        # the budget). Other modes carry neither key.
        **({"voice_excerpt_truncated": voice_truncated,
            "speakable_chars": voice_speakable_chars}
           if chat_mode == "voice" else {}),
    }
