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

Split in Phase 6 (2026-12-10): the implementation now lives
in the agent/ submodules (see agent/README.md); this module is a
thin re-export so every existing import site keeps working
(`problem3_agent.agent.<name>`, tests patching `agent.<name>`,
`main.py` mounting). No behavior change. See
docs/refactor-20261209.md.
"""

from __future__ import annotations

from . import llm
from . import tutor_store
from .free_router import route_free_chat, select_memories
from .llm_json import run_llm_json
from problem1_rag.libraries.arabic_numbers import (
    ARABIC_QUIZ_COUNT_WORDS_AR, ENGLISH_QUIZ_COUNT_WORDS)
from problem1_rag.libraries.normalize import (
    normalize_arabic_spelling, normalize_one_line)
from problem1_rag.logging_config import Timer, logger, new_trace_id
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

# The agent/ directory holds the implementation. There is
# deliberately NO agent/__init__.py: a regular package
# would shadow this file and make it dead code (verified).
# __path__ lets this module act as the package root for
# submodule imports (see agent/README.md).
__path__ = [os.path.join(os.path.dirname(__file__), "agent")]

from .modes import (
    _BULLET_LINE_RE,
    _CODE_EXAMPLE_RULE,
    _DISAMBIGUATION_RULE,
    _DISPLAY_MATH_RE,
    _HEADER_LINE_RE,
    _MATH_RULE,
    _MODE_KIND_CHECKS,
    _MODE_SYSTEM_PROMPTS,
    _check_prose,
    _check_translation,
    _count_bullet_lines,
    _mode_kind_honest_note,
    _mode_kind_repair_prompt,
    _mode_marker_reply,
)

from .agent.common import (
    _FREE_TURN_BUDGET_S,
    _FREE_TURN_MIN_TIMEOUT_S,
    _TurnTimeoutError,
    _chain_walk_timeout,
)

from .agent.state import (
    AgentState,
    MAX_HISTORY,
    MAX_STEPS,
    SESSION_TTL_SECONDS,
    _CHECKPOINT_PATH,
    _EXPLAIN_CACHE,
    _EXPLAIN_CACHE_MAX,
    _ON_PROGRESS,
    _ON_TOKEN,
    _PERSISTENT_SESSION_FIELDS,
    _ROUTER_CACHE,
    _ROUTER_CACHE_MAX,
    _SAVER,
    _TMP_CHECKPOINT_PATH,
    _TURN_DEADLINE,
    _delete_remote_tutor_state,
    _fresh_session,
    _open_saver,
    _persist_tutor_state,
    _restore_tutor_state,
    _restore_tutor_state_with_status,
)

from .agent.repair import (
    _ANSWER_DIRECTLY_INSTRUCTION,
    _ARABIC_SCRIPT_RE,
    _AR_CLITICS,
    _AR_PRONOUN_SUFFIXES,
    _AR_REVERSED,
    _AR_REVERSED_MIXED,
    _AR_TECH_PHRASES,
    _CITATION_MARKER_RE,
    _CJK_RE,
    _CODE_SPAN_RE,
    _CYRILLIC_RE,
    _DOC_TOKENS,
    _DOC_WORDS,
    _EN_INFLECTIONS,
    _FENCE_RE,
    _GROUNDED_FORMAT,
    _HEBREW_RE,
    _HTML_INLINE_KEEP,
    _EXPLAIN_PHRASAL,
    _EXPLAIN_VERB_STEMS,
    _INTENT_TOKENS,
    _PLAN_STEMS,
    _QUESTION_WORDS_AR,
    _QUESTION_WORDS_EN,
    _QUIZ_NOUNS,
    _QUIZ_VERB_STEMS,
    _REQUEST_VERBS_AR,
    _REQUEST_VERBS_EN,
    _LANGUAGE_RULE,
    _LATIN_SCRIPT_RE,
    _MAX_SLIP_FRACTION,
    _MAX_SLIP_TOKENS,
    _PLANNING_MARKERS,
    _PLAN_BULLET_RE,
    _PLAN_BULLET_VERB_RE,
    _PLAN_NUMBER_RE,
    _PLAN_SENTENCE_RES,
    _PROTECTED_SPAN_RE,
    _PUNCT_SPACE_RE,
    _REPAIR_MAX_LEN_RATIO,
    _REPAIR_MAX_PASSES,
    _REPAIR_MAX_WORDS_PER_CALL,
    _REPAIR_MIN_LEN_RATIO,
    _STOPWORDS,
    _STRAY_INLINE_TAG_RE,
    _STRAY_TAG_LINE_RE,
    _SUBJECT_SCAFFOLD,
    _SUBJECT_SCAFFOLD_EXTRA,
    _TECH_PHRASES,
    _TECH_VOCAB,
    _TERM_ARABIC,
    _TERM_ARABIC_ALL,
    _TERM_ARABIC_BY_AR,
    _TERM_ARABIC_BY_EN,
    _TERM_WRONG_ARABIC,
    _THINK_BLOCK_RE,
    _THINK_CLOSE_RE,
    _THINK_INSTRUCTION,
    _THINK_OPEN_RE,
    _THINK_OPEN_UNCLOSED_RE,
    _THINK_TAG,
    _WORD_RE,
    _ar_base_word,
    _dominant_script,
    _find_foreign_slips,
    _fix_reversed_tech_phrases,
    _fix_wrong_term_phrases,
    _fuzzy_reasoning_overlap,
    _glossary_note,
    _has_planning_marker,
    _is_planning_sentence,
    _is_reversed_fragment,
    _is_version_like,
    _longest_token_run,
    _mask_protected_spans,
    _message_subject_tokens,
    _norm_ar,
    _norm_text,
    _norm_tokens,
    _ordered_content_tokens,
    _question_script,
    _repair_foreign_slips,
    _resolve_topic,
    _sanitize_thinking,
    _scaffold_tokens,
    _script_of_char,
    _separate_mixed_scripts,
    _split_thinking,
    _strip_ar_plural_suffix,
    _strip_citation_markers,
    _strip_leading_foreign_paragraph,
    _strip_never_legitimate_scripts,
    _strip_planning_preamble,
    _strip_reasoning_overlap,
    _strip_stray_inline_tags,
    _substitute_fix,
    _thinking_unit_is_echo,
)

from .agent.deepthink import (
    _ACCESS_REFUSAL_MARKERS,
    _DEEPTHINK_BUDGET_S,
    _DEEPTHINK_DEFAULT_EFFORT,
    _DEEPTHINK_EFFORTS,
    _DEEPTHINK_PASS_MAX_ATTEMPTS,
    _DEEPTHINK_PASS_TIMEOUT_S,
    _DEEPTHINK_REASONING_MAX_TOKENS,
    _DEEPTHINK_REASONING_TIMEOUT_S,
    _DEEPTHINK_THINKING_CHARS,
    _LLM_JSON_REASONING_RETRY_RESERVE_S,
    _MEDIUM_CONCISE_INSTRUCTION,
    _PERSONAL_MEMORY_RULES,
    _REWRITE_CLITIC_PREFIX_RE,
    _REWRITE_MAX_LEN_RATIO,
    _REWRITE_MIN_LEN_RATIO,
    _REWRITE_THINKING_CHARS,
    _deepthink_not_attempted_fields,
    _is_access_refusal,
    _language_mismatch,
    _language_retry_note,
    _normalize_deepthink_effort,
    _rewrite_deepthink_answer,
    _rewrite_has_hard_slips,
    _verify_deepthink_answer,
    _with_memories,
)

from .agent.llm_calls import (
    MODEL_KNOWLEDGE_CUTOFF,
    ToolError,
    _CoreDroppedError,
    _DANGLING_STEM_RE,
    _SENTENCE_SPLIT_RE,
    _SOURCE_REFERENCE_RE,
    _TEMPLATE_PHRASES,
    _Trace,
    _accepts_kwarg,
    _call_tool_with_retry,
    _check_question_self_contained,
    _emit_progress,
    _format_explanation,
    _format_plan,
    _format_question,
    _graceful_error,
    _lang_instruction,
    _llm_explain,
    _llm_grade,
    _llm_json,
    _llm_json_reasoning,
    _llm_plan,
    _llm_quiz,
    _new_trace,
    _note_llm_outcome,
    _on_token_kwargs,
    _per_model_throttle_kwargs,
    _question_cites_sources,
    _rule_check_check_question,
    _rule_check_explanation,
    _split_sentences,
    _sticky_exclude,
    _sticky_kwargs,
    _verify_explanation,
    _verify_quiz,
)

from .agent.search_race import (
    _REAL_FALLBACK_SEARCH,
    _SEARCH_CACHE_WIDE_MAX,
    _SEARCH_CACHE_WIDE_TTL_S,
    _cached_fallback_search,
    _fallback_result_usable,
    _gemini_result_usable,
    _normalize_search_key,
    _race_search,
    _search_cache_wide,
    reset_search_cache_wide_for_tests,
)

from .agent.router import (
    _ANSWER_RE,
    _ARABIC_DIGITS,
    _AR_GREETING_RE,
    _GREETINGS,
    _LEARN_PATH_AR,
    _LEARN_PATH_CONTINUE,
    _LEARN_PATH_EN_WEAK,
    _LEARN_PATH_STRONG,
    _LEARN_RESOURCES,
    _LEARN_VERBS,
    _QUIZ_COUNT_NOUNS_NORM,
    _QUIZ_COUNT_WORDS_AR,
    _QUIZ_COUNT_WORDS_EN,
    _QUIZ_DEFAULT_COUNT,
    _QUIZ_MAX_COUNT,
    _format_learn_path_roadmap,
    _has_strong_intent,
    _is_quiz_request,
    _structural_intent,
    _is_learn_path_continuation,
    _is_learn_path_request,
    _learn_path_footer,
    _learn_path_progress_line,
    _llm_classify,
    _llm_learn_path_roadmap,
    _node_greet,
    _node_route,
    _node_unknown,
    _quiz_active,
    _requested_quiz_count,
    _resources_for_topic,
    _restore_topic_spelling,
    _route_to_node,
    _router_cache_key,
    classify_message,
)

from .agent.nodes_free import (
    _CODE_CONTEXT_MAX_CHARS,
    _CODE_CONTEXT_TOP_K,
    _CODE_EXT_TO_LANG,
    _CODING_GEMINI_PROMPT_TOKENS,
    _DEVANAGARI_RE,
    _GREEK_RE,
    _HANGUL_RE,
    _HAN_RE,
    _KANA_RE,
    _LANGUAGE_NAMES,
    _LATIN_STOPWORDS,
    _LEARN_PATH_PROGRESS_RE,
    _SIMPLE_SENTENCE_SPLIT_RE,
    _SIMPLIFY_LEVEL_INSTRUCTION,
    _SIMPLIFY_LEVEL_TO_AGE,
    _SIMPLIFY_LLM_MAX_ATTEMPTS,
    _SIMPLIFY_LLM_MAX_TOKENS,
    _SIMPLIFY_LLM_TIMEOUT_S,
    _SUMMARIZE_WORD_RE,
    _SUMMARY_MAX_FRACTION,
    _SUMMARY_MIN_PASSAGE_CHARS,
    _VOICE_BOLD_RE,
    _VOICE_FENCE_RE,
    _VOICE_HEADING_RE,
    _VOICE_HRULE_RE,
    _VOICE_ITALIC_RE,
    _VOICE_LINK_RE,
    _VOICE_LIST_RE,
    _VOICE_MAX_CHARS,
    _VOICE_QUOTE_RE,
    _VOICE_TERMINATORS,
    _code_context_for,
    _coding_prefers_gemini,
    _coding_prompt_tokens,
    _detect_language,
    _enforce_summary_length,
    _free_learn_path_progress,
    _free_learn_path_reply,
    _library_meta_reply,
    _llm_simplify_multilingual,
    _node_free,
    _node_simplify,
    _notebook_doc_ids_for_scope,
    _split_simple_sentences,
    _split_voice_sentences,
    _strip_voice_markdown,
    _summary_passage,
    _voice_speakable_excerpt,
)

from .agent.nodes_tutor import (
    _gate_tokens,
    _is_doc_word,
    _is_leftover_check_quiz,
    _learn_path_continue,
    _learn_path_teach_stage,
    _no_active_quiz,
    _node_clarify,
    _node_explain,
    _node_finalize,
    _node_grade,
    _node_learn_path,
    _node_quiz,
    _node_study_plan,
    _quiz_state_usable,
    _retrieve_grounding,
    _search_evidence_supports,
    _top_up_quiz,
    _tutor_check_question,
    _tutor_search_no_results_reply,
)

from .agent.graph import (
    FORCE_ERROR_TOKEN,
    _GRAPH,
    _TOOL_KIND_MODES,
    _build_graph,
    _force_error_enabled,
    clear_sessions,
    get_session,
    handle_message,
)
