"""Tools for the Problem 3 study assistant.

Each tool is a plain function: it takes its inputs, returns a dict.
No tool calls the LLM directly for its structure — the LLM is only
used (in agent.py) to *enrich* the content of explain_topic and
generate_quiz, and only when a key is present. Every tool has a
deterministic template/bank fallback, so the agent works with no key.
"""

from __future__ import annotations

import re

from .topics import (
    KNOWN_TOPICS,
    is_arabic,
    _DIGIT_IN_TOKEN_RE,
    strip_stray_tokens,
    _bank_lookup,
    _TOPIC_PHRASE_STOPS,
    _extend_known_topic,
    canonical_topic,
    _strip_trailing_stops,
    extract_topic,
    extract_days,
    extract_level,
)
from .study_plan import (
    PLAN_SUBTOPICS,
    GENERIC_SUBTOPICS,
    PLAN_SUBTOPICS_AR,
    GENERIC_SUBTOPICS_AR,
    _TOPIC_AR,
    study_plan,
)
from .explain import EXPLAIN_BANK, explain_topic
from .quiz import (
    QUIZ_BANK,
    _generic_quiz,
    generate_quiz,
    _quiz_is_arabic,
    _finish_grading,
    evaluate_answer,
    _parse_answer,
)

__all__ = [
    "KNOWN_TOPICS",
    "is_arabic",
    "_DIGIT_IN_TOKEN_RE",
    "strip_stray_tokens",
    "_bank_lookup",
    "_TOPIC_PHRASE_STOPS",
    "_extend_known_topic",
    "canonical_topic",
    "_strip_trailing_stops",
    "extract_topic",
    "extract_days",
    "extract_level",
    "PLAN_SUBTOPICS",
    "GENERIC_SUBTOPICS",
    "PLAN_SUBTOPICS_AR",
    "GENERIC_SUBTOPICS_AR",
    "_TOPIC_AR",
    "study_plan",
    "EXPLAIN_BANK",
    "explain_topic",
    "QUIZ_BANK",
    "_generic_quiz",
    "generate_quiz",
    "_quiz_is_arabic",
    "_finish_grading",
    "evaluate_answer",
    "_parse_answer",
]
