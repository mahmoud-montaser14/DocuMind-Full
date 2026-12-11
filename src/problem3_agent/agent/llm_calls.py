"""LLM plumbing for the agent package.

Split out of agent.py in Phase 6 (2026-12-10) -- pure move,
no behavior change. See docs/refactor-20261209.md.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import time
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
from problem1_rag.logging_config import Timer, logger, new_trace_id
from ..llm_json import run_llm_json
from .common import (
    _FREE_TURN_MIN_TIMEOUT_S,
    _TurnTimeoutError,
)
from .deepthink import (
    _DEEPTHINK_BUDGET_S,
    _DEEPTHINK_REASONING_MAX_TOKENS,
    _DEEPTHINK_REASONING_TIMEOUT_S,
    _LLM_JSON_REASONING_RETRY_RESERVE_S,
)
from .repair import (
    _THINK_INSTRUCTION,
    _glossary_note,
    _sanitize_thinking,
    _split_thinking,
)
from .state import (
    MAX_STEPS,
    _ON_PROGRESS,
)



class ToolError(RuntimeError):
    """A tool failed (including after its one retry)."""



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
    from . import _TURN_DEADLINE
    # §98 (N-12): stickiness merges with the caller's exclude
    # (e.g. the slip repair's {"nvidia"}) — both apply.
    merged_exclude = (set(exclude) | _sticky_exclude()) \
        if exclude else _sticky_exclude()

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

    def _attempt(attempt: int, messages: list[dict]) -> str:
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
        return raw

    # Phase 1: the retry loop + JSON parsing live once in
    # problem3_agent.llm_json (the free router's copy was the
    # same shape — the circular-import excuse is gone: that
    # module imports only stdlib). _TurnTimeoutError is fatal
    # (never retried, never wrapped); a failed chain records
    # one Groq failure for the stickiness streak (§98, N-12).
    return run_llm_json(
        prompt, _attempt,
        on_failure=lambda: _note_llm_outcome(False),
        fatal_exceptions=(_TurnTimeoutError,))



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
    from . import _DEEPTHINK_BUDGET_S, _TURN_DEADLINE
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



def _echo_ref_for_prompt(prompt: str, note: dict | None) -> str:
    """The instruction half of an explain prompt (the echo
    reference for _llm_json_reasoning): the lines before the
    source notes (plus the "Source notes (...):" header, which
    is prompt scaffolding) or before the Topic line when there
    is no note. The note body and the topic are data: thinking
    that restates them is reasoning about the question, not an
    echo, so they stay out of the reference."""
    if note is not None:
        return (prompt.split("Source notes (")[0]
                + f"Source notes ({note['key']}):")
    return prompt.split("\nTopic:")[0]


def _explanation_matches_language(data: dict, lang: str) -> bool:
    """True when the explanation's definition is in the target
    language: an Arabic target needs Arabic script; any other
    target needs NO Arabic script. The definition is the prose
    core — key points may legitimately hold an English term or
    two inside Arabic text (the mixed-input rule), so they are
    not the check."""
    definition = (data or {}).get("definition") or ""
    if lang == "Arabic":
        return bool(is_arabic(definition))
    return not is_arabic(definition)


def _llm_explain(topic: str, note: dict | None = None,
                 message: str = "", lang: str | None = None,
                 reasoning: bool = False,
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
    from . import _llm_json
    # Reply language (Stage F9): `lang` is the session-context
    # language resolved by the caller and wins when given; the
    # per-message decision below is the fallback for callers
    # that pass none. The topic the model is asked about is the
    # document itself (its file name) when the note is a
    # document — "لخص الملف" as a topic makes the model explain
    # the phrase instead of summarising the document.
    if note is not None and note.get("doc_id"):
        prompt_topic = note["key"]
    else:
        prompt_topic = topic
    if lang is None:
        # For a session document the question's language
        # decides (the user asked in Arabic about an English
        # CV, so the summary is Arabic); for a curated note
        # the note's language decides, as before; otherwise
        # the message decides, not the topic (§103: an
        # English topic name must never flip an Arabic
        # question into an English answer).
        lang = "Arabic" if is_arabic(message or topic) else "English"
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
        # this prompt — see _echo_ref_for_prompt.
        echo_ref = _echo_ref_for_prompt(prompt, note)
        data, thinking, deepthink_used = _llm_json_reasoning(
            prompt, echo_ref=echo_ref)
    else:
        data = _llm_json(prompt)
    # Stage F9: post-generation language check — the live
    # failure was a full English answer to an Arabic question
    # DESPITE the prompt naming Arabic. ONE rewrite retry
    # (the same JSON, rewritten into the target language);
    # the first version that passes is kept, else the original
    # (a wrong-language answer beats no answer, and the caller
    # still verifies the content).
    if not _explanation_matches_language(data, lang):
        retry_prompt = (
            "Rewrite the explanation below in " + lang + ", "
            "keeping the same JSON keys and the same content — "
            "only the language changes. Return JSON only.\n\n"
            + json.dumps(data, ensure_ascii=False))
        try:
            if reasoning:
                (retry_data, retry_thinking,
                 retry_used) = _llm_json_reasoning(
                    retry_prompt,
                    echo_ref=_echo_ref_for_prompt(
                        retry_prompt, note))
                if _explanation_matches_language(retry_data, lang):
                    data = retry_data
                    thinking = retry_thinking
                    deepthink_used = retry_used
            else:
                retry_data = _llm_json(retry_prompt)
                if _explanation_matches_language(retry_data, lang):
                    data = retry_data
        except Exception:  # noqa: BLE001 - keep the original
            pass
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
    from . import _llm_json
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
    from . import _llm_json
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
    from . import _llm_json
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
            "in the notes. State a model, product or software "
            "version number only when it appears verbatim in the "
            "source notes below; otherwise name the model or "
            "product without any version number — never guess, "
            "complete or update a version. Return JSON with key questions: a list "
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
    from . import _llm_json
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
        quiz["version_dropped"] = 0
        return quiz
    # Stage F9: invented model/product versions — the live
    # quiz certified "Gemini 3.1 Pro" as the correct answer
    # although no such version exists. A question stating a
    # version pair the grounding note never states (stem,
    # options or explanation) is dropped before verification:
    # it cannot be verified, because the same model checking
    # itself believes the invented version. The whole question
    # goes (not just the option): the version may sit in the
    # stem, and dropping an option would change the option
    # count and the correct index. Ungrounded quizzes (no
    # note) have no source to check against, so the check is
    # skipped there — the §106 no-context rule.
    version_dropped = 0
    if note is not None:
        from problem1_rag.version_guard import (
            unsourced_version_pairs)
        note_text = note.get("text") or ""
        kept_q = []
        for q in questions:
            q_text = "\n".join(
                [q.get("question") or ""]
                + list(q.get("options") or [])
                + [q.get("explanation") or ""])
            if unsourced_version_pairs(q_text, note_text):
                version_dropped += 1
            else:
                kept_q.append(q)
        questions = kept_q
        if not questions:
            quiz = dict(quiz)
            quiz["questions"] = []
            quiz["verified"] = 0
            quiz["dropped"] = stem_dropped + version_dropped
            quiz["version_dropped"] = version_dropped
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
    quiz["dropped"] = dropped + stem_dropped + version_dropped
    quiz["version_dropped"] = version_dropped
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
    from . import _llm_json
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
