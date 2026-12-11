"""Free-chat node and its helpers for the agent package.

Split out of agent.py in Phase 6 (2026-12-10) -- pure move,
no behavior change. See docs/refactor-20261209.md.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from pathlib import Path
import re
import time
from ..modes import (MODE_MARKERS, deepthink_allowed, normalize_mode,
                    search_allowed)
from ..search import (SNIPPET_ONLY_PROVIDERS, fallback_search,
                     format_results,
                     gemini_grounding_should_prefer_fallback, today_str)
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
from ..free_router import route_free_chat, select_memories
from ..modes import (
    _BULLET_LINE_RE,
    _CODE_EXAMPLE_RULE,
    _DISAMBIGUATION_RULE,
    _MATH_RULE,
    _MODE_KIND_CHECKS,
    _MODE_SYSTEM_PROMPTS,
    _mode_kind_honest_note,
    _mode_kind_repair_prompt,
    _mode_marker_reply,
)
from .common import (
    _FREE_TURN_BUDGET_S,
    _FREE_TURN_MIN_TIMEOUT_S,
    _TurnTimeoutError,
    _chain_walk_timeout,
)
from .deepthink import (
    _DEEPTHINK_PASS_MAX_ATTEMPTS,
    _DEEPTHINK_PASS_TIMEOUT_S,
    _DEEPTHINK_REASONING_TIMEOUT_S,
    _DEEPTHINK_THINKING_CHARS,
    _MEDIUM_CONCISE_INSTRUCTION,
    _PERSONAL_MEMORY_RULES,
    _deepthink_not_attempted_fields,
    _is_access_refusal,
    _language_mismatch_expected,
    _language_retry_note,
    _normalize_deepthink_effort,
    _verify_deepthink_answer,
    _with_memories,
)
from .language import reply_language
from .llm_calls import (
    MODEL_KNOWLEDGE_CUTOFF,
    _Trace,
    _SENTENCE_SPLIT_RE,
    _emit_progress,
    _new_trace,
    _on_token_kwargs,
    _sticky_exclude,
    _sticky_kwargs,
)
from .nodes_tutor import _node_study_plan
from .repair import (
    _ANSWER_DIRECTLY_INSTRUCTION,
    _CYRILLIC_RE,
    _HEBREW_RE,
    _LANGUAGE_RULE,
    _THINK_INSTRUCTION,
    _glossary_note,
    _resolve_topic,
    _sanitize_thinking,
    _split_thinking,
    _strip_citation_markers,
    _strip_leading_foreign_paragraph,
    _strip_planning_preamble,
    _strip_reasoning_overlap,
    grounded_format,
    session_language_rule,
)
from .router import (
    _is_learn_path_continuation,
    _is_learn_path_request,
    _resources_for_topic,
)
from .search_race import (
    _cached_fallback_search,
    _race_search,
)
from .state import _ON_TOKEN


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

_HAN_RE = re.compile(r"[\u4E00-\u9FFF]")

_KANA_RE = re.compile(r"[\u3040-\u30FF]")

_HANGUL_RE = re.compile(r"[\uAC00-\uD7AF]")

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



@dataclass
class _FreeTurnContext:
    """Explicit context for _node_free's lifted helpers (Phase 6).

    The search/generation helpers below used to be nested
    closures over _node_free's locals; they are now module-level
    functions taking this context, so their inputs are explicit
    at the call sites instead of captured. The three
    live-resolved values (gemini_grounded_answer, the DeepThink
    rewrite, the DeepThink budget) are read from the entry by
    _node_free and stored here, so a test patch on
    agent.<name> still reaches the lifted helpers.
    """

    turn_deadline: float
    trace: "_Trace"
    clean: str
    clean_message: str
    history: list
    grounded_system: str | None
    gemini_key: str | None
    gemini_grounded_answer: Callable
    deepthink: bool
    effort: str
    rewrite_deepthink_answer: Callable
    deepthink_budget_s: float


def _free_remaining_s(turn_deadline: float) -> float:
    return turn_deadline - time.monotonic()

def _free_gemini_leg(ctx: _FreeTurnContext):
    # One grounded call (see above): a failure or an empty
    # answer is a miss, not a usable result. Returns the
    # result dict or None; adds its own trace steps.
    try:
        result = ctx.gemini_grounded_answer(
            ctx.clean, ctx.history, ctx.grounded_system, ctx.gemini_key,
            # §96 (P1-2): the Gemini leg draws on the turn
            # deadline — min(30 s, what the turn has left).
            timeout=min(30.0, max(_FREE_TURN_MIN_TIMEOUT_S,
                                  _free_remaining_s(ctx.turn_deadline))))
    except Exception as exc:  # noqa: BLE001 - fall back
        ctx.trace.add("grounding_failed",
                  f"Gemini grounding failed ({exc}); answering "
                  "with the main model")
        return None
    if result is not None and result["text"]:
        return result
    ctx.trace.add("grounding_empty",
              "Gemini returned no text; answering with "
              "the main model")
    return None

def _free_fallback_leg(ctx: _FreeTurnContext):
    # The fallback chain (Serper → Tavily → Exa → Firecrawl
    # → SearXNG), behind the wider cache (§perf §3.3c).
    # §96 (P1-2): the chain draws on the turn deadline too
    # — its budget is what the turn has left, capped at the
    # 20 s chain budget.
    return _cached_fallback_search(
        ctx.clean, budget_s=min(20.0, max(_FREE_TURN_MIN_TIMEOUT_S,
                                      _free_remaining_s(ctx.turn_deadline))))

def _free_generate(ctx: _FreeTurnContext,
                   msgs: list[dict],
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
    if _free_remaining_s(ctx.turn_deadline) <= _FREE_TURN_MIN_TIMEOUT_S:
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
    deadline = (min(ctx.turn_deadline,
                    time.monotonic() + ctx.deepthink_budget_s)
                if ctx.deepthink else None)
    if ctx.deepthink and allow_reasoning:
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
                        _free_remaining_s(ctx.turn_deadline))),
                max_attempts=1,
                **_sticky_kwargs(), deadline=deadline,
                **reasoning_stream_kwargs)
            ctx.trace.add("deepthink_reasoning" if used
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
            ctx.trace.add("deepthink_fallback",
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
        if ctx.effort == "medium":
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
            rewrite = ctx.rewrite_deepthink_answer(
                ctx.clean_message, clean, thinking_here,
                thinking_chars=_DEEPTHINK_THINKING_CHARS[ctx.effort],
                deadline=deadline,
                # §91 (Ultra): deepen, don't just reword —
                # the live Ultra answer was a reworded copy
                # of the default answer.
                deepen=(ctx.effort == "ultra"))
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
            if ctx.effort == "ultra":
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
                    ctx.clean_message, clean, thinking_here,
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
                     _FREE_TURN_MIN_TIMEOUT_S, _free_remaining_s(ctx.turn_deadline))),
                 max_attempts=1, min_interval=0.0,
                 **exclude_kwargs, **stream_kwargs))
    return _strip_citation_markers(clean), None, False, None, False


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
    from . import (
        _DEEPTHINK_BUDGET_S,
        _rewrite_deepthink_answer,
        fetch_page_text,
        gemini_config,
        gemini_grounded_answer,
        retrieve_note,
    )
    trace = _new_trace(state)
    clean = state["message"]
    # Stage F10: the reply language comes from the WHOLE
    # SESSION (the checkpointer history), not the current
    # message alone — an Arabic session whose latest message
    # is English words still gets an Arabic reply; an explicit
    # language instruction in this message always wins. The
    # same rule the tutor got in F9, now shared by every mode
    # that runs through this node (free, writing, coding,
    # voice, ...).
    reply_lang = reply_language(clean, state.get("history") or [])
    ar = reply_lang == "Arabic"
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
        "with the user. " + session_language_rule(reply_lang) + " "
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
        if chat_mode != "documents":
            # Stage F10 (attachments as working material): an
            # attached file in a generative mode is the user's
            # own material for the task, not a document to ask
            # questions about — the model uses its facts
            # directly in the output and never writes a
            # placeholder for a value the document provides.
            # Documents mode keeps the Q&A framing below.
            system += (
                f"\nDocument context ({context_source or 'uploaded document'}):\n{context}\n"
                "The document above is the user's own material "
                "for this task — use its facts directly (names, "
                "dates, experience, skills, numbers) in your "
                "output. Never write a placeholder such as "
                "[Your Name] for a value the document provides; "
                "use the real value from the document. Ask only "
                "for information that is genuinely missing. When "
                "it does not cover the question, ignore it and "
                "answer normally: today's date is given above, "
                "and for current or live facts use a web search "
                "when one is available, or say you do not have "
                "live data instead of guessing.")
        else:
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
            state, trace, clean, history, ar, lambda: _free_remaining_s(turn_deadline))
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
                         and _free_remaining_s(turn_deadline) > _FREE_TURN_MIN_TIMEOUT_S)
    grounded_system = None
    if gemini_eligible:
        grounded_system = (
            "You are a friendly, helpful general assistant "
            "chatting with the user. "
            + session_language_rule(reply_lang) + " "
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
            "reasonably short. " + grounded_format(reply_lang))
        grounded_system += "\n" + _PERSONAL_MEMORY_RULES
        grounded_system += "\n" + _MATH_RULE
        grounded_system += "\n" + _DISAMBIGUATION_RULE
        if _free_glossary:
            grounded_system += "\n" + _free_glossary
        if context is not None:
            # Stage F10: same working-material framing as the
            # main system prompt — free mode treats an attached
            # document as material for the task; documents mode
            # keeps the Q&A framing.
            if chat_mode != "documents":
                grounded_system += (
                    f"\nDocument context ({context_source or 'uploaded document'}):\n{context}\n"
                    "The document above is the user's own "
                    "material for this task — use its facts "
                    "directly (names, dates, experience, skills, "
                    "numbers) in your output. Never write a "
                    "placeholder such as [Your Name] for a value "
                    "the document provides; use the real value. "
                    "When it does not cover the question, ignore "
                    "it and answer from the web search instead.")
            else:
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

    # Phase 6: the search/generation helpers used to be nested
    # closures over this function's locals; they are now
    # module-level functions taking this explicit context. The
    # three live-resolved values come from the entry import
    # above, so a test patch on agent.<name> still reaches them.
    ctx = _FreeTurnContext(
        turn_deadline=turn_deadline,
        trace=trace,
        clean=clean,
        # The user's message, captured before _free_generate
        # shadows the name `clean` with the answer it is
        # cleaning — the rewrite needs the question as well as
        # the draft.
        clean_message=clean,
        history=history,
        grounded_system=grounded_system,
        gemini_key=gemini_key,
        gemini_grounded_answer=gemini_grounded_answer,
        deepthink=deepthink,
        effort=effort,
        rewrite_deepthink_answer=_rewrite_deepthink_answer,
        deepthink_budget_s=_DEEPTHINK_BUDGET_S,
    )

    gemini_result = None
    fallback = None
    if gemini_eligible and fallback_eligible:
        _emit_progress("search")
        gemini_result, fallback = _race_search(lambda: _free_gemini_leg(ctx),
                                               lambda: _free_fallback_leg(ctx))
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
        gemini_result = _free_gemini_leg(ctx)
    elif fallback_eligible:
        _emit_progress("search")
        fallback = _free_fallback_leg(ctx)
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
        if _language_mismatch_expected(ar, grounded["text"]):
            # §96 (P1-2): the retry reuses the same turn
            # deadline — it only runs while the turn still
            # has time for it, and its timeout shrinks to
            # what is left. Past the deadline the first
            # reply is kept and the skip is recorded.
            if _free_remaining_s(turn_deadline) > _FREE_TURN_MIN_TIMEOUT_S:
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
                                _free_remaining_s(turn_deadline))))
                except Exception as exc:  # noqa: BLE001 - keep first
                    trace.add("language_retry_failed",
                              f"grounded reply came back in the "
                              f"wrong language; retry failed ({exc}); "
                              "keeping the first reply")
                if (retry is not None and retry["text"]
                        and not _language_mismatch_expected(ar,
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
                f"{grounded_format(reply_lang)}")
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
            deepthink_verified = _free_generate(ctx,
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
    if _language_mismatch_expected(ar, reply):
        # §96 (P1-2): past the turn deadline the retry is
        # skipped outright — the first reply is kept and the
        # skip is recorded, instead of starting a call the turn
        # has no time for.
        if _free_remaining_s(turn_deadline) <= _FREE_TURN_MIN_TIMEOUT_S:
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
                    _free_generate(ctx, retry_messages, allow_reasoning=False,
                              prefer_gemini=prefer_gemini)
            except Exception as exc:  # noqa: BLE001 - keep first reply
                trace.add("language_retry_failed",
                          f"free reply came back in the wrong language; "
                          f"retry failed ({exc}); keeping the first reply")
            if retry_reply and not _language_mismatch_expected(ar,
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
            if _free_remaining_s(turn_deadline) <= 5.0:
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
                            _FREE_TURN_MIN_TIMEOUT_S, _free_remaining_s(turn_deadline))),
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
        if _free_remaining_s(turn_deadline) > _FREE_TURN_MIN_TIMEOUT_S:
            try:
                retried, retry_thinking, _retry_rewritten, \
                    _retry_status, _retry_verified = _free_generate(ctx,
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
