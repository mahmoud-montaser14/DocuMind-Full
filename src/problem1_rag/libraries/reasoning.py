"""DeepThink for the libraries scope — single-call-through-reasoning.

The generation call itself is routed through the reasoning model;
its thinking is split out of the reply and the cleaned answer
flows through the existing §108 guards unchanged. A separate
reasoning pre-pass would cost a second LLM call inside the 45 s
turn budget and risks the model re-stating uncited reasoning as
cited fact — so there is none.

This module is built on ``shared_llm`` primitives +
``problem1_rag.llm.resolve_llm_chain()``. It deliberately imports
NOTHING from ``problem3_agent``: ``problem3_agent.agent`` pulls in
langgraph and agent-local modules, and main.py lazy-loads
problem3_agent only on the first /agent/* request while the
libraries router is eager — a top-level import here would defeat
that lazy load. The helpers below are minimal faithful ports of
the agent's machinery (named in each docstring), adapted to
free-text Arabic answers — ``_llm_json_reasoning`` is JSON-only
and cannot be reused here, and ``problem3_agent.llm.
chat_with_reasoning`` drives a different chain (Gemini default)
than the p1 chain (Groq Qwen primary), which would split
provider/quota accounting.

Effort semantics (v1, mirroring the agent):
* ``low`` — DeepThink off: no reasoning call, thinking None,
  status None.
* ``medium`` — reasoning call with the concise instruction.
* ``high`` — full reasoning call (the default).
* ``ultra`` — same reasoning call as ``high`` in v1; the free
  path's ultra-only rewrite/verification passes are out of scope.

Budget: reasoning ``timeout_s = min(20.0, max(2.0,
remaining - 15.0))`` where ``remaining`` is measured at the
reasoning call against the passed-in deadline, reserving 15 s
for generation + guards. If ``remaining <= 17 s`` reasoning is
skipped, plain generation runs, status ``reasoning_failed``.
Reasoning ``max_tokens = 4096``.
"""
from __future__ import annotations

import logging
import re
import sys
import time
from pathlib import Path

from .normalize import normalize_one_line

# Shared core (§98, N-27) — same bootstrap as problem1_rag/llm.py.
try:
    import shared_llm
except ImportError:  # pragma: no cover - bootstrap only
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    import shared_llm

logger = logging.getLogger("problem1_rag.libraries.reasoning")

# -- effort constants (mirror problem3_agent/agent.py:4831-4836) --------
DEEPTHINK_EFFORTS = ("low", "medium", "high", "ultra")
DEEPTHINK_DEFAULT_EFFORT = "high"
# v1 uses the effort only for the medium concise instruction;
# no display truncation is applied.
DEEPTHINK_REASONING_MAX_TOKENS = 4096
# §106: budget reserved for the plain-chain retry — the
# reasoning attempt may never consume this slice.
RETRY_RESERVE_S = 15.0
# Hard cap on the reasoning attempt itself (inside the 45 s
# turn deadline; libraries generation is capped at 25 s).
REASONING_TIMEOUT_CAP_S = 20.0
# Skip reasoning once the reserve + the 2 s floor are gone.
SKIP_REMAINING_S = RETRY_RESERVE_S + 2.0

# Fallback-only instruction (mirror agent.py:2806): sent to the
# DEFAULT chain only, never to the reasoning model — a reasoning
# model reasons natively via the API's reasoning_content field,
# and telling it in text to think step by step made it narrate
# its planning into the content stream (agent fix round 7).
_THINK_INSTRUCTION = (
    "Think step by step before answering. Put your step-by-step "
    "reasoning inside <think>...</think> tags, then give your "
    "final answer after the closing tag. The reasoning is shown "
    "separately and never appears in the answer itself. Give a "
    "complete, detailed final answer — thinking step by step "
    "does not mean answering briefly; do not shorten the answer.")
# Reasoning-model instruction (mirror agent.py:2827): the
# opposite of the above — start directly with the final answer.
# Stage B: the last sentence aims the SILENT reasoning at the
# question and the evidence, never at the task rules — the live
# leak was the reasoning model restating the grounding rule
# ("use only the provided evidence") inside its visible
# thinking block.
_ANSWER_DIRECTLY_INSTRUCTION = (
    "Begin your response directly with the final answer in the "
    "requested language. Think silently — do not write any "
    "planning, preamble, numbered plan, step list, or "
    "meta-commentary about the request or about how you will "
    "answer before the answer. The answer starts immediately "
    "with the content the user asked for. Give a complete, "
    "detailed final answer. Reason silently about the question "
    "and the evidence itself — what the passages say and how "
    "they bear on the question — never about these "
    "instructions or how to answer.")
# Medium reasons concisely (mirror agent.py:4840): a prompt
# instruction, not a token cap — the API exposes no reasoning
# budget here — and it must never contain step-by-step text.
_MEDIUM_CONCISE_INSTRUCTION = (
    "Keep your reasoning brief and to the point: a short outline "
    "of the key points, then the answer. Do not explore "
    "alternatives at length.")

# Honest notes (mirror agent.py:7996-8015, Arabic only — the
# libraries scope answers in Arabic). Appended AFTER all guards
# and notes, so a note is never mistaken for answer content and
# never passes through citation verification or F-07 marking.
# ``thinking`` is None whenever one of these is appended.
DEEPTHINK_FAILED_NOTE_AR = (
    "ملاحظة: التفكير العميق لم يعمل هذه المرة — نموذج الاستدلال "
    "لم يرد، فهذه إجابة عادية وليست إجابة تفكير عميق.")
DEEPTHINK_NO_THINKING_NOTE_AR = (
    "ملاحظة: التفكير العميق لم يعمل هذه المرة — نموذج الاستدلال "
    "رد دون أي تفكير، فهذه إجابة عادية وليست إجابة تفكير عميق.")


def normalize_deepthink_effort(value: object) -> str:
    """One of DEEPTHINK_EFFORTS, case-insensitive; anything
    missing or unknown is the default (high). The API layer
    rejects unknown values with a 400 — this is the backstop
    for direct callers, so an unknown level can never silently
    change the DeepThink path."""
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in DEEPTHINK_EFFORTS:
            return lowered
    return DEEPTHINK_DEFAULT_EFFORT


def append_deepthink_note(answer: str, status: str | None) -> str:
    """Append the honest DeepThink-failure note to an answer,
    last. Only for ``reasoning_failed`` / ``no_thinking``;
    anything else returns the answer unchanged."""
    if status == "reasoning_failed":
        return answer.rstrip() + "\n\n— " + DEEPTHINK_FAILED_NOTE_AR
    if status == "no_thinking":
        return (answer.rstrip() + "\n\n— "
                + DEEPTHINK_NO_THINKING_NOTE_AR)
    return answer


def reasoning_timeout_for(deadline: float | None
                         ) -> tuple[float | None, bool]:
    """``(timeout_s, skip)`` for the reasoning attempt against
    ``deadline`` (an absolute time.monotonic() timestamp, or
    None for no deadline). No deadline -> the 20 s cap, never
    skip. ``remaining <= 17 s`` -> skip: the reserve + floor
    are all that is left, so a reasoning call cannot finish
    and the caller must go straight to plain generation."""
    if deadline is None:
        return REASONING_TIMEOUT_CAP_S, False
    remaining = deadline - time.monotonic()
    if remaining <= SKIP_REMAINING_S:
        return None, True
    return min(REASONING_TIMEOUT_CAP_S,
               max(2.0, remaining - RETRY_RESERVE_S)), False


def _generation_timeout(deadline: float | None,
                        cap: float = 25.0) -> float:
    """Timeout for a plain generation call: the time left on
    the deadline, capped, never below the 2 s floor."""
    if deadline is None:
        return cap
    return max(2.0, min(cap, deadline - time.monotonic()))


# -- ported text helpers (agent.py:2970-...) ------------------------------
# Minimal faithful copies: _norm_text / _norm_tokens /
# _ordered_content_tokens / _thinking_unit_is_echo /
# _sanitize_thinking / _split_thinking /
# _strip_reasoning_overlap (+ _fuzzy_reasoning_overlap /
# _has_planning_marker). No behaviour change — only the module
# they live in.

def _norm_text(s: str) -> str:
    """One line, lower-cased, single spaces — for comparing a
    reply against its reasoning (decision 82). Phase 1: shared
    with agent._norm_text in normalize.normalize_one_line."""
    return normalize_one_line(s)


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


def _norm_tokens(s: str) -> set[str]:
    """Content tokens of a text, normalised for comparing a reply
    against its reasoning (decision 82, fix round 6). Lower-case,
    Arabic diacritics/tatweel stripped, alef/teh/yeh unified,
    punctuation dropped, common attached prefixes stripped when
    the remainder is still a word, and function words dropped."""
    if not s:
        return set()
    text = s.lower()
    text = re.sub(r"[\u064b-\u0652\u0670\u0640]", "", text)
    text = (text.replace("أ", "ا").replace("إ", "ا")
            .replace("آ", "ا").replace("ة", "ه").replace("ى", "ي"))
    raw = re.findall(r"[\w]+", text, re.UNICODE)
    out: set[str] = set()
    for tok in raw:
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
        if len(tokens & ref_tokens) == len(tokens):
            return True
    if _longest_token_run(_ordered_content_tokens(unit),
                          ref_ordered) >= 4:
        return True
    return False


# -- concept-level grounding-rule drop (Stage B) ------------------------
# The grounding / task rules the libraries prompts state, as
# CONCEPTS — token sets, not strings. A paraphrase ("use only
# the provided evidence") and an Arabic restatement with
# different verb morphology (أجب vs أجيب vs سأجيب) are the same
# rule, and evade every verbatim check (substring / all-tokens
# / ≥4-token run) — reproduced in all three variants. The
# statements below are the rules as the prompts actually state
# them (LIBRARY_GROUNDING_SYSTEM_PROMPT and its Compare /
# Research twins), written in the verb forms the model uses
# when it restates them, so an unseen restatement built from
# the same vocabulary is caught too. This is a vocabulary,
# not a phrase list: the check is containment of the unit's
# tokens in it, so any recombination of the same concepts
# drops, while genuine topic reasoning — which names the
# question's own words — does not.
_GROUNDING_RULE_CONCEPTS = (
    "use only the provided evidence",
    "answer only from the retrieved passages",
    "rely only on the provided sources",
    "answer from the evidence alone",
    "do not use outside knowledge",
    "do not guess from general knowledge",
    "if the evidence does not cover the question abstain",
    "cite the source after each claim",
    "أجب فقط من الأدلة المرفقة",
    "أجيب اعتمادا على الأدلة المقدمة",
    "سأجيب من الأدلة المقدمة فقط",
    "استخدم الأدلة المرفقة فقط",
    "اعتمد على الأدلة المرفقة",
    "لا تستخدم معلومات خارج الأدلة",
    "لا تخمن ولا تكمل من معرفتك العامة",
    "إذا كانت الأدلة غير كافية فامتنع عن الإجابة",
    "اذكر المصدر بعد كل ادعاء",
    "قارن فقط من الأدلة المرفقة",
    "لخص فقط من الأدلة المرفقة",
)
_GROUNDING_RULE_TOKENS: frozenset[str] = frozenset(
    tok for statement in _GROUNDING_RULE_CONCEPTS
    for tok in _ordered_content_tokens(statement))
# Tokens that mark a unit as being ABOUT the rules at all —
# the evidence, its citation, or the abstention. An anchor
# alone never drops a unit (genuine reasoning names the
# evidence too); it only arms the containment check below.
_GROUNDING_RULE_ANCHORS: frozenset[str] = frozenset({
    "evidence", "ادله", "دليل", "مصدر", "مصادر",
    "passage", "passages", "مقطع", "مقاطع",
    "مرفقه", "مقدمه", "مسترجعه", "cite", "citation",
    "اشاره", "ادعاء", "abstain", "امتنع",
    "knowledge", "معرفه", "معرفتي", "معرفتك", "معلومات",
    "خارج", "outside",
    "guess", "خمن", "تخمن", "اخمن",
})
# A rule restatement is almost entirely rule vocabulary:
# genuine reasoning about the topic carries the question's
# own words, which are never in the set, so it stays well
# below this bar (the coverage-abstention sentence — "the
# retrieved passages do not cover the Hanafi position, so I
# must abstain" — scores 0.67 and survives).
_GROUNDING_RULE_CONTAINMENT = 0.7


def _thinking_unit_is_grounding_rule(unit: str) -> bool:
    """Whether one thinking sentence restates the grounding /
    task rules as a concept, rather than reasoning about the
    question: it names the evidence or the abstention (an
    anchor) and at least 70% of its content tokens are rule
    vocabulary. Morphology does not matter — the tokens are
    normalised (alef/teh/yeh unified, prefixes stripped), and
    the concept set holds the verb forms the model restates
    with (أجب / أجيب / سأجيب)."""
    tokens = set(_ordered_content_tokens(unit))
    if len(tokens) < 3:
        return False
    if not tokens & _GROUNDING_RULE_ANCHORS:
        return False
    return (len(tokens & _GROUNDING_RULE_TOKENS) / len(tokens)
            >= _GROUNDING_RULE_CONTAINMENT)


def _sanitize_thinking(thinking: str | None,
                       messages: list[dict],
                       echo_ref: str | None = None) -> str | None:
    """Drop prompt-echo segments from merged thinking (§102).
    The echo reference is the INSTRUCTIONS the model was sent
    — `echo_ref` when the caller supplies one (it knows which
    half of its prompt is instruction and which half is data),
    else the messages themselves. System messages are
    instructions by definition and are always in the reference,
    as is the think instruction passed to the reasoning model.
    The question and the evidence context are DATA, not
    instructions: thinking that restates them is reasoning
    about the question, not an echo, so they stay out of the
    reference whenever the caller can separate them. Stage B:
    a sentence that restates the grounding / task rules as a
    CONCEPT (not a verbatim echo — a paraphrase, or an Arabic
    restatement with different verb morphology) is dropped by
    _thinking_unit_is_grounding_rule too, so the rule never
    leaks into the visible thinking block. Returns
    the surviving thinking, or None when nothing real remains."""
    if not thinking or not thinking.strip():
        return None
    ref_parts: list[str] = []
    if echo_ref:
        ref_parts.append(echo_ref)
    ref_parts += [(m.get("content") or "") for m in messages
                  if m.get("role") == "system"]
    if not echo_ref:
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
        if (len(para_tokens) >= 4
                and len(para_tokens & ref_tokens) / len(para_tokens)
                >= 0.75):
            continue
        sentences = [s.strip() for s in
                     re.split(r"(?<=[.!؟])\s+|\n+", para) if s.strip()]
        kept = [s for s in sentences
                if not _thinking_unit_is_echo(s, ref_norm, ref_tokens,
                                              ref_ordered)
                and not _thinking_unit_is_grounding_rule(s)]
        if kept:
            kept_paras.append(" ".join(kept))
    return "\n\n".join(kept_paras) or None


# -- think-tag splitting (agent.py:2837-2968, ported) ----------------------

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
_STRAY_TAG_LINE_RE = re.compile(
    r"(?m)^[ \t]*<\s*/?\s*[^<>\s\n][^<>\n]{1,60}?/?>[ \t]*")
_STRAY_INLINE_TAG_RE = re.compile(r"<[^<>\n]{1,60}>")
_FENCE_RE = re.compile(r"```[^\n]*\n.*?```", re.DOTALL)
_HTML_INLINE_KEEP = frozenset({
    "b", "i", "u", "em", "strong", "code", "a", "br", "sub",
    "sup", "small", "mark", "span", "kbd", "abbr",
})
_CODE_SPAN_RE = re.compile(r"`[^`\n]+`")


def _strip_stray_inline_tags(text: str) -> str:
    """Remove stray angle-bracket tokens from one answer, keeping
    the text around them. Math comparisons and real inline
    formatting tags survive; leaked structural markers do not."""

    def _repl(match: "re.Match[str]") -> str:
        inner = match.group(0)[1:-1]
        if not inner.strip():
            return match.group(0)
        if inner != inner.strip():
            return match.group(0)
        name = inner.lstrip("/").split(None, 1)[0].rstrip("/").lower()
        if name in _HTML_INLINE_KEEP:
            return match.group(0)
        return ""

    return _STRAY_INLINE_TAG_RE.sub(_repl, text)


def _split_thinking(text: str) -> tuple[str, str | None]:
    """Split <think>...</think> reasoning out of a reply. Returns
    (clean_answer, thinking_or_None). An unclosed tag takes the
    rest of the text as thinking. Any tag variant, attribute,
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
    clean = _THINK_OPEN_RE.sub("", clean)
    clean = _THINK_CLOSE_RE.sub("", clean)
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


# -- reasoning-overlap stripping (agent.py:3378-..., ported) ----------------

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
    """Is this leading paragraph a paraphrased echo of the
    reasoning? Containment of the paragraph's content tokens in
    the reasoning's token set — a paraphrase shares most of its
    content words with the plan it restates, while a genuine
    answer opening shares only the topic words."""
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
    """Decision 82: a reasoning model returns its thinking in a
    separate `reasoning_content` field AND may ALSO echo the same
    planning as raw untagged text at the start of `content` — the
    tag-only split cannot see it, so the planning leaked into the
    answer while the thinking block was also present. When the
    field is available it is the authority on what is thinking:
    a leading paragraph (or leading sentences) of the content
    that duplicates it is thinking, not answer, and is removed.
    Only LEADING text is ever stripped, at most three
    paragraphs, and an empty result keeps the original text."""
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
            parts = parts[2:]
            stripped += 1
            continue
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


# -- the reasoning call (plain-text twin of _llm_json_reasoning) -----------

def _with_system_instruction(messages: list[dict],
                             instruction: str) -> list[dict]:
    """Copy of `messages` with `instruction` appended to the
    system message (or a new system message when there is none).
    The input list is never mutated."""
    copied = [dict(m) for m in messages]
    for m in copied:
        if m.get("role") == "system":
            m["content"] = (m.get("content") or "") + "\n" + instruction
            return copied
    return ([{"role": "system", "content": instruction}] + copied)


def chat_with_reasoning(messages: list[dict], *,
                        effort: str = "high",
                        timeout_s: float | None = None,
                        max_tokens: int | None = None,
                        fallback_max_tokens: int | None = None,
                        min_interval: float | None = 0.0,
                        deadline: float | None = None,
                        chain: list[dict] | None = None,
                        call_provider_fn=None,
                        chat_fn=None) -> tuple[str, str | None, bool]:
    """Answer through the reasoning model, with a plain-chain
    fallback — the libraries twin of
    ``problem3_agent.llm.chat_with_reasoning``, driven by the p1
    chain (``problem1_rag.llm.resolve_llm_chain()``) instead of
    the agent's chain. Returns ``(content, reasoning_or_None,
    used_reasoning_model)``.

    Attempt 1: the NVIDIA reasoning entry (entry ``name ==
    "nvidia"``, else model match against NVIDIA_DEFAULT_MODEL),
    via ``shared_llm.call_provider(..., capture_reasoning=True)``
    — one attempt, bounded by ``timeout_s``. Stage B: a
    transient failure of that attempt (429 / 5xx / timeout —
    see ``shared_llm.is_transient_llm_error``) is retried ONCE
    on the same provider, bounded by the deadline when one is
    set; a deterministic failure and an OTPM 429 fall back at
    once, never retry. When the reasoning attempt ultimately
    fails, the just-failed provider is excluded from the
    fallback walk (``exclude`` on the fallback ``chat`` call)
    — the old walk re-tried it, so one failed turn called
    NVIDIA twice. Attempt 2 (any failure of attempt 1, or no
    NVIDIA key at all): the default p1 chain with the think
    instruction appended to the system message, so the trace
    can still fill from ``<think>`` tags. Raises only when both
    attempts fail — the caller then takes its honest no-LLM
    path. ``max_tokens`` (default 4096) bounds the reasoning
    attempt (reasoning + answer share it); ``fallback_max_tokens``
    bounds the fallback generation (None = the caller's normal
    generation cap, i.e. uncapped for General/Compare).

    Test seams: ``chain`` replaces the resolved chain,
    ``call_provider_fn`` replaces ``shared_llm.call_provider``
    (called with the same kwargs, ``capture_reasoning=True``),
    ``chat_fn`` replaces the p1 ``chat`` fallback.
    """
    effort = normalize_deepthink_effort(effort)
    if max_tokens is None:
        max_tokens = DEEPTHINK_REASONING_MAX_TOKENS
    if chain is None:
        from .. import llm as _p1llm
        chain = _p1llm.resolve_llm_chain()
    reasoning_model = (shared_llm.clean_env("NVIDIA_MODEL")
                       or shared_llm.NVIDIA_DEFAULT_MODEL)
    target = next((p for p in chain if p.get("name") == "nvidia"),
                  None)
    if target is None:
        target = next((p for p in chain
                       if p.get("model") == reasoning_model), None)
    if target is not None:
        msgs = _with_system_instruction(
            messages, _ANSWER_DIRECTLY_INSTRUCTION)
        if effort == "medium":
            msgs = _with_system_instruction(
                msgs, _MEDIUM_CONCISE_INSTRUCTION)
        call_fn = call_provider_fn or shared_llm.call_provider
        guarded = shared_llm.guard_prompt_size(msgs, logger)
        attempt_exc: Exception | None = None
        for _attempt_no in (0, 1):
            try:
                _timeout = timeout_s
                if _attempt_no == 1:
                    # The retry is bounded by the deadline when
                    # one is set, so it can never eat the
                    # fallback's slice; no time left means no
                    # retry at all.
                    if deadline is not None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 2.0:
                            break
                        _timeout = min(
                            timeout_s if timeout_s is not None
                            else remaining,
                            max(2.0, remaining))
                result = call_fn(
                    target, guarded, 0.0, max_tokens,
                    timeout_s=_timeout, max_attempts=1,
                    capture_reasoning=True, throttle=False,
                    min_interval=min_interval)
                if isinstance(result, tuple):
                    content, reasoning = result
                else:  # a provider fn without capture support
                    content, reasoning = result, None
                logger.info("libraries reasoning model answered via %s",
                            target.get("model"))
                return content, reasoning, True
            except Exception as exc:  # noqa: BLE001 - retry / fall back
                attempt_exc = exc
                if (_attempt_no == 0
                        and shared_llm.is_transient_llm_error(exc)):
                    logger.info("libraries reasoning model failed "
                                "transiently (%s); one bounded retry",
                                exc)
                    continue
                break
        logger.info("libraries reasoning model failed (%s); "
                    "using default chain", attempt_exc)
        # Stage B: the fallback walk must not re-try the
        # provider that just failed.
        fallback_exclude = {target["name"]}
    else:
        fallback_exclude = set()
    fallback_messages = _with_system_instruction(
        messages, _THINK_INSTRUCTION)
    if chat_fn is None:
        from .. import llm as _p1llm
        chat_fn = _p1llm.chat
    fallback_kwargs: dict = {
        "temperature": 0.0, "max_tokens": fallback_max_tokens,
        "timeout_s": timeout_s, "max_attempts": 1,
        "min_interval": min_interval, "deadline": deadline}
    if fallback_exclude:
        fallback_kwargs["exclude"] = fallback_exclude
    content = chat_fn(fallback_messages, **fallback_kwargs)
    return content, None, False


# -- one generation turn through reasoning ---------------------------------

def generate_with_reasoning(messages: list[dict], *, chat,
                            deepthink: bool = False,
                            deepthink_effort: str | None = None,
                            deadline: float | None = None,
                            system_prompt: str | None = None,
                            gen_max_tokens: int | None = None,
                            reasoning_chat=None,
                            on_token=None
                            ) -> tuple[str, str | None, str | None]:
    """One generation call, routed through reasoning when
    DeepThink is requested. Returns ``(content, thinking,
    deepthink_status)`` with the status mapping of
    ``_llm_explain`` (agent.py:1923-1928): ``"ok"`` iff the
    reasoning model answered AND sanitised thinking survives;
    ``"no_thinking"`` iff it answered without any; ``"reasoning_
    failed"`` iff it did not answer (fallback, or skipped for
    lack of time). ``thinking`` is None unless the status is
    ``"ok"`` — a fallback answer never carries a thinking block
    next to the honest note. The content is cleaned of think
    tags and reasoning overlap in every reasoning case, so no
    think text can ever pollute the citation checks downstream.

    ``chat`` is the plain injectable (``messages, **kwargs ->
    str``) used for the non-DeepThink path, the skip path, and —
    inside the default ``reasoning_chat`` — the fallback walk.
    ``reasoning_chat`` is the triple-returning seam
    (``messages, **kwargs -> (content, reasoning, used)``);
    default is :func:`chat_with_reasoning` bound to the p1 chain.
    Raises when both the reasoning attempt and the fallback
    generation fail — the caller takes its honest no-LLM path
    (``generation_failed=True``, status ``reasoning_failed``).

    Stage F10 (streaming): ``on_token``, when set, is passed
    to the PLAIN generation calls (the non-DeepThink path and
    the skip path), so the caller sees the answer's deltas in
    order as the model generates them. The reasoning path
    (``chat_with_reasoning``) takes no token callback — a
    DeepThink answer streams no tokens and rides in the
    caller's `done` payload instead.
    """
    effort = (normalize_deepthink_effort(deepthink_effort)
              if deepthink else None)
    want_reasoning = bool(deepthink) and effort != "low"
    _token_kwargs = ({"on_token": on_token}
                     if on_token is not None else {})
    if not want_reasoning:
        content = chat(messages, temperature=0.0,
                       timeout_s=_generation_timeout(deadline),
                       max_tokens=gen_max_tokens,
                       max_attempts=1, min_interval=0.0,
                       **_token_kwargs)
        return content, None, None
    timeout_s, skip = reasoning_timeout_for(deadline)
    if skip:
        # No time for a reasoning attempt: plain generation,
        # honestly reported — the turn answers plainly instead
        # of timing out.
        content = chat(messages, temperature=0.0,
                       timeout_s=_generation_timeout(deadline),
                       max_tokens=gen_max_tokens,
                       max_attempts=1, min_interval=0.0,
                       **_token_kwargs)
        return content, None, "reasoning_failed"
    fn = reasoning_chat or chat_with_reasoning
    content, reasoning, used = fn(
        messages, effort=effort, timeout_s=timeout_s,
        max_tokens=DEEPTHINK_REASONING_MAX_TOKENS,
        fallback_max_tokens=gen_max_tokens,
        min_interval=0.0, deadline=deadline)
    if reasoning:
        content = _strip_reasoning_overlap(content, reasoning)
    clean, extracted = _split_thinking(content)
    if not used:
        # Fallback answer: any <think> text the default chain
        # emitted is stripped from the content above, but it is
        # NOT surfaced as thinking — the honest note says the
        # reasoning model did not answer.
        return clean, None, "reasoning_failed"
    thinking = "\n\n".join(
        t for t in (reasoning, extracted) if t) or None
    thinking = _sanitize_thinking(thinking, messages,
                                  echo_ref=system_prompt)
    status = "ok" if thinking else "no_thinking"
    return clean, thinking, status
