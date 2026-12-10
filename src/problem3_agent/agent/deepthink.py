"""DeepThink machinery for the agent package.

Split out of agent.py in Phase 6 (2026-12-10) -- pure move,
no behavior change. See docs/refactor-20261209.md.
"""

from __future__ import annotations

import re
import time
from ..modes import (MODE_MARKERS, deepthink_allowed, normalize_mode,
                    search_allowed)
from .. import llm
from .common import _chain_walk_timeout
from .repair import (
    _FENCE_RE,
    _WORD_RE,
    _dominant_script,
    _mask_protected_spans,
    _question_script,
    _script_of_char,
    _split_thinking,
    _strip_citation_markers,
)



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
    if question_script is None:
        return False
    return _language_mismatch_expected(
        question_script == "arabic", reply)


def _language_mismatch_expected(expected_ar: bool,
                               reply: str) -> bool:
    """Stage F10: the same whole-reply mismatch test, but the
    expected language is given directly (the session language)
    instead of derived from the current question — an Arabic
    session whose latest question happens to be English words
    ("What is photosynthesis?") still expects an Arabic reply,
    and an English reply to it IS a mismatch. `expected_ar`
    True means Arabic is expected, False means English."""
    reply_script = _dominant_script(reply)
    if reply_script is None:
        return False
    return reply_script != ("arabic" if expected_ar else "latin")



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
