"""Arabic repair engine for the agent package.

Split out of agent.py in Phase 6 (2026-12-10) -- pure move,
no behavior change. See docs/refactor-20261209.md.
"""

from __future__ import annotations

import re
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
from problem1_rag.logging_config import Timer, logger, new_trace_id
from problem1_rag.libraries.normalize import (
    normalize_arabic_spelling, normalize_one_line)

# Phase 7b: intent is decided by STRUCTURAL signals, not phrase
# lists. The intent vocabulary below is a small set of verb/noun
# STEMS (single tokens, matched morphologically after stripping
# prefixes and inflections — see router._stem_of) plus the
# structural patterns in router.py (a request verb + a
# first-person object + a question-count noun; a question
# shape). Multi-word phrases like "give me questions" /
# "help me study" / "tell me about" are NOT listed — they are
# recognised by their structure (verb + pronoun + noun /
# interrogative + topic), so unlisted paraphrases generalise
# instead of being memorised. The old lists were 19 quiz + 20
# plan + 30 explain phrases; the new vocabulary is 8 quiz verb
# stems + 14 quiz nouns + 13 plan stems + 16 explain verb
# stems + 8 interrogatives.
#
# Quiz: NO bare stem triggers it — "quiz" / "test" as a bare
# noun mis-routes ("I want the latest quiz results" is not a
# quiz request; "I have a test on Friday" is not one either).
# A quiz is recognised only by structure (see
# router._is_quiz_request): a quiz verb with a first-person
# object ("quiz me", "اختبرني"), a request verb + "me" + a
# question-count noun ("give me one question"), a creation
# verb + a quiz noun as its direct object ("make a quiz"), or
# a quiz noun as a phrase head ("أسئلة عن X").
# Form VIII verbs (اختبر / امتحن / اختصر) drop their leading ا
# in the present tense ("يختبر" = ي + ختبر), so both the
# imperative stem ("اختبر") and the present stem ("ختبر") are
# listed; the same for "اسال" (imperative) / "سال" (present of
# "يسأل"). "اسيل" is the normalised spelling of the variant
# "اسئل".
_QUIZ_VERB_STEMS = ("quiz", "test", "ask", "examine",
                    "اختبر", "ختبر", "امتحن", "متحن",
                    "اسال", "سال", "اسيل")
_QUIZ_NOUNS = ("quiz", "quizzes", "test", "tests", "mcq", "mcqs",
               "question", "questions",
               "سؤال", "اسئلة", "اسئله", "اختبار", "امتحان", "كويز")
# Request / creation verbs for the §88-style rule (a closed verb
# class, not phrases): the verb that asks for or creates the
# quiz. "want" is deliberately NOT one — "I want to ask a
# question" asks a question (explain), it does not ask to BE
# quizzed (the "me" is load-bearing, §88).
_REQUEST_VERBS_EN = ("give", "ask", "show", "make", "create",
                     "generate", "prepare")
_REQUEST_VERBS_AR = ("اعطني", "اسالني", "اسئلني", "اعمل",
                     "اعملي", "جهز", "حضر", "اطرح")
# Plan: the plan NOUN (a noun naming the thing) triggers by
# itself, morphologically matched — "plan" / "schedule" /
# "خطة" / "جدول", and the verb "to plan" ("خطط").
_PLAN_STEMS = ("plan", "plans", "planned", "planning",
               "schedule", "schedules", "scheduled",
               "timetable", "roadmap", "routine",
               "خطه", "خطط")
# "جدول" is ambiguous — a schedule (plan) or a table ("الجدول
# الدوري" / the periodic table) — so it never triggers a plan
# by itself. It counts only when qualified: with a study word
# ("جدول دراسة" / "جدول مذاكرة" / "جدول مراجعة") or after a
# request verb ("اعمل جدول" / "make a schedule"). See
# router._has_plan_signal.
_PLAN_TABLE_STUDY_WORDS = ("دراسه", "مذاكره", "مراجعه")
# Explain: the explain VERB (an imperative verb) triggers by
# itself, morphologically matched — plus question-shape (see
# router._is_question_shape) and the phrasal verbs "go over" /
# "walk through" / "talk through" (a verb + its particle is one
# lexical verb, not a phrase list). "walk" / "go" / "talk" alone
# never trigger ("walk to school" is not an explanation).
_EXPLAIN_VERB_STEMS = ("explain", "define", "teach", "summarize",
                       "summarise", "clarify",
                       "اشرح", "اشرحي", "عرف", "علم", "فهم",
                       "لخص", "شرح", "اختصر", "ختصر", "وضح")
_EXPLAIN_PHRASAL = ("go over", "walk through", "talk through")
# Interrogatives for question-shape (a closed particle class).
_QUESTION_WORDS_EN = ("what", "how", "why", "when", "where",
                      "who", "which")
_QUESTION_WORDS_AR = ("هل", "ما", "ماذا", "كيف", "لماذا",
                      "متي", "اين", "من")



def _norm_ar(text: str) -> str:
    """Normalize Arabic spelling for keyword matching: Egyptian
    Arabic writes ة as ه and ى as ي ("خطه" for "خطة"), and أ/إ/آ
    as ا — without this, "عايز خطه دراسه للكتاب دا" misses the
    study-plan keywords and falls through to the LLM router.
    Applied to the message AND the keyword lists, so both sides
    match; the original text (and the extracted topic) is never
    rewritten. Phase 1: shared with free_router._norm in
    normalize.normalize_arabic_spelling."""
    return normalize_arabic_spelling(text)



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


def session_language_rule(lang: str) -> str:
    """Stage F10: the session-context version of
    _LANGUAGE_RULE — the language is NAMED explicitly
    ("Arabic" / "English"), because it comes from the whole
    session, not from the current message: a session that has
    been Arabic throughout still wants an Arabic reply when
    the latest message happens to be English words. Same
    guards as _LANGUAGE_RULE (no third language, technical
    terms stay English in Arabic prose)."""
    name = "Arabic" if lang == "Arabic" else "English"
    if name == "Arabic":
        return (
            "Language rule: answer in the SAME language as the "
            "conversation — the conversation has been in Arabic, "
            "so answer fully in Arabic, even if the latest "
            "message is in English words. If the message is "
            "Arabic, answer fully in Arabic. Do not switch "
            "languages. Write ONLY in Arabic and English — no "
            "Chinese, Japanese, Russian, or any other language "
            "anywhere in the answer, not even a single word. "
            "When the message mixes Arabic with English technical "
            "terms, answer in Arabic prose and keep the technical "
            "terms in English in their standard form — never "
            "translate a technical term or an acronym into Arabic.")
    return (
        "Language rule: answer in the SAME language as the "
        "conversation — the conversation has been in English, "
        "so answer fully in English, even if the latest message "
        "is in Arabic words. If the message is English, answer "
        "fully in English. Do not switch languages. Write ONLY "
        "in Arabic and English — no Chinese, Japanese, Russian, "
        "or any other language anywhere in the answer, not even "
        "a single word.")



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
_GROUNDED_FORMAT_BODY = (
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
_GROUNDED_FORMAT = _LANGUAGE_RULE + " " + _GROUNDED_FORMAT_BODY


def grounded_format(lang: str) -> str:
    """Stage F10: _GROUNDED_FORMAT with the session language
    rule in place of the message language rule — a grounded
    reply in an Arabic session must not carry both "answer in
    Arabic (session)" and "answer in the language of the
    message" when the message itself is English words."""
    return session_language_rule(lang) + " " + _GROUNDED_FORMAT_BODY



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
    reply against its reasoning (decision 82). Phase 1: shared
    with libraries.reasoning._norm_text in
    normalize.normalize_one_line."""
    return normalize_one_line(s)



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



# The intent tokens for the subject scaffold (§102): every
# stem and structural verb above, so an intent word is
# scaffolding (never a subject) — "اعمل خطة" still inherits the
# session topic, "اشرح أكتر" still does, and "اختبرني" still
# does. The generic request verbs live in
# _SUBJECT_SCAFFOLD_EXTRA (unchanged).
_INTENT_TOKENS = _scaffold_tokens(
    _QUIZ_VERB_STEMS + _QUIZ_NOUNS + _REQUEST_VERBS_EN
    + _REQUEST_VERBS_AR + _PLAN_STEMS + _EXPLAIN_VERB_STEMS
    + _EXPLAIN_PHRASAL + _QUESTION_WORDS_EN + _QUESTION_WORDS_AR)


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
    # Phase 7b: intent-adjacent words the old phrase lists used
    # to contribute to _INTENT_TOKENS (so _message_subject_tokens
    # treated them as scaffolding, never a subject) but the new
    # stem sets do not — "study" / "دراسه" / "مذاكره" /
    # "مراجعه" (from "study plan" / "خطة دراسة"), "about" (from
    # "tell me about"), "practice" / "multiple" / "choice"
    # (from "practice questions" / "multiple choice"), "meaning"
    # / "summary" / "sum" (from "meaning of" / "summary" /
    # "sum up"), "myself" (from "test myself"), "ready" (from
    # "get ready for"), "stuck" (from "stuck on"), "استعد" /
    # "تحضير" (from "استعد للامتحان" / "التحضير للامتحان"),
    # "تلخيص" / "ملخص" / "معني" / "جواب" (from "تلخيص" /
    # "ملخص" / "ما معنى" / "سؤال وجواب"). Without these,
    # "عايز خطه دراسه للكتاب دا" reads "دراسه" as a new subject
    # and routes a plan with a bogus topic instead of clarifying.
    "about", "choice", "meaning", "multiple", "myself",
    "practice", "ready", "revision", "stuck", "study", "sum",
    "summary", "استعد", "تحضير", "تلخيص", "جواب", "معني",
    "ملخص", "دراسه", "مذاكره", "مراجعه",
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
    from . import _llm_json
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
