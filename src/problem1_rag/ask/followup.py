"""Problem 1 — ask pipeline: follow-up rewriting.

Split out of ``app.py`` (Phase 4 refactor, 2026-12-10). Follow-up detection/rewriting (``_is_follow_up`` /
``_rewrite_follow_up`` + the single-policy guard), cross-lingual question translation and the glued-query variant. Moved whole, no behavior change.
"""

from __future__ import annotations

import re
from .. import llm
from ..embeddings import (
    ARABIC_STOPWORDS,
    STOPWORDS,
    tokenize,
)
from ..library_meta import question_language as _question_language
from ..logging_config import logger

from .context import (
    _history,
    _remaining_timeout,
    store,
)



# Words/phrases that refer back to the previous turn instead of naming a
# topic of their own. "second"/"one" are the Q4 markers; "it"/"that"
# cover the common "what about that?" shape. Arabic equivalents are in
# STEMMED form (see embeddings._stem_arabic): "الثاني" (the second
# one) -> ثاني, "الأول" (the first) -> اول, "الجزء" (the part) ->
# جزء, "الآخر" (the other) -> اخر. tokenize() already removes
# stopwords, so هذا/ذلك need no entry here.
_REFERENCE_WORDS = {
    "second", "first", "other", "another", "that", "it", "this",
    "those", "them", "they", "he", "she", "its", "there", "one",
    # Arabic forms in STEMMED form (see embeddings._stem_arabic):
    # "الثاني" -> ثاني, "الأول" -> اول, "الجزء" -> جزء,
    # "الآخر" -> اخر. tokenize() returns stems, so the unstemmed
    # forms would never match here.
    "ثاني", "اول", "جزء", "اخر", "اخري",
}



def _is_follow_up(question: str, history=None) -> bool:
    """True when the question only makes sense against the previous turn.

    Requires history, a short question (< 12 words), and no topic
    tokens of its own — i.e. after removing stopwords and reference
    words ("second", "one", "that", "it", ... / "الثاني", "الجزء",
    ...), nothing is left.
    Standalone questions such as Q7 ("maternity leave policy") and
    Q8 ("how many days of sick leave") and Q10 ("weather in Cairo
    tomorrow") all have topic tokens, so they are never rewritten —
    they must still abstain/refuse or answer on their own terms.
    A question with topic tokens does not need rewriting: retrieval
    already works on those tokens.

    Arabic note: the conjunction و attaches to the next word
    ("وماذا عن الجزء الثاني؟"), so a token starting with و is also
    checked with the و stripped — "وماذا" counts as the question
    word "ماذا", not as a topic token.

    `history` defaults to the module-level (anonymous) history;
    the ask endpoint passes the caller's own list (decision 70).
    """
    history = _history if history is None else history
    if not history:
        return False
    if len(question.split()) >= 12:
        return False
    topic_tokens = []
    for t in tokenize(question):
        # Leading و (conjunction prefix): check the bare word too.
        bare = t[1:] if t.startswith("و") and len(t) > 2 else t
        if (bare in STOPWORDS or bare in ARABIC_STOPWORDS
                or bare in _REFERENCE_WORDS):
            continue
        topic_tokens.append(t)
    return not topic_tokens



def _rewrite_follow_up(question: str, history=None, user_store=None,
                       deadline: float | None = None):
    """Rewrite a follow-up into a standalone question for retrieval.

    LLM path (temperature 0): resolve the reference against the previous
    Q/A. Deterministic fallback (no key, or LLM error): prepend the
    previous question, which carries the topic terms retrieval needs.
    Returns the rewritten question; the caller keeps the original for
    the response, history and generation prompt.

    `history` / `user_store` default to the module-level anonymous
    ones; the ask endpoint passes the caller's own (decision 70).

    Ambiguous follow-ups (decision 35): when the previous answer
    covers the referenced part for more than one policy or document,
    the rewrite must NOT narrow to one of them — it asks about that
    part in each of them, naming each one, so the answer covers both
    (the Dec 2 regression: the rewrite picked the Arabic policy's
    5 days and the 7-day English figure was lost). The Dec 3 live
    run showed the prompt alone does not hold: the model read "the
    second one" as the second policy listed in the previous answer
    and rewrote to "... in arabic-leave-policy.txt?". Two defences:
    the prompt now names that trap explicitly, and
    `_rewrite_names_single_policy` deterministically rejects any
    rewrite that narrows to one policy/document the previous
    question never named, falling back to the deterministic rewrite.
    """
    prev = (history if history is not None else _history)[-1]
    if llm.available():
        try:
            rewritten = llm.chat([
                {"role": "system", "content": (
                    "Rewrite the follow-up question as a single standalone "
                    "question, using the previous question and answer to "
                    "resolve any reference. If the follow-up refers to a "
                    "numbered part of the previous question (for example "
                    "'the second one'), ask specifically about that part of "
                    "the previous question. A word like 'second', 'first' "
                    "or 'other' refers to the parts of the previous "
                    "question — never to the order of policies, documents "
                    "or figures listed in the previous answer. Never name "
                    "a single policy or document in the rewritten question; "
                    "if the part it refers to was answered for more than "
                    "one policy or document, the rewrite must cover all of "
                    "them. "
                    "Return only the rewritten question, nothing else.")},
                {"role": "user", "content": (
                    f"Previous question: {prev['question']}\n"
                    f"Previous answer: {prev['answer']}\n"
                    f"Follow-up question: {question}")},
            ], max_tokens=128,
               timeout_s=_remaining_timeout(deadline, cap=15.0),
               max_attempts=1, min_interval=0.0).strip()
            # A sane rewrite is one short question; anything else is a
            # model slip — fall through to the deterministic expansion.
            if rewritten and len(rewritten.split()) <= 25 and "?" in rewritten:
                if _rewrite_names_single_policy(rewritten, prev["question"],
                                                user_store):
                    logger.info(
                        "follow-up rewrite narrowed to one policy/doc, "
                        "using deterministic: %r", rewritten)
                else:
                    return rewritten
        except Exception as exc:  # LLM error: fall back, never fail the ask
            logger.info("follow-up LLM rewrite failed, using deterministic: %s", exc)
    return f"{prev['question']} {question}"



# Matches a single-policy qualifier ("in the Arabic Leave Policy",
# "the English policy") — used by the guard below. A rewrite may
# only name a policy/document the previous question itself named.
_POLICY_QUALIFIER = re.compile(r"\b(arabic|english)\b.{0,20}\bpolicy\b", re.IGNORECASE)



def _rewrite_names_single_policy(rewrite: str, prev_question: str,
                                 user_store=None) -> bool:
    """True when the rewrite narrows to ONE policy/document that the
    previous question never named.

    The Dec 2 / Dec 3 Q4 failure mode, twice in a row: the rewrite
    model resolved "the second one" to the second policy listed in
    the previous answer ("... in the Arabic Leave Policy?",
    "... in arabic-leave-policy.txt?") instead of the second part
    of the previous question. A rewrite is a restatement of the
    previous question, so naming a policy/document the previous
    question never named is a model slip by construction — the
    caller then falls back to the deterministic rewrite, which
    keeps the question general and lets generation answer for
    every policy (see the SYSTEM_PROMPT rule in prompts.py).

    Only a SINGLE named policy/document triggers this: a rewrite
    that names both policies ("in both the English leave policy
    and the Arabic leave policy") is the desired outcome and
    passes through.

    `user_store` defaults to the module-level (anonymous) store;
    the ask endpoint passes the caller's own (decision 70).
    """
    prev = prev_question.lower()
    rw = rewrite.lower()
    # Indexed document filenames named in the rewrite but not in the
    # previous question — exactly one is a narrowing, two is the
    # both-policies rewrite.
    named_docs = {doc["doc_id"].lower()
                  for doc in (user_store if user_store is not None
                              else store).documents()
                  if doc["doc_id"].lower() in rw
                  and doc["doc_id"].lower() not in prev}
    if len(named_docs) == 1:
        return True
    # Single-policy qualifiers ("in the Arabic Leave Policy") —
    # exactly one language named is a narrowing; both is fine.
    named_policies = {m.group(1).lower()
                      for m in _POLICY_QUALIFIER.finditer(rw)
                      if m.group(0).lower() not in prev}
    if len(named_policies) == 1:
        return True
    return False



# Decision 66-fix-2: cross-lingual retrieval. P1 retrieval is
# token matching over hashed bag-of-words embeddings, so an
# Arabic question has zero overlap with English chunks (and
# vice versa) — live, "عايز رود ماب" abstained against an
# English document while the same question in English answered
# fine. The fix is fallback-only query translation: when the
# first retrieval abstains, translate the question to the other
# language and retry retrieval once. No static word lists, no
# hardcoded question patterns — the LLM does the translation,
# so it generalises to any question.


def _translate_question(question: str,
                        deadline: float | None = None) -> str | None:
    """Translate the question to the other language (ar <-> en).

    Only called when the first retrieval abstained. Returns the
    translation, or None when there is no key, the LLM call
    fails, the reply is empty, or the translation is identical
    to the input — in all those cases the caller abstains exactly
    as before. Translation never fails the ask.

    §88: the translation rides the FAST utility model
    (allam-2-7b, its own pool, ~1 s) first, not the main chain
    — the live Documents-pill failure was an Arabic question
    against English docs whose translation went through the
    main chain and died in the OTPM waits, so retrieval never
    bridged the language gap and the question abstained. When
    the primary is not Groq, chat_utility IS the main chain,
    so this is the same call; when the utility call fails it
    falls back to the main chain itself, and the explicit
    chat() below is the last resort.
    """
    if not llm.available():
        return None
    target = "en" if _question_language(question) == "ar" else "ar"
    target_name = "English" if target == "en" else "Arabic"
    messages = [
        {"role": "system", "content": (
            f"Translate the following question into {target_name}. "
            "Output only the translation, no explanation, "
            "no quotation marks.")},
        {"role": "user", "content": question},
    ]
    translated = None
    for call in (llm.chat_utility, llm.chat):
        try:
            translated = call(
                messages, max_tokens=128,
                timeout_s=_remaining_timeout(deadline, cap=15.0),
                max_attempts=1, min_interval=0.0).strip()
            break
        except Exception as exc:  # LLM error: try the next call
            logger.info("question translation via %s failed: %s",
                        getattr(call, "__name__", call), exc)
    if not translated or translated == question:
        return None
    return translated



def _glued_query(question: str) -> str | None:
    """One extra retrieval query: every adjacent pair of content
    tokens glued into a single token ("road map" -> "roadmap").

    Decision 66-fix-2b: a model may translate a borrowed compound
    as two words while the document spells it as one — hashed
    bag-of-words retrieval then scores 0.000 for the split form
    (verified: "I want a road map" scores 0.000 against the
    roadmap chunk, "I want a roadmap" scores 0.205). Gluing
    adjacent tokens is a general mechanism, not a word list: it
    bridges ANY split compound, in either language direction, and
    the unglued translation is still tried first, so a glued
    variant can only add matches, never remove them. Returns None
    when the question has fewer than two content tokens."""
    tokens = tokenize(question)
    if len(tokens) < 2:
        return None
    return " ".join(a + b for a, b in zip(tokens, tokens[1:]))
