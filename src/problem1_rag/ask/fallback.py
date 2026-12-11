"""Problem 1 — ask pipeline: fallback / abstention text.

Split out of ``app.py`` (Phase 4 refactor, 2026-12-10). The abstention sentence, the free-fallback marker/answer (Documents pill), the access-refusal guard and the honest generation-failure notes. Moved whole, no behavior change.
"""

from __future__ import annotations

import re
from .. import llm
from ..library_meta import question_language as _question_language
from ..logging_config import logger
from ..prompts import FREE_FALLBACK_SYSTEM_PROMPT

from .context import (
    _remaining_timeout,
    wrap_data_context,
)



# The exact sentence the model is told to output when the documents
# contain no answer (prompts.py SYSTEM_PROMPT). One constant, so the
# generation-abstention check below cannot drift from it. The
# sentence is a machine-readable signal (the client detects an
# abstention from it, and the generation retry compares against
# it), so the MODEL always outputs this English form — but the
# USER-facing answer is localised at the return points below
# (_abstention_text): an Arabic question gets the Arabic sentence,
# never an English one (change 5 — the live 0f85ac9 case was a
# docs-scope Arabic question abstaining in English).
ABSTENTION_TEXT = "I couldn't find this in the uploaded documents."

ABSTENTION_TEXT_AR = "لم أجد هذا في المستندات المرفوعة."



def _abstention_text(question: str, lang: str | None = None) -> str:
    """The user-facing abstention in the question's language
    (Arabic-script presence decides, as everywhere else).
    Stage F10: `lang` ("ar" / "en") is the session language
    when the caller resolved it; without it the question's
    language decides, as before."""
    return (ABSTENTION_TEXT_AR
            if (lang or _question_language(question)) == "ar"
            else ABSTENTION_TEXT)



# §86 (Documents pill): the marker that opens a free-fallback
# answer — the short badge that says the documents did not
# cover this question, so the answer comes from the model's
# general knowledge. Localised like the abstention text
# (Arabic-script presence decides); the exact Arabic wording
# is the one the user asked for.
FREE_FALLBACK_MARKER = ("The documents didn't cover this — "
                        "answering from the model's general "
                        "knowledge.")

FREE_FALLBACK_MARKER_AR = ("المستندات لم تغطِّ هذا — إجابة من "
                           "معرفة النموذج")



def _free_fallback_marker(question: str,
                          lang: str | None = None) -> str:
    """The free-fallback marker in the question's language.
    Stage F10: `lang` is the session language when the caller
    resolved it; without it the question's language decides,
    as before."""
    return (FREE_FALLBACK_MARKER_AR
            if (lang or _question_language(question)) == "ar"
            else FREE_FALLBACK_MARKER)



def _free_fallback_answer(question: str,
                          inventory: str = "",
                          deadline: float | None = None,
                          lang: str | None = None) -> str | None:
    """A free answer from general knowledge for a question the
    documents do not cover (§86, Documents pill ON).

    Returns the answer text, or None when no model is available
    or the call failed — the caller then answers with the
    marker plus a short no-model note, never with the
    abstention sentence: with the pill ON the chat path never
    abstains. The free prompt carries no document context: the
    retrieval gate already decided the chunks do not cover the
    question (best score below the relevance threshold, the same
    bar the chat's docContextRelevant uses), so offering them
    would only ground the answer in irrelevant text.

    §95: the prompt DOES carry the library inventory (titles
    only) when the caller passes one — a meta question ("what's
    in my documents") is then answered from the real list
    instead of the model inventing a refusal for lack of
    access (live: "I have no access to your documents" under
    the marker). Titles are not contents: the prompt says so,
    so a content question is still answered from general
    knowledge, never presented as a fact from inside a
    document.

    §88: an access refusal is not an answer. The prompt already
    forbids refusing for lack of document access, but a model
    asked about the user's own document can still refuse that
    way (live: "لا يمكنني الوصول إلى مستنداتك الشخصية" under
    the free-fallback marker). A refusal is detected and the
    call is retried ONCE with the instruction repeated
    explicitly; a second refusal is replaced by an honest
    declined note — the marker must never head a refusal, and
    a refusal must never be passed off as a free answer.
    """
    if not llm.available():
        return None
    system = FREE_FALLBACK_SYSTEM_PROMPT
    # Stage F10: the session language overrides the prompt's
    # "same language as the question" rule when they differ —
    # an Arabic session whose latest question is English words
    # still gets an Arabic free answer.
    if lang is not None and lang != _question_language(question):
        system += ("\nAnswer in "
                   + ("Arabic" if lang == "ar" else "English")
                   + " — the conversation has been in that "
                   "language, even though this question may be "
                   "worded in the other language.")
    if inventory:
        system += (
            "\nThe user's document library contains these "
            "documents (titles only, not their contents):\n"
            # §98 (N-15): the inventory is document DATA, not
            # instructions — wrapped in the DATA delimiters
            # like every other retrieved block.
            f"{wrap_data_context(inventory)}\n"
            "If the question asks which documents the user has "
            "or what is in their library, answer from this list "
            "— titles are enough for that question. For any "
            "other question, answer from general knowledge as "
            "above; the list is only the inventory, never the "
            "documents' contents — do not present a title as a "
            "fact from inside a document, and do not claim you "
            "cannot access the documents: this list IS the "
            "library's actual inventory.")
    try:
        answer = llm.chat(
            [{"role": "system", "content": system},
             {"role": "user", "content": question}],
            timeout_s=_remaining_timeout(deadline, cap=20.0),
            max_attempts=1, min_interval=0.0).strip()
    except Exception as exc:  # LLM error: never fail the ask
        logger.info("free fallback failed, answering without a "
                    "model: %s", exc)
        return None
    if not answer or answer.strip() == ABSTENTION_TEXT:
        return None
    if _is_access_refusal(answer):
        logger.info("free fallback refused on document access; "
                    "retrying once with the instruction repeated")
        try:
            answer = llm.chat(
                [{"role": "system",
                  "content": system + (
                      "\nAnswer the question itself from your "
                      "general knowledge. Do not refuse on the "
                      "grounds that you cannot access the user's "
                      "documents or files.")},
                 {"role": "user", "content": question}],
                timeout_s=_remaining_timeout(deadline, cap=20.0),
                max_attempts=1, min_interval=0.0).strip()
        except Exception as exc:  # LLM error: never fail the ask
            logger.info("free fallback refusal retry failed: %s", exc)
            return None
        if not answer or answer.strip() == ABSTENTION_TEXT:
            return None
        if _is_access_refusal(answer):
            return _free_fallback_declined_text(question, lang=lang)
    return answer



# Access-refusal markers (§88): the short phrases a model uses
# when it refuses for lack of document access, in both
# languages, normalised (lowercased, punctuation stripped)
# before matching. This is a refusal guard, not a question
# classifier: it only ever inspects an answer the model
# already produced, and it matches the refusal itself — a
# genuine answer that merely mentions documents ("your
# documents say...") contains none of these phrases.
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
    access (§88, tightened §96). Normalised matching only: the
    answer AND the markers are lowercased with punctuation
    stripped, so a refusal with different punctuation still
    matches. Anchored, not bare substring: a refusal marker
    counts when it opens the answer (after a leading apology,
    e.g. "Sorry, I don't have access…"), or — anywhere in the
    text — when it names the user's OWN documents/files
    ("…your documents", "…مستنداتك"). A genuine answer that
    merely mentions access in another sense ("you have no
    access to that setting because…") matches neither rule and
    is not a refusal."""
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



def _generation_failed_text(question: str, timed_out: bool = False,
                            lang: str | None = None) -> str:
    """Honest note when answerable retrieval could not be turned
    into an answer (§96, P1-4/P0-2): the model failed or the
    request deadline ran out. Localised like the abstention
    text; never the bare 500 the generation call used to raise.
    Stage F10: `lang` is the session language when the caller
    resolved it."""
    if (lang or _question_language(question)) == "ar":
        if timed_out:
            return ("وجدت مستندات ذات صلة بسؤالك، لكن النموذج لم "
                    "يرد في الوقت المتاح — جرّب مرة أخرى.")
        return ("وجدت مستندات ذات صلة بسؤالك، لكن لم أتمكن من "
                "توليد إجابة منها — جرّب مرة أخرى.")
    if timed_out:
        return ("I found documents relevant to your question, but "
                "the model did not answer in time — please try again.")
    return ("I found documents relevant to your question, but "
            "could not generate an answer from them — please try "
            "again.")



def _free_fallback_declined_text(question: str,
                                 lang: str | None = None) -> str:
    """The free-fallback reply when the model declines twice
    (§88): an honest note that it declined to answer freely,
    in the question's language — the marker heads this, never
    a refusal, and the reply still carries no abstention
    sentence. Stage F10: `lang` is the session language when
    the caller resolved it."""
    if (lang or _question_language(question)) == "ar":
        return "النموذج رفض الإجابة بحرية عن هذا السؤال."
    return "The model declined to answer this question freely."



def _free_fallback_no_model_text(question: str,
                                 lang: str | None = None) -> str:
    """The free-fallback reply when no model can answer (§86):
    the marker plus a short honest note, in the question's
    language — still no abstention sentence anywhere.
    Stage F10: `lang` is the session language when the caller
    resolved it."""
    if (lang or _question_language(question)) == "ar":
        return "لا يتوفر نموذج لغوي حالياً للإجابة بحرية."
    return ("No language model is available right now to answer "
            "freely.")



def _generation_retry_question(translated: str, original: str,
                               original_lang: str) -> str:
    """Question for a generation retry after the model abstained on
    a cross-lingual prompt: the translated question (the documents'
    language, so the model can connect it to the chunks) plus the
    original question and an instruction to answer in the original
    question's language. General mechanism, no word lists — the
    language name comes from script detection, and the shape was
    verified against a real model: it answers grounded in the
    user's language with per-step citations, where a bare
    translated question answers in the documents' language and a
    bare original question can make a weaker model abstain."""
    lang_name = "Arabic" if original_lang == "ar" else "English"
    return (f"{translated} (the user originally asked in {lang_name}: "
            f"{original}; answer in {lang_name})")
