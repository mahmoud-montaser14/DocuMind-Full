"""Libraries phase 5 — grounded RAG orchestration tests (no network).

Mocked providers (FakeProvider) + a fake LLM chat: covers the
grounded answer with citations, insufficient-evidence abstention,
no-results abstention, ungrounded-claim repair/strip, partial
provider failure in the RAG path, LLM-unavailable honesty, and
the uncited-answer flag. Deterministic: semantic scores are
pinned to zero via `embed_fn` so ranking rests on lexical signal.
"""
import asyncio
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries.providers import LibraryProviderError
from problem1_rag.libraries.rag import answer_from_libraries
from problem1_rag.libraries.schema import LibraryResult
from tests.problem1_rag.test_libraries_service import (
    FakeProvider, _service, _settings,
)

QUERY = "ما هي شروط صحة البيع؟"
RELEVANT = LibraryResult(
    source_library="shamela", book_id="6336",
    book_title="التحبير شرح التحرير", author="المرداوي",
    volume=3, page=1056, printed_page=1056,
    text="شروط صحة البيع سبعة عند الفقهاء.",
    source_url="https://shamela.ws/book/6336/1055",
    citation_status="verified")
OFF_TOPIC = LibraryResult(
    source_library="turath", book_id="2", book_title="كتاب النجوم",
    author="آخر", page=3, text="حديث عن النجوم والكواكب البعيدة.",
    source_url="https://app.turath.io/book/2",
    citation_status="verified")


def _zero_embed(texts):
    return [np.zeros(4) for _ in texts]


def _run(coro):
    return asyncio.run(coro)


def _chat_ok(messages, **kwargs):
    return "شروط صحة البيع سبعة عند الفقهاء [L1]."


def test_grounded_answer_with_citations():
    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[RELEVANT]),
        turath=FakeProvider("turath", _settings(), results=[OFF_TOPIC]))
    out = _run(answer_from_libraries(
        question=QUERY, chat=_chat_ok, chat_available=True,
        service=service, embed_fn=_zero_embed))
    assert out["mode"] == "libraries"
    assert out["abstained"] is False
    assert "[L1]" in out["answer"]
    assert out["citations_verified"] is True
    assert out["insufficient_evidence"] is False
    assert len(out["citations"]) == 2  # both candidates are evidence
    assert out["citations"][0]["evidence_id"] == "L1"
    assert "التحبير شرح التحرير" in out["citations"][0]["citation"]
    assert out["retrieved"][0]["source_library"] == "shamela"
    assert out["retrieved"][0]["relevance_score"] > 0
    assert out["best_score"] > 0.10
    assert out["partial_failure"] is False
    assert out["providers"]["shamela"]["status"] == "success"
    assert out["providers"]["turath"]["status"] == "success"


def test_insufficient_evidence_abstains_explicitly():
    service = _service(
        turath=FakeProvider("turath", _settings(), results=[OFF_TOPIC]))
    calls = []
    out = _run(answer_from_libraries(
        question=QUERY, chat=lambda m, **k: calls.append(m) or "x [L1].",
        chat_available=True, service=service, embed_fn=_zero_embed))
    assert out["abstained"] is True
    assert out["insufficient_evidence"] is True
    assert "غير كافية" in out["answer"]
    assert out["citations"] == []
    assert calls == []  # the LLM is never asked to guess
    assert out["retrieved"]  # what WAS found rides along, transparently


def test_no_results_abstains():
    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[]),
        turath=FakeProvider("turath", _settings(), results=[]))
    out = _run(answer_from_libraries(
        question=QUERY, chat=_chat_ok, chat_available=True,
        service=service, embed_fn=_zero_embed))
    assert out["abstained"] is True
    assert "لم يعثر" in out["answer"]
    assert out["retrieved"] == []


def test_ungrounded_claim_is_repaired_then_stripped():
    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[RELEVANT]))
    calls = []

    def _chat_bad(messages, **kwargs):
        calls.append(messages)
        return "الجواب هو كذا [L99] بلا دليل."

    out = _run(answer_from_libraries(
        question=QUERY, chat=_chat_bad, chat_available=True,
        service=service, embed_fn=_zero_embed))
    assert "[L99]" not in out["answer"]
    assert "أُزيلت" in out["answer"]
    assert out["citations_verified"] is False
    # One expansion call (§4) precedes generation + repair.
    assert len(calls) == 3
    assert "فقط هذه الإشارات" in calls[2][-1]["content"]


def test_repair_retry_accepts_corrected_citations():
    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[RELEVANT]))
    state = {"n": 0}

    def _chat_fix(messages, **kwargs):
        state["n"] += 1
        if state["n"] == 1:
            return "الجواب [L99]."
        return "الجواب الصحيح [L1]."

    out = _run(answer_from_libraries(
        question=QUERY, chat=_chat_fix, chat_available=True,
        service=service, embed_fn=_zero_embed))
    assert "[L99]" not in out["answer"]
    assert "[L1]" in out["answer"]
    assert out["citations_verified"] is True


def test_partial_provider_failure_in_rag_path():
    relevant_turath = LibraryResult(
        source_library="turath", book_id="842",
        book_title="كتاب البيع", author="ابن قدامة",
        volume=1, page=50, printed_page=50,
        text="شروط صحة البيع سبعة عند الفقهاء.",
        source_url="https://app.turath.io/book/842",
        citation_status="verified")
    service = _service(
        shamela=FakeProvider(
            "shamela", _settings(),
            error=LibraryProviderError("shamela", "unavailable")),
        turath=FakeProvider("turath", _settings(),
                            results=[relevant_turath]))
    out = _run(answer_from_libraries(
        question=QUERY, chat=_chat_ok, chat_available=True,
        service=service, embed_fn=_zero_embed))
    # The working provider's evidence still grounds an answer…
    assert out["abstained"] is False
    assert "[L1]" in out["answer"]
    # …but the outage is honestly disclosed, in the answer and
    # in the payload — never silently swallowed.
    assert out["partial_failure"] is True
    assert "المكتبة الشاملة" in out["answer"]
    assert out["providers"]["shamela"]["status"] == "error"


def test_total_outage_abstains_with_provider_note():
    service = _service(
        shamela=FakeProvider(
            "shamela", _settings(),
            error=LibraryProviderError("shamela", "down")),
        turath=FakeProvider(
            "turath", _settings(),
            error=LibraryProviderError("turath", "down")))
    out = _run(answer_from_libraries(
        question=QUERY, chat=_chat_ok, chat_available=True,
        service=service, embed_fn=_zero_embed))
    assert out["abstained"] is True
    assert out["partial_failure"] is True
    assert "تعذّر الوصول" in out["answer"]


def test_llm_unavailable_returns_evidence_not_a_fabrication():
    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[RELEVANT]))
    calls = []
    out = _run(answer_from_libraries(
        question=QUERY, chat=lambda m, **k: calls.append(m) or "x.",
        chat_available=False, service=service, embed_fn=_zero_embed))
    assert calls == []  # no LLM call was attempted
    assert "غير متاح" in out["answer"]
    assert out["retrieved"]  # the evidence itself is still returned
    assert out["citations"]  # and its citations
    assert out["abstained"] is False


def test_uncited_answer_is_flagged_not_silently_accepted():
    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[RELEVANT]))
    out = _run(answer_from_libraries(
        question=QUERY,
        chat=lambda m, **k: "شروط صحة البيع سبعة.",
        chat_available=True, service=service, embed_fn=_zero_embed))
    assert out["citations_verified"] is False
    assert "لم تُرفق بإشارات" in out["answer"]


def test_generation_failure_is_honest_not_a_500():
    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[RELEVANT]))

    def _chat_down(messages, **kwargs):
        raise RuntimeError("all LLM providers failed")

    out = _run(answer_from_libraries(
        question=QUERY, chat=_chat_down, chat_available=True,
        service=service, embed_fn=_zero_embed))
    assert out["generation_failed"] is True
    assert out["retrieved"]  # evidence survives the failure
    assert "غير متاح" in out["answer"]


def test_enrich_pages_replaces_snippet_when_enabled():
    from problem1_rag.libraries import config as lib_config
    from tests.problem1_rag.test_libraries_service import _settings as svc_settings

    full_page = LibraryResult(
        source_library="shamela", book_id="6336",
        book_title="التحبير شرح التحرير", author="المرداوي",
        volume=3, page=1056, printed_page=1056,
        text="النص الكامل للصفحة: شروط صحة البيع سبعة مفصلة هنا.",
        source_url="https://shamela.ws/book/6336/1055",
        citation_status="verified", digital_page_id=1055)
    snippet = LibraryResult(
        source_library="shamela", book_id="6336",
        book_title="التحبير شرح التحرير", author="المرداوي",
        volume=3, page=1056, printed_page=1056,
        text="شروط صحة البيع سبعة.",
        source_url="https://shamela.ws/book/6336/1055",
        citation_status="verified", digital_page_id=1055)
    settings = lib_config.LibrarySettings(
        **{**svc_settings().__dict__, "enrich_pages": True})
    service = _service(
        settings,
        shamela=FakeProvider("shamela", settings, results=[snippet],
                             page_result=full_page))
    out = _run(answer_from_libraries(
        question=QUERY, chat=_chat_ok, chat_available=True,
        service=service, settings=settings, embed_fn=_zero_embed))
    assert out["abstained"] is False
    assert "النص الكامل للصفحة" in out["retrieved"][0]["text"]
    assert out["retrieved"][0]["retrieval_method"] == "live_page"


def test_spent_deadline_answers_immediately():
    import time

    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[RELEVANT]))
    out = _run(answer_from_libraries(
        question=QUERY, chat=_chat_ok, chat_available=True,
        service=service, deadline=time.monotonic() - 1.0,
        embed_fn=_zero_embed))
    assert out["generation_failed"] is True
    assert "مهلة" in out["answer"]


def test_echoing_title_stripped_from_returned_answer():
    # Settings + typo round: the model opens by echoing the
    # question as a title ("بحث شامل عن شروط صحة البيع") — the
    # returned answer must not carry it, while the body and
    # its citations stand.
    seen = {}

    def _chat_echo(messages, **kwargs):
        seen["system"] = messages[0]["content"]
        return ("بحث شامل عن شروط صحة البيع\n"
                "---\n"
                "شروط صحة البيع سبعة عند الفقهاء [L1].")

    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[RELEVANT]),
        turath=FakeProvider("turath", _settings(), results=[OFF_TOPIC]))
    out = _run(answer_from_libraries(
        question=QUERY, chat=_chat_echo, chat_available=True,
        service=service, embed_fn=_zero_embed))
    assert out["abstained"] is False
    assert "بحث شامل عن شروط صحة البيع" not in out["answer"]
    assert "---" not in out["answer"].split("\n")[0]
    assert "شروط صحة البيع سبعة عند الفقهاء [L1]." in out["answer"]
    # The spelling rule actually reached the model: the
    # evidence, not the question, is the spelling authority.
    assert "إملاء الأدلة فهي المرجع" in seen["system"]


# -- DeepThink (unlisted topic: fasting while travelling) -------------------

FASTING_QUERY = "ما أحكام الصيام في السفر؟"
FASTING = LibraryResult(
    source_library="shamela", book_id="7001",
    book_title="كتاب الصيام", author="الكاتب الأول",
    volume=1, page=40, printed_page=40,
    text="أحكام الصيام في السفر: رخصة الفطر للمسافر.",
    source_url="https://shamela.ws/book/7001/40",
    citation_status="verified")
FASTING_TURATH = LibraryResult(
    source_library="turath", book_id="701", book_title="كتاب السفر",
    author="الكاتب الثاني", page=9, printed_page=9,
    text="أحكام الصيام في السفر عند الفقهاء.",
    source_url="https://app.turath.io/book/701",
    citation_status="verified")


def _service_fasting():
    return _service(
        shamela=FakeProvider("shamela", _settings(), results=[FASTING]),
        turath=FakeProvider("turath", _settings(),
                            results=[FASTING_TURATH]))


def _reasoning_ok(content, reasoning):
    calls = []

    def _fake(messages, **kwargs):
        calls.append(messages)
        return content, reasoning, True

    _fake.calls = calls
    return _fake


def test_deepthink_success_surfaces_thinking():
    reasoning = _reasoning_ok(
        "الصيام في السفر رخصة للمسافر [L1].",
        "أقارن بين الأدلة: الدليل الأول يذكر رخصة الفطر للمسافر.")
    out = _run(answer_from_libraries(
        question=FASTING_QUERY, chat=_chat_ok, chat_available=True,
        service=_service_fasting(), embed_fn=_zero_embed,
        deepthink=True, reasoning_chat=reasoning))
    assert out["thinking"] is not None
    assert "أقارن بين الأدلة" in out["thinking"]
    assert out["deepthink_status"] == "ok"
    assert out["deepthink_effort"] == "high"
    assert "[L1]" in out["answer"]
    assert "<think>" not in out["answer"]
    assert len(reasoning.calls) == 1


def test_deepthink_abstention_never_calls_reasoning():
    service = _service(
        turath=FakeProvider("turath", _settings(), results=[OFF_TOPIC]))
    reasoning = _reasoning_ok("x [L1].", "تفكير.")
    out = _run(answer_from_libraries(
        question=FASTING_QUERY, chat=_chat_ok, chat_available=True,
        service=service, embed_fn=_zero_embed,
        deepthink=True, reasoning_chat=reasoning))
    assert out["abstained"] is True
    assert reasoning.calls == []
    assert out["thinking"] is None
    assert out["deepthink_status"] is None
    assert out["deepthink_effort"] is None


def test_deepthink_low_never_calls_reasoning():
    reasoning = _reasoning_ok("x [L1].", "تفكير.")
    out = _run(answer_from_libraries(
        question=FASTING_QUERY, chat=_chat_ok, chat_available=True,
        service=_service_fasting(), embed_fn=_zero_embed,
        deepthink=True, deepthink_effort="low",
        reasoning_chat=reasoning))
    assert out["abstained"] is False
    assert reasoning.calls == []
    assert out["thinking"] is None
    assert out["deepthink_status"] is None
    assert out["deepthink_effort"] is None


def test_deepthink_fallback_appends_honest_note():
    def _fallback(messages, **kwargs):
        return ("الصيام في السفر رخصة للمسافر [L1].", None, False)

    out = _run(answer_from_libraries(
        question=FASTING_QUERY, chat=_chat_ok, chat_available=True,
        service=_service_fasting(), embed_fn=_zero_embed,
        deepthink=True, reasoning_chat=_fallback))
    assert out["deepthink_status"] == "reasoning_failed"
    assert out["thinking"] is None
    assert out["deepthink_effort"] == "high"
    assert "التفكير العميق لم يعمل هذه المرة" in out["answer"]
    assert "نموذج الاستدلال لم يرد" in out["answer"]
    # The note is last, after the answer itself.
    assert out["answer"].rstrip().endswith(
        "وليست إجابة تفكير عميق.")


def test_deepthink_repair_retry_still_uses_plain_chat():
    plain_calls = []

    def _plain(messages, **kwargs):
        plain_calls.append(messages)
        return "الصيام في السفر رخصة للمسافر [L1]."

    reasoning = _reasoning_ok(
        "الجواب هو كذا [L99] بلا دليل.",
        "أقارن بين الأدلة حول الصيام في السفر.")
    out = _run(answer_from_libraries(
        question=FASTING_QUERY, chat=_plain, chat_available=True,
        service=_service_fasting(), embed_fn=_zero_embed,
        deepthink=True, reasoning_chat=reasoning))
    assert "[L99]" not in out["answer"]
    assert "[L1]" in out["answer"]
    assert len(reasoning.calls) == 1  # generation only
    # One expansion call (§4, plain chat) precedes the repair
    # retry, also plain chat; generation goes to reasoning only.
    assert len(plain_calls) == 2
    assert "فقط هذه الإشارات" in plain_calls[1][-1]["content"]
    assert out["deepthink_status"] == "ok"
    assert out["thinking"] is not None


def test_no_deepthink_defaults_to_null_fields():
    out = _run(answer_from_libraries(
        question=QUERY, chat=_chat_ok, chat_available=True,
        service=_service(
            shamela=FakeProvider(
                "shamela", _settings(), results=[RELEVANT]),
            turath=FakeProvider(
                "turath", _settings(), results=[OFF_TOPIC])),
        embed_fn=_zero_embed))
    assert out["thinking"] is None
    assert out["deepthink_status"] is None
    assert out["deepthink_effort"] is None


# -- retrieval fix (2026-12-08) -------------------------------------------
# General failed identically to Compare on the reported phrasing:
# the raw sentence was searched verbatim. The fix searches the
# extracted topic; General keeps its provider limit of 10.

REPORTED_QUESTION = "قارن بين أقوال العلماء في شروط صحة البيع"


def test_general_searches_extracted_topic_at_limit_10():
    shamela = FakeProvider("shamela", _settings(), results=[RELEVANT])
    turath = FakeProvider("turath", _settings(), results=[OFF_TOPIC])
    service = _service(shamela=shamela, turath=turath)
    out = _run(answer_from_libraries(
        question=REPORTED_QUESTION, chat=_chat_ok,
        chat_available=True, service=service,
        embed_fn=_zero_embed))
    assert out["search_topic"] == "شروط صحه البيع"
    assert shamela.calls[0]["query"] == "شروط صحه البيع"
    assert turath.calls[0]["query"] == "شروط صحه البيع"
    # General does NOT widen: the limit stays 10 (only Compare
    # goes to 20).
    assert shamela.calls[0]["limit"] == 10
    assert turath.calls[0]["limit"] == 10
    assert out["abstained"] is False
    assert out["insufficient_evidence"] is False
    assert "[L1]" in out["answer"]
    assert out["retrieved"][0]["text"] == RELEVANT.text


def test_general_bare_topic_searches_unchanged():
    shamela = FakeProvider("shamela", _settings(), results=[RELEVANT])
    service = _service(shamela=shamela)
    out = _run(answer_from_libraries(
        question="شروط صحة البيع", chat=_chat_ok,
        chat_available=True, service=service,
        embed_fn=_zero_embed))
    assert out["search_topic"] == "شروط صحه البيع"
    assert shamela.calls[0]["query"] == "شروط صحه البيع"
