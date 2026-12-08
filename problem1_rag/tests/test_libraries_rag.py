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
from problem1_rag.tests.test_libraries_service import (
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
    assert len(calls) == 2  # first attempt + one repair retry
    assert "فقط هذه الإشارات" in calls[1][-1]["content"]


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
    from problem1_rag.tests.test_libraries_service import _settings as svc_settings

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
