"""Libraries phase 6 — cross-book comparison tests (no network).

Mocked providers (FakeProvider) + a fake LLM chat: covers
agreement vs disagreement detection, no invented disagreement
when sources agree, per-scholar attribution preserved,
different editions never merged, insufficient-evidence
handling, partial provider failure, unknown-citation stripping,
and the no-LLM honest fallback. Deterministic: semantic scores
are pinned to zero via `embed_fn` so ranking rests on lexical
signal.
"""
import asyncio
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries.providers import LibraryProviderError
from problem1_rag.libraries.research import (
    compare_from_libraries, group_by_book_author,
)
from problem1_rag.libraries.schema import LibraryResult
from tests.problem1_rag.test_libraries_service import (
    FakeProvider, _service, _settings,
)

QUERY = "ما هي شروط صحة البيع؟"

# Two scholars, two positions, two libraries, two editions.
POS_A = LibraryResult(
    source_library="shamela", book_id="6336",
    book_title="التحبير شرح التحرير", author="المرداوي",
    volume=3, page=1056, printed_page=1056,
    edition="الطبعة الأولى", publisher="دار الكتب",
    text="شروط صحة البيع سبعة عند الفقهاء.",
    source_url="https://shamela.ws/book/6336/1055",
    citation_status="verified")
POS_B = LibraryResult(
    source_library="turath", book_id="842",
    book_title="المغني", author="ابن قدامة",
    volume=4, page=12, printed_page=12,
    edition="طبعة دار عالم الكتب", publisher="دار عالم الكتب",
    text="شروط صحة البيع خمسة عند ابن قدامة.",
    source_url="https://app.turath.io/book/842",
    citation_status="verified")
# Same position as A (agreement case), different book.
POS_A2 = LibraryResult(
    source_library="turath", book_id="900",
    book_title="كتاب البيع", author="الكاتب الثاني",
    page=7, printed_page=7,
    text="شروط صحة البيع سبعة عند الفقهاء.",
    source_url="https://app.turath.io/book/900",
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


def _chat_disagreement(messages, **kwargs):
    return (
        "موضوع المسألة\n"
        "شروط صحة البيع عند الفقهاء.\n"
        "القول الأول ومصدره\n"
        "سبعة شروط [L1].\n"
        "القول الثاني ومصدره\n"
        "خمسة شروط [L2].\n"
        "أوجه الاتفاق\n"
        "اتفقا على اشتراط الرضا والتراضي.\n"
        "أوجه الاختلاف\n"
        "اختلفا في عدد الشروط.\n"
        "ملاحظات على اختلاف الطبعات أو النقل\n"
        "لا اختلاف طبعات مؤثر في النقل.\n"
        "خلاصة مقارنة\n"
        "الخلاف في العدد فقط.\n"
        "المصادر الأصلية\n"
        "[L1] و [L2].\n"
        "الخلاف الحقيقي: نعم")


def _chat_agreement(messages, **kwargs):
    return (
        "موضوع المسألة\n"
        "شروط صحة البيع عند الفقهاء.\n"
        "القول الأول ومصدره\n"
        "سبعة شروط [L1].\n"
        "القول الثاني ومصدره\n"
        "سبعة شروط [L2].\n"
        "أوجه الاتفاق\n"
        "اتفقا على الشروط السبعة.\n"
        "أوجه الاختلاف\n"
        "لا يوجد خلاف حقيقي موثق في المصادر المسترجعة.\n"
        "ملاحظات على اختلاف الطبعات أو النقل\n"
        "لا اختلاف.\n"
        "خلاصة مقارنة\n"
        "القولان متفقان.\n"
        "المصادر الأصلية\n"
        "[L1] و [L2].\n"
        "الخلاف الحقيقي: لا")


def _service_two():
    return _service(
        shamela=FakeProvider("shamela", _settings(), results=[POS_A]),
        turath=FakeProvider("turath", _settings(), results=[POS_B]))


def _compare(service, chat, **kwargs):
    kwargs.setdefault("chat_available", True)
    return _run(compare_from_libraries(
        question=QUERY, service=service, chat=chat,
        embed_fn=_zero_embed, **kwargs))


def test_disagreement_detected_and_attributed_per_scholar():
    out = _compare(_service_two(), _chat_disagreement)
    assert out["disagreement_found"] is True
    assert out["insufficient_evidence"] is False
    assert out["citations_verified"] is True
    sections = out["sections"]
    assert sections["موضوع المسألة"]
    assert "[L1]" in sections["القول الأول ومصدره"]
    assert "[L2]" in sections["القول الثاني ومصدره"]
    assert "سبعة" in sections["القول الأول ومصدره"]
    assert "خمسة" in sections["القول الثاني ومصدره"]
    # The two positions are NOT merged: each scholar keeps his
    # own group, his own evidence ID, his own citation.
    assert len(out["groups"]) == 2
    by_author = {g["author"]: g for g in out["groups"]}
    assert by_author["المرداوي"]["evidence_ids"] == ["L1"]
    assert by_author["ابن قدامة"]["evidence_ids"] == ["L2"]
    assert by_author["المرداوي"]["book_title"] == "التحبير شرح التحرير"
    assert by_author["ابن قدامة"]["book_title"] == "المغني"
    assert len(out["citations"]) == 2
    assert out["citations"][0]["evidence_id"] == "L1"
    assert out["citations"][1]["evidence_id"] == "L2"


def test_agreement_means_no_invented_disagreement():
    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[POS_A]),
        turath=FakeProvider("turath", _settings(), results=[POS_A2]))
    out = _compare(service, _chat_agreement)
    assert out["disagreement_found"] is False
    assert "لا يوجد خلاف حقيقي موثق" in out["sections"]["أوجه الاختلاف"]
    assert "لا يوجد خلاف حقيقي موثق" in out["comparison"]


def test_missing_disagreement_marker_is_unknown_not_agreement():
    def _chat_no_marker(messages, **kwargs):
        return ("موضوع المسألة\nشروط البيع.\n"
                "القول الأول ومصدره\nسبعة شروط [L1].\n"
                "القول الثاني ومصدره\nخمسة شروط [L2].\n"
                "أوجه الاتفاق\nلا شيء.\n"
                "أوجه الاختلاف\nالعدد.\n"
                "ملاحظات على اختلاف الطبعات أو النقل\nلا شيء.\n"
                "خلاصة مقارنة\nخلاف في العدد.\n"
                "المصادر الأصلية\n[L1] و [L2].")
    out = _compare(_service_two(), _chat_no_marker)
    # An absent marker must surface as unknown (None) — the
    # code never silently reports "no disagreement".
    assert out["disagreement_found"] is None


def test_different_editions_never_merged():
    ed1 = LibraryResult(
        source_library="turath", book_id="842",
        book_title="المغني", author="ابن قدامة",
        edition="الطبعة الأولى", page=12,
        text="شروط صحة البيع خمسة عند ابن قدامة.",
        source_url="https://app.turath.io/book/842",
        citation_status="partial")
    ed2 = LibraryResult(
        source_library="turath", book_id="842",
        book_title="المغني", author="ابن قدامة",
        edition="الطبعة الثانية", page=15,
        text="شروط صحة البيع خمسة عند ابن قدامة.",
        source_url="https://app.turath.io/book/842",
        citation_status="partial")
    service = _service(
        turath=FakeProvider("turath", _settings(),
                            results=[ed1, ed2]))
    out = _compare(service, _chat_disagreement)
    # Same book_id, same title, same author — different edition
    # -> two groups, two edition notes, never one merged group.
    assert len(out["groups"]) == 2
    editions = {g["edition"] for g in out["groups"]}
    assert editions == {"الطبعة الأولى", "الطبعة الثانية"}
    assert out["groups"][0]["evidence_ids"] != out["groups"][1]["evidence_ids"]


def test_missing_edition_renders_unavailable_note():
    no_ed = LibraryResult(
        source_library="shamela", book_id="6336",
        book_title="التحبير شرح التحرير", author="المرداوي",
        page=1056, text="شروط صحة البيع سبعة عند الفقهاء.",
        source_url="https://shamela.ws/book/6336/1055",
        citation_status="partial")
    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[no_ed]),
        turath=FakeProvider("turath", _settings(), results=[POS_B]))
    out = _compare(service, _chat_disagreement)
    group = next(g for g in out["groups"] if g["book_id"] == "6336")
    assert group["edition"] is None
    assert group["edition_note"] == "بيانات الطبعة غير متاحة"


def test_insufficient_evidence_never_calls_llm():
    service = _service(
        turath=FakeProvider("turath", _settings(), results=[OFF_TOPIC]))
    calls = []
    out = _compare(service, lambda m, **k: calls.append(m) or "x [L1].")
    assert out["insufficient_evidence"] is True
    assert out["comparison"] is None or "غير كافية" in out["comparison"]
    assert calls == []  # the LLM is never asked to guess
    assert out["retrieved"]  # what WAS found rides along
    assert out["sections"] == {}
    assert out["disagreement_found"] is None


def test_no_results_abstains():
    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[]),
        turath=FakeProvider("turath", _settings(), results=[]))
    calls = []
    out = _compare(service, lambda m, **k: calls.append(m) or "x.")
    assert out["insufficient_evidence"] is True
    assert "لم يعثر البحث الحي" in out["comparison"]
    assert calls == []
    assert out["groups"] == []


def test_partial_provider_failure_still_compares():
    dead = FakeProvider(
        "shamela", _settings(),
        error=LibraryProviderError("shamela", "HTTP 500"))
    service = _service(
        shamela=dead,
        turath=FakeProvider("turath", _settings(), results=[POS_B]))
    out = _compare(service, _chat_disagreement)
    assert out["partial_failure"] is True
    assert out["providers"]["shamela"]["status"] == "error"
    assert out["providers"]["turath"]["status"] == "success"
    assert out["comparison"] is not None
    assert "المكتبة الشاملة" in out["comparison"]


def test_unknown_citation_is_stripped():
    def _chat_bad_cite(messages, **kwargs):
        return ("موضوع المسألة\nشروط البيع.\n"
                "القول الأول ومصدره\nسبعة شروط [L1] و [L9].\n"
                "القول الثاني ومصدره\nخمسة شروط [L2].\n"
                "أوجه الاتفاق\nلا شيء.\n"
                "أوجه الاختلاف\nالعدد.\n"
                "ملاحظات على اختلاف الطبعات أو النقل\nلا شيء.\n"
                "خلاصة مقارنة\nخلاف.\n"
                "المصادر الأصلية\n[L1] و [L2].\n"
                "الخلاف الحقيقي: نعم")
    # The repair retry returns the same bad text; the strip
    # path must still remove [L9] (the fake ignores the repair).
    out = _compare(_service_two(), _chat_bad_cite)
    assert "[L9]" not in out["comparison"]
    assert "[L1]" in out["comparison"]
    assert "أُزيلت" in out["comparison"]


def test_no_llm_returns_groups_without_comparison():
    out = _compare(_service_two(), None, chat_available=False)
    assert out["comparison"] is not None
    assert "غير متاح" in out["comparison"]
    assert len(out["groups"]) == 2
    assert len(out["citations"]) == 2
    assert out["sections"] == {}
    assert out["disagreement_found"] is None


def test_group_by_book_author_keeps_edition_in_key():
    from problem1_rag.libraries.ranking import RankedResult
    ranked = [RankedResult(result=r) for r in (POS_A, POS_B)]
    groups = group_by_book_author(ranked)
    assert len(groups) == 2
    assert groups[0].evidence_ids == ["L1"]
    assert groups[1].evidence_ids == ["L2"]
    assert groups[0].to_dict()["passages"][0]["text"].startswith(
        "شروط صحة البيع سبعة")


# -- DeepThink ---------------------------------------------------------------

def _reasoning_ok(content, reasoning):
    calls = []

    def _fake(messages, **kwargs):
        calls.append(messages)
        return content, reasoning, True

    _fake.calls = calls
    return _fake


def test_deepthink_success_surfaces_thinking():
    reasoning = _reasoning_ok(
        _chat_disagreement([]),
        "أقارن بين قولي المرداوي وابن قدامة في عدد الشروط.")
    out = _compare(_service_two(), _chat_disagreement,
                   deepthink=True, reasoning_chat=reasoning)
    assert out["thinking"] is not None
    assert "أقارن بين قولي" in out["thinking"]
    assert out["deepthink_status"] == "ok"
    assert out["deepthink_effort"] == "high"
    assert out["disagreement_found"] is True
    assert len(reasoning.calls) == 1


def test_deepthink_single_source_never_calls_reasoning():
    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[POS_A]))
    reasoning = _reasoning_ok("x [L1].", "تفكير.")
    out = _compare(service, _chat_disagreement,
                   deepthink=True, reasoning_chat=reasoning)
    assert out["single_source"] is True
    assert reasoning.calls == []
    assert out["thinking"] is None
    assert out["deepthink_status"] is None
    assert out["deepthink_effort"] is None


def test_deepthink_fallback_appends_honest_note():
    def _fallback(messages, **kwargs):
        return _chat_disagreement(messages), None, False

    out = _compare(_service_two(), _chat_disagreement,
                   deepthink=True, reasoning_chat=_fallback)
    assert out["deepthink_status"] == "reasoning_failed"
    assert out["thinking"] is None
    assert "التفكير العميق لم يعمل هذه المرة" in out["comparison"]
    assert out["disagreement_found"] is True


# -- retrieval fix (2026-12-08) -------------------------------------------
# The reported failure: "قارن بين أقوال العلماء في شروط صحة
# البيع" searched verbatim, the instruction words became
# search terms, and on-topic passages fell below the provider
# top 10. The fix searches the extracted topic at a wider
# limit (20).

REPORTED_QUESTION = "قارن بين أقوال العلماء في شروط صحة البيع"


def _compare_reported(service, chat, **kwargs):
    kwargs.setdefault("chat_available", False)
    return _run(compare_from_libraries(
        question=REPORTED_QUESTION, service=service, chat=chat,
        embed_fn=_zero_embed, **kwargs))


def test_compare_searches_extracted_topic_at_limit_20():
    shamela = FakeProvider("shamela", _settings(), results=[POS_A])
    turath = FakeProvider("turath", _settings(), results=[POS_B])
    service = _service(shamela=shamela, turath=turath)
    out = _compare_reported(service, _chat_disagreement)
    assert out["search_topic"] == "شروط صحه البيع"
    assert shamela.calls[0]["query"] == "شروط صحه البيع"
    assert turath.calls[0]["query"] == "شروط صحه البيع"
    assert shamela.calls[0]["limit"] == 20
    assert turath.calls[0]["limit"] == 20
    # No LLM in this test: the honest no-LLM note stands in
    # for the comparison, and the evidence is still returned.
    assert "لا يمكن توليد المقارنة الآن" in (out["comparison"] or "")
    assert out["insufficient_evidence"] is False
    assert len(out["retrieved"]) == 2
    assert "شروط صحة البيع" in out["retrieved"][0]["text"]


def test_compare_explicit_limit_is_forced_to_20():
    # Stage A item 1: Compare ALWAYS searches 20/provider —
    # the combined round's "explicit limit respected" let the
    # frontend's pinned limit: 10 silently defeat the 10 ->
    # 20 widening, so the caller limit is now ignored here
    # (the single source of truth no caller can regress).
    shamela = FakeProvider("shamela", _settings(), results=[POS_A])
    service = _service(shamela=shamela)
    out = _compare_reported(service, _chat_disagreement, limit=10)
    assert shamela.calls[0]["limit"] == 20
    assert out["search_topic"] == "شروط صحه البيع"
    out = _compare_reported(service, _chat_disagreement, limit=5)
    assert shamela.calls[0]["limit"] == 20


def test_compare_bare_topic_searches_unchanged():
    shamela = FakeProvider("shamela", _settings(), results=[POS_A])
    service = _service(shamela=shamela)
    out = _run(compare_from_libraries(
        question="شروط صحة البيع", service=service,
        chat=_chat_disagreement, chat_available=False,
        embed_fn=_zero_embed))
    assert out["search_topic"] == "شروط صحه البيع"
    assert shamela.calls[0]["query"] == "شروط صحه البيع"
    assert shamela.calls[0]["limit"] == 20
