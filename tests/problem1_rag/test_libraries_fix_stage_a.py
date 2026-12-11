"""Libraries Stage A fix round (2026-12-09) — mocked, no network.

Covers, with UNLISTED questions wherever the behaviour is
general (the reported question is used only where the test
IS the reported regression):
* item 1 — Compare searches the extracted topic at a forced
  limit of 20/provider even when the caller (the frontend)
  sends limit 10, and the providers receive the topic, never
  the raw instruction sentence;
* item 2 — the same fatwa served by both providers collapses
  to ONE source group (provenance kept in merged_copies /
  source_libraries); a collective name-mention does not count
  as sourced madhhab coverage, so the facet search fires;
  and a single-source verdict is REWRITTEN (marker -> لا,
  «خلاف واضح» gone), not just downgraded in the payload;
* item 3 — research list numbering restarts per theme in the
  live formats («1 - », «N:», «N.item», «(N)», «• N.»); the
  per-school facet runs on a bare topic; a school passage
  ranked below the evidence cut is pulled into the evidence
  set; a stated count is reconciled with the list actually
  shown; and the research payload no longer duplicates theme
  bodies inside `summary`.
"""
import asyncio
import sys
from dataclasses import replace as _dc_replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries.citations import (
    _reconcile_counts, renumber_lists,
)
from problem1_rag.libraries.rag import (
    answer_from_libraries, covered_madhhabs,
    covered_madhhabs_by_position,
)
from problem1_rag.libraries.research import (
    _dedupe_repeated_lists, compare_from_libraries,
    research_from_libraries,
)
from problem1_rag.libraries.schema import LibraryResult
from tests.problem1_rag.test_libraries_compare import (
    POS_A, POS_B, _chat_disagreement, _zero_embed,
)
from tests.problem1_rag.test_libraries_quality_fix import (
    QueryFakeProvider,
)
from tests.problem1_rag.test_libraries_research import (
    _FakeChat,
)
from tests.problem1_rag.test_libraries_service import (
    FakeProvider, _service, _settings,
)


def _run(coro):
    return asyncio.run(coro)


def _result(library, book_id, text, **over):
    data = {"source_library": library, "book_id": book_id,
            "text": text, "book_title": "كتاب",
            "author": "مؤلف", "page": 1,
            "source_url": "https://example.test/x",
            "citation_status": "verified"}
    data.update(over)
    return LibraryResult(**data)


# -- item 1: topic + forced limit ----------------------------------------

REPORTED_QUESTION = "قارن بين أقوال العلماء في شروط صحة البيع"

_ON_TOPIC_SHAMELA = _result(
    "shamela", "500",
    "من شروط صحة البيع: أن تكون العين مباحة المنفعة، وأن "
    "يكون البائع مالكًا لها، وأن يكون الثمن معلومًا عند العقد.",
    book_title="تلقيح الأفهام العلية بشرح القواعد الفقهية",
    author="وليد السعيدان", page=44, printed_page=44,
    source_url="https://app.turath.io/book/500")
_ON_TOPIC_TURATH = _result(
    "turath", "600",
    "شروط صحة البيع سبعة: التراضي بين البائع والمشتري، وكون "
    "العين مباحة، وكون الثمن معلومًا، وكون المبيع مقدورًا على "
    "تسليمه.",
    book_title="شرح زاد المستقنع", author="الشارح",
    page=120, printed_page=120,
    source_url="https://app.turath.io/book/600")
_OFF_TOPIC = [
    _result("shamela", "1",
            "شروط صحة الإجماع عند الفقهاء: اتفاق المجتهدين من "
            "الأمة في عصر على حكم شرعي.",
            book_title="موسوعة الإجماع في الفقه الإسلامي",
            author="آخر", page=10),
    _result("shamela", "2",
            "مناهج التحصيل في أحكام الأذان والجمعة: شروط صحة "
            "الأذان عند الفقهاء.",
            book_title="مناهج التحصيل", author="آخر", page=20),
    _result("turath", "3",
            "الحاوي الكبير في أحكام النكاح: شروط صحة النكاح "
            "عند الفقهاء.",
            book_title="الحاوي الكبير", author="آخر", page=30),
    _result("turath", "4",
            "آداب طالب العلم: شروط صحة الطلب والنية الصادقة.",
            book_title="آداب طالب العلم", author="آخر", page=40),
]


def _topic_keyed_service():
    """Mocked providers that behave like the live ones did in
    the diagnosis: the extracted topic returns the on-topic
    set, the full instruction phrasing returns the off-topic
    set (keyed on the exact query string)."""
    shamela = QueryFakeProvider("shamela", _settings(), [
        ("شروط صحه البيع", [_ON_TOPIC_SHAMELA]),
        ("", [_OFF_TOPIC[0], _OFF_TOPIC[1]]),
    ])
    turath = QueryFakeProvider("turath", _settings(), [
        ("شروط صحه البيع", [_ON_TOPIC_TURATH]),
        ("", [_OFF_TOPIC[2], _OFF_TOPIC[3]]),
    ])
    return _service(shamela=shamela, turath=turath), shamela, turath


def test_compare_sends_topic_and_retrieves_on_topic_set():
    service, shamela, turath = _topic_keyed_service()
    out = _run(compare_from_libraries(
        question=REPORTED_QUESTION, service=service,
        chat=_chat_disagreement, chat_available=False,
        embed_fn=_zero_embed))
    # Both providers received exactly the extracted topic.
    assert shamela.calls[0]["query"] == "شروط صحه البيع"
    assert turath.calls[0]["query"] == "شروط صحه البيع"
    assert out["search_topic"] == "شروط صحه البيع"
    # The retrieved set is the on-topic set: none of the live
    # failure's books (موسوعة الإجماع، مناهج التحصيل، الحاوي
    # الكبير، آداب طالب العلم) appears. On a build that sent
    # the raw question, the providers would return the
    # off-topic set and this assertion fails.
    titles = {r["book_title"] for r in out["retrieved"]}
    assert titles == {
        "تلقيح الأفهام العلية بشرح القواعد الفقهية",
        "شرح زاد المستقنع"}
    assert len(out["groups"]) >= 2
    assert out["single_source"] is False


def test_compare_forces_limit_20_when_caller_sends_10():
    # The exact shape the live UI sends (sendLibraries pins
    # limit: 10): the server must still search 20/provider.
    shamela = FakeProvider("shamela", _settings(), results=[POS_A])
    turath = FakeProvider("turath", _settings(), results=[POS_B])
    service = _service(shamela=shamela, turath=turath)
    out = _run(compare_from_libraries(
        question=REPORTED_QUESTION, service=service,
        chat=_chat_disagreement, chat_available=False,
        embed_fn=_zero_embed, limit=10))
    assert shamela.calls[0]["limit"] == 20
    assert turath.calls[0]["limit"] == 20
    assert out["search_topic"] == "شروط صحه البيع"


# -- item 2a: cross-provider dedupe ---------------------------------------

_FATWA_TEXT = (
    "فتوى في شروط صحة البيع: يشترط التراضي بين البائع "
    "والمشتري، وأن تكون العين مباحة المنفعة، وأن يكون الثمن "
    "معلومًا عند العقد، وأن يكون المبيع مقدورًا على تسليمه.")
_FATWA_SHAMELA = _result(
    "shamela", "7440", _FATWA_TEXT,
    book_title="فتاوى الشبكة الإسلامية", author="الشبكة",
    page=7440, printed_page=7440,
    source_url="https://shamela.ws/book/7440/1")
_FATWA_TURATH = _result(
    "turath", "987", _FATWA_TEXT,
    book_title="فتاوى الشبكة الإسلامية", author="الشبكة",
    page=7440, printed_page=7440,
    source_url="https://app.turath.io/book/987")


def test_same_fatwa_both_providers_collapses_to_one_result():
    from problem1_rag.libraries.ranking import rank_candidates
    ranked = rank_candidates(
        [_FATWA_SHAMELA, _FATWA_TURATH], "شروط صحه البيع",
        settings=_settings(), embed_fn=_zero_embed)
    assert len(ranked) == 1
    survivor = ranked[0].result
    assert survivor.source_library == "shamela"
    # Provenance is kept: the collapsed Turath copy's
    # citation rides on the survivor.
    assert len(survivor.merged_copies) == 1
    assert survivor.merged_copies[0]["source_library"] == "turath"
    assert survivor.merged_copies[0]["book_id"] == "987"
    # The caller's objects were not mutated (shared fixtures
    # stay clean across tests).
    assert _FATWA_SHAMELA.merged_copies == []


def test_same_short_sentence_in_two_books_does_not_collapse():
    # The same short sentence in two different books is a
    # quotation / one position stated twice — NOT a duplicate.
    # (This is the agreement case: two distinct sources.)
    from problem1_rag.libraries.ranking import rank_candidates
    ranked = rank_candidates(
        [_result("shamela", "1",
                 "شروط صحة البيع سبعة عند الفقهاء.",
                 book_title="التحبير شرح التحرير",
                 author="المرداوي", page=1056),
         _result("turath", "2",
                 "شروط صحة البيع سبعة عند الفقهاء.",
                 book_title="كتاب البيع", author="الكاتب الثاني",
                 page=7)],
        "شروط صحه البيع", settings=_settings(),
        embed_fn=_zero_embed)
    assert len(ranked) == 2


def test_compare_same_fatwa_both_providers_is_single_source():
    service = _service(
        shamela=FakeProvider("shamela", _settings(),
                             results=[_FATWA_SHAMELA]),
        turath=FakeProvider("turath", _settings(),
                            results=[_FATWA_TURATH]))
    calls = []
    out = _run(compare_from_libraries(
        question=REPORTED_QUESTION,
        chat=lambda m, **k: calls.append(m) or "x [L1].",
        chat_available=True, service=service,
        embed_fn=_zero_embed))
    # One source is never COMPARED with itself: the single
    # LLM call is the §4 expansion (search planning), never
    # a comparison prompt.
    assert len(calls) == 1
    assert "صيغ بحث بديلة" in calls[0][0]["content"]
    assert "قارن" not in calls[0][0]["content"]
    assert len(out["groups"]) == 1
    assert out["single_source"] is True
    assert out["disagreement_found"] is None
    assert "خلاف واضح" not in out["comparison"]
    assert out["groups"][0]["source_library"] == "shamela"
    assert set(out["groups"][0]["source_libraries"]) == {
        "shamela", "turath"}


# -- item 2b: facet coverage by sourced positions -------------------------

def test_covered_by_position_ignores_collective_mention():
    collective = (
        "شروط صحة الزكاة عند جمهور الفقهاء من الشافعية "
        "والأحناف والمالكية والحنابلة: النية والبلوغ.")
    # Name-mention sees all four; sourced positions see none.
    assert covered_madhhabs(collective) == [
        "الشافعية", "الأحناف", "المالكية", "الحنابلة"]
    assert covered_madhhabs_by_position(collective) == []


def test_covered_by_position_counts_attributed_positions():
    assert covered_madhhabs_by_position(
        "أركان الصيام ٣ عند الشافعية: النية والإمساك.") == [
        "الشافعية"]
    assert covered_madhhabs_by_position(
        "قال الشافعي: النية ركن، وقال الأحناف: القيام ركن.") == [
        "الشافعية", "الأحناف"]
    # A chained attribution covers every school in the chain.
    assert covered_madhhabs_by_position(
        "قال الشافعية والأحناف في المسألة كذا.") == [
        "الشافعية", "الأحناف"]
    # School-first attribution («الشافعي قال») counts too.
    assert covered_madhhabs_by_position(
        "الشافعي قال: النية ركن من الأركان.") == ["الشافعية"]
    assert covered_madhhabs_by_position("نص بلا مذاهب.") == []


_FATWA_COLLECTIVE = _result(
    "shamela", "100",
    "شروط صحة الزكاة عند جمهور الفقهاء من الشافعية والأحناف "
    "والمالكية والحنابلة: النية والبلوغ والملك التام.",
    book_title="فتاوى الزكاة", author="مجموعة من المؤلفين",
    volume=2, page=40, printed_page=40)
_MALIKI_ZAKAT = _result(
    "turath", "200",
    "شروط صحة الزكاة عند المالكية: النية والقراءة والقعدة "
    "عند المالكية.",
    book_title="كتاب الزكاة", author="مالكي",
    volume=1, page=9, printed_page=9)


def test_general_facet_fires_on_collective_mention():
    # Unlisted topic (zakat conditions, «كل مذهب» cue): the
    # base fatwa names all four schools collectively, so the
    # OLD name-mention coverage would call every school
    # covered and never search further. Sourced-position
    # coverage says none is covered, so the facet runs.
    shamela = QueryFakeProvider("shamela", _settings(), [
        ("المالكية", []), ("", [_FATWA_COLLECTIVE])])
    turath = QueryFakeProvider("turath", _settings(), [
        ("المالكية", [_MALIKI_ZAKAT]), ("", [])])
    service = _service(shamela=shamela, turath=turath)
    out = _run(answer_from_libraries(
        question="ما هي شروط صحة الزكاة حسب كل مذهب",
        chat=lambda m, **k: "شروط الزكاة [L1]، وعند المالكية [L2].",
        chat_available=True, service=service,
        embed_fn=_zero_embed))
    assert out["abstained"] is False
    queries = [c["query"] for p in (shamela, turath)
               for c in p.calls]
    assert any("المالكية" in q for q in queries)
    assert any(r["book_id"] == "200" for r in out["retrieved"])


# -- item 2c: the guard rewrites the verdict text -------------------------

def _chat_single_source_verdict(messages, **kwargs):
    return (
        "موضوع المسألة\nشروط صحة البيع.\n"
        "القول الأول ومصدره\nسبعة شروط [L1].\n"
        "القول الثاني ومصدره\nسبعة شروط [L1].\n"
        "أوجه الاتفاق\nاتفقا على الشروط [L1].\n"
        "أوجه الاختلاف\nاختلفا في العدد [L1].\n"
        "ملاحظات على اختلاف الطبعات أو النقل\nلا اختلاف.\n"
        "خلاصة مقارنة\nالخلاف واضح في عدد الشروط.\n"
        "المصادر الأصلية\n[L1].\n"
        "الخلاف الحقيقي: نعم")


def test_compare_guard_rewrites_single_source_verdict():
    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[POS_A]),
        turath=FakeProvider("turath", _settings(), results=[POS_B]))
    out = _run(compare_from_libraries(
        question="ما هي شروط صحة البيع؟",
        chat=_chat_single_source_verdict, chat_available=True,
        service=service, embed_fn=_zero_embed))
    # The flag downgrade alone is not enough: the READER must
    # not see a disagreement verdict either.
    assert out["disagreement_found"] is None
    assert "الخلاف الحقيقي: لا" in out["comparison"]
    assert "الخلاف الحقيقي: نعم" not in out["comparison"]
    assert "خلاف واضح" not in out["comparison"]
    assert "لا يوجد خلاف موثق" in out["comparison"]
    assert "المصدر نفسه" in out["comparison"]
    # Sections are re-parsed after the rewrite, so the
    # payload matches the text the reader sees.
    assert "خلاف واضح" not in "\n".join(
        out["sections"].values())


def _chat_ungrounded_yes(messages, **kwargs):
    return (
        "موضوع المسألة\nشروط صحة البيع.\n"
        "أوجه الاتفاق\nاتفقا على الرضا [L1].\n"
        "أوجه الاختلاف\nاختلفا في العدد [L1].\n"
        "ملاحظات على اختلاف الطبعات أو النقل\nلا اختلاف.\n"
        "خلاصة مقارنة\nالخلاف واضح في العدد.\n"
        "المصادر الأصلية\n[L1] و [L2].\n"
        "الخلاف الحقيقي: نعم")


def test_compare_guard_rewrites_ungrounded_yes_verdict():
    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[POS_A]),
        turath=FakeProvider("turath", _settings(), results=[POS_B]))
    out = _run(compare_from_libraries(
        question="ما هي شروط صحة البيع؟",
        chat=_chat_ungrounded_yes, chat_available=True,
        service=service, embed_fn=_zero_embed))
    assert out["disagreement_found"] is None
    assert "الخلاف الحقيقي: لا" in out["comparison"]
    assert "خلاف واضح" not in out["comparison"]
    assert "لا يستند إلى دليلين مستقلين" in out["comparison"]


# -- item 3a: renumbering in the live formats -----------------------------

def test_renumber_live_formats_restart_per_theme():
    # The mocked live repro: Hanafi 8–11 / Maliki 12–18 in
    # the «1 - item» format (space before the separator).
    text = (
        "الموضوع: أركان الصلاة عند الشافعية\n"
        "1 - النية [L1]\n2 - القيام [L1]\n3 - القراءة [L1]\n"
        "الموضوع: أركان الصلاة عند الأحناف\n"
        "8 - النية [L1]\n9 - القيام [L1]\n10 - القراءة [L1]\n"
        "11 - الركوع [L1]\n"
        "الموضوع: أركان الصلاة عند المالكية\n"
        "12 - النية [L1]\n13 - القيام [L1]\n")
    out = renumber_lists(text)
    assert "8 - النية" not in out
    assert "12 - النية" not in out
    assert out.count("1 - النية") == 3
    assert "2 - القيام" in out.split("الأحناف")[1]


def test_renumber_other_live_formats():
    text = (
        "1: النية [L1]\n2: القيام [L1]\n"
        "3.القراءة [L1]\n4.الركوع [L1]\n"
        "(5) السجود [L1]\n(6) الجلوس [L1]\n"
        "• 7. التشهد [L1]\n• 8. التسليم [L1]\n")
    out = renumber_lists(text)
    # One run of items: a single list restarting is wrong
    # here — the formats differ, but the run is continuous,
    # so numbering runs 1..8 across the format changes.
    assert out.split("\n")[0] == "1: النية [L1]"
    assert "2: القيام [L1]" in out
    assert "3.القراءة [L1]" in out
    assert "(5) السجود [L1]" in out
    assert "• 7. التشهد [L1]" in out
    assert "8. التسليم" in out


def test_renumber_leaves_dates_and_times_alone():
    text = "2026-12-09\n3:30 صلاة الفجر\n12.5% نسبة\nوالفتوى رقم 6188."
    assert renumber_lists(text) == text


def test_dedupe_repeated_lists_uses_live_formats():
    text = (
        "الموضوع: أركان الصيام عند الشافعية\n"
        "1 - النية [L1]\n2 - الإمساك [L1]\n"
        "الموضوع: أركان الصيام عند الأحناف\n"
        "1 - النية [L1]\n2 - القعدة [L1]\n")
    out = _dedupe_repeated_lists(text)
    assert out.count("النية") == 1
    assert "القعدة" in out


# -- item 3b: research facet without cue + evidence extension -------------

_HAJJ_SHAFI = _result(
    "shamela", "700",
    "أركان الحج عند الشافعية: أولها الإحرام، وثانيها "
    "الطواف، وثالثها السعي.",
    book_title="كتاب أركان الحج", author="شافعي",
    page=3, printed_page=3)
_HAJJ_HANAFI = _result(
    "turath", "701",
    "أركان الحج عند الأحناف: أولها الإحرام، وثانيها "
    "الطواف، وثالثها السعي.",
    book_title="كتاب أركان الحج", author="حنفي",
    page=4, printed_page=4)
_HAJJ_MALIKI = _result(
    "turath", "702",
    "أركان الحج عند المالكية: أولها الإحرام، وثانيها "
    "الطواف، وثالثها السعي.",
    book_title="كتاب أركان الحج", author="مالكي",
    page=5, printed_page=5)


def _research_chat(summary):
    state = {"n": 0}

    def _chat(messages, **kwargs):
        state["n"] += 1
        if state["n"] == 1:
            return '{"queries": []}'  # expansion: no proposals
        return summary
    return _chat


def test_research_facet_runs_on_bare_topic():
    # Bare topic, no «كل مذهب» cue: the base evidence
    # attributes positions to two schools only, so the facet
    # search for the missing schools must still run.
    shamela = QueryFakeProvider("shamela", _settings(), [
        ("المالكية", []), ("", [_HAJJ_SHAFI])])
    turath = QueryFakeProvider("turath", _settings(), [
        ("المالكية", [_HAJJ_MALIKI]), ("", [_HAJJ_HANAFI])])
    service = _service(shamela=shamela, turath=turath)
    summary = (
        "الموضوع: أركان الحج عند الشافعية\n"
        "الإحرام ركن [L1].\n"
        "الموضوع: أركان الحج عند الأحناف\n"
        "الإحرام ركن [L2].")
    out = _run(research_from_libraries(
        topic="أركان الحج",
        chat=_research_chat(summary), chat_available=True,
        service=service, embed_fn=_zero_embed))
    # 1 base + 2 facet queries (Maliki, Hanbali); the old
    # count of 2 predates the per-facet batch (one query per
    # needing school, not one combined query).
    assert out["searches_run"] == 3
    assert any("المالكية" in q for q in out["queries_used"])
    assert any(r["book_id"] == "702" for r in out["retrieved"])


def test_research_facet_does_not_fire_without_school_structure():
    # No school is named anywhere: the topic shows no school
    # structure, so no facet query is spent (the evidence
    # extension below covers what is already retrieved).
    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[POS_A]),
        turath=FakeProvider("turath", _settings(), results=[POS_B]))
    out = _run(research_from_libraries(
        topic="شروط صحة البيع",
        chat=_research_chat(
            "الموضوع: شروط البيع\nسبعة شروط [L1] وخمسة [L2]."),
        chat_available=True, service=service,
        embed_fn=_zero_embed))
    assert out["searches_run"] == 1
    assert out["queries_used"] == ["شروط صحه البيع"]


_UMRAH_SHAFI = _result(
    "shamela", "800",
    "أركان العمرة عند الشافعية: أولها الإحرام، وثانيها "
    "الطواف، وثالثها السعي.",
    book_title="كتاب أركان العمرة", author="شافعي",
    page=3, printed_page=3)
_UMRAH_HANAFI = _result(
    "turath", "801",
    "أركان العمرة عند الأحناف: أولها الإحرام، وثانيها "
    "الطواف، وثالثها السعي.",
    book_title="كتاب أركان العمرة", author="حنفي",
    page=4, printed_page=4)
_UMRAH_FATWA = _result(
    "turath", "802",
    "فتوى جامعة طويلة في مناسك العمرة وأحكامها عند الشافعية "
    "والأحناف والمالكية والحنابلة تذكر الأركان والواجبات "
    "والسنن وتفصيلات كثيرة في أحكام الإحرام والطواف والسعي "
    "والحلق والتقصير وغيرها من المسائل التي يكثر السؤال عنها "
    "في المناسك وتحتاج إلى بيان مفصل من كتب الفقه المعتمدة.",
    book_title="فتاوى العمرة", author="مجموعة من المؤلفين",
    page=90, printed_page=90)


def test_research_pulls_below_cut_school_passage_into_evidence():
    # The all-schools fatwa ranks below the evidence cut
    # (long text, no exact phrase, low focus) while the two
    # short on-topic passages rank above it. Stage A pulled
    # it in as a Maliki/Hanbali carrier — but it holds NO
    # enumeration for either school, so under list-aware
    # coverage it must NOT be pulled in: a mention grounds
    # no theme. Maliki/Hanbali stay absent/mentioned_only
    # and the evidence is exactly the two list passages.
    service = _service(
        shamela=FakeProvider(
            "shamela", _settings(),
            results=[_UMRAH_SHAFI, _UMRAH_FATWA]),
        turath=FakeProvider(
            "turath", _settings(), results=[_UMRAH_HANAFI]))
    settings = _dc_replace(_settings(), research_max_evidence=2)
    summary = (
        "الموضوع: أركان العمرة عند الشافعية\n"
        "الإحرام ركن [L1].\n"
        "الموضوع: أركان العمرة عند الأحناف\n"
        "الإحرام ركن [L2].\n"
        "الموضوع: أركان العمرة عند المالكية\n"
        "الإحرام ركن [L3].")
    out = _run(research_from_libraries(
        topic="أركان العمرة",
        chat=_research_chat(summary), chat_available=True,
        service=service, embed_fn=_zero_embed, settings=settings))
    retrieved_ids = {r["book_id"] for r in out["retrieved"]}
    assert len(out["retrieved"]) == 2
    assert "802" not in retrieved_ids  # the below-cut fatwa
    assert retrieved_ids == {"800", "801"}
    statuses = {f["name"]: f["list_status"]
                for f in out["facets"]}
    assert statuses.get("المالكية") in ("absent", "mentioned_only")
    assert statuses.get("الحنابلة") in ("absent", "mentioned_only")


# -- item 3c: count-vs-list reconciliation ---------------------------------

def test_reconcile_count_digits_and_words():
    maliki = (
        "الموضوع: أركان الصلاة عند المالكية\n"
        "أركانها 15 ركناً:\n"
        "1 - النية [L1]\n2 - القيام [L1]\n3 - القراءة [L1]\n"
        "4 - الركوع [L1]\n5 - السجود [L1]\n6 - الجلوس [L1]\n")
    out = _reconcile_counts(maliki)
    assert "15" not in out
    assert "أركانها 6 أركان:" in out
    words = (
        "الموضوع: أركان الصيام عند الشافعية\n"
        "أركانها خمسة عشر ركناً:\n"
        "1- النية [L1]\n2- الإمساك [L1]\n3- الترتيب [L1]\n")
    assert "أركانها ثلاثة أركان:" in _reconcile_counts(words)
    count_after = (
        "عدد الأركان 15 [L1].\n"
        "1- النية [L1]\n2- الإمساك [L1]\n3- الترتيب [L1]\n")
    assert "عدد الأركان 3 [L1]." in _reconcile_counts(count_after)


def test_reconcile_count_leaves_supported_claims_alone():
    supported = (
        "أركانها 6 أركان:\n"
        "1- أ [L1]\n2- ب [L1]\n3- ج [L1]\n"
        "4- د [L1]\n5- هـ [L1]\n6- و [L1]\n")
    assert _reconcile_counts(supported) == supported
    no_claim = "1- النية [L1]\n2- القيام [L1]\n"
    assert _reconcile_counts(no_claim) == no_claim


_HAJJ_MALIKI_COUNT = _result(
    "turath", "703",
    "أركان الحج عند المالكية 6: الإحرام والطواف والسعي "
    "والوقوف والحلق والترتيب.",
    book_title="كتاب أركان الحج", author="مالكي",
    page=5, printed_page=5)


def test_research_reconciles_stated_count_with_shown_list():
    service = _service(
        shamela=FakeProvider("shamela", _settings(),
                             results=[_HAJJ_SHAFI]),
        turath=FakeProvider("turath", _settings(),
                            results=[_HAJJ_MALIKI_COUNT]))
    summary = (
        "الموضوع: أركان الحج عند الشافعية\n"
        "1- الإحرام [L1]\n2- الطواف [L1]\n"
        "الموضوع: أركان الحج عند المالكية\n"
        "أركانها 15 ركناً:\n"
        "1 - الإحرام [L2]\n2 - الطواف [L2]\n3 - السعي [L2]\n"
        "4 - الوقوف [L2]\n5 - الحلق [L2]\n6 - الترتيب [L2]\n")
    out = _run(research_from_libraries(
        topic="أركان الحج",
        chat=_research_chat(summary), chat_available=True,
        service=service, embed_fn=_zero_embed))
    body = "\n".join(t["text"] for t in out["themes"])
    # No stated count exceeds the items actually shown.
    assert "15" not in body
    assert "أركانها 6 أركان:" in body


# -- item 3d: no duplicated content in the payload ------------------------

def test_research_summary_never_duplicates_theme_bodies():
    service = _service(
        shamela=FakeProvider("shamela", _settings(),
                             results=[_HAJJ_SHAFI]),
        turath=FakeProvider("turath", _settings(),
                            results=[_HAJJ_MALIKI_COUNT]))
    summary = (
        "الموضوع: أركان الحج عند الشافعية\n"
        "1- الإحرام [L1]\n2- الطواف [L1]\n"
        "الموضوع: أركان الحج عند المالكية\n"
        "1- الإحرام [L2]\n2- الطواف [L2]\n")
    out = _run(research_from_libraries(
        topic="أركان الحج",
        chat=_research_chat(summary), chat_available=True,
        service=service, embed_fn=_zero_embed))
    assert len(out["themes"]) == 2
    # No theme body is a substring of the summary: the
    # content lives in exactly one place.
    for theme in out["themes"]:
        assert theme["text"]
        assert theme["text"] not in (out["summary"] or "")
    # No lead prose, no notes: the summary is empty, not a
    # repeat of the themes.
    assert out["summary"] == ""


def test_research_summary_keeps_lead_prose_only():
    service = _service(
        shamela=FakeProvider("shamela", _settings(),
                             results=[_HAJJ_SHAFI]),
        turath=FakeProvider("turath", _settings(),
                            results=[_HAJJ_MALIKI_COUNT]))
    summary = (
        "إليك ملخص أركان الحج [L1].\n"
        "الموضوع: أركان الحج عند الشافعية\n"
        "1- الإحرام [L1]\n"
        "الموضوع: أركان الحج عند المالكية\n"
        "1- الإحرام [L2]\n")
    out = _run(research_from_libraries(
        topic="أركان الحج",
        chat=_research_chat(summary), chat_available=True,
        service=service, embed_fn=_zero_embed))
    assert out["summary"] == "إليك ملخص أركان الحج [L1]."
    for theme in out["themes"]:
        assert theme["text"] not in (out["summary"] or "")
