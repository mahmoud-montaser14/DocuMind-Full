"""Libraries quality fix — General + Comparison + Research
(2026-12-08 round, mocked, no network).

Covers, with UNLISTED questions (never the prayer-pillars
question the defects were reported on):
* retrieval relevance — a dense on-topic passage outranks a
  long passage that merely mentions the query tokens once
  (focus / density leg);
* verification marking — Arabic-Indic digits in the evidence
  source Western digits in the answer; a line-start "1-"
  ordinal is structure, never «غير موثّق»; citation lines
  (volume/page) count as sourced;
* list numbering restarts at 1 per list;
* per-madhhab coverage — a «كل مذهب» question gets a facet
  search for the missing schools and an explicit coverage
  note naming the covered and the missing schools;
* comparison — a single distinct source degrades honestly
  (no LLM call, ``single_source``), and two «opinions»
  citing one source group are flagged with the verdict
  downgraded;
* research — theme numbering restarts, repeated list items
  are not re-listed across themes, expansion actually runs
  a facet search, and marking is the same rule as the other
  modes for the same content.
"""
import asyncio
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries import citations as lib_citations
from problem1_rag.libraries.citations import renumber_lists
from problem1_rag.libraries.providers import ProviderSearchResult
from problem1_rag.libraries.facets import (
    assemble_facet_evidence, facet_coverage_note,
)
from problem1_rag.libraries.rag import (
    answer_from_libraries, asks_all_madhhabs, covered_madhhabs,
)
from problem1_rag.libraries.ranking import rank_candidates
from problem1_rag.libraries.research import (
    compare_from_libraries, research_from_libraries,
)
from problem1_rag.libraries.schema import LibraryResult
from problem1_rag.notebooks import _mark_unsourced_numbers
from tests.problem1_rag.test_libraries_compare import (
    POS_A, POS_B, _chat_agreement, _chat_disagreement,
)
from tests.problem1_rag.test_libraries_service import (
    FakeProvider, _service, _settings,
)


def _zero_embed(texts):
    return [np.zeros(4) for _ in texts]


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


class QueryFakeProvider(FakeProvider):
    """Returns different mocked results per query substring:
    ``by_query`` is [(substring, [results])] in priority
    order; ``""`` matches every query (fallback)."""

    def __init__(self, name, settings, by_query):
        super().__init__(name, settings, results=[])
        self.by_query = by_query

    async def search(self, query, *, limit=10, book_id=None,
                     cursor=None, page=None, deadline=None):
        self.calls.append({"query": query, "limit": limit,
                           "book_id": book_id, "cursor": cursor,
                           "page": page})
        for needle, rows in self.by_query:
            if needle in query:
                return ProviderSearchResult(
                    results=list(rows)[:limit])
        return ProviderSearchResult(results=[])


# -- ranking: focus / density ------------------------------------------

def test_focus_demotes_long_passage_that_merely_mentions_query():
    # Unlisted question: wudu conditions. Both passages
    # contain every query token (binary lexical 1.0 for both)
    # — the short passage ABOUT the conditions must still win
    # over the 400-token article that mentions them once.
    query = "ما هي شروط صحة الوضوء؟"
    on_topic = _result(
        "shamela", "1",
        "شروط صحة الوضوء: الإسلام والتمييز والطهارة بالماء "
        "الطهور وعدم المانع من وصول الماء إلى البشرة، وشروط "
        "صحة الوضوء عند الفقهاء مبينة في كتب الفقه.",
        book_title="كتاب الطهارة")
    filler = " ".join(["كلام عام في الفقه والعبادات"] * 60)
    off_topic = _result(
        "turath", "2",
        filler + " شروط صحة الوضوء ذكرت في موضع آخر من الكتاب.",
        book_title="كتاب عام")
    ranked = rank_candidates([off_topic, on_topic], query,
                             settings=_settings(),
                             embed_fn=_zero_embed)
    assert ranked[0].result.book_id == "1"
    assert ranked[0].focus_score > ranked[1].focus_score
    assert ranked[0].fusion_score > ranked[1].fusion_score
    assert ranked[0].lexical_score == pytest.approx(
        ranked[1].lexical_score)


def test_focus_is_zero_for_empty_passage():
    ranked = rank_candidates(
        [_result("shamela", "1", "")], "ما هي شروط صحة البيع؟",
        settings=_settings(), embed_fn=_zero_embed)
    assert ranked[0].focus_score == pytest.approx(0.0)


# -- marking: one rule, Arabic-Indic digits + "-" ordinals -------------

def test_arabic_indic_digits_in_evidence_source_western_answer():
    # The evidence states ١٣; the answer writes 13 — the same
    # number, so no «غير موثّق» may appear.
    evidence = "أركان الصلاة عند الشافعية ١٣ ركنًا كما تقدم."
    marked = _mark_unsourced_numbers(
        "عند الشافعية 13 ركنًا [L1].", evidence)
    assert "(غير موثّق)" not in marked
    assert "13 ركنًا" in marked


def test_line_start_dash_ordinal_is_never_marked():
    evidence = "أركان الصلاة عند الشافعية ١٣ ركنًا."
    marked = _mark_unsourced_numbers(
        "1- النية [L1]\n2- القيام [L1]\n13- الترتيب [L1]",
        evidence)
    assert "(غير موثّق)" not in marked


def test_genuinely_unsourced_number_is_still_marked():
    evidence = "أركان الصلاة عند الشافعية ١٣ ركنًا."
    marked = _mark_unsourced_numbers(
        "وقيل 99 قولًا في المسألة [L1].", evidence)
    assert "99 (غير موثّق)" in marked


def test_citation_id_digit_is_never_marked():
    evidence = "نص بلا أرقام غربية."
    marked = _mark_unsourced_numbers(
        "الجواب موثّق [L1] والقول الثاني [L2].", evidence)
    assert "(غير موثّق)" not in marked


# -- list renumbering ----------------------------------------------------

def test_lists_restart_numbering_per_section():
    text = (
        "أركان الصيام عند الشافعية:\n"
        "1- النية [L1]\n2- الإمساك [L1]\n3- الترتيب [L1]\n"
        "أركان الصيام عند الأحناف:\n"
        "4- النية [L1]\n5- الإمساك [L1]\n6- القعدة [L1]")
    out = renumber_lists(text)
    # Both lists now start at 1 (the same first item twice).
    assert out.count("1- النية") == 2
    # The second list restarts: its first item is 1-, and no
    # item carries the continued 4-/5-/6- numbers.
    second = out.split("الأحناف:")[1]
    assert second.strip().startswith("1- النية")
    assert "4- النية" not in out
    assert "6- القعدة" not in out
    assert "3- القعدة" in second


def test_renumber_keeps_arabic_indic_numerals_and_midline_numbers():
    text = "١- النية\n٢- القيام\n٣- الترتيب\nوالفتوى رقم ٦١٨٨ لا تتغير."
    out = renumber_lists(text)
    assert out.startswith("١- النية")
    assert "٦١٨٨" in out  # mid-line reference untouched


def test_renumber_does_not_touch_prose_without_lists():
    text = "الجواب ثلاثة أقوال: الأول كذا والثاني كذا."
    assert renumber_lists(text) == text


# -- per-madhhab coverage -------------------------------------------------

def test_coverage_helpers_are_topic_free():
    # Unlisted topic (zakat conditions): the cue is the
    # universality wording, never the subject.
    assert asks_all_madhhabs("ما هي شروط صحة الزكاة حسب كل مذهب")
    assert asks_all_madhhabs("أحكام الصيام عند جميع المذاهب")
    assert not asks_all_madhhabs("ما هي شروط صحة البيع؟")
    assert not asks_all_madhhabs("ما حكم زكاة الفطر عند الشافعية؟")
    evidence = "قال الشافعية والأحناف في المسألة كذا وكذا."
    assert covered_madhhabs(evidence) == ["الشافعية", "الأحناف"]
    # List-aware coverage: the note fires on the per-facet
    # list state, not on name-mentions. Two complete lists
    # (Shafi'i, Hanafi) leave Maliki/Hanbali needing — and
    # the OLD assertion that "all four mentioned => no note"
    # is WRONG under the new semantics: mentions are not
    # lists, so a four-mention evidence still gets a note.
    shafi = _result(
        "shamela", "s1",
        "شروط صحة الزكاة عند الشافعية: النية والقيام.")
    hanafi = _result(
        "turath", "h1",
        "شروط صحة الزكاة عند الأحناف: القيام والقراءة.")
    pools = {
        None: rank_candidates([shafi, hanafi], "شروط صحه الزكاه",
                              embed_fn=_zero_embed),
        "الشافعية": rank_candidates(
            [shafi], "شروط صحه الزكاه عند الشافعية",
            embed_fn=_zero_embed),
        "الأحناف": rank_candidates(
            [hanafi], "شروط صحه الزكاه عند الأحناف",
            embed_fn=_zero_embed),
        "المالكية": [],
        "الحنابلة": [],
    }
    _, by_facet = assemble_facet_evidence(
        pools, topic="شروط صحه الزكاه", max_evidence=15)
    note = facet_coverage_note(
        "ما هي شروط صحة الزكاة حسب كل مذهب", by_facet,
        topic="شروط صحه الزكاه")
    assert note is not None
    assert "المالكية" in note and "الحنابلة" in note
    assert "الشافعية" in note  # complete: named as covered
    # Mention-only evidence for all four schools STILL gets
    # a note — mentions never satisfy coverage.
    mention = _result(
        "shamela", "m1",
        "قال الشافعية والأحناف والمالكية والحنابلة في المسألة.")
    pools_m = {
        None: rank_candidates([mention], "شروط صحه الزكاه",
                              embed_fn=_zero_embed),
        "الشافعية": rank_candidates(
            [mention], "شروط صحه الزكاه عند الشافعية",
            embed_fn=_zero_embed),
        "الأحناف": rank_candidates(
            [mention], "شروط صحه الزكاه عند الأحناف",
            embed_fn=_zero_embed),
        "المالكية": rank_candidates(
            [mention], "شروط صحه الزكاه عند المالكية",
            embed_fn=_zero_embed),
        "الحنابلة": rank_candidates(
            [mention], "شروط صحه الزكاه عند الحنابلة",
            embed_fn=_zero_embed),
    }
    _, by_facet_m = assemble_facet_evidence(
        pools_m, topic="شروط صحه الزكاه", max_evidence=15)
    assert facet_coverage_note(
        "ما هي شروط صحة الزكاة حسب كل مذهب", by_facet_m,
        topic="شروط صحه الزكاه") is not None


# -- General: facet expansion + coverage note + marking ------------------

_FATWA_ZAKAT = _result(
    "shamela", "100",
    "شروط صحة الزكاة عند الشافعية والأحناف: الأركان ٣ عند "
    "الشافعية: النية والقيام والقراءة، وعند الأحناف القيام "
    "والقراءة والقعدة.",
    book_title="فتاوى الزكاة", author="مجموعة من المؤلفين",
    volume=2, page=40, printed_page=40)
_MALIKI_ZAKAT = _result(
    "turath", "200",
    "شروط صحة الزكاة عند المالكية: النية والقراءة والقعدة "
    "عند المالكية.",
    book_title="كتاب الزكاة", author="مالكي",
    volume=1, page=9, printed_page=9)


def _rag_service_facet():
    shamela = QueryFakeProvider("shamela", _settings(), [
        ("المالكية", []),
        ("", [_FATWA_ZAKAT]),
    ])
    turath = QueryFakeProvider("turath", _settings(), [
        ("المالكية", [_MALIKI_ZAKAT]),
        ("", []),
    ])
    return _service(shamela=shamela, turath=turath), shamela, turath


def test_general_facet_search_finds_missing_school_and_notes_it():
    service, shamela, turath = _rag_service_facet()
    calls = []

    def _chat(messages, **kwargs):
        calls.append(messages)
        return ("شروط صحة الزكاة عند الشافعية كما ورد في [L1]:\n"
                "1- النية [L1]\n2- القيام [L1]\n"
                "وعند الأحناف 3 أركان [L1].\n"
                "وعند المالكية كما ورد في [L2]: النية [L2].")

    out = _run(answer_from_libraries(
        question="ما هي شروط صحة الزكاة حسب كل مذهب",
        chat=_chat, chat_available=True, service=service,
        embed_fn=_zero_embed))
    assert out["abstained"] is False
    # The supplementary search ran (a query naming المالكية)
    # and its passage joined the evidence.
    queries = [c["query"] for p in (shamela, turath)
               for c in p.calls]
    assert any("المالكية" in q for q in queries)
    assert any(r["book_id"] == "200" for r in out["retrieved"])
    # Coverage note: المالكية now covered, الحنابلة still
    # missing — named explicitly, never silent.
    assert "تنبيه عن التغطية" in out["answer"]
    assert "الحنابلة" in out["answer"]
    # Marking: "3" is sourced (evidence states ٣), the list
    # ordinals carry no mark, and no item is stamped.
    assert "3 (غير موثّق)" not in out["answer"]
    assert "1- النية (غير موثّق)" not in out["answer"]
    assert "1 (غير موثّق)-" not in out["answer"]


def test_general_facet_success_clears_base_provider_note():
    # A provider that fails the base search but answers the
    # facet search must not stay «unavailable» in the answer.
    from problem1_rag.libraries.providers import LibraryProviderError

    class _FlakyTurath(QueryFakeProvider):
        async def search(self, query, *, limit=10, book_id=None,
                         cursor=None, page=None, deadline=None):
            self.calls.append({"query": query, "limit": limit,
                               "book_id": book_id, "cursor": cursor,
                               "page": page})
            if "المالكية" not in query:
                raise LibraryProviderError("turath", "down")
            return ProviderSearchResult(results=[_MALIKI_ZAKAT])

    service = _service(
        shamela=QueryFakeProvider("shamela", _settings(), [
            ("المالكية", []), ("", [_FATWA_ZAKAT])]),
        turath=_FlakyTurath("turath", _settings(), []))
    out = _run(answer_from_libraries(
        question="ما هي شروط صحة الزكاة حسب كل مذهب",
        chat=lambda m, **k: "شروط الزكاة [L1] وعند المالكية [L2].",
        chat_available=True, service=service,
        embed_fn=_zero_embed))
    assert out["abstained"] is False
    assert "تعذّر الوصول" not in out["answer"]
    assert out["providers"]["turath"]["status"] == "success"


def test_general_no_expansion_without_universality_cue():
    service, shamela, turath = _rag_service_facet()
    out = _run(answer_from_libraries(
        question="ما هي شروط صحة الزكاة؟",
        chat=lambda m, **k: "شروط الزكاة [L1].",
        chat_available=True, service=service,
        embed_fn=_zero_embed))
    assert out["abstained"] is False
    assert "تنبيه عن التغطية" not in out["answer"]
    queries = [c["query"] for p in (shamela, turath)
               for c in p.calls]
    assert len(queries) == 2  # one search per provider, no facet
    assert not any("المالكية" in q for q in queries)


def test_general_marks_genuinely_unsourced_number():
    service = _service(
        shamela=FakeProvider("shamela", _settings(),
                             results=[_FATWA_ZAKAT]))
    out = _run(answer_from_libraries(
        question="ما هي شروط صحة الزكاة؟",
        chat=lambda m, **k: "عند الشافعية 3 أركان [L1]، "
                            "وقيل 99 قولًا [L1].",
        chat_available=True, service=service,
        embed_fn=_zero_embed))
    assert "3 (غير موثّق)" not in out["answer"]
    assert "99 (غير موثّق)" in out["answer"]


# -- Comparison: single source + same-group opinions ---------------------

def test_compare_single_source_degrades_without_llm():
    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[POS_A]),
        turath=FakeProvider("turath", _settings(), results=[]))
    calls = []
    out = _run(compare_from_libraries(
        question="ما هي شروط صحة البيع؟",
        chat=lambda m, **k: calls.append(m) or "x [L1].",
        chat_available=True, service=service,
        embed_fn=_zero_embed))
    # The LLM is never asked to COMPARE one source with
    # itself: the single call is the §4 expansion (search
    # planning), never a comparison prompt.
    assert len(calls) == 1
    assert "صيغ بحث بديلة" in calls[0][0]["content"]
    assert "قارن" not in calls[0][0]["content"]
    assert out["single_source"] is True
    assert out["disagreement_found"] is None
    assert "موقفًا واحدًا" in out["comparison"]
    assert "التحبير شرح التحرير" in out["comparison"]
    assert len(out["groups"]) == 1
    assert len(out["citations"]) == 1


def test_compare_two_opinions_from_one_source_are_flagged():
    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[POS_A]),
        turath=FakeProvider("turath", _settings(), results=[POS_B]))

    def _chat_both_from_l1(messages, **kwargs):
        return (
            "موضوع المسألة\nشروط صحة البيع.\n"
            "القول الأول ومصدره\nسبعة شروط [L1].\n"
            "القول الثاني ومصدره\nسبعة شروط [L1].\n"
            "أوجه الاتفاق\nاتفقا على الشروط [L1].\n"
            "أوجه الاختلاف\nاختلفا في العدد [L1].\n"
            "ملاحظات على اختلاف الطبعات أو النقل\nلا اختلاف.\n"
            "خلاصة مقارنة\nالخلاف في العدد.\n"
            "المصادر الأصلية\n[L1].\n"
            "الخلاف الحقيقي: نعم")

    out = _run(compare_from_libraries(
        question="ما هي شروط صحة البيع؟",
        chat=_chat_both_from_l1, chat_available=True,
        service=service, embed_fn=_zero_embed))
    assert out["single_source"] is False
    assert "المصدر نفسه" in out["comparison"]
    # The «نعم» verdict cannot stand on one source.
    assert out["disagreement_found"] is None


def test_compare_two_distinct_sources_keep_real_verdict():
    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[POS_A]),
        turath=FakeProvider("turath", _settings(), results=[POS_B]))
    out = _run(compare_from_libraries(
        question="ما هي شروط صحة البيع؟",
        chat=_chat_disagreement, chat_available=True,
        service=service, embed_fn=_zero_embed))
    assert out["disagreement_found"] is True
    assert "المصدر نفسه" not in out["comparison"]


def test_compare_agreement_still_reports_no_disagreement():
    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[POS_A]),
        turath=FakeProvider("turath", _settings(), results=[POS_B]))
    out = _run(compare_from_libraries(
        question="ما هي شروط صحة البيع؟",
        chat=_chat_agreement, chat_available=True,
        service=service, embed_fn=_zero_embed))
    assert out["disagreement_found"] is False


# -- Research: numbering, dedupe, expansion, unified marking ----------

_FATWA_FAST = _result(
    "shamela", "300",
    "أركان الصيام ٣ عند الشافعية والأحناف: النية والإمساك "
    "والترتيب عند الشافعية، والنية والإمساك عند الأحناف.",
    book_title="فتاوى الصيام", author="مجموعة من المؤلفين",
    volume=1, page=12, printed_page=12)
_MALIKI_FAST = _result(
    "turath", "400",
    "أركان الصيام عند المالكية: النية والإمساك والترتيب.",
    book_title="كتاب الصيام", author="مالكي",
    volume=1, page=5, printed_page=5)


def _research_service():
    shamela = QueryFakeProvider("shamela", _settings(), [
        ("المالكية", []),
        ("", [_FATWA_FAST]),
    ])
    turath = QueryFakeProvider("turath", _settings(), [
        ("المالكية", [_MALIKI_FAST]),
        ("", []),
    ])
    return _service(shamela=shamela, turath=turath), shamela, turath


def _research_chat(summary):
    state = {"n": 0}

    def _chat(messages, **kwargs):
        state["n"] += 1
        if state["n"] == 1:
            return '{"queries": []}'  # expansion: no proposals
        return summary
    return _chat


def test_research_theme_numbering_restarts_and_no_relist():
    service, _, _ = _research_service()
    summary = (
        "الموضوع: أركان الصيام عند الشافعية\n"
        "1- النية [L1]\n2- الإمساك [L1]\n3- الترتيب [L1]\n"
        "عدد الأركان 3 [L1].\n"
        "الموضوع: أركان الصيام عند الأحناف\n"
        "4- النية [L1]\n5- الإمساك [L1]\n6- القعدة [L1]\n"
        "وقيل 99 قولًا [L1].")
    out = _run(research_from_libraries(
        topic="ما هي أركان الصيام حسب كل مذهب",
        chat=_research_chat(summary), chat_available=True,
        service=service, embed_fn=_zero_embed))
    assert out["summary"] is not None
    # The generated text lives in the themes now (Stage A
    # item 3: the summary no longer duplicates theme bodies),
    # so the numbering / relist / marking assertions read the
    # joined theme bodies.
    body = "\n".join(t["text"] for t in out["themes"])
    # Numbering restarts in the second theme (no 4-/5-/6-).
    assert "4- النية" not in body
    assert "6- القعدة" not in body
    second = out["themes"][1]["text"]
    assert out["themes"][1]["title"].endswith("الأحناف")
    assert "1- القعدة" in second
    # The repeated items (النية، الإمساك) are NOT re-listed
    # in the second theme; the distinct item stays.
    assert body.count("الإمساك") == 1
    assert "القعدة" in body
    # Unified marking: "3" is sourced (evidence states ٣),
    # "99" is not — the same rule as General/Comparison.
    assert "3 (غير موثّق)" not in body
    assert "99 (غير موثّق)" in body
    # Themes are parsed from the repaired summary.
    assert len(out["themes"]) >= 2
    assert out["themes"][1]["evidence_ids"] == ["L1"]


def test_research_facet_expansion_runs_and_coverage_note_names_missing():
    service, shamela, turath = _research_service()
    summary = (
        "الموضوع: أركان الصيام عند الشافعية\n"
        "1- النية [L1]\n2- الإمساك [L1]\n"
        "الموضوع: أركان الصيام عند المالكية\n"
        "1- النية [L2]\n2- الإمساك [L2]\n")
    out = _run(research_from_libraries(
        topic="ما هي أركان الصيام حسب كل مذهب",
        chat=_research_chat(summary), chat_available=True,
        service=service, embed_fn=_zero_embed))
    # Base expansion is ONE search now (retrieval fix: the seed
    # is the normalised topic, so the old "topic + normalised
    # form" pair dedupes to one identical query) plus the facet
    # search for the missing schools: 2 searches total.
    assert out["searches_run"] >= 2
    assert any("المالكية" in q for q in out["queries_used"])
    assert any(r["book_id"] == "400" for r in out["retrieved"])
    # Coverage note names the still-missing school.
    assert "الحنابلة" in out["coverage_note"]
    assert "المالكية" in out["coverage_note"]
