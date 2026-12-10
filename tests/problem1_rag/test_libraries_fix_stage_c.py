"""Libraries Stage C fix round (2026-12-09) — mocked, no network.

The reported failure: production General answer to
«ما هي أركان الصلاة حسب كل مذهب؟» gave Shafi'i + Hanafi
lists only; Maliki/Hanbali got «لم يرد في الأدلة المرفقة
قائمة مفصلة». Stage 1 live diagnosis CORRECTED the early
assumptions about the evidence itself: the p.7375
four-madhhab fatwa explicitly DECLINES to enumerate
("سرد أركانها... يحتاج إلى بحث لا يتسع مجال الفتوى") and
the p.92 Maliki/Hanbali fatwa lists DIFFERENCES in
non-pillar rulings, not complete lists — neither passage
ever grounded a Maliki/Hanbali list. The complete lists
live elsewhere (الزحيلي p.813 for Maliki, الزركشي p.3 and
دليل الطالب pp.293-320 for Hanbali).

Stage C fixed three code flaws (Bug 1: `asks_all_madhhabs`
failed on trailing ؟; Bug 2: facet results never cracked
the top-`max_evidence` window after merge+re-rank; Bug 2b:
the Hanbali plural variant was misspelled «حنبله»). The
radical redesign (2026-12-09) REPLACED Stage C's
mention-based machinery — `inject_missing_school_evidence`
and `schools_needing_evidence` are deleted; coverage is
list-aware now (`facets_needing_lists`: a facet is covered
ONLY by a complete enumeration attributed to it) and the
evidence is assembled with reserved slots
(`assemble_facet_evidence`). This file's Stage C unit tests
were rewritten to the new semantics; the regression
questions and the «عند» facet-query form are kept.

Tests use UNLISTED questions wherever the behaviour is
general (the reported question is used only where the test
IS the reported regression).
"""
import asyncio
import sys
from dataclasses import replace as _dc_replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries.normalize import normalize_words
from problem1_rag.libraries.facets import (
    assemble_facet_evidence, facet_coverage_note,
    facet_list_status, facets_needing_lists,
)
from problem1_rag.libraries.rag import (
    answer_from_libraries, asks_all_madhhabs,
    covered_madhhabs_by_position, facet_search_query,
)
from problem1_rag.libraries.research import (
    compare_from_libraries, research_from_libraries,
)
from problem1_rag.libraries.schema import LibraryResult
from tests.problem1_rag.test_libraries_compare import (
    _chat_disagreement, _zero_embed,
)
from tests.problem1_rag.test_libraries_fix_stage_a import (
    _research_chat, _result, _run,
)
from tests.problem1_rag.test_libraries_quality_fix import (
    QueryFakeProvider,
)
from tests.problem1_rag.test_libraries_service import (
    FakeProvider, _service, _settings,
)


# -- Bug 1: cue detection ignores attached punctuation --------------------

def test_normalize_words_strips_attached_punctuation():
    assert normalize_words("مذهب؟") == ["مذهب"]
    assert normalize_words("كل، المذاهب!") == ["كل", "المذاهب"]
    assert normalize_words("؟ما هي أركان الصلاة؟") == [
        "ما", "هي", "اركان", "الصلاه"]
    assert normalize_words("") == []


def test_asks_all_madhhabs_ignores_attached_punctuation():
    # (question, expected) — unlisted topics and punctuation
    # forms; only the first row is the reported question.
    cases = [
        ("ما هي أركان الصلاة حسب كل مذهب؟", True),
        ("ما هي شروط الوضوء حسب كل مذهب?", True),
        ("ما هي أركان الحج حسب كل مذهب!", True),
        ("ما هي أركان الصيام حسب كل مذهب.", True),
        ("ما هي شروط الزكاة حسب كل مذهب،", True),
        ("؟ما هي أركان الصلاة حسب كل مذهب", True),
        ("ما هي أركان الصلاة حسب كل المذاهب؟", True),
        ("ما هي أركان الصلاة حسب جميع المذاهب؟", True),
        ("ما هي أركان الصلاة حسب جميع المذاهب", True),
        ("ما هي شروط البيع حسب كل مذهب؛", True),
        ("ما هي أركان الصلاة عند المالكية؟", False),
        ("ما هي أركان الصلاة عند الحنابلة؟", False),
        ("ما هي أركان الصلاة؟", False),
        ("ما هي شروط صحة البيع؟", False),
    ]
    for question, want in cases:
        assert asks_all_madhhabs(question) is want, question


# -- Bug 2b: Hanbali plural variant ---------------------------------------

def test_covered_by_position_counts_hanbali_plural():
    assert covered_madhhabs_by_position(
        "أركان الصلاة عند الحنابلة: النية والقيام.") == [
        "الحنابلة"]
    assert covered_madhhabs_by_position(
        "قال الحنابلة: النية ركن.") == ["الحنابلة"]
    # A chained attribution covers every school in the chain.
    assert covered_madhhabs_by_position(
        "عند الحنابلة والمالكية: النية ركن.") == [
        "المالكية", "الحنابلة"]
    # A bare title naming the schools attributes nothing.
    assert covered_madhhabs_by_position(
        "فروق في أحكام الصلاة بين مذهبي الحنابلة والمالكية."
        ) == []


def _ranked(texts, topic="اركان الصلاه حسب كل مذهب"):
    from problem1_rag.libraries.ranking import rank_candidates
    return rank_candidates(texts, topic, embed_fn=_zero_embed)


# -- Bug 2: the assembly rule (unit) --------------------------------
# Stage C's `inject_missing_school_evidence` is deleted by the
# radical redesign: the evidence is now ASSEMBLED with
# reserved slots (`assemble_facet_evidence`), not merged then
# patched. These tests pin the assembly semantics.

def test_assemble_reserves_slots_for_facet_lists():
    # Six base passages (Shafi'i/Hanafi lists) would fill a
    # merged top-5 on their own; the Maliki/Hanbali lists sit
    # in their facet pools. Assembly must give them reserved
    # slots in the 15-window.
    base = [
        _result("shamela", f"b{i}",
                "أركان الصلاة حسب كل مذهب عند الشافعية: النية "
                "والقيام والركوع والسجود أركان الصلاة حسب كل "
                "مذهب.", page=i + 1)
        for i in range(3)]
    base += [
        _result("turath", f"h{i}",
                "أركان الصلاة حسب كل مذهب عند الأحناف: القيام "
                "والركوع والسجود أركان الصلاة حسب كل مذهب.",
                page=i + 1)
        for i in range(3)]
    maliki = _result(
        "turath", "m1",
        "أركان الصلاة عند المالكية: النية وتكبيرة الإحرام "
        "والقيام.")
    hanbali = _result(
        "shamela", "n1",
        "أركان الصلاة عند الحنابلة: النية والقيام والركوع.")
    pools = {
        None: _ranked(base),
        "الشافعية": _ranked(base[:3], "اركان الصلاه عند الشافعية"),
        "الأحناف": _ranked(base[3:], "اركان الصلاه عند الأحناف"),
        "المالكية": _ranked([maliki], "اركان الصلاه عند المالكية"),
        "الحنابلة": _ranked([hanbali], "اركان الصلاه عند الحنابلة"),
    }
    evidence, by_facet = assemble_facet_evidence(
        pools, topic="اركان الصلاه", max_evidence=15)
    ids = [it.result.book_id for it in evidence]
    assert "m1" in ids and "n1" in ids
    assert len(ids) <= 15
    # Every facet's reservation holds its own list.
    assert by_facet["المالكية"][0].result.book_id == "m1"
    assert by_facet["الحنابلة"][0].result.book_id == "n1"


def test_assemble_never_evicts_sole_carrier():
    # Only one passage carries الشافعية; assembly builds up
    # and never evicts, so the sole carrier survives even in
    # a small window where other facets claim slots too.
    shafi = _result(
        "shamela", "s1",
        "أركان الصلاة حسب كل مذهب عند الشافعية: النية والقيام "
        "والركوع.")
    others = [
        _result("turath", f"h{i}",
                "أركان الصلاة حسب كل مذهب عند الأحناف: القيام "
                "والركوع والسجود أركان الصلاة حسب كل مذهب.",
                page=i + 1)
        for i in range(4)]
    maliki = _result(
        "turath", "m1",
        "أركان الصلاة عند المالكية: النية وتكبيرة الإحرام "
        "والقيام.")
    pools = {
        None: _ranked([shafi] + others),
        "الشافعية": _ranked([shafi], "اركان الصلاه عند الشافعية"),
        "الأحناف": _ranked(others, "اركان الصلاه عند الأحناف"),
        "المالكية": _ranked([maliki], "اركان الصلاه عند المالكية"),
    }
    evidence, _ = assemble_facet_evidence(
        pools, topic="اركان الصلاه", max_evidence=5)
    ids = [it.result.book_id for it in evidence]
    assert "m1" in ids and "s1" in ids
    assert len(ids) == 5


def test_assemble_mention_never_covers_a_facet():
    # A facet pool holding only a mention (no enumeration)
    # leaves the facet needing: a mention never occupies a
    # reservation as a list, and the coverage check says so.
    all_four = _result(
        "shamela", "a1",
        "أركان الصلاة عند الشافعية والأحناف والمالكية "
        "والحنابلة: أولها النية، وثانيها القيام، "
        "وثالثها الركوع.")
    mention = _result(
        "turath", "m1",
        "ذكر الفقهاء من الشافعية والأحناف والمالكية "
        "والحنابلة أن للصلاة أركانًا كثيرة.")
    # Mention-only pools: no list anywhere — the all-four
    # list below is a SEPARATE case, it legitimately covers
    # every facet and must not share pools with the mention.
    pools = {
        None: _ranked([mention]),
        "المالكية": _ranked([mention], "اركان الصلاه عند المالكية"),
    }
    evidence, by_facet = assemble_facet_evidence(
        pools, topic="اركان الصلاه", max_evidence=15)
    assert "المالكية" in facets_needing_lists(
        by_facet, facets=["المالكية"], topic="اركان الصلاه")
    status = facet_list_status(
        by_facet.get("المالكية", []), facet="المالكية",
        topic="اركان الصلاه",
        all_evidence_text="\n".join(
            it.result.text or "" for it in evidence))
    assert status.list_status in ("mentioned_only", "absent")
    # And the all-four list DOES cover: the note is None.
    pools2 = {
        None: _ranked([all_four]),
        "الشافعية": _ranked([all_four], "اركان الصلاه عند الشافعية"),
        "الأحناف": _ranked([all_four], "اركان الصلاه عند الأحناف"),
        "المالكية": _ranked([all_four], "اركان الصلاه عند المالكية"),
        "الحنابلة": _ranked([all_four], "اركان الصلاه عند الحنابلة"),
    }
    _, by_facet2 = assemble_facet_evidence(
        pools2, topic="اركان الصلاه", max_evidence=15)
    assert facet_coverage_note(
        "ما هي أركان الصلاة حسب كل مذهب؟", by_facet2,
        topic="اركان الصلاه") is None


# -- Bug 2: facet query form + thin coverage ---------------------------

def test_facet_search_query_uses_topic_core_and_ind():
    # The «عند» form: topic core + «عند» + missing schools.
    assert facet_search_query(
        "اركان الصلاه حسب كل مذهب",
        ["المالكية", "الحنابلة"]) == (
        "اركان الصلاه عند المالكية الحنابلة")
    assert facet_search_query(
        "شروط صحه البيع حسب المذاهب الاربعه",
        ["المالكية"]) == "شروط صحه البيع عند المالكية"
    # Unlisted: «جميع» scaffolding is stripped the same way.
    assert facet_search_query(
        "شروط صحه الزكاه حسب جميع المذاهب",
        ["الحنابلة"]) == "شروط صحه الزكاه عند الحنابلة"
    # A topic that is nothing but scaffolding falls back to
    # the full topic rather than an empty core.
    assert facet_search_query(
        "حسب كل مذهب", ["المالكية"]) == (
        "حسب كل مذهب عند المالكية")


def test_facets_needing_lists_counts_complete_enumerations():
    # List-aware coverage: ONE complete enumeration covers;
    # a partial enumeration and a bare mention do not. The
    # old min-2-passages rule is deleted.
    one_maliki = _result(
        "turath", "m1",
        "أركان الصلاة عند المالكية: أولها النية، "
        "وثانيها تكبيرة الإحرام، وثالثها القيام.")
    from problem1_rag.libraries.ranking import rank_candidates
    ranked = rank_candidates(
        [one_maliki], "اركان الصلاه", embed_fn=_zero_embed)
    assert facets_needing_lists(
        {"المالكية": ranked},
        facets=["الشافعية", "الأحناف", "المالكية", "الحنابلة"],
        topic="اركان الصلاه") == [
        "الشافعية", "الأحناف", "الحنابلة"]
    # A partial enumeration (declared 14, only 3 items on
    # this page) still needs — it triggers continuation
    # fetch, not coverage.
    partial = _result(
        "turath", "p1",
        "أركان الصلاة عند المالكية أربعة عشر: الأول: النية، "
        "والثاني: تكبيرة الإحرام، والثالث: القيام.")
    ranked_partial = rank_candidates(
        [partial], "اركان الصلاه", embed_fn=_zero_embed)
    assert "المالكية" in facets_needing_lists(
        {"المالكية": ranked_partial},
        facets=["المالكية"], topic="اركان الصلاه")
    # A mention-only passage grounds nothing.
    mention = _result(
        "turath", "m9",
        "ذكر الفقهاء من المالكية أن للصلاة أركانًا كثيرة.")
    ranked_mention = rank_candidates(
        [mention], "اركان الصلاه", embed_fn=_zero_embed)
    assert "المالكية" in facets_needing_lists(
        {"المالكية": ranked_mention},
        facets=["المالكية"], topic="اركان الصلاه")


# -- Bug 2: General integration (mocked providers) ------------------------

def _prayer_base():
    shamela = [
        _result("shamela", f"b{i}",
                "أركان الصلاة حسب كل مذهب عند الشافعية: أولها "
                "النية، وثانيها القيام، وثالثها الركوع، "
                "ورابعها السجود.",
                book_title="كتاب الصلاة", author="شافعي",
                page=i + 1, printed_page=i + 1)
        for i in range(3)]
    turath = [
        _result("turath", f"h{i}",
                "أركان الصلاة حسب كل مذهب عند الأحناف: أولها "
                "القيام، وثانيها الركوع، وثالثها السجود.",
                book_title="كتاب الصلاة", author="حنفي",
                page=i + 1, printed_page=i + 1)
        for i in range(3)]
    return shamela, turath


_MALIKI_PRAYER = _result(
    "turath", "m1",
    "أركان الصلاة عند المالكية: أولها النية، وثانيها "
    "تكبيرة الإحرام، وثالثها القيام، ورابعها الركوع، "
    "وخامسها السجود.",
    book_title="موسوعة أحكام الصلوات الخمس", author="مالكي",
    page=246, printed_page=246)
_HANBALI_PRAYER = _result(
    "shamela", "n1",
    "أركان الصلاة عند الحنابلة: أولها النية، وثانيها "
    "تكبيرة الإحرام، وثالثها القيام، ورابعها الركوع، "
    "وخامسها السجود.",
    book_title="فتاوى الشبكة الإسلامية", author="مجموعة",
    page=92, printed_page=92)


def _chat_prayer(messages, **kwargs):
    return ("أركان الصلاة عند الشافعية [L1]، وعند الأحناف [L2].")


def test_general_facet_injects_maliki_and_hanbali_into_evidence():
    # The reported question, verbatim: the facet search must
    # fire (Bug 1) AND its passages must reach the evidence
    # the answer is grounded in (Bug 2). Without the fix the
    # facet passages rank 7th/8th and never appear below.
    shamela_base, turath_base = _prayer_base()
    shamela = QueryFakeProvider("shamela", _settings(), [
        ("المالكية", [_HANBALI_PRAYER]), ("", shamela_base)])
    turath = QueryFakeProvider("turath", _settings(), [
        ("المالكية", [_MALIKI_PRAYER]), ("", turath_base)])
    service = _service(shamela=shamela, turath=turath)
    out = _run(answer_from_libraries(
        question="ما هي أركان الصلاة حسب كل مذهب؟",
        chat=_chat_prayer, chat_available=True, service=service,
        embed_fn=_zero_embed))
    assert out["abstained"] is False
    queries = [c["query"] for p in (shamela, turath)
               for c in p.calls]
    assert any("المالكية" in q for q in queries)
    retrieved_ids = [r["book_id"] for r in out["retrieved"]]
    assert "m1" in retrieved_ids and "n1" in retrieved_ids
    # The 15-window holds every distinct candidate here
    # (6 base + m1 + n1); the old 5-window assertion is
    # retired with the redesign.
    assert len(out["retrieved"]) == 8
    assert len(out["retrieved"]) <= 15
    # Full coverage: every facet reports a complete list, so
    # the coverage note must not fire.
    statuses = {f["name"]: f["list_status"]
                for f in out["facets"]}
    assert statuses == {"الشافعية": "complete",
                        "الأحناف": "complete",
                        "المالكية": "complete",
                        "الحنابلة": "complete"}
    assert "تنبيه عن التغطية" not in out["answer"]


def test_general_facet_fires_on_thin_single_passage_coverage():
    # The reported question's exact live shape: the base
    # evidence attributes a position to EVERY school — but
    # Maliki by one imam-following fatwa, Hanbali by one
    # concessions passage, Hanafi by the one list fatwa.
    # Under the old count-≥1 rule every school read as
    # «covered», the facet never fired, and the answer had
    # no Maliki/Hanbali list. One passage is thin, not
    # coverage: the facet must fire, in the «عند» form, and
    # the list-bearing facet passage must reach the evidence.
    base_shamela = [
        _result("shamela", "b0",
                "أركان الصلاة حسب كل مذهب عند الشافعية: النية "
                "والقيام والركوع والسجود، وأركان الصلاة حسب "
                "كل مذهب عند الأحناف: القيام والركوع والسجود.",
                book_title="كتاب الصلاة", author="مجموعة",
                page=7440, printed_page=7440),
        _result("shamela", "b1",
                "صلاة المأموم خلف إمام مخالف له في المذهب: "
                "إمامنا يتبع المذهب المالكي، وأركان الصلاة "
                "حسب كل مذهب مبينة في كتب الفقه.",
                book_title="فتاوى الشبكة الإسلامية",
                author="مجموعة", page=10827, printed_page=10827),
        _result("shamela", "b2",
                "أركان الصلاة حسب كل مذهب عند الشافعية: النية "
                "والقيام، أركان الصلاة حسب كل مذهب.",
                book_title="كتاب الصلاة", author="شافعي",
                page=3, printed_page=3),
    ]
    base_turath = [
        _result("turath", "h0",
                "أركان الصلاة حسب كل مذهب عند الحنابلة يصلي "
                "حسب حاله ولا إعادة عليه وهو مذهب الحنابلة.",
                book_title="موسوعة أحكام الصلوات الخمس",
                author="مالكي", page=397, printed_page=397),
        _result("turath", "h1",
                "أركان الصلاة حسب كل مذهب عند الشافعية: النية "
                "والقيام، أركان الصلاة حسب كل مذهب.",
                book_title="كتاب الصلاة", author="شافعي",
                page=4, printed_page=4),
    ]
    facet_all_four = _result(
        "turath", "m246",
        "أركان الصلاة عند المالكية: أولها النية، وثانيها "
        "تكبيرة الإحرام، وثالثها القيام، ورابعها الركوع، "
        "وخامسها السجود، وقد رتبتها بحسب ترتيبها من الصلاة، "
        "وعند الشافعية والأحناف والحنابلة مثلها.",
        book_title="موسوعة أحكام الصلوات الخمس", author="مالكي",
        page=246, printed_page=246)
    facet_diff = _result(
        "shamela", "n1",
        "فروق في أحكام الصلاة بين مذهبي الحنابلة والمالكية: "
        "النية ركن عند المالكية، والقيام ركن عند الحنابلة.",
        book_title="فتاوى الشبكة الإسلامية", author="مجموعة",
        page=92, printed_page=92)
    shamela = QueryFakeProvider("shamela", _settings(), [
        ("المالكية", [facet_diff]), ("", base_shamela)])
    turath = QueryFakeProvider("turath", _settings(), [
        ("المالكية", [facet_all_four]), ("", base_turath)])
    service = _service(shamela=shamela, turath=turath)
    out = _run(answer_from_libraries(
        question="ما هي أركان الصلاة حسب كل مذهب؟",
        chat=_chat_prayer, chat_available=True, service=service,
        embed_fn=_zero_embed))
    assert out["abstained"] is False
    queries = [c["query"] for p in (shamela, turath)
               for c in p.calls]
    # One query PER facet now (no combined facet query):
    # the Maliki query must run, and the Hanbali query too.
    assert "اركان الصلاه عند المالكية" in queries
    assert "اركان الصلاه عند الحنابلة" in queries
    retrieved_ids = [r["book_id"] for r in out["retrieved"]]
    assert "m246" in retrieved_ids
    assert len(out["retrieved"]) <= 15
    # The p.92 differences passage is no list (topic-head
    # gate), so Hanbali still needs a list and the note must
    # say so — Maliki is covered, Hanbali is not.
    statuses = {f["name"]: f["list_status"]
                for f in out["facets"]}
    assert statuses.get("المالكية") == "complete"
    assert statuses.get("الحنابلة") in ("mentioned_only", "absent")
    assert "تنبيه عن التغطية" in out["answer"]
    assert "الحنابلة" in out["answer"]


# -- Bug 2: Compare integration (same flaw) --------------------------------

def test_compare_facet_injects_maliki_and_hanbali_into_evidence():
    shamela_base = [
        _result("shamela", f"b{i}",
                "أركان الصلاة حسب كل مذهب عند الشافعية: النية "
                "والقيام والركوع والسجود أركان الصلاة حسب كل "
                "مذهب مبينة في كتب الفقه.",
                book_title="كتاب الصلاة", author="شافعي",
                page=i + 1, printed_page=i + 1)
        for i in range(4)]
    turath_base = [
        _result("turath", f"h{i}",
                "أركان الصلاة حسب كل مذهب عند الأحناف: القيام "
                "والركوع والسجود أركان الصلاة حسب كل مذهب "
                "مبينة في كتب الفقه.",
                book_title="كتاب الصلاة", author="حنفي",
                page=i + 1, printed_page=i + 1)
        for i in range(4)]
    shamela = QueryFakeProvider("shamela", _settings(), [
        ("المالكية", [_HANBALI_PRAYER]), ("", shamela_base)])
    turath = QueryFakeProvider("turath", _settings(), [
        ("المالكية", [_MALIKI_PRAYER]), ("", turath_base)])
    service = _service(shamela=shamela, turath=turath)
    out = _run(compare_from_libraries(
        question="ما هي أركان الصلاة حسب كل مذهب؟",
        chat=_chat_disagreement, chat_available=True,
        service=service, embed_fn=_zero_embed))
    retrieved_ids = [r["book_id"] for r in out["retrieved"]]
    assert "m1" in retrieved_ids and "n1" in retrieved_ids


# -- Research: extension verified for this question -----------------------

_PRAYER_SHAFI = _result(
    "shamela", "900",
    "أركان الصلاة عند الشافعية: أولها النية، وثانيها "
    "القيام، وثالثها الركوع.",
    book_title="كتاب الصلاة", author="شافعي",
    page=3, printed_page=3)
_PRAYER_HANAFI = _result(
    "turath", "901",
    "أركان الصلاة عند الأحناف: أولها القيام، وثانيها "
    "الركوع، وثالثها السجود.",
    book_title="كتاب الصلاة", author="حنفي",
    page=4, printed_page=4)
_PRAYER_FATWA = _result(
    "turath", "902",
    "فتوى جامعة طويلة في أركان الصلاة وأحكامها عند "
    "المالكية والحنابلة تذكر الأركان والواجبات والسنن "
    "وتفصيلات كثيرة في أحكام الصلاة والقيام والركوع "
    "والسجود والتشهد والتسليم وغيرها من المسائل التي يكثر "
    "السؤال عنها في العبادات وتحتاج إلى بيان مفصل من كتب "
    "الفقه المعتمدة.",
    book_title="فتاوى الصلاة", author="مجموعة من المؤلفين",
    page=90, printed_page=90)
_PRAYER_MENTION = _result(
    "turath", "903",
    "ذكر الفقهاء من الشافعية والأحناف والمالكية والحنابلة "
    "أن للصلاة أركانًا كثيرة وتفصيلات تحتاج إلى بيان مفصل "
    "من كتب الفقه المعتمدة في أحكام الصلاة والطهارة "
    "والعبادات وما يتعلق بها من مسائل يكثر السؤال عنها.",
    book_title="فتاوى الصلاة", author="مجموعة من المؤلفين",
    page=91, printed_page=91)


def test_research_pulls_prayer_maliki_hanbali_below_cut():
    # This question's shape in Research: the all-schools
    # fatwa ranks below the evidence cut (long text, low
    # focus) while the two short passages rank above it.
    # Stage C's extension pulled it in as a Maliki/Hanbali
    # carrier — but the fatwa holds NO enumeration for
    # either school, so under list-aware coverage it must
    # NOT be pulled in as a list carrier: a mention grounds
    # no theme. Maliki/Hanbali stay absent/mentioned_only
    # and the evidence is exactly the two list passages.
    service = _service(
        shamela=FakeProvider(
            "shamela", _settings(),
            results=[_PRAYER_SHAFI, _PRAYER_FATWA]),
        turath=FakeProvider(
            "turath", _settings(), results=[_PRAYER_HANAFI]))
    settings = _dc_replace(_settings(), research_max_evidence=2)
    summary = (
        "الموضوع: أركان الصلاة عند الشافعية\n"
        "النية ركن [L1].\n"
        "الموضوع: أركان الصلاة عند الأحناف\n"
        "القيام ركن [L2].\n"
        "الموضوع: أركان الصلاة عند المالكية\n"
        "النية ركن [L3].")
    out = _run(research_from_libraries(
        topic="أركان الصلاة",
        chat=_research_chat(summary), chat_available=True,
        service=service, embed_fn=_zero_embed, settings=settings))
    retrieved_ids = {r["book_id"] for r in out["retrieved"]}
    assert "902" not in retrieved_ids
    assert retrieved_ids == {"900", "901"}
    statuses = {f["name"]: f["list_status"]
                for f in out["facets"]}
    assert statuses.get("المالكية") in ("absent", "mentioned_only")
    assert statuses.get("الحنابلة") in ("absent", "mentioned_only")


def test_research_extension_ignores_bare_name_mention():
    # Same shape, but the below-cut passage only NAMES the
    # schools collectively — no attributed position. Under
    # the old name-mention rule it was pulled in; a mention
    # grounds no theme, so it must stay out.
    service = _service(
        shamela=FakeProvider(
            "shamela", _settings(),
            results=[_PRAYER_SHAFI, _PRAYER_MENTION]),
        turath=FakeProvider(
            "turath", _settings(), results=[_PRAYER_HANAFI]))
    settings = _dc_replace(_settings(), research_max_evidence=2)
    summary = (
        "الموضوع: أركان الصلاة عند الشافعية\n"
        "النية ركن [L1].\n"
        "الموضوع: أركان الصلاة عند الأحناف\n"
        "القيام ركن [L2].")
    out = _run(research_from_libraries(
        topic="أركان الصلاة",
        chat=_research_chat(summary), chat_available=True,
        service=service, embed_fn=_zero_embed, settings=settings))
    assert not any(r["book_id"] == "903" for r in out["retrieved"])
