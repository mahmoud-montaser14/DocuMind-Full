"""Libraries radical redesign (2026-12-09) — list detection,
list-aware coverage, query building, assembly, ranking boost,
and mocked integration for all three paths. Mocked, no network.

The fixtures are the stage-1 VERIFIED passages (p.246,
الزحيلي p.813, الزركشي p.3, دليل الطالب p.293, p.92, p.7375,
p.6136) plus UNLISTED forms, per the standing preference for
smart, intent-based solutions proven with cases beyond the
one failing question.
"""
import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries.facets import (
    assemble_facet_evidence, detect_grouping,
    facet_coverage_note, facet_list_status,
    facet_search_queries, facets_needing_lists,
    fetch_continuations,
)
from problem1_rag.libraries.lists import (
    attribute_enumeration, detect_enumerations, ends_mid_list,
    list_score, passage_declines,
)
from problem1_rag.libraries.rag import answer_from_libraries
from problem1_rag.libraries.ranking import rank_candidates
from problem1_rag.libraries.research import (
    compare_from_libraries, research_from_libraries,
)
from tests.problem1_rag.test_libraries_compare import (
    _chat_disagreement, _run, _zero_embed,
)
from tests.problem1_rag.test_libraries_fix_stage_a import (
    _research_chat, _result,
)
from tests.problem1_rag.test_libraries_quality_fix import (
    QueryFakeProvider,
)
from tests.problem1_rag.test_libraries_service import (
    FakeProvider, _service, _settings,
)


# -- stage-1 verified passages -------------------------------------------

# موسوعة أحكام الصلوات الخمس p.246: a 16-item GENERAL enumeration
# with per-school notes, spanning pp.246–249. This page holds
# items 1–6 and ends mid-list (no terminator): complete by the
# detection rule, partial by the page.
P246 = (
    "نأتي على ذكر أركان الصلاة: الأول: النية ركن عند المالكية، "
    "والثاني: تكبيرة الإحرام، والثالث: القيام، والرابع: قراءة "
    "القرآن، والخامس: الركوع، والسادس: الرفع من الركوع")
P247 = (
    "والسابع: السجود، والثامن: الرفع منه، والتاسع: الجلوس بين "
    "السجدتين.")

# الزحيلي p.813 (book 384): the complete Maliki list.
ZUHAYLI_813 = (
    "قال المالكية: فرائض الصلاة أربع عشرة فريضة وهي: النية، "
    "وتكبيرة الإحرام، والقيام لها في الفرض، وقراءة الفاتحة، "
    "والركوع، والرفع منه، والسجود، والرفع منه، والجلوس بين "
    "السجدتين، والتشهد الأخير، والصلاة على النبي، والسلام، "
    "والطمأنينة، والترتيب.")

# شرح الزركشي على مختصر الخرقي, vol 2 p.3: the complete
# Hanbali list (6 comma-segments refining to the declared 8).
ZARQASHI_3 = (
    "أركان الصلاة عند الحنابلة عدها ثمانية: تكبيرة الإحرام، "
    "وقراءة الفاتحة، والركوع والاعتدال بعده، والسجود "
    "والاعتدال بعده، والتشهد الأخير، والسلام.")

# شرح دليل الطالب p.293: 14-item Hanbali enumeration, only
# the first 3 items on this page (أحدها-form ordinals).
DALIL_293 = (
    "أركان الصلاة عند الحنابلة أربعة عشر: أحدها: النية، "
    "وثانيها: تكبيرة الإحرام، وثالثها: القيام.")

# p.92: the Maliki/Hanbali fatwa lists DIFFERENCES in
# non-pillar rulings, not complete lists.
P92 = (
    "فروق في أحكام الصلاة بين مذهبي الحنابلة والمالكية: النية "
    "ركن عند المالكية، والقيام ركن عند الحنابلة.")

# p.7375: the four-madhhab fatwa explicitly DECLINES to
# enumerate.
P7375 = (
    "أما أركان الصلاة وواجباتها عند المذاهب الأربعة فسرد "
    "أركانها وواجباتها يحتاج إلى بحث لا يتسع مجال الفتوى "
    "فليرجع إلى كتب الفقه.")

# p.6136: counts WITHOUT items — never coverage.
P6136 = (
    "أركان الصلاة عند الحنابلة أربعة عشر وعند المالكية خمسة "
    "عشر وعند الشافعية ثمانية عشر وعند الأحناف ستة.")

TOPIC = "اركان الصلاه"


def _attributed(text, topic=TOPIC, facets=None):
    """(enum, attribution) for the first detected enum."""
    from problem1_rag.libraries.facets import _MADHHAB_NORM_VARIANTS
    enums = detect_enumerations(text, topic=topic)
    assert enums, text
    enum = enums[0]
    attribute_enumeration(
        enum, facet_names=facets or [
            "الشافعية", "الأحناف", "المالكية", "الحنابلة"],
        facet_variants=_MADHHAB_NORM_VARIANTS, passage_text=text)
    return enum


# -- list detection: the verified passages -------------------------------

def test_p246_is_l1_six_items_cut_at_page_end():
    enums = detect_enumerations(P246, topic=TOPIC)
    assert len(enums) == 1
    enum = enums[0]
    assert enum.markers == "L1"
    assert len(enum.items) == 6
    # Complete by the detection rule (no declared count, >=3
    # items) — but the page is cut mid-list, so the unit is
    # partial by the page, never presented as the whole list.
    assert enum.completeness == "complete"
    assert ends_mid_list(enum, P246) is True
    # The per-item school note does NOT attribute the whole
    # list: in the global pool the موسوعة list is A0.
    assert enum.attribution == "none" and enum.facet is None
    assert list_score(P246, topic=TOPIC) == 1.0


def test_zuhayli_813_is_complete_maliki_fourteen():
    enum = _attributed(ZUHAYLI_813)
    assert enum.markers == "L3"
    assert enum.completeness == "complete"
    assert enum.declared_count == 14
    assert len(enum.items) == 14
    assert enum.facet == "المالكية"
    assert enum.attribution == "confirmed"
    assert list_score(ZUHAYLI_813, topic=TOPIC,
                      facet="المالكية") == 1.0


def test_zarqashi_3_is_complete_hanbali_eight():
    enum = _attributed(ZARQASHI_3)
    assert enum.markers == "L3"
    assert enum.completeness == "complete"
    assert enum.declared_count == 8
    assert len(enum.items) == 8
    assert enum.facet == "الحنابلة"
    assert enum.attribution == "confirmed"


def test_dalil_293_is_partial_three_of_fourteen():
    enum = _attributed(DALIL_293)
    assert enum.markers == "L1"
    assert enum.completeness == "partial"
    assert enum.declared_count == 14
    assert len(enum.items) == 3
    assert enum.facet == "الحنابلة"
    assert list_score(DALIL_293, topic=TOPIC,
                      facet="الحنابلة") == 0.4


def test_p92_differences_list_scores_zero():
    # The topic-head gate excludes the differences-list: its
    # list is real but off-topic, so it never boosts and
    # never covers.
    assert list_score(P92, topic=TOPIC) == 0.0
    assert list_score(P92, topic=TOPIC, facet="المالكية") == 0.0
    assert list_score(P92, topic=TOPIC, facet="الحنابلة") == 0.0


def test_p7375_declines_and_scores_zero():
    assert passage_declines(P7375) is True
    assert list_score(P7375, topic=TOPIC) == 0.0
    enums = detect_enumerations(P7375, topic=TOPIC)
    assert enums and all(e.declines for e in enums)


def test_p6136_counts_without_items_are_no_list():
    assert detect_enumerations(P6136, topic=TOPIC) == []
    assert list_score(P6136, topic=TOPIC) == 0.0


# -- list detection: unlisted forms --------------------------------------

def test_western_digit_numbered_list():
    text = "شروط البيع ثلاثة: 1- العقل، 2- البلوغ، 3- الرضا."
    enums = detect_enumerations(text, topic="شروط صحه البيع")
    assert len(enums) == 1
    assert enums[0].markers == "L2"
    assert enums[0].completeness == "complete"
    assert len(enums[0].items) == 3


def test_awwalha_verse_style_enumeration():
    text = ("أركان الإيمان ستة: أولها الإيمان بالله، وثانيها "
            "الإيمان بالملائكة، وثالثها الإيمان بالكتب.")
    enums = detect_enumerations(text, topic="اركان الايمان")
    assert len(enums) == 1
    assert enums[0].markers == "L1"
    # Declared 6, only 3 items on this page: partial.
    assert enums[0].completeness == "partial"
    assert enums[0].declared_count == 6
    assert len(enums[0].items) == 3


def test_colon_list_with_no_count_is_partial_never_complete():
    # Stage E, rule 1: a bare comma-split with no declared
    # count and no ordinal/numbered markers is NEVER complete
    # — it is the shape every prose false positive took (a
    # hadith narration, a fatwa, a verse chopped at commas).
    # It is still an enumeration (partial), so it can trigger
    # the rescue paths instead of suppressing them.
    text = "شروط البيع: العقل، والبلوغ، والرضا."
    enums = detect_enumerations(text, topic="شروط صحه البيع")
    assert len(enums) == 1
    assert enums[0].markers == "L4"
    assert enums[0].completeness == "partial"
    assert enums[0].attribution == "none"
    assert list_score(text, topic="شروط صحه البيع") == 0.4


def test_list_inside_quotation_is_quoted_not_attributed():
    text = "قال في المغني: أركان الصلاة ثلاثة: النية، والقيام، والركوع."
    enum = _attributed(text)
    assert enum.attribution == "quoted"
    assert enum.facet is None
    assert enum.quoted_source == "قال في المغني:"


def test_two_item_list_is_complete():
    # Phase 7: the >=3 floor is gone — a genuine 2-item
    # numbered run IS complete (its own marker count is the
    # anchor), so the score is 1.0, not 0.4.
    text = "أركان الصلاة: 1- النية، 2- القيام."
    enums = detect_enumerations(text, topic=TOPIC)
    assert len(enums) == 1
    assert enums[0].markers == "L2"
    assert enums[0].completeness == "complete"
    assert list_score(text, topic=TOPIC) == 1.0


def test_off_topic_list_scores_zero():
    # A hajj-pillars list can never be boosted into a prayer
    # answer, however complete it is. (Ordinal form: a bare
    # comma-split is partial since Stage E, so the genuine
    # complete form is used here.)
    text = ("أركان الحج عند الشافعية: أولها الإحرام، وثانيها "
            "الطواف، وثالثها السعي.")
    assert list_score(text, topic=TOPIC) == 0.0
    assert list_score(text, topic="اركان الحج") == 1.0


# -- coverage: list-aware, not mention-based ------------------------------

def _ranked_lists(texts, topic=TOPIC):
    return rank_candidates(
        [_result("shamela", f"b{i}", t) for i, t in enumerate(texts)],
        topic, embed_fn=_zero_embed)


def test_mention_only_is_needing():
    mention = _ranked_lists([
        "ذكر الفقهاء من الشافعية والأحناف أن للحج أركانًا كثيرة."])
    assert facets_needing_lists(
        {"الشافعية": mention}, facets=["الشافعية"],
        topic="اركان الحج") == ["الشافعية"]


def test_one_complete_enumeration_covers():
    covered = _ranked_lists([
        "أركان الحج عند الشافعية: أولها الإحرام، وثانيها "
        "الطواف، وثالثها السعي."])
    assert facets_needing_lists(
        {"الشافعية": covered}, facets=["الشافعية"],
        topic="اركان الحج") == []


def test_partial_enumeration_is_needing():
    partial = _ranked_lists([DALIL_293])
    assert facets_needing_lists(
        {"الحنابلة": partial}, facets=["الحنابلة"],
        topic=TOPIC) == ["الحنابلة"]
    status = facet_list_status(
        partial, facet="الحنابلة", topic=TOPIC)
    assert status.list_status == "partial"
    assert status.item_count == 3


def test_provisional_attribution_covers_but_is_marked():
    # An unattributed complete list, retrieved by the facet's
    # own query, is provisional (A3, D4 default) — it covers,
    # and the coverage says so explicitly.
    unattributed = _ranked_lists([
        "أركان الحج: أولها الإحرام، وثانيها الطواف، وثالثها "
        "السعي."])
    pools = {
        None: unattributed,
        "المالكية": unattributed,
    }
    _, by_facet = assemble_facet_evidence(
        pools, topic="اركان الحج", max_evidence=15)
    assert "المالكية" not in facets_needing_lists(
        by_facet, facets=["المالكية"], topic="اركان الحج")
    status = facet_list_status(
        by_facet["المالكية"], facet="المالكية", topic="اركان الحج")
    assert status.list_status == "complete"
    assert status.attribution == "provisional"


# -- query building ---------------------------------------------------------

def test_madhhab_decomposition_ignores_trailing_punctuation():
    for question in ("ما هي أركان الصلاة حسب كل مذهب؟",
                     "ما هي أركان الصلاة حسب كل مذهب"):
        dec = detect_grouping(question)
        assert dec.group_kind == "madhhab"
        assert dec.facets == ["الشافعية", "الأحناف",
                              "المالكية", "الحنابلة"]


def test_named_group_extraction():
    # Facet names are NORMALISED (ة -> ه), like search topics:
    # _named_groups works on the normalised question text.
    dec = detect_grouping("قارن بين الشافعية والمالكية في أركان الصلاة")
    assert dec.group_kind == "named"
    assert dec.facets == ["الشافعيه", "المالكيه"]
    dec = detect_grouping("ما هي أركان الصلاة عند الشافعية والمالكية؟")
    assert dec.facets == ["الشافعيه", "المالكيه"]


def test_no_grouping_is_a_single_none_facet():
    dec = detect_grouping("ما هي شروط صحة البيع؟")
    assert dec.group_kind == "none"
    assert dec.facets == [None]


def test_facet_query_form_is_per_facet_ind():
    assert facet_search_queries(TOPIC, ["المالكية"]) == [
        "اركان الصلاه عند المالكية"]
    assert facet_search_queries(TOPIC, ["المالكية", "الحنابلة"]) == [
        "اركان الصلاه عند المالكية",
        "اركان الصلاه عند الحنابلة"]


# -- assembly: reserved slots in the 15-window ----------------------------

def _facet_list(facet, n, topic="اركان الحج"):
    """`n` distinct complete lists attributed to `facet`."""
    return [
        _result("shamela", f"{facet}-{i}",
                f"أركان الحج عند {facet}: أولها الإحرام، وثانيها "
                f"الطواف، وثالثها السعي.",
                book_title="كتاب الحج", page=i + 1)
        for i in range(n)]


def test_assembly_reserves_three_per_facet_in_fifteen_window():
    facets = ["الشافعية", "الأحناف", "المالكية", "الحنابلة"]
    pools = {None: _ranked_lists([
        "أركان الحج: الإحرام والطواف والسعي."] * 3,
        topic="اركان الحج")}
    for facet in facets:
        pools[facet] = rank_candidates(
            _facet_list(facet, 3), f"اركان الحج عند {facet}",
            embed_fn=_zero_embed)
    evidence, by_facet = assemble_facet_evidence(
        pools, topic="اركان الحج", max_evidence=15)
    assert len(evidence) == 15
    for facet in facets:
        assert len(by_facet[facet]) == 3


def test_assembly_sole_carrier_survives_small_window():
    # Unlisted topic (fasting): the base pool's only Shafi'i
    # list must survive a 5-window where other facets claim
    # slots too — assembly builds up, never evicts.
    sole = _result(
        "shamela", "s1",
        "أركان الصيام عند الشافعية: أولها النية، وثانيها "
        "الإمساك، وثالثها الترتيب.")
    hanafi = [
        _result("turath", f"h{i}",
                "أركان الصيام عند الأحناف: النية والإمساك.")
        for i in range(4)]
    maliki = _result(
        "turath", "m1",
        "أركان الصيام عند المالكية: أولها النية، وثانيها "
        "الإمساك، وثالثها الترتيب.")
    pools = {
        None: rank_candidates(
            [sole] + hanafi, "اركان الصيام", embed_fn=_zero_embed),
        "الشافعية": rank_candidates(
            [sole], "اركان الصيام عند الشافعية",
            embed_fn=_zero_embed),
        "الأحناف": rank_candidates(
            hanafi, "اركان الصيام عند الأحناف",
            embed_fn=_zero_embed),
        "المالكية": rank_candidates(
            [maliki], "اركان الصيام عند المالكية",
            embed_fn=_zero_embed),
    }
    evidence, _ = assemble_facet_evidence(
        pools, topic="اركان الصيام", max_evidence=5)
    ids = [it.result.book_id for it in evidence]
    assert "s1" in ids and "m1" in ids
    assert len(ids) == 5


def test_assembly_flex_fills_by_global_rank():
    maliki_list = _result(
        "shamela", "m1",
        "أركان الحج عند المالكية: أولها الإحرام، وثانيها "
        "الطواف، وثالثها السعي.")
    base_texts = [
        "أركان الحج: أولها الإحرام، وثانيها الطواف، وثالثها "
        "السعي، ورابعها الوقوف بعرفة.",
        "أركان الحج عند الشافعية: أولها الإحرام، وثانيها "
        "الطواف، وثالثها السعي.",
        "أركان الحج: أولها الإحرام، وثانيها الطواف، وثالثها "
        "السعي.",
        "أحكام الحج كثيرة وتفصيلاتها في كتب الفقه.",
        "الحج ركن من أركان الإسلام الخمسة.",
    ]
    base = rank_candidates(
        [_result("shamela", f"b{i}", t) for i, t in enumerate(base_texts)],
        "اركان الحج", embed_fn=_zero_embed)
    pools = {
        None: base,
        "المالكية": rank_candidates(
            [maliki_list], "اركان الحج عند المالكية",
            embed_fn=_zero_embed),
        "الحنابلة": [],
    }
    evidence, _ = assemble_facet_evidence(
        pools, topic="اركان الحج", max_evidence=5)
    ids = [it.result.book_id for it in evidence]
    assert "m1" in ids
    # Flex takes the globally best remaining passages, in
    # rank order — the top base passages, not arbitrary ones.
    assert ids[1:] == [it.result.book_id for it in base[:4]]
    assert len(ids) == 5


def test_continuation_merge_p246_p247_is_one_unit():
    item = _result(
        "shamela", "300", P246,
        book_title="موسوعة أحكام الصلوات الخمس",
        page=246, printed_page=246, digital_page_id=1000)
    ranked = rank_candidates([item], TOPIC, embed_fn=_zero_embed)
    pages = {1001: SimpleNamespace(
        text=P247, page=247, digital_page_id=1001)}

    class _Pages:
        async def read(self, library, book_id, page_id=None, **kw):
            return pages.get(page_id)

    _run(fetch_continuations(
        ranked, service=_Pages(), topic=TOPIC))
    assert ranked[0].result.page_range == "246–247"
    merged = detect_enumerations(ranked[0].result.text, topic=TOPIC)
    assert len(merged) == 1
    assert len(merged[0].items) == 9
    assert ends_mid_list(merged[0], ranked[0].result.text) is False


# -- ranking boost -----------------------------------------------------------

def test_list_boost_is_exactly_the_list_weight():
    # Same words, same book: the ONLY difference is the
    # declared count that makes a list — so the fusion gap is
    # exactly the list weight (0.10), nothing else. (A bare
    # colon list is partial since Stage E, so the genuine
    # complete form — a declared count — is used here.)
    with_list = _result(
        "shamela", "a1",
        "أركان الصلاة عند الشافعية ثلاثة: النية والقيام والركوع.")
    without_list = _result(
        "shamela", "a2",
        "أركان الصلاة عند الشافعية النية والقيام والركوع.")
    ranked = rank_candidates(
        [with_list, without_list], TOPIC, embed_fn=_zero_embed)
    by_id = {it.result.book_id: it for it in ranked}
    assert by_id["a1"].list_score == 1.0
    assert by_id["a2"].list_score == 0.0
    assert (by_id["a1"].fusion_score
            - by_id["a2"].fusion_score) == pytest.approx(0.10)


def test_p92_style_list_scores_zero_in_ranking():
    ranked = rank_candidates(
        [_result("shamela", "p92", P92)], TOPIC,
        embed_fn=_zero_embed)
    assert ranked[0].list_score == 0.0


# -- mocked integration: all three paths -------------------------------------

_HAJJ_MALIKI = _result(
    "turath", "m1",
    "أركان الحج عند المالكية: أولها الإحرام، وثانيها الطواف، "
    "وثالثها السعي.",
    book_title="موسوعة الحج", author="مالكي",
    page=12, printed_page=12)
_HAJJ_HANAFI = _result(
    "shamela", "h1",
    "أركان الحج عند الأحناف: أولها الإحرام، وثانيها الطواف، "
    "وثالثها السعي.",
    book_title="كتاب الحج", author="حنفي",
    page=3, printed_page=3)
_HAJJ_SHAFI = _result(
    "shamela", "s1",
    "أركان الحج عند الشافعية: أولها الإحرام، وثانيها الطواف، "
    "وثالثها السعي.",
    book_title="كتاب الحج", author="شافعي",
    page=5, printed_page=5)
_HAJJ_DECLINE = _result(
    "turath", "d1",
    "أما أركان الحج عند الشافعية فسردها يحتاج إلى بحث لا "
    "يتسع مجال الفتوى فليرجع إلى كتب الفقه.",
    book_title="فتاوى الحج", author="مجموعة",
    page=40, printed_page=40)


def _hajj_service():
    # One facet pool is empty (Hanbali: no results at all)
    # and one holds only a declining passage (Shafi'i).
    shamela = QueryFakeProvider("shamela", _settings(), [
        ("المالكية", [_HAJJ_MALIKI]),
        ("الحنابلة", []),
        ("الشافعية", [_HAJJ_DECLINE]),
        ("الأحناف", [_HAJJ_HANAFI]),
        ("", [_HAJJ_SHAFI, _HAJJ_HANAFI]),
    ])
    turath = QueryFakeProvider("turath", _settings(), [
        ("المالكية", [_HAJJ_MALIKI]),
        ("الحنابلة", []),
        ("الشافعية", [_HAJJ_DECLINE]),
        ("الأحناف", [_HAJJ_HANAFI]),
        ("", []),
    ])
    return _service(shamela=shamela, turath=turath)


def _hajj_statuses(out):
    return {f["name"]: f["list_status"] for f in out["facets"]}


def test_general_integration_hajj_facets():
    service = _hajj_service()
    captured = []

    def _chat(messages, **kwargs):
        captured.append(messages)
        return ("أركان الحج عند الشافعية [L1]، وعند الأحناف [L2]، "
                "وعند المالكية [L3].")

    out = _run(answer_from_libraries(
        question="ما هي أركان الحج حسب كل مذهب؟",
        chat=_chat, chat_available=True, service=service,
        embed_fn=_zero_embed))
    assert out["abstained"] is False
    assert len(out["retrieved"]) <= 15
    statuses = _hajj_statuses(out)
    assert statuses["المالكية"] == "complete"
    assert statuses["الأحناف"] == "complete"
    assert statuses["الشافعية"] == "complete"
    # Hanbali pool was empty: honestly absent, named in the
    # note — never silently covered.
    assert statuses["الحنابلة"] == "absent"
    assert "تنبيه عن التغطية" in out["answer"]
    assert "الحنابلة" in out["answer"]
    # The LLM saw facet-labelled, grouped evidence — one
    # section per facet, not a merged blob.
    prompt = "\n".join(
        m["content"] for msgs in captured for m in msgs)
    assert "الوجه/المذهب: المالكية" in prompt
    assert "الوجه/المذهب: الأحناف" in prompt


def test_compare_integration_hajj_facets():
    service = _hajj_service()
    out = _run(compare_from_libraries(
        question="ما هي أركان الحج حسب كل مذهب؟",
        chat=_chat_disagreement, chat_available=True,
        service=service, embed_fn=_zero_embed))
    assert len(out["retrieved"]) <= 15
    statuses = _hajj_statuses(out)
    assert statuses["المالكية"] == "complete"
    assert statuses["الحنابلة"] == "absent"
    assert "الحنابلة" in out["coverage_note"]
    assert any(r["book_id"] == "m1" for r in out["retrieved"])


def test_research_integration_hajj_facets():
    service = _hajj_service()
    summary = (
        "الموضوع: أركان الحج عند الشافعية\n"
        "الإحرام ركن [L1].\n"
        "الموضوع: أركان الحج عند الأحناف\n"
        "الإحرام ركن [L2].\n"
        "الموضوع: أركان الحج عند المالكية\n"
        "الإحرام ركن [L3].")
    out = _run(research_from_libraries(
        topic="أركان الحج",
        chat=_research_chat(summary), chat_available=True,
        service=service, embed_fn=_zero_embed))
    # Bare topic with partial school structure: 1 base + 2
    # facet queries (Maliki, Hanbali).
    assert out["searches_run"] == 3
    statuses = _hajj_statuses(out)
    assert statuses["المالكية"] == "complete"
    assert statuses["الحنابلة"] == "absent"
    assert "الحنابلة" in out["coverage_note"]
    assert any(r["book_id"] == "m1" for r in out["retrieved"])
