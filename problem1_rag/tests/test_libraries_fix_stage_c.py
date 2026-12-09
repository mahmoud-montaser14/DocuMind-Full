"""Libraries Stage C fix round (2026-12-09) — mocked, no network.

The reported failure: production General answer to
«ما هي أركان الصلاة حسب كل مذهب؟» gave Shafi'i + Hanafi
lists only; Maliki/Hanbali got «لم يرد في الأدلة المرفقة
قائمة مفصلة». Live diagnosis proved the libraries DO hold
the content (the p.92 Maliki/Hanbali fatwa, the p.7375
four-madhhab fatwa) — the failure was in OUR code, in three
places:

* Bug 1 — `asks_all_madhhabs` failed on the exact question:
  `normalize_arabic` turns trailing ؟ into ? but keeps it
  attached, so the token was "مذهب?" and the universality
  cue never fired; the facet search (and the deterministic
  coverage note) never ran.
* Bug 2 — even when the facet search ran, its results never
  cracked the top-`max_evidence` window after merge+re-rank,
  so they never grounded an answer. Fixed by reserved slots
  (`inject_missing_school_evidence`), applied in General and
  in Compare, which had the same merge+re-rank flaw. And the
  facet trigger itself was too lax to fire for the reported
  question: one attributing passage counted as coverage, so
  a Maliki position carried by a single imam-following fatwa
  read as «covered». Fixed by `schools_needing_evidence`
  (fewer than two attributing passages = thin, not covered),
  used by the trigger and the injection in all three paths.
  And the facet QUERY form was wrong: the full topic + bare
  school names returned only passing mentions, while the
  «عند» form — topic core + «عند» + missing schools —
  surfaces the list-bearing passages (موسوعة p.246, the p.92
  fatwa, الزحيلي p.771) live.
* Bug 2b — found while verifying the injection: the
  attribution variant map spelled the Hanbali plural
  «حنبله» (no alef) while its normalised form is «حنابله»,
  so `covered_madhhabs_by_position` NEVER saw a Hanbali
  position from an «عند الحنابلة» passage — the facet
  machinery was blind to exactly the school it had to find.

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
from problem1_rag.libraries.rag import (
    answer_from_libraries, asks_all_madhhabs,
    covered_madhhabs_by_position, facet_search_query,
    inject_missing_school_evidence, schools_needing_evidence,
)
from problem1_rag.libraries.research import (
    compare_from_libraries, research_from_libraries,
)
from problem1_rag.libraries.schema import LibraryResult
from problem1_rag.tests.test_libraries_compare import (
    _chat_disagreement, _zero_embed,
)
from problem1_rag.tests.test_libraries_fix_stage_a import (
    _research_chat, _result, _run,
)
from problem1_rag.tests.test_libraries_quality_fix import (
    QueryFakeProvider,
)
from problem1_rag.tests.test_libraries_service import (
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


# -- Bug 2: the injection rule (unit) -------------------------------------

def _ranked(texts, topic="اركان الصلاه حسب كل مذهب"):
    from problem1_rag.libraries.ranking import rank_candidates
    return rank_candidates(texts, topic, embed_fn=_zero_embed)


def test_inject_promotes_facet_passages_into_window():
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
        "أركان الصلاة عند المالكية: النية وتكبيرة الإحرام.")
    hanbali = _result(
        "shamela", "n1",
        "أركان الصلاة عند الحنابلة: النية والقيام.")
    ranked = _ranked(base + [maliki, hanbali])
    pre = [it.result.book_id for it in ranked[:5]]
    assert "m1" not in pre and "n1" not in pre
    out = inject_missing_school_evidence(
        ranked, [maliki, hanbali], max_evidence=5)
    top5 = [it.result.book_id for it in out[:5]]
    assert "m1" in top5 and "n1" in top5
    assert len(top5) == 5 and len(out) == len(ranked)
    # The top of the list never moves.
    assert out[0] is ranked[0]
    # The input list is untouched.
    assert [it.result.book_id for it in ranked[:5]] == pre


def test_inject_protects_sole_carrier():
    # Only one window item carries الشافعية; the injection
    # must evict a different item, never it.
    shafi = _result(
        "shamela", "s1",
        "أركان الصلاة حسب كل مذهب عند الشافعية: النية.")
    others = [
        _result("turath", f"h{i}",
                "أركان الصلاة حسب كل مذهب عند الأحناف: القيام "
                "والركوع والسجود أركان الصلاة حسب كل مذهب.",
                page=i + 1)
        for i in range(4)]
    maliki = _result(
        "turath", "m1",
        "أركان الصلاة عند المالكية: النية وتكبيرة الإحرام.")
    ranked = _ranked([shafi] + others + [maliki])
    out = inject_missing_school_evidence(
        ranked, [maliki], max_evidence=5)
    top5 = [it.result.book_id for it in out[:5]]
    assert "m1" in top5 and "s1" in top5


def test_inject_noop_when_covered_or_unattributed():
    from problem1_rag.libraries.ranking import rank_candidates
    all_four = _result(
        "shamela", "a1",
        "أركان الصلاة عند الشافعية والأحناف والمالكية "
        "والحنابلة: النية والقيام.")
    ranked = _ranked([all_four])
    assert inject_missing_school_evidence(
        ranked, [all_four], max_evidence=5) == ranked
    # A facet passage that merely NAMES the schools (no
    # attribution) grounds nothing and is not injected: the
    # window is full of base passages, so the mention sits
    # below the cut and must stay there.
    base = [
        _result("shamela", f"b{i}",
                "أركان الصلاة حسب كل مذهب عند الشافعية: النية "
                "والقيام أركان الصلاة حسب كل مذهب.", page=i + 1)
        for i in range(3)]
    base += [
        _result("turath", f"h{i}",
                "أركان الصلاة حسب كل مذهب عند الأحناف: القيام "
                "والركوع أركان الصلاة حسب كل مذهب.", page=i + 1)
        for i in range(3)]
    mention = _result(
        "turath", "m1",
        "ذكر الفقهاء من الشافعية والأحناف والمالكية "
        "والحنابلة أن للصلاة أركانًا كثيرة.")
    ranked = _ranked(base + [mention])
    assert "m1" not in [it.result.book_id for it in ranked[:5]]
    out = inject_missing_school_evidence(
        ranked, [mention], max_evidence=5)
    assert "m1" not in [it.result.book_id for it in out[:5]]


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


def test_schools_needing_evidence_counts_passages():
    one_maliki = _result(
        "turath", "m1",
        "أركان الصلاة عند المالكية: النية وتكبيرة الإحرام.")
    two_maliki = _result(
        "shamela", "m2",
        "قال المالكية: النية ركن من أركان الصلاة.")
    from problem1_rag.libraries.ranking import rank_candidates
    ranked = rank_candidates(
        [one_maliki], "اركان الصلاه", embed_fn=_zero_embed)
    assert schools_needing_evidence(ranked) == [
        "الشافعية", "الأحناف", "المالكية", "الحنابلة"]
    ranked = rank_candidates(
        [one_maliki, two_maliki], "اركان الصلاه",
        embed_fn=_zero_embed)
    assert "المالكية" not in schools_needing_evidence(ranked)
    assert schools_needing_evidence(ranked, min_passages=1) == [
        "الشافعية", "الأحناف", "الحنابلة"]


# -- Bug 2: General integration (mocked providers) ------------------------

def _prayer_base():
    shamela = [
        _result("shamela", f"b{i}",
                "أركان الصلاة حسب كل مذهب عند الشافعية: النية "
                "والقيام والركوع والسجود أركان الصلاة حسب كل "
                "مذهب مبينة في كتب الفقه.",
                book_title="كتاب الصلاة", author="شافعي",
                page=i + 1, printed_page=i + 1)
        for i in range(3)]
    turath = [
        _result("turath", f"h{i}",
                "أركان الصلاة حسب كل مذهب عند الأحناف: القيام "
                "والركوع والسجود أركان الصلاة حسب كل مذهب "
                "مبينة في كتب الفقه.",
                book_title="كتاب الصلاة", author="حنفي",
                page=i + 1, printed_page=i + 1)
        for i in range(3)]
    return shamela, turath


_MALIKI_PRAYER = _result(
    "turath", "m1",
    "أركان الصلاة عند المالكية: النية وتكبيرة الإحرام "
    "والقيام والركوع والسجود.",
    book_title="موسوعة أحكام الصلوات الخمس", author="مالكي",
    page=246, printed_page=246)
_HANBALI_PRAYER = _result(
    "shamela", "n1",
    "أركان الصلاة عند الحنابلة: النية وتكبيرة الإحرام "
    "والقيام والركوع والسجود.",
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
    assert len(out["retrieved"]) == 5
    # Full coverage: the deterministic coverage note must not
    # fire — the evidence now sources all four schools.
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
                "أركان الصلاة حسب كل مذهب عند الحنابلة: يصلي "
                "حسب حاله، ولا إعادة عليه، وهو مذهب الحنابلة.",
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
        "أركان الصلاة عند المالكية: النية وتكبيرة الإحرام "
        "والقيام والركوع والسجود، وقد رتبتها بحسب ترتيبها "
        "من الصلاة، وعند الشافعية والأحناف والحنابلة مثلها.",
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
    assert "اركان الصلاه عند الأحناف المالكية الحنابلة" in queries
    retrieved_ids = [r["book_id"] for r in out["retrieved"]]
    assert "m246" in retrieved_ids
    assert len(out["retrieved"]) == 5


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
    "أركان الصلاة عند الشافعية: النية والقيام والركوع.",
    book_title="كتاب الصلاة", author="شافعي",
    page=3, printed_page=3)
_PRAYER_HANAFI = _result(
    "turath", "901",
    "أركان الصلاة عند الأحناف: القيام والركوع والسجود.",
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
    # The extension must pull it in, or the Maliki/Hanbali
    # themes can never be written.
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
    assert any(r["book_id"] == "902" for r in out["retrieved"])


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
