"""Libraries stage F8 fix-round tests (no network).

Regression tests for the five live failures found on the
2026-12-10 preview verification (commit a36c2ba), each with
at least one UNLISTED case — the five failing questions
themselves are exercised only by the live E2E run, not by
these unit tests:

* A — decomposition names schools the question itself names
  in ANY construction («في المذهب الحنبلي والمالكي»), not
  just «بين/عند».
* B — the grouped evidence context labels facets on their
  own line (no inline ``[الوجه: ...]`` after an ID), and
  C — merged citations («[L1 [الوجه: ...]]») are normalised
  before verification, so a citing answer is never marked
  UNCITED.
* D — a Compare skeleton (empty headings, no citations) is
  repaired once, and replaced by an honest note when the
  repair still returns a skeleton.
* E — the General prompt carries the per-section numbering /
  no-count-merge / conditions-not-classifications lines, and
  General answers get count reconciliation (Research only
  before).
* F — the Shamela adapter retries its transient «busy» tool
  error instead of failing the search immediately.
"""
import asyncio
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries.citations import (
    normalize_nested_citations,
)
from problem1_rag.libraries.grouping import detect_grouping
from problem1_rag.libraries.rag import (
    LIBRARY_GROUNDING_SYSTEM_PROMPT, answer_from_libraries,
)
from problem1_rag.libraries.research import (
    COMPARE_STRUCTURE_FAILED_AR, SourceGroup,
    _compare_structure_ok, _grouped_evidence_context,
    _verify_and_repair, compare_from_libraries,
)
from problem1_rag.libraries.schema import LibraryResult
from problem1_rag.libraries.shamela import ShamelaProvider
from tests.problem1_rag.test_libraries_service import (
    FakeProvider, _service, _settings,
)


def _zero_embed(texts):
    return [np.zeros(4) for _ in texts]


def _run(coro):
    return asyncio.run(coro)


# -- A: named schools in any construction ----------------------

def test_decomposition_names_schools_after_fi_almadhhab():
    # The Research live failure: «أركان الصلاة في المذهب
    # الحنبلي والمالكي» decomposed to "none", so no facet
    # searches ran and no list was ever retrieved.
    dec = detect_grouping("أركان الصلاة في المذهب الحنبلي والمالكي")
    assert dec.group_kind == "named"
    assert dec.facets == ["المالكيه", "الحنابله"]


def test_decomposition_named_schools_unlisted():
    # UNLISTED: single school after عند, single school after
    # في المذهب, and a different topic with a named school.
    dec = detect_grouping("ما حكم صيام يوم عرفة عند الحنابلة؟")
    assert dec.group_kind == "named"
    assert dec.facets == ["الحنابله"]
    dec = detect_grouping("أركان الوضوء في المذهب الشافعي")
    assert dec.facets == ["الشافعيه"]
    dec = detect_grouping("ما هي شروط صحة البيع عند المالكية؟")
    assert dec.facets == ["المالكيه"]
    dec = detect_grouping("ما حكم قراءة الفاتحة خلف الإمام حسب المذهب الحنفي؟")
    assert dec.facets == ["الاحناف"]


def test_decomposition_plain_question_still_none():
    # Naming no school invents no facet.
    dec = detect_grouping("ما هي شروط صحة البيع؟")
    assert dec.group_kind == "none"
    assert dec.facets == [None]
    dec = detect_grouping("ما هي أركان الصلاة؟")
    assert dec.group_kind == "none"
    assert dec.facets == [None]


# -- A2: facet queries strip the school scope from the topic -

def test_facet_query_strips_named_schools_from_topic():
    # The Research live failure (second half): the facet
    # queries doubled the school scope («... في الحنبلي
    # والمالكي عند المالكيه»), and the providers returned
    # comparative fatwas instead of the canonical lists.
    from problem1_rag.libraries.grouping import (
        facet_search_queries,
    )
    assert facet_search_queries(
        "اركان الصلاه في الحنبلي والمالكي", ["المالكيه"]) == [
        "اركان الصلاه في عند المالكيه"]
    assert facet_search_queries(
        "اركان الصلاه في الحنبلي والمالكي", ["الحنابله"]) == [
        "اركان الصلاه في عند الحنابله"]
    # The عند-form topic must not double عند.
    assert facet_search_queries(
        "شروط صحه البيع عند المالكيه", ["الحنابله"]) == [
        "شروط صحه البيع عند الحنابله"]
    # A topic without schools is unchanged (pinned form).
    assert facet_search_queries("اركان الصلاه", ["المالكية"]) == [
        "اركان الصلاه عند المالكية"]


def test_facet_query_strips_schools_unlisted():
    # UNLISTED: single school after عند, and a different
    # topic (fasting) with two named schools.
    from problem1_rag.libraries.grouping import (
        facet_search_queries,
    )
    assert facet_search_queries(
        "اركان الصوم عند الشافعيه", ["الاحناف"]) == [
        "اركان الصوم عند الاحناف"]
    assert facet_search_queries(
        "شروط صحه الصلاه في المذهب الحنفي والشافعي",
        ["المالكيه"]) == [
        "شروط صحه الصلاه في عند المالكيه"]


# -- B: grouped context facet label is a line, never inline ---

class _FacetItem:
    def __init__(self, evidence_id, facet):
        self.evidence_id = evidence_id
        self.facet = facet


def _grouped_context():
    result = LibraryResult(
        source_library="shamela", book_id="1",
        book_title="كتاب الفقه", author="مؤلف",
        volume=1, page=10, printed_page=10,
        text="أركان الصلاة عند المالكية أربعة عشر.",
        source_url="https://shamela.ws/book/1/10",
        citation_status="verified")
    group = SourceGroup(
        source_library="shamela", book_id="1",
        book_title="كتاب الفقه", author="مؤلف",
        edition="ط1", publisher="دار", editor=None,
        evidence_ids=["L1"], results=[result])
    return _grouped_evidence_context(
        [group], max_chars=10_000,
        evidence=[_FacetItem("L1", "المالكيه")])


def test_grouped_context_facet_label_is_a_line():
    context = _grouped_context()
    assert "[الوجه:" not in context
    assert "[L1] [الوجه:" not in context
    assert "الوجه/المذهب: المالكيه" in context
    lines = context.split("\n")
    facet_line = next(
        i for i, line in enumerate(lines)
        if "الوجه/المذهب: المالكيه" in line)
    id_line = next(
        i for i, line in enumerate(lines) if line.startswith("[L1]"))
    assert facet_line < id_line


# -- C: merged citations are normalised before verification ---

def test_normalize_nested_citations():
    assert normalize_nested_citations(
        "سبعة شروط [L1 [الوجه: المذهب المالكي]].") == \
        "سبعة شروط [L1]."
    # A well-formed citation and a separate facet label are
    # never touched.
    assert normalize_nested_citations(
        "سبعة شروط [L1] [الوجه: المذهب المالكي].") == \
        "سبعة شروط [L1] [الوجه: المذهب المالكي]."
    assert normalize_nested_citations(
        "سبعة شروط [L1] وخمسة [L2].") == \
        "سبعة شروط [L1] وخمسة [L2]."
    assert normalize_nested_citations("") == ""


def test_verify_and_repair_sees_merged_citations():
    # The Research live failure: themes carried nested
    # citations, verify found nothing, the summary lead was
    # ONLY the UNCITED note and theme evidence_ids were empty.
    def _never_called(messages, **kwargs):
        raise AssertionError("no repair call should be needed")

    answer = "أركان الصلاة عند الحنابلة أربعة عشر [L1 [الوجه: المذهب الحنبلي]]."
    fixed, verified, stripped = _verify_and_repair(
        answer, {"L1"}, _never_called, [], None)
    assert verified is True
    assert stripped is False
    assert "[L1]" in fixed
    assert "[الوجه:" not in fixed


# -- D: Compare skeleton is repaired, then honestly replaced --

SALE_A = LibraryResult(
    source_library="shamela", book_id="6336",
    book_title="التحبير شرح التحرير", author="المرداوي",
    volume=3, page=1056, printed_page=1056,
    edition="الطبعة الأولى", publisher="دار الكتب",
    text="شروط صحة البيع سبعة عند الفقهاء.",
    source_url="https://shamela.ws/book/6336/1055",
    citation_status="verified")
SALE_B = LibraryResult(
    source_library="turath", book_id="842",
    book_title="المغني", author="ابن قدامة",
    volume=4, page=12, printed_page=12,
    edition="طبعة دار عالم الكتب", publisher="دار عالم الكتب",
    text="شروط صحة البيع خمسة عند ابن قدامة.",
    source_url="https://app.turath.io/book/842",
    citation_status="verified")

SKELETON = (
    "موضوع المسألة\n"
    "شروط صحة البيع.\n"
    "القول الأول ومصدره\n"
    "القول الثاني ومصدره\n"
    "أوجه الاتفاق\n"
    "أوجه الاختلاف\n"
    "ملاحظات على اختلاف الطبعات أو النقل\n"
    "خلاصة مقارنة\n"
    "المصادر الأصلية\n"
    "الخلاف الحقيقي: لا")
FILLED = (
    "موضوع المسألة\n"
    "شروط صحة البيع عند الفقهاء.\n"
    "القول الأول ومصدره\n"
    "سبعة شروط [L1].\n"
    "القول الثاني ومصدره\n"
    "خمسة شروط [L2].\n"
    "أوجه الاتفاق\n"
    "اتفقا على اشتراط الرضا.\n"
    "أوجه الاختلاف\n"
    "اختلفا في العدد [L1] [L2].\n"
    "ملاحظات على اختلاف الطبعات أو النقل\n"
    "لا يوجد اختلاف طبعات.\n"
    "خلاصة مقارنة\n"
    "القولان مختلفان في العدد.\n"
    "المصادر الأصلية\n"
    "[L1] [L2]\n"
    "الخلاف الحقيقي: لا")


class _CompareChat:
    """Routes the expansion call to an empty query list; the
    generation call returns the skeleton first, then the
    filled comparison on the structural repair call."""

    def __init__(self, *, always_skeleton=False):
        self.always_skeleton = always_skeleton
        self.generation_calls = 0

    def __call__(self, messages, **kwargs):
        if any("أعد حتى" in str(m.get("content") or "")
               for m in messages):
            return '{"queries": []}'
        self.generation_calls += 1
        if self.always_skeleton:
            return SKELETON
        return SKELETON if self.generation_calls == 1 else FILLED


def _compare_service():
    return _service(
        shamela=FakeProvider("shamela", _settings(), results=[SALE_A]),
        turath=FakeProvider("turath", _settings(), results=[SALE_B]))


def test_compare_structure_ok_requires_content_and_citation():
    assert _compare_structure_ok(FILLED, {"L1", "L2"}) is True
    assert _compare_structure_ok(SKELETON, {"L1", "L2"}) is False
    # Content without any citation is still not usable.
    assert _compare_structure_ok(
        FILLED.replace("[L1]", "").replace("[L2]", ""),
        {"L1", "L2"}) is False
    # No opinion sections, but filled agreement/difference
    # sections with citations: usable — the verdict guards
    # still apply to it (the stage-A guard test's shape).
    assert _compare_structure_ok(
        "موضوع المسألة\nشروط صحة البيع.\n"
        "أوجه الاتفاق\nاتفقا على الرضا [L1].\n"
        "أوجه الاختلاف\nاختلفا في العدد [L1].\n"
        "الخلاف الحقيقي: نعم",
        {"L1", "L2"}) is True
    # A restated question plus a bare source list is still a
    # skeleton, even though it cites sources.
    assert _compare_structure_ok(
        "موضوع المسألة\nشروط صحة البيع.\n"
        "القول الأول ومصدره\n"
        "القول الثاني ومصدره\n"
        "المصادر الأصلية\n[L1] [L2]",
        {"L1", "L2"}) is False


def test_compare_skeleton_is_repaired_once():
    chat = _CompareChat()
    out = _run(compare_from_libraries(
        question="قارن بين أقوال العلماء في شروط صحة البيع",
        chat=chat, chat_available=True,
        service=_compare_service(), embed_fn=_zero_embed))
    assert "سبعة شروط" in out["comparison"]
    assert out["sections"]["القول الأول ومصدره"].strip()
    assert out["sections"]["القول الثاني ومصدره"].strip()
    assert out["citations_verified"] is True
    assert chat.generation_calls == 2  # skeleton + one repair


def test_compare_skeleton_twice_is_honest_fallback():
    # UNLISTED behaviour: the model returns a skeleton even
    # after the repair — the reader gets an honest note, never
    # empty headings.
    chat = _CompareChat(always_skeleton=True)
    out = _run(compare_from_libraries(
        question="قارن بين أقوال العلماء في شروط صحة البيع",
        chat=chat, chat_available=True,
        service=_compare_service(), embed_fn=_zero_embed))
    assert COMPARE_STRUCTURE_FAILED_AR in out["comparison"]
    assert out["sections"] == {}
    assert "القول الأول ومصدره" not in out["comparison"]
    assert out["groups"]  # the sources still ride along


# -- E: General prompt lines + count reconciliation -----------

def test_general_prompt_has_per_section_numbering_lines():
    # Stage F9: the v2 English general numbering rule (HARD
    # RULE, first formatting rule, core line repeated at the
    # end) replaced the old Arabic per-school line — the
    # prompt must carry the rule in its new form, and the old
    # line must be gone.
    assert "NUMBERING — HARD RULE" in LIBRARY_GROUNDING_SYSTEM_PROMPT
    assert "MUST start at 1" in LIBRARY_GROUNDING_SYSTEM_PROMPT
    assert ("Each independent section restarts its numbering "
            "at 1") in LIBRARY_GROUNDING_SYSTEM_PROMPT
    assert "قائمته المرقمة من 1 من جديد" not in \
        LIBRARY_GROUNDING_SYSTEM_PROMPT
    # The v2 rule is the FIRST rule (primacy) and its core
    # line is repeated at the end (recency).
    first_rule = LIBRARY_GROUNDING_SYSTEM_PROMPT.split(
        "قواعد ملزمة:\n", 1)[1]
    assert first_rule.startswith("- NUMBERING — HARD RULE")
    assert LIBRARY_GROUNDING_SYSTEM_PROMPT.rstrip().endswith(
        "never continue numbering from the previous section.")
    assert "لا تدمجها في عدد واحد" in LIBRARY_GROUNDING_SYSTEM_PROMPT
    assert "لا تصنيفاتها" in LIBRARY_GROUNDING_SYSTEM_PROMPT
    assert "فلا تدرجه في قائمة الأركان" in \
        LIBRARY_GROUNDING_SYSTEM_PROMPT


def test_research_prompt_asks_for_complete_lists_per_school():
    from problem1_rag.libraries.research import (
        RESEARCH_SYSTEM_PROMPT,
    )
    assert "فاعرضها كاملة مرقمة تحت موضوع فرعي باسم ذلك المذهب" in \
        RESEARCH_SYSTEM_PROMPT


def test_general_answer_reconciles_inflated_count():
    # A model that claims eight conditions but lists three
    # must not reach the reader claiming eight (the live
    # Hajj failure: «ستة أركان» merged from two sources while
    # the facet said five).
    def _chat_inflated(messages, **kwargs):
        return (
            "إليك الشروط من المصدر [L1]:\n"
            "ثمانية شروط لصحة البيع:\n"
            "1. الرضا [L1].\n"
            "2. التراضي [L1].\n"
            "3. العين مباحة المنفعة [L1].")

    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[SALE_A]),
        turath=FakeProvider("turath", _settings(), results=[]))
    out = _run(answer_from_libraries(
        question="ما هي شروط صحة البيع؟", chat=_chat_inflated,
        chat_available=True, service=service, embed_fn=_zero_embed))
    assert "ثلاثة" in out["answer"]
    assert "ثمانية" not in out["answer"]


# -- F: Shamela transient «busy» is retried --------------------

_BUSY_JSON = (
    '{"ok": false, "error": "busy", "message": "Search workers '
    'are busy; retry shortly.", "retry_after_seconds": 5}')


def _busy_payload():
    return {"result": {"isError": True,
                       "content": [{"text": _BUSY_JSON}]}}


def _good_payload():
    return {"result": {"content": [
        {"text": '{"ok": true, "layers": [], '
                 '"evidence": {"sources": []}}'}]}}


class _FlakyRpcProvider(ShamelaProvider):
    """_rpc returns busy twice, then a good payload."""

    def __init__(self, settings):
        super().__init__(settings=settings)
        self.rpc_calls = 0

    async def _rpc(self, method, params, deadline=None):
        self.rpc_calls += 1
        if self.rpc_calls <= 2:
            return _busy_payload()
        return _good_payload()


class _AlwaysBusyProvider(ShamelaProvider):
    def __init__(self, settings):
        super().__init__(settings=settings)
        self.rpc_calls = 0

    async def _rpc(self, method, params, deadline=None):
        self.rpc_calls += 1
        return _busy_payload()


class _HardErrorProvider(ShamelaProvider):
    def __init__(self, settings):
        super().__init__(settings=settings)
        self.rpc_calls = 0

    async def _rpc(self, method, params, deadline=None):
        self.rpc_calls += 1
        return {"result": {"isError": True,
                           "content": [{"text": "boom"}]}}


async def _no_sleep(delay):
    return None


def test_shamela_busy_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr("asyncio.sleep", _no_sleep)
    provider = _FlakyRpcProvider(_settings(max_retries=2))
    out = _run(provider._tool_call("shamela_find", {"query": "x"}))
    assert out.get("ok") is True
    assert provider.rpc_calls == 3


def test_shamela_busy_exhausted_raises_after_retries(monkeypatch):
    monkeypatch.setattr("asyncio.sleep", _no_sleep)
    provider = _AlwaysBusyProvider(_settings(max_retries=2))
    with pytest.raises(Exception):
        _run(provider._tool_call("shamela_find", {"query": "x"}))
    # 1 + max_retries (default 2) attempts, then it gives up.
    assert provider.rpc_calls == 3


def test_shamela_hard_error_is_not_retried(monkeypatch):
    monkeypatch.setattr("asyncio.sleep", _no_sleep)
    provider = _HardErrorProvider(_settings(max_retries=2))
    with pytest.raises(Exception):
        _run(provider._tool_call("shamela_find", {"query": "x"}))
    assert provider.rpc_calls == 1
