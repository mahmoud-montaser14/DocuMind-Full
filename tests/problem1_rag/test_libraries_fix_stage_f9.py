"""Libraries stage F9 fix-round tests (no network).

Regression tests for the live failures found on the
2026-12-10 re-verification (commit 20b362a), each with at
least one UNLISTED case — the failing questions themselves
are exercised only by the live E2E run, not by these unit
tests:

* Fix 2 — Research gave the Hanbali school difference
  points only, no numbered list, although the evidence holds
  a complete Hanbali list: every facet with a complete list
  in evidence must show a numbered list in the summary; one
  repair retry naming the missing facets, else an honest
  note.
* Fix 3 — Compare said "الخلاف الحقيقي: نعم" while its own
  conclusion said "لم تثبت المصادر وجود خلاف من عدمه": the
  verdict-vs-conclusion contradiction is forced to "لا"
  deterministically.
"""
import asyncio
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries.research import (
    RESEARCH_SYSTEM_PROMPT,
    _conclusion_denies_disagreement, _research_missing_lists,
    _theme_has_numbered_list, compare_from_libraries,
    research_from_libraries,
)
from problem1_rag.libraries.schema import LibraryResult
from tests.problem1_rag.test_libraries_service import (
    FakeProvider, _service, _settings,
)


def _zero_embed(texts):
    return [np.zeros(4) for _ in texts]


def _run(coro):
    return asyncio.run(coro)


def _result(library, book_id, title, author, text):
    return LibraryResult(
        source_library=library, book_id=book_id,
        book_title=title, author=author,
        volume=1, page=10, printed_page=10,
        edition="طبعة", publisher="دار",
        text=text,
        source_url=f"https://{library}.example/book/{book_id}",
        citation_status="verified")


# -- Fix 2: the missing-list detector ------------------------------

MALIKI_THEME = (
    "الموضوع: أركان الصلاة عند المالكية\n"
    "1. النية [L1]\n"
    "2. تكبيرة الإحرام [L1]\n"
    "3. القيام [L1]\n"
    "4. قراءة الفاتحة [L1]\n")
HANBALI_DIFFS_ONLY = (
    "الموضوع: أركان الصلاة عند الحنابلة\n"
    "- يختلف الحنابلة عن المالكية في عدد الأركان.\n"
    "- يعد الحنابلة الطمأنينة ركنًا مستقلًا.\n"
    "- يشترط الحنابلة الترتيب بين الأركان.\n"
    "- يختلفون في حكم النية.\n")
HANBALI_THEME = (
    "الموضوع: أركان الصلاة عند الحنابلة\n"
    "1. النية [L2]\n"
    "2. تكبيرة الإحرام [L2]\n"
    "3. القيام [L2]\n"
    "4. قراءة الفاتحة [L2]\n")


def test_theme_has_numbered_list():
    assert _theme_has_numbered_list(
        "1. النية\n2. تكبيرة الإحرام\n") is True
    # A single numbered line is a label, not a list.
    assert _theme_has_numbered_list("1. النية\n") is False
    # Bullet points are not a numbered list (the live shape).
    assert _theme_has_numbered_list(
        "- يختلفون في العدد.\n- يعدون الطمأنينة ركنًا.\n") is False
    # Blank lines inside the run do not break it.
    assert _theme_has_numbered_list(
        "1. النية\n\n2. تكبيرة الإحرام\n") is True
    # Prose between items breaks the run.
    assert _theme_has_numbered_list(
        "1. النية\nوالنية شرط عند البعض.\n2. تكبيرة الإحرام\n"
        ) is False
    # Arabic-Indic digits count too.
    assert _theme_has_numbered_list(
        "١. النية\n٢. تكبيرة الإحرام\n") is True


def test_research_missing_lists_live_shape():
    # The live failure: Maliki has a numbered list, Hanbali
    # has difference points only.
    summary = MALIKI_THEME + HANBALI_DIFFS_ONLY
    assert _research_missing_lists(
        summary, ["المالكيه", "الحنابله"]) == ["الحنابله"]
    # Both lists present: nothing missing.
    assert _research_missing_lists(
        MALIKI_THEME + HANBALI_THEME,
        ["المالكيه", "الحنابله"]) == []
    # No complete facets: nothing is ever required.
    assert _research_missing_lists(summary, []) == []


def test_research_missing_lists_unlisted():
    # UNLISTED: a different topic (wudu) and a different
    # school (Shafi'i) with only prose; a single-school
    # question; a list in the lead (before any theme).
    summary = (
        "الموضوع: أركان الوضوء عند الشافعية\n"
        "الوضوء عند الشافعية له ستة أركان ذكرها الفقهاء.\n")
    assert _research_missing_lists(summary, ["الشافعيه"]) == [
        "الشافعيه"]
    assert _research_missing_lists(
        "الموضوع: أركان الوضوء عند الشافعية\n"
        "1. النية [L1]\n2. غسل الوجه [L1]\n",
        ["الشافعيه"]) == []
    # The list lives in the lead, before the first theme.
    assert _research_missing_lists(
        "أركان الصلاة عند الحنابلة أربعة:\n"
        "1. النية [L2]\n2. تكبيرة الإحرام [L2]\n"
        "الموضوع: أوجه الاختلاف\nيختلفون في الترتيب [L1] [L2].\n",
        ["الحنابله"]) == []
    # No theme headings at all: the single untitled body
    # names the facet and holds the list.
    assert _research_missing_lists(
        "أركان الصلاة عند الحنابلة:\n"
        "1. النية [L2]\n2. تكبيرة الإحرام [L2]\n",
        ["الحنابله"]) == []
    # ... but prose without a list in the untitled body is
    # still missing.
    assert _research_missing_lists(
        "أركان الصلاة عند الحنابلة أربعة ذكرها الفقهاء.\n",
        ["الحنابله"]) == ["الحنابله"]


def test_madhhab_variants_spelling_insensitive():
    """F9, found by the live E2E: the decomposition writes
    facet names with ه (الحنابله) while the closed madhhab
    table keys use ة (الحنابلة) — a raw lookup missed, the
    generic derivation ran instead, and it produced the wrong
    nisba الحنابلي (alef kept) where the texts write
    الحنبلي. The Research detector then could not see the
    Hanbali theme's own numbered list (its title uses the
    nisba form), reported it missing, wasted a repair retry
    and emitted a false honest note. Both spellings must
    yield the table variants, with the correct nisba."""
    from problem1_rag.libraries.assembly import (
        _facet_variants_for)
    for facet in ("الحنابله", "الحنابلة"):
        assert _facet_variants_for(
            [facet])[facet] == ("حنابله", "حنبلي"), facet
    assert "الحنابلي" not in _facet_variants_for(
        ["الحنابله"])["الحنابله"]
    for facet, nisba in (("المالكيه", "مالكي"),
                         ("المالكية", "مالكي"),
                         ("الشافعيه", "شافعي"),
                         ("الشافعية", "شافعي"),
                         ("الاحناف", "حنفي"),
                         ("الأحناف", "حنفي")):
        assert nisba in _facet_variants_for([facet])[facet], facet


def test_research_missing_lists_nisba_title():
    """The live shape the first detector tests missed: the
    theme title uses the nisba form (المذهب الحنبلي), not
    the plural (عند الحنابلة). With a numbered list under
    it, nothing is missing; with bullets only, it is."""
    summary = (
        "الموضوع: أركان الصلاة في المذهب الحنبلي\n"
        "1. النية [L2]\n"
        "2. تكبيرة الإحرام [L2]\n")
    assert _research_missing_lists(
        summary, ["الحنابله"]) == []
    assert _research_missing_lists(
        "الموضوع: أركان الصلاة في المذهب الحنبلي\n"
        "- يختلف الحنابلة عن المالكية في العدد.\n"
        "- يعد الحنابلة الطمأنينة ركنًا.\n",
        ["الحنابله"]) == ["الحنابله"]
    # UNLISTED: the Maliki nisba title, same shape.
    assert _research_missing_lists(
        "الموضوع: فرائض الصلاة عند المالكي\n"
        "1. النية [L1]\n2. تكبيرة الإحرام [L1]\n",
        ["المالكيه"]) == []


def test_research_missing_lists_combined_theme():
    """F9, found by the live re-run: the model merged both
    schools into ONE theme titled with both names, with the
    Maliki list numbered and the Hanbali part as bullets
    only. One school's list must not cover the other — the
    Hanbali facet is missing, the Maliki one is not."""
    summary = (
        "الموضوع: أركان الصلاة في المذهب الحنبلي والمالكي\n"
        "الموضوع الفرعي: أركان الصلاة عند المالكية\n"
        "1. النية [L1]\n"
        "2. تكبيرة الإحرام [L1]\n"
        "الموضوع الفرعي: أركان الصلاة عند الحنابلة\n"
        "- يتفق الحنابلة والمالكية في سائر الأركان.\n"
        "- التشهد الأخير ركن عند الحنابلة.\n")
    assert _research_missing_lists(
        summary, ["المالكيه", "الحنابله"]) == ["الحنابله"]
    # Both schools with a list near their own name in the
    # same combined theme: nothing missing.
    assert _research_missing_lists(
        "الموضوع: أركان الصلاة في المذهب الحنبلي والمالكي\n"
        "الموضوع الفرعي: أركان الصلاة عند المالكية\n"
        "1. النية [L1]\n2. تكبيرة الإحرام [L1]\n"
        "الموضوع الفرعي: أركان الصلاة عند الحنابلة\n"
        "1. النية [L2]\n2. تكبيرة الإحرام [L2]\n",
        ["المالكيه", "الحنابله"]) == []
    # Title-only attribution still works: a single-facet
    # title with a list the body never names again.
    assert _research_missing_lists(
        "الموضوع: أركان الصلاة في المذهب الحنبلي\n"
        "1. النية [L2]\n2. تكبيرة الإحرام [L2]\n",
        ["الحنابله"]) == []


def test_research_prompt_requires_list_per_school():
    assert ("فلكل منها موضوع فرعي باسمه وقائمته المرقمة "
            "الكاملة") in RESEARCH_SYSTEM_PROMPT
    assert "عرض الفروق بين المذاهب لا يغني عن عرض قائمة كل مذهب" \
        in RESEARCH_SYSTEM_PROMPT


# -- Fix 2: the repair retry, end to end ---------------------------

MALIKI_EVIDENCE = (
    "أركان الصلاة عند المالكية: أولها النية، وثانيها تكبيرة "
    "الإحرام، وثالثها القيام، ورابعها قراءة الفاتحة.")
HANBALI_EVIDENCE = (
    "أركان الصلاة عند الحنابلة: أولها النية، وثانيها تكبيرة "
    "الإحرام، وثالثها القيام، ورابعها قراءة الفاتحة.")


def _research_service():
    return _service(
        shamela=FakeProvider("shamela", _settings(), results=[
            _result("shamela", "1", "كتاب المالكية", "مالك",
                    MALIKI_EVIDENCE)]),
        turath=FakeProvider("turath", _settings(), results=[
            _result("turath", "2", "كتاب الحنابلة", "أحمد",
                    HANBALI_EVIDENCE)]))


class _ResearchChat:
    """First generation: Maliki list + Hanbali differences
    only (the live failure). The repair call: the full
    Hanbali list. The expansion call gets an empty list."""

    def __init__(self, *, repair_ok=True):
        self.repair_ok = repair_ok
        self.calls = 0

    def __call__(self, messages, **kwargs):
        if any("أعد حتى" in str(m.get("content") or "")
               for m in messages):
            return '{"queries": []}'
        if any("أعد الملخص نفسه" in str(m.get("content") or "")
               for m in messages):
            self.calls += 1
            return (MALIKI_THEME + HANBALI_THEME
                    if self.repair_ok
                    else MALIKI_THEME + HANBALI_DIFFS_ONLY)
        self.calls += 1
        return MALIKI_THEME + HANBALI_DIFFS_ONLY


def test_research_repair_adds_missing_hanbali_list():
    chat = _ResearchChat()
    out = _run(research_from_libraries(
        topic="أركان الصلاة في المذهب الحنبلي والمالكي",
        chat=chat, chat_available=True,
        service=_research_service(), embed_fn=_zero_embed))
    hanbali = out["themes"]
    assert any("الحنابلة" in (t.get("title") or "")
               and "1." in (t.get("text") or "")
               and "2." in (t.get("text") or "")
               for t in hanbali), out["themes"]
    # The repair ran exactly once; the note is absent — the
    # summary is complete now.
    assert "لم يتضمن هذا الملخص القائمة الكاملة المرقمة" \
        not in out["summary"]
    assert chat.calls == 2


def test_research_failed_repair_is_honest():
    # UNLISTED behaviour: the repair still returns
    # differences-only — the reader gets an honest note
    # naming the missing list, never a summary presented as
    # complete.
    chat = _ResearchChat(repair_ok=False)
    out = _run(research_from_libraries(
        topic="أركان الصلاة في المذهب الحنبلي والمالكي",
        chat=chat, chat_available=True,
        service=_research_service(), embed_fn=_zero_embed))
    assert "لم يتضمن هذا الملخص القائمة الكاملة المرقمة" \
        in out["summary"]
    assert "الحنابله" in out["summary"]


# -- Fix 3: the verdict-vs-conclusion contradiction ---------------

def test_conclusion_denies_disagreement():
    def _sections(conclusion):
        return {"خلاصة مقارنة": conclusion}

    # The live sentence.
    assert _conclusion_denies_disagreement(_sections(
        "لم تثبت المصادر وجود خلاف من عدمه.")) is True
    assert _conclusion_denies_disagreement(_sections(
        "لم يثبت وجود خلاف بين القولين.")) is True
    assert _conclusion_denies_disagreement(_sections(
        "لا يوجد خلاف بين المذهبين في هذه المسألة.")) is True
    assert _conclusion_denies_disagreement(_sections(
        "عدم وجود خلاف في شروط الصحة.")) is True
    assert _conclusion_denies_disagreement(_sections(
        "لا خلاف حقيقي بين القولين.")) is True
    assert _conclusion_denies_disagreement(_sections(
        "لا خلاف موثق بين المصدرين.")) is True
    # UNLISTED negatives: a bare "لا خلاف" about a POINT is
    # not a denial of the verdict ("no disagreement THAT
    # consent is a condition").
    assert _conclusion_denies_disagreement(_sections(
        "لا خلاف في أن الرضا شرط لصحة البيع.")) is False
    assert _conclusion_denies_disagreement(_sections(
        "لا خلاف في وجوب النية.")) is False
    # An affirming conclusion does not deny.
    assert _conclusion_denies_disagreement(_sections(
        "القولان مختلفان في العدد.")) is False
    assert _conclusion_denies_disagreement(_sections(
        "الخلاف واضح في عدد الشروط.")) is False
    # No conclusion section at all: no denial.
    assert _conclusion_denies_disagreement({}) is False


def _compare_chat_filled():
    """One generation: all sections filled, verdict نعم, but
    the conclusion denies any disagreement (the live
    failure)."""
    text = (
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
        "لم تثبت المصادر وجود خلاف من عدمه.\n"
        "المصادر الأصلية\n"
        "[L1] [L2]\n"
        "الخلاف الحقيقي: نعم")
    return text


class _CompareVerdictChat:
    def __init__(self, text):
        self.text = text

    def __call__(self, messages, **kwargs):
        if any("أعد حتى" in str(m.get("content") or "")
               for m in messages):
            return '{"queries": []}'
        return self.text


def _compare_service():
    return _service(
        shamela=FakeProvider("shamela", _settings(), results=[
            _result("shamela", "6336", "التحبير شرح التحرير",
                    "المرداوي",
                    "شروط صحة البيع سبعة عند الفقهاء.")]),
        turath=FakeProvider("turath", _settings(), results=[
            _result("turath", "842", "المغني", "ابن قدامة",
                    "شروط صحة البيع خمسة عند ابن قدامة.")]))


def test_compare_verdict_forced_to_no_when_conclusion_denies():
    # The live failure: verdict "نعم" + conclusion "لم تثبت
    # المصادر وجود خلاف من عدمه". The verdict is forced to
    # "لا" and the flag to False, with a note naming the
    # correction — the answer must not contradict itself.
    chat = _CompareVerdictChat(_compare_chat_filled())
    out = _run(compare_from_libraries(
        question="قارن بين أقوال العلماء في شروط صحة البيع",
        chat=chat, chat_available=True,
        service=_compare_service(), embed_fn=_zero_embed))
    assert "الخلاف الحقيقي: لا" in out["comparison"]
    assert "الخلاف الحقيقي: نعم" not in out["comparison"]
    assert out["disagreement_found"] is False
    assert "صُحِّح حكم «الخلاف الحقيقي»" in out["comparison"]
    # The filled sections survive the rewrite.
    assert "سبعة شروط" in out["comparison"]


def test_compare_verdict_stays_yes_when_conclusion_affirms():
    # UNLISTED negative: the same filled comparison, but the
    # conclusion affirms the disagreement — the verdict is
    # left alone.
    text = _compare_chat_filled().replace(
        "لم تثبت المصادر وجود خلاف من عدمه.",
        "القولان مختلفان في العدد اختلافًا واضحًا.")
    chat = _CompareVerdictChat(text)
    out = _run(compare_from_libraries(
        question="قارن بين أقوال العلماء في شروط صحة البيع",
        chat=chat, chat_available=True,
        service=_compare_service(), embed_fn=_zero_embed))
    assert "الخلاف الحقيقي: نعم" in out["comparison"]
    assert out["disagreement_found"] is True
    assert "صُحِّح حكم «الخلاف الحقيقي»" not in out["comparison"]

