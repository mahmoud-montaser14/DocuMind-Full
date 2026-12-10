"""Stage F11 — sources only in the pill (server side).

His rule (phone report 2026-12-10, two screenshots): sources
must appear ONLY in the "المصادر (N)" pill — never in the
normal reply. Case 1: a Libraries Compare answer carried a
"المصادر الأصلية" list inline. Case 2: a Libraries Research
answer showed the group cards inline AND in the pill.

- The prompts no longer ask for a sources section (compare
  headings, compare / research / grounding rules).
- `strip_sources_section` (citations.py) removes a
  sources-list section deterministically — prompts alone do
  not hold for every model. It strips ONLY when the body is
  a reference list; a prose-bodied "المصادر" section survives,
  and the verdict line always survives.
- Compare / Research / General flows strip it (after
  verification, before parsing); the pill's structured
  citations are built from ALL retrieved evidence, so
  stripping the section never drops an ID from the pill.
- Deep research drops a list-like sources section from the
  response (the saved .txt keeps everything).

Unlisted cases throughout: none of these topics, headings or
book titles appear in the production code.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag import deep_research as dr
from problem1_rag.libraries import rag as lib_rag
from problem1_rag.libraries import research as lib_research
from problem1_rag.libraries.citations import (
    is_reference_list, is_sources_heading, strip_sources_section,
)
from tests.problem1_rag.test_libraries_compare import (
    _chat_disagreement, _run, _service_two, _zero_embed,
)
from tests.problem1_rag.test_libraries_research import (
    _FakeChat, _research,
)


def _has_sources_heading(text):
    """True when any line of `text` is a sources-list
    heading — the precise assertion: the WORD "المصادر" may
    still appear in honest prose ("في المصادر المسترجعة"),
    but a sources SECTION heading must never survive."""
    return any(is_sources_heading(ln)
               for ln in (text or "").split("\n"))


# --- 1. Prompts ----------------------------------------------------


def test_compare_prompt_no_longer_requires_sources_section():
    # No standalone heading line names the section any more
    # (the rule below NAMES it only to forbid it).
    assert not any(ln.strip() == "المصادر الأصلية"
                   for ln in
                   lib_research.COMPARE_SYSTEM_PROMPT.split("\n"))
    assert "المصادر الأصلية" not in lib_research.COMPARE_HEADINGS
    # The rule is explicit: cite inline, never write a list.
    assert "لا تكتب قسم «المصادر الأصلية»" in \
        lib_research.COMPARE_SYSTEM_PROMPT
    assert "يعرض قائمة المصادر منفصلًا" in \
        lib_research.COMPARE_SYSTEM_PROMPT


def test_research_and_grounding_prompts_forbid_sources_list():
    assert "لا تكتب قسمًا للمصادر" in \
        lib_research.RESEARCH_SYSTEM_PROMPT
    assert "لا تكتب قسمًا للمصادر" in \
        lib_rag.LIBRARY_GROUNDING_SYSTEM_PROMPT
    for prompt in (lib_research.RESEARCH_SYSTEM_PROMPT,
                   lib_rag.LIBRARY_GROUNDING_SYSTEM_PROMPT):
        assert "يعرض قائمة المصادر منفصلًا" in prompt


def test_prompt_rule_survives_english_variants():
    # The "en" variants swap only the language lines (F10):
    # the no-sources-list rule rides along in both, and the
    # English prompt never carries the Arabic answer-language
    # line.
    for fn in (lib_research.compare_system_prompt,
               lib_research.research_system_prompt,
               lib_rag.library_grounding_system_prompt):
        en = fn("en")
        assert "أجب بالعربية" not in en
        assert "المصادر" in en  # the rule itself, in Arabic
    assert "موضوع المسألة" in lib_research.compare_system_prompt("en")
    assert lib_research.compare_system_prompt("ar") == \
        lib_research.COMPARE_SYSTEM_PROMPT


# --- 2. The strip: unit cases --------------------------------------


def test_strip_removes_compare_trailing_sources_keeps_verdict():
    text = (
        "موضوع المسألة\nشروط صحة البيع.\n"
        "القول الأول ومصدره\nسبعة شروط [L1].\n"
        "القول الثاني ومصدره\nخمسة شروط [L2].\n"
        "خلاصة مقارنة\nالخلاف في العدد.\n"
        "المصادر الأصلية\n[L1] و [L2].\n"
        "الخلاف الحقيقي: نعم")
    out = strip_sources_section(text)
    assert not _has_sources_heading(out)
    assert "[L1] و [L2]." not in out
    assert "سبعة شروط [L1]." in out
    assert "الخلاف الحقيقي: نعم" in out


def test_strip_removes_numbered_and_bare_title_lists():
    text = (
        "إجابة عن السؤال [L1].\n"
        "قائمة المصادر\n"
        "1. التحبير شرح التحرير [L1]\n"
        "2. المغني [L2]\n"
        "خلاصة مقارنة\nانتهت الإجابة.")
    # The following heading is a known boundary for the
    # compare caller — the section ends before it.
    out = strip_sources_section(
        text, boundary_headings=("خلاصة مقارنة",))
    assert not _has_sources_heading(out)
    assert "التحبير" not in out
    assert "المغني" not in out
    assert "إجابة عن السؤال [L1]." in out
    assert "خلاصة مقارنة\nانتهت الإجابة." in out
    # Bare titles with no markers at all are still a list.
    assert strip_sources_section(
        "نص [L1].\nالمصادر\nفتح الباري\nالمغني") == "نص [L1]."


def test_strip_keeps_prose_bodied_sources_section():
    # UNLISTED: a "المصادر" heading whose body is prose, not
    # a list — the strip is a backstop, never a content eater.
    text = (
        "الموضوع: شروط البيع\nنص [L1].\n"
        "المصادر\n"
        "اعتمد البحث على مصادر متنوعة من المكتبتين، وقد راجع "
        "الباحث النصوص الأصلية قبل تلخيصها.")
    assert strip_sources_section(text) == text


def test_strip_keeps_answer_without_sources_section():
    text = "البيع صحيح بشروطه [L1]، وعند بعض العلماء [L2]."
    assert strip_sources_section(text) == text
    assert strip_sources_section("") == ""


def test_strip_handles_markdown_english_and_theme_forms():
    # Markdown heading + bracket-numbered deep-research lines.
    assert strip_sources_section(
        "Title\n## Sources\n[1] Some Book — https://example.com\n"
        "[2] Other Book — https://example.com\n## Conclusion\n"
        "Done.") == "Title\n## Conclusion\nDone."
    # Research theme form, mid-text, next theme survives.
    text = (
        "الموضوع: شروط البيع\nنص [L1].\n"
        "الموضوع: المصادر\n1. التحبير [L1]\n2. المغني [L2]\n"
        "الموضوع: أركان البيع\nنص [L2].")
    out = strip_sources_section(text)
    assert not _has_sources_heading(out)
    assert "الموضوع: شروط البيع\nنص [L1]." in out
    assert "الموضوع: أركان البيع\nنص [L2]." in out
    # Numbered heading form, empty body: the bare heading goes.
    assert strip_sources_section(
        "خلاصة مقارنة\nالخلاصة.\n3. المصادر الأصلية\n"
        "الخلاف الحقيقي: لا") == (
            "خلاصة مقارنة\nالخلاصة.\nالخلاف الحقيقي: لا")


def test_strip_stops_at_next_heading_and_verdict():
    # A sources list followed by another heading: only the
    # section goes; the heading after it survives.
    text = (
        "المصادر\n[L1]\n"
        "ملاحظات على اختلاف الطبعات أو النقل\nلا اختلاف.")
    out = strip_sources_section(
        text, boundary_headings=("ملاحظات على اختلاف الطبعات أو النقل",))
    assert out == "ملاحظات على اختلاف الطبعات أو النقل\nلا اختلاف."
    # A prose line after the list (no heading) belongs to the
    # section's body — the whole section is kept, not eaten.
    text = "المصادر\n[L1]\nوهذه ملاحظة نثرية عن المصادر."
    assert strip_sources_section(text) == text


def test_sources_heading_matcher():
    assert is_sources_heading("المصادر الأصلية")
    assert is_sources_heading("## المصادر الأصلية:")
    assert is_sources_heading("**المصادر**")
    assert is_sources_heading("الموضوع: المصادر")
    assert is_sources_heading("Sources:")
    assert not is_sources_heading("مصادر أخرى")
    assert not is_sources_heading("المصادر والمراجع")
    assert not is_sources_heading("الموضوع: شروط البيع")
    assert not is_sources_heading("")
    assert is_reference_list("[L1] و [L2].\n1. كتاب [L1]")
    assert is_reference_list("فتح الباري\nالمغني")
    assert is_reference_list("")
    assert not is_reference_list("نص نثري بلا إشارات.")
    assert not is_reference_list("[L1]\nجملة نثرية طويلة تنتهي بنقطة.")


# --- 3. Compare flow -----------------------------------------------


def test_compare_with_sources_section_strips_it_keeps_citations():
    # The pinned fake LLM returns a comparison WITH a
    # "المصادر الأصلية" section — the live failing shape.
    out = _run(lib_research.compare_from_libraries(
        question="ما هي شروط صحة البيع؟",
        chat=_chat_disagreement, chat_available=True,
        service=_service_two(), embed_fn=_zero_embed))
    assert not _has_sources_heading(out["comparison"])
    assert "المصادر الأصلية" not in out["sections"]
    assert out["disagreement_found"] is True
    assert "سبعة شروط" in out["comparison"]
    # The pill's structured citations are intact: built from
    # ALL retrieved evidence, never from the stripped text.
    assert len(out["citations"]) == 2
    assert [c["evidence_id"] for c in out["citations"]] == ["L1", "L2"]
    assert len(out["groups"]) == 2
    assert out["citations_verified"] is True


def test_compare_skeleton_plus_sources_list_still_repairs():
    # The F8 skeleton shape: headings only + a bare source
    # list. The strip runs before the structure check, so it
    # still fails the check and is repaired, never shipped.
    from problem1_rag.libraries.research import (
        _compare_structure_ok,
    )
    assert _compare_structure_ok(
        "موضوع المسألة\nشروط صحة البيع.\n"
        "القول الأول ومصدره\n"
        "القول الثاني ومصدره\n"
        "المصادر الأصلية\n[L1] [L2]",
        {"L1", "L2"}) is False


# --- 4. Research flow ----------------------------------------------


def test_research_with_sources_section_strips_it_keeps_bibliography():
    summary = (
        "الموضوع: شروط البيع\n"
        "سبعة شروط عند الفقهاء [L1]، وخمسة عند ابن قدامة [L2].\n"
        "المصادر\n"
        "1. التحبير شرح التحرير [L1]\n"
        "2. المغني [L2]\n"
        "الموضوع: أركان البيع\n"
        "الرضا ركن أساسي [L1].")
    out = _research(_service_two(), _FakeChat(summary=summary))
    assert not _has_sources_heading(out["summary"])
    assert not any(th.get("title") == "المصادر"
                   for th in out["themes"])
    assert [th["title"] for th in out["themes"]] == [
        "شروط البيع", "أركان البيع"]
    # The bibliography is built from retrieved evidence only
    # — the stripped section never touches it.
    assert len(out["bibliography"]) == 2
    assert [c["evidence_id"] for c in out["bibliography"]] == [
        "L1", "L2"]
    assert len(out["groups"]) == 2


# --- 5. General flow -----------------------------------------------


def test_general_answer_with_sources_section_strips_it():
    def _chat(messages, **kwargs):
        return (
            "البيع صحيح بشروطه [L1]، وعند بعض العلماء [L2].\n"
            "المصادر\n"
            "1. التحبير شرح التحرير [L1]\n"
            "2. المغني [L2]")

    out = _run(lib_rag.answer_from_libraries(
        question="ما هي شروط صحة البيع؟",
        chat=_chat, chat_available=True,
        service=_service_two(), embed_fn=_zero_embed))
    assert not _has_sources_heading(out["answer"])
    assert "[L1]" in out["answer"]
    assert len(out["citations"]) == 2
    assert [c["evidence_id"] for c in out["citations"]] == ["L1", "L2"]


# --- 6. Deep research ----------------------------------------------


def test_sanitize_drops_list_like_sources_section_keeps_rest():
    report = {"title": "T", "sections": [
        {"title": "Background", "text": "Facts here [1]."},
        {"title": "Sources",
         "text": "[1] Some Book — https://example.com\n"
                 "[2] Other Book — https://example.com"},
        {"title": "Outlook", "text": "No links here."}]}
    out = dr._sanitize_report_urls(report)
    assert [s["title"] for s in out["sections"]] == [
        "Background", "Outlook"]
    # The input is not mutated — the saved .txt is built from
    # the original report and keeps the section.
    assert len(report["sections"]) == 3
    txt = dr._render_report_text(
        report, [{"title": "Result", "url": "https://example.com/x"}])
    assert "Sources" in txt
    assert "https://example.com/x" in txt
    # A sources-titled section whose text is prose survives.
    prose = {"title": "T", "sections": [
        {"title": "Sources",
         "text": "The research drew on many sources, and the "
                 "author checked each one before citing it."}]}
    assert dr._sanitize_report_urls(prose)["sections"] == \
        prose["sections"]
