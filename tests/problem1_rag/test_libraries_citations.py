"""Libraries phase 5 — citation generation unit tests (no network).

Covers spec §6 + §10: only verified fields are displayed, missing
edition renders «بيانات الطبعة غير متاحة», missing page is never
inferred, incomplete citations stay visibly distinguished, the
evidence context carries stable [L<n>] IDs with verbatim text,
and citation verification catches fabricated / missing citations.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries.citations import (
    EDITION_UNAVAILABLE, build_evidence_context, extract_cited_ids,
    format_citation, strip_unknown_citations, verify_citations,
)
from problem1_rag.libraries.ranking import RankedResult
from problem1_rag.libraries.schema import LibraryResult


def _result(**over):
    data = {"source_library": "shamela", "book_id": "6336",
            "book_title": "التحبير شرح التحرير",
            "author": "المرداوي", "volume": 3, "page": 1056,
            "printed_page": 1056, "edition": "طبعة دار الكتب",
            "publisher": "دار الكتب العلمية",
            "text": "شروط صحة البيع سبعة.",
            "source_url": "https://shamela.ws/book/6336/1055",
            "citation_status": "verified"}
    data.update(over)
    return LibraryResult(**data)


def test_full_citation_shows_every_verified_field():
    c = format_citation(_result(), 0)
    assert c.evidence_id == "L1"
    assert "التحبير شرح التحرير" in c.text
    assert "المرداوي" in c.text
    assert "الجزء 3" in c.text
    assert "الصفحة 1056" in c.text
    assert "طبعة دار الكتب" in c.text
    assert "دار الكتب العلمية" in c.text
    assert "https://shamela.ws/book/6336/1055" in c.text
    assert c.citation_status == "verified"
    assert c.to_dict()["evidence_id"] == "L1"


def test_missing_edition_shows_unavailable_sentence():
    c = format_citation(_result(edition=None, publisher=None), 0)
    assert EDITION_UNAVAILABLE in c.text
    assert "الطبعة:" not in c.text


def test_missing_page_is_never_inferred():
    # No page anywhere: the citation omits it — it must not
    # guess a page from the text ("صفحة 1056" appears nowhere).
    c = format_citation(_result(page=None, printed_page=None), 0)
    assert "الصفحة" not in c.text
    assert "1056" not in c.text


def test_missing_author_and_url_omitted_not_invented():
    c = format_citation(_result(author=None, source_url=None), 0)
    assert "المؤلف" not in c.text
    assert "http" not in c.text
    assert c.citation_status == "verified"  # status comes from result


def test_volume_label_used_when_volume_is_not_numeric():
    c = format_citation(
        _result(volume=None, volume_label="مقدمة"), 0)
    assert "مقدمة" in c.text
    assert "الجزء None" not in c.text


def test_partial_citation_is_visibly_distinguished():
    c = format_citation(
        _result(edition=None, citation_status="partial"), 1)
    assert c.evidence_id == "L2"
    assert c.citation_status == "partial"
    assert EDITION_UNAVAILABLE in c.text


def test_evidence_context_uses_verbatim_text_and_stable_ids():
    ranked = [RankedResult(result=_result()),
              RankedResult(result=_result(
                  book_id="842", book_title="كتاب آخر",
                  text="نص آخر.", citation_status="partial"))]
    context, citations, dropped = build_evidence_context(ranked)
    assert dropped == 0  # nothing dropped under the budget
    assert "[L1]" in context and "[L2]" in context
    assert "شروط صحة البيع سبعة." in context  # verbatim
    assert "نص آخر." in context
    assert len(citations) == 2
    assert citations[1].citation_status == "partial"
    assert "استشهاد جزئي" in context


def test_evidence_context_truncates_long_passages_as_excerpt():
    long_text = "كلمة " * 2000  # ~10k chars
    ranked = [RankedResult(result=_result(text=long_text))]
    context, _, dropped = build_evidence_context(
        ranked, max_chars=12_000, per_passage_chars=100)
    assert dropped == 0  # truncated, not dropped
    assert "مقتطف من النص" in context
    assert len(context) < 12_000


def test_verify_citations_catches_unknown_ids():
    cited, unknown, missing = verify_citations(
        "الجواب [L1] و [L99].", {"L1", "L2"})
    assert cited == {"L1", "L99"}
    assert unknown == {"L99"}
    assert missing is False


def test_verify_citations_flags_missing_citation():
    cited, unknown, missing = verify_citations(
        "جواب بلا أي إشارة.", {"L1", "L2"})
    assert cited == set()
    assert unknown == set()
    assert missing is True


def test_strip_unknown_citations_removes_only_unknown():
    answer = "القول الأول [L1] والقول الثاني [L99] والثالث [L2]."
    stripped = strip_unknown_citations(answer, {"L1", "L2"})
    assert "[L1]" in stripped
    assert "[L2]" in stripped
    assert "[L99]" not in stripped
    assert "والقول الثاني" in stripped  # sentence stays


def test_extract_cited_ids():
    assert extract_cited_ids("انظر [L1] ثم [L2] ثم [L1] مجددًا.") == {
        "L1", "L2"}
    assert extract_cited_ids("لا إشارات هنا.") == set()


# -- question-restatement strip (settings + typo round) --------------
# The reported case: the user typed "النواقد" and the reply
# opened with a title echoing the question verbatim — copying
# the typo into the reply ("عن نواقد الإسلام"). The strip is
# token-based, never a word list: ANY first line that is
# mostly question words goes, whatever the topic.
_REPORTED_QUESTION = (
    "أريد بحث شامل عن نواقد الإسلام والأقوال في المسألة "
    "والشروحات والكتب وهكذا")
_REPORTED_ANSWER = (
    "بحثٌ شاملٌ (مقتصرٌ على الأدلة المرفقة) عن نواقد الإسلام/"
    "الأقوال في المسألة والشروحات والكتب\n"
    "---\n"
    "1. منهجية توثيق النواقد والمسائل\n"
    "• يوضح «مسائل الإمام أحمد وإسحاق بن راهويه» أن المؤلف سعى "
    "إلى توثيق المسائل والأقوال [L1].")


def test_strip_question_restatement_reported_case():
    from problem1_rag.libraries.citations import (
        strip_question_restatement)
    out = strip_question_restatement(_REPORTED_ANSWER,
                                     _REPORTED_QUESTION)
    # The echoing title — and the "---" under it — are gone,
    # so the misspelling "نواقد" leaves the reply's opening.
    assert "بحثٌ شاملٌ" not in out
    assert "---" not in out.split("\n")[0]
    # The body stands untouched, including its list.
    assert "1. منهجية توثيق النواقد والمسائل" in out
    assert "مسائل الإمام أحمد" in out
    assert "[L1]" in out


def test_strip_question_restatement_keeps_genuine_opening():
    from problem1_rag.libraries.citations import (
        strip_question_restatement)
    # A first line that STATES a fact shares only the topic
    # words with the question — it is content, not an echo.
    answer = ("نواقض الإسلام عشرة أُسس تخرج المسلم من الإيمان "
              "إذا ارتكبها [L1].\nومنها الشرك في عبادة الله.")
    assert strip_question_restatement(
        answer, _REPORTED_QUESTION) == answer
    # Same for a madhhab-list opening from the §108 question.
    answer2 = "أركان الصلاة عند الشافعية ثلاثة عشر [L1]."
    assert strip_question_restatement(
        answer2, "ما هي أركان الصلاة حسب كل مذهب") == answer2


def test_strip_question_restatement_keeps_short_topic_lead():
    from problem1_rag.libraries.citations import (
        strip_question_restatement)
    # Under 4 tokens a line is never stripped: a short topic
    # lead-in ("نواقض الإسلام عشرة") is content.
    answer = "نواقض الإسلام عشرة.\nالشرك في عبادة الله [L1]."
    assert strip_question_restatement(
        answer, "ما هي نواقض الإسلام؟") == answer


def test_strip_question_restatement_ignores_later_echoes():
    from problem1_rag.libraries.citations import (
        strip_question_restatement)
    # Only the FIRST line is ever examined: a restatement
    # buried in the body is the model's own text and stays.
    answer = ("نواقض الإسلام عشرة [L1].\n"
              "بحث شامل عن نواقد الإسلام والأقوال في المسألة.")
    assert strip_question_restatement(
        answer, _REPORTED_QUESTION) == answer


def test_strip_question_restatement_keeps_mandated_headings():
    from problem1_rag.libraries.citations import (
        strip_question_restatement)
    # Compare opens with "موضوع المسألة" and research themes
    # with "الموضوع: <name>" — both are parsed by exact
    # heading match downstream, so they are never stripped,
    # even when the topic rides on the same line and the
    # overlap with the question is high.
    compare = ("موضوع المسألة: أركان الصلاة حسب كل مذهب\n"
               "القول الأول ومصدره [L1].")
    assert strip_question_restatement(
        compare, "ما هي أركان الصلاة حسب كل مذهب") == compare
    research = ("الموضوع: أركان الصلاة حسب كل مذهب\n"
                "ملخص الموضوع [L1].")
    assert strip_question_restatement(
        research, "ما هي أركان الصلاة حسب كل مذهب") == research


def test_strip_question_restatement_empty_and_degenerate():
    from problem1_rag.libraries.citations import (
        strip_question_restatement)
    assert strip_question_restatement("", _REPORTED_QUESTION) == ""
    assert strip_question_restatement("جواب [L1].", "") == "جواب [L1]."
    # An answer that IS only the echo is kept whole — stripping
    # it would return an empty answer.
    only = "بحث شامل عن نواقد الإسلام والأقوال في المسألة"
    assert strip_question_restatement(only, _REPORTED_QUESTION) == only


def test_library_prompts_carry_the_spelling_rule():
    # The deterministic strip kills the echoing title; the
    # prompt rule is what keeps the model's OWN headings and
    # body from copying the user's spelling errors. All three
    # libraries prompts must carry it — the evidence, not the
    # question, is the spelling authority.
    from problem1_rag.libraries.rag import (
        LIBRARY_GROUNDING_SYSTEM_PROMPT)
    from problem1_rag.libraries.research import (
        COMPARE_SYSTEM_PROMPT, RESEARCH_SYSTEM_PROMPT)
    rule = "إملاء الأدلة فهي المرجع"
    assert rule in LIBRARY_GROUNDING_SYSTEM_PROMPT
    assert rule in COMPARE_SYSTEM_PROMPT
    assert rule in RESEARCH_SYSTEM_PROMPT
    assert "لا تنسخ أخطاء" in LIBRARY_GROUNDING_SYSTEM_PROMPT
    assert "لا تنسخ أخطاء" in COMPARE_SYSTEM_PROMPT
    assert "لا تنسخ أخطاء" in RESEARCH_SYSTEM_PROMPT
