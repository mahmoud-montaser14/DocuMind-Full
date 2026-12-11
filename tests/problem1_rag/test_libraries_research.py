"""Libraries phase 6 — research assistant tests (no network).

Mocked providers (FakeProvider) + a fake LLM chat: covers
bounded query expansion (no unrelated queries), grouping by
book/author, bibliography traceability (every summary claim
maps to a retrieved source), no comprehensive-coverage claim,
partial provider failure, request caps, multi-query merge /
dedupe, and the no-LLM honest fallback. Deterministic:
semantic scores are pinned to zero via `embed_fn`.
"""
import asyncio
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries.providers import LibraryProviderError
from problem1_rag.libraries.research import (
    expand_queries, research_from_libraries,
)
from problem1_rag.libraries.schema import LibraryResult
from tests.problem1_rag.test_libraries_service import (
    FakeProvider, _service, _settings,
)
from tests.problem1_rag.test_libraries_compare import (
    OFF_TOPIC, POS_A, POS_B, _zero_embed,
)

TOPIC = "شروط صحة البيع"


def _run(coro):
    return asyncio.run(coro)


class _FakeChat:
    """Expansion call -> JSON proposals; synthesis call ->
    themed summary. Distinguished by the system prompt."""

    def __init__(self, proposals=None, summary=None):
        self.proposals = proposals if proposals is not None else []
        self.summary = summary if summary is not None else (
            "الموضوع: شروط البيع\n"
            "سبعة شروط عند الفقهاء [L1]، وخمسة عند ابن قدامة [L2].\n"
            "الموضوع: أركان البيع\n"
            "الرضا ركن أساسي [L1].")
        self.calls = []

    def __call__(self, messages, **kwargs):
        self.calls.append(messages)
        system = messages[0]["content"]
        if "صيغ بحث" in system:
            import json
            return json.dumps({"queries": self.proposals},
                              ensure_ascii=False)
        return self.summary


def _research(service, chat, **kwargs):
    kwargs.setdefault("chat_available", True)
    return _run(research_from_libraries(
        topic=TOPIC, service=service, chat=chat,
        embed_fn=_zero_embed, **kwargs))


def _service_two():
    return _service(
        shamela=FakeProvider("shamela", _settings(), results=[POS_A]),
        turath=FakeProvider("turath", _settings(), results=[POS_B]))


def test_expansion_boundedness_drops_unrelated_queries():
    # "أحكام الصلاة" shares NO normalised token with the topic
    # (شروط/صحة/بيع) — it must never run. "شروط البيع عند
    # الفقهاء" shares two — it may run.
    chat = _FakeChat(proposals=[
        "شروط البيع عند الفقهاء", "أحكام الصلاة"])
    queries = expand_queries(
        TOPIC, max_queries=5, chat=chat, chat_available=True)
    assert "شروط البيع عند الفقهاء" in queries
    assert "أحكام الصلاة" not in queries
    assert queries[0] == TOPIC


def test_expansion_without_llm_is_topic_only():
    queries = expand_queries(TOPIC, max_queries=5, chat=None)
    # Topic + its diacritic-stripped form (ة -> ه, so it differs
    # here) — and nothing else without an LLM.
    assert queries == [TOPIC, "شروط صحه البيع"]


def test_expansion_capped_at_max_queries():
    chat = _FakeChat(proposals=[
        "شروط البيع", "صحة البيع", "أحكام البيع",
        "شروط صحة العقد", "البيع الصحيح", "شروط العقد",
        "أركان البيع", "صحة العقود"])
    queries = expand_queries(
        TOPIC, max_queries=3, chat=chat, chat_available=True)
    assert len(queries) == 3


def test_research_never_searches_unrelated_queries():
    shamela = FakeProvider("shamela", _settings(), results=[POS_A])
    turath = FakeProvider("turath", _settings(), results=[POS_B])
    service = _service(shamela=shamela, turath=turath)
    chat = _FakeChat(proposals=[
        "شروط البيع عند الفقهاء", "أحكام الصلاة"])
    out = _research(service, chat)
    assert "أحكام الصلاة" not in out["queries_used"]
    searched = [c["query"] for p in (shamela, turath) for c in p.calls]
    assert "أحكام الصلاة" not in searched
    assert out["searches_run"] == len(out["queries_used"])
    assert out["searches_run"] >= 1


def test_grouping_and_bibliography_traceability():
    chat = _FakeChat()
    out = _research(_service_two(), chat)
    assert len(out["groups"]) == 2
    by_author = {g["author"]: g for g in out["groups"]}
    assert by_author["المرداوي"]["book_title"] == "التحبير شرح التحرير"
    assert by_author["ابن قدامة"]["book_title"] == "المغني"
    # Bibliography: built from retrieved evidence only, one
    # entry per evidence ID, each tracing to a retrieved book.
    bib_ids = {b["evidence_id"] for b in out["bibliography"]}
    assert bib_ids == {"L1", "L2"}
    retrieved_titles = {r["book_title"] for r in out["retrieved"]}
    assert {b["book_title"] for b in out["bibliography"]} \
        == retrieved_titles
    assert {b["author"] for b in out["bibliography"]} == {
        "المرداوي", "ابن قدامة"}
    # Every citation in the generated text maps to the
    # bibliography. The generated text lives in the themes
    # now (Stage A item 3: the summary no longer duplicates
    # theme bodies), so citations are gathered from there.
    from problem1_rag.libraries.citations import extract_cited_ids
    cited = set()
    for theme in out["themes"]:
        cited |= extract_cited_ids(theme["text"])
    assert cited and cited <= bib_ids
    assert out["citations_verified"] is True
    # Themes carry their own cited evidence IDs.
    assert len(out["themes"]) == 2
    assert out["themes"][0]["title"] == "شروط البيع"
    assert out["themes"][0]["evidence_ids"] == ["L1", "L2"]


def test_no_comprehensive_coverage_claim():
    out = _research(_service_two(), _FakeChat())
    assert out["coverage_note"]
    assert "ليس تغطية شاملة" in out["coverage_note"]
    assert "أُجريت" in out["coverage_note"]
    # The generated text itself never claims
    # comprehensiveness. It lives in the themes now (Stage A
    # item 3: the summary no longer duplicates theme bodies).
    body = "\n".join(t["text"] for t in out["themes"])
    assert "تغطية شاملة" not in body.replace(
        "ليس تغطية شاملة", "")


def test_partial_provider_failure_still_researches():
    dead = FakeProvider(
        "shamela", _settings(),
        error=LibraryProviderError("shamela", "HTTP 500"))
    service = _service(
        shamela=dead,
        turath=FakeProvider("turath", _settings(), results=[POS_B]))
    out = _research(service, _FakeChat())
    assert out["partial_failure"] is True
    assert out["providers"]["shamela"]["status"] == "error"
    assert out["providers"]["turath"]["status"] == "success"
    assert out["summary"] is not None
    assert "المكتبة الشاملة" in out["summary"]


def test_max_searches_cap_respected():
    chat = _FakeChat(proposals=[
        "شروط البيع", "صحة البيع", "أحكام البيع",
        "شروط صحة العقد", "البيع الصحيح"])
    out = _research(_service_two(), chat, max_searches=2)
    assert out["searches_run"] == 2
    assert len(out["queries_used"]) == 2


def test_multi_query_merge_dedupes_identical_passages():
    # Both providers return the same passage for every query:
    # the merged ranking must keep it once (dedupe), while the
    # search count still shows the queries that ran.
    shamela = FakeProvider("shamela", _settings(), results=[POS_A])
    turath = FakeProvider("turath", _settings(), results=[POS_A])
    service = _service(shamela=shamela, turath=turath)
    chat = _FakeChat(proposals=["شروط البيع"])
    out = _research(service, chat, max_searches=2)
    assert out["searches_run"] == 2
    # Same library+book+page+edition+text twice -> one result.
    assert len(out["retrieved"]) == 1
    assert len(out["bibliography"]) == 1


def test_insufficient_evidence_keeps_bibliography():
    service = _service(
        turath=FakeProvider("turath", _settings(), results=[OFF_TOPIC]))
    calls = []
    out = _research(service, lambda m, **k: calls.append(m) or "x.")
    assert out["insufficient_evidence"] is True
    assert "غير كافية" in out["summary"]
    # The synthesis LLM is never asked to guess, but what WAS
    # found still rides along as groups + bibliography.
    assert out["bibliography"]
    assert out["groups"]
    assert len(calls) <= 1  # at most the expansion call, never synthesis


def test_no_results_abstains():
    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[]),
        turath=FakeProvider("turath", _settings(), results=[]))
    out = _research(service, _FakeChat())
    assert out["insufficient_evidence"] is True
    assert "لم يعثر البحث الحي" in out["summary"]
    assert out["bibliography"] == []
    assert "ليس تغطية شاملة" in out["coverage_note"]


def test_no_llm_returns_groups_and_bibliography_without_summary():
    out = _research(_service_two(), None, chat_available=False)
    assert out["summary"] is not None
    assert "غير متاح" in out["summary"]
    assert len(out["bibliography"]) == 2
    assert len(out["groups"]) == 2
    # Fallback themes are per-book groupings, not generated text.
    assert all(t["text"] == "" for t in out["themes"])
    assert {t["title"] for t in out["themes"]} == {
        "التحبير شرح التحرير", "المغني"}


# -- DeepThink (unlisted topic: zakat on gold) -------------------------------

def _reasoning_ok(content, reasoning):
    calls = []

    def _fake(messages, **kwargs):
        calls.append(messages)
        return content, reasoning, True

    _fake.calls = calls
    return _fake


def test_deepthink_success_surfaces_thinking():
    summary = _FakeChat().summary
    reasoning = _reasoning_ok(
        summary, "ألخص الأدلة حول زكاة الذهب من المصدرين.")
    out = _research(_service_two(), _FakeChat(),
                    deepthink=True, reasoning_chat=reasoning)
    assert out["thinking"] is not None
    assert "ألخص الأدلة" in out["thinking"]
    assert out["deepthink_status"] == "ok"
    assert out["deepthink_effort"] == "high"
    assert out["themes"]
    assert len(reasoning.calls) == 1


def test_deepthink_expansion_stays_plain_chat():
    chat = _FakeChat(proposals=["زكاة الذهب عند الفقهاء"])
    reasoning = _reasoning_ok(
        _FakeChat().summary, "ألخص الأدلة حول زكاة الذهب.")
    out = _research(_service_two(), chat,
                    deepthink=True, reasoning_chat=reasoning)
    assert out["deepthink_status"] == "ok"
    # Expansion ran through the plain chat (its system prompt
    # asks for search phrasings); reasoning ran once, for the
    # synthesis only — never for expansion.
    assert any("صيغ بحث" in m[0]["content"]
               for m in chat.calls)
    assert len(reasoning.calls) == 1


def test_deepthink_no_thinking_appends_honest_note():
    def _no_thinking(messages, **kwargs):
        return _FakeChat().summary, None, True

    out = _research(_service_two(), _FakeChat(),
                    deepthink=True, reasoning_chat=_no_thinking)
    assert out["deepthink_status"] == "no_thinking"
    assert out["thinking"] is None
    assert "رد دون أي تفكير" in out["summary"]


# -- retrieval fix (2026-12-08) -------------------------------------------
# Research's expansion seed was the full question, so the
# expansion searched the instruction words too. The seed is
# now the extracted topic: queries_used observably starts
# with it.

REPORTED_TOPIC = "قارن بين أقوال العلماء في شروط صحة البيع"


def test_research_expansion_seeds_from_extracted_topic():
    out = _run(research_from_libraries(
        topic=REPORTED_TOPIC, service=_service_two(),
        chat=_FakeChat(proposals=[]), chat_available=True,
        embed_fn=_zero_embed))
    assert out["search_topic"] == "شروط صحه البيع"
    assert out["queries_used"][0] == "شروط صحه البيع"
    assert out["queries_used"] == ["شروط صحه البيع"]
    assert out["searches_run"] == 1


def test_research_bare_topic_expansion_unchanged():
    out = _run(research_from_libraries(
        topic=TOPIC, service=_service_two(),
        chat=_FakeChat(proposals=[]), chat_available=True,
        embed_fn=_zero_embed))
    assert out["search_topic"] == "شروط صحه البيع"
    assert out["queries_used"][0] == "شروط صحه البيع"
