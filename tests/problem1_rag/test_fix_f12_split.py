"""Stage F12 — split libraries chain (prepare + generate).

No network: fake providers + fake LLM chat. Covers the
deadline helper, deadline-aware provider retries, the
deadline-bounded service calls, the retrieval gates
(batch / continuation / fan-out), the honest
partial/timeout responses, and the prepare -> generate
round-trip (JSON through the client) producing the same
answer shape as the single-call path. Unlisted cases
throughout: a slow provider, a broad four-madhhab
question, a wudu-conditions expansion, a cut list at a
page end.
"""
import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries import router as lib_router
from problem1_rag.libraries.providers import (
    LibraryProviderError, LibraryProviderTimeout,
)
from problem1_rag.libraries.research import (
    _RETRIEVAL_TIMEOUT_PARTIAL_NOTE, _TIMEOUT_AR,
    _verify_and_repair,
    compare_from_libraries, expand_queries,
    generate_compare_from_retrieval,
    generate_research_from_retrieval,
    prepare_compare_evidence, prepare_research_evidence,
    research_from_libraries,
)
from problem1_rag.libraries.retrieval import (
    collect_facet_evidence, fetch_continuations,
)
from problem1_rag.libraries.retrieval_payload import (
    retrieval_from_payload,
)
from problem1_rag.libraries.service import UnifiedLibrarySearch
from problem1_rag.workflow import deadline_spent, request_deadline
from tests.problem1_rag.test_fix_f10_reply_display import (
    _sse_frames,
)
from tests.problem1_rag.test_libraries_compare import (
    POS_A, POS_B, _chat_disagreement, _service_two,
)
from tests.problem1_rag.test_libraries_lists_facets import (
    P246, P247, TOPIC as LISTS_TOPIC, _result as _list_result,
    _zero_embed,
)
from tests.problem1_rag.test_libraries_research import (
    _FakeChat as _ResearchFakeChat,
)
from tests.problem1_rag.test_libraries_service import (
    FakeProvider, _service, _settings,
)
from problem1_rag.libraries.ranking import rank_candidates


def _run(coro):
    return asyncio.run(coro)


def _slow_service(delay, results=None):
    rows = results if results is not None else [POS_A, POS_B]
    return _service(
        shamela=FakeProvider("shamela", _settings(), results=rows,
                             delay=delay),
        turath=FakeProvider("turath", _settings(), results=rows,
                            delay=delay))


# -- deadline helper -------------------------------------------------------

def test_request_deadline_is_45s_by_default_and_spends():
    deadline = request_deadline()
    assert 44.0 < deadline - time.monotonic() < 45.0
    assert deadline_spent(deadline) is False
    assert deadline_spent(request_deadline(seconds=0.0)) is True
    assert deadline_spent(time.monotonic() - 1.0) is True
    assert deadline_spent(None) is False


# -- provider retries respect the deadline ---------------------------------

def _timeout_transport(calls):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        raise httpx.ReadTimeout("slow provider")
    return httpx.MockTransport(handler)


def test_call_with_retry_skips_retries_that_do_not_fit():
    from problem1_rag.libraries.turath import TurathProvider
    settings = _settings(max_retries=2)
    calls: list = []
    provider = TurathProvider(
        settings, transport=_timeout_transport(calls))
    # Tight deadline: the first attempt fails fast and the
    # backoff + another attempt no longer fit — at most two
    # attempts run, never all three + the full backoff.
    t0 = time.monotonic()
    with pytest.raises(LibraryProviderTimeout):
        _run(provider.search(
            "شروط البيع", deadline=time.monotonic() + 3.2))
    wall = time.monotonic() - t0
    assert len(calls) <= 2
    assert wall < 1.5
    # No deadline: all three attempts run (the control — the
    # skip above is the deadline's doing, not the transport's).
    calls.clear()
    t0 = time.monotonic()
    with pytest.raises(LibraryProviderTimeout):
        _run(provider.search("شروط البيع"))
    assert len(calls) == 3
    assert time.monotonic() - t0 >= 1.0


def test_call_with_retry_caps_a_slow_attempt_at_the_budget():
    from problem1_rag.libraries.turath import TurathProvider
    settings = _settings(max_retries=2)

    async def slow_handler(request: httpx.Request):
        await asyncio.sleep(5.0)
        return httpx.Response(200, json={"data": [], "count": 0})

    provider = TurathProvider(
        settings, transport=httpx.MockTransport(slow_handler))
    t0 = time.monotonic()
    with pytest.raises(LibraryProviderTimeout):
        _run(provider.search(
            "شروط البيع", deadline=time.monotonic() + 3.0))
    # One attempt, cut off at the ~3 s budget — not the 5 s
    # the provider wanted, and not 3 x 20 s of retries.
    assert time.monotonic() - t0 < 4.5


# -- service calls are bounded by the deadline ------------------------------

def test_search_one_slow_provider_is_cut_off_not_20s():
    service = _slow_service(delay=5.0)
    t0 = time.monotonic()
    outcome = _run(service.search(
        "شروط البيع", deadline=time.monotonic() + 1.0))
    wall = time.monotonic() - t0
    # The 2 s floor caps the wait: ~2 s, never the 5 s delay
    # and never the 20 s request timeout.
    assert 1.5 < wall < 3.5
    assert not outcome.results
    assert all(rep.status == "error"
               for rep in outcome.providers.values())


def test_search_one_spent_deadline_never_calls_the_provider():
    shamela = FakeProvider("shamela", _settings(), results=[POS_A])
    turath = FakeProvider("turath", _settings(), results=[POS_B])
    service = _service(shamela=shamela, turath=turath)
    outcome = _run(service.search(
        "شروط البيع", deadline=time.monotonic() - 1.0))
    assert not outcome.results
    assert shamela.calls == [] and turath.calls == []
    assert all(rep.status == "error"
               for rep in outcome.providers.values())


# -- retrieval gates engage under a real deadline ---------------------------

def test_broad_four_madhhab_question_stays_inside_the_budget():
    # Unlisted broad question: four facets, slow-ish
    # providers (0.5 s each). With a 6 s step budget the
    # facet batch, continuations and scoped fallback must
    # all stand down — the base batch alone answers, inside
    # the budget, instead of fanning out past it.
    service = _slow_service(delay=0.5)
    t0 = time.monotonic()
    retrieval = _run(collect_facet_evidence(
        service=service,
        question="ما هي أركان الصلاة عند الحنفية والمالكية "
                 "والشافعية والحنابلة",
        search_topic="اركان الصلاه",
        deadline=time.monotonic() + 6.0,
        settings=_settings(), embed_fn=_zero_embed,
        chat=None, chat_available=False))
    wall = time.monotonic() - t0
    assert wall < 3.0
    assert retrieval.evidence
    assert retrieval.searches_run == 1  # base batch only


def test_full_budget_runs_the_facet_batch():
    # Same question, full 45 s budget: the facet batch runs
    # (four facet queries + the base), still well inside it.
    service = _slow_service(delay=0.3)

    def _chat(messages, **kwargs):
        return '{"queries": []}'

    t0 = time.monotonic()
    retrieval = _run(collect_facet_evidence(
        service=service,
        question="ما هي أركان الصلاة عند الحنفية والمالكية "
                 "والشافعية والحنابلة",
        search_topic="اركان الصلاه",
        deadline=time.monotonic() + 45.0,
        settings=_settings(), embed_fn=_zero_embed,
        chat=_chat, chat_available=True))
    wall = time.monotonic() - t0
    assert wall < 5.0
    assert retrieval.evidence
    assert retrieval.searches_run >= 5
    assert len(retrieval.facets) == 4


def test_fetch_continuations_skipped_when_the_budget_is_spent():
    item = _list_result(
        "shamela", "300", P246,
        book_title="موسوعة أحكام الصلوات الخمس",
        page=246, printed_page=246, digital_page_id=1000)
    ranked = rank_candidates([item], LISTS_TOPIC,
                             embed_fn=_zero_embed)
    reads: list = []

    class _Pages:
        async def read(self, library, book_id, page_id=None,
                       **kw):
            reads.append(page_id)
            return SimpleNamespace(
                text=P247, page=247, digital_page_id=page_id)

    _run(fetch_continuations(
        ranked, service=_Pages(), topic=LISTS_TOPIC,
        deadline=time.monotonic() - 1.0))
    assert reads == []
    assert ranked[0].result.page_range is None


# -- expansion uses the deadline --------------------------------------------

class _CapChat:
    def __init__(self):
        self.calls: list = []

    def __call__(self, messages, **kwargs):
        self.calls.append(kwargs)
        return '{"queries": ["شروط صحة البيع عند الفقهاء"]}'


def test_expand_queries_skipped_and_shrunk_by_deadline():
    # Unlisted topic: wudu conditions. Spent deadline — the
    # LLM call never runs, the topic alone is the fallback.
    chat = _CapChat()
    out = expand_queries(
        "شروط صحة الوضوء", chat=chat, chat_available=True,
        deadline=time.monotonic() - 1.0)
    assert chat.calls == []
    assert out == ["شروط صحة الوضوء", "شروط صحه الوضوء"]
    # 10 s left: the call runs, but its timeout shrinks to
    # the budget (5 s), not the fixed 15 s.
    chat = _CapChat()
    out = expand_queries(
        "شروط صحة الوضوء", chat=chat, chat_available=True,
        deadline=time.monotonic() + 10.0)
    assert len(chat.calls) == 1
    assert 4.5 < chat.calls[0]["timeout_s"] <= 5.0
    assert "شروط صحة البيع عند الفقهاء" in out
    # Full budget: the fixed 15 s timeout stands.
    chat = _CapChat()
    expand_queries(
        "شروط صحة الوضوء", chat=chat, chat_available=True,
        deadline=time.monotonic() + 45.0)
    assert chat.calls[0]["timeout_s"] == 15.0


def test_verify_and_repair_skips_the_retry_when_spent():
    chat_calls: list = []

    def _chat(messages, **kwargs):
        chat_calls.append(messages)
        return "سبعة شروط [L1]."

    answer, verified, stripped = _verify_and_repair(
        "سبعة شروط [L99].", {"L1", "L2"}, _chat, [],
        deadline=time.monotonic() - 1.0)
    assert chat_calls == []
    assert "[L99]" not in answer
    assert stripped is True
    assert verified is False


# -- prepare / generate: honest timeout + partial ---------------------------

def test_prepare_spent_deadline_returns_the_timeout_note():
    prepared = _run(prepare_compare_evidence(
        question="ما هي شروط صحة البيع؟",
        service=_service_two(),
        chat=_chat_disagreement, chat_available=True,
        deadline=time.monotonic() - 1.0))
    assert prepared["timed_out"] is True
    assert prepared["retrieval"] is None
    assert prepared["partial"] is False
    assert prepared["note"] == _TIMEOUT_AR


def test_prepare_deadline_hit_with_evidence_is_partial():
    # 1.5 s providers, 1.0 s step budget: the base batch
    # finishes (2 s floor) just past the deadline, so the
    # step reports partial WITH usable passages.
    prepared = _run(prepare_compare_evidence(
        question="ما هي شروط صحة البيع؟",
        service=_slow_service(delay=1.5),
        chat=_chat_disagreement, chat_available=True,
        deadline=time.monotonic() + 1.0,
        embed_fn=_zero_embed))
    assert prepared["timed_out"] is True
    assert prepared["partial"] is True
    assert len(prepared["retrieval"].evidence) >= 1


def test_prepare_no_results_is_not_a_timeout():
    service = _service(
        shamela=FakeProvider("shamela", _settings(), results=[]),
        turath=FakeProvider("turath", _settings(), results=[]))
    prepared = _run(prepare_compare_evidence(
        question="ما هي شروط صحة البيع؟", service=service,
        chat=_chat_disagreement, chat_available=True,
        deadline=time.monotonic() + 45.0))
    assert prepared["timed_out"] is False
    assert prepared["partial"] is False
    assert "لم يعثر البحث الحي" in prepared["note"]


def test_generate_with_no_retrieval_returns_timeout_and_flags():
    out = _run(generate_compare_from_retrieval(
        question="ما هي شروط صحة البيع؟", retrieval=None,
        search_topic="شروط صحة البيع", timed_out=True,
        chat=_chat_disagreement, chat_available=True))
    assert out["comparison"] == _TIMEOUT_AR
    assert out["generation_failed"] is True
    assert out["groups"] == [] and out["citations"] == []


def test_generate_spent_deadline_keeps_the_evidence():
    prepared = _run(prepare_compare_evidence(
        question="ما هي شروط صحة البيع؟",
        service=_service_two(),
        chat=_chat_disagreement, chat_available=True,
        deadline=time.monotonic() + 45.0,
        embed_fn=_zero_embed))
    out = _run(generate_compare_from_retrieval(
        question="ما هي شروط صحة البيع؟",
        retrieval=prepared["retrieval"],
        search_topic=prepared["search_topic"],
        chat=_chat_disagreement, chat_available=True,
        deadline=time.monotonic() - 1.0,
        embed_fn=_zero_embed))
    assert out["comparison"] == _TIMEOUT_AR
    assert out["generation_failed"] is True
    assert len(out["groups"]) == 2
    assert len(out["citations"]) == 2
    assert len(out["retrieved"]) == 2


def test_generate_partial_evidence_says_so_in_the_coverage_note():
    prepared = _run(prepare_compare_evidence(
        question="ما هي شروط صحة البيع؟",
        service=_service_two(),
        chat=_chat_disagreement, chat_available=True,
        deadline=time.monotonic() + 45.0,
        embed_fn=_zero_embed))
    out = _run(generate_compare_from_retrieval(
        question="ما هي شروط صحة البيع؟",
        retrieval=prepared["retrieval"],
        search_topic=prepared["search_topic"],
        partial=True,
        chat=_chat_disagreement, chat_available=True,
        embed_fn=_zero_embed))
    assert "الأدلة المرفقة جزئية" in out["comparison"]
    assert out["disagreement_found"] is True


def test_research_prepare_and_generate_timeout_paths():
    prepared = _run(prepare_research_evidence(
        topic="شروط صحة البيع", service=_service_two(),
        chat=_ResearchFakeChat(), chat_available=True,
        deadline=time.monotonic() - 1.0))
    assert prepared["timed_out"] is True
    assert prepared["note"] == _TIMEOUT_AR
    out = _run(generate_research_from_retrieval(
        topic="شروط صحة البيع", retrieval=None,
        search_topic="شروط صحة البيع", timed_out=True,
        chat=_ResearchFakeChat(), chat_available=True))
    assert out["summary"] == _TIMEOUT_AR
    assert out["generation_failed"] is True


def test_research_partial_evidence_says_so_in_the_coverage_note():
    prepared = _run(prepare_research_evidence(
        topic="شروط صحة البيع", service=_service_two(),
        chat=_ResearchFakeChat(), chat_available=True,
        deadline=time.monotonic() + 45.0,
        embed_fn=_zero_embed))
    out = _run(generate_research_from_retrieval(
        topic="شروط صحة البيع",
        retrieval=prepared["retrieval"],
        search_topic=prepared["search_topic"],
        partial=True,
        chat=_ResearchFakeChat(), chat_available=True,
        embed_fn=_zero_embed))
    assert "الأدلة المرفقة جزئية" in out["coverage_note"]


# -- round-trip: prepare -> JSON -> generate == single call ------------------

def _client_with_fake_llm(chat):
    lib_router._set_service(_service_two())
    lib_router._llm_for_request = lambda: (chat, True)
    app = FastAPI()
    app.include_router(lib_router.router)
    return TestClient(app)


@pytest.fixture(autouse=True)
def _reset_router():
    yield
    lib_router._set_service(None)


def test_compare_round_trip_matches_single_call():
    client = _client_with_fake_llm(_chat_disagreement)
    prep = client.post(
        "/libraries/compare/prepare",
        json={"question": "ما هي شروط صحة البيع؟",
              "source_scope": "all"}).json()
    assert prep["retrieval"]["timed_out"] is False
    assert len(prep["retrieval"]["evidence"]) == 2
    # The real client path: JSON through the wire.
    payload = json.loads(json.dumps(prep["retrieval"]))
    gen = client.post(
        "/libraries/compare/generate",
        json={"question": "ما هي شروط صحة البيع؟",
              "source_scope": "all", "retrieval": payload}).json()
    one = client.post(
        "/libraries/compare",
        json={"question": "ما هي شروط صحة البيع؟",
              "source_scope": "all"}).json()
    for key in ("comparison", "sections", "disagreement_found",
                "groups", "citations", "retrieved", "providers",
                "search_topic"):
        assert gen[key] == one[key], key
    assert gen["generation_failed"] is False


def test_compare_generate_rederives_groups_from_evidence():
    # Client-provided groups are never trusted: a tampered
    # group in the payload must not reach the answer.
    client = _client_with_fake_llm(_chat_disagreement)
    prep = client.post(
        "/libraries/compare/prepare",
        json={"question": "ما هي شروط صحة البيع؟",
              "source_scope": "all"}).json()
    payload = prep["retrieval"]
    payload["groups"] = [{
        "source_library": "shamela", "book_id": "FAKE",
        "book_title": "كتاب مزيف", "author": "مجهول",
        "edition": None, "publisher": None, "editor": None,
        "edition_note": "بيانات الطبعة غير متاحة",
        "evidence_ids": ["L1"], "passages": []}]
    gen = client.post(
        "/libraries/compare/generate",
        json={"question": "ما هي شروط صحة البيع؟",
              "source_scope": "all", "retrieval": payload}).json()
    assert {g["book_id"] for g in gen["groups"]} == {"6336", "842"}
    assert "FAKE" not in json.dumps(gen["groups"],
                                    ensure_ascii=False)


def test_research_round_trip_matches_single_call():
    client = _client_with_fake_llm(_ResearchFakeChat())
    prep = client.post(
        "/libraries/research/prepare",
        json={"topic": "شروط صحة البيع",
              "source_scope": "all"}).json()
    assert len(prep["retrieval"]["evidence"]) == 2
    payload = json.loads(json.dumps(prep["retrieval"]))
    gen = client.post(
        "/libraries/research/generate",
        json={"topic": "شروط صحة البيع", "source_scope": "all",
              "retrieval": payload}).json()
    one = client.post(
        "/libraries/research",
        json={"topic": "شروط صحة البيع",
              "source_scope": "all"}).json()
    for key in ("summary", "themes", "bibliography", "groups",
                "citations", "retrieved", "coverage_note",
                "search_topic"):
        assert gen[key] == one[key], key


def test_generate_stream_twins_match_the_plain_calls():
    client = _client_with_fake_llm(_chat_disagreement)
    prep = client.post(
        "/libraries/compare/prepare",
        json={"question": "ما هي شروط صحة البيع؟",
              "source_scope": "all"}).json()
    payload = prep["retrieval"]
    r = client.post(
        "/libraries/compare/generate/stream",
        json={"question": "ما هي شروط صحة البيع؟",
              "source_scope": "all", "retrieval": payload})
    assert r.status_code == 200
    frames = _sse_frames(r.text)
    done = [d for e, d in frames if e == "done"]
    assert done and done[0]["comparison"]
    assert done[0]["sections"]
    plain = client.post(
        "/libraries/compare/generate",
        json={"question": "ما هي شروط صحة البيع؟",
              "source_scope": "all", "retrieval": payload}).json()
    assert done[0]["comparison"] == plain["comparison"]

    client2 = _client_with_fake_llm(_ResearchFakeChat())
    prep = client2.post(
        "/libraries/research/prepare",
        json={"topic": "شروط صحة البيع",
              "source_scope": "all"}).json()
    payload = prep["retrieval"]
    r = client2.post(
        "/libraries/research/generate/stream",
        json={"topic": "شروط صحة البيع", "source_scope": "all",
              "retrieval": payload})
    assert r.status_code == 200
    frames = _sse_frames(r.text)
    done = [d for e, d in frames if e == "done"]
    assert done and done[0]["themes"]
    plain = client2.post(
        "/libraries/research/generate",
        json={"topic": "شروط صحة البيع", "source_scope": "all",
              "retrieval": payload}).json()
    assert done[0]["summary"] == plain["summary"]


def test_single_call_wrappers_still_match():
    # The old entry points are thin wrappers now — their
    # payloads are unchanged (compare + research, fake LLM).
    out = _run(compare_from_libraries(
        question="ما هي شروط صحة البيع؟",
        service=_service_two(), chat=_chat_disagreement,
        chat_available=True, embed_fn=_zero_embed))
    assert out["disagreement_found"] is True
    assert len(out["groups"]) == 2
    out = _run(research_from_libraries(
        topic="شروط صحة البيع", service=_service_two(),
        chat=_ResearchFakeChat(), chat_available=True,
        embed_fn=_zero_embed))
    assert len(out["themes"]) == 2
    assert len(out["bibliography"]) == 2


def test_retrieval_payload_round_trip_preserves_scores():
    prepared = _run(prepare_compare_evidence(
        question="ما هي شروط صحة البيع؟",
        service=_service_two(),
        chat=_chat_disagreement, chat_available=True,
        deadline=time.monotonic() + 45.0,
        embed_fn=_zero_embed))
    from problem1_rag.libraries.research import (
        retrieval_payload_for,
    )
    payload = retrieval_payload_for(
        prepared["retrieval"], prepared["search_topic"],
        timed_out=False, partial=False, note="",
        settings=_settings(), max_chars=24_000)
    payload = json.loads(json.dumps(payload))
    rebuilt = retrieval_from_payload(payload)
    assert len(rebuilt.evidence) == 2
    assert [it.evidence_id for it in rebuilt.evidence] == [
        "L1", "L2"]
    assert rebuilt.evidence[0].fusion_score > 0
    assert rebuilt.ranked_by_facet[None][0].fusion_score == (
        rebuilt.evidence[0].fusion_score)
