"""§98 — server/RAG fix round, agent side.

One regression test per fix (mocked/offline, HF_HUB_OFFLINE=1).
Covers: the library-meta reply (in-memory answer, live
Supabase fallback, logged fall-throughs), the force_search
meta path (F-01), the shared turn deadline (F-03), the
tool-kind badge drop (F-12), Groq stickiness (N-12), the
chain-walk timeout (N-13), the search cache + single-provider
rule + Gemini counter (N-37/N-38), the legacy-mode contract
(N-29), the session-docs PDF magic check (N-17), and the
notebook-history sharing between /agent/chat and /qa/ask
(F-02).
"""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent import agent
from problem3_agent import free_router as free_router_module
from problem3_agent import search as search_module
from problem3_agent.app import router as agent_router
from problem3_agent.modes import (
    LEGACY_MODE_CONTRACT, LEGACY_MODE_IDS, MODE_IDS, get_mode)
from problem3_agent.session_docs import extract_pdf_text
from problem1_rag import app as qa_app
from problem1_rag.auth import Principal
from problem1_rag import quota_state
from problem1_rag.tests.test_audio_overview import (
    A, _clear_state, ao_env)

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_sessions():
    agent.clear_sessions()
    free_router_module._LLM_CACHE.clear()
    free_router_module._DOC_CACHE.clear()
    _clear_state()
    yield
    agent.clear_sessions()
    free_router_module._LLM_CACHE.clear()
    free_router_module._DOC_CACHE.clear()
    _clear_state()


def _chat(session_id, message, headers=None, **kwargs):
    body = {"session_id": session_id, "message": message}
    body.update(kwargs)
    r = client.post("/agent/chat", json=body, headers=headers or {})
    assert r.status_code == 200, r.text
    return r.json()


def _no_search(monkeypatch):
    """No search keys: the Gemini branch stays off and the
    fallback search returns nothing unless a test overrides it."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kwargs: {"provider": None,
                                             "results": [],
                                             "failed": []})


def _fake_chat(reply="The capital is Paris."):
    def _chat_fn(messages, temperature=0.0, max_tokens=None,
                 min_interval=None, exclude=None, **kwargs):
        return reply
    return _chat_fn


def _seed_library_doc(user_id="user-a", doc_id="notes.txt",
                      text="Annual leave is 21 days per year."):
    store = qa_app._store_for(Principal(user_id=user_id,
                                        token=user_id))
    store.add("c-1", doc_id, text)
    return store


class _FakeMetaSB:
    """The sliver of Supabase the meta adapter reads."""

    def __init__(self, docs, chunks):
        self._docs = docs
        self._chunks = chunks

    def enabled(self):
        return True

    def live_documents(self, user_id, token):
        return self._docs

    def chunks_for(self, doc_ids, user_id, token):
        return [c for c in self._chunks if c["doc_id"] in doc_ids]


# --- library-meta reply (F-01 / F-02) ---------------------------------------


def test_library_meta_reply_from_memory_store(monkeypatch):
    """A meta question is answered from the real inventory —
    title + opening chunk, cited — not from a web search."""
    _seed_library_doc()
    monkeypatch.setattr("problem1_rag.app._sync_supabase",
                        lambda user: True)
    state = {"library_user_id": "user-a", "library_token": "user-a"}
    trace = agent._Trace()
    reply = agent._library_meta_reply(state, trace,
                                      "summarize my documents")
    assert reply is not None
    assert reply["data"]["free_chat"]["mode"] == "library-meta"
    assert "notes.txt" in reply["reply"]
    assert reply["data"]["free_chat"]["citations"]


def test_library_meta_reply_supabase_fallback(monkeypatch):
    """The in-memory store is empty after the sync, but the
    library is NOT empty live: the answer is read once from
    Supabase instead of falling through to "send me your
    documents"."""
    monkeypatch.setattr("problem1_rag.app._sync_supabase",
                        lambda user: False)
    fake = _FakeMetaSB(
        [{"doc_id": "d1", "original_name": "notes.txt"}],
        [{"chunk_id": "c1", "doc_id": "d1",
          "text": "Annual leave is 21 days."}])
    monkeypatch.setattr("problem1_rag.library_meta._sb", fake)
    monkeypatch.setattr(
        "problem1_rag.supabase_store.supabase.enabled",
        lambda: True)
    state = {"library_user_id": "user-a", "library_token": "user-a"}
    trace = agent._Trace()
    reply = agent._library_meta_reply(state, trace,
                                      "summarize my documents")
    assert reply is not None
    assert "notes.txt" in reply["reply"]
    assert any(s["action"] == "library_meta_supabase"
               for s in trace.steps)


def test_library_meta_reply_logs_anonymous_fall_through():
    """An anonymous meta question falls through — but it logs
    the reason in the trace instead of returning None in
    silence (F-01: no more silent fall-throughs)."""
    trace = agent._Trace()
    reply = agent._library_meta_reply({}, trace,
                                      "summarize my documents")
    assert reply is None
    assert any(s["action"] == "library_meta_skipped"
               for s in trace.steps)


def test_force_search_meta_question_answered_from_library(
        ao_env, monkeypatch):
    """The live Group B failure, end to end: Documents mode +
    source بحث (force_search) + a meta question used to run
    the web-search branch and ask the user to send documents
    the library already holds. Now the meta path answers it
    from the inventory, and no search provider is ever called."""
    _seed_library_doc()
    _no_search(monkeypatch)

    def _must_not_search(*args, **kwargs):
        raise AssertionError("no search may run for a meta question")

    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _must_not_search)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat())
    body = _chat("f01", "summarize my documents", headers=A,
                 chat_mode="documents", force_search=True)
    assert body["data"]["free_chat"]["mode"] == "library-meta", body
    assert "notes.txt" in body["reply"], body


# --- shared turn deadline (F-03) --------------------------------------------


class _RecordingDeadline:
    """A ContextVar stand-in that records every set(): the
    repair must reuse the turn's deadline value, not mint a
    fresh one."""

    def __init__(self):
        self.values = []
        self._value = None

    def set(self, value):
        self.values.append(value)
        old = self._value
        self._value = value
        return ("token", old)

    def get(self):
        return self._value

    def reset(self, token):
        self._value = token[1]


def test_slip_repair_shares_turn_deadline(monkeypatch):
    """The slip repair draws on the SAME 55 s window as the
    graph turn — the recorder sees one value set twice, not
    two different windows (the old code gave the repair a
    fresh 55 s, so a turn could reach ~110 s)."""
    recorder = _RecordingDeadline()
    monkeypatch.setattr(agent, "_TURN_DEADLINE", recorder)
    _no_search(monkeypatch)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat())
    body = _chat("f03", "what is the capital of France?",
                 free=True)
    assert body["reply"], body
    assert len(recorder.values) == 2, recorder.values
    assert recorder.values[0] == recorder.values[1]


# --- tool-kind badge drop (F-12) --------------------------------------------


def test_summarize_tool_wears_no_rag_badge(monkeypatch):
    """A summarize-tool answer in a documents thread (context
    supplied) must not wear the RAG badge: the server forces
    grounded False / source None for tool-kind messages."""
    _no_search(monkeypatch)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat("Plants make food from light."))
    long_text = ("Photosynthesis is how green plants convert "
                 "sunlight, water and carbon dioxide into glucose "
                 "and oxygen. " * 5)
    body = _chat("f12", long_text, chat_mode="summarize",
                 context=long_text, context_source="notes.txt")
    assert body["chat_mode"] == "summarize", body
    free_data = body["data"]["free_chat"]
    assert free_data["grounded"] is False, body
    assert free_data["source"] is None, body


# --- Groq stickiness (N-12) -------------------------------------------------


def test_llm_json_excludes_groq_when_sticky(monkeypatch):
    """After 3 Groq failures, _llm_json passes the Groq
    provider names as exclude= to llm.chat — NVIDIA answers
    first instead."""
    quota_state.reset_for_tests()
    for _ in range(3):
        quota_state.note_groq_failure()
    assert quota_state.prefer_nvidia_first()
    chain = [
        {"name": "primary",
         "base_url": "https://api.groq.com/openai/v1"},
        {"name": "nvidia",
         "base_url": "https://integrate.api.nvidia.com/v1"},
        {"name": "groq-120b",
         "base_url": "https://api.groq.com/openai/v1"},
    ]
    monkeypatch.setattr(agent.llm, "resolve_llm_chain",
                        lambda: chain)
    monkeypatch.setattr(agent.llm, "last_provider_name",
                        lambda: "nvidia")
    seen = {}

    def _recording_chat(messages, **kwargs):
        seen.update(kwargs)
        return '{"ok": true}'

    monkeypatch.setattr(agent.llm, "chat", _recording_chat)
    assert agent._llm_json('{"ok": true}') == {"ok": True}
    assert seen.get("exclude") == {"primary", "groq-120b"}, seen


def test_groq_success_clears_stickiness(monkeypatch):
    """A reply from a Groq provider clears the streak — the
    next turn uses the normal order again."""
    quota_state.reset_for_tests()
    for _ in range(3):
        quota_state.note_groq_failure()
    assert quota_state.prefer_nvidia_first()
    monkeypatch.setattr(agent.llm, "last_provider_name",
                        lambda: "groq-120b")
    agent._note_llm_outcome(True)
    assert not quota_state.prefer_nvidia_first()


# --- chain-walk timeout (N-13) ----------------------------------------------


def test_chain_walk_timeout_divides_by_chain_length(monkeypatch):
    """A 15 s cap over a 4-provider chain with 40 s left is a
    10 s per-provider timeout — the whole walk fits the
    deadline instead of multiplying the cap by 4."""
    chain = [{"name": f"p{i}", "base_url": "https://x.example"}
             for i in range(4)]
    monkeypatch.setattr(agent.llm, "resolve_llm_chain",
                        lambda: chain)
    assert agent._chain_walk_timeout(15.0, None) == 15.0
    assert agent._chain_walk_timeout(
        15.0, time.monotonic() + 40.0) == pytest.approx(10.0, abs=0.01)
    assert agent._chain_walk_timeout(15.0,
                                     time.monotonic() - 5.0) == 2.0


# --- search cache + single-provider rule + Gemini counter (N-37/N-38) -------


def _counting_search(monkeypatch, serper_result, tavily_result=None):
    """Fake Serper/Tavily behind the _PROVIDERS registry.
    _PROVIDERS holds direct references to the search
    functions, so patching the registry itself is the only
    way a test double takes effect."""
    calls = {"serper": 0, "tavily": 0}

    def _serper(query, api_key, http_post=None, http_get=None,
                timeout=None):
        calls["serper"] += 1
        return serper_result

    def _tavily(query, api_key, http_post=None, http_get=None,
                timeout=None):
        calls["tavily"] += 1
        return tavily_result if tavily_result is not None else []

    monkeypatch.setattr(search_module, "_PROVIDERS", (
        ("serper", lambda: "serper-key", _serper),
        ("tavily", lambda: "tavily-key", _tavily),
        ("exa", lambda: None, search_module.exa_search),
        ("firecrawl", lambda: None, search_module.firecrawl_search),
        ("searxng", lambda: None, search_module.searxng_search),
    ))
    search_module.reset_search_cache_for_tests()
    return calls


def test_search_cache_reuses_identical_query(monkeypatch):
    """The same query inside 10 minutes costs one provider
    call, not one per turn."""
    calls = _counting_search(
        monkeypatch, [{"title": "T", "link": "http://x"}])
    first = search_module.fallback_search("quantum computing")
    second = search_module.fallback_search("quantum computing")
    assert first["provider"] == "serper"
    assert second == first
    assert calls == {"serper": 1, "tavily": 0}


def test_search_empty_answer_does_not_escalate(monkeypatch):
    """An ordinary query costs ONE provider attempt: Serper
    answers empty (a miss, not a failure), so Tavily is never
    called for the same question."""
    calls = _counting_search(monkeypatch, [])
    out = search_module.fallback_search("quantum computing")
    assert out == {"provider": None, "results": [],
                   "failed": ["serper"]}
    assert calls == {"serper": 1, "tavily": 0}


def test_search_empty_escalation_opt_in(monkeypatch):
    """Escalation on empty is kept behind the flag for the
    caller that genuinely needs it."""
    calls = _counting_search(
        monkeypatch, [],
        tavily_result=[{"title": "T", "link": "http://x"}])
    out = search_module.fallback_search(
        "quantum computing", allow_empty_escalation=True)
    assert out["provider"] == "tavily"
    assert calls == {"serper": 1, "tavily": 1}


def test_search_error_still_escalates(monkeypatch):
    """A crashed provider is not a miss: an error still
    escalates to the next provider."""
    calls = {"serper": 0, "tavily": 0}

    def _serper(query, api_key, http_post=None, http_get=None,
                timeout=None):
        calls["serper"] += 1
        raise RuntimeError("serper down")

    def _tavily(query, api_key, http_post=None, http_get=None,
                timeout=None):
        calls["tavily"] += 1
        return [{"title": "T", "link": "http://x"}]

    monkeypatch.setattr(search_module, "_PROVIDERS", (
        ("serper", lambda: "serper-key", _serper),
        ("tavily", lambda: "tavily-key", _tavily),
        ("exa", lambda: None, search_module.exa_search),
        ("firecrawl", lambda: None, search_module.firecrawl_search),
        ("searxng", lambda: None, search_module.searxng_search),
    ))
    search_module.reset_search_cache_for_tests()
    out = search_module.fallback_search("quantum computing")
    assert out["provider"] == "tavily"
    assert calls == {"serper": 1, "tavily": 1}


class _GeminiResp:
    def raise_for_status(self):
        pass

    def json(self):
        return {"candidates": [{"content": {"parts": [
            {"text": "answer"}]},
            "groundingMetadata": {"groundingChunks": [],
                                  "webSearchQueries": []}}]}


def test_gemini_counter_prefers_fallback_at_400(monkeypatch):
    """The daily grounding count is tracked, and at 400/500
    the agent prefers the Serper/Tavily chain — the cap never
    dies mid-day invisibly again."""
    search_module.reset_gemini_grounding_counter_for_tests()
    assert search_module.gemini_grounding_count_today() == 0
    assert not search_module.gemini_grounding_should_prefer_fallback()
    for _ in range(399):
        search_module.gemini_grounded_answer(
            "q", [], "sys", "key", http_post=lambda *a, **k: _GeminiResp())
    assert search_module.gemini_grounding_count_today() == 399
    assert not search_module.gemini_grounding_should_prefer_fallback()
    search_module.gemini_grounded_answer(
        "q", [], "sys", "key", http_post=lambda *a, **k: _GeminiResp())
    assert search_module.gemini_grounding_count_today() == 400
    assert search_module.gemini_grounding_should_prefer_fallback()


def test_gemini_counter_ignores_failed_calls(monkeypatch):
    """A call that never completed spends no quota — only
    completed calls are counted."""
    search_module.reset_gemini_grounding_counter_for_tests()

    def _failing(*args, **kwargs):
        raise RuntimeError("network down")

    with pytest.raises(RuntimeError):
        search_module.gemini_grounded_answer(
            "q", [], "sys", "key", http_post=_failing)
    assert search_module.gemini_grounding_count_today() == 0


# --- legacy-mode contract (N-29) --------------------------------------------


def test_legacy_mode_contract_covers_all_nine_ids():
    """Every legacy id is in the explicit contract, resolves
    through get_mode(), and names a home among the 5 modes
    (or the notebook Studio, for audio_overview)."""
    assert set(LEGACY_MODE_CONTRACT) == LEGACY_MODE_IDS
    assert len(LEGACY_MODE_CONTRACT) == 9
    for mode_id, contract in LEGACY_MODE_CONTRACT.items():
        assert get_mode(mode_id) is not None, mode_id
        assert contract["lives_under"] in MODE_IDS | {
            "notebooks (Studio)"}, contract
        assert contract["behaviour"], contract


# --- tutor session owner binding (N-14, coordinator follow-up) --------------


def test_persist_tutor_state_passes_user_id(monkeypatch):
    """_persist_tutor_state passes the turn's verified user id
    into save_tutor_session as user_id — the row is bound to
    that user, so the 403 gate has something to check."""
    monkeypatch.setattr(agent.tutor_store, "enabled", lambda: True)
    seen = {}

    def _recording_save(session_id, state, client=None,
                        user_id=None, version=None):
        # §98 (F-05): the persist now passes the CAS version —
        # the double must accept it (a missing kwarg raises
        # TypeError inside _persist's fail-open handler, and
        # the save silently never happens).
        seen.update(session_id=session_id, state=state,
                    user_id=user_id, version=version)

    monkeypatch.setattr(agent.tutor_store, "save_tutor_session",
                        _recording_save)
    agent._persist_tutor_state("s1", {"updated_at": 123.0},
                               library_user_id="user-a")
    assert seen["user_id"] == "user-a"
    assert seen["session_id"] == "s1"
    assert seen["version"] == 1


def test_persist_tutor_state_anonymous_stays_unowned(monkeypatch):
    """An anonymous turn saves with user_id None — unowned,
    as before."""
    monkeypatch.setattr(agent.tutor_store, "enabled", lambda: True)
    seen = {}

    def _recording_save(session_id, state, client=None,
                        user_id=None, version=None):
        # §98 (F-05): the persist now passes the CAS version —
        # the double must accept it (see the test above).
        seen["user_id"] = user_id
        seen["version"] = version

    monkeypatch.setattr(agent.tutor_store, "save_tutor_session",
                        _recording_save)
    agent._persist_tutor_state("s1", {})
    assert seen["user_id"] is None
    assert seen["version"] == 1


def test_handle_message_wires_library_user_id_to_persist(
        ao_env, monkeypatch):
    """The call site: a signed-in tutor turn passes its
    verified user id into _persist_tutor_state."""
    seen = {}

    def _recording_persist(session_id, final,
                           library_user_id=None):
        seen["library_user_id"] = library_user_id

    monkeypatch.setattr(agent, "_persist_tutor_state",
                        _recording_persist)
    # The restore must succeed (row missing = ok) for the
    # persist to run at all: a fake store returning no row.
    monkeypatch.setattr(agent.tutor_store, "enabled", lambda: True)
    monkeypatch.setattr(agent.tutor_store, "get_tutor_session",
                        lambda session_id: None)
    _no_search(monkeypatch)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat("Photosynthesis makes food."))
    body = _chat("n14", "explain photosynthesis", headers=A,
                 chat_mode="tutor")
    assert body["chat_mode"] == "tutor", body
    assert seen.get("library_user_id") == "user-a", seen


# --- session-docs PDF magic (N-17) ------------------------------------------


def test_session_docs_pdf_magic_bytes():
    """A renamed non-PDF fails on its magic bytes, before pypdf."""
    with pytest.raises(ValueError) as exc:
        extract_pdf_text(b"hello, not a pdf")
    assert "%PDF-" in str(exc.value)


# --- notebook-history sharing (F-02) ----------------------------------------


def test_notebook_history_shared_with_qa_ask(ao_env, monkeypatch):
    """A notebook-scoped /agent/chat turn appends its Q/A to
    the notebook history the /qa/ask path reads — the
    follow-up that failed live ("summarise this notebook's
    source in 5 points") now sees the earlier grounded
    answer instead of "not found"."""
    _no_search(monkeypatch)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat("Photosynthesis makes food."))
    body = _chat("f02", "what is photosynthesis?", headers=A,
                 free=True,
                 scope={"type": "notebook", "notebook_id": "nb-1"})
    assert body["reply"], body
    history = qa_app._notebook_histories.get(("user-a", "nb-1"))
    assert history, history
    assert history[-1]["question"] == "what is photosynthesis?"
    assert "Photosynthesis makes food." in history[-1]["answer"]
