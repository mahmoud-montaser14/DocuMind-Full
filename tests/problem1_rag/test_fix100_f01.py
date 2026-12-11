"""§100 F-01 — Documents mode + source بحث + library-meta question.

Root cause (traced function by function, not patched over):
the browser NEVER sends the Supabase Bearer token to /agent/chat.
Both places that attach it — api()'s isAuthed check and
fetchWithAuth — gate on ^/(qa|chat|memory|notebooks|quota)(/|$),
and /agent/chat starts with /agent, so it never matches. The turn
therefore always arrives anonymous (library_user_id None), and
_library_meta_reply returns None at its first check. The wire
mode is "free" too — routeText sends Documents+بحث with
toolMode "free", so askAgentChat posts mode/chat_mode "free" and
the _node_free documents early-return never fires either. With
both guards gone, search_wins runs the web-search branch: 5 web
sources, 0 library citations, and the model answers "no direct
access to your files". The SAME question with source المستندات
works because routeDocuments calls /qa/ask, which DOES match the
regex, so the token arrives, require_library_user verifies it,
and the meta answer fires. The §97/§98 tests never caught this:
they pass headers=A explicitly to TestClient — the header the
real browser never sends.

The client fix this needs (web/index.html, NOT this round's
server files): add "agent" to both regexes so /agent/chat
carries the Bearer token like /qa/* does, then live-verify the
exact question on the phone. Until then no server change can
answer a signed-in meta question on this path — without the
token the server cannot know whose library to read.

What these tests pin (the server side, post-fix shape): the
turn as the FIXED browser sends it — header present, wire mode
"free", force_search True, no scope, no context — against a
search chain returning 5 live-shaped web results and a library
that lives ONLY in Supabase (cold, empty in-memory store). The
meta answer must pre-empt the search entirely: no search
provider is ever called, and the reply carries real titles +
library citations. The two shapes covered are the cold
instance after a successful sync, and the cold instance after
a failed sync (the §98 live Supabase fallback) — the second
is what no earlier test exercised end to end through
/agent/chat.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import app as qa_app
from problem1_rag.auth import Principal
from tests.problem1_rag.test_audio_overview import (
    A, _clear_state, ao_env)
from tests.problem1_rag.test_supabase_store import FakeSupabase  # noqa: F401
from problem3_agent import agent
from problem3_agent import free_router as free_router_module
from problem3_agent.app import router as agent_router

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)

# The fake GoTrue answers {"id": <token>} for the test Bearer
# token, so the fake user id IS the token in headers A — derived
# here, never hardcoded.
USER_ID = A["Authorization"][len("Bearer "):]

META_QUESTION = "لخّص لي باختصار ما الموجود في مستنداتي"
TOPIC_QUESTION = "لخص لي الكسور من مستنداتي"
# The live answer, word for word: what the model says when the
# meta question falls through to the web-search branch.
LIVE_REFUSAL = "لا أملك وصولاً مباشراً إلى ملفاتك"

LEAVE_TEXT = ("Annual leave is 21 days per year. The maximum annual "
              "leave that can be carried over is 7 days; the rest is "
              "forfeited.")
AI_EDU_TEXT = ("AI in education personalises learning for every "
               "student, adapting the pace to each learner.")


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


def _seed_fake_library(fake):
    """Two documents + opening chunks straight into the fake
    Supabase tables — the in-memory store stays cold and empty,
    exactly like a fresh Vercel instance that has never synced."""
    for doc_id, text in (("leave-policy.txt", LEAVE_TEXT),
                         ("ai-education.txt", AI_EDU_TEXT)):
        fake.documents[(USER_ID, doc_id)] = {
            "user_id": USER_ID, "doc_id": doc_id,
            "saved_name": f"00000000_{doc_id}",
            "original_name": doc_id, "mime": "text/plain",
            "size_bytes": len(text), "chunk_count": 1,
            "created_at": "2026-12-05T00:00:00+00:00",
            "updated_at": "2026-12-05T00:00:01+00:00",
            "deleted_at": None}
        fake.chunks[(USER_ID, f"{doc_id}#c0")] = {
            "user_id": USER_ID, "chunk_id": f"{doc_id}#c0",
            "doc_id": doc_id, "chunk_index": 0, "text": text}


def _live_search(monkeypatch):
    """The live-shaped search chain: Gemini grounding off, the
    fallback chain returning 5 content-rich web results. The
    calls are recorded — the meta path must never make one —
    and the model answers with the live refusal text, so any
    fall-through reproduces the live symptom verbatim instead
    of passing by accident."""
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.guard_score",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)

    def _fallback(query, **kwargs):
        calls.append(query)
        return {"provider": "tavily", "failed": [],
                "results": [
                    {"title": f"Web result {i}",
                     "link": f"https://example.com/{i}",
                     "snippet": f"Snippet {i} about documents.",
                     "content": f"Full page text {i} about "
                                "document management in general."}
                    for i in range(1, 6)]}

    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _fallback)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda *args, **kwargs: LIVE_REFUSAL + "، أرسل لي مستنداتك.")
    return calls


def _chat(session_id, message, headers=None, **kwargs):
    """The exact wire body the (fixed) browser sends for
    Documents mode + source بحث: wire mode "free" (toolMode
    "free"), force_search, no scope, no context, no
    use_documents."""
    body = {"session_id": session_id, "message": message,
            "mode": "free", "chat_mode": "free",
            "force_search": True}
    body.update(kwargs)
    r = client.post("/agent/chat", json=body, headers=headers or {})
    assert r.status_code == 200, r.text
    return r.json()


def test_search_source_meta_question_answered_from_supabase_fallback(
        ao_env, monkeypatch):
    """Cold instance, sync FAILED fail-open: the in-memory store
    is empty, the library lives only in Supabase. The §98 live
    fallback must answer the meta question from there — the
    search chain must never run and the reply must carry real
    titles + library citations, not the live refusal."""
    fake, _sb = ao_env
    _seed_fake_library(fake)
    assert qa_app._store_for(
        Principal(user_id=USER_ID, token=USER_ID)).documents() == []
    # The sync outage itself: fail-open, so the turn continues
    # on the (empty) memory and the fallback is the only rescue.
    monkeypatch.setattr("problem1_rag.app._sync_supabase",
                        lambda user: False)
    # Production Vercel has Supabase enabled; the bare test
    # singleton does not — the gate is the production value.
    monkeypatch.setattr(
        "problem1_rag.supabase_store.supabase.enabled",
        lambda: True)
    search_calls = _live_search(monkeypatch)
    body = _chat("f01-fallback", META_QUESTION, headers=A)
    free_chat = body["data"]["free_chat"]
    assert free_chat["mode"] == "library-meta", body
    assert "leave-policy.txt" in body["reply"], body
    assert "ai-education.txt" in body["reply"], body
    assert LIVE_REFUSAL not in body["reply"], body
    assert free_chat["citations"], body
    assert body["grounding"]["grounded"] is True, body
    assert body["grounding"]["source"] == "library", body
    assert search_calls == [], search_calls


def test_search_source_meta_question_answered_after_sync(
        ao_env, monkeypatch):
    """Cold instance, sync SUCCEEDS: the watermark pull fills
    the in-memory store from the fake Supabase, and the meta
    question is answered from memory — again with no search
    provider call and library citations in the reply."""
    fake, _sb = ao_env
    _seed_fake_library(fake)
    assert qa_app._store_for(
        Principal(user_id=USER_ID, token=USER_ID)).documents() == []
    search_calls = _live_search(monkeypatch)
    body = _chat("f01-sync", META_QUESTION, headers=A)
    free_chat = body["data"]["free_chat"]
    assert free_chat["mode"] == "library-meta", body
    assert "leave-policy.txt" in body["reply"], body
    assert "ai-education.txt" in body["reply"], body
    assert LIVE_REFUSAL not in body["reply"], body
    assert free_chat["citations"], body
    assert body["grounding"]["grounded"] is True, body
    assert body["grounding"]["source"] == "library", body
    assert search_calls == [], search_calls


def test_search_source_topic_question_still_searches(
        ao_env, monkeypatch):
    """The guardrail in the other direction: a TOPIC question
    that merely mentions the documents ("summarise fractions
    from my documents") is NOT meta — it must still run the
    search chain and must never steal the inventory answer,
    even with a library present."""
    fake, _sb = ao_env
    _seed_fake_library(fake)
    search_calls = _live_search(monkeypatch)
    body = _chat("f01-topic", TOPIC_QUESTION, headers=A)
    free_chat = body["data"]["free_chat"]
    assert free_chat.get("mode") != "library-meta", body
    assert search_calls, "the topic question must still search"
    search = free_chat.get("search") or {}
    assert search.get("used") is True, body
    assert len(search.get("sources") or []) == 5, body
    assert "leave-policy.txt" not in body["reply"], body
