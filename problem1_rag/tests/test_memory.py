"""Decision 74 tests — per-user memory.

All tests use the in-memory FakeSupabase from
test_supabase_store.py (extended there with user_memories):
no network, no real project. A Bearer token IS the fake user
id — "user-a" / "user-b" are two different users. The LLM
extraction call is monkeypatched (no key needed).

Honest limit (design): true RLS enforcement can only be
proven against the live project — the fake enforces the same
owner checks in Python as a test-double of the policies, and
the live checklist does the two-real-users check.
"""
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import app as qa_app
from problem1_rag import memory as memory_module
from problem1_rag.memory import _looks_like_secret
from problem1_rag.tests.test_supabase_store import (
    FakeSupabase, _store_with_fake)

app = FastAPI()
app.include_router(qa_app.router)
app.include_router(memory_module.router)
client = TestClient(app)

A = {"Authorization": "Bearer user-a"}
B = {"Authorization": "Bearer user-b"}
SIGN_IN_DETAIL = "Sign in to use your account."


@pytest.fixture
def memory_env(monkeypatch):
    """Fake Supabase + auth ENABLED (env vars set), wired into
    the app and the memory router."""
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.setattr("problem1_rag.memory._sb", sb)
    monkeypatch.setenv("SUPABASE_URL", "https://fake.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "test-anon-key")
    auth_client = httpx.Client(
        transport=httpx.MockTransport(fake.handler),
        base_url="https://fake.supabase.co")
    monkeypatch.setattr("problem1_rag.auth._client", auth_client)
    monkeypatch.setattr("problem1_rag.auth._cache", {})
    qa_app.store.clear()
    qa_app._history.clear()
    qa_app._loaded_files.clear()
    qa_app.stores.clear()
    qa_app._histories.clear()
    qa_app._loaded_files_by_user.clear()
    yield fake, sb
    qa_app.store.clear()
    qa_app._history.clear()
    qa_app._loaded_files.clear()
    qa_app.stores.clear()
    qa_app._histories.clear()
    qa_app._loaded_files_by_user.clear()


@pytest.fixture
def anon_env(monkeypatch):
    """Fake Supabase wired in, auth DISABLED (no env vars)."""
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.setattr("problem1_rag.memory._sb", sb)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    yield fake, sb


def _llm_says(monkeypatch, reply):
    """Stub the extraction LLM: available, returns `reply`."""
    calls = []

    def fake_chat(messages, temperature=0.0, max_tokens=1024):
        calls.append(messages)
        return reply

    monkeypatch.setattr("problem1_rag.memory.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem1_rag.memory.llm.chat", fake_chat)
    return calls


# --- 1. Secret guard -----------------------------------------------


def test_looks_like_secret():
    assert _looks_like_secret("my password is hunter2")
    assert _looks_like_secret("remember my API key")
    assert _looks_like_secret("كلمة المرور هي 123456")
    assert _looks_like_secret("nvapi-abcdef123456")
    assert _looks_like_secret("gsk_abcdef123456")
    assert _looks_like_secret("AIzaSyD1234567890abcdefghij")
    assert _looks_like_secret("here is a " + "a" * 40 + " token")
    assert not _looks_like_secret("I like green tea")
    assert not _looks_like_secret("my name is Mahmoud")
    assert not _looks_like_secret("remember that I live in Cairo")
    assert not _looks_like_secret("")


# --- 2. Store round-trip --------------------------------------------


def test_add_list_delete_round_trip(memory_env):
    fake, sb = memory_env
    row = sb.add_memory("The user likes green tea.",
                        "user-a", "user-a")
    assert row["content"] == "The user likes green tea."
    assert row["id"].startswith("mem-")
    rows = sb.list_memories("user-a", "user-a")
    assert len(rows) == 1
    assert rows[0]["content"] == "The user likes green tea."
    deleted = sb.delete_memory(row["id"], "user-a", "user-a")
    assert deleted is not None and deleted["id"] == row["id"]
    assert sb.list_memories("user-a", "user-a") == []


def test_memories_are_scoped_per_user(memory_env):
    fake, sb = memory_env
    a = sb.add_memory("A fact.", "user-a", "user-a")
    b = sb.add_memory("B fact.", "user-b", "user-b")
    assert [r["content"] for r in
            sb.list_memories("user-a", "user-a")] == ["A fact."]
    assert [r["content"] for r in
            sb.list_memories("user-b", "user-b")] == ["B fact."]
    # B deleting A's fact returns None and leaves it intact.
    assert sb.delete_memory(a["id"], "user-b", "user-b") is None
    assert len(sb.list_memories("user-a", "user-a")) == 1
    # A token for another user than p_user_id is a 403.
    with pytest.raises(Exception) as exc:
        sb.delete_memory(b["id"], "user-a", "user-b")
    assert exc.value.status_code == 403
    with pytest.raises(Exception) as exc:
        sb.add_memory("X.", "user-a", "user-b")
    assert exc.value.status_code == 403


def test_add_memory_enforces_the_100_fact_cap(memory_env):
    fake, sb = memory_env
    for i in range(100):
        sb.add_memory(f"Fact {i}.", "user-a", "user-a")
    with pytest.raises(Exception) as exc:
        sb.add_memory("Fact 100.", "user-a", "user-a")
    assert exc.value.status_code == 500
    assert "memory limit" in str(exc.value)
    assert len(sb.list_memories("user-a", "user-a")) == 100


# --- 3. Endpoints: auth ----------------------------------------------


def test_anonymous_and_bad_tokens_get_401(memory_env):
    fake, _sb = memory_env
    for headers, label in (({}, "no token"),
                           ({"Authorization": "Bearer bad-token"},
                            "garbage token")):
        r = client.get("/memory", headers=headers)
        assert r.status_code == 401, (label, r.text)
        assert r.json()["detail"] == SIGN_IN_DETAIL, (label, r.text)
        r = client.post("/memory", headers=headers,
                        json={"text": "remember I like tea"})
        assert r.status_code == 401, (label, r.text)
        r = client.delete("/memory/mem-0001", headers=headers)
        assert r.status_code == 401, (label, r.text)


def test_unconfigured_get_is_empty_and_writes_are_503(anon_env):
    fake, _sb = anon_env
    r = client.get("/memory")
    assert r.status_code == 200, r.text
    assert r.json() == {"memories": []}
    r = client.post("/memory", json={"text": "remember I like tea"})
    assert r.status_code == 503, r.text
    r = client.delete("/memory/mem-0001")
    assert r.status_code == 503, r.text


# --- 4. Endpoints: save flow ------------------------------------------


def test_post_extracts_and_saves_one_fact(memory_env, monkeypatch):
    fake, sb = memory_env
    calls = _llm_says(monkeypatch, "The user likes green tea.")
    r = client.post("/memory", headers=A,
                    json={"text": "remember I like green tea"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["saved"] is True
    assert body["content"] == "The user likes green tea."
    assert body["id"].startswith("mem-")
    # Exactly one constrained LLM call, with the raw message.
    assert len(calls) == 1
    assert calls[0][1]["content"] == "remember I like green tea"
    # The fact is listed.
    listed = client.get("/memory", headers=A).json()["memories"]
    assert [m["content"] for m in listed] == [
        "The user likes green tea."]
    assert client.get("/memory", headers=B).json() == {"memories": []}


def test_post_secret_never_reaches_the_llm_or_the_store(
        memory_env, monkeypatch):
    fake, sb = memory_env
    calls = _llm_says(monkeypatch, "SHOULD NOT BE CALLED")
    r = client.post("/memory", headers=A,
                    json={"text": "remember my password is hunter2"})
    assert r.status_code == 200, r.text
    assert r.json() == {"saved": False, "reason": "secret"}
    assert calls == []  # the LLM was never consulted
    assert sb.list_memories("user-a", "user-a") == []


def test_post_model_rephrasing_a_secret_is_refused_too(
        memory_env, monkeypatch):
    """Layer 2: the model answers with a fact instead of EMPTY
    and the fact itself trips the guard — still not saved."""
    fake, sb = memory_env
    _llm_says(monkeypatch, "The user's password is hunter2.")
    r = client.post("/memory", headers=A,
                    json={"text": "remember my login details"})
    assert r.status_code == 200, r.text
    assert r.json() == {"saved": False, "reason": "secret"}
    assert sb.list_memories("user-a", "user-a") == []


def test_post_empty_extraction_is_nothing_not_an_error(
        memory_env, monkeypatch):
    fake, sb = memory_env
    _llm_says(monkeypatch, "EMPTY")
    r = client.post("/memory", headers=A,
                    json={"text": "remember stuff"})
    assert r.status_code == 200, r.text
    assert r.json() == {"saved": False, "reason": "nothing"}
    assert sb.list_memories("user-a", "user-a") == []


def test_post_without_llm_is_503(memory_env, monkeypatch):
    fake, sb = memory_env
    monkeypatch.setattr("problem1_rag.memory.llm.available",
                        lambda: False)
    r = client.post("/memory", headers=A,
                    json={"text": "remember I like tea"})
    assert r.status_code == 503, r.text
    assert sb.list_memories("user-a", "user-a") == []


def test_post_empty_text_is_400(memory_env, monkeypatch):
    fake, sb = memory_env
    _llm_says(monkeypatch, "X.")
    r = client.post("/memory", headers=A, json={"text": "   "})
    assert r.status_code == 400, r.text


def test_post_at_the_cap_is_400(memory_env, monkeypatch):
    fake, sb = memory_env
    for i in range(100):
        sb.add_memory(f"Fact {i}.", "user-a", "user-a")
    _llm_says(monkeypatch, "One more fact.")
    r = client.post("/memory", headers=A,
                    json={"text": "remember one more thing"})
    assert r.status_code == 400, r.text
    assert "100" in r.json()["detail"]


# --- 5. Endpoints: delete ---------------------------------------------


def test_delete_flow_and_cross_user_404(memory_env, monkeypatch):
    fake, sb = memory_env
    _llm_says(monkeypatch, "The user likes green tea.")
    r = client.post("/memory", headers=A,
                    json={"text": "remember I like green tea"})
    mem_id = r.json()["id"]
    # B cannot delete A's fact: 404, and it is still there.
    r = client.delete(f"/memory/{mem_id}", headers=B)
    assert r.status_code == 404, r.text
    assert len(client.get("/memory", headers=A)
               .json()["memories"]) == 1
    # A deletes it; a second delete is a 404.
    r = client.delete(f"/memory/{mem_id}", headers=A)
    assert r.status_code == 200, r.text
    assert client.get("/memory", headers=A).json() == {"memories": []}
    r = client.delete(f"/memory/{mem_id}", headers=A)
    assert r.status_code == 404, r.text


# --- 6. Supabase down ---------------------------------------------------


def test_supabase_down_is_502(memory_env, monkeypatch):
    fake, sb = memory_env
    _llm_says(monkeypatch, "The user likes green tea.")
    fake.fail = True
    r = client.get("/memory", headers=A)
    assert r.status_code == 502, r.text
    r = client.post("/memory", headers=A,
                    json={"text": "remember I like tea"})
    assert r.status_code == 502, r.text
    r = client.delete("/memory/mem-0001", headers=A)
    assert r.status_code == 502, r.text
