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
import json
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

    def fake_chat(messages, temperature=0.0, max_tokens=1024, **kwargs):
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


# --- 7. Decision 74-memory-UI: typed store --------------------------

def test_add_memory_typed_round_trip(memory_env):
    fake, sb = memory_env
    row = sb.add_memory_typed(
        "Name: Mahmoud", "profile", "name", "Mahmoud", 1.0,
        "user-a", "user-a")
    assert row["memory_type"] == "profile"
    assert row["memory_key"] == "name"
    assert row["memory_value"] == "Mahmoud"
    assert row["confidence"] == 1.0
    assert row["is_active"] is True
    listed = sb.list_memories("user-a", "user-a")
    assert len(listed) == 1
    assert listed[0]["content"] == "Name: Mahmoud"


def test_profile_key_supersedes_older_active_row(memory_env):
    fake, sb = memory_env
    sb.add_memory_typed("Name: Mahmoud", "profile", "name",
                        "Mahmoud", 1.0, "user-a", "user-a")
    sb.add_memory_typed("Name: Mahmoud M.", "profile", "name",
                        "Mahmoud M.", 1.0, "user-a", "user-a")
    listed = sb.list_memories("user-a", "user-a")
    assert len(listed) == 2
    active = [r for r in listed if r["is_active"]]
    assert len(active) == 1
    assert active[0]["content"] == "Name: Mahmoud M."
    # The superseded row is still there, inactive — history.
    assert [r for r in listed if not r["is_active"]][0]["content"] \
        == "Name: Mahmoud"


def test_typed_memories_are_per_user(memory_env):
    fake, sb = memory_env
    sb.add_memory_typed("Name: A", "profile", "name", "A", 1.0,
                        "user-a", "user-a")
    assert sb.list_memories("user-b", "user-b") == []
    with pytest.raises(Exception):
        sb.add_memory_typed("Name: A", "profile", "name", "A", 1.0,
                            "user-a", "user-b")


# --- 8. Decision 74-memory-UI: extraction engine ---------------------

def test_extract_memories_spec_example(monkeypatch):
    """The spec's own example, end to end through the stubbed
    LLM: 'أنا اسمي محمود وخريج حاسبات ومعلومات سنة 2025' →
    name + graduation_year profile facts."""
    _llm_says(monkeypatch, json.dumps({"facts": [
        {"type": "profile", "key": "name", "value": "محمود",
         "content": "الاسم: محمود", "confidence": 1.0},
        {"type": "profile", "key": "graduation_year",
         "value": "2025", "content": "سنة التخرج: 2025",
         "confidence": 0.9}]}))
    facts = memory_module.extract_memories(
        "أنا اسمي محمود وخريج حاسبات ومعلومات سنة 2025")
    assert len(facts) == 2
    assert facts[0]["memory_type"] == "profile"
    assert facts[0]["memory_key"] == "name"
    assert facts[1]["memory_key"] == "graduation_year"


def test_extract_memories_unlisted_cases(monkeypatch):
    """Unlisted inputs (not in the spec): the engine passes the
    LLM's typed facts through generically — episodic, semantic,
    multiple facts, Arabic content — and drops what is not
    usable (unknown type, missing key, a secret fact)."""
    _llm_says(monkeypatch, json.dumps({"facts": [
        {"type": "episodic", "key": "quiz_finished",
         "value": "Numrah quiz", "content": "Finished the Numrah quiz",
         "confidence": 0.9},
        {"type": "semantic", "key": "prefers_language",
         "value": "Python", "content": "Prefers Python",
         "confidence": 0.8},
        {"type": "profile", "key": "city", "value": "القاهرة",
         "content": "المدينة: القاهرة", "confidence": 0.95},
        {"type": "mystery", "key": "x", "value": "y",
         "content": "Unknown type"},
        {"type": "profile", "key": "", "value": "z",
         "content": "No key"},
        {"type": "profile", "key": "api_key", "value": "gsk_abc",
         "content": "API key: gsk_abc"}]}))
    facts = memory_module.extract_memories(
        "I finished the Numrah quiz, I prefer Python, I live in Cairo")
    assert [f["memory_key"] for f in facts] == [
        "quiz_finished", "prefers_language", "city"]
    assert facts[2]["memory_value"] == "القاهرة"


def test_extract_memories_ignores_greetings_and_questions(monkeypatch):
    _llm_says(monkeypatch, json.dumps({"facts": []}))
    assert memory_module.extract_memories("hello") == []
    assert memory_module.extract_memories("what is 2+2?") == []
    assert memory_module.extract_memories("") == []


def test_extract_memories_never_calls_llm_for_secrets(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("LLM must not be called for a secret")

    monkeypatch.setattr("problem1_rag.memory.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem1_rag.memory.llm.chat", boom)
    assert memory_module.extract_memories(
        "my password is hunter2") == []
    assert memory_module.extract_memories(
        "remember my api key gsk_abcdef") == []


def test_extract_memories_no_llm_or_bad_json(monkeypatch):
    monkeypatch.setattr("problem1_rag.memory.llm.available",
                        lambda: False)
    assert memory_module.extract_memories(
        "my name is Mahmoud") == []
    _llm_says(monkeypatch, "not json at all")
    assert memory_module.extract_memories(
        "my name is Mahmoud") == []


def test_extract_endpoint_saves_typed_facts(memory_env, monkeypatch):
    fake, sb = memory_env
    _llm_says(monkeypatch, json.dumps({"facts": [
        {"type": "profile", "key": "name", "value": "Mahmoud",
         "content": "Name: Mahmoud", "confidence": 1.0},
        {"type": "episodic", "key": "project_started",
         "value": "DocuMind", "content": "Started DocuMind",
         "confidence": 0.8}]}))
    r = client.post("/memory/extract", headers=A,
                    json={"text": "my name is Mahmoud, I started DocuMind"})
    assert r.status_code == 200, r.text
    assert r.json()["extracted"] == 2
    listed = client.get("/memory", headers=A).json()["memories"]
    assert len(listed) == 2
    assert {m["memory_type"] for m in listed} == {"profile", "episodic"}
    # B sees nothing.
    assert client.get("/memory", headers=B).json() == {"memories": []}


def test_extract_endpoint_disabled_and_secret(memory_env, monkeypatch):
    fake, sb = memory_env
    _llm_says(monkeypatch, json.dumps({"facts": [
        {"type": "profile", "key": "name", "value": "Mahmoud",
         "content": "Name: Mahmoud", "confidence": 1.0}]}))
    client.post("/memory/settings", headers=A, json={"enabled": False})
    r = client.post("/memory/extract", headers=A,
                    json={"text": "my name is Mahmoud"})
    assert r.json() == {"extracted": 0, "disabled": True}
    assert client.get("/memory", headers=A).json() == {"memories": []}
    client.post("/memory/settings", headers=A, json={"enabled": True})
    r = client.post("/memory/extract", headers=A,
                    json={"text": "my password is hunter2"})
    assert r.json()["extracted"] == 0
    assert r.json()["reason"] == "secret"


def test_extract_endpoint_anonymous_is_503(anon_env):
    r = client.post("/memory/extract", headers=A,
                    json={"text": "my name is Mahmoud"})
    assert r.status_code == 503, r.text


# --- 9. Decision 74-memory-UI: settings -----------------------------

def test_settings_default_on_and_persists(memory_env):
    fake, sb = memory_env
    r = client.get("/memory/settings", headers=A)
    assert r.json() == {"enabled": True}
    r = client.post("/memory/settings", headers=A,
                    json={"enabled": False})
    assert r.json() == {"enabled": False}
    assert client.get("/memory/settings", headers=A).json() == {
        "enabled": False}
    # Per user: B is still on.
    assert client.get("/memory/settings", headers=B).json() == {
        "enabled": True}


def test_save_refuses_when_disabled(memory_env, monkeypatch):
    fake, sb = memory_env
    _llm_says(monkeypatch, "The user likes green tea.")
    client.post("/memory/settings", headers=A, json={"enabled": False})
    r = client.post("/memory", headers=A,
                    json={"text": "remember I like green tea"})
    assert r.json() == {"saved": False, "reason": "disabled"}
    assert client.get("/memory", headers=A).json() == {"memories": []}


# --- 10. Decision 74-memory-UI: profile fields -----------------------

def test_profile_save_and_readback(memory_env):
    fake, sb = memory_env
    r = client.post("/memory/profile", headers=A, json={
        "preferred_name": "Mahmoud",
        "profession": "AI Engineer",
        "about": "Building DocuMind"})
    assert r.status_code == 200, r.text
    assert r.json()["saved"] is True
    assert r.json()["profile"] == {
        "preferred_name": "Mahmoud",
        "profession": "AI Engineer",
        "about": "Building DocuMind"}
    listed = client.get("/memory", headers=A).json()["memories"]
    assert len(listed) == 3
    assert all(m["memory_type"] == "profile" for m in listed)
    # B cannot see A's profile.
    assert client.get("/memory", headers=B).json() == {"memories": []}


def test_profile_upsert_replaces_and_clear_deletes(memory_env):
    fake, sb = memory_env
    client.post("/memory/profile", headers=A,
                json={"preferred_name": "Mahmoud"})
    r = client.post("/memory/profile", headers=A,
                    json={"preferred_name": "Mahmoud M."})
    assert r.json()["profile"]["preferred_name"] == "Mahmoud M."
    listed = client.get("/memory", headers=A).json()["memories"]
    assert len(listed) == 1  # one active name, never two
    r = client.post("/memory/profile", headers=A,
                    json={"preferred_name": ""})
    assert r.json()["profile"]["preferred_name"] == ""
    assert client.get("/memory", headers=A).json() == {"memories": []}


def test_profile_refuses_secret_and_disabled(memory_env):
    fake, sb = memory_env
    r = client.post("/memory/profile", headers=A,
                    json={"about": "my password is hunter2"})
    assert r.json() == {"saved": False, "reason": "secret"}
    assert client.get("/memory", headers=A).json() == {"memories": []}
    client.post("/memory/settings", headers=A, json={"enabled": False})
    r = client.post("/memory/profile", headers=A,
                    json={"preferred_name": "Mahmoud"})
    assert r.json() == {"saved": False, "reason": "disabled"}


# --- 11. Decision 74-memory-UI: summary ------------------------------

def test_summary_template_sections_come_from_memories(memory_env):
    fake, sb = memory_env
    sb.add_memory_typed("Name: Mahmoud", "profile", "name",
                        "Mahmoud", 1.0, "user-a", "user-a")
    sb.add_memory_typed("Finished the Numrah quiz", "episodic",
                        "quiz_finished", "Numrah quiz", 0.9,
                        "user-a", "user-a")
    sb.add_memory_typed("Prefers Python", "semantic",
                        "prefers_language", "Python", 0.8,
                        "user-a", "user-a")
    r = client.get("/memory/summary?lang=en", headers=A)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["empty"] is False
    assert body["generated"] == "template"
    titles = [s["title"] for s in body["sections"]]
    assert titles == ["Overview", "Events & experiences",
                      "Knowledge & preferences"]
    assert "Mahmoud" in body["sections"][0]["text"]
    assert "Numrah" in body["sections"][1]["text"]
    assert "Python" in body["sections"][2]["text"]
    assert body["updated_at"] is not None
    # B gets an empty summary, never A's facts.
    other = client.get("/memory/summary?lang=en", headers=B).json()
    assert other == {"sections": [], "updated_at": None, "empty": True,
                     "generated": "template"}


def test_summary_empty_is_honest(memory_env):
    fake, sb = memory_env
    r = client.get("/memory/summary?lang=ar", headers=A)
    assert r.json() == {"sections": [], "updated_at": None,
                        "empty": True, "generated": "template"}


def test_summary_llm_path_when_available(memory_env, monkeypatch):
    fake, sb = memory_env
    sb.add_memory_typed("Name: Mahmoud", "profile", "name",
                        "Mahmoud", 1.0, "user-a", "user-a")
    _llm_says(monkeypatch, json.dumps({"sections": [
        {"title": "Overview",
         "text": "The user is Mahmoud."}]}))
    r = client.get("/memory/summary?lang=en", headers=A)
    body = r.json()
    assert body["generated"] == "llm"
    assert body["sections"] == [
        {"title": "Overview", "text": "The user is Mahmoud."}]


def test_summary_llm_fallback_on_bad_reply(memory_env, monkeypatch):
    fake, sb = memory_env
    sb.add_memory_typed("Name: Mahmoud", "profile", "name",
                        "Mahmoud", 1.0, "user-a", "user-a")
    _llm_says(monkeypatch, "not json")
    r = client.get("/memory/summary?lang=en", headers=A)
    body = r.json()
    assert body["generated"] == "template"
    assert body["sections"][0]["title"] == "Overview"


def test_summary_llm_empty_sections_fall_back_to_template(
        memory_env, monkeypatch):
    # Fix round 4 (live, 2026-12-06): the memory was saved (the
    # row existed in user_memories, is_active=true) yet the
    # Memory screen showed "nothing saved yet" — the summary LLM
    # composed zero sections and the endpoint returned that empty
    # list as a success ("generated": "llm"), which the screen
    # renders as the empty state. An empty composition for
    # non-empty memory is a failure, so it falls back to the
    # template, which always renders the stored facts.
    fake, sb = memory_env
    sb.add_memory_typed("Name: Mahmoud", "profile", "name",
                        "Mahmoud", 1.0, "user-a", "user-a")
    _llm_says(monkeypatch, json.dumps({"sections": []}))
    r = client.get("/memory/summary?lang=en", headers=A)
    body = r.json()
    assert body["generated"] == "template"
    assert body["empty"] is False
    assert body["sections"][0]["title"] == "Overview"
    assert "Mahmoud" in body["sections"][0]["text"]


def test_summary_llm_empty_filtered_sections_fall_back(
        memory_env, monkeypatch):
    # Same fallback when the model returns sections that all
    # filter out (no title or no text).
    fake, sb = memory_env
    sb.add_memory_typed("Name: Mahmoud", "profile", "name",
                        "Mahmoud", 1.0, "user-a", "user-a")
    _llm_says(monkeypatch, json.dumps({"sections": [
        {"title": "", "text": "The user is Mahmoud."},
        {"title": "Overview", "text": ""}]}))
    r = client.get("/memory/summary?lang=en", headers=A)
    body = r.json()
    assert body["generated"] == "template"
    assert body["sections"][0]["title"] == "Overview"
    assert "Mahmoud" in body["sections"][0]["text"]


def test_live_sequence_save_then_list_and_summary(
        memory_env, monkeypatch):
    # The exact live sequence of fix round 4: the toggle was off,
    # then flipped on; the chat saved "تذكر أن اسمي محمود"; the
    # Memory screen then has to LIST the fact and SUMMARIZE it
    # (the summary LLM returning nothing must not blank it).
    fake, sb = memory_env
    client.post("/memory/settings", headers=A, json={"enabled": False})
    client.post("/memory/settings", headers=A, json={"enabled": True})
    _llm_says(monkeypatch, "اسم المستخدم هو محمود.")
    r = client.post("/memory", headers=A,
                    json={"text": "تذكر أن اسمي محمود"})
    assert r.json()["saved"] is True, r.json()
    listed = client.get("/memory", headers=A).json()["memories"]
    assert len(listed) == 1
    assert listed[0]["content"] == "اسم المستخدم هو محمود."
    assert listed[0]["is_active"] is True
    _llm_says(monkeypatch, json.dumps({"sections": []}))
    body = client.get("/memory/summary?lang=ar", headers=A).json()
    assert body["empty"] is False
    assert body["sections"], body
    assert "محمود" in body["sections"][0]["text"]


def test_summary_llm_empty_dict_sections_fall_back(
        memory_env, monkeypatch):
    # Same fallback when the model returns sections that are
    # empty objects or stray strings — the composition carries
    # no renderable content, so the template renders the facts.
    fake, sb = memory_env
    sb.add_memory_typed("Name: Mahmoud", "profile", "name",
                        "Mahmoud", 1.0, "user-a", "user-a")
    _llm_says(monkeypatch, json.dumps({"sections": [
        {}, {"title": "", "text": ""}, "a stray string"]}))
    r = client.get("/memory/summary?lang=en", headers=A)
    body = r.json()
    assert body["generated"] == "template"
    assert body["sections"][0]["title"] == "Overview"
    assert "Mahmoud" in body["sections"][0]["text"]


def test_live_sequence_save_list_summary_legacy_table(
        memory_env, monkeypatch):
    # Fix round 5 (live, 2026-12-06): the Memory screen stayed
    # empty on c97bc64 even though the chat save succeeded and
    # the row existed in user_memories. The live table predates
    # the 74-memory-UI migration: its typed columns were never
    # added (the migration run's §4 failed with 42P13 and the
    # columns were never verified), so the typed SELECT in
    # list_memories 42703s — and both the list and the summary
    # endpoints turn that into a 502 the UI renders as "nothing
    # saved yet". With the legacy table the same live sequence
    # must still list the fact and summarize it from the
    # template.
    fake, sb = memory_env
    fake.legacy_memories = True
    _llm_says(monkeypatch, "اسم المستخدم هو محمود.")
    r = client.post("/memory", headers=A,
                    json={"text": "تذكر أن اسمي محمود"})
    assert r.json()["saved"] is True, r.json()
    listed = client.get("/memory", headers=A)
    assert listed.status_code == 200, listed.text
    assert len(listed.json()["memories"]) == 1
    assert listed.json()["memories"][0]["content"] == \
        "اسم المستخدم هو محمود."
    summary = client.get("/memory/summary?lang=en", headers=A)
    assert summary.status_code == 200, summary.text
    body = summary.json()
    assert body["empty"] is False
    assert body["generated"] == "template"
    assert "محمود" in body["sections"][0]["text"]
