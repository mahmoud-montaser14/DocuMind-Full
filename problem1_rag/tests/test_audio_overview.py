"""Decision 76 tests — Audio Overview.

All tests use the in-memory FakeSupabase from
test_supabase_store.py: no network, no real project. A Bearer
token IS the fake user id — "user-a" / "user-b" are two different
users. The LLM is stubbed (no key, no network); the one
real-LLM property — the script is grounded only in the
notebook's documents — is pinned by asserting on the stubbed
prompt: the notebook's chunk text is in it, and the system
prompt forbids facts beyond the documents.

The synthesis service is remote, so the tests stub it
too: _synthesize_gtts is monkeypatched to return fixed
bytes or to raise, and the bounded-wait behaviour is
pinned by a test that makes the thread hang (patched to
sleep past the timeout) and asserts the endpoint still
answers with audio_available=false instead of hanging.
No test calls the real gTTS network — a live network
check for the synthesis service is still owed (the VM
could not reach it in the time allowed).

Honest limit (same as decision 70): true RLS enforcement can
only be proven against the live project — the fake enforces
the same owner checks in Python as a test-double of the
policies.
"""
import base64
import sys
import time
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import app as qa_app
from problem1_rag import audio_overview as ao
from problem1_rag import notebooks as nb
from problem1_rag.tests.test_supabase_store import (
    FakeSupabase, _store_with_fake)

# Same pattern as test_flashcards.py: a minimal app with just
# the routers under test.
app = FastAPI()
app.include_router(qa_app.router)
app.include_router(nb.router)
app.include_router(ao.router)
client = TestClient(app)

LEAVE_TEXT = ("Annual leave is 21 days per year. The maximum annual "
              "leave that can be carried over is 7 days; the rest is "
              "forfeited.")
AR_TEXT = ("الإجازة السنوية 21 يومًا في السنة. الحد الأقصى لترحيل "
           "الإجازة 7 أيام، والباقي يُفقد.")

A = {"Authorization": "Bearer user-a"}
B = {"Authorization": "Bearer user-b"}

SCRIPT_EN = ("Welcome to your overview. Annual leave is 21 days per "
             "year, and at most 7 days can be carried over.")
SCRIPT_AR = ("مرحبًا بك في هذا العرض. الإجازة السنوية 21 يومًا في "
             "السنة، ويمكن ترحيل 7 أيام كحد أقصى.")


def _clear_state():
    qa_app.store.clear()
    qa_app._history.clear()
    qa_app._loaded_files.clear()
    qa_app.stores.clear()
    qa_app._histories.clear()
    qa_app._notebook_histories.clear()
    qa_app._loaded_files_by_user.clear()


@pytest.fixture
def ao_env(monkeypatch):
    """Fake Supabase + auth ENABLED, wired into app, notebooks
    and audio_overview — the same wiring as test_notebooks.py's
    nb_env."""
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.setattr("problem1_rag.notebooks._sb", sb)
    monkeypatch.setenv("SUPABASE_URL", "https://fake.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "test-anon-key")
    auth_client = httpx.Client(
        transport=httpx.MockTransport(fake.handler),
        base_url="https://fake.supabase.co")
    monkeypatch.setattr("problem1_rag.auth._client", auth_client)
    monkeypatch.setattr("problem1_rag.auth._cache", {})
    _clear_state()
    yield fake, sb
    _clear_state()


@pytest.fixture
def anon_env(monkeypatch):
    """Fake Supabase wired in, auth DISABLED (no env vars)."""
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.setattr("problem1_rag.notebooks._sb", sb)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    auth_client = httpx.Client(
        transport=httpx.MockTransport(fake.handler),
        base_url="https://fake.supabase.co")
    monkeypatch.setattr("problem1_rag.auth._client", auth_client)
    monkeypatch.setattr("problem1_rag.auth._cache", {})
    _clear_state()
    yield fake, sb
    _clear_state()


@pytest.fixture
def llm_env(ao_env, monkeypatch):
    """ao_env + a fake LLM that records its prompts and
    returns a fixed spoken script."""
    fake, sb = ao_env
    calls = []

    def fake_chat(messages, **kwargs):
        calls.append((messages, kwargs))
        return SCRIPT_EN

    monkeypatch.setattr(ao.llm, "available", lambda: True)
    monkeypatch.setattr(ao.llm, "chat", fake_chat)
    yield fake, sb, calls


def _upload(headers, filename="notes.txt", text=LEAVE_TEXT):
    return client.post("/qa/upload", files=[
        ("files", (filename, text.encode(), "text/plain"))],
        headers=headers)


def _mk_notebook(headers, title="Physics"):
    r = client.post("/notebooks", headers=headers,
                    json={"title": title})
    assert r.status_code == 201, r.text
    return r.json()


def _add_doc(headers, nb_id, doc_id):
    return client.post(f"/notebooks/{nb_id}/documents",
                       headers=headers, json={"doc_id": doc_id})


def _seed_notebook(headers, doc="leave.txt", text=LEAVE_TEXT,
                   title="Physics"):
    assert _upload(headers, doc, text).status_code == 200
    row = _mk_notebook(headers, title)
    assert _add_doc(headers, row["id"], doc).status_code == 200
    return row["id"]


def _overview(headers, nb_id):
    return client.post(f"/notebooks/{nb_id}/audio-overview",
                       headers=headers)


def _no_audio(monkeypatch):
    """The synthesis backend fails — the endpoint must still
    return the script with audio_available=false."""
    monkeypatch.setattr(
        ao, "_synthesize_gtts",
        lambda script, lang: (_ for _ in ()).throw(RuntimeError("gTTS down")))


# --- 1. Script generation --------------------------------------------


def test_overview_script_grounded_in_notebook_docs(llm_env, monkeypatch):
    _fake, _sb, calls = llm_env
    _no_audio(monkeypatch)
    nb_id = _seed_notebook(A)
    r = _overview(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["script"] == SCRIPT_EN
    assert body["language"] == "en"
    assert body["audio_available"] is False
    assert body["audio_base64"] is None
    assert body["audio_mime"] is None
    assert len(calls) == 1
    messages, kwargs = calls[0]
    user_text = messages[-1]["content"]
    assert "Annual leave is 21 days" in user_text
    assert "cake" not in user_text.lower()
    system = messages[0]["content"]
    assert "ONLY" in system and "documents below" in system
    assert "no headings" in system and "no bullet lists" in system


def test_overview_uses_documents_language_arabic(llm_env, monkeypatch):
    _fake, _sb, calls = llm_env
    _no_audio(monkeypatch)
    monkeypatch.setattr(
        ao.llm, "chat",
        lambda messages, **kw: (calls.append((messages, kw)), SCRIPT_AR)[1])
    nb_id = _seed_notebook(A, doc="leave-ar.txt", text=AR_TEXT)
    r = _overview(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["language"] == "ar"
    assert body["script"] == SCRIPT_AR
    assert "Arabic" in calls[0][0][0]["content"]


def test_overview_empty_notebook_400(llm_env, monkeypatch):
    _fake, _sb, _calls = llm_env
    _no_audio(monkeypatch)
    row = _mk_notebook(A)
    r = _overview(A, row["id"])
    assert r.status_code == 400, r.text
    assert "no documents" in r.json()["detail"]


def test_overview_unknown_and_cross_user_404(llm_env, monkeypatch):
    _fake, _sb, _calls = llm_env
    _no_audio(monkeypatch)
    nb_id = _seed_notebook(A)
    assert _overview(A, "no-such-notebook").status_code == 404
    assert _overview(B, nb_id).status_code == 404


def test_overview_needs_llm(ao_env, monkeypatch):
    _fake, _sb = ao_env
    monkeypatch.setattr(ao.llm, "available", lambda: False)
    nb_id = _seed_notebook(A)
    r = _overview(A, nb_id)
    assert r.status_code == 503, r.text


def test_overview_empty_script_502(llm_env, monkeypatch):
    _fake, _sb, _calls = llm_env
    _no_audio(monkeypatch)
    monkeypatch.setattr(ao.llm, "chat", lambda messages, **kw: "   ")
    nb_id = _seed_notebook(A)
    r = _overview(A, nb_id)
    assert r.status_code == 502, r.text


# --- 2. Synthesis ------------------------------------------------------


def test_overview_audio_from_gtts(llm_env, monkeypatch):
    _fake, _sb, _calls = llm_env
    monkeypatch.setattr(
        ao, "_synthesize_gtts",
        lambda script, lang: (b"fake-mp3-bytes", "audio/mpeg"))
    nb_id = _seed_notebook(A)
    r = _overview(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["audio_available"] is True
    assert body["audio_mime"] == "audio/mpeg"
    assert base64.b64decode(body["audio_base64"]) == b"fake-mp3-bytes"


def test_overview_gtts_failing_returns_script_without_audio(
        llm_env, monkeypatch):
    """gTTS down means no server audio — the endpoint still
    returns the script with audio_available=false, and the
    client speaks it via SpeechSynthesis instead."""
    _fake, _sb, _calls = llm_env
    _no_audio(monkeypatch)
    nb_id = _seed_notebook(A)
    r = _overview(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["script"] == SCRIPT_EN
    assert body["audio_available"] is False
    assert body["audio_base64"] is None
    assert body["audio_mime"] is None


def test_overview_gtts_failing_still_returns_script(
        llm_env, monkeypatch):
    _fake, _sb, _calls = llm_env
    _no_audio(monkeypatch)
    nb_id = _seed_notebook(A)
    r = _overview(A, nb_id)
    assert r.status_code == 200, r.text
    assert r.json()["script"] == SCRIPT_EN
    assert r.json()["audio_available"] is False


def test_overview_hung_synthesis_does_not_hang_the_request(
        llm_env, monkeypatch):
    """A synthesis backend that never returns must be cut off
    by the bounded wait — the endpoint answers with the script
    and audio_available=false instead of hanging."""
    _fake, _sb, _calls = llm_env
    monkeypatch.setattr(ao, "SYNTH_TIMEOUT_SECONDS", 0.5)

    def hang(script, lang):
        time.sleep(30)

    monkeypatch.setattr(ao, "_synthesize_gtts", hang)
    nb_id = _seed_notebook(A)
    started = time.monotonic()
    r = _overview(A, nb_id)
    elapsed = time.monotonic() - started
    assert r.status_code == 200, r.text
    assert r.json()["audio_available"] is False
    assert elapsed < 10, f"took {elapsed:.1f}s"


def test_anonymous_overview(anon_env):
    _fake, _sb = anon_env
    r = client.post("/notebooks/whatever/audio-overview")
    assert r.status_code == 503, r.text


# --- 6. Decision 84: topic endpoint (notebook optional) ----------------


def _overview_topic(headers, topic, notebook_id=None):
    body = {"topic": topic}
    if notebook_id is not None:
        body["notebook_id"] = notebook_id
    return client.post("/notebooks/audio-overview", headers=headers,
                       json=body)


def test_topic_overview_with_notebook(llm_env, monkeypatch):
    """With a notebook_id the overview is grounded in that
    notebook's documents, like the Studio-tab endpoint."""
    _fake, _sb, calls = llm_env
    _no_audio(monkeypatch)
    nb_id = _seed_notebook(A)
    r = _overview_topic(A, "annual leave", notebook_id=nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["script"] == SCRIPT_EN
    assert body["language"] == "en"
    assert body["audio_available"] is False
    assert body["topic"] == "annual leave"
    assert body["notebook_id"] == nb_id
    assert len(calls) == 1
    messages, _kwargs = calls[0]
    assert "Focus on the topic: annual leave." in \
        messages[-1]["content"]
    assert "Annual leave is 21 days" in messages[-1]["content"]
    assert "cake" not in messages[-1]["content"].lower()


def test_topic_overview_without_notebook_grounded_in_library(
        llm_env, monkeypatch):
    """Without a notebook_id the script is grounded in the
    library documents that cover the topic — and nothing is
    stored (the overview never stores)."""
    _fake, _sb, calls = llm_env
    _no_audio(monkeypatch)
    assert _upload(A, "leave.txt", LEAVE_TEXT).status_code == 200
    r = _overview_topic(A, "annual leave")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["script"] == SCRIPT_EN
    assert body["language"] == "en"
    assert body["audio_available"] is False
    assert body["topic"] == "annual leave"
    assert body["notebook_id"] is None
    assert len(calls) == 1
    messages, _kwargs = calls[0]
    assert "Focus on the topic: annual leave." in \
        messages[-1]["content"]
    assert "Annual leave is 21 days" in messages[-1]["content"]


def test_topic_overview_library_without_coverage_400(
        llm_env, monkeypatch):
    """A topic nothing in the library covers is a 400, not a
    script invented from the model's own knowledge."""
    _fake, _sb, calls = llm_env
    _no_audio(monkeypatch)
    assert _upload(A, "leave.txt", LEAVE_TEXT).status_code == 200
    r = _overview_topic(A, "quantum entanglement")
    assert r.status_code == 400, r.text
    assert "cover this topic" in r.json()["detail"]
    assert calls == []


def test_topic_overview_unknown_and_cross_user_404(
        llm_env, monkeypatch):
    _fake, _sb, calls = llm_env
    _no_audio(monkeypatch)
    nb_id = _seed_notebook(A)
    r = _overview_topic(A, "annual leave", notebook_id="nb-9999")
    assert r.status_code == 404, r.text
    r = _overview_topic(B, "annual leave", notebook_id=nb_id)
    assert r.status_code == 404, r.text
    assert calls == []


def test_topic_overview_empty_topic_400(llm_env, monkeypatch):
    _fake, _sb, calls = llm_env
    _no_audio(monkeypatch)
    nb_id = _seed_notebook(A)
    for bad in ("", "   "):
        r = _overview_topic(A, bad, notebook_id=nb_id)
        assert r.status_code == 400, r.text
        assert r.json()["detail"] == "topic must not be empty."
    assert calls == []


def test_topic_overview_anonymous_503(anon_env):
    _fake, _sb = anon_env
    r = _overview_topic(None, "annual leave")
    assert r.status_code == 503, r.text
    assert r.json()["detail"] == "Audio Overview is not configured."


# --- Change 5: the overview follows the request's language --------


def _fake_audio(monkeypatch):
    """Capture the TTS language: synthesis 'works' and records
    the lang it was asked for."""
    seen = {}

    def _fake_gtts(script, lang):
        seen["lang"] = lang
        seen["script"] = script
        return (b"fake-mp3", "audio/mpeg")

    monkeypatch.setattr(ao, "_synthesize_gtts", _fake_gtts)
    return seen


def test_topic_overview_uses_topic_language_not_documents(
        llm_env, monkeypatch):
    """Change 5, the reported bug: an Arabic request ('اريد
    machine learning') about ENGLISH documents gets an Arabic
    script AND Arabic TTS — the language comes from the
    request, never the documents. (Fails on pre-change code,
    where the language came from the documents and the script
    was English.)"""
    _fake, _sb, calls = llm_env
    seen = _fake_audio(monkeypatch)
    nb_id = _seed_notebook(A)
    r = _overview_topic(A, "اريد machine learning",
                        notebook_id=nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["language"] == "ar", body
    assert body["audio_available"] is True
    assert body["audio_base64"] is not None
    assert seen["lang"] == "ar", seen
    system = calls[0][0][0]["content"]
    assert "Write in Arabic" in system, system
    assert "keep technical terms in English" in system, system


def test_topic_overview_english_topic_arabic_docs(llm_env, monkeypatch):
    """The mirror: an English request about Arabic documents
    gets an English script and English TTS."""
    _fake, _sb, calls = llm_env
    seen = _fake_audio(monkeypatch)
    nb_id = _seed_notebook(A, doc="leave-ar.txt", text=AR_TEXT)
    r = _overview_topic(A, "machine learning", notebook_id=nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["language"] == "en", body
    assert seen["lang"] == "en", seen
    assert "Write in English" in calls[0][0][0]["content"]


def test_topic_overview_neutral_topic_falls_back_to_documents(
        llm_env, monkeypatch):
    """A language-neutral topic (no letters of either script)
    falls back to the documents' language. A Latin-only topic
    is English — the same any-Arabic rule as the chat: only
    Arabic script flips the language."""
    _fake, _sb, calls = llm_env
    _no_audio(monkeypatch)
    nb_id = _seed_notebook(A, doc="leave-ar.txt", text=AR_TEXT)
    r = _overview_topic(A, "123", notebook_id=nb_id)
    assert r.status_code == 200, r.text
    assert r.json()["language"] == "ar", r.text
    r = _overview_topic(A, "YOLO", notebook_id=nb_id)
    assert r.status_code == 200, r.text
    assert r.json()["language"] == "en", r.text


def test_notebook_overview_lang_param(llm_env, monkeypatch):
    """The notebook-bound endpoint (no request text) takes an
    optional {"lang"}: the Studio tab can pass the language
    the user asked in. Without it — or with an invalid value
    — the documents' language decides, as before."""
    _fake, _sb, calls = llm_env
    seen = _fake_audio(monkeypatch)
    nb_id = _seed_notebook(A)
    r = client.post(f"/notebooks/{nb_id}/audio-overview",
                    headers=A, json={"lang": "ar"})
    assert r.status_code == 200, r.text
    assert r.json()["language"] == "ar", r.text
    assert seen["lang"] == "ar", seen
    r = client.post(f"/notebooks/{nb_id}/audio-overview",
                    headers=A, json={"lang": "xx"})
    assert r.status_code == 200, r.text
    assert r.json()["language"] == "en", r.text
    r = _overview(A, nb_id)
    assert r.status_code == 200, r.text
    assert r.json()["language"] == "en", r.text
