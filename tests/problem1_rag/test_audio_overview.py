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

Orpheus (§86) is stubbed the same way: _orpheus_request_chunk
is monkeypatched to return fixed WAV bytes or to raise, and
the Groq endpoint is faked with LLM_BASE_URL / LLM_API_KEY
env vars. Two tests stub httpx.post itself to pin the
live-verified API facts (voice=fahad, response_format=wav).
No test calls the real Groq speech endpoint — the wired path
is live-verified after push (the model terms were accepted
and the Arabic model verified live 2026-12-06 ~16:43 EET).

Honest limit (same as decision 70): true RLS enforcement can
only be proven against the live project — the fake enforces
the same owner checks in Python as a test-double of the
policies.
"""
import base64
import io
import logging
import sys
import time
import wave
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import app as qa_app
from problem1_rag import audio_overview as ao
from problem1_rag import notebooks as nb
from tests.problem1_rag.test_supabase_store import (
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
    monkeypatch.setattr("problem1_rag.library_meta._sb", sb)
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
    monkeypatch.setattr("problem1_rag.library_meta._sb", sb)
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
    returns the script with audio_available=false. §91: the
    failure is REPORTED (audio_status="failed" with the gTTS
    cause) — the old docstring's "the client speaks it via
    SpeechSynthesis instead" was the silent degradation the
    user complained about; the client must show the error."""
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
    assert body["audio_status"] == "failed", body
    assert "gtts_failed" in body["audio_error"], body
    assert body["voice_path"] == "client", body
    assert body["voice_engine"] == "client", body


def test_overview_gtts_failing_still_returns_script(
        llm_env, monkeypatch):
    _fake, _sb, _calls = llm_env
    _no_audio(monkeypatch)
    nb_id = _seed_notebook(A)
    r = _overview(A, nb_id)
    assert r.status_code == 200, r.text
    assert r.json()["script"] == SCRIPT_EN
    assert r.json()["audio_available"] is False
    # §91: reported, not silent.
    assert r.json()["audio_status"] == "failed", r.json()
    assert "gtts_failed" in r.json()["audio_error"], r.json()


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
    # §91: the timeout is a reported failure, not a silent
    # fallback — the error names the timeout.
    assert r.json()["audio_status"] == "failed", r.json()
    assert "timed_out" in r.json()["audio_error"], r.json()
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


# --- §86: Orpheus TTS (conditional wiring) ---------------------------


def _wav_bytes(frames=100, rate=24000):
    """A minimal valid WAV (mono 16-bit silence) — what the
    Orpheus stub returns per chunk."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x00" * frames)
    return buf.getvalue()


def _wav_info(data):
    """(n_frames, (channels, sampwidth, rate)) of a WAV."""
    with wave.open(io.BytesIO(data), "rb") as wav:
        return (wav.getnframes(),
                (wav.getnchannels(), wav.getsampwidth(),
                 wav.getframerate()))


@pytest.fixture
def groq_env(llm_env, monkeypatch):
    """llm_env + a Groq LLM endpoint, so _orpheus_config()
    resolves: the same key drives text and voice (the asr.py
    pattern). No real key, no network — the speech call
    itself is still stubbed per test."""
    fake, sb, calls = llm_env
    monkeypatch.setenv("LLM_BASE_URL",
                       "https://api.groq.com/openai/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-groq-key")
    monkeypatch.setenv("LLM_MODEL", "qwen/qwen3-32b")
    yield fake, sb, calls


def _stub_orpheus(monkeypatch, fail_on=None, fail_error=None,
                  frames=100):
    """Stub the Orpheus HTTP seam: returns a valid WAV per
    chunk and records every call (api_key, model, voice,
    text). fail_on=N makes the Nth chunk (1-based) raise
    fail_error instead — a mid-script failure. Returns the
    recorded calls."""
    seen = []

    def _fake_chunk(api_key, model, voice, text, timeout):
        seen.append({"api_key": api_key, "model": model,
                     "voice": voice, "text": text,
                     "timeout": timeout})
        if fail_on is not None and len(seen) == fail_on:
            raise RuntimeError(fail_error or "Orpheus down")
        return _wav_bytes(frames=frames)

    monkeypatch.setattr(ao, "_orpheus_request_chunk", _fake_chunk)
    return seen


def _stub_gtts_fails_if_called(monkeypatch):
    """gTTS must NOT be called when Orpheus succeeds — prove
    it by raising if it is."""
    seen = []

    def _fake_gtts(script, lang):
        seen.append((script, lang))
        raise AssertionError("gTTS called despite Orpheus success")

    monkeypatch.setattr(ao, "_synthesize_gtts", _fake_gtts)
    return seen


def test_overview_audio_from_orpheus(groq_env, monkeypatch):
    """Orpheus first: with a Groq endpoint the overview is
    spoken by Orpheus (WAV, voice_path=orpheus), gTTS is never
    called, and the English model + voice are routed."""
    _fake, _sb, _calls = groq_env
    seen = _stub_orpheus(monkeypatch)
    _stub_gtts_fails_if_called(monkeypatch)
    nb_id = _seed_notebook(A)
    r = _overview(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["audio_available"] is True
    assert body["audio_mime"] == "audio/wav"
    assert body["voice_path"] == "orpheus"
    assert body["script"] == SCRIPT_EN
    assert len(seen) == 1, seen
    assert seen[0]["model"] == "canopylabs/orpheus-v1-english"
    assert seen[0]["voice"] == "autumn"
    assert seen[0]["api_key"] == "test-groq-key"
    assert seen[0]["text"] == SCRIPT_EN
    frames, params = _wav_info(base64.b64decode(
        body["audio_base64"]))
    assert frames == 100 and params == (1, 2, 24000)


def test_overview_orpheus_arabic_model_and_voice(groq_env, monkeypatch):
    """Language routing: an Arabic script uses the Arabic
    (Saudi) model and voice, not the English ones."""
    _fake, _sb, calls = groq_env
    seen = _stub_orpheus(monkeypatch)
    _stub_gtts_fails_if_called(monkeypatch)
    monkeypatch.setattr(
        ao.llm, "chat",
        lambda messages, **kw: (calls.append((messages, kw)), SCRIPT_AR)[1])
    nb_id = _seed_notebook(A, doc="leave-ar.txt", text=AR_TEXT)
    r = _overview(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["language"] == "ar"
    assert body["voice_path"] == "orpheus"
    assert body["audio_mime"] == "audio/wav"
    assert len(seen) == 1, seen
    assert seen[0]["model"] == "canopylabs/orpheus-arabic-saudi"
    assert seen[0]["voice"] == "fahad"
    assert seen[0]["text"] == SCRIPT_AR


def test_overview_orpheus_terms_not_accepted_falls_back_to_gtts(
        groq_env, monkeypatch, caplog):
    """HTTP 400 model_terms_required (terms not yet accepted
    in the Groq console) falls back to gTTS for the whole
    script — voice_path=gtts, MP3 audio, and the log names
    the terms error so live verification can tell why
    Orpheus did not speak."""
    _fake, _sb, _calls = groq_env
    _stub_orpheus(
        monkeypatch, fail_on=1,
        fail_error="Orpheus TTS HTTP 400: {\"error\": {\"code\": "
                   "\"model_terms_required\", \"message\": \"Model "
                   "terms must be accepted\"}}")
    monkeypatch.setattr(
        ao, "_synthesize_gtts",
        lambda script, lang: (b"fake-mp3-bytes", "audio/mpeg"))
    with caplog.at_level(logging.INFO,
                         logger="problem1_rag.audio_overview"):
        nb_id = _seed_notebook(A)
        r = _overview(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["audio_available"] is True
    assert body["audio_mime"] == "audio/mpeg"
    assert body["voice_path"] == "gtts"
    assert base64.b64decode(body["audio_base64"]) == b"fake-mp3-bytes"
    assert "model_terms_required" in caplog.text


def test_overview_orpheus_generic_failure_falls_back_to_gtts(
        groq_env, monkeypatch):
    """Any other Orpheus failure (here a transport error)
    falls back to gTTS the same way."""
    _fake, _sb, _calls = groq_env
    _stub_orpheus(monkeypatch, fail_on=1,
                  fail_error="Orpheus TTS request failed: boom")
    monkeypatch.setattr(
        ao, "_synthesize_gtts",
        lambda script, lang: (b"fake-mp3-bytes", "audio/mpeg"))
    nb_id = _seed_notebook(A)
    r = _overview(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["audio_available"] is True
    assert body["voice_path"] == "gtts"
    assert body["audio_mime"] == "audio/mpeg"


def test_overview_orpheus_mid_script_failure_falls_back_to_gtts(
        groq_env, monkeypatch):
    """A failure on a LATER chunk abandons the chunks already
    spoken: the fallback speaks the whole script in one
    voice (gTTS), never half Orpheus and half gTTS."""
    _fake, _sb, calls = groq_env
    long_script = (" ".join(["Annual leave is 21 days per year, "
                             "and at most 7 days can be carried "
                             "over."] * 6))
    monkeypatch.setattr(
        ao.llm, "chat",
        lambda messages, **kw: (calls.append((messages, kw)),
                                long_script)[1])
    seen = _stub_orpheus(monkeypatch, fail_on=2,
                         fail_error="Orpheus TTS HTTP 429: rate limit")
    monkeypatch.setattr(
        ao, "_synthesize_gtts",
        lambda script, lang: (b"fake-mp3-bytes", "audio/mpeg"))
    nb_id = _seed_notebook(A)
    r = _overview(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["voice_path"] == "gtts"
    assert body["audio_mime"] == "audio/mpeg"
    assert len(seen) == 2, seen  # chunk 1 ok, chunk 2 failed


def test_overview_orpheus_and_gtts_failing_uses_client_voice(
        groq_env, monkeypatch):
    """Both server voices down: the script still returns with
    audio_available=false and voice_path=client. §91: the
    failure is REPORTED (audio_status="failed", the error
    naming both causes) — the browser's SpeechSynthesis is no
    longer the silent default; the client must show the error."""
    _fake, _sb, _calls = groq_env
    _stub_orpheus(monkeypatch, fail_on=1,
                  fail_error="Orpheus TTS HTTP 500: boom")
    _no_audio(monkeypatch)
    nb_id = _seed_notebook(A)
    r = _overview(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["script"] == SCRIPT_EN
    assert body["audio_available"] is False
    assert body["audio_base64"] is None
    assert body["audio_mime"] is None
    assert body["voice_path"] == "client"
    assert body["audio_status"] == "failed", body
    assert "orpheus_failed" in body["audio_error"], body
    assert "gtts_failed" in body["audio_error"], body


def test_overview_orpheus_skipped_without_groq_config(
        llm_env, monkeypatch):
    """No Groq endpoint (the default test env — no LLM env
    vars): Orpheus is never attempted, gTTS runs exactly as
    before. The stub raises if it is ever called."""
    _fake, _sb, _calls = llm_env
    monkeypatch.setattr(
        ao, "_orpheus_request_chunk",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("Orpheus attempted without Groq")))
    monkeypatch.setattr(
        ao, "_synthesize_gtts",
        lambda script, lang: (b"fake-mp3-bytes", "audio/mpeg"))
    nb_id = _seed_notebook(A)
    r = _overview(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["audio_available"] is True
    assert body["voice_path"] == "gtts"
    assert body["audio_mime"] == "audio/mpeg"


def test_overview_orpheus_long_script_chunked(groq_env, monkeypatch):
    """A long script is split into ≤200-char chunks and the
    WAVs are joined into one file: the joined audio carries
    the sum of the chunks' frames, and the chunks together
    reconstruct the script."""
    _fake, _sb, calls = groq_env
    long_script = (" ".join(["Annual leave is 21 days per year, "
                             "and at most 7 days can be carried "
                             "over."] * 6))
    monkeypatch.setattr(
        ao.llm, "chat",
        lambda messages, **kw: (calls.append((messages, kw)),
                                long_script)[1])
    seen = _stub_orpheus(monkeypatch, frames=100)
    _stub_gtts_fails_if_called(monkeypatch)
    nb_id = _seed_notebook(A)
    r = _overview(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["voice_path"] == "orpheus"
    assert body["audio_available"] is True
    assert len(seen) > 1, seen
    assert all(len(c["text"]) <= 200 for c in seen), seen
    assert " ".join(c["text"] for c in seen) == long_script
    frames, params = _wav_info(base64.b64decode(
        body["audio_base64"]))
    assert frames == 100 * len(seen)
    assert params == (1, 2, 24000)


def test_split_orpheus_chunks():
    """Unit pins for the splitter: short text stays one
    chunk, a long sentence splits on word boundaries, short
    neighbours pack into one request."""
    assert ao._split_orpheus_chunks("") == []
    assert ao._split_orpheus_chunks("Hello world.") == ["Hello world."]
    long_sentence = "word " * 60  # 300 chars, no sentence break
    chunks = ao._split_orpheus_chunks(long_sentence.strip())
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    assert " ".join(chunks) == long_sentence.strip()
    packed = ao._split_orpheus_chunks(
        "One. Two. Three. Four. Five. Six. Seven. Eight.")
    assert len(packed) == 1
    assert packed[0] == ("One. Two. Three. Four. Five. Six. "
                         "Seven. Eight.")
    mixed = ("First sentence here. Second sentence here. "
             + "word " * 50)
    chunks = ao._split_orpheus_chunks(mixed)
    assert all(len(c) <= 200 for c in chunks)
    assert " ".join(chunks) == " ".join(mixed.split())


def test_combine_wav_rejects_mismatched_params():
    """WAVs with different sample rates cannot be joined —
    the combine raises and the caller falls back to gTTS."""
    a = _wav_bytes(frames=10, rate=24000)
    b = _wav_bytes(frames=10, rate=16000)
    with pytest.raises(ValueError):
        ao._combine_wav([a, b])
    with pytest.raises(ValueError):
        ao._combine_wav([b"not a wav file"])


def test_orpheus_request_chunk_sends_fahad_voice_and_wav_format(
        monkeypatch):
    """The live-verified API facts, pinned at the real HTTP
    seam (httpx.post stubbed, the request function itself
    real): the Arabic voice must be a native Orpheus voice —
    fahad here ("alloy" 400s with invalid_voice) — and
    response_format must be "wav" (mp3 400s with
    invalid_response_format). Verified live 2026-12-06."""
    seen = {}

    class Resp:
        status_code = 200
        content = _wav_bytes()
        text = ""

    def fake_post(url, json=None, headers=None, timeout=None):
        seen.update(url=url, payload=json, headers=headers,
                    timeout=timeout)
        return Resp()

    monkeypatch.setattr(ao.httpx, "post", fake_post)
    data = ao._orpheus_request_chunk(
        "test-groq-key", "canopylabs/orpheus-arabic-saudi",
        "fahad", "مرحبا بكم", timeout=5.0)
    frames, params = _wav_info(data)
    assert frames == 100 and params == (1, 2, 24000)
    assert seen["url"] == ("https://api.groq.com/openai/v1/"
                           "audio/speech")
    assert seen["payload"] == {
        "model": "canopylabs/orpheus-arabic-saudi",
        "input": "مرحبا بكم", "voice": "fahad",
        "response_format": "wav"}
    assert seen["headers"] == {"Authorization": "Bearer test-groq-key"}
    assert seen["timeout"] == 5.0


def test_orpheus_request_chunk_raises_on_http_400(monkeypatch):
    """A 400 from Groq (e.g. invalid_voice / invalid_
    response_format / model_terms_required) raises with the
    status and body, so the caller logs it and falls back
    to gTTS."""
    class Resp:
        status_code = 400
        content = b""
        text = ('{"error": {"code": "invalid_voice", "message": '
                '"voice must be one of [fahad, sultan, noura, '
                'lulwa, aisha, abdullah]"}}')

    monkeypatch.setattr(
        ao.httpx, "post",
        lambda *a, **kw: Resp())
    with pytest.raises(RuntimeError) as excinfo:
        ao._orpheus_request_chunk(
            "test-groq-key", "canopylabs/orpheus-arabic-saudi",
            "alloy", "مرحبا", timeout=5.0)
    assert "HTTP 400" in str(excinfo.value)
    assert "invalid_voice" in str(excinfo.value)


# --- 9. Session-context language (§107) -------------------------------
#
# The reported bug: the Studio button passed the notebook TITLE
# ("LLMs", Latin) as the topic, and the language followed the
# topic — so an Arabic session about English documents got an
# English overview. The binding language rule: the language
# follows the WHOLE SESSION context unless the user explicitly
# specifies a language; the documents' language is the LAST
# fallback only. Tests use UNLISTED phrasings (not the ones in
# the fix's docstring) where the behaviour is asserted.


def test_request_language_session_arabic_beats_latin_title():
    """An Arabic session beats a Latin auto-title — the exact
    reported case: notebook 'LLMs', English docs, Arabic user."""
    assert ao._request_language(
        "LLMs", LEAVE_TEXT,
        session_text="ممكن تشرح لي الموضوع ده باختصار") == "ar"
    assert ao._request_language(
        "LLMs", LEAVE_TEXT,
        session_text="لو سمحت اشرح لي الدرس") == "ar"


def test_request_language_session_latin_beats_arabic_topic():
    """The mirror: a Latin session beats an Arabic topic — the
    session, not the topic, is the authority."""
    assert ao._request_language(
        "اريد machine learning", LEAVE_TEXT,
        session_text="could you walk me through this") == "en"


def test_request_language_explicit_session_instruction_wins():
    """An explicit language instruction in the session wins
    over BOTH the topic and the session's own script."""
    assert ao._request_language(
        "اريد machine learning", LEAVE_TEXT,
        session_text="لو سمحت عايزة بالعربي") == "ar"
    assert ao._request_language(
        "اريد machine learning", AR_TEXT,
        session_text="in English please") == "en"


def test_request_language_title_never_votes_but_ui_does():
    """A title topic is content, never a language instruction:
    with no session it does not vote; the UI language does."""
    assert ao._request_language(
        "LLMs", LEAVE_TEXT, session_text=None,
        topic_is_user_request=False, ui_lang="ar") == "ar"
    assert ao._request_language(
        "LLMs", LEAVE_TEXT, session_text=None,
        topic_is_user_request=False, ui_lang="en") == "en"


def test_request_language_documents_are_last_fallback():
    """No session, no UI, title topic: only the documents
    decide (the old behaviour, unchanged)."""
    assert ao._request_language(
        "LLMs", AR_TEXT, session_text=None,
        topic_is_user_request=False) == "ar"
    assert ao._request_language(
        "LLMs", LEAVE_TEXT, session_text=None,
        topic_is_user_request=False) == "en"


def test_request_language_two_arg_calls_unchanged():
    """Backward compatibility: a bare two-arg call behaves
    exactly as before the session parameter existed."""
    assert ao._request_language("اريد machine learning", LEAVE_TEXT) == "ar"
    assert ao._request_language("machine learning", AR_TEXT) == "en"
    assert ao._request_language("123", AR_TEXT) == "ar"
    assert ao._request_language("123", LEAVE_TEXT) == "en"


def test_resolve_overview_request_explicit_lang_wins(monkeypatch):
    """An explicit lang field wins over session, topic and UI."""
    from types import SimpleNamespace

    lang, length = ao._resolve_overview_request(
        SimpleNamespace(lang="en", length="short",
                        session_text="عايزة بالعربي",
                        topic_source="title", ui_lang="ar"),
        "LLMs", LEAVE_TEXT)
    assert (lang, length) == ("en", "short")


def test_resolve_overview_request_invalid_length_falls_back():
    """An unknown length is 'standard'; a bare request (no
    fields) keeps the old topic-only behaviour."""
    from types import SimpleNamespace

    lang, length = ao._resolve_overview_request(
        SimpleNamespace(lang=None, length="xx", session_text=None,
                        topic_source="user", ui_lang=None),
        "اريد machine learning", LEAVE_TEXT)
    assert (lang, length) == ("ar", "standard")
    assert ao._resolve_overview_request(None, "machine learning",
                                        AR_TEXT) == ("en", "standard")


def test_topic_overview_session_arabic_gives_arabic(llm_env, monkeypatch):
    """Endpoint: the reported bug end-to-end — topic 'LLMs'
    (Latin title), English notebook docs, Arabic session
    context → Arabic script AND Arabic TTS."""
    _fake, _sb, calls = llm_env
    seen = _fake_audio(monkeypatch)
    nb_id = _seed_notebook(A, title="LLMs")
    r = client.post("/notebooks/audio-overview", headers=A, json={
        "topic": "LLMs", "notebook_id": nb_id,
        "session_text": "ممكن تشرح لي الموضوع ده",
        "topic_source": "title"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["language"] == "ar", body
    assert seen["lang"] == "ar", seen
    assert "Write in Arabic" in calls[0][0][0]["content"]


def test_topic_overview_title_plus_arabic_ui_gives_arabic(
        llm_env, monkeypatch):
    """Endpoint: no session at all, title topic, Arabic UI →
    Arabic (the UI is the session's language when there is no
    session text); without the UI the documents decide."""
    _fake, _sb, calls = llm_env
    _no_audio(monkeypatch)
    nb_id = _seed_notebook(A, title="LLMs")
    r = client.post("/notebooks/audio-overview", headers=A, json={
        "topic": "LLMs", "notebook_id": nb_id,
        "topic_source": "title", "ui_lang": "ar"})
    assert r.status_code == 200, r.text
    assert r.json()["language"] == "ar", r.text
    r = client.post("/notebooks/audio-overview", headers=A, json={
        "topic": "LLMs", "notebook_id": nb_id,
        "topic_source": "title"})
    assert r.status_code == 200, r.text
    assert r.json()["language"] == "en", r.text


def test_topic_overview_length_short_changes_prompt_and_tokens(
        llm_env, monkeypatch):
    """Endpoint: length='short' asks for ~1 minute in the
    system prompt and caps the call at 400 tokens (standard
    stays 300-450 words / 800)."""
    _fake, _sb, calls = llm_env
    _no_audio(monkeypatch)
    nb_id = _seed_notebook(A)
    r = client.post("/notebooks/audio-overview", headers=A, json={
        "topic": "annual leave", "notebook_id": nb_id,
        "length": "short"})
    assert r.status_code == 200, r.text
    system = calls[0][0][0]["content"]
    assert "120-180 words" in system, system
    assert calls[0][1]["max_tokens"] == 400, calls[0][1]
    calls.clear()
    r = client.post("/notebooks/audio-overview", headers=A, json={
        "topic": "annual leave", "notebook_id": nb_id,
        "length": "long"})
    assert r.status_code == 200, r.text
    system = calls[0][0][0]["content"]
    assert "500-650 words" in system, system
    assert calls[0][1]["max_tokens"] == 1400, calls[0][1]


def test_script_length_variants(monkeypatch):
    """_script per length: the word range in the prompt and
    the token cap move together; an unknown length is the
    standard (300-450 words / 800 tokens)."""
    seen = {}

    def fake_bounded(llm_module, messages, budget_s, **kw):
        seen["system"] = messages[0]["content"]
        seen["max_tokens"] = kw.get("max_tokens")
        return SCRIPT_EN

    monkeypatch.setattr(ao, "bounded_llm_call", fake_bounded)
    assert ao._script(LEAVE_TEXT, "en", "annual leave", "short") == SCRIPT_EN
    assert "120-180 words" in seen["system"]
    assert seen["max_tokens"] == 400
    assert ao._script(LEAVE_TEXT, "en", "annual leave", "long") == SCRIPT_EN
    assert "500-650 words" in seen["system"]
    assert seen["max_tokens"] == 1400
    assert ao._script(LEAVE_TEXT, "en", "annual leave", "xx") == SCRIPT_EN
    assert "300-450 words" in seen["system"]
    assert seen["max_tokens"] == 800
    # The technical-terms rule stays for Arabic scripts.
    assert ao._script(AR_TEXT, "ar", None, "standard") == SCRIPT_EN
    assert "keep technical terms in English" in seen["system"]


def test_audio_fingerprint_separates_lengths():
    """A 'short' re-run never returns cached standard audio:
    the fingerprint differs by length, and is stable for the
    same length."""
    from problem1_rag.auth import Principal

    user = Principal(user_id="user-a")
    base = ao._audio_fingerprint(user, "nb:1", "hash-x", "ar")
    short = ao._audio_fingerprint(user, "nb:1", "hash-x", "ar",
                                  length="short")
    assert short != base
    assert ao._audio_fingerprint(user, "nb:1", "hash-x", "ar",
                                 length="short") == short
    assert ao._audio_fingerprint(user, "nb:1", "hash-x", "ar") == base
