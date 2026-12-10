"""Perf round (§3.6) tests — audio streamed pipeline, per-stage
timers, audio cache, script cap.

All tests use the in-memory FakeSupabase from
test_supabase_store.py (the same ao_env/llm_env wiring as
test_audio_overview.py) plus one extra patch: the audio
module's own _sb, which the cache uses for Storage. The LLM
is stubbed (no key, no network) and the synthesis services
are stubbed too — _synthesize_gtts returns fixed bytes (and
counts its calls, so a cache hit is provable by "no second
synthesis"), _orpheus_request_chunk returns fixed bytes or
raises. No test calls a real network service.

The in-memory audio cache is module-global, so the fixture
clears it before and after every test — otherwise a cached
entry from one test would make the next test's "LLM called
once" assertion fail.
"""
import base64
import json
import logging
import sys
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

app = FastAPI()
app.include_router(qa_app.router)
app.include_router(nb.router)
app.include_router(ao.router)
client = TestClient(app)

LEAVE_TEXT = ("Annual leave is 21 days per year. The maximum annual "
              "leave that can be carried over is 7 days; the rest is "
              "forfeited.")
OTHER_TEXT = ("Sick leave is 10 days per year. A medical certificate "
              "is required after 3 consecutive days.")
AR_TEXT = ("الإجازة السنوية 21 يومًا في السنة. الحد الأقصى لترحيل "
           "الإجازة 7 أيام، والباقي يُفقد.")

A = {"Authorization": "Bearer <redacted>"}

SCRIPT_EN = ("Welcome to your overview. Annual leave is 21 days per "
             "year, and at most 7 days can be carried over.")
SCRIPT_TWO_SENTENCES = "First sentence here. Second sentence here."


def _clear_state():
    qa_app.store.clear()
    qa_app._history.clear()
    qa_app._loaded_files.clear()
    qa_app.stores.clear()
    qa_app._histories.clear()
    qa_app._loaded_files_by_user.clear()
    qa_app._notebook_histories.clear()
    ao._AUDIO_CACHE_MEMORY.clear()


@pytest.fixture
def ao_env(monkeypatch):
    """Fake Supabase + auth ENABLED, wired into app, notebooks,
    library_meta AND audio_overview (the cache's _sb)."""
    fake = FakeSupabase()
    sb = _store_with_fake(fake)
    monkeypatch.setattr("problem1_rag.app._sb", sb)
    monkeypatch.setattr("problem1_rag.notebooks._sb", sb)
    monkeypatch.setattr("problem1_rag.library_meta._sb", sb)
    monkeypatch.setattr("problem1_rag.audio_overview._sb", sb)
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
    monkeypatch.setattr("problem1_rag.audio_overview._sb", sb)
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
    returns a fixed spoken script (two sentences, so the
    stream has two chunks)."""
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


def _gtts_stub(calls):
    """Counting gTTS stub: each call returns distinct bytes,
    so a chunk's bytes prove which call produced it."""
    def fake(script, lang):
        calls.append((script, lang))
        return (f"MP3-{len(calls)}".encode(), "audio/mpeg")
    return fake


def _parse_sse(text):
    """[(event, payload-dict)] for one SSE body."""
    events = []
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        event = data = None
        for line in block.strip().splitlines():
            if line.startswith("event: "):
                event = line[7:].strip()
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        events.append((event, data))
    return events


def _stream(headers, topic, nb_id):
    return client.post("/notebooks/audio-overview/stream",
                       headers=headers,
                       json={"topic": topic, "notebook_id": nb_id})


# --- 1. Script cap -------------------------------------------------


def test_script_cap_is_800(llm_env, monkeypatch):
    _fake, _sb, calls = llm_env
    gtts_calls = []
    monkeypatch.setattr(ao, "_synthesize_gtts",
                        _gtts_stub(gtts_calls))
    nb_id = _seed_notebook(A)
    r = client.post(f"/notebooks/{nb_id}/audio-overview", headers=A)
    assert r.status_code == 200, r.text
    assert ao.SCRIPT_MAX_TOKENS == 800
    assert len(calls) == 1
    assert calls[0][1].get("max_tokens") == 800


# --- 2. Per-stage timers (log-only) --------------------------------


def test_timers_logged(llm_env, monkeypatch, caplog):
    _fake, _sb, calls = llm_env
    gtts_calls = []
    monkeypatch.setattr(ao, "_synthesize_gtts",
                        _gtts_stub(gtts_calls))
    nb_id = _seed_notebook(A)
    with caplog.at_level(logging.INFO,
                         logger="problem1_rag.audio_overview"):
        r = client.post(f"/notebooks/{nb_id}/audio-overview",
                        headers=A)
    assert r.status_code == 200, r.text
    timer_lines = [rec.message for rec in caplog.records
                   if "audio_overview timers" in rec.message]
    assert timer_lines, "no timers line logged"
    line = timer_lines[0]
    assert "endpoint=notebook-audio-overview" in line
    assert "script_ms=" in line
    assert "synth_ms=" in line
    assert "transfer_ms=" in line
    assert "context_ms=" in line
    assert "cached=False" in line


# --- 3. Existing /audio-overview behaviour unchanged --------------


def test_notebook_overview_response_unchanged(llm_env, monkeypatch):
    _fake, _sb, calls = llm_env
    gtts_calls = []
    monkeypatch.setattr(ao, "_synthesize_gtts",
                        _gtts_stub(gtts_calls))
    nb_id = _seed_notebook(A)
    r = client.post(f"/notebooks/{nb_id}/audio-overview", headers=A)
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body.keys()) == {
        "script", "language", "audio_base64", "audio_mime",
        "audio_available", "voice_path", "audio_status",
        "audio_error", "voice_engine", "voice_model",
        "voice_name", "voice_note"}
    assert body["script"] == SCRIPT_EN
    assert body["language"] == "en"
    assert body["audio_available"] is True
    assert body["audio_mime"] == "audio/mpeg"
    assert body["voice_path"] == "gtts"
    assert body["audio_status"] == "ok"
    assert body["audio_error"] is None
    assert base64.b64decode(body["audio_base64"]) == b"MP3-1"
    assert len(gtts_calls) == 1
    # The non-stream path still synthesises the whole script
    # in one gTTS call.
    assert gtts_calls[0][0] == SCRIPT_EN


# --- 4. Audio cache ------------------------------------------------


def test_notebook_cache_hit_skips_llm_and_synth(llm_env, monkeypatch):
    _fake, _sb, calls = llm_env
    gtts_calls = []
    monkeypatch.setattr(ao, "_synthesize_gtts",
                        _gtts_stub(gtts_calls))
    nb_id = _seed_notebook(A)
    first = client.post(f"/notebooks/{nb_id}/audio-overview",
                        headers=A)
    assert first.status_code == 200, first.text
    assert len(calls) == 1 and len(gtts_calls) == 1
    # The entry was written to Supabase Storage (not just
    # memory): an audio object + a manifest under the user's
    # prefix.
    # NOTE: the Bearer token in this file is the literal string
    # the harness wrote (an opaque user id — the fake treats any
    # non-service token as the user id), so the Storage prefix
    # is asserted user-agnostically: the entry is the two
    # objects under "audio-overview/".
    stored = [k for k in _fake.objects if "/audio-overview/" in k]
    assert len(stored) == 2, stored
    assert any(k.endswith(".json") for k in stored)
    assert any(k.endswith(".mp3") for k in stored)
    # Drop the memory layer: the second press must still hit,
    # via Storage — no LLM call, no synthesis.
    ao._AUDIO_CACHE_MEMORY.clear()
    second = client.post(f"/notebooks/{nb_id}/audio-overview",
                         headers=A)
    assert second.status_code == 200, second.text
    assert len(calls) == 1, "repeat press re-ran the LLM"
    assert len(gtts_calls) == 1, "repeat press re-synthesised"
    assert second.json()["script"] == first.json()["script"]
    assert second.json()["audio_base64"] == \
        first.json()["audio_base64"]


def test_cache_miss_on_different_notebook(llm_env, monkeypatch):
    _fake, _sb, calls = llm_env
    gtts_calls = []
    monkeypatch.setattr(ao, "_synthesize_gtts",
                        _gtts_stub(gtts_calls))
    nb1 = _seed_notebook(A, doc="leave.txt", text=LEAVE_TEXT)
    nb2 = _seed_notebook(A, doc="sick.txt", text=OTHER_TEXT,
                         title="Health")
    r1 = client.post(f"/notebooks/{nb1}/audio-overview", headers=A)
    r2 = client.post(f"/notebooks/{nb2}/audio-overview", headers=A)
    assert r1.status_code == 200 and r2.status_code == 200
    assert len(calls) == 2, "different docs must miss the cache"


def test_topic_overview_cache_hit(llm_env, monkeypatch):
    _fake, _sb, calls = llm_env
    gtts_calls = []
    monkeypatch.setattr(ao, "_synthesize_gtts",
                        _gtts_stub(gtts_calls))
    nb_id = _seed_notebook(A)
    payload = {"topic": "leave", "notebook_id": nb_id}
    first = client.post("/notebooks/audio-overview", headers=A,
                        json=payload)
    assert first.status_code == 200, first.text
    second = client.post("/notebooks/audio-overview", headers=A,
                         json=payload)
    assert second.status_code == 200, second.text
    assert len(calls) == 1, "repeat topic press re-ran the LLM"
    assert len(gtts_calls) == 1, "repeat topic press re-synthesised"
    assert second.json()["audio_base64"] == \
        first.json()["audio_base64"]


# --- 5. Streamed pipeline ------------------------------------------


def test_stream_emits_chunks_then_done(llm_env, monkeypatch):
    _fake, _sb, calls = llm_env
    gtts_calls = []
    monkeypatch.setattr(ao, "_synthesize_gtts",
                        _gtts_stub(gtts_calls))
    nb_id = _seed_notebook(A)
    r = _stream(A, "leave", nb_id)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(r.text)
    assert [e for e, _ in events] == ["chunk", "chunk", "done"]
    assert events[0][1]["index"] == 0
    assert events[1][1]["index"] == 1
    assert events[0][1]["mime"] == "audio/mpeg"
    assert base64.b64decode(events[0][1]["audio_b64"]) == b"MP3-1"
    assert base64.b64decode(events[1][1]["audio_b64"]) == b"MP3-2"
    assert events[2][1] == {"chunks": 2, "cached": False,
                            "script": SCRIPT_EN}
    # One gTTS call per sentence (the streaming unit), not one
    # call for the whole script.
    assert len(gtts_calls) == 2
    assert len(calls) == 1


def test_stream_cache_hit(llm_env, monkeypatch):
    _fake, _sb, calls = llm_env
    gtts_calls = []
    monkeypatch.setattr(ao, "_synthesize_gtts",
                        _gtts_stub(gtts_calls))
    nb_id = _seed_notebook(A)
    first = _stream(A, "leave", nb_id)
    assert first.status_code == 200, first.text
    assert len(calls) == 1 and len(gtts_calls) == 2
    # Drop the memory layer so the hit must come from Storage.
    ao._AUDIO_CACHE_MEMORY.clear()
    second = _stream(A, "leave", nb_id)
    assert second.status_code == 200, second.text
    assert len(calls) == 1, "repeat stream re-ran the LLM"
    assert len(gtts_calls) == 2, "repeat stream re-synthesised"
    events = _parse_sse(second.text)
    assert [e for e, _ in events] == ["chunk", "done"]
    assert events[1][1] == {"chunks": 1, "cached": True,
                            "script": SCRIPT_EN}
    assert events[0][1]["index"] == 0
    assert base64.b64decode(events[0][1]["audio_b64"]) == b"MP3-1MP3-2"


def test_stream_error_event(llm_env, monkeypatch):
    _fake, _sb, calls = llm_env
    monkeypatch.setattr(
        ao, "_synthesize_gtts",
        lambda script, lang: (_ for _ in ()).throw(
            RuntimeError("gTTS down")))
    nb_id = _seed_notebook(A)
    r = _stream(A, "leave", nb_id)
    assert r.status_code == 200, r.text
    events = _parse_sse(r.text)
    assert [e for e, _ in events] == ["error"]
    assert "gTTS" in events[0][1]["message"]


def test_stream_orpheus_first_chunk_falls_back_to_gtts(
        llm_env, monkeypatch):
    _fake, _sb, calls = llm_env
    gtts_calls = []
    monkeypatch.setattr(ao, "_synthesize_gtts",
                        _gtts_stub(gtts_calls))
    orpheus_calls = []
    monkeypatch.setattr(
        ao, "_orpheus_config",
        lambda lang: {"api_key": "k", "model": "m", "voice": "v"})
    monkeypatch.setattr(ao, "try_consume", lambda model: True)

    def _fail_chunk(api_key, model, voice, text, timeout):
        orpheus_calls.append(text)
        raise RuntimeError("Orpheus TTS HTTP 429")

    monkeypatch.setattr(ao, "_orpheus_request_chunk", _fail_chunk)
    nb_id = _seed_notebook(A)
    r = _stream(A, "leave", nb_id)
    assert r.status_code == 200, r.text
    events = _parse_sse(r.text)
    # Orpheus failed on the first chunk, before anything was
    # emitted, so the whole script fell back to gTTS in one
    # voice — no error event, no mixed voices.
    assert [e for e, _ in events] == ["chunk", "chunk", "done"]
    assert events[2][1] == {"chunks": 2, "cached": False,
                            "script": SCRIPT_EN}
    assert len(orpheus_calls) == 1
    assert len(gtts_calls) == 2


# --- 6. Stream errors before the stream starts ---------------------


def test_stream_empty_topic_400(llm_env):
    r = client.post("/notebooks/audio-overview/stream",
                    headers=A, json={"topic": "  "})
    assert r.status_code == 400


def test_stream_anonymous_503(anon_env):
    r = client.post("/notebooks/audio-overview/stream",
                    headers=A, json={"topic": "leave"})
    assert r.status_code == 503


def test_stream_empty_script_502(llm_env, monkeypatch):
    _fake, _sb, calls = llm_env
    monkeypatch.setattr(ao.llm, "chat", lambda m, **kw: "")
    nb_id = _seed_notebook(A)
    r = _stream(A, "leave", nb_id)
    assert r.status_code == 502

