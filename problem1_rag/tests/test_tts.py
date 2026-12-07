"""Decision 86 tests — POST /tts (short-text Orpheus speech).

The endpoint speaks one short text (voice-mode replies,
flashcard fronts/backs) with the server Orpheus voice: one
text, one request, capped at the Orpheus per-request limit
(200 characters). Anything longer is a 400 and the caller
speaks it with the browser voice instead.

All tests use the in-memory FakeSupabase from
test_supabase_store.py: no network, no real project. A Bearer
token IS the fake user id. The Orpheus HTTP seam is stubbed
the same way as test_audio_overview.py: _orpheus_request_chunk
is monkeypatched on the tts module (tts calls the imported
audio_overview helpers through its own namespace, so the
stub records the real model/voice routing), and gTTS is
stubbed per test. No test calls the real Groq speech
endpoint — the wired path is live-verified after push (both
models verified live 2026-12-06 ~16:46 EET).

Honest limit (same as decision 70): true RLS enforcement can
only be proven against the live project — the fake enforces
the same owner checks in Python as a test-double of the
policies. /tts itself touches no Supabase table.
"""
import io
import sys
import wave
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import audio_overview as ao
from problem1_rag import tts
from problem1_rag.tests.test_supabase_store import (
    FakeSupabase, _store_with_fake)

# Same pattern as test_audio_overview.py: a minimal app with
# just the router under test.
app = FastAPI()
app.include_router(tts.router)
client = TestClient(app)

A = {"Authorization": "Bearer user-a"}

SHORT_EN = "The answer is 4."
SHORT_AR = "الإجابة هي 4."


@pytest.fixture
def tts_env(monkeypatch):
    """Fake Supabase + auth ENABLED, wired into auth — the
    same wiring as test_audio_overview.py's ao_env, minus the
    notebook store (this endpoint touches no table)."""
    fake = FakeSupabase()
    _store_with_fake(fake)
    monkeypatch.setenv("SUPABASE_URL", "https://fake.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "test-anon-key")
    auth_client = httpx.Client(
        transport=httpx.MockTransport(fake.handler),
        base_url="https://fake.supabase.co")
    monkeypatch.setattr("problem1_rag.auth._client", auth_client)
    monkeypatch.setattr("problem1_rag.auth._cache", {})
    yield fake


@pytest.fixture
def anon_env(monkeypatch):
    """Fake Supabase wired in, auth DISABLED (no env vars)."""
    fake = FakeSupabase()
    _store_with_fake(fake)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    auth_client = httpx.Client(
        transport=httpx.MockTransport(fake.handler),
        base_url="https://fake.supabase.co")
    monkeypatch.setattr("problem1_rag.auth._client", auth_client)
    monkeypatch.setattr("problem1_rag.auth._cache", {})
    yield fake


@pytest.fixture
def groq_env(tts_env, monkeypatch):
    """tts_env + a Groq LLM endpoint, so _orpheus_config()
    resolves: the same key drives text and voice (the asr.py
    pattern). No real key, no network — the speech call
    itself is still stubbed per test."""
    monkeypatch.setenv("LLM_BASE_URL",
                       "https://api.groq.com/openai/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-groq-key")
    monkeypatch.setenv("LLM_MODEL", "qwen/qwen3-32b")
    yield tts_env


def _wav_bytes(frames=100, rate=24000):
    """A minimal valid WAV (mono 16-bit silence) — what the
    Orpheus stub returns."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x00" * frames)
    return buf.getvalue()


def _stub_orpheus(monkeypatch, fail_error=None):
    """Stub the Orpheus HTTP seam: returns a valid WAV and
    records every call (api_key, model, voice, text).
    fail_error makes it raise instead — a 429, a terms error,
    a transport error, any of them. Returns the recorded
    calls."""
    seen = []

    def _fake_chunk(api_key, model, voice, text, timeout):
        seen.append({"api_key": api_key, "model": model,
                     "voice": voice, "text": text,
                     "timeout": timeout})
        if fail_error is not None:
            raise RuntimeError(fail_error)
        return _wav_bytes()

    monkeypatch.setattr(tts, "_orpheus_request_chunk", _fake_chunk)
    return seen


def _stub_gtts_fails_if_called(monkeypatch):
    """gTTS must NOT be called when Orpheus succeeds — prove
    it by raising if it is."""
    def _fake_gtts(script, lang):
        raise AssertionError("gTTS called despite Orpheus success")

    monkeypatch.setattr(tts, "_synthesize_gtts", _fake_gtts)


def _speak(headers, text, lang=None):
    body = {"text": text}
    if lang is not None:
        body["lang"] = lang
    return client.post("/tts", headers=headers, json=body)


def test_tts_cap_is_the_orpheus_per_request_cap():
    """The budget rule, pinned as a constant: one text, one
    request, at most the 200 characters Groq accepts per
    Orpheus request."""
    assert tts.TTS_MAX_CHARS == 200
    assert tts.TTS_MAX_CHARS == ao.ORPHEUS_MAX_INPUT_CHARS


def test_tts_short_english_spoken_by_orpheus_autumn(groq_env,
                                                    monkeypatch):
    """Orpheus first: a short English reply is spoken by
    Orpheus (WAV, voice_path=orpheus), gTTS is never called,
    and the English model + voice are the parent-probed
    defaults — orpheus-v1-english, voice autumn (NOT troy:
    §86 corrected worker 8's default)."""
    seen = _stub_orpheus(monkeypatch)
    _stub_gtts_fails_if_called(monkeypatch)
    r = _speak(A, SHORT_EN)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["audio_available"] is True
    assert body["audio_mime"] == "audio/wav"
    assert body["voice_path"] == "orpheus"
    assert body["language"] == "en"
    assert len(seen) == 1, seen
    assert seen[0]["model"] == "canopylabs/orpheus-v1-english"
    assert seen[0]["voice"] == "autumn"
    assert seen[0]["api_key"] == "test-groq-key"
    assert seen[0]["text"] == SHORT_EN
    import base64
    with wave.open(io.BytesIO(base64.b64decode(
            body["audio_base64"])), "rb") as wav:
        assert wav.getnframes() == 100
        assert (wav.getnchannels(), wav.getsampwidth(),
                wav.getframerate()) == (1, 2, 24000)


def test_tts_arabic_uses_arabic_model_and_fahad(groq_env,
                                                monkeypatch):
    """Language routing with no lang given: an Arabic text is
    detected from the text itself and uses the Arabic (Saudi)
    model and voice, not the English ones."""
    seen = _stub_orpheus(monkeypatch)
    _stub_gtts_fails_if_called(monkeypatch)
    r = _speak(A, SHORT_AR)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["language"] == "ar"
    assert body["voice_path"] == "orpheus"
    assert body["audio_mime"] == "audio/wav"
    assert len(seen) == 1, seen
    assert seen[0]["model"] == "canopylabs/orpheus-arabic-saudi"
    assert seen[0]["voice"] == "fahad"
    assert seen[0]["text"] == SHORT_AR


def test_tts_explicit_lang_wins_over_detection(groq_env,
                                               monkeypatch):
    """An explicit lang is honoured even when the text carries
    no letter of that script (a digits-only reply in a voice
    conversation whose language the client already knows)."""
    seen = _stub_orpheus(monkeypatch)
    _stub_gtts_fails_if_called(monkeypatch)
    r = _speak(A, "42", lang="ar")
    assert r.status_code == 200, r.text
    assert r.json()["language"] == "ar"
    assert seen[0]["model"] == "canopylabs/orpheus-arabic-saudi"


def test_tts_orpheus_429_falls_back_to_gtts(groq_env, monkeypatch):
    """A 429 from Orpheus (the binding cap: 100 requests/day,
    10 RPM per model) falls back to gTTS for the whole text —
    voice_path=gtts, MP3 audio — and the request still
    answers 200."""
    _stub_orpheus(monkeypatch, fail_error=(
        "Orpheus TTS HTTP 429: rate limit exceeded"))
    monkeypatch.setattr(
        tts, "_synthesize_gtts",
        lambda script, lang: (b"fake-mp3-bytes", "audio/mpeg"))
    r = _speak(A, SHORT_EN)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["audio_available"] is True
    assert body["audio_mime"] == "audio/mpeg"
    assert body["voice_path"] == "gtts"
    import base64
    assert base64.b64decode(body["audio_base64"]) == b"fake-mp3-bytes"


def test_tts_orpheus_terms_error_falls_back_to_gtts(groq_env,
                                                    monkeypatch):
    """HTTP 400 model_terms_required falls back to gTTS the
    same way (the gate is gone — terms were accepted and both
    models verified live 2026-12-06 — but the fallback
    stays)."""
    _stub_orpheus(monkeypatch, fail_error=(
        "Orpheus TTS HTTP 400: {\"error\": {\"code\": "
        "\"model_terms_required\"}}"))
    monkeypatch.setattr(
        tts, "_synthesize_gtts",
        lambda script, lang: (b"fake-mp3-bytes", "audio/mpeg"))
    r = _speak(A, SHORT_EN)
    assert r.status_code == 200, r.text
    assert r.json()["voice_path"] == "gtts"


def test_tts_both_server_voices_down_uses_client_voice(groq_env,
                                                       monkeypatch):
    """Orpheus AND gTTS failing never fails the request: 200
    with audio_available=false and voice_path="client" — but
    §91: the failure is REPORTED (audio_status="failed" with
    the cause from each voice), not silently degraded to the
    browser voice. The client must show the error, not
    auto-play SpeechSynthesis as if it were the feature."""
    _stub_orpheus(monkeypatch, fail_error="Orpheus down")
    monkeypatch.setattr(
        tts, "_synthesize_gtts",
        lambda script, lang: (_ for _ in ()).throw(
            RuntimeError("gTTS down")))
    r = _speak(A, SHORT_EN)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["audio_available"] is False
    assert body["audio_base64"] is None
    assert body["audio_mime"] is None
    assert body["voice_path"] == "client"
    assert body["audio_status"] == "failed", body
    assert "orpheus_failed" in body["audio_error"], body
    assert "gtts_failed" in body["audio_error"], body
    assert body["voice_engine"] == "client", body
    assert body["voice_model"] is None, body
    assert body["voice_name"] is None, body


def test_tts_skips_orpheus_without_groq(tts_env, monkeypatch):
    """No Groq endpoint (another provider, or none): Orpheus
    is never attempted — the stub raises if it is — and gTTS
    speaks instead."""
    def _never_called(api_key, model, voice, text, timeout):
        raise AssertionError("Orpheus called without a Groq endpoint")

    monkeypatch.setattr(tts, "_orpheus_request_chunk", _never_called)
    monkeypatch.setattr(
        tts, "_synthesize_gtts",
        lambda script, lang: (b"fake-mp3-bytes", "audio/mpeg"))
    r = _speak(A, SHORT_EN)
    assert r.status_code == 200, r.text
    assert r.json()["voice_path"] == "gtts"


def test_tts_over_cap_is_400(groq_env, monkeypatch):
    """A text over the 200-character cap is a 400 — the
    caller speaks it with the browser voice instead of
    spending many Orpheus requests on one reply. Orpheus is
    never attempted."""
    def _never_called(api_key, model, voice, text, timeout):
        raise AssertionError("Orpheus called for an over-cap text")

    monkeypatch.setattr(tts, "_orpheus_request_chunk", _never_called)
    r = _speak(A, "x" * 201)
    assert r.status_code == 400, r.text
    assert "200" in r.json()["detail"]
    # Exactly at the cap is fine.
    seen = _stub_orpheus(monkeypatch)
    r = _speak(A, "y" * 200)
    assert r.status_code == 200, r.text
    assert len(seen) == 1


def test_tts_empty_is_400(groq_env):
    """Empty (or whitespace-only) text is a 400."""
    assert _speak(A, "").status_code == 400
    assert _speak(A, "   ").status_code == 400


def test_tts_anonymous_is_503(anon_env):
    """Anonymous (auth unconfigured): 503, like the audio
    overview — the caller falls back to the browser voice."""
    r = _speak({}, SHORT_EN)
    assert r.status_code == 503, r.text


def test_tts_hung_synthesis_still_answers(monkeypatch, groq_env):
    """A synthesis backend that never answers (blocked
    network) must not hang the request: the bounded wait
    expires and the endpoint answers audio_available=false.
    The timeout is shortened for the test."""
    monkeypatch.setattr(tts, "TTS_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(
        tts, "_synthesize_short_orpheus",
        lambda text, lang: __import__("time").sleep(5))
    monkeypatch.setattr(
        tts, "_synthesize_gtts",
        lambda script, lang: __import__("time").sleep(5))
    import time
    started = time.monotonic()
    r = _speak(A, SHORT_EN)
    elapsed = time.monotonic() - started
    assert r.status_code == 200, r.text
    assert r.json()["audio_available"] is False
    assert r.json()["voice_path"] == "client"
    # §91: the timeout is a reported failure, not a silent
    # fallback — the error names the timeout.
    assert r.json()["audio_status"] == "failed", r.json()
    assert "timed_out" in r.json()["audio_error"], r.json()
    assert elapsed < 5, elapsed
