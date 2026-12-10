"""Fix round §89, defect 1 — a flashcard Listen must play
exactly that card's own text.

Live evidence (6f4f750 verification, step 6): chat flashcards
about the water cycle rendered with a Listen button; pressing
it played audio, but the audio was the AI Engineer roadmap
overview text from the previous step, while the card asked
about Stephen Oommen's TEDxUNYP talk.

Diagnosis (see web/index.html): the /tts request was
faithful — the endpoint synthesises exactly the text it
receives, with no cache — and the deck handler passes the
current card's own side. The staleness was on the playback
side (an untracked Audio per click, a still-playing overview
player nothing ever paused). These tests pin the server half
of the contract so a regression there is caught too: two
different card texts must produce two different audio
payloads, each payload must BE its own text's audio, and
consecutive requests must not leak state into each other.
The client half (pause/stop, per-card payloads in the UI)
is pinned by harness checks 200–204.

Also pinned here: the off-topic card 1 of 10 — the
generation prompt now binds every card to the requested
topic and allows fewer cards rather than off-topic padding.

All tests use the in-memory FakeSupabase from
test_supabase_store.py and stub the Orpheus HTTP seam: no
network, no real project, no real Groq call.
"""
import io
import json
import sys
import wave
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import flashcards as fc
from problem1_rag import tts
from tests.problem1_rag.test_supabase_store import (
    FakeSupabase, _store_with_fake)

app = FastAPI()
app.include_router(tts.router)
client = TestClient(app)

A = {"Authorization": "Bearer user-a"}

# The two live card texts: the card the verifier SAW (the
# TEDx question) and the audio it HEARD (the overview text)
# must never be confused — each /tts call speaks only the
# text it was given.
CARD_QUESTION = "What did Stephen Oommen talk about in his TEDxUNYP talk?"
OVERVIEW_TEXT = ("with Python, APIs, RAG, Docker, Cloud Services, "
                 "and Basic Evaluation Methods")


@pytest.fixture
def groq_env(monkeypatch):
    """Fake Supabase + auth ENABLED + a Groq LLM endpoint, so
    _orpheus_config() resolves — the same wiring as
    test_tts.py's groq_env."""
    fake = FakeSupabase()
    _store_with_fake(fake)
    monkeypatch.setenv("SUPABASE_URL", "https://fake.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "test-anon-key")
    monkeypatch.setenv("LLM_BASE_URL",
                       "https://api.groq.com/openai/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-groq-key")
    monkeypatch.setenv("LLM_MODEL", "qwen/qwen3-32b")
    auth_client = httpx.Client(
        transport=httpx.MockTransport(fake.handler),
        base_url="https://fake.supabase.co")
    monkeypatch.setattr("problem1_rag.auth._client", auth_client)
    monkeypatch.setattr("problem1_rag.auth._cache", {})
    yield fake


def _wav_for_text(text):
    """A valid WAV whose frames ARE the text (UTF-8, padded
    to an even length for 16-bit samples) — so the payload a
    /tts call returns can be decoded back to the exact text
    it was asked to speak."""
    raw = text.encode("utf-8")
    if len(raw) % 2:
        raw += b"\x00"
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(raw)
    return buf.getvalue()


def _text_of_wav(data):
    """The text encoded in a _wav_for_text WAV."""
    with wave.open(io.BytesIO(data), "rb") as wav:
        frames = wav.readframes(wav.getnframes())
    return frames.rstrip(b"\x00").decode("utf-8")


def _stub_orpheus_text_audio(monkeypatch):
    """Stub the Orpheus HTTP seam: returns a WAV encoding the
    requested text, and records every call in order."""
    seen = []

    def _fake_chunk(api_key, model, voice, text, timeout):
        seen.append({"model": model, "voice": voice, "text": text})
        return _wav_for_text(text)

    monkeypatch.setattr(tts, "_orpheus_request_chunk", _fake_chunk)
    monkeypatch.setattr(
        tts, "_synthesize_gtts",
        lambda script, lang: (_ for _ in ()).throw(
            AssertionError("gTTS called despite Orpheus success")))
    return seen


def _speak(text):
    import base64
    r = client.post("/tts", headers=A, json={"text": text})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["audio_available"] is True
    assert body["voice_path"] == "orpheus"
    return body, base64.b64decode(body["audio_base64"])


def test_tts_two_cards_two_different_audio_payloads(groq_env,
                                                    monkeypatch):
    """The live defect, server-side: the card's question and
    the overview text must produce two different audio
    payloads, each decoding to its own text — never the other
    text's audio, never one shared/stale payload."""
    seen = _stub_orpheus_text_audio(monkeypatch)
    _body1, audio1 = _speak(CARD_QUESTION)
    _body2, audio2 = _speak(OVERVIEW_TEXT)
    assert audio1 != audio2
    assert _text_of_wav(audio1) == CARD_QUESTION
    assert _text_of_wav(audio2) == OVERVIEW_TEXT
    assert [s["text"] for s in seen] == [CARD_QUESTION, OVERVIEW_TEXT]
    assert len(seen) == 2


def test_tts_same_text_twice_same_audio_no_state_leak(
        groq_env, monkeypatch):
    """Consecutive requests do not leak state: the same card
    text spoken twice returns the same audio, and the second
    call still synthesises its own text (no stale payload
    from the previous request)."""
    seen = _stub_orpheus_text_audio(monkeypatch)
    _b1, audio1 = _speak(CARD_QUESTION)
    _b2, audio2 = _speak(CARD_QUESTION)
    assert audio1 == audio2
    assert _text_of_wav(audio2) == CARD_QUESTION
    assert [s["text"] for s in seen] == [CARD_QUESTION, CARD_QUESTION]


def _capture_llm(monkeypatch):
    """Stub fc.llm.chat: records the messages and returns a
    canned two-card deck. Returns (calls, fake)."""
    calls = []

    def _fake_chat(messages, **kw):
        calls.append((messages, kw))
        return json.dumps({"cards": [
            {"question": "What is evaporation?",
             "answer": "Water turning into vapour."},
            {"question": "What is condensation?",
             "answer": "Vapour turning into liquid."}]})

    monkeypatch.setattr(fc.llm, "chat", _fake_chat)
    return calls


def test_flashcard_prompt_binds_every_card_to_topic(monkeypatch):
    """The off-topic card 1 of 10: a topic deck's system
    prompt must name the topic in an every-card rule and
    allow fewer cards rather than off-topic padding — so a
    deck about 'water cycle' cannot open with a card about
    an unrelated TEDx talk pulled in from another document."""
    calls = _capture_llm(monkeypatch)
    cards = fc._generate_cards_from_text(
        "Water evaporates from seas. Vapour condenses.",
        False, 10, topic="water cycle")
    assert len(cards) == 2
    system = calls[0][0][0]["content"]
    assert "about water cycle" in system
    assert "up to 10 flashcards" in system
    assert "Every card must be about water cycle" in system
    assert "write fewer cards rather than padding the deck" \
        in system


def test_flashcard_prompt_without_topic_unchanged(monkeypatch):
    """No topic (the Studio-tab whole-notebook deck) keeps
    the old wording exactly — 'exactly N flashcards' and no
    topic rule — so the existing tests pinning that prompt
    keep passing."""
    calls = _capture_llm(monkeypatch)
    cards = fc._generate_cards_from_text(
        "Annual leave is 21 days.", False, 10, topic=None)
    assert len(cards) == 2
    system = calls[0][0][0]["content"]
    assert "exactly 10 flashcards" in system
    assert "Every card must be about" not in system
    assert "up to 10 flashcards" not in system
