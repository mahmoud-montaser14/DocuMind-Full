"""§98 — server/RAG fix round, audio side.

One regression test per fix (mocked/offline, HF_HUB_OFFLINE=1).
Covers: the STT hint-confidence fallback (F-08, local and
Groq paths), and the WAV magic-bytes check (N-17). W-01's
measured WERs are reported in section98-rag.md, not asserted
here — no model run belongs in a unit test.
"""
import io
import sys
import wave
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem2_audio import asr
from problem2_audio.audio import (
    AudioValidationError, validate_wav)


class _FakeWord:
    def __init__(self, word, probability):
        self.word = word
        self.start = 0.0
        self.end = 0.5
        self.probability = probability


class _FakeSegment:
    def __init__(self, text, avg_logprob):
        self.text = text
        self.start = 0.0
        self.end = 1.0
        self.avg_logprob = avg_logprob
        self.words = [_FakeWord(text.strip(), 0.9)]


class _FakeModel:
    """A faster-whisper stand-in: confidence depends on the
    language it is asked to decode in — the wrong hint decodes
    badly, auto-detect decodes well."""

    def __init__(self):
        self.languages = []

    def transcribe(self, path, beam_size=1, word_timestamps=True,
                   language=None, **kwargs):
        self.languages.append(language)
        if language == "ar":
            # The wrong hint: low confidence, wrong script.
            segments = [_FakeSegment("marhaba wrong", -2.0)]
        else:
            segments = [_FakeSegment("hello world", -0.1)]
        return iter(segments), None


def test_hint_fallback_retries_with_auto_detect(monkeypatch):
    """A low-confidence hint decode (mean confidence 0.14)
    is retried with auto-detect, and the better result is
    kept — with language_used "auto" and fallback True."""
    model = _FakeModel()
    monkeypatch.setattr(asr, "_load_model", lambda: model)
    out = asr.transcribe_file("fake.wav", language="ar")
    assert out["transcript"] == "hello world"
    assert out["language_used"] == "auto"
    assert out["language_fallback"] is True
    assert model.languages == ["ar", None]


def test_confident_hint_is_not_retried(monkeypatch):
    """A confident hint decode costs exactly one call — no
    retry, language_used names the hint."""
    model = _FakeModel()
    monkeypatch.setattr(asr, "_load_model", lambda: model)
    out = asr.transcribe_file("fake.wav", language="en")
    assert out["transcript"] == "hello world"
    assert out["language_used"] == "en"
    assert out["language_fallback"] is False
    assert model.languages == ["en"]


def test_no_hint_means_auto_without_fallback(monkeypatch):
    """No hint at all decodes auto-detect once, with no
    fallback bookkeeping to do."""
    model = _FakeModel()
    monkeypatch.setattr(asr, "_load_model", lambda: model)
    out = asr.transcribe_file("fake.wav")
    assert out["language_used"] == "auto"
    assert out["language_fallback"] is False
    assert model.languages == [None]


class _GroqResp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def _groq_config():
    return {"base_url": "https://api.groq.com/openai/v1",
            "api_key": "k", "model": "whisper-large-v3-turbo"}


def test_groq_hint_fallback(monkeypatch, tmp_path):
    """The Groq path retries a low-confidence hint decode
    with auto-detect — and the retry omits the language form
    field, so Groq actually auto-detects."""
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"fake-audio")
    sent = []

    def _fake_post(url, headers=None, files=None, data=None,
                   timeout=None):
        sent.append(dict(data))
        if data.get("language") == "ar":
            payload = {"text": "wrong",
                       "segments": [{"start": 0.0, "end": 1.0,
                                     "text": "wrong",
                                     "avg_logprob": -2.0}]}
        else:
            payload = {"text": "hello world",
                       "segments": [{"start": 0.0, "end": 1.0,
                                     "text": "hello world",
                                     "avg_logprob": -0.1}]}
        return _GroqResp(payload)

    monkeypatch.setattr(asr.httpx, "post", _fake_post)
    out = asr.transcribe_via_groq(str(audio), _groq_config(),
                                  language="ar")
    assert out["transcript"] == "hello world"
    assert out["language_used"] == "auto"
    assert out["language_fallback"] is True
    assert len(sent) == 2
    assert sent[0].get("language") == "ar"
    assert "language" not in sent[1]


def test_groq_no_confidence_means_no_retry(monkeypatch, tmp_path):
    """Groq's plain transcript carries no confidence, so
    there is nothing to judge — exactly one call, no retry."""
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"fake-audio")
    sent = []

    def _fake_post(url, headers=None, files=None, data=None,
                   timeout=None):
        sent.append(dict(data))
        return _GroqResp({"text": "hello world",
                          "segments": [{"start": 0.0, "end": 1.0,
                                        "text": "hello world"}]})

    monkeypatch.setattr(asr.httpx, "post", _fake_post)
    out = asr.transcribe_via_groq(str(audio), _groq_config(),
                                  language="ar")
    assert out["transcript"] == "hello world"
    assert out["language_used"] == "ar"
    assert out["language_fallback"] is False
    assert len(sent) == 1


# --- WAV magic bytes (N-17) -------------------------------------------------


def test_validate_wav_rejects_non_wav_bytes():
    """A renamed non-WAV fails on its magic bytes, before
    wave.open — with a clear message, not a parser error."""
    with pytest.raises(AudioValidationError) as exc:
        validate_wav(b"hello, not a wav file at all")
    assert "RIFF/WAVE" in str(exc.value)


def test_validate_wav_accepts_real_wav():
    """The positive control: a real WAV built by the wave
    module still validates."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(b"\x00\x00" * 8000)
    duration, is_silent = validate_wav(buf.getvalue())
    assert duration == pytest.approx(1.0)
    assert is_silent is True
