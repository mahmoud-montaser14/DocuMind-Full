"""§97 (Task 2) — STT language plumbing, server half.

Live failure: the user spoke Arabic ("السلام عليكم، كيف
شخبارك...") and the app heard Latin transliteration
("Salaamu alaikum, kíf shagbarak..."). The language hint
never reached the recogniser: the endpoints took no
language, Groq got no `language` form field, and the local
faster-whisper call got none either. Now an optional
`language` rides from the form field into BOTH providers —
Groq's `language` field and faster-whisper's `language`
parameter — and absent/invalid stays auto-detect (fail-open,
never a 400). The hint only steers recognition; the
transcript's script is never relabelled or post-edited.
"""
import io
import sys
import wave
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem2_audio import asr, separate
from problem2_audio.app import JOBS_DIR, UPLOADS_DIR, router as audio_router

app = FastAPI()
app.include_router(audio_router)
client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_uploads():
    before = set(UPLOADS_DIR.iterdir()) if UPLOADS_DIR.exists() else set()
    before_jobs = set(JOBS_DIR.iterdir()) if JOBS_DIR.exists() else set()
    yield
    if UPLOADS_DIR.exists():
        for p in UPLOADS_DIR.iterdir():
            if p not in before and p.is_file():
                p.unlink()
    if JOBS_DIR.exists():
        for p in JOBS_DIR.iterdir():
            if p not in before_jobs and p.is_file():
                p.unlink()


def _make_wav_bytes(seconds=1, freq=440):
    import math
    import struct
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        frames = bytearray()
        for i in range(seconds * 8000):
            sample = int(8000 * math.sin(2 * math.pi * freq * i / 8000))
            frames += struct.pack("<h", sample)
        wav.writeframes(bytes(frames))
    return buf.getvalue()


def _groq_env(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-groq-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


class _FakeGroqResp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


# --- 1. validate_language -------------------------------------------------


@pytest.mark.parametrize("value,expected", [
    ("ar", "ar"),
    ("AR", "ar"),
    (" ar ", "ar"),
    ("en", "en"),
    ("EN", "en"),
    ("", None),
    (None, None),
    ("arabic", None),
    ("ar-EG", None),
    ("a", None),
    ("eng", None),
    ("12", None),
])
def test_validate_language_cases(value, expected):
    assert asr.validate_language(value) == expected


# --- 2. Groq call carries the hint ----------------------------------------


def test_groq_call_carries_language(monkeypatch, tmp_path):
    """The live fix at the provider boundary: with language="ar"
    the Groq form carries language=ar; without one the field is
    absent (auto-detect, as before). The audio is a synthesized
    tone in tmp_path — the test proves the plumbing, not the
    recogniser, so it never depends on a sample file."""
    _groq_env(monkeypatch)
    wav_path = tmp_path / "note.wav"
    wav_path.write_bytes(_make_wav_bytes())
    seen = {}

    def _capture(url, headers=None, files=None, data=None, timeout=None):
        seen["data"] = dict(data)
        return _FakeGroqResp({"text": "مرحبا",
                              "segments": []})

    monkeypatch.setattr("problem2_audio.asr.httpx.post", _capture)
    result = asr.transcribe_via_groq(str(wav_path), language="ar")
    assert result["transcript"] == "مرحبا", result
    assert seen["data"]["language"] == "ar", seen["data"]
    result = asr.transcribe_via_groq(str(wav_path), language=None)
    assert "language" not in seen["data"], seen["data"]
    result = asr.transcribe_via_groq(str(wav_path), language="arabic")
    assert "language" not in seen["data"], seen["data"]


# --- 3. Local faster-whisper call carries the hint -------------------------


class _FakeSegment:
    def __init__(self):
        self.start = 0.0
        self.end = 1.0
        self.text = "مرحبا"
        self.avg_logprob = -0.1
        self.words = []


class _FakeModel:
    def __init__(self):
        self.calls = []

    def transcribe(self, path, **kwargs):
        self.calls.append((path, kwargs))
        return ([_FakeSegment()], None)


def test_local_model_call_carries_language(monkeypatch, tmp_path):
    """The same hint on the local path: faster-whisper's
    `language` parameter gets "ar" when set, None (auto-detect)
    when absent — the transcript is never relabelled either
    way."""
    model = _FakeModel()
    monkeypatch.setattr("problem2_audio.asr._load_model",
                        lambda: model)
    wav_path = tmp_path / "note.wav"
    wav_path.write_bytes(_make_wav_bytes())
    result = asr.transcribe_file(str(wav_path),
                                 language="ar")
    assert result["transcript"] == "مرحبا", result
    assert len(model.calls) == 1
    assert model.calls[0][1]["language"] == "ar", model.calls[0][1]
    asr.transcribe_file(str(wav_path),
                        language=None)
    assert model.calls[1][1]["language"] is None, model.calls[1][1]
    asr.transcribe_file(str(wav_path),
                        language="AR")
    assert model.calls[2][1]["language"] == "ar", model.calls[2][1]


def test_transcribe_dispatch_passes_language_to_local(monkeypatch, tmp_path):
    """The dispatcher (no Groq configured) forwards the hint to
    the local call instead of dropping it."""
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    seen = {}

    def _fake_file(path, threshold=None, language=None):
        seen["language"] = language
        return {"transcript": "x", "segments": [],
                "transcription_time_s": 0.1,
                "model": "faster-whisper-small"}

    monkeypatch.setattr("problem2_audio.asr.transcribe_file",
                        _fake_file)
    wav_path = tmp_path / "note.wav"
    wav_path.write_bytes(_make_wav_bytes())
    asr.transcribe(str(wav_path), language="ar")
    assert seen["language"] == "ar", seen
    asr.transcribe(str(wav_path))
    assert seen["language"] is None, seen


# --- 4. Separated path carries the hint to every track ---------------------


def test_separated_path_carries_language(monkeypatch, tmp_path):
    """The overlap path transcribes each track locally: the hint
    must reach every track's call, not just the first."""
    seen = []

    def _fake_file(path, threshold=None, language=None):
        seen.append(language)
        return {"transcript": "track", "segments": [],
                "transcription_time_s": 0.1,
                "model": "faster-whisper-small"}

    monkeypatch.setattr("problem2_audio.asr.transcribe_file",
                        _fake_file)
    monkeypatch.setattr(
        "problem2_audio.separate.separate_file",
        lambda path: [path, path])
    wav_path = tmp_path / "note.wav"
    wav_path.write_bytes(_make_wav_bytes())
    result = separate.transcribe_separated(
        str(wav_path), language="ar")
    assert seen == ["ar", "ar"], seen
    assert result["transcript"] == "track track", result


# --- 5. Endpoints: form field in, echo out ---------------------------------


def _mock_transcribe(monkeypatch):
    """Mock the recogniser (both endpoints share it) and the
    notes LLM, so the test proves the plumbing, not the model."""
    seen = {}

    def _fake(path, language=None, **kwargs):
        seen["language"] = language
        return {"transcript": "السلام عليكم",
                "segments": [{"start_s": 0.0, "end_s": 1.0,
                              "text": "السلام عليكم",
                              "confidence": 0.9, "unclear": False,
                              "words": []}],
                "transcription_time_s": 0.1,
                "model": "groq-whisper-large-v3-turbo"}

    monkeypatch.setattr("problem2_audio.asr.transcribe", _fake)
    monkeypatch.setattr("problem2_audio.llm.available", lambda: False)
    return seen


def test_upload_language_field_reaches_transcriber(monkeypatch):
    """POST /audio/upload with language=ar: the response echoes
    language "ar" and the recogniser was called with "ar". An
    invalid hint ("arabic") and an absent one both echo null
    and call the recogniser with None (auto-detect) — never a
    400."""
    seen = _mock_transcribe(monkeypatch)
    wav = _make_wav_bytes()
    r = client.post("/audio/upload",
                    files={"file": ("note.wav", wav, "audio/wav")},
                    data={"language": "ar"})
    assert r.status_code == 200, r.text
    assert r.json()["language"] == "ar", r.json()
    assert seen["language"] == "ar", seen
    r = client.post("/audio/upload",
                    files={"file": ("note.wav", wav, "audio/wav")},
                    data={"language": "arabic"})
    assert r.status_code == 200, r.text
    assert r.json()["language"] is None, r.json()
    assert seen["language"] is None, seen
    r = client.post("/audio/upload",
                    files={"file": ("note.wav", wav, "audio/wav")})
    assert r.status_code == 200, r.text
    assert r.json()["language"] is None, r.json()
    assert seen["language"] is None, seen


def test_jobs_sync_language_field_reaches_transcriber(monkeypatch):
    """POST /audio/jobs with AUDIO_SYNC=1 and language=ar: the
    finished job's result echoes language "ar" and the
    recogniser was called with "ar"."""
    monkeypatch.setenv("AUDIO_SYNC", "1")
    seen = _mock_transcribe(monkeypatch)
    wav = _make_wav_bytes()
    r = client.post("/audio/jobs",
                    files={"file": ("note.wav", wav, "audio/wav")},
                    data={"language": "ar"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "done", body
    assert body["result"]["language"] == "ar", body
    assert seen["language"] == "ar", seen
    assert body["language"] == "ar", body
