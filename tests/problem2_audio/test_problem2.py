"""Problem 2 tests — run from inside problem2_audio/ or from the
repo root: pytest -q (no LLM key needed; fallback paths).

Transcription here is REAL: faster-whisper `small` on the saved
upload, so the happy-path tests need the model (downloaded once,
~500 MB, from Hugging Face on first use). When faster-whisper is
not installed or the model cannot load, the transcription tests
skip; the validation tests (corrupt / unsupported / oversized /
empty / silence) never need the model and always run.
"""
import io
import re
import sys
import tempfile
import time
import wave
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem2_audio import asr, llm
from problem2_audio.app import JOBS_DIR, UPLOADS_DIR, router as audio_router

# §98 (N-04): slow — transcription here is REAL (faster-whisper
# `small` on saved uploads). The 2026-12-07 --durations=30 run
# over p1+p2+p3 put 24 of the 30 slowest tests in this file
# (73.5 s slowest single test; ~563 s in the top 30 alone),
# against a 1240 s whole run. The fast run (`pytest -m
# "not slow"`) excludes this file; the default run still
# includes it (markers never filter unless asked).
pytestmark = pytest.mark.slow

app = FastAPI()
app.include_router(audio_router)
client = TestClient(app)
SAMPLES_2 = Path(__file__).resolve().parents[2] / "src" / "problem2_audio" / "sample_audio"
GROUND_TRUTH = (SAMPLES_2 / "meeting-clear.txt").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def _clean_uploads():
    """Uploads are saved to disk by the endpoint: remove every file a
    test saved, so tests never leave real files in uploads/.
    Same for job_store/: persisted async jobs are test artefacts."""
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


def _saved_files():
    return list(UPLOADS_DIR.iterdir()) if UPLOADS_DIR.exists() else []


def _upload(name, content=None, mime="audio/wav"):
    if content is None:
        content = (SAMPLES_2 / name).read_bytes()
    return client.post("/audio/upload", files={"file": (name, content, mime)})


def _make_wav_bytes(seconds=1, freq=440, silent=False):
    import math
    import struct
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        frames = bytearray()
        for i in range(seconds * 8000):
            sample = 0 if silent else int(8000 * math.sin(2 * math.pi * freq * i / 8000))
            frames += struct.pack("<h", sample)
        wav.writeframes(bytes(frames))
    return buf.getvalue()


def _needs_asr():
    """Skip a test when the real ASR model cannot run here."""
    if not asr.available():
        pytest.skip("faster-whisper is not installed")
    try:
        asr._load_model()
    except asr.ASRUnavailableError as exc:
        pytest.skip(f"ASR model cannot load: {exc}")


def test_uploads_dir_is_shared_repo_root():
    """Uploads are centralized: Problem 2 saves into the same shared
    uploads/ folder at the repo root as Problem 1 (decision 9)."""
    from problem1_rag.app import UPLOADS_DIR as p1_uploads
    root = Path(__file__).resolve().parents[2]
    assert UPLOADS_DIR == root / "uploads"
    assert UPLOADS_DIR == p1_uploads


def test_upload_clear_happy_path():
    _needs_asr()
    r = _upload("meeting-clear.wav")
    assert r.status_code == 200, r.text
    body = r.json()
    assert re.fullmatch(r"\d{8}_meeting-clear\.wav", body["saved_as"]), body
    assert body["filename"] == "meeting-clear.wav"
    assert body["audio_format"] == "wav"
    assert body["duration_s"] == pytest.approx(93.4, abs=0.5)
    assert body["duration_source"] == "wav-header"
    assert "faster-whisper" in body["mode"], body
    assert "Atlas" in body["transcript"], body
    assert body["segments"], body
    notes = body["notes"]
    assert notes["key_points"], notes
    assert notes["summary"], notes
    assert notes["action_items"], notes
    assert notes["decisions"], notes
    assert notes["follow_up_questions"], notes
    # Timings: transcription and total are measured separately, and
    # the ~2-minute sample processes in well under 60 s.
    assert body["transcription_time_s"] >= 0
    assert body["processing_time_s"] >= 0
    assert body["transcription_time_s"] <= body["total_time_s"]
    assert body["processing_time_s"] <= body["total_time_s"]
    assert body["total_time_s"] < 60, body
    # Segment timestamps are real (from the model), in order, from 0.
    segments = body["segments"]
    assert segments[0]["start_s"] == 0
    assert segments[-1]["end_s"] == pytest.approx(93.4, abs=1.0)
    starts = [s["start_s"] for s in segments]
    assert starts == sorted(starts)
    assert all("confidence" in s and "unclear" in s for s in segments)


def test_clear_key_points_cover_mid_paragraph_detail():
    """Regression: the rule-based notes must pick up the two
    mid-paragraph points the old every-5th-sentence rule missed —
    the slow-loading complaint and the teaser campaign — and the
    action owners must be canonicalised (Sarah -> Sara)."""
    _needs_asr()
    r = _upload("meeting-clear.wav")
    assert r.status_code == 200, r.text
    notes = r.json()["notes"]
    joined = " ".join(notes["key_points"]).lower()
    assert "slow loading" in joined, notes["key_points"]
    assert "teaser" in joined, notes["key_points"]
    owners = [a["owner"] for a in notes["action_items"]]
    assert owners == ["Sara", "Omar", "Layla"], owners
    assert len(notes["summary"].split()) > 20, notes["summary"]


def test_sprint_generalisation_second_voice_and_script():
    """Generalisation check: a different script, a different Piper
    voice (Ryan), different people (Maya / Karim / Jon). The notes
    code was tuned on the Atlas script, so this meeting must still
    transcribe and summarise — WER under 0.15, key points covering
    the battery complaint, the offline-mode decision and the app
    store risk, and no question ever listed as an action item.
    Known limitation, pinned here: Karim is heard as "Cara" in the
    clear sprint sample — an unseen name misheard once cannot be
    fixed from the audio alone, so the owner stays "Cara"."""
    _needs_asr()
    r = _upload("sprint-clear.wav")
    assert r.status_code == 200, r.text
    body = r.json()
    score = asr.wer((SAMPLES_2 / "sprint-clear.txt").read_text(
        encoding="utf-8"), body["transcript"])
    assert score["wer"] < 0.15, score
    notes = body["notes"]
    joined = " ".join(notes["key_points"]).lower()
    assert "battery" in joined, notes["key_points"]
    assert "offline" in joined, notes["key_points"]
    assert "app store" in joined, notes["key_points"]
    owners = [a["owner"] for a in notes["action_items"]]
    assert "How" not in owners, owners
    assert not any(a["text"].strip().endswith("?")
                   for a in notes["action_items"]), notes["action_items"]
    assert "Maya" in owners, owners


def test_clear_key_points_are_tight_not_every_sentence():
    """The greedy cover must stay selective: at most 8 key points
    on the clear meeting, still covering all 6 ground-truth ideas."""
    _needs_asr()
    r = _upload("meeting-clear.wav")
    assert r.status_code == 200, r.text
    notes = r.json()["notes"]
    assert len(notes["key_points"]) <= 8, notes["key_points"]
    joined = " ".join(notes["key_points"]).lower()
    for keyword in ("slow loading", "teaser", "15 december", "49",
                    "free trial", "supplier", "backup"):
        assert keyword in joined, notes["key_points"]


def test_async_job_returns_202_and_finishes():
    """POST /audio/jobs returns 202 immediately; polling the job
    reaches done with the same result shape as /audio/upload.
    Silence is used so the job finishes fast (no ASR run)."""
    _needs_asr()
    with open(SAMPLES_2 / "silence.wav", "rb") as fh:
        r = client.post("/audio/jobs",
                        files={"file": ("silence.wav", fh, "audio/wav")})
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    assert r.json()["status"] == "queued"
    for _ in range(50):
        time.sleep(0.2)
        got = client.get(f"/audio/jobs/{job_id}")
        assert got.status_code == 200, got.text
        if got.json()["status"] == "done":
            break
    body = got.json()
    assert body["status"] == "done", body
    assert body["result"]["transcript"] == ""
    assert body["result"]["notes"]["key_points"] == []


def test_async_job_unknown_id_is_404():
    r = client.get("/audio/jobs/does-not-exist")
    assert r.status_code == 404


def test_async_job_rejects_bad_file_without_creating_job():
    r = client.post("/audio/jobs",
                    files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_sync_job_returns_completed_job(monkeypatch):
    """AUDIO_SYNC=1: POST /audio/jobs transcribes in the request
    and returns 200 with the finished job — no polling needed.
    Silence is used so no ASR run is needed (and so this test
    runs even where the model cannot load)."""
    monkeypatch.setenv("AUDIO_SYNC", "1")
    with open(SAMPLES_2 / "silence.wav", "rb") as fh:
        r = client.post("/audio/jobs",
                        files={"file": ("silence.wav", fh, "audio/wav")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "done", body
    assert body["result"]["transcript"] == ""
    assert body["result"]["notes"]["key_points"] == []
    # Polling the same job returns the same finished record.
    got = client.get(f"/audio/jobs/{body['job_id']}")
    assert got.status_code == 200, got.text
    assert got.json()["status"] == "done", got.json()


def test_sync_job_transcribes_real_audio(monkeypatch):
    """AUDIO_SYNC=1 with real speech: one request returns the
    completed job with a real transcript, key points and a
    decision — the same result polling would return."""
    _needs_asr()
    monkeypatch.setenv("AUDIO_SYNC", "1")
    t0 = time.monotonic()
    with open(SAMPLES_2 / "dialogue.wav", "rb") as fh:
        r = client.post("/audio/jobs",
                        files={"file": ("dialogue.wav", fh, "audio/wav")})
    elapsed = time.monotonic() - t0
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "done", body
    result = body["result"]
    assert "Atlas" in result["transcript"], result
    assert result["notes"]["key_points"], result
    assert result["notes"]["decisions"], result
    joined = " ".join(result["notes"]["key_points"]).lower()
    assert "15 december" in joined, result["notes"]
    assert elapsed < 60, elapsed


# --- Groq ASR (whisper-large-v3-turbo) with local small fallback ---

def _groq_env(monkeypatch):
    """Groq configured as the LLM endpoint with a usable key."""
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


def _fake_groq_post(url, headers=None, files=None, data=None,
                    timeout=None):
    """Canned Groq verbose_json answer for the dialogue clip."""
    assert url == ("https://api.groq.com/openai/v1/audio/transcriptions")
    assert headers["Authorization"] == "Bearer test-groq-key"
    assert data["model"] == "whisper-large-v3-turbo"
    assert data["response_format"] == "verbose_json"
    return _FakeGroqResp({
        "text": "Good morning, let's start the review.",
        "segments": [{"start": 0.0, "end": 2.5,
                      "text": "Good morning, let's start the review.",
                      "avg_logprob": -0.1}]})


def test_groq_asr_used_when_configured(monkeypatch):
    """With Groq as the LLM endpoint, transcription goes to Groq's
    whisper-large-v3-turbo and the verbose_json segments are mapped
    to the local shape (start/end, confidence from avg_logprob,
    unclear from the active threshold)."""
    _groq_env(monkeypatch)
    monkeypatch.setattr("problem2_audio.asr.httpx.post", _fake_groq_post)
    result = asr.transcribe(str(SAMPLES_2 / "dialogue.wav"))
    assert result["model"] == "groq-whisper-large-v3-turbo", result
    assert result["transcript"] == \
        "Good morning, let's start the review.", result
    assert len(result["segments"]) == 1, result
    seg = result["segments"][0]
    assert seg["start_s"] == 0.0 and seg["end_s"] == 2.5, seg
    assert seg["confidence"] == 0.9, seg
    assert seg["unclear"] is False, seg


def test_groq_asr_plain_json_without_segments(monkeypatch):
    """When the provider returns no segments, the whole transcript
    becomes one clear segment so the notes step still works."""
    _groq_env(monkeypatch)

    def _plain(url, headers=None, files=None, data=None, timeout=None):
        return _FakeGroqResp({"text": "Hello world."})

    monkeypatch.setattr("problem2_audio.asr.httpx.post", _plain)
    result = asr.transcribe(str(SAMPLES_2 / "dialogue.wav"))
    assert result["model"] == "groq-whisper-large-v3-turbo", result
    assert len(result["segments"]) == 1, result
    assert result["segments"][0]["text"] == "Hello world.", result
    assert result["segments"][0]["unclear"] is False, result


def test_groq_asr_falls_back_to_local_on_failure(monkeypatch):
    """A Groq failure (rate limit, outage) falls back to the local
    model instead of failing the upload."""
    _groq_env(monkeypatch)

    def _failing(url, headers=None, files=None, data=None, timeout=None):
        raise RuntimeError("connection reset")

    monkeypatch.setattr("problem2_audio.asr.httpx.post", _failing)
    local = {"transcript": "local transcript", "segments": [],
             "transcription_time_s": 0.5, "model": "faster-whisper-small"}
    monkeypatch.setattr("problem2_audio.asr.transcribe_file",
                        lambda path, threshold=None, language=None: local)
    result = asr.transcribe(str(SAMPLES_2 / "dialogue.wav"))
    assert result == local, result


def test_no_groq_config_uses_local(monkeypatch):
    """Without the Groq API (no key, or a non-Groq endpoint) the
    local model stays the default and Groq is never called."""
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    local = {"transcript": "local transcript", "segments": [],
             "transcription_time_s": 0.5, "model": "faster-whisper-small"}
    monkeypatch.setattr("problem2_audio.asr.transcribe_file",
                        lambda path, threshold=None, language=None: local)

    def _must_not_run(*args, **kwargs):
        raise AssertionError("Groq must not be called")

    monkeypatch.setattr("problem2_audio.asr.httpx.post", _must_not_run)
    assert asr.transcribe(str(SAMPLES_2 / "dialogue.wav")) == local
    assert asr.groq_asr_config() is None


def test_non_groq_endpoint_uses_local(monkeypatch):
    """A Gemini endpoint with a key is not Groq: ASR stays local."""
    monkeypatch.setenv(
        "LLM_BASE_URL",
        "https://generativelanguage.googleapis.com/v1beta/openai/")
    monkeypatch.setenv("LLM_API_KEY", "test-gemini-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert asr.groq_asr_config() is None


def test_sync_job_uses_groq_when_configured(monkeypatch):
    """End to end (mic path): AUDIO_SYNC=1 with Groq configured
    transcribes via Groq and labels the job groq-whisper-large-v3-turbo."""
    _groq_env(monkeypatch)
    monkeypatch.setenv("AUDIO_SYNC", "1")
    monkeypatch.setattr("problem2_audio.asr.httpx.post", _fake_groq_post)
    monkeypatch.setattr("problem2_audio.llm.available", lambda: False)
    with open(SAMPLES_2 / "dialogue.wav", "rb") as fh:
        r = client.post("/audio/jobs",
                        files={"file": ("dialogue.wav", fh, "audio/wav")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "done", body
    result = body["result"]
    assert result["asr_model"] == "groq-whisper-large-v3-turbo", result
    assert result["transcript"] == \
        "Good morning, let's start the review.", result
    assert "groq-whisper-large-v3-turbo" in result["mode"], result
    assert len(result["segments"]) == 1, result


def test_sync_flag_off_keeps_async_202(monkeypatch):
    """AUDIO_SYNC=0 keeps the old behaviour: 202 immediately and
    the background thread finishes the job."""
    monkeypatch.setenv("AUDIO_SYNC", "0")
    with open(SAMPLES_2 / "silence.wav", "rb") as fh:
        r = client.post("/audio/jobs",
                        files={"file": ("silence.wav", fh, "audio/wav")})
    assert r.status_code == 202, r.text
    assert r.json()["status"] == "queued"
    job_id = r.json()["job_id"]
    for _ in range(50):
        time.sleep(0.2)
        got = client.get(f"/audio/jobs/{job_id}")
        if got.json()["status"] == "done":
            break
    assert got.json()["status"] == "done", got.json()


def test_mp3_duration_comes_from_ffprobe():
    """An MP3 made from the clear meeting has a real duration from
    ffprobe — the old 'unknown (mp3 duration not parsed)' is gone
    when ffprobe is installed."""
    _needs_asr()
    import shutil
    import subprocess
    if shutil.which("ffprobe") is None or shutil.which("ffmpeg") is None:
        pytest.skip("ffprobe/ffmpeg not installed")
    mp3 = Path("/tmp/p2-meeting-clear.mp3")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i",
                    str(SAMPLES_2 / "meeting-clear.wav"),
                    str(mp3)], check=True)
    with open(mp3, "rb") as fh:
        r = _upload("meeting-clear.mp3", fh)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["duration_s"] is not None, body
    assert abs(body["duration_s"] - 93.4) < 5, body["duration_s"]
    assert body["duration_source"] == "ffprobe", body


def test_dialogue_diarization_two_speakers_7_of_7(_clean_voices):
    """Diarization (DIARIZE=1): the two-voice dialogue sample has
    6 turns alternating between Sara (Lessac) and Omar (Ryan).
    The endpoint must find exactly 2 speakers and label all 7 ASR
    segments with the right voice. Skipped when the embedding
    model cannot be loaded (needs onnxruntime + the 26 MB model).
    Note: the diarization check reads DIARIZE from the process
    environment, so it is set here and restored afterwards.
    Uses _clean_voices: this test asserts generic SPEAKER_xx labels,
    so any enrolled voice (repo-local or /tmp) would rename them and
    fail it — the fixture guarantees a voice-free state first."""
    _needs_asr()
    from problem2_audio import diarize
    if not diarize.available():
        pytest.skip("diarization model unavailable")
    import os
    old = os.environ.get("DIARIZE")
    os.environ["DIARIZE"] = "1"
    try:
        with open(SAMPLES_2 / "dialogue.wav", "rb") as fh:
            r = client.post("/audio/upload",
                            files={"file": ("dialogue.wav", fh,
                                            "audio/wav")})
    finally:
        if old is None:
            os.environ.pop("DIARIZE", None)
        else:
            os.environ["DIARIZE"] = old
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["diarization"] is not None, body
    assert body["diarization"]["speakers"] == ["SPEAKER_01",
                                                "SPEAKER_02"], body
    # Ground truth per ASR segment: Sara, Omar, Sara, Omar, Omar
    # ("Wednesday." continues Omar), Sara, Omar. Map the two
    # speaker labels to voices by the first segment (Sara).
    truth = ["Sara", "Omar", "Sara", "Omar", "Omar", "Sara", "Omar"]
    mapping = {}
    for seg, t in zip(body["segments"], truth):
        mapping.setdefault(seg["speaker"], t)
    assert len(mapping) == 2, mapping
    for seg, t in zip(body["segments"], truth):
        assert mapping[seg["speaker"]] == t, (seg, mapping)


def test_real_human_voices_librispeech():
    """Real human voices, not TTS: three LibriSpeech test-clean
    utterances from three different speakers (see
    sample_audio/real-human-README.txt). Overall WER must stay
    under 0.15 — the point is that recognition on real voices is
    in the same range as on the synthetic meetings (0.046–0.078),
    not that audiobook sentences produce meeting notes."""
    _needs_asr()
    total_edits, total_ref = 0, 0
    for stem in ("real-human-1089", "real-human-1188",
                 "real-human-1221"):
        r = _upload(f"{stem}.wav")
        assert r.status_code == 200, r.text
        ref = (SAMPLES_2 / f"{stem}.txt").read_text(encoding="utf-8")
        score = asr.wer(ref, r.json()["transcript"])
        assert score["wer"] < 0.15, (stem, score)
        total_edits += score["edits"]
        total_ref += score["ref_words"]
    assert total_edits / total_ref < 0.10, (total_edits, total_ref)


def test_clear_wer_is_low():
    """The real ASR transcript of the clean meeting scores WER < 0.10
    against the known script — a genuine recognition measurement,
    not a sidecar lookup."""
    _needs_asr()
    result = asr.transcribe_file(str(SAMPLES_2 / "meeting-clear.wav"))
    score = asr.wer(GROUND_TRUTH, result["transcript"])
    assert score["wer"] < 0.10, score
    assert score["ref_words"] > 250, score


def test_upload_noisy_still_recognised():
    """10 dB SNR noise barely hurts the real model: the transcript
    keeps the key facts and WER stays under 0.15."""
    _needs_asr()
    r = _upload("meeting-noisy.wav")
    assert r.status_code == 200, r.text
    body = r.json()
    assert "15 December" in body["transcript"], body
    assert "Sara" in body["transcript"], body
    score = asr.wer(GROUND_TRUTH, body["transcript"])
    assert score["wer"] < 0.15, score
    assert body["notes"]["decisions"], body["notes"]
    assert body["notes"]["action_items"], body["notes"]


def test_upload_unclear_withholds_notes():
    """Muffled speech + heavy noise: most segments are flagged
    unclear and the notes are withheld with a reason — nothing is
    guessed from a transcript with WER 0.211. (With the old `base`
    model this sample scored WER 0.413; `small` is more robust, so
    the threshold was recalibrated from its measured log-probs —
    see UNCLEAR_LOGPROB in asr.py — and the WER bar here is the
    new measured value, not the old one.)"""
    _needs_asr()
    r = _upload("meeting-unclear.wav")
    assert r.status_code == 200, r.text
    body = r.json()
    segments = body["segments"]
    unclear = [s for s in segments if s["unclear"]]
    assert len(unclear) > len(segments) / 2, segments
    score = asr.wer(GROUND_TRUTH, body["transcript"])
    assert score["wer"] > 0.15, score
    assert body["notes"]["key_points"] == [], body["notes"]
    assert body["notes"]["action_items"] == [], body["notes"]
    assert "unreliable" in body["notes"]["reason"].lower(), body["notes"]
    assert "unclear" in body["notes"]["confidence_note"].lower() \
        or "unclear" in body["message"].lower()


def test_upload_2min_under_60s():
    """A ~2-minute recording processes in under 60 s end to end."""
    _needs_asr()
    r = _upload("meeting-2min.wav")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["duration_s"] == pytest.approx(120, abs=5)
    assert body["transcription_time_s"] < 60, body
    assert body["total_time_s"] < 60, body
    assert "Atlas" in body["transcript"], body


def test_upload_silence_is_200_with_empty_notes():
    r = _upload("silence.wav")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["transcript"] == ""
    assert body["segments"] == []
    assert body["notes"]["key_points"] == []
    assert body["notes"]["summary"] == ""
    assert body["notes"]["action_items"] == []
    assert "silence" in body["notes"]["reason"].lower(), body["notes"]


def test_upload_unknown_voice_is_transcribed_not_invented():
    """A valid WAV of unknown speech is transcribed by the real
    model — whatever the model hears, labelled faster-whisper —
    never a canned transcript and never invented words."""
    _needs_asr()
    r = _upload("unknown-voice.wav", content=_make_wav_bytes(seconds=2),
                mime="audio/wav")
    assert r.status_code == 200, r.text
    body = r.json()
    assert "faster-whisper" in body["mode"], body
    assert isinstance(body["transcript"], str)
    assert isinstance(body["segments"], list)


def test_upload_mp3_undecodable_is_400():
    """A minimal fake MP3 passes the header check but cannot be
    decoded by the ASR model: 400, nothing invented."""
    before_files = _saved_files()
    fake_mp3 = b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\xff\xfb\x90\x00" + b"\x00" * 100
    r = _upload("fake-song.mp3", content=fake_mp3, mime="audio/mpeg")
    assert r.status_code == 400, r.text
    assert _saved_files() == before_files


def test_upload_saves_file_with_random_prefix():
    """A valid upload is saved to uploads/ as <8-digit-random>_<name>,
    with the same bytes, and the response reports the saved name."""
    content = (SAMPLES_2 / "silence.wav").read_bytes()
    r = _upload("silence.wav", content=content)
    assert r.status_code == 200, r.text
    body = r.json()
    saved_name = body.get("saved_as")
    assert saved_name, body
    assert re.fullmatch(r"\d{8}_silence\.wav", saved_name), saved_name
    saved_path = UPLOADS_DIR / saved_name
    assert saved_path.is_file()
    assert saved_path.read_bytes() == content


def test_upload_same_filename_twice_gets_different_names():
    """Re-uploading the same file must never overwrite: the two
    saved files get different random numbers."""
    content = (SAMPLES_2 / "silence.wav").read_bytes()
    names = []
    for _ in range(2):
        r = _upload("silence.wav", content=content)
        assert r.status_code == 200, r.text
        names.append(r.json()["saved_as"])
    assert names[0] != names[1], names
    assert (UPLOADS_DIR / names[0]).is_file()
    assert (UPLOADS_DIR / names[1]).is_file()


def test_upload_rejects_unsupported_type_and_saves_nothing():
    """A .exe (or .txt) upload is rejected 400 and nothing is saved."""
    before_files = _saved_files()
    r = _upload("evil.exe", content=b"MZ" + b"\x00" * 10,
                mime="application/octet-stream")
    assert r.status_code == 400, r.text
    assert "only .wav and .mp3" in r.json()["detail"]
    assert _saved_files() == before_files

    r = _upload("notes.txt", content=b"hello", mime="text/plain")
    assert r.status_code == 400, r.text
    assert _saved_files() == before_files


def test_upload_rejects_corrupt_wav_and_saves_nothing():
    before_files = _saved_files()
    r = _upload("corrupted.wav")
    assert r.status_code == 400, r.text
    assert _saved_files() == before_files


def test_upload_rejects_truncated_wav_and_saves_nothing():
    """A WAV cut in half: the header promises more frames than the
    file holds, so it is rejected 400 and nothing is saved."""
    content = (SAMPLES_2 / "meeting-clear.wav").read_bytes()
    before_files = _saved_files()
    r = _upload("meeting-clear.wav", content=content[:len(content) // 2])
    assert r.status_code == 400, r.text
    assert "truncated" in r.json()["detail"].lower(), r.text
    assert _saved_files() == before_files


def test_upload_rejects_empty_file():
    before_files = _saved_files()
    r = _upload("empty.wav", content=b"", mime="audio/wav")
    assert r.status_code == 400, r.text
    assert _saved_files() == before_files


def test_upload_rejects_empty_filename():
    before_files = _saved_files()
    r = client.post("/audio/upload",
                    files={"file": ("", _make_wav_bytes(seconds=1), "audio/wav")})
    assert r.status_code in (400, 422), r.text
    if r.status_code == 400:
        assert "empty filename" in r.json()["detail"].lower()
    assert _saved_files() == before_files


def test_upload_rejects_oversized_file(monkeypatch):
    """An oversized file is rejected 413 and nothing is saved. The
    size limit is overridden in the test — no real 25 MB file is made."""
    monkeypatch.setattr("problem2_audio.app.MAX_UPLOAD_BYTES", 10)
    before_files = _saved_files()
    r = _upload("big.wav", content=b"x" * 20)
    assert r.status_code == 413, r.text
    assert "25 MB" in r.json()["detail"]
    assert _saved_files() == before_files


def test_upload_rejects_too_long_audio(monkeypatch):
    """Audio over 10 minutes is rejected 400 and nothing is saved.
    The duration limit is overridden in the test."""
    monkeypatch.setattr("problem2_audio.audio.MAX_DURATION_S", 1)
    before_files = _saved_files()
    r = _upload("meeting-clear.wav")
    assert r.status_code == 400, r.text
    assert "10 minutes" in r.json()["detail"]
    assert _saved_files() == before_files


def test_upload_collision_generates_new_number(monkeypatch):
    """If <random>_<name> already exists, a new random number is drawn
    instead of overwriting. The first draw is forced to collide with a
    pre-created file; the second draw must be used, and the old file
    must be left untouched."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    colliding = UPLOADS_DIR / "12345678_silence.wav"
    colliding.write_bytes(b"old file, must not be overwritten")
    draws = iter([2_345_678, 77_654_321])  # +10_000_000 -> 12345678, then 87654321
    monkeypatch.setattr("problem2_audio.app.secrets.randbelow",
                        lambda n: next(draws))
    try:
        content = (SAMPLES_2 / "silence.wav").read_bytes()
        r = _upload("silence.wav", content=content)
        assert r.status_code == 200, r.text
        saved_name = r.json()["saved_as"]
        assert saved_name == "87654321_silence.wav", saved_name
        assert colliding.read_bytes() == b"old file, must not be overwritten"
        assert (UPLOADS_DIR / saved_name).read_bytes() == content
    finally:
        colliding.unlink(missing_ok=True)


def test_mode_label_is_fallback_without_key(monkeypatch):
    """Without an LLM key the mode is a labelled fallback value —
    never "llm". The key is forced off so the test holds even if a
    real key is present in the environment. Silence is used so no
    transcription time is spent."""
    monkeypatch.setattr("problem2_audio.llm.available", lambda: False)
    r = _upload("silence.wav")
    assert r.status_code == 200, r.text
    mode = r.json()["mode"]
    assert "faster-whisper" in mode, mode
    assert "fallback" in mode, mode
    assert "llm" not in mode, mode


@pytest.mark.skipif(not llm.available(),
                    reason="needs LLM_API_KEY; fallback cannot exercise the LLM path")
def test_upload_clear_llm_path():
    """With the real LLM, the real transcript produces structured
    notes in LLM mode. 1 LLM call."""
    _needs_asr()
    r = _upload("meeting-clear.wav")
    assert r.status_code == 200, r.text
    body = r.json()
    assert "llm" in body["mode"], body
    assert "faster-whisper" in body["mode"], body
    assert body["notes"]["key_points"], body["notes"]
    assert body["notes"]["summary"], body["notes"]
    assert body["notes"]["action_items"], body["notes"]
    # The LLM must not return team/non-person owners ("Everyone",
    # "Marketing", "support", "the team") — the rule-based path
    # never would; _coerce_notes filters them to None.
    from problem2_audio.notes import _NON_PERSON_OWNERS_LOWER
    for item in body["notes"]["action_items"]:
        owner = item.get("owner")
        assert owner is None or owner.strip().lower() \
            not in _NON_PERSON_OWNERS_LOWER, item


def _fake_segments() -> list[dict]:
    """Two clear segments for direct _llm_notes tests — no audio,
    no key, no ASR. Words carry the spaces, as faster-whisper
    returns them."""
    text = ("We decided to launch on 15 December. "
            "Sara will send the final checklist by Friday.")
    words = [{"word": w + " ", "confidence": 0.95}
             for w in text.split(" ")]
    return [{"text": text, "words": words, "unclear": False}]


_VALID_LLM_JSON = (
    '{"key_points": ["Launch on 15 December"], '
    '"summary": "The team decided the launch date.", '
    '"action_items": [{"text": "Send the final checklist", '
    '"owner": "Sara", "due": "Friday"}], '
    '"decisions": ["Launch on 15 December"], '
    '"follow_up_questions": []}')


def test_llm_repair_retry_after_invalid_json(monkeypatch):
    """The one-repair-retry path was never exercised live: fake the
    LLM returning garbage first, then valid JSON. No key needed —
    llm.chat is stubbed, so this runs in the normal suite."""
    from problem2_audio import notes

    calls = {"n": 0}

    def fake_chat(messages):
        calls["n"] += 1
        return "not json at all" if calls["n"] == 1 else _VALID_LLM_JSON

    monkeypatch.setattr(notes.llm, "chat", fake_chat)
    result, mode = notes._llm_notes(_fake_segments())
    assert mode == "llm (after 1 repair retry)", mode
    assert calls["n"] == 2
    assert result["key_points"] == ["Launch on 15 December"], result
    assert result["action_items"][0]["owner"] == "Sara", result


def test_llm_invalid_twice_falls_back_to_rule_based(monkeypatch):
    """When the repair retry also returns invalid JSON, the notes
    fall back to the rule-based path with a labelled mode — the
    upload still succeeds instead of failing."""
    from problem2_audio import notes

    monkeypatch.setattr(notes.llm, "chat",
                        lambda messages: "still not json")
    result, mode = notes._llm_notes(_fake_segments())
    assert mode == "rule-based-fallback (llm output invalid)", mode
    assert result["key_points"], result
    assert result["action_items"], result


def test_team_noun_owners_become_none():
    """The live LLM sprint run returned owner "design" — a team
    noun, not a person. Both paths must filter team/department
    nouns to owner None (the action item itself is kept)."""
    from problem2_audio import notes

    for owner in ("design", "Design", "Engineering", "Product",
                  "Sales", "Marketing", "Everyone", "the team"):
        data = {"key_points": [], "summary": "",
                "action_items": [{"text": "Share the new icons",
                                  "owner": owner, "due": None}],
                "decisions": [], "follow_up_questions": []}
        coerced = notes._coerce_notes(data)
        assert coerced is not None, owner
        assert coerced["action_items"][0]["owner"] is None, owner
        assert coerced["action_items"][0]["text"] == "Share the new icons"
    assert notes._extract_owner(
        "Design will share the new icons by Wednesday.") is None
    assert notes._extract_owner(
        "Sara will send the final checklist by Friday.") == "Sara"


def test_unclear_threshold_follows_model():
    """The unclear threshold is per-model, not one constant: small
    -0.24, base -0.5 (both measured), anything else falls back to
    -0.24. Switching WHISPER_MODEL must no longer silently break
    the unclear test."""
    assert asr.unclear_logprob("small") == -0.24
    assert asr.unclear_logprob("base") == -0.5
    assert asr.unclear_logprob("Systran/faster-whisper-small") == -0.24
    assert asr.unclear_logprob("medium") == -0.24


def test_derive_threshold_rule():
    """The auto-calibration rule, without a model: the midpoint of
    the clear and muffled medians, refused when the gap is under
    0.10 (the distributions overlap and no threshold separates
    them). The measured cases: `small` (-0.157, -0.318) -> -0.237
    (the live calibration gives -0.238 from the unrounded
    medians — see test_calibrated_threshold_small), `base`
    (-0.183, -0.629) -> -0.406, `medium` (-0.140, -0.205)
    -> None."""
    assert asr._derive_threshold(-0.157, -0.318) == -0.237
    assert asr._derive_threshold(-0.183, -0.629) == -0.406
    assert asr._derive_threshold(-0.140, -0.205) is None
    assert asr._derive_threshold(-0.20, -0.25) is None  # gap 0.05
    assert asr._derive_threshold(-0.20, -0.32) == -0.26  # gap 0.12


def test_download_root_defaults_to_none(monkeypatch, tmp_path):
    """Local case: the default HF cache is writable, so _load_model
    gets download_root=None and faster-whisper uses its normal
    cache, unchanged."""
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setattr(asr, "_default_hf_cache_dir",
                        lambda: tmp_path / "huggingface")
    assert asr._download_root() is None


def test_download_root_uses_hf_home(monkeypatch):
    """HF_HOME set (e.g. HF_HOME=/tmp on Vercel) wins: it is used
    as the download root even when the default cache is writable."""
    monkeypatch.setenv("HF_HOME", "/tmp")
    assert asr._download_root() == "/tmp"


def test_download_root_falls_back_when_cache_not_writable(monkeypatch):
    """Read-only filesystem case: when the default HF cache dir
    cannot be written, the first-run download goes to
    /tmp/documind-whisper instead of failing."""
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setattr(asr, "_is_writable_dir", lambda path: False)
    assert asr._download_root() == str(asr._TMP_MODEL_CACHE_DIR)
    assert asr._TMP_MODEL_CACHE_DIR.parent == Path(tempfile.gettempdir())


def test_is_writable_dir_probes_nearest_existing_ancestor(tmp_path):
    """A missing path under a writable parent is writable; a path
    under an existing directory answers from that directory."""
    assert asr._is_writable_dir(tmp_path / "missing" / "deep") is True
    assert asr._is_writable_dir(tmp_path) is True


def test_is_writable_dir_rejects_read_only_mount():
    """Regression (Vercel, 2026-12-03): /home there carries write
    permission bits but is mounted read-only, so os.access(W_OK)
    says writable and the first model download fails with EROFS.
    A real write probe must catch it: /proc is a read-only
    filesystem on Linux, so any path under it answers False."""
    assert asr._is_writable_dir(Path("/proc/does-not-exist/deep")) is False
    assert asr._is_writable_dir(Path("/proc")) is False


def test_calibrated_threshold_small():
    """Live calibration for the default model: warmup measures the
    threshold from the calibration clip instead of trusting the
    table, and it must reproduce the measured -0.24 (within
    0.03) with a real gap. The cached calibration is restored
    afterwards so later tests keep the hardcoded table (the
    suite's TestClient never calls warmup)."""
    _needs_asr()
    old = asr._calibration
    asr._calibration = None
    try:
        record = asr.calibrate_threshold()
        assert record is not None, "calibration refused for small"
        assert record["model"] == "small", record
        assert abs(record["threshold"] - (-0.24)) <= 0.03, record
        assert record["gap"] >= 0.10, record
        assert record["clear_median"] > record["muffled_median"], record
    finally:
        asr._calibration = old


def test_separated_overlap_recovers_both_speakers(_clean_voices):
    """SepFormer pre-processing (SEPARATE_OVERLAP=1) on the
    overlap sample: the two separated tracks transcribe nearly
    perfectly (per-track WER 0.065 / 0.000 measured 2026-12-02),
    so the merged transcript scores WER < 0.15 against the full
    ground truth (was 0.612 unseparated) and the notes are
    produced instead of withheld, with one stream per speaker.
    Skipped when SepFormer is unavailable (deps or weights).
    Uses _clean_voices: asserts exact SPEAKER_xx labels, which
    enrolled voices would rename (same stale-voiceprint failure
    as the diarization test, 2026-12-08)."""
    _needs_asr()
    from problem2_audio import separate
    if not separate.available():
        pytest.skip("SepFormer unavailable (deps or weights missing)")
    import os
    old = os.environ.get("SEPARATE_OVERLAP")
    os.environ["SEPARATE_OVERLAP"] = "1"
    try:
        with open(SAMPLES_2 / "overlap.wav", "rb") as fh:
            r = client.post("/audio/upload",
                            files={"file": ("overlap.wav", fh,
                                            "audio/wav")})
    finally:
        if old is None:
            os.environ.pop("SEPARATE_OVERLAP", None)
        else:
            os.environ["SEPARATE_OVERLAP"] = old
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["separation"] is not None, body
    assert body["separation"]["available"] is True, body["separation"]
    assert body["separation"]["tracks"] == 2, body["separation"]
    assert "sepformer-separated" in body["mode"], body["mode"]
    ref = (SAMPLES_2 / "overlap.txt").read_text(encoding="utf-8")
    score = asr.wer(ref, body["transcript"])
    assert score["wer"] < 0.15, score
    # Both speakers' content survives into the notes (the overlap
    # sample has decisions and risks, but no named-owner action
    # items — 0 actions is the sample, not a separation failure).
    joined = " ".join(body["notes"]["key_points"])
    assert "49 per month" in joined, body["notes"]
    assert "supplier delay" in joined, body["notes"]
    assert len(body["notes"]["decisions"]) >= 2, body["notes"]
    speakers = {s.get("speaker") for s in body["segments"]}
    assert speakers == {"SPEAKER_01", "SPEAKER_02"}, body["segments"]


def test_roster_corrects_unseen_mishearing():
    """A participants roster fixes a misheard name the fixed map
    never saw: 'Sarha' -> 'Sara' from the roster alone, and a
    roster spelling wins over the map ('Laila' heard, roster says
    'Leila' -> 'Leila', not 'Layla'). Without a roster the map
    still applies."""
    from problem2_audio.notes import _canonical_owner
    assert _canonical_owner("Sarha", participants=["Sara"]) == "Sara"
    assert _canonical_owner("Laila",
                            participants=["Sara", "Omar", "Leila"]) == "Leila"
    assert _canonical_owner("Laila") == "Layla"
    assert _canonical_owner("Karim",
                            participants=["Sara", "Omar"]) == "Karim"


def test_roster_on_upload_corrects_owners():
    """Endpoint: on the noisy meeting Whisper hears Layla as
    "Naila". With a roster spelling her name "Laila", the action
    owners use the roster spelling — beating the fixed map, which
    would say "Layla". The transcript itself is untouched: it
    still says "Naila"."""
    _needs_asr()
    import json
    with open(SAMPLES_2 / "meeting-noisy.wav", "rb") as fh:
        r = client.post(
            "/audio/upload",
            files={"file": ("meeting-noisy.wav", fh, "audio/wav")},
            data={"participants": json.dumps(["Sara", "Omar", "Laila"])})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["participants"] == ["Sara", "Omar", "Laila"], body
    owners = [a["owner"] for a in body["notes"]["action_items"]]
    assert owners, body["notes"]
    assert set(owners) <= {"Sara", "Omar", "Laila"}, owners
    assert "Laila" in owners, owners
    assert "Layla" not in owners, owners
    # The transcript is what the model heard, never rewritten.
    assert "Naila" in body["transcript"], body["transcript"]


def test_bad_participants_field_is_400():
    """A participants field that is not a JSON list of names is
    HTTP 400 — a bad roster must not silently become no roster."""
    with open(SAMPLES_2 / "silence.wav", "rb") as fh:
        r = client.post("/audio/upload",
                        files={"file": ("silence.wav", fh, "audio/wav")},
                        data={"participants": "not json"})
    assert r.status_code == 400, r.text


def test_speaker_names_rename_diarization_labels():
    """Diarization knows voices, not names: with DIARIZE=1 and a
    speaker_names mapping, the segment labels become the names the
    caller supplied. Without the mapping they stay SPEAKER_xx."""
    _needs_asr()
    from problem2_audio import diarize
    if not diarize.available():
        pytest.skip("diarization model unavailable")
    import json
    import os
    old = os.environ.get("DIARIZE")
    os.environ["DIARIZE"] = "1"
    try:
        with open(SAMPLES_2 / "dialogue.wav", "rb") as fh:
            r = client.post(
                "/audio/upload",
                files={"file": ("dialogue.wav", fh, "audio/wav")},
                data={"speaker_names": json.dumps(
                    {"SPEAKER_01": "Sara", "SPEAKER_02": "Omar"})})
    finally:
        if old is None:
            os.environ.pop("DIARIZE", None)
        else:
            os.environ["DIARIZE"] = old
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["diarization"] is not None, body
    assert set(body["diarization"]["speakers"]) == {"Sara", "Omar"}, body
    labels = {s.get("speaker") for s in body["segments"]}
    assert labels == {"Sara", "Omar"}, body["segments"]
    assert not any(str(s.get("speaker", "")).startswith("SPEAKER_")
                   for s in body["segments"])


def test_real_meeting_three_speakers():
    """The real multi-speaker meeting (3 LibriSpeech speakers,
    47 s): WER in the same range as the single clips (< 0.10),
    diarization finds exactly 3 speakers, and every segment's
    speaker belongs to exactly one clip — 10/10 segments on the
    right voice. Skipped when diarization is unavailable."""
    _needs_asr()
    from problem2_audio import diarize
    if not diarize.available():
        pytest.skip("diarization model unavailable")
    import os
    old = os.environ.get("DIARIZE")
    os.environ["DIARIZE"] = "1"
    try:
        with open(SAMPLES_2 / "real-meeting.wav", "rb") as fh:
            r = client.post("/audio/upload",
                            files={"file": ("real-meeting.wav", fh,
                                            "audio/wav")})
    finally:
        if old is None:
            os.environ.pop("DIARIZE", None)
        else:
            os.environ["DIARIZE"] = old
    assert r.status_code == 200, r.text
    body = r.json()
    ref = (SAMPLES_2 / "real-meeting.txt").read_text(encoding="utf-8")
    score = asr.wer(ref, body["transcript"])
    assert score["wer"] < 0.10, score
    assert body["diarization"] is not None, body
    assert len(body["diarization"]["speakers"]) == 3, body
    bounds = [(0.0, 10.44, "1089"), (10.94, 21.66, "1188"),
              (22.16, 47.01, "1221")]

    def clip_of(t):
        for a, z, c in bounds:
            if a <= t < z:
                return c
        return None

    per_speaker: dict[str, set] = {}
    for seg in body["segments"]:
        clip = clip_of(seg["start_s"])
        if clip is None:
            continue
        per_speaker.setdefault(seg.get("speaker"), set()).add(clip)
    assert len(per_speaker) == 3, per_speaker
    for speaker, clips in per_speaker.items():
        assert len(clips) == 1, (speaker, clips)


def test_job_survives_restart():
    """Async jobs are persisted to disk: create a job, wait for
    done, drop the whole in-memory cache (simulating a restart),
    and GET must still return the finished job with its result."""
    from problem2_audio.app import _JOBS
    with open(SAMPLES_2 / "silence.wav", "rb") as fh:
        r = client.post("/audio/jobs",
                        files={"file": ("silence.wav", fh, "audio/wav")})
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    for _ in range(50):
        time.sleep(0.2)
        got = client.get(f"/audio/jobs/{job_id}")
        if got.json().get("status") == "done":
            break
    assert got.json()["status"] == "done", got.json()
    _JOBS.clear()
    again = client.get(f"/audio/jobs/{job_id}")
    assert again.status_code == 200, again.text
    assert again.json()["status"] == "done", again.json()
    assert again.json()["result"] is not None, again.json()
    assert (JOBS_DIR / f"{job_id}.json").is_file()


def test_reverb_barely_hurts_recognition():
    """Room echo (ffmpeg aecho on the clear meeting): WER 0.043,
    essentially the same as clear (0.046), notes complete —
    3/3 action items, 2/2 questions. Echo is not a weakness of
    this setup, and the test pins that so a regression shows."""
    _needs_asr()
    r = _upload("meeting-reverb.wav")
    assert r.status_code == 200, r.text
    body = r.json()
    ref = (SAMPLES_2 / "meeting-clear.txt").read_text(encoding="utf-8")
    score = asr.wer(ref, body["transcript"])
    assert score["wer"] < 0.10, score
    owners = [a.get("owner") for a in body["notes"]["action_items"]]
    assert len(body["notes"]["action_items"]) == 3, body["notes"]
    assert set(owners) == {"Sara", "Omar", "Layla"}, owners
    assert len(body["notes"]["follow_up_questions"]) == 2, body["notes"]


def test_british_accent_costs_accuracy():
    """Same Atlas script, British voice (Piper en_GB-alan-medium):
    WER 0.178 with `small` — the accent is a real weakness, and
    the numbers it corrupts land in the notes unchecked (the launch
    price comes back as 40, not 49; "free trial" as "free troll"),
    with 0/3 action items extracted. The test pins the measured
    level so it cannot silently get worse; fixing it needs a
    stronger model or accent-robust training, not a code tweak."""
    _needs_asr()
    r = _upload("meeting-gb.wav")
    assert r.status_code == 200, r.text
    body = r.json()
    ref = (SAMPLES_2 / "meeting-clear.txt").read_text(encoding="utf-8")
    score = asr.wer(ref, body["transcript"])
    assert score["wer"] < 0.25, score
    assert score["wer"] > 0.10, score  # still a real gap, not noise
    assert len(body["notes"]["action_items"]) == 0, body["notes"]


def test_overlapping_speech_withholds_notes():
    """Two voices speaking different sentences at the same time:
    WER 0.612, every segment flagged unclear, notes withheld with
    a reason — the system refuses to guess from overlapped speech
    instead of inventing notes. Diarization collapses to a single
    speaker (it cannot separate mixed voices). Skipped when
    diarization is unavailable."""
    _needs_asr()
    from problem2_audio import diarize
    if not diarize.available():
        pytest.skip("diarization model unavailable")
    import os
    old = os.environ.get("DIARIZE")
    os.environ["DIARIZE"] = "1"
    try:
        with open(SAMPLES_2 / "overlap.wav", "rb") as fh:
            r = client.post("/audio/upload",
                            files={"file": ("overlap.wav", fh,
                                            "audio/wav")})
    finally:
        if old is None:
            os.environ.pop("DIARIZE", None)
        else:
            os.environ["DIARIZE"] = old
    assert r.status_code == 200, r.text
    body = r.json()
    ref = (SAMPLES_2 / "overlap.txt").read_text(encoding="utf-8")
    score = asr.wer(ref, body["transcript"])
    assert score["wer"] > 0.4, score
    assert body["notes"]["key_points"] == [], body["notes"]
    assert body["notes"]["action_items"] == [], body["notes"]
    assert "unreliable" in body["notes"]["reason"], body["notes"]
    assert body["diarization"] is not None, body
    assert len(body["diarization"]["speakers"]) == 1, body


@pytest.fixture
def _clean_voices():
    """Voiceprints are on-disk state: wipe them before and after
    each enrollment test so tests never see each other's voices.
    Both stores must be wiped: enroll() writes to the repo-local
    VOICES_DIR *and* the shared _TMP_VOICES_DIR
    (/tmp/documind-voiceprints), and load_voiceprints() reads both —
    wiping only VOICES_DIR left stale tmp voiceprints behind, which
    renamed SPEAKER_01/02 to enrolled names in the diarization test
    (full-suite failure 2026-12-08: ['Omar', 'Sara'] instead of
    ['SPEAKER_01', 'SPEAKER_02'])."""
    from problem2_audio.voices import VOICES_DIR, _TMP_VOICES_DIR
    for d in (VOICES_DIR, _TMP_VOICES_DIR):
        for p in d.glob("*.json"):
            p.unlink(missing_ok=True)
    yield
    for d in (VOICES_DIR, _TMP_VOICES_DIR):
        for p in d.glob("*.json"):
            p.unlink(missing_ok=True)


def _enroll(name: str, filename: str):
    with open(SAMPLES_2 / filename, "rb") as fh:
        return client.post("/audio/voices",
                           data={"name": name},
                           files={"file": (filename, fh, "audio/wav")})


def test_voice_enrollment_labels_dialogue_speakers(_clean_voices):
    """Enroll Sara (Lessac) and Omar (Ryan) from short clips, then
    upload the two-voice dialogue with DIARIZE=1: the segments
    must be labelled with the enrolled NAMES, not SPEAKER_xx —
    all 7 segments on the right name. Skipped when the embedding
    model is unavailable."""
    _needs_asr()
    from problem2_audio import diarize
    if not diarize.available():
        pytest.skip("diarization model unavailable")
    r = _enroll("Sara", "enroll-sara.wav")
    assert r.status_code == 201, r.text
    r = _enroll("Omar", "enroll-omar.wav")
    assert r.status_code == 201, r.text
    r = client.get("/audio/voices")
    assert r.json()["voices"] == ["Omar", "Sara"], r.json()
    import os
    old = os.environ.get("DIARIZE")
    os.environ["DIARIZE"] = "1"
    try:
        with open(SAMPLES_2 / "dialogue.wav", "rb") as fh:
            r = client.post("/audio/upload",
                            files={"file": ("dialogue.wav", fh,
                                            "audio/wav")})
    finally:
        if old is None:
            os.environ.pop("DIARIZE", None)
        else:
            os.environ["DIARIZE"] = old
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["diarization"] is not None, body
    assert sorted(body["diarization"]["speakers"]) == ["Omar", "Sara"], body
    truth = ["Sara", "Omar", "Sara", "Omar", "Omar", "Sara", "Omar"]
    assert len(body["segments"]) == 7, body["segments"]
    for seg, t in zip(body["segments"], truth):
        assert seg["speaker"] == t, (seg, truth)


def test_voices_list_and_delete(_clean_voices):
    """Enroll, list, delete, delete-again-404, list-empty."""
    r = _enroll("Sara", "enroll-sara.wav")
    assert r.status_code == 201, r.text
    assert r.json()["name"] == "Sara", r.json()
    assert client.get("/audio/voices").json() == {"voices": ["Sara"]}
    r = client.delete("/audio/voices/Sara")
    assert r.status_code == 200, r.text
    assert r.json() == {"deleted": "Sara"}, r.json()
    r = client.delete("/audio/voices/Sara")
    assert r.status_code == 404, r.text
    assert client.get("/audio/voices").json() == {"voices": []}


def test_voice_enroll_rejects_bad_name_and_file(_clean_voices):
    """Empty name -> 400; a name with a slash -> 400; a non-audio
    file -> 400 from the shared upload validation, never saved."""
    with open(SAMPLES_2 / "enroll-sara.wav", "rb") as fh:
        r = client.post("/audio/voices", data={"name": ""},
                        files={"file": ("enroll-sara.wav", fh,
                                        "audio/wav")})
    assert r.status_code == 400, r.text
    with open(SAMPLES_2 / "enroll-sara.wav", "rb") as fh:
        r = client.post("/audio/voices", data={"name": "a/b"},
                        files={"file": ("enroll-sara.wav", fh,
                                        "audio/wav")})
    assert r.status_code == 400, r.text
    r = client.post("/audio/voices", data={"name": "Sara"},
                    files={"file": ("x.exe", b"MZ",
                                    "application/x-msdownload")})
    assert r.status_code == 400, r.text
    assert client.get("/audio/voices").json() == {"voices": []}


def test_voice_enroll_rejects_silence(_clean_voices):
    """Silence has no voice to enrol: 400, nothing stored."""
    with open(SAMPLES_2 / "silence.wav", "rb") as fh:
        r = client.post("/audio/voices",
                        data={"name": "Nobody"},
                        files={"file": ("silence.wav", fh, "audio/wav")})
    assert r.status_code == 400, r.text
    assert client.get("/audio/voices").json() == {"voices": []}


def test_unmatched_voice_keeps_speaker_label(_clean_voices):
    """Enroll only Sara, then upload the dialogue: Sara's segments
    take her name, Omar's keep SPEAKER_xx — a cluster that matches
    nothing is never given a guessed name."""
    _needs_asr()
    from problem2_audio import diarize
    if not diarize.available():
        pytest.skip("diarization model unavailable")
    r = _enroll("Sara", "enroll-sara.wav")
    assert r.status_code == 201, r.text
    import os
    old = os.environ.get("DIARIZE")
    os.environ["DIARIZE"] = "1"
    try:
        with open(SAMPLES_2 / "dialogue.wav", "rb") as fh:
            r = client.post("/audio/upload",
                            files={"file": ("dialogue.wav", fh,
                                            "audio/wav")})
    finally:
        if old is None:
            os.environ.pop("DIARIZE", None)
        else:
            os.environ["DIARIZE"] = old
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["diarization"] is not None, body
    speakers = set(body["diarization"]["speakers"])
    assert "Sara" in speakers, body
    assert any(s.startswith("SPEAKER_") for s in speakers), body
    truth = ["Sara", "Omar", "Sara", "Omar", "Omar", "Sara", "Omar"]
    for seg, t in zip(body["segments"], truth):
        if t == "Sara":
            assert seg["speaker"] == "Sara", (seg, truth)
        else:
            assert seg["speaker"].startswith("SPEAKER_"), (seg, truth)
