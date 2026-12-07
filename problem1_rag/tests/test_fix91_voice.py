"""§91 — voice: the audio endpoints must return REAL server
audio by default, label the voice that spoke, and report a
genuine failure honestly — never a silent script-only reply
the client then reads with the browser voice.

Live failure of commit 4ec9881: the audio overview produced a
script + a browser-TTS button and NO audio-file player, and
§88 already noted the voice path was not identifiable from
the UI (no label). The diagnosis, from the code:
- audio_overview._synthesize swallowed every failure (a bare
  `except Exception: pass` in the worker thread) and returned
  None; _overview_response answered audio_available=false,
  voice_path="client" — silent degradation by design.
- _synthesize_orpheus ran ONLY when the LLM endpoint is Groq
  (no shared key otherwise); with any other endpoint it was
  skipped silently, and the 12 s Orpheus budget for 10-15
  sequential chunks could exhaust mid-script — again silent.
- No engine/model/voice label existed anywhere in the
  response (voice_path "orpheus"/"gtts"/"client" only).

The new contract, pinned here: audio_status "ok"|"failed",
audio_error with the cause (each voice's reason), and the
voice label (voice_engine / voice_model / voice_name) on
both the overview and POST /tts. The old fields stay for
compat (200 + audio_available=false + voice_path="client"
on total failure). No network, no real key: the synthesis
seams are stubbed exactly like test_audio_overview.py and
test_tts.py stub them.
"""
import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag import audio_overview as ao
from problem1_rag import tts
from problem1_rag.tests.test_audio_overview import (
    A,
    SCRIPT_EN,
    _overview,
    _seed_notebook,
    _stub_orpheus as _stub_ao_orpheus,
)
from problem1_rag.tests.test_audio_overview import (
    ao_env,  # noqa: F401  (fixture: llm_env depends on it)
)
from problem1_rag.tests.test_audio_overview import (
    groq_env as ao_groq_env,
)
from problem1_rag.tests.test_audio_overview import (
    llm_env,  # noqa: F401  (fixture: ao_groq_env depends on it)
)
from problem1_rag.tests.test_audio_overview import (
    llm_env as ao_llm_env,
)
from problem1_rag.tests.test_tts import (
    SHORT_AR,
    SHORT_EN,
    _speak,
    _stub_orpheus as _stub_tts_orpheus,
)
from problem1_rag.tests.test_tts import groq_env as tts_groq_env
from problem1_rag.tests.test_tts import (  # noqa: F401
    tts_env,  # fixture: tts_groq_env depends on it
)


# --- audio overview ------------------------------------------------------

def test_overview_orpheus_happy_path_labels_the_voice(
        ao_groq_env, monkeypatch):
    """§91: the happy path returns audio AND the label — the
    client can show which real voice spoke, instead of the
    user guessing from the sound."""
    _fake, _sb, _calls = ao_groq_env
    seen = _stub_ao_orpheus(monkeypatch)
    monkeypatch.setattr(
        ao, "_synthesize_gtts",
        lambda script, lang: (_ for _ in ()).throw(
            AssertionError("gTTS called despite Orpheus success")))
    nb_id = _seed_notebook(A)
    r = _overview(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["audio_status"] == "ok", body
    assert body["audio_error"] is None, body
    assert body["audio_available"] is True
    assert body["audio_mime"] == "audio/wav"
    assert body["voice_path"] == "orpheus"
    assert body["voice_engine"] == "orpheus", body
    assert body["voice_model"] == "canopylabs/orpheus-v1-english"
    assert body["voice_name"] == "autumn"
    assert len(seen) == 1, seen
    assert base64.b64decode(body["audio_base64"])


def test_overview_orpheus_failure_falls_back_to_gtts_audio(
        ao_groq_env, monkeypatch):
    """§91: Orpheus down (429 here) falls back to gTTS AUDIO —
    not to script-only. The label says gTTS, and the error is
    clear (no failure to report: the fallback worked)."""
    _fake, _sb, _calls = ao_groq_env
    _stub_ao_orpheus(monkeypatch, fail_on=1,
                     fail_error="Orpheus TTS HTTP 429: rate limit")
    monkeypatch.setattr(
        ao, "_synthesize_gtts",
        lambda script, lang: (b"fake-mp3-bytes", "audio/mpeg"))
    nb_id = _seed_notebook(A)
    r = _overview(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["audio_status"] == "ok", body
    assert body["audio_error"] is None, body
    assert body["audio_available"] is True
    assert body["audio_mime"] == "audio/mpeg"
    assert body["voice_path"] == "gtts"
    assert body["voice_engine"] == "gtts", body
    assert body["voice_model"] == "gtts", body
    assert body["voice_name"] is None, body
    assert base64.b64decode(body["audio_base64"]) == b"fake-mp3-bytes"


def test_overview_all_server_voices_down_is_honest_error(
        ao_groq_env, monkeypatch):
    """§91: Orpheus 500 AND gTTS down — the script returns,
    but the failure is REPORTED with both causes, so the
    client can show it instead of silently playing the
    browser voice."""
    _fake, _sb, _calls = ao_groq_env
    _stub_ao_orpheus(monkeypatch, fail_on=1,
                     fail_error="Orpheus TTS HTTP 500: boom")
    monkeypatch.setattr(
        ao, "_synthesize_gtts",
        lambda script, lang: (_ for _ in ()).throw(
            RuntimeError("gTTS down")))
    nb_id = _seed_notebook(A)
    r = _overview(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["script"] == SCRIPT_EN
    assert body["audio_available"] is False
    assert body["audio_base64"] is None
    assert body["audio_status"] == "failed", body
    assert "orpheus_failed" in body["audio_error"], body
    assert "500" in body["audio_error"], body
    assert "gtts_failed" in body["audio_error"], body
    assert body["voice_path"] == "client", body
    assert body["voice_engine"] == "client", body
    assert body["voice_model"] is None, body
    assert body["voice_name"] is None, body


def test_overview_gtts_happy_path_labels_the_voice(
        ao_llm_env, monkeypatch):
    """§91: without Groq (Orpheus unavailable) gTTS speaks —
    the label says so, and the error field is clear."""
    _fake, _sb, _calls = ao_llm_env
    monkeypatch.setattr(
        ao, "_synthesize_gtts",
        lambda script, lang: (b"fake-mp3-bytes", "audio/mpeg"))
    nb_id = _seed_notebook(A)
    r = _overview(A, nb_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["audio_status"] == "ok", body
    assert body["audio_error"] is None, body
    assert body["voice_engine"] == "gtts", body
    assert body["voice_model"] == "gtts", body


# --- POST /tts (flashcard Listen, voice-mode replies) --------------------

def test_tts_orpheus_happy_path_labels_the_voice(
        tts_groq_env, monkeypatch):
    """§91: a short text spoken by Orpheus carries the label
    (model + voice fahad/autumn), so the client can show it."""
    _stub_tts_orpheus(monkeypatch)
    monkeypatch.setattr(
        tts, "_synthesize_gtts",
        lambda script, lang: (_ for _ in ()).throw(
            AssertionError("gTTS called despite Orpheus success")))
    r = _speak(A, SHORT_EN)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["audio_status"] == "ok", body
    assert body["audio_error"] is None, body
    assert body["audio_available"] is True
    assert body["audio_mime"] == "audio/wav"
    assert body["voice_path"] == "orpheus"
    assert body["voice_engine"] == "orpheus", body
    assert body["voice_model"] == "canopylabs/orpheus-v1-english"
    assert body["voice_name"] == "autumn"
    assert base64.b64decode(body["audio_base64"])


def test_tts_orpheus_failure_falls_back_to_gtts_audio(
        tts_groq_env, monkeypatch):
    """§91: Orpheus down for a short text — gTTS audio, not
    script-only, with the gTTS label."""
    _stub_tts_orpheus(monkeypatch, fail_error="Orpheus TTS HTTP 429")
    monkeypatch.setattr(
        tts, "_synthesize_gtts",
        lambda script, lang: (b"fake-mp3-bytes", "audio/mpeg"))
    r = _speak(A, SHORT_EN)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["audio_status"] == "ok", body
    assert body["audio_error"] is None, body
    assert body["audio_available"] is True
    assert body["voice_engine"] == "gtts", body
    assert body["voice_model"] == "gtts", body
    assert base64.b64decode(body["audio_base64"]) == b"fake-mp3-bytes"


def test_tts_all_server_voices_down_is_honest_error(
        tts_groq_env, monkeypatch):
    """§91: both server voices down for a short text — 200
    with the honest error payload, in Arabic too."""
    _stub_tts_orpheus(monkeypatch, fail_error="Orpheus down")
    monkeypatch.setattr(
        tts, "_synthesize_gtts",
        lambda script, lang: (_ for _ in ()).throw(
            RuntimeError("gTTS down")))
    r = _speak(A, SHORT_AR)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["audio_available"] is False
    assert body["audio_status"] == "failed", body
    assert "orpheus_failed" in body["audio_error"], body
    assert "gtts_failed" in body["audio_error"], body
    assert body["voice_path"] == "client", body
    assert body["voice_engine"] == "client", body
