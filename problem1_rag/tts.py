"""Short-text speech (decision 86, Orpheus maximum use).

POST /tts -> {"audio_base64" | null, "audio_mime" | null,
  "audio_available", "voice_path" ("orpheus" | "gtts" | "client")}

One short text, one Orpheus request: the endpoint speaks the
short texts the browser cannot speak well — voice-mode
replies and flashcard fronts/backs — with the server Orpheus
voice instead of the browser's SpeechSynthesis. The cap is
the Orpheus per-request cap itself (200 characters, the same
constant worker 8's overview code uses): a text over the cap
is a 400, and the caller speaks it with the browser voice
instead — a long reply is never split across many Orpheus
requests, because each one costs against the 100 requests/day
cap per model (live-read from the Groq console limits page
2026-12-06; the same page gives 10 RPM, 1.2K TPM, 3.6K TPD
per model). Short texts first, one request each, is the whole
budget discipline: a voice reply or a card side is normally
one request; an overview script is 10-15.

Fallback order, per surface the same as the overview's:
Orpheus first, gTTS second, the browser's SpeechSynthesis
last (audio_available=false, voice_path="client" — the
caller then speaks the text itself). ANY Orpheus failure —
429, terms, timeout, bad audio — falls back silently, and a
failure of both server voices never fails the request. The
synthesis runs in a daemon thread with a bounded wait, the
same pattern as audio_overview._synthesize: a blocked
network can never hang the request.

Voices (probed live by the parent 2026-12-06, HTTP 200
audio/wav for both models): Arabic
canopylabs/orpheus-arabic-saudi, voice fahad; English
canopylabs/orpheus-v1-english, voice autumn. response_format
is "wav" for both. The Orpheus config, request and gTTS
helpers are worker 8's, imported from audio_overview — this
module adds only the short-text shape (one request, no
chunking) around them.

Auth: signed-in user only (require_account_user), the same
as the audio overview; anonymous is 503, and the caller
falls back to the browser voice. No new Supabase tables, no
new SQL, no new paid service.
"""
from __future__ import annotations

import base64
import logging
import threading

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from .audio_overview import (
    ORPHEUS_MAX_INPUT_CHARS, _has_arabic, _orpheus_config,
    _orpheus_request_chunk, _synthesize_gtts)
from .auth import Principal, require_account_user

logger = logging.getLogger(__name__)

router = APIRouter(tags=["tts"])

# The cap IS the Orpheus per-request cap: one text, one
# request, one unit of the 100/day budget. A longer text is
# a 400 — the caller speaks it with the browser voice.
TTS_MAX_CHARS = ORPHEUS_MAX_INPUT_CHARS
# The synthesis services are remote and may never answer; a
# hung call must not hang the request, and Vercel caps a
# request at ~60 s. One short request needs far less than
# the overview's 20 s budget.
TTS_TIMEOUT_SECONDS = 10.0
TTS_CHUNK_TIMEOUT_SECONDS = 10.0


class SpeakRequest(BaseModel):
    """{"text": ..., "lang"?: "ar" | "en"} — lang follows the
    text when omitted or invalid (any Arabic letter at all
    means Arabic, the chat's rule)."""
    text: str = ""
    lang: str | None = None


def _synthesize_short_orpheus(text: str, lang: str) \
        -> tuple[bytes, str] | None:
    """One Orpheus request for one short text, or None on ANY
    failure (no Groq config, 429, timeout, bad audio) — the
    caller then tries gTTS. The text is already capped at
    the per-request limit by the endpoint, so there is no
    chunking here: a text that somehow exceeds the cap is
    refused rather than split."""
    if len(text) > ORPHEUS_MAX_INPUT_CHARS:
        return None
    cfg = _orpheus_config(lang)
    if cfg is None:
        return None
    try:
        data = _orpheus_request_chunk(
            cfg["api_key"], cfg["model"], cfg["voice"], text,
            timeout=TTS_CHUNK_TIMEOUT_SECONDS)
    except Exception as exc:  # noqa: BLE001 — any Orpheus
        # failure means "fall back to gTTS", never a failed
        # request.
        logger.info("Short-text Orpheus TTS failed (%s); falling "
                    "back to gTTS", exc)
        return None
    if not data:
        logger.info("Short-text Orpheus TTS returned empty audio; "
                    "falling back to gTTS")
        return None
    logger.info("Short-text speech voice path=orpheus model=%s "
                "voice=%s", cfg["model"], cfg["voice"])
    return (data, "audio/wav")


def _synthesize_short(text: str, lang: str) \
        -> tuple[bytes, str, str] | None:
    """Best-effort server audio in a daemon thread with a
    bounded wait — a blocked network must never hang the
    request. Order: Orpheus first, then gTTS; None when
    neither produced audio (or the wait ran out), and the
    client speaks the text with SpeechSynthesis instead.
    Returns (audio_bytes, mime, voice_path) with voice_path
    "orpheus" or "gtts"."""
    result: list = []

    def _work() -> None:
        try:
            audio = _synthesize_short_orpheus(text, lang)
            if audio:
                result.append((audio[0], audio[1], "orpheus"))
                return
            audio = _synthesize_gtts(text, lang)
            if audio:
                logger.info("Short-text speech voice path=gtts")
                result.append((audio[0], audio[1], "gtts"))
        except Exception:  # noqa: BLE001 — any synthesis
            # failure means "no audio", never a failed request.
            pass

    thread = threading.Thread(target=_work, daemon=True)
    thread.start()
    thread.join(timeout=TTS_TIMEOUT_SECONDS)
    if thread.is_alive():
        return None
    if result and result[0]:
        return result[0]
    return None


@router.post("/tts")
def speak_short(req: SpeakRequest,
                user: Principal = Depends(require_account_user)):
    """Speak one short text with the server voice. 400 when
    the text is empty or over the 200-character cap (the
    caller speaks longer texts with the browser voice);
    503 when anonymous or the user is not signed in. Any
    synthesis failure still answers 200 with
    audio_available=false and voice_path="client" — the
    caller falls back to the browser's SpeechSynthesis.
    Returns {"audio_base64" | null, "audio_mime" | null,
    "audio_available", "voice_path", "language"}."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Speech is not configured.")
    text = " ".join((req.text or "").split())
    if not text:
        raise HTTPException(status_code=400,
                            detail="text must not be empty.")
    if len(text) > TTS_MAX_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"text must be at most {TTS_MAX_CHARS} "
                   "characters — longer texts use the browser voice.")
    lang = (req.lang or "").strip().lower()
    if lang not in ("ar", "en"):
        lang = "ar" if _has_arabic(text) else "en"
    audio = _synthesize_short(text, lang)
    if audio is None:
        logger.info("Short-text speech voice path=client (no "
                    "server audio); the browser speaks the text.")
    return {
        "audio_base64": (
            base64.b64encode(audio[0]).decode("ascii")
            if audio else None),
        "audio_mime": audio[1] if audio else None,
        "audio_available": audio is not None,
        # Which voice actually spoke — orpheus / gtts / client
        # (client = no server audio, the browser's
        # SpeechSynthesis speaks the text). Live verification
        # reads this instead of guessing from the MIME type.
        "voice_path": audio[2] if audio else "client",
        "language": lang,
    }
