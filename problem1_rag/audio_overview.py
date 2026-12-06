"""Audio Overview (decision 76): a spoken-style overview of a notebook.

POST /notebooks/{notebook_id}/audio-overview -> {
  "script", "language", "audio_base64" | null,
  "audio_mime" | null, "audio_available"
}

The script is a spoken-style overview (2-4 minutes, ~300-450
words) written by ONE LLM call grounded ONLY in the
notebook's own documents (the decision-75 context cap,
12,000 chars); the language of the script is the documents'
language. An empty notebook answers 400, an unknown (or
another user's) notebook 404, no LLM configured 503.

The audio is synthesized server-side when possible — gTTS
first, edge-tts as the fallback — with no key and no card.
Both services are remote, so both run in a daemon thread
with a bounded wait: a blocked network (or a service that
never answers) can never hang the request. When synthesis
fails or times out, the endpoint still returns the script
with audio_available=false, and the client speaks it with
the browser's SpeechSynthesis instead — the feature never
fails for want of audio.

Auth/isolation: signed-in user only (require_account_user);
the notebook must belong to the caller or 404 (the same
ownership check as notebooks.py); anonymous is 503, like
the other notebook writes. No new Supabase tables, no new
SQL, no new paid service.
"""
from __future__ import annotations

import base64
import io
import re
import threading

from fastapi import APIRouter, Depends, HTTPException

from . import llm
from .auth import Principal, require_account_user
from .notebooks import _LANG_NAMES, _notebook_context, NO_LLM_DETAIL

router = APIRouter(prefix="/notebooks", tags=["audio-overview"])

MAX_SCRIPT_WORDS = 450
# The synthesis services are remote and may never answer
# (blocked network, dead endpoint); a hung call must not
# hang the request, and Vercel caps a request at ~60 s.
SYNTH_TIMEOUT_SECONDS = 20.0

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


def _is_arabic(text: str) -> bool:
    """Arabic wins when the text is mostly Arabic (the same
    rule the retrieval layer uses)."""
    if not text:
        return False
    arabic = len(_ARABIC_RE.findall(text))
    return arabic > len(text) / 3


_SCRIPT_SYSTEM = (
    "You write spoken audio overviews of a set of documents. "
    "Write in {lang}, in a warm spoken style, as if you are "
    "talking the listener through the documents — no headings, "
    "no bullet lists, no markdown, no stage directions. "
    "Cover the main ideas in the order a listener would follow "
    "them, about 300-450 words (2-4 minutes spoken). Use ONLY "
    "the documents below; do not add facts from outside them, "
    "and if the documents disagree, say so."
)


def _script(text: str, lang: str) -> str:
    """One LLM call for the spoken script."""
    reply = llm.chat([
        {"role": "system",
         "content": _SCRIPT_SYSTEM.format(lang=_LANG_NAMES[lang])},
        {"role": "user",
         "content": "Documents:\n\n" + text},
    ], temperature=0.3, max_tokens=1200)
    return (reply or "").strip()


def _synthesize_gtts(script: str, lang: str) -> tuple[bytes, str] | None:
    """gTTS into memory. None on any failure."""
    try:
        from gtts import gTTS
    except ImportError:
        return None
    buf = io.BytesIO()
    gTTS(script, lang="ar" if lang == "ar" else "en").write_to_fp(buf)
    data = buf.getvalue()
    return (data, "audio/mpeg") if data else None


def _synthesize_edge(script: str, lang: str) -> tuple[bytes, str] | None:
    """edge-tts into memory (its own async API, run on a fresh
    loop). None on any failure."""
    try:
        import asyncio
        import edge_tts
    except ImportError:
        return None
    voice = "ar-EG-SalmaNeural" if lang == "ar" else "en-US-AriaNeural"
    out = io.BytesIO()

    async def _run() -> None:
        communicate = edge_tts.Communicate(script, voice)
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                out.write(chunk["data"])

    asyncio.run(_run())
    data = out.getvalue()
    return (data, "audio/mpeg") if data else None


def _synthesize(script: str, lang: str) -> tuple[bytes, str] | None:
    """gTTS first, edge-tts as the fallback, each in a daemon
    thread with a bounded wait — a blocked network must never
    hang the request. None when nothing produced audio."""
    for fn in (_synthesize_gtts, _synthesize_edge):
        result: list = []
        error: list = []

        def _work() -> None:
            try:
                result.append(fn(script, lang))
            except Exception as exc:  # noqa: BLE001 — any
                # synthesis failure means "no audio", never a
                # failed request.
                error.append(exc)

        thread = threading.Thread(target=_work, daemon=True)
        thread.start()
        thread.join(timeout=SYNTH_TIMEOUT_SECONDS)
        if thread.is_alive():
            continue
        if result and result[0]:
            return result[0]
    return None


@router.post("/{notebook_id}/audio-overview")
def audio_overview(notebook_id: str,
                   user: Principal = Depends(require_account_user)):
    """The spoken overview of a notebook: script + audio when
    synthesis worked, script alone (audio_available=false)
    when it did not."""
    if not llm.available():
        raise HTTPException(status_code=503, detail=NO_LLM_DETAIL)
    text, _truncated = _notebook_context(user, notebook_id)
    lang = "ar" if _is_arabic(text) else "en"
    script = _script(text, lang)
    if not script:
        raise HTTPException(
            status_code=502, detail="The overview came back empty.")
    audio = _synthesize(script, lang)
    return {
        "script": script,
        "language": lang,
        "audio_base64": (
            base64.b64encode(audio[0]).decode("ascii")
            if audio else None),
        "audio_mime": audio[1] if audio else None,
        "audio_available": audio is not None,
    }
