"""Audio Overview (decision 76): a spoken-style overview of a notebook.

POST /notebooks/{notebook_id}/audio-overview -> {
  "script", "language", "audio_base64" | null,
  "audio_mime" | null, "audio_available"
}

The script is a spoken-style overview (2-4 minutes, ~300-450
words) written by ONE LLM call grounded ONLY in the
notebook's own documents (the decision-75 context cap,
12,000 chars); the language of the script follows the USER's
request (the topic) — an Arabic request gets an Arabic script
and Arabic TTS even when every document is English — and
falls back to the documents' language only when the request
carries no language signal (an acronym alone). The
notebook-bound endpoint has no request text, so it still
uses the documents' language. An empty notebook answers
400, an unknown (or another user's) notebook 404, no LLM
configured 503.

The audio is synthesized server-side when possible — gTTS
only, with no key and no card (edge-tts was dropped
2026-12-06, see decisions §76). gTTS is remote, so it
runs in a daemon thread with a bounded wait: a blocked
network (or a service that never answers) can never hang
the request. When synthesis fails or times out, the
endpoint still returns the script with
audio_available=false, and the client speaks it with the
browser's SpeechSynthesis instead — the feature never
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
from pydantic import BaseModel

from . import llm
from .auth import Principal, require_account_user
from .notebooks import (
    _LANG_NAMES, _library_context_for_topic, _notebook_context,
    NO_LLM_DETAIL)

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


def _has_arabic(text: str | None) -> bool:
    """Any Arabic letter at all (the chat's rule): a mixed
    request such as "اريد machine learning" is Arabic, even
    though Latin letters outnumber Arabic ones."""
    return bool(text) and bool(_ARABIC_RE.search(text))


_LATIN_RE = re.compile(r"[A-Za-z]")


def _request_language(topic: str | None, docs_text: str) -> str:
    """The overview's language follows the USER's request,
    never the documents: an Arabic topic gets an Arabic script
    (and Arabic TTS) even when every document is English —
    the reported bug was exactly this (an Arabic "اريد machine
    learning" answered with a fully English script, because
    the language came from the English documents). A topic
    with no Arabic script is English; a topic with no letters
    of either script (digits alone) falls back to the
    documents' language."""
    if _has_arabic(topic):
        return "ar"
    if topic and _LATIN_RE.search(topic):
        return "en"
    return "ar" if _is_arabic(docs_text) else "en"


# Arabic scripts keep technical terms in English in their
# standard form — never translated (the per-message language
# rule, change 5).
_AR_TERMS_RULE = (
    " When the script is Arabic, write Arabic prose but keep "
    "technical terms in English in their standard form — "
    "never translate a technical term into Arabic.")


_SCRIPT_SYSTEM = (
    "You write spoken audio overviews of a set of documents. "
    "Write in {lang}, in a warm spoken style, as if you are "
    "talking the listener through the documents — no headings, "
    "no bullet lists, no markdown, no stage directions.{terms} "
    "Cover the main ideas in the order a listener would follow "
    "them, about 300-450 words (2-4 minutes spoken). Use ONLY "
    "the documents below; do not add facts from outside them, "
    "and if the documents disagree, say so."
)


def _script(text: str, lang: str, topic: str | None = None) -> str:
    """One LLM call for the spoken script. `topic` narrows
    the overview to that topic ("" when the whole context is
    the subject) — the grounding rule is unchanged: only the
    documents below, never outside facts."""
    user_content = "Documents:\n\n" + text
    if (topic or "").strip():
        user_content = (f"Focus on the topic: {topic.strip()}.\n\n"
                        + user_content)
    reply = llm.chat([
        {"role": "system",
         "content": _SCRIPT_SYSTEM.format(
             lang=_LANG_NAMES[lang],
             terms=_AR_TERMS_RULE if lang == "ar" else "")},
        {"role": "user", "content": user_content},
    ], temperature=0.3, max_tokens=1200)
    return (reply or "").strip()


def _overview_response(text: str, lang: str,
                       topic: str | None = None) -> dict:
    """Script + best-effort audio for one context text — the
    shared core of both overview endpoints. 502 when the
    script comes back empty; audio failure never fails the
    request (audio_available=false, browser TTS fallback)."""
    script = _script(text, lang, topic)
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


class TopicOverviewRequest(BaseModel):
    """{"topic": ..., "notebook_id"?: ...} — decision 84:
    an overview about a topic, optionally from one
    notebook. Without a notebook the script is grounded in
    the library documents that cover the topic."""
    topic: str = ""
    notebook_id: str | None = None


@router.post("/audio-overview")
def audio_overview_topic(req: TopicOverviewRequest,
                         user: Principal = Depends(
                             require_account_user)):
    """The spoken overview of a topic: from one notebook's
    documents when notebook_id is given, otherwise from the
    library documents that cover the topic. Script + audio
    when synthesis worked, script alone
    (audio_available=false) when it did not. 400 when the
    topic is empty, the notebook is empty, or (without a
    notebook) nothing in the library covers the topic; 404
    when the notebook is not the caller's; 503 with no LLM.
    Returns {"script", "language", "audio_base64" | null,
    "audio_mime" | null, "audio_available", "topic",
    "notebook_id": str | null}."""
    if not isinstance(user, Principal):
        user = Principal()
    if user.anonymous:
        raise HTTPException(status_code=503,
                            detail="Audio Overview is not configured.")
    topic = (req.topic or "").strip()
    if not topic:
        raise HTTPException(status_code=400,
                            detail="topic must not be empty.")
    if not llm.available():
        raise HTTPException(status_code=503, detail=NO_LLM_DETAIL)
    notebook_id = (req.notebook_id or "").strip() or None
    if notebook_id is not None:
        text, _truncated = _notebook_context(user, notebook_id)
    else:
        text, _truncated = _library_context_for_topic(user, topic)
    # The script's language follows the request (the topic),
    # not the documents — see _request_language.
    lang = _request_language(topic, text)
    body = _overview_response(text, lang, topic)
    body["topic"] = topic
    body["notebook_id"] = notebook_id
    return body


class NotebookOverviewRequest(BaseModel):
    """{"lang"?: "ar" | "en"} — the Studio tab may pass the
    language the user asked in; without it (or with an
    invalid value) the script uses the documents' language,
    as before. The unified chat never calls this endpoint —
    it uses the topic endpoint, where the topic itself carries
    the language."""
    lang: str | None = None


@router.post("/{notebook_id}/audio-overview")
def audio_overview(notebook_id: str,
                   req: NotebookOverviewRequest | None = None,
                   user: Principal = Depends(require_account_user)):
    """The spoken overview of a notebook: script + audio when
    synthesis worked, script alone (audio_available=false)
    when it did not. The script's language is the request's
    `lang` when given, else the documents' language."""
    if not llm.available():
        raise HTTPException(status_code=503, detail=NO_LLM_DETAIL)
    text, _truncated = _notebook_context(user, notebook_id)
    lang = (req.lang or "").strip().lower() \
        if req is not None else ""
    if lang not in _LANG_NAMES:
        # No (valid) request language: the documents decide,
        # as before.
        lang = "ar" if _is_arabic(text) else "en"
    return _overview_response(text, lang)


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


def _synthesize(script: str, lang: str) -> tuple[bytes, str] | None:
    """gTTS in a daemon thread with a bounded wait — a
    blocked network must never hang the request. None when
    it produced no audio (or timed out)."""
    result: list = []

    def _work() -> None:
        try:
            result.append(_synthesize_gtts(script, lang))
        except Exception:  # noqa: BLE001 — any synthesis
            # failure means "no audio", never a failed request.
            pass

    thread = threading.Thread(target=_work, daemon=True)
    thread.start()
    thread.join(timeout=SYNTH_TIMEOUT_SECONDS)
    if thread.is_alive():
        return None
    if result and result[0]:
        return result[0]
    return None
