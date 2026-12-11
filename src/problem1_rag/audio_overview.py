"""Audio Overview (decision 76): a spoken-style overview of a notebook.

POST /notebooks/{notebook_id}/audio-overview -> {
  "script", "language", "audio_base64" | null,
  "audio_mime" | null, "audio_available", "voice_path"
  ("orpheus" | "gtts" | "client"), "audio_status"
  ("ok" | "failed"), "audio_error" | null, "voice_engine",
  "voice_model" | null, "voice_name" | null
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

The audio is synthesized server-side when possible — Orpheus
TTS on Groq first (§86), gTTS second, the browser's
SpeechSynthesis last. Orpheus is attempted ONLY when the
LLM endpoint IS Groq (the same key drives text and voice,
the asr.py pattern): Arabic scripts use
canopylabs/orpheus-arabic-saudi (voice fahad), anything else
canopylabs/orpheus-v1-english (voice autumn). Orpheus takes at
most 200 characters per request and returns WAV only, so a
300-450-word script is split into sentence-aware chunks
(≤200 chars each) and the WAVs are joined with the stdlib
wave module; ANY Orpheus failure — HTTP 400
model_terms_required when the model terms are not yet
accepted, 429, timeout, bad audio — abandons Orpheus for
the whole script and falls back to gTTS, never a half-spoken
script in two voices. gTTS is remote, so the whole synthesis
runs in a daemon thread with a bounded wait: a blocked
network (or a service that never answers) can never hang
the request. §91: when both server voices fail or time out,
the endpoint still returns the script — but it REPORTS the
failure (audio_status "failed", audio_error with the cause
from each voice) instead of silently degrading to the browser
voice. The client must show that error, not auto-play the
browser voice as if it were the feature. Every generation logs
its voice path (orpheus / gtts / client) and the response
carries it as "voice_path" plus the voice label
(voice_engine / voice_model / voice_name), so live
verification can confirm which voice actually spoke.

Orpheus limits (live-read from the Groq console limits page
2026-12-06): 10 RPM, 100 requests/day, 1.2K TPM, 3.6K TPD
per model — a full overview costs ~10-15 chunk requests,
so one overview can trip the per-minute cap mid-script and
fall back to gTTS; short scripts (one chunk) are the
reliable Orpheus case. The Arabic voice is Saudi dialect,
not Egyptian.

Auth/isolation: signed-in user only (require_account_user);
the notebook must belong to the caller or 404 (the same
ownership check as notebooks.py); anonymous is 503, like
the other notebook writes. No new Supabase tables, no new
SQL, no new paid service.

Perf (plan §3.6, 2026-12-08 — the 10x round):
- POST /notebooks/audio-overview/stream — the same request
  shape as POST /audio-overview, answered as server-sent
  events: one `chunk` {"index", "audio_b64", "mime"} per
  synthesised sentence, then `done` {"chunks", "cached",
  "script"} — the script rides in `done` so the client can
  put it in the chat log;
  a mid-stream synthesis failure ends the stream with an
  `error` {"message"} event. The first chunk is emitted as
  soon as the first sentence is synthesised, so the client
  plays it while the rest synthesises (time-to-first-audio
  is the 10x lever; total time is still bounded by script +
  synthesis). POST /audio-overview is unchanged (the
  fallback) — same response body as before.
- Per-stage server timers (LOG-ONLY): every audio-overview
  call logs script_ms / synth_ms / transfer_ms (+
  context_ms), so the live ~90 s vs 55 s gap can be
  explained after push.
- Audio cache: a synthesised overview is cached per
  notebook fingerprint (user + scope + context hash +
  language + preferred voice) in memory and in the existing
  Supabase Storage bucket (documind-uploads, the same
  put_object/get_object the library docs use — no new
  bucket, no new table). A repeat press of an unchanged
  notebook returns the cached audio without re-running the
  LLM or the synthesis.
- Script cap: the script generation is capped at 800 output
  tokens (under Groq's 1,000 OTPM cap). This is an INTERNAL
  generation, not a free-text chat reply — the no-cap rule
  covers chat replies only.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import re
import threading
import time
import wave
from collections import OrderedDict

import httpx
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from . import llm
from .auth import Principal, require_account_user
from .bounded_call import bounded_llm_call
from .library_meta import is_library_meta_question
from .orpheus_budget import budget_exhausted_note, try_consume
from .notebooks import (
    _LANG_NAMES, _coverage_for_topic, _library_context_for_topic,
    _library_context_whole, _notebook_context,
    NO_LLM_DETAIL)
from .supabase_store import SupabaseError, supabase as _sb

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/notebooks", tags=["audio-overview"])

# The synthesis services are remote and may never answer
# (blocked network, dead endpoint); a hung call must not
# hang the request, and Vercel caps a request at ~60 s.
# §96 (F6, live): 20 s was structurally too small for a
# full overview — a 300-450-word script is ~10-15 Orpheus
# chunks, and the old 12 s Orpheus budget abandoned it
# mid-script, leaving gTTS ~8 s for a script it cannot
# speak that fast; the thread join then timed out and the
# user got the browser voice. 40 s total, 25 s of it for
# Orpheus (~2 s/chunk, realistic for Groq), leaves a fair
# gTTS window when Orpheus fails fast — and the invariant
# still holds: script (≤15 s) + synthesis (≤40 s) = ≤55 s,
# under Vercel's ~60 s function cap.
SYNTH_TIMEOUT_SECONDS = 40.0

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


# Language names as an instruction ("in Arabic", "بالإنجليزي"):
# the value domain of the language feature itself (ar/en),
# not a topic pattern — the words that NAME a language.
_ARABIC_LANG_WORDS = ("بالعربي", "بالعربية", "عربي", "العربية",
                      "in arabic", "arabic")
_ENGLISH_LANG_WORDS = ("بالإنجليزي", "بالإنجليزية", "إنجليزي",
                       "الإنجليزية", "in english", "english")


def _explicit_language(text: str | None) -> str | None:
    """The language the text EXPLICITLY asks for ("عايزة
    بالعربي", "in English"), or None. Word-boundary match on
    the language names above, case-insensitive for Latin; when
    both languages are named (e.g. "قارن بين العربي
    والإنجليزي") there is no single instruction — None."""
    if not text:
        return None
    low = " " + re.sub(r"[^\w\s]", " ", text.lower()) + " "
    low = re.sub(r"\s+", " ", low)
    ar = any((" " + w + " ") in low for w in _ARABIC_LANG_WORDS)
    en = any((" " + w + " ") in low for w in _ENGLISH_LANG_WORDS)
    if ar and en:
        return None
    if ar:
        return "ar"
    if en:
        return "en"
    return None


def _request_language(topic: str | None, docs_text: str,
                      session_text: str | None = None,
                      topic_is_user_request: bool = True,
                      ui_lang: str | None = None) -> str:
    """The overview's language follows the USER, never the
    documents — in this precedence (the user's binding rule,
    2026-12-10: the model determines the answer language
    from the WHOLE SESSION context, unless the user explicitly
    specifies a language — an explicit instruction always
    wins):
      1. An explicit language instruction in the session or
         the topic ("عايزة بالعربي", "in English").
      2. The session's language: the user's messages in this
         thread — Arabic wins on any Arabic letter, else Latin
         means English. The session beats the topic, because
         the topic may be an auto-filled notebook title
         ("LLMs") — the title is content, not a language
         instruction from the user.
      3. The topic's language, when the topic IS the user's
         own request (an Arabic topic gets an Arabic script
         even when every document is English — the reported
         bug was exactly this).
      4. The UI language, when given (the user's interface
         language is the last user signal before the docs).
      5. The documents' language (last fallback only).
    Called with two args exactly as before when no session
    context is passed, so existing callers keep their
    behaviour."""
    explicit = (_explicit_language(session_text)
                or _explicit_language(topic))
    if explicit:
        return explicit
    if session_text:
        if _has_arabic(session_text):
            return "ar"
        if _LATIN_RE.search(session_text):
            return "en"
    if topic_is_user_request:
        if _has_arabic(topic):
            return "ar"
        if topic and _LATIN_RE.search(topic):
            return "en"
    if (ui_lang or "").strip().lower() in ("ar", "en"):
        return (ui_lang or "").strip().lower()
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
    "and if the documents disagree, say so. State a model, "
    "product or software version number only when it appears "
    "verbatim in the documents below; otherwise name the model "
    "or product without any version number — never guess, "
    "complete or update a version."
)


# §106 (worker E): versions are the one claim the generic
# "only the documents" rule never held — live, the script
# asserted GPT-5.4 / Gemini 3.1 Pro / Claude Sonnet 5, none of
# which exists. A spoken script cannot carry the
# "(غير موثّق)" mark (the TTS would read it aloud), so an
# unsourced version is DROPPED, not marked: the bare name
# stays, the number goes. The check is the name+number PAIR
# against the context the model actually saw — never a list of
# real versions (that list rots), never the bare number alone
# (_number_sourced in notebooks.py would call "5" sourced
# when the context says "5.4", and it exempts multi-dot
# versions outright). F9: the number must be SEPARATED from
# the name (space, hyphen, or "v") — a number glued to the
# name (CO2, H2O, C6H12O6, GPT4) is part of the token itself
# (a chemical formula, a product code), not a version claim.
# This copy must stay in sync with version_guard.py.
_VERSION_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?P<name>(?:[A-Z][A-Za-z0-9]*(?:[ -][A-Z][A-Za-z0-9]*)?)"
    r"|version|الإصدار)"
    r"(?:[ -]+v?|v)"
    r"(?P<num>\d+(?:\.\d+)+|[0-9]{1,3})"
    r"(?!\d)(?!\.\d)")


def _norm_version_text(text: str) -> str:
    """Lowercase, hyphens to spaces, single spaces — so docs
    "Atlas-7.3" and script "Atlas 7.3" are the same pair."""
    return re.sub(r"\s+", " ",
                  (text or "").replace("-", " ").lower()).strip()


def _drop_unsourced_versions(script: str,
                             context_text: str | None) -> str:
    """Return `script` with every version number the context
    never states (as a name+number pair) removed; the bare
    name stays. A dotted number (7.3, 7.3.1) after a name is
    always a version claim; a bare integer (Sonnet 5) only
    mid-sentence — at a sentence start the capital is
    positional ("In 99 cases" is not a version), except the
    word "version" itself, which is a version claim anywhere.
    4+-digit bare integers (years, counts) are never versions.
    No context means no check: the script returns unchanged
    (the _mark_unsourced_numbers convention — the endpoints
    never call this with empty context). Idempotent."""
    if not script or not context_text:
        return script
    flat = _norm_version_text(context_text)

    def _replace(m: re.Match) -> str:
        name, num = m.group("name"), m.group("num")
        if "." not in num and name.lower() not in (
                "version", "الإصدار"):
            before = script[:m.start()]
            if before.strip() == "" or re.search(
                    r"[.!?؟]\s*$", before):
                return m.group(0)
        pair = _norm_version_text(name + " " + num)
        if re.search(r"(?<!\w)" + re.escape(pair)
                     + r"(?!\w)(?!\.\d)", flat):
            return m.group(0)
        return name

    return _VERSION_RE.sub(_replace, script)


# §perf (plan §3.6c): the script is an INTERNAL generation,
# not a free-text chat reply — Mahmoud's no-cap rule covers
# chat replies only. 800 output tokens stays under Groq's
# hidden 1,000 output-tokens/min cap, so the script call no
# longer 429s and restarts on another provider (the old 1200
# exceeded the cap by itself).
SCRIPT_MAX_TOKENS = 800


# Overview lengths: the word range the script prompt asks
# for, and the output-token cap that fits it. "standard" is
# the original 300-450 words / 800 tokens; "short" and "long"
# exist so a follow-up ("اختصر", "أطول") can re-run the SAME
# overview with a new length constraint instead of being
# refused as a new document question.
_OVERVIEW_LENGTHS = {
    "short": ("about 120-180 words (about 1 minute spoken)",
              400),
    "standard": ("about 300-450 words (2-4 minutes spoken)",
                 SCRIPT_MAX_TOKENS),
    "long": ("about 500-650 words (4-5 minutes spoken)", 1400),
}


def _script(text: str, lang: str, topic: str | None = None,
            length: str = "standard") -> str:
    """One LLM call for the spoken script. `topic` narrows
    the overview to that topic ("" when the whole context is
    the subject) — the grounding rule is unchanged: only the
    documents below, never outside facts. `length` is one of
    _OVERVIEW_LENGTHS (unknown values fall back to standard).
    """
    words, max_tokens = _OVERVIEW_LENGTHS.get(
        (length or "").strip().lower(), _OVERVIEW_LENGTHS["standard"])
    system = _SCRIPT_SYSTEM.format(
        lang=_LANG_NAMES[lang],
        terms=_AR_TERMS_RULE if lang == "ar" else "")
    system = system.replace(
        "about 300-450 words (2-4 minutes spoken)", words)
    user_content = "Documents:\n\n" + text
    if (topic or "").strip():
        user_content = (f"Focus on the topic: {topic.strip()}.\n\n"
                        + user_content)
    # §98 (N-30, coordinator): the one bounded call (15 s, one
    # attempt, no throttle) — the last generator outside
    # bounded_llm_call. Same call shape as before (15 s x 1
    # attempt per provider — the unbounded chain is what 504'd
    # overviews live: one hung provider must fail over fast
    # instead of eating the whole function timeout).
    reply = bounded_llm_call(
        llm,
        [{"role": "system", "content": system},
         {"role": "user", "content": user_content}],
        budget_s=15.0, temperature=0.3, max_tokens=max_tokens)
    script = (reply or "").strip()
    # §106 (worker E): ground it or drop it — a version the
    # documents never state (as a name+number pair) loses its
    # number; the bare name stays. The prompt rule alone did
    # not hold live.
    return _drop_unsourced_versions(script, text)


# --- Per-stage server timers (perf plan §3.6, LOG-ONLY) --------
def _log_audio_timers(endpoint: str, *, cached: bool = False,
                      **ms) -> None:
    """One log line per audio-overview call: script_ms /
    synth_ms / transfer_ms (+ context_ms when the caller
    measured it). LOG-ONLY — no behaviour change. The timers
    explain the live ~90 s vs 55 s gap after push: they say
    which stage ate the time. transfer_ms is the server-side
    serialisation (base64 encode); the network transfer
    itself is not visible server-side and is NOT in this
    number."""
    parts = " ".join(
        f"{k}={v}" if isinstance(v, int) else f"{k}={v:.1f}"
        for k, v in ms.items())
    logger.info("audio_overview timers endpoint=%s cached=%s %s",
                endpoint, cached, parts)


def _overview_response(text: str, lang: str,
                       topic: str | None = None,
                       timers: dict | None = None,
                       log_endpoint: str = "audio-overview",
                       length: str = "standard") -> dict:
    """Script + best-effort audio for one context text — the
    shared core of both overview endpoints. 502 when the
    script comes back empty. §91: audio failure never fails
    the request — the script is still returned — but it is
    REPORTED, not silent: audio_status "failed" with
    audio_error naming the cause (Orpheus reason + gTTS
    reason), and voice_path "client". The client must show
    that error instead of silently reading the script with
    the browser voice; it may offer the browser voice only as
    an explicit user choice. On success the response carries
    the voice label (voice_engine / voice_model / voice_name)
    so the user can see which real voice spoke. `timers`
    (perf, LOG-ONLY) carries the caller's context_ms in and
    the script/synthesis/transfer timings are added here."""
    timers = dict(timers or {})
    t0 = time.monotonic()
    script = _script(text, lang, topic, length)
    timers["script_ms"] = (time.monotonic() - t0) * 1000.0
    if not script:
        raise HTTPException(
            status_code=502, detail="The overview came back empty.")
    t0 = time.monotonic()
    audio, audio_error = _synthesize(script, lang)
    timers["synth_ms"] = (time.monotonic() - t0) * 1000.0
    if audio is None:
        logger.info("Audio overview voice path=client (no server "
                    "audio): %s", audio_error)
    t0 = time.monotonic()
    audio_b64 = (base64.b64encode(audio["audio"]).decode("ascii")
                 if audio else None)
    timers["transfer_ms"] = (time.monotonic() - t0) * 1000.0
    _log_audio_timers(log_endpoint, cached=False, **timers)
    return {
        "script": script,
        "language": lang,
        "audio_base64": audio_b64,
        "audio_mime": audio["mime"] if audio else None,
        "audio_available": audio is not None,
        # Which voice actually spoke — orpheus / gtts / client
        # (client = no server audio). Live verification reads
        # this instead of guessing from the MIME type.
        "voice_path": audio["voice_path"] if audio else "client",
        # §91: the honest audio status and the voice label.
        "audio_status": "ok" if audio else "failed",
        "audio_error": audio_error,
        "voice_engine": audio["voice_engine"] if audio else "client",
        "voice_model": audio["voice_model"] if audio else None,
        "voice_name": audio["voice_name"] if audio else None,
        # §97 (3e): WHY the fallback spoke, when it did. When
        # Orpheus failed and gTTS spoke instead, audio_error
        # stays None — §91 pins that (the fallback worked, so
        # there is no failure to report) — but the user still
        # needs to see why this is not the Orpheus voice they
        # asked for. voice_note carries the Orpheus cause in
        # that case, and is None when Orpheus spoke (or when
        # no server audio exists — then audio_error carries
        # the causes instead).
        "voice_note": audio.get("voice_note") if audio else None,
    }


# --- Audio cache (perf plan §3.6b) --------------------------------
# A synthesised overview is cached per notebook fingerprint
# so a repeat press of an unchanged notebook returns the
# cached audio without re-running the LLM or the synthesis
# (~90 s -> ~1 s). Two layers: an in-memory OrderedDict
# (per-process, FIFO cap — on Vercel serverless this only
# helps warm re-presses in the same instance) and the
# EXISTING Supabase Storage bucket (documind-uploads — the
# same put_object/get_object the library docs use, same
# user-prefixed keys; no new bucket, no new table, no new
# SQL). Storage is the durable layer; any Storage failure
# is a cache miss / a skipped store, never an error — the
# cache must never break generation.
_AUDIO_CACHE_MEMORY_MAX = 32
_AUDIO_CACHE_MEMORY: OrderedDict[str, dict] = OrderedDict()
_AUDIO_CACHE_PREFIX = "audio-overview"


def _preferred_voice(lang: str) -> str:
    """The voice the next synthesis would prefer — Orpheus
    when the LLM endpoint is Groq, else gTTS. Part of the
    cache key: the same notebook cached under Orpheus must
    not be served when the endpoint has moved to gTTS (and
    vice versa)."""
    return "orpheus" if _orpheus_config(lang) is not None else "gtts"


def _audio_fingerprint(user: Principal, scope: str,
                       context_text: str, lang: str,
                       length: str = "standard") -> str:
    """SHA-256 over user + scope + context hash + language +
    length + preferred voice. The lookup key is computed
    BEFORE the script is generated: the script is LLM output
    (temp 0.3, non-deterministic), so a script hash in the
    lookup key would miss on every repeat press and the cache
    would never hit. The script hash is stored IN the cached
    entry instead (manifest "script_sha"), so a cached entry is
    still identifiable. A repeat press of an unchanged
    notebook — same docs, same language, same voice — hits.
    `scope` is "notebook:<id>", "topic:<topic>" or
    "library:whole", so the two endpoints share one key
    space without colliding. Length is part of the key, so a
    "short" re-run never returns the cached standard audio."""
    context_sha = hashlib.sha256(
        (context_text or "").encode("utf-8")).hexdigest()
    raw = "|".join([user.user_id or "anon", scope, context_sha,
                    lang, (length or "standard").strip().lower(),
                    _preferred_voice(lang)])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cache_entry_from_audio(script: str, lang: str,
                            audio: dict) -> dict:
    """The cache entry shape (memory + Storage manifest share
    it; the audio bytes ride alongside in memory and as the
    sibling object in Storage)."""
    return {
        "script": script,
        "language": lang,
        "mime": audio["mime"],
        "voice_path": audio["voice_path"],
        "voice_engine": audio["voice_engine"],
        "voice_model": audio["voice_model"],
        "voice_name": audio["voice_name"],
        "voice_note": audio.get("voice_note"),
        "audio": audio["audio"],
        "script_sha": hashlib.sha256(
            script.encode("utf-8")).hexdigest(),
    }


def _cached_response_body(entry: dict) -> dict:
    """The _overview_response response dict for a cache hit —
    byte-identical in shape (same keys, same meanings),
    built from the stored entry instead of a fresh
    generation."""
    return {
        "script": entry["script"],
        "language": entry["language"],
        "audio_base64": base64.b64encode(
            entry["audio"]).decode("ascii"),
        "audio_mime": entry["mime"],
        "audio_available": True,
        "voice_path": entry["voice_path"],
        "audio_status": "ok",
        "audio_error": None,
        "voice_engine": entry["voice_engine"],
        "voice_model": entry["voice_model"],
        "voice_name": entry["voice_name"],
        "voice_note": entry.get("voice_note"),
    }


def _cache_lookup(fingerprint: str, user: Principal) -> dict | None:
    """Cached entry or None. Memory first, then Supabase
    Storage (manifest JSON + audio object); a Storage hit
    back-fills memory. Any Storage failure is a miss, never
    an error. Anonymous users get the memory layer only —
    Storage objects are user-prefixed and an anonymous entry
    would land outside any owner's prefix."""
    entry = _AUDIO_CACHE_MEMORY.get(fingerprint)
    if entry is not None:
        _AUDIO_CACHE_MEMORY.move_to_end(fingerprint)
        return entry
    if not _sb.enabled() or user.user_id is None:
        return None
    try:
        manifest_raw = _sb.get_object(
            f"{_AUDIO_CACHE_PREFIX}/{fingerprint}.json",
            user_id=user.user_id, token=user.token)
        manifest = json.loads(manifest_raw.decode("utf-8"))
        audio_bytes = _sb.get_object(
            manifest["audio_key"],
            user_id=user.user_id, token=user.token)
    except Exception as exc:  # noqa: BLE001 — any Storage
        # failure is a miss, never an error (the client itself
        # can raise outside SupabaseError, e.g. httpx.InvalidURL
        # on a malformed base URL — a cache path must not 500
        # the overview).
        logger.info("audio cache miss (storage): %s",
                    type(exc).__name__)
        return None
    entry = dict(manifest)
    entry["audio"] = audio_bytes
    entry.pop("audio_key", None)
    if len(_AUDIO_CACHE_MEMORY) >= _AUDIO_CACHE_MEMORY_MAX:
        _AUDIO_CACHE_MEMORY.popitem(last=False)
    _AUDIO_CACHE_MEMORY[fingerprint] = entry
    return entry


def _cache_store(fingerprint: str, user: Principal,
                 entry: dict) -> None:
    """Store in memory (FIFO cap) + Supabase Storage (audio
    object, then the manifest as the commit marker — a
    manifest without audio is never written first, so a
    lookup never finds a manifest pointing at a missing
    object). Best-effort throughout: a Storage failure is
    logged and the in-memory entry still serves this
    process."""
    if len(_AUDIO_CACHE_MEMORY) >= _AUDIO_CACHE_MEMORY_MAX:
        _AUDIO_CACHE_MEMORY.popitem(last=False)
    _AUDIO_CACHE_MEMORY[fingerprint] = entry
    if not _sb.enabled() or user.user_id is None:
        return
    mime = entry["mime"]
    ext = ("wav" if mime == "audio/wav" else
           "mp3" if mime == "audio/mpeg" else "bin")
    audio_key = f"{_AUDIO_CACHE_PREFIX}/{fingerprint}.{ext}"
    manifest = {k: v for k, v in entry.items() if k != "audio"}
    manifest["audio_key"] = audio_key
    try:
        _sb.put_object(audio_key, entry["audio"], mime,
                       user_id=user.user_id, token=user.token)
        _sb.put_object(
            f"{_AUDIO_CACHE_PREFIX}/{fingerprint}.json",
            json.dumps(manifest, ensure_ascii=False).encode("utf-8"),
            "application/json",
            user_id=user.user_id, token=user.token)
    except Exception as exc:  # noqa: BLE001 — best-effort
        # store (see _cache_lookup: any Storage failure is
        # logged and the in-memory entry still serves).
        logger.info("audio cache store failed (storage): %s", exc)


def _topic_context(user: Principal, topic: str,
                   notebook_id: str | None) -> tuple[str, str]:
    """(context text, cache scope) for a topic overview —
    shared by /audio-overview and /audio-overview/stream, so
    the two can never disagree about what grounds the
    script."""
    if notebook_id is not None:
        text, _truncated = _notebook_context(user, notebook_id)
        return text, f"notebook:{notebook_id}"
    if is_library_meta_question(topic):
        # §97 (item 4): a meta question / whole-scope overview
        # is grounded in the WHOLE library.
        text, _truncated = _library_context_whole(user)
        return text, "library:whole"
    text, _truncated = _library_context_for_topic(user, topic)
    return text, f"topic:{topic}"


class TopicOverviewRequest(BaseModel):
    """{"topic": ..., "notebook_id"?: ..., "lang"?: "ar"|"en",
    "length"?: "short"|"standard"|"long",
    "session_text"?: ..., "topic_source"?: "user"|"title",
    "ui_lang"?: "ar"|"en"} — decision 84:
    an overview about a topic, optionally from one
    notebook. Without a notebook the script is grounded in
    the library documents that cover the topic.
    `lang` is an explicit language instruction (a follow-up
    "عايزة بالعربي", the Studio tab's pick) and wins over
    everything. `session_text` is the thread's recent user
    messages, so the language follows the whole session (the
    user's binding rule, 2026-12-10). `topic_source` says
    whether the topic is the user's own words ("user") or an
    auto-filled notebook title ("title") — a title is
    content, not a language instruction, so it never votes
    on the language. `ui_lang` is the interface language,
    the last user signal before the documents."""
    topic: str = ""
    notebook_id: str | None = None
    lang: str | None = None
    length: str | None = None
    session_text: str | None = None
    topic_source: str | None = None
    ui_lang: str | None = None


def _resolve_overview_request(req, topic: str | None,
                              docs_text: str) -> tuple[str, str]:
    """(lang, length) for an overview request. An explicit
    `lang` wins; otherwise the session-context rule in
    _request_language decides (session > user-typed topic >
    UI language > documents). `length` defaults to standard;
    unknown values fall back to standard."""
    length = ((getattr(req, "length", None) or "standard")
              .strip().lower() if req is not None else "standard")
    if length not in _OVERVIEW_LENGTHS:
        length = "standard"
    lang = ((getattr(req, "lang", None) or "").strip().lower()
            if req is not None else "")
    if lang in _LANG_NAMES:
        return lang, length
    session_text = (getattr(req, "session_text", None)
                    if req is not None else None)
    topic_source = ((getattr(req, "topic_source", None) or "user")
                    .strip().lower() if req is not None else "user")
    ui_lang = (getattr(req, "ui_lang", None)
               if req is not None else None)
    return _request_language(
        topic, docs_text, session_text=session_text,
        topic_is_user_request=(topic_source != "title"),
        ui_lang=ui_lang), length


@router.get("/audio-overview/coverage")
def audio_overview_coverage(topic: str = "",
                            notebook_id: str | None = None,
                            user: Principal = Depends(
                                require_account_user)):
    """§88 — the pre-generation coverage check: does anything
    cover this topic, before the client starts a generation
    that would 400?

    Decision: the overview stays DOCUMENT-GROUNDED — its
    script uses ONLY the documents, so a topic nothing covers
    still cannot generate (the 400 below stays). What changes
    is WHEN the user learns it: the client calls this cheap
    endpoint (one retrieval, no LLM call) before generating
    and shows "no documents cover this topic" up front,
    instead of starting a generation that fails. Returns
    {"topic", "notebook_id", "covered", "doc_ids"}; 400 for
    an empty topic or a notebook scope without an account,
    404 for an unknown notebook, 502 on a Supabase failure —
    the same errors the generation endpoint raises, so the
    pre-check and the generation never disagree."""
    if not isinstance(user, Principal):
        user = Principal()
    topic = (topic or "").strip()
    if not topic:
        raise HTTPException(status_code=400,
                            detail="topic must not be empty.")
    notebook_id = (notebook_id or "").strip() or None
    covered, doc_ids = _coverage_for_topic(user, topic, notebook_id)
    return {"topic": topic, "notebook_id": notebook_id,
            "covered": covered, "doc_ids": doc_ids}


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
    "audio_mime" | null, "audio_available", "voice_path",
    "topic", "notebook_id": str | null}."""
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
    t0 = time.monotonic()
    text, scope = _topic_context(user, topic, notebook_id)
    context_ms = (time.monotonic() - t0) * 1000.0
    # The script's language follows the user (the session),
    # not the documents — see _request_language.
    lang, length = _resolve_overview_request(req, topic, text)
    # §perf (§3.6b): a repeat press of an unchanged notebook
    # returns the cached audio — no LLM call, no synthesis.
    fingerprint = _audio_fingerprint(user, scope, text, lang, length)
    cached = _cache_lookup(fingerprint, user)
    if cached is not None:
        _log_audio_timers("topic-audio-overview", cached=True,
                          context_ms=context_ms, script_ms=0.0,
                          synth_ms=0.0, transfer_ms=0.0)
        body = _cached_response_body(cached)
    else:
        body = _overview_response(
            text, lang, topic,
            timers={"context_ms": context_ms},
            log_endpoint="topic-audio-overview", length=length)
        if body["audio_available"]:
            _cache_store(fingerprint, user,
                         _cache_entry_from_body(body))
    body["topic"] = topic
    body["notebook_id"] = notebook_id
    return body


def _cache_entry_from_body(body: dict) -> dict:
    """A cache entry from a just-generated response body —
    the audio bytes ride base64 in the body, so they are
    decoded back once here (symmetric with the encode the
    timers measured as transfer_ms)."""
    return _cache_entry_from_audio(
        body["script"], body["language"],
        {"audio": base64.b64decode(body["audio_base64"]),
         "mime": body["audio_mime"],
         "voice_path": body["voice_path"],
         "voice_engine": body["voice_engine"],
         "voice_model": body["voice_model"],
         "voice_name": body["voice_name"],
         "voice_note": body.get("voice_note")})


class NotebookOverviewRequest(BaseModel):
    """{"lang"?: "ar" | "en", "length"?: "short"|"standard"|"long",
    "session_text"?: ..., "topic_source"?: "user"|"title",
    "ui_lang"?: "ar"|"en"} — the Studio tab may pass the
    language the user asked in; without it (or with an
    invalid value) the script uses the session-context rule
    (_request_language), and the documents' language only as
    the last fallback. The unified chat never calls this
    endpoint — it uses the topic endpoint, where the topic
    itself carries the language."""
    lang: str | None = None
    length: str | None = None
    session_text: str | None = None
    topic_source: str | None = None
    ui_lang: str | None = None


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
    t0 = time.monotonic()
    text, _truncated = _notebook_context(user, notebook_id)
    context_ms = (time.monotonic() - t0) * 1000.0
    lang, length = _resolve_overview_request(req, None, text)
    # §perf (§3.6b): a repeat press of an unchanged notebook
    # returns the cached audio — no LLM call, no synthesis.
    fingerprint = _audio_fingerprint(
        user, f"notebook:{notebook_id}", text, lang, length)
    cached = _cache_lookup(fingerprint, user)
    if cached is not None:
        _log_audio_timers("notebook-audio-overview", cached=True,
                          context_ms=context_ms, script_ms=0.0,
                          synth_ms=0.0, transfer_ms=0.0)
        return _cached_response_body(cached)
    body = _overview_response(
        text, lang, timers={"context_ms": context_ms},
        log_endpoint="notebook-audio-overview", length=length)
    if body["audio_available"]:
        _cache_store(fingerprint, user,
                     _cache_entry_from_body(body))
    return body


class _StreamAbort(RuntimeError):
    """Mid-stream synthesis failure: the generator turns it
    into an `error` SSE event instead of raising (the HTTP
    status is already 200 — the stream has begun)."""


# The stream's whole synthesis budget: the SSE response must
# finish inside Vercel's ~60 s function cap, so the per-chunk
# synthesis stops with an honest `error` event at 45 s
# instead of being killed mid-stream with no event at all.
_STREAM_SYNTH_BUDGET_SECONDS = 45.0


def _split_script_sentences(script: str) -> list[str]:
    """The script as sentences (the gTTS streaming unit):
    sentence boundaries first; a script with no sentence
    punctuation is one chunk."""
    text = " ".join((script or "").split())
    if not text:
        return []
    return [s for s in _SENTENCE_SPLIT_RE.split(text) if s]


def _gtts_sentence_timed(sentence: str, lang: str,
                         timeout: float = 15.0) -> tuple[bytes, str]:
    """One gTTS sentence call in a daemon thread with a
    bounded wait — the same pattern as _synthesize: a hung
    network must stall one chunk, never the whole stream."""
    result: list = []
    errors: list = []

    def _work() -> None:
        try:
            result.append(_synthesize_gtts(sentence, lang))
        except Exception as exc:  # noqa: BLE001 — the reason,
            # not a crash: the caller turns it into an error
            # event.
            errors.append(exc)

    thread = threading.Thread(target=_work, daemon=True)
    thread.start()
    thread.join(timeout=timeout)
    if thread.is_alive():
        raise RuntimeError(
            f"gTTS timed out after {timeout:.0f} s on a sentence")
    if errors:
        raise RuntimeError(f"gTTS failed: {errors[0]}")
    if not result or not result[0]:
        raise RuntimeError("gTTS produced no audio")
    return result[0]


def _sse(event: str, payload: dict) -> str:
    """One server-sent event: `event: <name>` + a JSON `data:`
    line. The client reads the event name from the `event:`
    line and the fields from the JSON — the JSON carries
    exactly the contract fields, nothing extra."""
    return (f"event: {event}\n"
            f"data: {json.dumps(payload, ensure_ascii=False)}\n\n")


def _combine_stream_audio(chunks: list[tuple[bytes, str]],
                          voice_path: str) -> tuple[bytes, str]:
    """One blob for the cache from per-sentence stream chunks:
    Orpheus WAVs combine with the stdlib wave join; gTTS MP3
    frames concatenate (each frame is independently
    decodable)."""
    if voice_path == "orpheus":
        return _combine_wav([c[0] for c in chunks]), "audio/wav"
    return b"".join(c[0] for c in chunks), "audio/mpeg"


def _stream_audio_events(script: str, lang: str,
                         fingerprint: str, user: Principal,
                         timers: dict):
    """Yield SSE strings for one script: one `chunk` event per
    synthesised sentence, then `done` {"chunks", "cached":
    false, "script": <the script text>} — the script rides
    in `done` so the client can put it in the chat log
    instead of the generic "ready" fallback. The FIRST chunk is yielded as soon as the first
    sentence is synthesised — the client plays it while the
    rest synthesises (that is the 10x lever:
    time-to-first-audio, not total time). Voice choice is
    made before the first chunk: Orpheus when the LLM
    endpoint is Groq AND the script needs <=10 chunks (the
    10/min RPM cap — the §97 fail-fast, which IS the pacing:
    chunks fire sequentially, never in parallel, and never
    more than 10 in the rolling minute); otherwise gTTS per
    sentence. When Orpheus fails on the FIRST chunk, nothing
    has been emitted yet, so the whole script falls back to
    gTTS in one voice (the no-mixed-voice rule from
    _synthesize). When it fails on a LATER chunk, the chunks
    already sent cannot be unsent: the stream ends with an
    `error` event and the client plays what it has plus the
    honest note. On full success the combined audio is
    cached (same entry shape as the non-streaming
    endpoint)."""
    started = time.monotonic()
    synth_ms = 0.0
    transfer_ms = 0.0
    chunks: list[tuple[bytes, str]] = []
    voice_path = "gtts"
    try:
        orpheus_chunks = _split_orpheus_chunks(script)
        cfg = _orpheus_config(lang)
        use_orpheus = (cfg is not None and 0 < len(orpheus_chunks)
                       <= ORPHEUS_RPM_LIMIT)
        fell_back = False
        if use_orpheus:
            voice_path = "orpheus"
            for i, piece in enumerate(orpheus_chunks):
                if (time.monotonic() - started
                        > _STREAM_SYNTH_BUDGET_SECONDS):
                    raise _StreamAbort(
                        "stream synthesis budget exhausted")
                if not try_consume(cfg["model"]):
                    if i == 0:
                        logger.info(
                            "stream: Orpheus budget refused on "
                            "first chunk; falling back to gTTS")
                        fell_back = True
                        break
                    raise _StreamAbort(
                        "orpheus_failed: "
                        + budget_exhausted_note(lang))
                t0 = time.monotonic()
                try:
                    audio = _orpheus_request_chunk(
                        cfg["api_key"], cfg["model"], cfg["voice"],
                        piece, timeout=ORPHEUS_CHUNK_TIMEOUT_SECONDS)
                except Exception as exc:  # noqa: BLE001 — a
                    # first-chunk failure falls back to gTTS
                    # (nothing emitted yet); a later one ends
                    # the stream with an error event.
                    if i == 0:
                        logger.info(
                            "stream: Orpheus failed on first "
                            "chunk (%s); falling back to gTTS", exc)
                        fell_back = True
                        break
                    raise _StreamAbort(
                        f"orpheus_failed: {exc}") from exc
                synth_ms += (time.monotonic() - t0) * 1000.0
                t0 = time.monotonic()
                b64 = base64.b64encode(audio).decode("ascii")
                transfer_ms += (time.monotonic() - t0) * 1000.0
                chunks.append((audio, "audio/wav"))
                yield _sse("chunk", {"index": i, "audio_b64": b64,
                                     "mime": "audio/wav"})
            if fell_back:
                use_orpheus = False
        if not use_orpheus:
            voice_path = "gtts"
            for i, sentence in enumerate(
                    _split_script_sentences(script)):
                if (time.monotonic() - started
                        > _STREAM_SYNTH_BUDGET_SECONDS):
                    raise _StreamAbort(
                        "stream synthesis budget exhausted")
                t0 = time.monotonic()
                audio = _gtts_sentence_timed(sentence, lang)
                synth_ms += (time.monotonic() - t0) * 1000.0
                t0 = time.monotonic()
                b64 = base64.b64encode(audio[0]).decode("ascii")
                transfer_ms += (time.monotonic() - t0) * 1000.0
                chunks.append((audio[0], audio[1]))
                yield _sse("chunk", {"index": i, "audio_b64": b64,
                                     "mime": audio[1]})
        combined, mime = _combine_stream_audio(chunks, voice_path)
        _cache_store(fingerprint, user, {
            "script": script, "language": lang, "mime": mime,
            "voice_path": voice_path,
            **_audio_label(voice_path, lang),
            "voice_note": None,
            "audio": combined,
            "script_sha": hashlib.sha256(
                script.encode("utf-8")).hexdigest(),
        })
        timers["synth_ms"] = synth_ms
        timers["transfer_ms"] = transfer_ms
        _log_audio_timers("audio-overview-stream", cached=False,
                          **timers)
        yield _sse("done", {"chunks": len(chunks),
                            "cached": False, "script": script})
    except _StreamAbort as exc:
        timers["synth_ms"] = synth_ms
        timers["transfer_ms"] = transfer_ms
        _log_audio_timers("audio-overview-stream", cached=False,
                          **timers)
        yield _sse("error", {"message": str(exc)})
    except Exception as exc:  # noqa: BLE001 — a mid-stream
        # failure must end the stream with an error event,
        # never a half-open response.
        timers["synth_ms"] = synth_ms
        timers["transfer_ms"] = transfer_ms
        _log_audio_timers("audio-overview-stream", cached=False,
                          **timers)
        yield _sse("error", {"message": f"synthesis_failed: {exc}"})


def _cached_stream_events(entry: dict):
    """The stream for a cache hit: the whole cached audio as
    one chunk, then done {"chunks": 1, "cached": true,
    "script": <the cached script>} — the script rides in
    `done` (same as the fresh stream) so the client can put
    the script text in the chat log instead of the generic
    "ready" fallback."""
    yield _sse("chunk", {
        "index": 0,
        "audio_b64": base64.b64encode(entry["audio"]).decode("ascii"),
        "mime": entry["mime"]})
    yield _sse("done", {"chunks": 1, "cached": True,
                        "script": entry.get("script")})


@router.post("/audio-overview/stream")
def audio_overview_stream(req: TopicOverviewRequest,
                          user: Principal = Depends(
                              require_account_user)):
    """The STREAMED spoken overview (perf plan §3.6a): the
    same request shape as POST /audio-overview, answered as
    server-sent events — one `chunk` event per synthesised
    sentence ({"index", "audio_b64", "mime"}), then `done`
    {"chunks", "cached", "script"} (the script rides in
    `done` so the client can put it in the chat log); a
    mid-stream synthesis failure
    ends the stream with an `error` {"message"} event
    instead. The first chunk is emitted as soon as the first
    sentence is synthesised, so the client plays it while
    the rest synthesises — time-to-first-audio is the 10x
    lever; total time is still bounded by script +
    synthesis. A repeat press of an unchanged notebook hits
    the audio cache and streams one chunk + done {"cached":
    true}. Errors BEFORE the stream starts (empty topic,
    unknown notebook, no LLM, empty script) are plain HTTP
    errors, exactly like /audio-overview."""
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
    t0 = time.monotonic()
    text, scope = _topic_context(user, topic, notebook_id)
    context_ms = (time.monotonic() - t0) * 1000.0
    lang, length = _resolve_overview_request(req, topic, text)
    fingerprint = _audio_fingerprint(user, scope, text, lang, length)
    cached = _cache_lookup(fingerprint, user)
    if cached is not None:
        _log_audio_timers("audio-overview-stream", cached=True,
                          context_ms=context_ms, script_ms=0.0,
                          synth_ms=0.0, transfer_ms=0.0)
        return StreamingResponse(_cached_stream_events(cached),
                                 media_type="text/event-stream")
    t0 = time.monotonic()
    script = _script(text, lang, topic, length)
    script_ms = (time.monotonic() - t0) * 1000.0
    if not script:
        raise HTTPException(
            status_code=502, detail="The overview came back empty.")
    timers = {"context_ms": context_ms, "script_ms": script_ms}
    return StreamingResponse(
        _stream_audio_events(script, lang, fingerprint, user,
                             timers),
        media_type="text/event-stream")


# --- Orpheus TTS on Groq (§86, conditional wiring) ---------------
# Attempted FIRST when the LLM endpoint is Groq (the same key
# drives text and voice — the asr.py groq_asr_config pattern:
# resolve_llm_config, require api.groq.com in the base URL).
# Any other endpoint, or no key, skips Orpheus silently and the
# gTTS path below runs exactly as before. On ANY Orpheus failure
# the whole script falls back to gTTS — including HTTP 400
# model_terms_required, which Groq returned until the model
# terms were accepted in the console (accepted by the user and
# verified live 2026-12-06 ~16:43 EET: the Arabic model
# returned HTTP 200 audio/wav, 188,230 bytes for one short
# sentence — so the gate is gone, but the fallback stays: a
# 429, an outage, or a bad voice must never silence the
# overview). No Orpheus failure ever fails the request.
ORPHEUS_SPEECH_URL = "https://api.groq.com/openai/v1/audio/speech"
ORPHEUS_MODEL_AR = "canopylabs/orpheus-arabic-saudi"
ORPHEUS_MODEL_EN = "canopylabs/orpheus-v1-english"
# Defaults: fahad (Arabic) / autumn (English) — native
# Orpheus voices from Groq's own examples, verified live
# 2026-12-06 (the English default was "troy" until §86
# corrected it to "autumn", the parent-probed default). A generic voice
# such as "alloy" 400s with invalid_voice, and anything but
# response_format "wav" 400s with invalid_response_format —
# both verified live 2026-12-06 (3 probe calls). Env-
# overridable, same pattern as GROQ_ASR_MODEL; empty means
# the default.
ORPHEUS_VOICE_AR_DEFAULT = "fahad"
ORPHEUS_VOICE_EN_DEFAULT = "autumn"
# Groq caps Orpheus input at 200 characters per request and
# returns WAV only (docs: console.groq.com/docs/text-to-speech/
# orpheus, read 2026-12-06). A 300-450-word script is ~10-15
# chunks, each one request against the 100/day and 10 RPM caps.
ORPHEUS_MAX_INPUT_CHARS = 200
# The Orpheus attempt gets this much of the synthesis budget;
# the rest stays for the gTTS fallback. Chunks are sequential —
# a burst would trip the 10 RPM cap at once. §96 (F6): 12 s
# could not cover ~10-15 sequential chunk requests, so a
# full script always abandoned Orpheus mid-way; 25 s is ~2 s
# per chunk, realistic for Groq, and still leaves 15 s for
# gTTS when Orpheus fails late.
ORPHEUS_BUDGET_SECONDS = 25.0
ORPHEUS_CHUNK_TIMEOUT_SECONDS = 10.0
# Groq caps Orpheus at 10 requests/min per model (live-read
# 2026-12-06). Chunks fire back-to-back, so a script needing
# more than 10 chunks can NEVER complete inside the 25 s
# budget: the 11th request inside the rolling minute 429s and
# the whole attempt is abandoned — after burning up to 10
# requests of the shared 100/day budget (which then starves
# the 1-chunk live-voice replies too). §97 (3e): fail fast
# instead — skip Orpheus with an honest reason and let gTTS
# speak the whole script, without spending any budget.
ORPHEUS_RPM_LIMIT = 10

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?\u061f])\s+")


def _orpheus_config(lang: str) -> dict | None:
    """{"api_key", "model", "voice"} when Orpheus is usable,
    else None. The check is the LLM config itself: the
    endpoint must be Groq and the key usable (placeholders do
    not count — resolve_llm_config already enforces that).
    Language routing: Arabic script -> the Arabic (Saudi)
    model, otherwise the English model."""
    config = llm.resolve_llm_config()
    if config is None or "api.groq.com" not in config.base_url:
        return None
    if lang == "ar":
        model = (os.environ.get("ORPHEUS_MODEL_AR", "").strip()
                 or ORPHEUS_MODEL_AR)
        voice = (os.environ.get("ORPHEUS_VOICE_AR", "").strip()
                 or ORPHEUS_VOICE_AR_DEFAULT)
    else:
        model = (os.environ.get("ORPHEUS_MODEL_EN", "").strip()
                 or ORPHEUS_MODEL_EN)
        voice = (os.environ.get("ORPHEUS_VOICE_EN", "").strip()
                 or ORPHEUS_VOICE_EN_DEFAULT)
    return {"api_key": config.api_key, "model": model,
            "voice": voice}


def _split_orpheus_chunks(text: str) -> list[str]:
    """The script split into chunks of at most 200 characters
    for Orpheus: sentence-aware (a sentence never straddles
    two chunks unless it is itself over the cap), then
    greedily packed so short neighbours share one request —
    fewer requests against the 100/day and 10 RPM caps."""
    text = " ".join((text or "").split())
    if not text:
        return []
    pieces: list[str] = []
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        while len(sentence) > ORPHEUS_MAX_INPUT_CHARS:
            cut = sentence.rfind(" ", 0, ORPHEUS_MAX_INPUT_CHARS + 1)
            if cut <= 0:
                cut = ORPHEUS_MAX_INPUT_CHARS
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if sentence:
            pieces.append(sentence)
    chunks: list[str] = []
    for piece in pieces:
        if chunks and len(chunks[-1]) + 1 + len(piece) \
                <= ORPHEUS_MAX_INPUT_CHARS:
            chunks[-1] = chunks[-1] + " " + piece
        else:
            chunks.append(piece)
    return chunks


def _orpheus_request_chunk(api_key: str, model: str, voice: str,
                           text: str, timeout: float) -> bytes:
    """One Orpheus speech request. Returns the raw WAV bytes.
    Raises RuntimeError on any failure — HTTP status (with the
    body's first 200 chars, so a 400 model_terms_required is
    visible in the log), empty audio, or a transport error.
    The caller treats every raise as 'fall back to gTTS'."""
    try:
        resp = httpx.post(
            ORPHEUS_SPEECH_URL,
            json={"model": model, "input": text, "voice": voice,
                  "response_format": "wav"},
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout)
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Orpheus TTS request failed: {exc}") from exc
    if resp.status_code != 200:
        raise RuntimeError(
            f"Orpheus TTS HTTP {resp.status_code}: "
            f"{resp.text[:200]}")
    if not resp.content:
        raise RuntimeError("Orpheus TTS returned empty audio")
    return resp.content


def _combine_wav(chunks: list[bytes]) -> bytes:
    """Join per-chunk WAVs into one WAV: the frames are
    concatenated under the first chunk's params (same model
    and voice, so the params must match — a mismatch, or a
    chunk that is not a WAV at all, raises and the caller
    falls back to gTTS). Naive byte concatenation would
    produce a corrupt file (a WAV header mid-stream)."""
    frames: list[bytes] = []
    params: tuple | None = None
    for data in chunks:
        try:
            with wave.open(io.BytesIO(data), "rb") as wav:
                this = (wav.getnchannels(), wav.getsampwidth(),
                        wav.getframerate())
                frames.append(wav.readframes(wav.getnframes()))
        except (wave.Error, EOFError) as exc:
            raise ValueError(
                f"invalid Orpheus WAV chunk: {exc}") from exc
        if params is None:
            params = this
        elif this != params:
            raise ValueError(
                "Orpheus WAV params changed mid-script")
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(params[0])
        wav.setsampwidth(params[1])
        wav.setframerate(params[2])
        for frame in frames:
            wav.writeframes(frame)
    return out.getvalue()


def _synthesize_orpheus(script: str, lang: str) \
        -> tuple[tuple[bytes, str] | None, str | None]:
    """Orpheus for the whole script, or (None, reason) on ANY
    failure (no Groq config, terms not accepted, 429, timeout,
    bad audio) — the caller then tries gTTS. The reason is the
    honest cause (§91): the old code returned bare None and the
    failure vanished into a silent browser-voice fallback. A
    failure part-way through abandons the chunks already spoken:
    the fallback speaks the whole script in one voice, never
    half Orpheus and half gTTS."""
    cfg = _orpheus_config(lang)
    if cfg is None:
        return None, ("orpheus_unavailable: the LLM endpoint is "
                      "not Groq, so no shared key exists for voice")
    chunks = _split_orpheus_chunks(script)
    if not chunks:
        return None, "orpheus_failed: empty script"
    if len(chunks) > ORPHEUS_RPM_LIMIT:
        # §97 (3e): a script this long cannot complete on
        # Orpheus inside the RPM window and the 25 s budget —
        # the 11th chunk would 429 mid-script and abandon the
        # attempt after burning the daily budget. Say so
        # honestly and let gTTS speak it, spending nothing.
        return None, ("orpheus_failed: script needs "
                      f"{len(chunks)} Orpheus requests but Groq "
                      "allows 10/min per model, so a full Orpheus "
                      "read cannot finish inside the 25 s budget")
    started = time.monotonic()
    audio_chunks: list[bytes] = []
    for i, chunk in enumerate(chunks):
        remaining = ORPHEUS_BUDGET_SECONDS - (
            time.monotonic() - started)
        if remaining <= 0:
            logger.info(
                "Orpheus TTS budget exhausted after %d/%d chunks; "
                "falling back to gTTS", i, len(chunks))
            return None, ("orpheus_failed: synthesis budget "
                          f"exhausted after {i}/{len(chunks)} chunks "
                          "(10 RPM / 100-per-day caps)")
        # §96 (P1-9): one unit of the per-day per-model budget
        # per chunk, consumed BEFORE the request goes out — a
        # refused chunk abandons Orpheus for the whole script
        # (gTTS speaks it instead), never a half-spoken script.
        if not try_consume(cfg["model"]):
            logger.info(
                "Orpheus daily budget used up for model %s; "
                "falling back to gTTS", cfg["model"])
            return None, ("orpheus_failed: "
                          + budget_exhausted_note(lang))
        try:
            audio_chunks.append(_orpheus_request_chunk(
                cfg["api_key"], cfg["model"], cfg["voice"], chunk,
                timeout=min(ORPHEUS_CHUNK_TIMEOUT_SECONDS,
                            remaining)))
        except Exception as exc:  # noqa: BLE001 — any Orpheus
            # failure means "fall back to gTTS", never a failed
            # request.
            logger.info(
                "Orpheus TTS failed on chunk %d/%d (%s); falling "
                "back to gTTS", i + 1, len(chunks), exc)
            return None, f"orpheus_failed: {exc}"
    try:
        data = _combine_wav(audio_chunks)
    except Exception as exc:  # noqa: BLE001 — same fallback.
        logger.info("Orpheus TTS audio could not be combined "
                    "(%s); falling back to gTTS", exc)
        return None, f"orpheus_failed: {exc}"
    logger.info("Audio overview voice path=orpheus model=%s "
                "voice=%s chunks=%d", cfg["model"], cfg["voice"],
                len(chunks))
    return (data, "audio/wav"), None


def _synthesize_gtts(script: str, lang: str) -> tuple[bytes, str] | None:
    """gTTS into memory. None when it produces no audio. An
    ImportError (the gtts package is not installed) propagates
    — the caller records it as the cause (§91) instead of
    swallowing it into a silent fallback."""
    from gtts import gTTS
    buf = io.BytesIO()
    gTTS(script, lang="ar" if lang == "ar" else "en").write_to_fp(buf)
    data = buf.getvalue()
    return (data, "audio/mpeg") if data else None


def _audio_label(voice_path: str, lang: str) -> dict:
    """The voice label for a synthesised result (§91): which
    engine spoke, and which model/voice — so the client can
    show it instead of the user guessing from the sound. The
    Orpheus model/voice come from the live config (the same
    one the request used); gTTS has no voice name; a client
    fallback has neither."""
    if voice_path == "orpheus":
        cfg = _orpheus_config(lang)
        return {"voice_engine": "orpheus",
                "voice_model": cfg["model"] if cfg else None,
                "voice_name": cfg["voice"] if cfg else None}
    if voice_path == "gtts":
        return {"voice_engine": "gtts", "voice_model": "gtts",
                "voice_name": None}
    return {"voice_engine": "client", "voice_model": None,
            "voice_name": None}


def _synthesize(script: str, lang: str) \
        -> tuple[dict | None, str | None]:
    """Best-effort server audio in a daemon thread with a
    bounded wait — a blocked network must never hang the
    request. Order: Orpheus first, then gTTS. Returns
    (result, None) with result {"audio", "mime", "voice_path",
    "voice_engine", "voice_model", "voice_name"}, or (None,
    error) when neither produced audio (or the wait ran out).
    §91: the error is the honest cause — Orpheus's reason plus
    gTTS's — so the endpoint can report the failure instead of
    silently handing the script to the browser voice. §97 (3e):
    when Orpheus failed and gTTS spoke instead, the result
    also carries "voice_note" with the Orpheus cause — the
    audio still succeeded (error stays None, per §91), but
    the user can see why this is not the Orpheus voice."""
    result: list = []
    errors: list = []

    def _work() -> None:
        try:
            audio, orpheus_reason = _synthesize_orpheus(script, lang)
            if audio:
                result.append({
                    "audio": audio[0], "mime": audio[1],
                    "voice_path": "orpheus",
                    **_audio_label("orpheus", lang)})
                return
            if orpheus_reason:
                errors.append(orpheus_reason)
        except Exception as exc:  # noqa: BLE001 — the reason,
            # not a crash: gTTS is still tried.
            errors.append(f"orpheus_failed: {exc}")
        try:
            audio = _synthesize_gtts(script, lang)
            if audio:
                logger.info("Audio overview voice path=gtts")
                entry = {
                    "audio": audio[0], "mime": audio[1],
                    "voice_path": "gtts",
                    **_audio_label("gtts", lang)}
                if errors:
                    # §97 (3e): the fallback worked, but the
                    # user asked for Orpheus — say why it did
                    # not speak instead of silently serving
                    # gTTS audio under no note at all.
                    entry["voice_note"] = (
                        "Orpheus did not speak ("
                        + "; ".join(errors)
                        + "); this audio is gTTS.")
                result.append(entry)
                return
            errors.append("gtts_failed: no audio produced")
        except ImportError:
            errors.append("gtts_unavailable: gtts package "
                          "not installed")
        except Exception as exc:  # noqa: BLE001 — the reason,
            # not a crash: the endpoint reports it.
            errors.append(f"gtts_failed: {exc}")

    thread = threading.Thread(target=_work, daemon=True)
    thread.start()
    thread.join(timeout=SYNTH_TIMEOUT_SECONDS)
    if thread.is_alive():
        # §96 (F6): the timeout note keeps the accumulated
        # causes (Orpheus's reason, gTTS's if it got that far)
        # — a bare "timed out" is not diagnosable, and the
        # next failure would look identical to this one.
        detail = ("synthesis_timed_out: neither voice "
                  "answered within "
                  f"{SYNTH_TIMEOUT_SECONDS:.0f} s")
        if errors:
            detail += " (" + "; ".join(errors) + ")"
        return None, detail
    if result and result[0]:
        return result[0], None
    return None, "; ".join(errors) if errors else (
        "synthesis_failed: no server voice produced audio")
