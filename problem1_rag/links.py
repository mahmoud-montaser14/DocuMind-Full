"""Link extraction for "Add source" (decisions 75-add, 79-part).

One place decides what a URL becomes as a library document:

- YouTube URLs (youtu.be, youtube.com/watch?v=, /shorts/, /live/,
  /embed/) fetch the video TRANSCRIPT (youtube-transcript-api,
  no key) — Arabic first, then English, then any available
  transcript (manual before auto-generated). The transcript is
  stored as plain text with a [mm:ss] marker at the start of
  each segment line.
- Every other http(s) URL fetches the page's readable text via
  Jina Reader (keyless, same shape as problem3_agent's
  fetch_page_text — kept local: each problem stays
  self-contained, decision 33).
- A YouTube URL with no transcript (or a failed transcript
  fetch) falls back to the Jina page — the video page instead
  of nothing — and the caller is told which source was used.

The fetch returns (body_text, source, language,
transcript_error): source is "transcript" or "page",
language is the transcript's language code or None, and
transcript_error is the truncated "Class: message" of a
failed YouTube transcript fetch (None otherwise — decision
79-fix). The stored document's first lines are built by
the caller: "Source: <url>" plus, for transcripts, a line
stating it is the video transcript.

The fetch is capped at MAX_LINK_TEXT_CHARS (50,000): a page
extraction is real, not a snippet, but a single document must
stay bounded for the chunker and the Vercel function.
"""
from __future__ import annotations

import hashlib
import re
from urllib.parse import parse_qs, urlparse

import httpx
from fastapi import HTTPException

from .logging_config import logger

# Decision 75-add: links are fetched through Jina Reader
# (keyless, same shape as problem3_agent/search.py's
# fetch_page_text — kept local: each problem stays
# self-contained, decision 33).
JINA_READER_URL = "https://r.jina.ai/"
MAX_LINK_URL_CHARS = 2048
# Decision 79-part: raised from 4,000 (a snippet) to 50,000 so
# a page extraction is the page, not its first screen.
MAX_LINK_TEXT_CHARS = 50000
# Decision 79-fix: the transcript failure reason shown to the
# user (and logged) is truncated — the raw provider message
# can be long, and the status line must stay short.
TRANSCRIPT_ERROR_MAX_CHARS = 300

_YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTUBE_PATH_RE = re.compile(
    r"^/(?:shorts|live|embed|v)/([A-Za-z0-9_-]{11})(?:/|$)")


class TranscriptUnavailable(Exception):
    """No usable transcript for a YouTube video (disabled,
    unavailable, or the fetch failed). The caller falls back
    to the video page instead of failing the whole add."""


def _clean_link_url(url) -> str:
    """An http(s) URL of at most 2048 chars, or 400."""
    url = (url or "").strip()
    if not url or len(url) > MAX_LINK_URL_CHARS:
        raise HTTPException(
            status_code=400,
            detail="url must be an http(s) URL of at most "
                   "2048 characters.")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HTTPException(
            status_code=400,
            detail="url must start with http:// or https://")
    return url


def _link_doc_id(url: str) -> str:
    """Deterministic doc_id for a link: link_<host>_<8-hex>.txt.

    The hex is the first 8 of sha256(url), so adding the same
    link twice maps to the same document — a re-add re-fetches
    and replaces the content (decision 79-part refresh) instead
    of ingesting a duplicate. A different URL collides only on
    the same 8 hex digits (1 in 4 billion), like the upload
    path's first random draw.
    """
    host = (urlparse(url).hostname or "link").lower()
    host = re.sub(r"[^a-z0-9]+", "-", host).strip("-") or "link"
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:8]
    return f"link_{host}_{digest}.txt"


def _youtube_video_id(url: str) -> str | None:
    """The 11-char video id for a YouTube URL, or None.

    Covered forms: youtu.be/<id>, youtube.com/watch?v=<id>,
    /shorts/<id>, /live/<id>, /embed/<id>, /v/<id> — on
    youtube.com and its subdomains (www., m., music.). A
    watch URL without a valid v= is not a video link.
    """
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host == "youtu.be" or host.endswith(".youtu.be"):
        first = parsed.path.strip("/").split("/")[0]
        return first if _YOUTUBE_ID_RE.match(first) else None
    if host != "youtube.com" and not host.endswith(".youtube.com"):
        return None
    vals = parse_qs(parsed.query).get("v") or []
    if vals and _YOUTUBE_ID_RE.match(vals[0]):
        return vals[0]
    match = _YOUTUBE_PATH_RE.match(parsed.path)
    return match.group(1) if match else None


def _fetch_youtube_transcript(video_id: str, api=None) -> tuple[str, str]:
    """The video transcript as ([mm:ss]-marked lines, language).

    Preference: Arabic, then English, then any available
    transcript (manual before auto-generated). The API object
    is injectable for tests; otherwise a real
    YouTubeTranscriptApi is built. Raises
    TranscriptUnavailable on any failure (no captions, video
    unavailable, request failed, package missing) — the
    caller falls back to the video page.
    """
    try:
        from youtube_transcript_api import (
            NoTranscriptFound, TranscriptsDisabled, VideoUnavailable,
            YouTubeRequestFailed, YouTubeTranscriptApi)
    except ImportError as exc:
        raise TranscriptUnavailable(
            "youtube-transcript-api is not installed") from exc
    try:
        listing = (api or YouTubeTranscriptApi()).list(video_id)
    except (TranscriptsDisabled, VideoUnavailable,
            YouTubeRequestFailed, NoTranscriptFound) as exc:
        raise TranscriptUnavailable(str(exc)) from exc
    transcript = None
    for langs in (["ar"], ["en"]):
        for generated in (False, True):
            try:
                transcript = (
                    listing.find_generated_transcript(langs)
                    if generated
                    else listing.find_transcript(langs))
                break
            except NoTranscriptFound:
                continue
        if transcript is not None:
            break
    if transcript is None:
        for candidate in listing:
            if not candidate.is_generated:
                transcript = candidate
                break
        if transcript is None:
            for candidate in listing:
                transcript = candidate
                break
    if transcript is None:
        raise TranscriptUnavailable(
            f"No transcript available for video '{video_id}'.")
    try:
        fetched = transcript.fetch()
    except (TranscriptsDisabled, VideoUnavailable,
            YouTubeRequestFailed, NoTranscriptFound) as exc:
        raise TranscriptUnavailable(str(exc)) from exc
    lines = []
    for seg in fetched:
        text = (seg.text or "").strip()
        if not text:
            continue
        start = int(seg.start)
        lines.append(f"[{start // 60:02d}:{start % 60:02d}] {text}")
    body = "\n".join(lines).strip()
    if not body:
        raise TranscriptUnavailable(
            f"Transcript for video '{video_id}' is empty.")
    language = getattr(transcript, "language_code", None) or "unknown"
    return body[:MAX_LINK_TEXT_CHARS], language


def _fetch_link_text(url: str, http_get=None) -> str:
    """Fetch a page's readable text via Jina Reader — keyless:
    GET https://r.jina.ai/<url> returns the page as Markdown.
    Returns the text capped at MAX_LINK_TEXT_CHARS. Raises on
    any failure or an empty page."""
    get = http_get or httpx.get
    resp = get(f"{JINA_READER_URL}{url}", timeout=20.0)
    resp.raise_for_status()
    text = (resp.text or "").strip()
    if not text:
        raise ValueError("Jina Reader returned an empty page")
    return text[:MAX_LINK_TEXT_CHARS]


def _fetch_link_content(url: str, http_get=None,
                        yt_api=None) -> tuple[str, str, str | None,
                                              str | None]:
    """The link's extractable text as (body, source, language,
    transcript_error).

    YouTube URLs try the transcript first ("transcript", with
    its language code) and fall back to the Jina video page
    ("page", None) when no transcript exists or the fetch
    fails. Every other URL goes straight to the Jina page.
    transcript_error is None except when a YouTube URL fell
    back to the page: then it is the truncated "Class:
    message" of the transcript failure, so the caller can
    show WHY (decision 79-fix — the live failure surfaced
    no reason at all). Raises (httpx error / ValueError)
    only when every source failed — the caller turns that
    into a 502.
    """
    video_id = _youtube_video_id(url)
    if video_id is not None:
        try:
            body, language = _fetch_youtube_transcript(
                video_id, api=yt_api)
            return body, "transcript", language, None
        except Exception as exc:
            # Any transcript failure (no captions, video
            # unavailable, request failed, library error)
            # falls back to the video page — the transcript
            # is best-effort, never a reason to fail the add.
            # But the reason is no longer swallowed: live,
            # both a captioned TED talk and the user's video
            # fell back after ~60 s with no visible cause.
            # TranscriptUnavailable wraps the real failure
            # as its __cause__, so unwrap one level for the
            # real class; log the video id only, never the
            # URL (it can carry tracking params).
            cause = exc.__cause__ if exc.__cause__ is not None else exc
            transcript_error = (
                f"{type(cause).__name__}: {cause}"
                )[:TRANSCRIPT_ERROR_MAX_CHARS]
            logger.warning(
                "YouTube transcript fetch failed for video %s: %s",
                video_id, transcript_error)
    else:
        transcript_error = None
    return (_fetch_link_text(url, http_get=http_get), "page", None,
            transcript_error)
