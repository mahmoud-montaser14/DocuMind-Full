"""Link extraction for "Add source" (decisions 75-add, 79-part).

One place decides what a URL becomes as a library document:

- YouTube URLs (youtu.be, youtube.com/watch?v=, /shorts/, /live/,
  /embed/) fetch the video TRANSCRIPT — Arabic AND English
  when both exist (decision 79-fix-4: token retrieval has no
  cross-lingual understanding, so an Arabic-only transcript
  makes English questions abstain — live, an English question
  about a captioned TED talk scored 0.063), either one alone
  when only one exists, then any available transcript
  (manual before auto-generated). The transcript is stored
  as plain text with a [mm:ss] marker at the start of each
  segment line, headed "Transcript (Arabic):" /
  "Transcript (English):" when both languages are stored.
  When a Supadata key is set (SUPADATA_API_KEY, decision
  79-fix-3), Supadata is tried FIRST — it is the only
  transcript source that works from Vercel's IPs. Otherwise
  the first source is youtube-transcript-api (fast when it
  works); when it fails, yt-dlp is tried (decision 79-fix-2:
  the API is IP-blocked from Vercel's shared egress IPs, and
  yt-dlp's android player client often works where the API
  is blocked).
- Every other http(s) URL fetches the page's readable text via
  Jina Reader (keyless, same shape as problem3_agent's
  fetch_page_text — kept local: each problem stays
  self-contained, decision 33).
- A YouTube URL with no transcript (or a failed transcript
  fetch) falls back to the Jina page — the video page instead
  of nothing — and the caller is told which source was used.

The fetch returns (body_text, source, language,
transcript_error): source is "transcript" or "page",
language is the transcript's language code ("ar+en" when
both Arabic and English are stored — decision 79-fix-4)
or None, and transcript_error is the truncated "Class:
message" of a failed YouTube transcript fetch (None
otherwise — decision 79-fix). The stored document's first
lines are built by the caller: "Source: <url>" plus, for
transcripts, a line stating it is the video transcript.

The fetch is capped at MAX_LINK_TEXT_CHARS (50,000): a page
extraction is real, not a snippet, but a single document must
stay bounded for the chunker and the Vercel function.
"""
from __future__ import annotations

import glob
import hashlib
import html
import os
import re
import shutil
import tempfile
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

# Decision 79-fix-3: Supadata (keyed transcript service, free
# 100 credits/month, no card) — GET
# https://api.supadata.ai/v1/transcript?url=<video-url>&lang=<code>
# with header x-api-key. The key is read from the environment
# at call time (never at import time, never logged); when it
# is unset, Supadata is skipped silently.
SUPADATA_TRANSCRIPT_URL = "https://api.supadata.ai/v1/transcript"
SUPADATA_API_KEY_ENV = "SUPADATA_API_KEY"
# Supadata language rounds — Arabic and English are both
# collected when both exist (decision 79-fix-4), then no
# lang param (the service default), mirroring the other
# transcript paths' preference.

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


def _truncate_at_word(text: str,
                       limit: int = TRANSCRIPT_ERROR_MAX_CHARS) -> str:
    """Truncate to at most `limit` chars, at a word boundary,
    with an ellipsis marker when truncated — so a status line
    never ends mid-word (decision 79-fix-2: the 300-char cut
    left "...blocked b)"). The boundary is used only when it
    keeps more than half the text; a single long word (no
    space past the halfway point) is cut at the limit instead
    of collapsing to the class name."""
    if len(text) <= limit:
        return text
    cut = text[:limit - 1]
    space = cut.rfind(" ")
    if space > limit // 2:
        cut = cut[:space]
    return cut + "…"


# Decision 79-fix-4: both languages in one document. A video's
# Arabic and English transcripts are both stored, so questions
# in either language retrieve — P1 retrieval is token
# matching with no cross-lingual understanding, and
# first-match-wins stored Arabic-only (live: an English
# question about a captioned TED talk scored 0.063 and
# abstained). The section headers are the retrieval-visible
# labels; the language value "ar+en" is what the callers
# return and what the stored header line names.
_TRANSCRIPT_SECTION_NAMES = {"ar": "Arabic", "en": "English"}


def _combine_transcript_sections(sections) -> tuple[str, str]:
    """[(body, lang_code)] -> (combined body, language).

    One section: unchanged (its body, its code) — the
    existing single-language behavior, including the cap.
    Two sections: each capped at half of MAX_LINK_TEXT_CHARS
    so a long first section cannot starve the second, headed
    "Transcript (Arabic):" / "Transcript (English):", and
    the language is "ar+en". The headers add ~43 chars on
    top of the two half-caps; the cap is per-section, not
    per-byte-exact on the combined body."""
    if len(sections) == 1:
        body, lang = sections[0]
        return body, lang
    parts = []
    for body, lang in sections:
        name = _TRANSCRIPT_SECTION_NAMES.get(lang, lang)
        parts.append(
            f"Transcript ({name}):\n"
            f"{body[:MAX_LINK_TEXT_CHARS // 2]}")
    return "\n".join(parts), "+".join(
        lang for _, lang in sections)


def _transcript_header(language: str) -> str:
    """The "Video transcript" line for a stored document.
    Both languages stored (decision 79-fix-4) name both:
    "languages: ar, en" instead of "language: ar+en"."""
    langs = (language or "").split("+")
    if len(langs) > 1:
        return ("Video transcript (YouTube, languages: "
                + ", ".join(langs) + ")\n")
    return f"Video transcript (YouTube, language: {language})\n"


# Decision 79-fix-2: yt-dlp subtitle language rounds — Arabic
# and English are both collected when both exist (decision
# 79-fix-4), then any available language as a last resort.
# yt-dlp's own process_subtitles prefers a manual track over
# an auto-generated one for the same language, so each round
# already carries the manual-before-auto preference.
_YTDLP_NOT_INSTALLED = "yt-dlp is not installed"

_VTT_TIMESTAMP_RE = re.compile(
    r"^(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,]\d{3}\s*-->\s*"
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,]\d{3}")


def _parse_vtt(text: str) -> list[str]:
    """WebVTT -> [mm:ss]-marked lines, the same shape the
    youtube-transcript-api path produces.

    Skips the WEBVTT header and NOTE blocks, ignores cue
    identifiers and cue settings, strips inline tags
    (<c.colorE5E5E5>, per-word timestamps <00:00:01.000>),
    unescapes entities, joins multi-line cues with a space,
    and drops consecutive duplicate lines (auto-captions
    repeat the same text across overlapping cues)."""
    lines: list[str] = []
    start: int | None = None
    pending: list[str] = []

    def flush() -> None:
        nonlocal pending
        if start is None or not pending:
            pending = []
            return
        joined = html.unescape(
            " ".join(p.strip() for p in pending if p.strip()))
        pending = []
        if not joined:
            return
        # Duplicate of the previous line (overlapping cues)?
        if lines and lines[-1].split(" ", 1)[1] == joined:
            return
        lines.append(f"[{start // 60:02d}:{start % 60:02d}] {joined}")

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            flush()
            start = None
            continue
        if line.startswith("WEBVTT") or line.startswith("NOTE"):
            continue
        match = _VTT_TIMESTAMP_RE.match(line)
        if match:
            flush()
            hours = int(match.group(1) or 0)
            start = hours * 3600 + int(match.group(2)) * 60 \
                + int(match.group(3))
            continue
        if start is not None:
            # Cue text (may span lines); strip inline tags.
            pending.append(re.sub(r"<[^>]*>", "", line))
        # Else: a cue identifier or header metadata — ignore.
    flush()
    return lines


def _pick_ytdlp_vtt(files: list[str]) -> str:
    """The VTT file to use when a round wrote several (the
    '.*' round): prefer English, else the first alphabetically
    — deterministic, and English is the most useful fallback
    language for the user."""
    for path in files:
        lang = _vtt_lang(path)
        if lang == "en" or lang.startswith("en-"):
            return path
    return files[0]


def _vtt_lang(path: str) -> str:
    """The subtitle language from a yt-dlp file name
    <video-id>.<lang>.vtt (the id has no dots)."""
    stem = os.path.basename(path)
    if stem.endswith(".vtt"):
        stem = stem[:-4]
    return stem.split(".", 1)[1] if "." in stem else "unknown"


def _ytdlp_round(video_id: str, langs: list[str],
                 factory) -> tuple[str, str] | None:
    """One yt-dlp subtitle round: (body, language), or None
    when the round wrote no usable VTT. Each round writes
    into its own temp dir under /tmp, removed afterwards.
    Raises TranscriptUnavailable on a download error — the
    caller decides whether that aborts the fetch."""
    url = f"https://www.youtube.com/watch?v={video_id}"
    tmpdir = tempfile.mkdtemp(prefix="ytdlp-subs-")
    try:
        opts = {
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": langs,
            "subtitlesformat": "vtt/best",
            "outtmpl": os.path.join(tmpdir, "%(id)s.%(ext)s"),
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            # Bound the fallback: the API path already spent
            # ~60 s failing, and a Vercel function must not
            # hang indefinitely on a second source.
            "socket_timeout": 20,
            "retries": 2,
            "extractor_args": {
                "youtube": {"player_client": ["android", "web"]}},
        }
        try:
            with factory(opts) as ydl:
                ydl.extract_info(url, download=True)
        except Exception as exc:
            raise TranscriptUnavailable(str(exc)) from exc
        vtt_files = sorted(glob.glob(
            os.path.join(tmpdir, "*.vtt")))
        if not vtt_files:
            return None
        path = _pick_ytdlp_vtt(vtt_files)
        with open(path, encoding="utf-8") as handle:
            lines = _parse_vtt(handle.read())
        if not lines:
            return None
        body = "\n".join(lines).strip()
        if not body:
            return None
        return body[:MAX_LINK_TEXT_CHARS], _vtt_lang(path)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _fetch_youtube_transcript_ytdlp(
        video_id: str, ytdlp_factory=None) -> tuple[str, str]:
    """The video transcript via yt-dlp subtitle download, as
    ([mm:ss]-marked lines, language).

    Decision 79-fix-2: youtube-transcript-api is IP-blocked
    from Vercel's shared egress IPs (live: RequestBlocked on
    a captioned TED talk). yt-dlp fetches subtitles through
    different YouTube player clients — android first, then
    web — and often works where the API is blocked. Only
    subtitles are downloaded (skip_download). Decision
    79-fix-4: Arabic and English are BOTH collected when
    both exist (one round each), then any language as a
    last resort. The factory is injectable for tests;
    otherwise a real yt_dlp.YoutubeDL is built. Raises
    TranscriptUnavailable on any failure — the caller falls
    back to the video page."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise TranscriptUnavailable(_YTDLP_NOT_INSTALLED) from exc
    factory = ytdlp_factory or yt_dlp.YoutubeDL
    collected = []
    for langs in (["ar"], ["en"]):
        found = _ytdlp_round(video_id, langs, factory)
        if found is not None:
            collected.append(found)
    if collected:
        return _combine_transcript_sections(collected)
    found = _ytdlp_round(video_id, [".*"], factory)
    if found is not None:
        return found
    raise TranscriptUnavailable(
        f"No subtitle track found for video '{video_id}' "
        "via yt-dlp.")


def _supadata_round(client, url: str, lang: str | None,
                    api_key: str) -> tuple[str, str] | None:
    """One Supadata language round: (body, language), or None
    when the service has no transcript in this language (a
    404, an empty content list, or only empty segments).
    Hard errors (401/402/429/5xx, a malformed body) raise
    TranscriptUnavailable — the caller decides whether that
    aborts the fetch. The key travels only in the x-api-key
    header — it is never included in any raised message or
    log."""
    params = {"url": url}
    if lang is not None:
        params["lang"] = lang
    try:
        resp = client.get(
            SUPADATA_TRANSCRIPT_URL, params=params,
            headers={"x-api-key": api_key}, timeout=30.0)
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        if exc.response is not None \
                and exc.response.status_code == 404:
            # No transcript in this language — a miss, not
            # a failure.
            return None
        raise TranscriptUnavailable(str(exc)) from exc
    except httpx.HTTPError as exc:
        raise TranscriptUnavailable(str(exc)) from exc
    try:
        data = resp.json()
    except ValueError as exc:
        raise TranscriptUnavailable(
            "Supadata returned a malformed response") from exc
    if not isinstance(data, dict):
        raise TranscriptUnavailable(
            "Supadata returned a malformed response")
    content = data.get("content")
    if content is None or not isinstance(content, list):
        raise TranscriptUnavailable(
            "Supadata returned a malformed response")
    if not content:
        return None
    lines = []
    for seg in content:
        if not isinstance(seg, dict):
            continue
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        try:
            start = int(seg.get("offset", 0)) // 1000
        except (TypeError, ValueError):
            start = 0
        lines.append(
            f"[{start // 60:02d}:{start % 60:02d}] {text}")
    body = "\n".join(lines).strip()
    if not body:
        return None
    language = data.get("lang") or lang or "unknown"
    return body[:MAX_LINK_TEXT_CHARS], language


def _fetch_youtube_transcript_supadata(
        video_id: str, url: str, api_key: str,
        http_client=None) -> tuple[str, str]:
    """The video transcript via Supadata, as ([mm:ss]-marked
    lines, language).

    Decision 79-fix-3: youtube-transcript-api is IP-blocked
    from Vercel and yt-dlp is bot-walled there; Supadata is
    the keyed service that works from a cloud IP. Decision
    79-fix-4: Arabic and English are BOTH collected when
    both exist (one request each — 2 credits on the Free
    plan when both exist, 1 per call), then the service
    default when neither exists. A hard error aborts only
    when nothing is collected yet (a 401 must surface, not
    silently fall through); once one language is stored, a
    second round failing is tolerated and what was collected
    is returned — a partial transcript beats no transcript.
    The key travels only in the x-api-key header — it is
    never included in any raised message or log. The
    http_client is injectable for tests (an object with
    .get); otherwise the httpx module is used. Raises
    TranscriptUnavailable on any failure — the caller falls
    back to the next source."""
    client = http_client or httpx
    collected = []
    for lang in ("ar", "en"):
        try:
            found = _supadata_round(client, url, lang, api_key)
        except TranscriptUnavailable:
            if not collected:
                raise
            break
        if found is not None:
            collected.append(found)
    if collected:
        return _combine_transcript_sections(collected)
    found = _supadata_round(client, url, None, api_key)
    if found is None:
        raise TranscriptUnavailable(
            f"No transcript available for video '{video_id}' "
            "via Supadata.")
    return found


def _find_transcript(listing, langs):
    """The best transcript in the listing for langs (manual,
    then auto-generated), or None when the listing has none
    in those languages."""
    from youtube_transcript_api import NoTranscriptFound
    for generated in (False, True):
        try:
            return (listing.find_generated_transcript(langs)
                    if generated
                    else listing.find_transcript(langs))
        except NoTranscriptFound:
            continue
    return None


def _transcript_lines(transcript, video_id: str) -> str:
    """A fetched transcript as [mm:ss]-marked lines (no cap
    — the caller caps). Raises TranscriptUnavailable on a
    fetch failure; an empty transcript returns "" so the
    caller treats it as a miss and tries the next language
    instead of failing the whole fetch."""
    from youtube_transcript_api import (
        NoTranscriptFound, TranscriptsDisabled, VideoUnavailable,
        YouTubeRequestFailed)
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
    return "\n".join(lines).strip()


def _fetch_youtube_transcript(video_id: str, api=None) -> tuple[str, str]:
    """The video transcript as ([mm:ss]-marked lines, language).

    Preference: Arabic AND English when both exist (decision
    79-fix-4 — first-match-wins stored Arabic-only and
    English questions abstained live), either one alone when
    only one exists, then any available transcript (manual
    before auto-generated). The API object is injectable for
    tests; otherwise a real YouTubeTranscriptApi is built.
    Raises TranscriptUnavailable on any failure (no captions,
    video unavailable, request failed, package missing) —
    the caller falls back to the video page.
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
    collected = []
    for langs in (["ar"], ["en"]):
        transcript = _find_transcript(listing, langs)
        if transcript is None:
            continue
        body = _transcript_lines(transcript, video_id)
        if body:
            collected.append((body, langs[0]))
    if collected:
        return _combine_transcript_sections(collected)
    for candidate in listing:
        if candidate.is_generated:
            continue
        body = _transcript_lines(candidate, video_id)
        if body:
            language = (getattr(candidate, "language_code", None)
                        or "unknown")
            return body[:MAX_LINK_TEXT_CHARS], language
    for candidate in listing:
        body = _transcript_lines(candidate, video_id)
        if body:
            language = (getattr(candidate, "language_code", None)
                        or "unknown")
            return body[:MAX_LINK_TEXT_CHARS], language
    raise TranscriptUnavailable(
        f"No transcript available for video '{video_id}'.")


def _fetch_link_text(url: str, http_get=None) -> str:
    """Fetch a page's readable text via Jina Reader — keyless:
    GET https://r.jina.ai/<url> returns the page as Markdown.
    Returns the text capped at MAX_LINK_TEXT_CHARS. Raises on
    any failure or an empty page.

    §88: Jina refuses some pages outright (live: example.com
    403'd twice from r.jina.ai, so the add failed with a bare
    502). A Jina failure now falls back to a DIRECT fetch with
    a browser User-Agent, converted from HTML to text with the
    stdlib only — a page Jina refuses is often perfectly
    readable directly. When BOTH fail, the error names both
    causes, so the user sees why instead of a bare status —
    never a fake success. Raises ValueError (the callers map
    it to a 502), never a bare HTTP status."""
    get = http_get or httpx.get
    jina_error: Exception | None = None
    try:
        resp = get(f"{JINA_READER_URL}{url}", timeout=20.0)
        resp.raise_for_status()
        text = (resp.text or "").strip()
        if not text:
            raise ValueError("Jina Reader returned an empty page")
        return text[:MAX_LINK_TEXT_CHARS]
    except Exception as exc:  # noqa: BLE001 - fall back, then report both
        jina_error = exc
    try:
        return _fetch_link_direct(url, http_get=http_get)
    except Exception as direct_exc:  # noqa: BLE001 - report both causes
        raise ValueError(
            f"Could not read '{url}': Jina Reader failed "
            f"({type(jina_error).__name__}: {jina_error}) and a "
            f"direct fetch failed ({type(direct_exc).__name__}: "
            f"{direct_exc})") from direct_exc


# A direct fetch pretends to be a browser: some sites refuse
# the default httpx User-Agent (or no User-Agent at all) while
# serving a normal browser fine. No key, no new service — the
# same URL, fetched directly.
_DIRECT_FETCH_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/120.0 Safari/537.36"),
    "Accept": ("text/html,application/xhtml+xml,"
               "application/xml;q=0.9,*/*;q=0.8"),
}


def _fetch_link_direct(url: str, http_get=None) -> str:
    """Fetch the URL directly and convert the HTML to readable
    text (stdlib only — see _html_to_text). Raises on any
    failure or when the page has no readable text."""
    get = http_get or httpx.get
    resp = get(url, timeout=20.0, headers=_DIRECT_FETCH_HEADERS,
               follow_redirects=True)
    resp.raise_for_status()
    text = _html_to_text(resp.text or "")
    if not text.strip():
        raise ValueError("direct fetch returned no readable text")
    return text[:MAX_LINK_TEXT_CHARS]


_SCRIPT_STYLE_RE = re.compile(
    r"<(script|style|noscript|template)[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL)
_BLOCK_END_RE = re.compile(
    r"</(p|div|section|article|h[1-6]|li|tr|br|hr)[^>]*>",
    re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"[ \t]+")


def _html_to_text(html_text: str) -> str:
    """HTML -> readable text with the stdlib only: drop script /
    style / noscript / template blocks whole, turn block ends
    into line breaks, strip the remaining tags, unescape
    entities, and collapse whitespace — one non-blank line per
    block, so a page becomes readable prose, not a tag soup."""
    text = _SCRIPT_STYLE_RE.sub(" ", html_text or "")
    text = _BLOCK_END_RE.sub("\n", text)
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    lines = [_WS_RE.sub(" ", line).strip()
             for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _fetch_link_content(url: str, http_get=None,
                        yt_api=None,
                        ytdlp_factory=None,
                        supadata_http_client=None) -> tuple[str, str, str | None,
                                              str | None]:
    """The link's extractable text as (body, source, language,
    transcript_error).

    YouTube URLs try the transcript first ("transcript", with
    its language code — "ar+en" when both Arabic and English
    are stored, decision 79-fix-4) — Supadata when
    SUPADATA_API_KEY is set (decision 79-fix-3: the only
    source that works from Vercel's IPs, so it runs before
    the blocked API), otherwise youtube-transcript-api, then
    yt-dlp (decision 79-fix-2) — and fall back to the Jina
    video page ("page", None) when no transcript exists or
    every fetch fails.
    Every other URL goes straight to the Jina page.
    transcript_error is None except when a YouTube URL fell
    back to the page: then it is the truncated "Class:
    message" of the LAST transcript failure (the yt-dlp one
    when yt-dlp ran; the API one when yt-dlp is not
    installed), so the caller can show WHY (decision 79-fix
    — the live failure surfaced no reason at all). Raises
    (httpx error / ValueError) only when every source failed
    — the caller turns that into a 502.
    """
    video_id = _youtube_video_id(url)
    if video_id is not None:
        transcript_error = None
        # Decision 79-fix-3: when a Supadata key is set, it
        # is tried FIRST — it is the only transcript source
        # that works from Vercel's IPs, so trying the blocked
        # API first would waste ~60 s. The key is read from
        # the environment at call time, never at import time,
        # and never logged; when unset, Supadata is skipped
        # silently and the order stays API -> yt-dlp -> page.
        supadata_key = os.environ.get(SUPADATA_API_KEY_ENV) or ""
        if supadata_key:
            try:
                body, language = _fetch_youtube_transcript_supadata(
                    video_id, url, supadata_key,
                    http_client=supadata_http_client)
                return body, "transcript", language, None
            except Exception as exc:
                cause = (exc.__cause__
                         if exc.__cause__ is not None else exc)
                transcript_error = _truncate_at_word(
                    f"{type(cause).__name__}: {cause}")
                logger.warning(
                    "Supadata transcript fetch failed for video %s: %s",
                    video_id, transcript_error)
        try:
            body, language = _fetch_youtube_transcript(
                video_id, api=yt_api)
            return body, "transcript", language, None
        except Exception as exc:
            # Any transcript failure (no captions, video
            # unavailable, request failed, library error)
            # falls through to the yt-dlp attempt, then to
            # the video page — the transcript is best-effort,
            # never a reason to fail the add. But the reason
            # is no longer swallowed: live, both a captioned
            # TED talk and the user's video fell back after
            # ~60 s with no visible cause.
            # TranscriptUnavailable wraps the real failure
            # as its __cause__, so unwrap one level for the
            # real class; log the video id only, never the
            # URL (it can carry tracking params).
            cause = exc.__cause__ if exc.__cause__ is not None else exc
            transcript_error = _truncate_at_word(
                f"{type(cause).__name__}: {cause}")
            logger.warning(
                "YouTube transcript fetch failed for video %s: %s",
                video_id, transcript_error)
        # Decision 79-fix-2: the API is IP-blocked from
        # Vercel's shared egress IPs (live RequestBlocked on
        # a captioned TED talk) — yt-dlp's android player
        # client often works where the API is blocked, so it
        # is tried before giving up on the transcript.
        try:
            body, language = _fetch_youtube_transcript_ytdlp(
                video_id, ytdlp_factory=ytdlp_factory)
            return body, "transcript", language, None
        except TranscriptUnavailable as exc:
            if str(exc) == _YTDLP_NOT_INSTALLED:
                # yt-dlp absent: keep the API error — it is
                # the real reason, not the missing package.
                pass
            else:
                cause = (exc.__cause__
                         if exc.__cause__ is not None else exc)
                transcript_error = _truncate_at_word(
                    f"{type(cause).__name__}: {cause}")
                logger.warning(
                    "yt-dlp transcript fetch failed for video %s: %s",
                    video_id, transcript_error)
        except Exception as exc:
            # Anything unexpected in the yt-dlp path (a file
            # read, the VTT parse) also falls back to the
            # page — never fails the add.
            transcript_error = _truncate_at_word(
                f"{type(exc).__name__}: {exc}")
            logger.warning(
                "yt-dlp transcript fetch failed for video %s: %s",
                video_id, transcript_error)
    else:
        transcript_error = None
    return (_fetch_link_text(url, http_get=http_get), "page", None,
            transcript_error)
