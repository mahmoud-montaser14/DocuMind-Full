"""OCR for notebook sources (§97, item 12): extract the text
from an image with Gemini vision.

Transport: the native Gemini generateContent API — the SAME
call the free-chat search grounding already makes live
(problem3_agent/search.py: _GENERATE_URL, same model
gemini-3.5-flash-lite, same GEMINI_API_KEY, same
`x-goog-api-key` header). The only new part is the request
shape: an `inlineData` image part beside the text prompt,
which generateContent supports natively for this multimodal
model. No new key, no new host, no new credential: the key
is read from the environment exactly like the grounding path
(and like llm.py's Gemini chain entry), never stored or
logged.

Reachability is a configuration fact, not a billable probe:
`ocr_available()` is True exactly when a real Gemini key is
configured — no vision call is made to check. The first live
OCR attempt is the real proof that the vision path works
end to end (no vision call has ever been made from this
codebase before §97); a failure then surfaces honestly as
ocr_failed, never as invented text.

The extraction itself is one bounded call (25 s, one
attempt). An image with no readable text returns "" — the
caller turns that into an honest ocr_no_text error and
creates NO document.
"""
from __future__ import annotations

import base64
import os

import httpx

OCR_MODEL = "gemini-3.5-flash-lite"
_GENERATE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{OCR_MODEL}:generateContent")

# Gemini inlineData: 20 MB per request is the API cap; the
# endpoint caps uploads well below that so a phone photo fits
# inside the function timeout.
MAX_IMAGE_BYTES = 10_000_000
ALLOWED_IMAGE_TYPES = frozenset({
    "image/jpeg", "image/png", "image/webp", "image/gif"})

_OCR_TIMEOUT_S = 25.0
_OCR_MAX_TOKENS = 4096

_OCR_SYSTEM = (
    "Transcribe all text visible in this image exactly as "
    "written, preserving line breaks. Reply with only the "
    "transcribed text — no commentary, no description of the "
    "image. If the image contains no readable text, reply "
    "with an empty string.")
_LANG_NAMES = {"ar": "Arabic", "en": "English"}

_PLACEHOLDERS = {"", "<redacted>", "xxx"}


class OCRError(RuntimeError):
    """The vision call failed (network, HTTP error, bad reply)."""


def _gemini_api_key() -> str | None:
    """The configured Gemini key, or None when missing or a
    placeholder — the same rule the grounding path uses
    (problem3_agent/search.py:_api_key)."""
    key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key or "your_" in key.lower() or \
            key.lower() in _PLACEHOLDERS:
        return None
    return key


def ocr_available() -> tuple[bool, str | None]:
    """(available, reason): True exactly when a real Gemini
    key is configured. Cheap — no billable vision call, just
    the same configuration check the search grounding makes.
    The reason names what is missing so the client can say
    so instead of showing a dead OCR row."""
    if _gemini_api_key() is None:
        return False, ("OCR needs a Gemini API key "
                       "(GEMINI_API_KEY), which is not configured.")
    return True, None


def extract_text(image_bytes: bytes, mime_type: str,
                 language: str | None = None,
                 timeout_s: float = _OCR_TIMEOUT_S,
                 http_post=None) -> str:
    """The transcribed text of one image, or "" when it holds
    no readable text. Raises OCRError on any API / network /
    reply failure — the caller must not invent text then.
    `http_post` is injectable for tests (defaults to
    httpx.post), the same pattern as the grounding call."""
    available, reason = ocr_available()
    if not available:
        raise OCRError(reason or "OCR is not available.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise OCRError(
            f"Image is too large ({len(image_bytes)} bytes, "
            f"max {MAX_IMAGE_BYTES}).")
    if mime_type not in ALLOWED_IMAGE_TYPES:
        raise OCRError(f"Unsupported image type '{mime_type}'.")
    prompt = _OCR_SYSTEM
    lang = (language or "").strip().lower()
    if lang in _LANG_NAMES:
        prompt += f" The text in the image is in {_LANG_NAMES[lang]}."
    encoded = base64.b64encode(image_bytes).decode("ascii")
    body = {
        "contents": [{
            "role": "user",
            "parts": [
                {"text": prompt},
                {"inlineData": {"mimeType": mime_type,
                                "data": encoded}},
            ],
        }],
        "generationConfig": {"temperature": 0.0,
                             "maxOutputTokens": _OCR_MAX_TOKENS},
    }
    post = http_post or httpx.post
    try:
        resp = post(
            _GENERATE_URL, json=body,
            headers={"x-goog-api-key": _gemini_api_key(),
                     "Content-Type": "application/json"},
            timeout=timeout_s)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:  # noqa: BLE001 - any failure is OCRError
        raise OCRError(f"Gemini vision call failed: {exc}") from exc
    candidates = data.get("candidates") or []
    if not candidates:
        raise OCRError("Gemini returned no candidates.")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts).strip()
