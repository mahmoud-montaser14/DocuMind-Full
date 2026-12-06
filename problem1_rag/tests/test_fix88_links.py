"""§88 — Link add: Jina Reader 403 fallback.

Live (2026-12-06, commit 1693580): https://example.com failed
twice with 403 from the r.jina.ai fetch, so the add failed
with a bare 502. The fix: a Jina failure falls back to a
DIRECT fetch (browser User-Agent, stdlib HTML -> text), and
when BOTH fail the error names both causes — never a fake
success, never a bare status.
"""
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.links import _fetch_link_text, _html_to_text

EXAMPLE_HTML = """<html><head><title>Example Domain</title>
<style>body { color: red; }</style>
<script>var secret = "not text";</script></head>
<body><h1>Example Domain</h1>
<p>This domain is for use in illustrative examples.</p>
<p>More information &amp; details here.</p></body></html>"""


class _Resp:
    def __init__(self, text="", status=200):
        self.text = text
        self._status = status

    def raise_for_status(self):
        if self._status >= 400:
            raise httpx.HTTPStatusError(
                f"{self._status} error",
                request=httpx.Request("GET", "https://example.com"),
                response=httpx.Response(self._status))


def _fake_get(jina_status=403, direct_html=EXAMPLE_HTML,
              direct_status=200):
    """A fake http_get that answers Jina and direct fetches
    differently, and records which URLs were requested."""
    calls = []

    def _get(url, **kwargs):
        calls.append(url)
        if url.startswith("https://r.jina.ai/"):
            return _Resp("", status=jina_status)
        return _Resp(direct_html, status=direct_status)

    _get.calls = calls
    return _get


def test_jina_403_falls_back_to_direct_fetch():
    """The live case: r.jina.ai 403s example.com, the direct
    fetch reads the same page fine."""
    get = _fake_get(jina_status=403)
    text = _fetch_link_text("https://example.com", http_get=get)
    assert "Example Domain" in text
    assert "illustrative examples" in text
    assert "not text" not in text  # script content is dropped
    assert get.calls[0].startswith("https://r.jina.ai/")
    assert "https://example.com" in get.calls[1]


def test_jina_success_unchanged():
    """A working Jina fetch is used as before — the direct
    fetch never runs."""
    calls = []

    def _get(url, **kwargs):
        calls.append(url)
        return _Resp("# Example Domain\n\nReadable markdown.")

    text = _fetch_link_text("https://example.com", http_get=_get)
    assert text.startswith("# Example Domain")
    assert len(calls) == 1
    assert calls[0].startswith("https://r.jina.ai/")


def test_both_fail_names_both_causes():
    """Jina 403 AND a direct 500: a ValueError naming both
    causes, so the user sees why instead of a bare 502."""
    get = _fake_get(jina_status=403, direct_status=500)
    with pytest.raises(ValueError) as excinfo:
        _fetch_link_text("https://example.com", http_get=get)
    message = str(excinfo.value)
    assert "Jina Reader" in message
    assert "direct fetch" in message
    assert "example.com" in message


def test_html_to_text_strips_script_style_and_unescapes():
    """The stdlib converter: script/style/noscript go whole,
    block ends become line breaks, entities unescape, and
    the result is readable prose, not tag soup."""
    text = _html_to_text(EXAMPLE_HTML)
    assert "not text" not in text
    assert "color: red" not in text
    assert "Example Domain" in text
    assert "illustrative examples" in text
    assert "& details" in text  # &amp; unescaped
    assert "<" not in text and ">" not in text
    lines = [line for line in text.splitlines() if line.strip()]
    assert len(lines) >= 3


def test_direct_fetch_empty_page_falls_through_to_error():
    """Jina empty AND a direct fetch with no readable text:
    still a ValueError naming both, never an empty success."""
    def _get(url, **kwargs):
        if url.startswith("https://r.jina.ai/"):
            return _Resp("   \n")
        return _Resp("<html></html>")

    with pytest.raises(ValueError) as excinfo:
        _fetch_link_text("https://example.com", http_get=_get)
    assert "Jina Reader" in str(excinfo.value)
    assert "direct fetch" in str(excinfo.value)
