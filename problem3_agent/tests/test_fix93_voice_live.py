"""§93 (server) — live two-way voice conversation: voice-mode
replies must actually be SHORT, because the client speaks each
reply in ONE /tts call (one text of at most 200 chars per
Orpheus request, 100 requests/day per model). A prompt bound is
a wish, not a guarantee — so the server enforces it
deterministically: the voice system prompt carries the explicit
bound, and _voice_speakable_excerpt trims a long voice reply to
its first complete speakable sentences within 200 chars. A
reply whose first sentence does not fit is left as-is (the
client shows the text with an honest note, never a clipped
fragment), and no other mode is ever trimmed.

No LLM key needed: the model and the search chain are stubbed.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent import free_router as free_router_module
from problem3_agent.agent import (
    _MODE_SYSTEM_PROMPTS,
    _VOICE_MAX_CHARS,
    _voice_speakable_excerpt,
    clear_sessions,
)
from problem3_agent.app import router as agent_router

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_sessions():
    clear_sessions()
    free_router_module._LLM_CACHE.clear()
    free_router_module._DOC_CACHE.clear()
    yield
    clear_sessions()
    free_router_module._LLM_CACHE.clear()
    free_router_module._DOC_CACHE.clear()


def _chat(session_id, message, **kwargs):
    body = {"session_id": session_id, "message": message}
    body.update(kwargs)
    r = client.post("/agent/chat", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def _no_search(monkeypatch):
    """No search keys: the Gemini branch stays off and the
    fallback search returns nothing unless a test overrides it."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kwargs: {"provider": None, "results": [],
                                   "failed": []})


# --- The voice system prompt ------------------------------------------


def test_voice_prompt_carries_an_explicit_short_bound():
    """§93: the voice prompt must state the length bound the
    model can follow — at most 3 short sentences, about 200
    characters — not just "be concise"."""
    prompt = _MODE_SYSTEM_PROMPTS["voice"]
    assert "3" in prompt, prompt
    assert "200" in prompt, prompt
    assert "sentence" in prompt.lower(), prompt
    # The speakable-style rules survive alongside the bound.
    assert "listening" in prompt.lower(), prompt
    assert "code" in prompt.lower(), prompt
    assert "table" in prompt.lower(), prompt


def test_voice_budget_is_the_tts_budget():
    """The server-side budget is the TTS budget: one Orpheus
    request takes at most 200 characters."""
    assert _VOICE_MAX_CHARS == 200


# --- _voice_speakable_excerpt ------------------------------------------


def test_excerpt_short_reply_passes_through_unchanged():
    """A short reply is returned as-is, not truncated."""
    reply = "Space is vast and mostly empty."
    excerpt, truncated = _voice_speakable_excerpt(reply)
    assert excerpt == reply
    assert truncated is False


def test_excerpt_long_reply_keeps_first_sentences_within_budget():
    """A long reply is cut to its first complete sentences
    that fit in 200 chars — no clipped sentence, no tail."""
    reply = (
        "Space is vast and mostly empty. "
        "Stars are giant balls of hot gas that shine by nuclear "
        "fusion. "
        "Planets orbit stars, and our Earth is one of eight "
        "planets around the Sun. "
        "Galaxies hold billions of stars together with gravity. "
        "The universe is still expanding today.")
    excerpt, truncated = _voice_speakable_excerpt(reply)
    assert truncated is True
    assert len(excerpt) <= 200, excerpt
    assert excerpt == (
        "Space is vast and mostly empty. "
        "Stars are giant balls of hot gas that shine by nuclear "
        "fusion. "
        "Planets orbit stars, and our Earth is one of eight "
        "planets around the Sun."), excerpt
    assert "Galaxies" not in excerpt, excerpt


def test_excerpt_strips_markdown():
    """Fences, links, bold, headings and list markers are
    stripped — the excerpt is speakable words, not markup."""
    reply = (
        "## About space\n"
        "Space is **vast** and mostly empty. "
        "See [NASA](https://nasa.gov) for more. "
        "```python\n"
        "x = 1\n"
        "```\n"
        "- Stars shine.\n"
        "- Planets orbit.\n"
        "The universe is still expanding today. "
        "Galaxies hold billions of stars together with gravity. "
        "Light from the Sun takes eight minutes to reach us.")
    excerpt, truncated = _voice_speakable_excerpt(reply)
    assert truncated is True
    assert "##" not in excerpt and "**" not in excerpt, excerpt
    assert "```" not in excerpt and "x = 1" not in excerpt, excerpt
    assert "https://nasa.gov" not in excerpt, excerpt
    assert "- " not in excerpt, excerpt
    assert excerpt.startswith(
        "About space Space is vast and mostly empty."), excerpt
    assert "NASA" in excerpt, excerpt
    assert "Galaxies hold billions" in excerpt, excerpt
    assert "Light from the Sun" not in excerpt, excerpt
    assert len(excerpt) <= 200, excerpt


def test_excerpt_no_fitting_first_sentence_returns_empty():
    """One sentence longer than the budget: nothing speakable
    fits, so the excerpt is empty and truncated — the caller
    must show the text with an honest note, never speak a
    clipped fragment."""
    reply = ("Space is vast and mostly empty and full of stars "
             "and planets and galaxies and dust and gas and "
             "dark matter and energy and things we do not yet "
             "understand at all in any complete way whatsoever, "
             "no matter how long we look up at the night sky.")
    assert len(reply) > 200, reply
    excerpt, truncated = _voice_speakable_excerpt(reply)
    assert excerpt == ""
    assert truncated is True


def test_excerpt_empty_input():
    """Empty (or whitespace-only) input returns empty, not
    truncated."""
    assert _voice_speakable_excerpt("") == ("", False)
    assert _voice_speakable_excerpt("   \n  ") == ("", False)
    assert _voice_speakable_excerpt(None) == ("", False)


def test_excerpt_no_terminator_that_fits_returns_whole_text():
    """A reply with no sentence terminator that fits in the
    budget is returned whole (trimmed), not cut."""
    reply = "  Space is vast and mostly empty  "
    excerpt, truncated = _voice_speakable_excerpt(reply)
    assert excerpt == "Space is vast and mostly empty"
    assert truncated is False


def test_excerpt_arabic_sentences_split_on_arabic_terminator():
    """Arabic sentences split on ؟ and . — the first complete
    sentences within budget survive, the rest is dropped."""
    reply = (
        "ما هو الفضاء؟ إنه مكان شاسع وفارغ في معظمه. "
        "النجوم كرات ضخمة من الغاز الساخن تلمع بسبب الاندماج "
        "النووي. "
        "الكواكب تدور حول النجوم، والأرض واحد من ثمانية كواكب "
        "تدور حول الشمس. "
        "المجرات تحتوي على مليارات النجوم.")
    excerpt, truncated = _voice_speakable_excerpt(reply)
    assert truncated is True
    assert len(excerpt) <= 200, excerpt
    assert excerpt.startswith("ما هو الفضاء؟"), excerpt
    assert excerpt.endswith("الشمس."), excerpt
    assert "المجرات" not in excerpt, excerpt


def test_excerpt_respects_custom_budget():
    """The budget is a parameter, not a hardcoded 200."""
    reply = "First sentence here. Second sentence here."
    excerpt, truncated = _voice_speakable_excerpt(reply, 20)
    assert excerpt == "First sentence here."
    assert truncated is True


# --- The wiring: _node_free + handle_message ---------------------------

_LONG_VOICE_REPLY = (
    "Space is vast and mostly empty. "
    "Stars are giant balls of hot gas that shine by nuclear "
    "fusion. "
    "Planets orbit stars, and our Earth is one of eight "
    "planets around the Sun. "
    "Galaxies hold billions of stars together with gravity. "
    "The universe is still expanding today.")
_LONG_VOICE_EXCERPT = (
    "Space is vast and mostly empty. "
    "Stars are giant balls of hot gas that shine by nuclear "
    "fusion. "
    "Planets orbit stars, and our Earth is one of eight "
    "planets around the Sun.")


def test_voice_turn_trims_long_reply_to_speakable_excerpt(
        monkeypatch):
    """§93: a voice-mode turn whose model reply is long comes
    back as the speakable excerpt — short enough for one /tts
    call — not the full reply."""
    _no_search(monkeypatch)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        lambda *a, **k: _LONG_VOICE_REPLY)
    body = _chat("v1", "tell me about space", chat_mode="voice")
    assert body["chat_mode"] == "voice", body
    assert body["reply"] == _LONG_VOICE_EXCERPT, body
    assert len(body["reply"]) <= 200, body


def test_voice_turn_leaves_short_reply_unchanged(monkeypatch):
    """§93: a voice-mode turn whose reply is already short is
    returned exactly as the model wrote it."""
    _no_search(monkeypatch)
    short = "Space is vast and mostly empty."
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        lambda *a, **k: short)
    body = _chat("v2", "tell me about space", chat_mode="voice")
    assert body["reply"] == short, body


def test_voice_turn_leaves_unfitting_reply_as_is(monkeypatch):
    """§93: a voice reply whose first sentence alone exceeds
    the budget is left as-is — the client shows the text with
    an honest note instead of speaking a clipped fragment."""
    _no_search(monkeypatch)
    reply = ("Space is vast and mostly empty and full of stars "
             "and planets and galaxies and dust and gas and "
             "dark matter and energy and things we do not yet "
             "understand at all in any complete way whatsoever, "
             "no matter how long we look up at the night sky.")
    assert len(reply) > 200, reply
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        lambda *a, **k: reply)
    body = _chat("v3", "tell me about space", chat_mode="voice")
    assert body["reply"] == reply, body


def test_free_turn_never_trims_long_reply(monkeypatch):
    """§93: the trim is voice-only — the same long reply in
    free mode comes back whole."""
    _no_search(monkeypatch)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        lambda *a, **k: _LONG_VOICE_REPLY)
    body = _chat("v4", "tell me about space", chat_mode="free")
    assert body["chat_mode"] == "free", body
    assert body["reply"] == _LONG_VOICE_REPLY, body
