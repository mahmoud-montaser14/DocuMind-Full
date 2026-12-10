"""Website tiny-voca TTS — POST /agent/diacritize tests.

All LLM calls are faked by monkeypatch (NO live LLM calls,
ever): the fake records its messages and returns a fixed
diacritized string, so the tests prove the endpoint's own
contract — verbatim prompt, cache, limits, timings,
pass-through — not the model's diacritization quality (that
is live-verified after push, on real Egyptian sentences).
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import diacritize

app = FastAPI()
app.include_router(diacritize.router)
client = TestClient(app)

FAKE_DIACRITIZED = "إِزَّيَّكَ يَا زَعِيم، أَخْبَارُكَ أَيْهْ؟"
FAKE_PROVIDER = "groq"


@pytest.fixture(autouse=True)
def _clear_cache():
    diacritize._cache.clear()
    yield
    diacritize._cache.clear()


@pytest.fixture
def fake_llm(monkeypatch):
    """Fake chat(): records messages, returns FAKE_DIACRITIZED,
    reports FAKE_PROVIDER. available() True."""
    calls = []

    def _chat(messages, temperature=0.0, max_tokens=None,
              timeout_s=None, max_attempts=None, min_interval=None,
              deadline=None):
        calls.append({"messages": messages,
                      "temperature": temperature,
                      "max_tokens": max_tokens,
                      "timeout_s": timeout_s,
                      "max_attempts": max_attempts,
                      "min_interval": min_interval,
                      "deadline": deadline})
        return FAKE_DIACRITIZED

    monkeypatch.setattr(diacritize.llm, "chat", _chat)
    monkeypatch.setattr(diacritize.llm, "available", lambda: True)
    monkeypatch.setattr(diacritize.llm, "last_provider_name",
                        lambda: FAKE_PROVIDER)
    return calls


# (a) The module PROMPT is Mahmoud's verbatim prompt: all 7
# numbered instructions + the exact example pair.
def test_prompt_is_verbatim():
    assert "1. ضع التشكيل على كل حرف يحتاج إلى تشكيل، دون إهمال أي موضع." in diacritize.PROMPT
    assert "2. استخدم قواعد النطق العامي المصري، وليس النطق الفصحى." in diacritize.PROMPT
    assert "3. حافظ على الكلمات والتعبيرات العامية كما هي دون تحويلها إلى الفصحى." in diacritize.PROMPT
    assert "4. راعِ نطق الحروف والحركات والسكون والشدة والتنوين بدقة." in diacritize.PROMPT
    assert "5. لا تغيّر صياغة الجمل أو ترتيب الكلمات أو علامات الترقيم." in diacritize.PROMPT
    assert "6. لا تضف شرحًا أو تعليقًا أو مقدمة." in diacritize.PROMPT
    assert "7. أخرج النص بعد التشكيل فقط." in diacritize.PROMPT
    assert "النص: ازيك يا زعيم اخبارك ايه؟" in diacritize.PROMPT
    assert "الناتج: إِزَّيَّكَ يَا زَعِيم، أَخْبَارُكَ أَيْهْ؟" in diacritize.PROMPT


def test_prompt_sent_to_llm_verbatim(fake_llm):
    resp = client.post("/agent/diacritize",
                       json={"text": "ازيك يا زعيم اخبارك ايه؟"})
    assert resp.status_code == 200
    assert len(fake_llm) == 1
    messages = fake_llm[0]["messages"]
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == diacritize.PROMPT
    assert messages[1]["role"] == "user"
    assert messages[1]["content"] == "النص: ازيك يا زعيم اخبارك ايه؟"
    assert fake_llm[0]["temperature"] == 0.0
    assert fake_llm[0]["deadline"] is not None


# (b) Cache hit returns cached=true and does NOT call the LLM
# a second time.
def test_cache_hit_skips_llm(fake_llm):
    first = client.post("/agent/diacritize",
                        json={"text": "ازيك يا زعيم اخبارك ايه؟"})
    assert first.status_code == 200
    assert first.json()["cached"] is False
    second = client.post("/agent/diacritize",
                         json={"text": "ازيك يا زعيم اخبارك ايه؟"})
    assert second.status_code == 200
    assert second.json()["cached"] is True
    assert second.json()["diacritized"] == FAKE_DIACRITIZED
    assert len(fake_llm) == 1


def test_cache_is_per_text(fake_llm):
    client.post("/agent/diacritize", json={"text": "صباح الخير"})
    client.post("/agent/diacritize", json={"text": "مساء الخير"})
    assert len(fake_llm) == 2


# (c) 400 on over-long input (max 800 chars).
def test_over_long_input_is_400(fake_llm):
    resp = client.post("/agent/diacritize",
                       json={"text": "ا" * 801})
    assert resp.status_code == 400
    assert "800" in resp.json()["detail"]
    assert len(fake_llm) == 0


def test_exactly_800_chars_is_ok(fake_llm):
    resp = client.post("/agent/diacritize",
                       json={"text": "ا" * 800})
    assert resp.status_code == 200


# (d) split_diacritize_chunks on UNLISTED Egyptian sentences
# (invented here — university, cooking, football, phone
# battery): sentence boundaries kept, punctuation attached,
# never mid-word, every chunk <= max_chars.
def test_split_multi_sentence_short_text():
    text = ("أنا رايح الجامعة بكرة الصبح بدري عشان عندي محاضرة مهمة. "
            "ماما بتطبخ ملوخية النهاردة والريحة مالية البيت كله. "
            "الأهلي كسب الماتش امبارح بهدفين والجمهور كان مبسوط أوي. "
            "بطارية الموبايل خلصت وأنا في نص المكالمة المهمة.")
    chunks = diacritize.split_diacritize_chunks(text)
    assert chunks == [text]
    assert " ".join(chunks) == text


def test_split_respects_small_max_chars():
    text = ("أنا رايح الجامعة بكرة الصبح بدري. "
            "ماما بتطبخ ملوخية النهاردة.")
    chunks = diacritize.split_diacritize_chunks(text, max_chars=40)
    assert len(chunks) == 2
    assert chunks[0] == "أنا رايح الجامعة بكرة الصبح بدري."
    assert chunks[1] == "ماما بتطبخ ملوخية النهاردة."
    assert all(len(c) <= 40 for c in chunks)


def test_split_long_sentence_with_commas():
    clause = "وهذاكر المحاضرة قبل ما أروح الجامعة الصبح بدري"
    text = "، ".join([clause] * 15) + "."
    assert len(text) > 600
    chunks = diacritize.split_diacritize_chunks(text)
    assert len(chunks) > 1
    assert all(len(c) <= 600 for c in chunks)
    # Nothing lost, nothing split mid-word: rejoining gives the
    # original back (punctuation stays attached).
    assert " ".join(chunks) == text


def test_split_long_sentence_without_commas():
    text = " ".join(["كلمة"] * 200) + "."
    assert len(text) > 600
    chunks = diacritize.split_diacritize_chunks(text)
    assert len(chunks) > 1
    assert all(len(c) <= 600 for c in chunks)
    assert " ".join(chunks) == text
    # No chunk ends or starts mid-word: every chunk is whole
    # words (join equality already proves it, this is explicit).
    for chunk in chunks:
        assert chunk == chunk.strip()
        assert "  " not in chunk


def test_split_arabic_and_latin_ends():
    text = "Are you coming tomorrow? أنا رايح الجامعة بكرة! خلاص تمام."
    chunks = diacritize.split_diacritize_chunks(text, max_chars=30)
    assert chunks == ["Are you coming tomorrow?",
                      "أنا رايح الجامعة بكرة!",
                      "خلاص تمام."]


def test_split_empty():
    assert diacritize.split_diacritize_chunks("") == []
    assert diacritize.split_diacritize_chunks("   ") == []


# (e) timings_ms fields present as numbers >= 0, provider
# echoes the fake provider.
def test_response_shape_and_timings(fake_llm):
    resp = client.post("/agent/diacritize",
                       json={"text": "صباح الخير"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["diacritized"] == FAKE_DIACRITIZED
    assert body["cached"] is False
    assert body["provider"] == FAKE_PROVIDER
    assert body["chars_in"] == len("صباح الخير")
    assert body["chars_out"] == len(FAKE_DIACRITIZED)
    timings = body["timings_ms"]
    assert isinstance(timings["llm"], (int, float))
    assert isinstance(timings["total"], (int, float))
    assert timings["llm"] >= 0
    assert timings["total"] >= 0
    assert timings["total"] >= timings["llm"]


# (f) Empty / whitespace input -> 400.
def test_empty_and_whitespace_are_400(fake_llm):
    for bad in ("", "   ", "\n\t "):
        resp = client.post("/agent/diacritize", json={"text": bad})
        assert resp.status_code == 400
    assert len(fake_llm) == 0


# (g) A diacritized fake output passes through byte-identical
# (no post-processing strips diacritics — or whitespace).
def test_output_passes_through_byte_identical(monkeypatch):
    exact = "  إِزَّيَّكَ يَا زَعِيم، أَخْبَارُكَ أَيْهْ؟  "
    monkeypatch.setattr(diacritize.llm, "chat",
                        lambda *a, **k: exact)
    monkeypatch.setattr(diacritize.llm, "available", lambda: True)
    monkeypatch.setattr(diacritize.llm, "last_provider_name",
                        lambda: FAKE_PROVIDER)
    resp = client.post("/agent/diacritize",
                       json={"text": "ازيك يا زعيم اخبارك ايه؟"})
    assert resp.status_code == 200
    assert resp.json()["diacritized"] == exact
    assert resp.json()["chars_out"] == len(exact)


def test_no_llm_configured_is_503(monkeypatch):
    monkeypatch.setattr(diacritize.llm, "available", lambda: False)
    resp = client.post("/agent/diacritize",
                       json={"text": "صباح الخير"})
    assert resp.status_code == 503


def test_llm_failure_is_503(monkeypatch):
    def _boom(*a, **k):
        raise RuntimeError("all providers failed")

    monkeypatch.setattr(diacritize.llm, "chat", _boom)
    monkeypatch.setattr(diacritize.llm, "available", lambda: True)
    resp = client.post("/agent/diacritize",
                       json={"text": "صباح الخير"})
    assert resp.status_code == 503


def test_empty_llm_reply_is_502(monkeypatch):
    monkeypatch.setattr(diacritize.llm, "chat",
                        lambda *a, **k: "   ")
    monkeypatch.setattr(diacritize.llm, "available", lambda: True)
    resp = client.post("/agent/diacritize",
                       json={"text": "صباح الخير"})
    assert resp.status_code == 502
