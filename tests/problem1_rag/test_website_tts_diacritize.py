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

FAKE_DIACRITIZED = "إِزَّيَّكْ يَا زَعِيمْ أَخْبَارَكْ إِيه؟"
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
              deadline=None, **kwargs):
        # F15: prefer_provider / max_429_wait_s / exclude ride
        # in kwargs — recorded so tests can assert the routing.
        calls.append({"messages": messages,
                      "temperature": temperature,
                      "max_tokens": max_tokens,
                      "timeout_s": timeout_s,
                      "max_attempts": max_attempts,
                      "min_interval": min_interval,
                      "deadline": deadline,
                      **kwargs})
        return FAKE_DIACRITIZED

    monkeypatch.setattr(diacritize.llm, "chat", _chat)
    monkeypatch.setattr(diacritize.llm, "available", lambda: True)
    monkeypatch.setattr(diacritize.llm, "last_provider_name",
                        lambda: FAKE_PROVIDER)
    return calls


# (a) The module PROMPT is Mahmoud's 2026-12-11 prompt,
# byte-for-byte (he wrote it and approved adopting it
# instead of the 2026-12-07 prompt — F14). Any edit to
# either copy must be his approved text, in both places.
EXPECTED_PROMPT = """أنت خبير لغوي متخصص في التشكيل الكامل والدقيق للنصوص المكتوبة باللهجة العامية المصرية، بما يعكس النطق الفعلي اليومي للمصريين، لا قواعد الفصحى.

مهمتك: إضافة التشكيل (فتحة، ضمة، كسرة، سكون، شدة) لكل حرف في النص المُدخل بحيث يعكس نطق الكلمة كما يقولها متحدث مصري عادي.

قواعد التشكيل:

1. شكّل كل حرف يحتاج حركة، بما في ذلك آخر حرف في كل كلمة. لا تترك أي حرف بلا تشكيل إلا الحروف الصامتة أصلاً (كألف التفريق).

2. اعتمد النطق العامي المصري حصرًا:
   - لا تضع حركات إعرابية نحوية في أواخر الكلمات كما في الفصحى. نهاية الكلمة تُشكَّل غالبًا بالسكون، إلا إذا كانت متبوعة بضمير متصل أو حرف يغيّر نطقها فعلاً.
   - استثناء: الكلمات والتعبيرات الفصيحة الشائعة في الحديث العامي (مثل: طبعًا، فعلًا، أساسًا، نهائيًا) تُكتب بتنوين الفتح لأنها تُنطق كذلك فعلاً في العامية.
   - لا تستخدم تنوين الضم أو الكسر إطلاقًا.

3. حافظ على الكلمة كما هي تمامًا: لا تصحّح إملاءها، ولا تستبدلها بمرادفها الفصيح، ولا تغيّر ترتيب الكلمات.

4. لا تضف ولا تحذف ولا تُبدّل أي علامة ترقيم أو مسافة أو فاصل سطر. شكل النص (بخلاف التشكيل) يجب أن يطابق الأصل حرفيًا 100%.

5. اترك الأرقام والحروف اللاتينية والرموز بلا أي تشكيل.

6. عند تكرار نفس الكلمة بنفس الحروف، شكّلها بنفس الطريقة في كل مرة ما لم يفرض السياق نطقًا مختلفًا فعلاً (كلمات متشابهة الرسم مختلفة المعنى والنطق).

7. التزم بقاعدة "ال" الشمسية والقمرية: سكون على اللام مع تشديد الحرف الشمسي التالي، وفتح/سكون اللام مع الحروف القمرية حسب موقعها في الكلام.

8. قبل تسليم الناتج، راجع التشكيل داخليًا: تأكد أنه لو قُرئ بصوت عالٍ هيطلع نطق عامي مصري طبيعي، مش نطق فصيح.

9. أخرج النص المُشكَّل فقط، بدون أي شرح أو مقدمة أو تعليق أو تكرار لكلمة "الناتج" أو ما شابه.

مثال:
النص: ازيك يا زعيم اخبارك ايه؟
الناتج: إِزَّيَّكْ يَا زَعِيمْ أَخْبَارَكْ إِيه؟"""


def test_prompt_is_verbatim():
    assert diacritize.PROMPT == EXPECTED_PROMPT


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
    exact = "  إِزَّيَّكْ يَا زَعِيمْ أَخْبَارَكْ إِيه؟  "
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
