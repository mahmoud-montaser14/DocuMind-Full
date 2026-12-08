"""§106 worker B — tutor DeepThink reasoning (live failure 2026-12-08).

Tutor + DeepThink high showed "نموذج الاستدلال لم يرد" with NO
thinking block, twice in a row, two different questions in the same
chat — while free-chat and writing DeepThink worked. Diagnosis (see
hidden_files/section106/worker-b-reasoning-spec.md):

1. The tutor reasoning call is the ONLY DeepThink path that caps the
   reasoning model at 1024 output tokens (agent.py _llm_json_reasoning)
   — and reasoning tokens share that budget (NVIDIA docs: set
   max_tokens to 4096+ for a reasoning model), so for any question
   that makes the model reason at length the JSON comes back
   truncated, the attempt is discarded, and the turn reports
   reasoning_failed with no thinking block. Free/writing never cap
   the reasoning call.
2. Attempt 1's internal fallback walk may consume the whole remaining
   turn budget, so the plain-chain retry (attempt 2) never runs at
   all — it raises _TurnTimeoutError before starting, although the
   plain chain is healthy.
3. _node_explain swallows the exception, so the live failure left no
   attributable evidence — only the user-facing note.

Tests 1, 3, 4, 11 encode the fix contract and FAIL on the current
code (verified); the rest pin behaviour the fix must preserve.
Topics are UNLISTED (not in EXPLAIN_BANK / QUIZ_BANK, never
التعلم العميق / الحوسبة الكمومية) — intent-based behaviour, proven
on topics the banks never saw. No LLM key needed: the model layer
is stubbed; zero live calls.
"""
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent import free_router as free_router_module
from problem3_agent.agent import (
    _EXPLAIN_CACHE, _TURN_DEADLINE, _llm_explain,
    _llm_json_reasoning, clear_sessions,
)
from problem3_agent.app import router as agent_router

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)

# Genuine content reasoning per topic — deliberately NOT an echo of
# the prompt instructions (no "explain", "Arabic", "technical
# terms", "JSON", "example"): the §102 echo sanitizer drops
# instruction-echo sentences, so a fake reasoning that paraphrases
# the instructions would be stripped and the test would measure
# the sanitizer, not the reasoning path.
REASONING = {
    "التمثيل الضوئي": (
        "The light reactions in the thylakoids produce ATP and NADPH. "
        "The Calvin cycle in the stroma uses those products to fix "
        "carbon dioxide into sugars. The energy input comes first, so "
        "the light reactions lead and the cycle follows."),
    "الاحتباس الحراري": (
        "Carbon dioxide traps outgoing infrared radiation while "
        "letting sunlight in. Burning fossil fuels raises the "
        "concentration, so more heat stays in the atmosphere. "
        "Melting ice and rising seas follow from the retained heat."),
    "نظرية النسبية": (
        "The speed of light is the same for every observer, so time "
        "and length must adjust when frames move relative to each "
        "other. A moving clock ticks slower as seen from rest. Mass "
        "and energy are linked by the same invariant structure."),
    "الخلايا الجذعية": (
        "An unspecialised cell can divide into copies of itself and "
        "into specialised descendants. Bone marrow keeps a pool of "
        "such cells throughout life. A transplant works because the "
        "pool rebuilds the blood lineages."),
    "الدوال الأسية": (
        "An exponential multiplies by a fixed factor at each step, "
        "so growth accelerates. The logarithm inverts that "
        "multiplication. Doubling time stays constant while the "
        "amount itself grows."),
    "الاقتصاد الكلي": (
        "Higher interest rates raise borrowing costs, which cools "
        "spending and slows price growth. The central bank moves the "
        "rate to balance inflation against unemployment. The lag "
        "between the move and its effect is the hard part."),
}


def _topic_of(prompt_text: str) -> str:
    """The topic the model was actually asked about: the last
    "Topic:" line of the prompt. The whole prompt cannot be
    searched — a grounding note in it may name another topic
    (the fuzzy _retrieve_grounding match), and that note's topic
    would win over the question's own."""
    for line in reversed(prompt_text.splitlines()):
        if line.startswith("Topic:"):
            return line[len("Topic:"):].strip()
    return prompt_text


def _reasoning_for(prompt_text: str) -> str:
    topic = _topic_of(prompt_text)
    for name, reasoning in REASONING.items():
        if name in topic:
            return reasoning
    return REASONING["التمثيل الضوئي"]

# Canned explanations per unlisted topic — the stub's answer, not the
# fix: each is a structurally valid merged explain call (definition,
# key points, example, common mistake, check question).
EXPLANATIONS = {
    "التمثيل الضوئي": {
        "definition": "التمثيل الضوئي هو عملية تحويل النباتات "
                      "لضوء الشمس إلى طاقة كيميائية.",
        "key_points": ["يحدث في أوراق النبات داخل البلاستيدات الخضراء.",
                       "يحتاج إلى ضوء الشمس والماء وثاني أكسيد الكربون."],
        "example": "نبات ينمو أسرع عند تعرضه لضوء الشمس المباشر.",
        "common_mistake": "الظن أن التمثيل الضوئي يحدث في الليل.",
        "check_question": {
            "question": "أين يحدث التمثيل الضوئي في النبات؟",
            "options": ["في الأوراق", "في الجذور", "في الساق",
                        "في الزهرة"],
            "correct": 0,
            "explanation": "يحدث في أوراق النبات."},
    },
    "الاحتباس الحراري": {
        "definition": "الاحتباس الحراري هو ارتفاع متوسط درجة حرارة "
                      "الأرض بسبب تراكم الغازات الدفيئة في الغلاف الجوي.",
        "key_points": ["ثاني أكسيد الكربون من حرق الوقود هو السبب الرئيسي.",
                       "يؤدي إلى ذوبان الجليد وارتفاع مستوى البحر."],
        "example": "السيارات والمصانع تطلق غازات ترفع حرارة الكوكب.",
        "common_mistake": "الظن أن الاحتباس الحراري يعني أن كل يوم "
                          "أكثر حرارة.",
        "check_question": {
            "question": "ما الغاز الرئيسي المسبب للاحتباس الحراري؟",
            "options": ["ثاني أكسيد الكربون", "الأكسجين", "النيتروجين",
                        "الهيدروجين"],
            "correct": 0,
            "explanation": "ثاني أكسيد الكربون هو الغاز الرئيسي."},
    },
    "نظرية النسبية": {
        "definition": "نظرية النسبية لأينشتاين تصف كيف أن الزمان "
                      "والمكان مرتبطان، وأن سرعة الضوء ثابتة لكل المراقبين.",
        "key_points": ["الزمن يمر أبطأ للأجسام المتحركة بسرعة عالية.",
                       "الكتلة والطاقة وجهان لعملة واحدة: E=mc^2."],
        "example": "ساعات الأقمار الصناعية تعمل أبطأ قليلاً من ساعات الأرض.",
        "common_mistake": "الظن أن النسبية تعني أن كل شيء نسبي بلا قواعد.",
        "check_question": {
            "question": "ماذا تقول النسبية عن سرعة الضوء؟",
            "options": ["ثابتة لكل المراقبين", "تتغير مع المراقب",
                        "أبطأ من الصوت", "لا نهائية"],
            "correct": 0,
            "explanation": "سرعة الضوء ثابتة لكل المراقبين."},
    },
    "الخلايا الجذعية": {
        "definition": "الخلايا الجذعية هي خلايا غير متخصصة يمكنها "
                      "أن تتحول إلى أنواع مختلفة من خلايا الجسم.",
        "key_points": ["توجد في نخاع العظم وفي الأجنة.",
                       "تستخدم في أبحاث علاج الأمراض."],
        "example": "زرع نخاع العظم يعتمد على الخلايا الجذعية.",
        "common_mistake": "الظن أن كل الخلايا الجذعية تأتي من الأجنة.",
        "check_question": {
            "question": "أين توجد الخلايا الجذعية في البالغين؟",
            "options": ["في نخاع العظم", "في الشعر", "في الأظافر",
                        "في العين"],
            "correct": 0,
            "explanation": "توجد في نخاع العظم."},
    },
    "الدوال الأسية": {
        "definition": "الدالة الأسية هي دالة على الصورة f(x) = a^x "
                      "حيث الأساس a عدد موجب لا يساوي 1.",
        "key_points": ["تنمو بسرعة كبيرة عندما يكون الأساس أكبر من 1.",
                       "مشتقتها هي نفسها مضروبة في ln(a)."],
        "example": "عدد البكتيريا الذي يتضاعف كل ساعة دالة أسية.",
        "common_mistake": "الخلط بين النمو الأسي والنمو الخطي.",
        "check_question": {
            "question": "ما صورة الدالة الأسية؟",
            "options": ["f(x) = a^x", "f(x) = x^2", "f(x) = x + 1",
                        "f(x) = 1/x"],
            "correct": 0,
            "explanation": "الدالة الأسية على الصورة f(x) = a^x."},
    },
    "الاقتصاد الكلي": {
        "definition": "الاقتصاد الكلي يدرس الاقتصاد ككل: الناتج "
                      "المحلي والتضخم والبطالة والسياسات النقدية.",
        "key_points": ["التضخم هو ارتفاع عام ومستمر في الأسعار.",
                       "البنك المركزي يضبط أسعار الفائدة للتحكم في التضخم."],
        "example": "رفع الفائدة يبطئ الاقتراض ويهدئ التضخم.",
        "common_mistake": "الظن أن التضخم المنخفض دائماً أمر جيد.",
        "check_question": {
            "question": "ماذا يفعل البنك المركزي لكبح التضخم؟",
            "options": ["يرفع أسعار الفائدة", "يطبع المزيد من النقود",
                        "يخفض الضرائب", "لا شيء"],
            "correct": 0,
            "explanation": "رفع الفائدة يكبح التضخم."},
    },
}

# What a reasoning model returns when its 1024-token budget runs out
# while reasoning: real reasoning, JSON cut off mid-object.
TRUNCATED_JSON = (
    '{"definition": "التمثيل الضوئي هو عملية تحويل النباتات '
    'لضوء الشمس إلى طاقة كيميائية.", "key_points": ["يحدث في '
    'أوراق النبات داخل البلاستيدات الخضراء.", "يحتاج إلى ضوء '
    'الشمس والماء وثاني أكسيد الكربون."], "example": "نبات ينمو'
)


def _explain_for(prompt_text: str) -> dict:
    topic = _topic_of(prompt_text)
    for name, exp in EXPLANATIONS.items():
        if name in topic:
            return exp
    return EXPLANATIONS["التمثيل الضوئي"]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    clear_sessions()
    free_router_module._LLM_CACHE.clear()
    free_router_module._DOC_CACHE.clear()
    _EXPLAIN_CACHE.clear()
    _TURN_DEADLINE.set(None)
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    yield
    clear_sessions()
    free_router_module._LLM_CACHE.clear()
    free_router_module._DOC_CACHE.clear()
    _EXPLAIN_CACHE.clear()
    _TURN_DEADLINE.set(None)


def _chat(session_id, message, **kwargs):
    body = {"session_id": session_id, "message": message}
    body.update(kwargs)
    r = client.post("/agent/chat", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def _actions(body):
    return [t["action"] for t in body.get("trace", [])]


# --- Fix 1: the reasoning attempt's token budget ----------------------


def test_reasoning_attempt_gets_room_for_reasoning(monkeypatch):
    """§106 fix 1: the reasoning call must NOT be capped at 1024 —
    reasoning tokens share max_tokens with the answer (NVIDIA docs:
    4096+ for a reasoning model), so 1024 truncates the JSON for any
    question that makes the model reason. FAILS pre-fix (1024)."""
    seen = {}

    def _fake_cwr(messages, temperature=0.0, max_tokens=None,
                  min_interval=None, fallback_instruction=None,
                  timeout_s=None, max_attempts=None, exclude=None,
                  deadline=None, on_token=None,
                  per_model_throttle=False, **kwargs):
        seen["max_tokens"] = max_tokens
        text = "\n".join(m["content"] for m in messages)
        return json.dumps(_explain_for(text)), _reasoning_for(text), True

    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _fake_cwr)
    data, thinking, used = _llm_json_reasoning(
        "Explain الاحتباس الحراري. Return JSON only.",
        min_interval=0.0)
    assert used is True, (data, thinking)
    assert thinking == REASONING["الاحتباس الحراري"], thinking
    assert seen["max_tokens"] is None or seen["max_tokens"] >= 4096, \
        seen


def test_truncated_reasoning_json_still_yields_plain_answer(monkeypatch):
    """Mechanism 1, pinned: the reasoning model returns cut-off JSON
    (its budget spent on reasoning) — attempt 1 is discarded, the
    plain chain answers, and the turn is honestly reasoning_failed
    with no thinking. The answer survives; the thinking does not."""
    def _fake_cwr(messages, temperature=0.0, max_tokens=None,
                  min_interval=None, fallback_instruction=None,
                  timeout_s=None, max_attempts=None, exclude=None,
                  deadline=None, on_token=None,
                  per_model_throttle=False, **kwargs):
        text = "\n".join(m["content"] for m in messages)
        return TRUNCATED_JSON, _reasoning_for(text), True

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, timeout_s=None,
                   max_attempts=None, groq_failover=True, deadline=None,
                   on_token=None, per_model_throttle=False, **kwargs):
        text = "\n".join(m["content"] for m in messages)
        return json.dumps(_explain_for(text))

    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _fake_cwr)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    out = _llm_explain("التمثيل الضوئي", None,
                       message="اشرح لي التمثيل الضوئي باختصار",
                       reasoning=True, with_check=True)
    assert out["definition"].startswith("التمثيل الضوئي هو عملية"), out
    assert out["deepthink_status"] == "reasoning_failed", out
    assert out["thinking"] is None, out
    assert out["deepthink_used"] is False, out


def test_empty_reasoning_content_falls_through_to_plain_chain(monkeypatch):
    """The vendor-documented twin of truncation: a small max_tokens
    can end inside the reasoning and leave `content` empty. An empty
    reasoning reply must fall through to the plain chain, not crash
    the turn or surface an empty thinking block."""
    def _fake_cwr(messages, temperature=0.0, max_tokens=None,
                  min_interval=None, fallback_instruction=None,
                  timeout_s=None, max_attempts=None, exclude=None,
                  deadline=None, on_token=None,
                  per_model_throttle=False, **kwargs):
        return "", None, True

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, timeout_s=None,
                   max_attempts=None, groq_failover=True, deadline=None,
                   on_token=None, per_model_throttle=False, **kwargs):
        text = "\n".join(m["content"] for m in messages)
        return json.dumps(_explain_for(text))

    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _fake_cwr)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    out = _llm_explain("الخلايا الجذعية", None,
                       message="اشرح لي الخلايا الجذعية باختصار",
                       reasoning=True, with_check=True)
    assert out["definition"].startswith("الخلايا الجذعية هي خلايا"), out
    assert out["deepthink_status"] == "reasoning_failed", out
    assert out["thinking"] is None, out


# --- Fix 2: the plain-chain retry keeps its budget --------------------


def test_spent_deadline_still_runs_plain_retry(monkeypatch):
    """§106 fix 2: the turn budget is nearly spent (4 s left) and
    the reasoning attempt is slow (3 s, then fails) — pre-fix the
    slow attempt + its internal fallback walk eat the remainder and
    attempt 2 raises _TurnTimeoutError before starting, although
    the plain chain would answer instantly. Post-fix the reasoning
    attempt is skipped (no time for it) and the plain retry runs.
    FAILS pre-fix. The 3 s sleep is the only way to show budget
    consumption without faking the clock; post-fix the slow stub is
    never called, so the test is fast."""
    seen = {}

    def _fake_cwr_slow(messages, temperature=0.0, max_tokens=None,
                       min_interval=None, fallback_instruction=None,
                       timeout_s=None, max_attempts=None, exclude=None,
                       deadline=None, on_token=None,
                       per_model_throttle=False, **kwargs):
        seen["cwr_calls"] = seen.get("cwr_calls", 0) + 1
        time.sleep(3.0)
        raise RuntimeError("reasoning model timed out after 45s")

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, timeout_s=None,
                   max_attempts=None, groq_failover=True, deadline=None,
                   on_token=None, per_model_throttle=False, **kwargs):
        seen["chat_calls"] = seen.get("chat_calls", 0) + 1
        return json.dumps(EXPLANATIONS["الدوال الأسية"])

    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _fake_cwr_slow)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    token = _TURN_DEADLINE.set(time.monotonic() + 4.0)
    try:
        data, thinking, used = _llm_json_reasoning(
            "Explain exponential functions. Return JSON only.",
            min_interval=0.0)
    finally:
        _TURN_DEADLINE.reset(token)
    assert data["definition"].startswith("الدالة الأسية هي دالة"), data
    assert used is False, data
    assert seen.get("chat_calls", 0) == 1, seen
    assert seen.get("cwr_calls", 0) == 0, seen


def test_reasoning_attempt_skipped_when_no_time_for_it(monkeypatch):
    """§106 fix 2, the skip itself: with 3 s left on the turn, a
    reasoning attempt cannot finish — it must never start. Pre-fix
    the attempt runs anyway (and fails), burning the time the plain
    retry needs. FAILS pre-fix (the reasoning stub is called)."""
    seen = {}

    def _fake_cwr(messages, temperature=0.0, max_tokens=None,
                  min_interval=None, fallback_instruction=None,
                  timeout_s=None, max_attempts=None, exclude=None,
                  deadline=None, on_token=None,
                  per_model_throttle=False, **kwargs):
        seen["cwr_calls"] = seen.get("cwr_calls", 0) + 1
        raise RuntimeError("reasoning model timed out after 45s")

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, timeout_s=None,
                   max_attempts=None, groq_failover=True, deadline=None,
                   on_token=None, per_model_throttle=False, **kwargs):
        return json.dumps(EXPLANATIONS["الاقتصاد الكلي"])

    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _fake_cwr)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    token = _TURN_DEADLINE.set(time.monotonic() + 3.0)
    try:
        data, thinking, used = _llm_json_reasoning(
            "Explain macroeconomics. Return JSON only.",
            min_interval=0.0)
    finally:
        _TURN_DEADLINE.reset(token)
    assert data["definition"].startswith("الاقتصاد الكلي يدرس"), data
    assert used is False, data
    assert seen.get("cwr_calls", 0) == 0, seen


def test_genuine_reasoning_failure_raises_with_cause(monkeypatch):
    """Both attempts genuinely fail: the RuntimeError must name the
    cause (the plain chain's error), not swallow it — the trace fix
    in _node_explain surfaces exactly this text."""
    def _fake_cwr(messages, temperature=0.0, max_tokens=None,
                  min_interval=None, fallback_instruction=None,
                  timeout_s=None, max_attempts=None, exclude=None,
                  deadline=None, on_token=None,
                  per_model_throttle=False, **kwargs):
        raise RuntimeError("reasoning model timed out after 45s")

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, timeout_s=None,
                   max_attempts=None, groq_failover=True, deadline=None,
                   on_token=None, per_model_throttle=False, **kwargs):
        raise RuntimeError("plain chain down")

    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _fake_cwr)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    with pytest.raises(RuntimeError, match="plain chain down"):
        _llm_json_reasoning("Explain X. Return JSON only.",
                            min_interval=0.0)


def test_reasoning_success_returns_thinking(monkeypatch):
    """Pin: a reasoning model that answers with thinking yields
    status ok and the thinking itself — the happy path the fix
    must not break."""
    def _fake_cwr(messages, temperature=0.0, max_tokens=None,
                  min_interval=None, fallback_instruction=None,
                  timeout_s=None, max_attempts=None, exclude=None,
                  deadline=None, on_token=None,
                  per_model_throttle=False, **kwargs):
        text = "\n".join(m["content"] for m in messages)
        return json.dumps(_explain_for(text)), _reasoning_for(text), True

    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _fake_cwr)
    out = _llm_explain("نظرية النسبية", None,
                       message="اشرح لي نظرية النسبية باختصار",
                       reasoning=True, with_check=True)
    assert out["deepthink_status"] == "ok", out
    assert out["thinking"] == REASONING["نظرية النسبية"], out
    assert out["deepthink_used"] is True, out


# --- End-to-end: /agent/chat tutor + DeepThink high -------------------


def _fake_reasoning_ok(monkeypatch):
    def _fake_cwr(messages, temperature=0.0, max_tokens=None,
                  min_interval=None, fallback_instruction=None,
                  timeout_s=None, max_attempts=None, exclude=None,
                  deadline=None, on_token=None,
                  per_model_throttle=False, **kwargs):
        text = "\n".join(m["content"] for m in messages)
        return json.dumps(_explain_for(text)), _reasoning_for(text), True
    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _fake_cwr)


def _fake_chat_plain(monkeypatch):
    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, timeout_s=None,
                   max_attempts=None, groq_failover=True, deadline=None,
                   on_token=None, per_model_throttle=False, **kwargs):
        text = "\n".join(m["content"] for m in messages)
        return json.dumps(_explain_for(text))
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)


def test_tutor_deepthink_high_returns_thinking_block(monkeypatch):
    """Pin: tutor + DeepThink high on an unlisted topic, reasoning
    answers — the reply surfaces the thinking block with status ok
    and no honest note."""
    _fake_reasoning_ok(monkeypatch)
    _fake_chat_plain(monkeypatch)
    body = _chat("t106-1", "اشرح لي الاحتباس الحراري باختصار",
                 mode="tutor", deepthink=True, deepthink_effort="high")
    assert body["chat_mode"] == "tutor", body
    assert body["deepthink_status"] == "ok", body
    assert body["thinking"] == REASONING["الاحتباس الحراري"], body
    assert "نموذج الاستدلال لم يرد" not in body["reply"], body
    assert "الاحتباس الحراري هو ارتفاع" in body["reply"], body


def test_tutor_deepthink_high_truncated_reasoning_keeps_answer(monkeypatch):
    """The live symptom, end-to-end: the reasoning model truncates
    its JSON — the turn still answers from the plain chain, says so
    honestly, and shows NO thinking block next to the note."""
    def _fake_cwr(messages, temperature=0.0, max_tokens=None,
                  min_interval=None, fallback_instruction=None,
                  timeout_s=None, max_attempts=None, exclude=None,
                  deadline=None, on_token=None,
                  per_model_throttle=False, **kwargs):
        text = "\n".join(m["content"] for m in messages)
        return TRUNCATED_JSON, _reasoning_for(text), True

    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _fake_cwr)
    _fake_chat_plain(monkeypatch)
    body = _chat("t106-2", "اشرح لي التمثيل الضوئي باختصار",
                 mode="tutor", deepthink=True, deepthink_effort="high")
    assert body["deepthink_status"] == "reasoning_failed", body
    assert body["thinking"] is None, body
    assert "نموذج الاستدلال لم يرد" in body["reply"], body
    assert "التمثيل الضوئي هو عملية" in body["reply"], body
    assert "deepthink_failed" in _actions(body), body["trace"]


def test_tutor_deepthink_high_both_models_down_honest_note(monkeypatch):
    """Pin: a genuine failure of BOTH attempts — the template
    answers, the reply says so honestly, and no thinking block is
    shown next to the note."""
    def _fake_cwr(messages, temperature=0.0, max_tokens=None,
                  min_interval=None, fallback_instruction=None,
                  timeout_s=None, max_attempts=None, exclude=None,
                  deadline=None, on_token=None,
                  per_model_throttle=False, **kwargs):
        raise RuntimeError("reasoning model timed out after 45s")

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, timeout_s=None,
                   max_attempts=None, groq_failover=True, deadline=None,
                   on_token=None, per_model_throttle=False, **kwargs):
        raise RuntimeError("plain chain down")

    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _fake_cwr)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("t106-3", "اشرح لي الدوال الأسية باختصار",
                 mode="tutor", deepthink=True, deepthink_effort="high")
    assert body["deepthink_status"] == "reasoning_failed", body
    assert body["thinking"] is None, body
    assert "نموذج الاستدلال لم يرد" in body["reply"], body
    assert "llm_fallback" in _actions(body), body["trace"]


def test_tutor_deepthink_trace_names_the_cause(monkeypatch):
    """§106 fix 3: when the reasoning path fails, the trace must
    name the cause — the live failure left no attributable evidence
    because _node_explain swallowed the exception. FAILS pre-fix
    (the llm_fallback reason is generic)."""
    def _fake_cwr(messages, temperature=0.0, max_tokens=None,
                  min_interval=None, fallback_instruction=None,
                  timeout_s=None, max_attempts=None, exclude=None,
                  deadline=None, on_token=None,
                  per_model_throttle=False, **kwargs):
        raise RuntimeError("reasoning model timed out after 45s")

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, timeout_s=None,
                   max_attempts=None, groq_failover=True, deadline=None,
                   on_token=None, per_model_throttle=False, **kwargs):
        raise RuntimeError("plain chain timed out too")

    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _fake_cwr)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("t106-4", "اشرح لي الاقتصاد الكلي باختصار",
                 mode="tutor", deepthink=True, deepthink_effort="high")
    assert body["deepthink_status"] == "reasoning_failed", body
    # The cause must be on the llm_fallback step itself — the
    # generic "LLM call failed ... after one retry" names nothing.
    # (Another step, tutor_quiz_llm_failed, already names its own
    # cause; asserting on the joined trace would pass pre-fix for
    # the wrong reason.)
    fallback = [t for t in body.get("trace", [])
                if t.get("action") == "llm_fallback"]
    assert fallback, body["trace"]
    assert "timed out" in fallback[0].get("reason", ""), fallback


def test_tutor_deepthink_two_turns_fail_then_succeed(monkeypatch):
    """The live shape — two consecutive tutor DeepThink turns in one
    chat: the first reasoning call truncates, the second succeeds.
    The failure must not poison the second turn (no stuck state, no
    cached DeepThink answer) — turn 2 shows its own thinking block."""
    def _fake_cwr_trunc(messages, temperature=0.0, max_tokens=None,
                        min_interval=None, fallback_instruction=None,
                        timeout_s=None, max_attempts=None, exclude=None,
                        deadline=None, on_token=None,
                        per_model_throttle=False, **kwargs):
        text = "\n".join(m["content"] for m in messages)
        return TRUNCATED_JSON, _reasoning_for(text), True

    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _fake_cwr_trunc)
    _fake_chat_plain(monkeypatch)
    first = _chat("t106-5", "اشرح لي التمثيل الضوئي باختصار",
                  mode="tutor", deepthink=True, deepthink_effort="high")
    assert first["deepthink_status"] == "reasoning_failed", first
    assert first["thinking"] is None, first
    assert "نموذج الاستدلال لم يرد" in first["reply"], first

    _fake_reasoning_ok(monkeypatch)
    second = _chat("t106-5", "اشرح لي نظرية النسبية باختصار",
                   mode="tutor", deepthink=True, deepthink_effort="high")
    assert second["deepthink_status"] == "ok", second
    assert second["thinking"] == REASONING["نظرية النسبية"], second
    assert "نظرية النسبية لأينشتاين" in second["reply"], second
    assert "نموذج الاستدلال لم يرد" not in second["reply"], second
