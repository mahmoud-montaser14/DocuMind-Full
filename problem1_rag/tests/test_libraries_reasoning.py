"""Libraries DeepThink — reasoning machinery + path wiring tests.

No network: a fake chain / fake provider call stands in for the
NVIDIA reasoning model, and a fake triple-returning
``reasoning_chat`` stands in for it at the path level. Topics
used here (fasting while travelling, night prayer, zakat on
gold) are unlisted — none of them appears in the other
libraries test files — so the tests prove the machinery, not
memorised fixtures.
"""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.libraries.reasoning import (
    DEEPTHINK_REASONING_MAX_TOKENS,
    append_deepthink_note,
    chat_with_reasoning,
    generate_with_reasoning,
    normalize_deepthink_effort,
    reasoning_timeout_for,
    _split_thinking,
    _strip_reasoning_overlap,
)

SYSTEM = "أجب اعتمادًا على الأدلة المرفقة فقط، واذكر المصدر بعد كل ادعاء."
MESSAGES = [
    {"role": "system", "content": SYSTEM},
    {"role": "user",
     "content": "ما أحكام الصيام في السفر؟\n\nالأدلة: [L1] رخصة الفطر للمسافر."},
]
ANSWER = "الصيام في السفر رخصة للمسافر [L1]."
THINKING = "أقارن بين الأدلة: الدليل الأول يذكر رخصة الفطر للمسافر."


def _reasoning_triple(content=ANSWER, reasoning=THINKING, used=True):
    calls = []

    def _fake(messages, **kwargs):
        calls.append((messages, kwargs))
        return content, reasoning, used

    _fake.calls = calls
    return _fake


def _plain_chat(content=ANSWER):
    calls = []

    def _fake(messages, **kwargs):
        calls.append(messages)
        return content

    _fake.calls = calls
    return _fake


# -- effort / budget helpers -------------------------------------------------

def test_normalize_effort_defaults_to_high():
    assert normalize_deepthink_effort(None) == "high"
    assert normalize_deepthink_effort("") == "high"
    assert normalize_deepthink_effort("bogus") == "high"
    assert normalize_deepthink_effort("LOW") == "low"
    assert normalize_deepthink_effort(" Medium ") == "medium"
    assert normalize_deepthink_effort("ultra") == "ultra"


def test_reasoning_timeout_no_deadline_is_capped():
    timeout, skip = reasoning_timeout_for(None)
    assert timeout == 20.0
    assert skip is False


def test_reasoning_timeout_skips_when_too_little_time():
    timeout, skip = reasoning_timeout_for(time.monotonic() + 10.0)
    assert skip is True
    assert timeout is None
    # Exactly at the 17 s boundary there is no room either.
    timeout, skip = reasoning_timeout_for(time.monotonic() + 17.0)
    assert skip is True


def test_reasoning_timeout_reserves_fifteen_seconds():
    timeout, skip = reasoning_timeout_for(time.monotonic() + 40.0)
    assert skip is False
    # remaining - 15 = 25, capped at 20.
    assert timeout == 20.0
    timeout, skip = reasoning_timeout_for(time.monotonic() + 30.0)
    assert skip is False
    assert timeout == pytest.approx(15.0, abs=0.5)


def test_append_deepthink_note_only_for_failure_statuses():
    assert "لم يعمل" in append_deepthink_note(ANSWER, "reasoning_failed")
    assert "دون أي تفكير" in append_deepthink_note(
        ANSWER, "no_thinking")
    assert append_deepthink_note(ANSWER, "ok") == ANSWER
    assert append_deepthink_note(ANSWER, None) == ANSWER
    # The note is a suffix, never a prefix.
    assert append_deepthink_note(ANSWER, "reasoning_failed").startswith(
        ANSWER)


# -- think-tag splitting / overlap stripping ---------------------------------

def test_split_thinking_paired_and_unclosed():
    clean, thinking = _split_thinking(
        "<think>تفكير أول</think>الجواب [L1].")
    assert clean == "الجواب [L1]."
    assert thinking == "تفكير أول"
    clean, thinking = _split_thinking(
        "الجواب [L1].\n<think>تفكير بلا إغلاق")
    assert "think" not in clean
    assert thinking == "تفكير بلا إغلاق"


def test_split_thinking_stray_closer_is_swept():
    clean, thinking = _split_thinking("الجواب [L1].</think> ختام.")
    assert "</think>" not in clean
    assert thinking is None


def test_split_thinking_keeps_code_spans():
    clean, _ = _split_thinking(
        "مثال `<div>` في الكود [L1].")
    assert "`<div>`" in clean


def test_strip_reasoning_overlap_removes_leading_echo():
    reasoning = (
        "أفكر في أحكام الصيام في السفر: الدليل الأول يذكر رخصة "
        "الفطر للمسافر، والدليل الثاني يذكر القضاء بعد رمضان "
        "لمن أفطر في سفره الطويل.")
    content = (
        "أفكر في أحكام الصيام في السفر: الدليل الأول يذكر رخصة "
        "الفطر للمسافر، والدليل الثاني يذكر القضاء بعد رمضان "
        "لمن أفطر في سفره الطويل.\n\n"
        "الصيام في السفر رخصة للمسافر [L1].")
    stripped = _strip_reasoning_overlap(content, reasoning)
    assert stripped == "الصيام في السفر رخصة للمسافر [L1]."


def test_strip_reasoning_overlap_keeps_genuine_opening():
    reasoning = (
        "أقارن بين الأدلة حول فضل قيام الليل: الدليل الأول "
        "يذكر أنه شرف المؤمن، والدليل الثاني يذكر المداومة عليه "
        "في رمضان وغيره.")
    content = "قيام الليل شرف المؤمن [L1]، والمداومة عليه مستحبة."
    assert _strip_reasoning_overlap(content, reasoning) == content


# -- chat_with_reasoning (default helper, fake chain) ------------------------

_NVIDIA = {"name": "nvidia",
           "base_url": "https://nvidia.example.com/v1",
           "model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
           "api_key": "fake-key"}
_PRIMARY = {"name": "primary",
            "base_url": "https://groq.example.com/v1",
            "model": "qwen/qwen3.8-27b", "api_key": "fake-key"}


def test_reasoning_entry_returns_reasoning_and_marks_used():
    seen = []

    def _call_provider(provider, messages, temperature, max_tokens,
                       **kwargs):
        seen.append((provider, messages, kwargs))
        assert kwargs.get("capture_reasoning") is True
        assert kwargs.get("max_attempts") == 1
        assert max_tokens == DEEPTHINK_REASONING_MAX_TOKENS
        return ANSWER, THINKING

    content, reasoning, used = chat_with_reasoning(
        MESSAGES, timeout_s=20.0, chain=[_PRIMARY, _NVIDIA],
        call_provider_fn=_call_provider)
    assert (content, reasoning, used) == (ANSWER, THINKING, True)
    assert seen[0][0]["name"] == "nvidia"
    # The reasoning model gets the answer-directly instruction,
    # never the step-by-step text.
    system = seen[0][1][0]["content"]
    assert "Begin your response directly" in system
    assert "Think step by step" not in system


def test_reasoning_entry_medium_adds_concise_instruction():
    seen = []

    def _call_provider(provider, messages, temperature, max_tokens,
                       **kwargs):
        seen.append(messages)
        return ANSWER, THINKING

    chat_with_reasoning(
        MESSAGES, effort="medium", timeout_s=20.0,
        chain=[_NVIDIA], call_provider_fn=_call_provider)
    system = seen[0][0]["content"]
    assert "Keep your reasoning brief" in system


def test_no_reasoning_entry_falls_back_with_think_instruction():
    seen = []

    def _chat_fn(messages, **kwargs):
        seen.append(messages)
        return "<think>تفكير احتياطي</think>" + ANSWER

    content, reasoning, used = chat_with_reasoning(
        MESSAGES, timeout_s=20.0, chain=[_PRIMARY],
        chat_fn=_chat_fn)
    assert used is False
    assert reasoning is None
    assert content.startswith("<think>")
    system = seen[0][0]["content"]
    assert "Think step by step" in system


def test_reasoning_failure_falls_back_to_default_chain():
    def _boom(provider, messages, temperature, max_tokens, **kwargs):
        raise RuntimeError("reasoning model down")

    content, reasoning, used = chat_with_reasoning(
        MESSAGES, timeout_s=20.0, chain=[_NVIDIA],
        call_provider_fn=_boom,
        chat_fn=lambda m, **k: ANSWER)
    assert (content, reasoning, used) == (ANSWER, None, False)


def test_reasoning_and_fallback_both_raise():
    def _boom(provider, messages, temperature, max_tokens, **kwargs):
        raise RuntimeError("reasoning model down")

    def _chat_boom(messages, **kwargs):
        raise RuntimeError("default chain down")

    with pytest.raises(RuntimeError):
        chat_with_reasoning(
            MESSAGES, timeout_s=20.0, chain=[_NVIDIA],
            call_provider_fn=_boom, chat_fn=_chat_boom)


# -- generate_with_reasoning (the path-level seam) ---------------------------

def test_generate_ok_surfaces_sanitized_thinking():
    reasoning_chat = _reasoning_triple(
        content="<think>تفكير مكرر</think>" + ANSWER,
        reasoning=THINKING, used=True)
    content, thinking, status = generate_with_reasoning(
        MESSAGES, chat=_plain_chat(), deepthink=True,
        deepthink_effort="high", system_prompt=SYSTEM,
        reasoning_chat=reasoning_chat)
    assert status == "ok"
    assert thinking is not None
    assert "أقارن بين الأدلة" in thinking
    assert "<think>" not in content
    assert "[L1]" in content
    assert len(reasoning_chat.calls) == 1
    assert reasoning_chat.calls[0][1]["max_tokens"] == \
        DEEPTHINK_REASONING_MAX_TOKENS


def test_generate_echo_only_thinking_is_no_thinking():
    # Thinking that only repeats the system prompt is an echo,
    # not thought: sanitised away, status no_thinking.
    echo = ("أجب اعتمادًا على الأدلة المرفقة فقط واذكر المصدر "
            "بعد كل ادعاء.")
    reasoning_chat = _reasoning_triple(
        content=ANSWER, reasoning=echo, used=True)
    content, thinking, status = generate_with_reasoning(
        MESSAGES, chat=_plain_chat(), deepthink=True,
        system_prompt=SYSTEM, reasoning_chat=reasoning_chat)
    assert status == "no_thinking"
    assert thinking is None
    assert content == ANSWER


def test_generate_fallback_is_reasoning_failed_without_thinking():
    reasoning_chat = _reasoning_triple(
        content="<think>تفكير احتياطي</think>" + ANSWER,
        reasoning=None, used=False)
    content, thinking, status = generate_with_reasoning(
        MESSAGES, chat=_plain_chat(), deepthink=True,
        system_prompt=SYSTEM, reasoning_chat=reasoning_chat)
    assert status == "reasoning_failed"
    assert thinking is None
    # The think tags are still stripped from the content.
    assert "<think>" not in content
    assert content == ANSWER


def test_generate_low_is_plain_chat_no_reasoning_call():
    plain = _plain_chat()
    reasoning_chat = _reasoning_triple()
    content, thinking, status = generate_with_reasoning(
        MESSAGES, chat=plain, deepthink=True, deepthink_effort="low",
        system_prompt=SYSTEM, reasoning_chat=reasoning_chat)
    assert (content, thinking, status) == (ANSWER, None, None)
    assert len(plain.calls) == 1
    assert reasoning_chat.calls == []


def test_generate_without_deepthink_is_plain_chat():
    plain = _plain_chat()
    reasoning_chat = _reasoning_triple()
    content, thinking, status = generate_with_reasoning(
        MESSAGES, chat=plain, deepthink=False,
        system_prompt=SYSTEM, reasoning_chat=reasoning_chat)
    assert (content, thinking, status) == (ANSWER, None, None)
    assert len(plain.calls) == 1
    assert reasoning_chat.calls == []


def test_generate_skips_reasoning_when_no_time():
    plain = _plain_chat()
    reasoning_chat = _reasoning_triple()
    content, thinking, status = generate_with_reasoning(
        MESSAGES, chat=plain, deepthink=True,
        deadline=time.monotonic() + 5.0, system_prompt=SYSTEM,
        reasoning_chat=reasoning_chat)
    assert (content, thinking, status) == (
        ANSWER, None, "reasoning_failed")
    assert len(plain.calls) == 1
    assert reasoning_chat.calls == []


def test_generate_reasoning_failure_propagates():
    def _boom(messages, **kwargs):
        raise RuntimeError("both attempts failed")

    with pytest.raises(RuntimeError):
        generate_with_reasoning(
            MESSAGES, chat=_plain_chat(), deepthink=True,
            system_prompt=SYSTEM, reasoning_chat=_boom)


def test_generate_ultra_is_same_call_as_high_in_v1():
    reasoning_chat = _reasoning_triple()
    _, _, status = generate_with_reasoning(
        MESSAGES, chat=_plain_chat(), deepthink=True,
        deepthink_effort="ultra", system_prompt=SYSTEM,
        reasoning_chat=reasoning_chat)
    assert status == "ok"
    assert reasoning_chat.calls[0][1]["effort"] == "ultra"
