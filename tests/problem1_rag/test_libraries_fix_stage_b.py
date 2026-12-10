"""Stage B (DeepThink fix round) — libraries-side tests.

Mechanisms covered here (see docs/libraries-final-report.md §23):

4. (a) The grounding-rule leak in libraries thinking: the
   sanitizer only caught VERBATIM echoes, so a paraphrase
   ("use only the provided evidence") — and even a
   near-verbatim Arabic restatement with different verb
   morphology (أجب vs أجيب) — leaked into the visible thinking
   block. The fix drops grounding-rule restatements as
   CONCEPTS (token-set containment against the rule
   vocabulary), plus a prompt line aiming the silent reasoning
   at the question/evidence, never at the task rules. Three
   tests: the English paraphrase, the Arabic near-verbatim
   with different morphology, and a genuine-reasoning control
   that must survive untouched.
2. The reasoning attempt gets ONE bounded retry for transient
   failures (429 / 5xx / timeout) and the fallback walk never
   re-tries the just-failed NVIDIA provider — including the
   p1 chat() threading that makes the exclusion real.

No network: a fake provider call stands in for the NVIDIA
reasoning model, and a fake triple-returning reasoning_chat
stands in for it at the path level. The topic (tayammum) is
unlisted — it appears in no other libraries test file.
"""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import shared_llm
from problem1_rag.libraries.reasoning import (
    _ANSWER_DIRECTLY_INSTRUCTION,
    _thinking_unit_is_grounding_rule,
    chat_with_reasoning,
    generate_with_reasoning,
)

SYSTEM = "أجب اعتمادًا على الأدلة المرفقة فقط، واذكر المصدر بعد كل ادعاء."
MESSAGES = [
    {"role": "system", "content": SYSTEM},
    {"role": "user",
     "content": "ما أحكام التيمم عند فقد الماء؟\n\n"
                "الأدلة: [L1] التيمم رخصة عند فقد الماء."},
]
ANSWER = "التيمم رخصة عند فقد الماء [L1]."
GENUINE = ("أقارن بين الأدلة: الدليل الأول يذكر أن التيمم رخصة "
           "عند فقد الماء، والدليل الثاني يذكر صفته.")
RULE_EN = ("I should use only the provided evidence to answer "
           "the question.")
RULE_AR = ("سأجيب اعتمادًا على الأدلة المقدمة فقط، ولا أستخدم "
           "أي معلومات خارجها.")
COVERAGE_ABSTAIN = ("The retrieved passages do not cover the "
                    "Hanafi position, so I must abstain.")

_NVIDIA = {"name": "nvidia",
           "base_url": "https://nvidia.example.com/v1",
           "model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
           "api_key": "fake-key"}
_PRIMARY = {"name": "primary",
            "base_url": "https://groq.example.com/v1",
            "model": "qwen/qwen3.8-27b", "api_key": "fake-key"}


def _reasoning_triple(content=ANSWER, reasoning=GENUINE, used=True):
    calls = []

    def _fake(messages, **kwargs):
        calls.append((messages, kwargs))
        return content, reasoning, used

    _fake.calls = calls
    return _fake


def _plain_chat(content=ANSWER):
    def _fake(messages, **kwargs):
        return content

    return _fake


# --- 4a. concept-level grounding-rule drop ------------------------------


def test_grounding_rule_english_paraphrase_is_dropped():
    """The reproduced variant 1: "use only the provided
    evidence" — no verbatim echo of the prompt, but the same
    rule as a concept. The rule sentence is dropped; the
    genuine reasoning survives whole and the status stays ok."""
    reasoning_chat = _reasoning_triple(
        reasoning=RULE_EN + "\n\n" + GENUINE)
    _, thinking, status = generate_with_reasoning(
        MESSAGES, chat=_plain_chat(), deepthink=True,
        system_prompt=SYSTEM, reasoning_chat=reasoning_chat)
    assert status == "ok"
    assert thinking == GENUINE, thinking
    assert "provided evidence" not in (thinking or "")


def test_grounding_rule_arabic_morphology_is_dropped():
    """The reproduced variant 2: a near-verbatim Arabic
    restatement with DIFFERENT verb morphology (سأجيب, not the
    prompt's أجب) — every verbatim check (substring /
    all-tokens / ≥4-token run) misses it, because أجب and
    أجيب normalise to different tokens. The concept check
    catches it: the rule vocabulary is the same."""
    reasoning_chat = _reasoning_triple(
        reasoning=RULE_AR + "\n\n" + GENUINE)
    _, thinking, status = generate_with_reasoning(
        MESSAGES, chat=_plain_chat(), deepthink=True,
        system_prompt=SYSTEM, reasoning_chat=reasoning_chat)
    assert status == "ok"
    assert thinking == GENUINE, thinking
    assert "الأدلة المقدمة" not in (thinking or "")


def test_genuine_reasoning_survives_untouched():
    """The control: genuine topic reasoning — which names the
    evidence AND the question's own words — survives exactly
    as written. The concept check must not eat reasoning that
    merely mentions the evidence."""
    reasoning_chat = _reasoning_triple(reasoning=GENUINE)
    _, thinking, status = generate_with_reasoning(
        MESSAGES, chat=_plain_chat(), deepthink=True,
        system_prompt=SYSTEM, reasoning_chat=reasoning_chat)
    assert status == "ok"
    assert thinking == GENUINE, thinking


def test_grounding_rule_concept_check_units():
    """The unit itself, on the three reproduced variants plus
    the borderline: a coverage-abstention sentence ("the
    retrieved passages do not cover the Hanafi position, so I
    must abstain") IS reasoning about coverage, not a rule
    restatement — it scores below the containment bar and
    survives."""
    assert _thinking_unit_is_grounding_rule(RULE_EN) is True
    assert _thinking_unit_is_grounding_rule(RULE_AR) is True
    assert _thinking_unit_is_grounding_rule(GENUINE) is False
    assert _thinking_unit_is_grounding_rule(COVERAGE_ABSTAIN) is False
    # A bare evidence mention is not a rule restatement.
    assert _thinking_unit_is_grounding_rule(
        "The evidence is clear.") is False


def test_reasoning_prompt_aims_at_question_and_evidence():
    """The prompt line: the reasoning model is directed at the
    question and the evidence, never at the task rules — and
    the line rides on the actual reasoning call."""
    assert ("Reason silently about the question and the evidence"
            in _ANSWER_DIRECTLY_INSTRUCTION)
    assert "never about these instructions" in \
        _ANSWER_DIRECTLY_INSTRUCTION
    seen = []

    def _call_provider(provider, messages, temperature, max_tokens,
                       **kwargs):
        seen.append(messages)
        return ANSWER, GENUINE

    chat_with_reasoning(
        MESSAGES, timeout_s=20.0, chain=[_NVIDIA],
        call_provider_fn=_call_provider)
    assert ("Reason silently about the question and the evidence"
            in seen[0][0]["content"])


# --- 2. one bounded retry + no re-try of the failed provider ----------


def _boom_503_then_ok(calls, result=(ANSWER, GENUINE)):
    """A provider fn that 503s once, then answers."""
    def _fake(provider, messages, temperature, max_tokens, **kwargs):
        calls.append(provider["name"])
        if len(calls) == 1:
            raise RuntimeError("503 Service Unavailable")
        return result

    return _fake


def test_libraries_reasoning_transient_retried_once(monkeypatch):
    """A 503 on the libraries reasoning attempt is retried once
    on the same provider; the retry succeeds, so the fallback
    never runs."""
    calls: list[str] = []
    fallback = []

    def _chat_fn(messages, **kwargs):
        fallback.append(kwargs)
        return ANSWER

    content, reasoning, used = chat_with_reasoning(
        MESSAGES, timeout_s=20.0, chain=[_PRIMARY, _NVIDIA],
        call_provider_fn=_boom_503_then_ok(calls), chat_fn=_chat_fn)
    assert (content, reasoning, used) == (ANSWER, GENUINE, True)
    assert calls == ["nvidia", "nvidia"], calls
    assert fallback == []


def test_libraries_reasoning_fallback_excludes_nvidia():
    """Two 503s in a row: the retry is spent, the fallback runs,
    and the fallback walk EXCLUDES the just-failed NVIDIA
    provider (the p1 chat() exclude threading below makes that
    exclusion real)."""
    calls: list[str] = []

    def _boom(provider, messages, temperature, max_tokens, **kwargs):
        calls.append(provider["name"])
        raise RuntimeError("503 Service Unavailable")

    seen: dict = {}

    def _chat_fn(messages, **kwargs):
        seen.update(kwargs)
        return ANSWER

    content, reasoning, used = chat_with_reasoning(
        MESSAGES, timeout_s=20.0, chain=[_PRIMARY, _NVIDIA],
        call_provider_fn=_boom, chat_fn=_chat_fn)
    assert (content, reasoning, used) == (ANSWER, None, False)
    assert calls == ["nvidia", "nvidia"], calls
    assert "nvidia" in seen.get("exclude", set()), seen


def test_libraries_reasoning_deterministic_not_retried():
    """A deterministic failure is NOT retried — one attempt,
    then the fallback (still with NVIDIA excluded)."""
    calls: list[str] = []

    def _boom(provider, messages, temperature, max_tokens, **kwargs):
        calls.append(provider["name"])
        raise RuntimeError("model not found")

    seen: dict = {}

    def _chat_fn(messages, **kwargs):
        seen.update(kwargs)
        return ANSWER

    _, _, used = chat_with_reasoning(
        MESSAGES, timeout_s=20.0, chain=[_NVIDIA],
        call_provider_fn=_boom, chat_fn=_chat_fn)
    assert used is False
    assert calls == ["nvidia"], calls
    assert "nvidia" in seen.get("exclude", set()), seen


def test_libraries_reasoning_otpm_not_retried():
    """An OTPM 429 is NOT retried — the 60 s window cannot
    clear inside this request."""
    calls: list[str] = []

    def _boom(provider, messages, temperature, max_tokens, **kwargs):
        calls.append(provider["name"])
        raise shared_llm.OTPMExhausted(
            "output tokens per minute")

    _, _, used = chat_with_reasoning(
        MESSAGES, timeout_s=20.0, chain=[_NVIDIA],
        call_provider_fn=_boom, chat_fn=lambda m, **k: ANSWER)
    assert used is False
    assert calls == ["nvidia"], calls


def test_libraries_reasoning_retry_skipped_when_no_time():
    """The retry is bounded by the deadline: with ~1 s left,
    no retry is started at all — the turn falls back at once
    instead of spending a retry it cannot finish."""
    calls: list[str] = []
    content, _, used = chat_with_reasoning(
        MESSAGES, timeout_s=20.0,
        deadline=time.monotonic() + 1.0, chain=[_NVIDIA],
        call_provider_fn=_boom_503_then_ok(calls),
        chat_fn=lambda m, **k: ANSWER)
    assert used is False
    assert calls == ["nvidia"], calls
    assert content == ANSWER


def test_p1_chat_exclude_skips_provider(monkeypatch):
    """The exclusion threading: p1 chat() accepts exclude and
    the walk never calls the excluded provider — with the
    primary down and NVIDIA excluded, the whole walk fails;
    without the exclusion, NVIDIA answers."""
    from problem1_rag import llm as p1_llm

    monkeypatch.setattr(p1_llm, "resolve_llm_chain",
                        lambda: [_PRIMARY, _NVIDIA])

    def _fake_provider(provider, messages, temperature, max_tokens,
                       timeout_s=None, max_attempts=None,
                       min_interval=None, **kwargs):
        if provider["name"] == "primary":
            raise RuntimeError("primary down")
        return "nvidia answer"

    monkeypatch.setattr(p1_llm, "_call_provider", _fake_provider)
    with pytest.raises(RuntimeError):
        p1_llm.chat(MESSAGES, exclude={"nvidia"})
    assert p1_llm.chat(MESSAGES) == "nvidia answer"
