"""Tutor session-context language tests (Stage F9).

The live failure: "علّمني كيف أجمع الكسور ذات المقامات
المختلفة" got a full ENGLISH answer, because the reply
language came from the message alone and the English topic
name ("Foundational Essentials: Linear Algebra") flipped
it. The user's rule: the WHOLE SESSION decides the answer
language, unless the current message explicitly names a
language — an explicit instruction always wins.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem3_agent.agent.language import (
    explicit_language_request, session_language,
)
from problem3_agent.agent.llm_calls import (
    _explanation_matches_language, _llm_explain,
)
from problem3_agent.agent.nodes_tutor import (
    _EXPLAIN_CACHE, _node_explain,
)


# -- explicit_language_request -------------------------------------

@pytest.mark.parametrize("message,expected", [
    # The user's own examples.
    ("answer in English", "English"),
    ("رد بالإنجليزي", "English"),
    ("رد بالعربي", "Arabic"),
    ("Please answer in Arabic", "Arabic"),
    ("Explain this in English", "English"),
    ("اكتب الشرح بالإنجليزي", "English"),
    # Bare adverbials in short messages.
    ("in English", "English"),
    ("بالعربي", "Arabic"),
    ("بالإنجليزي لو سمحت", "English"),
    # Verb + bare name, short message only.
    ("رد عربي", "Arabic"),
    # A language name as a TOPIC is never an instruction.
    ("Answer my question about English history", None),
    ("I like English books", None),
    ("Tell me about English", None),
    # Translation questions ask about a word, not for a
    # reply language.
    ("What is 'apple' in Arabic?", None),
    ("What does 'answer' mean in Arabic?", None),
    ("ترجم apple للإنجليزية", None),
    ("ما معنى apple بالإنجليزي؟", None),
    # Capability questions are not instructions.
    ("Do you speak English?", None),
    # The live tutor question names no language at all.
    ("علّمني كيف أجمع الكسور ذات المقامات المختلفة", None),
    # UNLISTED: an explicit request for a language the tutor
    # cannot answer in is still recognised (the caller
    # decides it cannot be honoured).
    ("answer in French", "French"),
    ("Answer in English, not Arabic", "English"),
    # UNLISTED: alef-variant spelling still matches.
    ("رد بالانجليزي", "English"),
    ("جاوبني بالعربي", "Arabic"),
])
def test_explicit_language_request(message, expected):
    assert explicit_language_request(message) == expected


# -- session_language ----------------------------------------------

def test_session_language_majority_and_recency():
    ar = {"role": "user", "content": "علّمني الكسور"}
    en = {"role": "user", "content": "What is 2+2?"}
    # Majority wins.
    assert session_language([ar, ar, en]) == "Arabic"
    assert session_language([en, en, ar]) == "English"
    # A tie is broken by the most recent determinable
    # message.
    assert session_language([ar, en]) == "English"
    assert session_language([en, ar]) == "Arabic"
    # Neutral messages (a number, a bare name) vote nothing.
    assert session_language([
        {"role": "user", "content": "123"},
        {"role": "user", "content": "fractions"},
    ]) is None
    # Assistant messages never vote — a reply in the wrong
    # language must not reinforce itself.
    assert session_language([
        {"role": "assistant", "content": "Here is the answer."},
        ar,
    ]) == "Arabic"
    # No determinable user message at all.
    assert session_language([]) is None
    assert session_language([
        {"role": "assistant", "content": "hello"}]) is None
    # Plain strings count as user messages.
    assert session_language(["علّمني الكسور", "What is 2+2?"]) \
        == "English"


# -- _llm_explain: the post-generation check -----------------------

_AR_EXPLAIN = {
    "definition": "الكسر هو جزء من الكل.",
    "key_points": ["البسط فوق المقام."],
    "example": "نصف التفاحة.",
    "common_mistake": "جمع المقامات مباشرة.",
}
_EN_EXPLAIN = {
    "definition": "A fraction is a part of a whole.",
    "key_points": ["The numerator is on top."],
    "example": "Half an apple.",
    "common_mistake": "Adding the denominators directly.",
}


def test_explanation_matches_language():
    assert _explanation_matches_language(_AR_EXPLAIN, "Arabic") \
        is True
    assert _explanation_matches_language(_EN_EXPLAIN, "Arabic") \
        is False
    assert _explanation_matches_language(_EN_EXPLAIN, "English") \
        is True
    assert _explanation_matches_language(_AR_EXPLAIN, "English") \
        is False


def test_llm_explain_retries_wrong_language_once(monkeypatch):
    """The first generation comes back in English although
    Arabic was asked for; the ONE rewrite retry returns
    Arabic, and that version is kept."""
    calls = []

    def _fake(prompt, **kw):
        calls.append(prompt)
        return dict(_EN_EXPLAIN if len(calls) == 1 else _AR_EXPLAIN)

    monkeypatch.setattr("problem3_agent.agent._llm_json", _fake)
    out = _llm_explain("fractions", None, message="علمني الكسور",
                       lang="Arabic")
    assert len(calls) == 2
    assert "Rewrite the explanation below in Arabic" in calls[1]
    assert out["definition"] == _AR_EXPLAIN["definition"]


def test_llm_explain_keeps_original_when_retry_fails(monkeypatch):
    """Both generations come back in English; the original is
    kept (a wrong-language answer beats no answer)."""
    calls = []

    def _fake(prompt, **kw):
        calls.append(prompt)
        return dict(_EN_EXPLAIN)

    monkeypatch.setattr("problem3_agent.agent._llm_json", _fake)
    out = _llm_explain("fractions", None, message="علمني الكسور",
                       lang="Arabic")
    assert len(calls) == 2
    assert out["definition"] == _EN_EXPLAIN["definition"]


def test_llm_explain_no_retry_when_language_matches(monkeypatch):
    calls = []

    def _fake(prompt, **kw):
        calls.append(prompt)
        return dict(_AR_EXPLAIN)

    monkeypatch.setattr("problem3_agent.agent._llm_json", _fake)
    out = _llm_explain("fractions", None, message="علمني الكسور",
                       lang="Arabic")
    assert len(calls) == 1
    assert "Write the explanation in Arabic." in calls[0]
    assert out["definition"] == _AR_EXPLAIN["definition"]


# -- _node_explain: the session rule, end to end -------------------

def _explain_dict(definition):
    return {
        "definition": definition,
        "key_points": ["البسط فوق المقام."],
        "example": "نصف التفاحة.",
        "common_mistake": "جمع المقامات مباشرة.",
        "check_question": None}


def test_node_explain_uses_session_language(monkeypatch):
    """The live failure shape: an Arabic session, an Arabic
    question, but an ENGLISH topic name. The explanation
    prompt must name Arabic (the session), never English
    (the topic) — and the reply must be the Arabic
    explanation."""
    _EXPLAIN_CACHE.clear()
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    prompts = []

    def _fake(prompt, **kw):
        prompts.append(prompt)
        if "For each numbered sentence below" in prompt:
            after = prompt.split("Sentences:", 1)[1]
            lines = [ln for ln in after.splitlines()
                     if ln.split(".")[0].strip().isdigit()]
            return {"verdicts": [True] * len(lines)}
        return _explain_dict("الكسر هو جزء من الكل.")

    monkeypatch.setattr("problem3_agent.agent._llm_json", _fake)
    state = {
        "message": "علّمني كيف أجمع الكسور ذات المقامات المختلفة",
        "topic": "Foundational Essentials: Linear Algebra",
        "session_id": "f9-test",
        "chat_mode": "tutor",
        "history": [
            {"role": "user", "content": "علّمني الكسور"},
            {"role": "assistant", "content": "الكسر جزء من الكل."},
            {"role": "user", "content": "اشرح لي المقامات"},
            {"role": "assistant", "content": "المقام هو العدد السفلي."},
        ],
    }
    out = _node_explain(state)
    assert "الكسر هو جزء من الكل." in out["reply"]
    explain_prompts = [p for p in prompts
                       if "Write the explanation in" in p]
    assert explain_prompts
    assert "Write the explanation in Arabic." in explain_prompts[0]
    _EXPLAIN_CACHE.clear()


def test_node_explain_explicit_request_wins(monkeypatch):
    """UNLISTED: an English session, but the current message
    says "رد بالعربي" — the explicit instruction wins over
    the session."""
    _EXPLAIN_CACHE.clear()
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    prompts = []

    def _fake(prompt, **kw):
        prompts.append(prompt)
        if "For each numbered sentence below" in prompt:
            after = prompt.split("Sentences:", 1)[1]
            lines = [ln for ln in after.splitlines()
                     if ln.split(".")[0].strip().isdigit()]
            return {"verdicts": [True] * len(lines)}
        return _explain_dict("الكسر هو جزء من الكل.")

    monkeypatch.setattr("problem3_agent.agent._llm_json", _fake)
    state = {
        "message": "Explain fractions رد بالعربي",
        "topic": "fractions",
        "session_id": "f9-test",
        "chat_mode": "tutor",
        "history": [
            {"role": "user", "content": "What is a fraction?"},
            {"role": "assistant", "content": "A part of a whole."},
            {"role": "user", "content": "How do I add them?"},
            {"role": "assistant", "content": "Find a common denominator."},
        ],
    }
    out = _node_explain(state)
    assert "الكسر هو جزء من الكل." in out["reply"]
    explain_prompts = [p for p in prompts
                       if "Write the explanation in" in p]
    assert explain_prompts
    assert "Write the explanation in Arabic." in explain_prompts[0]
    _EXPLAIN_CACHE.clear()
