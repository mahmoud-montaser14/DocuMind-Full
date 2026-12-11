"""Quiz invented-version guard tests (Stage F9, extra item).

The live failure (the user's pasted notebook quiz, 5 LLM
questions with answers shown): Q3 asks which of "GPT-5.4 /
Llama 4 / Gemini 3.1 Pro / Claude Sonnet 5" is a multimodal
model from Google DeepMind, with "Gemini 3.1 Pro" as the
correct answer — GPT-5.4, Gemini 3.1 Pro and Claude Sonnet
5 DO NOT EXIST. The §106 version guard covered the audio
script only; these tests pin its extension to quiz
generation (notebook plain-text quiz + tutor structured
quiz + tutor check question).

The count defect in the same paste has its own root cause:
the notebook quiz endpoint hardcoded "Write 5 quiz
questions" in its prompt while the Studio panel promises
10 — the notebook quiz never went through the tutor's
10-question path at all. The prompt now asks for 10 (see
test_summary_plan_quiz_generate in test_notebooks.py).
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.version_guard import (
    drop_unsourced_versions, unsourced_version_pairs,
)
from problem3_agent.agent.llm_calls import _verify_quiz
from problem3_agent.agent.nodes_tutor import _tutor_check_question
from tests.problem1_rag.test_notebooks import (
    A, _seed_notebook, client, llm_env, nb_env,
)
from problem1_rag import notebooks as nb


# The live Q3, verbatim (options + answer marker).
LIVE_Q3 = (
    "3. Which of the following is a multimodal model from "
    "Google DeepMind?\n"
    "A) GPT-5.4\n"
    "B) Llama 4\n"
    "C) Gemini 3.1 Pro\n"
    "D) Claude Sonnet 5\n"
    "الإجابة الصحيحة: C) Gemini 3.1 Pro")
NOTE_WITH_REAL_VERSIONS = (
    "LLMs are large language models. GPT-4 and Claude 3 are "
    "examples. Gemini 1.5 Pro is multimodal.")


# -- the shared pair guard -----------------------------------------

def test_live_q3_versions_are_all_unsourced():
    pairs = unsourced_version_pairs(LIVE_Q3, NOTE_WITH_REAL_VERSIONS)
    assert ("GPT", "5.4") in pairs
    assert ("Llama", "4") in pairs
    assert ("Gemini", "3.1") in pairs
    assert ("Claude Sonnet", "5") in pairs
    # The answer marker repeats the invented version — it is
    # caught too (the pair appears twice in the text).
    assert pairs.count(("Gemini", "3.1")) == 2


def test_live_q3_drop_keeps_names_and_answer_consistent():
    dropped = drop_unsourced_versions(LIVE_Q3, NOTE_WITH_REAL_VERSIONS)
    assert "GPT-5.4" not in dropped
    assert "Gemini 3.1 Pro" not in dropped
    assert "Claude Sonnet 5" not in dropped
    # The bare names stay, and the answer marker still names
    # the same option (C) — the question stays answerable.
    assert "C) Gemini Pro" in dropped
    assert "الإجابة الصحيحة: C) Gemini Pro" in dropped
    assert "A) GPT" in dropped and "B) Llama" in dropped
    assert "D) Claude Sonnet" in dropped


def test_sourced_versions_are_kept():
    text = "Which model is GPT-4? A) GPT-4 B) Claude 3"
    assert unsourced_version_pairs(text, NOTE_WITH_REAL_VERSIONS) \
        == []
    assert drop_unsourced_versions(text, NOTE_WITH_REAL_VERSIONS) \
        == text
    # A dotted version the note states verbatim is kept, and
    # the "version" word itself is a claim anywhere.
    assert drop_unsourced_versions(
        "The version is 2.0.", "The version is 2.0.") \
        == "The version is 2.0."


def test_unsourced_versions_unlisted():
    # UNLISTED invented versions, in stems, options and
    # explanations — none of these exist (or the note never
    # states them).
    cases = [
        ("Which model is ChatGPT-6?",
         "ChatGPT is a chatbot.", "ChatGPT-6"),
        ("The latest OS is Windows 12.",
         "Windows 11 was released in 2021.", "Windows 12"),
        ("Python 4.0 introduced pattern matching.",
         "Python 3.10 introduced pattern matching.", "Python 4.0"),
        ("Claude Opus 5.2 is the newest model.",
         "Claude 3 Opus is a model.", "5.2"),
        ("Atlas-7.3 runs the cluster.",
         "Atlas runs the cluster.", "7.3"),
    ]
    for text, note, forbidden in cases:
        assert unsourced_version_pairs(text, note), text
        dropped = drop_unsourced_versions(text, note)
        assert forbidden not in dropped, (text, dropped)
    # And the same invented versions ARE kept when the note
    # states them verbatim.
    assert unsourced_version_pairs(
        "Python 4.0 introduced pattern matching.",
        "Python 4.0 introduced pattern matching.") == []
    # Sentence-start bare integers and years are never
    # versions (the §106 rule).
    assert drop_unsourced_versions(
        "In 99 cases the model fails.",
        "In 99 cases the model fails.") == \
        "In 99 cases the model fails."
    # No source means no check.
    assert unsourced_version_pairs("GPT-5.4 is new.", None) == []
    assert drop_unsourced_versions("GPT-5.4 is new.", None) == \
        "GPT-5.4 is new."


def test_glued_numbers_are_not_versions():
    """F9 regression: the full suite caught this — a
    photosynthesis quiz question ("Plants take in CO2") was
    dropped as an invented version, which made verification
    raise on the answer-count shape and the quiz come back
    unverified. A number glued to the name with no separator
    (CO2, H2O, C6H12O6, CH4, GPT4) is part of the token
    itself — a chemical formula, a product code — not a
    version claim. Only a SEPARATED number (space, hyphen,
    "v") is one."""
    note = ("Photosynthesis is the process by which green "
            "plants use sunlight, water and carbon dioxide to "
            "make glucose and release oxygen. The overall "
            "equation is: 6CO2 + 6H2O + light energy -> "
            "C6H12O6 + 6O2.")
    cases = [
        "Plants take in CO2.",
        "Water is H2O and methane is CH4.",
        "The equation is 6CO2 + 6H2O -> C6H12O6 + 6O2.",
        "Oxygen (O2) is released by the plant.",
        "Which gas is H2SO4 made from?",
        "GPT4 is a model.",
    ]
    for text in cases:
        assert unsourced_version_pairs(text, note) == [], text
        assert drop_unsourced_versions(text, note) == text, text
    # And a separated version in the same science text IS
    # still caught (mid-sentence — a bare integer at the very
    # start of the text is exempt by the §106 sentence-start
    # rule, as in "In 99 cases").
    assert unsourced_version_pairs(
        "The new edition, Photosynthesis 2, is out.", note)
    assert "2" not in drop_unsourced_versions(
        "The new edition, Photosynthesis 2, is out.", note)


# -- tutor structured quiz: _verify_quiz ---------------------------

def _quiz_with_version_question():
    return {"topic": "LLMs", "questions": [
        {"question": "Which of these is a multimodal model from "
                     "Google DeepMind?",
         "options": ["GPT-5.4", "Llama 4", "Gemini 3.1 Pro",
                     "Claude Sonnet 5"],
         "correct": 2,
         "explanation": "Gemini 3.1 Pro is multimodal."},
        {"question": "What does LLM stand for?",
         "options": ["Large Language Model", "Long Learning Method",
                     "Large Logic Machine", "Light Language Model"],
         "correct": 0,
         "explanation": "LLM stands for Large Language Model."},
    ]}


def test_verify_quiz_drops_version_inventing_question(monkeypatch):
    """The verifier re-answers both questions correctly, but
    the version-inventing one is dropped BEFORE verification
    (the same model checking itself believes the invented
    version, so re-answering cannot catch it)."""
    monkeypatch.setattr(
        "problem3_agent.agent._llm_json",
        # The stub answers the KEPT questions only: the
        # version question is dropped before verification, so
        # the verifier sees one question, not two.
        lambda prompt, **kw: {"answers": [0],
                              "has_correct": [True]})
    note = {"key": "LLMs", "text": NOTE_WITH_REAL_VERSIONS}
    out = _verify_quiz(_quiz_with_version_question(), note)
    assert len(out["questions"]) == 1
    assert out["questions"][0]["question"].startswith(
        "What does LLM stand for?")
    assert out["verified"] == 1 and out["dropped"] == 1
    assert out["version_dropped"] == 1


def test_verify_quiz_ungrounded_has_no_version_check(monkeypatch):
    """No note, no source to check against — the check is
    skipped (the §106 no-context rule), never a reason to
    drop on an ungrounded quiz."""
    monkeypatch.setattr(
        "problem3_agent.agent._llm_json",
        lambda prompt, **kw: {"answers": [2, 0],
                              "has_correct": [True, True]})
    out = _verify_quiz(_quiz_with_version_question(), None)
    assert len(out["questions"]) == 2
    assert out["version_dropped"] == 0


def test_verify_quiz_all_version_questions_falls_back(monkeypatch):
    """Every question invents a version: the quiz comes back
    empty and the caller falls back to the bank (like the
    all-dangling case)."""
    monkeypatch.setattr(
        "problem3_agent.agent._llm_json",
        lambda prompt, **kw: {"answers": [2],
                              "has_correct": [True]})
    note = {"key": "LLMs", "text": NOTE_WITH_REAL_VERSIONS}
    quiz = {"topic": "LLMs", "questions": [
        _quiz_with_version_question()["questions"][0]]}
    out = _verify_quiz(quiz, note)
    assert out["questions"] == []
    assert out["version_dropped"] == 1


# -- notebook plain-text quiz: the endpoint ------------------------

def test_notebook_quiz_drops_unsourced_versions(llm_env, monkeypatch):
    """The live path: the notebook quiz endpoint returns the
    model's plain-text quiz, and an invented version in it
    loses its number (bare name stays) before the user ever
    sees it."""
    _fake, _sb, _calls = llm_env
    nb_id = _seed_notebook(A)

    def _versioned_chat(messages, **kwargs):
        return LIVE_Q3

    monkeypatch.setattr(nb.llm, "chat", _versioned_chat)
    r = client.post(f"/notebooks/{nb_id}/quiz", headers=A,
                    json={"lang": "en"})
    assert r.status_code == 200, r.text
    text = r.json()["text"]
    assert "GPT-5.4" not in text
    assert "Gemini 3.1 Pro" not in text
    assert "Claude Sonnet 5" not in text
    assert "C) Gemini Pro" in text
    assert "الإجابة الصحيحة: C) Gemini Pro" in text


# -- tutor check question ------------------------------------------

class _Trace:
    def __init__(self):
        self.steps = []

    def add(self, name, text):
        self.steps.append((name, text))


def test_check_question_version_drops_to_bank(monkeypatch):
    """A merged check question stating an invented version
    falls through to the deterministic bank — the merged
    explain call is not verified, so this is the only guard
    here."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    note = {"key": "LLMs", "text": NOTE_WITH_REAL_VERSIONS}
    candidate = _quiz_with_version_question()["questions"][0]
    out = _tutor_check_question(
        "LLMs", note, "quiz me on LLMs", _Trace(),
        grounded=True, candidate=candidate)
    assert out["questions"][0]["question"] != candidate["question"]
    assert "Gemini 3.1 Pro" not in str(out["questions"])
