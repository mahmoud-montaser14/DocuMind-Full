"""Phase 7b — unlisted-case tests for the tutor router rewrite.

Intent phrasings the old phrase lists NEVER saw: new quiz/plan/
explain phrasings in Arabic and English, paraphrases, indirect
requests, and edge cases (greetings that must NOT match, "hi"
inside "this"-type substring traps). Each case is a form absent
from the old tests and from the Stage D/E/F routing lists.

The file is run against BOTH routers: the old one (keyword
phrase lists — record its score) and the new one (structural
signals + LLM decide — must beat it). Part A calls
classify_message directly (no LLM — the deterministic path);
Part B is substring/greeting traps; Part C goes through _chat
with a stubbed LLM (the LLM-decide path).
"""
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem3_agent import agent, llm  # noqa: E402
from problem3_agent.agent import (  # noqa: E402
    classify_message,
    clear_sessions,
)
from problem3_agent.app import router as agent_router  # noqa: E402

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_sessions():
    clear_sessions()
    yield
    clear_sessions()


def _chat(session_id, message):
    r = client.post("/agent/chat",
                    json={"session_id": session_id, "message": message})
    assert r.status_code == 200, r.text
    return r.json()


# --- Part A: deterministic path (no LLM) ---------------------------
# New phrasings the old lists never saw. The new router's
# generalised rules (verb stems + structure) must route them;
# the old phrase lists miss them (clarify / unknown).
DETERMINISTIC_CASES = [
    # Quiz: a question-count noun the old §88 regex did not list
    # ("test") as the direct object of a creation verb.
    ("Give me a test on the latest chapter", "generate_quiz"),
    ("Create a test for me on algebra", "generate_quiz"),
    # Quiz: the Arabic verb in its 2nd-person form ("تسألني" /
    # "تختبرني") — the old lists only knew the 1st-person
    # imperative ("اسألني" / "اختبرني") as a substring.
    ("ممكن تسألني عن الجاذبية؟", "generate_quiz"),
    ("ممكن تختبرني في الجبر؟", "generate_quiz"),
    # Quiz: the passive ("be tested") — the student is the one
    # being tested, so the first-person subject counts.
    ("I want to be tested on evolution", "generate_quiz"),
    # Plan: the verb "to plan" ("خطط") and the bare noun
    # "routine" — the old list only knew the noun "خطة" and the
    # phrase "study routine".
    ("خطط لي للجبر", "study_plan"),
    ("I need a routine for algebra", "study_plan"),
    # Explain: the verb "وضح" (make clear) and the phrasal verb
    # "talk through" — neither is in the old explain list.
    ("وضح لي الجاذبية", "explain_topic"),
    ("Talk me through photosynthesis", "explain_topic"),
    # Explain: question-shape — an interrogative anywhere in the
    # message ("what" / "how"), not the listed phrases "what is"
    # / "how does".
    ("What happens during the Calvin cycle?", "explain_topic"),
    ("How come the sky is blue?", "explain_topic"),
    ("I don't get how fractions work", "explain_topic"),
]


@pytest.mark.parametrize("message,expected", DETERMINISTIC_CASES)
def test_router_intent_deterministic(message, expected):
    intent, topic, reason = classify_message(message, {})
    assert intent == expected, (message, intent, reason)


# --- Part B: substring / greeting traps ------------------------------
# The old router's substring phrase matching mis-routes these;
# the new router's word-boundary morphological matching must not.
# "hi" inside "this" must never be a greeting; a bare "quiz" as
# a noun modifier ("latest quiz results") is not a quiz request.
TRAP_CASES = [
    # A quiz noun as a modifier of another noun is not a request
    # for a quiz — the student wants the results, not a new quiz.
    ("I want the latest quiz results", "clarify"),
    # "hi" inside "this" is not a greeting (a guard: the intent
    # must be clarify / explain, never greeting — both routers
    # give clarify here, so this case pins the trap, not a win).
    ("This topic is hard, can you explain it?", "explain_topic"),
    ("This is confusing", "clarify"),
    # "test" as a noun (an exam that exists) is not a quiz request.
    ("I have a biology test on Friday", "clarify"),
]


@pytest.mark.parametrize("message,expected", TRAP_CASES)
def test_router_intent_traps(message, expected):
    intent, topic, reason = classify_message(message, {})
    assert intent == expected, (message, intent, reason)


# --- Part C: LLM-decide path (stubbed LLM) ---------------------------
# Cases where the old keyword lists MIS-route (a false phrase
# match), so the old LLM fallback never runs and the wrong intent
# stands. The new router's structural signals do not match, so
# the LLM decides — and the stub returns the model's judgment.
def _fake_intent_chat(messages, temperature=0.0, max_tokens=None,
                      min_interval=None, exclude=None, **kwargs):
    text = "\n".join(m["content"] for m in messages)
    if "latest quiz results" in text:
        return ('{"intent": "explain_topic", '
                '"topic": "latest quiz results"}')
    if "grill me on fractions" in text:
        return '{"intent": "generate_quiz", "topic": "fractions"}'
    if "sort out the difference between a plant cell" in text:
        return ('{"intent": "explain_topic", '
                '"topic": "plant cell and animal cell"}')
    return '{"intent": "unknown", "topic": null}'


LLM_CASES = [
    # The old "quiz" substring match blocks the LLM; the new
    # router lets it decide (the student wants the results
    # explained, not a new quiz).
    ("I want the latest quiz results", "explain_topic"),
    # An unlisted quiz verb ("grill") — no structural signal, so
    # the LLM decides.
    ("Can you grill me on fractions?", "generate_quiz"),
    # An unlisted paraphrase — no structural signal, the LLM
    # decides (the same shape as the pinned probes, new words).
    ("Can you sort out the difference between a plant cell and "
     "an animal cell?", "explain_topic"),
]


@pytest.mark.parametrize("message,expected", LLM_CASES)
def test_router_intent_llm_decides(monkeypatch, message, expected):
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_intent_chat)
    body = _chat("gen", message)
    assert body["intent"] == expected, (message, body)
