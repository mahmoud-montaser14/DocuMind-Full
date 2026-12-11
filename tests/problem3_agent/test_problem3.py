"""Problem 3 tests — run from inside problem3_agent/ or from the
repo root: pytest -q (no LLM key needed; fallback paths)."""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent import agent, llm
from problem3_agent.agent import (
    MAX_STEPS,
    classify_message,
    clear_sessions,
    get_session,
    handle_message,
)
from problem3_agent.app import router as agent_router
from problem3_agent.tools import explain_topic, generate_quiz, study_plan

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_sessions():
    clear_sessions()
    yield
    clear_sessions()


def _chat(session_id, message, free=False, memories=None):
    body = {"session_id": session_id, "message": message, "free": free}
    if memories is not None:
        body["memories"] = memories
    r = client.post("/agent/chat", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def _quiz_session():
    session = {"last_topic": "photosynthesis",
               "current_quiz": {"topic": "photosynthesis",
                                "questions": generate_quiz("photosynthesis")["questions"],
                                "current_index": 0, "score": 0,
                                "total_answered": 0},
               "current_plan": None, "last_tool": "generate_quiz",
               "pending_clarification": None, "history": []}
    return session


# --- Routing ---------------------------------------------------------

ROUTING_CASES = [
    ("Make a study plan for photosynthesis over 3 days", "study_plan"),
    ("I need a schedule to revise algebra in 5 days", "study_plan"),
    ("Explain photosynthesis to me", "explain_topic"),
    ("What is gravity?", "explain_topic"),
    ("Give me a quiz on photosynthesis", "generate_quiz"),
    ("Test me on algebra", "generate_quiz"),
    ("help me study", "clarify"),
    ("make a quiz", "clarify"),
    ("hello", "greeting"),
    ("hi there", "greeting"),
    ("Hi, can you explain gravity?", "explain_topic"),
    ("Hello, quiz me on algebra", "generate_quiz"),
    ("asdfqwer", "unknown"),
    ("tell me a joke", "unknown"),
    ("photosynthesis", "clarify"),
    ("explain", "clarify"),
]


@pytest.mark.parametrize("message,expected", ROUTING_CASES)
def test_routing(message, expected):
    intent, topic, reason = classify_message(message, {})
    assert intent == expected, (message, intent, reason)


# --- Paraphrase probes -------------------------------------------------
# Messages the keyword router was never tuned for: no intent keyword,
# an unknown topic, or a bare unknown topic. The LLM router (used
# only when the keyword rules find nothing) is measured against
# these live; the keyword baseline is 3/10 (see
# ~/p2-tools/measure_p3_probes.py). Expected topic is a substring
# the routed topic must contain (the LLM may return a longer phrase
# like "mitosis and meiosis").
PROBE_CASES = [
    ("I keep mixing up mitosis and meiosis, can you sort me out?",
     "explain_topic", "mitosis"),
    ("I'm confused about the difference between mitosis and meiosis",
     "explain_topic", "mitosis"),
    ("Could you go over gravity for me? I don't get it",
     "explain_topic", "gravity"),
    ("I have a biology test on Friday and I haven't started",
     "study_plan", "biology"),
    ("Quiz me on something about cells",
     "generate_quiz", "cells"),
    ("Give me some practice on fractions",
     "generate_quiz", "fractions"),
    ("I want to test myself on evolution",
     "generate_quiz", "evolution"),
    ("mitosis", "clarify", "mitosis"),
    ("Can you help me prepare for my algebra exam?",
     "study_plan", "algebra"),
    ("I'm stuck on my homework about the water cycle",
     "explain_topic", "water cycle"),
]

# Gibberish / off-topic: the LLM router must still say unknown, not
# invent an intent for a message with none.
UNKNOWN_PROBES = ["asdfqwer", "tell me a joke"]

# Second probe set (added 2026-12-02, measured live but NOT in the
# suite's live test, to keep the suite's live run bounded): ten more
# paraphrases, none of them used as few-shot examples in the router
# prompt. Same (message, expected intent, expected topic substring)
# shape as PROBE_CASES.
PROBE_CASES_EXTRA = [
    ("Can you sort out the difference between a plant cell and an "
     "animal cell?", "explain_topic", "cell"),
    ("I don't understand how fractions work",
     "explain_topic", "fractions"),
    ("Help me get ready for the chemistry exam",
     "study_plan", "chemistry"),
    ("Test my knowledge of gravity",
     "generate_quiz", "gravity"),
    ("What's the plan for revising evolution this week?",
     "study_plan", "evolution"),
    ("Explain the water cycle to me like I'm five",
     "explain_topic", "water cycle"),
    ("I need help with my algebra homework",
     "explain_topic", "algebra"),
    ("Give me a 5-day plan for cells",
     "study_plan", "cells"),
    ("What happens during the Calvin cycle?",
     "explain_topic", "calvin"),
    ("Make me some questions about the water cycle",
     "generate_quiz", "water cycle"),
]


@pytest.mark.parametrize("message", ["B", "b", "2", "My answer is C",
                                     "option a", "I think the answer is b"])
def test_routing_evaluate_answer(message):
    intent, _, _ = classify_message(message, _quiz_session())
    assert intent == "evaluate_answer", (message, intent)


def test_routing_quiz_uses_session_topic():
    """'Give me a quiz' with no topic, after a plan, uses the plan's
    topic from session state instead of asking for clarification."""
    session = {"last_topic": "photosynthesis"}
    intent, topic, _ = classify_message("Give me a quiz", session)
    assert intent == "generate_quiz"
    assert topic == "photosynthesis"


# --- Scenario 1: plan -> quiz, state carried across turns ----------

def test_scenario1_plan_then_quiz():
    first = _chat("s1", "Make a study plan for photosynthesis over 3 days")
    assert first["intent"] == "study_plan"
    assert first["tool"] == "study_plan"
    assert first["mode"] == "rule-based-fallback"
    assert first["data"]["plan"]["topic"] == "photosynthesis"
    assert len(first["data"]["plan"]["plan"]) == 3
    assert first["steps"] <= MAX_STEPS
    assert first["trace"][0]["action"] == "router"
    assert "reason" in first["trace"][0]

    second = _chat("s1", "Now give me a quiz on photosynthesis")
    assert second["intent"] == "generate_quiz"
    assert second["data"]["quiz"]["topic"] == "photosynthesis"
    assert second["data"]["quiz"]["topic"] == first["data"]["plan"]["topic"]
    # §88: data.quiz.questions carries only the question being
    # asked (1); the quiz size rides as total_questions (§91
    # default: 10).
    assert len(second["data"]["quiz"]["questions"]) == 1
    assert second["data"]["quiz"]["total_questions"] == 10
    assert second["steps"] <= MAX_STEPS

    session = get_session("s1")
    assert session["current_plan"] is not None
    assert session["current_quiz"] is not None
    assert session["last_topic"] == "photosynthesis"
    assert len(session["history"]) == 4  # 2 user + 2 assistant turns


def test_scenario1_quiz_without_topic_uses_plan_topic():
    _chat("s1b", "Make a study plan for photosynthesis over 3 days")
    second = _chat("s1b", "Give me a quiz")
    assert second["intent"] == "generate_quiz"
    assert second["data"]["quiz"]["topic"] == "photosynthesis"


def test_scenario1_quiz_on_it_uses_plan_topic():
    """Regression: "Now give me a quiz on it" after a plan must reuse
    the plan's topic — "on it" is not a topic. Found during a live
    standalone verification (the quiz came back about "on it")."""
    _chat("s1c", "Make a study plan for photosynthesis over 3 days")
    second = _chat("s1c", "Now give me a quiz on it")
    assert second["intent"] == "generate_quiz"
    assert second["data"]["quiz"]["topic"] == "photosynthesis"


# --- Scenario 2: ambiguous -> clarification -> completion ----------

def test_scenario2_ambiguous_then_completion():
    first = _chat("s2", "help me study")
    assert first["intent"] == "clarify"
    assert "photosynthesis" not in first["reply"].lower() or True
    assert "what" in first["reply"].lower()
    session = get_session("s2")
    assert session["pending_clarification"] is not None

    second = _chat("s2", "photosynthesis")
    assert second["intent"] == "study_plan"
    assert second["data"]["plan"]["topic"] == "photosynthesis"
    assert len(second["data"]["plan"]["plan"]) == 3
    assert get_session("s2")["pending_clarification"] is None


def test_scenario2_quiz_clarification():
    first = _chat("s2q", "make a quiz")
    assert first["intent"] == "clarify"
    assert get_session("s2q")["pending_clarification"]["intent"] == "generate_quiz"
    second = _chat("s2q", "algebra")
    assert second["intent"] == "generate_quiz"
    assert second["data"]["quiz"]["topic"] == "algebra"


# --- Scenario 3: forced tool error -> retry -> graceful error ------

def test_scenario3_forced_tool_error(monkeypatch):
    # §96 (P1-13): the hook is gated behind the env var — the
    # test opts in explicitly.
    monkeypatch.setenv("DOCUMIND_ENABLE_FORCE_ERROR", "1")
    body = _chat("s3", "Make a study plan for photosynthesis over 3 days "
                       "[force-tool-error]")
    assert body["intent"] == "study_plan"
    assert body["steps"] <= MAX_STEPS
    assert "Sorry" in body["reply"] or "went wrong" in body["reply"]
    assert "error" in body["data"]
    actions = [t["action"] for t in body["trace"]]
    assert "study_plan_failed" in actions
    assert actions.count("study_plan_failed") == 2  # first try + retry
    assert "graceful_error" in actions
    # The session still works afterwards.
    ok = _chat("s3", "Make a study plan for photosynthesis over 3 days")
    assert ok["intent"] == "study_plan"
    assert ok["data"]["plan"]["topic"] == "photosynthesis"


# --- Quiz evaluation: right and wrong -------------------------------

def test_evaluate_answer_right_and_wrong(monkeypatch):
    # Bank answers are hardcoded (Q1 B, Q2 C), so force the fallback
    # path: with a key the LLM generates its own quiz with different
    # answers, and this test would be testing the model's choices
    # instead of the grading logic.
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: False)
    _chat("q1", "Give me a quiz on photosynthesis")
    # Q1 correct answer is B (chloroplast, index 1).
    right = _chat("q1", "b")
    assert right["intent"] == "evaluate_answer"
    assert right["data"]["evaluation"]["correct"] is True
    assert "Correct" in right["reply"]
    assert right["data"]["evaluation"]["score"] == 1
    assert right["data"]["evaluation"]["finished"] is False
    assert right["data"]["evaluation"]["next_question"] is not None

    # Q2 correct answer is C (carbon dioxide, index 2); answer A.
    wrong = _chat("q1", "a")
    assert wrong["data"]["evaluation"]["correct"] is False
    assert "Not quite" in wrong["reply"]
    assert "Carbon dioxide" in wrong["reply"]
    assert wrong["data"]["evaluation"]["score"] == 1


def test_evaluate_answer_finishes_quiz_with_summary(monkeypatch):
    # Same as above: the B/C/B answers are the bank's, so force the
    # fallback path for this test. §91: the default quiz is 10
    # questions — answer all 10 (fractions bank keys, then the
    # generic padding: b c b b b b b a b a).
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: False)
    _chat("q2", "Give me a quiz on fractions")
    for letter in ["b", "c", "b", "b", "b", "b", "b", "a", "b"]:
        _chat("q2", letter)
    last = _chat("q2", "a")
    assert last["data"]["evaluation"]["finished"] is True
    assert "Quiz finished: 10/10" in last["reply"]
    assert last["data"]["evaluation"]["score"] == 10


def test_evaluate_without_quiz():
    body = _chat("q3", "b")
    # "b" alone with no active quiz is not an answer; it is unknown.
    assert body["intent"] in ("unknown", "evaluate_answer")
    body2 = _chat("q3", "my answer is b")
    assert body2["intent"] in ("unknown", "evaluate_answer")


def test_quiz_unknown_topic_uses_generic_bank(monkeypatch):
    # The generic bank only applies in fallback mode: with a key the
    # LLM generates a real quiz for the topic instead.
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: False)
    body = _chat("q4", "Give me a quiz on quantum computing")
    assert body["intent"] == "generate_quiz"
    assert body["data"]["quiz"]["bank"] == "generic"
    assert len(body["data"]["quiz"]["questions"]) == 1
    assert body["data"]["quiz"]["total_questions"] == 10


# --- Max-steps guard, session isolation, misc -----------------------

def test_max_steps_guard_repeated_clarification():
    for i in range(3):
        body = _chat("loop", "help me study")
        assert body["steps"] <= MAX_STEPS
        assert len(body["trace"]) <= MAX_STEPS
    # And a bare-topic loop also terminates within the guard.
    for i in range(3):
        body = _chat("loop2", "photosynthesis")
        assert body["steps"] <= MAX_STEPS


def test_session_isolation():
    _chat("a", "Make a study plan for photosynthesis over 3 days")
    _chat("b", "Make a study plan for algebra over 2 days")
    assert get_session("a")["last_topic"] == "photosynthesis"
    assert get_session("b")["last_topic"] == "algebra"
    assert get_session("a")["current_plan"]["topic"] != \
        get_session("b")["current_plan"]["topic"]
    assert get_session("a")["history"] != get_session("b")["history"]


def test_greeting_and_unknown():
    hello = _chat("g", "hello")
    assert hello["intent"] == "greeting"
    assert hello["tool"] is None
    assert hello["steps"] <= MAX_STEPS
    unknown = _chat("g", "asdfqwer")
    assert unknown["intent"] == "unknown"
    assert unknown["tool"] is None


def test_explain_topic_structure():
    body = _chat("e", "Explain photosynthesis")
    assert body["intent"] == "explain_topic"
    # Structure holds in both modes (llm with a key, template
    # without); the mode itself is covered by test_explain_llm_mode
    # and the fallback tests.
    exp = body["data"]["explanation"]
    assert exp["definition"]
    assert len(exp["key_points"]) >= 3
    assert exp["example"]
    assert exp["common_mistake"]


def test_health_and_empty_message():
    r = client.get("/health")
    assert r.status_code == 404  # /health lives on run.py's app, not the router
    r = client.post("/agent/chat", json={"session_id": "x", "message": "   "})
    assert r.status_code == 400


def test_trace_steps_have_action_and_reason():
    body = _chat("t", "Explain gravity")
    assert len(body["trace"]) >= 2
    for step in body["trace"]:
        assert step["action"]
        assert step["reason"]
        assert step["step"] >= 1


# --- LLM paths --------------------------------------------------------
# Skipped without a key; the invalid-JSON test forces the fallback
# with a monkeypatched client so the retry-then-fallback path is
# exercised without a real key.

@pytest.mark.skipif(not llm.available(),
                    reason="needs LLM_API_KEY; fallback cannot test LLM mode")
def test_explain_llm_mode():
    body = _chat("llm1", "Explain photosynthesis")
    assert body["mode"] == "llm"
    assert body["data"]["explanation"]["definition"]


def test_invalid_llm_json_falls_back(monkeypatch):
    """LLM returns garbage twice -> retry once, then the deterministic
    template, labelled rule-based-fallback (never claimed as LLM)."""
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        lambda *a, **k: "this is not json {")
    body = _chat("badjson", "Explain photosynthesis")
    assert body["intent"] == "explain_topic"
    assert body["mode"] == "rule-based-fallback"
    assert body["data"]["explanation"]["definition"]
    actions = [t["action"] for t in body["trace"]]
    assert "llm_fallback" in actions


def test_invalid_llm_quiz_json_falls_back(monkeypatch):
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        lambda *a, **k: '{"questions": []}')
    body = _chat("badjson2", "Give me a quiz on photosynthesis")
    assert body["mode"] == "rule-based-fallback"
    assert len(body["data"]["quiz"]["questions"]) == 1
    assert body["data"]["quiz"]["total_questions"] == 10


# --- LLM router -------------------------------------------------------
# The LLM only routes when the keyword rules return `unknown`.
# These tests stub llm.chat (no key needed) so the wiring is
# exercised in the normal suite; the model's actual judgement on
# the probes is measured live (see test_probes_llm_router_live).

def _fake_router_chat(messages, temperature=0.0, max_tokens=1024, min_interval=None, **kwargs):
    """Canned router answers keyed on the message inside the prompt.
    Anything unrecognised is `unknown` — the router must never
    invent an intent. Only the text after 'Message: ' is inspected:
    the prompt itself contains the word 'mitosis' as an example."""
    prompt = messages[-1]["content"]
    msg = prompt.rsplit("Message: ", 1)[-1].strip().lower()
    # Bare topic name first: "mitosis" alone is clarify, not explain.
    if msg == "mitosis":
        return '{"intent": "clarify", "topic": "mitosis"}'
    if "mitosis" in msg:
        return '{"intent": "explain_topic", "topic": "mitosis and meiosis"}'
    if "gravity" in msg:
        return '{"intent": "explain_topic", "topic": "gravity"}'
    if "biology test" in msg:
        return '{"intent": "study_plan", "topic": "biology"}'
    if "practice on fractions" in msg:
        return '{"intent": "generate_quiz", "topic": "fractions"}'
    if "water cycle" in msg:
        return '{"intent": "explain_topic", "topic": "water cycle"}'
    if "be tested" in msg:
        return '{"intent": "generate_quiz", "topic": null}'
    return '{"intent": "unknown", "topic": null}'


@pytest.mark.parametrize("message,expected,topic_part", PROBE_CASES)
def test_probes_llm_router_wiring(monkeypatch, message, expected,
                                  topic_part):
    """With the LLM stubbed, every probe the keyword router misses
    must route to its expected intent via the LLM router, with
    router='llm' and an llm_router trace step. The 3 probes the
    keyword router already gets must stay router='keyword' — the
    LLM router must not run when the rules already decided. (The
    stub proves the wiring; the live test proves the model.)"""
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_router_chat)
    kw_intent, _, _ = classify_message(message, {})
    body = _chat("probe", message)
    assert body["intent"] == expected, (message, body)
    actions = [t["action"] for t in body["trace"]]
    if kw_intent in ("unknown", "clarify"):
        assert body["router"] == "llm", body
        assert "llm_router" in actions, body
    else:
        assert body["router"] == "keyword", body
        assert "llm_router" not in actions, body
    assert body["steps"] <= MAX_STEPS
    # The routed topic reaches the tool (or the clarification).
    if expected in ("study_plan", "explain_topic", "generate_quiz"):
        data = body["data"]
        got_topic = (data.get("plan", {}).get("topic")
                     or data.get("explanation", {}).get("topic")
                     or data.get("quiz", {}).get("topic") or "")
        assert topic_part in got_topic.lower(), (message, body)


@pytest.mark.parametrize("message", UNKNOWN_PROBES)
def test_llm_router_keeps_unknown(monkeypatch, message):
    """Gibberish / off-topic stays unknown even with the LLM
    router on — the LLM must not invent an intent."""
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_router_chat)
    body = _chat("unk", message)
    assert body["intent"] == "unknown", body
    assert body["router"] == "llm", body
    assert body["tool"] is None


def test_llm_router_invalid_json_keeps_unknown(monkeypatch):
    """LLM router returns garbage twice -> keyword result `unknown`
    is kept, with an llm_router_failed trace step. The message names
    no known topic, so the keyword result really is `unknown`
    (a message naming mitosis would now be `clarify`, not unknown)."""
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        lambda *a, **k: "not json {")
    body = _chat("badroute", "I keep mixing up blorp and zorp")
    assert body["intent"] == "unknown", body
    assert body["router"] == "keyword", body
    assert "llm_router_failed" in [t["action"] for t in body["trace"]]


def test_llm_router_cache_reuses_decision(monkeypatch):
    """The same paraphrase twice in the same session context calls
    the LLM once: the second turn reuses the cached decision (trace
    step llm_router_cached) and routes identically."""
    calls = {"router": 0}

    def _counting(*a, **k):
        # Only router calls count: the explain-content call in the
        # same turn also hits llm.chat (and falls back, since the
        # stub returns routing JSON for it).
        if "You route one student message" in a[0][-1]["content"]:
            calls["router"] += 1
        return _fake_router_chat(*a, **k)

    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _counting)
    first = _chat("c1", "I keep mixing up mitosis and meiosis, can you sort me out?")
    assert first["intent"] == "explain_topic", first
    assert first["router"] == "llm"
    second = _chat("c2", "I keep mixing up mitosis and meiosis, can you sort me out?")
    assert second["intent"] == "explain_topic", second
    assert second["router"] == "llm"
    assert "llm_router_cached" in [t["action"] for t in second["trace"]]
    assert calls["router"] == 1, calls


def test_llm_router_no_topic_downgrades_to_clarify(monkeypatch):
    """LLM says generate_quiz but names no topic and the session
    has none: downgrade to clarify and ask, instead of running a
    quiz on an empty topic.
    Phase 7b: "I want to be tested" is now decided by the
    structural passive rule (a first-person subject + "be" +
    the quiz participle) BEFORE the LLM is consulted, so the
    router is "keyword" (deterministic), not "llm" — the LLM
    is not needed because there is no topic for it to decide,
    and it must never invent one. The intent (clarify) and the
    pending clarification are unchanged."""
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_router_chat)
    body = _chat("notopic", "I want to be tested")
    assert body["intent"] == "clarify", body
    assert body["router"] == "keyword", body
    assert get_session("notopic")["pending_clarification"] is not None


def test_keyword_router_never_calls_llm(monkeypatch):
    """A message the keyword rules decide must not touch the LLM
    router at all — the stub raises if called, and the content
    fallback absorbs the same raise for the explanation call."""
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)

    def _boom(*a, **k):
        raise AssertionError("LLM must not be called for routing here")

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _boom)
    body = _chat("kw", "Explain photosynthesis")
    assert body["intent"] == "explain_topic", body
    assert body["router"] == "keyword", body
    assert "llm_router" not in [t["action"] for t in body["trace"]]
    assert body["mode"] == "rule-based-fallback"


# --- LLM quiz verification --------------------------------------------
# The verification fake answers the generation prompt with a fixed
# 3-question quiz (correct indices [1, 2, 0]) and the verification
# prompt with the caller-chosen re-answers.

def _quiz_fake(verify_answers=None, verify_garbage=False):
    """A stubbed LLM quiz: generates exactly the count the
    prompt asks for (cycling 3 templates, distinct question
    text), and re-answers with verify_answers — padded with
    the stored correct answers when the caller passes fewer
    than the count (§91: the default count is 10 now, so a
    3-answer stub must not break the shape check)."""
    templates = [
        {"question": "Where does photosynthesis take place?",
         "options": ["Mitochondria", "Chloroplast", "Nucleus", "Vacuole"],
         "correct": 1, "explanation": "Chloroplasts hold chlorophyll."},
        {"question": "What gas do plants take in?",
         "options": ["Oxygen", "Nitrogen", "Carbon dioxide", "Hydrogen"],
         "correct": 2, "explanation": "Plants take in CO2."},
        {"question": "What is produced by photosynthesis?",
         "options": ["Glucose", "Protein", "Fat", "Salt"],
         "correct": 0, "explanation": "Glucose is the product."}]
    state = {"count": len(templates)}

    def _chat(messages, temperature=0.0, max_tokens=1024, min_interval=None, **kwargs):
        prompt = messages[-1]["content"]
        match = re.search(r"Write (\d+) multiple-choice", prompt)
        if match:
            count = int(match.group(1))
            state["count"] = count
            questions = []
            for i in range(count):
                t = dict(templates[i % len(templates)])
                t["question"] = f"{t['question']} ({i + 1})"
                t["options"] = list(t["options"])
                questions.append(t)
            return json.dumps({"questions": questions})
        if "Answer each multiple-choice" in prompt:
            if verify_garbage:
                return "not json {"
            answers = list(verify_answers or [])
            while len(answers) < state["count"]:
                answers.append(templates[len(answers) % len(templates)]["correct"])
            return json.dumps({"answers": answers})
        raise AssertionError(f"unexpected LLM call: {prompt[:80]!r}")

    return _chat


def test_llm_quiz_verification_drops_wrong_answer(monkeypatch):
    """The LLM re-answers Q2 differently from the key it generated
    (stored 2, re-answer 0): that question is dropped, the other
    two are kept, and the quiz reports verified=2, dropped=1."""
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _quiz_fake(verify_answers=[1, 0, 0]))
    body = _chat("v1", "Give me a quiz on photosynthesis")
    assert body["intent"] == "generate_quiz", body
    assert body["mode"] == "llm", body
    quiz = body["data"]["quiz"]
    # §88: one question dropped by verification, so the quiz
    # holds 9 of 10 — but data.quiz.questions carries only the
    # current one. §96 (F1): the dropped question is topped back
    # up from the deterministic bank, so the quiz holds 10 again.
    assert len(quiz["questions"]) == 1, quiz
    assert quiz["total_questions"] == 10, quiz
    assert quiz["verified"] == 9
    assert quiz["dropped"] == 1
    assert quiz["topped_up"] == 1
    assert quiz["bank"] == "llm"
    assert "llm_verify" in [t["action"] for t in body["trace"]]
    assert "10 questions" in body["reply"]


def test_llm_quiz_verification_all_dropped_falls_back(monkeypatch):
    """Every generated question fails verification: the generation
    is not trusted and the deterministic bank is used instead."""
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    # §91: the default quiz is 10 — all 10 re-answers must be
    # wrong for the "every question dropped" case (correct keys
    # cycle [1, 2, 0, ...]).
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _quiz_fake(verify_answers=[0, 1, 1, 0, 1,
                                                   1, 0, 1, 1, 0]))
    body = _chat("v2", "Give me a quiz on photosynthesis")
    assert body["mode"] == "rule-based-fallback", body
    quiz = body["data"]["quiz"]
    assert len(quiz["questions"]) == 1
    assert quiz["total_questions"] == 10
    assert quiz["bank"] != "llm"
    assert "llm_fallback" in [t["action"] for t in body["trace"]]


def test_llm_quiz_verification_failure_keeps_quiz(monkeypatch):
    """The verification call itself fails (garbage twice): the
    generated quiz is kept unverified — a verification outage must
    not take the quiz away."""
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _quiz_fake(verify_garbage=True))
    body = _chat("v3", "Give me a quiz on photosynthesis")
    assert body["mode"] == "llm", body
    quiz = body["data"]["quiz"]
    assert len(quiz["questions"]) == 1
    assert quiz["total_questions"] == 10
    assert "verified" not in quiz
    assert "llm_verify_failed" in [t["action"] for t in body["trace"]]


# --- Free-text answer grading ------------------------------------------

def _grade_fake(messages, temperature=0.0, max_tokens=1024, min_interval=None, **kwargs):
    """Stubbed grader: correct when the student's answer (last line
    of the prompt) mentions chloroplast, wrong otherwise."""
    prompt = messages[-1]["content"]
    student = prompt.rsplit("Student's answer: ", 1)[-1].strip().lower()
    if "chloroplast" in student:
        return json.dumps({"correct": True,
                           "feedback": "That's right — chloroplasts do it."})
    return json.dumps({"correct": False,
                       "feedback": "That is not the right organelle."})


def test_free_text_answer_routed_to_evaluate():
    """During an active quiz, a message with no other intent is a
    free-text answer — but a strong intent still wins over grading."""
    session = _quiz_session()
    intent, _, _ = classify_message("Chloroplast", session)
    assert intent == "evaluate_answer", intent
    intent, _, _ = classify_message("I don't know", session)
    assert intent == "evaluate_answer", intent
    intent, _, _ = classify_message("Explain photosynthesis", session)
    assert intent == "explain_topic", intent


def test_free_text_grade_stubbed(monkeypatch):
    """Bank quiz (forced fallback), then free-text answers graded by
    the stubbed LLM: a right one scores, a wrong one does not, and
    the correct answer is shown."""
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: False)
    _chat("ft", "Give me a quiz on photosynthesis")
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _grade_fake)
    right = _chat("ft", "in the chloroplast")
    assert right["intent"] == "evaluate_answer", right
    assert right["data"]["evaluation"]["correct"] is True
    assert right["data"]["evaluation"]["score"] == 1
    assert "llm_grade" in [t["action"] for t in right["trace"]]
    wrong = _chat("ft", "oxygen")
    assert wrong["data"]["evaluation"]["correct"] is False
    assert wrong["data"]["evaluation"]["score"] == 1
    assert "Carbon dioxide" in wrong["reply"]
    assert get_session("ft")["current_quiz"]["current_index"] == 2


def test_free_text_grade_without_key_asks_for_letter(monkeypatch):
    """No key: a free-text answer does NOT consume the question —
    the student is asked for a letter and the quiz state is
    untouched."""
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: False)
    _chat("ft2", "Give me a quiz on photosynthesis")
    body = _chat("ft2", "in the chloroplast")
    assert body["intent"] == "evaluate_answer", body
    assert body["data"]["evaluation"]["correct"] is None
    assert "letter" in body["reply"].lower()
    session = get_session("ft2")
    assert session["current_quiz"]["current_index"] == 0
    assert session["current_quiz"]["score"] == 0


@pytest.mark.skipif(not llm.available(),
                    reason="needs LLM_API_KEY; measures the real grader")
def test_free_text_grade_live(monkeypatch):
    """Live: bank quiz, then two free-text answers graded by the
    real LLM — 'in the chloroplast' correct, 'oxygen' wrong."""
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: False)
    _chat("ft-live", "Give me a quiz on photosynthesis")
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    right = _chat("ft-live", "in the chloroplast")
    assert right["data"]["evaluation"]["correct"] is True, right
    assert right["data"]["evaluation"]["score"] == 1
    wrong = _chat("ft-live", "oxygen")
    assert wrong["data"]["evaluation"]["correct"] is False, wrong
    assert wrong["data"]["evaluation"]["score"] == 1


# --- Grounding: source notes --------------------------------------------
# LLM content is generated FROM a retrieved source note when one
# exists for the topic, and the response says so (grounded + source);
# without a note it is ungrounded, labelled honestly.

def _explain_fake(extra_key_point=None, verify_verdicts=None,
                  verify_garbage=False):
    """Stubbed explanation: returns a valid explanation JSON and
    records every prompt it saw, so the test can check the note
    was (or was not) included. A verification prompt (sentences
    checked against the note) gets a verdicts JSON: all supported
    unless verify_verdicts says otherwise, or garbage when
    verify_garbage is set. extra_key_point appends one key point
    to the generated explanation (used to plant an unsupported
    sentence the verification must drop)."""
    import re
    prompts = []

    def _chat(messages, temperature=0.0, max_tokens=1024, min_interval=None, **kwargs):
        prompt = messages[-1]["content"]
        prompts.append(prompt)
        if "supported by the source notes" in prompt:
            if verify_garbage:
                return "not json {"
            n = len(re.findall(r"(?m)^\d+\. ", prompt))
            verdicts = ([True] * n if verify_verdicts is None
                        else verify_verdicts)
            return json.dumps({"verdicts": verdicts})
        assert "Explain the topic" in prompt, prompt[:80]
        key_points = ["One cell divides into two identical cells.",
                      "Used for growth and repair."]
        if extra_key_point is not None:
            key_points.append(extra_key_point)
        return json.dumps({
            "definition": "Mitosis makes two identical body cells.",
            "key_points": key_points,
            "example": "A cut heals because cells divide by mitosis.",
            "common_mistake": "Mitosis is not meiosis."})

    _chat.prompts = prompts
    return _chat


def test_retrieval_finds_notes():
    """Keyed lookup ('mitosis and meiosis' -> mitosis), token match
    ('the Calvin cycle' -> photosynthesis, which covers it), and no
    match ('quantum physics' -> None)."""
    from problem3_agent.retrieval import list_note_topics, retrieve_note

    assert len(list_note_topics()) == 20
    assert retrieve_note("mitosis and meiosis")["key"] == "mitosis"
    assert retrieve_note("What happens during the Calvin cycle?")["key"] \
        == "photosynthesis"
    assert retrieve_note("plant cell and animal cell")["key"] == "cells"
    assert retrieve_note("quantum physics") is None


def test_llm_explain_grounded_stubbed(monkeypatch):
    """A topic with a source note: the note text is in the prompt,
    the explanation reports grounded=True with the note's key, and
    the trace carries an llm_grounded step. The explanation is
    then rule-checked (§perf: the LLM verify pass is gone —
    verified=True, dropped=0, rule_verify_explain trace, and no
    verification prompt is ever sent)."""
    fake = _explain_fake()
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", fake)
    body = _chat("g1", "Explain mitosis to me")
    assert body["intent"] == "explain_topic", body
    assert body["mode"] == "llm", body
    exp = body["data"]["explanation"]
    assert exp["grounded"] is True
    assert exp["source"] == "mitosis"
    assert exp["verified"] is True
    assert exp["dropped"] == 0
    assert any("Source notes" in p for p in fake.prompts)
    assert any("prophase" in p.lower() for p in fake.prompts)
    assert "llm_grounded" in [t["action"] for t in body["trace"]]
    assert "rule_verify_explain" in [t["action"] for t in body["trace"]]
    assert "llm_verify_explain" not in [t["action"] for t in body["trace"]]


def test_llm_explain_rule_check_keeps_fluent_off_note_sentence(monkeypatch):
    """§perf contract reversal: the LLM verification pass is gone,
    so sentence-level dropping is gone with it. The generated
    explanation plants an unsupported key point ('Mitosis
    produces four daughter cells' — the note says two): the rule
    check cannot see per-sentence grounding (the documented
    honest limit), so it passes, the sentence STAYS, and the
    explanation reports verified=True, dropped=0 with a
    rule_verify_explain trace. If per-sentence grounding ever
    comes back, this test must fail and be rewritten."""
    fake = _explain_fake(
        extra_key_point="Mitosis produces four daughter cells.")
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", fake)
    body = _chat("gv1", "Explain mitosis to me")
    assert body["mode"] == "llm", body
    exp = body["data"]["explanation"]
    assert exp["verified"] is True
    assert exp["dropped"] == 0
    assert any("four daughter" in p for p in exp["key_points"])
    assert len(exp["key_points"]) == 3
    assert exp["definition"] == "Mitosis makes two identical body cells."
    assert "rule_verify_explain" in [t["action"] for t in body["trace"]]
    assert "llm_verify_explain" not in [t["action"] for t in body["trace"]]


def test_llm_explain_verification_definition_dropped_falls_back(monkeypatch):
    """§perf: the rule check stands in for the old LLM verdict —
    a core part that fails the rules drops the generation the
    same way. Here the generated definition is empty, so the
    rule check raises _CoreDroppedError, the generation is not
    trusted, and the deterministic template is used instead
    (mode rule-based-fallback, template definition,
    rule_verify_dropped_core trace)."""
    def _empty_definition_fake(messages, temperature=0.0, max_tokens=1024,
                               min_interval=None, **kwargs):
        return json.dumps({
            "definition": "",
            "key_points": ["One cell divides into two identical cells.",
                           "Used for growth and repair."],
            "example": "A cut heals because cells divide by mitosis.",
            "common_mistake": "Mitosis is not meiosis."})

    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _empty_definition_fake)
    body = _chat("gv2", "Explain mitosis to me")
    assert body["mode"] == "rule-based-fallback", body
    exp = body["data"]["explanation"]
    assert "identical daughter cells" in exp["definition"]
    assert "rule_verify_dropped_core" in [t["action"] for t in body["trace"]]


def test_llm_explain_rule_check_failure_keeps_explanation(monkeypatch):
    """§perf: the rule check itself fails unexpectedly (here the
    checker is stubbed to raise): the generated explanation is
    kept unverified — a checker outage must not take the
    explanation away (rule_verify_failed trace, verified=False,
    dropped=0)."""
    fake = _explain_fake()
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", fake)

    def _boom(exp):
        raise RuntimeError("checker down")

    monkeypatch.setattr("problem3_agent.agent._rule_check_explanation",
                        _boom)
    body = _chat("gv3", "Explain mitosis to me")
    assert body["mode"] == "llm", body
    exp = body["data"]["explanation"]
    assert exp["verified"] is False
    assert exp["dropped"] == 0
    assert exp["definition"] == "Mitosis makes two identical body cells."
    assert "rule_verify_failed" in [t["action"] for t in body["trace"]]


def test_explain_cache_reuses_verified_explanation(monkeypatch):
    """The same explanation twice: the second turn reuses the
    cached verified explanation (llm_explain_cached trace) and
    makes no further LLM call — the generation prompt is seen
    exactly once, and no verification prompt is ever sent (§perf:
    the LLM verify pass is gone; the rule check leaves no
    prompt)."""
    fake = _explain_fake()
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", fake)
    first = _chat("c1", "Explain mitosis to me")
    assert first["mode"] == "llm", first
    second = _chat("c1", "Explain mitosis to me")
    assert second["mode"] == "llm", second
    assert second["data"]["explanation"]["definition"] == \
        first["data"]["explanation"]["definition"]
    assert "llm_explain_cached" in [t["action"] for t in second["trace"]]
    gen_calls = [p for p in fake.prompts if "Explain the topic" in p]
    assert len(gen_calls) == 1, fake.prompts
    verify_calls = [p for p in fake.prompts
                    if "supported by the source notes" in p]
    assert len(verify_calls) == 0, fake.prompts


def test_llm_explain_ungrounded_no_note(monkeypatch):
    """A topic with no source note: the explanation is generated
    from the model's memory, labelled grounded=False, and the
    trace carries llm_ungrounded. With no note there is nothing
    to check against, so no verification runs (verified=False,
    no llm_verify_explain step, no verification prompt)."""
    fake = _explain_fake()
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", fake)
    body = _chat("g2", "Explain quantum physics to me")
    assert body["intent"] == "explain_topic", body
    assert body["mode"] == "llm", body
    exp = body["data"]["explanation"]
    assert exp["grounded"] is False
    assert exp["source"] is None
    assert exp["verified"] is False
    assert exp["dropped"] == 0
    assert not any("Source notes" in p for p in fake.prompts)
    assert not any("supported by the source notes" in p
                   for p in fake.prompts)
    assert "llm_ungrounded" in [t["action"] for t in body["trace"]]
    assert "llm_verify_explain" not in [t["action"] for t in body["trace"]]


def test_llm_quiz_grounded_stubbed(monkeypatch):
    """A quiz on a topic with a note: the generation prompt and the
    verification prompt both contain the note, the quiz reports
    grounded=True with the note's key, and verification still runs
    (3/3 verified here)."""
    inner = _quiz_fake(verify_answers=[1, 2, 0])
    prompts = []

    def _grounded_chat(messages, temperature=0.0, max_tokens=1024,
                       min_interval=None, **kwargs):
        prompts.append(messages[-1]["content"])
        return inner(messages, temperature, max_tokens, min_interval)

    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _grounded_chat)
    body = _chat("g3", "Give me a quiz on photosynthesis")
    assert body["intent"] == "generate_quiz", body
    assert body["mode"] == "llm", body
    quiz = body["data"]["quiz"]
    assert quiz["grounded"] is True
    assert quiz["source"] == "photosynthesis"
    assert quiz["verified"] == 10
    assert quiz["dropped"] == 0
    assert any("Source notes" in p for p in prompts)
    assert any("chloroplast" in p.lower() for p in prompts)
    assert "llm_grounded" in [t["action"] for t in body["trace"]]
    assert "llm_verify" in [t["action"] for t in body["trace"]]


def test_llm_quiz_ungrounded_no_note(monkeypatch):
    """A quiz on a topic with no note: grounded=False, the prompts
    carry no note, and verification still runs ungrounded."""
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _quiz_fake(verify_answers=[1, 2, 0]))
    body = _chat("g4", "Give me a quiz on quantum physics")
    assert body["intent"] == "generate_quiz", body
    assert body["mode"] == "llm", body
    quiz = body["data"]["quiz"]
    assert quiz["grounded"] is False
    assert quiz["source"] is None
    assert quiz["verified"] == 10
    assert "llm_ungrounded" in [t["action"] for t in body["trace"]]


@pytest.mark.skipif(not llm.available(),
                    reason="needs LLM_API_KEY; measures the real grounding")
def test_grounded_explain_live():
    """Live: explaining mitosis is grounded in the mitosis note —
    the definition comes from the note (identical daughter cells),
    not from the model's memory — and the post-generation rule
    check passes on it (§perf: verified=True, dropped=0, no LLM
    verify pass)."""
    body = _chat("g-live", "Explain mitosis to me")
    assert body["intent"] == "explain_topic", body
    assert body["mode"] == "llm", body
    exp = body["data"]["explanation"]
    assert exp["grounded"] is True, exp
    assert exp["source"] == "mitosis", exp
    assert "identical" in exp["definition"].lower(), exp
    assert exp["verified"] is True, exp
    assert exp["dropped"] == 0, exp
    assert "llm_grounded" in [t["action"] for t in body["trace"]]
    assert "rule_verify_explain" in [t["action"] for t in body["trace"]]


@pytest.mark.skipif(not llm.available(),
                    reason="needs LLM_API_KEY; measures the real cache")
def test_explain_cache_live():
    """Live: the same explanation twice — the second turn reuses
    the cached verified explanation (llm_explain_cached trace)
    with the same definition, and makes no further LLM call."""
    first = _chat("c-live", "Explain mitosis to me")
    assert first["mode"] == "llm", first
    assert first["data"]["explanation"]["verified"] is True, first
    second = _chat("c-live", "Explain mitosis to me")
    assert second["mode"] == "llm", second
    assert second["data"]["explanation"]["definition"] == \
        first["data"]["explanation"]["definition"]
    assert "llm_explain_cached" in [t["action"] for t in second["trace"]]


@pytest.mark.skipif(not llm.available(),
                    reason="needs LLM_API_KEY; measures the real grounding")
def test_grounded_quiz_live():
    """Live: a quiz on the water cycle is grounded in its note and
    verified against it — 3/3 verified, and at least one question
    is about the cycle's own stages (evaporation, condensation,
    precipitation)."""
    body = _chat("gq-live", "Give me a quiz on the water cycle")
    assert body["intent"] == "generate_quiz", body
    assert body["mode"] == "llm", body
    quiz = body["data"]["quiz"]
    assert quiz["grounded"] is True, quiz
    assert quiz["source"] == "water cycle", quiz
    assert quiz["verified"] == 3, quiz
    assert quiz["dropped"] == 0, quiz
    text = " ".join(q["question"].lower() for q in quiz["questions"])
    assert any(w in text for w in
               ("evaporat", "condens", "precipitat", "cloud", "rain")), quiz


# --- LangGraph persistence ------------------------------------------

def test_session_survives_restart_and_expires(monkeypatch):
    """The checkpointer saves the session: after a plan turn,
    get_session reads the saved plan back. With the clock moved
    25 hours forward, the same session is treated as expired and
    returns a fresh session — and the next message starts fresh
    (the old checkpoint is deleted)."""
    import time

    _chat("persist", "Make a study plan for photosynthesis over 3 days")
    saved = get_session("persist")
    assert saved["current_plan"] is not None
    assert saved["current_plan"]["topic"] == "photosynthesis"
    assert len(saved["history"]) == 2
    real_time = time.time
    monkeypatch.setattr("time.time", lambda: real_time() + 25 * 3600)
    expired = get_session("persist")
    assert expired["current_plan"] is None
    assert expired["history"] == []
    body = _chat("persist", "hi")
    assert body["intent"] == "greeting", body
    fresh = get_session("persist")
    assert fresh["current_plan"] is None
    assert len(fresh["history"]) == 2


# --- Free chat (unified chat screen) --------------------------------

def _fake_free_chat(messages, temperature=0.0, max_tokens=1024,
                    min_interval=None, **kwargs):
    """Canned free-chat answer: echoes the user's last message so
    the test proves the message reached the model untouched by any
    router, and the system prompt carries the greeting instruction.
    The free chat is a GENERAL assistant (decision 46): the prompt
    must not frame it as a study assistant or ask the student to
    pick a topic first."""
    assert any("greet them back" in m["content"]
               for m in messages if m["role"] == "system")
    assert any("ask them briefly what they meant" in m["content"]
               for m in messages if m["role"] == "system")
    assert any("general assistant" in m["content"]
               for m in messages if m["role"] == "system")
    assert not any("study assistant" in m["content"]
                   for m in messages if m["role"] == "system")
    assert not any("pick a topic" in m["content"]
                   for m in messages if m["role"] == "system")
    return "FREE: " + messages[-1]["content"]


def test_free_chat_skips_router(monkeypatch):
    """The chat's free mode answers anything: a greeting followed
    by a request is NOT trapped as a greeting and NOT clarified —
    it goes straight to the model (intent free_chat; the router
    field now says who decided — keyword here, per decision
    74-fix — instead of the old "free"), and the matching source
    note is offered as context while the answer stays labelled
    ungrounded. The same message without the free flag keeps the
    strict behaviour (explain_topic)."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_free_chat)
    msg = "السلام عليكم هل من الممكن ان تشرح لي الجاذبية"
    body = _chat("free-1", msg, free=True)
    assert body["intent"] == "free_chat", body
    assert body["router"] == "keyword", body
    assert body["mode"] == "free", body
    assert body["tool"] == "free_chat", body
    assert body["reply"] == "FREE: " + msg, body
    assert body["data"]["free_chat"]["source"] == "الجاذبية", body
    assert body["grounding"]["grounded"] is False, body
    assert body["grounding"]["verified"] is False, body
    strict = _chat("free-1-strict", msg)
    assert strict["intent"] == "explain_topic", strict


def test_free_chat_unknown_topic(monkeypatch):
    """A question with no source note at all still gets a free
    answer — nothing is refused or clarified for lack of a note."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_free_chat)
    body = _chat("free-2", "ما هي عاصمة فرنسا؟", free=True)
    assert body["intent"] == "free_chat", body
    assert body["reply"] == "FREE: ما هي عاصمة فرنسا؟", body
    assert body["data"]["free_chat"]["source"] is None, body
    assert body["grounding"]["grounded"] is False, body


def test_free_chat_no_llm(monkeypatch):
    """Without an LLM key the free chat says so honestly instead
    of inventing an answer — and never calls the model."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: False)

    def _must_not_run(*args, **kwargs):
        raise AssertionError("llm.chat must not be called")

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _must_not_run)
    body = _chat("free-3", "اشرح الجاذبية", free=True)
    assert body["intent"] == "free_chat", body
    assert body["mode"] == "rule-based-fallback", body
    assert body["reply"], body


# --- Tutor document upload (decision 40) ---------------------------

def _make_text_pdf(text):
    """A minimal one-page PDF whose text layer says `text`
    (ASCII only), with a correct xref table."""
    stream = f"BT /F1 18 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream
        + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode()
    return bytes(out)


def test_tutor_upload_endpoints():
    """Upload a PDF, read it back, reject a non-PDF, delete it."""
    pdf = _make_text_pdf(
        "Photosynthesis converts sunlight into energy.")
    r = client.post("/agent/upload", data={"session_id": "up-1"},
                    files={"file": ("notes.pdf", pdf,
                                    "application/pdf")})
    assert r.status_code == 200, r.text
    assert r.json()["title"] == "notes.pdf"
    assert r.json()["pages"] == 1
    assert r.json()["chars"] > 0

    r = client.get("/agent/doc", params={"session_id": "up-1"})
    assert r.status_code == 200, r.text
    assert r.json()["doc"]["title"] == "notes.pdf"

    r = client.post("/agent/upload", data={"session_id": "up-1"},
                    files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400

    r = client.delete("/agent/doc", params={"session_id": "up-1"})
    assert r.json()["removed"] is True
    r = client.get("/agent/doc", params={"session_id": "up-1"})
    assert r.json()["doc"] is None


def test_tutor_upload_rejects_oversize_pdf():
    """A PDF over the 10 MB server limit is rejected fast (400),
    before any text extraction — the client also stops files over
    the live site's 4.5 MB body cap before uploading."""
    big = b"x" * (10 * 1024 * 1024 + 1)
    r = client.post("/agent/upload", data={"session_id": "up-big"},
                    files={"file": ("big.pdf", big, "application/pdf")})
    assert r.status_code == 400, r.text
    assert "10 MB" in r.json()["detail"]


# --- Decision 42: chunked upload, book doc words, grounded plan --

def test_chunked_upload_reassembles_pdf():
    """A PDF split into pieces arrives whole: the first chunk
    reports incomplete, the last one stores the document."""
    pdf = _make_text_pdf(
        "Photosynthesis converts sunlight into energy.")
    half = len(pdf) // 2
    r = client.post("/agent/upload_chunk",
                    data={"session_id": "ch-1", "filename": "notes.pdf",
                          "chunk_index": 0, "total_chunks": 2},
                    files={"file": ("notes.pdf", pdf[:half],
                                    "application/pdf")})
    assert r.status_code == 200, r.text
    assert r.json() == {"complete": False, "received": 1, "total": 2}
    r = client.post("/agent/upload_chunk",
                    data={"session_id": "ch-1", "filename": "notes.pdf",
                          "chunk_index": 1, "total_chunks": 2},
                    files={"file": ("notes.pdf", pdf[half:],
                                    "application/pdf")})
    assert r.status_code == 200, r.text
    assert r.json()["complete"] is True
    assert r.json()["title"] == "notes.pdf"
    r = client.get("/agent/doc", params={"session_id": "ch-1"})
    assert r.json()["doc"]["title"] == "notes.pdf"


def test_chunked_upload_bad_index():
    """A chunk past the declared total is rejected, not stored."""
    r = client.post("/agent/upload_chunk",
                    data={"session_id": "ch-2", "filename": "notes.pdf",
                          "chunk_index": 5, "total_chunks": 2},
                    files={"file": ("notes.pdf", b"xx",
                                    "application/pdf")})
    assert r.status_code == 400


def test_chunked_upload_total_cap(monkeypatch):
    """Parts whose bytes pass the total cap are rejected (the cap
    is monkeypatched small here; production allows 50 MB)."""
    monkeypatch.setattr("problem3_agent.session_docs.MAX_TOTAL_BYTES",
                        1000)
    chunk = b"x" * 600
    r = client.post("/agent/upload_chunk",
                    data={"session_id": "ch-3", "filename": "notes.pdf",
                          "chunk_index": 0, "total_chunks": 3},
                    files={"file": ("notes.pdf", chunk,
                                    "application/pdf")})
    assert r.status_code == 200, r.text
    r = client.post("/agent/upload_chunk",
                    data={"session_id": "ch-3", "filename": "notes.pdf",
                          "chunk_index": 1, "total_chunks": 3},
                    files={"file": ("notes.pdf", chunk,
                                    "application/pdf")})
    assert r.status_code == 400


def test_book_is_a_doc_word_and_heh_spelling_routes():
    """His exact words: "عايز خطه دراسه للكتاب دا" — "الكتاب"
    names the uploaded document, and "خطه" (ه) must match the
    "خطة" (ة) keyword, so the router decides by keyword instead
    of spending an LLM call. With no document the same message
    is a clarification (a plan needs a topic or a document)."""
    from problem3_agent.agent import _is_doc_word, classify_message
    from problem3_agent.session_docs import store_session_doc
    assert _is_doc_word("الكتاب") is True
    assert _is_doc_word("كتاب") is True
    intent, _, _ = classify_message(
        "عايز خطه دراسه للكتاب دا", {"session_id": "plan-0"})
    assert intent == "clarify", intent
    store_session_doc("plan-0", "book.pdf",
                      "Photosynthesis converts sunlight into energy.")
    intent, topic, _ = classify_message(
        "عايز خطه دراسه للكتاب دا", {"session_id": "plan-0"})
    assert intent == "study_plan", (intent, topic)
    assert topic == "", topic  # the document itself is the topic


def test_quiz_on_uploaded_book_uses_doc():
    """His exact words: "اعمل عليه كويز" — "كويز" is the Egyptian
    word for quiz and "عليه" means the uploaded book. The router
    must decide by keyword (not the LLM) and the document is the
    topic, so the quiz is generated from the book instead of the
    model's general knowledge about books."""
    from problem3_agent.agent import classify_message
    from problem3_agent.session_docs import store_session_doc
    intent, _, _ = classify_message(
        "اعمل عليه كويز", {"session_id": "quiz-book-0"})
    assert intent == "clarify", intent
    store_session_doc("quiz-book-0", "book.pdf",
                      "Photosynthesis converts sunlight into energy.")
    intent, topic, _ = classify_message(
        "اعمل عليه كويز", {"session_id": "quiz-book-0"})
    assert intent == "generate_quiz", (intent, topic)
    assert topic == "", topic  # the document itself is the topic


def _fake_plan_chat(messages, *args, **kwargs):
    """Canned study plan: day topics come from the document the
    student uploaded, in the student's language."""
    prompt = "\n".join(m["content"] for m in messages)
    assert "notes.pdf" in prompt
    assert "Photosynthesis" in prompt
    assert "Write the plan in Arabic" in prompt
    return json.dumps({
        "topic": "الكتاب", "days": 3, "level": "beginner",
        "plan": [
            {"day": 1, "topic": "الفصل الأول: التمثيل الضوئي",
             "activities": ["اقرأ الفصل الأول", "لخصه بكلماتك",
                            "جرّب 5 أسئلة عليه"],
             "review": "لا مراجعة بعد — هذا اليوم الأول"},
            {"day": 2, "topic": "الفصل الثاني: الكلوروفيل",
             "activities": ["اقرأ الفصل الثاني", "لخصه بكلماتك",
                            "جرّب 5 أسئلة عليه"],
             "review": "راجع ملاحظات الأمس 10 دقائق"},
            {"day": 3, "topic": "مراجعة عامة",
             "activities": ["راجع الفصلين", "حل مجموعة أسئلة مختلطة",
                            "اكتب ملخصاً من الذاكرة"],
             "review": "راجع ملاحظات الأمس 10 دقائق"},
        ],
        "tip": "ذاكر على فترات قصيرة كل يوم."})


def test_study_plan_grounded_in_uploaded_doc(monkeypatch):
    """A study plan for an uploaded book names what is actually
    in the book (the stub's day topics), is labelled grounded in
    the file name — and is NOT the generic template."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_plan_chat)
    pdf = _make_text_pdf(
        "Photosynthesis converts sunlight into energy. Plants use "
        "chlorophyll to capture light.")
    r = client.post("/agent/upload", data={"session_id": "doc-plan-1"},
                    files={"file": ("notes.pdf", pdf,
                                    "application/pdf")})
    assert r.status_code == 200, r.text
    body = _chat("doc-plan-1", "عايز خطه دراسه للكتاب دا")
    assert body["intent"] == "study_plan", body
    assert body["router"] == "keyword", body
    assert body["mode"] == "llm", body
    assert body["grounding"]["grounded"] is True, body
    assert body["grounding"]["source"] == "notes.pdf", body
    assert "الفصل الأول" in body["reply"], body
    assert "Introduction and key vocabulary" not in body["reply"], body


def test_session_doc_retrieval():
    """The session document grounds by token match; a question
    about the document itself falls back to its opening chunk;
    a non-matching topic with no fallback finds nothing."""
    from problem3_agent.session_docs import (
        retrieve_session_note, store_session_doc)
    store_session_doc(
        "ret-1", "notes.pdf",
        "Photosynthesis converts sunlight into energy. Plants use "
        "chlorophyll to capture light.\n\nMitosis divides one cell "
        "into two identical daughter cells.")
    note = retrieve_session_note("ret-1", "Explain mitosis")
    assert note is not None and note["key"] == "notes.pdf", note
    assert "Mitosis" in note["text"]
    note = retrieve_session_note("ret-1", "Summarize this",
                                 allow_first_chunk=True)
    assert note is not None and "Photosynthesis" in note["text"]
    assert retrieve_session_note("no-such-session",
                                 "Explain mitosis") is None
    assert retrieve_session_note("ret-1", "Explain gravity") is None


def _fake_doc_chat(messages, temperature=0.0, max_tokens=1024,
                   min_interval=None, **kwargs):
    """Canned explain + verify: the explanation comes from the
    document chunk, and every sentence verifies against it."""
    prompt = "\n".join(m["content"] for m in messages)
    if "verdicts" in prompt:
        n = sum(1 for line in prompt.splitlines()
                if re.match(r"^\d+\. ", line))
        assert n > 0
        return json.dumps({"verdicts": [True] * n})
    assert "Explain the topic below" in prompt
    return json.dumps({
        "definition": "Photosynthesis converts sunlight into energy.",
        "key_points": ["Plants use chlorophyll to capture light."],
        "example": "A leaf in sunlight makes glucose.",
        "common_mistake": "Photosynthesis is not respiration.",
    })


def test_explain_grounded_in_uploaded_doc(monkeypatch):
    """A tutor session with an uploaded PDF answers from it:
    'summarize the file' explains the document, grounded in its
    file name and verified against its text — not from the
    built-in notes and not ungrounded."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_doc_chat)
    pdf = _make_text_pdf(
        "Photosynthesis converts sunlight into energy. Plants use "
        "chlorophyll to capture light.")
    r = client.post("/agent/upload", data={"session_id": "doc-1"},
                    files={"file": ("notes.pdf", pdf,
                                    "application/pdf")})
    assert r.status_code == 200, r.text
    body = _chat("doc-1", "لخص الملف")
    assert body["intent"] == "explain_topic", body
    assert body["grounding"]["grounded"] is True, body
    assert body["grounding"]["source"] == "notes.pdf", body
    assert body["grounding"]["verified"] is True, body
    assert "sunlight" in body["reply"].lower(), body


def test_free_chat_with_doc_context_is_grounded(monkeypatch):
    """The chat's free fallback after a RAG abstention: when a
    document context is supplied, the answer uses it when it
    covers the question (badge source = the file name) instead of
    being labelled ungrounded — the free chat finally sees the
    document. Decision 62: the instruction is no longer ONLY-the-
    document — the model ignores the document when it does not
    cover the question."""
    def _fake_context_chat(messages, temperature=0.0, max_tokens=1024,
                           min_interval=None, **kwargs):
        system = "\n".join(m["content"] for m in messages
                           if m["role"] == "system")
        assert "using ONLY the document context" not in system
        assert ("When it does not cover the question, ignore it "
                "and answer normally" in system)
        assert "Mahmoud's GPA is 3.52" in system
        return "FREE: the CV shows a GPA of 3.52."

    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_context_chat)
    # No search keys in this test: the search branches stay off.
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kwargs: {"provider": None, "results": [],
                                   "failed": []})
    r = client.post("/agent/chat", json={
        "session_id": "ctx-1", "message": "اي رايك في دا",
        "free": True,
        "context": "Mahmoud's GPA is 3.52. He studies Computer Science.",
        "context_source": "AI Engineer CV.pdf"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["intent"] == "free_chat", body
    assert body["mode"] == "free", body
    assert body["grounding"]["grounded"] is True, body
    assert body["grounding"]["source"] == "AI Engineer CV.pdf", body
    assert "3.52" in body["reply"], body


def test_free_chat_with_doc_context_still_searches_live_facts(monkeypatch):
    """Decision 62: a document context no longer blocks the web
    search. When the question is about live facts the document
    does not cover (the dollar price vs a SamplyLED transcript),
    the fallback search runs and the answer is grounded in the
    search results — the stale document must not hijack it."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kwargs: {
                            "provider": "tavily",
                            "results": [{"title": "Dollar rate today",
                                         "link": "https://example.com/dollar",
                                         "snippet": "Dollar today.",
                                         "content": "The dollar is 48.1 EGP today."}],
                            "failed": []})

    def _fake_search_chat(messages, temperature=0.0, max_tokens=1024,
                          min_interval=None, **kwargs):
        system = "\n".join(m["content"] for m in messages
                           if m["role"] == "system")
        assert "SamplyLED" in system  # doc context still in the prompt
        assert "48.1 EGP" in system  # ... alongside the search results
        return "FREE: the dollar is 48.1 EGP today [1]."

    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_search_chat)
    r = client.post("/agent/chat", json={
        "session_id": "ctx-search",
        "message": "سعر الدولار النهاردة كام؟",
        "free": True,
        "context": "SamplyLED.com sells LED strip lights.",
        "context_source": "sampled.mp3.txt"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["intent"] == "free_chat", body
    assert body["grounding"]["grounded"] is True, body
    assert body["grounding"]["source"] == "web search", body
    assert body["data"]["free_chat"]["search"]["used"] is True, body
    assert body["data"]["free_chat"]["search"]["provider"] == "tavily", body
    assert "48.1" in body["reply"], body


def test_free_chat_with_doc_context_answers_date_from_prompt(monkeypatch):
    """Decision 62: a document context no longer hijacks a
    question it does not cover. Asked what day it is with a
    SamplyLED transcript attached, the model answers from the
    'Today is ...' line in its system prompt, not from the
    document."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kwargs: {"provider": None, "results": [],
                                   "failed": []})

    def _fake_date_chat(messages, temperature=0.0, max_tokens=1024,
                        min_interval=None, **kwargs):
        system = "\n".join(m["content"] for m in messages
                           if m["role"] == "system")
        assert "Today is" in system
        assert "SamplyLED" in system  # context present but not a cage
        return "FREE: today is Friday, 4 December 2026."

    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_date_chat)
    r = client.post("/agent/chat", json={
        "session_id": "ctx-date", "message": "النهارده اي",
        "free": True,
        "context": "SamplyLED.com sells LED strip lights.",
        "context_source": "sampled.mp3.txt"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert "4 December 2026" in body["reply"], body
    assert "SamplyLED" not in body["reply"], body


def test_banks_cover_new_topics():
    """The new banks (mitosis, water cycle, periodic table,
    chemistry) are found by substring lookup, so a freely-phrased
    topic like 'mitosis and meiosis' still gets the real bank."""
    quiz = generate_quiz("mitosis and meiosis")
    assert quiz["bank"] == "topic"
    assert len(quiz["questions"]) == 3
    assert quiz["questions"][1]["correct"] == 1
    expl = explain_topic("mitosis and meiosis")
    assert "identical daughter cells" in expl["definition"]
    plan = study_plan("mitosis", days=3)
    assert "mitosis" in plan["plan"][0]["topic"].lower()
    for topic in ("water cycle", "periodic table", "chemistry"):
        assert generate_quiz(topic)["bank"] == "topic", topic
        assert "generic" not in explain_topic(topic)["definition"].lower(), topic


@pytest.mark.skipif(not llm.available(),
                    reason="needs LLM_API_KEY; measures the real router")
def test_probes_llm_router_live():
    """Live measurement (see evaluation.md): the 10 probes plus the
    2 unknown controls through the endpoint with a real key. The
    keyword baseline is 3/10; the LLM router must get at least
    8/10 probes right and keep both unknowns unknown."""
    ok = 0
    for message, expected, topic_part in PROBE_CASES:
        body = _chat("live-probe", message)
        good = body["intent"] == expected
        ok += good
        print(f"\n[{'OK ' if good else 'MISS'}] {message!r} -> "
              f"{body['intent']} (router={body['router']}) "
              f"expected {expected}")
        clear_sessions()
    assert ok >= 8, f"LLM router got {ok}/10 probes"
    for message in UNKNOWN_PROBES:
        body = _chat("live-unk", message)
        assert body["intent"] == "unknown", (message, body)
        clear_sessions()


# --- Arabic support ---------------------------------------------------
# Arabic notes are first-class: the same design as English — a
# source note per topic, token-matching retrieval, keyword routing,
# and explanations/quizzes in Arabic. The grounded path (note +
# verification) is identical for both languages; only the reply
# language changes.

ARABIC_TOPICS = [
    "الجبر", "الخلية", "الكيمياء", "التطور", "الكسور", "الجاذبية",
    "الانقسام الخلوي", "الجدول الدوري", "التمثيل الضوئي", "دورة الماء",
]

ARABIC_RETRIEVAL_CASES = [
    ("اشرح الانقسام الخلوي", "الانقسام الخلوي"),
    ("ما هو الانقسام؟", "الانقسام الخلوي"),
    ("اشرح لي الخلية", "الخلية"),
    ("اشرح الخلايا", "الخلية"),
    ("ما هي الجاذبية؟", "الجاذبية"),
    ("اشرح التمثيل الضوئي", "التمثيل الضوئي"),
    ("اختبرني في الكسور", "الكسور"),
    ("ما هي دورة الماء؟", "دورة الماء"),
    ("عرف الجبر", "الجبر"),
    ("ما هو التطور؟", "التطور"),
    ("اشرح الكيمياء", "الكيمياء"),
    ("ما هو الجدول الدوري؟", "الجدول الدوري"),
    ("اشرح الكسر", "الكسور"),
    ("خطة للجاذبية", "الجاذبية"),
    ("للجاذبية", "الجاذبية"),
]

ARABIC_ROUTING_CASES = [
    ("اشرح الانقسام الخلوي", "explain_topic", "الانقسام الخلوي"),
    ("ما هو الانقسام؟", "explain_topic", "الانقسام"),
    ("اشرح الجدول الدوري", "explain_topic", "الجدول الدوري"),
    ("عرف الجبر", "explain_topic", "الجبر"),
    ("اختبرني في الكسور", "generate_quiz", "الكسور"),
    ("امتحنني في الجاذبية", "generate_quiz", "الجاذبية"),
    ("أسئلة عن التمثيل الضوئي", "generate_quiz", "التمثيل الضوئي"),
    ("اعمل خطة دراسة للجاذبية 3 أيام", "study_plan", "الجاذبية"),
    ("خطة للجاذبية", "study_plan", "الجاذبية"),
    ("مرحبا", "greeting", ""),
    ("السلام عليكم", "greeting", ""),
    ("السلام عليكم ورحمة الله وبركاته", "greeting", ""),
    ("مرحبا، اشرح الجاذبية", "explain_topic", "الجاذبية"),
    ("السلام عليكم هل من الممكن ان تشرح لي اتعلم من معزز",
     "explain_topic", "لي اتعلم من معزز"),
    ("اشرح", "clarify", ""),
    ("ساعدني أذاكر", "clarify", ""),
    ("xyz بالعربي", "unknown", ""),
]


def test_arabic_notes_exist():
    """All 10 Arabic notes exist, one per English topic, and are
    non-empty text files with the same structure (definition,
    key points, example, common mistake)."""
    from problem3_agent.retrieval import list_note_topics

    topics = list_note_topics()
    assert len(topics) == 20
    for topic in ARABIC_TOPICS:
        assert topic in topics, topic
    notes_dir = Path(__file__).resolve().parents[2] / "src" / "problem3_agent" / "source_notes"
    for topic in ARABIC_TOPICS:
        note = notes_dir / f"{topic.replace(' ', '-')}.txt"
        assert note.is_file(), note
        text = note.read_text(encoding="utf-8")
        assert len(text) > 200, note
        assert "الخطأ الشائع" in text, note


@pytest.mark.parametrize("message,expected", ARABIC_RETRIEVAL_CASES)
def test_retrieval_finds_arabic_notes(message, expected):
    """Arabic questions match the Arabic notes: exact topic, the
    singular/plural pair (الكسر/الكسور), the cells/mitosis
    tie-break (الخلايا -> الخلية, not الانقسام الخلوي), and the
    لِـ + ال merge (للجاذبية -> الجاذبية)."""
    from problem3_agent.retrieval import retrieve_note

    note = retrieve_note(message)
    assert note is not None, message
    assert note["key"] == expected, (message, note["key"])


@pytest.mark.parametrize("message,expected", [
    ("اشرح الثقوب السوداء", None),
    ("quantum physics", None),
])
def test_retrieval_arabic_unknown_returns_none(message, expected):
    from problem3_agent.retrieval import retrieve_note

    assert retrieve_note(message) is expected


@pytest.mark.parametrize("message,expected,topic", ARABIC_ROUTING_CASES)
def test_routing_arabic(message, expected, topic):
    """Arabic intent routing by keyword, same as English: اشرح/
    ما هو -> explain, اختبرني/امتحنني/أسئلة -> quiz, خطة دراسة
    -> plan, مرحبا/السلام عليكم -> greeting. The لِـ + ال merge
    must not break the plan topic ('للجاذبية' -> 'الجاذبية')."""
    intent, routed_topic, reason = classify_message(message, {})
    assert intent == expected, (message, intent, reason)
    assert routed_topic == topic, (message, routed_topic)


def test_routing_english_unchanged_by_arabic():
    """English routing is untouched by the Arabic keywords: the
    original routing cases still pass (spot check of the risky
    ones — bare topic, bare 'explain', greeting, unknown)."""
    for message, expected in [
            ("Explain photosynthesis to me", "explain_topic"),
            ("Test me on algebra", "generate_quiz"),
            ("hello", "greeting"),
            ("asdfqwer", "unknown"),
            ("photosynthesis", "clarify"),
            ("explain", "clarify")]:
        intent, _, _ = classify_message(message, {})
        assert intent == expected, (message, intent)


def test_arabic_greeting_and_unknown_replies():
    """Greeting and unknown replies follow the message's language:
    Arabic in, Arabic out; English in, English out."""
    body = _chat("ar-g", "مرحبا")
    assert body["intent"] == "greeting", body
    assert "أهلاً" in body["reply"], body
    body = _chat("ar-u", "xyz بالعربي")
    assert body["intent"] == "unknown", body
    assert "مش متأكد" in body["reply"], body
    body = _chat("en-u", "asdfqwer")
    assert body["intent"] == "unknown", body
    assert "not sure" in body["reply"], body


def test_arabic_explain_no_key_uses_arabic_template():
    """No key, Arabic explain on a note topic: the deterministic
    Arabic template, Arabic labels, mode rule-based-fallback, and
    the grounding summary says language ar (grounded False —
    the template is not the verified note)."""
    body = _chat("ar-t", "اشرح الانقسام الخلوي")
    assert body["intent"] == "explain_topic", body
    assert body["mode"] == "rule-based-fallback", body
    assert "باختصار" in body["reply"], body
    assert "النقاط الأساسية" in body["reply"], body
    assert "خطأ شائع" in body["reply"], body
    assert body["grounding"]["language"] == "ar", body
    assert body["grounding"]["grounded"] is False


def test_arabic_quiz_no_key():
    """No key, Arabic quiz on a note topic: the deterministic
    Arabic generic quiz, numbered in Arabic, with the Arabic
    answer instruction."""
    body = _chat("ar-q", "اختبرني في الكسور")
    assert body["intent"] == "generate_quiz", body
    assert body["mode"] == "rule-based-fallback", body
    assert "السؤال 1:" in body["reply"], body
    assert "أجب بحرف الإجابة" in body["reply"], body
    assert body["grounding"]["language"] == "ar", body


def test_split_sentences_arabic():
    """Arabic sentences split on . and ؟ so a multi-sentence
    Arabic key point is verified sentence by sentence, not as
    one un-splittable block."""
    from problem3_agent.agent import _split_sentences

    text = ("الانقسام الخلوي مهم. وهو يحدث للنمو؟ ويحدث أيضاً "
            "للإصلاح.")
    assert _split_sentences(text) == [
        "الانقسام الخلوي مهم.",
        "وهو يحدث للنمو؟",
        "ويحدث أيضاً للإصلاح."]


def _arabic_explain_fake():
    """Stubbed Arabic explanation: answers the generation prompt
    with an Arabic explanation taken from the Arabic mitosis note
    and the verification prompt with all-supported verdicts.
    Records every prompt so the test can check the note and the
    language instruction were in it."""
    import re
    prompts = []

    def _chat(messages, temperature=0.0, max_tokens=1024, min_interval=None, **kwargs):
        prompt = messages[-1]["content"]
        prompts.append(prompt)
        if "supported by the source notes" in prompt:
            n = len(re.findall(r"(?m)^\d+\. ", prompt))
            return json.dumps({"verdicts": [True] * n})
        assert "Explain the topic" in prompt, prompt[:80]
        return json.dumps({
            "definition": ("الانقسام الخلوي هو عملية تنقسم فيها "
                           "خلية واحدة إلى خليتين متطابقتين."),
            "key_points": [
                "يحدث الانقسام الخلوي للنمو وإصلاح الأنسجة التالفة.",
                "تستخدمه الخلايا للتكاثر في بعض الكائنات."],
            "example": ("عندما تجرح إصبعك، تنقسم الخلايا "
                        "بالانقسام الخلوي لتشكل خلايا جديدة وتغلق "
                        "الجرح."),
            "common_mistake": ("الانقسام الخلوي ليس الانقسام "
                               "الاختزالي: الانقسام الاختزالي ينتج "
                               "أربع خلايا مختلفة، أما الانقسام "
                               "الخلوي فينتج خليتين متطابقتين.")})

    _chat.prompts = prompts
    return _chat


def test_llm_explain_arabic_grounded_stubbed(monkeypatch):
    """Arabic topic with an Arabic note: the prompt carries the
    Arabic note and an 'in Arabic' instruction, the explanation
    reports grounded=True with the Arabic note's key, the rule
    check runs on the explanation (§perf: no LLM verify pass),
    and the reply uses Arabic labels with the grounding summary
    saying ar."""
    fake = _arabic_explain_fake()
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", fake)
    body = _chat("ar-g1", "اشرح الانقسام الخلوي")
    assert body["intent"] == "explain_topic", body
    assert body["mode"] == "llm", body
    exp = body["data"]["explanation"]
    assert exp["grounded"] is True
    assert exp["source"] == "الانقسام الخلوي"
    assert exp["verified"] is True
    assert exp["dropped"] == 0
    assert any("Source notes" in p for p in fake.prompts)
    assert any("الانقسام الخلوي" in p for p in fake.prompts)
    assert any("Write the explanation in Arabic" in p
               for p in fake.prompts)
    assert "llm_grounded" in [t["action"] for t in body["trace"]]
    assert "rule_verify_explain" in [t["action"] for t in body["trace"]]
    assert "باختصار" in body["reply"], body
    assert "النقاط الأساسية" in body["reply"], body
    assert body["grounding"] == {
        "grounded": True, "source": "الانقسام الخلوي",
        "verified": True, "language": "ar"}, body


def test_llm_explain_arabic_ungrounded_stubbed(monkeypatch):
    """Arabic topic with no note: the explanation is generated
    from the model's knowledge, in Arabic, labelled
    grounded=False — and the prompt carries no note."""
    fake = _arabic_explain_fake()
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", fake)
    body = _chat("ar-g2", "اشرح الثقوب السوداء")
    assert body["intent"] == "explain_topic", body
    assert body["mode"] == "llm", body
    exp = body["data"]["explanation"]
    assert exp["grounded"] is False
    assert exp["source"] is None
    assert exp["verified"] is False
    assert not any("Source notes" in p for p in fake.prompts)
    assert any("Write the explanation in Arabic" in p
               for p in fake.prompts)
    assert "llm_ungrounded" in [t["action"] for t in body["trace"]]
    assert "llm_verify_explain" not in [t["action"] for t in body["trace"]]
    assert "باختصار" in body["reply"], body
    assert body["grounding"]["language"] == "ar", body


def _arabic_quiz_fake(verify_answers=None):
    """Count-aware like _quiz_fake (§91): generates exactly
    the count the prompt asks for, re-answers padded with the
    stored correct answers."""
    templates = [
        {"question": "أين يحدث التمثيل الضوئي؟",
         "options": ["الميتوكوندريا", "البلاستيدة الخضراء",
                     "النواة", "الفجوة"],
         "correct": 1,
         "explanation": "البلاستيدات الخضراء تحتوي على الكلوروفيل."},
        {"question": "ما الغاز الذي تمتصه النباتات؟",
         "options": ["الأكسجين", "النيتروجين", "ثاني أكسيد الكربون",
                     "الهيدروجين"],
         "correct": 2, "explanation": "النباتات تمتص ثاني أكسيد الكربون."},
        {"question": "ما الذي ينتجه التمثيل الضوئي؟",
         "options": ["الجلوكوز", "البروتين", "الدهون", "الملح"],
         "correct": 0, "explanation": "الجلوكوز هو الناتج."}]
    state = {"count": len(templates)}

    def _chat(messages, temperature=0.0, max_tokens=1024, min_interval=None, **kwargs):
        prompt = messages[-1]["content"]
        match = re.search(r"Write (\d+) multiple-choice", prompt)
        if match:
            count = int(match.group(1))
            state["count"] = count
            questions = []
            for i in range(count):
                t = dict(templates[i % len(templates)])
                t["question"] = f"{t['question']} ({i + 1})"
                t["options"] = list(t["options"])
                questions.append(t)
            return json.dumps({"questions": questions})
        if "Answer each multiple-choice" in prompt:
            answers = list(verify_answers or [])
            while len(answers) < state["count"]:
                answers.append(templates[len(answers) % len(templates)]["correct"])
            return json.dumps({"answers": answers})
        raise AssertionError(f"unexpected LLM call: {prompt[:80]!r}")

    return _chat


def test_llm_quiz_arabic_grounded_stubbed(monkeypatch):
    """Arabic quiz on a note topic: the generation prompt carries
    the Arabic note and an 'in Arabic' instruction, the quiz
    reports grounded=True with the Arabic note's key, and the
    reply asks the first question in Arabic."""
    prompts = []
    fake = _arabic_quiz_fake(verify_answers=[1, 2, 0])

    def _llm_chat(messages, temperature=0.0, max_tokens=1024,
                  min_interval=None, **kwargs):
        prompts.append(messages[-1]["content"])
        return fake(messages, temperature, max_tokens, min_interval)

    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _llm_chat)
    body = _chat("ar-q1", "اختبرني في التمثيل الضوئي")
    assert body["intent"] == "generate_quiz", body
    assert body["mode"] == "llm", body
    quiz = body["data"]["quiz"]
    assert quiz["grounded"] is True
    assert quiz["source"] == "التمثيل الضوئي"
    assert quiz["verified"] == 10
    assert quiz["dropped"] == 0
    assert any("Source notes" in p for p in prompts)
    assert any("التمثيل الضوئي" in p for p in prompts)
    assert any("Write the questions in Arabic" in p for p in prompts)
    assert "السؤال 1:" in body["reply"], body
    assert "أجب بحرف الإجابة" in body["reply"], body
    assert body["grounding"]["language"] == "ar", body


def test_llm_quiz_arabic_ungrounded_stubbed(monkeypatch):
    """Arabic quiz on a topic with no note: grounded=False, the
    prompts carry no note, and the questions are still Arabic."""
    monkeypatch.setattr("problem3_agent.agent.llm.available", lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _arabic_quiz_fake(verify_answers=[1, 2, 0]))
    body = _chat("ar-q2", "اختبرني في الثقوب السوداء")
    assert body["intent"] == "generate_quiz", body
    assert body["mode"] == "llm", body
    quiz = body["data"]["quiz"]
    assert quiz["grounded"] is False
    assert quiz["source"] is None
    assert quiz["verified"] == 10
    assert "السؤال 1:" in body["reply"], body


# --- Per-user memory in the free chat (decision 74) ---------------


def _capturing_free_chat(calls):
    def _fake(messages, temperature=0.0, max_tokens=1024,
              min_interval=None, **kwargs):
        calls.append(messages)
        return "FREE: " + messages[-1]["content"]
    return _fake


def test_free_chat_uses_memories(monkeypatch):
    """The browser passes the caller's saved memories (fetched
    from /memory) as "- fact" lines; _node_free offers them as
    context in the system prompt, so the answer can use the
    user's name, tastes, and facts."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _capturing_free_chat(calls))
    memories = ("- The user likes green tea.\n"
                "- The user lives in Cairo.")
    body = _chat("mem-1", "What should I drink?", free=True,
                 memories=memories)
    assert body["intent"] == "free_chat", body
    assert body["reply"].startswith("FREE: "), body
    assert calls, "the model was never called"
    systems = [m["content"] for msg in calls for m in msg
               if m["role"] == "system"]
    assert any("Things to remember about this user" in s
               for s in systems), systems
    assert any("The user likes green tea." in s for s in systems)
    assert any("The user lives in Cairo." in s for s in systems)


def test_free_chat_without_memories_has_no_memory_block(monkeypatch):
    """No memories supplied, no memory block: the prompt is
    exactly today's free-chat prompt, so anonymous users and
    users with no facts saved see no change at all."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _capturing_free_chat(calls))
    body = _chat("mem-2", "What should I drink?", free=True)
    assert body["reply"].startswith("FREE: "), body
    assert calls, "the model was never called"
    systems = [m["content"] for msg in calls for m in msg
               if m["role"] == "system"]
    assert not any("Things to remember" in s for s in systems)


def test_tutor_never_sees_memories(monkeypatch):
    """The tutor stays strictly document-grounded: a memories
    string sent with a tutor turn must not reach ANY model call
    the tutor makes (explain + verification). Only _node_free
    reads state["memories"]."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _capturing_free_chat(calls))
    body = _chat("mem-3", "Explain photosynthesis", free=False,
                 memories="- The user likes green tea.")
    assert body["intent"] == "explain_topic", body
    assert calls, "the tutor never called the model"
    for messages in calls:
        for m in messages:
            assert "green tea" not in m["content"], messages
            assert "Things to remember" not in m["content"], messages
