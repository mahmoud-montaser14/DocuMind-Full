"""§94 — server fix round: study-plan table, stray-token routing,
Arabic grading.

Live failures (signed-in cloud browser, 2026-12-07 ~04:44 EET):
1. A study plan came back as an English bullet list ("Day 1: ...")
   three times — suggestion, explicit "في جدول", action button —
   never a table. The renderer built the list, not the prompt:
   the plan is structured data rendered by _format_plan, so the
   table is produced there (one rendering point for the tutor
   action and the notebook Studio path alike).
2. "اختبار91-2:" before a teach request jumped straight to a
   10-question quiz, and "(91-2ب)" after one made the tutor ask
   "أشرح إيه؟" — stray tokens changed the routing and the topic.
3. An Arabic quiz was graded "Correct! ... (1/10)" and
   "Quiz finished: 0/1 correct" — English grading for an Arabic
   question (decision 85: the language follows the message).

No LLM key needed: the model is stubbed or off throughout.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent import agent
from problem3_agent.agent import (
    _format_plan,
    classify_message,
    clear_sessions,
    get_session,
)
from problem3_agent.app import router as agent_router
from problem3_agent.tools import (
    evaluate_answer,
    extract_topic,
    generate_quiz,
    strip_stray_tokens,
    study_plan,
)

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_sessions():
    clear_sessions()
    yield
    clear_sessions()


def _chat(session_id, message, mode=None, free=False, **extra):
    body = {"session_id": session_id, "message": message, "free": free}
    if mode is not None:
        body["chat_mode"] = mode
    body.update(extra)
    r = client.post("/agent/chat", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def _no_llm(monkeypatch):
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: False)


def _table_lines(reply: str) -> list:
    """The lines of the markdown table in a reply: header +
    separator + body rows."""
    lines = [ln for ln in reply.splitlines() if ln.startswith("|")]
    assert len(lines) >= 3, reply
    assert lines[1].replace("|", "").replace("-", "").replace(
        ":", "").strip() == "", reply  # separator row
    return lines


# --- 1. study plan is a markdown table -------------------------------

def test_format_plan_arabic_is_a_table():
    """§94.1: an Arabic plan renders as a markdown table with the
    Arabic columns اليوم | الموضوع | المهمة — one row per activity
    plus a review row per day — and no bullet-list "Day N:" lines."""
    plan = study_plan("الجبر", days=3)
    reply = _format_plan(plan, message="اعمل خطة دراسة للجبر 3 أيام")
    lines = _table_lines(reply)
    assert lines[0] == "| اليوم | الموضوع | المهمة |", reply
    assert len(lines) == 1 + 1 + 3 * (3 + 1), reply  # header+sep+rows
    assert "Day 1:" not in reply and "  - " not in reply, reply
    assert "نصيحة:" in reply, reply


def test_format_plan_english_is_a_table():
    """§94.1: an English plan renders the same table with English
    columns Day | Topic | Task."""
    plan = study_plan("algebra", days=2)
    reply = _format_plan(plan, message="Make a study plan for "
                                       "algebra over 2 days")
    lines = _table_lines(reply)
    assert lines[0] == "| Day | Topic | Task |", reply
    assert len(lines) == 1 + 1 + 2 * (3 + 1), reply
    assert "Day 1:" not in reply, reply
    assert "Tip:" in reply, reply


def test_format_plan_never_splits_on_pipes():
    """§94.1: a "|" inside cell text cannot split the table — the
    §91 md() renderer splits rows on every "|", so a raw pipe in
    an activity would corrupt the row."""
    plan = study_plan("algebra", days=1)
    plan["plan"][0]["activities"][0] = "Read: a | b"
    reply = _format_plan(plan, message="Make a study plan")
    for ln in reply.splitlines():
        if ln.startswith("|"):
            assert ln.count("|") == 4, ln
    assert "a | b" not in reply, reply


def test_study_plan_chat_returns_a_table(monkeypatch):
    """§94.1 end to end (no LLM, no document): the Arabic request
    from the live failure — and the notebook Studio shape, which
    sends the same chat message — both come back as a table."""
    _no_llm(monkeypatch)
    for sid, message in (
            ("p94-plan", "اعمل خطة دراسة للجبر 3 أيام"),
            ("p94-plan-studio", "اعمل خطة دراسة لـ الجبر"),
            ("p94-plan-explicit",
             "اعمل خطة دراسة للجبر 3 أيام في جدول به أعمدة: "
             "اليوم والموضوع والمهمة")):
        body = _chat(sid, message, mode="tutor")
        assert body["intent"] == "study_plan", body
        lines = _table_lines(body["reply"])
        assert lines[0] == "| اليوم | الموضوع | المهمة |", body
        assert "Day 1:" not in body["reply"], body


# --- 4. stray tokens do not change routing or topic ------------------

@pytest.mark.parametrize("message,expected_intent,expected_topic", [
    # Unlisted cases: different numbers, different parentheticals,
    # a "Quiz N:" prefix, a trailing "(test)" — none of them is a
    # live string, and the routing still follows the intent words.
    ("Quiz 7: teach me about gravity", "explain_topic", "gravity"),
    ("Test 12: explain photosynthesis", "explain_topic",
     "photosynthesis"),
    ("teach me about gravity (test)", "explain_topic", "gravity"),
    ("اشرح لي الجاذبية (اختبار 5)", "explain_topic", "الجاذبية"),
    ("علمني عن التكامل 42", "explain_topic", "التكامل"),
    ("quiz me on gravity (practice)", "generate_quiz", "gravity"),
    ("اختبرني في الجبر 99", "generate_quiz", "الجبر"),
    ("Unit 3: quiz me on fractions", "generate_quiz", "fractions"),
    ("make a study plan for algebra (v2)", "study_plan", "algebra"),
    ("اعمل خطة دراسة للجبر (مراجعة)", "study_plan", "الجبر"),
    ("اسألني ٣ أسئلة عن الجبر", "generate_quiz", "الجبر"),
    # Same stray prefix, opposite intent: the INTENT words decide.
    ("Quiz 7: quiz me on gravity", "generate_quiz", "gravity"),
    ("اختبار 5: اعمل خطة دراسة للجبر 3 أيام", "study_plan", "الجبر"),
    # The live shapes, kept as regression pins alongside the
    # unlisted cases above.
    ("اختبار91-2: علمني عن الجبر", "explain_topic", "الجبر"),
    ("علمني عن الجبر (91-2ب)", "explain_topic", "الجبر"),
])
def test_stray_tokens_do_not_change_routing(
        message, expected_intent, expected_topic):
    """§94.4: routing (teach vs quiz vs plan) depends on the
    intent words, and the topic survives the stray tokens."""
    intent, topic, _reason = classify_message(message, {})
    assert intent == expected_intent, (message, intent, topic)
    assert topic == expected_topic, (message, intent, topic)


@pytest.mark.parametrize("message,expected", [
    ("اختبار91-2: علمني عن الجبر", "علمني عن الجبر"),
    ("Quiz 7: teach me about gravity", "teach me about gravity"),
    ("علمني عن الجبر (91-2ب)", "علمني عن الجبر"),
    ("teach me about gravity (test)", "teach me about gravity"),
    ("اعمل خطة دراسة للجبر 3 أيام", "اعمل خطة دراسة للجبر أيام"),
    # A label with NO digit may be the intent itself, so it stays.
    ("اختبار: الجبر", "اختبار: الجبر"),
    ("سؤال: ما هو الجبر؟", "سؤال: ما هو الجبر؟"),
])
def test_strip_stray_tokens(message, expected):
    """§94.4: the stripper's rules, by token shape — a digit in a
    leading "label:" or in any token, and any parenthetical."""
    assert strip_stray_tokens(message) == expected


def test_stray_prefix_end_to_end(monkeypatch):
    """§94.4 end to end: a "Quiz 7:" label in front of a teach
    request teaches (no quiz starts), and a trailing "(91-2ب)"
    still teaches instead of asking "أشرح إيه؟"."""
    _no_llm(monkeypatch)
    body = _chat("p94-route", "Quiz 7: teach me about gravity",
                 mode="tutor")
    assert body["intent"] == "explain_topic", body
    # A teach reply ends with the §91 one-question CHECK, not a
    # 10-question quiz: total_questions 1 proves no quiz started.
    assert body["data"]["quiz"]["total_questions"] == 1, body
    body = _chat("p94-route2", "علمني عن الجبر (91-2ب)", mode="tutor")
    assert body["intent"] == "explain_topic", body
    assert "أشرح إيه؟" not in body["reply"], body


def test_bare_digit_answer_still_grades(monkeypatch):
    """§94.4 guard: stripping digit tokens for ROUTING must not
    eat a bare-number quiz answer — "3" still reaches the
    deterministic grader as option c (wrong for fractions Q1,
    whose answer is b) instead of falling through ungraded."""
    _no_llm(monkeypatch)
    _chat("p94-digit", "Give me a quiz on fractions", mode="tutor")
    body = _chat("p94-digit", "3", mode="tutor")
    assert body["intent"] == "evaluate_answer", body
    assert body["data"]["evaluation"]["correct"] is False, body
    assert body["data"]["quiz"]["current_index"] == 1, body
    assert "Not quite" in body["reply"], body
    assert "I could not grade" not in body["reply"], body


# --- 5. grading follows the question's language ----------------------

def _arabic_quiz():
    return {"topic": "الكسور",
            "questions": generate_quiz("الكسور", 1)["questions"],
            "current_index": 0, "score": 0, "total_answered": 0}


def _english_quiz():
    return {"topic": "fractions",
            "questions": generate_quiz("fractions", 1)["questions"],
            "current_index": 0, "score": 0, "total_answered": 0}


def _letter(quiz):
    return chr(97 + quiz["questions"][0]["correct"])


def test_arabic_quiz_grades_in_arabic():
    """§94.5: the deterministic grader on an Arabic question —
    correct, wrong, and finished — all in Arabic, with no
    English grading strings anywhere."""
    quiz = _arabic_quiz()
    result = evaluate_answer(quiz, _letter(quiz))
    assert result["correct"] is True
    assert result["feedback"].startswith("صحيح!"), result
    assert "Correct!" not in result["feedback"], result
    assert result["finished"] is True
    assert result["summary"].startswith("انتهى الاختبار:"), result
    assert "Quiz finished" not in result["summary"], result

    quiz = _arabic_quiz()
    wrong = "a" if _letter(quiz) != "a" else "b"
    result = evaluate_answer(quiz, wrong)
    assert result["correct"] is False
    assert result["feedback"].startswith("مش بالظبط"), result
    assert "Not quite" not in result["feedback"], result


def test_english_quiz_grades_in_english():
    """§94.5: the same grader on an English question stays
    English — the fix is the question's language, not Arabic
    everywhere."""
    quiz = _english_quiz()
    result = evaluate_answer(quiz, _letter(quiz))
    assert result["feedback"].startswith("Correct!"), result
    assert result["finished"] is True
    assert result["summary"].startswith("Quiz finished:"), result

    quiz = _english_quiz()
    wrong = "a" if _letter(quiz) != "a" else "b"
    result = evaluate_answer(quiz, wrong)
    assert result["feedback"].startswith("Not quite"), result


def test_arabic_answer_form_to_english_quiz_stays_english():
    """§94.5: the ANSWER's language does not decide it — an
    Arabic "الإجابة هي b" to an English question still gets
    "Correct!" (the §86 pin, now pinned in both directions)."""
    quiz = _english_quiz()
    result = evaluate_answer(quiz, "الإجابة هي " + _letter(quiz))
    assert result["correct"] is True
    assert result["feedback"].startswith("Correct!"), result


def test_arabic_quiz_flow_end_to_end(monkeypatch):
    """§94.5 end to end: an Arabic quiz answered through the chat
    grades in Arabic from the first answer to the final summary,
    and the tutor check question (the live "Quiz finished: 0/1"
    shape) does too."""
    _no_llm(monkeypatch)
    body = _chat("p94-ar-quiz", "اختبرني في الكسور", mode="tutor")
    assert body["intent"] == "generate_quiz", body
    assert "السؤال 1:" in body["reply"], body
    session = get_session("p94-ar-quiz")
    letters = [chr(97 + q["correct"])
               for q in session["current_quiz"]["questions"]]
    for letter in letters[:-1]:
        body = _chat("p94-ar-quiz", letter, mode="tutor")
        assert "صحيح!" in body["reply"], body
        assert "Correct!" not in body["reply"], body
    body = _chat("p94-ar-quiz", letters[-1], mode="tutor")
    assert body["data"]["evaluation"]["finished"] is True, body
    assert "انتهى الاختبار:" in body["reply"], body
    assert "Quiz finished" not in body["reply"], body

    # The tutor check question: explain in Arabic, answer the
    # one check question, the grading is Arabic.
    body = _chat("p94-ar-check", "اشرح التمثيل الضوئي", mode="tutor")
    assert body["intent"] == "explain_topic", body
    assert "السؤال 1:" in body["reply"], body
    session = get_session("p94-ar-check")
    assert len(session["current_quiz"]["questions"]) == 1, session
    letter = chr(97 + session["current_quiz"]["questions"][0]
                 ["correct"])
    body = _chat("p94-ar-check", letter, mode="tutor")
    assert body["intent"] == "evaluate_answer", body
    assert "صحيح!" in body["reply"], body
    assert "انتهى الاختبار:" in body["reply"], body
    assert "Correct!" not in body["reply"], body
    assert "Quiz finished" not in body["reply"], body


def test_english_quiz_flow_end_to_end(monkeypatch):
    """§94.5 end to end, English side: "Correct!" and
    "Quiz finished:" survive the fix."""
    _no_llm(monkeypatch)
    body = _chat("p94-en-quiz", "Quiz me on fractions", mode="tutor")
    assert body["intent"] == "generate_quiz", body
    body = _chat("p94-en-quiz", "b", mode="tutor")
    assert body["intent"] == "evaluate_answer", body
    assert "Correct!" in body["reply"], body


def test_free_text_grading_wrapper_follows_question(monkeypatch):
    """§94.5: the LLM free-text grader writes its feedback in the
    question's language already — the "Correct!" / "The correct
    answer is" wrapper around it was English. Stub the grader
    and check the wrapper, both ways, plus the ask-for-a-letter
    fallback when grading fails."""
    _no_llm(monkeypatch)

    def _stub_grade(correct):
        def _grade(question, student_text):
            return {"correct": correct,
                    "feedback": ("إجابة صحيحة، أحسنت." if correct
                                 else "الإجابة غير صحيحة.")}
        return _grade

    for sid, correct, marker, banned in (
            ("p94-ft-ar", True, "صحيح!", "Correct!"),
            ("p94-ft-ar-wrong", False, "الإجابة الصحيحة هي",
             "The correct answer is")):
        _chat(sid, "اختبرني في الكسور", mode="tutor")
        monkeypatch.setattr("problem3_agent.agent.llm.available",
                            lambda: True)
        monkeypatch.setattr("problem3_agent.agent._llm_grade",
                            _stub_grade(correct))
        body = _chat(sid, "التمثيل الضوئي هو عملية النبات",
                     mode="tutor")
        assert body["intent"] == "evaluate_answer", body
        assert marker in body["reply"], body
        assert banned not in body["reply"], body
        monkeypatch.setattr("problem3_agent.agent.llm.available",
                            lambda: False)

    def _failing_grade(question, student_text):
        raise RuntimeError("no key")

    _chat("p94-ft-fail", "اختبرني في الكسور", mode="tutor")
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent._llm_grade",
                        _failing_grade)
    body = _chat("p94-ft-fail", "إجابة نصية حرة", mode="tutor")
    assert "مقدرتش أصحح دي كإجابة" in body["reply"], body
    assert "I could not grade that" not in body["reply"], body
