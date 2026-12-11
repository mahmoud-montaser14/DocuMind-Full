"""Fix round §86 — Worker 2: model prompts + tutor bare-letter answers.

Diagnosis (proven first, then fixed — like round 11):

FAIL 2, model side — KaTeX never exercised because the model emits
no math. The client renders $$...$$ (display) and $...$ (inline)
via KaTeX, but NO prompt anywhere told the model to emit LaTeX
(grep: zero hits for LaTeX / $$ in the agent). The live YOLO
answer came back as plain text ("confidence = objectness × IoU")
even when explicitly asked for $$...$$. Fix: one shared _MATH_RULE
in every prompt that produces an answer — free system, grounded
system, DeepThink rewrite, tutor _lang_instruction, RAG system.
Second hazard, found while fixing: the slip detector/repair only
masked code, URLs and HTML — the Latin words inside an equation
(\\text{confidence}, objectness, IoU) were flagged as foreign
slips in an Arabic answer, so the boundary repair could
substitute inside the equation. Math spans are now protected
spans, like code.

Reversed parenthetical — the live free-chat answer contained
"(العميق تعلم)". NOT the same mechanism as foreign-word slips:
_find_foreign_slips is script-based and returns [] for it (every
word is Arabic — proven by test below). And free chat does NOT
bypass the protection: _repair_foreign_slips runs at the
handle_message boundary for ALL modes except deepthink_rewritten
— it runs, it just cannot see this error class. The DeepThink
rewrite prompt already guards the class ("correct word order",
"keep technical terms in English"); free chat had no equivalent
deterministic guard. Fix: _fix_reversed_tech_phrases, run first
inside the shared boundary repair, replaces a reversed Arabic
rendering of a known term with the English standard term
("(العميق تعلم)" -> "(Deep Learning)").

Tutor bare letter — the parser already graded bare letters: the
only source of the live "I am not sure what you mean by that..."
is _node_unknown, reached only when the tutor router returns
"unknown", which for a bare letter happens only when no quiz is
active in that turn's thread (the checkpointer is a per-instance
SQLite file, so a turn landing on a fresh Vercel instance finds
no quiz; the full-form answer grading correctly proves the quiz
WAS active on that later turn). The real parsing gap found by
the same probe: the Arabic full form ("الإجابة هي a") did NOT
match _ANSWER_RE, so it bypassed the deterministic grader and
depended on the LLM grader — live it worked (LLM available),
with no LLM it fell through to "I could not grade that". Fixed
by adding Arabic introducers to _ANSWER_RE. The bare-letter
cases are pinned as regression tests, and a bare answer with no
active quiz now gets a specific "no active quiz" reply instead
of the generic unknown text.

No LLM key needed: the model is stubbed.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem1_rag.prompts import SYSTEM_PROMPT as RAG_SYSTEM_PROMPT
from problem3_agent import agent as agent_module
from problem3_agent.agent import (
    _ANSWER_RE,
    _find_foreign_slips,
    _fix_reversed_tech_phrases,
    _lang_instruction,
    _llm_explain,
    _repair_foreign_slips,
    _rewrite_deepthink_answer,
    classify_message,
    clear_sessions,
    get_session,
    handle_message,
)
from problem3_agent.tools import _parse_answer


@pytest.fixture(autouse=True)
def _clean_sessions():
    clear_sessions()
    yield
    clear_sessions()


def _quiz_session_dict():
    from problem3_agent.tools import generate_quiz
    return {"last_topic": "photosynthesis",
            "current_quiz": {"topic": "photosynthesis",
                             "questions": generate_quiz(
                                 "photosynthesis")["questions"],
                             "current_index": 0, "score": 0,
                             "total_answered": 0},
            "current_plan": None, "last_tool": "generate_quiz",
            "pending_clarification": None, "history": []}


def _start_quiz(session_id):
    r = handle_message(session_id, "Quiz me on photosynthesis",
                       mode="tutor")
    assert r["intent"] == "generate_quiz", r
    assert "Question 1" in r["reply"], r
    return r


def _fake_chat_factory(canned, seen=None):
    """llm.chat stub: returns valid router JSON when the free
    router asks for it, the canned answer otherwise. Captures
    the answer-call messages in `seen` when given."""
    def _fake(messages, temperature=0.0, max_tokens=None,
              min_interval=None, **kwargs):
        text = "\n".join(m.get("content", "") for m in messages)
        if "need_web_search" in text and '"intent"' in text:
            return ('{"intent": "general_question", "memory_keys": [], '
                    '"need_conversation_history": false, '
                    '"need_web_search": false, "confidence": 0.9}')
        if seen is not None:
            seen.append(messages)
        return canned
    return _fake


def _llm_on(monkeypatch):
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)


# --- Math rule: present in every answer prompt ----------------------


def test_math_rule_in_free_system_prompt(monkeypatch):
    """The free-chat system prompt (which the DeepThink draft also
    uses) tells the model to emit LaTeX."""
    _llm_on(monkeypatch)
    seen = []
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _fake_chat_factory("The capital is Paris.", seen))
    body = handle_message("math-free-1",
                          "Explain the YOLO confidence equation",
                          mode="free")
    assert body["reply"] == "The capital is Paris.", body
    assert seen, "the model was never called"
    system = "\n".join(m["content"] for m in seen[0]
                       if m["role"] == "system")
    assert "write it in LaTeX" in system, system
    assert "$$...$$" in system and "$...$" in system, system


def test_math_rule_in_grounded_system_prompt(monkeypatch):
    """The Gemini-grounded variant carries the same rule (it has
    its own system prompt, so the free one does not cover it)."""
    _llm_on(monkeypatch)
    seen = {}

    def _fake_grounded(question, history, system, key, **kwargs):
        seen["system"] = system
        return {"text": "Grounded answer.", "searched": False,
                "sources": []}

    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "test-key")
    monkeypatch.setattr("problem3_agent.agent.gemini_grounded_answer",
                        _fake_grounded)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("grounded path must not call llm.chat")))
    body = handle_message("math-grounded-1", "Explain photosynthesis",
                          mode="free", force_search=True)
    assert body["reply"] == "Grounded answer.", body
    assert "write it in LaTeX" in seen["system"], seen["system"]
    assert "$$...$$" in seen["system"], seen["system"]


def test_math_rule_in_deepthink_rewrite_prompt(monkeypatch):
    """The DeepThink rewrite prompt tells the rewriter to convert
    a plain-text formula to LaTeX (a rewrite that only preserves
    the draft would keep 'confidence = objectness × IoU' as plain
    text forever)."""
    seen = []
    draft = ("The confidence formula is confidence = objectness "
             "× IoU and it matters for detection.")
    rewrite = ("The confidence formula is "
               "$$\\text{confidence} = \\text{objectness} "
               "\\times \\text{IoU}$$ and it matters for detection.")
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _fake_chat_factory(rewrite, seen))
    out = _rewrite_deepthink_answer(
        "اشرح معادلة الثقة في YOLO", draft, None)
    assert out == rewrite, out
    prompt = "\n".join(m["content"] for m in seen[0])
    assert "Write every equation in LaTeX" in prompt, prompt
    assert "$$...$$" in prompt, prompt


def test_math_rule_in_tutor_prompts(monkeypatch):
    """The tutor's shared language line carries the rule, so the
    explain / quiz / grade JSON prompts all emit LaTeX."""
    assert "LaTeX" in _lang_instruction("Arabic", "explanation")
    assert "LaTeX" in _lang_instruction("English", "questions")
    assert "$$...$$" in _lang_instruction("Arabic", "explanation")
    seen = {}

    def _fake_json(prompt):
        seen["prompt"] = prompt
        return {"definition": "Photosynthesis is ...",
                "key_points": ["It happens in chloroplasts."],
                "example": "A leaf in sunlight.",
                "common_mistake": "Thinking it happens at night."}

    monkeypatch.setattr(agent_module, "_llm_json", _fake_json)
    out = _llm_explain("photosynthesis")
    assert out["topic"] == "photosynthesis", out
    assert "LaTeX" in seen["prompt"], seen["prompt"]


def test_math_rule_in_rag_system_prompt():
    """Documents-mode answers render through the same KaTeX
    client, so the RAG prompt says so too."""
    assert "LaTeX" in RAG_SYSTEM_PROMPT
    assert "$$...$$" in RAG_SYSTEM_PROMPT


# --- Math survives the boundary untouched ---------------------------


MATH_ANSWER = ("معادلة الثقة هي "
               "$$\\text{confidence} = \\text{objectness} "
               "\\times \\text{IoU}$$ وهي مهمة في YOLO.")
MATH_QUESTION = "اشرح معادلة الثقة في YOLO"


def test_math_spans_are_not_foreign_slips():
    """The Latin words inside an equation are not slips: the
    detector masks math spans like code."""
    assert _find_foreign_slips(MATH_ANSWER, MATH_QUESTION) == []


def test_math_spans_survive_the_boundary_repair(monkeypatch):
    """The repair makes NO LLM call for a math-bearing answer
    (no slips) and returns the equation byte-identical."""
    monkeypatch.setattr(
        agent_module, "_llm_json",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("no repair call should happen")))
    assert _repair_foreign_slips(MATH_ANSWER, MATH_QUESTION) \
        == MATH_ANSWER


def test_stubbed_math_answer_survives_to_client(monkeypatch):
    """A stubbed model reply carrying $$ reaches the client
    untouched — no strip, no repair, no translation."""
    _llm_on(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _fake_chat_factory(MATH_ANSWER))
    monkeypatch.setattr(agent_module, "_llm_json",
                        lambda prompt, **k: {"fixes": {}})
    body = handle_message("math-pass-1", MATH_QUESTION, mode="free")
    assert "$$\\text{confidence}" in body["reply"], body
    assert "\\times \\text{IoU}$$" in body["reply"], body


# --- Reversed Arabic renderings -------------------------------------


LIVE_SENTENCE = ("معادلة الثقة في YOLO هي (العميق تعلم) "
                 "حيث confidence = objectness × IoU")


def test_detector_is_blind_to_reversed_arabic_phrase():
    """The diagnosis, pinned: the slip detector is script-based,
    so an all-Arabic word-order reversal is invisible to it —
    this is why the boundary repair never fixed it."""
    assert _find_foreign_slips(LIVE_SENTENCE, MATH_QUESTION) == []


def test_fix_reversed_live_sentence():
    """The real live sentence: the reversed parenthetical becomes
    the English term, everything else stays."""
    fixed = _fix_reversed_tech_phrases(LIVE_SENTENCE)
    assert "(Deep Learning)" in fixed, fixed
    assert "العميق تعلم" not in fixed, fixed
    assert "معادلة الثقة في YOLO هي" in fixed, fixed
    assert "confidence = objectness × IoU" in fixed, fixed


def test_fix_reversed_with_article():
    """The round-10 form (article kept) is fixed the same way."""
    assert _fix_reversed_tech_phrases("(العميق التعلم)") \
        == "(Deep Learning)"


def test_fix_reversed_unlisted_phrases():
    """Generalisation: phrases other than the live one, each
    reversed in the same way, are fixed by the same mechanism —
    no per-case code."""
    assert _fix_reversed_tech_phrases("شرح الآلة تعلم") \
        == "شرح Machine Learning"
    assert _fix_reversed_tech_phrases("ما هو الكائنات كشف؟") \
        == "ما هو Object Detection؟"
    assert _fix_reversed_tech_phrases("العصبية الشبكة تتعلم") \
        == "Neural Network تتعلم"


def test_fix_reversed_leaves_correct_order_and_prose():
    """The correct-order rendering is valid Arabic and stays;
    ordinary prose and English text are untouched."""
    correct = "التعلم العميق هو فرع من تعلم الآلة"
    assert _fix_reversed_tech_phrases(correct) == correct
    prose = "الذكاء الاصطناعي يغير حياتنا كل يوم"
    assert _fix_reversed_tech_phrases(prose) == prose
    assert _fix_reversed_tech_phrases("Deep learning is great") \
        == "Deep learning is great"


def test_fix_reversed_skips_code_and_math():
    """A reversed-looking phrase inside a code block or an
    equation is never touched."""
    code = "```\n# العميق تعلم\n```"
    assert _fix_reversed_tech_phrases(code) == code
    math = "$$\\text{العميق تعلم}$$"
    assert _fix_reversed_tech_phrases(math) == math


def test_repair_fixes_live_sentence_end_to_end(monkeypatch):
    """The shared boundary repair (all modes except a rewritten
    DeepThink answer) fixes the live sentence on its way out —
    no LLM call needed for the reversal itself."""
    _llm_on(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _fake_chat_factory(LIVE_SENTENCE))
    monkeypatch.setattr(agent_module, "_llm_json",
                        lambda prompt, **k: {"fixes": {}})
    body = handle_message("rev-e2e-1", MATH_QUESTION, mode="free")
    assert "Deep Learning" in body["reply"], body
    assert "العميق تعلم" not in body["reply"], body


# --- Tutor: bare-letter answers -------------------------------------


@pytest.mark.parametrize("letter", ["a", "B", " c ", "a.", "A)"])
def test_bare_letter_answer_is_graded(letter):
    """Regression pin: a bare single letter (any case, with
    surrounding space or punctuation) is a valid quiz answer."""
    sid = "quiz-bare-" + letter.strip().strip(". )").lower()
    _start_quiz(sid)
    body = handle_message(sid, letter, mode="tutor")
    assert body["intent"] == "evaluate_answer", body
    assert ("Correct!" in body["reply"]
            or "Not quite" in body["reply"]), body


@pytest.mark.parametrize("answer,expected", [
    ("الإجابة هي a", "Not quite"),
    ("الإجابة هي b", "Correct!"),
    ("أختار c", "Not quite"),
    ("إجابتي d", "Not quite"),
    ("الجواب هو b", "Correct!"),
])
def test_arabic_full_form_grades_deterministically(
        monkeypatch, answer, expected):
    """The Arabic full form used to bypass the deterministic
    grader (no _ANSWER_RE match) and depend on the LLM grader —
    with no LLM it fell through to 'I could not grade that'.
    It now grades deterministically: the LLM is off, and the
    reply is still a grading."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: False)
    sid = "quiz-ar-" + answer.split()[-1]
    _start_quiz(sid)
    body = handle_message(sid, answer, mode="tutor")
    assert body["intent"] == "evaluate_answer", body
    assert expected in body["reply"], body
    assert "I could not grade" not in body["reply"], body


def test_arabic_full_form_routes_to_grader():
    """Routing level: the Arabic introducers match _ANSWER_RE."""
    session = _quiz_session_dict()
    for message in ("الإجابة هي a", "أختار b", "إجابتي c",
                    "الجواب هو d"):
        assert classify_message(message, session)[0] \
            == "evaluate_answer", message
    assert _ANSWER_RE.search("الإجابة هي B: Chloroplast")


@pytest.mark.parametrize("text,expected", [
    ("a", 0), ("B", 1), (" c ", 2), ("a.", 0), ("A)", 0),
    ("الإجابة هي a", 0), ("أختار b", 1), ("hello", None),
])
def test_parse_answer_variants(text, expected):
    """The deterministic parser: letters, case, whitespace,
    punctuation, and the Arabic full form; a non-answer is None."""
    question = {"question": "Where does photosynthesis happen?",
                "options": ["Mitochondria", "Chloroplast", "Nucleus",
                            "Vacuole"],
                "correct": 1, "explanation": "Chloroplasts."}
    assert _parse_answer(text, question) == expected


def test_non_answer_falls_through_to_fallback():
    """A non-answer ('hello') is NOT graded: it falls through to
    the greeting, and the quiz is still waiting at question 1."""
    sid = "quiz-hello-1"
    _start_quiz(sid)
    body = handle_message(sid, "hello", mode="tutor")
    assert body["intent"] == "greeting", body
    assert body["reply"].startswith("Hi!"), body
    session = get_session(sid)
    assert session["current_quiz"]["current_index"] == 0, session


def test_bare_letter_without_quiz_says_so():
    """No quiz active in this thread (the live failure shape):
    the reply says there is no active quiz instead of the
    generic 'I am not sure what you mean'."""
    body = handle_message("quiz-nostate-1", "a", mode="tutor")
    assert body["intent"] == "unknown", body
    assert "There is no active quiz right now" in body["reply"], body
    assert "I am not sure what you mean" not in body["reply"], body


def test_bare_letter_after_explanation_grades_check_question():
    """§91: a tutor explanation now ENDS with one check question
    and starts a quiz in the session state — so the follow-up
    "a" is graded, not "مفيش اختبار شغال دلوقتي". The no-quiz
    reply still exists for a thread with no explanation and no
    quiz (see test_bare_letter_without_quiz_says_so)."""
    sid = "quiz-nostate-2"
    expl = handle_message(sid, "اشرح الفيزياء", mode="tutor")
    assert expl["intent"] == "explain_topic", expl
    assert expl["data"]["quiz"]["total_questions"] == 1, expl
    body = handle_message(sid, "a", mode="tutor")
    assert body["intent"] == "evaluate_answer", body
    assert body["data"]["evaluation"] is not None, body
    assert "مفيش اختبار شغال دلوقتي" not in body["reply"], body


def test_generic_unknown_reply_unchanged():
    """The specific no-quiz reply fires only for answer-shaped
    messages — gibberish still gets the generic unknown text."""
    body = handle_message("quiz-nostate-3", "asdfqwer", mode="tutor")
    assert body["intent"] == "unknown", body
    assert "I am not sure what you mean by that" in body["reply"], body
