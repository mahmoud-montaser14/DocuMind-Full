"""§103 — teaching quality: language rule, terminology glossary,
staged zero-to-hero learning paths (tutor + free chat), curated
resources, and check-question quality (live benchmark vs
DeepSeek, 2026-12-08 ~01:07–01:15 EET).

The live failures:
- Free chat on "take me from zero to hero — Linear Algebra":
  flat definition dump, garbled multilingual text (CJK/Cyrillic
  fragments), Eigenvector mistranslated as "المقاييس", 3 trivial
  quiz questions with answers given immediately, ending "you now
  own the basics".
- Tutor on the same question: answer in ENGLISH to an Arabic
  question; eigenvalues/eigenvectors confused ("القيم الذاتية
  (المتجهات الذاتية)") with reversed glosses; check question
  trivial (which field is an application of linear algebra, 0/1,
  stem truncated "التالية:"); still a flat summary, no staged
  path.

Fixes under test here: message-first language in _llm_explain /
_llm_quiz; the terminology glossary (prompt + deterministic
repair); the strip of never-legitimate scripts; the tutor
learn-path node (roadmap → one stage at a time, check question
gates the next stage, wrap-up without a mastery claim); the
free-chat learn-path hook; curated resources (never invented);
focus + stem self-containment for check questions.

Topics are UNLISTED (not in EXPLAIN_BANK / QUIZ_BANK) —
intent-based behaviour, proven on topics the banks never saw.

No LLM key needed: the model and the search are stubbed.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent import free_router as free_router_module
from problem3_agent.agent import (
    _EXPLAIN_CACHE, _check_question_self_contained,
    _fix_wrong_term_phrases, _free_learn_path_progress,
    _glossary_note, _is_learn_path_continuation,
    _is_learn_path_request, _resources_for_topic,
    _strip_never_legitimate_scripts, _verify_quiz, classify_message,
    clear_sessions, get_session,
)
from problem3_agent.app import router as agent_router

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)

EMPTY_SEARCH = {"provider": None, "results": [], "failed": []}

ROADMAP_STAGES = [
    {"name": "المتجهات", "goal": "تعرف المتجه وتجمع المتجهات"},
    {"name": "المصفوفات", "goal": "تضرب المصفوفات وتحل نظامًا خطيًا"},
    {"name": "التحويلات الخطية", "goal": "تصف تحويلًا خطيًا بمصفوفة"},
    {"name": "القيم الذاتية والمتجهات الذاتية",
     "goal": "تحسب القيم الذاتية"},
    {"name": "التطبيقات", "goal": "تطبق الجبر الخطي على مشكلة حقيقية"},
]

ROADMAP_STAGES_EN = [
    {"name": "Vectors", "goal": "know a vector and add vectors"},
    {"name": "Matrices", "goal": "multiply matrices and solve a "
                                 "linear system"},
    {"name": "Linear transformations",
     "goal": "describe a linear map with a matrix"},
    {"name": "Eigenvalues and eigenvectors",
     "goal": "compute eigenvalues"},
    {"name": "Applications",
     "goal": "apply linear algebra to a real problem"},
]

PROMPTS = []


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    clear_sessions()
    free_router_module._LLM_CACHE.clear()
    free_router_module._DOC_CACHE.clear()
    _EXPLAIN_CACHE.clear()
    PROMPTS.clear()
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    yield
    clear_sessions()
    free_router_module._LLM_CACHE.clear()
    free_router_module._DOC_CACHE.clear()
    _EXPLAIN_CACHE.clear()
    PROMPTS.clear()


def _chat(session_id, message, **kwargs):
    body = {"session_id": session_id, "message": message}
    body.update(kwargs)
    r = client.post("/agent/chat", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def _verify_all_true(text):
    after = text.split("Sentences:", 1)[1]
    lines = [ln for ln in after.splitlines()
             if ln.split(".")[0].strip().isdigit()]
    return json.dumps({"verdicts": [True] * len(lines)})


def _explain_json(definition):
    return json.dumps({
        "definition": definition,
        "key_points": ["Point one.", "Point two."],
        "example": "An example.",
        "common_mistake": "A common mistake."})


def _fake_chat(messages, temperature=0.0, max_tokens=None,
               min_interval=None, exclude=None, **kwargs):
    """Dispatching fake: roadmap, explain (echoes the Topic:
    line), explanation verification, quiz generation,
    quiz verification, grading, and the free-chat learn-path
    system prompts. Anything else gets a plain answer."""
    text = "\n".join(m["content"] for m in messages)
    PROMPTS.append(text)
    if "Plan a zero-to-hero learning path" in text:
        # The roadmap is written in the request's language.
        stages = (ROADMAP_STAGES_EN
                  if "Write the stages in English" in text
                  else ROADMAP_STAGES)
        return json.dumps({"stages": stages})
    if "For each numbered sentence below" in text:
        return _verify_all_true(text)
    if "Answer each multiple-choice" in text:
        return json.dumps({"answers": [0], "has_correct": [True]})
    if "Explain the topic below" in text:
        topic = text.split("Topic:", 1)[1].strip().splitlines()[0]
        return _explain_json(f"Explanation about [{topic}].")
    if "multiple-choice questions" in text:
        return json.dumps({"questions": [{
            "question": "ما الذي يصفه التعريف الذي تم شرحه؟",
            "options": ["تعريف صحيح", "تعريف خاطئ",
                        "تعريف آخر", "لا شيء مما سبق"],
            "correct": 0}]})
    if "Grade the student's free-text answer" in text:
        return json.dumps({"correct": True,
                           "feedback": "إجابة صحيحة."})
    if "wrapping up a zero-to-hero learning path" in text:
        return ("خلصت المسار — دلوقتي تقدر تجمع المتجهات "
                "وتضرب المصفوفات.")
    if "You are continuing a zero-to-hero learning path" in text:
        return ("صح، إجابتك صحيحة. الدرس التالي: المصفوفات — "
                "تعريف موجز.\n\n"
                "سؤال التحقق: أي مما يلي يصف المصفوفة؟\n"
                "أ) جدول أعداد ب) عدد واحد ج) نص د) صورة\n\n"
                "الدرس 2 من 5 — رد بـ «كمل» للدرس التالي.")
    if ("You are a friendly tutor taking the student from zero "
            "to hero" in text):
        return ("خطة التعلم: الجبر الخطي — 5 مراحل:\n"
                "1. المتجهات — تعرف المتجه وتجمع المتجهات\n"
                "2. المصفوفات — تضرب المصفوفات وتحل نظامًا خطيًا\n"
                "3. التحويلات الخطية — تصف تحويلًا خطيًا بمصفوفة\n"
                "4. القيم الذاتية والمتجهات الذاتية — تحسب القيم "
                "الذاتية\n"
                "5. التطبيقات — تطبق الجبر الخطي على مشكلة "
                "حقيقية\n\n"
                "الدرس 1: المتجهات — تعريف موجز.\n\n"
                "سؤال التحقق: أي مما يلي يصف المتجه؟\n"
                "أ) كمية لها مقدار واتجاه ب) عدد واحد ج) نص "
                "د) صورة\n\n"
                "الدرس 1 من 5 — رد بـ «كمل» للدرس التالي.")
    if "عاصمة" in text:
        return "باريس هي عاصمة فرنسا."
    return "Paris is the capital of France."


def _actions(body):
    return [t["action"] for t in body.get("trace", [])]


def _answer_check(sid):
    """Answer the active check question with its correct
    letter, read from the session state."""
    quiz = get_session(sid)["current_quiz"]
    q = quiz["questions"][quiz.get("current_index", 0)]
    return _chat(sid, chr(97 + q["correct"]), mode="tutor")


# --- Item 2: language + terminology (unit) ---------------------------


def test_learn_path_detection():
    assert _is_learn_path_request(
        "عايزك تاخدني من زيرو تو هيرو في الجبر الخطي")
    assert _is_learn_path_request("اشرح لي الجبر من الصفر")
    assert _is_learn_path_request("علمني التفاضل من البداية")
    assert _is_learn_path_request(
        "Take me from zero to hero in calculus")
    assert _is_learn_path_request("learn python from scratch")
    assert not _is_learn_path_request("count from zero to ten")
    assert not _is_learn_path_request("اشرح لي الجبر")
    assert not _is_learn_path_request("")


def test_learn_path_continuation_needs_a_path():
    assert _is_learn_path_continuation("كمل", True)
    assert _is_learn_path_continuation("next lesson", True)
    assert not _is_learn_path_continuation("كمل", False)
    assert not _is_learn_path_continuation(
        "ما هي عاصمة فرنسا؟", True)


def test_learn_path_routing():
    intent, topic, _ = classify_message(
        "عايزك تاخدني من زيرو تو هيرو في الجبر الخطي")
    assert intent == "learn_path"
    # §106 reversal: the full phrase survives routing now
    # ("الجبر الخطي", not the truncated "الجبر").
    assert topic == "الجبر الخطي"
    # The journey markers are not the topic.
    intent, topic, _ = classify_message(
        "learn python from scratch")
    assert intent == "learn_path"
    assert "scratch" not in topic
    # A study-plan keyword still wins over a journey marker.
    intent, _, _ = classify_message("خطة دراسة للجبر من الصفر")
    assert intent == "study_plan"
    # A continuation routes to the path only while one is active.
    session = {"learn_path": {"topic": "الجبر", "stages": [
        {"name": "المتجهات", "goal": ""}], "current": 0}}
    intent, topic, _ = classify_message("كمل", session)
    assert intent == "learn_path"
    assert topic == "الجبر"
    intent, _, _ = classify_message("كمل", {})
    assert intent != "learn_path"


def test_glossary_note_fires_on_arabic_mentions():
    note = _glossary_note("اشرح لي المتجهات باختصار")
    assert "Vector = المتجه" in note
    note = _glossary_note("ما هي المتجهات الذاتية؟")
    assert "Eigenvector = المتجهات الذاتية" in note
    assert "never المقاييس" in note
    # A known wrong rendering in the text fires the correction.
    note = _glossary_note("المقاييس هي أساس الجبر")
    assert "Eigenvector = المتجهات الذاتية" in note
    # An unlisted topic gets no glossary.
    assert _glossary_note("ما هي عاصمة فرنسا؟") == ""


def test_fix_wrong_term_phrases():
    # The live tutor confusion, written entirely in Arabic.
    out = _fix_wrong_term_phrases(
        "القيم الذاتية (المتجهات الذاتية) هي أعداد")
    assert out == "القيم الذاتية (Eigenvalue) هي أعداد"
    # The live free-chat mistranslation, bare, with the English
    # term in the text.
    out = _fix_wrong_term_phrases(
        "Eigenvector يسمى المقاييس في العربية")
    assert "المقاييس" not in out
    assert "المتجهات الذاتية" in out
    # The same wrong word with an Arabic family term present.
    out = _fix_wrong_term_phrases("القيم الذاتية هي المقاييس")
    assert "المقاييس" not in out
    # A legitimate use is never touched.
    assert _fix_wrong_term_phrases(
        "مقاييس الأداء مهمة للشركة") == "مقاييس الأداء مهمة للشركة"
    # A correct gloss is never touched.
    assert _fix_wrong_term_phrases(
        "المتجهات الذاتية (Eigenvectors) هي متجهات") == \
        "المتجهات الذاتية (Eigenvectors) هي متجهات"
    # The bare wrong phrase.
    out = _fix_wrong_term_phrases(
        "التركيب الخطي يسمى خطأ خطي أحيانًا")
    assert "خطأ خطي" not in out
    assert "تركيب خطي" in out


def test_strip_never_legitimate_scripts():
    katakana = "".join(chr(c) for c in
                       (0x30E6, 0x30FC, 0x30AF, 0x30EA, 0x30C7,
                        0x30A3))
    cyrillic = "".join(chr(c) for c in
                       (0x43B, 0x438, 0x43D, 0x435, 0x439, 0x43D,
                        0x44B, 0x439))
    text = "الفضاء" + katakana + " هو فضاء، و" + cyrillic + " خطي"
    out = _strip_never_legitimate_scripts(text, "ما هو الفضاء؟")
    assert katakana not in out and cyrillic not in out
    assert "الفضاء" in out and "خطي" in out
    # A script the question itself uses is never stripped.
    out2 = _strip_never_legitimate_scripts(
        text, "что такое линейное пространство؟")
    assert cyrillic in out2
    assert katakana not in out2


def test_resources_curated_only():
    names = [r[0] for r in _resources_for_topic("الجبر الخطي")]
    assert any("Khan Academy" in n for n in names)
    assert any("MIT 18.06SC" in n for n in names)
    assert any("Axler" in n for n in names)
    assert any("NumPy" in n for n in names)
    # An unlisted topic gets no resources, never an invented one.
    assert _resources_for_topic("نظرية الأوتار") == []
    assert _resources_for_topic("") == []


def test_check_question_self_contained():
    assert not _check_question_self_contained("التالية:")
    assert not _check_question_self_contained("من التالي:")
    assert not _check_question_self_contained("أي مما يلي:")
    assert _check_question_self_contained(
        "أي مما يلي يصف المتجه؟")
    assert _check_question_self_contained("ما هو المتجه؟")


def test_free_learn_path_progress_parsing():
    history = [
        {"role": "user",
         "content": "عايزك تاخدني من زيرو تو هيرو في الجبر"},
        {"role": "assistant",
         "content": "خطة...\nالدرس 1 من 5 — رد بـ «كمل» للدرس التالي."},
        {"role": "user", "content": "كمل"},
        {"role": "assistant",
         "content": "الدرس 2 من 5 — رد بـ «كمل» للدرس التالي."},
    ]
    assert _free_learn_path_progress(history) == (2, 5)
    assert _free_learn_path_progress([]) is None
    assert _free_learn_path_progress(
        [{"role": "assistant", "content": "باريس هي عاصمة فرنسا."}]
    ) is None


# --- Item 6: check-question quality (verification) -------------------


def test_verify_quiz_drops_dangling_stems(monkeypatch):
    calls = []

    def _fake(messages, **kwargs):
        calls.append("\n".join(m["content"] for m in messages))
        return json.dumps({"answers": [0], "has_correct": [True]})

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake)
    quiz = {"questions": [
        {"question": "التالية:",
         "options": ["أ", "ب", "ج", "د"], "correct": 0},
        {"question": "أي مما يلي يصف المتجه؟",
         "options": ["أ", "ب", "ج", "د"], "correct": 0},
    ]}
    out = _verify_quiz(quiz)
    assert len(out["questions"]) == 1
    assert out["questions"][0]["question"] == "أي مما يلي يصف المتجه؟"
    assert out["dropped"] == 1
    assert len(calls) == 1  # only the good question was verified


def test_verify_quiz_all_dangling_returns_empty(monkeypatch):
    def _boom(messages, **kwargs):
        raise AssertionError(
            "verification must not run on dangling stems")

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _boom)
    out = _verify_quiz({"questions": [
        {"question": "التالية:",
         "options": ["أ", "ب", "ج", "د"], "correct": 0}]})
    assert out["questions"] == []
    assert out["verified"] == 0
    assert out["dropped"] == 1


# --- Item 4: tutor learn path (HTTP) ---------------------------------


def test_tutor_learn_path_fresh_stage1(monkeypatch):
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    sid = "t103-1"
    body = _chat(
        sid, "عايزك تاخدني من زيرو تو هيرو في الجبر الخطي",
        mode="tutor")
    assert body["tool"] == "learn_path", body
    reply = body["reply"]
    # Roadmap first, not one flat explanation.
    assert "خطة التعلم:" in reply, reply
    assert "1. المتجهات" in reply, reply
    assert "5. التطبيقات" in reply, reply
    # Curated resources, at the roadmap.
    assert "Khan Academy" in reply, reply
    assert "MIT 18.06SC" in reply, reply
    # Stage 1 taught, with its check question and progress.
    assert "Explanation about [المتجهات]" in reply, reply
    assert "السؤال 1:" in reply, reply
    assert "الدرس 1 من 5" in reply, reply
    # No false mastery claim.
    assert "تملك الأساسيات" not in reply
    assert "you now own" not in reply.lower()
    # The path state persists.
    lp = get_session(sid)["learn_path"]
    # §106 reversal: the full phrase is persisted now.
    assert lp["topic"] == "الجبر الخطي"
    assert len(lp["stages"]) == 5
    assert lp["current"] == 0
    # The explain prompt was in Arabic (message-first language)
    # and carried the glossary for the stage's terms.
    assert any("Write the explanation in Arabic" in p
               for p in PROMPTS), PROMPTS
    assert any("Vector = المتجه" in p for p in PROMPTS), PROMPTS
    # The check question was asked to test understanding, not
    # list recall.
    assert any("test understanding of this idea" in p
               for p in PROMPTS), PROMPTS


def test_tutor_learn_path_nudge_then_advance(monkeypatch):
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    sid = "t103-2"
    _chat(sid, "عايزك تاخدني من زيرو تو هيرو في الجبر الخطي",
          mode="tutor")
    # "كمل" with the check question unanswered: a nudge, not
    # the next stage.
    b2 = _chat(sid, "كمل", mode="tutor")
    assert b2["tool"] == "learn_path", b2
    assert "جاوب على سؤال الدرس" in b2["reply"], b2
    assert "الدرس 2 من 5" not in b2["reply"], b2
    assert get_session(sid)["learn_path"]["current"] == 0
    assert "learn_path_check_pending" in _actions(b2), b2["trace"]
    # Answer the check, then "كمل": stage 2.
    _answer_check(sid)
    assert not get_session(sid)["current_quiz"]["current_index"] < \
        len(get_session(sid)["current_quiz"]["questions"])
    b3 = _chat(sid, "كمل", mode="tutor")
    assert b3["tool"] == "learn_path", b3
    assert "الدرس 2 من 5" in b3["reply"], b3
    assert "Explanation about [المصفوفات]" in b3["reply"], b3
    assert get_session(sid)["learn_path"]["current"] == 1


def test_tutor_learn_path_full_path_wrap_up(monkeypatch):
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    sid = "t103-3"
    _chat(sid, "عايزك تاخدني من زيرو تو هيرو في الجبر الخطي",
          mode="tutor")
    for stage in range(2, 6):
        _answer_check(sid)
        body = _chat(sid, "كمل", mode="tutor")
        assert f"الدرس {stage} من 5" in body["reply"], body
        assert get_session(sid)["learn_path"]["current"] == stage - 1
    # The last stage is done; one more "كمل" wraps up.
    _answer_check(sid)
    done = _chat(sid, "كمل", mode="tutor")
    assert "خلصت مسار" in done["reply"], done
    assert "learn_path_done" in _actions(done), done["trace"]
    assert not get_session(sid).get("learn_path")


def test_tutor_learn_path_english(monkeypatch):
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    sid = "t103-4"
    body = _chat(sid, "Take me from zero to hero in calculus",
                 mode="tutor")
    assert body["tool"] == "learn_path", body
    assert "Learning path:" in body["reply"], body
    assert "Lesson 1 of 5" in body["reply"], body
    assert "Explanation about [Vectors]" in body["reply"], body
    assert any("Write the explanation in English" in p
               for p in PROMPTS), PROMPTS


# --- Item 4: free-chat learn path (HTTP) -----------------------------


def test_free_learn_path_fresh_and_continue(monkeypatch):
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    sid = "t103-5"
    b1 = _chat(
        sid, "عايزك تاخدني من زيرو تو هيرو في الجبر الخطي",
        mode="free")
    assert b1["tool"] == "free_chat", b1
    assert "خطة التعلم:" in b1["reply"], b1
    assert "الدرس 1 من 5" in b1["reply"], b1
    assert "سؤال التحقق" in b1["reply"], b1
    b2 = _chat(sid, "كمل", mode="free")
    assert "الدرس 2 من 5" in b2["reply"], b2
    assert "المصفوفات" in b2["reply"], b2


def test_free_learn_path_letter_answer_graded(monkeypatch):
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    sid = "t103-6"
    _chat(sid, "عايزك تاخدني من زيرو تو هيرو في الجبر الخطي",
          mode="free")
    body = _chat(sid, "ب", mode="free")
    assert "الدرس 2 من 5" in body["reply"], body
    assert "صح" in body["reply"], body


def test_free_learn_path_unrelated_question_pauses(monkeypatch):
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    sid = "t103-7"
    _chat(sid, "عايزك تاخدني من زيرو تو هيرو في الجبر الخطي",
          mode="free")
    body = _chat(sid, "ما هي عاصمة فرنسا؟", mode="free")
    assert "باريس هي عاصمة فرنسا" in body["reply"], body
    assert "الدرس" not in body["reply"], body
    # The path is still there: "كمل" resumes it.
    body2 = _chat(sid, "كمل", mode="free")
    assert "الدرس 2 من 5" in body2["reply"], body2
