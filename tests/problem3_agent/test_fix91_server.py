"""§91 — server fix round: quiz count/header, tutor check
question, summarize bound, mode-kind enforcement, DeepThink
honesty, reversed parentheticals, Search-pill failure.

Live failures of commit 4ec9881 (2026-12-07):
1. Quiz default was 3 ("خليهم ١٠ علي الأقل") and the bank
   capped at 3 per topic — a 10-request produced 3.
2. Quiz header said "(3 أسئلة)" while only Question 1 was
   shown (the student read it as 2 missing questions).
3. Tutor explained with ZERO questions; "a" then got
   "مفيش اختبار شغال دلوقتي".
4. Summarize returned the full text rephrased at nearly full
   length plus bullets — not shorter than the input.
5. Translate and writing returned the same generic ML
   explainer for "تعلم الاله" (nothing translated, no prose).
6. DeepThink Ultra returned the same answer as OFF, with no
   thinking block, after a 2.5-min wait — the reasoning call
   silently fell back to the default chain.
7. Reversed parentheticals survived: "تعلم الآلة (ال التعلم)"
   and "تعلم الآلة (Machine التعلم)".
8. Search pill ON answered nothing at all, twice — the search
   phase (Gemini + retry + 5 providers + Jina + main model)
   outran the function timeout and the turn was killed
   mid-flight; and both pills ON silently ran the library
   instead of search.

No LLM key needed: the model and the search chain are stubbed.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent import agent
from problem3_agent.agent import (
    _fix_reversed_tech_phrases,
    clear_sessions,
    get_session,
)
from problem3_agent.app import router as agent_router
from problem3_agent.tools import generate_quiz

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


def _no_search(monkeypatch):
    """No search keys: the Gemini branch stays off and the
    fallback search returns nothing unless a test overrides it."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kwargs: {"provider": None, "results": [],
                                   "failed": []})


# --- quiz count (§91 item 1) ------------------------------------------

@pytest.mark.parametrize("message,expected", [
    ("quiz me on photosynthesis", 10),  # bare: default is 10 now
    ("Give me questions on gravity", 10),  # bare plural: default
    ("Give me 10 questions on chemistry", 10),
    ("Give me one question on photosynthesis", 1),
    ("اسألني سؤالين عن الكسور", 2),
    ("Give me 15 questions on chemistry", 10),  # clamped
])
def test_quiz_count(monkeypatch, message, expected):
    """§91: bare "quiz me" → 10, explicit counts honoured,
    15 clamps to 10 — and the questions are really produced,
    not just promised in the header."""
    _no_llm(monkeypatch)
    body = _chat("qc", message, mode="tutor")
    assert body["intent"] == "generate_quiz", body
    session = get_session("qc")
    assert len(session["current_quiz"]["questions"]) == expected
    assert body["data"]["quiz"]["total_questions"] == expected


def test_bank_produces_ten_distinct_questions():
    """§91: the old bank held 3 per topic, so a 10-request
    via the LLM-failure path returned only 3. The bank now
    pads with distinct generic questions up to the count —
    for a known topic and for an unknown one."""
    for topic in ("photosynthesis", "some totally unknown topic"):
        quiz = generate_quiz(topic, 10)
        assert len(quiz["questions"]) == 10, quiz
        texts = [q["question"] for q in quiz["questions"]]
        assert len(set(texts)) == 10, texts


# --- quiz header (§91 item 2) -----------------------------------------

def _two_arabic_questions():
    return [
        {"question": "ما تعريف التعلم الآلي؟",
         "options": ["أ", "ب", "ج", "د"], "correct": 0,
         "explanation": "x"},
        {"question": "ما أحد مكونات التعلم الآلي؟",
         "options": ["أ", "ب", "ج", "د"], "correct": 1,
         "explanation": "y"},
    ]


def test_header_matches_shown_count_when_llm_returns_fewer(
        monkeypatch):
    """§91: the model is asked for 10 and returns 2 — the header
    must name the count the quiz actually holds. §96 (F1): the
    quiz is topped back up to the requested 10 from the
    deterministic bank, so the header now names 10 — the
    student asked for 10 and the quiz holds 10."""
    _no_search(monkeypatch)

    def _llm_quiz(topic, note, message=None, count=10):
        assert count == 10
        return {"topic": "تعلم الآلة",
                "questions": _two_arabic_questions(),
                "grounded": False, "source": None}

    def _verify_quiz(quiz, note):
        return dict(quiz, verified=2, dropped=0)

    monkeypatch.setattr("problem3_agent.agent._llm_quiz", _llm_quiz)
    monkeypatch.setattr("problem3_agent.agent._verify_quiz",
                        _verify_quiz)
    body = _chat("qh", "Give me 10 questions on machine learning",
                 mode="tutor")
    assert body["intent"] == "generate_quiz", body
    assert body["data"]["quiz"]["total_questions"] == 10, body
    assert len(body["data"]["quiz"]["questions"]) == 1, body
    assert "السؤال 1 من 10 أسئلة" in body["reply"], body


# --- tutor (§91 item 3) ------------------------------------------------

def test_tutor_teach_asks_one_question_then_grades(monkeypatch):
    """§91: "علمني عن التعلم العميق" must teach AND ask exactly
    one check question — with a quiz started in the persisted
    state — so the follow-up "a" is graded, not "no active
    quiz"."""
    _no_llm(monkeypatch)
    first = _chat("tu1", "علمني عن التعلم العميق", mode="tutor")
    assert first["intent"] == "explain_topic", first
    quiz = first["data"].get("quiz")
    assert quiz is not None, first
    assert quiz["total_questions"] == 1, quiz
    assert len(quiz["questions"]) == 1, quiz
    question_text = quiz["questions"][0]["question"]
    assert first["reply"].count(question_text) == 1, first["reply"]
    session = get_session("tu1")
    assert session["current_quiz"] is not None
    assert len(session["current_quiz"]["questions"]) == 1

    second = _chat("tu1", "a", mode="tutor")
    assert second["intent"] == "evaluate_answer", second
    assert second["data"]["evaluation"] is not None, second
    assert "no active quiz" not in second["reply"].lower(), second


# --- summarize (§91 item 4) --------------------------------------------

_PASSAGE_SENTENCES = [
    "التمثيل الضوئي هو العملية التي تستخدم فيها النباتات الطاقة الشمسية لتحويل الماء وثاني أكسيد الكربون إلى غذاء.",
    "يحدث التمثيل الضوئي داخل الكلوروفيل الموجود في أوراق النباتات الخضراء.",
    "الكلوروفيل هو الصبغة التي تمتص ضوء الشمس وتعطي الأوراق لونها الأخضر.",
    "خلال هذه العملية يمتص النبات الماء من التربة عبر الجذور وثاني أكسيد الكربون من الهواء.",
    "ينتج عن التمثيل الضوئي غاز الأكسجين الذي يخرج إلى الهواء ويتنفسه الإنسان والحيوان.",
    "تعتمد كل الكائنات الحية تقريبا على التمثيل الضوئي للحصول على الطاقة بشكل مباشر أو غير مباشر.",
    "بدون التمثيل الضوئي لما وجدت النباتات ولما وجد الغذاء الذي تعتمد عليه السلاسل الغذائية.",
    "يدرس العلماء التمثيل الضوئي لفهم كيفية تحسين إنتاج المحاصيل الزراعية في المستقبل.",
]
_PASSAGE = " ".join(_PASSAGE_SENTENCES)


def test_summarize_is_strictly_shorter(monkeypatch):
    """§91: a long passage in, a summary out — strictly
    shorter than the input (the 40% bound), with the key
    points of the opening retained. The stubbed model returns
    the whole passage rephrased (the live failure); the
    server-side bound must still cut it."""
    _no_search(monkeypatch)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        lambda *a, **k: _PASSAGE)
    body = _chat("su1", "لخص لي النص التالي: " + _PASSAGE,
                 mode="summarize", free=True)
    reply = body["reply"]
    assert len(reply) < len(_PASSAGE), (len(reply), len(_PASSAGE))
    assert len(reply) <= 0.45 * len(_PASSAGE), len(reply)
    for term in ("التمثيل الضوئي", "الكلوروفيل", "الطاقة الشمسية"):
        assert term in reply, reply


# --- mode contracts (§91, translate / writing) -------------------------

_EXPLAINER = (
    "تعلم الآلة هو فرع من الذكاء الاصطناعي.\n"
    "- البيانات: المادة الخام للتعلم.\n"
    "- النموذج: يتعلم الأنماط من البيانات.\n"
    "- دالة الخسارة (Loss): تقيس الخطأ.\n"
    "- التدريب: تحسين النموذج.\n"
    "الصيغة: $$MSE = \\frac{1}{n} \\sum (y - \\hat{y})^2$$")


def _explainer_llm(monkeypatch):
    """A model that returns the same generic explainer for
    every mode — the live collapse, reproduced. The call
    count is not asserted exactly: the explainer's foreign
    slips ("Loss", "MSE") also trigger the slip-repair calls,
    so the count varies — the prompts are recorded instead."""
    calls = {"n": 0, "prompts": []}

    def _chat_llm(messages, temperature=0.0, **kwargs):
        calls["n"] += 1
        calls["prompts"].append(
            "\n".join(str(m.get("content") or "")
                      for m in messages if m.get("role") == "system"))
        return _EXPLAINER

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _chat_llm)
    return calls


def test_translate_never_answers_with_an_explainer(monkeypatch):
    """§91: translate mode with a model that only explains —
    the enforcement layer must repair it or answer honestly
    in the right kind, never serve the explainer as a
    translation."""
    _no_search(monkeypatch)
    calls = _explainer_llm(monkeypatch)
    body = _chat("tr1", "تعلم الاله", mode="translate", free=True)
    reply = body["reply"]
    assert calls["n"] >= 2, calls  # initial + one repair retry
    assert any("Translate the following text into English" in p
               for p in calls["prompts"]), calls["prompts"]
    assert "- " not in reply and "##" not in reply, reply
    assert "$$" not in reply and "Loss" not in reply, reply
    assert len(reply) <= 120, reply
    assert "لم أتمكن من ترجمة" in reply, reply


def test_writing_never_answers_with_an_explainer(monkeypatch):
    """§91: writing mode with a model that only explains —
    the reply must be prose (or an honest prose note), never
    the bulleted explainer with a formula block."""
    _no_search(monkeypatch)
    _explainer_llm(monkeypatch)
    body = _chat("wr1", "تعلم الاله", mode="writing", free=True)
    reply = body["reply"]
    assert "- " not in reply, reply
    assert "$$" not in reply, reply
    assert "لم أتمكن من كتابة" in reply, reply


def test_repair_retry_uses_the_right_kind(monkeypatch):
    """The repair path itself: the first call explains, the
    repair call translates — the repaired reply is used. The
    stub answers the repair prompt (and only it) with the
    translation; every other call — including the slip-repair
    JSON calls the explainer's foreign words trigger — gets
    the explainer."""
    _no_search(monkeypatch)

    def _chat_llm(messages, temperature=0.0, **kwargs):
        system = "\n".join(str(m.get("content") or "")
                           for m in messages
                           if m.get("role") == "system")
        if "Translate the following text" in system:
            return "Machine Learning"
        return _EXPLAINER

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _chat_llm)
    body = _chat("tr2", "تعلم الاله", mode="translate", free=True)
    assert body["reply"] == "Machine Learning", body


def test_same_input_differs_in_kind_across_modes(monkeypatch):
    """§91: the same input in translate, writing and free must
    differ in KIND — a short translation, a prose note, and
    the explainer — not just in wording."""
    _no_search(monkeypatch)
    _explainer_llm(monkeypatch)
    tr = _chat("k1", "تعلم الاله", mode="translate", free=True)
    wr = _chat("k2", "تعلم الاله", mode="writing", free=True)
    fr = _chat("k3", "تعلم الاله", mode="free", free=True)
    assert len(tr["reply"]) <= 120, tr["reply"]
    assert "كتابة" in wr["reply"], wr["reply"]
    assert "- " in fr["reply"], fr["reply"]
    assert tr["reply"] != wr["reply"] != fr["reply"]


# --- DeepThink (§91) ----------------------------------------------------

_DRAFT = ("التعلم الآلي هو فرع من الذكاء الاصطناعي يعتمد على "
          "البيانات لتعلم الأنماط واتخاذ القرارات دون برمجة "
          "صريحة لكل حالة.")
_THINKING = ("تفكير: التعلم الآلي يحتاج بيانات ونموذجا ودالة "
             "خسارة وتدريبا، ويجب ذكر أنواعه الثلاثة.")
_ULTRA_ANSWER = ("التعلم الآلي هو فرع من الذكاء الاصطناعي يعتمد "
                 "على البيانات لتعلم الأنماط، وأنواعه التعلم "
                 "الموجه وغير الموجه والتعزيزي، وكل نوع له "
                 "استخداماته وقيوده التي يجب فهمها قبل التطبيق، "
                 "علامة-التحقق.")
_OFF_ANSWER = ("التعلم الآلي هو فرع من الذكاء الاصطناعي.")


def _deepthink_stubs(monkeypatch, reasoning_result):
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat_with_reasoning",
        lambda *a, **k: reasoning_result)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda *a, **k: _ULTRA_ANSWER)


def test_ultra_returns_thinking_and_deeper_answer(monkeypatch):
    """§91: Ultra must return its thinking trace AND a
    materially deeper/verified answer — not the OFF answer
    reworded."""
    _no_search(monkeypatch)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        lambda *a, **k: _OFF_ANSWER)
    off = _chat("dt-off", "اشرح لي تعلم الاله", free=True,
                deepthink=False)
    assert off["thinking"] is None, off
    assert off["reply"] == _OFF_ANSWER, off

    _deepthink_stubs(monkeypatch, (_DRAFT, _THINKING, True))
    ultra = _chat("dt-ultra", "اشرح لي تعلم الاله", free=True,
                  deepthink=True, deepthink_effort="ultra")
    assert ultra["thinking"], ultra
    assert "تفكير" in ultra["thinking"], ultra
    assert ultra["deepthink_status"] == "ok", ultra
    assert ultra["deepthink_verified"] is True, ultra
    assert "علامة-التحقق" in ultra["reply"], ultra
    assert ultra["reply"] != off["reply"], (ultra, off)


def test_reasoning_failure_says_so_honestly(monkeypatch):
    """§91: the reasoning model never answers — the reply must
    say DeepThink did not run, not serve a default answer
    after a long wait as if it were DeepThink."""
    _no_search(monkeypatch)
    _deepthink_stubs(monkeypatch, (_DRAFT, None, False))
    body = _chat("dt-fail", "اشرح لي تعلم الاله", free=True,
                 deepthink=True, deepthink_effort="ultra")
    assert body["deepthink_status"] == "reasoning_failed", body
    assert body["deepthink_verified"] is False, body
    assert "التفكير العميق لم يعمل" in body["reply"], body
    assert "نموذج الاستدلال لم يرد" in body["reply"], body


def test_reasoning_without_thinking_says_so_honestly(monkeypatch):
    """§91: the reasoning model answers but returns no usable
    thinking — again an honest note, not a silent default."""
    _no_search(monkeypatch)
    _deepthink_stubs(monkeypatch, (_DRAFT, None, True))
    body = _chat("dt-nt", "اشرح لي تعلم الاله", free=True,
                 deepthink=True, deepthink_effort="high")
    assert body["deepthink_status"] == "no_thinking", body
    assert "التفكير العميق لم يعمل" in body["reply"], body


# --- reversed parentheticals (§91) --------------------------------------

@pytest.mark.parametrize("text,forbidden,expected", [
    ("تعلم الآلة (ال التعلم) هو فرع من الذكاء الاصطناعي.",
     "(ال التعلم)", "تعلم الآلة (Machine Learning) هو فرع"),
    ("تعلم الآلة (Machine التعلم) هو فرع من الذكاء الاصطناعي.",
     "(Machine التعلم)", "تعلم الآلة (Machine Learning) هو فرع"),
    ("التعلم العميق (Deep التعلم) هو فرع من التعلم الآلي.",
     "(Deep التعلم)", "التعلم العميق (Deep Learning) هو فرع"),
    ("تعلم الآلة (Learning تعلم) هو فرع من الذكاء الاصطناعي.",
     "(Learning تعلم)", "تعلم الآلة (Machine Learning) هو فرع"),
    ("Machine التعلم هو فرع من الذكاء الاصطناعي.",
     "Machine التعلم", "Machine Learning هو فرع"),
])
def test_reversed_parentheticals_fixed(text, forbidden, expected):
    """§91: reversed parenthetical fragments — Arabic term
    with its English/original swapped inside the parens,
    including fragments — are repaired to the English term."""
    out = _fix_reversed_tech_phrases(text)
    assert forbidden not in out, out
    assert expected in out, out


@pytest.mark.parametrize("text", [
    "تعلم الآلة (machine learning) هو فرع من الذكاء الاصطناعي.",
    "Deep Learning (التعلم العميق) هو فرع من التعلم الآلي.",
    "التعلم المستمر (continual learning) يحسن النموذج تدريجيا.",
])
def test_legitimate_parentheticals_untouched(text):
    """The repair must not break legitimate parentheticals:
    the correct English term, the Arabic term after its
    English name, and an unrelated term all stay intact."""
    assert _fix_reversed_tech_phrases(text) == text


# --- Search pill (§91) ---------------------------------------------------

def test_search_pill_all_providers_down_is_honest(monkeypatch):
    """§91: Search ON, every provider fails — an honest error
    reply (not silence, not a plain answer), with the failure
    named in the payload. The model is never called: the
    budget is already spent."""
    _no_search(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.fallback_search",
        lambda q, **kwargs: {"provider": None, "results": [],
                   "failed": ["serper", "tavily"]})
    prompts = []

    def _chat_llm(messages, temperature=0.0, **kwargs):
        prompts.append("\n".join(
            str(m.get("content") or "") for m in messages))
        return "should never be the answer"

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _chat_llm)
    body = _chat("se1", "اشرح لي التعلم العميق باختصار", free=True,
                 force_search=True)
    # The free-chat answer call never runs — the honest error
    # returns before it. (Other subsystems may still call the
    # model with JSON prompts, e.g. memory extraction; the
    # free system prompt is what must never appear.)
    assert not any("friendly, helpful general assistant" in p
                   for p in prompts), prompts
    assert "should never be the answer" not in body["reply"], body
    assert "البحث على الويب لم يعمل" in body["reply"], body
    assert "serper" in body["reply"] and "tavily" in body["reply"]
    search = body["data"]["free_chat"]["search"]
    assert search["used"] is False, search
    assert search["forced"] is True, search
    assert search["failed"] == ["serper", "tavily"], search
    assert search["error"], search


def test_search_pill_one_provider_working_is_grounded(monkeypatch):
    """§91: Search ON, one provider answers — a web-grounded
    answer with sources, not silence and not an ungrounded
    reply."""
    _no_search(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.fallback_search",
        lambda q, **kwargs: {"provider": "tavily",
                   "results": [{"title": "Deep learning",
                                "link": "https://example.com/dl",
                                "snippet": "Deep learning is a "
                                           "subset of ML.",
                                "content": "Deep learning is a "
                                           "subset of ML."}],
                   "failed": ["serper"]})
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda *a, **k: "التعلم العميق فرع من تعلم الآلة.")
    body = _chat("se2", "اشرح لي التعلم العميق باختصار", free=True,
                 force_search=True)
    assert "التعلم العميق فرع" in body["reply"], body
    free_chat = body["data"]["free_chat"]
    assert free_chat["grounded"] is True, free_chat
    assert free_chat["source"] == "web search", free_chat
    assert free_chat["search"]["used"] is True, free_chat
    assert free_chat["search"]["provider"] == "tavily", free_chat
    assert free_chat["search"]["sources"], free_chat


def test_search_wins_over_documents(monkeypatch):
    """§91 (§86 design): both pills ON — the answer comes from
    web search, not the library, and carries the web-search
    grounding so the UI says so."""
    _no_search(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.fallback_search",
        lambda q, **kwargs: {"provider": "tavily",
                   "results": [{"title": "Deep learning",
                                "link": "https://example.com/dl",
                                "snippet": "Deep learning is a "
                                           "subset of ML.",
                                "content": "Deep learning is a "
                                           "subset of ML."}],
                   "failed": []})
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda *a, **k: "التعلم العميق فرع من تعلم الآلة.")
    body = _chat("se3", "اشرح لي التعلم العميق باختصار", free=True,
                 force_search=True, use_documents=True)
    free_chat = body["data"]["free_chat"]
    assert free_chat.get("needs_documents") is False, free_chat
    assert free_chat["source"] == "web search", free_chat
    assert free_chat["search"]["used"] is True, free_chat
