"""§106 worker C — tutor learn-path teaches the requested topic +
invented-concept relevance gate (live-verify 2026-12-08 on c1734b2,
?v=105).

Live failure (1) — tutor learn-path on linear algebra gave a staged
plan whose content was generic school algebra (variables/constants,
linear equations): no vectors, matrices, or eigenvalues. The free-chat
path got the same request right. Cause (see the worker-C spec in
hidden_files/section106/): extract_topic/canonical_topic truncate a
qualified topic to its known head ("الجبر الخطي" -> "الجبر"), the
roadmap prompt carries only `Topic: {topic}` (the request itself is
dropped), and each stage is taught standalone with the parent topic
nowhere in the message, the state, or the explain prompt.

Live failure (2) — tutor + بحث on the invented "الفلورنتيك الزمكاني"
defined it as if real (4D spacetime) with 5 sources + the web-search
badge and no admission. Cause: _node_explain treats ANY non-empty
search result as grounding; the §102 no-results branch only fires on
ZERO results, and search returns something for almost anything.
Fix: an evidence gate — the retrieved passages must actually evidence
the queried concept (term tokens vs. passage tokens, never a list of
invented words) — else the §102 admission path runs instead.

Topics are UNLISTED (not in EXPLAIN_BANK / QUIZ_BANK, not linear
algebra, not deep learning, not quantum computing) — intent-based
behaviour, proven on topics the banks never saw. Invented terms are
this worker's own ("الفلزانت الكمومية", "الهندسة الفلورنتيكية") plus
the live one ("الفلورنتيك الزمكاني") as the regression case.

No LLM key needed: the model and the search are stubbed.
"""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent import free_router as free_router_module
from problem3_agent.agent import (
    _EXPLAIN_CACHE, classify_message, clear_sessions, get_session,
    reset_search_cache_wide_for_tests,
)
from problem3_agent.app import router as agent_router
from problem3_agent.tools import canonical_topic, extract_topic

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)

EMPTY_SEARCH = {"provider": None, "results": [], "failed": []}

# --- Real topics (unlisted) and their real concepts ------------------
# Differential geometry: curves, surfaces, Gaussian curvature,
# geodesics. Organic chemistry: hydrocarbons, functional groups,
# organic reactions, aromatic compounds. Analytic number theory:
# primes, congruences, zeta. Numerical analysis: errors, numerical
# equation solving, numerical integration.

DIFFGEOM_STAGES = [
    {"name": "المنحنيات في الفضاء",
     "goal": "تصف منحنى بطول القوس والانحناء"},
    {"name": "السطوح والمعاملات",
     "goal": "تصف سطحًا بمعاملاته"},
    {"name": "الانحناء الغاوسي",
     "goal": "تحسب انحناء سطح عند نقطة"},
    {"name": "الجيوديسيات",
     "goal": "تجد أقصر مسار على سطح"},
    {"name": "التطبيقات",
     "goal": "تطبق الهندسة التفاضلية على مشكلة حقيقية"},
]

ORGCHEM_STAGES = [
    {"name": "الهيدروكربونات",
     "goal": "تصنف الهيدروكربونات وتسميها"},
    {"name": "المجموعات الوظيفية",
     "goal": "تعرف المجموعة الوظيفية في مركب"},
    {"name": "التفاعلات العضوية",
     "goal": "تتوقع ناتج تفاعل عضوي بسيط"},
    {"name": "المركبات العطرية",
     "goal": "تفسر استقرار الحلقة العطرية"},
]

NUMBERTHEORY_STAGES = [
    {"name": "القسمة والأعداد الأولية",
     "goal": "تختبر أولية عدد"},
    {"name": "التطابقات",
     "goal": "تحل تطابقًا خطيًا"},
    {"name": "الدوال العددية",
     "goal": "تحسب دالة عددية"},
    {"name": "نظرية الأعداد التحليلية",
     "goal": "تربط توزيع الأعداد الأولية بدالة زيتا"},
]

NUMERICAL_STAGES = [
    {"name": "الأخطاء والدقة",
     "goal": "تقدر خطأ حساب عددي"},
    {"name": "حل المعادلات عدديًا",
     "goal": "تحل معادلة بطريقة عددية"},
    {"name": "التكامل العددي",
     "goal": "تقرب تكاملًا بقاعدة عددية"},
    {"name": "المعادلات التفاضلية عدديًا",
     "goal": "تقرب حل معادلة تفاضلية"},
]

ORGCHEM_STAGES_EN = [
    {"name": "Hydrocarbons", "goal": "classify and name hydrocarbons"},
    {"name": "Functional groups",
     "goal": "spot the functional group in a compound"},
    {"name": "Organic reactions",
     "goal": "predict a simple organic reaction product"},
    {"name": "Aromatic compounds",
     "goal": "explain aromatic ring stability"},
]

ROADMAP_BY_TOPIC = {
    "الهندسة التفاضلية": DIFFGEOM_STAGES,
    "الكيمياء العضوية": ORGCHEM_STAGES,
    "نظرية الأعداد": NUMBERTHEORY_STAGES,
    "نظرية الأعداد التحليلية": NUMBERTHEORY_STAGES,
    "التحليل العددي": NUMERICAL_STAGES,
    "organic chemistry": ORGCHEM_STAGES_EN,
}

# --- Fixed search results (never echo the query) ---------------------
# Real evidence ABOUT the topic (titles/snippets/content all name the
# topic's own concepts). Irrelevant evidence is about a DIFFERENT
# thing: spacetime for the invented "الفلورنتيك الزمكاني", quantum
# theory for "الفلزانت الكمومية", Florence for "الهندسة الفلورنتيكية".

DIFFGEOM_RESULTS = {
    "provider": "tavily",
    "results": [
        {"title": "الهندسة التفاضلية — ويكيبيديا",
         "link": "https://ar.wikipedia.org/wiki/هندسة_تفاضلية",
         "snippet": "الهندسة التفاضلية تدرس المنحنيات والسطوح "
                    "بأدوات التفاضل والتكامل.",
         "content": "الهندسة التفاضلية فرع يدرس المنحنيات في "
                    "الفضاء والسطوح والمعاملات. الانحناء الغاوسي "
                    "يقيس انحناء سطح عند نقطة، والجيوديسيات هي "
                    "أقصر المسارات على السطح."},
        {"title": "المنحنيات في الفضاء",
         "link": "https://example.com/curves",
         "snippet": "طول القوس والانحناء يصفان منحنى في الفضاء.",
         "content": "المنحنيات في الفضاء توصف بطول القوس "
                    "والانحناء والالتواء."},
    ],
    "failed": [],
}

ORGCHEM_RESULTS = {
    "provider": "tavily",
    "results": [
        {"title": "الكيمياء العضوية — ويكيبيديا",
         "link": "https://ar.wikipedia.org/wiki/كيمياء_عضوية",
         "snippet": "الكيمياء العضوية تدرس مركبات الكربون "
                    "والمجموعات الوظيفية.",
         "content": "الكيمياء العضوية هي كيمياء مركبات الكربون: "
                    "الهيدروكربونات والمجموعات الوظيفية "
                    "والتفاعلات العضوية والمركبات العطرية."},
    ],
    "failed": [],
}

NUMBERTHEORY_RESULTS = {
    "provider": "tavily",
    "results": [
        {"title": "نظرية الأعداد التحليلية",
         "link": "https://example.com/analytic-number-theory",
         "snippet": "نظرية الأعداد التحليلية تربط توزيع الأعداد "
                    "الأولية بدالة زيتا.",
         "content": "نظرية الأعداد التحليلية تدرس الأعداد الأولية "
                    "بأدوات التحليل: التطابقات والدوال العددية "
                    "ودالة زيتا وتوزيع الأعداد الأولية."},
    ],
    "failed": [],
}

ENGLISH_NUMERICAL_RESULTS = {
    "provider": "tavily",
    "results": [
        {"title": "Numerical analysis — Wikipedia",
         "link": "https://en.wikipedia.org/wiki/Numerical_analysis",
         "snippet": "Numerical analysis is the study of algorithms "
                    "for numerical approximation.",
         "content": "Numerical analysis studies algorithms for "
                    "solving equations numerically, numerical "
                    "integration, and differential equations."},
    ],
    "failed": [],
}

# Irrelevant evidence: about spacetime — NOT about any invented term.
SPACETIME_RESULTS = {
    "provider": "tavily",
    "results": [
        {"title": "الزمكان — ويكيبيديا",
         "link": "https://ar.wikipedia.org/wiki/زمكان",
         "snippet": "الزمكان هو نسيج رباعي الأبعاد يجمع المكان "
                    "والزمان.",
         "content": "الزمكان في النسبية هو البنية رباعية الأبعاد "
                    "التي تجمع أبعاد المكان الثلاثة مع الزمان. "
                    "الجاذبية انحناء في الزمكان."},
        {"title": "النسبية العامة والزمكان",
         "link": "https://example.com/spacetime",
         "snippet": "الزمكان ينحني حول الكتل.",
         "content": "حسب النسبية العامة، الكتلة تنحني الزمكان "
                    "من حولها."},
    ],
    "failed": [],
}

# Irrelevant evidence: about quantum theory — NOT about "الفلزانت".
QUANTUM_THEORY_RESULTS = {
    "provider": "tavily",
    "results": [
        {"title": "النظرية الكمومية — ويكيبيديا",
         "link": "https://ar.wikipedia.org/wiki/ميكانيكا_الكم",
         "snippet": "النظرية الكمومية تصف سلوك الجسيمات على "
                    "المقياس الذري.",
         "content": "النظرية الكمومية هي نظرية فيزيائية تصف "
                    "الجسيمات الذرية ودالة الموجة والقياس الكمومي."},
    ],
    "failed": [],
}

# Irrelevant evidence: about Florence, Italy — NOT about any geometry.
FLORENCE_RESULTS = {
    "provider": "tavily",
    "results": [
        {"title": "فلورنسا — ويكيبيديا",
         "link": "https://ar.wikipedia.org/wiki/فلورنسا",
         "snippet": "فلورنسا مدينة إيطالية عاصمة توسكانا ومهد "
                    "النهضة.",
         "content": "فلورنسا مدينة في إيطاليا، عاصمة إقليم "
                    "توسكانا، اشتهرت في عصر النهضة بالفن "
                    "والعمارة."},
    ],
    "failed": [],
}

PROMPTS = []
SEARCH_QUERIES = []


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    clear_sessions()
    free_router_module._LLM_CACHE.clear()
    free_router_module._DOC_CACHE.clear()
    _EXPLAIN_CACHE.clear()
    reset_search_cache_wide_for_tests()
    PROMPTS.clear()
    SEARCH_QUERIES.clear()
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    yield
    clear_sessions()
    free_router_module._LLM_CACHE.clear()
    free_router_module._DOC_CACHE.clear()
    _EXPLAIN_CACHE.clear()
    reset_search_cache_wide_for_tests()
    PROMPTS.clear()
    SEARCH_QUERIES.clear()


def _chat(session_id, message, **kwargs):
    body = {"session_id": session_id, "message": message}
    body.update(kwargs)
    r = client.post("/agent/chat", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def _search_for(query, **kwargs):
    SEARCH_QUERIES.append(query)
    if "فلورنتيكية" in query:
        return FLORENCE_RESULTS
    if "فلورنتيك" in query:
        return SPACETIME_RESULTS
    if "فلزانت" in query:
        return QUANTUM_THEORY_RESULTS
    if "الهندسة التفاضلية" in query or "المنحنيات" in query \
            or "السطوح" in query:
        return DIFFGEOM_RESULTS
    if "الكيمياء العضوية" in query or "الهيدروكربونات" in query \
            or "المجموعات الوظيفية" in query:
        return ORGCHEM_RESULTS
    if "نظرية الأعداد" in query:
        return NUMBERTHEORY_RESULTS
    if "التحليل العددي" in query:
        return ENGLISH_NUMERICAL_RESULTS
    return EMPTY_SEARCH


def _explain_json(definition, topic):
    ar = bool(re.search(r"[\u0600-\u06FF]", topic or ""))
    question = ("ما الذي يصفه التعريف الذي تم شرحه؟"
                if ar else
                "What does the definition just taught describe?")
    options = (["تعريف صحيح", "تعريف خاطئ", "تعريف آخر",
                "لا شيء مما سبق"] if ar else
               ["A correct definition", "A wrong definition",
                "Another definition", "None of the above"])
    return json.dumps({
        "definition": definition,
        "key_points": ["Point one.", "Point two."],
        "example": "An example.",
        "common_mistake": "A common mistake.",
        "check_question": {
            "question": question, "options": options, "correct": 0,
            "explanation": "It follows from the definition."}})


def _fake_chat(messages, temperature=0.0, max_tokens=None,
               min_interval=None, exclude=None, **kwargs):
    """Dispatching fake: roadmap (topic-dispatched stages),
    explain (echoes the Topic: line, and the parent topic when
    the prompt carries the §106 learn-path context line),
    quiz generation, and the free-chat learn-path prompts.
    Anything else is an unexpected LLM call and fails loudly —
    the admission turns must make ZERO LLM calls."""
    text = "\n".join(m["content"] for m in messages)
    PROMPTS.append(text)
    if "Plan a zero-to-hero learning path" in text:
        topic = text.split("Topic:", 1)[1].strip().splitlines()[0]
        stages = ROADMAP_BY_TOPIC.get(topic)
        if stages is None:
            en = not re.search(r"[\u0600-\u06FF]", topic or "")
            stages = ([{"name": f"{topic}: basics", "goal": ""},
                       {"name": f"{topic}: core ideas", "goal": ""},
                       {"name": f"{topic}: practice", "goal": ""}]
                      if en else
                      [{"name": f"{topic}: الأساسيات", "goal": ""},
                       {"name": f"{topic}: الأفكار الرئيسية",
                        "goal": ""},
                       {"name": f"{topic}: التطبيق", "goal": ""}])
        return json.dumps({"stages": stages})
    if "Explain the topic below" in text:
        topic = text.split("Topic:", 1)[1].strip().splitlines()[0]
        parent = re.search(
            r"zero-to-hero learning path on '([^']+)'", text)
        if parent:
            definition = (f"Explanation about [{topic}] as a stage "
                          f"of the {parent.group(1)} learning path.")
        else:
            definition = f"Explanation about [{topic}]."
        return _explain_json(definition, topic)
    if "multiple-choice questions" in text:
        return json.dumps({"questions": [{
            "question": "ما الذي يصفه التعريف الذي تم شرحه؟",
            "options": ["تعريف صحيح", "تعريف خاطئ", "تعريف آخر",
                        "لا شيء مما سبق"],
            "correct": 0,
            "explanation": "It follows from the definition."}]})
    if "You are a friendly tutor taking the student from zero " \
            "to hero" in text:
        return ("خطة التعلم: التحليل العددي — 4 مراحل:\n"
                "1. الأخطاء والدقة — تقدر خطأ حساب عددي\n"
                "2. حل المعادلات عدديًا — تحل معادلة بطريقة عددية\n"
                "3. التكامل العددي — تقرب تكاملًا بقاعدة عددية\n"
                "4. المعادلات التفاضلية عدديًا — تقرب حل معادلة "
                "تفاضلية\n\n"
                "الدرس 1: الأخطاء والدقة — تعريف موجز.\n\n"
                "سؤال التحقق: ما الخطأ العددي؟\n"
                "أ) فرق بين القيمة المحسوبة والحقيقية ب) عدد صحيح "
                "ج) نص د) صورة\n\n"
                "الدرس 1 من 4 — رد بـ «كمل» للدرس التالي.")
    raise AssertionError("unexpected LLM call: " + text[:120])


def _actions(body):
    return [t["action"] for t in body.get("trace", [])]


def _answer_check(sid):
    """Answer the active check question with its correct letter,
    read from the session state."""
    quiz = get_session(sid)["current_quiz"]
    q = quiz["questions"][quiz.get("current_index", 0)]
    return _chat(sid, chr(97 + q["correct"]), mode="tutor")


def _evidence_text(results):
    return "\n".join(
        f"{r.get('title', '')} {r.get('snippet', '')} "
        f"{r.get('content', '')}" for r in results["results"])


# --- Problem (1): the topic survives extraction, routing, roadmap ---


def test_extract_topic_keeps_qualifier():
    # A known topic is the HEAD of a longer phrase, not the topic.
    assert extract_topic(
        "عايزك تاخدني من زيرو تو هيرو في الكيمياء العضوية") == \
        "الكيمياء العضوية"
    assert extract_topic("اشرح لي الكيمياء العضوية باختصار") == \
        "الكيمياء العضوية"
    assert extract_topic("اشرح لي الخلية العصبية") == \
        "الخلية العصبية"
    assert extract_topic("Take me from zero to hero in organic "
                         "chemistry") == "organic chemistry"
    # A bare known topic is unchanged — no qualifier invented.
    assert extract_topic("اشرح لي الجبر") == "الجبر"
    assert extract_topic("اشرح لي الكيمياء") == "الكيمياء"
    # The journey marker never becomes the topic.
    assert "صفر" not in extract_topic(
        "عايزك تاخدني من زيرو تو هيرو في الكيمياء العضوية")


def test_canonical_topic_keeps_qualifier():
    assert canonical_topic("الكيمياء العضوية") == "الكيمياء العضوية"
    assert canonical_topic("الكيمياء") == "الكيمياء"
    assert canonical_topic("organic chemistry") == "organic chemistry"
    assert canonical_topic("chemistry") == "chemistry"
    assert canonical_topic("الخلية العصبية") == "الخلية العصبية"


def test_learn_path_routing_keeps_full_topic():
    intent, topic, _ = classify_message(
        "عايزك تاخدني من زيرو تو هيرو في الكيمياء العضوية")
    assert intent == "learn_path"
    assert topic == "الكيمياء العضوية"
    intent, topic, _ = classify_message(
        "عايزك تاخدني من زيرو تو هيرو في الهندسة التفاضلية")
    assert intent == "learn_path"
    assert topic == "الهندسة التفاضلية"
    # English: the qualifier survives even if the routed topic
    # carries the stripped request around it.
    intent, topic, _ = classify_message(
        "Take me from zero to hero in organic chemistry")
    assert intent == "learn_path"
    assert "organic chemistry" in topic


def test_learn_path_roadmap_prompt_carries_full_topic_and_request(
        monkeypatch):
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    sid = "t106-1"
    body = _chat(
        sid, "عايزك تاخدني من زيرو تو هيرو في الكيمياء العضوية",
        mode="tutor")
    assert body["tool"] == "learn_path", body
    # The roadmap call was given the FULL topic and the student's
    # own request — the two things the live failure dropped.
    roadmap_prompts = [p for p in PROMPTS
                       if "Plan a zero-to-hero learning path" in p]
    assert len(roadmap_prompts) == 1, PROMPTS
    assert "الكيمياء العضوية" in roadmap_prompts[0], roadmap_prompts
    assert "عايزك تاخدني من زيرو تو هيرو في الكيمياء العضوية" \
        in roadmap_prompts[0], roadmap_prompts
    assert "Topic: الكيمياء\n" not in roadmap_prompts[0]
    # The roadmap lists this topic's real concepts, stage 1 is
    # taught as part of the parent topic, and nothing generic
    # (no school-algebra stages, no generic template phrase).
    reply = body["reply"]
    assert "خطة التعلم: الكيمياء العضوية" in reply, reply
    assert "1. الهيدروكربونات" in reply, reply
    assert "2. المجموعات الوظيفية" in reply, reply
    assert "المتغيرات والثوابت" not in reply
    assert "المعادلات الخطية" not in reply
    assert "هو الموضوع الذي سألت عنه" not in reply
    assert "Explanation about [الهيدروكربونات] as a stage of the " \
        "الكيمياء العضوية learning path" in reply, reply
    assert "السؤال 1:" in reply, reply
    assert "الدرس 1 من 4" in reply, reply
    lp = get_session(sid)["learn_path"]
    assert lp["topic"] == "الكيمياء العضوية"
    assert len(lp["stages"]) == 4
    assert lp["current"] == 0


def test_learn_path_stage_teaches_parent_topic(monkeypatch):
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search_for)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    sid = "t106-2"
    body = _chat(
        sid, "عايزك تاخدني من زيرو تو هيرو في الهندسة التفاضلية",
        mode="tutor", force_search=True)
    assert body["tool"] == "learn_path", body
    reply = body["reply"]
    # Roadmap + stage 1 are this topic's concepts, not generic maths.
    assert "خطة التعلم: الهندسة التفاضلية" in reply, reply
    assert "1. المنحنيات في الفضاء" in reply, reply
    assert "3. الانحناء الغاوسي" in reply, reply
    assert "4. الجيوديسيات" in reply, reply
    assert "المتغيرات والثوابت" not in reply
    assert "المعادلات الخطية" not in reply
    # Stage 1's explanation names the stage AND its parent topic.
    assert "Explanation about [المنحنيات في الفضاء] as a stage of " \
        "the الهندسة التفاضلية learning path" in reply, reply
    # The stage search was about the stage IN this topic, not the
    # stage alone — the parent topic reached the search query.
    assert any("الهندسة التفاضلية" in q for q in SEARCH_QUERIES), \
        SEARCH_QUERIES
    assert "السؤال 1:" in reply, reply
    assert "الدرس 1 من 5" in reply, reply


def test_learn_path_continuation_advances_on_topic(monkeypatch):
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search_for)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    sid = "t106-3"
    _chat(sid, "عايزك تاخدني من زيرو تو هيرو في الهندسة التفاضلية",
          mode="tutor", force_search=True)
    _answer_check(sid)
    b2 = _chat(sid, "كمل", mode="tutor", force_search=True)
    assert b2["tool"] == "learn_path", b2
    reply = b2["reply"]
    assert "الدرس 2 من 5" in reply, reply
    assert "Explanation about [السطوح والمعاملات] as a stage of " \
        "the الهندسة التفاضلية learning path" in reply, reply
    assert get_session(sid)["learn_path"]["current"] == 1


def test_free_learn_path_still_works(monkeypatch):
    """Regression: the free-chat learn path is untouched by the
    tutor fixes — same request shape, still a staged path with
    real concepts and a progress line."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    sid = "t106-4"
    body = _chat(sid, "Take me from zero to hero in numerical "
                      "analysis", mode="free")
    assert body["tool"] == "free_chat", body
    reply = body["reply"]
    assert "خطة التعلم: التحليل العددي" in reply, reply
    assert "التكامل العددي" in reply, reply
    assert "حل المعادلات عدديًا" in reply, reply
    assert "الدرس 1 من 4" in reply, reply
    assert "هو الموضوع الذي سألت عنه" not in reply


# --- Problem (2): the evidence gate (unit) ---------------------------


def _gate(topic, results):
    """Lazy import: the gate does not exist until the §106 fix
    lands, so importing it at module level would break collection
    pre-fix. A missing import fails the test, not the file."""
    from problem3_agent.agent import _search_evidence_supports
    return _search_evidence_supports(topic, results["results"])


def test_gate_supports_real_evidence():
    assert _gate("الهندسة التفاضلية", DIFFGEOM_RESULTS) is True
    assert _gate("نظرية الأعداد التحليلية",
                 NUMBERTHEORY_RESULTS) is True
    assert _gate("الكيمياء العضوية", ORGCHEM_RESULTS) is True
    # The routed topic can carry the request modifier "باختصار" —
    # a modifier must never be a token the evidence has to contain.
    assert _gate("الهندسة التفاضلية باختصار",
                 DIFFGEOM_RESULTS) is True


def test_gate_rejects_irrelevant_evidence():
    # Spacetime results do not evidence an invented spacetime-ish term.
    assert _gate("الفلورنتيك الزمكاني", SPACETIME_RESULTS) is False
    # Quantum-theory results do not evidence an invented quantum term.
    assert _gate("الفلزانت الكمومية",
                 QUANTUM_THEORY_RESULTS) is False
    # Florence results do not evidence an invented geometry term.
    assert _gate("الهندسة الفلورنتيكية", FLORENCE_RESULTS) is False


def test_gate_tolerates_arabic_plural_and_endings():
    """A singular/plural or ة/ي split must not falsely refuse real
    evidence: 'المتجهات الذاتية' is supported by passages that
    write the singular 'المتجه الذاتي'."""
    singular = {"provider": "tavily",
                "results": [{
                    "title": "المتجه الذاتي",
                    "link": "https://example.com/eigenvector",
                    "snippet": "المتجه الذاتي لتحويل خطي هو متجه "
                               "لا يتغير اتجاهه.",
                    "content": "المتجه الذاتي هو متجه يحافظ على "
                               "اتجاهه تحت التحويل."}],
                "failed": []}
    assert _gate("المتجهات الذاتية", singular) is True


# --- Problem (2): the gate in the tutor turn (HTTP) ------------------


def test_invented_concept_gets_honest_admission(monkeypatch):
    """The live failure: tutor + بحث on 'الفلورنتيك الزمكاني'
    with spacetime results must admit the results are not about
    it — not define it as real with a badge and sources."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search_for)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    sid = "t106-5"
    body = _chat(sid, "اشرح لي الفلورنتيك الزمكاني باختصار",
                 mode="tutor", force_search=True)
    assert body["tool"] == "explain_topic", body
    assert body["mode"] == "search-no-results", body
    reply = body["reply"]
    assert "لا تتحدث عن" in reply, reply
    assert "الفلورنتيك الزمكاني" in reply, reply
    # No grounded-looking definition of the invented concept.
    assert "الأبعاد الأربعة" not in reply
    assert "الزمكان هو" not in reply
    # No badge, no sources: the grounded shape is gone.
    assert "free_chat" not in body.get("data", {}), body
    assert body["data"]["explanation"]["grounded"] is False
    # A source-free check question still follows, and the turn
    # cost zero LLM calls (admission, not generation).
    assert "السؤال 1:" in reply, reply
    assert PROMPTS == [], PROMPTS
    assert "tutor_search_irrelevant" in _actions(body), body["trace"]


def test_second_invented_term_admits(monkeypatch):
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search_for)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    sid = "t106-6"
    body = _chat(sid, "اشرح لي الفلزانت الكمومية باختصار",
                 mode="tutor", force_search=True)
    assert body["mode"] == "search-no-results", body
    assert "لا تتحدث عن" in body["reply"], body
    assert "الفلزانت الكمومية" in body["reply"], body
    assert "دالة الموجة" not in body["reply"]
    assert "free_chat" not in body.get("data", {}), body
    assert PROMPTS == [], PROMPTS
    assert "tutor_search_irrelevant" in _actions(body), body["trace"]


def test_third_invented_term_admits(monkeypatch):
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search_for)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    sid = "t106-7"
    body = _chat(sid, "اشرح لي الهندسة الفلورنتيكية باختصار",
                 mode="tutor", force_search=True)
    assert body["mode"] == "search-no-results", body
    assert "لا تتحدث عن" in body["reply"], body
    assert "الهندسة الفلورنتيكية" in body["reply"], body
    assert "فلورنسا" not in body["reply"]
    assert "النهضة" not in body["reply"]
    assert "free_chat" not in body.get("data", {}), body
    assert PROMPTS == [], PROMPTS


def test_real_obscure_topic_still_grounded(monkeypatch):
    """Control: a real but obscure topic with genuinely-about-it
    results must still get a grounded answer WITH badge+sources,
    not a false admission."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search_for)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    sid = "t106-8"
    body = _chat(sid, "اشرح لي نظرية الأعداد التحليلية باختصار",
                 mode="tutor", force_search=True)
    assert body["tool"] == "explain_topic", body
    assert body["mode"] != "search-no-results", body
    exp = body["data"]["explanation"]
    assert exp["grounded"] is True, exp
    assert "نظرية الأعداد التحليلية" in exp["definition"], exp
    assert "لا تتحدث عن" not in body["reply"]
    assert "لم أجد أي نتائج" not in body["reply"]
    search = body["data"]["free_chat"]["search"]
    assert search["used"] is True
    assert search["sources"], search
    assert PROMPTS, "the grounded turn must call the LLM"
    assert "tutor_search_used" in _actions(body), body["trace"]


def test_cross_language_evidence_passes_gate(monkeypatch):
    """§106 (coordinator correction): an Arabic topic whose
    results come back entirely in English FAILS OPEN — the
    token gate cannot judge relevance across scripts, so it
    passes, as before the gate existed. The worker's first
    version of this test expected an admission here, but that
    contradicts the pre-existing §101 contract
    (test_grounded_but_unverified_web_kept_with_sources:
    English DL_RESULTS ground an Arabic topic) and live search
    returns English sources for Arabic questions all the time.
    The gate fires only when topic and evidence share a script
    and the tokens don't support the topic; a cross-language
    invented term is NOT caught by this gate."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search_for)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    sid = "t106-9"
    body = _chat(sid, "اشرح لي التحليل العددي باختصار",
                 mode="tutor", force_search=True)
    assert body["mode"] != "search-no-results", body
    assert body["tool"] == "explain_topic", body
    assert body["data"]["explanation"]["grounded"] is True, body
    assert "لا تتحدث عن" not in body["reply"]
    assert "لم أجد أي نتائج" not in body["reply"]
    assert PROMPTS, "the grounded turn must call the LLM"


def test_empty_search_still_admits(monkeypatch):
    """§102 regression under the new code: a genuinely empty search
    still gives the ORIGINAL 'no results' wording (not the
    irrelevant-results wording), with zero LLM calls."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    sid = "t106-10"
    body = _chat(sid, "اشرح لي الفلورنتيك الزمكاني باختصار",
                 mode="tutor", force_search=True)
    assert body["mode"] == "search-no-results", body
    assert "لم أجد أي نتائج" in body["reply"], body
    assert "لا تتحدث عن" not in body["reply"], body
    assert PROMPTS == [], PROMPTS
