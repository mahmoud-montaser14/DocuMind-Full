"""§102 — tutor DeepThink stale topic, thinking sanitizing,
check-question consistency, and the search-failure honest
fallback (live-verify 2026-12-08 on 5de18eb, checks 3 + 5).

Item 1 — one chat, three tutor turns: DL, then quantum
computing, then "ما الفرق بين التعلم العميق والتعلم الآلي؟
ولماذا ينجح التعلم العميق مع الصور؟" with DeepThink high.
Live, turn 3's thinking AND answer were about the PREVIOUS
question (quantum computing) while the badge claimed grounded
and the 5 sources were correct for the question asked. Cause
(reproduced before fixing): classify_message's `topic or
session_topic` fallback — a comparison question yields no
extractable topic, so the stale session topic rode into
_node_explain while fallback_search ran on the raw message.
Fix: a substantive new question names its own topic; the
session topic is inherited ONLY by a genuine follow-up with
no new subject matter.

Item 2 — expanded thinking blocks leaked raw English internal
instructions ("Return only JSON", "Read source notes… Output
JSON only"), and a failed reasoning attempt still showed a
thinking block of instruction text next to the honesty note.
Fix: the merged thinking is sanitised against the instructions
sent (never against the question or the notes, which real
reasoning may restate), and a thinking block is surfaced only
when DeepThink actually ran OK.

Item 3 — the check question appeared only in live check 1:
after it, the 1-question check quiz sat active in the
persisted state, so every later explain turn hit
"tutor_check_question_skipped". Fix: check quizzes are tagged
at creation, and a new explain turn on a different topic
retires an unanswered leftover check quiz and asks a fresh
one. A real student-requested quiz is never retired.

Item 4 — tutor + بحث on an invented concept ("الفلورنتيك
الزمكاني"): the search honestly failed, but the fallback was
the same generic template with no admission of no results and
no check question. Fix: a forced search that finds nothing,
with no note to ground the turn, answers with an explicit
"no results" admission in the message's language plus a
source-free bank check question — never the template, never a
model-memory guess about the invented concept.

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
    _EXPLAIN_CACHE, classify_message, clear_sessions, get_session,
)
from problem3_agent.app import router as agent_router

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)

DL_RESULTS = {
    "provider": "tavily",
    "results": [
        {"title": "Deep learning — Wikipedia",
         "link": "https://en.wikipedia.org/wiki/Deep_learning",
         "snippet": "Deep learning uses neural networks.",
         "content": "Deep learning is a subset of machine learning "
                    "using neural networks with many layers. It works "
                    "well with images because the layers learn visual "
                    "features."},
    ],
    "failed": [],
}

QC_RESULTS = {
    "provider": "tavily",
    "results": [
        {"title": "Quantum computing — Wikipedia",
         "link": "https://en.wikipedia.org/wiki/Quantum_computing",
         "snippet": "Quantum computing uses qubits.",
         "content": "Quantum computing uses qubits, superposition "
                    "and entanglement."}],
    "failed": [],
}

DL_VS_ML_RESULTS = {
    "provider": "tavily",
    "results": [
        {"title": "Deep learning vs machine learning",
         "link": "https://example.com/dl-vs-ml",
         "snippet": "Deep learning is a subset of machine learning.",
         "content": "Deep learning is a subset of machine learning "
                    "using neural networks with many layers. It works "
                    "well with images because the layers learn visual "
                    "features."}],
    "failed": [],
}

EMPTY_SEARCH = {"provider": None, "results": [], "failed": []}

ECHO_THINKING = (
    "Return JSON with keys definition, key_points, example, "
    "common_mistake. Read source notes (web search) and use "
    "only that information. Output JSON only.")

REAL_REASONING = (
    "The student asks how deep learning differs from machine "
    "learning. I need to compare the two: machine learning is "
    "the broader field, while deep learning is a subset that "
    "uses layered networks. The image question hinges on "
    "feature learning — layered networks build up from edges "
    "to shapes. So I will start with the subset relation, then "
    "explain why layers help with images.")

SOURCE_WORDS = ("المصادر", "المصدر", "وفقًا", "وفقا",
                "المذكور", "المذكورة", "source", "sources")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    clear_sessions()
    free_router_module._LLM_CACHE.clear()
    free_router_module._DOC_CACHE.clear()
    _EXPLAIN_CACHE.clear()
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    yield
    clear_sessions()
    free_router_module._LLM_CACHE.clear()
    free_router_module._DOC_CACHE.clear()
    _EXPLAIN_CACHE.clear()


def _chat(session_id, message, **kwargs):
    body = {"session_id": session_id, "message": message}
    body.update(kwargs)
    r = client.post("/agent/chat", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def _search_for(query, **kwargs):
    if "كموم" in query:
        return QC_RESULTS
    if "الفرق" in query:
        return DL_VS_ML_RESULTS
    return DL_RESULTS


def _verify_all_true(text):
    after = text.split("Sentences:", 1)[1]
    lines = [ln for ln in after.splitlines()
             if ln.split(".")[0].strip().isdigit()]
    return json.dumps({"verdicts": [True] * len(lines)})


def _quiz_verify_ok():
    return json.dumps({"answers": [0], "has_correct": [True]})


def _actions(body):
    return [t["action"] for t in body.get("trace", [])]


def _explain_json(definition):
    return json.dumps({
        "definition": definition,
        "key_points": ["Point one.", "Point two."],
        "example": "An example.",
        "common_mistake": "A common mistake."})


def _fake_chat_topic_echo(messages, temperature=0.0, max_tokens=None,
                          min_interval=None, exclude=None, **kwargs):
    """Explain echoes the Topic: line it was sent, so the routed
    topic is directly observable in the reply; verification
    passes everything; quiz generation fails so the check
    question falls back to the deterministic bank."""
    text = "\n".join(m["content"] for m in messages)
    if "For each numbered sentence below" in text:
        return _verify_all_true(text)
    if "Explain the topic below" in text:
        topic = text.split("Topic:", 1)[1].strip().splitlines()[0]
        return _explain_json(f"Explanation about [{topic}].")
    if "Answer each multiple-choice" in text:
        return _quiz_verify_ok()
    if "multiple-choice questions" in text:
        raise RuntimeError("quiz generation down (bank fallback)")
    raise AssertionError("unexpected LLM call: " + text[:120])


def _fake_reasoning_topic_echo(thinking):
    def _fake(messages, fallback_instruction=None, deadline=None,
              temperature=0.0, max_tokens=None, min_interval=None,
              timeout_s=None, max_attempts=None, exclude=None,
              **kwargs):
        text = "\n".join(m["content"] for m in messages)
        topic = text.split("Topic:", 1)[1].strip().splitlines()[0] \
            if "Topic:" in text else "?"
        data = json.loads(_explain_json(
            f"Explanation about [{topic}]."))
        think = thinking.replace("{topic}", topic)
        return json.dumps(data), think, True

    return _fake


# --- Item 1: the stale topic -----------------------------------------


def test_three_turn_live_sequence_tracks_current_question(monkeypatch):
    """The live failure, reproduced as a test: the exact
    3-turn sequence (DL, quantum computing, then the DL-vs-ML
    comparison with DeepThink high). Turn 3's explanation AND
    thinking must track the CURRENT question — not the previous
    turn's topic — while the search sources stay correct for
    it, and the turn gets its own check question."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search_for)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat_topic_echo)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat_with_reasoning",
        _fake_reasoning_topic_echo("thinking about [{topic}]"))
    sid = "t102-1"
    b1 = _chat(sid, "اشرح لي التعلم العميق باختصار",
               mode="tutor", force_search=True)
    assert b1["intent"] == "explain_topic", b1
    assert "السؤال 1:" in b1["reply"], b1
    b2 = _chat(sid, "اشرح لي الحوسبة الكمومية باختصار",
               mode="tutor", force_search=True)
    assert b2["intent"] == "explain_topic", b2
    # Turn 2 moved on: a FRESH check question (Item 3), not a
    # skip of the turn-1 leftover.
    assert "السؤال 1:" in b2["reply"], b2
    b3 = _chat(sid, "ما الفرق بين التعلم العميق والتعلم الآلي؟ "
                    "ولماذا ينجح التعلم العميق مع الصور؟",
               mode="tutor", force_search=True,
               deepthink=True, deepthink_effort="high")
    assert b3["intent"] == "explain_topic", b3
    # The routed topic is the CURRENT question, not quantum
    # computing: the explanation, the heading and the thinking
    # all name deep learning vs machine learning.
    exp = b3["data"]["explanation"]
    assert "كموم" not in exp["topic"], exp
    assert "كموم" not in exp["definition"], exp
    assert "التعلم العميق" in exp["definition"], exp
    assert "كموم" not in (b3.get("thinking") or ""), b3
    assert "التعلم العميق" in (b3.get("thinking") or ""), b3
    assert b3["deepthink_status"] == "ok", b3
    # The search still ran on the raw question: correct sources.
    sources = b3["data"]["free_chat"]["search"]["sources"]
    assert [s["title"] for s in sources] == [
        "Deep learning vs machine learning"], sources
    assert b3["grounding"]["grounded"] is True, b3
    # And the turn gets its own check question (Item 3).
    assert "السؤال 1:" in b3["reply"], b3


def test_comparison_question_names_own_topic(monkeypatch):
    """An unlisted comparison question after a session on
    another topic: the message names its own subject — the
    reply is about the comparison, never the session topic."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat_topic_echo)
    sid = "t102-2"
    _chat(sid, "اشرح لي التعلم العميق", mode="tutor")
    body = _chat(
        sid, "What is the difference between quantum computing "
             "and classical computing?",
        mode="tutor")
    assert body["intent"] == "explain_topic", body
    exp = body["data"]["explanation"]
    assert "quantum computing" in exp["definition"].lower(), exp
    assert "التعلم العميق" not in exp["definition"], exp


def test_why_question_names_own_topic(monkeypatch):
    """An unlisted "why" question after a session on another
    topic: same rule — the question is its own topic."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat_topic_echo)
    sid = "t102-3"
    _chat(sid, "اشرح لي الحوسبة الكمومية", mode="tutor")
    body = _chat(sid, "لماذا تنجح الشبكات العصبية مع الصور؟",
                 mode="tutor")
    assert body["intent"] == "explain_topic", body
    exp = body["data"]["explanation"]
    assert "الشبكات العصبية" in exp["definition"], exp
    assert "كموم" not in exp["definition"], exp


def test_follow_up_explain_more_inherits_session_topic(monkeypatch):
    """The other side of the rule: a genuine follow-up with no
    new subject matter ("اشرح أكتر") DOES inherit the session
    topic — the explanation stays on the current topic."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat_topic_echo)
    sid = "t102-4"
    _chat(sid, "اشرح لي التعلم العميق", mode="tutor")
    body = _chat(sid, "اشرح أكتر", mode="tutor")
    assert body["intent"] == "explain_topic", body
    assert "التعلم العميق" in body["data"]["explanation"]["topic"], \
        body


def test_resolve_topic_follow_ups_and_new_subjects():
    """Unit level: the follow-up / new-subject distinction, in
    both languages, without an LLM. A follow-up names nothing
    new (inherit); a substantive question names its own
    subject (the message itself). Bare continuations ("كمل",
    "وإيه كمان") carry no intent keyword, so they reach the
    resolver through the LLM-router path, not the keyword
    path — they are tested against _resolve_topic directly."""
    from problem3_agent.agent import _resolve_topic

    session = {"last_topic": "التعلم العميق"}
    for follow_up in ("اشرح أكتر", "اشرحه", "explain more",
                      "اعمل خطة", "اختبرني"):
        intent, topic, _ = classify_message(follow_up, session)
        assert topic == "التعلم العميق", (follow_up, intent, topic)
    for bare in ("كمل", "وإيه كمان", "I don't understand"):
        assert _resolve_topic("", bare, "التعلم العميق") \
            == "التعلم العميق", bare
    for new_subject in (
            "ما الفرق بين التعلم العميق والتعلم الآلي؟",
            "Why does deep learning work well with images?",
            "لماذا تنجح الشبكات العصبية مع الصور؟",
            "اشرح لي الحوسبة الكمومية"):
        _intent, topic, _ = classify_message(new_subject, session)
        assert "التعلم العميق" not in topic or "الفرق" in topic, \
            (new_subject, topic)
        assert topic == new_subject or "الحوسبة الكمومية" in topic, \
            (new_subject, topic)


def test_llm_router_null_topic_uses_message_and_follow_up_inherits(
        monkeypatch):
    """The LLM-router fallback: when the LLM routes an intent
    but returns no topic, a substantive message is its own
    topic — while a vague follow-up still inherits. The LLM
    router is stubbed; no real call happens."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat_topic_echo)
    monkeypatch.setattr(
        "problem3_agent.agent._llm_classify",
        lambda message, session: ("explain_topic", ""))
    sid = "t102-6"
    _chat(sid, "اشرح لي التعلم العميق", mode="tutor")
    # Turn 1's check question is active: a message with no
    # strong intent would be graded as its answer, never
    # routed — answer it first so the next turn routes freely.
    graded = _chat(sid, "a", mode="tutor")
    assert graded["intent"] == "evaluate_answer", graded
    body = _chat(
        sid, "The difference between deep learning and machine "
             "learning confuses me",
        mode="tutor")
    assert body["intent"] == "explain_topic", body
    assert "deep learning" in \
        body["data"]["explanation"]["definition"].lower(), body
    assert "التعلم العميق" not in \
        body["data"]["explanation"]["definition"], body
    graded = _chat(sid, "a", mode="tutor")
    assert graded["intent"] == "evaluate_answer", graded
    body = _chat(sid, "I don't understand", mode="tutor")
    assert body["intent"] == "explain_topic", body
    # …and inherits the CURRENT session topic — which is now
    # the difference question from the previous turn, not the
    # turn-1 topic: "I don't understand" refers to what was
    # just being discussed.
    assert "The difference between deep learning and machine " \
        "learning confuses me" in \
        body["data"]["explanation"]["definition"], body


def test_greeting_and_bare_topic_unchanged():
    """Regression guards: a greeting never inherits a topic,
    and a bare topic still asks what to do with it."""
    session = {"last_topic": "التعلم العميق"}
    intent, topic, _ = classify_message("مرحبا", session)
    assert intent == "greeting" and topic == "", (intent, topic)
    intent, topic, _ = classify_message("quantum computing", {})
    assert intent == "clarify", intent
    assert topic == "quantum computing", topic


# --- Item 2: thinking sanitizing --------------------------------------


def test_tutor_deepthink_echo_only_thinking_becomes_no_thinking(
        monkeypatch):
    """A grounded DeepThink turn whose reasoning is ONLY an echo
    of the prompt/system instructions: no thinking block is
    surfaced, the status is no_thinking, and the reply says so
    honestly — the explanation itself still stands."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: DL_RESULTS)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat_with_reasoning",
        lambda *a, **k: (_explain_json(
            "التعلم العميق يستخدم الشبكات العصبية."),
            ECHO_THINKING, True))
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat_topic_echo)
    body = _chat("t102-8", "اشرح لي التعلم العميق باختصار",
                 mode="tutor", force_search=True, deepthink=True)
    assert body["intent"] == "explain_topic", body
    assert body["thinking"] is None, body
    assert body["deepthink_status"] == "no_thinking", body
    assert "التفكير العميق لم يعمل" in body["reply"], body
    assert "الشبكات العصبية" in body["reply"], body
    for fragment in ("Return JSON", "Read source notes",
                     "Output JSON only"):
        assert fragment not in (body.get("thinking") or ""), body
        assert fragment not in body["reply"], body


def test_tutor_deepthink_real_reasoning_survives(monkeypatch):
    """Real reasoning — meta vocabulary, a comparison, a plan
    for the answer — survives the sanitizer untouched, with
    status ok. It restates the question and the note's ideas,
    which is reasoning about them, not an echo."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: DL_VS_ML_RESULTS)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat_with_reasoning",
        lambda *a, **k: (_explain_json(
            "التعلم العميق فرع من تعلم الآلة."),
            REAL_REASONING, True))
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat_topic_echo)
    body = _chat("t102-9", "ما الفرق بين التعلم العميق والتعلم "
                            "الآلي؟",
                 mode="tutor", force_search=True, deepthink=True)
    assert body["intent"] == "explain_topic", body
    assert body["thinking"] == REAL_REASONING, body
    assert body["deepthink_status"] == "ok", body


def test_tutor_deepthink_mixed_echo_sentence_dropped(monkeypatch):
    """One paragraph of real reasoning plus one echo sentence:
    the echo sentence is dropped, the real reasoning survives
    whole."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: DL_VS_ML_RESULTS)
    mixed = (REAL_REASONING + "\n\nReturn JSON with keys "
             "definition, key_points, example, common_mistake.")
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat_with_reasoning",
        lambda *a, **k: (_explain_json(
            "التعلم العميق فرع من تعلم الآلة."), mixed, True))
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat_topic_echo)
    body = _chat("t102-10", "ما الفرق بين التعلم العميق والتعلم "
                             "الآلي؟",
                 mode="tutor", force_search=True, deepthink=True)
    assert body["thinking"] == REAL_REASONING, body
    assert body["deepthink_status"] == "ok", body


def test_free_deepthink_failed_no_thinking_block(monkeypatch):
    """The live medium-effort shape: the reasoning model fails,
    the default chain answers with a think-tag echo of the
    instruction — the reply carries the honesty note and NO
    thinking block, even though a think tag was present."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat_with_reasoning",
        lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("reasoning model down")))
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda *a, **k: ("<think>Return only JSON. Think step by "
                         "step about the question.</think>Paris is "
                         "the capital of France."))
    body = _chat("t102-11", "What is the capital of France?",
                 mode="free", deepthink=True)
    assert body["deepthink_status"] == "reasoning_failed", body
    assert body["thinking"] is None, body
    assert "DeepThink did not run" in body["reply"], body
    assert body["reply"].startswith("Paris is the capital"), body


def test_free_deepthink_real_thinking_survives(monkeypatch):
    """Free chat DeepThink with real reasoning: the thinking
    block is surfaced with status ok (the sanitizer must not
    eat genuine reasoning that happens to mention the
    question)."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat_with_reasoning",
        lambda *a, **k: ("Paris is the capital of France.",
                         "The user asks for the capital of France. "
                         "I recall Paris is the capital — I should "
                         "answer directly in the user's language.",
                         True))
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda *a, **k: "Paris is the capital of France.")
    body = _chat("t102-12", "What is the capital of France?",
                 mode="free", deepthink=True)
    assert body["deepthink_status"] == "ok", body
    assert body["thinking"] is not None, body
    assert "The user asks for the capital of France" in \
        body["thinking"], body


# --- Item 3: check-question consistency -------------------------------


def test_check_question_fresh_each_new_topic(monkeypatch):
    """Explain → check question → a NEW explain on a different
    topic without answering → a FRESH check question for the
    new explanation, not a skip. The leftover is retired
    (traced) and replaced."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat_topic_echo)
    sid = "t102-13"
    b1 = _chat(sid, "اشرح لي التعلم العميق", mode="tutor")
    assert "السؤال 1:" in b1["reply"], b1
    quiz1 = get_session(sid)["current_quiz"]
    assert quiz1["origin"] == "check", quiz1
    b2 = _chat(sid, "اشرح لي الحوسبة الكمومية", mode="tutor")
    assert "السؤال 1:" in b2["reply"], b2
    assert "tutor_check_question_retired" in _actions(b2), \
        b2["trace"]
    quiz2 = get_session(sid)["current_quiz"]
    assert quiz2["origin"] == "check", quiz2
    assert quiz2["topic"] != quiz1["topic"], (quiz1, quiz2)
    b3 = _chat(sid, "اشرح لي نظرية الألعاب", mode="tutor")
    assert "السؤال 1:" in b3["reply"], b3


def test_real_quiz_preserved_by_free_explain(monkeypatch):
    """§97, still enforced: a REAL student-requested quiz is
    never retired by a free explain turn — the explanation
    stands alone, the quiz survives untouched, and the next
    answer grades the real quiz, not a check quiz."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat_topic_echo)
    sid = "t102-14"
    b1 = _chat(sid, "اختبرني في التعلم العميق", mode="tutor")
    assert "السؤال 1:" in b1["reply"], b1
    quiz1 = get_session(sid)["current_quiz"]
    assert "origin" not in quiz1, quiz1
    assert quiz1["topic"] == "التعلم العميق", quiz1
    b2 = _chat(sid, "اشرح لي الحوسبة الكمومية", mode="tutor")
    # No check question appended mid-quiz — the explanation
    # stands alone and the real quiz survives.
    assert "السؤال 1:" not in b2["reply"], b2
    assert "tutor_check_question_skipped" in _actions(b2), \
        b2["trace"]
    quiz2 = get_session(sid)["current_quiz"]
    assert quiz2["topic"] == "التعلم العميق", quiz2
    assert quiz2["current_index"] == 0, quiz2
    # The next answer grades the REAL quiz (index advances).
    b3 = _chat(sid, "a", mode="tutor")
    assert b3["intent"] == "evaluate_answer", b3
    assert get_session(sid)["current_quiz"]["current_index"] == 1


def test_same_topic_follow_up_keeps_check_question(monkeypatch):
    """A follow-up on the SAME topic keeps its check question:
    the student may still answer it, so nothing is retired and
    no fresh question is asked."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat_topic_echo)
    sid = "t102-15"
    b1 = _chat(sid, "اشرح لي التعلم العميق", mode="tutor")
    assert "السؤال 1:" in b1["reply"], b1
    b2 = _chat(sid, "اشرح أكتر", mode="tutor")
    assert "السؤال 1:" not in b2["reply"], b2
    assert "tutor_check_question_skipped" in _actions(b2), \
        b2["trace"]
    quiz = get_session(sid)["current_quiz"]
    assert quiz["origin"] == "check", quiz
    assert quiz["current_index"] == 0, quiz


# --- Item 4: search-failure honest fallback ---------------------------


def test_tutor_search_empty_invented_topic_admits_no_results(
        monkeypatch):
    """Invented concept, empty search, LLM available (it WOULD
    explain from memory): the reply is an explicit admission
    that no results were found — not the generic template, not
    a model-memory guess — with a source-free check question."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat_topic_echo)
    body = _chat("t102-16", "اشرح لي الفلورنتيك الزمكاني باختصار",
                 mode="tutor", force_search=True)
    assert body["intent"] == "explain_topic", body
    assert body["mode"] == "search-no-results", body
    assert "لم أجد أي نتائج" in body["reply"], body
    assert "الفلورنتيك الزمكاني" in body["reply"], body
    assert "هو الموضوع الذي سألت عنه" not in body["reply"], body
    assert body["data"]["explanation"]["grounded"] is False, body
    assert body["grounding"]["grounded"] is False, body
    assert body["data"].get("free_chat") is None, body
    for word in SOURCE_WORDS:
        assert word not in body["reply"], (word, body["reply"])
    assert "السؤال 1:" in body["reply"], body
    assert "tutor_search_no_results" in _actions(body), \
        body["trace"]


def test_tutor_search_raising_invented_topic_admits_no_results(
        monkeypatch):
    """Same, but the search RAISES instead of returning empty:
    the admission is identical — a failed search is a failed
    search, and the template never answers for it."""
    def _boom(query, **kwargs):
        raise RuntimeError("all providers down")

    monkeypatch.setattr("problem3_agent.agent.fallback_search", _boom)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat_topic_echo)
    body = _chat("t102-17", "اشرح لي الفلورنتيك الزمكاني باختصار",
                 mode="tutor", force_search=True)
    assert body["mode"] == "search-no-results", body
    assert "لم أجد أي نتائج" in body["reply"], body
    assert "هو الموضوع الذي سألت عنه" not in body["reply"], body
    assert "السؤال 1:" in body["reply"], body


def test_tutor_search_empty_with_note_still_grounds(monkeypatch):
    """The distinction: an empty search WITH a grounding note
    still explains from the note — the admission is only for
    the nothing-to-explain-from turn."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr(
        "problem3_agent.agent._retrieve_grounding",
        lambda state, topic: {
            "key": "invented concept note",
            "text": "The flornetic concept is a classroom example "
                    "about invented terms.",
            "doc_id": ""})
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat_topic_echo)
    body = _chat("t102-18", "اشرح لي الفلورنتيك الزمكاني باختصار",
                 mode="tutor", force_search=True)
    assert body["mode"] == "llm", body
    assert "لم أجد أي نتائج" not in body["reply"], body
    exp = body["data"]["explanation"]
    assert exp["grounded"] is True, exp
    assert exp["source"] == "invented concept note", exp


def test_tutor_search_empty_english_admits_in_english(monkeypatch):
    """The admission follows the message's language: an English
    question gets an English admission, not the template."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kw: EMPTY_SEARCH)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat_topic_echo)
    body = _chat("t102-19", "Explain flornetic spacetime",
                 mode="tutor", force_search=True)
    assert body["mode"] == "search-no-results", body
    assert "found no results" in body["reply"], body
    assert "is the topic you asked about" not in body["reply"], body
    assert "السؤال 1:" in body["reply"] or \
        "Question 1:" in body["reply"], body
