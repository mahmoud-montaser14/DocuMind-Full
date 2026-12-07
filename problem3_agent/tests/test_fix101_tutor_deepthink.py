"""§101 — tutor + search grounding (live failure 2026-12-07)
and DeepThink working in tutor + writing (user request
2026-12-07, reversing §100).

Item 1 — the live tutor+search failure, reproduced: with
force_search on, the search RAN and grounded the draft, but
verification dropped the definition and the web note's
doc_id ("") took the TEMPLATE branch — a generic ungrounded
answer with no badge, no sources, and a check question citing
sources that were never shown. The fix keeps a web-grounded
explanation that fails verification (grounded, unverified)
instead of the template, and a check question may only cite
sources the answer actually used.

Item 2 — DeepThink in tutor + writing: the explanation /
writing answer is generated through the reasoning model and
the reply surfaces thinking / deepthink_effort /
deepthink_status like _node_free does; effort "low" stays the
plain path.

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
from problem3_agent.agent import _EXPLAIN_CACHE, clear_sessions
from problem3_agent.app import router as agent_router

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)

DL_RESULTS = {
    "provider": "tavily",
    "results": [
        {"title": "Deep learning — Wikipedia",
         "link": "https://en.wikipedia.org/wiki/Deep_learning",
         "snippet": "Deep learning uses neural networks with many layers.",
         "content": "Deep learning is a subset of machine learning "
                    "using neural networks with many layers."},
        {"title": "Deep learning — Britannica",
         "link": "https://www.britannica.com/science/deep-learning",
         "snippet": "Neural networks learn from large amounts of data.",
         "content": "Neural networks learn patterns from large "
                    "amounts of data."},
    ],
    "failed": [],
}

DL_EXPLANATION = {
    "definition": "التعلم العميق هو فرع من تعلم الآلة يستخدم "
                  "شبكات عصبية متعددة الطبقات.",
    "key_points": ["الشبكات العصبية تتعلم من كميات كبيرة من البيانات.",
                   "تستخدم طبقات متعددة لاستخلاص الأنماط."],
    "example": "نموذج يتعرف على الصور بعد تدريبه على آلاف الأمثلة.",
    "common_mistake": "الظن أن التعلم العميق لا يحتاج بيانات كثيرة."}

SOURCE_CITING_QUESTION = {
    "question": "وفقًا للمصادر المذكورة، ما الذي يستخدمه التعلم العميق؟",
    "options": ["شبكات عصبية", "جداول", "خرائط", "لا شيء"],
    "correct": 0,
    "explanation": "المصادر تذكر الشبكات العصبية."}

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


def _search(results):
    return lambda q, **kwargs: results


def _verify_all_true(text):
    after = text.split("Sentences:", 1)[1]
    lines = [ln for ln in after.splitlines()
             if ln.split(".")[0].strip().isdigit()]
    return json.dumps({"verdicts": [True] * len(lines)})


def _quiz_verify_ok():
    return json.dumps({"answers": [0], "has_correct": [True]})


def _actions(body):
    return [t["action"] for t in body.get("trace", [])]


# --- Item 1: tutor + search grounding -------------------------------


def test_tutor_search_verify_drops_core_keeps_grounded(monkeypatch):
    """The live failure, reproduced on the CURRENT code path:
    tutor + force_search on the unlisted live topic, search
    returns results, the explanation is generated from them,
    but verification drops the definition sentence. The answer
    must stay the web-grounded explanation (grounded,
    unverified) — NOT the generic template — and the search
    evidence must ride on the reply so the client badges it
    and lists the sources."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search(DL_RESULTS))
    seen = {}

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, **kwargs):
        text = "\n".join(m["content"] for m in messages)
        if "For each numbered sentence below" in text:
            # Verifier drops the FIRST sentence (the
            # definition) as unsupported, keeps the rest.
            after = text.split("Sentences:", 1)[1]
            lines = [ln for ln in after.splitlines()
                     if ln.split(".")[0].strip().isdigit()]
            return json.dumps(
                {"verdicts": [False] + [True] * (len(lines) - 1)})
        if "Explain the topic below" in text:
            seen["explain"] = text
            return json.dumps(DL_EXPLANATION)
        if "Answer each multiple-choice" in text:
            return _quiz_verify_ok()
        if "multiple-choice questions" in text:
            return json.dumps(
                {"questions": [SOURCE_CITING_QUESTION]})
        raise AssertionError("unexpected LLM call: " + text[:120])

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("t101-1", "اشرح لي التعلم العميق باختصار",
                 mode="tutor", force_search=True)
    assert body["chat_mode"] == "tutor", body
    assert body["intent"] == "explain_topic", body
    # The search ran and grounded the draft.
    assert "tutor_search_used" in _actions(body), body["trace"]
    assert "web search" in seen["explain"], seen
    # The kept answer is the LLM explanation, not the template.
    exp = body["data"]["explanation"]
    assert exp["grounded"] is True, exp
    assert exp["source"] == "web search", exp
    assert exp["verified"] is False, exp
    assert "شبكات عصبية متعددة الطبقات" in exp["definition"], exp
    assert "هو الموضوع الذي سألت عنه" not in body["reply"], body
    # The search evidence rides on the reply: badge + sources.
    search = body["data"]["free_chat"]["search"]
    assert search["used"] is True, search
    assert search["provider"] == "tavily", search
    assert [s["title"] for s in search["sources"]] == [
        "Deep learning — Wikipedia", "Deep learning — Britannica"]
    assert body["grounding"]["grounded"] is True, body
    assert body["grounding"]["source"] == "web search", body
    # The trace names the web core-drop branch, not the template.
    assert "llm_verify_dropped_core_web" in _actions(body), \
        body["trace"]
    assert "llm_verify_dropped_core" not in _actions(body), \
        body["trace"]
    # Grounded turn: the check question MAY cite the sources
    # the answer actually used.
    assert "وفقًا للمصادر المذكورة" in body["reply"], body


def test_tutor_ungrounded_check_question_never_cites_sources(monkeypatch):
    """Ungrounded tutor turn (the explanation call itself
    fails, so the template answers): the check question must
    NEVER cite sources — even when the LLM generates one that
    does, it is dropped for the source-free bank, and the reply
    carries no source reference and no search badge."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search(DL_RESULTS))

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, **kwargs):
        text = "\n".join(m["content"] for m in messages)
        if "Explain the topic below" in text:
            raise RuntimeError("LLM down")
        if "Answer each multiple-choice" in text:
            return _quiz_verify_ok()
        if "multiple-choice questions" in text:
            return json.dumps(
                {"questions": [SOURCE_CITING_QUESTION]})
        raise AssertionError("unexpected LLM call: " + text[:120])

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("t101-2", "اشرح لي التعلم العميق باختصار",
                 mode="tutor", force_search=True)
    assert body["intent"] == "explain_topic", body
    assert body["mode"] == "rule-based-fallback", body
    exp = body["data"]["explanation"]
    assert exp["grounded"] is False, exp
    assert body["grounding"]["grounded"] is False, body
    # No search badge on an ungrounded answer, although the
    # search ran.
    assert body["data"].get("free_chat") is None, body
    # No source reference anywhere in the reply — the
    # source-citing question was dropped for the bank.
    for word in SOURCE_WORDS:
        assert word not in body["reply"], (word, body["reply"])
    # The bank question is there instead (a study-method
    # question, source-free by construction).
    assert "السؤال 1:" in body["reply"], body


def test_tutor_search_empty_fallback_no_fake_sources(monkeypatch):
    """Empty search on an unlisted topic (no note either): the
    explanation comes from model memory, honestly ungrounded —
    no fake sources, no search badge, and no source-citing
    check question."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search({"provider": None, "results": [],
                                 "failed": []}))

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, **kwargs):
        text = "\n".join(m["content"] for m in messages)
        if "Explain the topic below" in text:
            return json.dumps({
                "definition": "Quantum computing uses qubits.",
                "key_points": ["Qubits can be in superposition.",
                               "Entanglement links qubits."],
                "example": "A quantum computer factors large numbers.",
                "common_mistake": "Thinking qubits are just small bits."})
        if "Answer each multiple-choice" in text:
            return _quiz_verify_ok()
        if "multiple-choice questions" in text:
            return json.dumps({"questions": [{
                "question": "According to the sources, what is a qubit?",
                "options": ["A bit", "A quantum bit", "A byte", "A wire"],
                "correct": 1,
                "explanation": "The sources say so."}]})
        raise AssertionError("unexpected LLM call: " + text[:120])

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("t101-3", "explain quantum computing",
                 mode="tutor", force_search=True)
    assert body["intent"] == "explain_topic", body
    exp = body["data"]["explanation"]
    assert exp["grounded"] is False, exp
    assert body["data"].get("free_chat") is None, body
    assert "tutor_search_empty" in _actions(body), body["trace"]
    for word in SOURCE_WORDS:
        assert word not in body["reply"], (word, body["reply"])


# --- Item 2: DeepThink in tutor + writing ----------------------------


def _reasoning_explain(monkeypatch, explanation, thinking,
                       used=True):
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat_with_reasoning",
        lambda *a, **k: (json.dumps(explanation), thinking, used))


def _fake_chat_verify_only(monkeypatch):
    """Default-chain fake: verification passes everything; any
    other call (quiz generation) fails, so the check question
    falls back to the deterministic bank."""

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, **kwargs):
        text = "\n".join(m["content"] for m in messages)
        if "For each numbered sentence below" in text:
            return _verify_all_true(text)
        raise AssertionError("unexpected LLM call: " + text[:120])

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)


def test_tutor_deepthink_unlisted_topic(monkeypatch):
    """Tutor + DeepThink on an unlisted topic: the explanation
    is generated through the reasoning model and the reply
    surfaces its thinking, effort and status."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search({"provider": None, "results": [],
                                 "failed": []}))
    _reasoning_explain(monkeypatch, {
        "definition": "الحوسبة الكمومية تستخدم الكيوبتات.",
        "key_points": ["الكيوبت يمكن أن يكون في تراكب.",
                       "التشابك يربط الكيوبتات ببعضها."],
        "example": "حاسوب كمومي يحلل الأعداد الكبيرة.",
        "common_mistake": "الظن أن الكيوبت مجرد بت صغير."},
        "thinking about qubits")
    _fake_chat_verify_only(monkeypatch)
    body = _chat("t101-4", "اشرح لي الحوسبة الكمومية",
                 mode="tutor", deepthink=True)
    assert body["intent"] == "explain_topic", body
    assert body["thinking"] == "thinking about qubits", body
    assert body["deepthink_effort"] == "high", body
    assert body["deepthink_status"] == "ok", body
    assert "الكيوبتات" in body["reply"], body
    assert "deepthink_reasoning" in _actions(body), body["trace"]


def test_tutor_deepthink_low_effort_takes_plain_path(monkeypatch):
    """Effort "low" is the plain path (the _node_free
    semantics): the reasoning model never runs, no thinking is
    surfaced, and the effort is still reported."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search({"provider": None, "results": [],
                                 "failed": []}))

    def _must_not_run(*args, **kwargs):
        raise AssertionError("chat_with_reasoning must not run "
                             "for effort low")

    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _must_not_run)

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, **kwargs):
        text = "\n".join(m["content"] for m in messages)
        if "Explain the topic below" in text:
            return json.dumps({
                "definition": "Game theory studies strategic choices.",
                "key_points": ["Players choose strategies.",
                               "Payoffs depend on all choices."],
                "example": "The prisoner's dilemma.",
                "common_mistake": "Ignoring the other player's move."})
        if "For each numbered sentence below" in text:
            return _verify_all_true(text)
        raise AssertionError("unexpected LLM call: " + text[:120])

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("t101-5", "explain game theory",
                 mode="tutor", deepthink=True, deepthink_effort="low")
    assert body["intent"] == "explain_topic", body
    assert body["thinking"] is None, body
    assert body["deepthink_effort"] == "low", body
    assert body["deepthink_status"] is None, body
    assert "Game theory studies strategic choices" in body["reply"], body


def test_tutor_deepthink_reasoning_failed_honest_note(monkeypatch):
    """The reasoning model answers through its internal fallback
    (used=False): the reply says so honestly instead of wearing
    a DeepThink badge it did not earn."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search({"provider": None, "results": [],
                                 "failed": []}))
    _reasoning_explain(monkeypatch, {
        "definition": "Game theory studies strategic choices.",
        "key_points": ["Players choose strategies.",
                       "Payoffs depend on all choices."],
        "example": "The prisoner's dilemma.",
        "common_mistake": "Ignoring the other player's move."},
        None, used=False)
    _fake_chat_verify_only(monkeypatch)
    body = _chat("t101-6", "اشرح لي نظرية الألعاب",
                 mode="tutor", deepthink=True)
    assert body["intent"] == "explain_topic", body
    assert body["thinking"] is None, body
    assert body["deepthink_status"] == "reasoning_failed", body
    assert body["deepthink_effort"] == "high", body
    assert "التفكير العميق لم يعمل" in body["reply"], body


def test_writing_deepthink_unlisted_topic(monkeypatch):
    """Writing + DeepThink on an unlisted topic: the answer is
    generated through the reasoning model and the reply
    surfaces its thinking, effort and status."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search({"provider": None, "results": [],
                                 "failed": []}))
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat_with_reasoning",
        lambda *a, **k: ("Quantum computing uses qubits to represent "
                         "information.", "reasoning about qubits", True))
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        lambda *a, **k: "Quantum computing uses qubits "
                                        "to represent information.")
    body = _chat("t101-7", "Write an introduction about quantum "
                            "computing",
                 mode="writing", deepthink=True)
    assert body["chat_mode"] == "writing", body
    assert body["thinking"] == "reasoning about qubits", body
    assert body["deepthink_effort"] == "high", body
    assert body["deepthink_status"] == "ok", body
    assert "qubits" in body["reply"], body


def test_tutor_deepthink_search_grounded_together(monkeypatch):
    """Tutor + search + DeepThink together on the unlisted live
    topic: the explanation is generated by the reasoning model
    FROM the web results, and stays grounded with its sources."""
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _search(DL_RESULTS))
    _reasoning_explain(monkeypatch, DL_EXPLANATION,
                       "reasoning from the search results")
    _fake_chat_verify_only(monkeypatch)
    body = _chat("t101-8", "اشرح لي التعلم العميق باختصار",
                 mode="tutor", force_search=True, deepthink=True)
    assert body["intent"] == "explain_topic", body
    assert body["thinking"] == "reasoning from the search results", body
    assert body["deepthink_status"] == "ok", body
    exp = body["data"]["explanation"]
    assert exp["grounded"] is True, exp
    assert exp["source"] == "web search", exp
    assert body["data"]["free_chat"]["search"]["used"] is True, body
    assert "شبكات عصبية متعددة الطبقات" in body["reply"], body
