"""Decision 74-fix tests — free-chat intent router (screenshot-4
"Intelligent Memory Router" contract).

The router classifies each message into one of the six base
intents (profile_lookup, conversation_recall, memory_update,
general_question, current_information, external_search) with
memory_keys and the need_conversation_history / need_web_search
flags. Stage 1 is general signals (first-person reference,
personal attributes, external-topic concepts); stage 2 is one
constrained LLM call, only when the signals cannot decide.
The LLM is stubbed (no key needed); the Gemini call is stubbed
with canned responses. The wiring is exercised end to end
through POST /agent/chat with free=true.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent import agent
from problem3_agent.agent import clear_sessions
from problem3_agent.app import router as agent_router
from problem3_agent import free_router
from problem3_agent.free_router import route_free_chat, select_memories

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_sessions():
    clear_sessions()
    free_router._LLM_CACHE.clear()
    free_router._DOC_CACHE.clear()
    yield
    clear_sessions()
    free_router._LLM_CACHE.clear()
    free_router._DOC_CACHE.clear()


def _chat(session_id, message, memories=None, check_documents=None):
    payload = {"session_id": session_id, "message": message,
               "free": True}
    if memories is not None:
        payload["memories"] = memories
    if check_documents is not None:
        payload["check_documents"] = check_documents
    r = client.post("/agent/chat", json=payload)
    assert r.status_code == 200, r.text
    return r.json()


def _stubbed_chat(calls, answer="The answer."):
    """Fake llm.chat: records every call's system prompt and
    returns `answer`."""
    def fake(messages, temperature=0.0, max_tokens=1024,
             min_interval=None, **kwargs):
        system = messages[0]["content"]
        calls.append(system)
        assert "friendly, helpful general assistant" in system
        return answer
    return fake


def _stubbed_grounding(result):
    """Fake gemini_grounded_answer returning the canned result,
    recording the system prompt it was given."""
    systems = []

    def fake(message, history, system, api_key, **kwargs):
        systems.append(system)
        return result

    fake.systems = systems
    return fake


# --- stage 1: unlisted personal questions -------------------------
# None of these questions appears in any list in the
# implementation — the router must recognise them from the
# general signals (first-person reference + personal
# attributes) alone.

@pytest.mark.parametrize("message,keys", [
    ("أنا اسمي إيه؟", ["name"]),
    ("اسمي إيه؟", ["name"]),
    ("what is my name?", ["name"]),
    ("who am I", []),
    ("أنا بشتغل فين؟", ["job"]),
    ("عندي كام سنة؟", ["age"]),
    ("ايه أكتر أكل بحبه؟", ["preferences"]),
    ("what do I do for work?", ["job"]),
])
def test_router_unlisted_personal_is_profile_lookup(message, keys):
    result = route_free_chat(message)
    assert result["intent"] == "profile_lookup", result
    assert result["by"] == "keyword", result
    assert result["memory_keys"] == keys, result
    assert result["need_web_search"] is False, result
    assert result["need_conversation_history"] is False, result


# --- stage 1: the song disambiguation ----------------------------

def test_router_song_question_is_external_search():
    """The message quotes "أنا اسمي إيه" but asks about a song —
    the external-topic concept wins over the first-person
    wording, so the web search is allowed."""
    result = route_free_chat("ما اسم الأغنية «أنا اسمي إيه»؟")
    assert result["intent"] == "external_search", result
    assert result["by"] == "keyword", result
    assert result["need_web_search"] is True, result
    assert result["memory_keys"] == [], result


@pytest.mark.parametrize("message", [
    "what song is this?",
    "Tell me about the capital of Japan",
    "I am looking for a song",
])
def test_router_external_search(message):
    result = route_free_chat(message)
    assert result["intent"] == "external_search", result
    assert result["need_web_search"] is True, result


# --- stage 1: current information --------------------------------

@pytest.mark.parametrize("message", [
    "What is the price of the dollar today?",
    "سعر الذهب النهاردة كام؟",
    "آخر أخبار الذكاء الاصطناعي",
    "Who won the match yesterday?",
])
def test_router_current_information(message):
    result = route_free_chat(message)
    assert result["intent"] == "current_information", result
    assert result["by"] == "keyword", result
    assert result["need_web_search"] is True, result


# --- stage 1: memory update and conversation recall --------------

@pytest.mark.parametrize("message,keys", [
    ("My name is Sara, remember it", ["name"]),
    ("اسمي محمود", ["name"]),
    ("احفظ اني بحب الكشري", ["preferences"]),
])
def test_router_memory_update(message, keys):
    result = route_free_chat(message)
    assert result["intent"] == "memory_update", result
    assert result["by"] == "keyword", result
    assert result["memory_keys"] == keys, result
    assert result["need_web_search"] is False, result


@pytest.mark.parametrize("message,keys", [
    ("What did I tell you about my job?", ["job"]),
    ("قولتلك ايه عن شغلي؟", ["job"]),
    ("what did we talk about?", []),
])
def test_router_conversation_recall(message, keys):
    result = route_free_chat(message)
    assert result["intent"] == "conversation_recall", result
    assert result["by"] == "keyword", result
    assert result["memory_keys"] == keys, result
    assert result["need_conversation_history"] is True, result
    assert result["need_web_search"] is False, result


# --- stage 1: greetings / creative / code -------------------------

@pytest.mark.parametrize("message", [
    "hello", "write a story about a cat", "اكتب كود يطبع الارقام",
])
def test_router_no_search_turns_are_general_question(message):
    """Greetings, creative writing and code are not memory
    intents; they route as general_question with no search,
    which preserves today's no-search behaviour for them."""
    result = route_free_chat(message)
    assert result["intent"] == "general_question", result
    assert result["by"] == "keyword", result
    assert result["need_web_search"] is False, result


# --- stage 1: when / explain / date signals ----------------------
# These keep ordinary free-chat messages on the keyword path so
# the LLM fallback never fires for them (decision 74-fix
# follow-up: the pre-existing free-chat tests stub llm.chat as
# the answer call only, and "الزمالك امتى؟" must stay
# search-allowed while "النهارده اي" needs no search).

@pytest.mark.parametrize("message,intent,web", [
    ("الزمالك امتى؟", "current_information", True),
    ("when is the match?", "current_information", True),
    ("عيد ميلادي امتى؟", "profile_lookup", False),
    ("Explain photosynthesis", "general_question", False),
    ("اشرح لي التمثيل الضوئي", "general_question", False),
    ("what is photosynthesis?", "general_question", False),
    ("النهارده اي", "general_question", False),
    ("what day is it?", "general_question", False),
])
def test_router_when_explain_date_signals(message, intent, web):
    result = route_free_chat(message)
    assert result["intent"] == intent, result
    assert result["by"] == "keyword", result
    assert result["need_web_search"] is web, result


# --- stage 2: LLM fallback ----------------------------------------

def _fake_llm_router(monkeypatch, payload):
    """Fake llm.chat answering the router's JSON call with
    `payload` (a dict) and failing any other call."""
    def fake(messages, temperature=0.0, max_tokens=1024,
             min_interval=None, **kwargs):
        system = messages[0]["content"]
        assert system.startswith("Answer with valid JSON only")
        return json.dumps(payload)

    monkeypatch.setattr("problem3_agent.free_router.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.free_router.llm.chat", fake)


def test_router_llm_fallback_decides_ambiguous_message(monkeypatch):
    """A bare topic carries no stage-1 signal, so the LLM
    fallback decides — and the router field says llm."""
    _fake_llm_router(monkeypatch, {
        "intent": "general_question", "memory_keys": [],
        "need_conversation_history": False,
        "need_web_search": False, "confidence": 0.85})
    result = route_free_chat("photosynthesis")
    assert result["intent"] == "general_question", result
    assert result["by"] == "llm", result
    assert result["need_web_search"] is False, result


def test_router_llm_fallback_caches_repeated_message(monkeypatch):
    calls = []

    def fake(messages, temperature=0.0, max_tokens=1024,
             min_interval=None, **kwargs):
        calls.append(messages)
        return json.dumps({
            "intent": "general_question", "memory_keys": [],
            "need_conversation_history": False,
            "need_web_search": False, "confidence": 0.85})

    monkeypatch.setattr("problem3_agent.free_router.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.free_router.llm.chat", fake)
    first = route_free_chat("photosynthesis")
    second = route_free_chat("photosynthesis")
    # The routing fields agree; only the reason differs (the
    # second decision came from the cache, not a new call).
    for field in ("intent", "memory_keys",
                  "need_conversation_history", "need_web_search",
                  "by"):
        assert first[field] == second[field], field
    assert first["by"] == "llm"
    assert len(calls) == 1


def test_router_llm_failure_keeps_keyword_result(monkeypatch):
    def failing(messages, temperature=0.0, max_tokens=1024,
                min_interval=None, **kwargs):
        raise RuntimeError("HTTP 401")

    monkeypatch.setattr("problem3_agent.free_router.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.free_router.llm.chat",
                        failing)
    result = route_free_chat("photosynthesis")
    assert result["intent"] == "unknown", result
    assert result["by"] == "keyword", result
    # Unknown keeps the old behaviour: search allowed.
    assert result["need_web_search"] is True, result


def test_router_llm_unavailable_keeps_keyword_result(monkeypatch):
    monkeypatch.setattr("problem3_agent.free_router.llm.available",
                        lambda: False)
    monkeypatch.setattr(
        "problem3_agent.free_router.llm.chat",
        lambda *a, **k: pytest.fail("LLM must not be called"))
    result = route_free_chat("photosynthesis")
    assert result["intent"] == "unknown", result
    assert result["by"] == "keyword", result


def test_router_llm_invalid_intent_keeps_keyword_result(monkeypatch):
    _fake_llm_router(monkeypatch, {
        "intent": "bogus", "memory_keys": [],
        "need_conversation_history": False,
        "need_web_search": False, "confidence": 0.9})
    result = route_free_chat("photosynthesis")
    assert result["intent"] == "unknown", result
    assert result["by"] == "keyword", result


def test_router_llm_unknown_keys_dropped_and_bools_inferred(
        monkeypatch):
    """A bad memory key is dropped, not fatal; a missing
    need_web_search is inferred from the intent."""
    _fake_llm_router(monkeypatch, {
        "intent": "external_search",
        "memory_keys": ["name", "not_a_key"],
        "need_conversation_history": False,
        "confidence": 0.9})
    result = route_free_chat("photosynthesis")
    assert result["intent"] == "external_search", result
    assert result["memory_keys"] == ["name"], result
    assert result["need_web_search"] is True, result


# --- select_memories ----------------------------------------------

_MEMORIES = ("- My name is Mahmoud.\n"
             "- My favorite food is koshari.\n"
             "- I work as an AI engineer.")


def test_select_memories_keeps_only_relevant_lines():
    assert select_memories(_MEMORIES, ["name"]) == \
        "- My name is Mahmoud."
    assert select_memories(_MEMORIES, ["job"]) == \
        "- I work as an AI engineer."
    assert select_memories(_MEMORIES, ["name", "preferences"]) == \
        "- My name is Mahmoud.\n- My favorite food is koshari."


def test_select_memories_arabic_lines():
    memories = "- اسمي محمود.\n- بحب الكشري."
    assert select_memories(memories, ["name"]) == "- اسمي محمود."
    assert select_memories(memories, ["preferences"]) == \
        "- بحب الكشري."


def test_select_memories_empty_or_no_match_returns_all():
    """No keys, or a filter that matches nothing, returns the
    memories unchanged — a missed match must never starve the
    answer of facts it may need."""
    assert select_memories(_MEMORIES, []) == _MEMORIES
    assert select_memories(_MEMORIES, ["phone"]) == _MEMORIES
    assert select_memories(_MEMORIES, ["not_a_key"]) == _MEMORIES
    assert select_memories(None, ["name"]) is None


# --- agent-level wiring -------------------------------------------

def test_free_chat_personal_question_never_searches(monkeypatch):
    """The screenshot bug, end to end: the name is in memory,
    the question is "أنا اسمي إيه؟" — grounding must never
    run, no search is used, and only the name fact is loaded
    into the prompt (the food and job facts stay out)."""
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat(calls, answer="اسمك محمود."))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")
    monkeypatch.setattr(
        "problem3_agent.agent.gemini_grounded_answer",
        lambda *a, **k: pytest.fail("grounding must not run"))
    body = _chat("s-name", "أنا اسمي إيه؟", memories=_MEMORIES)
    assert body["router"] == "keyword"
    assert "search" not in body["data"]["free_chat"]
    assert body["reply"] == "اسمك محمود."
    actions = [t["action"] for t in body["trace"]]
    assert not any(a.startswith("grounding") or a.startswith("search")
                   for a in actions)
    assert len(calls) == 1
    system = calls[0]
    assert "My name is Mahmoud" in system
    assert "koshari" not in system
    assert "AI engineer" not in system
    assert "Personal memory rules" in system


def test_free_chat_song_question_still_searches(monkeypatch):
    """The disambiguation, end to end: the song question is
    answered by one grounded call — the main model is never
    called — and the grounded prompt still carries the
    personal-memory rules as a safety net."""
    calls = []
    grounding = _stubbed_grounding({
        "text": "الأغنية من غناء عمرو دياب.",
        "searched": True,
        "sources": [{"title": "Song",
                     "link": "https://example.com/song"}],
        "queries": ["Ana Esmy Eh song"]})
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _stubbed_chat(calls))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")
    monkeypatch.setattr("problem3_agent.agent.gemini_grounded_answer",
                        grounding)
    body = _chat("s-song", "ما اسم الأغنية «أنا اسمي إيه»؟")
    free = body["data"]["free_chat"]
    assert body["router"] == "keyword"
    assert free["search"]["used"] is True
    assert free["search"]["provider"] == "gemini"
    assert body["reply"] == "الأغنية من غناء عمرو دياب."
    assert calls == []
    assert len(grounding.systems) == 1
    assert "Personal memory rules" in grounding.systems[0]


def test_free_chat_memory_update_never_searches(monkeypatch):
    """A fact being told to the assistant is not a question —
    no grounding, no search, one main-model call."""
    calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        _stubbed_chat(calls, answer="Got it, I'll remember that."))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")
    monkeypatch.setattr(
        "problem3_agent.agent.gemini_grounded_answer",
        lambda *a, **k: pytest.fail("grounding must not run"))
    body = _chat("s-update", "My name is Sara, remember it")
    assert body["router"] == "keyword"
    assert "search" not in body["data"]["free_chat"]
    assert body["reply"] == "Got it, I'll remember that."
    assert len(calls) == 1


def test_free_chat_llm_fallback_router_field_says_llm(monkeypatch):
    """An ambiguous message exercises the LLM-fallback path end
    to end: the same stubbed llm.chat answers the router's JSON
    call and the answer call, and the response router field
    says llm."""
    calls = []

    def fake_llm(messages, temperature=0.0, max_tokens=1024,
                 min_interval=None, **kwargs):
        system = messages[0]["content"]
        calls.append(system)
        if system.startswith("Answer with valid JSON only"):
            return json.dumps({
                "intent": "general_question", "memory_keys": [],
                "need_conversation_history": False,
                "need_web_search": False, "confidence": 0.85})
        assert "friendly, helpful general assistant" in system
        return "Photosynthesis is how plants make food."

    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", fake_llm)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")
    monkeypatch.setattr(
        "problem3_agent.agent.gemini_grounded_answer",
        lambda *a, **k: pytest.fail("grounding must not run"))
    body = _chat("s-llmroute", "photosynthesis")
    assert body["router"] == "llm", body
    assert "search" not in body["data"]["free_chat"]
    assert body["reply"].startswith("Photosynthesis")
    # One router JSON call + one answer call.
    assert len(calls) == 2


# --- Decision 81: document intent ------------------------------------
# Fresh phrasings, none of which appears in the implementation's
# few-shot examples — the router must judge by meaning, not by
# matching a written-down list. The stub decides the verdict;
# the test proves the phrasing REACHES the document classifier
# (not short-circuited to False by a rule) and that the verdict
# is honoured — including fail-closed to the free answer.


def _fake_llm_doc(monkeypatch, needs, calls=None):
    """Fake llm.chat answering ONLY the document question with
    `needs` (a bool); an intent-classification call gets a
    general_question payload. Branches on the user prompt: the
    doc call asks about the user's OWN uploaded documents."""
    def fake(messages, temperature=0.0, max_tokens=1024,
             min_interval=None, **kwargs):
        system = messages[0]["content"]
        assert system.startswith("Answer with valid JSON only")
        user = messages[-1]["content"]
        is_doc = "OWN uploaded documents" in user
        if calls is not None:
            calls.append("doc" if is_doc else "intent")
        if is_doc:
            return json.dumps({"needs_documents": needs,
                               "confidence": 0.9,
                               "reason": "stubbed doc decision"})
        return json.dumps({"intent": "general_question",
                           "memory_keys": [],
                           "need_conversation_history": False,
                           "need_web_search": False,
                           "confidence": 0.85})

    monkeypatch.setattr("problem3_agent.free_router.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.free_router.llm.chat", fake)


def test_doc_general_question_covered_by_library_is_free(monkeypatch):
    """The live case (2026-12-06): 'اشرح لي التعلم العميق' — the
    library HAS a roadmap covering deep learning, but the
    question is general knowledge, so it stays a free answer."""
    calls = []
    _fake_llm_doc(monkeypatch, False, calls)
    result = route_free_chat("اشرح لي التعلم العميق",
                             check_documents=True)
    assert result["needs_documents"] is False, result
    assert result["intent"] == "general_question", result
    assert "doc" in calls, calls


@pytest.mark.parametrize("message", [
    "لخص لي الورق اللي رفعته امبارح",
    "الملف بتاع الرودماب بيقول ايه عن البايثون؟",
    "دور في مستنداتي على حاجة عن التعلم العميق",
    "ايه اللي مكتوب في الـ PDF بتاعي؟",
])
def test_doc_unlisted_document_phrasings_reach_classifier(monkeypatch,
                                                          message):
    """Unlisted fresh phrasings about the user's files reach the
    document classifier and a True verdict is honoured — no rule
    answers False for them first."""
    calls = []
    seen = {}

    def fake(messages, temperature=0.0, max_tokens=1024,
             min_interval=None, **kwargs):
        user = messages[-1]["content"]
        if "OWN uploaded documents" in user:
            calls.append("doc")
            seen["prompt"] = user
            return json.dumps({"needs_documents": True,
                               "confidence": 0.9,
                               "reason": "stubbed doc decision"})
        calls.append("intent")
        return json.dumps({"intent": "general_question",
                           "memory_keys": [],
                           "need_conversation_history": False,
                           "need_web_search": False,
                           "confidence": 0.85})

    monkeypatch.setattr("problem3_agent.free_router.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.free_router.llm.chat", fake)
    result = route_free_chat(message, check_documents=True)
    assert result["needs_documents"] is True, result
    assert "doc" in calls, calls
    assert message in seen["prompt"], seen


def test_doc_personal_question_is_not_a_document_question(monkeypatch):
    """A personal question is about the user, never the files —
    the classifier judges it False (its prompt says so), so it
    is answered from memory as before. The classifier IS
    consulted: a possessive document question ('الـ PDF بتاعي')
    reads as personal to the keyword signals, so no intent may
    be short-circuited to False first."""
    calls = []
    _fake_llm_doc(monkeypatch, False, calls)
    result = route_free_chat("أنا اسمي إيه؟", check_documents=True)
    assert result["needs_documents"] is False, result
    assert result["intent"] == "profile_lookup", result
    assert "doc" in calls, calls


def test_doc_llm_failure_fails_closed_to_free(monkeypatch):
    """The doc classifier raising must not break the chat — the
    message is answered free, not RAG."""
    monkeypatch.setattr("problem3_agent.free_router.llm.available",
                        lambda: True)

    def boom(*args, **kwargs):
        raise RuntimeError("doc classifier down")

    monkeypatch.setattr("problem3_agent.free_router.llm.chat", boom)
    result = route_free_chat("لخص لي الورق اللي رفعته امبارح",
                             check_documents=True)
    assert result["needs_documents"] is False, result


def test_doc_llm_unavailable_fails_closed(monkeypatch):
    monkeypatch.setattr("problem3_agent.free_router.llm.available",
                        lambda: False)
    result = route_free_chat("لخص لي الورق اللي رفعته امبارح",
                             check_documents=True)
    assert result["needs_documents"] is False, result


def test_doc_check_off_makes_no_doc_call(monkeypatch):
    """Without check_documents the doc classifier never runs —
    existing callers are untouched."""
    calls = []
    _fake_llm_doc(monkeypatch, True, calls)
    result = route_free_chat("لخص لي الورق اللي رفعته امبارح")
    assert result["needs_documents"] is False, result
    assert "doc" not in calls, calls


def test_doc_decision_cached_per_message(monkeypatch):
    calls = []
    _fake_llm_doc(monkeypatch, True, calls)
    first = route_free_chat("لخص لي الورق اللي رفعته امبارح",
                            check_documents=True)
    second = route_free_chat("لخص لي الورق اللي رفعته امبارح",
                             check_documents=True)
    assert first["needs_documents"] is True
    assert second["needs_documents"] is True
    assert calls.count("doc") == 1, calls


# --- Decision 81: server behaviour (/agent/chat) ----------------------


def test_agent_chat_check_documents_returns_needs_documents(monkeypatch):
    """A document question with check_documents=True returns
    needs_documents with an EMPTY reply and no generated answer
    — the client runs the RAG path instead."""
    def fake(messages, temperature=0.0, max_tokens=1024,
             min_interval=None, **kwargs):
        system = messages[0]["content"]
        if system.startswith("Answer with valid JSON only"):
            user = messages[-1]["content"]
            if "OWN uploaded documents" in user:
                return json.dumps({"needs_documents": True,
                                   "confidence": 0.9,
                                   "reason": "stubbed"})
            return json.dumps({"intent": "general_question",
                               "memory_keys": [],
                               "need_conversation_history": False,
                               "need_web_search": False,
                               "confidence": 0.85})
        raise AssertionError("the free answer must not be generated")

    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", fake)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kwargs: {"provider": None, "results": [],
                                   "failed": []})
    body = _chat("doc-srv-1", "لخص لي الورق اللي رفعته امبارح",
                 check_documents=True)
    assert body["data"]["free_chat"]["needs_documents"] is True, body
    assert body["reply"] == "", body


def test_agent_chat_general_question_with_library_is_free(monkeypatch):
    """The live case at the server: 'اشرح لي التعلم العميق' with
    check_documents=True and the doc classifier saying False —
    a normal free reply, no needs_documents, no RAG."""
    def fake(messages, temperature=0.0, max_tokens=1024,
             min_interval=None, **kwargs):
        system = messages[0]["content"]
        if system.startswith("Answer with valid JSON only"):
            user = messages[-1]["content"]
            if "OWN uploaded documents" in user:
                return json.dumps({"needs_documents": False,
                                   "confidence": 0.9,
                                   "reason": "general knowledge"})
            return json.dumps({"intent": "general_question",
                               "memory_keys": [],
                               "need_conversation_history": False,
                               "need_web_search": False,
                               "confidence": 0.85})
        assert "friendly, helpful general assistant" in system
        return "التعلم العميق هو فرع من تعلم الآلة."

    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat", fake)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kwargs: {"provider": None, "results": [],
                                   "failed": []})
    body = _chat("doc-srv-2", "اشرح لي التعلم العميق",
                 check_documents=True)
    assert body["data"]["free_chat"]["needs_documents"] is False, body
    assert "التعلم العميق" in body["reply"], body
