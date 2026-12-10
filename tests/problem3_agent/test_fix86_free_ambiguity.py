"""Fix round 86 — free-chat ambiguity bug (live, user's screenshot).

The live exchange, free chat on cd11718:
1. User: "اي هي عيوب capacitor app" -> answered correctly about
   Capacitor (the framework).
2. User: "ممكن يبقا احسن من فلاتر" -> the assistant asked whether
   they meant water filters or a UI. "فلاتر" is both Flutter and
   (water) filters, and the follow-up elides its subject
   (Capacitor). The model did not resolve the ambiguity from the
   conversation topic — it picked the wrong sense and asked a
   clarifying question mixing both senses.

The fix is prompt-level: _DISAMBIGUATION_RULE in both free-chat
system prompts used by _node_free (the main-model prompt and the
grounded Gemini prompt). These tests call _node_free directly
with a fabricated state — no graph, no checkpointer, no
clear_sessions() — so they never touch the shared session DB.

What they prove: the prompt actually sent to the model carries
the FULL conversation history AND the disambiguation rule, on
both LLM paths, for the real exchange and for an unlisted case
in a different domain. What they do NOT prove: that the model
actually resolves the ambiguity at runtime — only live
verification on the deployment can prove that.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem3_agent import agent, free_router
from problem3_agent.agent import _DISAMBIGUATION_RULE, _node_free

# The REAL live exchange: turn 1 as it happened (the assistant's
# turn is the canned first-turn reply the stub returns), turn 2
# is the follow-up that went wrong live.
LIVE_HISTORY = [
    {"role": "user",
     "content": "اي هي عيوب capacitor app"},
    {"role": "assistant",
     "content": "من عيوب Capacitor أنه يعتمد على WebView، وأداؤه "
                "أقل من التطبيقات الأصلية."},
]
LIVE_FOLLOW_UP = "ممكن يبقا احسن من فلاتر"

# UNLISTED case, different domain (games, not frameworks): the
# user is learning chess, then asks an elided-subject follow-up
# with an ambiguous word — "الملك" is the king PIECE in chess
# and a monarch outside it. Same prompt-assembly assertions;
# no word in either case appears in the rule (see the last
# test), so passing here proves generalisation, not a list.
CHESS_HISTORY = [
    {"role": "user",
     "content": "عايز أتعلم ألعب شطرنج"},
    {"role": "assistant",
     "content": "الشطرنج لعبة استراتيجية تُلعب على رقعة 8×8 بست "
                "قطع مختلفة لكل لاعب."},
]
CHESS_FOLLOW_UP = "الملك بيتحرك ازاي؟"


@pytest.fixture(autouse=True)
def _clear_router_cache():
    free_router._LLM_CACHE.clear()
    free_router._DOC_CACHE.clear()
    yield
    free_router._LLM_CACHE.clear()
    free_router._DOC_CACHE.clear()


def _fake_chat(calls, answer):
    """Fake llm.chat: answers the router's constrained JSON call
    with exactly the keyword decision for these messages
    (unknown intent, search allowed — verified by calling
    route_free_chat directly with no LLM available), and records
    every real answer call's full message list."""
    def fake(messages, temperature=0.0, **kwargs):
        system = messages[0]["content"]
        if system.startswith("Answer with valid JSON only"):
            return json.dumps({
                "intent": "unknown", "memory_keys": [],
                "need_conversation_history": False,
                "need_web_search": True, "confidence": 0.5})
        calls.append(messages)
        return answer

    return fake


def _state(message, history):
    return {"message": message, "history": list(history),
            "trace": []}


def test_live_exchange_grounded_path_carries_history_and_rule(
        monkeypatch):
    """The live path: the follow-up routes search-allowed, so
    with a Gemini key it takes the grounded branch. The grounded
    system prompt must carry the rule, and gemini_grounded_answer
    must receive the FULL turn-1 exchange as its history."""
    grounded_calls = []
    answer_calls = []

    def fake_grounded(message, history, system, api_key, **kwargs):
        grounded_calls.append({"message": message,
                               "history": list(history),
                               "system": system})
        return {"text": "أيوه، Capacitor أحسن من Flutter في التطبيقات "
                        "اللي بتعتمد على الويب بشكل كبير.",
                "searched": True,
                "sources": [{"title": "Capacitor vs Flutter",
                             "link": "https://example.com/cap-flutter"}],
                "queries": ["Capacitor vs Flutter"]}

    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat(answer_calls,
                                   answer="Capacitor أحسن."))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: "fake-key")
    monkeypatch.setattr("problem3_agent.agent.gemini_grounded_answer",
                        fake_grounded)
    monkeypatch.setattr("problem3_agent.agent.retrieve_note",
                        lambda topic: None)

    result = _node_free(_state(LIVE_FOLLOW_UP, LIVE_HISTORY))

    assert result["reply"] == ("أيوه، Capacitor أحسن من Flutter في "
                               "التطبيقات اللي بتعتمد على الويب بشكل "
                               "كبير.")
    assert result["data"]["free_chat"]["grounded"] is True
    # The grounded branch answers alone: the main model is never
    # called for this turn.
    assert answer_calls == []
    assert len(grounded_calls) == 1
    call = grounded_calls[0]
    assert call["message"] == LIVE_FOLLOW_UP
    # The full turn-1 exchange reaches the model, in order.
    assert call["history"] == LIVE_HISTORY
    assert _DISAMBIGUATION_RULE in call["system"]
    assert "read the conversation history FIRST" in call["system"]
    assert "SAME topic only" in call["system"]


def test_live_exchange_main_model_path_carries_history_and_rule(
        monkeypatch):
    """Same exchange, no Gemini key: the main model answers, and
    its message list must be [system, ...full history, user]."""
    answer_calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat(answer_calls,
                                   answer="أيوه، Capacitor أحسن من "
                                          "Flutter في التطبيقات اللي "
                                          "بتعتمد على الويب."))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda query, **kwargs: {"provider": None,
                                       "results": [], "failed": []})
    monkeypatch.setattr("problem3_agent.agent.retrieve_note",
                        lambda topic: None)

    result = _node_free(_state(LIVE_FOLLOW_UP, LIVE_HISTORY))

    assert result["reply"] == ("أيوه، Capacitor أحسن من Flutter في "
                               "التطبيقات اللي بتعتمد على الويب.")
    assert len(answer_calls) == 1
    messages = answer_calls[0]
    system = messages[0]["content"]
    assert messages[0]["role"] == "system"
    assert _DISAMBIGUATION_RULE in system
    assert "read the conversation history FIRST" in system
    assert "SAME topic only" in system
    # History between the system prompt and the new message,
    # verbatim and in order — nothing dropped or truncated.
    assert messages[1:-1] == LIVE_HISTORY
    assert messages[-1] == {"role": "user",
                            "content": LIVE_FOLLOW_UP}


def test_unlisted_case_other_domain_same_assembly(monkeypatch):
    """Generalisation: a different domain (chess), a different
    ambiguous word (الملك), the same shape — elided subject,
    ambiguous follow-up. The rule and the full history must
    reach the model exactly as in the live case."""
    answer_calls = []
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.llm.chat",
                        _fake_chat(answer_calls,
                                   answer="الملك في الشطرنج بيتحرك "
                                          "مربع واحد في أي اتجاه."))
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda query, **kwargs: {"provider": None,
                                       "results": [], "failed": []})
    monkeypatch.setattr("problem3_agent.agent.retrieve_note",
                        lambda topic: None)

    result = _node_free(_state(CHESS_FOLLOW_UP, CHESS_HISTORY))

    assert result["reply"].startswith("الملك في الشطرنج")
    assert len(answer_calls) == 1
    messages = answer_calls[0]
    assert _DISAMBIGUATION_RULE in messages[0]["content"]
    assert messages[1:-1] == CHESS_HISTORY
    assert messages[-1] == {"role": "user",
                            "content": CHESS_FOLLOW_UP}


def test_rule_is_general_no_word_special_casing():
    """The user's smart-not-hardcoded preference: the rule must
    not name any word from either case — no 'فلاتر', no
    Capacitor/Flutter, no 'الملك', no chess. It teaches the
    mechanism (history first, same topic, same-domain
    clarification), not a list."""
    rule = _DISAMBIGUATION_RULE
    for word in ("فلاتر", "capacitor", "flutter", "الملك",
                 "شطرنج", "chess"):
        assert word not in rule.lower(), word
    # And both prompts in the node actually use this one rule —
    # the grounded prompt is not a stale copy.
    assert "Resolving what the user means" in rule
