"""§92 (part A — server): the slider lists exactly 7 modes,
the 9 removed modes stay accepted as legacy ids with their
existing behaviour, and the §91 mode contracts still hold.

No LLM key needed: the model and the search are stubbed.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem3_agent import free_router as free_router_module
from problem3_agent.agent import clear_sessions
from problem3_agent.app import router as agent_router
from problem3_agent.modes import (
    LEGACY_MODE_IDS,
    LEGACY_MODES,
    MODE_IDS,
    get_mode,
    list_modes,
)

app = FastAPI()
app.include_router(agent_router)
client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_sessions():
    clear_sessions()
    free_router_module._LLM_CACHE.clear()
    free_router_module._DOC_CACHE.clear()
    yield
    clear_sessions()
    free_router_module._LLM_CACHE.clear()
    free_router_module._DOC_CACHE.clear()


def _chat(session_id, message, **kwargs):
    body = {"session_id": session_id, "message": message}
    body.update(kwargs)
    r = client.post("/agent/chat", json=body)
    assert r.status_code == 200, r.text
    return r.json()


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


def _no_llm(monkeypatch):
    """No LLM at all: the tutor/quiz fall back to the
    deterministic banks and templates."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: False)


def _force_rule_based(monkeypatch):
    """The real Problem 4 simplify engine, rule-based only."""
    monkeypatch.setattr(
        "problem4_inclusive.simplify.llm.available",
        lambda: False)


KEPT_IDS = {"free", "documents", "tutor", "deep_research", "writing", "libraries", "coding"}

LEGACY_IDS = {
    "quiz", "flashcards", "audio_overview", "socratic", "voice",
    "study_plan", "summarize", "translate", "simplify",
}


# --- The registry -----------------------------------------------------


def test_modes_endpoint_lists_exactly_six():
    """GET /agent/modes returns exactly the 7 kept modes and
    none of the 9 removed ones."""
    r = client.get("/agent/modes")
    assert r.status_code == 200, r.text
    modes = r.json()["modes"]
    ids = {m["id"] for m in modes}
    assert ids == KEPT_IDS, modes
    assert len(modes) == 7
    assert not (ids & LEGACY_IDS), modes
    assert set(r.json()["groups"]) == {"learn", "search", "create",
                                       "chat"}


def test_legacy_registry_never_listed_but_resolvable():
    """list_modes() returns only the 7; every legacy id still
    resolves through get_mode with its full entry intact
    (labels, placeholders, suggestions, pills) — the entries
    are unlisted, not deleted."""
    assert MODE_IDS == KEPT_IDS
    assert LEGACY_MODE_IDS == LEGACY_IDS
    assert len(LEGACY_MODES) == 9
    assert len(list_modes()) == 7
    assert {m["id"] for m in list_modes()} == KEPT_IDS
    for entry in LEGACY_MODES:
        assert get_mode(entry["id"]) is entry
        assert entry["label_ar"] and entry["label_en"], entry
        assert entry["group"] in {"learn", "search", "create",
                                  "chat"}, entry
        assert entry["placeholder_ar"] and entry["placeholder_en"], \
            entry
        assert len(entry["suggestions"]) >= 1, entry
        assert set(entry["pills"]) == {"search", "deepthink",
                                       "documents"}, entry


# --- Legacy ids are accepted by POST /agent/chat ----------------------


_LEGACY_MESSAGES = {
    "quiz": "quiz me on algebra",
    "flashcards": "flashcards for photosynthesis",
    "audio_overview": "audio overview of photosynthesis",
    "socratic": "why is the sky blue?",
    "voice": "tell me about space",
    "study_plan": "study plan for physics",
    "summarize": "summarise photosynthesis",
    "translate": "translate this to Arabic",
    "simplify": "The experiment will commence soon.",
}


def _legacy_chat(monkeypatch, mode):
    """One chat turn in a legacy mode, with the stubs that
    mode needs — returns the response body."""
    if mode in ("quiz", "simplify"):
        _no_llm(monkeypatch)
        if mode == "simplify":
            _force_rule_based(monkeypatch)
    elif mode == "audio_overview":
        # Marker mode: no LLM call at all — nothing to stub.
        pass
    else:
        _no_search(monkeypatch)
        monkeypatch.setattr(
            "problem3_agent.agent.llm.chat",
            lambda messages, temperature=0.0, max_tokens=None,
            min_interval=None, exclude=None,
            **kwargs: "Mode answer.")
    return _chat("m-92-legacy", _LEGACY_MESSAGES[mode], mode=mode)


@pytest.mark.parametrize("mode", sorted(LEGACY_IDS))
def test_legacy_mode_accepted_not_400(monkeypatch, mode):
    """Every removed id is still accepted by POST /agent/chat
    (no 400) and the reply is badged with that mode — the
    legacy ids execute, they are not collapsed to free."""
    body = _legacy_chat(monkeypatch, mode)
    assert body["chat_mode"] == mode, body
    assert body["reply"], body


def test_unknown_mode_still_400():
    r = client.post("/agent/chat", json={
        "session_id": "m-92-400", "message": "hi",
        "mode": "definitely-not-a-mode"})
    assert r.status_code == 400, r.text
    assert "unknown mode" in r.json()["detail"]


# --- Legacy behaviour, per mode ---------------------------------------


def test_legacy_translate_returns_a_translation(monkeypatch):
    """Translate still translates: the reply is the translation
    of the input — not an explainer, not a summary."""
    _no_search(monkeypatch)
    seen = {}

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, **kwargs):
        seen["system"] = "\n".join(
            m["content"] for m in messages if m["role"] == "system")
        return "Machine Learning"

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("m-92-tr", "تعلم الاله", mode="translate")
    assert body["chat_mode"] == "translate", body
    assert body["reply"] == "Machine Learning", body
    assert "Translation mode" in seen["system"], seen
    assert "- " not in body["reply"] and "##" not in body["reply"]


def test_legacy_summarize_returns_a_short_summary(monkeypatch):
    """Summarize still summarises — and §91 still holds: the
    summary is at most 40% of the passage it summarises."""
    _no_search(monkeypatch)
    seen = {}
    passage = ("Photosynthesis is the process by which green "
               "plants convert sunlight, water and carbon dioxide "
               "into glucose and oxygen. It takes place mainly in "
               "the leaves, inside organelles called chloroplasts, "
               "where the pigment chlorophyll captures light "
               "energy. The light-dependent reactions split water "
               "and release oxygen, while the Calvin cycle fixes "
               "carbon dioxide into sugars that store chemical "
               "energy for growth.")

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, **kwargs):
        seen["system"] = "\n".join(
            m["content"] for m in messages if m["role"] == "system")
        return ("- Plants turn sunlight into chemical energy.\n"
                "- Oxygen is released as a by-product.")

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("m-92-sum", "summarise this", mode="summarize",
                 context=passage, context_source="notes.pdf")
    assert body["chat_mode"] == "summarize", body
    assert "Summarise mode" in seen["system"], seen
    assert passage in seen["system"], seen
    assert len(body["reply"]) <= 0.40 * len(passage), body
    # §98 (F-12): tool-kind modes (summarize/translate) no longer
    # wear the RAG badge — grounding is forced False server-side,
    # so this legacy summarize turn is ungrounded by contract.
    assert body["data"]["free_chat"]["grounded"] is False, body


def test_legacy_quiz_starts_a_quiz(monkeypatch):
    """Quiz still starts a quiz: the deterministic bank, §91
    default of 10 questions, first question asked."""
    _no_llm(monkeypatch)
    body = _chat("m-92-quiz", "quiz me on algebra", mode="quiz")
    assert body["chat_mode"] == "quiz", body
    assert body["intent"] == "generate_quiz", body
    assert len(body["data"]["quiz"]["questions"]) == 1, body
    assert body["data"]["quiz"]["total_questions"] == 10, body
    assert "Question 1" in body["reply"], body


def test_legacy_simplify_honours_level(monkeypatch):
    """Simplify still simplifies with the per-message level:
    very_simple maps to the youngest age group and the hard
    words go."""
    _force_rule_based(monkeypatch)
    body = _chat("m-92-simp",
                 "The experiment will commence at approximately "
                 "nine o'clock.",
                 mode="simplify", simplify_level="very_simple")
    assert body["chat_mode"] == "simplify", body
    assert body["reply"] == \
        "The experiment will start at about nine o'clock.", body
    assert body["data"]["simplify"]["level"] == "very_simple", body
    assert body["data"]["simplify"]["age_group"] == "7-9", body


def test_legacy_audio_overview_is_a_marker_not_audio(monkeypatch):
    """Audio overview is still a marker: a redirect reply to
    the Studio, never hallucinated audio — and no LLM call."""
    def _must_not_run(*args, **kwargs):
        raise AssertionError("no LLM call may run for a marker mode")

    import problem3_agent.agent as _am
    orig_chat = _am.llm.chat
    orig_reasoning = _am.llm.chat_with_reasoning
    _am.llm.chat = _must_not_run
    _am.llm.chat_with_reasoning = _must_not_run
    try:
        body = _chat("m-92-audio",
                     "audio overview of photosynthesis",
                     mode="audio_overview")
    finally:
        _am.llm.chat = orig_chat
        _am.llm.chat_with_reasoning = orig_reasoning
    assert body["chat_mode"] == "audio_overview", body
    assert body["tool"] == "mode_marker", body
    assert body["data"]["mode_marker"]["redirect"] == "studio", body


def test_legacy_socratic_still_asks_questions(monkeypatch):
    """Socratic still runs its constrained system prompt — the
    mode's behaviour survives the delisting."""
    _no_search(monkeypatch)
    seen = {}

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, **kwargs):
        seen["system"] = "\n".join(
            m["content"] for m in messages if m["role"] == "system")
        return "Why do you think the sky looks blue?"

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("m-92-soc", "why is the sky blue?",
                 mode="socratic")
    assert body["chat_mode"] == "socratic", body
    assert "Socratic mode" in seen["system"], seen
    assert "Why do you think" in body["reply"], body


# --- §91 mode contracts still hold ------------------------------------


_EXPLAINER = ("تعلم الآلة هو فرع من الذكاء الاصطناعي.\n"
              "- المكونات: البيانات والنموذج ودالة الخسارة.\n"
              "## الصيغة\n"
              "$$ Loss = (y - yhat)^2 $$\n")


def _explainer_llm(monkeypatch):
    """A model that only ever explains, whatever the mode."""
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda messages, temperature=0.0, max_tokens=None,
        min_interval=None, exclude=None,
        **kwargs: _EXPLAINER)


def test_section91_contracts_still_hold(monkeypatch):
    """§91, re-pinned under §92: with a model that only
    explains, translate and writing must NOT serve the
    explainer — translate answers honestly in translation
    kind, writing honestly in prose kind, and the two replies
    differ in kind."""
    _no_search(monkeypatch)
    _explainer_llm(monkeypatch)
    tr = _chat("m-92-k1", "تعلم الاله", mode="translate", free=True)
    wr = _chat("m-92-k2", "تعلم الاله", mode="writing", free=True)
    fr = _chat("m-92-k3", "تعلم الاله", mode="free", free=True)
    assert len(tr["reply"]) <= 120, tr["reply"]
    assert "لم أتمكن من ترجمة" in tr["reply"], tr["reply"]
    assert "- " not in tr["reply"] and "##" not in tr["reply"], tr
    assert "لم أتمكن من كتابة" in wr["reply"], wr["reply"]
    assert "- " not in wr["reply"], wr["reply"]
    assert "- " in fr["reply"], fr["reply"]
    assert tr["reply"] != wr["reply"] != fr["reply"]
