"""Unified modes (server P3 build) — GET /agent/modes, POST
/agent/chat `mode` / `scope`, tutor-as-mode with state
preserved across a switch-away/switch-back, the interactive
quiz mode, the prompt modes, the marker modes, the
code-emission guarantee, and the regressions: decision 81
(free by default, no library search) and the DeepThink
rewrite path (rewritten flag + repair skip).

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
    _CODE_EXAMPLE_RULE,
    _detect_language,
    _language_mismatch,
    _llm_explain,
    _llm_quiz,
    _rewrite_deepthink_answer,
    clear_sessions,
    get_session,
    handle_message,
)
from problem3_agent.app import router as agent_router
from problem3_agent.modes import (
    LEGACY_MODE_IDS,
    LEGACY_MODES,
    MODE_IDS,
    MODE_MARKERS,
    PILL_MODES,
    deepthink_allowed,
    get_mode,
    list_modes,
    normalize_mode,
    pills_allowed,
    search_allowed,
    validate_scope,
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


# --- Registry ---------------------------------------------------------


# §92: the slider lists exactly these 7 modes (coding added
# 2026-12-08). The other 9 live in LEGACY_MODES — still
# accepted by POST /agent/chat, never listed.
KEPT_IDS = {
    "free", "documents", "tutor", "deep_research", "writing",
    "libraries", "coding",
}

LEGACY_IDS = {
    "quiz", "flashcards", "audio_overview", "socratic", "voice",
    "study_plan", "summarize", "translate", "simplify",
}


def test_modes_endpoint_returns_seven_listed():
    r = client.get("/agent/modes")
    assert r.status_code == 200, r.text
    payload = r.json()
    modes = payload["modes"]
    assert {m["id"] for m in modes} == KEPT_IDS, modes
    assert len(modes) == 7
    # §92: no legacy id is ever listed.
    assert not ({m["id"] for m in modes} & LEGACY_IDS), modes
    # Change 7 verdict, pinned: no document_questions mode —
    # the standalone "أسئلة المستندات" tool is the same
    # feature as Documents mode (both POST /qa/ask over the
    # whole library; neither scopes to ONE document), so a
    # second mode would duplicate it.
    assert "document_questions" not in {m["id"] for m in modes}
    assert set(payload["groups"]) == {"learn", "search", "create",
                                      "chat"}
    for m in modes:
        assert m["label_ar"] and m["label_en"], m
        assert m["group"] in payload["groups"], m
        assert m["icon"], m
        assert m["placeholder_ar"] and m["placeholder_en"], m
        assert len(m["suggestions"]) >= 1, m
        for chip in m["suggestions"]:
            assert chip["ar"] and chip["en"], chip
        assert set(m["pills"]) == {"search", "deepthink", "documents"}, m
    # §101 (reverses §100 Items 4/5): Search AND DeepThink are
    # allowed in free, documents, deep_research, tutor,
    # writing AND libraries — DeepThink works in tutor and
    # writing normally now, by his explicit request, and in
    # libraries mode too (2026-12-08). Coding mode (2026-12-08)
    # allows both as well.
    pill_modes = {m["id"] for m in modes
                  if m["pills"]["search"] or m["pills"]["deepthink"]}
    assert pill_modes == {"free", "documents", "deep_research",
                          "tutor", "writing", "libraries", "coding"}
    assert {m["id"] for m in modes
            if m["pills"]["search"]} == pill_modes
    assert {m["id"] for m in modes
            if m["pills"]["deepthink"]} == {"free", "documents",
                                            "deep_research", "tutor",
                                            "writing", "libraries",
                                            "coding"}
    # §86: the Documents pill is in every LISTED mode — and
    # in every legacy mode too (it rides on the message, never
    # on the mode).
    assert {m["id"] for m in modes
            if m["pills"]["documents"]} == KEPT_IDS
    assert all(m["pills"].get("documents") is True
               for m in LEGACY_MODES), LEGACY_MODES


def test_modes_registry_helpers():
    assert MODE_IDS == KEPT_IDS
    assert LEGACY_MODE_IDS == LEGACY_IDS
    assert MODE_IDS & LEGACY_MODE_IDS == set()
    assert PILL_MODES == {"free", "documents", "deep_research",
                          "tutor", "writing", "libraries", "coding"}
    assert pills_allowed("free") and pills_allowed("documents")
    assert pills_allowed("deep_research")
    assert pills_allowed("tutor") and pills_allowed("writing")
    assert pills_allowed("libraries") and pills_allowed("coding")
    assert not pills_allowed("quiz")
    assert not pills_allowed(None)
    assert get_mode("tutor")["group"] == "learn"
    assert get_mode("FREE")["id"] == "free"
    assert get_mode("nope") is None
    assert get_mode(None) is None
    assert get_mode("document_questions") is None
    # §92: legacy ids still resolve — get_mode searches both
    # lists, so a legacy mode is known, just never listed.
    assert get_mode("simplify")["group"] == "learn"
    assert get_mode("translate")["group"] == "create"
    assert get_mode("audio_overview")["group"] == "create"
    assert get_mode("QUIZ")["id"] == "quiz"
    assert not pills_allowed("simplify")
    # §101 (reverses §100 Items 4/5): the fine-grained gates —
    # tutor and writing allow Search AND DeepThink; the pair gate
    # (pills_allowed) now includes them too.
    assert search_allowed("free") and search_allowed("documents")
    assert search_allowed("deep_research")
    assert search_allowed("tutor") and search_allowed("writing")
    assert search_allowed("libraries") and search_allowed("coding")
    assert not search_allowed("quiz") and not search_allowed(None)
    assert not search_allowed("nope")
    assert deepthink_allowed("free") and deepthink_allowed("documents")
    assert deepthink_allowed("deep_research")
    assert deepthink_allowed("tutor") and deepthink_allowed("writing")
    assert deepthink_allowed("libraries") and deepthink_allowed("coding")
    assert not deepthink_allowed("quiz") and not deepthink_allowed(None)
    assert MODE_MARKERS == {"deep_research": "/notebooks/research",
                            "audio_overview": "studio"}
    assert len(list_modes()) == 7
    assert {m["id"] for m in list_modes()} == KEPT_IDS
    assert not ({m["id"] for m in list_modes()} & LEGACY_IDS)
    # list_modes returns copies: mutating one must not corrupt
    # the registry.
    listed = list_modes()
    listed[0]["pills"]["search"] = False
    listed[0]["suggestions"].append({"ar": "x", "en": "x"})
    assert get_mode("free")["pills"]["search"] is True
    assert len(get_mode("free")["suggestions"]) == 3


def test_normalize_mode_legacy_free_flag():
    # Explicit mode wins; without it the legacy free flag decides.
    assert normalize_mode("tutor", free=True) == "tutor"
    assert normalize_mode("quiz", free=False) == "quiz"
    # §92: a legacy id is returned as-is — never collapsed
    # to free.
    assert normalize_mode("translate") == "translate"
    assert normalize_mode("simplify") == "simplify"
    assert normalize_mode("audio_overview") == "audio_overview"
    assert normalize_mode(None, free=True) == "free"
    assert normalize_mode(None, free=False) == "tutor"
    assert normalize_mode("unknown-mode") == "free"


def test_validate_scope():
    assert validate_scope(None) is None
    assert validate_scope({"type": "library"}) == {"type": "library"}
    assert validate_scope({"type": "notebook", "notebook_id": "nb1"}) \
        == {"type": "notebook", "notebook_id": "nb1"}
    for bad in ({"type": "weird"}, {"type": "notebook"},
                {"type": "notebook", "notebook_id": "  "},
                {"type": "notebook", "notebook_id": None},
                "library", {"notebook_id": "nb1"}):
        with pytest.raises(ValueError):
            validate_scope(bad)


def test_unknown_mode_rejected(monkeypatch):
    r = client.post("/agent/chat", json={
        "session_id": "m-400", "message": "hi", "mode": "nope"})
    assert r.status_code == 400, r.text
    assert "unknown mode" in r.json()["detail"]
    assert "modes" in r.json()["detail"]


def test_invalid_scope_rejected():
    for scope in ({"type": "weird"},
                  {"type": "notebook"},
                  {"type": "notebook", "notebook_id": "  "}):
        r = client.post("/agent/chat", json={
            "session_id": "m-400", "message": "hi",
            "mode": "documents", "scope": scope})
        assert r.status_code == 400, r.text
    # A valid notebook scope is accepted and echoed back.
    r = client.post("/agent/chat", json={
        "session_id": "m-400", "message": "hi",
        "mode": "documents",
        "scope": {"type": "notebook", "notebook_id": "nb-llm"}})
    assert r.status_code == 200, r.text
    assert r.json()["scope"] == {"type": "notebook",
                                 "notebook_id": "nb-llm"}


# --- Mode routing -----------------------------------------------------


def test_free_mode_answers_and_badges(monkeypatch):
    """mode=free is today's free chat, and the response carries
    the conversation mode for the client badge."""
    _no_search(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda messages, temperature=0.0, max_tokens=None,
        min_interval=None, exclude=None, **kwargs: "The capital is Paris.")
    body = _chat("m-free", "what is the capital of France?",
                 mode="free")
    assert body["chat_mode"] == "free", body
    assert body["mode"] == "free", body  # tool mode, unchanged
    assert body["reply"] == "The capital is Paris.", body
    assert body["scope"] is None, body


def test_legacy_free_flag_still_maps(monkeypatch):
    """No `mode` in the request: free=True is free chat,
    free=False (or absent) is the tutor — old clients keep
    working."""
    _no_search(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda messages, temperature=0.0, max_tokens=None,
        min_interval=None, exclude=None, **kwargs: "The capital is Paris.")
    assert _chat("m-leg-1", "what is the capital of France?",
                 free=True)["chat_mode"] == "free"
    _no_llm(monkeypatch)
    body = _chat("m-leg-2", "explain photosynthesis")
    assert body["chat_mode"] == "tutor", body
    assert body["intent"] == "explain_topic", body


def test_mode_wins_over_free_flag(monkeypatch):
    """mode=tutor with free=True still routes to the tutor —
    the mode wins, the deprecated flag is ignored."""
    _no_llm(monkeypatch)
    body = _chat("m-win", "explain photosynthesis",
                 mode="tutor", free=True)
    assert body["chat_mode"] == "tutor", body
    assert body["intent"] == "explain_topic", body


# --- Tutor as a mode --------------------------------------------------


def test_tutor_mode_uses_tutor_nodes(monkeypatch):
    """mode=tutor runs the tutor router (no free shortcut): an
    explanation request goes to the tutor's explain node, with
    the tutor's intent and tool — not a free answer."""
    _no_llm(monkeypatch)
    body = _chat("m-tut-1", "explain photosynthesis", mode="tutor")
    assert body["chat_mode"] == "tutor", body
    assert body["intent"] == "explain_topic", body
    assert body["tool"] == "explain_topic", body
    assert "photosynthesis" in body["reply"].lower(), body


def test_tutor_mode_deepthink_reaches_reasoning(monkeypatch):
    """§101: DeepThink IS allowed in tutor (user request
    2026-12-07, reversing §100): a deepthink flag sent with
    mode=tutor routes the explanation through the reasoning
    model and surfaces its thinking — the client button already
    toggles, and now the server honours it."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    monkeypatch.setattr(
        "problem3_agent.agent.fallback_search",
        lambda q, **kwargs: {"provider": None, "results": [],
                             "failed": []})
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat_with_reasoning",
        lambda *a, **k: (json.dumps({
            "definition": "Photosynthesis converts sunlight "
                          "into chemical energy.",
            "key_points": [
                "Plants use chlorophyll to capture light.",
                "Water and carbon dioxide are the inputs."],
            "example": "A leaf in sunlight makes glucose.",
            "common_mistake": "Photosynthesis does not happen "
                              "in the dark."}),
                         "reasoning about photosynthesis", True))

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, **kwargs):
        text = "\n".join(m["content"] for m in messages)
        if "For each numbered sentence below" in text:
            after = text.split("Sentences:", 1)[1]
            lines = [ln for ln in after.splitlines()
                     if ln.split(".")[0].strip().isdigit()]
            return json.dumps({"verdicts": [True] * len(lines)})
        raise AssertionError("unexpected LLM call: " + text[:120])

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("m-tut-2", "explain photosynthesis",
                 mode="tutor", deepthink=True)
    assert body["intent"] == "explain_topic", body
    assert body["thinking"] == "reasoning about photosynthesis", body
    assert body["deepthink_effort"] == "high", body
    assert body["deepthink_status"] == "ok", body
    assert "Photosynthesis converts sunlight" in body["reply"], body


def test_tutor_state_preserved_across_switch(monkeypatch):
    """Switching away from a tutor conversation and back resumes
    it: the quiz started in tutor mode keeps its score and
    position through a free turn in between — the checkpoint is
    keyed by the same session_id (chatTutorSession)."""
    _no_llm(monkeypatch)
    # Tutor: start a quiz on algebra (deterministic bank).
    body = _chat("m-switch", "quiz me on algebra", mode="tutor")
    assert body["intent"] == "generate_quiz", body
    # §88: data.quiz.questions carries only the question being
    # asked (1); the quiz size rides as total_questions (§91
    # default: 10). current_index still lives on the grade
    # payload.
    assert len(body["data"]["quiz"]["questions"]) == 1, body
    assert body["data"]["quiz"]["total_questions"] == 10, body
    # Tutor: answer the first question.
    body = _chat("m-switch", "a", mode="tutor")
    assert body["intent"] == "evaluate_answer", body
    assert body["data"]["quiz"]["current_index"] == 1, body
    # Switch away: a free turn (needs the LLM stubbed back on).
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kwargs: {"provider": None, "results": [],
                                   "failed": []})
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda messages, temperature=0.0, max_tokens=None,
        min_interval=None, exclude=None, **kwargs: "The capital is Paris.")
    body = _chat("m-switch", "what is the capital of France?",
                 mode="free")
    assert body["chat_mode"] == "free", body
    assert "Paris" in body["reply"], body
    # Switch back: the quiz resumes at question 2, not restarted.
    _no_llm(monkeypatch)
    body = _chat("m-switch", "b", mode="tutor")
    assert body["intent"] == "evaluate_answer", body
    assert body["data"]["quiz"]["current_index"] == 2, body
    assert body["data"]["quiz"]["total"] == 10, body


def _make_pdf_bytes(text: str) -> bytes:
    """A one-page PDF with the given text (pypdf only)."""
    from io import BytesIO

    from pypdf import PdfWriter
    from pypdf.generic import (DecodedStreamObject, DictionaryObject,
                               NameObject)
    writer = PdfWriter()
    page = writer.add_blank_page(612, 792)
    stream = DecodedStreamObject()
    stream.set_data(
        f"BT /F1 18 Tf 72 720 Td ({text}) Tj ET".encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    font = DictionaryObject()
    font.update({NameObject("/Type"): NameObject("/Font"),
                 NameObject("/Subtype"): NameObject("/Type1"),
                 NameObject("/BaseFont"): NameObject("/Helvetica")})
    resources = DictionaryObject()
    resources.update({NameObject("/Font"): DictionaryObject(
        {NameObject("/F1"): writer._add_object(font)})})
    page[NameObject("/Resources")] = resources
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_tutor_upload_keyed_by_chat_thread(monkeypatch):
    """The tutor doc upload is keyed by the chat thread: a PDF
    uploaded for the session grounds the tutor in that same
    session (the unified chat's session_id) — the explanation
    comes from the uploaded document, not the model's memory."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    seen = {}

    def _fake_explain(topic, note=None, message="", reasoning=False,
                      **kwargs):
        seen["note"] = note
        seen["reasoning"] = reasoning
        return {"topic": topic or "notes.pdf",
                "definition": "Photosynthesis is how plants make food.",
                "key_points": ["Plants use sunlight.",
                               "They make their own food."],
                "example": "A leaf in sunlight.",
                "common_mistake": "Thinking plants eat soil.",
                "grounded": note is not None,
                "source": note["key"] if note is not None else None}

    def _fake_verify(exp, note):
        return dict(exp, verified=True, dropped=0)

    monkeypatch.setattr("problem3_agent.agent._llm_explain",
                        _fake_explain)
    monkeypatch.setattr("problem3_agent.agent._verify_explanation",
                        _fake_verify)
    pdf_bytes = _make_pdf_bytes(
        "Photosynthesis is how plants make food.")
    r = client.post("/agent/upload",
                    data={"session_id": "m-tut-doc"},
                    files={"file": ("notes.pdf", pdf_bytes,
                                    "application/pdf")})
    assert r.status_code == 200, r.text
    assert r.json()["title"] == "notes.pdf"
    r = client.get("/agent/doc", params={"session_id": "m-tut-doc"})
    assert r.json()["doc"]["title"] == "notes.pdf", r.text
    body = _chat("m-tut-doc", "explain photosynthesis", mode="tutor")
    assert body["intent"] == "explain_topic", body
    # The grounding note IS the uploaded document.
    assert seen["note"] is not None, seen
    assert seen["note"].get("doc_id"), seen
    assert seen["note"]["key"] == "notes.pdf", seen
    assert body["data"]["explanation"]["grounded"] is True, body
    assert body["data"]["explanation"]["source"] == "notes.pdf", body
    # Another thread has no document: same question is grounded
    # elsewhere (the curated note), never in this upload.
    body = _chat("m-other-doc", "explain photosynthesis",
                 mode="tutor")
    assert body["data"]["explanation"]["source"] != "notes.pdf", body


# --- Quiz mode --------------------------------------------------------


def test_quiz_mode_full_loop(monkeypatch):
    """Quiz mode: ask → answer → score, one question at a time,
    with progress in AgentState across turns — the same engine
    as the tutor quiz, driven by the mode."""
    _no_llm(monkeypatch)
    body = _chat("m-quiz", "quiz me on algebra", mode="quiz")
    assert body["chat_mode"] == "quiz", body
    assert body["intent"] == "generate_quiz", body
    assert len(body["data"]["quiz"]["questions"]) == 1, body
    assert body["data"]["quiz"]["total_questions"] == 10, body
    assert "Question 1" in body["reply"], body
    # §91: the default quiz is 10 questions — answer all 10.
    for i, letter in enumerate(
            ["a", "b", "c", "d", "a", "b", "c", "d", "a", "b"]):
        body = _chat("m-quiz", letter, mode="quiz")
        assert body["intent"] == "evaluate_answer", body
        assert body["data"]["quiz"]["current_index"] == i + 1, body
        if i < 9:
            assert f"Question {i + 2}" in body["reply"], body
    assert "Quiz finished" in body["reply"], body
    assert body["data"]["evaluation"]["finished"] is True, body


def test_quiz_mode_asks_for_topic_then_starts(monkeypatch):
    """Quiz mode with no topic asks for one (clarify), and the
    supplied topic then starts the quiz — the pending
    clarification completes inside quiz mode."""
    _no_llm(monkeypatch)
    body = _chat("m-quiz-2", "start a quiz", mode="quiz")
    assert body["intent"] == "clarify", body
    assert "quiz" in body["reply"].lower(), body
    body = _chat("m-quiz-2", "algebra", mode="quiz")
    assert body["intent"] == "generate_quiz", body
    assert len(body["data"]["quiz"]["questions"]) == 1, body
    assert body["data"]["quiz"]["total_questions"] == 10, body


def test_quiz_mode_fresh_request_restarts(monkeypatch):
    """While a quiz is active, a fresh quiz request on a new
    topic starts a new quiz instead of being graded as an
    answer."""
    _no_llm(monkeypatch)
    _chat("m-quiz-3", "quiz me on algebra", mode="quiz")
    body = _chat("m-quiz-3", "quiz me on fractions", mode="quiz")
    assert body["intent"] == "generate_quiz", body
    assert len(body["data"]["quiz"]["questions"]) == 1, body
    assert body["data"]["quiz"]["total_questions"] == 10, body
    assert body["data"]["quiz"]["topic"] == "fractions", body


# --- Prompt modes -----------------------------------------------------

_PROMPT_MODES = {
    "socratic": "Socratic mode",
    # writing was a prompt mode until §100 (Item 5): it now
    # honours the Search pill, so it is NOT in the
    # ignores-pills set any more — see
    # test_fix100_tutor_writing_search.py for its own tests
    # (search grounds, DeepThink stays ignored).
    "summarize": "Summarise mode",
    "translate": "Translation mode",
    # study_plan is NOT a free-chain prompt mode any more (§96,
    # F2): it renders a deterministic table through the tutor's
    # plan node — see test_study_plan_mode_renders_table below.
    "voice": "Voice mode",
    "flashcards": "Flashcards mode",
}


@pytest.mark.parametrize("mode,marker", sorted(_PROMPT_MODES.items()))
def test_prompt_mode_constrained_system_prompt(monkeypatch, mode, marker):
    """Each prompt mode runs the free chain with its own
    constrained system instruction — the marker text is in the
    system prompt sent to the model, and the reply comes back
    badged with the mode."""
    _no_search(monkeypatch)
    seen = {}

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, **kwargs):
        seen["system"] = "\n".join(
            m["content"] for m in messages if m["role"] == "system")
        # The translate kind-check (§96, P2-9) requires the
        # reply in the target script: the stub answers in
        # Arabic for the translation mode, "Mode answer." else.
        if "Translation mode" in seen["system"]:
            return "التمثيل الضوئي."
        return "Mode answer."

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("m-prompt", "photosynthesis", mode=mode)
    assert body["chat_mode"] == mode, body
    if mode == "translate":
        assert body["reply"] == "التمثيل الضوئي.", body
    else:
        assert body["reply"] == "Mode answer.", body
    assert marker in seen["system"], seen


def test_study_plan_mode_renders_table_deterministically(monkeypatch):
    """§96 (F2, live): the legacy study-plan mode renders a real
    table through the tutor's plan node — never the free LLM
    chain's numbered list of timed steps. The LLM is never
    called, and search / DeepThink pills are ignored like any
    other prompt mode."""
    _no_search(monkeypatch)

    def _must_not_run(*args, **kwargs):
        raise AssertionError("no LLM call may run for a study plan")

    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _must_not_run)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat", _must_not_run)
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _must_not_run)
    body = _chat("m-plan", "photosynthesis", mode="study_plan",
                 force_search=True, deepthink=True)
    assert body["chat_mode"] == "study_plan", body
    assert "| Day | Topic | Task |" in body["reply"], body
    assert body["data"]["plan"]["topic"] == "photosynthesis", body
    assert body["thinking"] is None, body


@pytest.mark.parametrize("mode", sorted(_PROMPT_MODES))
def test_prompt_mode_ignores_pills(monkeypatch, mode):
    """Search / DeepThink flags sent with a prompt mode are
    ignored: the reasoning model never runs and no search is
    forced. (The message is a plain general question, so the
    router itself wants no search either — any search here
    could only come from the pill.)"""
    _no_search(monkeypatch)

    def _must_not_run(*args, **kwargs):
        raise AssertionError("chat_with_reasoning must not run "
                             "in a prompt mode")

    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _must_not_run)

    def _must_not_search(q, **kwargs):
        raise AssertionError("fallback_search must not run in a "
                             "prompt mode")

    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        _must_not_search)

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, **kwargs):
        # The translate kind-check (§96, P2-9) requires the
        # reply in the target script — see the test above.
        system = "\n".join(
            m["content"] for m in messages if m["role"] == "system")
        if "Translation mode" in system:
            return "التمثيل الضوئي."
        return "Mode answer."

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("m-pill", "Explain photosynthesis",
                 mode=mode, force_search=True, deepthink=True)
    assert body["chat_mode"] == mode, body
    if mode == "translate":
        assert body["reply"] == "التمثيل الضوئي.", body
    else:
        assert body["reply"] == "Mode answer.", body
    assert body["thinking"] is None, body
    assert body["data"]["free_chat"].get("search") is None, body


def test_summarize_mode_uses_context(monkeypatch):
    """Summarize mode with an attached document summarises that
    context — the supplied text is in the system prompt."""
    _no_search(monkeypatch)
    seen = {}

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, **kwargs):
        seen["system"] = "\n".join(
            m["content"] for m in messages if m["role"] == "system")
        return "Summary here."

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("m-sum", "summarise this", mode="summarize",
                 context="Photosynthesis is how plants make food.",
                 context_source="notes.pdf")
    assert body["reply"] == "Summary here.", body
    assert "Photosynthesis is how plants make food." in seen["system"]
    assert "Summarise mode" in seen["system"], seen
    # §98 (F-12): a summarize-tool answer wears NO RAG badge —
    # the reply is a transformation of supplied text, not a
    # grounded answer. (The old expectation, grounded True /
    # source notes.pdf, is the behaviour F-12 removes.)
    assert body["data"]["free_chat"]["grounded"] is False, body
    assert body["data"]["free_chat"]["source"] is None, body


# --- Marker modes -----------------------------------------------------


@pytest.mark.parametrize("mode,redirect", sorted(MODE_MARKERS.items()))
def test_marker_mode_returns_redirect_not_report(mode, redirect):
    """deep_research / audio_overview never hallucinate a report
    or audio through /agent/chat: a short redirect-style reply,
    no LLM call, and a mode_marker the client can act on."""
    def _must_not_run(*args, **kwargs):
        raise AssertionError("no LLM call may run for a marker mode")

    # (The LLM is not even consulted: stub chat to fail loudly.)
    import problem3_agent.agent as _am
    orig_chat = _am.llm.chat
    orig_reasoning = _am.llm.chat_with_reasoning
    _am.llm.chat = _must_not_run
    _am.llm.chat_with_reasoning = _must_not_run
    try:
        body = _chat("m-marker", "research AI in education",
                     mode=mode)
    finally:
        _am.llm.chat = orig_chat
        _am.llm.chat_with_reasoning = orig_reasoning
    assert body["chat_mode"] == mode, body
    assert body["reply"], body
    assert body["data"]["mode_marker"]["mode"] == mode, body
    assert body["data"]["mode_marker"]["redirect"] == redirect, body
    assert body["tool"] == "mode_marker", body


# --- Documents mode ---------------------------------------------------


def test_documents_mode_routes_to_rag(monkeypatch):
    """Documents mode never free-answers from library docs: with
    no attached context it returns needs_documents (empty reply)
    so the caller runs /qa/ask — even for a question the free
    router would otherwise answer itself."""
    _no_search(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda messages, temperature=0.0, max_tokens=None,
        min_interval=None, exclude=None, **kwargs: "The capital is Paris.")
    body = _chat("m-doc", "what is the capital of France?",
                 mode="documents")
    assert body["chat_mode"] == "documents", body
    assert body["data"]["free_chat"]["needs_documents"] is True, body
    assert body["reply"] == "", body


def test_documents_mode_with_context_answers_from_it(monkeypatch):
    """Documents mode WITH an attached document answers from
    that context (the free fallback after a RAG abstention) —
    grounded in the attachment, never in the library."""
    _no_search(monkeypatch)
    seen = {}

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, **kwargs):
        seen["system"] = "\n".join(
            m["content"] for m in messages if m["role"] == "system")
        return "From your document: photosynthesis."

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("m-doc-2", "summarise this", mode="documents",
                 context="Photosynthesis is how plants make food.",
                 context_source="notes.pdf")
    assert body["data"]["free_chat"]["needs_documents"] is False, body
    assert "photosynthesis" in body["reply"].lower(), body
    assert "Photosynthesis is how plants make food." in seen["system"]
    assert body["data"]["free_chat"]["grounded"] is True, body


# --- Decision 81 (free by default, no library search) ----------------


def test_decision_81_free_by_default_no_library_search(monkeypatch):
    """Free mode is free by default: a general question is
    answered from the model, never routed to the library — the
    needs_documents flag is explicitly False."""
    _no_search(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda messages, temperature=0.0, max_tokens=None,
        min_interval=None, exclude=None, **kwargs: "Deep learning is a "
        "branch of machine learning.")
    body = _chat("m-81", "اشرح لي التعلم العميق", mode="free",
                 check_documents=True)
    assert body["chat_mode"] == "free", body
    assert body["data"]["free_chat"]["needs_documents"] is False, body
    assert "Deep learning" in body["reply"], body


def test_decision_81_document_question_still_routes(monkeypatch):
    """With check_documents, a question about the user's own
    documents still returns needs_documents in free mode —
    the router's decision, unchanged by the modes build."""
    _no_search(monkeypatch)

    def _fake_json(prompt, min_interval=None):
        import json
        return json.loads(
            '{"intent": "general_question", "memory_keys": [], '
            '"need_conversation_history": false, '
            '"need_web_search": false, "confidence": 0.9, '
            '"needs_documents": true}')

    monkeypatch.setattr("problem3_agent.free_router._llm_json",
                        _fake_json)
    body = _chat("m-81b", "what is in my uploaded file?",
                 mode="free", check_documents=True)
    assert body["data"]["free_chat"]["needs_documents"] is True, body
    assert body["reply"] == "", body


# --- Code-emission guarantee ------------------------------------------


def test_free_system_prompt_asks_for_code_example(monkeypatch):
    """The live-verified gap (round 11 follow-up): 'اشرح لي
    التعلم العميق' must include a small PyTorch example — the
    fix is prompt-side, so the system prompt sent to the model
    must carry the code-example instruction. (Fails on
    pre-build code, where the instruction is absent.)"""
    _no_search(monkeypatch)
    seen = {}

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, **kwargs):
        seen["system"] = "\n".join(
            m["content"] for m in messages if m["role"] == "system")
        return "Deep learning uses neural networks."

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    _chat("m-code-1", "اشرح لي التعلم العميق", mode="free")
    assert _CODE_EXAMPLE_RULE in seen["system"], seen


def test_technical_answer_keeps_fenced_code_block(monkeypatch):
    """End to end: a technical answer carrying a fenced Python
    block keeps it intact through the whole pipeline (rewrite
    acceptance + repair skip + handle_message sanitise)."""
    _no_search(monkeypatch)
    answer = ("التعلم العميق يستخدم الشبكات العصبية.\n\n"
              "```python\nimport torch\n"
              "model = torch.nn.Linear(128, 10)\n```\n\n"
              "هذا مثال بسيط على طبقة خطية.")
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda messages, temperature=0.0, max_tokens=None,
        min_interval=None, exclude=None, **kwargs: answer)
    body = _chat("m-code-2", "اشرح لي التعلم العميق", mode="free")
    assert "```python" in body["reply"], body
    assert "torch.nn.Linear(128, 10)" in body["reply"], body


def test_rewrite_prompt_asks_for_code_when_draft_has_none(monkeypatch):
    """The DeepThink rewrite instruction: a technical draft with
    no code example must be rewritten WITH one added — the
    prompt the rewriter sees carries the add-code rule. (Fails
    on pre-build code.)"""
    seen = {}
    draft = ("التعلم العميق هو فرع من تعلم الآلة يستخدم الشبكات "
             "العصبية العميقة ذات الطبقات المتعددة لتعلم تمثيلات "
             "معقدة من البيانات، ويستخدم في الرؤية الحاسوبية "
             "ومعالجة اللغة الطبيعية.")
    rewrite = (draft + "\n\n```python\nimport torch\n"
               "model = torch.nn.Linear(128, 10)\n```")

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None,
                   groq_failover=True, **kwargs):
        seen["prompt"] = "\n".join(
            m["content"] for m in messages)
        return rewrite

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    out = _rewrite_deepthink_answer("اشرح لي التعلم العميق",
                                    draft, None)
    assert out is not None, "rewrite must be accepted"
    assert "```python" in out, out
    assert "torch.nn.Linear(128, 10)" in out, out
    assert "code example" in seen["prompt"], seen


def test_rewrite_prompt_skips_code_rule_when_draft_has_code(monkeypatch):
    """A draft that already has a code block needs no addition:
    the rewrite prompt does not ask for one (the verbatim rule
    covers it), and the block survives byte-for-byte."""
    draft = ("التعلم العميق يستخدم الشبكات العصبية.\n\n"
             "```python\nimport torch\n"
             "model = torch.nn.Linear(128, 10)\n```\n\n"
             "هذا مثال بسيط على طبقة خطية.")
    seen = {}

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None,
                   groq_failover=True, **kwargs):
        seen["prompt"] = "\n".join(
            m["content"] for m in messages)
        return draft

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    out = _rewrite_deepthink_answer("اشرح لي التعلم العميق",
                                    draft, None)
    assert out == draft, out
    assert "contains no code example" not in seen["prompt"], seen


# --- DeepThink rewrite still working (round 10/11) -------------------


def test_deepthink_rewrite_still_runs_in_free_mode(monkeypatch):
    """DeepThink in free mode: the reasoning model answers, the
    clean default model rewrites it (exclude nvidia), the reply
    is the rewrite — and the boundary repair is skipped for it
    (deepthink_rewritten), so the rewrite's own wording is
    never re-translated."""
    _no_search(monkeypatch)
    reasoning_calls = []
    draft = ("YOLO هو اختصار لـ You Only Look Once، وهو عائلة من "
             "نماذج التعلم العميق للكشف عن الأجسام في الوقت "
             "الحقيقي. يعمل النموذج عن طريق تقسيم الصورة إلى شبكة "
             "وتوقع المربعات المحيطة والفئات دفعة واحدة.")
    rewrite = ("YOLO هو اختصار لـ You Only Look Once، وهو نموذج "
               "للكشف عن الأجسام في الوقت الحقيقي، يعمل عن طريق "
               "تقسيم الصورة إلى شبكة وتوقع المربعات المحيطة "
               "والفئات دفعة واحدة.")

    def _fake_reasoning(messages, temperature=0.0, max_tokens=None,
                        min_interval=None, **kwargs):
        reasoning_calls.append(messages)
        return ("<think>plan</think>" + draft, "api reasoning", True)

    monkeypatch.setattr("problem3_agent.agent.llm.chat_with_reasoning",
                        _fake_reasoning)
    seen = {}

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None,
                   groq_failover=True, **kwargs):
        seen["exclude"] = exclude
        seen["prompt"] = "\n".join(
            m["content"] for m in messages if m["role"] == "user")
        return rewrite

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("m-dt", "اشرح لي YOLO", mode="free", deepthink=True)
    assert reasoning_calls, body
    assert seen["exclude"] == {"nvidia"}, seen
    # The reply IS the rewrite, byte for byte — the rewrite was
    # accepted (length ratio holds) and the boundary repair was
    # skipped for it (deepthink_rewritten), so the rewrite's own
    # wording ("You Only Look Once") was never re-translated.
    assert body["reply"] == rewrite, body
    assert "أنت فقط انظر مرة" not in body["reply"], body
    assert body["thinking"] is not None, body


def test_deepthink_allowed_in_documents_mode(monkeypatch):
    """DeepThink IS allowed in documents mode (with an attached
    document): the reasoning path runs there too."""
    _no_search(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat_with_reasoning",
        lambda *a, **k: ("The document says photosynthesis.",
                         "api reasoning", True))
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda messages, temperature=0.0, max_tokens=None,
        min_interval=None, exclude=None, **kwargs: "rewrite")
    body = _chat("m-dt-doc", "summarise this", mode="documents",
                 deepthink=True,
                 context="Photosynthesis is how plants make food.",
                 context_source="notes.pdf")
    assert body["chat_mode"] == "documents", body
    assert body["thinking"] is not None, body
    assert body["data"]["free_chat"]["needs_documents"] is False, body


# --- Per-message mode (change 2) --------------------------------------


def _llm_on(monkeypatch):
    """The free/prompt modes need the LLM stubbed back on (the
    tutor/quiz engine runs without one). The free router is
    pinned to a general question too, so no message in the
    sequence depends on its LLM fallback."""
    monkeypatch.setattr("problem3_agent.agent.llm.available",
                        lambda: True)
    monkeypatch.setattr("problem3_agent.agent.gemini_config",
                        lambda: None)
    monkeypatch.setattr("problem3_agent.agent.fallback_search",
                        lambda q, **kwargs: {"provider": None, "results": [],
                                   "failed": []})
    monkeypatch.setattr(
        "problem3_agent.free_router._llm_json",
        lambda prompt, min_interval=None: {
            "intent": "general_question", "memory_keys": [],
            "need_conversation_history": False,
            "need_web_search": False, "confidence": 0.9,
            "needs_documents": False})
    monkeypatch.setattr(
        "problem3_agent.agent.llm.chat",
        lambda messages, temperature=0.0, max_tokens=None,
        min_interval=None, exclude=None, **kwargs: "The capital is Paris.")


def test_per_message_mode_all_modes_one_session(monkeypatch):
    """Change 2: ONE session, all modes (7 listed + 9 legacy) —
    every reply is
    badged with the mode of ITS OWN message, and the tutor
    quiz started first resumes after every switch. One chat
    that uses 10 modes must not become 10 chats: the whole
    sequence runs on one session id, one LangGraph thread,
    and the quiz state (current_index) advances across the
    tutor/quiz turns no matter how many other modes ran in
    between. (Fails on pre-change code, where switching to
    tutor started a separate tutor conversation.)"""
    _no_llm(monkeypatch)
    # Tutor: start a quiz on algebra, answer question 1.
    body = _chat("m-13", "quiz me on algebra", mode="tutor")
    assert body["chat_mode"] == "tutor", body
    assert body["intent"] == "generate_quiz", body
    body = _chat("m-13", "a", mode="tutor")
    assert body["intent"] == "evaluate_answer", body
    assert body["data"]["quiz"]["current_index"] == 1, body
    # Free turn in the same session.
    _llm_on(monkeypatch)
    body = _chat("m-13", "what is the capital of France?",
                 mode="free")
    assert body["chat_mode"] == "free", body
    assert "Paris" in body["reply"], body
    # Documents turn: no attached context, so it routes to
    # the RAG path (needs_documents, empty reply) — still
    # the same session.
    body = _chat("m-13", "what is the capital of France?",
                 mode="documents")
    assert body["chat_mode"] == "documents", body
    assert body["data"]["free_chat"]["needs_documents"] is True, body
    # Quiz mode answers the SAME quiz the tutor started —
    # the two modes share one engine and one session state.
    _no_llm(monkeypatch)
    body = _chat("m-13", "b", mode="quiz")
    assert body["chat_mode"] == "quiz", body
    assert body["intent"] == "evaluate_answer", body
    assert body["data"]["quiz"]["current_index"] == 2, body
    # The prompt modes, each badged with its own mode.
    _llm_on(monkeypatch)
    for mode, message in (
            ("flashcards", "flashcards for photosynthesis"),
            ("socratic", "why is the sky blue?"),
            ("voice", "tell me about space"),
            ("study_plan", "study plan for physics"),
            ("writing", "write an intro about AI"),
            ("summarize", "summarise photosynthesis"),
            ("translate", "translate this to Arabic")):
        body = _chat("m-13", message, mode=mode)
        assert body["chat_mode"] == mode, body
        assert body["reply"], body
    # The marker modes: a redirect reply, never a hallucinated
    # report or audio — still the same session.
    for mode in ("deep_research", "audio_overview"):
        body = _chat("m-13", "research AI in education", mode=mode)
        assert body["chat_mode"] == mode, body
        assert body["tool"] == "mode_marker", body
    # Simplify (change 7): the Problem 4 engine, in the same
    # session, with its per-message level — the hard words go,
    # the quiz state is untouched.
    body = _chat("m-13",
                 "The experiment will commence at approximately "
                 "nine o'clock.",
                 mode="simplify", simplify_level="very_simple")
    assert body["chat_mode"] == "simplify", body
    assert "commence" not in body["reply"], body
    assert "approximately" not in body["reply"], body
    assert body["data"]["simplify"]["level"] == "very_simple", body
    assert body["data"]["simplify"]["age_group"] == "7-9", body
    # Back to tutor: the quiz resumes at question 3 — nothing
    # in between reset it — and finishes on the 10th answer
    # (§91 default quiz size).
    _no_llm(monkeypatch)
    body = _chat("m-13", "c", mode="tutor")
    assert body["chat_mode"] == "tutor", body
    assert body["intent"] == "evaluate_answer", body
    assert body["data"]["quiz"]["current_index"] == 3, body
    assert body["data"]["evaluation"]["finished"] is False, body
    for letter in ["d", "a", "b", "c", "d", "a", "b"]:
        body = _chat("m-13", letter, mode="tutor")
        assert body["intent"] == "evaluate_answer", body
    assert body["data"]["quiz"]["current_index"] == 10, body
    assert body["data"]["evaluation"]["finished"] is True, body
    # One thread: the checkpoint still holds the finished quiz
    # for this session id.
    session = get_session("m-13")
    assert session["current_quiz"]["current_index"] == 10, session


def test_tutor_resumes_after_interleaved_free_modes(monkeypatch):
    """Tutor state survives interleaved non-tutor messages:
    quiz, three free turns, then the next tutor answer grades
    question 2 — not a restart."""
    _no_llm(monkeypatch)
    _chat("m-resume", "quiz me on algebra", mode="tutor")
    _chat("m-resume", "a", mode="tutor")
    _llm_on(monkeypatch)
    for _ in range(3):
        body = _chat("m-resume", "what is the capital of France?",
                     mode="free")
        assert body["chat_mode"] == "free", body
    _no_llm(monkeypatch)
    body = _chat("m-resume", "b", mode="tutor")
    assert body["intent"] == "evaluate_answer", body
    assert body["data"]["quiz"]["current_index"] == 2, body


def test_chat_mode_field_accepted_and_wins(monkeypatch):
    """The contract field is `chat_mode`: a request carrying
    only chat_mode routes by it, and when both `chat_mode`
    and the legacy `mode` are present they agree — chat_mode
    wins. (Fails on pre-change code, which read only `mode`
    and silently dropped `chat_mode`.)"""
    _no_llm(monkeypatch)
    body = _chat("m-cm-1", "explain photosynthesis",
                 chat_mode="tutor")
    assert body["chat_mode"] == "tutor", body
    assert body["intent"] == "explain_topic", body
    body = _chat("m-cm-2", "explain photosynthesis",
                 chat_mode="tutor", mode="free")
    assert body["chat_mode"] == "tutor", body
    assert body["intent"] == "explain_topic", body


def test_unknown_chat_mode_rejected(monkeypatch):
    r = client.post("/agent/chat", json={
        "session_id": "m-cm-400", "message": "hi",
        "chat_mode": "nope"})
    assert r.status_code == 400, r.text
    assert "unknown mode" in r.json()["detail"]


# --- Language follows the message (change 5) --------------------------


def test_free_mixed_arabic_question_is_retried_in_arabic(monkeypatch):
    """Change 5, the reported shape: 'اريد machine learning'
    is an ARABIC question even though Latin letters outnumber
    Arabic ones. A fully English first reply must be detected
    as a mismatch and retried in Arabic — not kept. (Fails on
    pre-change code: the dominant-script test called the
    question English, so no retry ever fired.)"""
    _no_search(monkeypatch)
    monkeypatch.setattr(
        "problem3_agent.free_router._llm_json",
        lambda prompt, min_interval=None: {
            "intent": "general_question", "memory_keys": [],
            "need_conversation_history": False,
            "need_web_search": False, "confidence": 0.9,
            "needs_documents": False})
    english = ("Machine learning is a branch of artificial "
               "intelligence. It allows systems to learn from "
               "data and improve over time.")
    arabic = ("تعلم الآلة هو فرع من الذكاء الاصطناعي يتيح "
              "للأنظمة التعلم من البيانات.")

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, **kwargs):
        system = "\n".join(m["content"] for m in messages
                           if m["role"] == "system")
        if "IMPORTANT: the user's message is in Arabic" in system:
            return arabic
        return english

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    body = _chat("m-lang-1", "اريد machine learning", mode="free")
    assert body["reply"] == arabic, body
    actions = [s["action"] for s in body["trace"]]
    assert "language_retry_used" in actions, body


def test_language_mismatch_mixed_question_is_arabic():
    """The mismatch detector reads a mixed question as Arabic:
    an Arabic reply (even one full of English tech terms) is
    not a mismatch, and a fully English reply is."""
    assert _language_mismatch(
        "اريد machine learning",
        "تعلم الآلة (Machine Learning) هو فرع من الذكاء "
        "الاصطناعي.") is False
    assert _language_mismatch(
        "اريد machine learning",
        "Machine learning is a branch of artificial "
        "intelligence.") is True
    assert _language_mismatch(
        "Explain machine learning",
        "Machine learning is a branch of artificial "
        "intelligence.") is False


def test_free_system_prompt_carries_mixed_language_rule(monkeypatch):
    """The free system prompt names the mixed-input rule for an
    Arabic question: Arabic prose, English technical terms in
    their standard form, never translated. (Fails on
    pre-change code, where the rule said only 'same language'
    and the model translated the terms.)"""
    _no_search(monkeypatch)
    seen = {}

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None, **kwargs):
        seen["system"] = "\n".join(
            m["content"] for m in messages if m["role"] == "system")
        return "تعلم الآلة هو فرع من الذكاء الاصطناعي."

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    _chat("m-lang-2", "اريد machine learning", mode="free")
    assert "keep the technical terms in English in their " \
        "standard form" in seen["system"], seen
    assert "never translate a technical term" in seen["system"], seen


def test_deepthink_rewrite_uses_question_language_mixed(monkeypatch):
    """The DeepThink rewrite targets the QUESTION's language
    by the any-Arabic rule: 'اريد machine learning' rewrites
    in Arabic, not English. The failover/exclusion logic is
    untouched — only the target language changed. (Fails on
    pre-change code, where the dominant-script target was
    English.)"""
    seen = {}
    draft = ("Machine learning is a branch of artificial "
             "intelligence. It allows systems to learn from data "
             "and improve over time without being explicitly "
             "programmed. Common applications include image "
             "recognition and natural language processing.")
    rewrite = ("تعلم الآلة هو فرع من الذكاء الاصطناعي يتيح "
               "للأنظمة التعلم من البيانات والتحسن مع الوقت دون "
               "برمجة صريحة. من تطبيقاته الشائعة تمييز الصور "
               "ومعالجة اللغة الطبيعية.")

    def _fake_chat(messages, temperature=0.0, max_tokens=None,
                   min_interval=None, exclude=None,
                   groq_failover=True, **kwargs):
        seen["prompt"] = "\n".join(
            m["content"] for m in messages)
        seen["exclude"] = exclude
        return rewrite

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake_chat)
    out = _rewrite_deepthink_answer("اريد machine learning",
                                    draft, None)
    assert out == rewrite, out
    assert "clean, natural Arabic" in seen["prompt"], seen
    assert seen["exclude"] == {"nvidia"}, seen


def test_tutor_explain_uses_message_language_not_note(monkeypatch):
    """Tutor explain: an Arabic question about an English note
    is explained in Arabic — the note's language no longer
    decides. (Fails on pre-change code, which wrote the
    explanation in the note's language.) F9: the fake reply
    comes back in English, so the explanation is rewritten
    into Arabic — the first prompt still carries the Arabic
    instruction, and the retry is a second call."""
    seen = {"prompts": []}

    def _fake_json(prompt, min_interval=None):
        seen["prompts"].append(prompt)
        return {"definition": "Photosynthesis is how plants "
                              "make food.",
                "key_points": ["Plants use sunlight."],
                "example": "A leaf in sunlight.",
                "common_mistake": "Thinking plants eat soil."}

    monkeypatch.setattr("problem3_agent.agent._llm_json", _fake_json)
    note = {"key": "photo.txt",
            "text": "Photosynthesis is how plants make food."}
    _llm_explain("photosynthesis", note,
                 message="اشرح التمثيل الضوئي")
    assert seen["prompts"], seen
    assert "Write the explanation in Arabic" in seen["prompts"][0], seen
    assert "Keep technical terms in English" in seen["prompts"][0], seen
    assert len(seen["prompts"]) == 2, seen
    assert "Rewrite the explanation below in Arabic" in seen["prompts"][1], seen
    # And the mirror: an English question about an Arabic note
    # is explained in English — and the stubbed English reply
    # already matches, so there is no retry.
    seen["prompts"].clear()
    ar_note = {"key": "photo-ar.txt",
               "text": "التمثيل الضوئي هو كيف تصنع النباتات غذاءها."}
    _llm_explain("photosynthesis", ar_note,
                 message="explain photosynthesis")
    assert len(seen["prompts"]) == 1, seen
    assert "Write the explanation in English" in seen["prompts"][0], seen


def test_tutor_quiz_uses_message_language_not_note(monkeypatch):
    """Tutor quiz: same rule as explain — the questions follow
    the student's message, not the note."""
    seen = {}

    def _fake_json(prompt, min_interval=None):
        seen["prompt"] = prompt
        return {"questions": [
            {"question": "q1", "options": ["a", "b", "c", "d"],
             "correct": 0, "explanation": "e1"},
            {"question": "q2", "options": ["a", "b", "c", "d"],
             "correct": 1, "explanation": "e2"},
            {"question": "q3", "options": ["a", "b", "c", "d"],
             "correct": 2, "explanation": "e3"}]}

    monkeypatch.setattr("problem3_agent.agent._llm_json", _fake_json)
    note = {"key": "photo.txt",
            "text": "Photosynthesis is how plants make food."}
    _llm_quiz("photosynthesis", note,
              message="اختبرني في التمثيل الضوئي", count=3)
    assert "Write the questions in Arabic" in seen["prompt"], seen


# --- Simplify mode (change 7, Problem 4 engine) ----------------------


def _stub_simplify(monkeypatch):
    """Replace the Problem 4 engine with a recording stub so
    the level mapping is pinned without depending on the
    engine's own behaviour."""
    seen = {}

    def _fake(text, age_group, highlight_keywords=True):
        seen["text"] = text
        seen["age_group"] = age_group
        seen["highlight_keywords"] = highlight_keywords
        return {"original_text": text,
                "simplified_text": "Simple version.",
                "sentences": ["Simple version."],
                "key_words": [],
                "read_aloud_script": "Simple version.",
                "formatting_hints": {},
                "reading_level_before": {},
                "reading_level_after": {},
                "mode": "rule-based-fallback"}

    monkeypatch.setattr("problem4_inclusive.simplify.simplify",
                        _fake)
    return seen


def _force_rule_based(monkeypatch):
    """The real engine, rule-based only: Problem 4's LLM is
    off whatever the environment holds."""
    monkeypatch.setattr(
        "problem4_inclusive.simplify.llm.available",
        lambda: False)


def test_simplify_level_mapping(monkeypatch):
    """Change 7: the client's level rides per-message and maps
    to the engine's age_group — very_simple is the youngest
    (7-9), simple is 10-12, medium is the engine default
    (None), and no level at all defaults to simple. (Fails on
    pre-change code, which has no simplify mode at all.)"""
    cases = [("very_simple", "7-9"), ("simple", "10-12"),
             ("medium", None)]
    for level, age_group in cases:
        seen = _stub_simplify(monkeypatch)
        body = _chat("m-simp-map",
                     "The experiment will commence soon.",
                     mode="simplify", simplify_level=level)
        assert body["chat_mode"] == "simplify", body
        assert body["reply"] == "Simple version.", body
        assert seen["age_group"] == age_group, (level, seen)
        assert body["data"]["simplify"]["level"] == level, body
        assert body["data"]["simplify"]["age_group"] == age_group, \
            body
    seen = _stub_simplify(monkeypatch)
    body = _chat("m-simp-map", "The experiment will commence soon.",
                 mode="simplify")
    assert seen["age_group"] == "10-12", seen
    assert body["data"]["simplify"]["level"] == "simple", body


def test_simplify_real_engine_english(monkeypatch):
    """The real Problem 4 engine, rule-based: an English
    passage is actually simplified — hard words replaced,
    key words extracted — and the reply echoes the mode and
    the engine's own mode. (Fails on pre-change code.)"""
    _force_rule_based(monkeypatch)
    body = _chat("m-simp-en",
                 "The experiment will commence at approximately "
                 "nine o'clock.",
                 mode="simplify", simplify_level="very_simple")
    assert body["chat_mode"] == "simplify", body
    assert body["reply"] == \
        "The experiment will start at about nine o'clock.", body
    assert body["mode"] == "rule-based-fallback", body
    data = body["data"]["simplify"]
    assert data["language"] == "en", data
    assert data["engine_mode"] == "rule-based-fallback", data
    assert data["sentences"] == [body["reply"]], data
    assert data["reading_level_after"], data


def test_simplify_detect_language():
    """The multilingual detector: Arabic script means Arabic
    even in a mixed passage, Latin text is scored on
    stopwords, and a text no rule recognises is "unknown"."""
    assert _detect_language("التمثيل الضوئي عملية مهمة.") == (
        "ar", "Arabic")
    assert _detect_language("Photosynthesis is important.") == (
        "en", "English")
    assert _detect_language(
        "La photosynthèse est le processus des plantes.") == (
        "fr", "French")
    assert _detect_language(
        "La fotosíntesis es el proceso de las plantas.") == (
        "es", "Spanish")
    assert _detect_language("Xyzzy qwerty zqxj.") == (
        "unknown", None)


def _stub_llm_simplify(monkeypatch, simplified):
    """Stub the LLM chain for a simplify call: records the
    prompt and kwargs, returns the given simplification."""
    seen = {}

    def _fake(messages, temperature=0.0, **kwargs):
        seen["prompt"] = "\n".join(
            m["content"] for m in messages)
        seen["kwargs"] = kwargs
        return simplified

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _fake)
    return seen


def test_simplify_arabic_llm(monkeypatch):
    """Multilingual simplification: an Arabic passage comes
    back GENUINELY simpler Arabic through the LLM chain — not
    the old rule-based passthrough. The prompt carries the
    detected language (Arabic) and the level, and the reasoning
    model is excluded from the call."""
    passage = ("التمثيل الضوئي هو العملية التي تستخدمها النباتات "
               "لتحويل ضوء الشمس إلى طاقة كيميائية مخزنة في "
               "الجلوكوز.")
    simplified = "النباتات تستخدم ضوء الشمس لتصنع طعامها."
    seen = _stub_llm_simplify(monkeypatch, simplified)
    body = _chat("m-simp-ar", passage, mode="simplify",
                 simplify_level="very_simple")
    assert body["chat_mode"] == "simplify", body
    assert body["reply"] == simplified, body
    assert body["reply"] != passage, body
    assert len(body["reply"]) < len(passage), body
    assert not any("a" <= ch <= "z" or "A" <= ch <= "Z"
                   for ch in body["reply"]), body
    assert body["mode"] == "llm", body
    data = body["data"]["simplify"]
    assert data["language"] == "ar", data
    assert data["language_name"] == "Arabic", data
    assert data["engine_mode"] == "llm", data
    assert data["level"] == "very_simple", data
    assert data["sentences"] == [simplified], data
    assert "Arabic" in seen["prompt"], seen
    assert "very_simple" in seen["prompt"], seen
    assert "nvidia" in seen["kwargs"].get("exclude", set()), seen


def test_simplify_french_llm(monkeypatch):
    """A third language: a French passage is simplified in
    French — the prompt names French, the reply is the French
    simplification, and the language field says so."""
    passage = ("La photosynthèse est le processus par lequel "
               "les plantes transforment la lumière du soleil "
               "en énergie chimique stockée dans le glucose.")
    simplified = ("Les plantes utilisent la lumière du soleil "
                  "pour faire leur nourriture.")
    seen = _stub_llm_simplify(monkeypatch, simplified)
    body = _chat("m-simp-fr", passage, mode="simplify")
    assert body["chat_mode"] == "simplify", body
    assert body["reply"] == simplified, body
    assert body["reply"] != passage, body
    assert len(body["reply"]) < len(passage), body
    data = body["data"]["simplify"]
    assert data["language"] == "fr", data
    assert data["language_name"] == "French", data
    assert data["engine_mode"] == "llm", data
    assert data["level"] == "simple", data
    assert "French" in seen["prompt"], seen
    assert "simple" in seen["prompt"], seen


def test_simplify_llm_failure_is_error_not_verbatim(monkeypatch):
    """§86 (FAIL 4): when the LLM chain is unavailable, a
    non-English passage must NEVER come back verbatim as if it
    were simplified. The rule-based engine has no Arabic words
    to replace, so its output IS the input — and the client
    never reads the fallback/passthrough flags, so the live
    retry served the paragraph unchanged with no error. Now
    the answer is an honest llm_unavailable error (same shape
    as the other simplify refusals): the reply is an error
    message, not the passage, and there is no simplified_text
    to render. (Replaces the old labelled-passthrough test:
    labelling alone did not reach the user.)"""
    passage = ("التمثيل الضوئي هو العملية التي تستخدمها النباتات "
               "لتحويل ضوء الشمس إلى طاقة كيميائية مخزنة في "
               "الجلوكوز.")

    def _boom(messages, temperature=0.0, **kwargs):
        raise RuntimeError("LLM_API_KEY is not set.")

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _boom)
    body = _chat("m-simp-ar-fb", passage, mode="simplify")
    assert body["chat_mode"] == "simplify", body
    assert body["reply"] != passage, body
    assert "simplified_text" not in body["data"]["simplify"], body
    data = body["data"]["simplify"]
    assert data["error"] == "llm_unavailable", data
    assert data["language"] == "ar", data
    assert "جرّب تاني" in body["reply"], body


def test_simplify_fallback_served_only_when_changed(monkeypatch):
    """The labelled rule-based fallback still exists — but only
    for output that actually changed the text. The LLM fails
    and the rule-based engine (stubbed here to change one
    word) returns something different: it is served, labelled
    with fallback + passthrough=False, and the reply is the
    changed text."""
    passage = ("التمثيل الضوئي هو العملية التي تستخدمها النباتات "
               "لتحويل ضوء الشمس إلى طاقة كيميائية مخزنة في "
               "الجلوكوز.")
    changed = "النباتات تستخدم ضوء الشمس لتصنع طعامها."

    def _boom(messages, temperature=0.0, **kwargs):
        raise RuntimeError("LLM_API_KEY is not set.")

    monkeypatch.setattr("problem3_agent.agent.llm.chat", _boom)
    monkeypatch.setattr(
        "problem4_inclusive.simplify.simplify_rule_based",
        lambda text, age_group: [changed])
    body = _chat("m-simp-ar-fb2", passage, mode="simplify")
    assert body["chat_mode"] == "simplify", body
    assert body["reply"] == changed, body
    assert body["reply"] != passage, body
    assert body["mode"] == "rule-based-fallback", body
    data = body["data"]["simplify"]
    assert data["simplified_text"] == changed, data
    assert data["fallback"] == "llm-unavailable", data
    assert data["passthrough"] is False, data


def test_simplify_llm_call_is_bounded(monkeypatch):
    """§86 (FAIL 4): the multilingual simplify LLM call is
    bounded so the whole chain fits inside the 60 s function
    timeout — one attempt per provider, 15 s per attempt, no
    7 s throttle, capped completion, reasoning model still
    excluded. The old unbounded call (3 attempts x 30 s per
    provider + backoff + throttle) ran 228 s for the
    Groq+Gemini chain and 504'd live. Worst case now: at most
    3 providers (NVIDIA excluded) x 15 s = 45 s < 60 s."""
    from problem3_agent.agent import (
        _SIMPLIFY_LLM_MAX_ATTEMPTS,
        _SIMPLIFY_LLM_MAX_TOKENS,
        _SIMPLIFY_LLM_TIMEOUT_S,
    )
    assert _SIMPLIFY_LLM_TIMEOUT_S == 15.0
    assert _SIMPLIFY_LLM_MAX_ATTEMPTS == 1
    assert _SIMPLIFY_LLM_MAX_TOKENS == 1024
    assert 3 * _SIMPLIFY_LLM_TIMEOUT_S < 60
    passage = ("التمثيل الضوئي هو العملية التي تستخدمها النباتات "
               "لتحويل ضوء الشمس إلى طاقة كيميائية مخزنة في "
               "الجلوكوز.")
    simplified = "النباتات تستخدم ضوء الشمس لتصنع طعامها."
    seen = _stub_llm_simplify(monkeypatch, simplified)
    body = _chat("m-simp-ar-bound", passage, mode="simplify")
    assert body["reply"] == simplified, body
    assert seen["kwargs"]["timeout_s"] == 15.0, seen
    assert seen["kwargs"]["max_attempts"] == 1, seen
    assert seen["kwargs"]["min_interval"] == 0.0, seen
    assert seen["kwargs"]["max_tokens"] == 1024, seen
    assert "nvidia" in seen["kwargs"].get("exclude", set()), seen


def test_simplify_prompt_size_bounded(monkeypatch):
    """Input cap enforced + prompt-size bounded: a max-length
    (2000-char) Arabic passage still builds a small prompt
    (~2.5k chars, far under the 90k prompt budget), so prompt
    size cannot be what timed the live call out."""
    from problem3_agent import llm as p3_llm
    passage = "ا" * 2000
    simplified = "نص مبسط."
    seen = _stub_llm_simplify(monkeypatch, simplified)
    body = _chat("m-simp-ar-big", passage, mode="simplify")
    assert body["reply"] == simplified, body
    assert len(seen["prompt"]) < 5000, len(seen["prompt"])
    assert len(seen["prompt"]) < p3_llm.PROMPT_CHAR_BUDGET
    assert passage in seen["prompt"], seen


def test_simplify_invalid_level_rejected():
    r = client.post("/agent/chat", json={
        "session_id": "m-simp-400",
        "message": "Some text to simplify.",
        "chat_mode": "simplify", "simplify_level": "extreme"})
    assert r.status_code == 400, r.text
    assert "simplify_level" in r.json()["detail"]


def test_simplify_too_long_is_friendly_reply():
    body = _chat("m-simp-long", "word " * 500, mode="simplify")
    assert body["chat_mode"] == "simplify", body
    assert body["data"]["simplify"]["error"] == "too_long", body
    assert "2000" in body["reply"], body


def test_simplify_blocklisted_word_is_friendly_reply():
    body = _chat("m-simp-block",
                 "The ghost lived in the old house.",
                 mode="simplify")
    assert body["chat_mode"] == "simplify", body
    assert body["data"]["simplify"]["error"] == "blocklisted_word", \
        body
    assert body["reply"], body


def test_simplify_empty_text_via_handle_message(monkeypatch):
    """The chat endpoint 400s an empty message before the
    node runs; direct callers get the friendly reply instead
    of an engine call."""
    clear_sessions()
    out = handle_message("m-simp-empty", "   ", mode="simplify")
    assert out["chat_mode"] == "simplify", out
    assert out["data"]["simplify"]["error"] == "empty_text", out
    assert "Paste the text" in out["reply"], out


def test_simplify_is_per_message(monkeypatch):
    """Simplify is a per-message mode like the others: a
    tutor quiz survives a simplify turn in the same session
    and resumes afterwards."""
    _no_llm(monkeypatch)
    _chat("m-simp-mix", "quiz me on algebra", mode="tutor")
    _chat("m-simp-mix", "a", mode="tutor")
    seen = _stub_simplify(monkeypatch)
    body = _chat("m-simp-mix", "The experiment will commence soon.",
                 mode="simplify", simplify_level="medium")
    assert body["chat_mode"] == "simplify", body
    assert seen["age_group"] is None, seen
    _no_llm(monkeypatch)
    body = _chat("m-simp-mix", "b", mode="tutor")
    assert body["intent"] == "evaluate_answer", body
    assert body["data"]["quiz"]["current_index"] == 2, body
